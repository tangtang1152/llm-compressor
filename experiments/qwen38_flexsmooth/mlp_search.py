"""MXFP4 W-only/W+A search for Qwen3.8 MLP C (Norm-Linear) and D (Up-Down)."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from .mlp_mapping import EXPECTED_LAYERS
from .mlp_storage import (
    atomic_json,
    atomic_torch_save,
    checkpoint_hashes,
    file_sha256,
    object_hash,
    read_json,
    read_tensors,
    tensor_hash,
    weight_map,
)

GRID = tuple(round(i / 20, 2) for i in range(21))
OBJECTIVES = ("W-only", "W+A")
PROXY = "MXFP4"


def coordinate_grid(best_alpha: float = 0.0) -> tuple[tuple[float, float], ...]:
    """Return the 21 alpha candidates and the beta sweep for a selected alpha."""
    if not 0.0 <= best_alpha <= 1.0:
        raise ValueError("best_alpha must be in [0, 1]")
    return tuple((a, 1.0 - a) for a in GRID) + tuple((best_alpha, b) for b in GRID)


def task_key(mapping_type: str, layer: int) -> str:
    if mapping_type not in ("C", "D") or not 0 <= layer < EXPECTED_LAYERS:
        raise ValueError(f"Invalid MLP Search mapping/layer: {mapping_type}/{layer}")
    return f"{mapping_type}/layer-{layer:02d}"


def make_tasks(layers, mappings=("C", "D")) -> list[dict]:
    if not mappings or len(set(mappings)) != len(mappings) or any(mapping not in ("C", "D") for mapping in mappings):
        raise ValueError("Mappings must be a nonempty subset of C and D")
    return [
        dict(mapping=task_key(mapping, layer), mapping_type=mapping, layer=layer,
             proxy=PROXY, objective=objective)
        for layer in layers for mapping in mappings for objective in OBJECTIVES
    ]


def _search_source_hashes() -> dict[str, str]:
    from . import mlp_search, mlp_mapping, mlp_storage, runner_stages, search
    from experiments.flexsmooth_proxy import benchmark_reuse, core
    from . import search_input
    from llmcompressor.modifiers.transform.flex_smooth import search as flex_search
    paths = {
        "mlp_search.py": Path(mlp_search.__file__),
        "mlp_mapping.py": Path(mlp_mapping.__file__),
        "mlp_storage.py": Path(mlp_storage.__file__),
        "runner_stages.py": Path(runner_stages.__file__),
        "qwen_search.py": Path(search.__file__),
        "search_input.py": Path(search_input.__file__),
        "proxy_core.py": Path(core.__file__),
        "benchmark_reuse.py": Path(benchmark_reuse.__file__),
        "flex_search.py": Path(flex_search.__file__),
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def _load_capture(capture_dir: Path):
    path = capture_dir / "mlp_capture.json"
    manifest = read_json(path)
    checksum = manifest.pop("manifest_sha256", None)
    if object_hash(manifest) != checksum:
        raise ValueError("MLP Capture manifest checksum mismatch")
    manifest["manifest_sha256"] = checksum
    if manifest.get("schema") != 1 or manifest.get("kind") != "qwen38-mlp-cd-capture":
        raise ValueError("Expected a complete Qwen3.8 MLP C/D Capture manifest")
    return manifest, file_sha256(path)


def _load_layer(capture_dir: Path, manifest: dict, layer: int):
    record = manifest["layer_records"].get(str(layer))
    if record is None:
        raise ValueError(f"MLP Capture has no layer {layer}")
    path = capture_dir / record["file"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"MLP layer file checksum mismatch: {path}")
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet.get("schema") != 1 or packet.get("kind") != "qwen38-mlp-cd-layer-capture":
        raise ValueError(f"Invalid MLP layer Capture packet: {path}")
    for key, expected in packet["hashes"].items():
        if tensor_hash(packet[key]) != expected:
            raise ValueError(f"Corrupt MLP Capture tensor {key}: {path}")
    mapping_types = set(manifest.get("mapping_types", ("C", "D")))
    if "C" in mapping_types:
        if packet["calibration_c"].shape[0] != manifest["selection"]["budget"]:
            raise ValueError(f"Layer {layer}: C Calibration row count differs from selection")
        if packet["calibration_c"].dtype != torch.bfloat16 or not torch.isfinite(packet["calibration_c"]).all():
            raise ValueError(f"Layer {layer}: C Search Calibration activations must be finite BF16")
    if "D" in mapping_types:
        if packet["calibration_d"].shape[0] != manifest["selection"]["budget"]:
            raise ValueError(f"Layer {layer}: D Calibration row count differs from selection")
        if packet["calibration_d"].dtype != torch.bfloat16 or not torch.isfinite(packet["calibration_d"]).all():
            raise ValueError(f"Layer {layer}: D Search Calibration activations must be finite BF16")
    return packet


def _load_base_weights(model_dir: Path, layer: int, mapping: dict):
    prefix = f"model.language_model.layers.{layer}"
    keys = [
        prefix + ".post_attention_layernorm.weight",
        prefix + ".mlp.gate_proj.weight",
        prefix + ".mlp.up_proj.weight",
        prefix + ".mlp.down_proj.weight",
    ]
    tensors = read_tensors(model_dir, mapping, keys)
    result = {
        "norm_weight": tensors[keys[0]],
        "gate_weight": tensors[keys[1]],
        "up_weight": tensors[keys[2]],
        "down_weight": tensors[keys[3]],
    }
    if any(value.dtype != torch.bfloat16 for value in result.values()):
        raise ValueError(f"Layer {layer}: Search requires BF16 checkpoint weights")
    return result


def _verify_capture_weights(packet: dict, weights: dict, layer: int):
    expected = packet["weight_hashes"]
    actual = {
        "norm_weight": tensor_hash(weights["norm_weight"]),
        "gate_weight": tensor_hash(weights["gate_weight"]),
        "up_weight": tensor_hash(weights["up_weight"]),
        "down_weight": tensor_hash(weights["down_weight"]),
    }
    for name, digest in actual.items():
        if expected.get(name) != digest:
            raise ValueError(f"Layer {layer}: BF16 {name} differs from MLP Capture")


@contextmanager
def _task_lock(root: Path, mapping: str):
    lock_dir = root / "locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_name = mapping.replace("/", "_") + ".lock"
    with (lock_dir / lock_name).open("a+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another worker owns MLP Search mapping {mapping}") from exc
        yield


def _make_manifest(capture_sha, capture, config, sources):
    body = dict(
        schema=1,
        kind="qwen38-mlp-cd-search",
        capture_sha256=capture_sha,
        model_path=capture["model_path"],
        model_sha256=capture["model_sha256"],
        model_files=capture["model_files"],
        layers=[int(x) for x in capture["layer_records"]],
        config=config,
        sources=sources,
    )
    body["run_id"] = object_hash(body)
    return body


def initialize_search(
    capture_dir: Path,
    output: Path,
    *,
    mappings: tuple[str, ...] = ("C", "D"),
    batch: int = 128,
    rows: int = 256,
    cache_mib: int = 128,
    activation_cache: bool = True,
) -> dict:
    """Freeze shared Search identity before launching disjoint NPU workers."""
    capture, capture_sha = _load_capture(Path(capture_dir))
    sources = _search_source_hashes()
    if not mappings or len(set(mappings)) != len(mappings) or any(x not in ("C", "D") for x in mappings):
        raise ValueError("Mappings must be a nonempty, distinct subset of C and D")
    capture_mappings = set(capture.get("mapping_types", ("C", "D")))
    if not set(mappings).issubset(capture_mappings):
        raise ValueError(f"Search mappings {mappings} are not present in Capture {sorted(capture_mappings)}")
    if min(batch, rows, cache_mib) < 1:
        raise ValueError("batch, rows and cache_mib must be positive")
    config = dict(
        proxy=PROXY,
        mappings=list(mappings),
        objectives=list(OBJECTIVES),
        grid=list(GRID),
        calibration_rows=int(capture["selection"]["budget"]),
        batch=batch,
        rows=rows,
        cache_mib=cache_mib,
        activation_cache=activation_cache,
        p1="candidate-local slab-major activation cache",
        loss_accumulation="CPU FP64",
        transform_arithmetic="storage-dtype; matches QwenObjective",
    )
    run_manifest = _make_manifest(capture_sha, capture, config, sources)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest.json"
    if manifest_path.exists():
        if read_json(manifest_path) != run_manifest:
            raise ValueError("Existing MLP Search output has incompatible capture/source/config")
    else:
        if any(output.iterdir()):
            raise ValueError(f"New MLP Search output must be empty: {output}")
        atomic_json(manifest_path, run_manifest)
    return run_manifest


def run_search(
    capture_dir: Path,
    output: Path,
    *,
    device: str = "npu:0",
    layers: list[int] | None = None,
    mappings: tuple[str, ...] = ("C", "D"),
    batch: int = 128,
    rows: int = 256,
    cache_mib: int = 128,
    activation_cache: bool = True,
    scratch: Path | None = None,
    resume: bool = False,
):
    from .search import QwenObjective
    from .runner_stages import arm_path, completed, staged_search

    capture_dir, output = Path(capture_dir), Path(output)
    capture, capture_sha = _load_capture(capture_dir)
    if checkpoint_hashes(capture["model_path"]) != capture["model_files"]:
        raise ValueError("BF16 checkpoint changed since MLP Capture")
    manifest_preexisting = (Path(output) / "run_manifest.json").is_file()
    run_manifest = initialize_search(
        capture_dir, output, mappings=mappings, batch=batch, rows=rows,
        cache_mib=cache_mib, activation_cache=activation_cache,
    )
    capture, capture_sha = _load_capture(capture_dir)
    if manifest_preexisting and not resume:
        raise FileExistsError("Existing Search run requires --resume")
    sources = run_manifest["sources"]
    config = run_manifest["config"]
    available = tuple(sorted(int(x) for x in capture["layer_records"]))
    chosen = available if layers is None else tuple(layers)
    if not chosen or len(set(chosen)) != len(chosen) or any(x not in available for x in chosen):
        raise ValueError("Invalid MLP Search layer selection")
    model_dir = Path(capture["model_path"])
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    model_weight_map, _ = weight_map(model_dir)
    for layer in chosen:
        layer_packet = _load_layer(capture_dir, capture, layer)
        weights = _load_base_weights(model_dir, layer, model_weight_map)
        _verify_capture_weights(layer_packet, weights, layer)
        for mapping_type in mappings:
            key = task_key(mapping_type, layer)
            x = layer_packet["calibration_c"] if mapping_type == "C" else layer_packet["calibration_d"]
            w = (
                torch.cat((weights["gate_weight"], weights["up_weight"]), dim=0).contiguous()
                if mapping_type == "C" else weights["down_weight"].contiguous()
            )
            objective = QwenObjective(
                x, w, device, batch, rows,
                cache_on=activation_cache,
                cache_mib=cache_mib,
                scratch=str(scratch) if scratch else None,
            )
            with _task_lock(output, key):
                for objective_name in OBJECTIVES:
                    task = dict(
                        run_id=run_manifest["run_id"],
                        mapping=key,
                        mapping_type=mapping_type,
                        layer=layer,
                        proxy=PROXY,
                        objective=objective_name,
                        capture_sha256=capture_sha,
                        layer_capture_sha256=capture["layer_records"][str(layer)]["sha256"],
                        weight_hashes=layer_packet["weight_hashes"],
                        activation_sha256=tensor_hash(x),
                        weight_sha256=tensor_hash(w),
                        config=config,
                        sources=sources,
                    )
                    saved = completed(output, task)
                    if saved is not None:
                        print(f"SKIP completed {key}/{objective_name}", flush=True)
                        continue
                    arm = arm_path(output, task)
                    if (arm / "alpha.json").exists() and not resume:
                        raise FileExistsError(f"Alpha-stage checkpoint exists; pass --resume: {arm}")
                    print(f"START {key}/{objective_name}: 42 candidates", flush=True)
                    run = staged_search(objective, output, task)
                    print(
                        f"DONE {key}/{objective_name}: alpha={run['alpha']} "
                        f"beta={run['beta']} loss={run['loss']:.8g} "
                        f"seconds={run['search_seconds']:.1f}",
                        flush=True,
                    )
            del objective, x, w
            if str(device).startswith("npu"):
                torch.npu.synchronize(torch.device(device))
                torch.npu.empty_cache()
        del layer_packet, weights
    return run_manifest


def aggregate_search(capture_dir: Path, search_dir: Path, output: Path | None = None) -> dict:
    from .runner_stages import arm_path, completed

    capture, capture_sha = _load_capture(Path(capture_dir))
    search_dir = Path(search_dir)
    run_manifest = read_json(search_dir / "run_manifest.json")
    if run_manifest.get("capture_sha256") != capture_sha:
        raise ValueError("Search/Capture manifest mismatch")
    if run_manifest.get("sources") != _search_source_hashes():
        raise ValueError("Search source fingerprint changed")
    groups = {}
    missing = []
    for layer in sorted(int(x) for x in capture["layer_records"]):
        for mapping_type in run_manifest["config"]["mappings"]:
            key = task_key(mapping_type, layer)
            runs = {}
            for objective_name in OBJECTIVES:
                task = dict(
                    run_id=run_manifest["run_id"], mapping=key,
                    mapping_type=mapping_type, layer=layer, proxy=PROXY,
                    objective=objective_name, capture_sha256=capture_sha,
                    layer_capture_sha256=capture["layer_records"][str(layer)]["sha256"],
                    config=run_manifest["config"], sources=run_manifest["sources"],
                )
                # The durable task contains tensor hashes and must be read from
                # its result.json rather than reconstructed without those hashes.
                arm_dir = search_dir / "tasks" / key / PROXY / objective_name
                record_path = arm_dir / "result.json"
                if not record_path.is_file():
                    missing.append(f"{key}/{objective_name}")
                    continue
                record = read_json(record_path)
                task_full = record.get("task")
                if not isinstance(task_full, dict) or task_full.get("run_id") != run_manifest["run_id"]:
                    raise ValueError(f"Invalid Search task provenance: {record_path}")
                run = completed(search_dir, task_full)
                if run is None:
                    missing.append(f"{key}/{objective_name}")
                    continue
                runs[objective_name] = run
            if runs:
                groups[key] = dict(mapping_type=mapping_type, layer=layer, runs=runs)
    if missing:
        raise RuntimeError(f"MLP Search incomplete ({len(missing)} arms): {missing[:12]}")
    result = dict(
        schema=1,
        kind="qwen38-mlp-cd-search-results",
        run_id=run_manifest["run_id"],
        capture_sha256=capture_sha,
        capture_manifest_sha256=capture.get("manifest_sha256"),
        model_path=capture["model_path"],
        model_sha256=capture["model_sha256"],
        model_files=capture["model_files"],
        layer_weight_hashes={
            str(layer): capture["layer_records"][str(layer)]["weight_hashes"]
            for layer in sorted(int(x) for x in capture["layer_records"])
        },
        config=run_manifest["config"],
        sources=run_manifest["sources"],
        groups=groups,
        complete=True,
    )
    target = Path(output) if output else search_dir / "search.pt"
    atomic_torch_save(target, result)
    # JSON summary deliberately omits tensor scales; the PT is authoritative.
    json_groups = {}
    for key, group in groups.items():
        json_groups[key] = {
            "mapping_type": group["mapping_type"],
            "layer": group["layer"],
            "runs": {
                name: {k: v for k, v in run.items() if k not in ("scale", "candidates", "memory")}
                for name, run in group["runs"].items()
            },
        }
    atomic_json(target.with_suffix(".json"), {k: v for k, v in result.items() if k != "groups"} | {"groups": json_groups})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init", help="Freeze the shared run manifest before parallel workers")
    init.add_argument("--capture", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--mappings", nargs="+", choices=("C", "D"), default=("C", "D"))
    init.add_argument("--batch", type=int, default=128)
    init.add_argument("--rows", type=int, default=256)
    init.add_argument("--cache-mib", type=int, default=128)
    init.add_argument("--no-activation-cache", action="store_true")
    run = sub.add_parser("run")
    run.add_argument("--capture", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", default="npu:0")
    run.add_argument("--layers", type=int, nargs="+")
    run.add_argument("--mappings", nargs="+", choices=("C", "D"), default=("C", "D"))
    run.add_argument("--batch", type=int, default=128)
    run.add_argument("--rows", type=int, default=256)
    run.add_argument("--cache-mib", type=int, default=128)
    run.add_argument("--no-activation-cache", action="store_true")
    run.add_argument("--scratch", type=Path)
    run.add_argument("--resume", action="store_true")
    aggregate = sub.add_parser("aggregate")
    aggregate.add_argument("--capture", type=Path, required=True)
    aggregate.add_argument("--search-dir", type=Path, required=True)
    aggregate.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "init":
        initialize_search(
            args.capture, args.output, mappings=tuple(args.mappings),
            batch=args.batch, rows=args.rows, cache_mib=args.cache_mib,
            activation_cache=not args.no_activation_cache,
        )
    elif args.command == "run":
        if min(args.batch, args.rows, args.cache_mib) < 1:
            parser.error("batch, rows and cache-mib must be positive")
        run_search(
            args.capture, args.output, device=args.device, layers=args.layers,
            mappings=tuple(args.mappings), batch=args.batch, rows=args.rows,
            cache_mib=args.cache_mib, activation_cache=not args.no_activation_cache,
            scratch=args.scratch, resume=args.resume,
        )
    else:
        aggregate_search(args.capture, args.search_dir, args.output)


if __name__ == "__main__":
    main()
