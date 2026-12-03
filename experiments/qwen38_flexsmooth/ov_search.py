"""A/B and O-only/V+O search for Qwen GQA-aware Full-Attention V/O FlexSmooth.

A: search an unconstrained per-Query-Head O scale, then apply the GQA-shared
   scale derived from grouped maxima.
B: impose the GQA-shared scale before evaluating every alpha/beta candidate.

Scopes:
- o-only: original FlexSmooth O-projection reconstruction objective.
- v-plus-o: equal-weighted mean of local V- and O-projection NMSEs. This is a
  diagnostic/search proxy, not a substitute for native Attention Block Forward.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch

from llmcompressor.modifiers.transform.flex_smooth.search import _search_candidates

from experiments.flexsmooth_proxy.core import sync
from .ov_mapping import (
    QwenOVMapping,
    candidate_ov_scales,
    grouped_ov_scale,
)
from .ov_objectives import OVSearchObjective, VProjectionObjective
from .search import QwenObjective
from .storage import file_sha256, object_hash, tensor_hash


def _atomic_torch_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _alpha_stage_packet(task, candidates):
    packet = dict(
        schema=2,
        kind="qwen38-ov-alpha-stage",
        task=task,
        candidates=candidates,
    )
    packet["checksum"] = object_hash(packet)
    return packet


def _assess_candidate(objective, output_scale, value_scale, proxy, activation, scope):
    if hasattr(objective, "assess_ov"):
        return objective.assess_ov(
            output_scale, value_scale, proxy, activation, scope
        )
    # Compatibility for lightweight search unit tests.
    metrics = objective.assess(output_scale, proxy, activation)
    return dict(
        finite=metrics["finite"],
        nmse=metrics.get("nmse", metrics["nrmse"] ** 2),
        nrmse=metrics["nrmse"],
        o_metrics=metrics,
        v_metrics=None,
        scope=scope,
    )


def _scale_summary(scale):
    value = scale.detach().float().cpu().flatten()
    return dict(
        min=float(value.min().item()),
        p01=float(torch.quantile(value, 0.01).item()),
        median=float(value.median().item()),
        p99=float(torch.quantile(value, 0.99).item()),
        max=float(value.max().item()),
        max_over_min=float((value.max() / value.min()).item()),
    )


def search_ov_candidates(
    objective,
    mapping: QwenOVMapping,
    strategy: str,
    proxy: str,
    activation: bool,
    *,
    scope="o-only",
    checkpoint_dir: Path | None = None,
    task: dict | None = None,
    resume=False,
):
    """Run a durable 21+21 coordinate search for one strategy/scope/format/arm."""
    if strategy not in ("A", "B"):
        raise ValueError("strategy must be A or B")
    if proxy not in ("MXFP4", "MXFP8"):
        raise ValueError("proxy must be MXFP4 or MXFP8")
    if scope not in ("o-only", "v-plus-o"):
        raise ValueError("scope must be o-only or v-plus-o")
    if checkpoint_dir is not None and task is None:
        raise ValueError("A checkpointed OV search requires task identity")
    checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir)
    alpha_path = None if checkpoint_dir is None else checkpoint_dir / "alpha.json"
    prefix = []
    if alpha_path is not None and alpha_path.exists():
        if not resume:
            raise FileExistsError(alpha_path)
        state = json.loads(alpha_path.read_text())
        checksum = state.pop("checksum", None)
        if (
            object_hash(state) != checksum
            or state.get("schema") != 2
            or state.get("kind") != "qwen38-ov-alpha-stage"
            or state.get("task") != task
            or len(state.get("candidates", [])) != 21
        ):
            raise ValueError(f"Invalid or incompatible OV alpha-stage checkpoint: {alpha_path}")
        prefix = state["candidates"]
        grid = [round(index / 20, 2) for index in range(21)]
        for row, alpha in zip(prefix, grid, strict=True):
            if (
                row.get("stage") != "alpha"
                or row.get("alpha") != alpha
                or not math.isclose(row.get("beta"), 1.0 - alpha, rel_tol=0.0, abs_tol=1e-12)
            ):
                raise ValueError(f"Corrupt OV alpha-stage candidate sequence: {alpha_path}")

    candidates = []

    def evaluate(alpha, beta):
        index = len(candidates)
        if index < len(prefix):
            row = prefix[index]
            candidates.append(row)
            return math.inf if row["loss"] is None else row["loss"]

        sync(objective.device)
        started = time.perf_counter()
        output_scale, value_scale = candidate_ov_scales(
            strategy, objective.amax, objective.wmax, alpha, beta, mapping
        )
        if (
            not torch.isfinite(output_scale).all()
            or not (output_scale > 0).all()
            or not torch.isfinite(value_scale).all()
            or not (value_scale > 0).all()
        ):
            metrics = dict(finite=False, nrmse=math.inf, nmse=math.inf)
            loss = math.inf
        else:
            metrics = _assess_candidate(
                objective, output_scale, value_scale, proxy, activation, scope
            )
            loss = metrics["nrmse"] if metrics["finite"] else math.inf
        sync(objective.device)
        candidates.append(
            dict(
                stage="alpha" if len(candidates) < 21 else "beta",
                alpha=alpha,
                beta=beta,
                loss=loss if math.isfinite(loss) else None,
                o_nrmse=(metrics.get("o_metrics") or {}).get("nrmse"),
                v_nrmse=(metrics.get("v_metrics") or {}).get("nrmse"),
                seconds=time.perf_counter() - started,
            )
        )
        if len(candidates) == 21 and alpha_path is not None:
            _atomic_json(alpha_path, _alpha_stage_packet(task, candidates))
        return loss

    started = time.perf_counter()
    result = _search_candidates(evaluate)
    sync(objective.device)
    elapsed = sum(row["seconds"] for row in candidates)

    output_scale, value_scale = grouped_ov_scale(
        objective.amax, objective.wmax, result.alpha, result.beta, mapping
    )
    applied = _assess_candidate(
        objective, output_scale, value_scale, proxy, activation, scope
    )
    if not applied["finite"]:
        raise ValueError(f"{strategy}/{scope}/{proxy}: selected applied scale is nonfinite")

    if hasattr(objective, "assess_components"):
        applied_o, applied_v = objective.assess_components(
            output_scale, value_scale, proxy, activation
        )
    else:
        applied_o = applied.get("o_metrics")
        applied_v = None
    return dict(
        strategy=strategy,
        scope=scope,
        proxy=proxy,
        objective="W+A" if activation else "W-only",
        alpha=result.alpha,
        beta=result.beta,
        search_loss=result.loss,
        applied_calibration_loss=applied["nrmse"],
        applied_calibration_nmse=applied["nmse"],
        applied_calibration_metrics=applied,
        applied_o_projection_metrics=applied_o,
        applied_v_projection_metrics=applied_v,
        output_scale=output_scale.detach().cpu().contiguous(),
        value_scale=value_scale.detach().cpu().contiguous(),
        output_scale_sha256=tensor_hash(output_scale),
        value_scale_sha256=tensor_hash(value_scale),
        output_scale_summary=_scale_summary(output_scale),
        value_scale_summary=_scale_summary(value_scale),
        candidates=candidates,
        search_seconds=elapsed,
        wall_seconds=time.perf_counter() - started,
        candidate_mean_seconds=elapsed / 42,
        resumed_alpha_candidates=len(prefix),
        boundary=result.alpha in (0, 1) or result.beta in (0, 1),
        search_to_applied_nrmse_gap=applied["nrmse"] - result.loss,
    )


def search_source_hashes():
    from experiments.flexsmooth_proxy import benchmark_reuse, core as proxy_core
    from llmcompressor.modifiers.transform.flex_smooth import search as flex_search
    from . import search as qwen_search
    from . import ov_objectives

    from . import ov_capture

    paths = {
        "ov_search.py": Path(__file__),
        "ov_capture.py": Path(ov_capture.__file__),
        "ov_mapping.py": Path(__file__).with_name("ov_mapping.py"),
        "ov_objectives.py": Path(ov_objectives.__file__),
        "qwen_search.py": Path(qwen_search.__file__),
        "proxy_core.py": Path(proxy_core.__file__),
        "benchmark_reuse.py": Path(benchmark_reuse.__file__),
        "flex_search.py": Path(flex_search.__file__),
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def _load_capture(capture_dir: Path):
    manifest_path = capture_dir / "ov_capture.json"
    manifest = json.loads(manifest_path.read_text())
    checksum = manifest.pop("manifest_sha256", None)
    if object_hash(manifest) != checksum:
        raise ValueError("OV capture manifest checksum mismatch")
    manifest["manifest_sha256"] = checksum
    if manifest.get("kind") != "qwen38-full-attention-ov" or manifest.get("schema") != 2:
        raise ValueError("Expected schema-2 Qwen OV capture with V-input tensors")
    from .ov_capture import _source_files
    if manifest.get("source_files") != _source_files():
        raise ValueError("OV Capture source fingerprint differs from current implementation")
    return manifest, file_sha256(manifest_path)


def _load_layer(capture_dir: Path, manifest: dict, layer: int):
    record = manifest["layers"].get(str(layer))
    if record is None:
        raise ValueError(f"OV capture does not contain layer {layer}")
    path = capture_dir / record["file"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"OV layer file checksum mismatch: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (
        payload.get("schema") != 2
        or payload.get("source_files") != manifest.get("source_files")
    ):
        raise ValueError(f"Layer {layer}: OV capture schema/source fingerprint mismatch")
    mapping = QwenOVMapping(
        layer=payload["mapping"]["layer"],
        name=payload["mapping"]["name"],
        value_path=payload["mapping"]["value_path"],
        output_path=payload["mapping"]["output_path"],
        query_heads=payload["mapping"]["query_heads"],
        kv_heads=payload["mapping"]["kv_heads"],
        head_dim=payload["mapping"]["head_dim"],
        hidden_size=payload["mapping"]["hidden_size"],
    )
    for key in ("calibration", "v_input", "o_weight", "v_weight"):
        if tensor_hash(payload[key]) != payload["hashes"][key]:
            raise ValueError(f"Layer {layer}: corrupt {key} tensor")
    if (
        payload["v_bias"] is not None
        and tensor_hash(payload["v_bias"]) != payload["hashes"]["v_bias"]
    ):
        raise ValueError(f"Layer {layer}: corrupt V bias")
    if payload["calibration"].shape != (len(payload["v_input"]), mapping.query_width):
        raise ValueError(f"Layer {layer}: O input row/width mismatch")
    if payload["v_input"].shape != (len(payload["calibration"]), mapping.hidden_size):
        raise ValueError(f"Layer {layer}: V input row/width mismatch")
    if payload["o_weight"].shape != (mapping.hidden_size, mapping.query_width):
        raise ValueError(f"Layer {layer}: O weight shape mismatch")
    if payload["v_weight"].shape != (mapping.value_width, mapping.hidden_size):
        raise ValueError(f"Layer {layer}: V weight shape mismatch")
    return mapping, payload


def search_layer(
    mapping: QwenOVMapping,
    payload: dict,
    *,
    capture_sha: str,
    checkpoint_root: Path,
    source_hashes: dict,
    search_config: dict,
    device="cpu",
    batch=128,
    rows=256,
    cache_mib=64,
    activation_cache=True,
    scratch=None,
    strategies=("A", "B"),
    scopes=("o-only", "v-plus-o"),
    proxies=("MXFP8", "MXFP4"),
    objectives=("W-only", "W+A"),
    resume=False,
):
    if scratch is not None:
        Path(scratch).mkdir(parents=True, exist_ok=True)
    o_objective = QwenObjective(
        payload["calibration"],
        payload["o_weight"],
        device,
        batch,
        rows,
        cache_on=activation_cache,
        cache_mib=cache_mib,
        scratch=scratch,
    )
    v_objective = VProjectionObjective(
        payload["v_input"], payload["v_weight"], payload["v_bias"], device, batch
    )
    objective = OVSearchObjective(o_objective, v_objective)
    results = {}
    for strategy in strategies:
        for scope in scopes:
            for proxy in proxies:
                for objective_name in objectives:
                    activation = objective_name == "W+A"
                    if objective_name not in ("W-only", "W+A"):
                        raise ValueError(f"Invalid Objective: {objective_name}")
                    key = f"{strategy}/{scope}/{proxy}/{objective_name}"
                    arm_dir = (
                        Path(checkpoint_root)
                        / "tasks"
                        / f"layer-{mapping.layer:02d}"
                        / strategy
                        / scope
                        / proxy
                        / objective_name.replace("+", "_")
                    )
                    arm_path = arm_dir / "result.pt"
                    task = dict(
                        capture_sha256=capture_sha,
                        layer=mapping.layer,
                        mapping=mapping.metadata(),
                        strategy=strategy,
                        scope=scope,
                        proxy=proxy,
                        objective=objective_name,
                        config=search_config,
                        source_files=source_hashes,
                    )
                    if arm_path.exists():
                        if not resume:
                            raise FileExistsError(arm_path)
                        arm_packet = torch.load(arm_path, map_location="cpu", weights_only=True)
                        if (
                            arm_packet.get("kind") != "qwen38-ov-search-arm"
                            or arm_packet.get("task") != task
                        ):
                            raise ValueError(
                                f"Existing OV arm checkpoint has incompatible provenance: {arm_path}"
                            )
                        run = arm_packet["run"]
                        if (
                            run.get("strategy") != strategy
                            or run.get("scope") != scope
                            or run.get("proxy") != proxy
                            or run.get("objective") != objective_name
                            or len(run.get("candidates", [])) != 42
                            or tensor_hash(run["output_scale"]) != run["output_scale_sha256"]
                            or tensor_hash(run["value_scale"]) != run["value_scale_sha256"]
                        ):
                            raise ValueError(f"Corrupt OV arm scale/result checkpoint: {arm_path}")
                        results[key] = run
                        continue

                    print(f"Layer {mapping.layer} {key}: 42 candidates", flush=True)
                    run = search_ov_candidates(
                        objective,
                        mapping,
                        strategy,
                        proxy,
                        activation,
                        scope=scope,
                        checkpoint_dir=arm_dir,
                        task=task,
                        resume=resume,
                    )
                    _atomic_torch_save(
                        arm_path, dict(schema=2, kind="qwen38-ov-search-arm", task=task, run=run)
                    )
                    omitted = {
                        "output_scale", "value_scale", "candidates",
                        "applied_calibration_metrics", "applied_o_projection_metrics",
                        "applied_v_projection_metrics",
                    }
                    summary = {name: value for name, value in run.items() if name not in omitted}
                    _atomic_json(
                        arm_path.with_suffix(".json"),
                        dict(schema=2, kind="qwen38-ov-search-arm", task=task, run=summary),
                    )
                    results[key] = run
                    print(
                        f"Layer {mapping.layer} {key}: alpha={run['alpha']} "
                        f"beta={run['beta']} search={run['search_loss']:.8g} "
                        f"applied={run['applied_calibration_loss']:.8g} "
                        f"gap={run['search_to_applied_nrmse_gap']:.8g}",
                        flush=True,
                    )
    return results


def run_search(
    capture_dir: Path,
    output: Path,
    *,
    device="cpu",
    layers=None,
    batch=128,
    rows=256,
    cache_mib=64,
    activation_cache=True,
    scratch=None,
    strategies=("A", "B"),
    scopes=("o-only", "v-plus-o"),
    proxies=("MXFP8", "MXFP4"),
    objectives=("W-only", "W+A"),
    resume=False,
):
    capture_dir, output = Path(capture_dir), Path(output)
    capture_manifest, capture_sha = _load_capture(capture_dir)
    source_hashes = search_source_hashes()
    available = tuple(int(x) for x in capture_manifest["layers"])
    chosen = available if layers is None else tuple(layers)
    if not chosen or len(set(chosen)) != len(chosen) or any(x not in available for x in chosen):
        raise ValueError("Invalid OV search layer selection")
    if not scopes or any(x not in ("o-only", "v-plus-o") for x in scopes):
        raise ValueError("Invalid OV objective scope selection")
    output.mkdir(parents=True, exist_ok=True)
    search_config = dict(
        strategies=list(strategies), scopes=list(scopes), proxies=list(proxies),
        objectives=list(objectives), batch=batch, rows=rows, cache_mib=cache_mib,
        activation_cache=activation_cache, scale_compute="fp32_then_storage_round",
        transform_compute="fp32_then_storage_round",
    )
    for layer in chosen:
        target = output / f"layer-{layer:02d}.pt"
        if target.exists():
            if not resume:
                raise FileExistsError(target)
            existing = torch.load(target, map_location="cpu", weights_only=True)
            if (
                existing.get("capture_sha256") != capture_sha
                or existing.get("config") != search_config
                or existing.get("source_files") != source_hashes
                or existing.get("layer") != layer
                or existing.get("schema") != 2
            ):
                raise ValueError(f"Existing search result has incompatible provenance/config: {target}")
            continue
        mapping, payload = _load_layer(capture_dir, capture_manifest, layer)
        runs = search_layer(
            mapping,
            payload,
            capture_sha=capture_sha,
            checkpoint_root=output,
            source_hashes=source_hashes,
            search_config=search_config,
            device=device,
            batch=batch,
            rows=rows,
            cache_mib=cache_mib,
            activation_cache=activation_cache,
            scratch=scratch,
            strategies=strategies,
            scopes=scopes,
            proxies=proxies,
            objectives=objectives,
            resume=resume,
        )
        packet = dict(
            schema=2,
            kind="qwen38-full-attention-ov-search",
            layer=layer,
            mapping=mapping.metadata(),
            capture_sha256=capture_sha,
            capture_manifest_sha256=capture_manifest["manifest_sha256"],
            source_files=source_hashes,
            calibration_sha256=payload["hashes"]["calibration"],
            v_input_sha256=payload["hashes"]["v_input"],
            o_weight_sha256=payload["hashes"]["o_weight"],
            v_weight_sha256=payload["hashes"]["v_weight"],
            v_bias_sha256=payload["hashes"]["v_bias"],
            config=search_config,
            runs=runs,
        )
        _atomic_torch_save(target, packet)
        omitted = {
            "output_scale", "value_scale", "candidates", "applied_calibration_metrics",
            "applied_o_projection_metrics", "applied_v_projection_metrics",
        }
        summary = {
            key: {name: value for name, value in run.items() if name not in omitted}
            for key, run in runs.items()
        }
        _atomic_json(target.with_suffix(".json"), dict(packet, runs=summary))
        print(f"Published layer {layer}: {target}", flush=True)
    return dict(capture_sha256=capture_sha, layers=list(chosen), output=str(output))


def aggregate(capture_dir: Path, search_dir: Path, output: Path):
    capture_manifest, capture_sha = _load_capture(Path(capture_dir))
    layers = {}
    source_hashes = search_source_hashes()
    for layer in sorted(int(x) for x in capture_manifest["layers"]):
        path = Path(search_dir) / f"layer-{layer:02d}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing OV search result: {path}")
        packet = torch.load(path, map_location="cpu", weights_only=True)
        config = packet.get("config", {})
        expected_runs = {
            f"{strategy}/{scope}/{proxy}/{objective}"
            for strategy in config.get("strategies", ())
            for scope in config.get("scopes", ())
            for proxy in config.get("proxies", ())
            for objective in config.get("objectives", ())
        }
        if (
            packet.get("schema") != 2
            or packet.get("capture_sha256") != capture_sha
            or packet.get("layer") != layer
            or packet.get("source_files") != source_hashes
            or set(packet.get("runs", {})) != expected_runs
        ):
            raise ValueError(f"Search provenance or arm completeness mismatch: {path}")
        layers[str(layer)] = packet
    packet = dict(
        schema=2,
        kind="qwen38-full-attention-ov-search",
        capture_sha256=capture_sha,
        capture_manifest_sha256=capture_manifest["manifest_sha256"],
        source_files=source_hashes,
        layers=layers,
    )
    _atomic_torch_save(Path(output), packet)
    json_summary = {
        "schema": packet["schema"],
        "kind": packet["kind"],
        "capture_sha256": capture_sha,
        "layers": {
            layer: {
                key: {
                    name: value for name, value in run.items()
                    if name not in (
                        "output_scale", "value_scale", "candidates",
                        "applied_calibration_metrics", "applied_o_projection_metrics",
                        "applied_v_projection_metrics",
                    )
                }
                for key, run in item["runs"].items()
            }
            for layer, item in layers.items()
        },
    }
    _atomic_json(Path(output).with_suffix(".json"), json_summary)
    return packet


def main():
    parser = argparse.ArgumentParser(__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--capture", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--layers", type=int, nargs="+")
    run.add_argument("--batch", type=int, default=128)
    run.add_argument("--rows", type=int, default=256)
    run.add_argument("--cache-mib", type=int, default=64)
    run.add_argument("--cache-dir", type=Path)
    run.add_argument("--no-activation-cache", action="store_true")
    run.add_argument("--strategies", nargs="+", choices=("A", "B"), default=("A", "B"))
    run.add_argument(
        "--scopes", nargs="+", choices=("o-only", "v-plus-o"),
        default=("o-only", "v-plus-o"),
    )
    run.add_argument("--proxies", nargs="+", choices=("MXFP4", "MXFP8"), default=("MXFP8", "MXFP4"))
    run.add_argument(
        "--objectives", nargs="+", choices=("W-only", "W+A"),
        default=("W-only", "W+A"),
    )
    run.add_argument("--resume", action="store_true")
    aggregate_parser = sub.add_parser("aggregate")
    aggregate_parser.add_argument("--capture", type=Path, required=True)
    aggregate_parser.add_argument("--search-dir", type=Path, required=True)
    aggregate_parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "aggregate":
        aggregate(args.capture, args.search_dir, args.output)
        return
    if min(args.batch, args.rows, args.cache_mib) <= 0:
        parser.error("batch, rows and cache-mib must be positive")
    if args.device.startswith("npu"):
        torch.npu.set_device(torch.device(args.device))
    run_search(
        args.capture, args.output, device=args.device, layers=args.layers,
        batch=args.batch, rows=args.rows, cache_mib=args.cache_mib,
        activation_cache=not args.no_activation_cache, scratch=args.cache_dir,
        strategies=tuple(args.strategies), scopes=tuple(args.scopes),
        proxies=tuple(args.proxies), objectives=tuple(args.objectives),
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
