"""Run the MXFP4-only extension of the frozen QKV and V/O attention study.

The original BF16 Capture remains read-only. Search and Block Forward artifacts
are written to a separate output root, so the MXFP8 joint-study results remain
untouched.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

from . import three_mapping_replay as replay
from .mlp_storage import atomic_json, checkpoint_hashes, file_sha256, object_hash
from .three_mapping_capture import ATTENTION, immutable, load_packet, packet_path

PROXY = "MXFP4"
TASKS = ("general", "math", "code", "long_text")
TOKEN_BUDGETS = {"calibration": 16384, "validation": 4096}
TASK_BUDGETS = {"calibration": 4096, "validation": 1024}
GROUPS = ("A", "B")


def _source_hashes():
    here = Path(__file__).parent
    names = ("three_mapping_mxfp4.py", "three_mapping_replay.py",
             "block_forward_core.py", "ov_block_forward.py", "ov_search.py",
             "ov_mapping.py", "ov_objectives.py", "search.py")
    result = {name: file_sha256(here / name) for name in names}
    proxy_dir = here.parent / "flexsmooth_proxy"
    for name in ("core.py",):
        result["proxy/" + name] = file_sha256(proxy_dir / name)
    return result


def _load_capture_identity(capture_root: Path, verify_model=True):
    run_path = capture_root / "run_manifest.json"
    selection_path = capture_root / "selection.json"
    run = json.loads(run_path.read_text())
    selection = json.loads(selection_path.read_text())
    selection_sha = object_hash(selection)
    identity = object_hash(run)
    if run.get("selection_sha256") != selection_sha:
        raise ValueError("Capture selection hash differs from run manifest")
    if verify_model and checkpoint_hashes(Path(run["model"])) != run["model_files"]:
        raise ValueError("Model checkpoint files differ from the original BF16 Capture")
    if selection.get("seed") != 42 or selection.get("scheme") != "B":
        raise ValueError("Expected frozen Scheme B / seed 42 selection")
    for split in ("calibration", "validation"):
        rows = selection.get(split, {}).get("windows", [])
        counts = selection[split].get("counts", {})
        if sum(int(v) for v in counts.values()) != TOKEN_BUDGETS[split]:
            raise ValueError(f"{split}: unexpected total token budget {counts}")
        if any(int(counts.get(task, -1)) != TASK_BUDGETS[split] for task in TASKS):
            raise ValueError(f"{split}: unexpected per-task token budget {counts}")
        if sum(int(row["count"]) for row in rows) != TOKEN_BUDGETS[split]:
            raise ValueError(f"{split}: window rows do not match budget")
    if tuple(run.get("attention_layers", ())) != ATTENTION:
        raise ValueError("Capture does not describe the expected eight attention layers")
    return run, selection, identity, selection_sha


def preflight(capture_root: Path):
    run, selection, identity, selection_sha = _load_capture_identity(capture_root)
    checked = 0
    for layer in ATTENTION:
        layer_manifest = json.loads(
            (capture_root / "capture" / f"layer-{layer:02}" / "manifest.json").read_text()
        )
        if (layer_manifest.get("identity") != identity
                or layer_manifest.get("selection_sha256") != selection_sha
                or layer_manifest.get("layer") != layer
                or layer_manifest.get("layer_type") != "full_attention"):
            raise ValueError(f"Layer {layer}: incompatible BF16 Capture manifest")
        for split in ("calibration", "validation"):
            expected = {"qkv", "d", "ov"} if split == "calibration" else {"qkv", "d"}
            for index, window in enumerate(selection[split]["windows"]):
                packet_path_ = packet_path(capture_root, layer, split, index)
                packet = load_packet(packet_path_, identity)
                meta = json.loads(packet_path_.with_suffix(".json").read_text())
                if (meta.get("selection_sha256") != selection_sha
                        or meta.get("layer") != layer
                        or meta.get("split") != split
                        or meta.get("window") != index
                        or not expected.issubset(packet)):
                    raise ValueError(f"Layer {layer} {split}/{index}: incomplete capture packet")
                expected_qkv_rows = (window["count"] if split == "calibration"
                                      else int(window["window_end"]) - int(window["window_start"]))
                if packet["qkv"].shape[0] != expected_qkv_rows:
                    raise ValueError(f"Layer {layer} {split}/{index}: QKV rows differ")
                if packet["d"].shape[0] != window["count"]:
                    raise ValueError(f"Layer {layer} {split}/{index}: D rows differ")
                if split == "calibration" and packet["ov"].shape[0] != window["count"]:
                    raise ValueError(f"Layer {layer} {split}/{index}: OV rows differ")
                checked += 1
        print(f"Preflight layer {layer} complete ({checked} packets verified)", flush=True)
    return dict(capture_identity=identity, selection_sha256=selection_sha,
                checked_packets=checked, calibration_tokens=16384,
                validation_tokens=4096, layers=list(ATTENTION), model=run["model"])


def _extension_manifest(capture_root: Path, output: Path, capture_info: dict):
    run, _, identity, selection_sha = _load_capture_identity(capture_root, verify_model=False)
    return dict(
        schema=1,
        kind="qwen38-attention-mxfp4-extension",
        proxy=PROXY,
        quantization="W4A4",
        capture_root=str(capture_root.resolve()),
        capture_identity=identity,
        selection_sha256=selection_sha,
        capture_preflight=capture_info,
        model=run["model"],
        model_files=run["model_files"],
        layers=list(ATTENTION),
        groups=list(GROUPS),
        search=dict(objectives=["W-only", "W+A"], candidates=42, batch=128,
                    rows=256, activation_cache=True, cache_mib=2048,
                    ov_strategy="B", ov_scopes=["o-only", "v-plus-o"]),
        block_forward=dict(arms=["NoSmooth", "W-only", "W+A"], native_attention=True),
        source_files=_source_hashes(),
    )


def _verify_extension(output: Path, capture_root: Path):
    manifest = json.loads((output / "run_manifest.json").read_text())
    run, _, identity, selection_sha = _load_capture_identity(capture_root, verify_model=False)
    if (manifest.get("kind") != "qwen38-attention-mxfp4-extension"
            or manifest.get("proxy") != PROXY
            or manifest.get("capture_identity") != identity
            or manifest.get("selection_sha256") != selection_sha
            or manifest.get("model_files") != run.get("model_files")
            or manifest.get("source_files") != _source_hashes()):
        raise ValueError("MXFP4 extension manifest/source/capture provenance mismatch")
    return manifest


@torch.inference_mode()
def worker(capture_root: Path, output: Path, stage: str, layers: tuple[int, ...]):
    manifest = _verify_extension(output, capture_root)
    run, selection, identity, _ = _load_capture_identity(capture_root, verify_model=False)
    if torch.device("npu:0").type == "npu":
        torch.npu.set_device(0)
    for layer in layers:
        if layer not in ATTENTION:
            raise ValueError(f"Layer {layer} is not in the selected Full-Attention set")
        for group in GROUPS:
            args = (capture_root, selection, identity, Path(run["model"]), layer, group)
            if stage == "search":
                replay.search(*args, proxy=PROXY, output_root=output)
            elif stage == "block_forward":
                replay.evaluate(*args, stage, os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "unknown"),
                                output_root=output)
            else:
                raise ValueError(stage)
        print(f"{stage} MXFP4 layer {layer} complete", flush=True)


def _parallel(capture_root: Path, output: Path, layers: tuple[int, ...],
              devices: tuple[int, ...], stage: str):
    processes = []
    for index, card in enumerate(devices):
        assigned = layers[index::len(devices)]
        if not assigned:
            continue
        log = output / "logs" / f"{stage}-npu-{card}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "experiments.qwen38_flexsmooth.three_mapping_mxfp4",
               "--capture-root", str(capture_root), "--output", str(output),
               "--worker", stage, "--layers", *map(str, assigned)]
        with log.open("a") as stream:
            proc = subprocess.Popen(
                cmd, env={**os.environ, "ASCEND_RT_VISIBLE_DEVICES": str(card)},
                stdout=stream, stderr=subprocess.STDOUT,
            )
        processes.append((proc, log))
        print(f"{stage} MXFP4 card={card} layers={assigned} pid={proc.pid}", flush=True)
    failures = [str(log) for proc, log in processes if proc.wait()]
    if failures:
        raise RuntimeError(f"{stage} workers failed; inspect logs: {failures}")


def report(output: Path):
    totals = defaultdict(lambda: [0.0, 0.0, 0])
    for layer in ATTENTION:
        for group in GROUPS:
            path = output / group / "block_forward" / f"layer-{layer:02}.json"
            packet = json.loads(path.read_text())
            for row in packet["rows"]:
                base = (group, row["scope"], row["arm"])
                for dimension, key in (("document", row["document"]),
                                       ("task", row["task"]),
                                       ("layer", layer), ("pooled", "all")):
                    values = totals[(*base, dimension, key)]
                    values[0] += row["error"]
                    values[1] += row["energy"]
                    values[2] += row["count"]
    path = output / "summary.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mapping", "scope", "arm", "group_by", "key",
                         "tokens", "squared_error", "reference_energy", "nrmse"))
        for key, (error, energy, count) in sorted(totals.items()):
            writer.writerow((*key, count, error, energy, (error / energy) ** 0.5))
    return path


def run(args):
    capture_root = args.capture_root.resolve()
    output = args.output.resolve()
    if output == capture_root or capture_root in output.parents:
        raise ValueError("Output must be outside the frozen Capture")
    print(f"Preflight verifying checkpoint and Capture at {capture_root}", flush=True)
    info = preflight(capture_root)
    manifest = _extension_manifest(capture_root, output, info)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "run_manifest.json").exists():
            if not args.resume:
                raise FileExistsError("Output exists; use --resume")
            _verify_extension(output, capture_root)
        else:
            immutable(output / "run_manifest.json", manifest)
        stages = [args.stage] if args.stage else ["search", "block_forward"]
        for stage in stages:
            _parallel(capture_root, output, ATTENTION, tuple(args.devices), stage)
            if stage == "block_forward":
                report(output)
    print(f"MXFP4 extension complete: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True,
                        help="Existing joint three-mapping Capture root; read-only")
    parser.add_argument("--output", type=Path, required=True,
                        help="New, separate MXFP4 output directory")
    parser.add_argument("--devices", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--only-search", dest="stage", action="store_const", const="search")
    modes.add_argument("--only-block-forward", dest="stage", action="store_const", const="block_forward")
    parser.add_argument("--worker", choices=("search", "block_forward"), help=argparse.SUPPRESS)
    parser.add_argument("--layers", type=int, nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        if not args.layers:
            parser.error("worker requires --layers")
        worker(args.capture_root.resolve(), args.output.resolve(), args.worker, tuple(args.layers))
    else:
        if not args.devices or len(set(args.devices)) != len(args.devices):
            parser.error("--devices must be a nonempty list of unique physical NPU IDs")
        run(args)


if __name__ == "__main__":
    main()
