"""Paired Cache On timing for two MXFP4 objectives on a balanced real Capture subset."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

GRID_ROWS_PER_TASK = 1024
TASK_TYPES = ("general", "math", "code", "long_text")
OBJECTIVES = (("W-only", False), ("W+A", True))
CANDIDATE_COUNT = 42


def object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def evenly_spaced_indices(total: int, budget: int) -> list[int]:
    if total <= 0 or budget <= 0 or budget > total:
        raise ValueError(f"Invalid selection budget {budget}/{total}")
    return [((2 * k + 1) * total) // (2 * budget) for k in range(budget)]


def operation_counts(tokens: int, output_rows: int, batch: int, rows: int, activation_qdq: bool) -> dict:
    if min(tokens, output_rows, batch, rows) <= 0:
        raise ValueError("All dimensions and tile sizes must be positive")
    r = math.ceil(output_rows / rows)
    t = math.ceil(tokens / batch)
    repeated = r * t
    return {
        "weight_slabs_R": r,
        "activation_batches_T": t,
        "activation_scale_and_device_transfer_calls": t,
        "activation_qdq_calls": t if activation_qdq else 0,
        "weight_scale_transfer_qdq_calls": r,
        "gemm_calls": repeated,
        "output_to_cpu_calls": repeated,
    }


def describe(values: list[float]) -> dict:
    if not values:
        raise ValueError("Cannot summarize an empty timing series")
    return {
        "samples_seconds": values,
        "mean_seconds": statistics.mean(values),
        "std_seconds": statistics.pstdev(values),
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def _load_real_inputs(capture_root: Path, layer: int, rows_per_task: int):
    import torch
    from .mlp_storage import checkpoint_hashes, file_sha256, read_tensors, weight_map, tensor_hash
    from .three_mapping_capture import load_packet, packet_path

    run_path = capture_root / "run_manifest.json"
    selection_path = capture_root / "selection.json"
    if not run_path.is_file() or not selection_path.is_file():
        raise FileNotFoundError("Expected joint-capture run_manifest.json and selection.json")
    run_manifest = json.loads(run_path.read_text())
    selection = json.loads(selection_path.read_text())
    identity = object_hash(run_manifest)
    if run_manifest.get("selection_sha256") != object_hash(selection):
        raise ValueError("Capture selection hash differs from run manifest")
    layer_manifest_path = capture_root / "capture" / f"layer-{layer:02d}" / "manifest.json"
    if not layer_manifest_path.is_file():
        raise FileNotFoundError(f"Missing D Capture for layer {layer}: {layer_manifest_path}")
    layer_manifest = json.loads(layer_manifest_path.read_text())
    if (layer_manifest.get("identity") != identity or layer_manifest.get("layer") != layer
            or layer_manifest.get("selection_sha256") != object_hash(selection)):
        raise ValueError("Layer Capture identity/selection mismatch")

    # The joint Capture records exact source hashes. Refuse to benchmark against
    # a different Search/Cache implementation than the one used to create it.
    from . import search as qwen_search, three_mapping_capture, three_mapping_replay, mlp_storage
    from experiments.flexsmooth_proxy import benchmark_reuse, core as proxy_core
    source_paths = {
        "search.py": Path(qwen_search.__file__),
        "three_mapping_capture.py": Path(three_mapping_capture.__file__),
        "three_mapping_replay.py": Path(three_mapping_replay.__file__),
        "mlp_storage.py": Path(mlp_storage.__file__),
        "proxy/benchmark_reuse.py": Path(benchmark_reuse.__file__),
        "proxy/core.py": Path(proxy_core.__file__),
    }
    recorded_sources = run_manifest.get("code", {})
    for name, source_path in source_paths.items():
        expected = recorded_sources.get(name)
        actual = file_sha256(source_path)
        if expected is None or expected != actual:
            raise ValueError(f"Search benchmark source differs from Capture provenance: {name}")

    windows = selection.get("calibration", {}).get("windows", [])
    counts = selection.get("calibration", {}).get("counts", {})
    if not windows or any(counts.get(task) != 4096 for task in TASK_TYPES):
        raise ValueError("Expected the frozen 16K task-balanced Calibration selection (4K/task)")

    task_chunks: dict[str, list[torch.Tensor]] = {task: [] for task in TASK_TYPES}
    packet_hashes = []
    for index, window in enumerate(windows):
        if window.get("task_type") not in task_chunks:
            raise ValueError(f"Unknown task type in frozen selection: {window.get('task_type')}")
        path = packet_path(capture_root, layer, "calibration", index)
        packet = load_packet(path, identity)
        x = packet.get("d")
        if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16:
            raise ValueError(f"Invalid BF16 D activation in {path}")
        if x.shape[0] != window["count"] or not torch.isfinite(x).all():
            raise ValueError(f"D activation rows/finite check failed in {path}")
        task_chunks[window["task_type"]].append(x.contiguous())
        packet_hashes.append({"path": str(path), "sha256": file_sha256(path), "rows": x.shape[0]})

    selected = []
    for task in TASK_TYPES:
        full = torch.cat(task_chunks[task], dim=0)
        if full.shape[0] != 4096:
            raise ValueError(f"Expected 4096 captured rows for {task}, got {full.shape[0]}")
        idx = torch.tensor(evenly_spaced_indices(full.shape[0], rows_per_task), dtype=torch.long)
        selected.append(full.index_select(0, idx))
    x = torch.cat(selected, dim=0).contiguous()
    if x.shape[0] != rows_per_task * len(TASK_TYPES):
        raise AssertionError("Unexpected selected Calibration size")

    model_dir = Path(run_manifest["model"]).resolve()
    expected_files = run_manifest.get("model_files")
    if not expected_files or checkpoint_hashes(model_dir) != expected_files:
        raise ValueError("BF16 model checkpoint files differ from the Capture provenance")
    mapping, _ = weight_map(model_dir)
    key = f"model.language_model.layers.{layer}.mlp.down_proj.weight"
    tensors = read_tensors(model_dir, mapping, [key])
    w = tensors[key].contiguous()
    if w.dtype != torch.bfloat16 or w.ndim != 2 or w.shape[1] != x.shape[1]:
        raise ValueError(f"D activation / down_proj weight mismatch: x={tuple(x.shape)}, w={tuple(w.shape)}, dtype={w.dtype}")
    if not torch.isfinite(w).all():
        raise ValueError("Nonfinite down_proj weight")
    metadata = {
        "capture_root": str(capture_root.resolve()),
        "capture_run_identity": identity,
        "selection_sha256": object_hash(selection),
        "layer": layer,
        "layer_type": layer_manifest.get("layer_type"),
        "mapping": "D / MLP Up-Down",
        "proxy": "MXFP4",
        "calibration_rows_total": int(x.shape[0]),
        "calibration_rows_per_task": rows_per_task,
        "task_order": list(TASK_TYPES),
        "activation_shape": list(x.shape),
        "activation_dtype": str(x.dtype),
        "activation_sha256": tensor_hash(x),
        "weight_shape": list(w.shape),
        "weight_dtype": str(w.dtype),
        "weight_sha256": tensor_hash(w),
        "model_dir": str(model_dir),
        "capture_packets": packet_hashes,
        "search_source_sha256": {name: file_sha256(path) for name, path in source_paths.items()},
    }
    return x, w, metadata


def _time_search(objective, activation):
    run = objective.search("MXFP4", activation)
    candidates = run["candidates"]
    if len(candidates) != CANDIDATE_COUNT or any(not math.isfinite(c["loss"]) for c in candidates):
        raise ValueError("Expected 42 finite candidate losses from the two-stage Search")
    return dict(search_seconds=run["search_seconds"], candidates=candidates,
                winner={key: run[key] for key in ("alpha", "beta", "loss")},
                selected_raw_loss=run["selected_raw_loss"],
                applied_calibration_loss=run["applied_calibration_loss"])


def _run_benchmark(args):
    import torch
    from .search import QwenObjective
    from experiments.flexsmooth_proxy.core import sync

    if args.device.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(torch.device(args.device))
    torch.set_num_threads(args.threads)
    x, w, metadata = _load_real_inputs(args.capture_root, args.layer, args.rows_per_task)
    payload = x.numel() * x.element_size()
    if payload > args.cache_mib * 1024**2:
        raise ValueError("Selected activations exceed device cache budget")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    objective = QwenObjective(x, w, args.device, args.batch, args.rows, cache_on=True,
                              cache_mib=args.cache_mib, scratch=args.scratch)
    sync(args.device)
    samples = {name: [] for name, _ in OBJECTIVES}
    warmups = {}
    for iteration in range(args.repeats + 1):
        conditions = reversed(OBJECTIVES) if iteration and iteration % 2 == 0 else OBJECTIVES
        for name, activation in conditions:
            label = f"repeat {iteration}/{args.repeats}" if iteration else "warmup"
            print(f"{label} Cache On {name} starting {CANDIDATE_COUNT} candidates", flush=True)
            run = _time_search(objective, activation)
            if iteration:
                samples[name].append(run)
            else:
                warmups[name] = run
            print(f"{label} Cache On {name} completed in {run['search_seconds']:.2f}s", flush=True)

    summaries = {name: describe([row["search_seconds"] for row in runs])
                 for name, runs in samples.items()}
    ratio = summaries["W+A"]["median_seconds"] / summaries["W-only"]["median_seconds"]
    result = dict(schema=3, kind="qwen38-cache-on-objective-timing", metadata=metadata,
                  cache_on=True, cache_mib=args.cache_mib, cache_payload_bytes=payload,
                  device=args.device, batch=args.batch, rows=args.rows, threads=args.threads,
                  torch_version=str(torch.__version__), candidate_policy="production_two_stage_21_alpha_21_beta",
                  candidate_count_per_search=CANDIDATE_COUNT, timed_repeats=args.repeats,
                  warmups=warmups, raw_samples=samples, results=summaries,
                  median_ratio_w_plus_a_over_w_only=ratio,
                  operation_counts_per_candidate={name: operation_counts(
                      len(x), len(w), args.batch, args.rows, active) for name, active in OBJECTIVES})
    (output / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cache", "objective", "candidates", "timed_repeats", "median_search_s", "median_search_s_per_candidate"))
        for name, stats in summaries.items():
            median = stats["median_seconds"]
            writer.writerow(("on", name, CANDIDATE_COUNT, args.repeats, median, median / CANDIDATE_COUNT))
    report = [
        "# Cache On MXFP4 Search timing", "",
        f"D layer {args.layer}, {len(x)} Calibration rows, {CANDIDATE_COUNT} two-stage candidate evaluations per search.",
        f"One warmup and {args.repeats} measured searches per objective.",
        "The search timer covers both stages and device synchronization. The two winner checks run afterward.", "",
        "| Objective | Median search (s) |", "|---|---:|",
        *[f"| {name} | {stats['median_seconds']:.3f} |" for name, stats in summaries.items()],
        "", f"W+A / W-only median time ratio = {ratio:.3f}.", "",
    ]
    (output / "report.md").write_text("\n".join(report))
    print("\n".join(report), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-root", type=Path, required=True, help="Completed three_mapping_experiment output root")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; must not already exist")
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--rows-per-task", type=int, default=GRID_ROWS_PER_TASK, help="Default 1024/task = balanced 4K from the frozen 16K Calibration")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cache-mib", type=int, default=2048, help="Match the final joint A/B/D Search cache budget")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--scratch", type=Path, help="Optional parent directory for QwenObjective disk fallback")
    parser.add_argument("--preflight-only", action="store_true", help="Validate Capture and print tensor geometry without running Search")
    args = parser.parse_args()
    if not 1 <= args.rows_per_task <= 4096 or args.repeats < 2 or min(args.batch, args.rows, args.cache_mib, args.threads) <= 0:
        parser.error("Invalid rows-per-task, repeats, batch, rows, cache budget or threads")
    if args.preflight_only:
        import torch
        x, w, meta = _load_real_inputs(args.capture_root, args.layer, args.rows_per_task)
        payload = x.numel() * x.element_size()
        print(json.dumps({"metadata": meta, "cache_payload_mib": payload / 2**20,
                          "operation_counts": {name: operation_counts(x.shape[0], w.shape[0], args.batch, args.rows, active)
                                               for name, active in OBJECTIVES}}, indent=2))
        return
    _run_benchmark(args)


if __name__ == "__main__":
    main()
