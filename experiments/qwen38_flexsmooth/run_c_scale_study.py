"""Orchestrate the frozen-manifest Qwen3.8 C Mapping scale study."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from .mlp_storage import file_sha256


DEFAULT_LAYERS = (3, 11, 19, 27, 35, 43, 51, 59)


def _run(command, *, env=None, log_path=None):
    print("+ " + " ".join(map(str, command)), flush=True)
    if log_path is None:
        subprocess.run(command, check=True, env=env)
        return
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as stream:
        subprocess.run(command, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT)


def _partition(layers, devices):
    result = {device: [] for device in devices}
    for index, layer in enumerate(layers):
        result[devices[index % len(devices)]].append(layer)
    return {device: assigned for device, assigned in result.items() if assigned}


def _worker_env(device):
    env = os.environ.copy()
    env["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    return env


def _run_parallel_workers(workers, log_dir, stage):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    running = []
    for device, command in workers:
        log_path = log_dir / f"npu-{device}.log"
        stream = log_path.open("w", encoding="utf-8")
        process = subprocess.Popen(
            command,
            env=_worker_env(device),
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        running.append((device, process, stream, log_path))
        print(f"[{stage}] started physical NPU {device}, pid={process.pid}", flush=True)
    failures = []
    for device, process, stream, log_path in running:
        returncode = process.wait()
        stream.close()
        if returncode:
            failures.append((device, returncode, str(log_path)))
        else:
            print(f"[{stage}] physical NPU {device} complete", flush=True)
    if failures:
        raise RuntimeError(f"{stage} workers failed: {failures}")


def _run_search(capture, output, layers, devices, batch, rows, cache_mib):
    py = sys.executable
    module = "experiments.qwen38_flexsmooth.mlp_search"
    _run([
        py, "-m", module, "init",
        "--capture", str(capture), "--output", str(output),
        "--mappings", "C", "--batch", str(batch),
        "--rows", str(rows), "--cache-mib", str(cache_mib),
    ])
    workers = []
    for device, assigned in _partition(layers, devices).items():
        command = [
            py, "-m", module, "run",
            "--capture", str(capture), "--output", str(output),
            "--device", "npu:0", "--layers", *map(str, assigned),
            "--mappings", "C", "--batch", str(batch),
            "--rows", str(rows), "--cache-mib", str(cache_mib),
            "--scratch", str(output / "scratch" / f"npu-{device}"),
            "--resume",
        ]
        workers.append((device, command))
    _run_parallel_workers(workers, output / "logs", "Search")
    _run([
        py, "-m", module, "aggregate",
        "--capture", str(capture), "--search-dir", str(output),
        "--output", str(output / "search.pt"),
    ])


def _run_block(capture, search, output, layers, devices, fp32_samples, allow_cross):
    py = sys.executable
    module = "experiments.qwen38_flexsmooth.mlp_block_forward"
    cross_args = ["--allow-cross-capture"] if allow_cross else []
    _run([
        py, "-m", module,
        "--capture", str(capture), "--search", str(search),
        "--output", str(output), "--fp32-samples", str(fp32_samples),
        "--init-only", *cross_args,
    ])
    workers = []
    for device, assigned in _partition(layers, devices).items():
        command = [
            py, "-m", module,
            "--capture", str(capture), "--search", str(search),
            "--output", str(output), "--device", "npu:0",
            "--layers", *map(str, assigned),
            "--fp32-samples", str(fp32_samples),
            "--resume", "--no-aggregate", *cross_args,
        ]
        workers.append((device, command))
    _run_parallel_workers(workers, output / "logs", "BlockForward")
    _run([
        py, "-m", module,
        "--capture", str(capture), "--search", str(search),
        "--output", str(output), "--aggregate-only",
    ])


def _load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _verify_capture(path, fixed_manifest_sha, layers, budget):
    manifest_path = Path(path) / "mlp_capture.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing Capture manifest: {manifest_path}")
    manifest = _load_json(manifest_path)
    if manifest.get("fixed_position_manifest_sha256") != fixed_manifest_sha:
        raise ValueError("Capture was not built from the current frozen token-position manifest")
    if manifest.get("mapping_types") != ["C"]:
        raise ValueError("Expected a C-only Capture")
    if sorted(int(x) for x in manifest.get("layer_records", {})) != sorted(layers):
        raise ValueError("Capture layer set differs from the requested study layers")
    if int(manifest["selection"]["budget"]) != budget:
        raise ValueError("Capture Calibration budget mismatch")
    if int(manifest["validation_selection"]["budget"]) != budget:
        raise ValueError("Capture Validation budget mismatch")
    expected = {task: budget // 4 for task in ("general", "math", "code", "long_text")}
    if manifest["selection"].get("task_counts") != expected:
        raise ValueError("Capture Calibration task counts differ from the frozen manifest")
    if manifest["validation_selection"].get("task_counts") != expected:
        raise ValueError("Capture Validation task counts differ from the frozen manifest")
    prefix_rows = manifest.get("validation_prefix", {}).get("samples", [])
    if len(prefix_rows) != len(manifest.get("validation_selection", {}).get("documents", [])):
        raise ValueError("Capture Validation prefix metadata does not cover every selected window")
    if any(int(row.get("dropped_length", -1)) != 0 for row in prefix_rows):
        raise ValueError("Capture Validation unexpectedly contains truncated windows")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, required=True,
                        help="Frozen dataset root containing prepared/, manifests/ and reports/")
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="New LLMC-compatible normalized dataset directory")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--devices", type=int, nargs="+", required=True,
                        help="Physical Ascend device IDs for Search and Block Forward; supports 1–8 cards")
    parser.add_argument("--capture-device", type=int,
                        help="Physical device for sequential Capture; defaults to the first --devices entry")
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cache-mib", type=int, default=2048)
    parser.add_argument("--fp32-samples", type=int, default=2)
    parser.add_argument("--offload-dir", type=Path)
    parser.add_argument("--max-memory", help="Optional JSON object passed to the Transformers loader")
    parser.add_argument("--skip-capture", action="store_true")
    parser.add_argument("--skip-small-view", action="store_true")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--skip-block-forward", action="store_true")
    args = parser.parse_args()

    if not 1 <= len(args.devices) <= 8 or len(set(args.devices)) != len(args.devices) or any(x < 0 for x in args.devices):
        parser.error("--devices must contain 1–8 unique nonnegative physical device IDs")
    if len(args.layers) != 8 or len(set(args.layers)) != 8 or any(x < 0 or x >= 64 for x in args.layers):
        parser.error("--layers must contain exactly eight distinct Qwen3.8 layer indices in [0, 63]")
    if min(args.batch, args.rows, args.cache_mib) < 1:
        parser.error("batch, rows and cache-mib must be positive")
    if args.fp32_samples < 0:
        parser.error("fp32-samples cannot be negative")
    capture_device = args.devices[0] if args.capture_device is None else args.capture_device
    if capture_device < 0:
        parser.error("capture-device must be a nonnegative physical device ID")
    if args.max_memory is not None:
        try:
            parsed = json.loads(args.max_memory)
            if not isinstance(parsed, dict):
                raise ValueError("expected an object")
        except Exception as error:
            parser.error(f"--max-memory must be a JSON object: {error}")

    py = sys.executable
    dataset_dir = args.dataset_dir.resolve()
    source_dataset = args.source_dataset.resolve()
    if (dataset_dir / "dataset_manifest.json").is_file():
        _run([py, "-m", "experiments.qwen38_flexsmooth.normalize_study_dataset",
              "--output", str(dataset_dir), "--verify"])
    else:
        _run([py, "-m", "experiments.qwen38_flexsmooth.normalize_study_dataset",
              "--source", str(source_dataset), "--output", str(dataset_dir)])
    fixed_path = dataset_dir / "fixed_position_manifest.json"
    fixed = _load_json(fixed_path)
    fixed_sha = fixed.get("manifest_sha256")
    if not fixed_sha:
        raise ValueError("Normalized dataset has no fixed-position manifest checksum")

    root = args.output_root.resolve()
    medium_capture = root / "capture" / "medium"
    small_capture = root / "capture" / "small"
    medium_search = root / "search" / "cal_medium"
    small_search = root / "search" / "cal_small"
    block_root = root / "block_forward"
    layers = list(args.layers)

    if not args.skip_capture:
        offload = args.offload_dir or (root / "offload" / "medium")
        if offload.exists():
            attempt_dir = tempfile.mkdtemp(prefix=f"{offload.name}-", dir=offload.parent)
            offload = Path(attempt_dir) / "weights"
        command = [
            py, "-m", "experiments.qwen38_flexsmooth.mlp_capture",
            "--model-path", str(args.model_path),
            "--dataset-dir", str(dataset_dir),
            "--fixed-position-manifest", str(fixed_path),
            "--output", str(medium_capture),
            "--device", "npu:0", "--device-map", "auto_offload",
            "--offload-dir", str(offload),
            "--tokens", "16384", "--seed", "42",
            "--layers", *map(str, layers),
            "--mappings", "C", "--resume",
        ]
        if args.max_memory:
            command.extend(["--max-memory", args.max_memory])
        _run(command, env=_worker_env(capture_device), log_path=root / "logs" / "capture-medium.log")
    _verify_capture(medium_capture, fixed_sha, layers, 16384)

    if not args.skip_small_view:
        _run([
            py, "-m", "experiments.qwen38_flexsmooth.mlp_capture_view",
            "derive", "--source", str(medium_capture),
            "--output", str(small_capture), "--tokens", "4096",
            "--parent-tokens", "16384",
        ])
    small_manifest = _verify_capture(small_capture, fixed_sha, layers, 4096)
    if small_manifest.get("parent_capture_sha256") != file_sha256(medium_capture / "mlp_capture.json"):
        raise ValueError("Small Capture view is not derived from the current Medium Capture")

    if not args.skip_search:
        _run_search(small_capture, small_search, layers, args.devices,
                    args.batch, args.rows, args.cache_mib)
        _run_search(medium_capture, medium_search, layers, args.devices,
                    args.batch, args.rows, args.cache_mib)
    if not (small_search / "search.pt").is_file() or not (medium_search / "search.pt").is_file():
        if not args.skip_block_forward:
            raise FileNotFoundError("Both Small and Medium Search outputs are required for Block Forward")

    if not args.skip_block_forward:
        pairs = [
            ("cal_small_val_small", small_capture, small_search, False),
            ("cal_small_val_medium", medium_capture, small_search, True),
            ("cal_medium_val_small", small_capture, medium_search, True),
            ("cal_medium_val_medium", medium_capture, medium_search, False),
        ]
        for name, validation_capture, calibration_search, cross in pairs:
            _run_block(
                validation_capture, calibration_search / "search.pt", block_root / name,
                layers, args.devices, args.fp32_samples, cross,
            )

    print(f"C scale study completed under: {root}")


if __name__ == "__main__":
    main()
