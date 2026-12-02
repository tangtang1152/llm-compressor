"""Qwen3.8 FlexSmooth capture/search/evaluate entry point.

Capture is architecture-specific. Search and evaluation delegate to the already
validated MXFP4/MXFP8 proxy implementation in experiments.flexsmooth_proxy.
"""

import argparse
import contextlib
import json
import math
import os
import time
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import validate_cache
from experiments.flexsmooth_proxy.run import evaluate, write_json
from .capture import capture, capture_source_hashes, split_records
from .manifest import MANIFEST
from .search import search, search_sources
from .source_compat import compatible_sources
from .storage import LayerShards, file_sha256, object_hash, prepared_splits


def _output_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory must be empty: {path}")


def _capture(args, output: Path):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from llmcompressor.utils import load_context

    from experiments.flexsmooth_proxy.offload import loader_options

    if not args.model_path or not (args.data or args.dataset_dir):
        raise ValueError("capture requires --model-path and --data or --dataset-dir")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "Qwen3.8 capture currently requires one process; do not use torchrun"
        )

    validation_prefix = None
    dataset_hashes = None
    if args.dataset_dir:
        if args.validation_only:
            splits, dataset_hashes = prepared_splits(args.dataset_dir, ("validation",), include_masks=False)
            if args.max_validation_seq_len is not None:
                from .validation_prefix import prefix_view
                records = splits[0]
                longest = max(range(len(records)), key=lambda i: len(records[i][2]))
                retained, validation_prefix = prefix_view(records, dataset_hashes["validation"], args.max_validation_seq_len)
                splits = [[retained[longest]] if args.preflight_only else retained]
        elif args.calibration_only:
            splits, dataset_hashes = prepared_splits(args.dataset_dir, ("calibration",), include_masks=True)
            records = splits[0]
            longest = max(range(len(records)), key=lambda i: len(records[i][2]))
            records.insert(0, records.pop(longest))
        else:
            splits, dataset_hashes = prepared_splits(args.dataset_dir)
        cache_path = output / "cache.json"
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        splits = split_records(args.data, tokenizer, args.seed)
        cache_path = output / "cache.pt"

    offload = args.device_map == "auto_offload"
    if not offload and (args.offload_dir or args.max_memory):
        raise ValueError("--offload-dir/--max-memory require --device-map auto_offload")
    if args.device.startswith("npu"):
        torch.npu.set_device(torch.device(args.device))
    elif args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))

    if args.preflight_only:
        started = time.monotonic()
        torch.npu.synchronize()
        free_before, total = torch.npu.mem_get_info(args.device)
        torch.npu.reset_peak_memory_stats(args.device)
    dtype = getattr(torch, args.dtype)
    loading = (
        loader_options(dtype, args.offload_dir, args.max_memory)
        if offload
        else dict(
            local_files_only=True,
            dtype=dtype,
            device_map="auto",
            attn_implementation="eager",
        )
    )
    # Pass the image-text model class so LLMC's offload hooks patch the correct loader.
    load_context_manager = (
        load_context(model_cls=AutoModelForImageTextToText)
        if offload
        else contextlib.nullcontext()
    )
    with load_context_manager:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_path, **loading
        ).eval()

    layers = tuple(args.layers) if args.layers else None
    cache = capture(
        model,
        splits,
        cache_path,
        dataset_hashes=dataset_hashes,
        calibration_only=args.calibration_only, resume=args.resume,
        validation_only=args.validation_only, validation_prefix=validation_prefix, preflight=args.preflight_only,
        layers=layers,
        tokens=args.tokens,
        context=args.context,
        device=args.device,
        model_path=args.model_path,
        data_path=args.data,
        seed=args.seed,
        sequential=offload,
        loading={
            key: str(value) if isinstance(value, torch.dtype) else value
            for key, value in loading.items()
        },
    )
    if args.preflight_only:
        free_after, _ = torch.npu.mem_get_info(args.device)
        cache.update(physical_npu=os.environ["ASCEND_RT_VISIBLE_DEVICES"], max_validation_seq_len=args.max_validation_seq_len,
                     free_before_bytes=free_before, free_after_bytes=free_after, total_bytes=total,
                     elapsed_seconds=time.monotonic()-started)
        write_json(output / "preflight.json", cache)
        return
    metadata = dict(cache["experiment_manifest"])
    if validation_prefix is not None:
        metadata["validation_prefix"] = validation_prefix
    write_json(output / "manifest.json", metadata)
    if args.calibration_only:
        from .calibration import write_report
        write_report(output, args.dataset_dir, cache)
    print(
        f"Captured {len(cache['groups'])} Qwen full-attention QKV mappings; "
        f"cache={cache_path}",
        flush=True,
    )


# Exact source map in the formal P0 Calibration-only cache.
P0_CALIBRATION_SOURCES = {
    "capture.py": "09fa35c27f885d6017814eba2f5206d39a40a35ebebeb0172ed4072935764154",
    "calibration.py": "52c87164dfebbcc4d0d8a2d7438c441d70400fea51031c088b5d7367786a2c9d",
    "storage.py": "87e407e87555d3a6c4187f023212c9c92884a785818a9ab4d2cdfec5c0d8a050",
    "offload.py": "3536e9068e2761c78fe66b988f806cc52199571dc514c012439df12db0974e20",
    "manifest.py": "1f2dfe704ed315e6cca82b648a8f428233abde56459ae13e74f66e3a6df89fb2",
    "run.py": "7291f5e613ce58e75518a9aa3430f3854fd345875740ff776b28d72990ad61e9",
    "qwen35.py": "9f8e8c25b426d87844152be9212ab6313f8f1b5ecd7ee4233fedb1d27cd43f80",
    "mappings.py": "d718cae178257c029ec36efdce7c02baf63b54a6c613484997748657c8ecb3a5",
    "shared_capture.py": "8f9e2be75d00675d3369208e3d6f31b1bbbc6c830e45287fa74a5fbe1a95ab80",
    "shared_offload.py": "d74b202a263f83e893b6bb7345cf72b6a6e672b820ba15d8599395b07b7f4c98"
}


def load_capture(path):
    if path.suffix == ".json":
        cache = json.loads(path.read_text())
        if cache.get("schema") != 2 or not cache.get("groups"):
            raise ValueError("Expected a Qwen layer-sharded capture index")
        cache["groups"] = LayerShards(path.parent, cache)
    else:
        cache = validate_cache(torch.load(path, weights_only=True, mmap=True, map_location="cpu"))
    if cache.get("experiment_manifest", {}).get("experiment") != MANIFEST["experiment"]:
        raise ValueError("Cache is not a Qwen3.8 FlexSmooth capture")
    sources = cache.get("capture_source_sha256")
    # Exact capture fingerprint of the released P0 schema-1 writer (eae40de2).
    legacy = cache["schema"] == 1 and object_hash(sources) == (
        "98dec2843c0850505445e03fe1fd36d646c3aecbf6faa23b786a0f02f331064e"
    )
    current = capture_source_hashes()
    old_schema2 = cache["schema"] == 2 and sources in (
        P0_CALIBRATION_SOURCES,
        dict(P0_CALIBRATION_SOURCES, **{
            "capture.py": "e3619805ce61b1dc96518bc5b3c07cf12cea94628e523a3dd03749d13347827d",
            "run.py": "6cbe0b520478f5267fd19b13218e81cc29e202a864b9b17137e467ee9bac2664",
        }),
        dict(P0_CALIBRATION_SOURCES, **{"run.py": "939b572a1d5bd7e8dd5749aaf9b2cbad44318f66c31fa1c90bce289846ab3a38"}),
    )
    if not legacy and not old_schema2 and not compatible_sources(sources, current):
        raise ValueError("Qwen capture/mapping source changed; recapture before proceeding")
    return cache


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("capture", "search", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--model-path")
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data")
    data.add_argument("--dataset-dir", type=Path, help="Use complete prepared splits and write layer shards")
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--calibration-only", action="store_true")
    split.add_argument("--validation-only", action="store_true")
    parser.add_argument("--max-validation-seq-len", type=int)
    parser.add_argument("--preflight-only", action="store_true",
                        help="Run the longest capped document with all capture hooks; write only memory results")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--device")
    device_group.add_argument("--devices", nargs="+")
    parser.add_argument("--threads-per-worker", type=int, default=2)
    parser.add_argument("--search-tokens", type=int)
    parser.add_argument("--accept-runtime-change", action="store_true")
    parser.add_argument("--loss-reduction", choices=("cpu_fp64", "device_fp32"),
                        help="Staged search loss reduction; default cpu_fp64")
    parser.add_argument(
        "--device-map", choices=("auto_offload", "auto"), default="auto_offload"
    )
    parser.add_argument("--offload-dir")
    parser.add_argument("--max-memory", type=json.loads)
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16"
    )
    parser.add_argument(
        "--proxies", nargs="+", choices=("MXFP4", "MXFP8"), default=None
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--activation-cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache-mib", type=float, default=64, help="Candidate activation payload budget")
    parser.add_argument("--cache-dir", type=Path, help="Parent directory for candidate spill files")
    args = parser.parse_args()
    if args.max_validation_seq_len is not None and (not args.validation_only or args.max_validation_seq_len < 1):
        parser.error("--max-validation-seq-len requires --validation-only and a positive cap")
    if args.preflight_only and (args.max_validation_seq_len is None or not (args.device or "").startswith("npu")):
        parser.error("--preflight-only requires a capped Validation capture on NPU")
    if args.validation_only and (
        args.stage != "capture" or not args.dataset_dir or args.device_map != "auto_offload"
        or args.resume or args.layers or args.dtype != "bfloat16"
    ):
        parser.error("--validation-only requires a fresh full BF16 capture with --dataset-dir and auto_offload")
    if not math.isfinite(args.cache_mib) or args.cache_mib <= 0:
        parser.error("--cache-mib must be positive and finite")

    if min(args.tokens, args.context, args.batch, args.rows) <= 0:
        parser.error("tokens/context/batch/rows must be positive")
    if args.stage in ("search", "evaluate") and args.cache is None:
        parser.error(f"{args.stage} requires --cache")
    if args.stage == "evaluate" and args.search is None:
        parser.error("evaluate requires --search")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    staged = args.stage == "search" and (args.devices or args.search_tokens is not None or args.resume or args.calibration_only or args.loss_reduction)
    args.proxies = args.proxies or (["MXFP8", "MXFP4"] if staged else ["MXFP8"])
    if staged:
        from .parallel_search import coordinate
        if args.search_tokens is None:
            args.search_tokens = 2048
        coordinate(args, load_capture(args.cache))
        return
    if args.devices or args.search_tokens is not None or args.loss_reduction:
        parser.error("--devices and --search-tokens require staged search")
    args.device = args.device or "cpu"
    if args.resume and not args.calibration_only:
        parser.error("--resume requires --calibration-only")
    if args.calibration_only:
        if args.stage != "capture" or not args.dataset_dir or args.device_map != "auto_offload":
            parser.error("--calibration-only requires capture, --dataset-dir and auto_offload")
        import fcntl
        args.output.mkdir(parents=True, exist_ok=True)
        lock_path = args.output.resolve().with_suffix(".capture.lock")
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not args.resume or not (args.output / "progress.json").is_file():
                _output_dir(args.output)
            _capture(args, args.output)
        finally:
            os.close(fd)
        return
    _output_dir(args.output)

    if args.stage == "capture":
        _capture(args, args.output)
        return

    cache = load_capture(args.cache)

    if args.stage == "search":
        found = search(cache, args)
        if cache["schema"] == 2:
            found["capture_index_sha256"] = file_sha256(args.cache)
        found["search_sources"] = search_sources()
        found["cache_options"] = dict(enabled=args.activation_cache, mib=args.cache_mib)
        found["experiment_manifest"] = cache["experiment_manifest"]
        found["capture_source_sha256"] = cache["capture_source_sha256"]
        found["search_config"] = {
            "device": args.device,
            "batch": args.batch,
            "rows": args.rows,
            "proxies": list(args.proxies),
        }
        torch.save(found, args.output / "search.pt")
        write_json(args.output / "search.json", found)
    else:
        found = torch.load(args.search, map_location="cpu", weights_only=True)
        if found.get("runner_schema") == 2:
            from .parallel_search import evaluate_run
            evaluate_run(cache, found, args)
            return
        if cache["schema"] == 2 and found.get("capture_index_sha256") != file_sha256(args.cache):
            raise ValueError("Search/capture index mismatch")
        if "search_sources" in found and not compatible_sources(found["search_sources"], search_sources()):
            raise ValueError("Qwen search implementation changed since search")
        if found.get("hashes") != {
            name: group["hashes"]
            for name, group in cache["groups"].items()
        }:
            raise ValueError("Search/cache fingerprint mismatch")
        if found.get("capture_source_sha256") != cache["capture_source_sha256"]:
            raise ValueError("Search/capture source provenance mismatch")
        search_config = found.get("search_config", {})
        for key in ("device", "batch", "rows", "proxies"):
            if search_config.get(key) != getattr(args, key):
                raise ValueError(
                    f"Search/evaluation {key} differs; use identical search settings"
                )
        evaluate(cache, found, args)
        write_json(args.output / "manifest.json", cache["experiment_manifest"])


if __name__ == "__main__":
    main()
