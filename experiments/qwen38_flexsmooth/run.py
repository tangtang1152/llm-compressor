"""Qwen3.8 FlexSmooth capture/search/evaluate entry point.

Capture is architecture-specific. Search and evaluation delegate to the already
validated MXFP4/MXFP8 proxy implementation in experiments.flexsmooth_proxy.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import validate_cache
from experiments.flexsmooth_proxy.run import evaluate, search, write_json
from .capture import capture, capture_source_hashes, split_records
from .manifest import MANIFEST


def _output_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError(f"Output directory must be empty: {path}")


def _capture(args, output: Path):
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    from llmcompressor.utils import load_context

    from experiments.flexsmooth_proxy.offload import loader_options

    if not args.model_path or not args.data:
        raise ValueError("capture requires --model-path and --data")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError(
            "Qwen3.8 capture currently requires one process; do not use torchrun"
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    splits = split_records(args.data, tokenizer, args.seed)

    offload = args.device_map == "auto_offload"
    if not offload and (args.offload_dir or args.max_memory):
        raise ValueError("--offload-dir/--max-memory require --device-map auto_offload")
    if args.device.startswith("npu"):
        torch.npu.set_device(torch.device(args.device))
    elif args.device.startswith("cuda"):
        torch.cuda.set_device(torch.device(args.device))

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
        output / "cache.pt",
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
    write_json(output / "manifest.json", cache["experiment_manifest"])
    print(
        f"Captured {len(cache['groups'])} Qwen full-attention QKV mappings; "
        f"cache={output / 'cache.pt'}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("stage", choices=("capture", "search", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--search", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--data")
    parser.add_argument("--layers", nargs="+", type=int)
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--device-map", choices=("auto_offload", "auto"), default="auto_offload"
    )
    parser.add_argument("--offload-dir")
    parser.add_argument("--max-memory", type=json.loads)
    parser.add_argument(
        "--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16"
    )
    parser.add_argument(
        "--proxies", nargs="+", choices=("MXFP4", "MXFP8"), default=["MXFP8"]
    )
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    args = parser.parse_args()

    if min(args.tokens, args.context, args.batch, args.rows) <= 0:
        parser.error("tokens/context/batch/rows must be positive")
    if args.stage in ("search", "evaluate") and args.cache is None:
        parser.error(f"{args.stage} requires --cache")
    if args.stage == "evaluate" and args.search is None:
        parser.error("evaluate requires --search")

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    _output_dir(args.output)

    if args.stage == "capture":
        _capture(args, args.output)
        return

    cache = validate_cache(
        torch.load(args.cache, map_location="cpu", weights_only=True)
    )
    if cache.get("experiment_manifest", {}).get("experiment") != MANIFEST["experiment"]:
        raise ValueError("Cache is not a Qwen3.8 FlexSmooth capture")
    if cache.get("capture_source_sha256") != capture_source_hashes():
        raise ValueError(
            "Qwen capture/mapping source changed; recapture before proceeding"
        )

    if args.stage == "search":
        found = search(cache, args)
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
