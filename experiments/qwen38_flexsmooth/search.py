"""Qwen candidate search using the historical slab-major P1 evaluator."""

import tempfile
import time
from pathlib import Path

import torch

from experiments.flexsmooth_proxy import benchmark_reuse
from experiments.flexsmooth_proxy.core import Objective, provenance, sync
from .search_input import report_search, verify_calibration
from .storage import file_sha256, tensor_hash


def search_sources():
    return {Path(path).name: file_sha256(path) for path in (__file__, benchmark_reuse.__file__, Path(__file__).with_name("search_input.py"))}


class _DiskBatches:
    """One private directory per candidate. Keys are token-batch start offsets."""

    def __init__(self, directory, device):
        self.directory = Path(directory)
        self.device = device

    def __contains__(self, offset):
        return (self.directory / str(offset)).is_file()

    def __setitem__(self, offset, value):
        torch.save(value.detach().to("cpu").contiguous(), self.directory / str(offset))

    def __getitem__(self, offset):
        value = torch.load(self.directory / str(offset), weights_only=True)
        return value.to(self.device)


class QwenObjective(Objective):
    def __init__(self, *args, cache_on=True, cache_mib=64, scratch=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.cache_on = cache_on
        self.cache_bytes = cache_mib * 1024**2
        self.scratch = scratch

    def assess(self, scale, proxy=None, activation=False):
        # W-only still needs the scaled activation X/S; `activation` only controls QDQ.
        reuse = bool(self.cache_on and proxy)
        options = dict(optimized=reuse, cache_mib=self.cache_bytes / 1024**2,
                       device_reduce=getattr(self, "device_reduce", False))
        if reuse:
            row_bytes = self.x.shape[1] * self.x.element_size()
            if min(len(self.x), self.batch) * row_bytes > self.cache_bytes:
                raise ValueError("One activation batch exceeds --cache-mib; reduce --batch")
            if len(self.x) * row_bytes > self.cache_bytes:
                with tempfile.TemporaryDirectory(dir=self.scratch) as directory:
                    return benchmark_reuse.assess(
                        self, scale, proxy, activation,
                        batch_store=_DiskBatches(directory, self.device), **options,
                    )
        return benchmark_reuse.assess(self, scale, proxy, activation, **options)


def search(cache, args):
    results, hashes = {}, {}
    verified = None
    if cache["schema"] == 2 and set(cache["samples"]) == {"calibration"}:
        import json
        verified = verify_calibration(cache, args.cache, args.dataset_dir)
        (args.output / "input_verification.json").write_text(json.dumps(verified, indent=2))
        print("Integrity check passed. Starting search.", flush=True)
    for name, group in cache["groups"].items():
        print(f"Starting mapping {name}", flush=True)
        sync(args.device)
        start = time.perf_counter()
        weight, x = group["weight"], group["calibration"]
        if cache["schema"] == 1:
            for key in ("weight", "calibration", "validation"):
                if tensor_hash(group[key]) != group["hashes"][key]:
                    raise ValueError(f"{name}: {key} tensor hash mismatch")
        hashes[name] = group["hashes"]
        objective = QwenObjective(
            x, weight, args.device, args.batch, args.rows,
            cache_on=args.activation_cache, cache_mib=args.cache_mib, scratch=args.cache_dir,
        )
        sync(args.device)
        elapsed = time.perf_counter() - start
        runs = []
        for proxy in args.proxies:
            for activation in (False, True):
                label = "W+A" if activation else "W-only"
                print(f"{name} {proxy} {label}: starting 42 candidates", flush=True)
                run = objective.search(proxy, activation)
                runs.append(run)
                print(f"{name} {proxy} {label}: alpha={run['alpha']} beta={run['beta']} loss={run['loss']}", flush=True)
        results[name] = dict(reference_seconds=elapsed, runs=runs)
        del objective, weight, x, group
    if verified is not None:
        report_search(args.output / "search_report.md", results, verified, args)
    return dict(
        schema=1, kind=cache["kind"], hashes=hashes, provenance=provenance(),
        reference_policy="storage-dtype GEMM, CPU FP64 error accumulation, eps=1e-30",
        groups=results,
    )
