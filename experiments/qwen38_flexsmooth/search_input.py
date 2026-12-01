"""Bind the completed calibration-only capture to the slab-major P0 objective."""

import json
from pathlib import Path

import torch

from .storage import file_sha256, prepared_splits, tensor_hash


def verify_calibration(cache, cache_path, dataset_dir):
    root = cache_path.parent
    sums = dict(line.split("  ", 1)[::-1] for line in (root / "SHA256SUMS").read_text().splitlines())
    for name in (cache_path.name, "sample_manifest.json"):
        if file_sha256(root / name) != sums[name]:
            raise ValueError(f"File digest mismatch: {name}")

    samples = cache["samples"]["calibration"]
    manifest = json.loads((root / "sample_manifest.json").read_text())
    if len(samples) != len(manifest):
        raise ValueError("Sample manifest length mismatch")
    for sample, row in zip(samples, manifest):
        original = row["input_record"]
        if (any(row[key] != value for key, value in sample.items())
            or (original["sample_id"], original["input_ids_sha256"], original["num_tokens"])
            != (sample["sample_id"], sample["token_sha256"], sample["length"])):
            raise ValueError(f"Sample manifest mismatch: {sample}")
    if dataset_dir:
        (records,), hashes = prepared_splits(dataset_dir, ("calibration",))
        expected = {(sid, digest, len(ids)) for sid, digest, ids in records}
        actual = {(s["sample_id"], s["token_sha256"], s["length"]) for s in samples}
        if hashes != cache["dataset_hashes"] or actual != expected:
            raise ValueError("Prepared calibration records do not match the capture")

    tokens = sum(s["length"] for s in samples)
    resolved = cache["experiment_manifest"]["resolved"]
    indices = resolved["full_attention_layer_indices"]
    groups = cache["groups"]
    expected_layers = {f"model.language_model.layers.{i}.input_layernorm" for i in indices}
    if len(indices) != 16 or set(groups) != expected_layers:
        raise ValueError("Incomplete P0 Full Attention layer set")

    mappings = {}
    for i in indices:
        name = f"model.language_model.layers.{i}.input_layernorm"
        group = groups[name]
        base = name.rsplit(".", 1)[0]
        consumers = [f"{base}.self_attn.{role}_proj" for role in ("q", "k", "v")]
        if group["consumers"] != consumers or group["consumer_rows"] != [12288, 1024, 1024]:
            raise ValueError(f"{name}: Q/K/V consumer order or row geometry mismatch")
        # LayerShards verifies each complete file before exposing the CPU mmap.
        x, w = group["calibration"], group["weight"]
        if (x.shape != (tokens, 5120) or w.shape != (14336, 5120)
            or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16):
            raise ValueError(f"{name}: P0 shard shape or dtype mismatch")
        for key in ("calibration", "weight"):
            if group["hashes"][key] != sums[f"layers/{i}/{key}.bin"]:
                raise ValueError(f"{name}: {key} checksum manifest mismatch")
        digests = group["sample_sha256"]["calibration"]
        for sample, digest in zip(samples, digests, strict=True):
            offset = sample["offset"]
            if tensor_hash(x.narrow(0, offset, sample["length"])) != digest:
                raise ValueError(f"{name}: bad activation bytes for {sample['sample_id']}")
        mappings[name] = dict(consumers=consumers, consumer_rows=group["consumer_rows"],
                              calibration_shape=list(x.shape), weight_shape=list(w.shape),
                              dtype=str(x.dtype), hashes=group["hashes"], verified_sample_hashes=len(digests))
        print(f"Verified mapping {i}: weight, calibration and {len(samples)} sample digests", flush=True)
    return dict(cache=str(cache_path), cache_sha256=sums[cache_path.name], dataset=cache["dataset_hashes"],
                sample_ids=[s["sample_id"] for s in samples], tokens=tokens, mappings=mappings)


def report_search(path, groups, verified, args):
    lines = [
        "# Qwen3.8 P0 calibration search", "",
        f"Capture SHA256 `{verified['cache_sha256']}`",
        f"\n{len(verified['sample_ids'])} samples, {verified['tokens']} tokens, {len(groups)} mappings.",
        f"\nDevice `{args.device}`, token batch {args.batch}, weight rows {args.rows}, "
        f"P1 activation reuse {args.activation_cache}, cache budget {args.cache_mib} MiB.",
        "\nLoss is calibration NRMSE against the BF16 GEMM reference, accumulated in CPU FP64.",
        "\nThe 21 alpha candidates precede the 21 beta candidates. Finite ties select the "
        "later candidate. The beta stage starts with the best alpha-stage loss.",
        "\nPer-candidate losses, timings and selected scales are in search.json and search.pt.",
        "\n|Layer|Proxy|Objective|Candidates|Alpha|Beta|Search loss|Applied-scale loss|Seconds|",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, group in groups.items():
        for run in group["runs"]:
            lines.append(f"|{name.split('.')[-2]}|{run['proxy']}|{run['objective']}|"
                         f"{len(run['candidates'])}|{run['alpha']}|{run['beta']}|{run['loss']:.8g}|"
                         f"{run['applied_calibration_loss']:.8g}|{run['search_seconds']:.2f}|")
    path.write_text("\n".join(lines) + "\n")
