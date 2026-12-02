"""Evaluate frozen P0 search scales on a separate, matching held-out capture."""
import argparse
import csv
import json
import math
import os
import platform
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import memory, provenance, validate_cache
from experiments.flexsmooth_proxy.run import clean, evaluate
from .capture import capture_source_hashes
from .parallel_search import load_view, sources
from .run import _output_dir, load_capture
from .runner_view import select_rows, split_ids
from .validation_prefix import prefix_view
from .source_compat import compatible_sources
from .storage import file_sha256, object_hash, prepared_splits, tensor_hash

ARMS = {(p, o) for p in ("MXFP8", "MXFP4") for o in ("W-only", "W+A")}
NAMES = {f"model.language_model.layers.{i}.input_layernorm" for i in range(3, 64, 4)}
OUTPUTS = ("evaluation.json", "summary.csv", "candidates.csv", "report.md", "loss_curves.svg")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text())


def check_search(cal, cal_sha, found, run, selection):
    require(found["runner_schema"] == 2 and found["complete"] is True, "Incomplete search")
    require(cal_sha == found["capture_index_sha256"] == run["math"]["capture_sha256"]
            == selection["capture_sha256"], "Original calibration index mismatch")
    require(cal["schema"] == 2 and set(cal["samples"]) == {"calibration"}, "Expected calibration capture")
    require(found["capture_source_sha256"] == cal["capture_source_sha256"], "Capture source mismatch")
    require(found["experiment_manifest"] == cal["experiment_manifest"], "Search experiment mismatch")
    require(found["hashes"] == run["view_hashes"], "Search view hashes differ")
    require(found["search_config"] == run["math"] and
            found["run_id"] == run["run_id"] == object_hash(run["math"]), "Run identity mismatch")
    require(set(selection["splits"]) == {"calibration"} and selection["splits"]["calibration"]["budget"] == 2048,
            "Invalid original selection")
    require(selection["selection_sha256"] == run["math"]["selection_sha256"] ==
            object_hash({k: v for k, v in selection.items() if k != "selection_sha256"}),
            "Original selection fingerprint mismatch")
    require(set(found["groups"]) == set(cal["groups"]) == set(selection["mappings"]) == NAMES,
            "Expected 16 Full Attention mappings")
    for group in found["groups"].values():
        runs = group["runs"]
        require(len(runs) == 4 and {(r["proxy"], r["objective"]) for r in runs} == ARMS
                and all(len(r["candidates"]) == 42 for r in runs), "Invalid arms or candidate count")
    require(found["provenance"] == provenance(), "Numerical/QDQ provenance mismatch")
    old, current = found["search_sources"], sources()
    require(old.keys() == current.keys(), "Search source key mismatch")
    drift = {k: {"search": old[k], "evaluation": current[k]} for k in old if old[k] != current[k]}
    require(drift.keys() <= {"parallel_search.py", "run.py"} or compatible_sources(old, current), "Unexpected search source drift")
    return drift


def validation_selection(cal, val, dataset):
    require(val["schema"] == 2 and set(val["samples"]) == {"validation"}, "Expected validation-only capture")
    require(compatible_sources(val["capture_source_sha256"], capture_source_hashes()), "Validation writer fingerprint mismatch")
    for key in ("experiment_manifest", "model_files", "model_sha256"):
        require(val[key] == cal[key], f"{key} mismatch")
    require(set(val["groups"]) == NAMES, "Incomplete validation mappings")
    (records,), hashes = prepared_splits(dataset, ("validation",))
    require(hashes == val["dataset_hashes"], "Validation dataset hash mismatch")
    prefix = val.get("validation_prefix")
    if prefix is not None:
        cal_docs = {s["token_sha256"] for s in cal["samples"]["calibration"]}
        require(not any(r[1] in cal_docs for r in records), "Source Validation overlaps Calibration")
        records, expected = prefix_view(records, hashes["validation"], prefix.get("max_validation_seq_len"))
        require(prefix == expected, "Validation truncation manifest mismatch")
    rows = val["samples"]["validation"]
    require([(s["sample_id"], s["token_sha256"], s["length"]) for s in rows] ==
            [(sid, digest, len(ids)) for sid, digest, ids in records], "Validation sample order/identity mismatch")
    for key in ("sample_id", "token_sha256"):
        require(not ({s[key] for s in rows} & {s[key] for s in cal["samples"]["calibration"]}),
                "Held-out split overlaps calibration")
    spec = select_rows(split_ids(rows), 2048)
    return dict(policy="systematic_evenly_spaced_v1", splits={"validation": spec})


def composite_groups(cal, val, root, run, original, selected, found):
    spec = selected["splits"]["validation"]
    indices = torch.tensor(spec["indices"], dtype=torch.long)
    groups = {}
    for name in found["groups"]:
        ref = load_view(root, run, name)
        source = val["groups"][name]
        base = cal["groups"][name]
        full, weight = source["validation"], ref["weight"]
        for key in ("consumers", "consumer_rows", "source_weight_offset"):
            require(source[key] == base[key] == ref[key], f"{name}: {key} mismatch")
        consumers = [name.rsplit(".", 1)[0] + ".self_attn." + q + "_proj" for q in "qkv"]
        require(ref["consumers"] == consumers, f"{name}: invalid QKV order")
        require(full.dtype == weight.dtype == source["weight"].dtype == ref["calibration"].dtype ==
                torch.bfloat16, f"{name}: BF16 required")
        require(source["weight"].shape == weight.shape and
                full.shape == (spec["total"], weight.shape[1]) and
                ref["calibration"].shape == (2048, weight.shape[1]), f"{name}: shape mismatch")
        require(tensor_hash(weight) == source["hashes"]["weight"] == base["hashes"]["weight"]
                == found["hashes"][name]["weight"], f"{name}: weight hash mismatch")
        require(ref["calibration_ids"] == original["splits"]["calibration"]["ids"]
                and tensor_hash(ref["calibration"]) == found["hashes"][name]["calibration"],
                f"{name}: original calibration view mismatch")
        for segment in full.split(1024):
            require(torch.isfinite(segment).all(), f"{name}: nonfinite validation data")
        for sample, digest in zip(val["samples"]["validation"], source["sample_sha256"]["validation"], strict=True):
            require(tensor_hash(full.narrow(0, sample["offset"], sample["length"])) == digest,
                    f"{name}: sample checksum mismatch for {sample['sample_id']}")
        for arm in found["groups"][name]["runs"]:
            scale = arm["scale"]
            require(scale.shape == (weight.shape[1],) and torch.isfinite(scale).all() and (scale > 0).all(),
                    f"{name}: invalid search scale")
        group = dict(ref, validation=full.index_select(0, indices), validation_ids=spec["ids"])
        group["hashes"] = {k: tensor_hash(group[k]) for k in ("calibration", "weight", "validation")}
        groups[name] = group
    validate_cache(dict(schema=1, groups=groups))
    return groups


def label_prefix_reports(output, label):
    report = read_json(output / "evaluation.json")
    report["validation_label"] = label
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in ("summary.csv", "candidates.csv"):
        path = output / name
        with path.open(newline="") as stream:
            reader = csv.DictReader(stream)
            fields, rows = reader.fieldnames, list(reader)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[*fields, "validation_label"])
            writer.writeheader()
            writer.writerows(dict(row, validation_label=label) for row in rows)
    path = output / "report.md"
    path.write_text(f"# {label}\n\n" + path.read_text())
    path = output / "loss_curves.svg"
    opening, content = path.read_text().split(">", 1)
    path.write_text(f"{opening}><title>{label}</title>" + content)


def verify_reports(output):
    with (output / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    labels = ARMS | {("No Smooth", "baseline")}
    require(len(rows) == 80 and all({(r["proxy"], r["objective"]) for r in rows if r["mapping"] == n}
                                    == labels for n in NAMES), "Incomplete evaluation summary")
    require(all(math.isfinite(float(r[k])) for r in rows for k in ("W4A4_nmse", "W8A8_nmse")),
            "Nonfinite evaluation NMSE")
    with (output / "candidates.csv").open() as stream:
        require(sum(1 for _ in csv.DictReader(stream)) == 2688, "Incomplete candidate report")


def evaluate_validation(args):
    started = datetime.now(timezone.utc)
    tick = time.monotonic()
    output = args.output.resolve()
    root = args.search.resolve().parent
    for protected in (root, args.cache.resolve().parent, args.validation_cache.resolve().parent,
                      args.dataset_dir.resolve()):
        require(not output.is_relative_to(protected), "Output inside a protected input directory")
    _output_dir(output)
    require(args.search.name == "search.pt" and args.batch > 0 and args.rows > 0, "Invalid evaluation arguments")
    cal = load_capture(args.cache)
    val = load_capture(args.validation_cache)
    found = torch.load(args.search, map_location="cpu", mmap=True, weights_only=True)
    require(clean(found) == read_json(root / "search.json"), "Search PT and JSON differ")
    run = read_json(root / "run_manifest.json")
    original = read_json(root / "selection_manifest.json")
    cal_sha = file_sha256(args.cache)
    drift = check_search(cal, cal_sha, found, run, original)
    selection = validation_selection(cal, val, args.dataset_dir)
    groups = composite_groups(cal, val, root, run, original, selection, found)
    hashes = {n: g["hashes"] for n, g in groups.items()}
    if args.device.startswith("npu"):
        torch.npu.set_device(args.device)
        torch.npu.reset_peak_memory_stats(args.device)
    with warnings.catch_warnings(record=True) as recorded:
        evaluate(dict(cal, groups=groups), dict(found, hashes=hashes), args)
    prefix = val.get("validation_prefix")
    if prefix is not None:
        label_prefix_reports(output, prefix["label"])
    verify_reports(output)
    outputs = {name: file_sha256(output / name) for name in OUTPUTS}
    manifest = dict(
        calibration_sha256=cal_sha, validation_sha256=file_sha256(args.validation_cache),
        search_files={n: file_sha256(root / n) for n in ("search.pt", "search.json", "run_manifest.json",
                                                         "selection_manifest.json")},
        search_provenance=found["provenance"], search_sources=found["search_sources"],
        evaluation_sources=sources(), allowed_drift=drift, validation_sources=val["capture_source_sha256"],
        dataset_hashes=val["dataset_hashes"], model_sha256=val["model_sha256"],
        selection=selection, selection_sha256=object_hash(selection), composite_hashes=hashes,
        device=args.device, visible_devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"), batch=args.batch,
        rows=args.rows, python=platform.python_version(), transformers=version("transformers"),
        torch_npu=version("torch-npu") if args.device.startswith("npu") else None,
        started=started.isoformat(), ended=datetime.now(timezone.utc).isoformat(),
        wall_seconds=time.monotonic()-tick, memory=memory(args.device),
        warnings=[str(w.message) for w in recorded], fallback=None, output_sha256=outputs,
    )
    if prefix is not None:
        manifest["validation_prefix"] = prefix
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    outputs["manifest.json"] = file_sha256(output / "manifest.json")
    (output / "SHA256SUMS").write_text("".join(f"{digest}  {n}\n" for n, digest in outputs.items()))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("cache", "validation-cache", "search", "dataset-dir", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate_validation(args)


if __name__ == "__main__":
    main()
