"""Experiment-only repartition of Qwen3.8 MLP C/D Validation documents.

The original prepared Calibration/Validation JSONL files are read-only. A
small, deterministic subset of General and LongText Validation documents is
borrowed into a new C/D-only Calibration view; the remaining Validation
examples stay held out. No tokenized data or source files are rewritten.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .mlp_sampling import (
    TASK_TYPES,
    _metadata_for_row,
    _read_jsonl_rows,
    load_task_categories,
    normalize_task_type,
)
from .mlp_storage import file_sha256, object_hash, read_json, atomic_json

EXPECTED_VALIDATION_COUNTS = {
    "general": 8,
    "math": 8,
    "code": 8,
    "long_text": 8,
}
EXPECTED_EXTRA_COUNTS = {"general": 4, "long_text": 4}
EXPECTED_HOLDOUT_COUNTS = {
    "general": 4,
    "math": 8,
    "code": 8,
    "long_text": 4,
}
EXPECTED_LONG_TEXT_SOURCES = {"longbench_e": 2, "ruler": 2}


def _stable_rank(seed: int, purpose: str, sample_id: str) -> str:
    payload = f"{seed}|{purpose}|{sample_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _long_text_source(row: dict[str, Any]) -> str | None:
    """Identify the LongText corpus from explicit source metadata or sample ID."""
    metadata = _metadata_for_row(row)
    values = [str(row.get("sample_id", ""))]
    values.extend(str(value) for value in metadata.values() if value is not None)
    text = " ".join(values).lower().replace("-", "_").replace(" ", "_")
    if "ruler" in text:
        return "ruler"
    if "longbench" in text:
        return "longbench_e"
    return None


def _load_long_text_source_map(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "validation" in payload:
        payload = payload["validation"]
    if not isinstance(payload, dict):
        raise ValueError("LongText source map must be a JSON object keyed by sample_id")
    result = {}
    for sample_id, value in payload.items():
        if isinstance(value, dict):
            value = value.get("source_type", value.get("source", value.get("dataset")))
        text = str(value).lower().replace("-", "_")
        if "ruler" in text:
            result[str(sample_id)] = "ruler"
        elif "longbench" in text:
            result[str(sample_id)] = "longbench_e"
        else:
            raise ValueError(f"Unknown LongText source for {sample_id}: {value!r}")
    return result


def merge_calibration_labels(
    task_map_path: Path,
    labels_path: Path,
    output_path: Path,
) -> Path:
    """Merge the reviewed 58-document Math/Code candidate labels into a copy.

    The input task map is never modified. IDs must match cal-001..cal-058 and
    source_row exactly; this prevents a silent row-order remap.
    """
    base = json.loads(Path(task_map_path).read_text(encoding="utf-8"))
    labels_payload = json.loads(Path(labels_path).read_text(encoding="utf-8"))
    labels = labels_payload.get("calibration", labels_payload)
    if not isinstance(base, dict) or not isinstance(labels, dict):
        raise ValueError("Task map and calibration labels must be JSON objects")
    base_cal = base.get("calibration")
    if not isinstance(base_cal, dict):
        raise ValueError("Input task map must contain a calibration object")
    if set(base_cal) != set(labels):
        missing = sorted(set(base_cal) - set(labels))
        extra = sorted(set(labels) - set(base_cal))
        raise ValueError(
            "Calibration task-map IDs do not exactly match the candidate labels; "
            f"missing={missing[:8]}, extra={extra[:8]}"
        )

    merged = copy.deepcopy(base)
    merged_cal = merged["calibration"]
    counts = Counter()
    for sample_id, label in labels.items():
        if not isinstance(label, dict):
            raise ValueError(f"Invalid candidate label for {sample_id}")
        match = re.fullmatch(r"cal-(\d{3})", str(sample_id))
        source_row = int(label.get("source_row", -1))
        if match is None or int(match.group(1)) != source_row:
            raise ValueError(
                f"Candidate row mapping is not verified for {sample_id}: source_row={source_row}"
            )
        category = normalize_task_type(label.get("task_type"))
        if category not in ("math", "code"):
            raise ValueError(f"Original Calibration candidate must be Math/Code: {sample_id}={category}")
        existing = merged_cal[sample_id]
        if existing is None:
            existing = {}
        if not isinstance(existing, dict):
            raise ValueError(f"Unexpected Calibration task-map entry for {sample_id}")
        existing_category = normalize_task_type(existing.get("task_type"))
        if existing_category is not None and existing_category != category:
            raise ValueError(
                f"Conflicting Calibration label for {sample_id}: "
                f"existing={existing_category}, candidate={category}"
            )
        existing["task_type"] = category
        existing["classification_source"] = "manual_content_review_candidate"
        existing["classification_source_row"] = source_row
        existing["classification_secondary_domain"] = label.get("secondary_domain")
        existing["classification_rationale"] = label.get("rationale")
        existing["classification_confidence"] = label.get("confidence")
        merged_cal[sample_id] = existing
        counts[category] += 1

    if counts != Counter({"code": 41, "math": 17}):
        raise ValueError(f"Unexpected Calibration category counts: {dict(counts)}")
    # Validation is deliberately preserved byte-semantically at the JSON value level.
    if base.get("validation") != merged.get("validation"):
        raise AssertionError("Merging Calibration labels unexpectedly changed Validation")

    output_path = Path(output_path)
    atomic_json(output_path, merged)
    return output_path


def prepare_validation_repartition(
    dataset_dir: Path,
    task_map_path: Path,
    output_path: Path,
    *,
    seed: int = 42,
    general_calibration_docs: int = 4,
    long_text_calibration_docs_per_source: int = 2,
    long_text_source_map: Path | None = None,
) -> Path:
    """Split Validation into an experimental Calibration supplement and holdout.

    Expected source set: 8 docs per task, with 4 LongBench-E and 4 RULER
    LongText docs. Four General docs and two docs from each LongText source
    are assigned to the C/D-only Calibration supplement.
    """
    dataset_dir = Path(dataset_dir)
    rows = _read_jsonl_rows(dataset_dir, "validation")
    categories, task_map_sha = load_task_categories(dataset_dir, "validation", task_map_path)
    counts = Counter(categories[row["sample_id"]] for row in rows)
    if counts != Counter(EXPECTED_VALIDATION_COUNTS):
        raise ValueError(
            "This experiment expects the existing 32-document Validation split "
            f"to contain 8 documents per task; observed={dict(counts)}"
        )
    if general_calibration_docs != 4 or long_text_calibration_docs_per_source != 2:
        raise ValueError("The frozen split is 4 General + 2 LongBench-E + 2 RULER docs")

    explicit_sources = _load_long_text_source_map(long_text_source_map)
    long_rows = [row for row in rows if categories[row["sample_id"]] == "long_text"]
    source_by_id = {}
    source_groups: dict[str, list[dict]] = defaultdict(list)
    for row in long_rows:
        sample_id = str(row["sample_id"])
        source = explicit_sources.get(sample_id) or _long_text_source(row)
        if source not in ("longbench_e", "ruler"):
            template_path = Path(output_path).with_name(
                Path(output_path).stem + "_longtext_source_map_template.json"
            )
            template = {
                "validation": {
                    str(item["sample_id"]): {
                        "source_type": None,
                        "metadata": _metadata_for_row(item),
                    }
                    for item in long_rows
                }
            }
            atomic_json(template_path, template)
            raise ValueError(
                "Cannot identify LongText source from prepared metadata for "
                f"{sample_id}. Fill {template_path} with longbench_e/ruler labels "
                "and rerun with --long-text-source-map."
            )
        source_by_id[sample_id] = source
        source_groups[source].append(row)
    observed_sources = {key: len(value) for key, value in source_groups.items()}
    if observed_sources != {"longbench_e": 4, "ruler": 4}:
        raise ValueError(
            "Expected four LongBench-E and four RULER LongText docs to preserve "
            f"both sources; observed={observed_sources}"
        )

    general_rows = [row for row in rows if categories[row["sample_id"]] == "general"]
    selected_general = {
        row["sample_id"] for row in sorted(
            general_rows,
            key=lambda row: _stable_rank(seed, "general-calibration", str(row["sample_id"])),
        )[:general_calibration_docs]
    }
    selected_long = set()
    for source, group in sorted(source_groups.items()):
        selected_long.update(
            row["sample_id"] for row in sorted(
                group,
                key=lambda row: _stable_rank(seed, f"{source}-calibration", str(row["sample_id"])),
            )[:long_text_calibration_docs_per_source]
        )
    calibration_extra_ids = [
        str(row["sample_id"]) for row in rows
        if row["sample_id"] in selected_general or row["sample_id"] in selected_long
    ]
    validation_ids = [
        str(row["sample_id"]) for row in rows
        if row["sample_id"] not in selected_general and row["sample_id"] not in selected_long
    ]

    extra_counts = Counter(categories[sample_id] for sample_id in calibration_extra_ids)
    holdout_counts = Counter(categories[sample_id] for sample_id in validation_ids)
    if extra_counts != Counter(EXPECTED_EXTRA_COUNTS):
        raise AssertionError(f"Invalid Calibration supplement counts: {dict(extra_counts)}")
    if holdout_counts != Counter(EXPECTED_HOLDOUT_COUNTS):
        raise AssertionError(f"Invalid held-out Validation counts: {dict(holdout_counts)}")
    extra_source_counts = Counter(source_by_id[sid] for sid in calibration_extra_ids if sid in source_by_id)
    holdout_source_counts = Counter(source_by_id[sid] for sid in validation_ids if sid in source_by_id and categories[sid] == "long_text")
    if extra_source_counts != Counter(EXPECTED_LONG_TEXT_SOURCES):
        raise AssertionError(f"Invalid LongText Calibration source split: {dict(extra_source_counts)}")
    if holdout_source_counts != Counter(EXPECTED_LONG_TEXT_SOURCES):
        raise AssertionError(f"Invalid LongText Validation source split: {dict(holdout_source_counts)}")

    validation_jsonl = dataset_dir / "processed" / "validation.jsonl"
    payload = {
        "schema": 1,
        "kind": "qwen38-mlp-cd-validation-repartition",
        "purpose": "experiment_only_do_not_modify_original_dataset_or_other_mappings",
        "seed": int(seed),
        "validation_dataset_sha256": file_sha256(validation_jsonl),
        "task_map_sha256": task_map_sha,
        "original_validation_sample_ids": [str(row["sample_id"]) for row in rows],
        "long_text_source_by_sample_id": source_by_id,
        "calibration_extra": {
            "sample_ids": calibration_extra_ids,
            "document_counts": dict(extra_counts),
            "long_text_source_counts": dict(extra_source_counts),
            "long_text_source_by_sample_id": {
                sid: source_by_id[sid] for sid in calibration_extra_ids if sid in source_by_id
            },
        },
        "validation": {
            "sample_ids": validation_ids,
            "document_counts": dict(holdout_counts),
            "long_text_source_counts": dict(holdout_source_counts),
        },
        "sampling": {
            "tokens_per_task": 512,
            "total_tokens_per_split": 2048,
            "policy": "task_equal_document_equal_stratified_discrete_v1",
            "full_document_forward": True,
            "persist_only_selected_activation_rows": True,
        },
    }
    payload["manifest_sha256"] = object_hash(payload)
    output_path = Path(output_path)
    atomic_json(output_path, payload)
    return output_path


def build_sample_rows(records: list[tuple], source_split_by_id: dict[str, str] | str) -> list[dict]:
    """Build the contiguous row manifest expected by task_balanced_selection."""
    rows = []
    offset = 0
    for record in records:
        sample_id, token_sha, ids = record[:3]
        source_split = (
            source_split_by_id.get(str(sample_id), "unknown")
            if isinstance(source_split_by_id, dict)
            else source_split_by_id
        )
        length = len(ids)
        if length <= 0:
            raise ValueError(f"Empty source record: {sample_id}")
        rows.append({
            "sample_id": str(sample_id),
            "token_sha256": str(token_sha),
            "offset": offset,
            "length": length,
            "source_split": source_split,
        })
        offset += length
    if not rows:
        raise ValueError("Cannot build sample manifest from an empty record list")
    return rows


def validate_validation_repartition(
    manifest: dict,
    validation_records: list[tuple],
    dataset_dir: Path,
    validation_categories: dict[str, str],
    validation_dataset_sha: str,
    task_map_sha: str | None,
) -> tuple[list[str], list[str]]:
    """Validate the split manifest against current prepared data and task labels."""
    if manifest.get("schema") != 1 or manifest.get("kind") != "qwen38-mlp-cd-validation-repartition":
        raise ValueError("Unsupported experiment-only Validation repartition manifest")
    expected_sha = manifest.get("manifest_sha256")
    unhashed = dict(manifest)
    unhashed.pop("manifest_sha256", None)
    if expected_sha != object_hash(unhashed):
        raise ValueError("Experiment split manifest checksum mismatch")
    if manifest.get("validation_dataset_sha256") != validation_dataset_sha:
        raise ValueError("Experiment split was built from a different Validation dataset")
    if manifest.get("task_map_sha256") != task_map_sha:
        raise ValueError("Experiment split was built from a different task-map file")

    original_ids = [str(row[0]) for row in validation_records]
    if manifest.get("original_validation_sample_ids") != original_ids:
        raise ValueError("Experiment split Validation sample IDs/order differ from current prepared data")
    extra_ids = manifest.get("calibration_extra", {}).get("sample_ids", [])
    holdout_ids = manifest.get("validation", {}).get("sample_ids", [])
    if len(extra_ids) != len(set(extra_ids)) or len(holdout_ids) != len(set(holdout_ids)):
        raise ValueError("Experiment split contains duplicate sample IDs")
    if set(extra_ids) & set(holdout_ids):
        raise ValueError("Calibration supplement overlaps held-out Validation")
    if set(extra_ids) | set(holdout_ids) != set(original_ids):
        raise ValueError("Calibration supplement + held-out Validation do not cover the original split")

    extra_counts = Counter(validation_categories[sid] for sid in extra_ids)
    holdout_counts = Counter(validation_categories[sid] for sid in holdout_ids)
    if extra_counts != Counter(EXPECTED_EXTRA_COUNTS):
        raise ValueError(f"Calibration supplement task counts changed: {dict(extra_counts)}")
    if holdout_counts != Counter(EXPECTED_HOLDOUT_COUNTS):
        raise ValueError(f"Held-out Validation task counts changed: {dict(holdout_counts)}")

    rows = _read_jsonl_rows(Path(dataset_dir), "validation")
    observed_sources = {str(row["sample_id"]): _long_text_source(row) for row in rows}
    source_manifest = manifest.get("long_text_source_by_sample_id", {})
    long_ids = [sid for sid in original_ids if validation_categories[sid] == "long_text"]
    if set(source_manifest) != set(long_ids):
        raise ValueError("LongText source provenance IDs differ from the original Validation set")
    for sample_id, source in source_manifest.items():
        if source not in ("longbench_e", "ruler"):
            raise ValueError(f"Invalid LongText source label for {sample_id}: {source}")
        if observed_sources.get(sample_id) not in (None, source):
            raise ValueError(f"LongText source metadata changed for {sample_id}")
    observed_extra_sources = Counter(source_manifest[sid] for sid in extra_ids if validation_categories[sid] == "long_text")
    observed_holdout_sources = Counter(source_manifest[sid] for sid in holdout_ids if validation_categories[sid] == "long_text")
    if observed_extra_sources != Counter(EXPECTED_LONG_TEXT_SOURCES):
        raise ValueError(f"LongText Calibration source allocation changed: {dict(observed_extra_sources)}")
    if observed_holdout_sources != Counter(EXPECTED_LONG_TEXT_SOURCES):
        raise ValueError(f"LongText Validation source allocation changed: {dict(observed_holdout_sources)}")
    return list(extra_ids), list(holdout_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    merge = sub.add_parser("merge-calibration-labels")
    merge.add_argument("--task-map", type=Path, required=True)
    merge.add_argument("--calibration-labels", type=Path, required=True)
    merge.add_argument("--output", type=Path, required=True)

    split = sub.add_parser("split-validation")
    split.add_argument("--dataset-dir", type=Path, required=True)
    split.add_argument("--task-map", type=Path, required=True)
    split.add_argument("--output", type=Path, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--long-text-source-map", type=Path)

    args = parser.parse_args()
    if args.command == "merge-calibration-labels":
        path = merge_calibration_labels(args.task_map, args.calibration_labels, args.output)
    else:
        path = prepare_validation_repartition(
            args.dataset_dir, args.task_map, args.output,
            seed=args.seed, long_text_source_map=args.long_text_source_map,
        )
    print(f"Wrote experiment-only artifact: {path}")


if __name__ == "__main__":
    main()
