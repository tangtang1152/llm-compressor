"""Normalize the frozen C-scale dataset and its exact nested token positions.

Input layout:
  prepared/{calibration,validation}.jsonl
  manifests/token_budget_manifest.json
  reports/longtext_windows.csv

The output contains one unpadded sequence per original document window. LongText
windows are forwarded independently exactly as recorded; selected token indices
remain mapped to the original full-document coordinates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


TASK_MAP = {
    "General": "general",
    "Math": "math",
    "Code": "code",
    "LongText": "long_text",
}
EXPECTED_DOCUMENTS = {"General": 78, "Math": 64, "Code": 186, "LongText": 32}
TASK_TYPES = ("general", "math", "code", "long_text")
SMALL_TOTAL = 4096
MEDIUM_TOTAL = 16384
MAX_WINDOW_TOKENS = 12288


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode("utf-8")).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _token_hash(ids: list[int]) -> str:
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected an object")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty prepared split: {path}")
    return rows


def _read_windows(path: Path) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = defaultdict(list)
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            item = {
                "side": row["side"],
                "doc_id": row["doc_id"],
                "window_index": int(row["window"]),
                "start": int(row["start"]),
                "end": int(row["end"]),
                "length": int(row["length"]),
                "medium": int(row["medium"]),
                "small": int(row["small"]),
            }
            if item["side"] not in ("calibration", "validation"):
                raise ValueError(f"Unknown LongText side: {item['side']}")
            result[f"{item['side']}|{item['doc_id']}"].append(item)
    for key in result:
        result[key].sort(key=lambda item: item["window_index"])
    return result


def audit_structure(source: Path) -> dict:
    """Audit the supplied token-budget manifest and LongText window CSV without token data."""
    source = Path(source)
    budget_path = source / "manifests" / "token_budget_manifest.json"
    windows_path = source / "reports" / "longtext_windows.csv"
    budget = _read_json(budget_path)
    windows = _read_windows(windows_path)
    summary = {}
    for side in ("calibration", "validation"):
        docs = budget.get(side)
        if not isinstance(docs, dict) or len(docs) != 360:
            raise ValueError(f"{side}: expected 360 document position records")
        medium_total = small_total = 0
        long_docs = 0
        for doc_id, entry in docs.items():
            medium = [int(x) for x in entry["medium"]]
            small = [int(x) for x in entry["small"]]
            if len(medium) > 128 or len(small) > 32:
                raise ValueError(f"{side}/{doc_id}: per-document token cap exceeded")
            if medium != sorted(set(medium)) or small != sorted(set(small)):
                raise ValueError(f"{side}/{doc_id}: positions must be sorted and unique")
            if not set(small).issubset(medium):
                raise ValueError(f"{side}/{doc_id}: Small is not a subset of Medium")
            medium_total += len(medium)
            small_total += len(small)
            key = f"{side}|{doc_id}"
            if key in windows:
                long_docs += 1
                rows = windows[key]
                cursor = 0
                for expected_index, row in enumerate(rows):
                    if row["window_index"] != expected_index or row["start"] != cursor:
                        raise ValueError(f"{key}: windows are not contiguous and ordered")
                    if row["end"] - row["start"] != row["length"] or row["length"] > MAX_WINDOW_TOKENS:
                        raise ValueError(f"{key}: invalid or oversized window")
                    medium_in = sum(row["start"] <= x < row["end"] for x in medium)
                    small_in = sum(row["start"] <= x < row["end"] for x in small)
                    if medium_in != row["medium"] or small_in != row["small"]:
                        raise ValueError(f"{key}/window-{expected_index}: CSV counts differ from token manifest")
                    cursor = row["end"]
                if cursor <= 0:
                    raise ValueError(f"{key}: empty window coverage")
        if medium_total != MEDIUM_TOTAL or small_total != SMALL_TOTAL:
            raise ValueError(
                f"{side}: expected Small/Medium {SMALL_TOTAL}/{MEDIUM_TOTAL}, "
                f"got {small_total}/{medium_total}"
            )
        side_windows = [rows for key, rows in windows.items() if key.startswith(side + "|")]
        window_count = sum(len(rows) for rows in side_windows)
        window_doc_count = len(side_windows)
        expected_window_count = 49 if side == "calibration" else 50
        if long_docs != 32 or window_doc_count != 32 or window_count != expected_window_count:
            raise ValueError(
                f"{side}: expected 32 LongText docs and {expected_window_count} windows, "
                f"got {long_docs} docs/{window_count} windows"
            )
        summary[side] = {
            "documents": len(docs),
            "small_tokens": small_total,
            "medium_tokens": medium_total,
            "longtext_documents": long_docs,
            "longtext_windows": window_count,
        }
    if set(windows) != {
        f"{side}|{doc_id}"
        for side in ("calibration", "validation")
        for doc_id in budget[side]
        if any(key == f"{side}|{doc_id}" for key in windows)
    }:
        raise ValueError("Unexpected LongText window records")
    return {
        "status": "passed",
        "token_budget_manifest_sha256": _file_hash(budget_path),
        "longtext_windows_sha256": _file_hash(windows_path),
        "sides": summary,
    }


def _positions(entry: dict, field: str, length: int, side: str, doc_id: str) -> list[int]:
    values = [int(x) for x in entry.get(field, [])]
    if not values or values != sorted(set(values)):
        raise ValueError(f"{side}/{doc_id}: {field} must be nonempty, sorted and unique")
    if values[0] < 0 or values[-1] >= length:
        raise ValueError(f"{side}/{doc_id}: {field} contains an out-of-range position")
    return values


def _window_rows(
    side: str,
    row: dict,
    budget_entry: dict,
    windows: dict[str, list[dict]],
) -> list[dict]:
    doc_id = str(row["doc_id"])
    full_ids = row["input_ids"]
    full_length = len(full_ids)
    medium = _positions(budget_entry, "medium", full_length, side, doc_id)
    small = _positions(budget_entry, "small", full_length, side, doc_id)
    if not set(small).issubset(medium):
        raise ValueError(f"{side}/{doc_id}: Small positions are not nested in Medium")
    if len(medium) > 128 or len(small) > 32:
        raise ValueError(f"{side}/{doc_id}: per-document token cap exceeded")

    if row["task"] == "LongText":
        entries = windows.get(f"{side}|{doc_id}")
        if not entries:
            raise ValueError(f"{side}/{doc_id}: missing LongText window records")
    else:
        if f"{side}|{doc_id}" in windows:
            raise ValueError(f"{side}/{doc_id}: non-LongText document unexpectedly has window rows")
        entries = [{
            "window_index": 0, "start": 0, "end": full_length,
            "length": full_length,
            "medium": len(medium), "small": len(small),
        }]

    cursor = 0
    result = []
    for expected_index, window in enumerate(entries):
        start, end = int(window["start"]), int(window["end"])
        if (
            int(window["window_index"]) != expected_index
            or start != cursor
            or end <= start
            or end > full_length
            or end - start != int(window["length"])
            or end - start > MAX_WINDOW_TOKENS
        ):
            raise ValueError(f"{side}/{doc_id}: invalid window {expected_index}: {window}")
        medium_global = [p for p in medium if start <= p < end]
        small_global = [p for p in small if start <= p < end]
        if len(medium_global) != int(window["medium"]) or len(small_global) != int(window["small"]):
            raise ValueError(f"{side}/{doc_id}/window-{expected_index}: window position counts differ")
        if not medium_global or not small_global:
            raise ValueError(f"{side}/{doc_id}/window-{expected_index}: empty selected-position window")
        window_ids = full_ids[start:end]
        sample_id = f"{doc_id}::window-{expected_index:02d}"
        result.append({
            "sample_id": sample_id,
            "parent_document_id": doc_id,
            "original_id": str(row["original_id"]),
            "task_type": TASK_MAP[row["task"]],
            "source_dataset": str(row["repository"]),
            "source_revision": str(row["revision"]),
            "source_split": str(row["split"]),
            "source_file": str(row.get("source_file", "")),
            "source_row": int(row.get("source_row", -1)),
            "source_stratum": str(row.get("stratum", "")),
            "parent_token_sha256": str(row["token_sha256"]),
            "parent_length": full_length,
            "window_index": expected_index,
            "window_start": start,
            "window_end": end,
            "window_length": len(window_ids),
            "window_token_sha256": _token_hash(window_ids),
            "medium_positions": [p - start for p in medium_global],
            "small_positions": [p - start for p in small_global],
            "medium_global_positions": medium_global,
            "small_global_positions": small_global,
            "input_ids": window_ids,
        })
        cursor = end
    if cursor != full_length:
        raise ValueError(f"{side}/{doc_id}: windows do not cover the complete source document")
    if sum(len(item["medium_positions"]) for item in result) != len(medium):
        raise ValueError(f"{side}/{doc_id}: Medium positions lost during window mapping")
    if sum(len(item["small_positions"]) for item in result) != len(small):
        raise ValueError(f"{side}/{doc_id}: Small positions lost during window mapping")
    if row["task"] == "LongText":
        for label, positions in (("Medium", medium), ("Small", small)):
            thirds = {min(2, (3 * position) // full_length) for position in positions}
            if thirds != {0, 1, 2}:
                raise ValueError(f"{side}/{doc_id}: {label} positions do not cover all thirds")
    return result


def _read_source_side(source: Path, side: str) -> list[dict]:
    return _read_jsonl(source / "prepared" / f"{side}.jsonl")


def _write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _normalize_dataset_into(source: Path, output: Path) -> dict:
    source, output = Path(source), Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output must be new or empty; refusing to overwrite: {output}")
    structure = audit_structure(source)
    budget = _read_json(source / "manifests" / "token_budget_manifest.json")
    windows = _read_windows(source / "reports" / "longtext_windows.csv")
    output.mkdir(parents=True, exist_ok=True)
    all_doc_ids: set[str] = set()
    all_window_token_hashes: set[str] = set()
    all_source_hashes = {key: set() for key in ("raw_sha256", "text_sha256", "token_sha256")}
    split_samples: dict[str, list[dict]] = {}
    task_document_counts = {}
    task_medium_counts = {}
    task_small_counts = {}
    tokenized_file_hashes = {}

    for side in ("calibration", "validation"):
        source_rows = _read_source_side(source, side)
        doc_ids = [str(row.get("doc_id", "")) for row in source_rows]
        if any(not value for value in doc_ids) or len(doc_ids) != len(set(doc_ids)):
            raise ValueError(f"{side}: missing or duplicate doc_id in prepared JSONL")
        if set(doc_ids) != set(budget[side]):
            raise ValueError(f"{side}: prepared doc IDs differ from token_budget_manifest")
        if len(source_rows) != 360:
            raise ValueError(f"{side}: expected 360 original documents, got {len(source_rows)}")

        side_samples = []
        task_docs = Counter()
        task_medium = Counter()
        task_small = Counter()
        processed_rows = []
        for source_row in source_rows:
            task = str(source_row.get("task", ""))
            if task not in TASK_MAP:
                raise ValueError(f"{side}/{source_row.get('doc_id')}: unknown task {task!r}")
            ids = source_row.get("input_ids")
            mask = source_row.get("attention_mask")
            if (
                not isinstance(ids, list) or not ids
                or any(type(value) is not int or value < 0 for value in ids)
                or mask != [1] * len(ids)
                or int(source_row.get("num_tokens", -1)) != len(ids)
            ):
                raise ValueError(f"{side}/{source_row.get('doc_id')}: invalid full token sequence/mask")
            full_hash = _token_hash(ids)
            if source_row.get("token_sha256") != full_hash:
                raise ValueError(f"{side}/{source_row.get('doc_id')}: full token SHA256 mismatch")
            doc_id = str(source_row["doc_id"])
            entry = budget[side][doc_id]
            if str(entry.get("original_id")) != str(source_row.get("original_id")):
                raise ValueError(f"{side}/{doc_id}: original_id differs from token budget manifest")
            for field in all_source_hashes:
                value = str(source_row.get(field, ""))
                if not value:
                    raise ValueError(f"{side}/{doc_id}: missing {field}")
                if value in all_source_hashes[field]:
                    raise ValueError(f"Cross-side or within-side duplicate {field}: {value}")
                all_source_hashes[field].add(value)

            task_type = TASK_MAP[task]
            task_docs[task] += 1
            windows_for_doc = _window_rows(side, source_row, entry, windows)
            for window in windows_for_doc:
                sample_id = window["sample_id"]
                if sample_id in all_doc_ids:
                    raise ValueError(f"Duplicate window sample_id: {sample_id}")
                all_doc_ids.add(sample_id)
                if window["window_token_sha256"] in all_window_token_hashes:
                    raise ValueError(f"Cross-side or within-side duplicate tokenized window: {sample_id}")
                all_window_token_hashes.add(window["window_token_sha256"])
                medium_count = len(window["medium_positions"])
                small_count = len(window["small_positions"])
                task_medium[task] += medium_count
                task_small[task] += small_count

                safe_id = hashlib.sha256(sample_id.encode("utf-8")).hexdigest()[:24]
                token_rel = Path("tokenized") / side / f"{safe_id}.json"
                token_record = {
                    "sample_id": sample_id,
                    "num_tokens": window["window_length"],
                    "input_ids": [window["input_ids"]],
                    "attention_mask": [[1] * window["window_length"]],
                }
                token_path = output / token_rel
                token_path.parent.mkdir(parents=True, exist_ok=True)
                token_path.write_text(json.dumps(token_record, separators=(",", ":")), encoding="utf-8")
                tokenized_file_hashes[token_rel.as_posix()] = _file_hash(token_path)

                metadata = {
                    key: value for key, value in window.items()
                    if key not in ("input_ids", "medium_positions", "small_positions",
                                   "medium_global_positions", "small_global_positions")
                }
                processed_rows.append({
                    "sample_id": sample_id,
                    "tokenized_file": token_rel.as_posix(),
                    "num_tokens": window["window_length"],
                    "input_ids_sha256": window["window_token_sha256"],
                    "task_type": task_type,
                    "metadata": metadata,
                })
                side_samples.append({
                    key: value for key, value in window.items() if key != "input_ids"
                })

        if dict(task_docs) != EXPECTED_DOCUMENTS:
            raise ValueError(f"{side}: original document counts differ: {dict(task_docs)}")
        expected_task_budget = {TASK_MAP[task]: MEDIUM_TOTAL // 4 for task in TASK_MAP}
        expected_small_task_budget = {TASK_MAP[task]: SMALL_TOTAL // 4 for task in TASK_MAP}
        if {TASK_MAP[k]: v for k, v in task_medium.items()} != expected_task_budget:
            raise ValueError(f"{side}: per-task Medium counts differ: {dict(task_medium)}")
        if {TASK_MAP[k]: v for k, v in task_small.items()} != expected_small_task_budget:
            raise ValueError(f"{side}: per-task Small counts differ: {dict(task_small)}")

        processed_path = output / "processed" / f"{side}.jsonl"
        _write_jsonl(processed_path, processed_rows)
        split_samples[side] = side_samples
        task_document_counts[side] = {TASK_MAP[k]: v for k, v in task_docs.items()}
        task_medium_counts[side] = {TASK_MAP[k]: v for k, v in task_medium.items()}
        task_small_counts[side] = {TASK_MAP[k]: v for k, v in task_small.items()}

    prepared_sha = {
        side: _file_hash(output / "processed" / f"{side}.jsonl")
        for side in ("calibration", "validation")
    }
    source_files = {
        "token_budget_manifest.json": _file_hash(source / "manifests" / "token_budget_manifest.json"),
        "longtext_windows.csv": _file_hash(source / "reports" / "longtext_windows.csv"),
        "prepare_dataset.py": _file_hash(source / "scripts" / "prepare_dataset.py"),
        "prepared_calibration.jsonl": _file_hash(source / "prepared" / "calibration.jsonl"),
        "prepared_validation.jsonl": _file_hash(source / "prepared" / "validation.jsonl"),
    }

    fixed_manifest = {
        "schema": 1,
        "kind": "qwen38-c-scale-fixed-token-position-manifest",
        "seed": 42,
        "position_index": "zero-based within the original full document input_ids; window-local positions are derived by subtracting window_start",
        "forward_policy": "forward each full document once, except LongText is forwarded as the exact contiguous independent windows in longtext_windows.csv; no cache and no added template",
        "small_is_nested_in_medium": True,
        "prepared_sha256": prepared_sha,
        "source_sha256": source_files,
        "splits": {
            side: {
                "medium_budget": MEDIUM_TOTAL,
                "small_budget": SMALL_TOTAL,
                "task_medium_counts": task_medium_counts[side],
                "task_small_counts": task_small_counts[side],
                "original_document_counts": task_document_counts[side],
                "samples": split_samples[side],
            }
            for side in ("calibration", "validation")
        },
    }
    fixed_manifest_sha = _object_hash(fixed_manifest)
    fixed_manifest["manifest_sha256"] = fixed_manifest_sha
    _write_json(output / "fixed_position_manifest.json", fixed_manifest)

    files = {}
    for path in sorted(p for p in output.rglob("*") if p.is_file()):
        rel = path.relative_to(output).as_posix()
        if rel != "dataset_manifest.json":
            files[rel] = _file_hash(path)
    dataset_manifest = {
        "schema": 1,
        "kind": "qwen38-c-scale-study-normalized-dataset",
        "source_root": str(source.resolve()),
        "source_structure_audit": structure,
        "source_sha256": source_files,
        "processed_sha256": prepared_sha,
        "fixed_position_manifest_sha256": fixed_manifest_sha,
        "original_documents_per_side": 360,
        "forward_windows_per_side": {
            side: len(split_samples[side]) for side in ("calibration", "validation")
        },
        "selected_rows_per_side": {"small": SMALL_TOTAL, "medium": MEDIUM_TOTAL},
        "task_document_counts": task_document_counts,
        "task_medium_counts": task_medium_counts,
        "task_small_counts": task_small_counts,
        "tokenized_file_sha256": tokenized_file_hashes,
        "files": files,
    }
    dataset_manifest["manifest_sha256"] = _object_hash(dataset_manifest)
    _write_json(output / "dataset_manifest.json", dataset_manifest)
    return {
        "dataset_dir": str(output),
        "original_documents_per_side": 360,
        "windows_per_side": dataset_manifest["forward_windows_per_side"],
        "medium_tokens_per_side": MEDIUM_TOTAL,
        "small_tokens_per_side": SMALL_TOTAL,
        "task_medium_counts": task_medium_counts,
        "task_small_counts": task_small_counts,
        "fixed_position_manifest_sha256": fixed_manifest_sha,
        "status": "complete",
    }



def normalize_dataset(source: Path, output: Path) -> dict:
    """Build into a sibling staging directory and publish only after all checks pass."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(f"Output path already exists; refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as temp:
        staging = Path(temp) / "dataset"
        result = _normalize_dataset_into(source, staging)
        staging.rename(output)
    result["dataset_dir"] = str(output)
    return result


def verify_dataset(output: Path) -> dict:
    output = Path(output)
    manifest = _read_json(output / "dataset_manifest.json")
    checksum = manifest.pop("manifest_sha256", None)
    if _object_hash(manifest) != checksum:
        raise ValueError("dataset_manifest.json checksum mismatch")
    manifest["manifest_sha256"] = checksum
    for relative, expected in manifest["files"].items():
        path = output / relative
        if not path.is_file() or _file_hash(path) != expected:
            raise ValueError(f"Normalized dataset file missing or corrupt: {relative}")
    fixed = _read_json(output / "fixed_position_manifest.json")
    fixed_checksum = fixed.pop("manifest_sha256", None)
    if _object_hash(fixed) != fixed_checksum:
        raise ValueError("fixed_position_manifest.json checksum mismatch")
    fixed["manifest_sha256"] = fixed_checksum
    if fixed_checksum != manifest["fixed_position_manifest_sha256"]:
        raise ValueError("Fixed-position manifest hash differs from dataset manifest")
    for side in ("calibration", "validation"):
        path = output / "processed" / f"{side}.jsonl"
        if _file_hash(path) != fixed["prepared_sha256"][side]:
            raise ValueError(f"{side}: processed JSONL differs from fixed-position manifest")
    return {
        "status": "verified",
        "dataset_manifest_sha256": checksum,
        "fixed_position_manifest_sha256": fixed_checksum,
        "files": len(manifest["files"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Root of the frozen dataset-preparation output")
    parser.add_argument("--output", type=Path, help="New LLMC-compatible output directory")
    parser.add_argument("--audit-structure", action="store_true",
                        help="Audit token_budget_manifest.json and longtext_windows.csv without requiring prepared JSONL")
    parser.add_argument("--verify", action="store_true", help="Verify an already normalized output directory")
    args = parser.parse_args()
    if args.audit_structure:
        if args.source is None:
            parser.error("--source is required with --audit-structure")
        result = audit_structure(args.source)
    elif args.verify:
        if args.output is None:
            parser.error("--output is required with --verify")
        result = verify_dataset(args.output)
    else:
        if args.source is None or args.output is None:
            parser.error("--source and --output are required")
        result = normalize_dataset(args.source, args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
