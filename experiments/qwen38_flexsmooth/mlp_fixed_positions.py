"""Consume the frozen per-document token-position manifest for the C scale study."""
from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from typing import Any


TASK_TYPES = ("general", "math", "code", "long_text")


def _sha_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode("utf-8")).hexdigest()


def fixed_position_selection(
    samples: list[dict],
    categories: dict[str, str],
    split_payload: dict,
    *,
    split: str,
) -> tuple[dict, list[dict], list[list[int]]]:
    """Build the existing MLP Capture selection schema from frozen window-local indices.

    `samples` are the prepared, unpadded window records consumed by
    `prepared_splits`. Medium positions are used for this Capture; the exact
    nested Small positions are carried alongside each sample for later view
    derivation. No random sampling occurs here.
    """
    if split not in ("calibration", "validation"):
        raise ValueError(f"Unsupported split: {split}")
    manifest_rows = split_payload.get("samples")
    if not isinstance(manifest_rows, list) or not manifest_rows:
        raise ValueError(f"{split}: fixed-position manifest has no samples")

    by_id: dict[str, dict] = {}
    for row in manifest_rows:
        sample_id = str(row.get("sample_id", ""))
        if not sample_id or sample_id in by_id:
            raise ValueError(f"{split}: missing or duplicate fixed sample_id {sample_id!r}")
        by_id[sample_id] = row

    source_ids = [str(row["sample_id"]) for row in samples]
    if len(source_ids) != len(set(source_ids)):
        raise ValueError(f"{split}: duplicate prepared sample IDs")
    if set(source_ids) != set(by_id):
        missing = sorted(set(source_ids) - set(by_id))[:8]
        extra = sorted(set(by_id) - set(source_ids))[:8]
        raise ValueError(f"{split}: prepared/fixed sample IDs differ; missing={missing}, extra={extra}")

    available = dict.fromkeys(TASK_TYPES, 0)
    task_counts = dict.fromkeys(TASK_TYPES, 0)
    window_counts = dict.fromkeys(TASK_TYPES, 0)
    parent_docs: dict[str, set[str]] = defaultdict(set)
    selected_samples: list[dict] = []
    positions_by_sample: list[list[int]] = []
    selected_global_indices: list[int] = []
    selected_ids: list[str] = []
    selected_per_window: dict[str, int] = {}
    output_offset = 0
    source_cursor = 0

    for source in samples:
        sample_id = str(source["sample_id"])
        source_offset = int(source["offset"])
        source_length = int(source["length"])
        if source_offset != source_cursor or source_length <= 0:
            raise ValueError(f"{split}: prepared sample offsets are not contiguous at {sample_id}")
        source_cursor += source_length

        entry = by_id[sample_id]
        task_type = categories.get(sample_id)
        if task_type not in TASK_TYPES:
            raise ValueError(f"{split}: invalid task category for {sample_id}: {task_type!r}")
        if str(source["token_sha256"]) != str(entry.get("window_token_sha256")):
            raise ValueError(f"{split}: window token hash mismatch for {sample_id}")
        if source_length != int(entry.get("window_length", -1)):
            raise ValueError(f"{split}: window length mismatch for {sample_id}")

        medium = [int(x) for x in entry.get("medium_positions", [])]
        small = [int(x) for x in entry.get("small_positions", [])]
        for label, positions in (("medium", medium), ("small", small)):
            if not positions or positions != sorted(set(positions)):
                raise ValueError(f"{split}: {sample_id} {label} positions must be nonempty, sorted and unique")
            if positions[0] < 0 or positions[-1] >= source_length:
                raise ValueError(f"{split}: {sample_id} {label} position outside the window")
        if not set(small).issubset(medium):
            raise ValueError(f"{split}: Small positions are not nested in Medium for {sample_id}")

        parent_id = str(entry.get("parent_document_id", ""))
        if not parent_id:
            raise ValueError(f"{split}: missing parent_document_id for {sample_id}")
        window_start = int(entry.get("window_start", 0))
        medium_global = [int(x) for x in entry.get("medium_global_positions", [window_start + x for x in medium])]
        small_global = [int(x) for x in entry.get("small_global_positions", [window_start + x for x in small])]
        if medium_global != [window_start + x for x in medium] or small_global != [window_start + x for x in small]:
            raise ValueError(f"{split}: original-document positions disagree with window-local positions for {sample_id}")
        parent_docs[task_type].add(parent_id)
        available[task_type] += source_length
        task_counts[task_type] += len(medium)
        window_counts[task_type] += 1

        row = {
            "sample_id": sample_id,
            "token_sha256": str(source["token_sha256"]),
            "offset": output_offset,
            "length": len(medium),
            "task_type": task_type,
            "source_split": str(entry.get("source_split", split)),
            "source_offset": source_offset,
            "source_length": source_length,
            "selected_positions": medium,
            "small_positions": small,
            "parent_document_id": parent_id,
            "parent_token_sha256": str(entry.get("parent_token_sha256", "")),
            "parent_length": int(entry.get("parent_length", source_length)),
            "window_index": int(entry.get("window_index", 0)),
            "window_start": window_start,
            "window_end": int(entry.get("window_end", source_length)),
            "selected_global_positions": medium_global,
            "small_global_positions": small_global,
            "source_dataset": str(entry.get("source_dataset", "")),
            "source_revision": str(entry.get("source_revision", "")),
            "original_id": str(entry.get("original_id", "")),
            "source_file": str(entry.get("source_file", "")),
            "source_row": int(entry.get("source_row", -1)),
            "source_stratum": str(entry.get("source_stratum", "")),
        }
        if row["window_end"] - row["window_start"] != source_length:
            raise ValueError(f"{split}: invalid window bounds for {sample_id}")
        selected_samples.append(row)
        positions_by_sample.append(medium)
        selected_per_window[sample_id] = len(medium)
        selected_global_indices.extend(source_offset + position for position in medium)
        selected_ids.extend(f"{row['token_sha256']}:{position}" for position in medium)
        output_offset += len(medium)

    expected_budget = int(split_payload.get("medium_budget", -1))
    expected_small_budget = int(split_payload.get("small_budget", -1))
    expected_task_counts = {task: expected_budget // 4 for task in TASK_TYPES}
    if output_offset != expected_budget or task_counts != expected_task_counts:
        raise ValueError(
            f"{split}: Medium budget mismatch: rows={output_offset}, tasks={task_counts}, "
            f"expected={expected_task_counts}"
        )
    small_counts = {
        task: sum(len(row["small_positions"]) for row in selected_samples if row["task_type"] == task)
        for task in TASK_TYPES
    }
    expected_small_counts = {task: expected_small_budget // 4 for task in TASK_TYPES}
    if sum(small_counts.values()) != expected_small_budget or small_counts != expected_small_counts:
        raise ValueError(
            f"{split}: Small budget mismatch: tasks={small_counts}, expected={expected_small_counts}"
        )

    selection = {
        "policy": "frozen_dataset_manifest_exact_positions_v1",
        "split": split,
        "seed": int(split_payload.get("seed", 42)),
        "total_rows": source_cursor,
        "budget": output_offset,
        "budget_policy": "frozen_manifest_exact_v1",
        "requested_budget": expected_budget,
        "effective_budget": expected_budget,
        "available_tokens_per_task": available,
        "selected_tokens_per_document": selected_per_window,
        "tokens_per_task": expected_budget // 4,
        "task_types": list(TASK_TYPES),
        "task_counts": task_counts,
        "document_counts": {task: len(parent_docs[task]) for task in TASK_TYPES},
        "window_counts": window_counts,
        "indices": selected_global_indices,
        "ids": selected_ids,
        "indices_sha256": _sha_json(selected_global_indices),
        "ids_sha256": _sha_json(selected_ids),
        "small_budget": expected_small_budget,
        "small_task_counts": small_counts,
        "documents": [
            {
                "sample_id": row["sample_id"],
                "parent_document_id": row["parent_document_id"],
                "token_sha256": row["token_sha256"],
                "parent_token_sha256": row["parent_token_sha256"],
                "task_type": row["task_type"],
                "source_split": row["source_split"],
                "source_length": row["source_length"],
                "window_index": row["window_index"],
                "window_start": row["window_start"],
                "window_end": row["window_end"],
                "selected_tokens": row["length"],
                "selected_positions": row["selected_positions"],
                "small_positions": row["small_positions"],
                "selected_global_positions": row["selected_global_positions"],
                "small_global_positions": row["small_global_positions"],
                "source_row": row["source_row"],
                "source_stratum": row["source_stratum"],
            }
            for row in selected_samples
        ],
    }
    return selection, selected_samples, positions_by_sample


def fixed_budget_payload(payload, budget):
    """Choose an existing frozen tier, preserving original window order."""
    if budget == payload["medium_budget"]:
        return payload
    if budget != payload["small_budget"]:
        raise ValueError(f"No frozen positions for requested budget {budget}")
    return {
        **payload, "medium_budget": budget,
        "task_medium_counts": payload["task_small_counts"],
        "samples": [dict(row, medium_positions=row["small_positions"],
                         medium_global_positions=row["small_global_positions"])
                    for row in payload["samples"]],
    }
