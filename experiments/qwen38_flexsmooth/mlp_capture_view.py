"""Derive the exact Small capture view from frozen Small positions in a Medium C-only capture."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from .mlp_search import _load_capture
from .mlp_storage import atomic_json, atomic_torch_save, file_sha256, object_hash, tensor_hash


TASK_TYPES = ("general", "math", "code", "long_text")


def _sha_list(values: list) -> str:
    return hashlib.sha256(json.dumps(values, separators=(",", ":")).encode("utf-8")).hexdigest()


def _nested_selection(
    parent_samples: list[dict],
    total_budget: int,
    split: str,
    parent_sha: str,
) -> tuple[dict, list[dict], list[int]]:
    """Select the already-frozen Small positions by indexing the Medium rows."""
    selected_samples = []
    parent_global_indices = []
    source_global_indices = []
    selected_ids = []
    task_counts = dict.fromkeys(TASK_TYPES, 0)
    parent_docs: dict[str, set[str]] = defaultdict(set)
    window_counts = dict.fromkeys(TASK_TYPES, 0)
    output_offset = 0

    for parent in parent_samples:
        sample_id = str(parent["sample_id"])
        task_type = str(parent["task_type"])
        if task_type not in TASK_TYPES:
            raise ValueError(f"{split}/{sample_id}: invalid task type {task_type}")
        medium_positions = [int(x) for x in parent["selected_positions"]]
        small_positions = [int(x) for x in parent.get("small_positions", [])]
        if medium_positions != sorted(set(medium_positions)):
            raise ValueError(f"{split}/{sample_id}: Medium positions are not sorted/unique")
        if small_positions != sorted(set(small_positions)) or not small_positions:
            raise ValueError(f"{split}/{sample_id}: frozen Small positions are empty or invalid")
        if not set(small_positions).issubset(medium_positions):
            raise ValueError(f"{split}/{sample_id}: frozen Small positions are not nested in Medium")
        if int(parent["length"]) != len(medium_positions):
            raise ValueError(f"{split}/{sample_id}: Medium row count differs from its position list")

        medium_row_for_position = {position: index for index, position in enumerate(medium_positions)}
        parent_row_positions = [medium_row_for_position[position] for position in small_positions]
        if len(parent_row_positions) != len(small_positions):
            raise ValueError(f"{split}/{sample_id}: Small-to-Medium row mapping is not one-to-one")

        row = dict(parent)
        row.update(
            offset=output_offset,
            length=len(small_positions),
            selected_positions=small_positions,
            small_positions=small_positions,
            selected_global_positions=list(parent["small_global_positions"]),
            small_global_positions=list(parent["small_global_positions"]),
            parent_row_positions=parent_row_positions,
            parent_capture_offset=int(parent["offset"]),
            parent_capture_length=int(parent["length"]),
        )
        selected_samples.append(row)
        parent_global_indices.extend(int(parent["offset"]) + index for index in parent_row_positions)
        source_global_indices.extend(int(parent["source_offset"]) + position for position in small_positions)
        selected_ids.extend(f"{row['token_sha256']}:{position}" for position in small_positions)
        task_counts[task_type] += len(small_positions)
        window_counts[task_type] += 1
        parent_docs[task_type].add(str(parent.get("parent_document_id", sample_id)))
        output_offset += len(small_positions)

    expected = {task: total_budget // 4 for task in TASK_TYPES}
    if total_budget % 4 or output_offset != total_budget or task_counts != expected:
        raise ValueError(f"{split}: exact Small budget mismatch: {task_counts}, expected {expected}")

    selection = {
        "policy": "frozen_manifest_nested_medium_row_indices_v1",
        "split": split,
        "seed": 42,
        "total_rows": sum(int(row["source_length"]) for row in parent_samples),
        "budget": output_offset,
        "budget_policy": "frozen_manifest_exact_v1",
        "requested_budget": total_budget,
        "effective_budget": total_budget,
        "available_tokens_per_task": {
            task: sum(int(row["source_length"]) for row in parent_samples if row["task_type"] == task)
            for task in TASK_TYPES
        },
        "selected_tokens_per_document": {
            row["sample_id"]: row["length"] for row in selected_samples
        },
        "tokens_per_task": total_budget // 4,
        "task_types": list(TASK_TYPES),
        "task_counts": task_counts,
        "document_counts": {task: len(parent_docs[task]) for task in TASK_TYPES},
        "window_counts": window_counts,
        "indices": source_global_indices,
        "ids": selected_ids,
        "indices_sha256": _sha_list(source_global_indices),
        "parent_row_indices": parent_global_indices,
        "parent_row_indices_sha256": _sha_list(parent_global_indices),
        "ids_sha256": _sha_list(selected_ids),
        "parent_capture_sha256": parent_sha,
        "parent_budget": sum(int(row["length"]) for row in parent_samples),
        "documents": [
            {
                "sample_id": row["sample_id"],
                "parent_document_id": row.get("parent_document_id"),
                "token_sha256": row["token_sha256"],
                "parent_token_sha256": row.get("parent_token_sha256"),
                "task_type": row["task_type"],
                "source_split": row.get("source_split"),
                "source_length": row["source_length"],
                "window_index": row.get("window_index", 0),
                "window_start": row.get("window_start", 0),
                "window_end": row.get("window_end", row["source_length"]),
                "selected_tokens": row["length"],
                "selected_positions": row["selected_positions"],
                "selected_global_positions": row["selected_global_positions"],
                "source_row": row.get("source_row", -1),
                "source_stratum": row.get("source_stratum", ""),
                "parent_row_positions": row["parent_row_positions"],
            }
            for row in selected_samples
        ],
    }
    return selection, selected_samples, parent_global_indices


def derive_small_capture(
    source: Path,
    output: Path,
    *,
    total_budget: int = 4096,
    expected_parent_budget: int = 16384,
):
    source, output = Path(source), Path(output)
    parent, parent_sha = _load_capture(source)
    if set(parent.get("mapping_types", ())) != {"C"}:
        raise ValueError("Small-view derivation requires a C-only Medium capture")
    if parent.get("fixed_position_manifest_sha256") is None:
        raise ValueError("Parent capture is not bound to a frozen token-position manifest")
    if int(parent["selection"]["budget"]) != expected_parent_budget:
        raise ValueError("Parent Calibration budget is not the expected Medium budget")
    if int(parent["validation_selection"]["budget"]) != expected_parent_budget:
        raise ValueError("Parent Validation budget is not the expected Medium budget")

    expected_medium = {task: expected_parent_budget // 4 for task in TASK_TYPES}
    for label in ("selection", "validation_selection"):
        if parent[label].get("task_counts") != expected_medium:
            raise ValueError(f"Parent {label} task counts are not balanced")
        if parent[label].get("small_task_counts") != {task: total_budget // 4 for task in TASK_TYPES}:
            raise ValueError(f"Parent {label} frozen Small task counts are not balanced")

    if (output / "mlp_capture.json").is_file():
        existing, _ = _load_capture(output)
        if (
            existing.get("parent_capture_sha256") != parent_sha
            or int(existing["selection"]["budget"]) != total_budget
            or int(existing["validation_selection"]["budget"]) != total_budget
        ):
            raise ValueError("Existing Small capture was derived from a different parent/config")
        return existing
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Small capture output is nonempty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    first_layer = min(parent["layer_records"], key=lambda value: int(value))
    first_record = parent["layer_records"][first_layer]
    first_packet_path = source / first_record["file"]
    if file_sha256(first_packet_path) != first_record["sha256"]:
        raise ValueError(f"Parent layer shard hash mismatch: {first_packet_path}")
    first_packet = torch.load(first_packet_path, map_location="cpu", weights_only=True)
    parent_calibration_samples = first_packet["calibration_samples"]
    parent_validation_samples = first_packet["validation_samples"]

    cal_selection, cal_samples, cal_indices = _nested_selection(
        parent_calibration_samples, total_budget, "calibration", parent_sha
    )
    val_selection, val_samples, val_indices = _nested_selection(
        parent_validation_samples, total_budget, "validation", parent_sha
    )

    new_layer_records = {}
    for layer_text, record in sorted(parent["layer_records"].items(), key=lambda item: int(item[0])):
        parent_packet_path = source / record["file"]
        if file_sha256(parent_packet_path) != record["sha256"]:
            raise ValueError(f"Parent layer shard hash mismatch: {parent_packet_path}")
        packet = torch.load(parent_packet_path, map_location="cpu", weights_only=True)
        if "calibration_d" in packet:
            raise ValueError("C-only capture unexpectedly contains D activations")
        if packet.get("calibration_samples") != parent_calibration_samples:
            raise ValueError(f"Layer {layer_text}: Calibration sample manifest differs across layers")
        if packet.get("validation_samples") != parent_validation_samples:
            raise ValueError(f"Layer {layer_text}: Validation sample manifest differs across layers")
        cal = packet["calibration_c"]
        val = packet["validation_pre_norm"]
        if cal.shape[0] != expected_parent_budget or val.shape[0] != expected_parent_budget:
            raise ValueError(f"Layer {layer_text}: parent activation row count mismatch")
        if tensor_hash(cal) != packet["hashes"]["calibration_c"]:
            raise ValueError(f"Layer {layer_text}: parent Calibration tensor hash mismatch")
        if tensor_hash(val) != packet["hashes"]["validation_pre_norm"]:
            raise ValueError(f"Layer {layer_text}: parent Validation tensor hash mismatch")

        packet["calibration_c"] = cal.index_select(0, torch.tensor(cal_indices, dtype=torch.long)).contiguous()
        packet["validation_pre_norm"] = val.index_select(0, torch.tensor(val_indices, dtype=torch.long)).contiguous()
        packet["calibration_samples"] = cal_samples
        packet["validation_samples"] = val_samples
        packet["hashes"] = {
            "calibration_c": tensor_hash(packet["calibration_c"]),
            "validation_pre_norm": tensor_hash(packet["validation_pre_norm"]),
        }
        target = output / "layers" / f"layer-{int(layer_text):02d}.pt"
        atomic_torch_save(target, packet)
        new_layer_records[layer_text] = {
            **record,
            "file": str(target.relative_to(output)),
            "sha256": file_sha256(target),
            "hashes": packet["hashes"],
            "calibration_rows": int(packet["calibration_c"].shape[0]),
            "validation_rows": int(packet["validation_pre_norm"].shape[0]),
        }

    manifest = copy.deepcopy(parent)
    manifest.pop("manifest_sha256", None)
    manifest["parent_capture_sha256"] = parent_sha
    manifest["view"] = {
        "kind": "frozen_manifest_nested_token_budget_v1",
        "parent_capture_sha256": parent_sha,
        "fixed_position_manifest_sha256": parent["fixed_position_manifest_sha256"],
        "tokens_per_split": int(total_budget),
        "parent_tokens_per_split": int(expected_parent_budget),
        "calibration_parent_row_indices_sha256": cal_selection["parent_row_indices_sha256"],
        "validation_parent_row_indices_sha256": val_selection["parent_row_indices_sha256"],
        "calibration_source_indices_sha256": cal_selection["indices_sha256"],
        "validation_source_indices_sha256": val_selection["indices_sha256"],
    }
    manifest["selection"] = cal_selection
    manifest["validation_selection"] = val_selection
    manifest["layer_records"] = new_layer_records
    manifest["identity"] = object_hash({
        "parent_identity": parent.get("identity"),
        "parent_capture_sha256": parent_sha,
        "view": manifest["view"],
        "selection": cal_selection,
        "validation_selection": val_selection,
        "layers": sorted(new_layer_records),
    })
    manifest["manifest_sha256"] = object_hash(manifest)
    atomic_json(output / "mlp_capture.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    derive = sub.add_parser("derive")
    derive.add_argument("--source", type=Path, required=True)
    derive.add_argument("--output", type=Path, required=True)
    derive.add_argument("--tokens", type=int, default=4096)
    derive.add_argument("--parent-tokens", type=int, default=16384)
    args = parser.parse_args()
    if args.command == "derive":
        manifest = derive_small_capture(
            args.source, args.output, total_budget=args.tokens,
            expected_parent_budget=args.parent_tokens,
        )
        print(json.dumps({
            "capture": str(args.output),
            "calibration_rows": manifest["selection"]["budget"],
            "validation_rows": manifest["validation_selection"]["budget"],
            "calibration_task_counts": manifest["selection"]["task_counts"],
            "validation_task_counts": manifest["validation_selection"]["task_counts"],
            "layers": sorted(int(x) for x in manifest["layer_records"]),
            "parent_capture_sha256": manifest["parent_capture_sha256"],
            "fixed_position_manifest_sha256": manifest["fixed_position_manifest_sha256"],
            "manifest_sha256": manifest["manifest_sha256"],
        }, indent=2))


if __name__ == "__main__":
    main()
