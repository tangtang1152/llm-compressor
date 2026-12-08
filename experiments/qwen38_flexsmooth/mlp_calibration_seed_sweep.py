"""Seed-sweep 4K Calibration views derived from one frozen 16K C-only Capture.

Each seed samples, per prepared window, exactly the same number of Calibration
rows as the frozen Small manifest quota, but chooses those rows from the window's
16K Medium candidates with a seed-specific deterministic hash ranking. This
keeps the document/window composition fixed and varies only Calibration positions.

Validation is the frozen 4K Small subset derived once from the same Medium
Capture and reused identically for every seed. No model forward or NPU Capture
is performed by this module.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import shutil
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path

import torch

from .mlp_search import _load_capture
from .mlp_capture_view import _nested_selection
from .mlp_storage import (
    atomic_json,
    atomic_torch_save,
    file_sha256,
    object_hash,
    tensor_hash,
)
from .run_c_scale_study import DEFAULT_LAYERS, _run_block, _run_search


TASK_TYPES = ("general", "math", "code", "long_text")
DEFAULT_SEEDS = (123, 2026, 3407)
PARENT_BUDGET = 16384
SEED_BUDGET = 4096


def _sha_list(values: list) -> str:
    return hashlib.sha256(
        json.dumps(values, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def _position_rank(seed: int, split: str, sample_id: str, position: int) -> bytes:
    payload = (
        f"qwen38-c-calibration-seed-sweep-v1\\0{seed}\\0{split}\\0{sample_id}\\0{position}"
    ).encode("utf-8")
    return hashlib.sha256(payload).digest()


def _seeded_selection(
    parent_samples: list[dict],
    *,
    seed: int,
    split: str,
    total_budget: int = SEED_BUDGET,
    parent_sha: str,
) -> tuple[dict, list[dict], list[int]]:
    """Choose a seed-specific subset while preserving each window's frozen quota."""
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if split not in ("calibration",):
        raise ValueError("Seed sweep only changes Calibration; Validation must remain fixed")
    if total_budget <= 0 or total_budget % len(TASK_TYPES):
        raise ValueError("total_budget must be positive and divisible by four")
    if not parent_samples:
        raise ValueError("Parent Capture has no Calibration sample metadata")

    selected_samples: list[dict] = []
    parent_row_indices: list[int] = []
    source_global_indices: list[int] = []
    selected_ids: list[str] = []
    frozen_manifest_ids: list[str] = []
    task_counts = dict.fromkeys(TASK_TYPES, 0)
    available_tokens = dict.fromkeys(TASK_TYPES, 0)
    parent_documents: dict[str, set[str]] = defaultdict(set)
    window_counts = dict.fromkeys(TASK_TYPES, 0)
    selected_per_window: dict[str, int] = {}
    output_offset = 0
    expected_parent_offset = 0
    seen_ids: set[str] = set()

    for parent in parent_samples:
        sample_id = str(parent["sample_id"])
        if not sample_id or sample_id in seen_ids:
            raise ValueError(f"Calibration contains a missing/duplicate sample_id: {sample_id!r}")
        seen_ids.add(sample_id)
        task = str(parent.get("task_type", ""))
        if task not in TASK_TYPES:
            raise ValueError(f"{sample_id}: unsupported task_type {task!r}")

        parent_offset = int(parent["offset"])
        parent_length = int(parent["length"])
        if parent_offset != expected_parent_offset or parent_length <= 0:
            raise ValueError(f"{sample_id}: Medium Capture row offsets are not contiguous")
        expected_parent_offset += parent_length

        medium_positions = [int(x) for x in parent["selected_positions"]]
        frozen_small = [int(x) for x in parent.get("small_positions", [])]
        if (
            len(medium_positions) != parent_length
            or medium_positions != sorted(set(medium_positions))
            or not frozen_small
            or frozen_small != sorted(set(frozen_small))
            or not set(frozen_small).issubset(medium_positions)
        ):
            raise ValueError(f"{sample_id}: invalid Medium positions or frozen per-window Small quota")

        quota = len(frozen_small)
        if quota > len(medium_positions):
            raise ValueError(f"{sample_id}: Small quota exceeds Medium candidates")
        # Hash ranking gives a deterministic sample without replacement and
        # does not depend on Python's random.sample implementation/version.
        chosen = sorted(
            sorted(
                medium_positions,
                key=lambda position: (_position_rank(seed, split, sample_id, position), position),
            )[:quota]
        )
        medium_row_for_position = {position: row for row, position in enumerate(medium_positions)}
        local_parent_rows = [medium_row_for_position[position] for position in chosen]
        if len(local_parent_rows) != quota:
            raise ValueError(f"{sample_id}: selected token positions do not map one-to-one to Medium rows")

        window_start = int(parent.get("window_start", 0))
        source_offset = int(parent["source_offset"])
        global_positions = [window_start + position for position in chosen]
        source_indices = [source_offset + position for position in chosen]
        token_sha = str(parent["token_sha256"])
        row = copy.deepcopy(parent)
        row.update(
            offset=output_offset,
            length=quota,
            selected_positions=chosen,
            selected_global_positions=global_positions,
            small_positions=chosen,
            small_global_positions=global_positions,
            frozen_manifest_small_positions=frozen_small,
            frozen_manifest_small_global_positions=list(parent.get("small_global_positions", [])),
            parent_capture_offset=parent_offset,
            parent_capture_length=parent_length,
            parent_row_positions=local_parent_rows,
            calibration_seed=seed,
            selection_policy="seeded_per_window_medium_row_subsample_v1",
        )
        selected_samples.append(row)
        parent_row_indices.extend(parent_offset + index for index in local_parent_rows)
        source_global_indices.extend(source_indices)
        selected_ids.extend(f"{token_sha}:{position}" for position in chosen)
        frozen_manifest_ids.extend(f"{token_sha}:{position}" for position in frozen_small)
        task_counts[task] += quota
        available_tokens[task] += int(parent.get("source_length", parent_length))
        parent_documents[task].add(str(parent.get("parent_document_id", sample_id)))
        window_counts[task] += 1
        selected_per_window[sample_id] = quota
        output_offset += quota

    expected_task_counts = {task: total_budget // 4 for task in TASK_TYPES}
    if output_offset != total_budget or task_counts != expected_task_counts:
        raise ValueError(
            f"{split}: seeded subset is not exactly balanced: {task_counts}, expected {expected_task_counts}"
        )
    if parent_row_indices != sorted(parent_row_indices) or len(parent_row_indices) != len(set(parent_row_indices)):
        raise ValueError("Seeded parent-row indices must be strictly increasing and unique")
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("Seeded Calibration contains duplicate token identities")

    documents = []
    for row in selected_samples:
        documents.append({
            "sample_id": row["sample_id"],
            "parent_document_id": row.get("parent_document_id", row["sample_id"]),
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
            "frozen_manifest_small_positions": row["frozen_manifest_small_positions"],
            "source_row": row.get("source_row", -1),
            "source_stratum": row.get("source_stratum", ""),
            "parent_row_positions": row["parent_row_positions"],
        })

    selection = {
        "policy": "seeded_per_window_medium_row_subsample_v1",
        "split": split,
        "seed": seed,
        "seed_derivation": "sort candidates by sha256(seed, split, sample_id, position), take quota",
        "total_rows": int(sum(int(row.get("source_length", row["length"])) for row in parent_samples)),
        "budget": output_offset,
        "budget_policy": "fixed_per_window_quota_seeded_positions",
        "requested_budget": total_budget,
        "effective_budget": total_budget,
        "available_tokens_per_task": available_tokens,
        "selected_tokens_per_document": selected_per_window,
        "tokens_per_task": total_budget // 4,
        "task_types": list(TASK_TYPES),
        "task_counts": task_counts,
        "document_counts": {task: len(parent_documents[task]) for task in TASK_TYPES},
        "window_counts": window_counts,
        "indices": source_global_indices,
        "ids": selected_ids,
        "indices_sha256": _sha_list(source_global_indices),
        "parent_row_indices": parent_row_indices,
        "parent_row_indices_sha256": _sha_list(parent_row_indices),
        "ids_sha256": _sha_list(selected_ids),
        "frozen_manifest_ids_sha256": _sha_list(frozen_manifest_ids),
        "parent_capture_sha256": parent_sha,
        "parent_budget": expected_parent_offset,
        "frozen_window_quota_sha256": object_hash(selected_per_window),
        "documents": documents,
    }
    return selection, selected_samples, parent_row_indices


def derive_calibration_seed_capture(
    source: Path,
    output: Path,
    *,
    seed: int,
    total_budget: int = SEED_BUDGET,
    expected_parent_budget: int = PARENT_BUDGET,
) -> dict:
    """Create a seeded 4K Calibration / fixed frozen-4K Validation view from Medium Capture."""
    source, output = Path(source), Path(output)
    parent, parent_sha = _load_capture(source)

    if set(parent.get("mapping_types", ())) != {"C"}:
        raise ValueError("Seed sweep requires a C-only Medium Capture")
    if not parent.get("fixed_position_manifest_sha256"):
        raise ValueError("Medium Capture is not bound to the frozen token-position manifest")
    if int(parent.get("selection", {}).get("budget", -1)) != expected_parent_budget:
        raise ValueError("Parent Calibration budget is not 16K")
    if int(parent.get("validation_selection", {}).get("budget", -1)) != expected_parent_budget:
        raise ValueError("Parent Validation budget is not 16K")

    expected_medium = {task: expected_parent_budget // 4 for task in TASK_TYPES}
    expected_small = {task: total_budget // 4 for task in TASK_TYPES}
    if parent["selection"].get("task_counts") != expected_medium:
        raise ValueError("Parent Calibration is not balanced at 4K per task")
    if parent["validation_selection"].get("task_counts") != expected_medium:
        raise ValueError("Parent Validation is not balanced at 4K per task")
    if parent["selection"].get("small_task_counts") != expected_small:
        raise ValueError("Frozen Calibration per-window Small quotas do not sum to 1K per task")
    if parent["validation_selection"].get("small_task_counts") != expected_small:
        raise ValueError("Frozen Validation per-window Small quotas do not sum to 1K per task")
    if total_budget != SEED_BUDGET:
        raise ValueError("This P1 implementation is fixed to 4K Calibration views")

    layers = sorted(int(x) for x in parent.get("layer_records", {}))
    if len(layers) != 8:
        raise ValueError(f"Expected the eight representative layers, got {layers}")

    first_layer = min(parent["layer_records"], key=lambda value: int(value))
    first_record = parent["layer_records"][first_layer]
    first_path = source / first_record["file"]
    if file_sha256(first_path) != first_record["sha256"]:
        raise ValueError(f"Parent layer shard hash mismatch: {first_path}")
    first_packet = torch.load(first_path, map_location="cpu", weights_only=True)
    parent_calibration_samples = first_packet["calibration_samples"]
    parent_validation_samples = first_packet["validation_samples"]
    selection, calibration_samples, parent_row_indices = _seeded_selection(
        parent_calibration_samples,
        seed=seed,
        split="calibration",
        total_budget=total_budget,
        parent_sha=parent_sha,
    )
    validation_selection, validation_samples, validation_row_indices = _nested_selection(
        parent_validation_samples,
        total_budget,
        "validation",
        parent_sha,
    )

    if output.exists():
        manifest_path = output / "mlp_capture.json"
        if manifest_path.is_file():
            existing, _ = _load_capture(output)
            view = existing.get("seed_view", {})
            if (
                existing.get("parent_capture_sha256") != parent_sha
                or int(view.get("seed", -1)) != seed
                or int(existing["selection"]["budget"]) != total_budget
                or int(existing["validation_selection"]["budget"]) != total_budget
                or existing["selection"].get("ids_sha256") != selection["ids_sha256"]
                or existing["validation_selection"].get("ids_sha256") != validation_selection["ids_sha256"]
                or existing["seed_view"].get("validation_selection_sha256") != object_hash(validation_selection)
            ):
                raise ValueError("Existing seed view belongs to a different parent/seed/config")
            for layer_text, record in existing["layer_records"].items():
                shard = output / record["file"]
                if not shard.is_file() or file_sha256(shard) != record["sha256"]:
                    raise ValueError(f"Existing seed-view layer shard is missing/corrupt: {shard}")
            return existing
        if any(output.iterdir()):
            raise FileExistsError(f"Seed-view output is nonempty but has no Capture manifest: {output}")
        output.rmdir()
    if len(parent_validation_samples) != len(parent["validation_selection"].get("documents", [])):
        raise ValueError("Parent Validation sample manifest does not cover every captured window")
    if validation_selection["budget"] != total_budget:
        raise ValueError("Derived Validation Small view does not have the exact 4K budget")
    if validation_selection["task_counts"] != expected_small:
        raise ValueError("Derived Validation Small view is not balanced at 1K per task")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.seed-{seed}.", dir=output.parent))
    try:
        layer_records = {}
        for layer_text, record in sorted(parent["layer_records"].items(), key=lambda item: int(item[0])):
            parent_path = source / record["file"]
            if file_sha256(parent_path) != record["sha256"]:
                raise ValueError(f"Parent layer shard hash mismatch: {parent_path}")
            packet = torch.load(parent_path, map_location="cpu", weights_only=True)
            if packet.get("mapping_types") != ["C"] or "calibration_d" in packet:
                raise ValueError(f"Layer {layer_text}: expected C-only parent packet")
            if packet.get("calibration_samples") != parent_calibration_samples:
                raise ValueError(f"Layer {layer_text}: Calibration sample metadata differs across layers")
            if packet.get("validation_samples") != parent_validation_samples:
                raise ValueError(f"Layer {layer_text}: Validation sample metadata differs across layers")

            calibration = packet["calibration_c"]
            validation = packet["validation_pre_norm"]
            if calibration.shape[0] != expected_parent_budget or validation.shape[0] != expected_parent_budget:
                raise ValueError(f"Layer {layer_text}: parent tensor row count differs from 16K")
            if calibration.dtype != torch.bfloat16 or validation.dtype != torch.bfloat16:
                raise ValueError(f"Layer {layer_text}: parent activations must be BF16")
            if not torch.isfinite(calibration).all() or not torch.isfinite(validation).all():
                raise ValueError(f"Layer {layer_text}: parent activations contain nonfinite values")
            if tensor_hash(calibration) != packet["hashes"]["calibration_c"]:
                raise ValueError(f"Layer {layer_text}: Calibration tensor hash mismatch")
            if tensor_hash(validation) != packet["hashes"]["validation_pre_norm"]:
                raise ValueError(f"Layer {layer_text}: Validation tensor hash mismatch")

            packet["calibration_c"] = calibration.index_select(
                0, torch.tensor(parent_row_indices, dtype=torch.long)
            ).contiguous()
            # Fixed Validation Small view: same frozen positions for every seed.
            packet["validation_pre_norm"] = validation.index_select(
                0, torch.tensor(validation_row_indices, dtype=torch.long)
            ).contiguous()
            packet["calibration_samples"] = calibration_samples
            packet["validation_samples"] = validation_samples
            packet["hashes"] = {
                "calibration_c": tensor_hash(packet["calibration_c"]),
                "validation_pre_norm": tensor_hash(packet["validation_pre_norm"]),
            }
            target = staging / "layers" / f"layer-{int(layer_text):02d}.pt"
            atomic_torch_save(target, packet)
            layer_records[layer_text] = {
                **record,
                "file": str(target.relative_to(staging)),
                "sha256": file_sha256(target),
                "hashes": packet["hashes"],
                "calibration_rows": int(packet["calibration_c"].shape[0]),
                "validation_rows": int(packet["validation_pre_norm"].shape[0]),
            }

        manifest = copy.deepcopy(parent)
        manifest.pop("manifest_sha256", None)
        manifest["parent_capture_sha256"] = parent_sha
        manifest["seed_view"] = {
            "kind": "seeded_calibration_and_frozen_small_validation_view_v2",
            "seed": seed,
            "selection_policy": selection["policy"],
            "parent_capture_sha256": parent_sha,
            "parent_calibration_tokens": expected_parent_budget,
            "seed_calibration_tokens": total_budget,
            "validation_tokens": total_budget,
            "validation_selection_sha256": object_hash(validation_selection),
            "validation_ids_sha256": validation_selection["ids_sha256"],
            "validation_parent_row_indices_sha256": validation_selection["parent_row_indices_sha256"],
            "calibration_selection_sha256": object_hash(selection),
            "calibration_ids_sha256": selection["ids_sha256"],
            "calibration_parent_row_indices_sha256": selection["parent_row_indices_sha256"],
        }
        manifest["selection"] = selection
        # Validation is the same frozen 4K Small subset for every Calibration seed.
        manifest["validation_selection"] = validation_selection
        manifest["layer_records"] = layer_records
        manifest["identity"] = object_hash({
            "parent_identity": parent.get("identity"),
            "parent_capture_sha256": parent_sha,
            "seed_view": manifest["seed_view"],
            "selection": selection,
            "validation_selection": manifest["validation_selection"],
            "layers": sorted(layer_records, key=int),
        })
        manifest["manifest_sha256"] = object_hash(manifest)
        atomic_json(staging / "mlp_capture.json", manifest)
        os.replace(staging, output)
        return manifest
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def _load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read_csv(path: Path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def aggregate_seed_sweep(output_root: Path, seeds: list[int]) -> dict:
    """Aggregate per-seed Block Forward summaries and calibration-token overlap."""
    root = Path(output_root)
    summary_rows, layer_rows, task_rows = [], [], []
    selections = {}
    fixed_validation_selection_sha = None
    fixed_validation_tensor_hashes = None
    for seed in seeds:
        capture_dir = root / "captures" / f"seed_{seed}"
        block_dir = root / "block_forward" / f"seed_{seed}_val_small"
        capture, _ = _load_capture(capture_dir)
        selections[str(seed)] = set(capture["selection"]["ids"])
        current_validation_sha = capture.get("seed_view", {}).get("validation_selection_sha256")
        current_validation_tensor_hashes = {
            str(layer): record.get("hashes", {}).get("validation_pre_norm")
            for layer, record in capture["layer_records"].items()
        }
        if fixed_validation_selection_sha is None:
            fixed_validation_selection_sha = current_validation_sha
            fixed_validation_tensor_hashes = current_validation_tensor_hashes
        elif (
            current_validation_sha != fixed_validation_selection_sha
            or current_validation_tensor_hashes != fixed_validation_tensor_hashes
        ):
            raise ValueError(f"Seed {seed}: Validation selection/tensor hashes differ across seeds")
        for row in _read_csv(block_dir / "mlp_summary.csv"):
            summary_rows.append({"seed": seed, **row})
        for row in _read_csv(block_dir / "mlp_per_layer.csv"):
            layer_rows.append({"seed": seed, **row})
        for row in _read_csv(block_dir / "mlp_task_summary.csv"):
            task_rows.append({"seed": seed, **row})

    overlap_rows = []
    first_capture, _ = _load_capture(root / "captures" / f"seed_{seeds[0]}")
    baseline_ids = set()
    for document in first_capture["selection"]["documents"]:
        token_sha = str(document["token_sha256"])
        baseline_ids.update(
            f"{token_sha}:{int(position)}"
            for position in document["frozen_manifest_small_positions"]
        )
    if len(baseline_ids) != SEED_BUDGET:
        raise ValueError(f"Frozen-manifest Small baseline has {len(baseline_ids)} unique tokens, expected {SEED_BUDGET}")
    for seed in seeds:
        chosen = selections[str(seed)]
        shared = len(baseline_ids & chosen)
        union = len(baseline_ids | chosen)
        overlap_rows.append({
            "seed_a": "frozen_manifest_baseline",
            "seed_b": seed,
            "shared_tokens": shared,
            "total_tokens_per_seed": len(chosen),
            "overlap_fraction_of_one_seed": shared / max(1, len(chosen)),
            "jaccard": shared / max(1, union),
        })
    for index, seed_a in enumerate(seeds):
        for seed_b in seeds[index + 1:]:
            a, b = selections[str(seed_a)], selections[str(seed_b)]
            shared = len(a & b)
            union = len(a | b)
            overlap_rows.append({
                "seed_a": seed_a,
                "seed_b": seed_b,
                "shared_tokens": shared,
                "total_tokens_per_seed": len(a),
                "overlap_fraction_of_one_seed": shared / max(1, len(a)),
                "jaccard": shared / max(1, union),
            })

    _write_csv(root / "seed_sweep_summary.csv", summary_rows)
    _write_csv(root / "seed_sweep_per_layer.csv", layer_rows)
    _write_csv(root / "seed_sweep_task_summary.csv", task_rows)
    _write_csv(root / "seed_sweep_selection_overlap.csv", overlap_rows)

    # Explicitly expose the W+A minus W-only comparison for each seed.
    objective_rows = []
    by_seed_mode = defaultdict(dict)
    for row in summary_rows:
        by_seed_mode[int(row["seed"])][str(row["mode"])] = float(row["pooled_nrmse"])
    for seed in seeds:
        values = by_seed_mode[int(seed)]
        if "C/W-only" not in values or "C/W+A" not in values:
            raise ValueError(f"Seed {seed}: Block Forward summary lacks C/W-only or C/W+A")
        objective_rows.append({
            "seed": seed,
            "w_only_pooled_nrmse": values["C/W-only"],
            "w_plus_a_pooled_nrmse": values["C/W+A"],
            "w_plus_a_minus_w_only": values["C/W+A"] - values["C/W-only"],
            "w_plus_a_better": values["C/W+A"] < values["C/W-only"],
        })
    _write_csv(root / "seed_sweep_objective_comparison.csv", objective_rows)

    by_mode: dict[str, list[float]] = defaultdict(list)
    for row in summary_rows:
        by_mode[row["mode"]].append(float(row["pooled_nrmse"]))
    stats = {}
    for mode, values in by_mode.items():
        stats[mode] = {
            "mean_pooled_nrmse": statistics.mean(values),
            "population_std_pooled_nrmse": statistics.pstdev(values) if len(values) > 1 else 0.0,
            "min_pooled_nrmse": min(values),
            "max_pooled_nrmse": max(values),
            "seed_count": len(values),
        }

    manifest = {
        "schema": 1,
        "kind": "qwen38-c-calibration-seed-sweep",
        "seeds": list(seeds),
        "seed_count": len(seeds),
        "fixed_validation_budget": SEED_BUDGET,
        "fixed_validation_selection_sha256": fixed_validation_selection_sha,
        "fixed_validation_tensor_hashes": fixed_validation_tensor_hashes,
        "capture_views": {
            str(seed): {
                "capture_manifest_sha256": file_sha256(root / "captures" / f"seed_{seed}" / "mlp_capture.json"),
                "calibration_ids_sha256": _load_json(root / "captures" / f"seed_{seed}" / "mlp_capture.json")["selection"]["ids_sha256"],
                "validation_selection_sha256": _load_json(root / "captures" / f"seed_{seed}" / "mlp_capture.json")["seed_view"]["validation_selection_sha256"],
            }
            for seed in seeds
        },
        "summary_statistics": stats,
        "selection_overlap_csv": "seed_sweep_selection_overlap.csv",
        "summary_csv": "seed_sweep_summary.csv",
        "per_layer_csv": "seed_sweep_per_layer.csv",
        "task_summary_csv": "seed_sweep_task_summary.csv",
        "objective_comparison_csv": "seed_sweep_objective_comparison.csv",
    }
    atomic_json(root / "seed_sweep_manifest.json", manifest)

    lines = [
        "# Qwen3.8 C Mapping — 4K Calibration Seed Sweep",
        "",
        f"Seeds: {list(seeds)}",
        "Each run uses 4,096 Calibration rows (1,024 per task) and the same frozen 4,096-row Validation Small subset (1,024 per task).",
        "Per-window quotas are held fixed to the frozen Small manifest; only positions sampled from the Medium candidates vary by seed.",
        "",
        "|Mode|Mean pooled NRMSE|Population std|Min|Max|",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, item in sorted(stats.items()):
        lines.append(
            f"|{mode}|{item['mean_pooled_nrmse']:.8g}|{item['population_std_pooled_nrmse']:.8g}|"
            f"{item['min_pooled_nrmse']:.8g}|{item['max_pooled_nrmse']:.8g}|"
        )
    lines.extend([
        "",
        "## W+A versus W-only by seed",
        "",
        "|Seed|W-only pooled NRMSE|W+A pooled NRMSE|W+A - W-only|Winner|",
        "|---:|---:|---:|---:|---|",
    ])
    for row in objective_rows:
        lines.append(
            f"|{row['seed']}|{row['w_only_pooled_nrmse']:.8g}|{row['w_plus_a_pooled_nrmse']:.8g}|"
            f"{row['w_plus_a_minus_w_only']:+.8g}|{'W+A' if row['w_plus_a_better'] else 'W-only'}|"
        )
    lines.extend([
        "",
        "## Pairwise Calibration token overlap",
        "",
        "|Subset A|Subset B|Shared tokens|Overlap / one seed|Jaccard|",
        "|---:|---:|---:|---:|---:|",
    ])
    for row in overlap_rows:
        lines.append(
            f"|{row['seed_a']}|{row['seed_b']}|{row['shared_tokens']}|"
            f"{row['overlap_fraction_of_one_seed']:.4f}|{row['jaccard']:.4f}|"
        )
    lines.extend([
        "",
        "## Interpretation guardrails",
        "",
        "- Lower NRMSE is better.",
        "- Cross-seed spread measures sensitivity to which 4K token positions were selected under the same per-window document quotas.",
        "- Validation is fixed at the frozen 4K Small subset; do not interpret these runs as Validation-size experiments.",
        "- This sweep does not vary the set of documents/windows or their per-window quotas.",
    ])
    (root / "seed_sweep_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest


def run_seed_sweep(
    medium_capture: Path,
    output_root: Path,
    *,
    seeds: list[int] = list(DEFAULT_SEEDS),
    devices: list[int],
    layers: list[int] = list(DEFAULT_LAYERS),
    batch: int = 128,
    rows: int = 256,
    cache_mib: int = 2048,
    fp32_samples: int = 2,
    only_derive: bool = False,
    skip_search: bool = False,
    skip_block_forward: bool = False,
):
    medium_capture = Path(medium_capture).resolve()
    root = Path(output_root).resolve()
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least one unique seed")
    if len(devices) < 1 or len(devices) > 8 or len(set(devices)) != len(devices) or any(x < 0 for x in devices):
        raise ValueError("devices must contain 1–8 unique nonnegative physical NPU IDs")
    if len(layers) != 8 or len(set(layers)) != 8 or any(x < 0 or x >= 64 for x in layers):
        raise ValueError("layers must contain exactly eight distinct Qwen3.8 layer indices")
    if min(batch, rows, cache_mib) < 1 or fp32_samples < 0:
        raise ValueError("batch, rows and cache_mib must be positive; fp32_samples cannot be negative")

    parent, parent_sha = _load_capture(medium_capture)
    parent_layers = sorted(int(x) for x in parent.get("layer_records", {}))
    if parent_layers != sorted(layers):
        raise ValueError(f"Medium Capture layers {parent_layers} differ from requested layers {sorted(layers)}")
    if parent.get("mapping_types") != ["C"]:
        raise ValueError("P1 seed sweep requires the existing C-only Medium Capture")
    if parent["selection"].get("budget") != PARENT_BUDGET or parent["validation_selection"].get("budget") != PARENT_BUDGET:
        raise ValueError("P1 seed sweep requires a 16K/16K Medium Capture")

    root.mkdir(parents=True, exist_ok=True)
    derived = {}
    validation_sha = None
    validation_tensor_hashes = None
    selection_hashes = set()
    token_sets = {}
    for seed in seeds:
        capture_dir = root / "captures" / f"seed_{seed}"
        manifest = derive_calibration_seed_capture(medium_capture, capture_dir, seed=seed)
        if manifest.get("parent_capture_sha256") != parent_sha:
            raise ValueError(f"Seed {seed}: derived Capture does not point to the supplied Medium Capture")
        if manifest["selection"]["task_counts"] != {task: 1024 for task in TASK_TYPES}:
            raise ValueError(f"Seed {seed}: Calibration is not balanced at 1K per task")
        if manifest["validation_selection"]["budget"] != 4096:
            raise ValueError(f"Seed {seed}: Validation budget is not exactly 4K")
        if manifest["validation_selection"]["task_counts"] != {task: 1024 for task in TASK_TYPES}:
            raise ValueError(f"Seed {seed}: Validation is not balanced at 1K per task")
        if manifest["seed_view"].get("validation_selection_sha256") != object_hash(manifest["validation_selection"]):
            raise ValueError(f"Seed {seed}: Validation provenance hash differs from its frozen 4K selection")
        current_validation_sha = object_hash(manifest["validation_selection"])
        current_validation_tensor_hashes = {
            str(layer): record.get("hashes", {}).get("validation_pre_norm")
            for layer, record in manifest["layer_records"].items()
        }
        if validation_sha is None:
            validation_sha = current_validation_sha
            validation_tensor_hashes = current_validation_tensor_hashes
        elif (
            current_validation_sha != validation_sha
            or current_validation_tensor_hashes != validation_tensor_hashes
        ):
            raise ValueError(f"Seed {seed}: Validation selection/tensor hashes differ between seeds")
        ids_sha = manifest["selection"]["ids_sha256"]
        if ids_sha in selection_hashes:
            raise ValueError(f"Seed {seed}: Calibration token selection duplicates another requested seed")
        selection_hashes.add(ids_sha)
        token_sets[seed] = set(manifest["selection"]["ids"])
        derived[seed] = capture_dir
        print(f"[view] seed={seed}: 4K Calibration / fixed 4K Validation ready", flush=True)

    for index, seed_a in enumerate(seeds):
        for seed_b in seeds[index + 1:]:
            if token_sets[seed_a] == token_sets[seed_b]:
                raise ValueError(f"Seeds {seed_a} and {seed_b} produced identical Calibration token sets")

    if only_derive:
        print(f"Derived and validated {len(seeds)} seed views; no NPU work was started.", flush=True)
        print(f"Calibration seed sweep outputs: {root}", flush=True)
        return

    for seed in seeds:
        capture_dir = derived[seed]
        search_dir = root / "search" / f"seed_{seed}"
        search_path = search_dir / "search.pt"
        if skip_search:
            if not search_path.is_file():
                raise FileNotFoundError(f"--skip-search requested but missing {search_path}")
        else:
            _run_search(capture_dir, search_dir, layers, devices, batch, rows, cache_mib)

        if skip_block_forward:
            continue
        if not search_path.is_file():
            raise FileNotFoundError(f"Missing Search result: {search_path}")
        block_dir = root / "block_forward" / f"seed_{seed}_val_small"
        _run_block(
            capture_dir, search_path, block_dir, layers, devices, fp32_samples, False
        )

    if not skip_block_forward:
        aggregate_seed_sweep(root, seeds)
    print(f"Calibration seed sweep outputs: {root}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--medium-capture", type=Path, required=True,
                        help="Existing completed C-only 16K/16K Medium Capture; no recapture is performed")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--devices", type=int, nargs="+", required=True,
                        help="Physical Ascend device IDs for Search and Block Forward")
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cache-mib", type=int, default=2048)
    parser.add_argument("--fp32-samples", type=int, default=2)
    parser.add_argument("--only-derive", action="store_true",
                        help="Create/verify all seed views without starting NPU Search or Block Forward")
    parser.add_argument("--skip-search", action="store_true")
    parser.add_argument("--skip-block-forward", action="store_true")
    args = parser.parse_args()
    try:
        run_seed_sweep(
            args.medium_capture, args.output_root,
            seeds=args.seeds, devices=args.devices, layers=args.layers,
            batch=args.batch, rows=args.rows, cache_mib=args.cache_mib,
            fp32_samples=args.fp32_samples, only_derive=args.only_derive,
            skip_search=args.skip_search, skip_block_forward=args.skip_block_forward,
        )
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as error:
        parser.exit(2, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
