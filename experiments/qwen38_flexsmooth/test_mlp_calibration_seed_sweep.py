from __future__ import annotations

import json
from pathlib import Path

import torch

from experiments.qwen38_flexsmooth.mlp_calibration_seed_sweep import (
    _seeded_selection,
    aggregate_seed_sweep,
    derive_calibration_seed_capture,
    run_seed_sweep,
)
from experiments.qwen38_flexsmooth.mlp_search import _load_capture
from experiments.qwen38_flexsmooth.mlp_storage import (
    atomic_json,
    atomic_torch_save,
    file_sha256,
    object_hash,
    tensor_hash,
)


TASKS = ("general", "math", "code", "long_text")
LAYERS = (3, 11, 19, 27, 35, 43, 51, 59)


def _sample(split: str, task: str, index: int, offset: int) -> dict:
    sample_id = f"{split}-{task}-{index}"
    medium = list(range(2048))
    small = list(range(0, 2048, 4))
    return {
        "sample_id": sample_id,
        "token_sha256": f"token-sha-{sample_id}",
        "offset": offset,
        "length": len(medium),
        "task_type": task,
        "source_split": "train" if split == "calibration" else "validation",
        "source_offset": offset,
        "source_length": 2048,
        "selected_positions": medium,
        "small_positions": small,
        "parent_document_id": f"parent-{sample_id}",
        "parent_token_sha256": f"parent-sha-{sample_id}",
        "parent_length": 2048,
        "window_index": 0,
        "window_start": 0,
        "window_end": 2048,
        "selected_global_positions": medium,
        "small_global_positions": small,
        "source_dataset": "synthetic",
        "source_revision": "test",
        "original_id": sample_id,
        "source_file": "synthetic.jsonl",
        "source_row": index,
        "source_stratum": task,
    }


def _build_parent_capture(root: Path) -> tuple[Path, dict[str, torch.Tensor]]:
    root.mkdir(parents=True)
    calibration_samples = []
    validation_samples = []
    offset = 0
    for task in TASKS:
        for index in range(2):
            calibration_samples.append(_sample("cal", task, index, offset))
            validation_samples.append(_sample("val", task, index, offset))
            offset += 2048

    assert offset == 16384
    cal = torch.arange(16384 * 4, dtype=torch.float32).reshape(16384, 4).to(torch.bfloat16)
    val = (torch.arange(16384 * 4, dtype=torch.float32).reshape(16384, 4) + 7).to(torch.bfloat16)
    parent_tensors = {}
    layer_records = {}
    for layer in LAYERS:
        # Layer-specific values ensure all layer shards are independently checked.
        layer_cal = cal + layer
        layer_val = val + layer
        packet = {
            "schema": 1,
            "kind": "qwen38-mlp-cd-layer-capture",
            "mapping_types": ["C"],
            "calibration_c": layer_cal,
            "validation_pre_norm": layer_val,
            "calibration_samples": calibration_samples,
            "validation_samples": validation_samples,
            "hashes": {
                "calibration_c": tensor_hash(layer_cal),
                "validation_pre_norm": tensor_hash(layer_val),
            },
        }
        target = root / "layers" / f"layer-{layer:02d}.pt"
        atomic_torch_save(target, packet)
        layer_records[str(layer)] = {
            "file": str(target.relative_to(root)),
            "sha256": file_sha256(target),
            "mapping": {"layer": layer},
            "mapping_types": ["C"],
            "weight_hashes": {"norm": f"norm-{layer}", "gate": f"gate-{layer}", "up": f"up-{layer}"},
            "hashes": packet["hashes"],
            "calibration_rows": 16384,
            "validation_rows": 16384,
        }
        parent_tensors[str(layer)] = layer_val

    cal_docs = [
        {"sample_id": row["sample_id"], "parent_document_id": row["parent_document_id"],
         "task_type": row["task_type"], "selected_tokens": row["length"]}
        for row in calibration_samples
    ]
    val_docs = [
        {"sample_id": row["sample_id"], "parent_document_id": row["parent_document_id"],
         "task_type": row["task_type"], "selected_tokens": row["length"]}
        for row in validation_samples
    ]
    manifest = {
        "schema": 1,
        "kind": "qwen38-mlp-cd-capture",
        "mapping_types": ["C"],
        "fixed_position_manifest_sha256": "fixed-manifest-sha",
        "model_path": "/synthetic/qwen38",
        "model_sha256": "model-sha",
        "model_files": {"config.json": "config-sha"},
        "validation_cap": 12000,
        "selection": {
            "budget": 16384,
            "task_counts": {task: 4096 for task in TASKS},
            "small_task_counts": {task: 1024 for task in TASKS},
            "documents": cal_docs,
        },
        "validation_selection": {
            "budget": 16384,
            "task_counts": {task: 4096 for task in TASKS},
            "small_task_counts": {task: 1024 for task in TASKS},
            "documents": val_docs,
        },
        "layer_records": layer_records,
        "identity": "parent-identity",
    }
    manifest["manifest_sha256"] = object_hash(manifest)
    atomic_json(root / "mlp_capture.json", manifest)
    return root, parent_tensors


def test_seeded_selection_is_deterministic_balanced_and_varies_positions():
    samples = []
    offset = 0
    for task in TASKS:
        for index in range(2):
            samples.append(_sample("cal", task, index, offset))
            offset += 2048

    first, first_rows, first_indices = _seeded_selection(
        samples, seed=123, split="calibration", parent_sha="parent"
    )
    repeated, _, repeated_indices = _seeded_selection(
        samples, seed=123, split="calibration", parent_sha="parent"
    )
    other, _, other_indices = _seeded_selection(
        samples, seed=2026, split="calibration", parent_sha="parent"
    )
    assert first["ids_sha256"] == repeated["ids_sha256"]
    assert first_indices == repeated_indices
    assert first["ids_sha256"] != other["ids_sha256"]
    assert first_indices != other_indices
    assert first["budget"] == 4096
    assert first["task_counts"] == {task: 1024 for task in TASKS}
    assert [row["length"] for row in first_rows] == [512] * 8
    assert first["parent_row_indices"] == sorted(first["parent_row_indices"])


def test_seed_view_changes_calibration_and_reuses_fixed_4k_validation(tmp_path):
    parent_dir, parent_validation = _build_parent_capture(tmp_path / "medium")
    view_a = derive_calibration_seed_capture(parent_dir, tmp_path / "seed-123", seed=123)
    view_b = derive_calibration_seed_capture(parent_dir, tmp_path / "seed-2026", seed=2026)

    assert view_a["selection"]["budget"] == 4096
    assert view_a["selection"]["task_counts"] == {task: 1024 for task in TASKS}
    assert view_a["validation_selection"]["budget"] == 4096
    assert view_a["validation_selection"]["task_counts"] == {task: 1024 for task in TASKS}
    assert view_a["seed_view"]["validation_selection_sha256"] == object_hash(
        view_b["validation_selection"]
    )
    assert view_a["validation_selection"]["ids_sha256"] == view_b["validation_selection"]["ids_sha256"]
    assert view_a["selection"]["ids_sha256"] != view_b["selection"]["ids_sha256"]

    parent_manifest, _ = _load_capture(parent_dir)
    for layer in LAYERS:
        parent_record = parent_manifest["layer_records"][str(layer)]
        parent_packet = torch.load(parent_dir / parent_record["file"], map_location="cpu", weights_only=True)
        for view_dir, view_manifest in (
            (tmp_path / "seed-123", view_a),
            (tmp_path / "seed-2026", view_b),
        ):
            record = view_manifest["layer_records"][str(layer)]
            packet = torch.load(view_dir / record["file"], map_location="cpu", weights_only=True)
            assert packet["calibration_c"].shape == (4096, 4)
            assert packet["validation_pre_norm"].shape == (4096, 4)
            assert torch.equal(
                packet["validation_pre_norm"],
                parent_packet["validation_pre_norm"].index_select(
                    0, torch.tensor(view_manifest["validation_selection"]["parent_row_indices"])
                ),
            )
            assert torch.equal(
                packet["calibration_c"],
                parent_packet["calibration_c"].index_select(
                    0, torch.tensor(view_manifest["selection"]["parent_row_indices"])
                ),
            )
            assert tensor_hash(packet["validation_pre_norm"]) == record["hashes"]["validation_pre_norm"]

    # Re-deriving the same seed is idempotent and preserves the exact manifest.
    repeated = derive_calibration_seed_capture(parent_dir, tmp_path / "seed-123", seed=123)
    assert repeated["manifest_sha256"] == view_a["manifest_sha256"]


def test_seed_selection_rejects_unbalanced_parent_quotas():
    samples = []
    offset = 0
    for task in TASKS:
        for index in range(2):
            row = _sample("cal", task, index, offset)
            if task == "math" and index == 0:
                row["small_positions"] = row["small_positions"][:-1]
            samples.append(row)
            offset += 2048
    try:
        _seeded_selection(samples, seed=1, split="calibration", parent_sha="parent")
    except ValueError as exc:
        assert "not exactly balanced" in str(exc)
    else:
        raise AssertionError("Expected invalid per-task quotas to fail")



def test_seed_sweep_aggregator_reports_objective_delta_and_baseline_overlap(tmp_path):
    import csv

    parent_dir, _ = _build_parent_capture(tmp_path / "medium")
    root = tmp_path / "sweep"
    for seed in (123, 2026):
        derive_calibration_seed_capture(parent_dir, root / "captures" / f"seed_{seed}", seed=seed)
        block_dir = root / "block_forward" / f"seed_{seed}_val_small"
        block_dir.mkdir(parents=True)
        with (block_dir / "mlp_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["mode", "pooled_nrmse", "mean_layer_nrmse"])
            writer.writeheader()
            writer.writerows([
                {"mode": "NoSmooth", "pooled_nrmse": 0.24, "mean_layer_nrmse": 0.24},
                {"mode": "C/W-only", "pooled_nrmse": 0.23, "mean_layer_nrmse": 0.23},
                {"mode": "C/W+A", "pooled_nrmse": 0.229 + seed / 1e7, "mean_layer_nrmse": 0.229},
            ])
        with (block_dir / "mlp_per_layer.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["layer", "mode", "nrmse"])
            writer.writeheader()
            writer.writerow({"layer": 3, "mode": "C/W+A", "nrmse": 0.229})
        with (block_dir / "mlp_task_summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=["task_type", "mode", "pooled_nrmse"])
            writer.writeheader()
            writer.writerow({"task_type": "general", "mode": "C/W+A", "pooled_nrmse": 0.229})

    result = aggregate_seed_sweep(root, [123, 2026])
    assert result["seed_count"] == 2
    with (root / "seed_sweep_objective_comparison.csv").open(encoding="utf-8", newline="") as stream:
        objective = list(csv.DictReader(stream))
    assert len(objective) == 2
    assert all(row["w_plus_a_minus_w_only"] for row in objective)
    with (root / "seed_sweep_selection_overlap.csv").open(encoding="utf-8", newline="") as stream:
        overlaps = list(csv.DictReader(stream))
    assert len(overlaps) == 3  # frozen baseline vs each seed, plus seed-vs-seed
    assert sum(row["seed_a"] == "frozen_manifest_baseline" for row in overlaps) == 2



def test_runner_only_derive_builds_all_seed_views_without_npu(tmp_path):
    parent_dir, _ = _build_parent_capture(tmp_path / "medium")
    output_root = tmp_path / "seed-sweep"
    run_seed_sweep(
        parent_dir,
        output_root,
        seeds=[123, 2026, 3407],
        devices=[0],
        only_derive=True,
    )
    for seed in (123, 2026, 3407):
        manifest, _ = _load_capture(output_root / "captures" / f"seed_{seed}")
        assert manifest["selection"]["budget"] == 4096
        assert manifest["validation_selection"]["budget"] == 4096
        assert manifest["validation_selection"]["task_counts"] == {task: 1024 for task in TASKS}
    hashes = {
        _load_capture(output_root / "captures" / f"seed_{seed}")[0]["selection"]["ids_sha256"]
        for seed in (123, 2026, 3407)
    }
    assert len(hashes) == 3
