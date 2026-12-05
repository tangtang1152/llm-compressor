from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from experiments.qwen38_flexsmooth.mlp_experiment_split import (
    build_sample_rows,
    merge_calibration_labels,
    prepare_validation_repartition,
    validate_validation_repartition,
)
from experiments.qwen38_flexsmooth.mlp_sampling import task_balanced_selection


def _write_validation_fixture(root: Path, *, include_source: bool = True):
    processed = root / "processed"
    processed.mkdir(parents=True)
    rows = []
    categories = {}
    for task in ("general", "math", "code"):
        for i in range(8):
            sample_id = f"{task}-{i:02d}"
            row = {"sample_id": sample_id, "task_type": task, "num_tokens": 600}
            rows.append(row)
            categories[sample_id] = {"task_type": task}
    for i in range(4):
        sample_id = f"{'longbench-e' if include_source else 'longtext-a'}-{i:02d}"
        row = {"sample_id": sample_id, "task_type": "long_text", "num_tokens": 30000}
        if include_source:
            row["dataset"] = "LongBench-E"
        rows.append(row)
        categories[sample_id] = {"task_type": "long_text"}
    for i in range(4):
        sample_id = f"{'ruler' if include_source else 'longtext-b'}-{i:02d}"
        row = {"sample_id": sample_id, "task_type": "long_text", "num_tokens": 30000}
        if include_source:
            row["dataset"] = "RULER"
        rows.append(row)
        categories[sample_id] = {"task_type": "long_text"}
    (processed / "validation.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    task_map = {"validation": categories, "calibration": {}}
    task_map_path = root / "task_map.json"
    task_map_path.write_text(json.dumps(task_map), encoding="utf-8")
    records = [(row["sample_id"], f"hash-{row['sample_id']}", list(range(row["num_tokens"]))) for row in rows]
    return task_map_path, rows, records


def test_validation_repartition_is_disjoint_balanced_and_source_stratified(tmp_path):
    task_map_path, rows, records = _write_validation_fixture(tmp_path)
    output = tmp_path / "experiment_split.json"
    prepare_validation_repartition(tmp_path, task_map_path, output, seed=42)
    manifest = json.loads(output.read_text())

    extra, holdout = validate_validation_repartition(
        manifest,
        records,
        tmp_path,
        {sample_id: value["task_type"] for sample_id, value in manifest_categories(task_map_path).items()},
        manifest["validation_dataset_sha256"],
        manifest["task_map_sha256"],
    )
    assert len(extra) == 8
    assert len(holdout) == 24
    assert not set(extra) & set(holdout)
    assert set(extra) | set(holdout) == {row["sample_id"] for row in rows}
    assert manifest["calibration_extra"]["document_counts"] == {"general": 4, "long_text": 4}
    assert manifest["calibration_extra"]["long_text_source_counts"] == {"longbench_e": 2, "ruler": 2}
    assert manifest["validation"]["document_counts"] == {
        "general": 4, "math": 8, "code": 8, "long_text": 4
    }


def manifest_categories(task_map_path: Path):
    return json.loads(task_map_path.read_text())["validation"]


def test_validation_repartition_fails_if_longtext_sources_are_unknown(tmp_path):
    task_map_path, _, _ = _write_validation_fixture(tmp_path, include_source=False)
    output = tmp_path / "split.json"
    with pytest.raises(ValueError, match="Cannot identify LongText source"):
        prepare_validation_repartition(tmp_path, task_map_path, output)
    assert (tmp_path / "split_longtext_source_map_template.json").is_file()


def test_validation_repartition_fails_on_changed_source_ids(tmp_path):
    task_map_path, rows, records = _write_validation_fixture(tmp_path)
    output = tmp_path / "split.json"
    prepare_validation_repartition(tmp_path, task_map_path, output)
    manifest = json.loads(output.read_text())
    records[0] = ("changed-id", "hash", [1, 2, 3])
    categories = {sid: value["task_type"] for sid, value in manifest_categories(task_map_path).items()}
    with pytest.raises(ValueError, match="IDs/order differ"):
        validate_validation_repartition(
            manifest, records, tmp_path, categories,
            manifest["validation_dataset_sha256"], manifest["task_map_sha256"],
        )


def test_merge_calibration_labels_preserves_validation_and_checks_ids(tmp_path):
    calibration = {
        f"cal-{i:03d}": {"task_type": None, "num_tokens": 2000}
        for i in range(1, 59)
    }
    validation = {"keep-me": {"task_type": "general", "metadata": {"dataset": "oasst"}}}
    base = {"calibration": calibration, "validation": validation}
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(base), encoding="utf-8")
    labels = {
        "calibration": {
            f"cal-{i:03d}": {
                "task_type": "math" if i <= 17 else "code",
                "source_row": i,
                "secondary_domain": "test",
            }
            for i in range(1, 59)
        }
    }
    labels_path = tmp_path / "labels.json"
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    output = tmp_path / "merged.json"
    merge_calibration_labels(base_path, labels_path, output)
    merged = json.loads(output.read_text())
    assert merged["validation"] == validation
    assert Counter(row["task_type"] for row in merged["calibration"].values()) == {
        "math": 17, "code": 41
    }


def test_sample_rows_and_task_selection_preserve_source_split():
    records = [
        ("cal-001", "sha-a", list(range(600))),
        ("val-general-1", "sha-b", list(range(600))),
        ("val-long-1", "sha-c", list(range(600))),
        ("val-math-1", "sha-d", list(range(600))),
        ("val-code-1", "sha-e", list(range(600))),
    ]
    source_map = {
        "cal-001": "calibration",
        "val-general-1": "validation",
        "val-long-1": "validation",
        "val-math-1": "validation",
        "val-code-1": "validation",
    }
    samples = build_sample_rows(records, source_map)
    assert [row["offset"] for row in samples] == [0, 600, 1200, 1800, 2400]
    assert [row["source_split"] for row in samples] == [
        "calibration", "validation", "validation", "validation", "validation"
    ]

    # Unit-level source provenance preservation; the full four-task quota check
    # is covered by the integration suite on the actual prepared sample IDs.
    selected = task_balanced_selection(
        samples,
        {
            "cal-001": "math",
            "val-general-1": "general",
            "val-long-1": "long_text",
            "val-math-1": "math",
            "val-code-1": "code",
        },
        total_budget=8,
        seed=42,
        split="calibration",
    )[1]
    assert {row["sample_id"]: row["source_split"] for row in selected} == source_map


def test_expected_calibration_and_validation_views_each_select_2048_rows():
    # Reproduce the planned 66/24-document split without loading the model.
    cal_records = []
    cal_categories = {}
    for i in range(1, 59):
        sample_id = f"cal-{i:03d}"
        category = "math" if i <= 17 else "code"
        cal_records.append((sample_id, f"sha-{sample_id}", list(range(600))))
        cal_categories[sample_id] = category

    validation_records = []
    validation_categories = {}
    extra_ids = set()
    for task in ("general", "math", "code"):
        for i in range(8):
            sample_id = f"{task}-{i:02d}"
            validation_records.append((sample_id, f"sha-{sample_id}", list(range(600))))
            validation_categories[sample_id] = task
            if task == "general" and i < 4:
                extra_ids.add(sample_id)
    for source, prefix in (("longbench_e", "lb"), ("ruler", "ru")):
        for i in range(4):
            sample_id = f"{prefix}-{i:02d}"
            validation_records.append((sample_id, f"sha-{sample_id}", list(range(30000))))
            validation_categories[sample_id] = "long_text"
            if i < 2:
                extra_ids.add(sample_id)

    val_by_id = {row[0]: row for row in validation_records}
    borrowed = [val_by_id[sid] for sid in extra_ids]
    heldout = [row for row in validation_records if row[0] not in extra_ids]
    combined_cal = cal_records + borrowed
    combined_categories = dict(cal_categories)
    combined_categories.update({sid: validation_categories[sid] for sid in extra_ids})

    cal_selection, cal_selected, _ = task_balanced_selection(
        build_sample_rows(
            combined_cal,
            {row[0]: ("calibration" if row[0].startswith("cal-") else "validation") for row in combined_cal},
        ),
        combined_categories,
        total_budget=2048,
        seed=42,
        split="calibration",
    )
    val_selection, val_selected, _ = task_balanced_selection(
        build_sample_rows(heldout, "validation"),
        {row[0]: validation_categories[row[0]] for row in heldout},
        total_budget=2048,
        seed=42,
        split="validation",
    )

    assert cal_selection["task_counts"] == {task: 512 for task in ("general", "math", "code", "long_text")}
    assert val_selection["task_counts"] == {task: 512 for task in ("general", "math", "code", "long_text")}
    assert len(cal_selected) == 66
    assert len(val_selected) == 24
    assert sum(row["length"] for row in cal_selected) == 2048
    assert sum(row["length"] for row in val_selected) == 2048
    assert sum(row["source_split"] == "validation" for row in cal_selected) == 8
    assert all(row["source_split"] == "validation" for row in val_selected)
