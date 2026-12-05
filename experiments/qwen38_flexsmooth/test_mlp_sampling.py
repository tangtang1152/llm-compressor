import json

from experiments.qwen38_flexsmooth.mlp_sampling import (
    TASK_TYPES,
    load_task_categories,
    normalize_task_type,
    task_balanced_selection,
    write_task_map_template,
)


def _samples_and_categories():
    samples = []
    categories = {}
    offset = 0
    for task_type in TASK_TYPES:
        for index in range(2):
            sample_id = f"{task_type}-{index}"
            samples.append({
                "sample_id": sample_id,
                "token_sha256": (str(len(samples) + 1) * 64)[:64],
                "offset": offset,
                "length": 100,
            })
            categories[sample_id] = task_type
            offset += 100
    return samples, categories


def test_normalize_task_type_aliases():
    assert normalize_task_type("LongBench-Qasper") == "long_text"
    assert normalize_task_type("GSM8K mathematics") == "math"
    assert normalize_task_type("code_alpaca") == "code"
    assert normalize_task_type("general_knowledge_instruction") == "general"
    assert normalize_task_type("unknown_bucket") is None
    assert normalize_task_type("长文本") == "long_text"
    assert normalize_task_type("数学与逻辑推理") == "math"
    assert normalize_task_type("通用知识与指令") == "general"
    assert normalize_task_type("代码") == "code"


def test_task_balanced_selection_has_equal_task_and_document_quotas():
    samples, categories = _samples_and_categories()
    selection, selected, positions = task_balanced_selection(
        samples, categories, total_budget=40, seed=123, split="calibration"
    )
    assert selection["policy"] == "task_equal_document_equal_stratified_discrete_v1"
    assert selection["budget"] == 40
    assert selection["task_counts"] == {task: 10 for task in TASK_TYPES}
    assert selection["document_counts"] == {task: 2 for task in TASK_TYPES}
    assert len(selected) == 8
    assert len(positions) == 8
    assert all(row["length"] == 5 for row in selected)
    assert all(len(set(row_positions)) == 5 for row_positions in positions)
    # Five positions per 100-token document should span its full range, not form a window.
    assert all(row_positions[0] < 20 and row_positions[-1] >= 80 for row_positions in positions)
    assert sum(row["length"] for row in selected) == 40
    assert all(row["offset"] == sum(x["length"] for x in selected[:i]) for i, row in enumerate(selected))


def test_task_balanced_selection_is_deterministic_and_changes_with_seed():
    samples, categories = _samples_and_categories()
    first = task_balanced_selection(samples, categories, 40, 7, "validation")
    second = task_balanced_selection(samples, categories, 40, 7, "validation")
    third = task_balanced_selection(samples, categories, 40, 8, "validation")
    assert first == second
    assert first[0]["indices"] != third[0]["indices"]


def test_task_balanced_selection_redistributes_short_document_capacity():
    samples = [
        {"sample_id": "math-short", "token_sha256": "a" * 64, "offset": 0, "length": 2},
        {"sample_id": "math-long", "token_sha256": "b" * 64, "offset": 2, "length": 20},
    ]
    # Add one sufficiently long document for each remaining task stratum.
    for task in ("general", "code", "long_text"):
        samples.append({
            "sample_id": task,
            "token_sha256": (task[0] * 64),
            "offset": sum(x["length"] for x in samples),
            "length": 20,
        })
    categories = {
        "math-short": "math", "math-long": "math",
        "general": "general", "code": "code", "long_text": "long_text",
    }
    selection, selected, _ = task_balanced_selection(samples, categories, 16, 42, "calibration")
    math_rows = {row["sample_id"]: row["length"] for row in selected if row["task_type"] == "math"}
    assert math_rows == {"math-short": 2, "math-long": 2}
    assert selection["task_counts"] == {task: 4 for task in TASK_TYPES}


def test_task_map_template_and_loader(tmp_path):
    dataset = tmp_path / "dataset"
    processed = dataset / "processed"
    processed.mkdir(parents=True)
    for split in ("calibration", "validation"):
        rows = [{
            "sample_id": f"{split}-qasper",
            "num_tokens": 10,
            "tokenized_file": "unused.json",
            "dataset": "LongBench-Qasper",
        }]
        (processed / f"{split}.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
    template = write_task_map_template(dataset, tmp_path / "task_map.json")
    payload = json.loads(template.read_text())
    payload["calibration"]["calibration-qasper"]["task_type"] = "long_text"
    template.write_text(json.dumps(payload))
    categories, digest = load_task_categories(dataset, "calibration", template)
    assert categories == {"calibration-qasper": "long_text"}
    assert len(digest) == 64
