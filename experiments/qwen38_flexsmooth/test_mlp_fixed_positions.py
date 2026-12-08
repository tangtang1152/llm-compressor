from experiments.qwen38_flexsmooth.mlp_fixed_positions import fixed_position_selection


def _sample(sample_id, offset, task, token_hash):
    return {
        "sample_id": sample_id,
        "token_sha256": token_hash,
        "offset": offset,
        "length": 8,
        "source_split": "train",
    }


def _entry(sample_id, task, token_hash, parent):
    return {
        "sample_id": sample_id,
        "parent_document_id": parent,
        "original_id": parent,
        "task_type": task,
        "source_split": "train",
        "parent_token_sha256": f"parent-{parent}",
        "parent_length": 8,
        "window_index": 0,
        "window_start": 0,
        "window_end": 8,
        "window_length": 8,
        "source_dataset": "fixture",
        "source_revision": "fixture-rev",
        "source_file": "fixture.jsonl",
        "window_token_sha256": token_hash,
        "medium_positions": [1, 2],
        "small_positions": [2],
    }


def test_fixed_position_selection_uses_exact_frozen_positions_and_preserves_metadata():
    tasks = ("general", "math", "code", "long_text")
    samples, entries, categories = [], [], {}
    offset = 0
    for task in tasks:
        for index in range(2):
            sample_id = f"{task}-{index}"
            token_hash = f"sha-{sample_id}"
            samples.append(_sample(sample_id, offset, task, token_hash))
            entries.append(_entry(sample_id, task, token_hash, f"parent-{sample_id}"))
            categories[sample_id] = task
            offset += 8

    payload = {
        "medium_budget": 16,
        "small_budget": 8,
        "seed": 42,
        "samples": entries,
    }
    selection, selected, positions = fixed_position_selection(
        samples, categories, payload, split="calibration"
    )

    assert selection["budget"] == 16
    assert selection["task_counts"] == {task: 4 for task in tasks}
    assert selection["small_task_counts"] == {task: 2 for task in tasks}
    assert positions == [[1, 2]] * 8
    assert [row["small_positions"] for row in selected] == [[2]] * 8
    assert [row["parent_document_id"] for row in selected] == [
        f"parent-{task}-{index}" for task in tasks for index in range(2)
    ]
    assert selected[-1]["offset"] == 14


def test_fixed_position_selection_rejects_non_nested_or_wrong_ids():
    tasks = ("general", "math", "code", "long_text")
    samples, entries, categories = [], [], {}
    offset = 0
    for task in tasks:
        sample_id = task
        token_hash = f"sha-{task}"
        samples.append(_sample(sample_id, offset, task, token_hash))
        entry = _entry(sample_id, task, token_hash, f"parent-{task}")
        entries.append(entry)
        categories[sample_id] = task
        offset += 8

    entries[0]["small_positions"] = [3]
    payload = {"medium_budget": 16, "small_budget": 8, "seed": 42, "samples": entries}
    try:
        fixed_position_selection(samples, categories, payload, split="validation")
    except ValueError as exc:
        assert "not nested" in str(exc)
    else:
        raise AssertionError("Expected non-nested Small positions to fail")

    entries[0]["small_positions"] = [2]
    samples[0]["sample_id"] = "wrong-id"
    try:
        fixed_position_selection(samples, categories, payload, split="validation")
    except ValueError as exc:
        assert "sample IDs differ" in str(exc)
    else:
        raise AssertionError("Expected mismatched sample IDs to fail")
