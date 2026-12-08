from experiments.qwen38_flexsmooth.mlp_capture_view import _nested_selection


def _parent_sample(index, task, offset):
    positions = [1, 5, 9, 13]
    return {
        "sample_id": f"{task}-{index}",
        "token_sha256": f"sha-{task}-{index}",
        "offset": offset,
        "source_offset": offset * 5,
        "length": 4,
        "task_type": task,
        "source_split": "train",
        "source_length": 20,
        "selected_positions": positions,
        "small_positions": [5, 13],
        "selected_global_positions": [1, 5, 9, 13],
        "small_global_positions": [5, 13],
        "parent_document_id": f"parent-{task}-{index}",
        "parent_token_sha256": f"parent-sha-{task}-{index}",
        "window_index": 0,
        "window_start": 0,
        "window_end": 20,
    }


def test_small_capture_view_uses_exact_frozen_positions_and_parent_rows():
    tasks = ("general", "math", "code", "long_text")
    samples = []
    offset = 0
    for task in tasks:
        for index in range(2):
            samples.append(_parent_sample(index, task, offset))
            offset += 4

    selection, small_samples, parent_indices = _nested_selection(
        samples, total_budget=16, split="calibration", parent_sha="parent-capture-sha"
    )
    assert selection["budget"] == 16
    assert selection["task_counts"] == {task: 4 for task in tasks}
    assert [row["selected_positions"] for row in small_samples] == [[5, 13]] * 8
    assert [row["parent_row_positions"] for row in small_samples] == [[1, 3]] * 8
    assert parent_indices == [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31]
    assert selection["indices"] == [5, 13, 25, 33, 45, 53, 65, 73, 85, 93, 105, 113, 125, 133, 145, 153]
    assert selection["parent_row_indices"] == parent_indices
    assert small_samples[-1]["offset"] == 14


def test_small_capture_view_rejects_positions_outside_medium_rows():
    sample = _parent_sample(0, "general", 0)
    sample["small_positions"] = [7]
    try:
        _nested_selection([sample], total_budget=2, split="calibration", parent_sha="sha")
    except ValueError as exc:
        assert "not nested" in str(exc)
    else:
        raise AssertionError("Expected non-nested Small positions to fail")
