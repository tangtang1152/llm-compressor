import importlib.util
from pathlib import Path


def _load_normalizer():
    path = Path(__file__).with_name("normalize_study_dataset.py")
    spec = importlib.util.spec_from_file_location("normalize_study_dataset_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_longtext_windows_map_original_positions_to_local_positions():
    module = _load_normalizer()
    row = {
        "doc_id": "long-doc",
        "original_id": "long-doc",
        "task": "LongText",
        "repository": "fixture",
        "revision": "r1",
        "split": "test",
        "source_file": "fixture.jsonl",
        "token_sha256": module._token_hash(list(range(100))),
        "input_ids": list(range(100)),
    }
    budget = {"medium": [10, 50, 90], "small": [10, 50, 90]}
    windows = {
        "calibration|long-doc": [
            {"window_index": 0, "start": 0, "end": 60, "length": 60, "medium": 2, "small": 2},
            {"window_index": 1, "start": 60, "end": 100, "length": 40, "medium": 1, "small": 1},
        ]
    }
    result = module._window_rows("calibration", row, budget, windows)
    assert [item["medium_positions"] for item in result] == [[10, 50], [30]]
    assert [item["small_positions"] for item in result] == [[10, 50], [30]]
    assert [item["window_start"] for item in result] == [0, 60]
    assert [item["window_end"] for item in result] == [60, 100]


def test_structure_audit_matches_uploaded_frozen_manifests(tmp_path):
    source = Path(__file__).parent / "dataset_structure"
    assert source.is_dir(), "The package must install the frozen dataset-structure fixture"
    result = _load_normalizer().audit_structure(source)
    assert result["status"] == "passed"
    assert result["sides"]["calibration"]["small_tokens"] == 4096
    assert result["sides"]["calibration"]["medium_tokens"] == 16384
    assert result["sides"]["calibration"]["longtext_windows"] == 49
    assert result["sides"]["validation"]["longtext_windows"] == 50
