"""CPU-only tests for same-document MLP length-control helpers."""
import torch

from .mlp_length_control import (
    ActivationAccumulator,
    channel_max_ratio,
    select_long_documents,
)


def test_select_long_documents_uses_same_complete_documents_and_excludes_truncated():
    capture = {
        "validation_prefix": {
            "samples": [
                {
                    "sample_id": "long-a",
                    "original_length": 5000,
                    "retained_length": 5000,
                    "dropped_length": 0,
                    "retained_token_sha256": "sha-a",
                },
                {
                    "sample_id": "long-b",
                    "original_length": 8000,
                    "retained_length": 4096,
                    "dropped_length": 3904,
                    "retained_token_sha256": "sha-b-retained",
                },
                {
                    "sample_id": "short-c",
                    "original_length": 1000,
                    "retained_length": 1000,
                    "dropped_length": 0,
                    "retained_token_sha256": "sha-c",
                },
                {
                    "sample_id": "long-d",
                    "original_length": 4096,
                    "retained_length": 4096,
                    "dropped_length": 0,
                    "retained_token_sha256": "sha-d",
                },
            ]
        }
    }
    samples = [
        {"sample_id": "long-a", "length": 5000, "token_sha256": "sha-a", "offset": 0},
        {"sample_id": "long-b", "length": 4096, "token_sha256": "sha-b-retained", "offset": 5000},
        {"sample_id": "short-c", "length": 1000, "token_sha256": "sha-c", "offset": 9096},
        {"sample_id": "long-d", "length": 4096, "token_sha256": "sha-d", "offset": 10096},
    ]
    selected, excluded = select_long_documents(capture, samples, 2048, min_documents=2)
    assert [x["sample_id"] for x in selected] == ["long-a", "long-d"]
    assert selected[0]["full_length"] == 5000
    assert selected[0]["prefix_length"] == 2048
    assert {x["sample_id"] for x in excluded} == {"long-b", "short-c"}


def test_select_long_documents_rejects_mismatched_token_identity():
    capture = {
        "validation_prefix": {
            "samples": [{
                "sample_id": "doc",
                "original_length": 4096,
                "retained_length": 4096,
                "dropped_length": 0,
                "retained_token_sha256": "expected",
            }]
        }
    }
    samples = [{"sample_id": "doc", "length": 4096, "token_sha256": "wrong", "offset": 0}]
    try:
        select_long_documents(capture, samples, 2048, min_documents=1)
    except ValueError as exc:
        assert "token hash" in str(exc)
    else:
        raise AssertionError("Expected token identity mismatch to fail")


def test_activation_accumulator_statistics():
    value = torch.tensor([[1.0, -2.0], [3.0, -4.0], [5.0, -6.0]])
    acc = ActivationAccumulator(channels=2)
    acc.update(value)
    result = acc.result()
    assert result["tokens"] == 3
    assert result["elements"] == 6
    assert result["min"] == -6.0
    assert result["max"] == 5.0
    assert result["absmax"] == 6.0
    assert abs(result["mean_abs"] - 3.5) < 1e-6
    assert abs(result["rms"] - ((91.0 / 6.0) ** 0.5)) < 1e-6


def test_channel_max_ratio_ignores_near_zero_prefix_channels():
    prefix = torch.tensor([1.0, 2.0, 1e-12, 4.0])
    full = torch.tensor([2.0, 2.0, 100.0, 12.0])
    result = channel_max_ratio(full, prefix)
    assert result["active_channels"] == 3
    assert result["channels_gt_1_5x"] == 2
    assert result["channels_gt_2x"] == 1
    assert result["ratio_max"] == 3.0
