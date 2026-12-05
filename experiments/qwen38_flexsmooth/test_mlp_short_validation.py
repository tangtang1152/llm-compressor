import csv

import pytest
import torch

from experiments.qwen38_flexsmooth.mlp_short_validation import (
    _activation_distribution_rows,
    _distribution_summary,
    select_layers_from_long_csv,
    select_short_samples,
    systematic_indices,
)


def test_select_short_samples_keeps_only_complete_source_documents():
    manifest = [
        {"sample_id": "a", "token_sha256": "ha", "offset": 0, "length": 64},
        {"sample_id": "b", "token_sha256": "hb", "offset": 64, "length": 512},
        {"sample_id": "c", "token_sha256": "hc-retained", "offset": 576, "length": 2048},
    ]
    prefix = {"samples": [
        {"sample_id": "a", "original_length": 64, "retained_length": 64, "dropped_length": 0, "retained_token_sha256": "ha"},
        {"sample_id": "b", "original_length": 512, "retained_length": 512, "dropped_length": 0, "retained_token_sha256": "hb"},
        {"sample_id": "c", "original_length": 4096, "retained_length": 2048, "dropped_length": 2048, "retained_token_sha256": "hc-retained"},
    ]}
    selected = select_short_samples(manifest, validation_prefix=prefix, max_sample_len=512, min_documents=2)
    assert [row["sample_id"] for row in selected] == ["a", "b"]
    assert [row["length"] for row in selected] == [64, 512]
    assert selected[1]["offset"] == 64


def test_select_short_samples_fails_instead_of_truncating_when_too_few_docs():
    manifest = [
        {"sample_id": "a", "token_sha256": "ha", "offset": 0, "length": 64},
        {"sample_id": "b", "token_sha256": "hb-retained", "offset": 64, "length": 2048},
    ]
    prefix = {"samples": [
        {"sample_id": "a", "original_length": 64, "retained_length": 64, "dropped_length": 0, "retained_token_sha256": "ha"},
        {"sample_id": "b", "original_length": 4096, "retained_length": 2048, "dropped_length": 2048, "retained_token_sha256": "hb-retained"},
    ]}
    with pytest.raises(ValueError, match="do not include truncated prefixes"):
        select_short_samples(manifest, validation_prefix=prefix, max_sample_len=128, min_documents=2)


def test_systematic_indices_matches_capture_midpoint_policy():
    assert systematic_indices(10, 4) == [1, 3, 6, 8]
    assert systematic_indices(4, 4) == [0, 1, 2, 3]


def test_distribution_summary_reports_global_and_per_channel_statistics():
    value = torch.tensor([[1.0, -2.0], [3.0, 4.0], [-2.0, 1.0]])
    result = _distribution_summary(value)
    assert result["rows"] == 3
    assert result["channels"] == 2
    assert result["global_abs_p99"] == pytest.approx(3.95)
    assert result["global_abs_p999"] == pytest.approx(3.995)
    assert result["global_abs_max"] == 4.0
    assert result["max_channel_abs_max"] == 4.0
    assert result["_channel_max"].tolist() == [3.0, 4.0]


def test_distribution_summary_above_torch_quantile_limit():
    # Every integer 0..4095 appears 4097 times in the flattened tensor.
    value = torch.arange(4096, dtype=torch.float32).expand(4097, -1)
    result = _distribution_summary(value)
    assert result["global_abs_p99"] == 4055
    assert result["global_abs_p999"] == 4091


def test_activation_distribution_rows_include_scale_variants_and_channel_shift():
    cal = torch.tensor([[1.0, 2.0], [2.0, 1.0], [1.0, 1.0]])
    val = torch.tensor([[2.0, 2.0], [4.0, 1.0], [2.0, 1.0]])
    scales = {
        "W-only": torch.tensor([2.0, 1.0]),
        "W+A": torch.tensor([1.0, 2.0]),
    }
    rows = _activation_distribution_rows(
        layer=3, mapping="C", calibration=cal, validation=val, scales=scales,
    )
    variants = {row["variant"] for row in rows}
    assert variants == {"original", "W-only", "W+A"}
    shift = next(row for row in rows if row["row_type"] == "shift" and row["variant"] == "original")
    assert shift["channels_ratio_gt_1_5"] == 1
    assert shift["max_ratio"] == 2.0
    assert sum(row["row_type"] == "top_channel" for row in rows) == 6


def test_select_layers_uses_long_block_results_and_deduplicates(tmp_path):
    path = tmp_path / "mlp_per_layer.csv"
    fields = ["layer", "mode", "nrmse", "delta_nrmse"]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for layer in range(64):
            baseline = 0.1
            writer.writerow({"layer": layer, "mode": "NoSmooth", "nrmse": baseline, "delta_nrmse": 0})
            delta = 0.01
            if layer == 5:
                delta = 0.50
            elif layer == 7:
                delta = -0.40
            writer.writerow({"layer": layer, "mode": "C/W+A", "nrmse": baseline + delta, "delta_nrmse": delta})
            writer.writerow({"layer": layer, "mode": "D/W+A", "nrmse": baseline + delta / 2, "delta_nrmse": delta / 2})

    selected = select_layers_from_long_csv(path, best_layers=2, worst_layers=2, neutral_layers=1)
    assert len(selected) == 5
    assert len({row["layer"] for row in selected}) == 5
    assert selected[0]["layer"] == 5
    assert selected[0]["selection_reason"] == "worst_delta_vs_NoSmooth"
    assert any(row["layer"] == 7 and row["selection_reason"] == "best_delta_vs_NoSmooth" for row in selected)


def test_select_layers_can_disable_a_group(tmp_path):
    path = tmp_path / "mlp_per_layer.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["layer", "mode", "nrmse", "delta_nrmse"])
        writer.writeheader()
        for layer in range(64):
            writer.writerow({"layer": layer, "mode": "NoSmooth", "nrmse": 0.1, "delta_nrmse": 0})
            writer.writerow({"layer": layer, "mode": "C/W+A", "nrmse": 0.11, "delta_nrmse": 0.01})
    selected = select_layers_from_long_csv(path, best_layers=0, worst_layers=2, neutral_layers=0)
    assert len(selected) == 2
