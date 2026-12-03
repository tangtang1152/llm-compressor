from __future__ import annotations

import math

import pytest
import torch

from experiments.qwen38_flexsmooth import ov_objectives
from experiments.qwen38_flexsmooth.ov_mapping import (
    QwenOVMapping,
    candidate_ov_scale,
    candidate_ov_scales,
    grouped_ov_scale,
    transform_ov_weights,
)
from experiments.qwen38_flexsmooth.ov_objectives import OVSearchObjective, VProjectionObjective


def mapping():
    return QwenOVMapping(
        layer=3,
        name="layer.3.input_layernorm",
        value_path="layer.3.v_proj",
        output_path="layer.3.o_proj",
        query_heads=4,
        kv_heads=2,
        head_dim=4,
        hidden_size=8,
    )


def test_bf16_transform_uses_fp32_intermediate_and_rounds_once():
    torch.manual_seed(101)
    m = mapping()
    wv = torch.randn(m.value_width, m.hidden_size, dtype=torch.bfloat16)
    bv = torch.randn(m.value_width, dtype=torch.bfloat16)
    wo = torch.randn(m.hidden_size, m.query_width, dtype=torch.bfloat16)
    sv = torch.rand(m.value_width, dtype=torch.bfloat16) + 0.25
    so = sv.reshape(m.kv_heads, 1, m.head_dim).expand(
        m.kv_heads, m.repeat_factor, m.head_dim
    ).reshape(-1)

    actual_v, actual_b, actual_o = transform_ov_weights(wv, bv, wo, so, sv, m)
    expected_v = (wv.float() / sv.float().reshape(-1, 1)).to(torch.bfloat16)
    expected_b = (bv.float() / sv.float()).to(torch.bfloat16)
    expected_o = (wo.float() * so.float().reshape(1, -1)).to(torch.bfloat16)
    assert torch.equal(actual_v, expected_v)
    assert torch.equal(actual_b, expected_b)
    assert torch.equal(actual_o, expected_o)


def test_grouped_scale_computes_in_fp32_then_rounds_to_storage_dtype():
    m = mapping()
    a = torch.linspace(0.015, 13.0, m.query_width).to(torch.bfloat16)
    w = torch.linspace(11.0, 0.003, m.query_width).to(torch.bfloat16)
    output, value = grouped_ov_scale(a, w, 0.37, 0.63, m)
    a_group = a.float().reshape(m.kv_heads, m.repeat_factor, m.head_dim).amax(1)
    w_group = w.float().reshape(m.kv_heads, m.repeat_factor, m.head_dim).amax(1)
    expected = (a_group.pow(0.37) / w_group.clamp_min(1e-5).pow(0.63)).clamp_min(1e-5)
    expected = expected.to(torch.bfloat16).flatten()
    assert torch.equal(value, expected)
    assert torch.equal(output.reshape(m.kv_heads, m.repeat_factor, m.head_dim)[:, 0],
                       output.reshape(m.kv_heads, m.repeat_factor, m.head_dim)[:, 1])


def test_a_keeps_unconstrained_raw_scale_and_b_is_group_constrained():
    m = mapping()
    a = torch.arange(1, m.query_width + 1, dtype=torch.float32)
    w = torch.arange(m.query_width, 0, -1, dtype=torch.float32)
    a_scale = candidate_ov_scale("A", a, w, 0.5, 0.5, m)
    b_scale = candidate_ov_scale("B", a, w, 0.5, 0.5, m)
    assert not torch.equal(a_scale, b_scale)
    out_a, value_a = candidate_ov_scales("A", a, w, 0.5, 0.5, m)
    assert torch.equal(out_a, a_scale)
    assert value_a.numel() == m.value_width


def test_v_projection_objective_matches_identity_scale_when_qdq_is_identity(monkeypatch):
    torch.manual_seed(4)
    m = mapping()
    x = torch.randn(13, m.hidden_size, dtype=torch.bfloat16)
    w = torch.randn(m.value_width, m.hidden_size, dtype=torch.bfloat16)
    b = torch.randn(m.value_width, dtype=torch.bfloat16)
    monkeypatch.setattr(ov_objectives, "qdq", lambda value, proxy, role="weights": value)
    objective = VProjectionObjective(x, w, b, device="cpu", batch=5)
    metrics = objective.assess(torch.ones(m.value_width, dtype=torch.bfloat16), "MXFP8", False)
    assert metrics["finite"]
    assert metrics["nrmse"] < 1e-7


def test_v_projection_objective_reports_weight_quantization_error(monkeypatch):
    torch.manual_seed(5)
    m = mapping()
    x = torch.randn(32, m.hidden_size, dtype=torch.float32)
    w = torch.randn(m.value_width, m.hidden_size, dtype=torch.float32)
    objective = VProjectionObjective(x, w, None, device="cpu", batch=8)

    def coarse(value, proxy, role="weights"):
        return value.round() * 0.5

    monkeypatch.setattr(ov_objectives, "qdq", coarse)
    metrics = objective.assess(torch.ones(m.value_width), "MXFP4", False)
    assert metrics["finite"]
    assert metrics["nrmse"] > 0


def test_joint_objective_is_equal_weighted_projection_nmse():
    class O:
        amax = torch.ones(2)
        wmax = torch.ones(2)
        device = "cpu"
        def assess(self, *args):
            return dict(finite=True, nmse=0.04, nrmse=0.2)

    class V:
        def assess(self, *args):
            return dict(finite=True, nmse=0.16, nrmse=0.4)

    objective = OVSearchObjective(O(), V())
    result = objective.assess_ov(torch.ones(2), torch.ones(2), "MXFP8", False, "v-plus-o")
    assert result["nmse"] == pytest.approx(0.10)
    assert result["nrmse"] == pytest.approx(math.sqrt(0.10))
    o_only = objective.assess_ov(torch.ones(2), torch.ones(2), "MXFP8", False, "o-only")
    assert o_only["nmse"] == pytest.approx(0.04)


def test_joint_search_uses_v_and_o_components_and_persists_gap(tmp_path):
    from experiments.qwen38_flexsmooth.ov_search import search_ov_candidates

    class JointObjective:
        def __init__(self):
            self.amax = torch.linspace(0.2, 2.0, mapping().query_width)
            self.wmax = torch.linspace(2.2, 0.1, mapping().query_width)
            self.device = "cpu"

        def assess_components(self, output_scale, value_scale, proxy, activation):
            o = float((output_scale.float().mean() - 0.8).square().item())
            v = float((value_scale.float().mean() - 1.1).square().item())
            return dict(nmse=o, nrmse=math.sqrt(o)), dict(nmse=v, nrmse=math.sqrt(v))

        def assess_ov(self, output_scale, value_scale, proxy, activation, scope):
            o_metrics, v_metrics = self.assess_components(output_scale, value_scale, proxy, activation)
            nmse = o_metrics["nmse"] if scope == "o-only" else 0.5 * (o_metrics["nmse"] + v_metrics["nmse"])
            return dict(
                finite=True, nmse=nmse, nrmse=math.sqrt(nmse),
                o_metrics=o_metrics, v_metrics=v_metrics,
            )

    m = mapping()
    result_b = search_ov_candidates(
        JointObjective(), m, "B", "MXFP8", False, scope="v-plus-o",
        checkpoint_dir=tmp_path / "B", task=dict(layer=3, strategy="B", scope="v-plus-o"),
    )
    result_a = search_ov_candidates(
        JointObjective(), m, "A", "MXFP8", False, scope="v-plus-o",
        checkpoint_dir=tmp_path / "A", task=dict(layer=3, strategy="A", scope="v-plus-o"),
    )
    assert len(result_b["candidates"]) == len(result_a["candidates"]) == 42
    assert result_b["scope"] == result_a["scope"] == "v-plus-o"
    for result in (result_a, result_b):
        assert result["applied_o_projection_metrics"] is not None
        assert result["applied_v_projection_metrics"] is not None
    assert result_b["search_loss"] == pytest.approx(result_b["applied_calibration_loss"])
    assert result_b["search_to_applied_nrmse_gap"] == pytest.approx(0.0, abs=1e-12)
    assert result_a["search_to_applied_nrmse_gap"] != pytest.approx(0.0, abs=1e-8)


def test_fp32_native_gqa_attention_formula_is_equivalent_after_transform():
    torch.manual_seed(17)
    m = mapping()
    batch, seq, hidden = 2, 7, m.hidden_size
    x = torch.randn(batch, seq, hidden, dtype=torch.float32)
    wv = torch.randn(m.value_width, hidden, dtype=torch.float32)
    bv = torch.randn(m.value_width, dtype=torch.float32)
    wo = torch.randn(hidden, m.query_width, dtype=torch.float32)
    bo = torch.randn(hidden, dtype=torch.float32)
    probs = torch.softmax(torch.randn(batch, m.query_heads, seq, seq), dim=-1)
    gate = torch.sigmoid(torch.randn(batch, seq, m.query_heads, m.head_dim))
    sv = torch.rand(m.value_width) + 0.5
    so = sv.reshape(m.kv_heads, 1, m.head_dim).expand(
        m.kv_heads, m.repeat_factor, m.head_dim
    ).reshape(-1)
    v_new, b_new, o_new = transform_ov_weights(wv, bv, wo, so, sv, m)

    def forward(v_weight, v_bias, o_weight):
        values = (x @ v_weight.T + v_bias).reshape(
            batch, seq, m.kv_heads, m.head_dim
        ).repeat_interleave(m.repeat_factor, dim=2)
        attended = torch.einsum("bhij,bjhd->bihd", probs, values)
        return (attended * gate).reshape(batch, seq, m.query_width) @ o_weight.T + bo

    reference = forward(wv, bv, wo)
    transformed = forward(v_new, b_new, o_new)
    torch.testing.assert_close(transformed, reference, rtol=2e-5, atol=2e-5)
