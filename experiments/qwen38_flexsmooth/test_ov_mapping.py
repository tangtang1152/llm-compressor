from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.qwen38_flexsmooth.ov_mapping import (
    QwenOVMapping,
    candidate_ov_scale,
    grouped_ov_scale,
    qwen35_full_attention_ov_mappings,
    transform_ov_weights,
    validate_scale_pair,
)
from experiments.qwen38_flexsmooth.ov_search import search_ov_candidates


class DummyAttention(nn.Module):
    def __init__(self, hidden, query_heads, kv_heads, head_dim):
        super().__init__()
        self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=True)
        self.o_proj = nn.Linear(query_heads * head_dim, hidden, bias=False)


class DummyLayer(nn.Module):
    def __init__(self, hidden, query_heads, kv_heads, head_dim, kind):
        super().__init__()
        self.block_type = kind
        if kind == "full_attention":
            self.self_attn = DummyAttention(hidden, query_heads, kv_heads, head_dim)


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [
                DummyLayer(64, 4, 2, 16, "linear_attention"),
                DummyLayer(64, 4, 2, 16, "full_attention"),
                DummyLayer(64, 4, 2, 16, "linear_attention"),
                DummyLayer(64, 4, 2, 16, "full_attention"),
            ]
        )
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                hidden_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
                layer_types=[
                    "linear_attention",
                    "full_attention",
                    "linear_attention",
                    "full_attention",
                ],
            )
        )


def _mapping():
    return QwenOVMapping(
        layer=3,
        name="model.language_model.layers.3.input_layernorm",
        value_path="model.language_model.layers.3.self_attn.v_proj",
        output_path="model.language_model.layers.3.self_attn.o_proj",
        query_heads=4,
        kv_heads=2,
        head_dim=16,
        hidden_size=64,
    )


def test_resolves_only_full_attention_and_checks_gqa_shapes():
    model = DummyModel()
    mappings = qwen35_full_attention_ov_mappings(model)
    assert [m.layer for m in mappings] == [1, 3]
    assert mappings[0].repeat_factor == 2
    assert mappings[0].value_width == 32
    assert mappings[0].query_width == 64
    assert mappings[0].value_path.endswith(".v_proj")
    assert mappings[0].output_path.endswith(".o_proj")
    assert qwen35_full_attention_ov_mappings(model, layers=[3])[0].layer == 3
    with pytest.raises(ValueError, match="not an executed full-attention"):
        qwen35_full_attention_ov_mappings(model, layers=[2])


@pytest.mark.parametrize("query_heads,kv_heads,head_dim", [(4, 4, 8), (4, 2, 8), (24, 4, 256)])
def test_grouped_scale_has_the_exact_contiguous_repeat(query_heads, kv_heads, head_dim):
    mapping = QwenOVMapping(
        layer=3,
        name="layer.3.input_layernorm",
        value_path="layer.3.v_proj",
        output_path="layer.3.o_proj",
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=64,
    )
    width = query_heads * head_dim
    a = torch.linspace(0.1, 3.0, width, dtype=torch.float32)
    w = torch.linspace(3.1, 0.2, width, dtype=torch.float32)
    output_scale, value_scale = grouped_ov_scale(a, w, 0.4, 0.6, mapping)
    assert output_scale.shape == (query_heads * head_dim,)
    assert value_scale.shape == (kv_heads * head_dim,)
    expected = value_scale.reshape(kv_heads, 1, head_dim).expand(
        kv_heads, query_heads // kv_heads, head_dim
    ).reshape(-1)
    assert torch.equal(output_scale, expected)
    validate_scale_pair(output_scale, value_scale, mapping)


def test_a_search_scale_is_unconstrained_but_b_is_group_constrained():
    mapping = _mapping()
    a = torch.arange(1, 65, dtype=torch.float32)
    w = torch.arange(65, 1, -1, dtype=torch.float32)
    scale_a = candidate_ov_scale("A", a, w, 0.5, 0.5, mapping)
    scale_b = candidate_ov_scale("B", a, w, 0.5, 0.5, mapping)
    assert scale_a.shape == scale_b.shape == (64,)
    assert not torch.equal(scale_a, scale_b)
    assert torch.equal(scale_b.reshape(2, 2, 16)[:, 0], scale_b.reshape(2, 2, 16)[:, 1])


def test_ov_weight_transform_is_functionally_equivalent_in_fp64():
    torch.manual_seed(23)
    batch, seq, hidden, kv_heads, query_heads, head_dim = 2, 5, 7, 2, 4, 3
    repeats = query_heads // kv_heads
    dtype = torch.float64
    mapping = QwenOVMapping(
        layer=3,
        name="layer.3.input_layernorm",
        value_path="layer.3.v_proj",
        output_path="layer.3.o_proj",
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden,
    )
    x = torch.randn(batch, seq, hidden, dtype=dtype)
    wv = torch.randn(kv_heads * head_dim, hidden, dtype=dtype)
    bv = torch.randn(kv_heads * head_dim, dtype=dtype)
    wo = torch.randn(hidden, query_heads * head_dim, dtype=dtype)
    bo = torch.randn(hidden, dtype=dtype)
    probs = torch.softmax(
        torch.randn(batch, query_heads, seq, seq, dtype=dtype), dim=-1
    )
    gate = torch.sigmoid(
        torch.randn(batch, seq, query_heads, head_dim, dtype=dtype)
    )
    sv = torch.rand(kv_heads * head_dim, dtype=dtype) + 0.5
    so = sv.reshape(kv_heads, 1, head_dim).expand(
        kv_heads, repeats, head_dim
    ).reshape(-1)

    v_new, b_new, o_new = transform_ov_weights(wv, bv, wo, so, sv, mapping)

    def forward(v_weight, v_bias, o_weight):
        values = (x @ v_weight.T + v_bias).reshape(
            batch, seq, kv_heads, head_dim
        )
        values = values.repeat_interleave(repeats, dim=2)
        attended = torch.einsum("bhij,bjhd->bihd", probs, values)
        gated = (attended * gate).reshape(batch, seq, query_heads * head_dim)
        return gated @ o_weight.T + bo

    before = forward(wv, bv, wo)
    transformed_values = (x @ v_new.T + b_new).reshape(
        batch, seq, kv_heads, head_dim
    ).repeat_interleave(repeats, dim=2)
    transformed_attended = torch.einsum(
        "bhij,bjhd->bihd", probs, transformed_values
    )
    transformed_gated = (
        transformed_attended * gate
    ).reshape(batch, seq, query_heads * head_dim)
    after = transformed_gated @ o_new.T + bo
    torch.testing.assert_close(after, before, rtol=1e-11, atol=1e-11)


class FakeObjective:
    def __init__(self, amax, wmax):
        self.amax = amax
        self.wmax = wmax
        self.device = "cpu"
        self.target = torch.linspace(0.3, 2.0, len(amax))

    def assess(self, scale, proxy, activation):
        loss = float((scale.float() - self.target).square().mean().item())
        return {"nrmse": loss, "finite": torch.isfinite(scale).all().item()}


def test_group_constrained_search_applies_the_same_scale_it_evaluates():
    mapping = _mapping()
    amax = torch.linspace(0.2, 4.0, mapping.query_width)
    wmax = torch.linspace(4.2, 0.1, mapping.query_width)
    objective_a = FakeObjective(amax, wmax)
    objective_b = FakeObjective(amax, wmax)
    a = search_ov_candidates(objective_a, mapping, "A", "MXFP8", False)
    b = search_ov_candidates(objective_b, mapping, "B", "MXFP8", False)
    assert len(a["candidates"]) == len(b["candidates"]) == 42
    assert a["output_scale"].shape == b["output_scale"].shape == (64,)
    assert a["value_scale"].shape == b["value_scale"].shape == (32,)
    assert torch.equal(
        b["output_scale"].reshape(2, 2, 16)[:, 0],
        b["output_scale"].reshape(2, 2, 16)[:, 1],
    )
    # B evaluates exactly the GQA-constrained scale that it later applies.
    assert b["search_loss"] == pytest.approx(b["applied_calibration_loss"])
    # A searches an unconstrained scale, so its applied loss is separately measured.
    assert a["applied_calibration_loss"] != pytest.approx(a["search_loss"])



def test_alpha_stage_checkpoint_resumes_without_researching_alpha(tmp_path):
    mapping = _mapping()
    objective = FakeObjective(
        torch.linspace(0.2, 4.0, mapping.query_width),
        torch.linspace(4.2, 0.1, mapping.query_width),
    )
    task = dict(layer=3, strategy="B", proxy="MXFP8", objective="W-only")
    first = search_ov_candidates(
        objective,
        mapping,
        "B",
        "MXFP8",
        False,
        checkpoint_dir=tmp_path,
        task=task,
    )
    assert (tmp_path / "alpha.json").is_file()
    assert len(first["candidates"]) == 42
    assert [row["stage"] for row in first["candidates"][:21]] == ["alpha"] * 21
    assert [row["stage"] for row in first["candidates"][21:]] == ["beta"] * 21

    resumed = search_ov_candidates(
        objective,
        mapping,
        "B",
        "MXFP8",
        False,
        checkpoint_dir=tmp_path,
        task=task,
        resume=True,
    )
    assert resumed["resumed_alpha_candidates"] == 21
    assert (resumed["alpha"], resumed["beta"]) == (first["alpha"], first["beta"])
    torch.testing.assert_close(resumed["output_scale"], first["output_scale"])
    torch.testing.assert_close(resumed["value_scale"], first["value_scale"])
