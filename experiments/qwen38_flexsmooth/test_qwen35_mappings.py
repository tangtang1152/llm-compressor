from types import SimpleNamespace

import pytest
import torch
from torch import nn

from llmcompressor.modifiers.transform.flex_smooth.mappings import (
    apply_scales,
    scale_norm_weight,
)
from llmcompressor.modifiers.transform.flex_smooth.qwen35 import (
    qwen35_full_attention_layers,
    qwen35_full_attention_qkv_mappings,
    qwen35_layer_types,
)


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width) * 0.1)

    def forward(self, x):
        normalized = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)
        return normalized * (1.0 + self.weight)


class DummyAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width * 2, bias=True)
        self.k_proj = nn.Linear(width, width, bias=True)
        self.v_proj = nn.Linear(width, width, bias=True)


class DummyDecoderLayer(nn.Module):
    def __init__(self, width, block_type):
        super().__init__()
        self.block_type = block_type
        self.input_layernorm = Qwen3_5RMSNorm(width)
        if block_type == "full_attention":
            self.self_attn = DummyAttention(width)
        else:
            self.linear_attn = nn.Identity()


class DummyModel(nn.Module):
    def __init__(self, layer_types, width=8, interval=None):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [DummyDecoderLayer(width, kind) for kind in layer_types]
        )
        text_config = SimpleNamespace(
            hidden_size=width, num_hidden_layers=len(layer_types)
        )
        if layer_types is not None:
            text_config.layer_types = list(layer_types)
        if interval is not None:
            text_config.full_attention_interval = interval
        self.config = SimpleNamespace(text_config=text_config)


def _types():
    return [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]


def test_resolves_only_executed_full_attention_layers():
    model = DummyModel(_types())
    assert qwen35_full_attention_layers(model) == (3, 7)
    mappings = qwen35_full_attention_qkv_mappings(model)
    assert [mapping.source for mapping in mappings] == [
        "model.language_model.layers.3.input_layernorm",
        "model.language_model.layers.7.input_layernorm",
    ]
    assert all(mapping.source_weight_offset == 1.0 for mapping in mappings)
    assert mappings[0].consumers == (
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
    )


def test_supports_explicit_subset_and_rejects_linear_layer():
    model = DummyModel(_types())
    assert len(qwen35_full_attention_qkv_mappings(model, layers=[3])) == 1
    with pytest.raises(ValueError, match="not an executed full-attention"):
        qwen35_full_attention_qkv_mappings(model, layers=[2])


def test_interval_fallback_is_cross_checked_against_layer_modules():
    types = _types()
    model = DummyModel(types, interval=4)
    del model.config.text_config.layer_types
    assert qwen35_layer_types(model) == tuple(types)


def test_layer_type_count_mismatch_is_rejected():
    model = DummyModel(_types())
    model.config.text_config.layer_types.pop()
    with pytest.raises(ValueError, match="entries for"):
        qwen35_layer_types(model)


def test_offset_norm_scale_preserves_effective_gamma():
    weight = torch.tensor([0.25, -0.2, 0.1])
    scale = torch.tensor([2.0, 0.5, 4.0])
    updated = scale_norm_weight(weight, scale, offset=1.0)
    torch.testing.assert_close(1.0 + updated, (1.0 + weight) / scale)


def test_qkv_weight_and_offset_norm_transform_are_functionally_equivalent():
    torch.manual_seed(7)
    model = DummyModel(_types())
    mapping = qwen35_full_attention_qkv_mappings(model, layers=[3])[0]
    norm = model.get_submodule(mapping.source)
    q_proj = model.get_submodule(mapping.consumers[0])
    x = torch.randn(2, 5, 8)
    before = q_proj(norm(x))
    old_weight = q_proj.weight.detach().clone()
    old_bias = q_proj.bias.detach().clone()
    scale = torch.rand(8) + 0.5

    apply_scales(model, mapping, scale)

    after = q_proj(norm(x))
    torch.testing.assert_close(after, before, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(q_proj.weight, old_weight * scale.reshape(1, -1))
    torch.testing.assert_close(q_proj.bias, old_bias)


def test_default_norm_scaling_keeps_existing_standard_norm_semantics():
    weight = torch.tensor([0.25, -0.2, 0.1])
    scale = torch.tensor([2.0, 0.5, 4.0])
    torch.testing.assert_close(scale_norm_weight(weight, scale), weight / scale)


def test_bf16_offset_norm_parameter_is_promoted_to_fp32():
    model = DummyModel(_types()).to(dtype=torch.bfloat16)
    mapping = qwen35_full_attention_qkv_mappings(model, layers=[3])[0]
    norm = model.get_submodule(mapping.source)
    with torch.no_grad():
        norm.weight[0] = torch.tensor(-0.99609375, dtype=torch.bfloat16)
    original = norm.weight.detach().clone()
    scale = torch.tensor(
        [1.296875, 0.703125, 1.0, 1.125, 0.875, 1.25, 0.75, 1.5],
        dtype=torch.bfloat16,
    )

    apply_scales(model, mapping, scale)

    expected = (original.float() + 1.0) / scale.float() - 1.0
    assert norm.weight.dtype == torch.float32
    assert torch.equal(norm.weight, expected)
    assert model.get_submodule(mapping.consumers[0]).weight.dtype == torch.bfloat16
