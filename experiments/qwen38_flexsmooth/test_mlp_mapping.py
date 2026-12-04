from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from experiments.qwen38_flexsmooth.mlp_mapping import (
    qwen38_mlp_mappings,
    transform_mlp_weights,
    transform_norm_weight,
)
from experiments.qwen38_flexsmooth.mlp_block_forward_core import (
    norm_forward_with_weight,
    mlp_forward_with_weights,
)


class FakeNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden) * 0.05)
        self.eps = 1e-6

    def forward(self, x):
        values = x.float()
        normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normalized * (1.0 + self.weight.float())).type_as(x)


class FakeMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act_fn = F.silu

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class FakeLayer(nn.Module):
    def __init__(self, hidden, intermediate, index):
        super().__init__()
        self.block_type = "full_attention" if index % 4 == 3 else "linear_attention"
        self.post_attention_layernorm = FakeNorm(hidden)
        self.mlp = FakeMLP(hidden, intermediate)


class FakeOuter(nn.Module):
    def __init__(self, layers=64, hidden=64, intermediate=128):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [FakeLayer(hidden, intermediate, i) for i in range(layers)]
        )
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                hidden_size=hidden,
                intermediate_size=intermediate,
                num_hidden_layers=layers,
            )
        )


def _weights(mlp):
    return {
        "gate_weight": mlp.gate_proj.weight.detach().clone(),
        "up_weight": mlp.up_proj.weight.detach().clone(),
        "down_weight": mlp.down_proj.weight.detach().clone(),
    }


def _nrmse(reference, output):
    ref = reference.double()
    out = output.double()
    return ((ref - out).square().sum() / ref.square().sum()).sqrt().item()


def test_resolve_all_64_qwen_mlp_mappings():
    model = FakeOuter()
    mappings = qwen38_mlp_mappings(model, strict_geometry=False)
    assert len(mappings) == 64
    assert mappings[0].source == "model.language_model.layers.0.post_attention_layernorm"
    assert mappings[63].gate_path.endswith("layers.63.mlp.gate_proj")
    assert {mapping.layer_type for mapping in mappings} == {"full_attention", "linear_attention"}


def test_mapping_rejects_duplicate_or_invalid_layers():
    model = FakeOuter()
    for layers in ([], [1, 1], [-1], [64]):
        try:
            qwen38_mlp_mappings(model, layers, strict_geometry=False)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected invalid layer selection to fail: {layers}")


def test_norm_weight_uses_qwen_gamma_minus_one_offset():
    weight = torch.tensor([-0.2, 0.0, 0.3], dtype=torch.float32)
    scale = torch.tensor([0.5, 2.0, 1.5], dtype=torch.float32)
    expected = (1.0 + weight) * scale.reciprocal() - 1.0
    assert torch.equal(transform_norm_weight(weight, scale), expected)


def test_c_d_and_cd_are_fp32_equivalent():
    torch.manual_seed(17)
    hidden, intermediate = 64, 128
    norm = FakeNorm(hidden).float()
    mlp = FakeMLP(hidden, intermediate).float()
    x = torch.randn(19, hidden, dtype=torch.float32)
    base = _weights(mlp)
    norm_weight = norm.weight.detach().clone()
    c = torch.rand(hidden) * 1.5 + 0.5
    d = torch.rand(intermediate) * 1.5 + 0.5

    for c_scale, d_scale in ((c, None), (None, d), (c, d)):
        transformed = transform_mlp_weights(
            base, c_scale=c_scale, d_scale=d_scale, norm_weight=norm_weight
        )
        original = mlp(norm(x))
        norm_w = transformed.get("norm_weight", norm_weight)
        changed_x = norm_forward_with_weight(norm, x, norm_w)
        changed = mlp_forward_with_weights(mlp, changed_x, transformed)
        assert _nrmse(original, changed) < 5e-6


def test_cd_up_weight_is_c_then_d_and_other_weights_follow_contract():
    torch.manual_seed(3)
    h, i = 32, 64
    weights = {
        "gate_weight": torch.randn(i, h, dtype=torch.float32),
        "up_weight": torch.randn(i, h, dtype=torch.float32),
        "down_weight": torch.randn(h, i, dtype=torch.float32),
    }
    c = torch.rand(h) + 0.5
    d = torch.rand(i) + 0.5
    transformed = transform_mlp_weights(weights, c_scale=c, d_scale=d)
    assert torch.allclose(transformed["gate_weight"], weights["gate_weight"] * c[None, :])
    expected_up = (weights["up_weight"] * d.reciprocal()[:, None]) * c[None, :]
    assert torch.allclose(transformed["up_weight"], expected_up)
    assert torch.allclose(transformed["down_weight"], weights["down_weight"] * d[None, :])


def test_d_bias_compensation_and_c_bias_invariance():
    weights = {
        "gate_weight": torch.ones(4, 3),
        "up_weight": torch.ones(4, 3),
        "down_weight": torch.ones(3, 4),
        "gate_bias": torch.tensor([1.0, 2.0, 3.0, 4.0]),
        "up_bias": torch.tensor([2.0, 4.0, 6.0, 8.0]),
        "down_bias": torch.tensor([1.0, 2.0, 3.0]),
    }
    c = torch.tensor([2.0, 2.0, 2.0])
    d = torch.tensor([2.0, 4.0, 2.0, 4.0])
    transformed = transform_mlp_weights(weights, c_scale=c, d_scale=d)
    assert torch.equal(transformed["gate_bias"], weights["gate_bias"])
    assert torch.equal(transformed["up_bias"], weights["up_bias"] * d.reciprocal())
    assert torch.equal(transformed["down_bias"], weights["down_bias"])


def test_invalid_scale_rejected():
    weights = {
        "gate_weight": torch.ones(4, 3),
        "up_weight": torch.ones(4, 3),
        "down_weight": torch.ones(3, 4),
    }
    for scale in (torch.zeros(3), torch.tensor([1.0, float("nan"), 1.0]), torch.ones(2)):
        try:
            transform_mlp_weights(weights, c_scale=scale)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid C scale should fail")


def test_strict_qwen38_geometry_resolves_without_allocating_model_weights():
    class MetaNorm(nn.Module):
        def __init__(self, hidden):
            super().__init__()
            self.weight = nn.Parameter(torch.empty(hidden, device="meta", dtype=torch.bfloat16))

    class MetaMLP(nn.Module):
        def __init__(self, hidden, intermediate):
            super().__init__()
            self.gate_proj = nn.Linear(hidden, intermediate, bias=False, device="meta", dtype=torch.bfloat16)
            self.up_proj = nn.Linear(hidden, intermediate, bias=False, device="meta", dtype=torch.bfloat16)
            self.down_proj = nn.Linear(intermediate, hidden, bias=False, device="meta", dtype=torch.bfloat16)

    class MetaLayer(nn.Module):
        def __init__(self, hidden, intermediate, index):
            super().__init__()
            self.block_type = "full_attention" if index % 4 == 3 else "linear_attention"
            self.post_attention_layernorm = MetaNorm(hidden)
            self.mlp = MetaMLP(hidden, intermediate)

    class MetaModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = nn.Module()
            self.model.language_model = nn.Module()
            self.model.language_model.layers = nn.ModuleList(
                [MetaLayer(5120, 17408, i) for i in range(64)]
            )
            self.config = SimpleNamespace(text_config=SimpleNamespace(
                hidden_size=5120, intermediate_size=17408, num_hidden_layers=64
            ))

    mappings = qwen38_mlp_mappings(MetaModel())
    assert len(mappings) == 64
    assert mappings[0].hidden_size == 5120
    assert mappings[0].intermediate_size == 17408
    assert mappings[-1].layer == 63
