import torch
from torch import nn
import torch.nn.functional as F

from experiments.qwen38_flexsmooth.mlp_block_forward_core import (
    norm_gamma_precision_diagnostics,
    transform_block_weights,
    transform_norm_weight,
    transform_norm_weight_legacy_storage_dtype,
)
from experiments.qwen38_flexsmooth.mlp_block_forward_core import transform_equivalence


def _nrmse(reference, output):
    ref = reference.float()
    out = output.float()
    return ((ref - out).square().sum() / ref.square().sum().clamp_min(1e-30)).sqrt().item()


def test_bf16_gamma_minus_one_transform_retains_small_effective_gamma():
    weight = torch.tensor([0.0, -0.75, 0.0], dtype=torch.bfloat16)
    scale = torch.tensor([100.0, 1.703125, 0.5], dtype=torch.bfloat16)

    transformed = transform_norm_weight(weight, scale)
    target_gamma = (1.0 + weight.float()) / scale.float()

    assert transformed.dtype == torch.float32
    torch.testing.assert_close(1.0 + transformed, target_gamma, rtol=1e-6, atol=5e-8)

    legacy = transform_norm_weight_legacy_storage_dtype(weight, scale)
    legacy_gamma = 1.0 + legacy.float()
    relative_error = (legacy_gamma - target_gamma).abs() / target_gamma.abs().clamp_min(1e-12)
    assert relative_error[0].item() > 0.10


def test_transform_mlp_weights_keeps_linear_bf16_but_norm_offset_fp32():
    torch.manual_seed(7)
    hidden, intermediate = 16, 32
    weights = {
        "gate_weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
        "up_weight": torch.randn(intermediate, hidden, dtype=torch.bfloat16),
        "down_weight": torch.randn(hidden, intermediate, dtype=torch.bfloat16),
    }
    norm_weight = torch.zeros(hidden, dtype=torch.bfloat16)
    c_scale = torch.full((hidden,), 30.0, dtype=torch.bfloat16)

    transformed = transform_block_weights(
        weights, c_scale=c_scale, norm_weight=norm_weight
    )

    assert transformed["gate_weight"].dtype == torch.bfloat16
    assert transformed["up_weight"].dtype == torch.bfloat16
    assert transformed["down_weight"].dtype == torch.bfloat16
    assert transformed["norm_weight"].dtype == torch.float32
    torch.testing.assert_close(
        1.0 + transformed["norm_weight"],
        (1.0 + norm_weight.float()) / c_scale.float(),
        rtol=1e-6,
        atol=5e-8,
    )


def test_gamma_precision_report_matches_legacy_and_corrected_paths():
    weight = torch.tensor([0.0, -0.75, 0.0], dtype=torch.bfloat16)
    scale = torch.tensor([100.0, 1.703125, 0.5], dtype=torch.bfloat16)
    report = norm_gamma_precision_diagnostics(weight, scale)

    assert report["channels"] == 3
    assert report["legacy_gamma_nrmse"] > 0.0005
    assert report["legacy_channels_rel_error_gt_10pct"] >= 1
    assert report["corrected_gamma_nrmse"] < 1e-6


class _FakeNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros((hidden,), dtype=torch.bfloat16)
        )
        self.eps = 1e-6


class _FakeMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False, dtype=torch.bfloat16)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False, dtype=torch.bfloat16)
        self.act_fn = F.silu


def test_block_equivalence_is_fixed_by_fp32_norm_offset_not_formula_change():
    torch.manual_seed(11)
    hidden, intermediate = 16, 32
    norm = _FakeNorm(hidden)
    mlp = _FakeMLP(hidden, intermediate)
    base_weights = {
        "gate_weight": mlp.gate_proj.weight.detach().clone(),
        "up_weight": mlp.up_proj.weight.detach().clone(),
        "down_weight": mlp.down_proj.weight.detach().clone(),
    }
    pre_norm = torch.randn(24, hidden, dtype=torch.bfloat16)
    c_scale = torch.full((hidden,), 30.0, dtype=torch.bfloat16)

    reference, corrected = transform_equivalence(
        mlp, norm, pre_norm, base_weights, norm.weight.detach(),
        c_scale, None, dtype=torch.bfloat16,
    )
    legacy_reference, legacy = transform_equivalence(
        mlp, norm, pre_norm, base_weights, norm.weight.detach(),
        c_scale, None, dtype=torch.bfloat16, legacy_norm=True,
    )

    assert torch.equal(reference, legacy_reference)
    assert _nrmse(reference, corrected) < _nrmse(reference, legacy) * 0.1


def test_d_only_path_does_not_promote_norm_parameter():
    weights = {
        "gate_weight": torch.ones((4, 3), dtype=torch.bfloat16),
        "up_weight": torch.ones((4, 3), dtype=torch.bfloat16),
        "down_weight": torch.ones((3, 4), dtype=torch.bfloat16),
    }
    norm_weight = torch.zeros(3, dtype=torch.bfloat16)
    d_scale = torch.full((4,), 2.0, dtype=torch.bfloat16)
    transformed = transform_block_weights(
        weights, d_scale=d_scale, norm_weight=norm_weight
    )
    assert transformed["norm_weight"].dtype == torch.bfloat16
