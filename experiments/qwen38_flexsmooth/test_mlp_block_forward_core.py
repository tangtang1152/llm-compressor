import torch
from torch import nn
import torch.nn.functional as F

from experiments.qwen38_flexsmooth.mlp_block_forward_core import (
    MetricAccumulator,
    build_modes,
    build_variant_weights,
    quantized_mlp_forward,
)


class FakeNorm(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden) * 0.05)
        self.eps = 1e-6


class FakeMLP(nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)
        self.act_fn = F.silu


def test_build_modes_has_nosmooth_c_d_and_all_cd_cross_pairs():
    modes = build_modes()
    assert len(modes) == 9
    assert len({mode.key for mode in modes}) == 9
    assert modes[0].key == "NoSmooth"
    assert sum(mode.key.startswith("CD/") for mode in modes) == 4


def test_quantized_forward_reuses_gate_up_input_qdq_and_quantizes_down_input():
    torch.manual_seed(5)
    h, i = 32, 64
    mlp = FakeMLP(h, i)
    norm = FakeNorm(h)
    weights = {
        "gate_weight": mlp.gate_proj.weight.detach().clone(),
        "up_weight": mlp.up_proj.weight.detach().clone(),
        "down_weight": mlp.down_proj.weight.detach().clone(),
    }
    norm_weight = norm.weight.detach().clone()
    x = torch.randn(3, h)
    calls = []

    def identity_qdq(value, proxy, role):
        calls.append((proxy, role, tuple(value.shape)))
        return value.clone()

    counts = {}
    qweights, qnorm = build_variant_weights(
        weights, norm_weight, torch.ones(h), torch.ones(i), identity_qdq,
        proxy="MXFP4", device="cpu", counts=counts,
    )
    output = quantized_mlp_forward(
        mlp, norm, x, qweights, qnorm, identity_qdq, proxy="MXFP4", counts=counts,
    )
    assert output.shape == (3, h)
    assert counts["weight_qdq"] == 3
    assert counts["activation_qdq"] == 2
    assert sum(role == "input_activations" for _, role, _ in calls) == 2


def test_metric_accumulator_pools_squared_error_and_tracks_max_abs():
    metric = MetricAccumulator()
    metric.update(torch.tensor([[1.0, 2.0]]), torch.tensor([[1.0, 1.0]]))
    document = metric.update(torch.tensor([[2.0, 2.0]]), torch.tensor([[1.0, 2.0]]))
    assert document["squared_error_sum"] == 1.0
    assert document["reference_energy"] == 8.0
    result = metric.result()
    assert result["samples"] == 2
    assert result["elements"] == 4
    assert result["finite"] is True
    assert result["max_abs"] == 1.0
    assert result["squared_error_sum"] == 2.0
    assert result["reference_energy"] == 13.0
    assert result["nrmse"] == (2 / 13) ** 0.5
