import pytest
import torch
from torch import nn

from experiments.qwen38_flexsmooth.block_forward_core import (
    LINEARS, BlockMode, MetricAccumulator, build_block_modes, build_prefix_manifest,
    build_weight_variants, expected_consumers, layer_index, mode_scale,
    prepare_qkv_activation, quantized_block_forward, replay_parity_check,
    sample_activation_view, temporary_weight_variant,
    validate_qkv_weight_contract, validate_search_runs,
)


def make_runs(width=32):
    return [dict(proxy=p, objective=o,
                 scale=torch.full((width,), 1.5 if o == "W-only" else 2.0, dtype=torch.bfloat16))
            for p in ("MXFP8", "MXFP4") for o in ("W-only", "W+A")]


def fake_qdq(x, proxy, role="weights"):
    bump = 0.125 if proxy == "MXFP8" else 0.25
    return (x.float() + bump).to(x.dtype)


def make_attention():
    class FakeAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(16, 32, bias=False, dtype=torch.bfloat16)
    return FakeAttention()


def test_five_named_modes_and_six_target_format_rows():
    modes = build_block_modes()
    assert len(modes) == 6
    assert sum(m.label == "NoSmooth" for m in modes) == 2
    assert {m.target_format for m in modes} == {"W4A4", "W8A8"}
    assert {(m.proxy, m.objective) for m in modes if m.smooth} == {
        ("MXFP4", "W-only"), ("MXFP4", "W+A"),
        ("MXFP8", "W-only"), ("MXFP8", "W+A"),
    }


def test_mapping_and_consumer_contract():
    name = "model.language_model.layers.3.input_layernorm"
    assert layer_index(name) == 3
    assert expected_consumers(name) == tuple(
        f"model.language_model.layers.3.self_attn.{p}" for p in ("q_proj", "k_proj", "v_proj")
    )
    with pytest.raises(ValueError):
        layer_index("model.language_model.layers.4.input_layernorm")


def test_search_scale_contract_and_lookup():
    found = validate_search_runs(make_runs(), 32)
    assert set(found) == {(p, o) for p in ("MXFP8", "MXFP4") for o in ("W-only", "W+A")}
    no_smooth = BlockMode("NoSmooth", "MXFP8", None, False)
    smooth = BlockMode("MXFP4 W-only", "MXFP4", "W-only", True)
    assert torch.equal(mode_scale(no_smooth, found, 32, torch.bfloat16), torch.ones(32).bfloat16())
    assert torch.equal(mode_scale(smooth, found, 32, torch.bfloat16), torch.full((32,), 1.5).bfloat16())
    with pytest.raises(ValueError, match="Incomplete"):
        validate_search_runs(make_runs()[:-1], 32)


def test_w_only_and_wa_block_both_run_activation_qdq():
    x = torch.arange(64).reshape(2, 32).float().bfloat16()
    scale = torch.full((32,), 2.0).bfloat16()
    for objective in ("W-only", "W+A"):
        mode = BlockMode("NoSmooth" if objective is None else f"MXFP8 {objective}",
                     "MXFP8", objective, objective is not None)
        calls = []
        def spy(value, proxy, role="weights"):
            calls.append((proxy, role, tuple(value.shape)))
            return fake_qdq(value, proxy, role)
        result = prepare_qkv_activation(x, mode, scale, spy, "cpu")
        assert result.shape == (1, 2, 32)
        assert calls == [("MXFP8", "input_activations", (2, 32))]


def test_no_smooth_block_still_qdqs_activation():
    x = torch.randn(3, 32).bfloat16()
    calls = []
    mode = BlockMode("NoSmooth", "MXFP4", None, False)
    result = prepare_qkv_activation(x, mode, torch.ones(32).bfloat16(),
                                    lambda x, p, role="weights": (calls.append(role) or x), "cpu")
    assert result.shape == (1, 3, 32)
    assert calls == ["input_activations"]


def test_weight_variants_scale_qkv_only_and_quantize_o_without_smoothing():
    attention = make_attention()
    base = {name: getattr(attention, name).weight.detach().cpu().clone() for name in LINEARS}
    runs = validate_search_runs(make_runs(), 32)
    variants = build_weight_variants(base, runs, fake_qdq, "cpu")
    assert len(variants) == 6
    assert torch.equal(variants[("MXFP8", "W-only")]["o_proj"], variants[("MXFP8", "W+A")]["o_proj"])
    assert not torch.equal(variants[("MXFP8", "W-only")]["q_proj"], variants[("MXFP8", "W+A")]["q_proj"])
    assert not torch.equal(variants[("MXFP8", "NoSmooth")]["o_proj"], variants[("MXFP4", "NoSmooth")]["o_proj"])


def test_checkpoint_qkv_weights_match_capture():
    attention = make_attention()
    mapping = "model.language_model.layers.3.input_layernorm"
    weight = torch.cat([attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight])
    group = dict(consumers=list(expected_consumers(mapping)), consumer_rows=[64, 16, 16], weight=weight.clone())
    assert torch.equal(validate_qkv_weight_contract(attention, mapping, group), weight.cpu())


def test_weight_variant_restores_on_exception():
    attention = make_attention()
    original = {n: getattr(attention, n).weight.detach().clone() for n in LINEARS}
    variant = {n: torch.zeros_like(v) for n, v in original.items()}
    with pytest.raises(RuntimeError):
        with temporary_weight_variant(attention, variant):
            assert all(torch.count_nonzero(getattr(attention, n).weight) == 0 for n in LINEARS)
            raise RuntimeError("injected")
    for name in LINEARS:
        assert torch.equal(getattr(attention, name).weight, original[name])


def test_metric_accumulator_is_token_weighted():
    ref = torch.tensor([[[1., 2.], [3., 4.]]])
    out = torch.tensor([[[1., 1.], [3., 3.]]])
    acc = MetricAccumulator()
    assert acc.update(ref, out)["tokens"] == 2
    result = acc.result()
    assert result["samples"] == 1 and result["tokens"] == 2 and result["nmse"] > 0


def test_uniform_prefix_manifest_keeps_all_samples():
    samples = [dict(sample_id="a", length=100), dict(sample_id="b", length=10), dict(sample_id="c", length=200)]
    manifest = build_prefix_manifest(samples, 64)
    assert manifest["sample_count"] == 3
    assert manifest["retained_tokens"] == 138 and manifest["dropped_tokens"] == 172
    assert [x["sample_id"] for x in manifest["samples"]] == ["a", "b", "c"]


def test_activation_view_uses_document_prefix():
    x = torch.arange(20 * 4).reshape(20, 4).float()
    sample = dict(sample_id="b", offset=8, length=7)
    assert torch.equal(sample_activation_view(x, sample, 3), x[8:11])


def test_replay_parity_requires_exact_inputs_and_outputs():
    x = torch.randn(2, 32).bfloat16()
    y = torch.randn(1, 2, 64).bfloat16()
    assert replay_parity_check(x, x.clone(), y, y.clone())["output_equal"]
    with pytest.raises(ValueError, match="input mismatch"):
        replay_parity_check(x, x + 1, y, y)
    with pytest.raises(ValueError, match="not bit-identical"):
        replay_parity_check(x, x, y, y + 1)


@pytest.mark.parametrize("objective", [None, "W-only", "W+A"])
def test_o_proj_activation_qdq_runs_for_every_quantized_block_mode(objective):
    class TinyAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
            self.k_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
            self.v_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)
            self.o_proj = nn.Linear(32, 32, bias=False, dtype=torch.bfloat16)

        def forward(self, hidden_states, **kwargs):
            mixed = (self.q_proj(hidden_states) + self.k_proj(hidden_states) + self.v_proj(hidden_states)) / 3
            return self.o_proj(mixed), None

    attention = TinyAttention()
    variant = {name: getattr(attention, name).weight.detach().clone() for name in LINEARS}
    mode = BlockMode("NoSmooth" if objective is None else f"MXFP8 {objective}",
                     "MXFP8", objective, objective is not None)
    calls = []

    def spy(value, proxy, role="weights"):
        calls.append((proxy, role, tuple(value.shape)))
        return value

    x = torch.randn(3, 32).bfloat16()
    scale = torch.ones(32).bfloat16()
    positions = (torch.zeros(1), torch.zeros(1))
    output = quantized_block_forward(
        attention, x, mode, scale, variant, positions, None,
        torch.arange(3).view(1, -1), spy, "cpu",
    )
    assert output.shape == (1, 3, 32)
    assert [role for _, role, _ in calls] == ["input_activations", "input_activations"]
    assert calls[0][2] == (3, 32)  # one shared QKV input QDQ
    assert calls[1][2] == (3, 32)  # one o_proj input QDQ
