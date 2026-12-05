import json

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from . import export_model as exporter


def test_offset_norm_transform_uses_gamma_plus_one():
    # The first channel has a very small effective gamma. BF16 arithmetic on
    # (gamma + 1) rounds away a material part of it.
    gamma = torch.tensor([-0.99609375, -0.9921875, 0.125], dtype=torch.bfloat16)
    scale = torch.tensor([1.296875, 0.703125, 0.5], dtype=torch.bfloat16)

    actual = exporter.transform_norm_weight(gamma, scale, offset=1.0)
    expected = (gamma.float() + 1.0) / scale.float() - 1.0
    legacy_bf16 = (gamma + 1.0) * scale.reciprocal() - 1.0

    assert actual.dtype == torch.float32
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, legacy_bf16.float())


def test_norm_bias_is_compensated_but_qkv_bias_is_not_part_of_weight_transform():
    bias = torch.tensor([0.25, -0.5], dtype=torch.bfloat16)
    scale = torch.tensor([2.0, 4.0], dtype=torch.bfloat16)

    actual = exporter.transform_norm_bias(bias, scale)
    assert actual.dtype == torch.float32
    assert torch.equal(actual, bias.float() / scale.float())


def test_qkv_transform_scales_input_columns():
    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    scale = torch.tensor([1.0, 2.0, 3.0, 4.0])

    actual = exporter.transform_linear_weight(weight, scale)
    expected = weight * scale.reshape(1, -1)

    assert torch.equal(actual, expected)
    assert torch.equal(actual[:, 0], weight[:, 0])
    assert torch.equal(actual[:, 3], weight[:, 3] * 4)


@pytest.mark.parametrize(
    "scale",
    [
        torch.tensor([1.0, 0.0]),
        torch.tensor([1.0, -1.0]),
        torch.tensor([1.0, float("nan")]),
        torch.tensor([1.0]),
    ],
)
def test_invalid_scales_are_rejected(scale):
    with pytest.raises(ValueError):
        exporter.validate_scale(scale, 2)


def _make_checkpoint(root):
    root.mkdir()
    tensors = {
        "model.language_model.layers.3.input_layernorm.weight": torch.tensor([0.1, 0.2], dtype=torch.bfloat16),
        "model.language_model.layers.3.self_attn.q_proj.weight": torch.tensor([[1.0, 2.0]], dtype=torch.float32),
        "model.language_model.layers.3.self_attn.q_proj.weight_scale": torch.tensor([[1, 2]], dtype=torch.uint8),
        "model.language_model.layers.3.self_attn.q_proj.bias": torch.tensor([0.5], dtype=torch.float32),
        "model.language_model.layers.3.self_attn.o_proj.weight": torch.tensor([[3.0, 4.0]], dtype=torch.float32),
    }
    save_file(tensors, str(root / "model.safetensors"), metadata={"format": "pt"})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1}, "weight_map": {key: "model.safetensors" for key in tensors}})
    )
    (root / "config.json").write_text('{"model_type":"synthetic"}')
    return tensors


def test_merge_replaces_only_explicit_allowlist(tmp_path):
    source = tmp_path / "source"
    original = _make_checkpoint(source)
    target = tmp_path / "target"
    key_norm = "model.language_model.layers.3.input_layernorm.weight"
    key_w = "model.language_model.layers.3.self_attn.q_proj.weight"
    key_s = "model.language_model.layers.3.self_attn.q_proj.weight_scale"
    replacements = {
        key_norm: torch.tensor([0.2, 0.3], dtype=torch.float32),
        key_w: torch.tensor([[9.0, 8.0]], dtype=torch.float32),
        key_s: torch.tensor([[7, 6]], dtype=torch.uint8),
    }

    audit = exporter.write_merged_checkpoint(source, target, replacements)

    assert audit["replacement_tensor_count"] == 3
    assert audit["unchanged_tensor_count"] == 2
    assert audit["all_non_replacement_tensors_identical"] is True
    with safe_open(target / "model.safetensors", framework="pt", device="cpu") as stream:
        assert stream.get_tensor(key_norm).dtype == torch.float32
        assert torch.equal(stream.get_tensor(key_w), replacements[key_w])
        assert torch.equal(stream.get_tensor(key_s), replacements[key_s])
        for key in original:
            if key not in replacements:
                assert torch.equal(stream.get_tensor(key), original[key])


def test_merge_refuses_unknown_replacement_key(tmp_path):
    source = tmp_path / "source"
    _make_checkpoint(source)
    with pytest.raises(KeyError, match="absent"):
        exporter.write_merged_checkpoint(
            source, tmp_path / "target", {"not.in.checkpoint": torch.ones(1)}
        )


def test_mxfp8_config_gate_requires_dynamic_group32_activations():
    valid = {
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "mixed_precision",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {
                        "num_bits": 8, "type": "float", "strategy": "group",
                        "group_size": 32, "symmetric": True, "dynamic": False,
                        "scale_dtype": "uint8",
                    },
                    "input_activations": {
                        "num_bits": 8, "type": "float", "strategy": "group",
                        "group_size": 32, "symmetric": True, "dynamic": True,
                    },
                }
            },
        }
    }
    assert exporter.validate_mixed_mxfp8_config(valid)["matching_config_groups"] == ["group_0"]

    invalid = json.loads(json.dumps(valid))
    invalid["quantization_config"]["config_groups"]["group_0"]["input_activations"]["group_size"] = 128
    with pytest.raises(ValueError, match="W8A8 MXFP8"):
        exporter.validate_mixed_mxfp8_config(invalid)


def test_storage_audit_distinguishes_fp8_signed_zero_and_dtype():
    positive_zero = torch.tensor([0], dtype=torch.uint8).view(torch.float8_e4m3fn)
    negative_zero = torch.tensor([128], dtype=torch.uint8).view(torch.float8_e4m3fn)
    assert exporter._same_storage(positive_zero, positive_zero.clone())
    assert not exporter._same_storage(positive_zero, negative_zero)
    assert not exporter._same_storage(positive_zero, positive_zero.view(torch.uint8))


def test_norm_weight_fp32_export_does_not_round_effective_gamma_back_to_bf16():
    gamma = torch.tensor([-0.99609375], dtype=torch.bfloat16)
    scale = torch.tensor([1.296875], dtype=torch.bfloat16)
    transformed = exporter.transform_norm_weight(gamma, scale)

    effective_gamma = 1.0 + transformed
    expected = (1.0 + gamma.double()) / scale.double()
    assert transformed.dtype == torch.float32
    assert torch.equal(transformed, (expected - 1.0).float())
    # For this offset in (-1, -0.5), half a storage ULP is 2**-25.
    torch.testing.assert_close(effective_gamma.double(), expected, rtol=0, atol=2**-25)
    assert not torch.equal(effective_gamma.to(torch.bfloat16), effective_gamma)
