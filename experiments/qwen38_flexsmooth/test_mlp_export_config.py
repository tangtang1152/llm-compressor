from experiments.qwen38_flexsmooth.mlp_export import _validate_mixed_mxfp4_config


def _group():
    return {
        "targets": ["Linear"],
        "weights": {
            "num_bits": 4, "type": "float", "strategy": "group",
            "group_size": 32, "symmetric": True,
        },
        "input_activations": {
            "num_bits": 4, "type": "float", "strategy": "group",
            "group_size": 32, "symmetric": True, "dynamic": True,
        },
    }


def test_mixed_mxfp4_config_requires_w4a4_group32():
    result = _validate_mixed_mxfp4_config({
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "config_groups": {"mxfp4": _group()},
        }
    })
    assert result["matching_mxfp4_groups"] == ["mxfp4"]


def test_mixed_mxfp4_config_rejects_w4a16():
    group = _group()
    group.pop("input_activations")
    try:
        _validate_mixed_mxfp4_config({"quantization_config": {"config_groups": {"mxfp4": group}}})
    except ValueError:
        pass
    else:
        raise AssertionError("W4A16 config must not pass the W4A4 gate")
