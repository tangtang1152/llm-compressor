"""Explicit experiment manifest for the Qwen3.8-27B mixed-MXFP baseline."""

from copy import deepcopy

from llmcompressor.modifiers.transform.flex_smooth.qwen35 import (
    qwen35_full_attention_layers,
    qwen35_layer_types,
)


MANIFEST = {
    "schema_version": 1,
    "experiment": "qwen38-flexsmooth",
    "model": {
        "name": "Qwen3.8-27B",
        "architecture": "Qwen3_5ForConditionalGeneration",
        "decoder_root": "model.language_model.layers",
        "expected_decoder_layers": 64,
        "expected_full_attention_layers": 16,
        "expected_linear_attention_layers": 48,
    },
    "baseline_quantization": {
        "mlp.gate_proj": {"weights": "MXFP4", "activations": "MXFP4"},
        "mlp.up_proj": {"weights": "MXFP4", "activations": "MXFP4"},
        "mlp.down_proj": {"weights": "MXFP4", "activations": "MXFP4"},
        "self_attn.q_proj": {"weights": "MXFP8", "activations": "MXFP8"},
        "self_attn.k_proj": {"weights": "MXFP8", "activations": "MXFP8"},
        "self_attn.v_proj": {"weights": "MXFP8", "activations": "MXFP8"},
        "self_attn.o_proj": {"weights": "MXFP8", "activations": "MXFP8"},
        "linear_attn.in_proj_qkv": {"weights": "MXFP8", "activations": "MXFP8"},
        "linear_attn.in_proj_z": {"weights": "MXFP8", "activations": "MXFP8"},
        "linear_attn.out_proj": {"weights": "MXFP8", "activations": "MXFP8"},
        "linear_attn.in_proj_a": {"weights": "BF16", "activations": "BF16"},
        "linear_attn.in_proj_b": {"weights": "BF16", "activations": "BF16"},
        "mtp": {"weights": "BF16", "activations": "BF16"},
    },
    "stages": {
        "P0": {
            "name": "official-full-attention-qkv",
            "mapping": "input_layernorm -> self_attn.q_proj/k_proj/v_proj",
            "source_weight_offset": 1.0,
            "layer_type": "full_attention",
            "weight_format": "MXFP8",
            "activation_format": "MXFP8",
            "objectives": ["W-only", "W+A"],
            "layers": "all executed full_attention layers",
        },
        "P1": {
            "status": "planned-not-enabled",
            "mappings": {
                "gdn-input": {
                    "source": "input_layernorm",
                    "source_weight_offset": 1.0,
                    "compensation_consumers": [
                        "linear_attn.in_proj_qkv",
                        "linear_attn.in_proj_z",
                        "linear_attn.in_proj_a",
                        "linear_attn.in_proj_b",
                    ],
                    "quantized_consumers": [
                        "linear_attn.in_proj_qkv",
                        "linear_attn.in_proj_z",
                    ],
                    "bf16_compensation_only": [
                        "linear_attn.in_proj_a",
                        "linear_attn.in_proj_b",
                    ],
                    "format_variants": ["MXFP8 W8A8", "MXFP4 W4A4"],
                },
                "gdn-output": {
                    "source": "linear_attn.norm",
                    "source_weight_offset": 0.0,
                    "consumer": "linear_attn.out_proj",
                    "format_variants": ["MXFP8 W8A8", "MXFP4 W4A4"],
                },
                "mlp-norm-linear": {
                    "source": "post_attention_layernorm",
                    "source_weight_offset": 1.0,
                    "consumers": ["mlp.gate_proj", "mlp.up_proj"],
                    "format": "MXFP4 W4A4",
                },
                "mlp-up-down": {
                    "gate": "mlp.gate_proj",
                    "up": "mlp.up_proj",
                    "down": "mlp.down_proj",
                    "format": "MXFP4 W4A4",
                },
                "full-attention-qkv-format-sweep": {
                    "mapping": "same as P0",
                    "format_variants": ["MXFP8 W8A8", "MXFP4 W4A4"],
                },
                "full-attention-ov": {
                    "source": "self_attn.v_proj",
                    "consumer": "self_attn.o_proj",
                    "format_variants": ["MXFP8 W8A8", "MXFP4 W4A4"],
                    "note": "GQA value scale must be repeated across query heads",
                },
            },
        },
    },
}


def resolved_manifest(model):
    """Validate the known Qwen3.8 layer layout and return an immutable snapshot."""
    architectures = getattr(model.config, "architectures", None) or []
    if architectures and "Qwen3_5ForConditionalGeneration" not in architectures:
        raise ValueError(
            "Expected Qwen3.8 text architecture Qwen3_5ForConditionalGeneration, "
            f"got {architectures}"
        )
    layer_types = qwen35_layer_types(model)
    full_layers = qwen35_full_attention_layers(model)
    linear_layers = tuple(
        index for index, value in enumerate(layer_types) if value == "linear_attention"
    )
    expected = MANIFEST["model"]
    actual = {
        "decoder_layers": len(layer_types),
        "full_attention_layers": len(full_layers),
        "linear_attention_layers": len(linear_layers),
    }
    required = {
        "decoder_layers": expected["expected_decoder_layers"],
        "full_attention_layers": expected["expected_full_attention_layers"],
        "linear_attention_layers": expected["expected_linear_attention_layers"],
    }
    if actual != required:
        raise ValueError(
            f"Qwen3.8-27B layer layout mismatch: expected {required}, got {actual}"
        )
    result = deepcopy(MANIFEST)
    result["resolved"] = {
        **actual,
        "full_attention_layer_indices": list(full_layers),
        "linear_attention_layer_indices": list(linear_layers),
    }
    return result
