from types import SimpleNamespace

import pytest
import torch
from torch import nn

from experiments.qwen38_flexsmooth.manifest import resolved_manifest


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))


class DecoderLayer(nn.Module):
    def __init__(self, layer_type, width):
        super().__init__()
        self.block_type = layer_type
        self.input_layernorm = Qwen3_5RMSNorm(width)


class Model(nn.Module):
    def __init__(self, architecture="Qwen3_5ForConditionalGeneration"):
        super().__init__()
        types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(64)
        ]
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [DecoderLayer(kind, 8) for kind in types]
        )
        self.config = SimpleNamespace(
            architectures=[architecture],
            text_config=SimpleNamespace(
                hidden_size=8,
                num_hidden_layers=64,
                layer_types=types,
            ),
        )


def test_manifest_resolves_expected_qwen38_layer_layout():
    manifest = resolved_manifest(Model())
    assert manifest["resolved"]["decoder_layers"] == 64
    assert manifest["resolved"]["full_attention_layers"] == 16
    assert manifest["resolved"]["linear_attention_layers"] == 48
    assert manifest["stages"]["P0"]["source_weight_offset"] == 1.0


def test_manifest_rejects_wrong_architecture():
    with pytest.raises(ValueError, match="Expected Qwen3.8 text architecture"):
        resolved_manifest(Model("Qwen3_5MoeForConditionalGeneration"))
