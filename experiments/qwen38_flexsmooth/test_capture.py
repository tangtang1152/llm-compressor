import json
from types import SimpleNamespace

import torch
from torch import nn

from experiments.qwen38_flexsmooth.capture import capture, split_records


class Qwen3_5RMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return x * (1.0 + self.weight)


class Attention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.q_proj = nn.Linear(width, width * 2, bias=False)
        self.k_proj = nn.Linear(width, width, bias=False)
        self.v_proj = nn.Linear(width, width, bias=False)


class Layer(nn.Module):
    def __init__(self, width, block_type):
        super().__init__()
        self.block_type = block_type
        self.input_layernorm = Qwen3_5RMSNorm(width)
        if block_type == "full_attention":
            self.self_attn = Attention(width)
        else:
            self.linear_attn = nn.Identity()

    def forward(self, hidden_states):
        x = self.input_layernorm(hidden_states)
        if self.block_type == "full_attention":
            self.self_attn.q_proj(x)
            self.self_attn.k_proj(x)
            self.self_attn.v_proj(x)
        return hidden_states


class Qwen3_5ForConditionalGeneration(nn.Module):
    def __init__(self):
        super().__init__()
        types_ = [
            "full_attention" if (index + 1) % 4 == 0 else "linear_attention"
            for index in range(64)
        ]
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = nn.ModuleList(
            [Layer(32, kind) for kind in types_]
        )
        self.config = SimpleNamespace(
            architectures=["Qwen3_5ForConditionalGeneration"],
            text_config=SimpleNamespace(
                hidden_size=32,
                num_hidden_layers=64,
                layer_types=types_,
            ),
        )

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        hidden = torch.nn.functional.one_hot(input_ids % 32, num_classes=32).float()
        for layer in self.model.language_model.layers:
            hidden = layer(hidden)
        return hidden


def test_direct_capture_records_shared_qkv_inputs(tmp_path):
    model = Qwen3_5ForConditionalGeneration().eval()
    splits = [
        [(0, "calibration-doc", list(range(8)))],
        [(1, "validation-doc", list(range(8, 16)))],
    ]
    output = tmp_path / "cache.pt"
    cache = capture(
        model,
        splits,
        output,
        tokens=8,
        context=8,
        device="cpu",
        model_path="/fake/Qwen3.8-27B",
        seed=1234,
        sequential=False,
    )
    assert output.exists()
    assert len(cache["groups"]) == 16
    group = cache["groups"]["model.language_model.layers.3.input_layernorm"]
    assert group["consumers"] == [
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
    ]
    assert group["calibration"].shape == (8, 32)
    assert group["validation"].shape == (8, 32)
    assert group["source_weight_offset"] == 1.0


def test_chat_and_text_split_into_token_ids(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"hello": 0, "world": 1})),
        chat_template="{{ messages[0]['content'] }}",
    )
    path = tmp_path / "documents.json"
    path.write_text(json.dumps([
        {"messages": [{"role": "user", "content": "hello"}]},
        {"text": "world"},
    ]))
    calibration, validation = split_records(path, tokenizer)
    assert len(calibration) == len(validation) == 1
    assert sorted([calibration[0][2], validation[0][2]]) == [[0], [1]]
