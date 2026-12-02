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


def test_layer_shards_keep_ragged_splits_and_verify_on_demand(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace

    import pytest

    from .run import load_capture
    from .search import QwenObjective, search
    from .storage import file_sha256, tensor_hash

    model = Qwen3_5ForConditionalGeneration().eval()
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}")
    (model_dir / "model.safetensors").write_bytes(b"test-model-files")
    index = tmp_path / "cache.json"
    splits = [
        [("cal-1", "a", [1, 2, 3]), ("cal-2", "b", [4])],
        [("val-1", "c", [5, 6])],
    ]
    result = capture(
        model, splits, index, layers=[3, 7], tokens=1, context=1,
        model_path=model_dir, dataset_hashes={"calibration": "cal", "validation": "val"},
    )
    assert result["model_files"]["model.safetensors"] == hashlib.sha256(b"test-model-files").hexdigest()
    assert [(r["sample_id"], r["offset"], r["length"]) for r in result["samples"]["calibration"]] == [
        ("cal-1", 0, 3), ("cal-2", 3, 1),
    ]
    cache = load_capture(index)
    group = cache["groups"]["model.language_model.layers.3.input_layernorm"]
    assert group["calibration"].shape == (4, 32)
    assert group["validation"].shape == (2, 32)
    assert group["sample_sha256"]["calibration"] == [
        tensor_hash(group["calibration"][:3]), tensor_hash(group["calibration"][3:]),
    ]
    shard = tmp_path / "layers/3/validation.bin"
    assert shard.stat().st_size == 2 * 32 * 4
    assert group["hashes"]["validation"] == file_sha256(shard)
    shard.write_bytes(bytes(shard.stat().st_size))

    # Search reads only calibration + weight, including on the normal mapping loop.
    calls = []
    def fixed_candidate(self, proxy, activation):
        calls.append((proxy, activation))
        metrics = self.assess(torch.ones(32), proxy, activation)
        return dict(alpha=0.0, beta=0.0, loss=metrics["nrmse"])

    monkeypatch.setattr(QwenObjective, "search", fixed_candidate)
    args = SimpleNamespace(device="cpu", batch=1, rows=16, proxies=["MXFP8"],
                           activation_cache=True, cache_mib=1, cache_dir=tmp_path)
    found = search(cache, args)
    assert len(found["groups"]) == 2 and calls == [("MXFP8", False), ("MXFP8", True)] * 2
    with pytest.raises(ValueError, match="tensor hash"):
        cache["groups"]["model.language_model.layers.3.input_layernorm"]["validation"]


def test_validation_cli_restrictions(tmp_path, monkeypatch):
    import pytest
    import sys
    from .run import main

    common = ["run", "capture", "--validation-only", "--output", str(tmp_path/"out")]
    for extra in ([], ["--data", "data.json"], ["--dataset-dir", "d", "--layers", "3"],
                  ["--dataset-dir", "d", "--resume"], ["--dataset-dir", "d", "--dtype", "float16"],
                  ["--dataset-dir", "d", "--device-map", "auto"],
                  ["--dataset-dir", "d", "--calibration-only"]):
        monkeypatch.setattr(sys, "argv", common + extra)
        with pytest.raises(SystemExit) as exc:
            main()
        assert exc.value.code == 2
    assert not (tmp_path/"out").exists()


def test_validation_sequential_shards(tmp_path, monkeypatch):
    import pytest
    from transformers import Qwen3_5Config
    from transformers import Qwen3_5ForConditionalGeneration as QwenModel
    from experiments.qwen38_flexsmooth import offload, run
    from .storage import tensor_hash

    seen = []
    original = offload.QwenSequentialRunner.run

    def observe(self, batches, before):
        assert len(batches) == 1 and len(self.subgraphs) == 65
        seen.append(batches[0]["input_ids"].tolist()[0])
        return original(self, batches, before)

    monkeypatch.setattr(offload.QwenSequentialRunner, "run", observe)
    config = Qwen3_5Config(
        text_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=64,
                         num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                         linear_num_key_heads=1, linear_num_value_heads=2,
                         linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=64,
                         rope_parameters=dict(rope_type="default", rope_theta=10000,
                                              partial_rotary_factor=1.0, mrope_section=[3,3,2])),
        vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
                           out_hidden_size=32, num_position_embeddings=16),
        architectures=["Qwen3_5ForConditionalGeneration"],
    )
    config._attn_implementation = "eager"
    model = QwenModel(config).bfloat16().eval()
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint/"config.json").write_text("{}")
    (checkpoint/"model.safetensors").write_bytes(b"checkpoint")
    records = [("first", "a", [3]), ("longer", "b", [4, 7, 8])]
    path = tmp_path / "cache.json"
    capture(model, [records], path, validation_only=True, sequential=True, model_path=checkpoint,
            context=1, tokens=1, dataset_hashes={"validation": "hash"})
    assert seen == [[3], [4, 7, 8]]
    cache = run.load_capture(path)
    assert cache["schema"] == 2 and set(cache["samples"]) == {"validation"}
    assert [(s["sample_id"],s["length"],s["offset"]) for s in cache["samples"]["validation"]] == [
        ("first",1,0), ("longer",3,1)]
    for group in cache["groups"].values():
        val = group["validation"]
        assert val.shape == (4,32) and val.dtype == torch.bfloat16
        assert set(group["hashes"]) == {"weight","validation"}
        assert group["sample_sha256"]["validation"] == [tensor_hash(val[:1]), tensor_hash(val[1:])]
    raw = json.loads(path.read_text())
    raw["capture_source_sha256"] = dict(run.P0_CALIBRATION_SOURCES, **{"offload.py":"invalid"})
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="source changed"):
        run.load_capture(path)


def test_calibration_resume_preserves_verified_prefix(tmp_path):
    from experiments.qwen38_flexsmooth.calibration import CalibrationWriter
    from experiments.qwen38_flexsmooth.storage import tensor_hash

    output = tmp_path / "cache.json"
    samples = {"calibration": [
        {"sample_id": "first", "length": 2, "offset": 0},
        {"sample_id": "second", "length": 1, "offset": 2},
    ]}
    identity = {"version": 1}
    mapping = SimpleNamespace(source="model.language_model.layers.3.input_layernorm")
    first = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3)
    second = first[:1] + 10
    writer = CalibrationWriter(output, samples, identity, resume=False)
    writer.weight(mapping, first, {})
    writer.activation(mapping.source, "calibration", 0, first)
    writer.commit(0, {}, 1, 65)
    writer.activation(mapping.source, "calibration", 1, torch.zeros_like(second))

    resumed = CalibrationWriter(output, samples, identity, resume=True)
    resumed.weight(mapping, first, {})
    assert [step["sample_id"] for step in resumed.history] == ["first"]
    resumed.activation(mapping.source, "calibration", 1, second)
    resumed.commit(1, {}, 1, 65)
    group = resumed.finish({})["groups"][mapping.source]
    assert group["hashes"]["calibration"] == tensor_hash(torch.cat((first, second)))
    assert group["sample_sha256"]["calibration"] == [tensor_hash(first), tensor_hash(second)]


def test_validation_cap_argument_scope(tmp_path, monkeypatch):
    import pytest
    import sys
    from .run import main

    for stage, extra in (("capture", []), ("capture", ["--calibration-only"]), ("evaluate", ["--validation-only"]),
                         ("capture", ["--validation-only", "--max-validation-seq-len", "0"])):
        monkeypatch.setattr(sys, "argv", ["run", stage, "--output", str(tmp_path/"out"), "--dataset-dir", "data",
                                          "--max-validation-seq-len", "20480", *extra])
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
