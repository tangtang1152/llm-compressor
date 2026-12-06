import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from . import mlp_capture as capture
from . import offload
from .mlp_sampling import TASK_TYPES, task_balanced_selection
from .mlp_storage import atomic_json, file_sha256, object_hash, tensor_hash


@pytest.mark.parametrize(("split", "capacities", "expected"), [
    ("calibration", [284, 700, 600, 1000], 284),
    ("validation", [258, 700, 600, 1000], 258),
    ("calibration", [700, 600, 17, 1000], 17),
    ("validation", [650, 600, 800, 900], 512),
])
def test_dynamic_plan(split, capacities, expected):
    samples = []
    offset = 0
    for task, size in zip(TASK_TYPES, capacities):
        samples.append(dict(sample_id=task, token_sha256=f"{split}-{task}", length=size, offset=offset))
        offset += size
    categories = {t: t for t in TASK_TYPES}
    plan, rows, positions = task_balanced_selection(samples, categories, split=split)
    assert (plan, rows, positions) == task_balanced_selection(samples, categories, split=split)
    assert plan["requested_budget"] == 512
    assert plan["effective_budget"] == expected
    assert plan["available_tokens_per_task"] == dict(zip(TASK_TYPES, capacities))
    assert plan["task_counts"] == dict.fromkeys(TASK_TYPES, expected)
    assert plan["budget"] == len(set(plan["ids"])) == 4 * expected
    for row, pos in zip(rows, positions):
        assert len(set(pos)) == len(pos) == plan["selected_tokens_per_document"][row["sample_id"]]
        assert all(0 <= i < row["source_length"] for i in pos)
        assert hashlib.sha256(json.dumps(pos, separators=(",", ":")).encode()).hexdigest() == row["selected_positions_sha256"]


def test_missing_task_fails_explicitly():
    with pytest.raises(ValueError, match="empty task stratum"):
        task_balanced_selection([dict(sample_id="g", length=5, offset=0)], {"g": "general"})


def test_sparse_capture_and_resume(tmp_path, monkeypatch):
    # Exercise the actual hooks, sample files, aggregation and resume checks
    # with deterministic full-document inputs and a tiny CPU model.
    cache = dict(schema=2, kind="real", experiment_manifest={"experiment": "qwen38-flexsmooth"},
                 model_sha256="model", model_path="model", model_files={})
    cache_path = tmp_path / "cache.json"
    atomic_json(cache_path, cache)
    records = {}
    for split, lengths in [("calibration", [5, 20, 20, 20]), ("validation", [3, 16, 16, 16])]:
        records[split] = [(f"{split}-{task}", f"{split}-{task}-hash", list(range(n)), [1] * n)
                          for task, n in zip(TASK_TYPES, lengths)]
    monkeypatch.setattr(capture, "_ordered_calibration_records", lambda *a: (records["calibration"], "cal"))
    monkeypatch.setattr(capture, "_validation_records", lambda *a: (records["validation"], [], "val", {}, 20))
    monkeypatch.setattr(capture, "load_task_categories", lambda d, split, path: (
        {r[0]: task for r, task in zip(records[split], TASK_TYPES)}, "task-hash"))
    monkeypatch.setattr(capture, "checkpoint_hashes", lambda path: {})
    model = torch.nn.Module().eval()
    model.config = SimpleNamespace()
    for name in ["gate", "up", "down", "norm"]:
        setattr(model, name, torch.nn.Identity())
    mapping = SimpleNamespace(layer=0, key="layer-00", norm_path="norm", gate_path="gate",
                              up_path="up", down_path="down", hidden_size=1, intermediate_size=2,
                              metadata=lambda: {"layer": 0})
    monkeypatch.setattr(capture, "_load_model", lambda *a: model)
    monkeypatch.setattr(capture, "qwen38_mlp_mappings", lambda *a: [mapping])
    monkeypatch.setattr(capture, "_weight_hashes", lambda *a: {})
    forwarded = []

    class Runner:
        def __init__(self, *args):
            pass

        def run(self, batches, callback):
            x = batches[0]["input_ids"].unsqueeze(-1).bfloat16()
            forwarded.append(x.shape[1])
            model.norm(x)
            model.gate(x)
            model.up(x)
            model.down(x.repeat(1, 1, 2))

    monkeypatch.setattr(offload, "QwenSequentialRunner", Runner)
    out = tmp_path / "capture"
    args = (cache_path, cache_path, tmp_path, out)
    manifest = capture.capture_mlp(*args, keep_samples=True)
    assert forwarded == [5, 20, 20, 20, 3, 16, 16, 16]
    assert manifest["task_map_sha256"] == "task-hash"
    assert manifest["selection"]["source_samples_sha256"] != manifest["validation_selection"]["source_samples_sha256"]
    assert set(manifest["selection"]["ids"]).isdisjoint(manifest["validation_selection"]["ids"])
    shard = torch.load(out / "layers/layer-00.pt", weights_only=True)
    for split, plan_key, keys in [("calibration", "selection", {"c": "calibration_c", "d": "calibration_d"}),
                                  ("validation", "validation_selection", {"pre_norm": "validation_pre_norm"})]:
        plan = manifest[plan_key]
        for index, row in enumerate(plan["documents"]):
            packet = torch.load(capture._sample_file(out, split, 0, index), weights_only=True)
            assert {k for k, v in packet.items() if isinstance(v, torch.Tensor)} == keys.keys()
            for key in keys:
                assert packet[key][:, 0].tolist() == row["selected_positions"]
                assert packet["hashes"][key] == tensor_hash(packet[key])
        for key in keys.values():
            tensor = shard[key]
            assert tensor.shape == (plan["budget"], 2 if key == "calibration_d" else 1)
            assert shard["hashes"][key] == tensor_hash(tensor)
    assert file_sha256(out / "layers/layer-00.pt") == manifest["layer_records"]["0"]["sha256"]
    assert capture.capture_mlp(*args, resume=True)["identity"] == manifest["identity"]
    assert len(forwarded) == 8
    legacy = {k: v for k, v in manifest.items() if k not in ("manifest_sha256", "layer_records", "identity")}
    for key in ["selection", "validation_selection"]:
        legacy[key] = {k: v for k, v in legacy[key].items() if k not in (
            "budget_policy", "requested_budget", "effective_budget", "available_tokens_per_task",
            "source_samples_sha256", "selected_tokens_per_document")}
    legacy.update(identity=object_hash(legacy), layer_records=manifest["layer_records"])
    atomic_json(out / "mlp_capture.json", dict(legacy, manifest_sha256=object_hash(legacy)))
    with pytest.raises(ValueError, match="incompatible identity"):
        capture.capture_mlp(*args, resume=True)
    (out / "mlp_capture.json").unlink()
    atomic_json(out / "progress.json", {"identity": legacy["identity"], "completed": {}})
    with pytest.raises(ValueError, match="progress has incompatible"):
        capture.capture_mlp(*args, resume=True)
    val_id, _, val_ids, val_mask = records["validation"][0]
    records["validation"][0] = (val_id, records["calibration"][0][1], val_ids, val_mask)
    with pytest.raises(ValueError, match="overlap on token_sha256"):
        capture.capture_mlp(*args, resume=True)
    records["validation"][0] = records["calibration"][0]
    with pytest.raises(ValueError, match="overlap on sample_id"):
        capture.capture_mlp(*args, resume=True)
