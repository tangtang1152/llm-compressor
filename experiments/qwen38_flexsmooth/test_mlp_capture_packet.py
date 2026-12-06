import pytest
import torch

from experiments.qwen38_flexsmooth.mlp_capture import _sample_packet_valid
from experiments.qwen38_flexsmooth.mlp_storage import atomic_torch_save, tensor_hash


def test_capture_sample_packet_is_verified(tmp_path):
    tensor = torch.randn(7, 16, dtype=torch.bfloat16)
    packet = {
        "schema": 1,
        "split": "calibration",
        "layer": 3,
        "sample_index": 2,
        "sample_id": "cal-002",
        "source_hash": "source",
        "c": tensor,
        "d": tensor.clone(),
        "hashes": {"c": tensor_hash(tensor), "d": tensor_hash(tensor.clone())},
    }
    path = tmp_path / "sample.pt"
    atomic_torch_save(path, packet)
    assert _sample_packet_valid(path, "calibration", 3, 2, "cal-002", "source")
    try:
        _sample_packet_valid(path, "calibration", 3, 2, "other-id", "source")
    except ValueError:
        pass
    else:
        raise AssertionError("Mismatched sample identity must fail")


def test_validation_verifies_source_and_retained_tokens(tmp_path, monkeypatch):
    import hashlib
    import json
    from experiments.qwen38_flexsmooth import mlp_capture
    from experiments.qwen38_flexsmooth.validation_prefix import prefix_view

    tokens = [3, 8, 2]
    digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
    records = [("doc", digest, tokens)]
    retained, prefix = prefix_view(records, "dataset", 2)
    sample = {"sample_id": "doc", "token_sha256": retained[0][1], "length": 2}
    cache = {"dataset_hashes": {"validation": "dataset"}, "validation_prefix": prefix,
             "samples": {"validation": [sample]}}
    monkeypatch.setattr(mlp_capture, "_records_for_split", lambda *a, **kw: (records, "dataset"))
    ordered, _, _, observed, cap = mlp_capture._validation_records(tmp_path, cache, 2)
    assert cap == 2 and ordered[0][2] == [3, 8] and observed == prefix
    sample["token_sha256"] = digest
    with pytest.raises(ValueError, match="retained token identity"):
        mlp_capture._validation_records(tmp_path, cache, None)


def test_calibration_prefix_keeps_mask_and_token_provenance():
    import hashlib
    import json
    from .mlp_capture import _calibration_prefix

    def digest(ids):
        return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()

    records = [("long", digest([5, 4, 3]), [5, 4, 3], [0, 1, 1]),
               ("short", digest([8]), [8], [1])]
    retained, metadata = _calibration_prefix(records, "dataset", 2)
    assert retained == [("long", digest([5, 4]), [5, 4], [0, 1]), records[1]]
    assert metadata[0] == dict(sample_id="long", original_length=3, retained_length=2,
                               dropped_length=1, original_token_sha256=digest([5, 4, 3]),
                               retained_token_sha256=digest([5, 4]))
    assert metadata[1]["original_token_sha256"] == metadata[1]["retained_token_sha256"]
