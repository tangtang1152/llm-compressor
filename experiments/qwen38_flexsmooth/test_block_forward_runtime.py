import pytest

from . import block_forward_runtime as runtime
from .block_forward_runtime import (
    annotate_cache_parity, assign_tasks, normalize_cache_parity_packet, validate_cards,
)


def test_cache_parity_not_run_is_not_reported_as_failure():
    result = annotate_cache_parity({"cache_parity": False})
    assert result["cache_parity"] is None
    assert result["cache_parity_status"] == "not_run"


def test_cache_parity_pass_is_preserved():
    result = annotate_cache_parity({"cache_parity": True})
    assert result["cache_parity"] is True
    assert result["cache_parity_status"] == "passed"


@pytest.mark.parametrize(
    ("cards", "expected"),
    [
        (["4", "5"], {"4": ["a", "c", "e"], "5": ["b", "d"]}),
        (["4", "5", "6", "7"], {
            "4": ["a", "e"], "5": ["b"], "6": ["c"], "7": ["d"]
        }),
    ],
)
def test_mapping_assignment_is_balanced_and_complete(cards, expected):
    result = assign_tasks(["a", "b", "c", "d", "e"], cards)
    assert result == expected
    flattened = [name for values in result.values() for name in values]
    assert sorted(flattened) == ["a", "b", "c", "d", "e"]


def test_card_validation_rejects_empty_duplicate_and_non_numeric_ids():
    with pytest.raises(ValueError, match="At least one"):
        validate_cards([])
    with pytest.raises(ValueError, match="unique"):
        validate_cards(["4", "4"])
    with pytest.raises(ValueError, match="unique"):
        validate_cards(["04", "4"])
    with pytest.raises(ValueError, match="decimal"):
        validate_cards(["npu4"])
    assert validate_cards([4, "5"]) == ("4", "5")
    assert validate_cards(["04", "5"]) == ("4", "5")


def test_legacy_checkpoint_metadata_migration_does_not_touch_metrics(monkeypatch):
    monkeypatch.setattr(
        runtime.base,
        "object_hash",
        lambda result: f"{result.get('cache_parity')}:{result.get('cache_parity_status')}",
    )
    metrics = {"nmse": 0.125, "cache_parity": False}
    packet = {"result": metrics, "digest": "False:None"}
    assert normalize_cache_parity_packet(packet)
    assert packet["result"]["cache_parity"] is None
    assert packet["result"]["cache_parity_status"] == "not_run"
    assert packet["result"]["nmse"] == 0.125
    assert packet["digest"] == "None:not_run"
    assert not normalize_cache_parity_packet(packet)


def test_legacy_checkpoint_migration_refuses_bad_digest(monkeypatch):
    monkeypatch.setattr(runtime.base, "object_hash", lambda result: "expected")
    packet = {"result": {"cache_parity": False}, "digest": "wrong"}
    with pytest.raises(ValueError, match="digest mismatch"):
        normalize_cache_parity_packet(packet)
