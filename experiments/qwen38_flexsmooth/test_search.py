import math
import os
from collections import Counter
from pathlib import Path

import pytest
import torch

from experiments.flexsmooth_proxy import benchmark_reuse
from experiments.flexsmooth_proxy.core import Objective
from .run import load_capture
from .search import QwenObjective
from .storage import tensor_hash


def check_reuse(x, w, rows, proxy, tmp_path, monkeypatch, *, spill):
    """Count actual QDQ calls, including the specific scaled slab/batch passed."""
    base = Objective(x, w, batch=1, rows=rows)
    batch_mib = x.shape[1] * x.element_size() / 1024**2
    obj = QwenObjective(x, w, batch=1, rows=rows, scratch=tmp_path,
                        cache_mib=batch_mib if spill else 64)
    counts = Counter()
    original = benchmark_reuse.qdq

    def counted(tensor, fmt, role="weights"):
        counts[(fmt, role, tensor_hash(tensor))] += 1
        return original(tensor, fmt, role)

    monkeypatch.setattr(benchmark_reuse, "qdq", counted)
    scales = (torch.ones(x.shape[1], dtype=x.dtype),
              torch.linspace(0.75, 1.25, x.shape[1]).to(x.dtype))
    for activation in (False, True):
        for scale in scales:
            reference = base.assess(scale, proxy, activation)
            assert reference["finite"]
            for enabled in (False, True):
                counts.clear()
                obj.cache_on = enabled
                actual = obj.assess(scale, proxy, activation)
                assert actual == reference
                expected = Counter(
                    (proxy, "weights", tensor_hash(slab * scale))
                    for slab in w.split(rows)
                )
                if activation:
                    repeats = 1 if enabled else math.ceil(len(w) / rows)
                    for batch in x.split(1):
                        expected[(proxy, "input_activations", tensor_hash(batch / scale))] += repeats
                assert counts == expected
                assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("proxy", ["MXFP4", "MXFP8"])
@pytest.mark.parametrize("spill", [False, True])
def test_candidate_qdq_reuse(proxy, spill, tmp_path, monkeypatch):
    generator = torch.Generator().manual_seed(23)
    x = torch.randn(3, 32, generator=generator).bfloat16()
    w = torch.randn(13, 32, generator=generator).bfloat16()
    check_reuse(x, w, 5, proxy, tmp_path, monkeypatch, spill=spill)


@pytest.mark.parametrize("proxy", ["MXFP4", "MXFP8"])
def test_w_only_reuses_scaled_activation_batches(proxy, monkeypatch):
    """W-only caches X/S once per token batch without adding Activation QDQ."""
    generator = torch.Generator().manual_seed(37)
    x = torch.randn(5, 32, generator=generator).bfloat16()
    w = torch.randn(13, 32, generator=generator).bfloat16()
    base = Objective(x, w, batch=2, rows=4)
    objective = QwenObjective(x, w, batch=2, rows=4, cache_mib=64)
    scale = torch.linspace(0.75, 1.25, 32).to(x.dtype)
    reference = base.assess(scale, proxy, activation=False)
    original_assess = benchmark_reuse.assess

    def run(cache_on):
        profile = benchmark_reuse.Sections("cpu")
        optimized_flags = []

        def profiled_assess(o, candidate_scale, candidate_proxy, activation, **kwargs):
            optimized_flags.append(kwargs["optimized"])
            return original_assess(
                o, candidate_scale, candidate_proxy, activation,
                profile=profile, **kwargs,
            )

        with monkeypatch.context() as scoped:
            scoped.setattr(benchmark_reuse, "assess", profiled_assess)
            objective.cache_on = cache_on
            result = objective.assess(scale, proxy, activation=False)
        return result, profile, optimized_flags

    cached, cached_profile, cached_flags = run(True)
    uncached, uncached_profile, uncached_flags = run(False)
    assert cached == uncached == reference
    assert cached_flags == [True]
    assert uncached_flags == [False]

    token_batches = math.ceil(len(x) / objective.batch)
    weight_slabs = math.ceil(len(w) / objective.rows)
    assert cached_profile.counts["activation_scale"] == token_batches
    assert cached_profile.counts["activation_to_device"] == token_batches
    assert uncached_profile.counts["activation_scale"] == token_batches * weight_slabs
    assert uncached_profile.counts["activation_to_device"] == token_batches * weight_slabs

    # W-only remains weight-only: reuse scaled X/S but never Activation-QDQ it.
    assert cached_profile.counts["activation_qdq"] == 0
    assert uncached_profile.counts["activation_qdq"] == 0
    assert cached_profile.counts["weight_qdq"] == weight_slabs
    assert uncached_profile.counts["weight_qdq"] == weight_slabs
    assert cached_profile.counts["gemm"] == token_batches * weight_slabs
    assert uncached_profile.counts["gemm"] == token_batches * weight_slabs


@pytest.mark.skipif(not os.getenv("QWEN_P0_CACHE"), reason="requires saved P0 capture")
def test_real_two_token_qkv(tmp_path, monkeypatch):
    cache = load_capture(Path(os.environ["QWEN_P0_CACHE"]))
    group = cache["groups"]["model.language_model.layers.3.input_layernorm"]
    x, w = group["calibration"], group["weight"]
    assert x.shape == (2, 5120) and group["consumer_rows"] == [12288, 1024, 1024]
    check_reuse(x, w, 256, "MXFP8", tmp_path, monkeypatch, spill=True)


def test_activation_cache_scope_across_mapping_proxy_and_quant_spec(monkeypatch):
    from experiments.flexsmooth_proxy import core

    g = torch.Generator().manual_seed(9)
    x = torch.randn(3, 32, generator=g).bfloat16()
    w = torch.randn(8, 32, generator=g).bfloat16()
    a = QwenObjective(x, w, batch=2, rows=4)
    b = QwenObjective(x + 1, w, batch=2, rows=4)
    scale = torch.ones(32, dtype=x.dtype)
    original = benchmark_reuse.qdq
    counts = Counter()

    def count(value, proxy, role="weights"):
        counts[role] += 1
        return original(value, proxy, role)

    monkeypatch.setattr(benchmark_reuse, "qdq", count)

    def check(objective, proxy):
        counts.clear()
        assert objective.assess(scale, proxy, True) == Objective.assess(
            objective, scale, proxy, True
        )
        assert counts == {"weights": 2, "input_activations": 2}

    check(a, "MXFP8")
    check(b, "MXFP8")
    check(b, "MXFP4")
    check(a, "MXFP8")
    # Keep the proxy label unchanged but switch its CT activation spec.
    monkeypatch.setitem(core.MXFP8, "input_activations", core.MXFP4["input_activations"])
    check(a, "MXFP8")


def test_spill_budget_and_cleanup_on_error(tmp_path, monkeypatch):
    x = torch.ones(3, 32)
    w = torch.ones(5, 32)
    obj = QwenObjective(x, w, batch=1, rows=2, cache_mib=128 / 1024**2, scratch=tmp_path)
    scale = torch.ones(32)
    original = benchmark_reuse.qdq
    calls = 0

    def fail_second_slab(tensor, proxy, role="weights"):
        nonlocal calls
        if role == "weights":
            calls += 1
            if calls == 2:
                raise RuntimeError("injected QDQ error")
        return original(tensor, proxy, role)

    monkeypatch.setattr(benchmark_reuse, "qdq", fail_second_slab)
    with pytest.raises(RuntimeError, match="injected"):
        obj.assess(scale, "MXFP8", True)
    assert not list(tmp_path.iterdir())
    obj.cache_bytes = 127
    with pytest.raises(ValueError, match="One activation batch"):
        obj.assess(scale, "MXFP8", True)
