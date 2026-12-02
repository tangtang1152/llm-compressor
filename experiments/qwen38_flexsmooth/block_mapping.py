"""Verified, document-local native Qwen attention replay for one mapping."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5TextRotaryEmbedding

from experiments.flexsmooth_proxy.core import qdq
from . import block_forward_core as core
from .parallel_search import read
from .storage import tensor_hash


def load_attention(path, mapping, device):
    config = AutoConfig.from_pretrained(path, local_files_only=True).text_config
    config._attn_implementation = "eager"
    layer = core.layer_index(mapping)
    with torch.device("meta"):
        attention = Qwen3_5Attention(config, layer)
    prefix = mapping.rsplit(".", 1)[0] + ".self_attn."
    files = read(Path(path) / "model.safetensors.index.json")["weight_map"]
    state = {}
    for key in attention.state_dict():
        name = prefix + key
        with safe_open(Path(path) / files[name], framework="pt", device="cpu") as f:
            state[key] = f.get_tensor(name)
    if any(t.dtype != torch.bfloat16 for t in state.values()):
        raise ValueError("Expected BF16 attention parameters")
    attention.load_state_dict(state, assign=True, strict=True)
    rotary = Qwen3_5TextRotaryEmbedding(config).to(device)
    return attention.eval().to(device), SimpleNamespace(config=config, rotary_emb=rotary)


@torch.inference_mode()
def mapping_result(cache, search, name, samples, cap, device, compare=False):
    attention, language = load_attention(cache["model_path"], name, device)
    group = cache["groups"][name]
    actual_group = dict(group, weight=group["weight"])
    weights = core.validate_qkv_weight_contract(attention, name, actual_group)
    if tensor_hash(weights) != search["hashes"][name]["weight"]:
        raise ValueError(f"{name}: Search weight mismatch")
    runs = core.validate_search_runs(search["groups"][name]["runs"], weights.shape[1])
    base = core.snapshot_attention_weights(attention)
    counts = Counter()

    def counted(x, fmt, role="weights"):
        counts[(fmt, role)] += 1
        return qdq(x, fmt, role)

    variants = core.build_weight_variants(base, runs, counted, device)
    full = group["validation"]
    stats = {mode.key: core.MetricAccumulator() for mode in core.build_block_modes()}
    documents = []
    for sample in samples:
        x = core.sample_activation_view(full, sample, cap)
        context = core.build_native_position_context(language, x.to(device).unsqueeze(0))
        ref = core.bf16_block_reference(attention, x, *context, device)
        rows = []
        for mode in core.build_block_modes():
            scale = core.mode_scale(mode, runs, weights.shape[1], weights.dtype)
            y = core.quantized_block_forward(attention, x, mode, scale, variants[mode.key],
                                             *context, counted, device)
            if y.shape != (1, len(x), weights.shape[1]) or y.dtype != torch.bfloat16:
                raise ValueError("Unexpected native attention output")
            if compare:
                # Independent uncached path: recompute each projection input and weight.
                handles = []
                for key in core.QKV:
                    def quantize_input(module, args, mode=mode, scale=scale):
                        return (core.prepare_qkv_activation(x, mode, scale, qdq, device),)
                    handles.append(getattr(attention, key).register_forward_pre_hook(quantize_input))
                handles.append(attention.o_proj.register_forward_pre_hook(
                    core._o_projection_qdq_hook(qdq, mode.proxy), with_kwargs=True))
                try:
                    w = {k: qdq((v*scale if mode.smooth and k in core.QKV else v).to(device), mode.proxy)
                         for k,v in base.items()}
                    with core.temporary_weight_variant(attention, w):
                        other = core.native_attention_forward(attention, x.to(device)[None], *context)
                    if not torch.equal(y, other):
                        raise ValueError(f"{name}/{mode.label}: cache parity failed")
                finally:
                    for handle in handles:
                        handle.remove()
            rows.append(dict(mode=mode.label, format=mode.target_format, scale_sha256=tensor_hash(scale),
                             **stats[mode.key].update(ref, y)))
        documents.append(dict(sample_id=sample["sample_id"], shape=list(ref.shape), dtype=str(ref.dtype),
                              activation_sha256=tensor_hash(x), results=rows))
    for fmt in core.FORMATS:
        if counts[fmt, "weights"] != 10 or counts[fmt, "input_activations"] != 6 * len(samples):
            raise ValueError("Block QDQ reuse counter mismatch")
    return dict(mapping=name, cap=cap, documents=documents, cache_parity=compare,
                weight_sha256={k:tensor_hash(v) for k,v in base.items()},
                counts={f"{fmt}/{role}":v for (fmt,role),v in counts.items()},
                summary=[dict(mode=m.label, format=m.target_format, **stats[m.key].result())
                         for m in core.build_block_modes()])
