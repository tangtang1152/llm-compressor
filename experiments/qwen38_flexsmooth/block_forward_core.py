"""Numerical core for Qwen3.8 Full-Attention Subgraph Block Forward.

Attention, RoPE, masking and GQA remain native Qwen/Transformers operations.
The runner injects the existing compressed-tensors QDQ function and supplies
captured Validation activations plus the saved Search scales.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
import math
from typing import Any

import torch
from torch import Tensor, nn

QKV = ("q_proj", "k_proj", "v_proj")
LINEARS = (*QKV, "o_proj")
FORMATS = {"MXFP8": "W8A8", "MXFP4": "W4A4"}
OBJECTIVES = ("W-only", "W+A")
FULL_ATTENTION_LAYERS = tuple(range(3, 64, 4))
EPS = 1e-30


@dataclass(frozen=True)
class BlockMode:
    label: str
    proxy: str
    objective: str | None
    smooth: bool

    @property
    def target_format(self) -> str:
        return FORMATS[self.proxy]

    @property
    def key(self) -> tuple[str, str]:
        return self.proxy, self.objective or "NoSmooth"


def build_block_modes() -> tuple[BlockMode, ...]:
    """Five named modes; NoSmooth is evaluated for both target formats."""
    modes = []
    for proxy in ("MXFP8", "MXFP4"):
        modes.append(BlockMode("NoSmooth", proxy, None, False))
        modes.extend(BlockMode(f"{proxy} {obj}", proxy, obj, True) for obj in OBJECTIVES)
    return tuple(modes)


def expected_mapping_names() -> tuple[str, ...]:
    return tuple(f"model.language_model.layers.{i}.input_layernorm" for i in FULL_ATTENTION_LAYERS)


def layer_index(mapping: str) -> int:
    prefix, suffix = "model.language_model.layers.", ".input_layernorm"
    if not mapping.startswith(prefix) or not mapping.endswith(suffix):
        raise ValueError(f"Invalid Full-Attention mapping: {mapping}")
    value = mapping[len(prefix):-len(suffix)]
    if not value.isdecimal() or int(value) not in FULL_ATTENTION_LAYERS:
        raise ValueError(f"Not one of the 16 Full-Attention layers: {mapping}")
    return int(value)


def expected_consumers(mapping: str) -> tuple[str, ...]:
    layer_index(mapping)
    prefix = mapping.rsplit(".input_layernorm", 1)[0] + ".self_attn."
    return tuple(prefix + name for name in QKV)


def validate_search_runs(runs: Sequence[Mapping[str, Any]], hidden_size: int):
    expected = {(p, o) for p in FORMATS for o in OBJECTIVES}
    found = {}
    for run in runs:
        key = (run.get("proxy"), run.get("objective"))
        if key not in expected or key in found:
            raise ValueError(f"Unexpected or duplicate Search arm: {key}")
        scale = run.get("scale")
        if not isinstance(scale, Tensor) or tuple(scale.shape) != (hidden_size,):
            raise ValueError(f"{key}: saved scale must have shape ({hidden_size},)")
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"{key}: saved scale must be finite and positive")
        found[key] = run
    if set(found) != expected:
        raise ValueError(f"Incomplete Search arms: missing {sorted(expected - set(found))}")
    return found


def mode_scale(mode: BlockMode, runs, hidden_size: int, dtype: torch.dtype) -> Tensor:
    if not mode.smooth:
        return torch.ones(hidden_size, dtype=dtype, device="cpu")
    return runs[mode.key]["scale"].detach().to(device="cpu", dtype=dtype).contiguous()


def validate_qkv_weight_contract(attention: nn.Module, mapping: str, group: Mapping[str, Any]) -> Tensor:
    consumers = tuple(group.get("consumers", ()))
    if consumers != expected_consumers(mapping):
        raise ValueError(f"{mapping}: unexpected Q/K/V consumer order: {consumers}")
    modules = [getattr(attention, name) for name in QKV]
    rows = [int(module.weight.shape[0]) for module in modules]
    if rows != list(group.get("consumer_rows", ())):
        raise ValueError(f"{mapping}: Q/K/V output rows differ from capture")
    widths = {int(module.weight.shape[1]) for module in modules}
    dtypes = {module.weight.dtype for module in modules}
    if len(widths) != 1 or len(dtypes) != 1:
        raise ValueError(f"{mapping}: Q/K/V width or dtype mismatch")
    captured = group.get("weight")
    if not isinstance(captured, Tensor):
        raise ValueError(f"{mapping}: captured Q/K/V weights missing")
    actual = torch.cat([m.weight.detach().cpu() for m in modules], dim=0).contiguous()
    captured = captured.detach().cpu().contiguous()
    if actual.shape != captured.shape or actual.dtype != captured.dtype or not torch.equal(actual, captured):
        raise ValueError(f"{mapping}: checkpoint Q/K/V weights differ from capture")
    return captured


def snapshot_attention_weights(attention: nn.Module) -> dict[str, Tensor]:
    result = {name: getattr(attention, name).weight.detach().cpu().contiguous().clone() for name in LINEARS}
    if any(w.ndim != 2 or not torch.isfinite(w).all() for w in result.values()):
        raise ValueError("Q/K/V/O weights must be finite 2-D tensors")
    if len({w.dtype for w in result.values()}) != 1:
        raise ValueError("Q/K/V/O weights must share one storage dtype")
    return result


def build_weight_variants(base_weights: Mapping[str, Tensor], runs, qdq_fn: Callable, device):
    """QDQ Q/K/V/O weights; Smooth scales affect Q/K/V only, never o_proj."""
    if set(base_weights) != set(LINEARS):
        raise ValueError(f"Expected exactly {LINEARS}")
    widths = {base_weights[name].shape[1] for name in QKV}
    if len(widths) != 1:
        raise ValueError("Q/K/V input widths differ")
    hidden = widths.pop()
    dtype = base_weights["q_proj"].dtype
    if any(w.dtype != dtype for w in base_weights.values()):
        raise ValueError("Q/K/V/O weight dtype mismatch")
    o_cache, variants = {}, {}
    with torch.no_grad():
        for mode in build_block_modes():
            scale = mode_scale(mode, runs, hidden, dtype)
            row = {}
            for name in QKV:
                w = base_weights[name].detach().cpu()
                # Keep Search's storage-dtype CPU multiply before device transfer.
                w = w if not mode.smooth else w * scale
                q = qdq_fn(w.to(device), mode.proxy)
                if q.shape != w.shape or q.dtype != dtype or not torch.isfinite(q).all():
                    raise ValueError(f"{mode.label}/{name}: invalid QDQ weight")
                row[name] = q.contiguous()
            if mode.proxy not in o_cache:
                w = base_weights["o_proj"].to(device)
                q = qdq_fn(w, mode.proxy)
                if q.shape != w.shape or q.dtype != dtype or not torch.isfinite(q).all():
                    raise ValueError(f"{mode.proxy}/o_proj: invalid QDQ weight")
                o_cache[mode.proxy] = q.contiguous()
            row["o_proj"] = o_cache[mode.proxy]
            variants[mode.key] = row
    return variants


def prepare_qkv_activation(activation_cpu: Tensor, mode: BlockMode, scale: Tensor,
                           qdq_fn: Callable, device) -> Tensor:
    """Prepare shared QKV input. Activation QDQ is ALWAYS enabled in Block,
    including W-only (W-only is a Search objective label, not deployment A-off)."""
    if activation_cpu.ndim != 2 or activation_cpu.shape[0] < 1:
        raise ValueError("Expected captured [tokens, hidden] activation")
    if not torch.isfinite(activation_cpu).all():
        raise ValueError("Nonfinite captured activation")
    if tuple(scale.shape) != (activation_cpu.shape[-1],):
        raise ValueError("Smooth scale width mismatch")
    scale_cpu = scale.detach().cpu().to(dtype=activation_cpu.dtype)
    if not torch.isfinite(scale_cpu).all() or not (scale_cpu > 0).all():
        raise ValueError("Smooth scale must be finite and positive")
    # Match Search: divide in captured storage dtype on CPU, then transfer/QDQ.
    value = activation_cpu if not mode.smooth else activation_cpu / scale_cpu
    value = value.to(device).contiguous()
    q = qdq_fn(value.reshape(-1, value.shape[-1]), mode.proxy, "input_activations")
    if q.shape != value.reshape(-1, value.shape[-1]).shape or q.dtype != value.dtype:
        raise ValueError("QKV activation QDQ changed shape or dtype")
    if not torch.isfinite(q).all():
        raise ValueError(f"{mode.label}: nonfinite QKV activation")
    return q.reshape(1, value.shape[0], value.shape[1]).contiguous()


def build_native_position_context(language_model: nn.Module, hidden_states: Tensor):
    """Use Qwen3.5 native rotary_emb and Transformers create_causal_mask."""
    if hidden_states.ndim != 3 or hidden_states.shape[0] != 1:
        raise ValueError("Expected one unpadded document [1, sequence, hidden]")
    length, device = hidden_states.shape[1], hidden_states.device
    text_positions = torch.arange(length, device=device, dtype=torch.long).view(1, -1)
    rope_positions = text_positions.unsqueeze(0).expand(3, -1, -1)
    position_embeddings = language_model.rotary_emb(hidden_states, rope_positions)
    from transformers.masking_utils import create_causal_mask
    mask_2d = torch.ones((1, length), dtype=torch.long, device=device)
    attention_mask = create_causal_mask(
        config=language_model.config, inputs_embeds=hidden_states,
        attention_mask=mask_2d, past_key_values=None, position_ids=text_positions,
    )
    return position_embeddings, attention_mask, text_positions


def native_attention_forward(attention: nn.Module, hidden_states: Tensor,
                             position_embeddings, attention_mask, position_ids: Tensor) -> Tensor:
    """Call the actual Qwen self_attn; do not reimplement attention/GQA/RoPE."""
    result = attention(hidden_states=hidden_states, position_embeddings=position_embeddings,
                       attention_mask=attention_mask, past_key_values=None,
                       position_ids=position_ids, use_cache=False)
    result = result[0] if isinstance(result, tuple) else result
    if not isinstance(result, Tensor):
        raise TypeError("Native self_attn did not return a Tensor")
    return result


def _o_projection_qdq_hook(qdq_fn: Callable, proxy: str):
    def hook(module, args, kwargs):
        if args and isinstance(args[0], Tensor):
            value = args[0]
            q = qdq_fn(value.reshape(-1, value.shape[-1]), proxy, "input_activations")
            return (q.reshape(value.shape), *args[1:]), kwargs
        if isinstance(kwargs.get("input"), Tensor):
            kwargs = dict(kwargs)
            value = kwargs["input"]
            q = qdq_fn(value.reshape(-1, value.shape[-1]), proxy, "input_activations")
            kwargs["input"] = q.reshape(value.shape)
            return args, kwargs
        raise ValueError("Could not locate o_proj input")
    return hook


@contextmanager
def temporary_weight_variant(attention: nn.Module, variant: Mapping[str, Tensor]):
    if set(variant) != set(LINEARS):
        raise ValueError("Incomplete Q/K/V/O weight variant")
    modules = {name: getattr(attention, name) for name in LINEARS}
    originals = {name: m.weight.detach().clone() for name, m in modules.items()}
    try:
        with torch.no_grad():
            for name, module in modules.items():
                value = variant[name]
                if value.shape != module.weight.shape or value.dtype != module.weight.dtype or value.device != module.weight.device:
                    raise ValueError(f"{name}: replacement weight metadata mismatch")
                module.weight.copy_(value)
        yield
    finally:
        with torch.no_grad():
            for name, module in modules.items():
                module.weight.copy_(originals[name])


@torch.no_grad()
def bf16_block_reference(attention, activation_cpu, position_embeddings, attention_mask, position_ids, device):
    x = activation_cpu.to(device).unsqueeze(0).contiguous()
    return native_attention_forward(attention, x, position_embeddings, attention_mask, position_ids)


@torch.no_grad()
def quantized_block_forward(attention, activation_cpu, mode, scale, weight_variant,
                            position_embeddings, attention_mask, position_ids, qdq_fn, device):
    x = prepare_qkv_activation(activation_cpu, mode, scale, qdq_fn, device)
    handle = attention.o_proj.register_forward_pre_hook(
        _o_projection_qdq_hook(qdq_fn, mode.proxy), with_kwargs=True
    )
    try:
        with temporary_weight_variant(attention, weight_variant):
            return native_attention_forward(attention, x, position_embeddings, attention_mask, position_ids)
    finally:
        handle.remove()


class MetricAccumulator:
    """Token-weighted aggregate NMSE/MSE/cosine using CPU FP64 accumulation."""
    def __init__(self):
        self.sse = self.ref_energy = self.out_energy = self.dot = 0.0
        self.max_abs = 0.0
        self.elements = self.tokens = self.samples = 0

    def update(self, reference: Tensor, output: Tensor):
        if reference.shape != output.shape:
            raise ValueError("Block output shape mismatch")
        r = reference.detach().cpu().double()
        y = output.detach().cpu().double()
        if not torch.isfinite(r).all() or not torch.isfinite(y).all():
            raise ValueError("Nonfinite Block output/reference")
        delta = r - y
        sse = float(delta.square().sum().item())
        re = float(r.square().sum().item())
        oe = float(y.square().sum().item())
        dot = float((r * y).sum().item())
        ma = float(delta.abs().max().item())
        n = r.numel()
        tokens = int(r.shape[-2]) if r.ndim >= 2 else 1
        self.sse += sse; self.ref_energy += re; self.out_energy += oe; self.dot += dot
        self.max_abs = max(self.max_abs, ma)
        self.elements += n; self.tokens += tokens; self.samples += 1
        nmse = sse / (re + EPS)
        return dict(mse=sse / max(n, 1), nmse=nmse, nrmse=math.sqrt(nmse),
                    max_abs=ma, cosine_similarity=dot / math.sqrt(max(re * oe, EPS)),
                    tokens=tokens, elements=n)

    def result(self):
        nmse = self.sse / (self.ref_energy + EPS)
        return dict(mse=self.sse / max(self.elements, 1), nmse=nmse, nrmse=math.sqrt(nmse),
                    max_abs=self.max_abs,
                    cosine_similarity=self.dot / math.sqrt(max(self.ref_energy * self.out_energy, EPS)),
                    tokens=self.tokens, elements=self.elements, samples=self.samples)


def build_prefix_manifest(samples: Sequence[Mapping[str, Any]], max_seq_len: int):
    if type(max_seq_len) is not int or max_seq_len < 1:
        raise ValueError("max_seq_len must be a positive integer")
    rows = []
    for sample in samples:
        length, sample_id = sample.get("length"), sample.get("sample_id")
        if type(length) is not int or length < 1 or not sample_id:
            raise ValueError("Invalid Validation sample metadata")
        retained = min(length, max_seq_len)
        rows.append(dict(sample_id=sample_id, original_length=length,
                         retained_length=retained, dropped_length=length-retained))
    if not rows:
        raise ValueError("Empty Validation sample list")
    return dict(policy="per_document_prefix_v1", max_seq_len=max_seq_len,
                sample_count=len(rows), source_tokens=sum(x["original_length"] for x in rows),
                retained_tokens=sum(x["retained_length"] for x in rows),
                dropped_tokens=sum(x["dropped_length"] for x in rows), samples=rows)


def sample_activation_view(full_activation: Tensor, sample: Mapping[str, Any], max_seq_len: int):
    offset, length = sample.get("offset"), sample.get("length")
    if type(max_seq_len) is not int or max_seq_len < 1:
        raise ValueError("max_seq_len must be positive")
    if type(offset) is not int or type(length) is not int or offset < 0 or length < 1:
        raise ValueError("Invalid Validation sample offsets")
    retained = min(length, max_seq_len)
    if offset + length > full_activation.shape[0]:
        raise ValueError("Validation sample exceeds activation shard")
    view = full_activation.narrow(0, offset, retained)
    if view.ndim != 2 or not torch.isfinite(view).all():
        raise ValueError("Invalid/nonfinite Validation activation prefix")
    return view


def replay_parity_check(cached_x: Tensor, full_model_x: Tensor,
                        full_model_output: Tensor, direct_output: Tensor):
    if cached_x.shape != full_model_x.shape or not torch.equal(cached_x.cpu(), full_model_x.cpu()):
        raise ValueError("Validation capture/full-model replay input mismatch")
    if full_model_output.shape != direct_output.shape:
        raise ValueError("Replay output shape mismatch")
    if not torch.equal(full_model_output.cpu(), direct_output.cpu()):
        delta = (full_model_output.cpu().float() - direct_output.cpu().float()).abs().max().item()
        raise ValueError(f"Native self_attn replay is not bit-identical (max_abs={delta})")
    return dict(input_equal=True, output_equal=True, output_max_abs=0.0)
