"""Qwen3.8 Full-Attention V/O (OV) mapping with explicit GQA geometry.

This is deliberately Qwen-experiment-local.  It implements the packed GQA
layout used by Qwen3.5/Qwen3.8 and keeps all scale geometry explicit.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Sequence

import torch
from torch import nn

from llmcompressor.modifiers.transform.flex_smooth.qwen35 import (
    QWEN35_LAYER_ROOT,
    qwen35_full_attention_layers,
)


@dataclass(frozen=True)
class QwenOVMapping:
    layer: int
    name: str
    value_path: str
    output_path: str
    query_heads: int
    kv_heads: int
    head_dim: int
    hidden_size: int

    @property
    def repeat_factor(self) -> int:
        return self.query_heads // self.kv_heads

    @property
    def query_width(self) -> int:
        return self.query_heads * self.head_dim

    @property
    def value_width(self) -> int:
        return self.kv_heads * self.head_dim

    def metadata(self) -> dict:
        return asdict(self) | {
            "repeat_factor": self.repeat_factor,
            "query_width": self.query_width,
            "value_width": self.value_width,
        }


def _text_config(model: nn.Module):
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Qwen OV mapping requires model.config")
    return getattr(config, "text_config", config)


def _positive_int(config, name: str, default=None) -> int:
    value = getattr(config, name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Qwen OV mapping requires positive {name}, got {value!r}")
    return value


def _resolve_mapping(layer: int, config, attention: nn.Module) -> QwenOVMapping:
    query_heads = _positive_int(config, "num_attention_heads")
    kv_heads = _positive_int(config, "num_key_value_heads", query_heads)
    hidden_size = _positive_int(config, "hidden_size")
    if query_heads % kv_heads:
        raise ValueError(
            f"Invalid GQA geometry: query_heads={query_heads}, kv_heads={kv_heads}"
        )

    value = getattr(attention, "v_proj", None)
    output = getattr(attention, "o_proj", None)
    if not isinstance(value, nn.Linear) or not isinstance(output, nn.Linear):
        raise ValueError(f"Layer {layer}: expected explicit v_proj/o_proj Linear modules")
    if value.weight.ndim != 2 or output.weight.ndim != 2:
        raise ValueError(f"Layer {layer}: V/O weights must be matrices")

    head_dim = getattr(config, "head_dim", None)
    if head_dim is None:
        if output.in_features % query_heads:
            raise ValueError("Cannot infer head_dim from o_proj input width")
        head_dim = output.in_features // query_heads
    if not isinstance(head_dim, int) or isinstance(head_dim, bool) or head_dim <= 0:
        raise ValueError(f"Invalid Qwen head_dim: {head_dim!r}")

    expected_v = (kv_heads * head_dim, hidden_size)
    expected_o = (hidden_size, query_heads * head_dim)
    if tuple(value.weight.shape) != expected_v:
        raise ValueError(
            f"Layer {layer}: v_proj shape {tuple(value.weight.shape)} != {expected_v}"
        )
    if tuple(output.weight.shape) != expected_o:
        raise ValueError(
            f"Layer {layer}: o_proj shape {tuple(output.weight.shape)} != {expected_o}"
        )
    if value.weight.dtype != output.weight.dtype:
        raise ValueError(f"Layer {layer}: V/O weight dtypes differ")
    if value.bias is not None and tuple(value.bias.shape) != (kv_heads * head_dim,):
        raise ValueError(f"Layer {layer}: v_proj bias shape mismatch")
    if getattr(value, "quantization_scheme", None) is not None or getattr(
        output, "quantization_scheme", None
    ) is not None:
        raise ValueError("OV mapping requires an unquantized BF16 baseline")

    prefix = f"{QWEN35_LAYER_ROOT}.{layer}.self_attn"
    return QwenOVMapping(
        layer=layer,
        name=f"{QWEN35_LAYER_ROOT}.{layer}.input_layernorm",
        value_path=f"{prefix}.v_proj",
        output_path=f"{prefix}.o_proj",
        query_heads=query_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        hidden_size=hidden_size,
    )


def qwen35_full_attention_ov_mappings(
    model: nn.Module, layers: Sequence[int] | None = None
) -> tuple[QwenOVMapping, ...]:
    """Resolve V->O mappings only on Qwen layers that execute full attention."""
    config = _text_config(model)
    decoder = model.get_submodule(QWEN35_LAYER_ROOT)
    full = qwen35_full_attention_layers(model)
    selected = full if layers is None else tuple(layers)
    if not selected:
        raise ValueError("No full-attention layers selected for Qwen OV mapping")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate Qwen OV layer indices")
    result = []
    for layer in selected:
        if (
            not isinstance(layer, int)
            or isinstance(layer, bool)
            or layer not in full
            or not 0 <= layer < len(decoder)
        ):
            raise ValueError(f"Layer {layer!r} is not an executed full-attention layer")
        attention = decoder[layer].self_attn
        result.append(_resolve_mapping(layer, config, attention))
    return tuple(result)


def _scale_from_maxima(
    activation_max: torch.Tensor,
    weight_max: torch.Tensor,
    alpha: float,
    beta: float,
    *,
    clamp: bool = True,
    output_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute scale powers/division in FP32, then round once to storage dtype.

    ``clamp=True`` matches the GLM ``smooth_scale`` applied-scale policy.
    Strategy A's raw candidate intentionally keeps the historical unclamped
    ``amax**alpha * wmax**(-beta)`` search semantics.
    """
    a = activation_max.float()
    w = weight_max.float()
    if clamp:
        w = w.clamp_min(1e-5)
        scale = (a.pow(alpha) / w.pow(beta)).clamp_min(1e-5)
    else:
        scale = a.pow(alpha) * w.pow(-beta)
    return scale.to(dtype=output_dtype or activation_max.dtype)


def grouped_ov_scale(
    activation_max: torch.Tensor,
    weight_max: torch.Tensor,
    alpha: float,
    beta: float,
    mapping: QwenOVMapping,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (O-input scale, V-output scale) using FP32 grouped statistics.

    The maxima are reduced across the Query Heads sharing each KV Head before
    the alpha/beta formula.  The final scale is rounded once to the capture
    storage dtype, then repeated in Qwen's contiguous GQA order.
    """
    if activation_max.ndim != 1 or weight_max.shape != activation_max.shape:
        raise ValueError("OV activation/weight maxima must be matching vectors")
    if activation_max.numel() != mapping.query_width:
        raise ValueError(
            f"OV statistics width {activation_max.numel()} != {mapping.query_width}"
        )
    a = activation_max.float().reshape(
        mapping.kv_heads, mapping.repeat_factor, mapping.head_dim
    ).amax(dim=1)
    w = weight_max.float().reshape(
        mapping.kv_heads, mapping.repeat_factor, mapping.head_dim
    ).amax(dim=1)
    value_scale = _scale_from_maxima(
        a, w, alpha, beta, output_dtype=activation_max.dtype
    )
    output_scale = value_scale.reshape(
        mapping.kv_heads, 1, mapping.head_dim
    ).expand(
        mapping.kv_heads, mapping.repeat_factor, mapping.head_dim
    ).reshape(-1).contiguous()
    value_scale = value_scale.reshape(-1).contiguous()
    validate_scale_pair(output_scale, value_scale, mapping)
    return output_scale, value_scale


def validate_scale_pair(
    output_scale: torch.Tensor,
    value_scale: torch.Tensor,
    mapping: QwenOVMapping,
) -> None:
    if tuple(output_scale.shape) != (mapping.query_width,):
        raise ValueError("O scale width does not match Query Head geometry")
    if tuple(value_scale.shape) != (mapping.value_width,):
        raise ValueError("V scale width does not match KV Head geometry")
    for name, scale in (("output", output_scale), ("value", value_scale)):
        if not torch.isfinite(scale).all() or not (scale > 0).all():
            raise ValueError(f"{name} OV scale must be finite and positive")
    expected = value_scale.reshape(
        mapping.kv_heads, 1, mapping.head_dim
    ).expand(
        mapping.kv_heads, mapping.repeat_factor, mapping.head_dim
    ).reshape(-1)
    if not torch.equal(output_scale, expected):
        raise ValueError("O scale is not the contiguous repeat of the shared V scale")


def candidate_ov_scale(
    strategy: str,
    activation_max: torch.Tensor,
    weight_max: torch.Tensor,
    alpha: float,
    beta: float,
    mapping: QwenOVMapping,
) -> torch.Tensor:
    """A = unconstrained per-Q-head candidate; B = GQA-constrained candidate."""
    if strategy == "A":
        if activation_max.shape != weight_max.shape or activation_max.ndim != 1:
            raise ValueError("OV candidate maxima must be matching vectors")
        if activation_max.numel() != mapping.query_width:
            raise ValueError("OV candidate maxima do not match Query Head width")
        return _scale_from_maxima(
            activation_max, weight_max, alpha, beta, clamp=False
        )
    if strategy == "B":
        return grouped_ov_scale(
            activation_max, weight_max, alpha, beta, mapping
        )[0]
    raise ValueError(f"Unknown OV search strategy: {strategy!r}")


def candidate_ov_scales(
    strategy: str,
    activation_max: torch.Tensor,
    weight_max: torch.Tensor,
    alpha: float,
    beta: float,
    mapping: QwenOVMapping,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the candidate O scale and its feasible shared V scale.

    Strategy A intentionally evaluates the unconstrained O scale, while the V
    side can only use a feasible shared scale.  Strategy B uses the grouped
    scale for both sides.  The final applied scales for both strategies are
    always generated by ``grouped_ov_scale``.
    """
    output_scale = candidate_ov_scale(
        strategy, activation_max, weight_max, alpha, beta, mapping
    )
    _, value_scale = grouped_ov_scale(
        activation_max, weight_max, alpha, beta, mapping
    )
    return output_scale, value_scale


def transform_ov_weights(
    value_weight: torch.Tensor,
    value_bias: torch.Tensor | None,
    output_weight: torch.Tensor,
    output_scale: torch.Tensor,
    value_scale: torch.Tensor,
    mapping: QwenOVMapping,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    """Apply diagonal V/O compensation with FP32 intermediates.

    PyTorch Linear weights are [out_features, in_features]:
      Wv' = diag(1 / value_scale) @ Wv
      Wo' = Wo @ diag(output_scale)
      bv' = bv / value_scale

    FP16/BF16 parameters are promoted to FP32 for the arithmetic and rounded
    exactly once when stored back in their original dtype. FP64 inputs remain
    FP64 so the algebraic equivalence tests can be strict.
    """
    validate_scale_pair(output_scale, value_scale, mapping)
    if tuple(value_weight.shape) != (mapping.value_width, mapping.hidden_size):
        raise ValueError("V weight shape does not match OV mapping")
    if tuple(output_weight.shape) != (mapping.hidden_size, mapping.query_width):
        raise ValueError("O weight shape does not match OV mapping")
    if value_weight.dtype != output_weight.dtype:
        raise ValueError("V/O weight dtypes differ")
    if value_bias is not None and tuple(value_bias.shape) != (mapping.value_width,):
        raise ValueError("V bias shape does not match OV mapping")

    compute_dtype = torch.float64 if value_weight.dtype == torch.float64 else torch.float32
    sv = value_scale.to(device=value_weight.device, dtype=compute_dtype)
    so = output_scale.to(device=output_weight.device, dtype=compute_dtype)
    v_updated = (
        value_weight.to(compute_dtype) / sv.reshape(-1, 1)
    ).to(value_weight.dtype)
    o_updated = (
        output_weight.to(compute_dtype) * so.reshape(1, -1)
    ).to(output_weight.dtype)
    b_updated = None
    if value_bias is not None:
        b_updated = (
            value_bias.to(compute_dtype) / sv
        ).to(value_bias.dtype)
    for name, tensor in (("V", v_updated), ("O", o_updated), ("V bias", b_updated)):
        if tensor is not None and not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite transformed {name} parameter")
    return v_updated, b_updated, o_updated
