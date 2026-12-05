"""Numerical core for Qwen3.8 MLP C/D Block Forward and equivalence checks."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from .mlp_mapping import transform_mlp_weights

EPS = 1e-30
FP32_EQUIVALENCE_NRMSE_TOLERANCE = 5e-5
PROXY = "MXFP4"


@dataclass(frozen=True)
class MLPMode:
    key: str
    label: str
    c_objective: str | None
    d_objective: str | None

    @property
    def smooth(self) -> bool:
        return self.c_objective is not None or self.d_objective is not None


def build_modes() -> tuple[MLPMode, ...]:
    modes = [MLPMode("NoSmooth", "NoSmooth MXFP4", None, None)]
    for objective in ("W-only", "W+A"):
        modes.append(MLPMode(f"C/{objective}", f"C {objective}", objective, None))
    for objective in ("W-only", "W+A"):
        modes.append(MLPMode(f"D/{objective}", f"D {objective}", None, objective))
    for c_obj in ("W-only", "W+A"):
        for d_obj in ("W-only", "W+A"):
            modes.append(MLPMode(
                f"CD/C-{c_obj}/D-{d_obj}",
                f"C+D C:{c_obj} D:{d_obj}",
                c_obj,
                d_obj,
            ))
    return tuple(modes)


def norm_forward_with_weight(norm_module, hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Mirror Qwen3_5RMSNorm.forward, including gamma-1 storage and dtype cast."""
    input_dtype = hidden.dtype
    values = hidden.float()
    normalized = values * torch.rsqrt(values.pow(2).mean(-1, keepdim=True) + norm_module.eps)
    output = normalized * (1.0 + weight.float())
    return output.type_as(hidden)


def mlp_forward_with_weights(mlp_module, hidden: torch.Tensor, weights: dict[str, torch.Tensor]) -> torch.Tensor:
    """Mirror Qwen3_5MLP.forward using explicit weights (same act_fn)."""
    gate = F.linear(hidden, weights["gate_weight"], weights.get("gate_bias"))
    up = F.linear(hidden, weights["up_weight"], weights.get("up_bias"))
    product = mlp_module.act_fn(gate) * up
    return F.linear(product, weights["down_weight"], weights.get("down_bias"))


def _quantize_activation(value: torch.Tensor, qdq_fn: Callable, proxy: str, counts: dict) -> torch.Tensor:
    flat = value.reshape(-1, value.shape[-1])
    counts["activation_qdq"] = counts.get("activation_qdq", 0) + 1
    result = qdq_fn(flat, proxy, "input_activations")
    if result.shape != flat.shape or result.dtype != flat.dtype or not torch.isfinite(result).all():
        raise ValueError("Activation QDQ changed shape/dtype or produced nonfinite values")
    return result.reshape(value.shape)


def quantized_mlp_forward(
    mlp_module,
    norm_module,
    pre_norm_input: torch.Tensor,
    transformed_weights: dict[str, torch.Tensor],
    transformed_norm_weight: torch.Tensor,
    qdq_fn: Callable,
    *,
    proxy: str = PROXY,
    counts: dict | None = None,
) -> torch.Tensor:
    """Run real Qwen MLP math with MXFP4 QDQ on all three Linear inputs/weights.

    gate_proj/up_proj share one identical input, so its dynamic QDQ is computed
    once and reused. The down_proj input is QDQ'd after the SiLU*up product.
    W-only/W+A are Search-objective labels; Block Forward always uses A QDQ,
    matching the existing Qwen P0/OV evaluation convention.
    """
    counts = {} if counts is None else counts
    norm_out = norm_forward_with_weight(norm_module, pre_norm_input, transformed_norm_weight)
    xq = _quantize_activation(norm_out, qdq_fn, proxy, counts)
    gate = F.linear(xq, transformed_weights["gate_weight"], transformed_weights.get("gate_bias"))
    up = F.linear(xq, transformed_weights["up_weight"], transformed_weights.get("up_bias"))
    product = mlp_module.act_fn(gate) * up
    product_q = _quantize_activation(product, qdq_fn, proxy, counts)
    counts["activation_qdq"] = counts.get("activation_qdq", 0) + 0
    return F.linear(product_q, transformed_weights["down_weight"], transformed_weights.get("down_bias"))


def build_variant_weights(
    base_weights: dict[str, torch.Tensor],
    norm_weight: torch.Tensor,
    c_scale: torch.Tensor | None,
    d_scale: torch.Tensor | None,
    qdq_fn: Callable,
    *,
    proxy: str = PROXY,
    device: str | torch.device = "cpu",
    counts: dict | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    counts = {} if counts is None else counts
    transformed = transform_mlp_weights(
        base_weights, c_scale=c_scale, d_scale=d_scale, norm_weight=norm_weight
    )
    quantized = {}
    for name in ("gate_weight", "up_weight", "down_weight"):
        value = transformed[name].to(device).contiguous()
        counts["weight_qdq"] = counts.get("weight_qdq", 0) + 1
        q = qdq_fn(value, proxy, "weights")
        if q.shape != value.shape or q.dtype != value.dtype or not torch.isfinite(q).all():
            raise ValueError(f"{name}: invalid weight QDQ result")
        quantized[name] = q.contiguous()
    for name in ("gate_bias", "up_bias", "down_bias"):
        if name in transformed:
            quantized[name] = transformed[name].to(device).contiguous()
    return quantized, transformed.get("norm_weight", norm_weight).to(device).contiguous()


class MetricAccumulator:
    def __init__(self):
        self.error = 0.0
        self.energy = 0.0
        self.max_abs = 0.0
        self.cosine_sum = 0.0
        self.samples = 0
        self.elements = 0
        self.finite = True

    def update(self, reference: torch.Tensor, output: torch.Tensor) -> dict:
        r = reference.detach().cpu().double()
        y = output.detach().cpu().double()
        if r.shape != y.shape:
            raise ValueError(f"Block output shape mismatch: {tuple(r.shape)} != {tuple(y.shape)}")
        finite = bool(torch.isfinite(r).all() and torch.isfinite(y).all())
        self.samples += 1
        self.elements += r.numel()
        if not finite:
            self.finite = False
            return dict(finite=False, nrmse=math.inf, nmse=math.inf, max_abs=math.inf)
        delta = r - y
        squared_error = delta.square().sum().item()
        reference_energy = r.square().sum().item()
        nmse = squared_error / (reference_energy + EPS)
        self.error += squared_error
        self.energy += reference_energy
        self.max_abs = max(self.max_abs, delta.abs().max().item())
        denom = r.norm().item() * y.norm().item()
        cosine = (r.flatten() @ y.flatten()).item() / denom if denom else 1.0
        self.cosine_sum += cosine
        return dict(
            finite=True,
            squared_error_sum=squared_error,
            reference_energy=reference_energy,
            nrmse=math.sqrt(nmse),
            nmse=nmse,
            max_abs=delta.abs().max().item(),
        )

    def result(self) -> dict:
        nmse = self.error / (self.energy + EPS) if self.finite else math.inf
        return dict(
            squared_error_sum=self.error, reference_energy=self.energy,
            samples=self.samples,
            elements=self.elements,
            finite=self.finite,
            nmse=nmse,
            nrmse=math.sqrt(nmse) if self.finite else math.inf,
            max_abs=self.max_abs if self.finite else math.inf,
            mean_document_cosine=self.cosine_sum / self.samples if self.samples and self.finite else None,
        )


def transform_equivalence(
    mlp_module,
    norm_module,
    pre_norm_input: torch.Tensor,
    base_weights: dict[str, torch.Tensor],
    norm_weight: torch.Tensor,
    c_scale: torch.Tensor | None,
    d_scale: torch.Tensor | None,
    *,
    dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return baseline and transformed unquantized outputs for equivalence tests."""
    if dtype is None:
        dtype = pre_norm_input.dtype
    x = pre_norm_input.to(dtype)
    weights = {k: v.to(dtype) for k, v in base_weights.items()}
    norm_w = norm_weight.to(dtype)
    c = None if c_scale is None else c_scale.to(dtype)
    d = None if d_scale is None else d_scale.to(dtype)
    baseline_norm = norm_forward_with_weight(norm_module, x, norm_w)
    baseline = mlp_forward_with_weights(mlp_module, baseline_norm, weights)
    transformed = transform_mlp_weights(weights, c_scale=c, d_scale=d, norm_weight=norm_w)
    transformed_norm = norm_forward_with_weight(norm_module, x, transformed.get("norm_weight", norm_w))
    output = mlp_forward_with_weights(mlp_module, transformed_norm, transformed)
    return baseline, output


def assert_fp32_equivalence(
    mlp_module,
    norm_module,
    pre_norm_input: torch.Tensor,
    base_weights: dict[str, torch.Tensor],
    norm_weight: torch.Tensor,
    c_scale: torch.Tensor | None,
    d_scale: torch.Tensor | None,
    tolerance: float = FP32_EQUIVALENCE_NRMSE_TOLERANCE,
) -> dict:
    reference, output = transform_equivalence(
        mlp_module, norm_module, pre_norm_input.float(), base_weights,
        norm_weight, c_scale, d_scale, dtype=torch.float32,
    )
    metrics = MetricAccumulator()
    metrics.update(reference, output)
    result = metrics.result()
    if not result["finite"] or result["nrmse"] > tolerance:
        raise ValueError(
            f"FP32 MLP compensation equivalence failed: NRMSE={result['nrmse']:.8g} "
            f"> {tolerance:.8g}"
        )
    return result
