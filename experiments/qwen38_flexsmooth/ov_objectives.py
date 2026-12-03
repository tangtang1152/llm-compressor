"""Local projection objectives used to diagnose/search Qwen OV scales.

The O-only objective is the original FlexSmooth reconstruction objective.
The V+O objective adds a V-projection reconstruction term so that scale-induced
V-weight MXFP error is not invisible to Search.  It remains a local proxy, not
a replacement for native Attention Block Forward.
"""
from __future__ import annotations

import math

import torch

from experiments.flexsmooth_proxy.core import qdq


class VProjectionObjective:
    """Evaluate V-weight QDQ after output-channel compensation.

    ``x`` is the exact input to Q/K/V captured by the existing P0
    input_layernorm -> q/k/v mapping.  The candidate transform is
    Wv' = Wv / sv and bv' = bv / sv.  The de-scaled projection output is
    compared with the untransformed V projection reference.
    """

    def __init__(self, x, weight, bias, device="cpu", batch=128):
        if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
            raise ValueError("V projection objective expects [tokens, hidden] and [v, hidden]")
        if bias is not None and bias.shape != (weight.shape[0],):
            raise ValueError("V projection bias shape mismatch")
        if x.dtype != weight.dtype or (bias is not None and bias.dtype != weight.dtype):
            raise ValueError("V input/weight/bias storage dtypes must match")
        if not torch.isfinite(x).all() or not torch.isfinite(weight).all():
            raise ValueError("V projection objective inputs must be finite")
        self.x = x.detach().cpu().contiguous()
        self.weight = weight.detach().cpu().contiguous()
        self.bias = None if bias is None else bias.detach().cpu().contiguous()
        self.device = device
        self.batch = batch
        self.reference = torch.empty(
            (len(self.x), self.weight.shape[0]), dtype=self.x.dtype
        )
        for start in range(0, len(self.x), batch):
            x_batch = self.x[start : start + batch]
            y = x_batch @ self.weight.T
            if self.bias is not None:
                y = y + self.bias
            self.reference[start : start + batch] = y

    @torch.no_grad()
    def assess(self, value_scale, proxy, activation=False):
        if value_scale.ndim != 1 or value_scale.numel() != self.weight.shape[0]:
            raise ValueError("V scale width does not match V projection output")
        if not torch.isfinite(value_scale).all() or not (value_scale > 0).all():
            raise ValueError("V scale must be finite and positive")

        # Match the actual transform: FP32 arithmetic, one round to storage dtype.
        scale32 = value_scale.detach().to(device="cpu", dtype=torch.float32)
        transformed_weight = (
            self.weight.float() / scale32.reshape(-1, 1)
        ).to(self.weight.dtype)
        transformed_bias = None
        if self.bias is not None:
            transformed_bias = (self.bias.float() / scale32).to(self.bias.dtype)
        quantized_weight = qdq(
            transformed_weight.to(self.device), proxy, "weights"
        )
        scale_device = scale32.to(self.device)

        error = energy = max_abs = 0.0
        for start in range(0, len(self.x), self.batch):
            x_batch = self.x[start : start + self.batch].to(self.device)
            if proxy and activation:
                x_batch = qdq(x_batch, proxy, "input_activations")
            output = x_batch @ quantized_weight.T
            if transformed_bias is not None:
                output = output + transformed_bias.to(self.device)
            # Undo the V output scaling only for measuring local reconstruction.
            output = output.float() * scale_device.reshape(1, -1)
            reference = self.reference[start : start + self.batch].cpu().double()
            actual = output.cpu().double()
            if not torch.isfinite(actual).all():
                return dict(
                    mse=math.inf, nmse=math.inf, nrmse=math.inf,
                    max_abs=math.inf, finite=False,
                )
            delta = reference - actual
            error += float(delta.square().sum().item())
            energy += float(reference.square().sum().item())
            max_abs = max(max_abs, float(delta.abs().max().item()))
        nmse = error / (energy + 1e-30)
        return dict(
            mse=error / self.reference.numel(),
            nmse=nmse,
            nrmse=math.sqrt(nmse),
            max_abs=max_abs,
            finite=math.isfinite(nmse),
        )


class OVSearchObjective:
    """Expose O-only and equal-projection-weighted V+O local search losses."""

    def __init__(self, o_objective, v_objective):
        self.o = o_objective
        self.v = v_objective
        self.amax = o_objective.amax
        self.wmax = o_objective.wmax
        self.device = o_objective.device

    def assess_components(self, output_scale, value_scale, proxy, activation):
        o_metrics = self.o.assess(output_scale, proxy, activation)
        v_metrics = self.v.assess(value_scale, proxy, activation)
        return o_metrics, v_metrics

    def assess_ov(self, output_scale, value_scale, proxy, activation, scope):
        if scope not in ("o-only", "v-plus-o"):
            raise ValueError(f"Unknown OV objective scope: {scope}")
        o_metrics = self.o.assess(output_scale, proxy, activation)
        if not o_metrics["finite"]:
            return dict(
                finite=False, nmse=math.inf, nrmse=math.inf,
                o_metrics=o_metrics, v_metrics=None,
            )
        if scope == "o-only":
            return dict(
                finite=True,
                nmse=o_metrics["nmse"],
                nrmse=o_metrics["nrmse"],
                o_metrics=o_metrics,
                v_metrics=None,
                scope=scope,
                combination="o_only",
            )
        v_metrics = self.v.assess(value_scale, proxy, activation)
        if not v_metrics["finite"]:
            return dict(
                finite=False, nmse=math.inf, nrmse=math.inf,
                o_metrics=o_metrics, v_metrics=v_metrics,
            )
        # Equal weight per projection, rather than pooling tensors with
        # different widths and potentially very different activation energy.
        nmse = 0.5 * (o_metrics["nmse"] + v_metrics["nmse"])
        return dict(
            finite=math.isfinite(nmse),
            nmse=nmse,
            nrmse=math.sqrt(nmse),
            o_metrics=o_metrics,
            v_metrics=v_metrics,
            scope=scope,
            combination="equal_projection_nmse",
        )
