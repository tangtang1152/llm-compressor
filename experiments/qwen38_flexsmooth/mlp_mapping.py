"""Qwen3.8 MLP C/D mappings and storage-dtype compensation transforms.

C: post_attention_layernorm -> gate_proj/up_proj (Norm-Linear).
D: up_proj -> down_proj through the gated product (Up-Down).

The module is intentionally experiment-local. It does not modify the production
FlexSmooth modifier or the already-frozen QKV/OV experiment implementations.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Sequence

import torch
from torch import nn

QWEN35_LAYER_ROOT = "model.language_model.layers"
EXPECTED_LAYERS = 64
EXPECTED_HIDDEN_SIZE = 5120
EXPECTED_INTERMEDIATE_SIZE = 17408


@dataclass(frozen=True)
class QwenMLPMapping:
    layer: int
    name: str
    source: str
    norm_path: str
    mlp_path: str
    gate_path: str
    up_path: str
    down_path: str
    hidden_size: int
    intermediate_size: int
    layer_type: str

    def metadata(self) -> dict:
        return asdict(self)

    @property
    def key(self) -> str:
        return f"layer-{self.layer:02d}"


def _text_config(model_or_config):
    config = getattr(model_or_config, "config", model_or_config)
    if config is None:
        raise ValueError("Qwen MLP mapping requires model.config")
    return getattr(config, "text_config", config)


def _positive_int(config, name: str) -> int:
    value = getattr(config, name, None)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"Expected positive config.{name}, got {value!r}")
    return value


def _resolve_one(model: nn.Module, layer_index: int, config) -> QwenMLPMapping:
    decoder_path = f"{QWEN35_LAYER_ROOT}.{layer_index}"
    layer = model.get_submodule(decoder_path)
    norm_path = decoder_path + ".post_attention_layernorm"
    mlp_path = decoder_path + ".mlp"
    gate_path, up_path, down_path = (
        mlp_path + ".gate_proj",
        mlp_path + ".up_proj",
        mlp_path + ".down_proj",
    )
    norm = model.get_submodule(norm_path)
    mlp = model.get_submodule(mlp_path)
    gate, up, down = (model.get_submodule(path) for path in (gate_path, up_path, down_path))

    hidden = _positive_int(config, "hidden_size")
    intermediate = _positive_int(config, "intermediate_size")
    if not isinstance(norm, nn.Module) or not isinstance(getattr(norm, "weight", None), nn.Parameter):
        raise ValueError(f"{norm_path}: expected an affine RMSNorm with a weight Parameter")
    if tuple(norm.weight.shape) != (hidden,):
        raise ValueError(f"{norm_path}: norm weight shape {tuple(norm.weight.shape)} != {(hidden,)}")
    if getattr(norm, "bias", None) is not None:
        raise ValueError(f"{norm_path}: Qwen3.8 RMSNorm is expected to be bias-free")
    if not all(isinstance(module, nn.Linear) for module in (gate, up, down)):
        raise ValueError(f"{mlp_path}: expected gate/up/down to be nn.Linear modules")
    expected = {
        "gate_proj": (intermediate, hidden),
        "up_proj": (intermediate, hidden),
        "down_proj": (hidden, intermediate),
    }
    for name, module in (("gate_proj", gate), ("up_proj", up), ("down_proj", down)):
        if tuple(module.weight.shape) != expected[name]:
            raise ValueError(f"{mlp_path}.{name}: weight shape {tuple(module.weight.shape)} != {expected[name]}")
        if module.bias is not None:
            raise ValueError(f"{mlp_path}.{name}: Qwen3.8 MLP is expected to be bias-free")
    dtypes = {norm.weight.dtype, gate.weight.dtype, up.weight.dtype, down.weight.dtype}
    if len(dtypes) != 1 or next(iter(dtypes)) not in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        raise ValueError(f"{mlp_path}: norm and MLP weights must share a floating storage dtype, got {dtypes}")
    layer_type = str(getattr(layer, "block_type", "unknown"))
    return QwenMLPMapping(
        layer=layer_index,
        name=mlp_path,
        source=norm_path,
        norm_path=norm_path,
        mlp_path=mlp_path,
        gate_path=gate_path,
        up_path=up_path,
        down_path=down_path,
        hidden_size=hidden,
        intermediate_size=intermediate,
        layer_type=layer_type,
    )


def qwen38_mlp_mappings(
    model: nn.Module, layers: Sequence[int] | None = None, *, strict_geometry: bool = True
) -> tuple[QwenMLPMapping, ...]:
    """Resolve C/D mappings for all 64 Qwen3.8 decoder layers by default."""
    config = _text_config(model)
    decoder = model.get_submodule(QWEN35_LAYER_ROOT)
    layer_count = len(decoder)
    if strict_geometry:
        hidden = _positive_int(config, "hidden_size")
        intermediate = _positive_int(config, "intermediate_size")
        if (layer_count, hidden, intermediate) != (
            EXPECTED_LAYERS, EXPECTED_HIDDEN_SIZE, EXPECTED_INTERMEDIATE_SIZE
        ):
            raise ValueError(
                "Expected Qwen3.8-27B MLP geometry "
                f"(layers={EXPECTED_LAYERS}, hidden={EXPECTED_HIDDEN_SIZE}, "
                f"intermediate={EXPECTED_INTERMEDIATE_SIZE}), got "
                f"(layers={layer_count}, hidden={hidden}, intermediate={intermediate})"
            )
    selected = tuple(range(layer_count)) if layers is None else tuple(layers)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select a nonempty set of distinct MLP layers")
    if any(not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= layer_count for i in selected):
        raise ValueError(f"Invalid Qwen MLP layer selection: {selected}")
    return tuple(_resolve_one(model, i, config) for i in selected)


def validate_scale(scale: torch.Tensor | None, width: int, *, name: str) -> torch.Tensor | None:
    if scale is None:
        return None
    if not isinstance(scale, torch.Tensor) or tuple(scale.shape) != (width,):
        raise ValueError(f"{name} must have shape ({width},)")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"{name} must be finite and strictly positive")
    return scale


def transform_norm_weight(weight: torch.Tensor, c_scale: torch.Tensor) -> torch.Tensor:
    """Qwen3.5 RMSNorm stores gamma-1; transform gamma, not the stored offset."""
    scale = validate_scale(c_scale, weight.numel(), name="C scale").to(weight.device, weight.dtype)
    # Match the runtime storage-dtype arithmetic used by the Qwen search proxy.
    factor = scale.reciprocal()
    transformed = (weight + 1.0) * factor - 1.0
    if not torch.isfinite(transformed).all():
        raise ValueError("C Norm compensation produced nonfinite values")
    return transformed.contiguous()


def transform_mlp_weights(
    weights: dict[str, torch.Tensor],
    *,
    c_scale: torch.Tensor | None = None,
    d_scale: torch.Tensor | None = None,
    norm_weight: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Apply C and/or D compensation in the same storage dtype as Search.

    Linear weights use [out_features, in_features]. C scales input channels of
    gate/up. D scales the up output channels and compensates down input channels.
    For C+D, the up weight is transformed in the explicit order C then D.
    """
    required = {"gate_weight", "up_weight", "down_weight"}
    if not required.issubset(weights):
        raise ValueError(f"Missing MLP weights: {sorted(required - set(weights))}")
    gate, up, down = (weights[k].detach().contiguous() for k in ("gate_weight", "up_weight", "down_weight"))
    if gate.ndim != 2 or up.ndim != 2 or down.ndim != 2:
        raise ValueError("MLP gate/up/down weights must be matrices")
    if gate.shape != up.shape or down.shape != (gate.shape[1], gate.shape[0]):
        raise ValueError("Inconsistent Qwen MLP gate/up/down geometry")
    dtype, device = gate.dtype, gate.device
    if any(w.dtype != dtype or w.device != device for w in (up, down)):
        raise ValueError("MLP weights must share dtype and device")
    c = validate_scale(c_scale, gate.shape[1], name="C scale")
    d = validate_scale(d_scale, gate.shape[0], name="D scale")
    # Match ModelSlim fusion priority: Up-Down first, then Norm-Linear.
    if d is not None:
        d = d.to(device=device, dtype=dtype)
        up = up * d.reciprocal().reshape(-1, 1)
        down = down * d.reshape(1, -1)
    if c is not None:
        c = c.to(device=device, dtype=dtype)
        gate = gate * c.reshape(1, -1)
        up = up * c.reshape(1, -1)
    result = {
        "gate_weight": gate.contiguous(),
        "up_weight": up.contiguous(),
        "down_weight": down.contiguous(),
    }
    for source_key, target_key, transform in (
        ("gate_bias", "gate_bias", None),
        ("up_bias", "up_bias", "divide_d"),
        ("down_bias", "down_bias", None),
    ):
        value = weights.get(source_key)
        if value is not None:
            if transform == "divide_d":
                if d is None:
                    result[target_key] = value.detach().contiguous()
                else:
                    result[target_key] = (value * d.reciprocal()).contiguous()
            else:
                result[target_key] = value.detach().contiguous()
    if norm_weight is not None:
        if c is None:
            result["norm_weight"] = norm_weight.detach().contiguous()
        else:
            result["norm_weight"] = transform_norm_weight(norm_weight, c)
    return result


def expected_search_mapping_keys(layers: Sequence[int] | None = None) -> tuple[str, ...]:
    selected = tuple(range(EXPECTED_LAYERS)) if layers is None else tuple(layers)
    return tuple(f"{kind}/layer-{layer:02d}" for layer in selected for kind in ("C", "D"))
