"""Qwen3.5-family structure mappings used by Qwen3.8 FlexSmooth experiments.

This module intentionally resolves only the explicit model paths that are part of
Qwen3.8-27B's Transformers 5.14 architecture. It does not infer mappings from
module-name similarity.
"""

from collections.abc import Sequence

from torch import nn

from .mappings import SmoothMapping


QWEN35_OFFSET_NORMS = {"Qwen3_5RMSNorm", "Qwen3_5MoeRMSNorm"}
QWEN35_LAYER_ROOT = "model.language_model.layers"


def _text_config(model: nn.Module):
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Qwen FlexSmooth requires model.config")
    return getattr(config, "text_config", config)


def _decoder_layers(model: nn.Module):
    try:
        layers = model.get_submodule(QWEN35_LAYER_ROOT)
    except AttributeError as error:
        raise ValueError(
            f"Expected Qwen3.5 text decoder at {QWEN35_LAYER_ROOT}"
        ) from error
    if not len(layers):
        raise ValueError("Qwen text decoder has no layers")
    return layers


def qwen35_layer_types(model: nn.Module) -> tuple[str, ...]:
    """Resolve executed decoder block types from config and cross-check modules."""
    config = _text_config(model)
    layers = _decoder_layers(model)
    values = getattr(config, "layer_types", None)

    if values is None:
        interval = getattr(config, "full_attention_interval", None)
        if not isinstance(interval, int) or isinstance(interval, bool) or interval <= 0:
            raise ValueError(
                "Qwen config must provide layer_types or a positive "
                "full_attention_interval"
            )
        values = tuple(
            "full_attention" if (index + 1) % interval == 0 else "linear_attention"
            for index in range(len(layers))
        )

    values = tuple(values)
    configured_layers = getattr(config, "num_hidden_layers", len(layers))
    if configured_layers != len(layers):
        raise ValueError(
            f"Qwen config declares {configured_layers} layers, but module tree has "
            f"{len(layers)}"
        )
    if len(values) != len(layers):
        raise ValueError(
            f"Qwen layer_types has {len(values)} entries for {len(layers)} decoder "
            "layers"
        )

    allowed = {"full_attention", "linear_attention"}
    resolved = []
    for index, (layer, configured_type) in enumerate(zip(layers, values)):
        if configured_type not in allowed:
            raise ValueError(
                f"Layer {index}: unsupported Qwen block type {configured_type!r}"
            )
        module_type = getattr(layer, "block_type", getattr(layer, "layer_type", None))
        if module_type is not None and module_type != configured_type:
            raise ValueError(
                f"Layer {index}: module block_type={module_type!r} differs from config "
                f"layer_types={configured_type!r}"
            )
        resolved.append(configured_type)
    return tuple(resolved)


def qwen35_full_attention_layers(model: nn.Module) -> tuple[int, ...]:
    """Return zero-based layers that actually execute full self-attention."""
    return tuple(
        index
        for index, layer_type in enumerate(qwen35_layer_types(model))
        if layer_type == "full_attention"
    )


def _linear(model: nn.Module, name: str, input_width: int) -> nn.Linear:
    try:
        module = model.get_submodule(name)
    except AttributeError as error:
        raise ValueError(f"Missing Qwen FlexSmooth consumer: {name}") from error
    if not isinstance(module, nn.Linear) or module.weight.ndim != 2:
        raise ValueError(f"{name}: expected an unquantized 2D nn.Linear")
    if module.weight.shape[1] != input_width:
        raise ValueError(
            f"{name}: expected input width {input_width}, got {module.weight.shape[1]}"
        )
    if getattr(module, "quantization_scheme", None) is not None:
        raise ValueError(f"{name}: expected an unquantized baseline Linear")
    return module


def qwen35_full_attention_qkv_mappings(
    model: nn.Module, layers: Sequence[int] | None = None
) -> tuple[SmoothMapping, ...]:
    """Resolve ``input_layernorm -> q/k/v_proj`` on executed full-attention layers.

    Qwen3.5 RMSNorm stores an offset parameter and computes ``norm(x) * (1 + w)``.
    ``source_weight_offset=1`` tells the shared scale application to preserve that
    parameterization, compute the effective gamma in FP32, and retain the transformed
    offset parameter in FP32 storage while applying norm-to-linear compensation.
    """
    config = _text_config(model)
    decoder_layers = _decoder_layers(model)
    hidden_size = getattr(config, "hidden_size", None)
    if (
        not isinstance(hidden_size, int)
        or isinstance(hidden_size, bool)
        or hidden_size <= 0
    ):
        raise ValueError("Qwen FlexSmooth requires a positive text hidden_size")

    layer_types = qwen35_layer_types(model)
    full_layers = tuple(
        index for index, value in enumerate(layer_types) if value == "full_attention"
    )
    selected = full_layers if layers is None else tuple(layers)
    if not selected:
        raise ValueError("No full-attention layers selected for Qwen FlexSmooth")
    if len(set(selected)) != len(selected):
        raise ValueError("Duplicate Qwen layer indices are not allowed")

    mappings = []
    for index in selected:
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or not 0 <= index < len(decoder_layers)
        ):
            raise ValueError(f"Invalid Qwen decoder layer index: {index!r}")
        if layer_types[index] != "full_attention":
            raise ValueError(
                f"Layer {index} is {layer_types[index]}, not an executed "
                "full-attention layer"
            )

        prefix = f"{QWEN35_LAYER_ROOT}.{index}"
        source = f"{prefix}.input_layernorm"
        try:
            norm = model.get_submodule(source)
        except AttributeError as error:
            raise ValueError(
                f"Missing Qwen FlexSmooth source norm: {source}"
            ) from error

        if type(norm).__name__ not in QWEN35_OFFSET_NORMS:
            raise ValueError(
                f"{source}: expected Qwen3.5 offset RMSNorm, got {type(norm).__name__}"
            )
        if not hasattr(norm, "weight") or tuple(norm.weight.shape) != (hidden_size,):
            raise ValueError(f"{source}: incompatible RMSNorm weight shape")

        consumers = tuple(
            f"{prefix}.self_attn.{projection}"
            for projection in ("q_proj", "k_proj", "v_proj")
        )
        modules = [_linear(model, name, hidden_size) for name in consumers]
        dtypes = {module.weight.dtype for module in modules}
        if len(dtypes) != 1:
            raise ValueError(f"{source}: Q/K/V consumer weight dtypes differ: {dtypes}")

        mappings.append(
            SmoothMapping(
                kind="norm-linear",
                source=source,
                consumers=consumers,
                source_weight_offset=1.0,
            )
        )

    return tuple(mappings)
