"""Export selected MLP C/D scales into a copy of the Mixed MXFP RTN checkpoint."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .mlp_mapping import transform_mlp_weights
from .mlp_search import _load_capture, task_key
from .mlp_storage import (
    atomic_json,
    checkpoint_hashes,
    file_sha256,
    object_hash,
    read_json,
    read_tensors,
    tensor_hash,
    weight_map,
)


def _load_search(search_path: Path, capture_sha: str):
    search = torch.load(search_path, map_location="cpu", weights_only=True)
    if search.get("schema") != 1 or search.get("kind") != "qwen38-mlp-cd-search-results":
        raise ValueError("Expected aggregated MLP C/D Search results")
    if search.get("capture_sha256") != capture_sha or not search.get("complete"):
        raise ValueError("MLP Search is incomplete or belongs to another Capture")
    from .mlp_search import _search_source_hashes
    if search.get("sources") != _search_source_hashes():
        raise ValueError("MLP Search source fingerprint changed since Search")
    return search


def _get_scale(search: dict, mapping_type: str, layer: int, objective: str) -> torch.Tensor:
    key = task_key(mapping_type, layer)
    run = search.get("groups", {}).get(key, {}).get("runs", {}).get(objective)
    if run is None:
        raise ValueError(f"Missing Search result {key}/{objective}")
    scale = run.get("scale")
    if not isinstance(scale, torch.Tensor) or scale.ndim != 1:
        raise ValueError(f"Invalid Search scale {key}/{objective}")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"Nonfinite/nonpositive Search scale {key}/{objective}")
    return scale.detach().cpu().contiguous()


def _validate_mixed_mxfp4_config(config: dict) -> dict:
    quant = config.get("quantization_config")
    if not isinstance(quant, dict):
        raise ValueError("Mixed RTN config.json has no quantization_config")
    groups = quant.get("config_groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("Mixed RTN quantization_config has no config_groups")
    matches = []
    for name, group in groups.items():
        if not isinstance(group, dict):
            continue
        weights = group.get("weights")
        if not isinstance(weights, dict):
            continue
        activations = group.get("input_activations")
        if (
            weights.get("num_bits") == 4
            and str(weights.get("type", "")).lower() == "float"
            and str(weights.get("strategy", "")).lower() == "group"
            and weights.get("group_size") == 32
            and weights.get("symmetric") is True
            and isinstance(activations, dict)
            and activations.get("num_bits") == 4
            and str(activations.get("type", "")).lower() == "float"
            and str(activations.get("strategy", "")).lower() == "group"
            and activations.get("group_size") == 32
            and activations.get("symmetric") is True
            and activations.get("dynamic") is True
        ):
            matches.append(name)
    if not matches:
        raise ValueError("Mixed RTN config has no symmetric group32 MXFP4 weight quantization group")
    return {
        "quant_method": quant.get("quant_method"),
        "format": quant.get("format"),
        "matching_mxfp4_groups": matches,
        "weights": {"num_bits": 4, "type": "float", "strategy": "group", "group_size": 32, "symmetric": True},
        "input_activations": {"num_bits": 4, "type": "float", "strategy": "group", "group_size": 32, "symmetric": True, "dynamic": True},
    }


@torch.no_grad()
def quantize_mxfp4_weight(weight_bf16: torch.Tensor, device: torch.device) -> tuple[dict[str, torch.Tensor], dict]:
    """Pack MXFP4 using CT and prove exact parity with Block Forward's fake QDQ."""
    from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
    from compressed_tensors.quantization.quant_scheme import MXFP4, QuantizationScheme
    from compressed_tensors.quantization.utils import calculate_qparams
    from experiments.flexsmooth_proxy.core import qdq

    args = MXFP4["weights"]
    if args.num_bits != 4 or args.group_size != 32 or not args.symmetric:
        raise ValueError("Installed CT MXFP4 preset is not symmetric group32")
    if weight_bf16.ndim != 2 or weight_bf16.shape[1] % 32:
        raise ValueError(f"MXFP4 requires 2D weight with input width divisible by 32: {tuple(weight_bf16.shape)}")
    if weight_bf16.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 source MLP weight, got {weight_bf16.dtype}")

    weight = weight_bf16.to(device).contiguous()
    blocks = weight.unflatten(-1, (-1, 32))
    scale, zero_point = calculate_qparams(blocks.amin(-1), blocks.amax(-1), args)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    compressed = MXFP4PackedCompressor.compress(
        {"weight": weight, "weight_scale": scale, "weight_zero_point": zero_point},
        scheme,
    )
    expected_keys = {"weight_packed", "weight_scale"}
    if set(compressed) != expected_keys:
        raise ValueError(f"Unexpected symmetric MXFP4 compressed state: {sorted(compressed)}")
    expected_qdq = qdq(weight, "MXFP4", "weights")
    decompressed = MXFP4PackedCompressor.decompress(compressed, scheme=scheme)["weight"]
    if decompressed.dtype != expected_qdq.dtype:
        decompressed = decompressed.to(expected_qdq.dtype)
    if not torch.equal(decompressed, expected_qdq):
        max_abs = float((decompressed.float() - expected_qdq.float()).abs().max().item())
        raise ValueError(f"Packed MXFP4 differs from Block Forward QDQ (max_abs={max_abs})")
    packed = {key: value.detach().cpu().contiguous() for key, value in compressed.items()}
    del weight, blocks, scale, zero_point, compressed, expected_qdq, decompressed
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return packed, {
        "weight_shape": list(weight_bf16.shape),
        "weight_packed_shape": list(packed["weight_packed"].shape),
        "weight_packed_dtype": str(packed["weight_packed"].dtype),
        "weight_scale_shape": list(packed["weight_scale"].shape),
        "weight_scale_dtype": str(packed["weight_scale"].dtype),
        "block_forward_qdq_exact": True,
        "weight_packed_sha256": tensor_hash(packed["weight_packed"]),
        "weight_scale_sha256": tensor_hash(packed["weight_scale"]),
    }


def _validate_mixed_state(mixed: dict, prefix: str, source_weight: torch.Tensor, weight_map: dict):
    packed_key = prefix + ".weight_packed"
    scale_key = prefix + ".weight_scale"
    if packed_key not in mixed or scale_key not in mixed:
        raise KeyError(
            f"{prefix}: Mixed RTN checkpoint does not expose MXFP4 packed keys; "
            "expected .weight_packed and .weight_scale"
        )
    packed, scale = mixed[packed_key], mixed[scale_key]
    expected_packed = (source_weight.shape[0], source_weight.shape[1] // 2)
    expected_scale = (source_weight.shape[0], source_weight.shape[1] // 32)
    if tuple(packed.shape) != expected_packed:
        raise ValueError(f"{packed_key}: expected shape {expected_packed}, got {tuple(packed.shape)}")
    if tuple(scale.shape) != expected_scale or scale.dtype != torch.uint8:
        raise ValueError(f"{scale_key}: expected uint8 shape {expected_scale}, got {scale.dtype} {tuple(scale.shape)}")
    zp_key = prefix + ".weight_zero_point"
    if zp_key in weight_map:
        raise ValueError(f"{prefix}: symmetric MXFP4 must not contain weight_zero_point")
    return packed_key, scale_key


@torch.no_grad()
def validate_mixed_mxfp4_weight(
    source_weight: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, device: torch.device
) -> dict:
    """Prove the Mixed RTN packed MLP tensor matches the baseline CT fake-QDQ."""
    from compressed_tensors.compressors.mxfp4.base import MXFP4PackedCompressor
    from compressed_tensors.quantization.quant_scheme import MXFP4, QuantizationScheme
    from experiments.flexsmooth_proxy.core import qdq

    scheme = QuantizationScheme(targets=["Linear"], weights=MXFP4["weights"])
    state = {"weight_packed": packed.to(device), "weight_scale": scale.to(device)}
    decompressed = MXFP4PackedCompressor.decompress(state, scheme=scheme)["weight"]
    expected = qdq(source_weight.to(device), "MXFP4", "weights")
    if decompressed.dtype != expected.dtype:
        decompressed = decompressed.to(expected.dtype)
    if not torch.equal(decompressed, expected):
        max_abs = float((decompressed.float() - expected.float()).abs().max().item())
        raise ValueError(f"Mixed RTN baseline MXFP4 differs from CT QDQ (max_abs={max_abs})")
    report = {"baseline_qdq_exact": True, "baseline_dequantized_sha256": tensor_hash(decompressed)}
    del state, decompressed, expected
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return report


def export_mlp_variant(
    capture_dir: Path,
    search_path: Path,
    mixed_model: Path,
    output_model: Path,
    *,
    mapping: str,
    c_objective: str = "W+A",
    d_objective: str = "W+A",
    device_name: str = "npu:0",
    layers: list[int] | None = None,
):
    from .export_model import _validate_model_configs, write_merged_checkpoint
    from safetensors import safe_open

    capture, capture_sha = _load_capture(Path(capture_dir))
    search = _load_search(Path(search_path), capture_sha)
    model_dir = Path(capture["model_path"])
    mixed_model, output_model = Path(mixed_model), Path(output_model)
    if checkpoint_hashes(model_dir) != capture["model_files"]:
        raise ValueError("BF16 source checkpoint changed since MLP Capture")
    if not mixed_model.is_dir():
        raise FileNotFoundError(mixed_model)
    if output_model.exists() and any(output_model.iterdir()):
        raise ValueError(f"Refusing to overwrite nonempty export directory: {output_model}")

    if mapping not in ("C", "D", "CD"):
        raise ValueError("mapping must be C, D or CD")
    if c_objective not in ("W-only", "W+A") or d_objective not in ("W-only", "W+A"):
        raise ValueError("Search objective must be W-only or W+A")
    if mapping == "C":
        d_objective = None
    elif mapping == "D":
        c_objective = None

    if device_name.startswith("npu"):
        import torch_npu  # noqa: F401
        torch.npu.set_device(torch.device(device_name))
    elif device_name.startswith("cuda"):
        torch.cuda.set_device(torch.device(device_name))
    elif device_name != "cpu":
        raise ValueError(f"Unsupported export device: {device_name}")
    device = torch.device(device_name)
    torch.set_num_threads(1)

    source_map, _ = weight_map(model_dir)
    mixed_map, _ = weight_map(mixed_model)
    mixed_config = read_json(mixed_model / "config.json")
    source_config = read_json(model_dir / "config.json")
    _validate_model_configs(source_config, mixed_config)
    mixed_quant = _validate_mixed_mxfp4_config(mixed_config)
    replacements: dict[str, torch.Tensor] = {}
    layer_reports = []

    selected = sorted(int(x) for x in capture["layer_records"]) if layers is None else list(layers)
    if not selected or len(selected) != len(set(selected)) or any(str(x) not in capture["layer_records"] for x in selected):
        raise ValueError("Invalid MLP Export layer selection")

    for layer in selected:
        prefix = f"model.language_model.layers.{layer}"
        norm_key = prefix + ".post_attention_layernorm.weight"
        gate_prefix = prefix + ".mlp.gate_proj"
        up_prefix = prefix + ".mlp.up_proj"
        down_prefix = prefix + ".mlp.down_proj"
        source_keys = [
            norm_key,
            gate_prefix + ".weight",
            up_prefix + ".weight",
            down_prefix + ".weight",
        ]
        source = read_tensors(model_dir, source_map, source_keys)
        base_weights = {
            "gate_weight": source[gate_prefix + ".weight"],
            "up_weight": source[up_prefix + ".weight"],
            "down_weight": source[down_prefix + ".weight"],
        }
        if any(value.dtype != torch.bfloat16 for value in (source[norm_key], *base_weights.values())):
            raise ValueError(f"Layer {layer}: Export requires BF16 source tensors")

        capture_record = capture["layer_records"][str(layer)]
        for name, key in (("norm_weight", norm_key), ("gate_weight", gate_prefix + ".weight"),
                          ("up_weight", up_prefix + ".weight"), ("down_weight", down_prefix + ".weight")):
            if tensor_hash(source[key]) != capture_record["weight_hashes"][name]:
                raise ValueError(f"Layer {layer}: source {name} hash differs from Capture")

        c_scale = _get_scale(search, "C", layer, c_objective) if c_objective else None
        d_scale = _get_scale(search, "D", layer, d_objective) if d_objective else None
        transformed = transform_mlp_weights(
            base_weights,
            c_scale=c_scale,
            d_scale=d_scale,
            norm_weight=source[norm_key],
        )
        if norm_key not in mixed_map:
            raise KeyError(f"Mixed RTN checkpoint is missing {norm_key}")
        mixed_norm = read_tensors(mixed_model, mixed_map, [norm_key])[norm_key]
        if not torch.equal(mixed_norm, source[norm_key]):
            raise ValueError(f"Layer {layer}: Mixed RTN Norm differs from BF16 source")
        if c_scale is not None:
            replacements[norm_key] = transformed["norm_weight"].detach().cpu().contiguous()

        projection_reports = []
        for projection, source_weight, transformed_key in (
            ("gate_proj", base_weights["gate_weight"], "gate_weight"),
            ("up_proj", base_weights["up_weight"], "up_weight"),
            ("down_proj", base_weights["down_weight"], "down_weight"),
        ):
            module_prefix = prefix + ".mlp." + projection
            mixed_state = read_tensors(
                mixed_model, mixed_map,
                [module_prefix + ".weight_packed", module_prefix + ".weight_scale"],
            )
            packed_key, scale_key = _validate_mixed_state(
                mixed_state, module_prefix, source_weight, mixed_map
            )
            baseline_parity = validate_mixed_mxfp4_weight(
                source_weight, mixed_state[packed_key], mixed_state[scale_key], device
            )
            packed, report = quantize_mxfp4_weight(transformed[transformed_key], device)
            report.update(baseline_parity)
            for key in ("weight_packed", "weight_scale"):
                if tuple(packed[key].shape) != tuple(mixed_state[packed_key if key == "weight_packed" else scale_key].shape):
                    raise ValueError(f"{module_prefix}.{key}: exported shape differs from Mixed RTN")
                if packed[key].dtype != mixed_state[packed_key if key == "weight_packed" else scale_key].dtype:
                    raise ValueError(f"{module_prefix}.{key}: exported dtype differs from Mixed RTN")
            replacements[packed_key] = packed["weight_packed"]
            replacements[scale_key] = packed["weight_scale"]
            projection_reports.append({"projection": projection, **report})

        layer_reports.append({
            "layer": layer,
            "mapping": mapping,
            "c_objective": c_objective,
            "d_objective": d_objective,
            "c_scale_sha256": tensor_hash(c_scale) if c_scale is not None else None,
            "d_scale_sha256": tensor_hash(d_scale) if d_scale is not None else None,
            "source_weight_hashes": capture_record["weight_hashes"],
            "norm_weight_sha256": tensor_hash(replacements[norm_key]) if c_scale is not None else None,
            "projections": projection_reports,
        })
        if device.type == "npu":
            torch.npu.synchronize(device)
            torch.npu.empty_cache()
        elif device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        print(f"Prepared MLP export layer {layer}", flush=True)

    if not layer_reports:
        raise ValueError("No MLP layers were exported")
    if any(".self_attn." in key or ".linear_attn." in key for key in replacements):
        raise AssertionError("MLP exporter must not modify attention or GDN tensors")

    audit = write_merged_checkpoint(mixed_model, output_model, replacements)
    from . import mlp_export, mlp_mapping, mlp_storage, export_model
    export_sources = {
        "mlp_export.py": file_sha256(Path(mlp_export.__file__)),
        "mlp_mapping.py": file_sha256(Path(mlp_mapping.__file__)),
        "mlp_storage.py": file_sha256(Path(mlp_storage.__file__)),
        "export_model.py": file_sha256(Path(export_model.__file__)),
    }
    manifest = {
        "schema": 1,
        "kind": "qwen38-mlp-cd-export",
        "mapping": mapping,
        "c_objective": c_objective,
        "d_objective": d_objective,
        "capture_sha256": capture_sha,
        "search_sha256": file_sha256(search_path),
        "source_model": str(model_dir.resolve()),
        "source_model_files": capture["model_files"],
        "mixed_model": str(mixed_model.resolve()),
        "mixed_model_files": checkpoint_hashes(mixed_model),
        "mixed_quantization": mixed_quant,
        "output_model": str(output_model.resolve()),
        "device": device_name,
        "export_sources": export_sources,
        "layers": layer_reports,
        "replacement_tensor_count": len(replacements),
        "audit": audit,
        "output_model_files": checkpoint_hashes(output_model),
    }
    manifest["manifest_sha256"] = object_hash(manifest)
    atomic_json(output_model / "mlp_export_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--mixed-model", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--mapping", choices=("C", "D", "CD"), required=True)
    parser.add_argument("--c-objective", choices=("W-only", "W+A"), default="W+A")
    parser.add_argument("--d-objective", choices=("W-only", "W+A"), default="W+A")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--layers", type=int, nargs="+")
    args = parser.parse_args()
    export_mlp_variant(
        args.capture, args.search, args.mixed_model, args.output_model,
        mapping=args.mapping, c_objective=args.c_objective,
        d_objective=args.d_objective, device_name=args.device, layers=args.layers,
    )


if __name__ == "__main__":
    main()
