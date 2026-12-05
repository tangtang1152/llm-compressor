"""Export Qwen3.8 P0 FlexSmooth variants from frozen Search scales.

This module deliberately does not run Capture or Search. It consumes the
completed runner_schema=2 Search artifact, transforms only the 16
input_layernorm -> Q/K/V mappings, quantizes transformed Q/K/V weights with
the existing compressed-tensors MXFP8 implementation, and merges those tensors
into a copy of the Mixed MXFP RTN checkpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from llmcompressor.modifiers.transform.flex_smooth.mappings import (
    scale_norm_weight,
)
from . import block_forward_core as block_core
from .storage import checkpoint_hashes, file_sha256, tensor_hash

QKV = ("q_proj", "k_proj", "v_proj")
VARIANTS = {"w-only": "W-only", "w+a": "W+A"}
EXPECTED_HIDDEN_SIZE = 5120
EXPECTED_LAYERS = 64
SEARCH_ROW_BUDGET = 2048
SEARCH_CANDIDATES = 42
NORM_WEIGHT_OFFSET = 1.0


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".pending-{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_weight_map(model_dir: Path) -> tuple[dict[str, str], str | None]:
    model_dir = Path(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = read_json(index_path)
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid safetensors index: {index_path}")
        return {str(k): str(v) for k, v in weight_map.items()}, index_path.name

    single = model_dir / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(
            f"Expected model.safetensors.index.json or model.safetensors in {model_dir}"
        )
    with safe_open(single, framework="pt", device="cpu") as stream:
        return {key: single.name for key in stream.keys()}, None


def _read_tensors(
    model_dir: Path, weight_map: dict[str, str], keys: list[str]
) -> dict[str, torch.Tensor]:
    missing = [key for key in keys if key not in weight_map]
    if missing:
        raise KeyError(f"Missing checkpoint tensors: {missing[:12]}")

    by_shard: dict[str, list[str]] = defaultdict(list)
    for key in keys:
        by_shard[weight_map[key]].append(key)

    result = {}
    root = Path(model_dir).resolve()
    for shard, shard_keys in by_shard.items():
        shard_path = (Path(model_dir) / shard).resolve()
        if root not in shard_path.parents:
            raise ValueError(f"Unsafe shard path outside model directory: {shard}")
        with safe_open(shard_path, framework="pt", device="cpu") as stream:
            available = set(stream.keys())
            absent = [key for key in shard_keys if key not in available]
            if absent:
                raise ValueError(f"Index/shard mismatch in {shard}: {absent[:8]}")
            for key in shard_keys:
                result[key] = stream.get_tensor(key)
    return result


def _text_config(config: dict) -> dict:
    nested = config.get("text_config")
    return nested if isinstance(nested, dict) else config


def _validate_model_configs(bf16_config: dict, mixed_config: dict) -> int:
    bf16_text = _text_config(bf16_config)
    mixed_text = _text_config(mixed_config)
    for label, config in (("BF16", bf16_text), ("Mixed RTN", mixed_text)):
        hidden = config.get("hidden_size")
        layers = config.get("num_hidden_layers")
        if hidden != EXPECTED_HIDDEN_SIZE or layers != EXPECTED_LAYERS:
            raise ValueError(
                f"{label} checkpoint is not the expected Qwen3.8-27B geometry: "
                f"hidden_size={hidden}, num_hidden_layers={layers}"
            )
    for label, config in (("BF16", bf16_config), ("Mixed RTN", mixed_config)):
        architectures = config.get("architectures") or []
        if architectures and not any("qwen3_5" in str(name).lower() for name in architectures):
            raise ValueError(f"{label} checkpoint architecture is not Qwen3.5/Qwen3.8: {architectures}")
    if bf16_text["hidden_size"] != mixed_text["hidden_size"]:
        raise ValueError("BF16 and Mixed RTN hidden sizes differ")
    return int(bf16_text["hidden_size"])


def _arg_is_mxfp8_weight(args: Any) -> bool:
    if not isinstance(args, dict):
        return False
    return (
        args.get("num_bits") == 8
        and str(args.get("type", "")).lower() == "float"
        and str(args.get("strategy", "")).lower() == "group"
        and args.get("group_size") == 32
        and args.get("symmetric") is True
        and args.get("dynamic", False) is False
        and str(args.get("scale_dtype", "uint8")).lower() in ("uint8", "torch.uint8")
    )


def _arg_is_mxfp8_dynamic_activation(args: Any) -> bool:
    if not isinstance(args, dict):
        return False
    return (
        args.get("num_bits") == 8
        and str(args.get("type", "")).lower() == "float"
        and str(args.get("strategy", "")).lower() == "group"
        and args.get("group_size") == 32
        and args.get("symmetric") is True
        and args.get("dynamic") is True
    )


def validate_mixed_mxfp8_config(config: dict) -> dict:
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
        if _arg_is_mxfp8_weight(group.get("weights")) and _arg_is_mxfp8_dynamic_activation(
            group.get("input_activations")
        ):
            matches.append(name)
    if not matches:
        raise ValueError(
            "Mixed RTN config has no W8A8 MXFP8 group "
            "(weights: float8/group32/static; input_activations: float8/group32/dynamic)"
        )
    return {
        "quant_method": quant.get("quant_method"),
        "format": quant.get("format"),
        "matching_config_groups": matches,
        "weights": {
            "num_bits": 8, "type": "float", "strategy": "group",
            "group_size": 32, "symmetric": True, "dynamic": False,
            "scale_dtype": "uint8",
        },
        "input_activations": {
            "num_bits": 8, "type": "float", "strategy": "group",
            "group_size": 32, "symmetric": True, "dynamic": True,
        },
    }


def validate_search_artifacts(search_path: Path, hidden_size: int) -> tuple[dict, dict]:
    """Validate the frozen Search result and its adjacent provenance manifests."""
    search_path = Path(search_path).resolve()
    search_root = search_path.parent
    required = {
        "search.json": search_root / "search.json",
        "run_manifest.json": search_root / "run_manifest.json",
        "selection_manifest.json": search_root / "selection_manifest.json",
    }
    missing = [name for name, path in required.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Search directory is missing required artifacts: {missing}")

    try:
        search = torch.load(
            search_path, map_location="cpu", weights_only=True, mmap=True
        )
    except TypeError:
        search = torch.load(search_path, map_location="cpu", weights_only=True)

    from experiments.flexsmooth_proxy.run import clean
    search_json = read_json(required["search.json"])
    if clean(search) != search_json:
        raise ValueError("search.pt and search.json are not identical representations")

    run_manifest = read_json(required["run_manifest.json"])
    selection = read_json(required["selection_manifest.json"])
    expected = list(block_core.expected_mapping_names())

    if search.get("runner_schema") != 2 or search.get("complete") is not True:
        raise ValueError("Expected a completed runner_schema=2 Search result")
    if search.get("run_id") != run_manifest.get("run_id"):
        raise ValueError("Search run_id does not match run_manifest.json")
    if search.get("groups") is None or set(search["groups"]) != set(expected) or len(search["groups"]) != len(expected):
        raise ValueError("Search does not contain exactly the 16 P0 Full Attention mappings")
    if search.get("hashes") != run_manifest.get("view_hashes"):
        raise ValueError("Search weight hashes do not match run_manifest.json")
    if search.get("search_sources") != run_manifest.get("math", {}).get("sources"):
        raise ValueError("Search source fingerprint differs from run_manifest.json")
    if search.get("provenance") != run_manifest.get("math", {}).get("provenance"):
        raise ValueError("Search numerical provenance differs from run_manifest.json")
    if search.get("capture_index_sha256") != run_manifest.get("math", {}).get("capture_sha256"):
        raise ValueError("Search capture fingerprint differs from run_manifest.json")
    if search.get("capture_source_sha256") != run_manifest.get("capture_sources"):
        raise ValueError("Search capture source fingerprint differs from run_manifest.json")
    if search.get("experiment_manifest") != run_manifest.get("experiment_manifest"):
        raise ValueError("Search experiment manifest differs from run_manifest.json")
    experiment = search.get("experiment_manifest", {})
    model_manifest = experiment.get("model", {})
    p0_manifest = experiment.get("stages", {}).get("P0", {})
    if (
        model_manifest.get("name") != "Qwen3.8-27B"
        or model_manifest.get("expected_decoder_layers") != EXPECTED_LAYERS
        or model_manifest.get("expected_full_attention_layers") != 16
        or p0_manifest.get("mapping") != "input_layernorm -> self_attn.q_proj/k_proj/v_proj"
        or p0_manifest.get("source_weight_offset") != NORM_WEIGHT_OFFSET
        or p0_manifest.get("weight_format") != "MXFP8"
        or p0_manifest.get("activation_format") != "MXFP8"
    ):
        raise ValueError("Frozen Search experiment manifest does not describe the expected P0 mapping")

    if selection.get("mappings") != expected:
        raise ValueError("selection_manifest.json does not describe the 16 P0 mappings")
    if set(selection.get("splits", {})) != {"calibration"}:
        raise ValueError("Expected the formal Search to use Calibration only")
    calibration = selection["splits"]["calibration"]
    if calibration.get("budget") != SEARCH_ROW_BUDGET:
        raise ValueError(
            f"Expected the frozen {SEARCH_ROW_BUDGET}-row Calibration selection, "
            f"got {calibration.get('budget')}"
        )
    if selection.get("selection_sha256") != search.get("search_config", {}).get("selection_sha256"):
        raise ValueError("Search selection hash does not match selection_manifest.json")
    if selection.get("capture_sha256") != search.get("capture_index_sha256"):
        raise ValueError("Selection and Search refer to different Capture indexes")

    math_config = search.get("search_config", {})
    if set(math_config.get("objectives", [])) != {"W-only", "W+A"}:
        raise ValueError("Search is missing W-only or W+A objective")
    if "MXFP8" not in math_config.get("proxies", []):
        raise ValueError("Search did not include MXFP8")

    from .parallel_search import sources as current_search_sources
    from .source_compat import compatible_sources
    if not compatible_sources(search["search_sources"], current_search_sources()):
        raise ValueError("Current Search implementation is incompatible with frozen Search scales")

    from experiments.flexsmooth_proxy.core import provenance
    if provenance() != search.get("provenance"):
        raise ValueError(
            "Current torch/compressed-tensors numerical provenance differs from Search; "
            "refusing to silently change the quantizer"
        )

    for mapping in expected:
        group = search["groups"][mapping]
        runs = group.get("runs", [])
        validated = block_core.validate_search_runs(runs, hidden_size)
        if len(runs) != 4:
            raise ValueError(f"{mapping}: expected four Search arms, got {len(runs)}")
        for key in (("MXFP8", "W-only"), ("MXFP8", "W+A")):
            run = validated[key]
            if len(run.get("candidates", [])) != SEARCH_CANDIDATES:
                raise ValueError(
                    f"{mapping}/{key}: expected {SEARCH_CANDIDATES} candidates"
                )
    return search, {
        "search_root": str(search_root),
        "search_pt_sha256": file_sha256(search_path),
        "search_json_sha256": file_sha256(required["search.json"]),
        "run_manifest_sha256": file_sha256(required["run_manifest.json"]),
        "selection_manifest_sha256": file_sha256(required["selection_manifest.json"]),
        "run_id": search["run_id"],
        "capture_index_sha256": search["capture_index_sha256"],
        "selection_sha256": selection["selection_sha256"],
    }


def validate_scale(scale: torch.Tensor, hidden_size: int) -> torch.Tensor:
    if not isinstance(scale, torch.Tensor) or tuple(scale.shape) != (hidden_size,):
        raise ValueError(f"Scale must be a Tensor with shape ({hidden_size},)")
    scale = scale.detach().cpu().contiguous()
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Scale must be finite and strictly positive")
    return scale


def transform_norm_weight(
    weight: torch.Tensor, scale: torch.Tensor, offset: float = NORM_WEIGHT_OFFSET
) -> torch.Tensor:
    """Transform an offset Norm in FP32 and retain its effective gamma precision."""
    scale = validate_scale(scale, weight.numel())
    transformed = scale_norm_weight(weight, scale, offset)
    if not torch.isfinite(transformed).all():
        raise ValueError("Norm compensation produced nonfinite values")
    return transformed.contiguous()


def transform_norm_bias(bias: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Transform a source Norm bias in FP32 and retain its precision."""
    scale = validate_scale(scale, bias.numel())
    compute_dtype = torch.float64 if bias.dtype == torch.float64 else torch.float32
    transformed = (
        bias.to(dtype=compute_dtype)
        / scale.to(device=bias.device, dtype=compute_dtype)
    )
    if not torch.isfinite(transformed).all():
        raise ValueError("Norm bias compensation produced nonfinite values")
    return transformed.contiguous()


def transform_linear_weight(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply W' = W diag(S), matching the Search/Block Forward storage-dtype multiply."""
    scale = validate_scale(scale, weight.shape[1]).to(dtype=weight.dtype)
    transformed = weight * scale.reshape(1, -1)
    if not torch.isfinite(transformed).all():
        raise ValueError("QKV smoothing produced nonfinite weights")
    return transformed.contiguous()


def _configure_device(device_name: str) -> torch.device:
    device = torch.device(device_name)
    if device.type == "npu":
        import torch_npu  # noqa: F401
        torch.npu.set_device(device)
    elif device.type == "cuda":
        torch.cuda.set_device(device)
    elif device.type != "cpu":
        raise ValueError(f"Unsupported export device: {device}")
    torch.set_num_threads(1)
    return device


@torch.no_grad()
def quantize_mxfp8_weight(
    weight_bf16: torch.Tensor, device: torch.device
) -> tuple[dict[str, torch.Tensor], dict]:
    """Use CT's real MXFP8 compressor and prove parity with the Block Forward QDQ."""
    from compressed_tensors.compressors.mxfp8 import MXFP8QuantizationCompressor
    from compressed_tensors.quantization.quant_scheme import MXFP8, QuantizationScheme
    from compressed_tensors.quantization.utils import calculate_qparams
    from experiments.flexsmooth_proxy.core import qdq

    args = MXFP8["weights"]
    if args.num_bits != 8 or args.group_size != 32 or not args.symmetric:
        raise ValueError("Installed compressed-tensors MXFP8 preset is not the expected W8 group32 scheme")
    if weight_bf16.ndim != 2 or weight_bf16.shape[1] % 32:
        raise ValueError(f"MXFP8 requires a 2-D weight with input width divisible by 32: {weight_bf16.shape}")
    if weight_bf16.dtype != torch.bfloat16:
        raise ValueError(f"Expected BF16 source QKV weight, got {weight_bf16.dtype}")

    weight = weight_bf16.to(device).contiguous()
    blocks = weight.unflatten(-1, (-1, 32))
    scale, zero_point = calculate_qparams(blocks.amin(-1), blocks.amax(-1), args)
    scheme = QuantizationScheme(targets=["Linear"], weights=args)
    compressed = MXFP8QuantizationCompressor.compress(
        {
            "weight": weight,
            "weight_scale": scale,
            "weight_zero_point": zero_point,
        },
        scheme=scheme,
    )
    if set(compressed) != {"weight", "weight_scale"}:
        raise ValueError(f"Unexpected symmetric MXFP8 compressed state keys: {sorted(compressed)}")

    # The exact same CT fake-QDQ is used by block_mapping.mapping_result.
    expected_qdq = qdq(weight, "MXFP8", "weights")
    decompressed = MXFP8QuantizationCompressor.decompress(
        compressed, scheme=scheme
    )["weight"]
    if decompressed.dtype != expected_qdq.dtype:
        decompressed = decompressed.to(expected_qdq.dtype)
    if not torch.equal(decompressed, expected_qdq):
        max_abs = float(
            (decompressed.float() - expected_qdq.float()).abs().max().item()
        )
        raise ValueError(
            f"Compressed MXFP8 weight does not match Block Forward QDQ (max_abs={max_abs})"
        )

    packed = {
        key: value.detach().cpu().contiguous()
        for key, value in compressed.items()
    }
    stats = {
        "weight_dtype": str(packed["weight"].dtype),
        "weight_scale_dtype": str(packed["weight_scale"].dtype),
        "weight_shape": list(packed["weight"].shape),
        "weight_scale_shape": list(packed["weight_scale"].shape),
        "block_forward_qdq_exact": True,
    }
    if device.type == "npu":
        torch.npu.synchronize(device)
        torch.npu.empty_cache()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    return packed, stats


def _module_prefix(mapping: str, projection: str) -> str:
    layer = mapping.rsplit(".input_layernorm", 1)[0]
    return f"{layer}.self_attn.{projection}"


def _validate_mixed_qkv_state(
    tensors: dict[str, torch.Tensor],
    weight_key: str,
    scale_key: str,
    source_weight: torch.Tensor,
    mixed_weight_map: dict[str, str],
) -> None:
    compressed_weight = tensors[weight_key]
    compressed_scale = tensors[scale_key]
    if tuple(compressed_weight.shape) != tuple(source_weight.shape):
        raise ValueError(f"{weight_key}: Mixed RTN weight shape differs from BF16 source")
    if not str(compressed_weight.dtype).startswith("torch.float8_e4m3"):
        raise ValueError(f"{weight_key}: expected MXFP8 FP8 storage, got {compressed_weight.dtype}")
    expected_scale_shape = (source_weight.shape[0], source_weight.shape[1] // 32)
    if tuple(compressed_scale.shape) != expected_scale_shape or compressed_scale.dtype != torch.uint8:
        raise ValueError(
            f"{scale_key}: expected uint8 MXFP8 scale {expected_scale_shape}, "
            f"got {compressed_scale.dtype} {tuple(compressed_scale.shape)}"
        )
    if weight_key.rsplit(".", 1)[0] + ".weight_zero_point" in mixed_weight_map:
        raise ValueError(f"{weight_key}: symmetric MXFP8 must not store weight_zero_point")


def build_variant_replacements(
    bf16_model: Path,
    mixed_model: Path,
    bf16_weight_map: dict[str, str],
    mixed_weight_map: dict[str, str],
    search: dict,
    variant: str,
    hidden_size: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[dict]]:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    objective = VARIANTS[variant]
    replacements: dict[str, torch.Tensor] = {}
    layer_reports = []

    for mapping in block_core.expected_mapping_names():
        group = search["groups"][mapping]
        runs = block_core.validate_search_runs(group["runs"], hidden_size)
        run = runs[("MXFP8", objective)]
        scale = validate_scale(run["scale"], hidden_size).to(torch.bfloat16)
        scale_hash = tensor_hash(scale)

        norm_weight_key = mapping + ".weight"
        norm_bias_key = mapping + ".bias"
        source_keys = [norm_weight_key]
        mixed_keys = [norm_weight_key]
        source_has_norm_bias = norm_bias_key in bf16_weight_map
        mixed_has_norm_bias = norm_bias_key in mixed_weight_map
        if source_has_norm_bias != mixed_has_norm_bias:
            raise ValueError(f"{mapping}: BF16/Mixed RTN norm bias presence differs")
        if source_has_norm_bias:
            source_keys.append(norm_bias_key)
            mixed_keys.append(norm_bias_key)

        for projection in QKV:
            prefix = _module_prefix(mapping, projection)
            source_keys.append(prefix + ".weight")
            mixed_keys.extend([prefix + ".weight", prefix + ".weight_scale"])
            bias_key = prefix + ".bias"
            source_has_bias = bias_key in bf16_weight_map
            mixed_has_bias = bias_key in mixed_weight_map
            if source_has_bias != mixed_has_bias:
                raise ValueError(f"{prefix}: BF16/Mixed RTN bias presence differs")
            if source_has_bias:
                source_keys.append(bias_key)
                mixed_keys.append(bias_key)

        source = _read_tensors(bf16_model, bf16_weight_map, source_keys)
        mixed = _read_tensors(mixed_model, mixed_weight_map, mixed_keys)

        norm_weight = source[norm_weight_key]
        if norm_weight.dtype != torch.bfloat16 or tuple(norm_weight.shape) != (hidden_size,):
            raise ValueError(f"{norm_weight_key}: expected BF16 offset RMSNorm weight")
        if not torch.equal(norm_weight, mixed[norm_weight_key]):
            raise ValueError(f"{mapping}: Mixed RTN Norm differs from original BF16")

        # Search captured the concatenated Q/K/V weights in this exact order.
        source_qkv = [source[_module_prefix(mapping, projection) + ".weight"] for projection in QKV]
        if any(weight.dtype != torch.bfloat16 for weight in source_qkv):
            raise ValueError(f"{mapping}: source Q/K/V weights must all be BF16")
        if any(weight.ndim != 2 or weight.shape[1] != hidden_size for weight in source_qkv):
            raise ValueError(f"{mapping}: invalid Q/K/V weight geometry")
        concatenated = torch.cat(source_qkv, dim=0).contiguous()
        expected_hash = search["hashes"][mapping]["weight"]
        actual_hash = tensor_hash(concatenated)
        if actual_hash != expected_hash:
            raise ValueError(
                f"{mapping}: BF16 checkpoint QKV hash differs from frozen Search "
                f"({actual_hash} != {expected_hash})"
            )

        replacements[norm_weight_key] = transform_norm_weight(norm_weight, scale)
        norm_bias_error = None
        if source_has_norm_bias:
            norm_bias = source[norm_bias_key]
            if not torch.equal(norm_bias, mixed[norm_bias_key]):
                raise ValueError(f"{mapping}: Mixed RTN Norm bias differs from BF16")
            replacements[norm_bias_key] = transform_norm_bias(norm_bias, scale)

        qkv_reports = []
        for projection, source_weight in zip(QKV, source_qkv, strict=True):
            prefix = _module_prefix(mapping, projection)
            weight_key = prefix + ".weight"
            scale_key = prefix + ".weight_scale"
            _validate_mixed_qkv_state(mixed, weight_key, scale_key, source_weight, mixed_weight_map)

            bias_key = prefix + ".bias"
            if bias_key in source:
                if not torch.equal(source[bias_key], mixed[bias_key]):
                    raise ValueError(f"{bias_key}: QKV bias differs from BF16; refusing export")
                # QKV bias is intentionally unchanged by FlexSmooth.

            smoothed = transform_linear_weight(source_weight, scale)
            packed, quant_report = quantize_mxfp8_weight(smoothed, device)
            if packed["weight"].dtype != mixed[weight_key].dtype:
                raise ValueError(
                    f"{weight_key}: exporter produced {packed['weight'].dtype}, "
                    f"but Mixed RTN stores {mixed[weight_key].dtype}"
                )
            if packed["weight_scale"].dtype != mixed[scale_key].dtype:
                raise ValueError(f"{scale_key}: exporter scale dtype differs from Mixed RTN")
            if tuple(packed["weight_scale"].shape) != tuple(mixed[scale_key].shape):
                raise ValueError(f"{scale_key}: exporter scale shape differs from Mixed RTN")

            replacements[weight_key] = packed["weight"]
            replacements[scale_key] = packed["weight_scale"]
            qkv_reports.append({"projection": projection, **quant_report})

        original_affine = 1.0 + norm_weight.float()
        restored_affine = (1.0 + replacements[norm_weight_key].float()) * scale.float()
        norm_affine_max_abs = float((restored_affine - original_affine).abs().max().item())
        if norm_affine_max_abs > 5e-6:
            raise ValueError(
                f"{mapping}: FP32 Norm compensation identity error is too large "
                f"({norm_affine_max_abs:.6g})"
            )
        if source_has_norm_bias:
            norm_bias_error = float(
                (replacements[norm_bias_key].float() * scale.float() - source[norm_bias_key].float())
                .abs().max().item()
            )
            if norm_bias_error > 5e-6:
                raise ValueError(
                    f"{mapping}: FP32 Norm bias compensation identity error is too large "
                    f"({norm_bias_error:.6g})"
                )

        layer_reports.append({
            "mapping": mapping,
            "layer": block_core.layer_index(mapping),
            "objective": objective,
            "alpha": run["alpha"],
            "beta": run["beta"],
            "search_loss": run["loss"],
            "scale_sha256_after_bf16_cast": scale_hash,
            "source_qkv_weight_sha256": actual_hash,
            "norm_weight_storage_dtype": str(replacements[norm_weight_key].dtype),
            "norm_bias_storage_dtype": (
                str(replacements[norm_bias_key].dtype) if source_has_norm_bias else None
            ),
            "norm_affine_identity_max_abs": norm_affine_max_abs,
            "norm_bias_identity_max_abs": norm_bias_error,
            "qkv": qkv_reports,
        })

    if len(layer_reports) != 16:
        raise ValueError(f"Expected 16 P0 mappings, built {len(layer_reports)}")
    if any(".o_proj." in key for key in replacements):
        raise AssertionError("P0 exporter must not modify o_proj")
    if any(".mlp." in key or ".linear_attn." in key for key in replacements):
        raise AssertionError("P0 exporter must not modify MLP or GDN tensors")
    return replacements, layer_reports


def _copy_non_weight_files(source_root: Path, target_root: Path) -> None:
    for source in Path(source_root).rglob("*"):
        if not source.is_file() or source.suffix == ".safetensors":
            continue
        relative = source.relative_to(source_root)
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def write_merged_checkpoint(
    source_root: Path,
    target_root: Path,
    replacements: dict[str, torch.Tensor],
) -> dict:
    """Copy Mixed RTN and replace only the explicit tensor allowlist."""
    source_root, target_root = Path(source_root), Path(target_root)
    if target_root.exists() and any(target_root.iterdir()):
        raise ValueError(f"Refusing to overwrite non-empty output checkpoint: {target_root}")
    target_root.mkdir(parents=True, exist_ok=True)

    weight_map, index_name = _load_weight_map(source_root)
    unknown = sorted(set(replacements) - set(weight_map))
    if unknown:
        raise KeyError(f"Replacement tensors are absent from Mixed RTN checkpoint: {unknown[:12]}")

    shard_names = sorted(set(weight_map.values()))
    replacement_by_shard: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for key, value in replacements.items():
        replacement_by_shard[weight_map[key]][key] = value.detach().cpu().contiguous()

    _copy_non_weight_files(source_root, target_root)
    modified_shards = []
    copied_shards = []
    for shard in shard_names:
        source_path = source_root / shard
        target_path = target_root / shard
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shard_replacements = replacement_by_shard.get(shard, {})
        if not shard_replacements:
            shutil.copy2(source_path, target_path)
            copied_shards.append(shard)
            continue

        with safe_open(source_path, framework="pt", device="cpu") as stream:
            keys = list(stream.keys())
            metadata = stream.metadata()
            tensors = {key: stream.get_tensor(key) for key in keys}
        missing = sorted(set(shard_replacements) - set(tensors))
        if missing:
            raise ValueError(f"{shard}: replacement tensors missing from shard: {missing}")
        for key, value in shard_replacements.items():
            if tuple(value.shape) != tuple(tensors[key].shape):
                raise ValueError(
                    f"{key}: replacement shape {tuple(value.shape)} != "
                    f"baseline {tuple(tensors[key].shape)}"
                )
            tensors[key] = value

        temporary = target_path.with_name(target_path.name + f".pending-{os.getpid()}")
        if metadata is None:
            save_file(tensors, str(temporary))
        else:
            save_file(tensors, str(temporary), metadata=metadata)
        os.replace(temporary, target_path)
        modified_shards.append(shard)

    # Copy unindexed safetensors sidecars (if any); they are not model weight shards.
    indexed = set(shard_names)
    for source in source_root.rglob("*.safetensors"):
        relative = str(source.relative_to(source_root))
        if relative in indexed:
            continue
        target = target_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    # For a single-file model, no index exists; the copied index state is implicit.
    if index_name is None and not (target_root / "model.safetensors").is_file():
        raise RuntimeError("Single-file model safetensors output is missing")

    audit = audit_merged_checkpoint(source_root, target_root, replacements)
    audit["modified_shards"] = modified_shards
    audit["byte_copied_shards"] = copied_shards
    return audit


def _same_storage(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare safetensor storage exactly, including FP8 and signed zero."""
    return (
        left.shape == right.shape and left.dtype == right.dtype
        and torch.equal(left.contiguous().reshape(-1).view(torch.uint8),
                        right.contiguous().reshape(-1).view(torch.uint8))
    )


def audit_merged_checkpoint(
    source_root: Path,
    target_root: Path,
    replacements: dict[str, torch.Tensor],
) -> dict:
    source_map, source_index = _load_weight_map(source_root)
    target_map, target_index = _load_weight_map(target_root)
    if source_map != target_map or source_index != target_index:
        raise ValueError("Output checkpoint index differs from Mixed RTN source")
    if set(replacements) - set(source_map):
        raise ValueError("Audit replacement allowlist contains unknown tensors")

    modified_shards = {
        source_map[key] for key in replacements
    }
    replaced_tensor_count = 0
    actual_changed_tensor_keys = []
    for shard in sorted(set(source_map.values())):
        source_path, target_path = source_root / shard, target_root / shard
        if shard not in modified_shards:
            if file_sha256(source_path) != file_sha256(target_path):
                raise ValueError(f"Unmodified shard bytes changed: {shard}")
            continue
        with safe_open(source_path, framework="pt", device="cpu") as source:
            with safe_open(target_path, framework="pt", device="cpu") as target:
                source_keys, target_keys = set(source.keys()), set(target.keys())
                if source_keys != target_keys:
                    raise ValueError(f"{shard}: tensor key set changed")
                if source.metadata() != target.metadata():
                    raise ValueError(f"{shard}: safetensors metadata changed")
                for key in source_keys:
                    before, after = source.get_tensor(key), target.get_tensor(key)
                    if key in replacements:
                        expected = replacements[key].detach().cpu().contiguous()
                        if not _same_storage(after, expected):
                            raise ValueError(f"{key}: exported tensor does not match replacement")
                        replaced_tensor_count += 1
                        if not _same_storage(before, after):
                            actual_changed_tensor_keys.append(key)
                    else:
                        if not _same_storage(before, after):
                            raise ValueError(f"Unintended tensor modification: {key}")

    if replaced_tensor_count != len(replacements):
        raise ValueError(
            f"Only {replaced_tensor_count}/{len(replacements)} replacement tensors were audited"
        )

    # Unindexed safetensors sidecars are copied byte-for-byte too.
    indexed_shards = set(source_map.values())
    def sidecars(root, indexed):
        return {
            str(path.relative_to(root))
            for path in Path(root).rglob("*.safetensors")
            if str(path.relative_to(root)) not in indexed
        }
    source_sidecars = sidecars(source_root, indexed_shards)
    target_sidecars = sidecars(target_root, indexed_shards)
    if source_sidecars != target_sidecars:
        raise ValueError("Unindexed safetensors sidecar set changed")
    for relative in sorted(source_sidecars):
        if file_sha256(source_root / relative) != file_sha256(target_root / relative):
            raise ValueError(f"Unindexed safetensors sidecar changed: {relative}")

    # All non-safetensors metadata/tokenizer/config files must remain byte-identical.
    def regular_files(root):
        return {
            str(path.relative_to(root))
            for path in Path(root).rglob("*")
            if path.is_file() and path.suffix != ".safetensors"
        }
    source_files, target_files = regular_files(source_root), regular_files(target_root)
    if source_files != target_files:
        raise ValueError("Output checkpoint has missing or additional non-weight files")
    for relative in sorted(source_files):
        if file_sha256(source_root / relative) != file_sha256(target_root / relative):
            raise ValueError(f"Non-weight checkpoint file changed: {relative}")

    unchanged_tensor_count = len(source_map) - len(replacements)
    return {
        "unchanged_tensor_count": unchanged_tensor_count,
        "replacement_tensor_count": replaced_tensor_count,
        "actually_changed_tensor_count": len(actual_changed_tensor_keys),
        "actually_changed_tensor_keys": sorted(actual_changed_tensor_keys),
        "all_non_replacement_tensors_identical": True,
        "all_non_weight_files_identical": True,
        "weight_map_identical": True,
    }


def _write_sha256s(root: Path) -> None:
    rows = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            rows.append(f"{file_sha256(path)}  {path.relative_to(root)}\n")
    (Path(root) / "SHA256SUMS").write_text("".join(rows), encoding="utf-8")


def export(args) -> dict:
    bf16_model = Path(args.bf16_model).resolve()
    mixed_model = Path(args.mixed_rtn_model).resolve()
    search_path = Path(args.search).resolve()
    output = Path(args.output).resolve()

    if not bf16_model.is_dir() or not mixed_model.is_dir():
        raise FileNotFoundError("Both BF16 and Mixed RTN model directories must exist")
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    for source in (bf16_model, mixed_model):
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Output directory must not overlap either source checkpoint directory")
    output.mkdir(parents=True, exist_ok=True)

    bf16_config = read_json(bf16_model / "config.json")
    mixed_config = read_json(mixed_model / "config.json")
    hidden_size = _validate_model_configs(bf16_config, mixed_config)
    quantization = validate_mixed_mxfp8_config(mixed_config)

    bf16_weight_map, _ = _load_weight_map(bf16_model)
    mixed_weight_map, _ = _load_weight_map(mixed_model)
    search, search_audit = validate_search_artifacts(search_path, hidden_size)
    device = _configure_device(args.device)

    bf16_before = checkpoint_hashes(bf16_model)
    mixed_before = checkpoint_hashes(mixed_model)
    output_reports = {}

    for variant in args.variants:
        slug = variant.replace("+", "_").replace("-", "_")
        print(f"[export] Building {variant} from frozen MXFP8 Search scales", flush=True)
        replacements, layer_reports = build_variant_replacements(
            bf16_model, mixed_model, bf16_weight_map, mixed_weight_map,
            search, variant, hidden_size, device,
        )
        checkpoint_dir = output / slug
        audit = write_merged_checkpoint(mixed_model, checkpoint_dir, replacements)
        manifest = {
            "schema": 1,
            "task": "Qwen3.8-27B P0 FlexSmooth model export",
            "variant": variant,
            "objective": VARIANTS[variant],
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "checkpoint": str(checkpoint_dir),
            "source_models": {
                "bf16_model": str(bf16_model),
                "mixed_rtn_model": str(mixed_model),
                "bf16_checkpoint_hashes": bf16_before,
                "mixed_rtn_checkpoint_hashes": mixed_before,
            },
            "frozen_search": search_audit,
            "transform": {
                "mapping_count": 16,
                "source_weight_offset": NORM_WEIGHT_OFFSET,
                "norm_weight": "FP32: ((1 + gamma_bf16) / S_bf16) - 1; stored as FP32",
                "norm_bias": "FP32: bias_bf16 / S_bf16; stored as FP32 (only if present)",
                "norm_parameter_storage_dtype": "float32",
                "runtime_dtype_requirement": (
                    "The model loader must preserve per-tensor FP32 Norm parameters; "
                    "a global BF16 load dtype may cast them back to BF16."
                ),
                "qkv_weight": "W * S, in BF16 storage dtype before MXFP8 RTN",
                "qkv_bias": "unchanged",
                "o_proj": "unchanged Mixed RTN",
                "gdn_mlp_mtp": "unchanged Mixed RTN",
                "capture_rerun": False,
                "search_rerun": False,
            },
            "quantization": {
                "weight_format": "MXFP8",
                "weight_bits": 8,
                "weight_group_size": 32,
                "weight_symmetric": True,
                "weight_dynamic": False,
                "activation_format": "MXFP8 dynamic group32, inherited unchanged from Mixed RTN",
                "baseline_config": quantization,
                "compressor": "compressed_tensors.compressors.mxfp8.MXFP8QuantizationCompressor",
                "decompressed_weight_equals_block_forward_qdq": True,
            },
            "layers": layer_reports,
            "tensor_audit": audit,
            "replacement_tensor_keys": sorted(replacements),
            "exporter_sha256": file_sha256(Path(__file__)),
        }
        output_reports[variant] = manifest
        write_json(output / f"{slug}.manifest.json", manifest)
        print(
            f"[export] {variant}: replaced {audit['replacement_tensor_count']} tensors; "
            f"{audit['unchanged_tensor_count']} untouched tensors verified",
            flush=True,
        )

    if checkpoint_hashes(bf16_model) != bf16_before:
        raise RuntimeError("Original BF16 checkpoint changed during export")
    if checkpoint_hashes(mixed_model) != mixed_before:
        raise RuntimeError("Original Mixed RTN checkpoint changed during export")

    summary = {
        "schema": 1,
        "status": "completed",
        "bf16_model": str(bf16_model),
        "mixed_rtn_model": str(mixed_model),
        "search": str(search_path),
        "output": str(output),
        "variants": {
            variant: {
                "checkpoint": str(output / variant.replace("+", "_").replace("-", "_")),
                "manifest": f"{variant.replace('+', '_').replace('-', '_')}.manifest.json",
                "replacement_tensor_count": output_reports[variant]["tensor_audit"]["replacement_tensor_count"],
                "unchanged_tensor_count": output_reports[variant]["tensor_audit"]["unchanged_tensor_count"],
                "block_forward_qdq_exact": output_reports[variant]["quantization"]["decompressed_weight_equals_block_forward_qdq"],
            }
            for variant in args.variants
        },
        "original_checkpoints_unchanged": True,
    }
    write_json(output / "summary.json", summary)
    _write_sha256s(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bf16-model", required=True, type=Path)
    parser.add_argument("--mixed-rtn-model", required=True, type=Path)
    parser.add_argument("--search", required=True, type=Path, help="Completed Search results/search.pt")
    parser.add_argument("--output", required=True, type=Path, help="New, empty output directory")
    parser.add_argument("--device", default="cpu", help="cpu or npu:0; one QKV matrix is quantized at a time")
    parser.add_argument(
        "--variants", nargs="+", choices=tuple(VARIANTS), default=["w-only", "w+a"],
        help="Which frozen Search objectives to export (default: both)",
    )
    args = parser.parse_args()
    if len(args.variants) != len(set(args.variants)):
        parser.error("--variants must not contain duplicates")
    summary = export(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
