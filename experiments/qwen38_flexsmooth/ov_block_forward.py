"""Native Qwen Full-Attention Block Forward for the corrected OV experiments."""
from __future__ import annotations

import argparse
import copy
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.flexsmooth_proxy.core import qdq
from . import block_forward_core as core
from .block_mapping import load_attention
from .ov_mapping import QwenOVMapping, transform_ov_weights
from .ov_search import search_source_hashes
from .run import load_capture
from .storage import file_sha256, object_hash, tensor_hash

FP32_EQUIVALENCE_NRMSE_TOLERANCE = 5e-5


def _mapping_from_packet(packet):
    value = packet["mapping"]
    return QwenOVMapping(
        layer=value["layer"],
        name=value["name"],
        value_path=value["value_path"],
        output_path=value["output_path"],
        query_heads=value["query_heads"],
        kv_heads=value["kv_heads"],
        head_dim=value["head_dim"],
        hidden_size=value["hidden_size"],
    )


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


def _temporary_ov_weights(attention, value_weight, value_bias, output_weight):
    class _Context:
        def __enter__(self):
            self.old_vw = attention.v_proj.weight.detach().clone()
            self.old_ow = attention.o_proj.weight.detach().clone()
            self.old_vb = (
                None if attention.v_proj.bias is None
                else attention.v_proj.bias.detach().clone()
            )
            with torch.no_grad():
                attention.v_proj.weight.copy_(value_weight)
                attention.o_proj.weight.copy_(output_weight)
                if self.old_vb is not None:
                    if value_bias is None:
                        raise ValueError("Missing transformed V bias")
                    attention.v_proj.bias.copy_(value_bias)
            return self

        def __exit__(self, exc_type, exc, tb):
            with torch.no_grad():
                attention.v_proj.weight.copy_(self.old_vw)
                attention.o_proj.weight.copy_(self.old_ow)
                if self.old_vb is not None:
                    attention.v_proj.bias.copy_(self.old_vb)
            return False

    return _Context()


def _input_qdq_hook(qdq_fn, proxy):
    def hook(module, args, kwargs):
        value = args[0] if args else kwargs.get("input")
        if not isinstance(value, torch.Tensor):
            raise ValueError("Projection input hook did not receive a Tensor")
        original_shape = value.shape
        quantized = qdq_fn(
            value.reshape(-1, value.shape[-1]), proxy, "input_activations"
        )
        if (
            quantized.shape != (value.numel() // value.shape[-1], value.shape[-1])
            or quantized.dtype != value.dtype
            or not torch.isfinite(quantized).all()
        ):
            raise ValueError("Projection activation QDQ changed shape/dtype or became nonfinite")
        quantized = quantized.reshape(original_shape)
        if args:
            return (quantized, *args[1:]), kwargs
        updated_kwargs = dict(kwargs)
        updated_kwargs["input"] = quantized
        return args, updated_kwargs

    return hook


def _build_transformed_weights(attention, mapping, output_scale, value_scale, device, dtype=None):
    target_dtype = attention.v_proj.weight.dtype if dtype is None else dtype
    v_weight = attention.v_proj.weight.detach().cpu().to(target_dtype).contiguous()
    o_weight = attention.o_proj.weight.detach().cpu().to(target_dtype).contiguous()
    v_bias = (
        None if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().to(target_dtype).contiguous()
    )
    v_new, b_new, o_new = transform_ov_weights(
        v_weight, v_bias, o_weight,
        output_scale.detach().cpu().float(), value_scale.detach().cpu().float(), mapping,
    )
    return (
        v_new.to(device),
        None if b_new is None else b_new.to(device),
        o_new.to(device),
    )


def _build_quantized_weights(attention, mapping, output_scale, value_scale, proxy, device):
    transformed_v, transformed_bias, transformed_o = _build_transformed_weights(
        attention, mapping, output_scale, value_scale, device
    )
    q_v = qdq(transformed_v, proxy, "weights").contiguous()
    q_o = qdq(transformed_o, proxy, "weights").contiguous()
    return q_v, transformed_bias, q_o


def _quantized_ov_forward(
    attention, hidden_states, context, variant, proxy, device, counters,
):
    v_weight, v_bias, o_weight = variant
    value_handle = attention.v_proj.register_forward_pre_hook(
        _input_qdq_hook(qdq, proxy), with_kwargs=True
    )
    # V' already makes the attention output z/so. Do not divide again at o_proj.
    output_handle = attention.o_proj.register_forward_pre_hook(
        _input_qdq_hook(qdq, proxy), with_kwargs=True
    )
    try:
        with _temporary_ov_weights(attention, v_weight, v_bias, o_weight):
            result = core.native_attention_forward(
                attention, hidden_states.to(device).unsqueeze(0).contiguous(), *context
            )
    finally:
        value_handle.remove()
        output_handle.remove()
    counters[(proxy, "activation_qdq")] += 2
    return result


def _bf16_ov_forward(attention, hidden_states, context, variant, device):
    with _temporary_ov_weights(attention, *variant):
        return core.native_attention_forward(
            attention, hidden_states.to(device).unsqueeze(0).contiguous(), *context
        )


def _fp32_ov_forward(attention_fp32, hidden_states_fp32, context_fp32, variant, device):
    with _temporary_ov_weights(attention_fp32, *variant):
        return core.native_attention_forward(
            attention_fp32,
            hidden_states_fp32.to(device).unsqueeze(0).contiguous(),
            *context_fp32,
        )


def _load_search_layer(search_dir: Path, layer: int):
    path = search_dir / f"layer-{layer:02d}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if (
        packet.get("schema") != 2
        or packet.get("kind") != "qwen38-full-attention-ov-search"
        or packet.get("layer") != layer
    ):
        raise ValueError(f"Invalid or obsolete OV Search result: {path}")
    return packet


@torch.inference_mode()
def evaluate_layer(
    validation_cache,
    search_packet,
    mapping,
    samples,
    cap,
    device,
    fp32_samples=2,
):
    name = mapping.name
    group = validation_cache["groups"][name]
    full = group["validation"]
    attention, language = load_attention(validation_cache["model_path"], name, device)
    base_v = attention.v_proj.weight.detach().cpu().contiguous()
    base_o = attention.o_proj.weight.detach().cpu().contiguous()
    base_vb = (
        None if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().contiguous()
    )
    if (
        tensor_hash(base_v) != search_packet["v_weight_sha256"]
        or tensor_hash(base_o) != search_packet["o_weight_sha256"]
        or (None if base_vb is None else tensor_hash(base_vb)) != search_packet.get("v_bias_sha256")
    ):
        raise ValueError(f"{name}: model V/O weights or V bias differ from OV capture/search")

    search_config = search_packet.get("config", {})
    strategies = tuple(search_config.get("strategies", ()))
    scopes = tuple(search_config.get("scopes", ()))
    proxies = tuple(search_config.get("proxies", ()))
    objectives = tuple(search_config.get("objectives", ()))
    if (
        not strategies or any(x not in ("A", "B") for x in strategies)
        or not scopes or any(x not in ("o-only", "v-plus-o") for x in scopes)
        or not proxies or any(x not in ("MXFP8", "MXFP4") for x in proxies)
        or not objectives or any(x not in ("W-only", "W+A") for x in objectives)
    ):
        raise ValueError(f"{name}: invalid Search arm configuration")
    runs = search_packet["runs"]
    required = {
        f"{strategy}/{scope}/{proxy}/{objective}"
        for strategy in strategies
        for scope in scopes
        for proxy in proxies
        for objective in objectives
    }
    if set(runs) != required:
        raise ValueError(f"{name}: incomplete A/B Search arms")

    ones_o = torch.ones(mapping.query_width, dtype=base_o.dtype)
    ones_v = torch.ones(mapping.value_width, dtype=base_v.dtype)
    stats = {
        f"NoSmooth/{proxy}": core.MetricAccumulator()
        for proxy in proxies
    }
    stats.update({key: core.MetricAccumulator() for key in required})
    equivalence_bf16 = {
        f"{strategy}/{scope}": core.MetricAccumulator()
        for strategy in strategies for scope in scopes
    }
    equivalence_fp32 = {
        f"{strategy}/{scope}": core.MetricAccumulator()
        for strategy in strategies for scope in scopes
    }
    counters = Counter()
    documents = []

    # Quantize each distinct V/O pair once; reuse it for every Validation document.
    variants = {}
    for proxy in proxies:
        variants[f"NoSmooth/{proxy}"] = _build_quantized_weights(
            attention, mapping, ones_o, ones_v, proxy, device
        )
        counters[(proxy, "weights")] += 2
    for key, run in runs.items():
        proxy = run["proxy"]
        variants[key] = _build_quantized_weights(
            attention, mapping, run["output_scale"], run["value_scale"], proxy, device
        )
        counters[(proxy, "weights")] += 2

    bf16_variants = {}
    scale_proxy = "MXFP8" if "MXFP8" in proxies else proxies[0]
    scale_objective = "W-only" if "W-only" in objectives else objectives[0]
    for strategy in strategies:
        for scope in scopes:
            run = runs[f"{strategy}/{scope}/{scale_proxy}/{scale_objective}"]
            bf16_variants[f"{strategy}/{scope}"] = _build_transformed_weights(
                attention, mapping, run["output_scale"], run["value_scale"], device
            )

    fp32_attention = None
    fp32_language = None
    fp32_variants = {}
    if fp32_samples > 0:
        fp32_attention = copy.deepcopy(attention).to(device=device, dtype=torch.float32)
        fp32_language = SimpleNamespace(
            config=language.config,
            rotary_emb=copy.deepcopy(language.rotary_emb).to(device=device, dtype=torch.float32),
        )
        for strategy in strategies:
            for scope in scopes:
                run = runs[f"{strategy}/{scope}/{scale_proxy}/{scale_objective}"]
                fp32_variants[f"{strategy}/{scope}"] = _build_transformed_weights(
                    fp32_attention, mapping, run["output_scale"], run["value_scale"],
                    device, dtype=torch.float32,
                )

    search_diagnostics = []
    for key, run in sorted(runs.items()):
        o_metrics = run.get("applied_o_projection_metrics") or {}
        v_metrics = run.get("applied_v_projection_metrics") or {}
        search_diagnostics.append(dict(
            arm=key,
            alpha=run["alpha"], beta=run["beta"],
            search_loss=run["search_loss"],
            applied_calibration_loss=run["applied_calibration_loss"],
            search_to_applied_nrmse_gap=run["search_to_applied_nrmse_gap"],
            applied_o_nrmse=o_metrics.get("nrmse"),
            applied_v_nrmse=v_metrics.get("nrmse"),
            output_scale_summary=run.get("output_scale_summary"),
            value_scale_summary=run.get("value_scale_summary"),
        ))

    for sample_index, sample in enumerate(samples):
        x = core.sample_activation_view(full, sample, cap)
        context = core.build_native_position_context(
            language, x.to(device).unsqueeze(0)
        )
        reference = core.bf16_block_reference(attention, x, *context, device)
        row = {"sample_id": sample["sample_id"], "length": len(x), "results": {}}

        for proxy in proxies:
            y = _quantized_ov_forward(
                attention, x, context, variants[f"NoSmooth/{proxy}"],
                proxy, device, counters,
            )
            row["results"][f"NoSmooth/{proxy}"] = stats[f"NoSmooth/{proxy}"].update(reference, y)

        for key, variant in bf16_variants.items():
            y = _bf16_ov_forward(attention, x, context, variant, device)
            row["results"][f"BF16-equivalence/{key}"] = equivalence_bf16[key].update(reference, y)

        if fp32_attention is not None and sample_index < fp32_samples:
            x32 = x.float()
            context32 = core.build_native_position_context(
                fp32_language, x32.to(device).unsqueeze(0)
            )
            reference32 = core.native_attention_forward(
                fp32_attention, x32.to(device).unsqueeze(0).contiguous(), *context32
            )
            for key, variant in fp32_variants.items():
                y32 = _fp32_ov_forward(
                    fp32_attention, x32, context32, variant, device
                )
                row["results"][f"FP32-equivalence/{key}"] = equivalence_fp32[key].update(
                    reference32, y32
                )
            del x32, context32, reference32

        for key in sorted(required):
            run = runs[key]
            proxy = run["proxy"]
            y = _quantized_ov_forward(
                attention, x, context, variants[key], proxy, device, counters,
            )
            row["results"][key] = stats[key].update(reference, y)
        documents.append(row)

    summary = []
    for key, accumulator in stats.items():
        if key.startswith("NoSmooth/"):
            mode, proxy = key.split("/")
            summary.append(dict(mode=mode, proxy=proxy, **accumulator.result()))
        else:
            strategy, scope, proxy, objective = key.split("/")
            summary.append(dict(
                strategy=strategy, scope=scope, proxy=proxy,
                objective=objective, **accumulator.result(),
            ))
    eq_bf16_summary = [
        dict(strategy=key.split("/", 1)[0], scope=key.split("/", 1)[1], **acc.result())
        for key, acc in equivalence_bf16.items()
    ]
    eq_fp32_summary = [
        dict(strategy=key.split("/", 1)[0], scope=key.split("/", 1)[1], **acc.result())
        for key, acc in equivalence_fp32.items() if acc.samples
    ]
    for row in eq_fp32_summary:
        if row["nrmse"] > FP32_EQUIVALENCE_NRMSE_TOLERANCE:
            raise ValueError(
                f"{name}/{row['strategy']}/{row['scope']}: true FP32 OV equivalence "
                f"failed (NRMSE={row['nrmse']:.8g} > "
                f"{FP32_EQUIVALENCE_NRMSE_TOLERANCE})"
            )
    for proxy in proxies:
        expected_weight_qdq = 2 * (1 + sum(1 for key in required if key.split("/")[2] == proxy))
        expected_activation_qdq = expected_weight_qdq * len(samples)
        if (
            counters[(proxy, "weights")] != expected_weight_qdq
            or counters[(proxy, "activation_qdq")] != expected_activation_qdq
        ):
            raise ValueError(f"{name}: OV Block Forward QDQ reuse/count invariant failed")

    return dict(
        mapping=mapping.metadata(),
        cap=cap,
        fp32_equivalence_samples=min(fp32_samples, len(samples)),
        documents=documents,
        summary=summary,
        search_diagnostics=search_diagnostics,
        bf16_equivalence=eq_bf16_summary,
        fp32_equivalence=eq_fp32_summary,
        qdq_counts={f"{proxy}/{role}": count for (proxy, role), count in counters.items()},
        weight_sha256=dict(
            v_weight=tensor_hash(base_v), o_weight=tensor_hash(base_o),
            v_bias=None if base_vb is None else tensor_hash(base_vb),
        ),
    )


def run_block_forward(
    validation_cache_path: Path,
    ov_capture_dir: Path,
    search_dir: Path,
    output: Path,
    *,
    device="cpu",
    cap=8192,
    layers=None,
    fp32_samples=2,
    resume=False,
):
    validation_cache_path, ov_capture_dir = Path(validation_cache_path), Path(ov_capture_dir)
    search_dir, output = Path(search_dir), Path(output)
    validation_cache = load_capture(validation_cache_path)
    ov_manifest = json.loads((ov_capture_dir / "ov_capture.json").read_text())
    manifest_checksum = ov_manifest.pop("manifest_sha256", None)
    if (
        ov_manifest.get("kind") != "qwen38-full-attention-ov"
        or ov_manifest.get("schema") != 2
        or object_hash(ov_manifest) != manifest_checksum
    ):
        raise ValueError("Invalid or obsolete OV capture manifest (schema 2 required)")
    from .ov_capture import _source_files
    if ov_manifest.get("source_files") != _source_files():
        raise ValueError("OV Capture source fingerprint differs from current implementation")
    ov_manifest["manifest_sha256"] = manifest_checksum
    ov_manifest_sha = file_sha256(ov_capture_dir / "ov_capture.json")
    if validation_cache.get("model_sha256") != ov_manifest.get("model_sha256"):
        raise ValueError("Validation and OV captures use different model checkpoints")
    samples = validation_cache["samples"].get("validation")
    if not samples:
        raise ValueError("P0 Validation cache is required for OV Block Forward")
    if device.startswith("npu"):
        torch.npu.set_device(torch.device(device))
    available = tuple(sorted(int(x) for x in ov_manifest["layers"]))
    chosen = available if layers is None else tuple(layers)
    if not chosen or len(set(chosen)) != len(chosen) or any(x not in available for x in chosen):
        raise ValueError("Invalid Block Forward layer selection")
    output.mkdir(parents=True, exist_ok=True)
    validation_sha = file_sha256(validation_cache_path)
    source_files = {
        name: file_sha256(Path(__file__).with_name(name + ".py"))
        for name in (
            "ov_block_forward", "ov_capture", "ov_mapping", "ov_objectives", "ov_search",
            "block_mapping", "block_forward_core", "run", "storage",
        )
    }
    for layer in chosen:
        target = output / f"layer-{layer:02d}.json"
        search_path = search_dir / f"layer-{layer:02d}.pt"
        if target.exists():
            if not resume:
                raise FileExistsError(target)
            existing = json.loads(target.read_text())
            if (
                existing.get("schema") != 2
                or existing.get("kind") != "qwen38-full-attention-ov-block-forward"
                or existing.get("validation_cache_sha256") != validation_sha
                or existing.get("ov_capture_sha256") != ov_manifest_sha
                or existing.get("search_result_sha256") != file_sha256(search_path)
                or existing.get("source_files") != source_files
                or existing.get("result", {}).get("mapping", {}).get("layer") != layer
                or existing.get("result", {}).get("cap") != cap
                or existing.get("result", {}).get("fp32_equivalence_samples") != min(fp32_samples, len(samples))
            ):
                raise ValueError(f"Existing Block Forward checkpoint is incompatible: {target}")
            continue
        search_packet = _load_search_layer(search_dir, layer)
        if (
            search_packet["capture_sha256"] != ov_manifest_sha
            or search_packet.get("capture_manifest_sha256") != manifest_checksum
            or search_packet.get("source_files") != search_source_hashes()
        ):
            raise ValueError(f"Layer {layer}: Search/OV capture provenance mismatch")
        mapping = _mapping_from_packet(search_packet)
        result = evaluate_layer(
            validation_cache, search_packet, mapping, samples, cap, device, fp32_samples
        )
        packet = dict(
            schema=2,
            kind="qwen38-full-attention-ov-block-forward",
            source_files=source_files,
            validation_cache_sha256=validation_sha,
            ov_capture_sha256=ov_manifest_sha,
            search_result_sha256=file_sha256(search_dir / f"layer-{layer:02d}.pt"),
            result=result,
        )
        _atomic_json(target, packet)
        if torch.device(device).type == "npu":
            torch.npu.synchronize(device)
            torch.npu.empty_cache()
        print(f"Completed OV Block Forward layer {layer}", flush=True)
    return dict(output=str(output), layers=list(chosen), cap=cap, fp32_samples=fp32_samples)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--ov-capture", type=Path, required=True)
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--fp32-samples", type=int, default=2,
                        help="Number of first Validation documents for true FP32 transform equivalence; 0 disables")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.cap < 1 or args.fp32_samples < 0:
        parser.error("cap must be positive and fp32-samples nonnegative")
    run_block_forward(
        args.validation_cache, args.ov_capture, args.search_dir, args.output,
        device=args.device, cap=args.cap, layers=args.layers,
        fp32_samples=args.fp32_samples, resume=args.resume,
    )


if __name__ == "__main__":
    main()
