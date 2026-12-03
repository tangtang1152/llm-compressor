"""Native Qwen Full-Attention Block Forward for the OV A/B comparison."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import qdq
from . import block_forward_core as core
from .block_mapping import load_attention
from .ov_mapping import QwenOVMapping, transform_ov_weights
from .ov_search import search_source_hashes
from .run import load_capture
from .storage import file_sha256, object_hash, tensor_hash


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
                None
                if attention.v_proj.bias is None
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


def _build_quantized_weights(attention, mapping, output_scale, value_scale, proxy, device):
    v_weight = attention.v_proj.weight.detach().cpu().contiguous()
    o_weight = attention.o_proj.weight.detach().cpu().contiguous()
    v_bias = (
        None
        if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().contiguous()
    )
    transformed_v, transformed_bias, transformed_o = transform_ov_weights(
        v_weight, v_bias, o_weight, output_scale.cpu(), value_scale.cpu(), mapping
    )
    q_v = qdq(transformed_v.to(device), proxy, "weights").contiguous()
    q_o = qdq(transformed_o.to(device), proxy, "weights").contiguous()
    q_bias = None if transformed_bias is None else transformed_bias.to(device).contiguous()
    return q_v, q_bias, q_o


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


def _build_bf16_weights(attention, mapping, output_scale, value_scale, device):
    v_weight = attention.v_proj.weight.detach().cpu().contiguous()
    o_weight = attention.o_proj.weight.detach().cpu().contiguous()
    v_bias = (
        None
        if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().contiguous()
    )
    v_new, b_new, o_new = transform_ov_weights(
        v_weight, v_bias, o_weight, output_scale.cpu(), value_scale.cpu(), mapping
    )
    return (
        v_new.to(device),
        None if b_new is None else b_new.to(device),
        o_new.to(device),
    )


def _bf16_ov_forward(attention, hidden_states, context, variant, device):
    with _temporary_ov_weights(attention, *variant):
        return core.native_attention_forward(
            attention, hidden_states.to(device).unsqueeze(0).contiguous(), *context
        )


def _load_search_layer(search_dir: Path, layer: int):
    path = search_dir / f"layer-{layer:02d}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if packet.get("kind") != "qwen38-full-attention-ov-search" or packet.get("layer") != layer:
        raise ValueError(f"Invalid OV Search result: {path}")
    return packet


@torch.inference_mode()
def evaluate_layer(
    validation_cache,
    search_packet,
    mapping,
    samples,
    cap,
    device,
):
    name = mapping.name
    group = validation_cache["groups"][name]
    full = group["validation"]
    attention, language = load_attention(validation_cache["model_path"], name, device)
    base_v = attention.v_proj.weight.detach().cpu().contiguous()
    base_o = attention.o_proj.weight.detach().cpu().contiguous()
    base_vb = (
        None
        if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().contiguous()
    )
    if (
        tensor_hash(base_v) != search_packet["v_weight_sha256"]
        or tensor_hash(base_o) != search_packet["o_weight_sha256"]
        or (None if base_vb is None else tensor_hash(base_vb)) != search_packet.get("v_bias_sha256")
    ):
        raise ValueError(f"{name}: model V/O weights or V bias differ from OV capture/search")

    runs = search_packet["runs"]
    required = {
        f"{strategy}/{proxy}/{objective}"
        for strategy in ("A", "B")
        for proxy in ("MXFP8", "MXFP4")
        for objective in ("W-only", "W+A")
    }
    if set(runs) != required:
        raise ValueError(f"{name}: incomplete A/B Search arms")

    ones_o = torch.ones(mapping.query_width, dtype=base_o.dtype)
    ones_v = torch.ones(mapping.value_width, dtype=base_v.dtype)
    stats = {
        f"NoSmooth/{proxy}": core.MetricAccumulator()
        for proxy in ("MXFP8", "MXFP4")
    }
    stats.update({key: core.MetricAccumulator() for key in required})
    equivalence = {
        strategy: core.MetricAccumulator() for strategy in ("A", "B")
    }
    counters = Counter()
    documents = []

    # QDQ each distinct V/O weight variant once; reuse it for every Validation document.
    variants = {}
    for proxy in ("MXFP8", "MXFP4"):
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
    bf16_variants = {
        strategy: _build_bf16_weights(
            attention,
            mapping,
            runs[f"{strategy}/MXFP8/W-only"]["output_scale"],
            runs[f"{strategy}/MXFP8/W-only"]["value_scale"],
            device,
        )
        for strategy in ("A", "B")
    }

    for sample in samples:
        x = core.sample_activation_view(full, sample, cap)
        context = core.build_native_position_context(
            language, x.to(device).unsqueeze(0)
        )
        reference = core.bf16_block_reference(attention, x, *context, device)
        row = {"sample_id": sample["sample_id"], "length": len(x), "results": {}}

        for proxy in ("MXFP8", "MXFP4"):
            y = _quantized_ov_forward(
                attention, x, context, variants[f"NoSmooth/{proxy}"],
                proxy, device, counters,
            )
            row["results"][f"NoSmooth/{proxy}"] = stats[f"NoSmooth/{proxy}"].update(reference, y)

        # BF16 transform-only check: one scale per strategy, no QDQ anywhere.
        for strategy in ("A", "B"):
            y = _bf16_ov_forward(
                attention, x, context, bf16_variants[strategy], device
            )
            row["results"][f"BF16-equivalence/{strategy}"] = equivalence[
                strategy
            ].update(reference, y)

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
            strategy, proxy, objective = key.split("/")
            summary.append(
                dict(
                    strategy=strategy,
                    proxy=proxy,
                    objective=objective,
                    **accumulator.result(),
                )
            )
    eq_summary = [
        dict(strategy=strategy, **accumulator.result())
        for strategy, accumulator in equivalence.items()
    ]
    for proxy in ("MXFP8", "MXFP4"):
        if (
            counters[(proxy, "weights")] != 10
            or counters[(proxy, "activation_qdq")] != 10 * len(samples)
        ):
            raise ValueError(f"{name}: OV Block Forward QDQ reuse/count invariant failed")
    return dict(
        mapping=mapping.metadata(),
        cap=cap,
        documents=documents,
        summary=summary,
        bf16_equivalence=eq_summary,
        qdq_counts={f"{proxy}/{role}": count for (proxy, role), count in counters.items()},
        weight_sha256=dict(v_weight=tensor_hash(base_v), o_weight=tensor_hash(base_o),
                           v_bias=None if base_vb is None else tensor_hash(base_vb)),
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
    resume=False,
):
    validation_cache_path, ov_capture_dir = Path(validation_cache_path), Path(ov_capture_dir)
    search_dir, output = Path(search_dir), Path(output)
    validation_cache = load_capture(validation_cache_path)
    ov_manifest = json.loads((ov_capture_dir / "ov_capture.json").read_text())
    manifest_checksum = ov_manifest.pop("manifest_sha256", None)
    if (
        ov_manifest.get("kind") != "qwen38-full-attention-ov"
        or object_hash(ov_manifest) != manifest_checksum
    ):
        raise ValueError("Invalid or corrupt OV capture manifest")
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
            "ov_block_forward", "ov_mapping", "block_mapping",
            "block_forward_core", "run", "storage",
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
                existing.get("kind") != "qwen38-full-attention-ov-block-forward"
                or existing.get("validation_cache_sha256") != validation_sha
                or existing.get("ov_capture_sha256") != ov_manifest_sha
                or existing.get("search_result_sha256") != file_sha256(search_path)
                or existing.get("source_files") != source_files
                or existing.get("result", {}).get("mapping", {}).get("layer") != layer
                or existing.get("result", {}).get("cap") != cap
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
            validation_cache, search_packet, mapping, samples, cap, device
        )
        packet = dict(
            schema=1,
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
    return dict(output=str(output), layers=list(chosen), cap=cap)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--validation-cache", type=Path, required=True)
    parser.add_argument("--ov-capture", type=Path, required=True)
    parser.add_argument("--search-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cap", type=int, default=8192)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.cap < 1:
        parser.error("--cap must be positive")
    run_block_forward(
        args.validation_cache, args.ov_capture, args.search_dir, args.output,
        device=args.device, cap=args.cap, layers=args.layers, resume=args.resume,
    )


if __name__ == "__main__":
    main()
