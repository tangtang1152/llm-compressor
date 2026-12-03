"""Capture Qwen V->O inputs by replaying the native attention on the P0 cache.

The P0 calibration cache already contains the exact BF16 input to each native
Full-Attention module. Replaying one attention layer at a time avoids a second
64-layer model pass and records the true post-GQA/post-gate input to o_proj.
"""
from __future__ import annotations

import argparse
import bisect
import json
import os
import tempfile
from pathlib import Path

import torch

from . import block_forward_core as core
from .block_mapping import load_attention
from .run import load_capture
from .runner_view import select_rows, split_ids
from .storage import checkpoint_hashes, file_sha256, object_hash, tensor_hash
from .ov_mapping import _resolve_mapping


def _atomic_torch_save(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _atomic_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".pending")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)


@torch.inference_mode()
def _capture_o_input(attention, language, hidden_states: torch.Tensor, device: str):
    x = hidden_states.to(device).unsqueeze(0).contiguous()
    context = core.build_native_position_context(language, x)
    captured = []

    def hook(module, args, kwargs):
        value = args[0] if args else kwargs.get("input")
        if not isinstance(value, torch.Tensor) or value.ndim != 3:
            raise ValueError("o_proj hook did not receive [batch, sequence, channels]")
        captured.append(value.detach().reshape(-1, value.shape[-1]).cpu().contiguous())

    handle = attention.o_proj.register_forward_pre_hook(hook, with_kwargs=True)
    try:
        output = core.native_attention_forward(attention, x, *context)
    finally:
        handle.remove()
    if len(captured) != 1:
        raise ValueError(f"Expected one o_proj input capture, got {len(captured)}")
    value = captured[0]
    if value.shape[0] != hidden_states.shape[0] or not torch.isfinite(value).all():
        raise ValueError("Invalid captured o_proj activation")
    if output.shape[:2] != x.shape[:2]:
        raise ValueError("Native attention replay changed batch/sequence shape")
    return value


def _selected_local_positions(samples, selected_indices):
    for sample in samples:
        start = sample["offset"]
        end = start + sample["length"]
        left = bisect.bisect_left(selected_indices, start)
        right = bisect.bisect_left(selected_indices, end)
        yield sample, [index - start for index in selected_indices[left:right]]


def _capture_layer(cache, mapping_name, samples, selected_indices, device, source_files):
    attention, language = load_attention(cache["model_path"], mapping_name, device)
    group = cache["groups"][mapping_name]
    full = group["calibration"]
    mapping = _resolve_mapping(
        int(mapping_name.split(".")[3]), language.config, attention
    )

    v_weight = attention.v_proj.weight.detach().cpu().contiguous().clone()
    o_weight = attention.o_proj.weight.detach().cpu().contiguous().clone()
    v_bias = (
        None
        if attention.v_proj.bias is None
        else attention.v_proj.bias.detach().cpu().contiguous().clone()
    )
    o_chunks, v_input_chunks = [], []
    for sample, local_positions in _selected_local_positions(samples, selected_indices):
        if not local_positions:
            continue
        x = full.narrow(0, sample["offset"], sample["length"])
        # P0's input_layernorm -> Q/K/V capture is the exact tensor entering
        # v_proj. Keep the same selected rows so V-side QDQ can be assessed.
        index = torch.tensor(local_positions, dtype=torch.long)
        v_input_chunks.append(x.index_select(0, index).contiguous())
        captured = _capture_o_input(attention, language, x, device)
        o_chunks.append(captured.index_select(0, index).contiguous())
        del x, captured
    if not o_chunks:
        raise ValueError(f"{mapping_name}: no selected Calibration rows")
    calibration = torch.cat(o_chunks, dim=0).contiguous()
    v_input = torch.cat(v_input_chunks, dim=0).contiguous()
    expected_rows = len(selected_indices)
    if calibration.shape != (expected_rows, mapping.query_width):
        raise ValueError(
            f"{mapping_name}: captured O input {tuple(calibration.shape)} != "
            f"({expected_rows}, {mapping.query_width})"
        )
    if calibration.dtype != o_weight.dtype or v_input.dtype != v_weight.dtype:
        raise ValueError("Captured O/V inputs and corresponding weights must share storage dtype")
    if v_input.shape != (expected_rows, mapping.hidden_size):
        raise ValueError(
            f"{mapping_name}: captured V input {tuple(v_input.shape)} != "
            f"({expected_rows}, {mapping.hidden_size})"
        )
    if not torch.isfinite(calibration).all() or not torch.isfinite(v_input).all():
        raise ValueError("Nonfinite O/V projection activation")

    payload = dict(
        schema=2,
        source_files=source_files,
        mapping=mapping.metadata(),
        calibration=calibration,
        v_input=v_input,
        o_weight=o_weight,
        v_weight=v_weight,
        v_bias=v_bias,
        hashes=dict(
            calibration=tensor_hash(calibration),
            v_input=tensor_hash(v_input),
            o_weight=tensor_hash(o_weight),
            v_weight=tensor_hash(v_weight),
            v_bias=None if v_bias is None else tensor_hash(v_bias),
        ),
    )
    return payload


def _source_files():
    return {
        **{
            name + ".py": file_sha256(Path(__file__).with_name(name + ".py"))
            for name in (
                "ov_capture", "ov_mapping", "block_mapping",
                "block_forward_core", "runner_view", "storage", "run",
            )
        },
        "qwen35.py": file_sha256(
            Path(__file__).parents[2]
            / "src" / "llmcompressor" / "modifiers" / "transform"
            / "flex_smooth" / "qwen35.py"
        ),
    }


def capture_ov(
    p0_cache_path: Path,
    output: Path,
    *,
    device="cpu",
    tokens=2048,
    layers=None,
    resume=False,
):
    p0_cache_path, output = Path(p0_cache_path), Path(output)
    cache = load_capture(p0_cache_path)
    if (
        cache.get("kind") != "real"
        or cache.get("schema") != 2
        or cache.get("experiment_manifest", {}).get("experiment") != "qwen38-flexsmooth"
        or set(cache.get("samples", {})) != {"calibration"}
    ):
        raise ValueError("Expected the real Qwen3.8 P0 schema-2 Calibration-only capture")
    if checkpoint_hashes(cache["model_path"]) != cache["model_files"]:
        raise ValueError("Model checkpoint changed since P0 Calibration capture")
    samples = cache["samples"]["calibration"]
    ids = split_ids(samples)
    selection = select_rows(ids, tokens)
    selected_indices = selection["indices"]
    selected_ids = selection["ids"]

    resolved = cache["experiment_manifest"]["resolved"]
    full_layers = tuple(resolved["full_attention_layer_indices"])
    chosen = full_layers if layers is None else tuple(layers)
    if not chosen or len(set(chosen)) != len(chosen) or any(i not in full_layers for i in chosen):
        raise ValueError("Invalid OV layer selection")
    if device.startswith("npu"):
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch_npu is unavailable")
        torch.npu.set_device(torch.device(device))

    source_files = _source_files()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "ov_capture.json"
    if manifest_path.exists() and not resume:
        raise FileExistsError(manifest_path)
    if not resume and any(output.iterdir()):
        raise ValueError(f"New OV capture output must be empty: {output}")
    if resume and manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if (
            previous.get("schema") != 2
            or previous.get("p0_cache_sha256") != file_sha256(p0_cache_path)
            or previous.get("selection", {}).get("ids_sha256") != selection["ids_sha256"]
            or previous.get("model_sha256") != cache.get("model_sha256")
            or previous.get("source_files") != source_files
        ):
            raise ValueError(
                "Existing OV capture is incompatible with schema 2 (V-input cache); "
                "use a new output directory"
            )

    layer_records = {}
    for layer in chosen:
        mapping_name = f"model.language_model.layers.{layer}.input_layernorm"
        source_group = cache["groups"][mapping_name]
        if source_group["calibration"].shape[0] != len(ids):
            raise ValueError(f"{mapping_name}: P0 Calibration token count mismatch")
        target = output / "layers" / f"layer-{layer:02d}.pt"
        if target.exists():
            if not resume:
                raise FileExistsError(target)
            payload = torch.load(target, map_location="cpu", weights_only=True)
            hashes = payload.get("hashes", {})
            if payload.get("schema") != 2 or payload.get("source_files") != source_files:
                raise ValueError(
                    f"Old/incompatible OV layer cache; use a new output directory: {target}"
                )
            for key in ("calibration", "v_input", "o_weight", "v_weight"):
                if tensor_hash(payload[key]) != hashes.get(key):
                    raise ValueError(f"Corrupt existing OV layer cache ({key}): {target}")
            if (
                payload["v_bias"] is not None
                and tensor_hash(payload["v_bias"]) != hashes.get("v_bias")
            ):
                raise ValueError(f"Corrupt existing OV layer cache (v_bias): {target}")
            if (
                payload["mapping"]["layer"] != layer
                or payload["calibration"].shape != (tokens, payload["mapping"]["query_width"])
                or payload["v_input"].shape != (tokens, payload["mapping"]["hidden_size"])
            ):
                raise ValueError(f"Incompatible existing OV layer cache: {target}")
        else:
            payload = _capture_layer(
                cache, mapping_name, samples, selected_indices, device, source_files
            )
            if payload["mapping"]["layer"] != layer:
                raise ValueError("OV layer identity mismatch")
            if payload["calibration"].shape[0] != tokens:
                raise ValueError("OV selected-token count mismatch")
            _atomic_torch_save(target, payload)
            if torch.device(device).type == "npu":
                torch.npu.synchronize(device)
                torch.npu.empty_cache()
        layer_records[str(layer)] = dict(
            file=str(target.relative_to(output)),
            sha256=file_sha256(target),
            mapping=payload["mapping"],
            hashes=payload["hashes"],
        )
        print(f"Captured OV layer {layer}: {tokens} selected rows", flush=True)

    manifest = dict(
        schema=2,
        kind="qwen38-full-attention-ov",
        base_revision="3ba1b152546a745b0fc6af4b0aefbcba2402ef83",
        p0_cache=str(p0_cache_path.resolve()),
        p0_cache_sha256=file_sha256(p0_cache_path),
        model_path=cache["model_path"],
        model_sha256=cache.get("model_sha256"),
        model_files=cache.get("model_files"),
        calibration_samples=samples,
        selection=dict(
            policy="systematic_evenly_spaced_v1",
            total_rows=selection["total"],
            budget=selection["budget"],
            indices=selected_indices,
            indices_sha256=selection["indices_sha256"],
            ids=selected_ids,
            ids_sha256=selection["ids_sha256"],
        ),
        layers=layer_records,
        source_files=source_files,
    )
    manifest["manifest_sha256"] = object_hash(manifest)
    _atomic_json(manifest_path, manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--p0-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    capture_ov(
        args.p0_cache, args.output, device=args.device, tokens=args.tokens,
        layers=args.layers, resume=args.resume,
    )


if __name__ == "__main__":
    main()
