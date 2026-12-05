"""Same-document full-sequence vs 2048-prefix experiment for Qwen3.8 MLP C/D.

Reuses existing MLP Capture, Search scales, MXFP4 QDQ and native Block Forward.
Only fully captured Validation documents longer than the prefix length are used.
No new Capture, Search, model export, or changes to the frozen QKV/OV paths.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from . import mlp_block_forward as block
from . import mlp_block_forward_core as block_core
from . import mlp_mapping, mlp_search
from .mlp_search import _load_capture
from .mlp_storage import (
    atomic_json,
    checkpoint_hashes,
    file_sha256,
    object_hash,
    weight_map,
)

DEFAULT_LAYERS = (0, 2, 14, 32, 33)
DEFAULT_PREFIX_TOKENS = 2048
DEFAULT_CHUNK_TOKENS = 512
DEFAULT_MIN_DOCUMENTS = 2
ACTIVATION_SAMPLE_PER_CHUNK = 4096


def select_long_documents(
    capture: dict,
    sample_manifest: list[dict],
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    *,
    min_documents: int = DEFAULT_MIN_DOCUMENTS,
) -> tuple[list[dict], list[dict]]:
    """Select complete, same-ID documents that can be compared at full and prefix length.

    A document is eligible only when the accepted Capture prefix did not truncate it
    and its retained length is strictly greater than prefix_tokens.
    """
    if prefix_tokens < 1:
        raise ValueError("prefix_tokens must be positive")
    prefix = capture.get("validation_prefix")
    if not isinstance(prefix, dict) or not isinstance(prefix.get("samples"), list):
        raise ValueError("Capture manifest has no validation_prefix sample metadata")
    source_rows = prefix["samples"]
    if len(source_rows) != len(sample_manifest):
        raise ValueError("Capture prefix manifest and layer Validation sample manifest differ in size")

    selected, excluded = [], []
    for index, (source, retained) in enumerate(zip(source_rows, sample_manifest)):
        sample_id = str(source.get("sample_id"))
        if sample_id != str(retained.get("sample_id")):
            raise ValueError(f"Validation sample order/identity mismatch at index {index}")
        original_length = int(source["original_length"])
        retained_length = int(source["retained_length"])
        dropped_length = int(source["dropped_length"])
        if retained_length != int(retained["length"]):
            raise ValueError(f"{sample_id}: Capture retained length differs from layer shard")
        if source.get("retained_token_sha256") != retained.get("token_sha256"):
            raise ValueError(f"{sample_id}: Capture retained token hash differs from layer shard")

        record = {
            "sample_index": index,
            "sample_id": sample_id,
            "original_length": original_length,
            "full_length": retained_length,
            "prefix_length": min(prefix_tokens, retained_length),
            "dropped_length": dropped_length,
            "token_sha256": retained["token_sha256"],
        }
        if dropped_length != 0 or original_length != retained_length:
            excluded.append({**record, "reason": "source document was truncated by the accepted Capture prefix"})
        elif retained_length <= prefix_tokens:
            excluded.append({**record, "reason": "document is not longer than the comparison prefix"})
        else:
            selected.append(record)

    if len(selected) < min_documents:
        raise ValueError(
            f"Only {len(selected)} fully captured documents exceed {prefix_tokens} tokens; "
            f"minimum required is {min_documents}. Excluded/sample metadata: {excluded}"
        )
    return selected, excluded


class ActivationAccumulator:
    """Bounded-memory activation statistics with deterministic within-chunk sampling."""

    def __init__(self, channels: int):
        self.channels = int(channels)
        self.numel = 0
        self.sum_abs = 0.0
        self.sum_sq = 0.0
        self.minimum = math.inf
        self.maximum = -math.inf
        self.absmax = 0.0
        self.channel_absmax = torch.zeros(self.channels, dtype=torch.float32)
        self.samples: list[torch.Tensor] = []

    def update(self, value: torch.Tensor) -> None:
        if value.ndim != 2 or value.shape[1] != self.channels:
            raise ValueError(f"Expected [tokens, {self.channels}] activation, got {tuple(value.shape)}")
        x = value.detach().float()
        if not torch.isfinite(x).all():
            raise ValueError("Nonfinite activation encountered during length-control statistics")
        absolute = x.abs()
        self.numel += x.numel()
        self.sum_abs += absolute.sum().item()
        self.sum_sq += x.square().sum().item()
        self.minimum = min(self.minimum, x.min().item())
        self.maximum = max(self.maximum, x.max().item())
        self.absmax = max(self.absmax, absolute.max().item())
        self.channel_absmax = torch.maximum(
            self.channel_absmax, absolute.amax(dim=0).detach().cpu()
        )
        flat = absolute.reshape(-1)
        stride = max(1, math.ceil(flat.numel() / ACTIVATION_SAMPLE_PER_CHUNK))
        self.samples.append(flat[::stride][:ACTIVATION_SAMPLE_PER_CHUNK].detach().cpu())

    def result(self) -> dict:
        if self.numel <= 0:
            raise ValueError("Cannot summarize an empty activation")
        sampled = torch.cat(self.samples) if self.samples else torch.empty(0)
        channel = self.channel_absmax
        return {
            "tokens": self.numel // self.channels,
            "elements": self.numel,
            "min": self.minimum,
            "max": self.maximum,
            "absmax": self.absmax,
            "mean_abs": self.sum_abs / self.numel,
            "rms": math.sqrt(self.sum_sq / self.numel),
            "sampled_abs_p99": torch.quantile(sampled, 0.99).item() if sampled.numel() else None,
            "sampled_abs_p999": torch.quantile(sampled, 0.999).item() if sampled.numel() else None,
            "channel_absmax_p50": torch.quantile(channel, 0.50).item(),
            "channel_absmax_p99": torch.quantile(channel, 0.99).item(),
            "channel_absmax_p999": torch.quantile(channel, 0.999).item(),
            "channel_absmax": channel,
        }


def channel_max_ratio(full: torch.Tensor, prefix: torch.Tensor) -> dict:
    """Compare per-channel maxima, ignoring channels effectively zero in the prefix."""
    full = full.detach().float().cpu()
    prefix = prefix.detach().float().cpu()
    if full.shape != prefix.shape or full.ndim != 1:
        raise ValueError("Full/prefix channel-max vectors must have the same 1-D shape")
    threshold = max(prefix.max().item() * 1e-6, 1e-12)
    active = prefix > threshold
    if not active.any():
        raise ValueError("No active channels in prefix activation statistics")
    ratios = full[active] / prefix[active].clamp_min(threshold)
    return {
        "active_channels": int(active.sum().item()),
        "ratio_p50": torch.quantile(ratios, 0.50).item(),
        "ratio_p95": torch.quantile(ratios, 0.95).item(),
        "ratio_p99": torch.quantile(ratios, 0.99).item(),
        "ratio_max": ratios.max().item(),
        "channels_gt_1_5x": int((ratios > 1.5).sum().item()),
        "channels_gt_2x": int((ratios > 2.0).sum().item()),
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _source_hashes() -> dict[str, str]:
    paths = {
        "mlp_length_control.py": Path(__file__),
        "mlp_block_forward.py": Path(block.__file__),
        "mlp_block_forward_core.py": Path(block_core.__file__),
        "mlp_mapping.py": Path(mlp_mapping.__file__),
        "mlp_search.py": Path(mlp_search.__file__),
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def _validate_layer_samples(capture_dir: Path, capture: dict, layers: list[int], selected: list[dict]):
    expected = [(x["sample_index"], x["sample_id"], x["full_length"], x["token_sha256"]) for x in selected]
    for layer in layers:
        packet = block._load_layer_capture(capture_dir, capture, layer)
        observed = []
        for row in selected:
            sample = packet["validation_samples"][row["sample_index"]]
            observed.append((row["sample_index"], sample["sample_id"], int(sample["length"]), sample["token_sha256"]))
        if observed != expected:
            raise ValueError(f"Layer {layer}: Validation sample identity differs from the selected full documents")


@torch.inference_mode()
def _activation_distribution_for_layer(
    capture_dir: Path,
    capture: dict,
    search: dict,
    layer: int,
    selected: list[dict],
    device: str,
    chunk_tokens: int,
) -> list[dict]:
    packet = block._load_layer_capture(capture_dir, capture, layer)
    mlp, norm, norm_weight_cpu, base_weights_device, _ = block._load_qwen_modules(
        Path(capture["model_path"]), layer, block._MODEL_WEIGHT_MAP, device
    )
    block._validate_weights(packet, {
        "norm_weight": norm_weight_cpu,
        "gate_weight": base_weights_device["gate_weight"].cpu(),
        "up_weight": base_weights_device["up_weight"].cpu(),
        "down_weight": base_weights_device["down_weight"].cpu(),
    }, layer)

    c_scales = {
        objective: block._scale(search, "C", layer, objective).to(device=device, dtype=torch.float32).view(1, -1)
        for objective in ("W-only", "W+A")
    }
    d_scales = {
        objective: block._scale(search, "D", layer, objective).to(device=device, dtype=torch.float32).view(1, -1)
        for objective in ("W-only", "W+A")
    }
    validation = packet["validation_pre_norm"]
    rows = []

    for sample in selected:
        sample_index = sample["sample_index"]
        source = packet["validation_samples"][sample_index]
        full_length = int(source["length"])
        prefix_length = min(int(sample["prefix_length"]), full_length)
        offset = int(source["offset"])
        views = ["C/raw", "C/W-only", "C/W+A", "D/raw", "D/W-only", "D/W+A"]
        channels = {
            "C/raw": int(packet["mapping"]["hidden_size"]),
            "C/W-only": int(packet["mapping"]["hidden_size"]),
            "C/W+A": int(packet["mapping"]["hidden_size"]),
            "D/raw": int(packet["mapping"]["intermediate_size"]),
            "D/W-only": int(packet["mapping"]["intermediate_size"]),
            "D/W+A": int(packet["mapping"]["intermediate_size"]),
        }
        full_acc = {name: ActivationAccumulator(channels[name]) for name in views}
        prefix_acc = {name: ActivationAccumulator(channels[name]) for name in views}

        for start in range(0, full_length, chunk_tokens):
            end = min(start + chunk_tokens, full_length)
            pre = validation.narrow(0, offset + start, end - start).to(device).contiguous()
            c_value = norm(pre)
            gate_value = mlp.gate_proj(c_value)
            up_value = mlp.up_proj(c_value)
            d_value = mlp.act_fn(gate_value) * up_value

            values = {
                "C/raw": c_value,
                "C/W-only": c_value.float() / c_scales["W-only"],
                "C/W+A": c_value.float() / c_scales["W+A"],
                "D/raw": d_value,
                "D/W-only": d_value.float() / d_scales["W-only"],
                "D/W+A": d_value.float() / d_scales["W+A"],
            }
            for name, value in values.items():
                full_acc[name].update(value)
                if start < prefix_length:
                    take = min(end, prefix_length) - start
                    if take > 0:
                        prefix_acc[name].update(value[:take])

            del pre, c_value, gate_value, up_value, d_value, values

        for name in views:
            full = full_acc[name].result()
            prefix = prefix_acc[name].result()
            ratio = channel_max_ratio(full["channel_absmax"], prefix["channel_absmax"])
            full.pop("channel_absmax")
            prefix.pop("channel_absmax")
            row = {
                "layer": layer,
                "sample_id": sample["sample_id"],
                "activation": name,
                "full_tokens": full_length,
                "prefix_tokens": prefix_length,
            }
            for key, value in full.items():
                row[f"full_{key}"] = value
            for key, value in prefix.items():
                row[f"prefix_{key}"] = value
            row.update({f"channel_max_{key}": value for key, value in ratio.items()})
            rows.append(row)
    return rows


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _save_completed(manifest_path: Path, manifest: dict, key: str, path: Path) -> None:
    manifest.setdefault("completed", {})[key] = file_sha256(path)
    atomic_json(manifest_path, manifest)


def _load_or_verify_result(path: Path, manifest: dict, key: str, *, resume: bool) -> dict | None:
    if not path.is_file():
        return None
    if not resume:
        raise FileExistsError(f"Existing result requires --resume: {path}")
    expected = manifest.get("completed", {}).get(key)
    actual = file_sha256(path)
    if expected is None or expected != actual:
        raise ValueError(f"Existing result is not recorded or its checksum differs: {path}")
    return _load_json(path)


def _run_layer_view(
    capture_dir: Path,
    capture: dict,
    search: dict,
    search_sha: str,
    layer: int,
    device: str,
    cap: int,
    fp32_samples: int,
    qdq_fn,
    sample_indices: list[int],
    selected: list[dict],
) -> dict:
    result = block.evaluate_layer(
        capture_dir, capture, search, layer, device, cap, fp32_samples, qdq_fn,
        sample_indices=sample_indices,
    )
    result["sequence_view"] = {
        "kind": "full_captured_sequence" if cap == capture["validation_cap"] else "document_prefix",
        "cap": cap,
        "sample_ids": [row["sample_id"] for row in selected],
        "sample_lengths": [
            row["full_length"] if cap == capture["validation_cap"] else row["prefix_length"]
            for row in selected
        ],
    }
    result["search_sha256"] = search_sha
    return result


def _aggregate(output: Path, manifest: dict) -> dict:
    layers = manifest["config"]["layers"]
    selected = manifest["config"]["selected_documents"]
    summary_rows, document_rows, activation_rows = [], [], []

    prefix_view_name = f"prefix_{manifest['config']['prefix_tokens']}"
    for layer in layers:
        full_packet = _load_json(output / "full" / f"layer-{layer:02d}.json")
        prefix_packet = _load_json(output / prefix_view_name / f"layer-{layer:02d}.json")
        full_result, prefix_result = full_packet["result"], prefix_packet["result"]
        full_docs = {row["sample_id"]: row for row in full_result["documents"]}
        prefix_docs = {row["sample_id"]: row for row in prefix_result["documents"]}
        expected_ids = [row["sample_id"] for row in selected]
        if list(full_docs) != expected_ids or list(prefix_docs) != expected_ids:
            raise ValueError(f"Layer {layer}: full/prefix Block Forward documents are not identically ordered")

        full_modes = {row["mode"]: row for row in full_result["summary"]}
        prefix_modes = {row["mode"]: row for row in prefix_result["summary"]}
        full_base = full_modes["NoSmooth"]
        prefix_base = prefix_modes["NoSmooth"]

        for mode in full_modes:
            frow, prow = full_modes[mode], prefix_modes[mode]
            full_delta = frow["nrmse"] - full_base["nrmse"]
            prefix_delta = prow["nrmse"] - prefix_base["nrmse"]
            summary_rows.append({
                "layer": layer,
                "mode": mode,
                "documents": len(selected),
                "full_tokens": sum(row["tokens"] for row in full_result["documents"]),
                "prefix_tokens": sum(row["tokens"] for row in prefix_result["documents"]),
                "full_nrmse": frow["nrmse"],
                "prefix_nrmse": prow["nrmse"],
                "full_nmse": frow["nmse"],
                "prefix_nmse": prow["nmse"],
                "full_delta_nrmse_vs_nosmooth": full_delta,
                "prefix_delta_nrmse_vs_nosmooth": prefix_delta,
                "prefix_minus_full_delta_nrmse": prefix_delta - full_delta,
                "full_max_abs": frow["max_abs"],
                "prefix_max_abs": prow["max_abs"],
                "full_cosine": frow["mean_document_cosine"],
                "prefix_cosine": prow["mean_document_cosine"],
            })

            for sample in selected:
                sample_id = sample["sample_id"]
                fdoc = full_docs[sample_id]
                pdoc = prefix_docs[sample_id]
                fmetrics = fdoc["results"][mode]
                pmetrics = pdoc["results"][mode]
                fbase = fdoc["results"]["NoSmooth"]
                pbase = pdoc["results"]["NoSmooth"]
                fdelta = fmetrics["nrmse"] - fbase["nrmse"]
                pdelta = pmetrics["nrmse"] - pbase["nrmse"]
                document_rows.append({
                    "layer": layer,
                    "sample_id": sample_id,
                    "full_tokens": fdoc["tokens"],
                    "prefix_tokens": pdoc["tokens"],
                    "mode": mode,
                    "full_nrmse": fmetrics["nrmse"],
                    "prefix_nrmse": pmetrics["nrmse"],
                    "full_nmse": fmetrics["nmse"],
                    "prefix_nmse": pmetrics["nmse"],
                    "full_delta_nrmse_vs_nosmooth": fdelta,
                    "prefix_delta_nrmse_vs_nosmooth": pdelta,
                    "prefix_minus_full_delta_nrmse": pdelta - fdelta,
                })

        activation_packet = _load_json(output / "activation" / f"layer-{layer:02d}.json")
        activation_rows.extend(activation_packet["rows"])

    _write_csv(output / "full_vs_prefix_summary.csv", summary_rows)
    _write_csv(output / "paired_document_comparison.csv", document_rows)
    _write_csv(output / "activation_distribution.csv", activation_rows)

    lines = [
        f"# Qwen3.8 MLP C/D same-document Full vs {manifest['config']['prefix_tokens']}-prefix comparison",
        "",
        f"- Layers: {layers}",
        f"- Fully captured long documents: {len(selected)}",
        f"- Prefix length: {manifest['config']['prefix_tokens']} tokens",
        f"- Full lengths: {min(x['full_length'] for x in selected)}–{max(x['full_length'] for x in selected)} tokens",
        f"- The prefix is the first {manifest['config']['prefix_tokens']} tokens of each exact same document; no retokenization or document substitution.",
        "- Full means all tokens retained by the accepted MLP Capture. Documents already truncated by Capture are excluded.",
        "- Block Forward uses the same saved Search scales and MXFP4 QDQ in both views.",
        "",
        "## Per-layer comparison",
        "",
        "|Layer|Mode|Full NRMSE|Prefix NRMSE|Full Δ vs NoSmooth|Prefix Δ vs NoSmooth|Prefix − Full Δ|",
        "|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"|{row['layer']}|{row['mode']}|{row['full_nrmse']:.7g}|{row['prefix_nrmse']:.7g}|"
            f"{row['full_delta_nrmse_vs_nosmooth']:.7g}|{row['prefix_delta_nrmse_vs_nosmooth']:.7g}|"
            f"{row['prefix_minus_full_delta_nrmse']:.7g}|"
        )

    lines.extend([
        "",
        "## Interpretation notes",
        "",
        "- Negative ΔNRMSE vs NoSmooth means the Smooth mapping improves the MXFP4 Block Forward result.",
        f"- `prefix_minus_full_delta_nrmse` isolates how the mapping's relative benefit changes when only the first {manifest['config']['prefix_tokens']} tokens are evaluated. Positive values mean the mapping is less beneficial on the prefix than on the full document.",
        f"- Because both views come from the same captured BF16 forward, the first {manifest['config']['prefix_tokens']} token states are shared. The comparison measures whether later positions add different activation/quantization behaviour; it does not claim a second independent model forward was run.",
        "- Activation P99/P999 are deterministic within-chunk samples. Channel-maximum ratios compare each document's full sequence against its own first-2048 prefix; near-zero prefix channels are excluded using a relative threshold.",
        "- This is a targeted layer/block experiment, not full-model autoregressive generation or GPQA accuracy.",
        "",
        "## Strongest length-dependent changes",
        "",
    ])
    smoothed = [row for row in summary_rows if row["mode"] != "NoSmooth"]
    for layer in layers:
        layer_rows = [row for row in smoothed if row["layer"] == layer]
        strongest = sorted(layer_rows, key=lambda x: abs(x["prefix_minus_full_delta_nrmse"]), reverse=True)[:3]
        lines.append(f"### Layer {layer}")
        for row in strongest:
            lines.append(
                f"- {row['mode']}: full Δ={row['full_delta_nrmse_vs_nosmooth']:.6g}, "
                f"prefix Δ={row['prefix_delta_nrmse_vs_nosmooth']:.6g}, "
                f"change={row['prefix_minus_full_delta_nrmse']:+.6g}"
            )
        lines.append("")

    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest["status"] = "complete"
    manifest["outputs"] = {
        name: file_sha256(output / name)
        for name in (
            "full_vs_prefix_summary.csv",
            "paired_document_comparison.csv",
            "activation_distribution.csv",
            "comparison.md",
        )
    }
    atomic_json(output / "length_control_manifest.json", manifest)
    return {
        "layers": layers,
        "documents": len(selected),
        "summary_rows": len(summary_rows),
        "paired_document_rows": len(document_rows),
        "activation_rows": len(activation_rows),
        "status": "complete",
    }


def run_length_control(
    capture_dir: Path,
    search_path: Path,
    output: Path,
    *,
    device: str = "npu:0",
    layers: list[int] | None = None,
    prefix_tokens: int = DEFAULT_PREFIX_TOKENS,
    min_documents: int = DEFAULT_MIN_DOCUMENTS,
    chunk_tokens: int = DEFAULT_CHUNK_TOKENS,
    fp32_samples: int = 0,
    resume: bool = False,
    aggregate_only: bool = False,
):
    capture_dir, search_path, output = Path(capture_dir), Path(search_path), Path(output)
    capture, capture_sha = _load_capture(capture_dir)
    search, search_sha = block._load_search(search_path, capture_sha)
    if checkpoint_hashes(capture["model_path"]) != capture["model_files"]:
        raise ValueError("BF16 source checkpoint changed since MLP Capture")

    chosen_layers = list(DEFAULT_LAYERS if layers is None else layers)
    if not chosen_layers or len(chosen_layers) != len(set(chosen_layers)):
        raise ValueError("Layer list must be nonempty and contain no duplicates")
    for layer in chosen_layers:
        if str(layer) not in capture["layer_records"]:
            raise ValueError(f"Capture does not contain requested layer {layer}")
    if chunk_tokens < 1 or fp32_samples < 0 or min_documents < 1:
        raise ValueError("chunk_tokens/min_documents must be positive and fp32_samples nonnegative")

    first_packet = block._load_layer_capture(capture_dir, capture, chosen_layers[0])
    selected, excluded = select_long_documents(
        capture, first_packet["validation_samples"], prefix_tokens, min_documents=min_documents
    )
    _validate_layer_samples(capture_dir, capture, chosen_layers, selected)
    sample_indices = [row["sample_index"] for row in selected]
    full_cap = int(capture["validation_cap"])
    if full_cap <= prefix_tokens:
        raise ValueError("Captured Validation cap must exceed the requested prefix length")

    source_hashes = _source_hashes()
    config = {
        "capture_sha256": capture_sha,
        "search_sha256": search_sha,
        "layers": chosen_layers,
        "prefix_tokens": prefix_tokens,
        "full_cap": full_cap,
        "selected_documents": selected,
        "excluded_documents": excluded,
        "sample_indices": sample_indices,
        "fp32_samples": fp32_samples,
        "chunk_tokens": chunk_tokens,
        "min_documents": min_documents,
        "source_hashes": source_hashes,
    }
    config_sha = object_hash(config)
    manifest_path = output / "length_control_manifest.json"

    if manifest_path.exists():
        if not resume and not aggregate_only:
            raise FileExistsError(f"Existing Length Control output requires --resume: {output}")
        manifest = _load_json(manifest_path)
        if manifest.get("config_sha256") != config_sha or manifest.get("config") != config:
            raise ValueError("Existing Length Control output has incompatible input/config/source fingerprints")
    else:
        if aggregate_only:
            raise FileNotFoundError(f"No existing Length Control manifest: {manifest_path}")
        if output.exists() and any(output.iterdir()):
            raise ValueError(f"New Length Control output directory must be empty: {output}")
        output.mkdir(parents=True, exist_ok=True)
        manifest = {
            "schema": 1,
            "kind": "qwen38-mlp-same-document-length-control",
            "status": "running",
            "config": config,
            "config_sha256": config_sha,
            "completed": {},
        }
        atomic_json(manifest_path, manifest)

    if aggregate_only:
        for layer in chosen_layers:
            prefix_view_name = f"prefix_{prefix_tokens}"
            for view in ("full", prefix_view_name, "activation"):
                key = f"{view}/{layer}"
                expected = manifest.get("completed", {}).get(key)
                if expected is None:
                    raise ValueError(f"Cannot aggregate: missing completed checkpoint {key}")
                path = (
                    output / "activation" / f"layer-{layer:02d}.json"
                    if view == "activation"
                    else output / view / f"layer-{layer:02d}.json"
                )
                if not path.is_file() or file_sha256(path) != expected:
                    raise ValueError(f"Cannot aggregate: checkpoint missing or corrupt: {key}")
        return _aggregate(output, manifest)

    block._MODEL_WEIGHT_MAP, _ = weight_map(capture["model_path"])
    block._SEARCH_SHA256 = search_sha
    if device.startswith("npu"):
        torch.npu.set_device(torch.device(device))
    elif device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    torch.set_num_threads(1)
    from experiments.flexsmooth_proxy.core import qdq

    for layer in chosen_layers:
        prefix_view_name = f"prefix_{prefix_tokens}"
        for view, cap in (("full", full_cap), (prefix_view_name, prefix_tokens)):
            key = f"{view}/{layer}"
            target = output / view / f"layer-{layer:02d}.json"
            existing = _load_or_verify_result(target, manifest, key, resume=resume)
            if existing is None:
                started = time.perf_counter()
                result = _run_layer_view(
                    capture_dir, capture, search, search_sha, layer, device, cap,
                    fp32_samples, qdq, sample_indices, selected,
                )
                packet = {
                    "schema": 1,
                    "kind": "qwen38-mlp-length-control-block-result",
                    "layer": layer,
                    "view": view,
                    "config_sha256": config_sha,
                    "result": block._clean(result),
                    "seconds": time.perf_counter() - started,
                }
                atomic_json(target, packet)
                _save_completed(manifest_path, manifest, key, target)
                print(f"Length Control {view} layer {layer} complete in {packet['seconds']:.1f}s", flush=True)

        activation_key = f"activation/{layer}"
        activation_path = output / "activation" / f"layer-{layer:02d}.json"
        existing_activation = _load_or_verify_result(
            activation_path, manifest, activation_key, resume=resume
        )
        if existing_activation is None:
            started = time.perf_counter()
            rows = _activation_distribution_for_layer(
                capture_dir, capture, search, layer, selected, device, chunk_tokens
            )
            packet = {
                "schema": 1,
                "kind": "qwen38-mlp-length-control-activation",
                "layer": layer,
                "config_sha256": config_sha,
                "rows": rows,
                "seconds": time.perf_counter() - started,
            }
            atomic_json(activation_path, packet)
            _save_completed(manifest_path, manifest, activation_key, activation_path)
            print(f"Length Control activation layer {layer} complete in {packet['seconds']:.1f}s", flush=True)

        if device.startswith("npu"):
            torch.npu.synchronize(torch.device(device))
            torch.npu.empty_cache()

    for layer in chosen_layers:
        prefix_view_name = f"prefix_{prefix_tokens}"
        for view in ("full", prefix_view_name, "activation"):
            key = f"{view}/{layer}"
            path = (
                output / "activation" / f"layer-{layer:02d}.json"
                if view == "activation"
                else output / view / f"layer-{layer:02d}.json"
            )
            if manifest.get("completed", {}).get(key) != file_sha256(path):
                raise ValueError(f"Final checkpoint hash mismatch: {key}")
    return _aggregate(output, manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--layers", type=int, nargs="+", default=list(DEFAULT_LAYERS))
    parser.add_argument("--prefix-tokens", type=int, default=DEFAULT_PREFIX_TOKENS)
    parser.add_argument("--min-documents", type=int, default=DEFAULT_MIN_DOCUMENTS)
    parser.add_argument("--chunk-tokens", type=int, default=DEFAULT_CHUNK_TOKENS)
    parser.add_argument("--fp32-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    result = run_length_control(
        args.capture,
        args.search,
        args.output,
        device=args.device,
        layers=args.layers,
        prefix_tokens=args.prefix_tokens,
        min_documents=args.min_documents,
        chunk_tokens=args.chunk_tokens,
        fp32_samples=args.fp32_samples,
        resume=args.resume,
        aggregate_only=args.aggregate_only,
    )
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
