"""Short-document Validation diagnostics for Qwen3.8 MLP C/D.

Reuses the existing MLP Capture, Search scales, QDQ proxy and Block-Forward
numerical core. It does not recapture data or rerun Search.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from . import mlp_block_forward as block
from . import mlp_block_forward_core as block_core
from . import mlp_mapping, mlp_search, mlp_storage
from .mlp_block_forward_core import (
    FP32_EQUIVALENCE_NRMSE_TOLERANCE,
    MetricAccumulator,
    PROXY,
    assert_fp32_equivalence,
    build_modes,
    build_variant_weights,
    quantized_mlp_forward,
    transform_equivalence,
)
from .mlp_search import _load_capture
from .mlp_storage import atomic_json, checkpoint_hashes, file_sha256, object_hash, weight_map

DEFAULT_MAX_SAMPLE_LEN = 2048
DEFAULT_BEST_LAYERS = 2
DEFAULT_WORST_LAYERS = 2
DEFAULT_NEUTRAL_LAYERS = 1
DEFAULT_MIN_DOCUMENTS = 2
TOP_CHANNELS = 10


def _float(row: dict, key: str) -> float:
    value = row.get(key)
    if value in (None, ""):
        raise ValueError(f"Missing {key!r} in long Block Forward CSV row")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Nonfinite {key!r} in long Block Forward CSV row")
    return result


def select_layers_from_long_csv(
    csv_path: Path,
    *,
    best_layers: int = DEFAULT_BEST_LAYERS,
    worst_layers: int = DEFAULT_WORST_LAYERS,
    neutral_layers: int = DEFAULT_NEUTRAL_LAYERS,
    expected_layers: int = 64,
) -> list[dict]:
    """Select layers from long-Validation results, not hard-coded layer IDs.

    Worst = largest NRMSE regression vs NoSmooth across smoothed modes.
    Best = largest improvement; neutral = median delta nearest zero.
    """
    if min(best_layers, worst_layers, neutral_layers) < 0:
        raise ValueError("Layer selection counts cannot be negative")
    if best_layers + worst_layers + neutral_layers < 1:
        raise ValueError("At least one layer must be selected")
    with Path(csv_path).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Long Block Forward CSV is empty: {csv_path}")

    by_layer: dict[int, list[dict]] = {}
    for row in rows:
        by_layer.setdefault(int(row["layer"]), []).append(row)
    expected = set(range(expected_layers))
    actual = set(by_layer)
    if actual != expected:
        raise ValueError(
            "Layer selection requires a complete long-Validation MLP C/D result "
            f"for layers 0..{expected_layers - 1}; missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )

    scored = []
    for layer, layer_rows in by_layer.items():
        baseline_rows = [row for row in layer_rows if row.get("mode") == "NoSmooth"]
        if len(baseline_rows) != 1:
            raise ValueError(f"Layer {layer}: expected exactly one NoSmooth row")
        baseline = _float(baseline_rows[0], "nrmse")
        deltas = [
            (_float(row, "nrmse") - baseline, str(row["mode"]))
            for row in layer_rows if row.get("mode") != "NoSmooth"
        ]
        if not deltas:
            raise ValueError(f"Layer {layer}: no smoothed modes in long Block Forward CSV")
        worst_delta, worst_mode = max(deltas, key=lambda item: (item[0], item[1]))
        best_delta, best_mode = min(deltas, key=lambda item: (item[0], item[1]))
        median_delta = statistics.median(value for value, _ in deltas)
        scored.append({
            "layer": layer,
            "baseline_nrmse": baseline,
            "worst_delta_nrmse": worst_delta,
            "worst_mode": worst_mode,
            "best_delta_nrmse": best_delta,
            "best_mode": best_mode,
            "median_delta_nrmse": median_delta,
        })

    selected: list[dict] = []
    used: set[int] = set()

    def add_group(candidates: list[dict], count: int, reason: str) -> None:
        if count <= 0:
            return
        added = 0
        for item in candidates:
            if item["layer"] in used:
                continue
            selected.append({**item, "selection_reason": reason})
            used.add(item["layer"])
            added += 1
            if added >= count:
                break

    add_group(sorted(scored, key=lambda x: (-x["worst_delta_nrmse"], x["layer"])),
              worst_layers, "worst_delta_vs_NoSmooth")
    add_group(sorted(scored, key=lambda x: (x["best_delta_nrmse"], x["layer"])),
              best_layers, "best_delta_vs_NoSmooth")
    add_group(sorted(scored, key=lambda x: (abs(x["median_delta_nrmse"]), x["layer"])),
              neutral_layers, "near_median_effect")
    requested = min(expected_layers, best_layers + worst_layers + neutral_layers)
    if len(selected) < requested:
        raise ValueError("Could not select the requested number of distinct layers")
    return selected


def select_short_samples(
    sample_manifest: list[dict], *, validation_prefix: dict,
    max_sample_len: int = DEFAULT_MAX_SAMPLE_LEN,
    min_documents: int = DEFAULT_MIN_DOCUMENTS,
) -> list[dict]:
    """Keep complete, untruncated documents <= threshold; never prefix-truncate."""
    if max_sample_len < 1 or min_documents < 1:
        raise ValueError("max_sample_len and min_documents must be positive")
    if not isinstance(validation_prefix, dict) or not validation_prefix.get("samples"):
        raise ValueError("Capture has no original-length Validation prefix provenance; cannot prove documents are complete")
    prefix_rows = validation_prefix["samples"]
    if [row.get("sample_id") for row in prefix_rows] != [row.get("sample_id") for row in sample_manifest]:
        raise ValueError("Validation prefix provenance sample IDs/order differ from the layer Capture")
    prefix_by_id = {row["sample_id"]: row for row in prefix_rows}
    selected = []
    cursor = 0
    lengths = []
    for index, sample in enumerate(sample_manifest):
        offset, length = int(sample["offset"]), int(sample["length"])
        if offset != cursor or length <= 0:
            raise ValueError("Validation sample offsets must be contiguous and lengths positive")
        cursor += length
        prefix = prefix_by_id[sample["sample_id"]]
        original_length = int(prefix["original_length"])
        retained_length = int(prefix["retained_length"])
        dropped_length = int(prefix["dropped_length"])
        if (retained_length != length
                or prefix["retained_token_sha256"] != sample["token_sha256"]
                or original_length - retained_length != dropped_length):
            raise ValueError(f"Validation prefix provenance mismatch for {sample['sample_id']}")
        lengths.append({
            "sample_id": sample["sample_id"],
            "original_length": original_length,
            "retained_length": retained_length,
            "dropped_length": dropped_length,
        })
        # A captured prefix of a longer source document is not a short document.
        if dropped_length == 0 and original_length == length and length <= max_sample_len:
            selected.append({
                "sample_index": index,
                "sample_id": str(sample["sample_id"]),
                "token_sha256": str(sample["token_sha256"]),
                "offset": offset,
                "length": length,
                "original_length": original_length,
                "dropped_length": dropped_length,
            })
    if len(selected) < min_documents:
        raise ValueError(
            f"Only {len(selected)} complete Validation documents have original length <= {max_sample_len}; "
            f"at least {min_documents} required. Original/retained lengths={lengths}. "
            "Increase --max-sample-len if appropriate; do not include truncated prefixes."
        )
    return selected


def systematic_indices(total: int, budget: int) -> list[int]:
    """Same deterministic midpoint-evenly-spaced policy as MLP Capture."""
    if not 0 < budget <= total:
        raise ValueError(f"Invalid systematic sample budget {budget}/{total}")
    return [((2 * k + 1) * total) // (2 * budget) for k in range(budget)]


def _distribution_summary(value: torch.Tensor) -> dict:
    if value.ndim != 2 or value.shape[0] < 1:
        raise ValueError("Activation distribution expects nonempty [tokens, channels]")
    x = value.detach().float().cpu()
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite activation encountered during distribution analysis")
    absolute = x.abs()
    channel_max = absolute.amax(dim=0)
    channel_rms = x.square().mean(dim=0).sqrt()
    flat = absolute.flatten()
    # torch.quantile caps inputs at 2**24 elements. Use all activation values.
    p99, p999 = np.quantile(flat.numpy(), [0.99, 0.999], method="linear")
    return {
        "rows": int(x.shape[0]),
        "channels": int(x.shape[1]),
        "global_abs_max": float(flat.max()),
        "global_abs_p99": float(p99),
        "global_abs_p999": float(p999),
        "mean_channel_abs_max": float(channel_max.mean()),
        "p50_channel_abs_max": float(torch.quantile(channel_max, 0.50)),
        "p95_channel_abs_max": float(torch.quantile(channel_max, 0.95)),
        "p99_channel_abs_max": float(torch.quantile(channel_max, 0.99)),
        "max_channel_abs_max": float(channel_max.max()),
        "mean_channel_rms": float(channel_rms.mean()),
        "p95_channel_rms": float(torch.quantile(channel_rms, 0.95)),
        "max_channel_rms": float(channel_rms.max()),
        "_channel_max": channel_max,
    }


def _activation_distribution_rows(
    *, layer: int, mapping: str, calibration: torch.Tensor,
    validation: torch.Tensor, scales: dict[str, torch.Tensor],
) -> list[dict]:
    """Summaries, per-channel validation/calibration ratios and top channels."""
    if calibration.shape[1] != validation.shape[1]:
        raise ValueError(f"Layer {layer}/{mapping}: Calibration/Validation widths differ")
    rows: list[dict] = []
    variants: list[tuple[str, torch.Tensor | None]] = [("original", None)]
    variants.extend((objective, scale) for objective, scale in scales.items())
    for variant, scale in variants:
        if scale is None:
            cal_value, val_value = calibration.float(), validation.float()
        else:
            scale = scale.detach().float().cpu()
            if (tuple(scale.shape) != (calibration.shape[1],)
                    or not torch.isfinite(scale).all() or not (scale > 0).all()):
                raise ValueError(f"Layer {layer}/{mapping}/{variant}: invalid Smooth scale")
            reciprocal = scale.reciprocal().reshape(1, -1)
            # Algebraic activation-equivalent 1/scale transform in FP32.
            cal_value, val_value = calibration.float() * reciprocal, validation.float() * reciprocal
        cal_stats, val_stats = _distribution_summary(cal_value), _distribution_summary(val_value)
        for split, stats in (("Calibration", cal_stats), ("ShortValidation", val_stats)):
            rows.append({
                "row_type": "summary", "layer": layer, "mapping": mapping,
                "variant": variant, "split": split,
                **{key: value for key, value in stats.items() if not key.startswith("_")},
            })
        cal_max, val_max = cal_stats["_channel_max"], val_stats["_channel_max"]
        ratio = val_max / cal_max.clamp_min(1e-12)
        rows.append({
            "row_type": "shift", "layer": layer, "mapping": mapping,
            "variant": variant, "split": "ShortValidation/Calibration",
            "rows": int(validation.shape[0]), "channels": int(validation.shape[1]),
            "max_ratio": float(ratio.max()),
            "p95_ratio": float(torch.quantile(ratio, 0.95)),
            "p99_ratio": float(torch.quantile(ratio, 0.99)),
            "median_ratio": float(torch.quantile(ratio, 0.50)),
            "channels_ratio_gt_1_5": int((ratio > 1.5).sum()),
            "channels_ratio_gt_2": int((ratio > 2.0).sum()),
        })
        top = torch.topk(ratio, k=min(TOP_CHANNELS, ratio.numel()), largest=True, sorted=True)
        for rank, (ratio_value, channel) in enumerate(zip(top.values.tolist(), top.indices.tolist()), start=1):
            rows.append({
                "row_type": "top_channel", "layer": layer, "mapping": mapping,
                "variant": variant, "split": "ShortValidation/Calibration",
                "rank": rank, "channel": int(channel),
                "calibration_channel_abs_max": float(cal_max[channel]),
                "validation_channel_abs_max": float(val_max[channel]),
                "max_ratio": float(ratio_value),
            })
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames, seen = [], set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_short_layer(
    capture_dir: Path, capture: dict, search: dict, layer: int,
    selected_samples: list[dict], device: str, fp32_samples: int,
    distribution_budget: int,
) -> dict:
    """Run native Qwen MLP Block Forward on complete short docs for one layer."""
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
    base_weights_cpu = {key: value.detach().cpu().contiguous() for key, value in base_weights_device.items()}
    c_scales = {obj: block._scale(search, "C", layer, obj) for obj in ("W-only", "W+A")}
    d_scales = {obj: block._scale(search, "D", layer, obj) for obj in ("W-only", "W+A")}
    modes = build_modes()
    variants, build_counts = {}, {"weight_qdq": 0}
    from experiments.flexsmooth_proxy.core import qdq
    for mode in modes:
        c_scale = c_scales[mode.c_objective] if mode.c_objective else None
        d_scale = d_scales[mode.d_objective] if mode.d_objective else None
        variants[mode.key] = build_variant_weights(
            base_weights_cpu, norm_weight_cpu, c_scale, d_scale, qdq,
            proxy=PROXY, device=device, counts=build_counts,
        )

    validation = packet["validation_pre_norm"]
    sample_manifest = packet["validation_samples"]
    hidden_size = int(packet["mapping"]["hidden_size"])
    intermediate_size = int(packet["mapping"]["intermediate_size"])
    if validation.ndim != 2 or validation.shape[1] != hidden_size:
        raise ValueError(f"Layer {layer}: invalid Validation pre-Norm activation shape")
    if validation.dtype != torch.bfloat16 or not torch.isfinite(validation).all():
        raise ValueError(f"Layer {layer}: Validation pre-Norm activations must be finite BF16")
    if validation.shape[0] != sum(int(sample["length"]) for sample in sample_manifest):
        raise ValueError(f"Layer {layer}: Validation tensor rows differ from sample manifest")
    for name, width in (("calibration_c", hidden_size), ("calibration_d", intermediate_size)):
        tensor = packet[name]
        if tensor.ndim != 2 or tensor.shape != (int(capture["selection"]["budget"]), width):
            raise ValueError(f"Layer {layer}: invalid {name} shape {tuple(tensor.shape)}")
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError(f"Layer {layer}: {name} must be finite BF16")

    selected_total = sum(int(sample["length"]) for sample in selected_samples)
    distribution_budget = min(distribution_budget, selected_total, int(packet["calibration_c"].shape[0]))
    val_indices = set(systematic_indices(selected_total, distribution_budget))
    cal_indices = systematic_indices(int(packet["calibration_c"].shape[0]), distribution_budget)
    index_tensor = torch.tensor(cal_indices, dtype=torch.long)
    calibration_c = packet["calibration_c"].index_select(0, index_tensor)
    calibration_d = packet["calibration_d"].index_select(0, index_tensor)

    val_c_parts, val_d_parts = [], []
    pooled = {mode.key: MetricAccumulator() for mode in modes}
    bf16_equivalence = {mode.key: MetricAccumulator() for mode in modes if mode.smooth}
    documents, counters, cache_parity = [], {"weight_qdq": build_counts["weight_qdq"], "activation_qdq": 0}, None
    global_cursor = 0
    for selected_position, sample in enumerate(selected_samples):
        source_sample = sample_manifest[int(sample["sample_index"])]
        if (source_sample["sample_id"] != sample["sample_id"]
                or int(source_sample["offset"]) != int(sample["offset"])
                or int(source_sample["length"]) != int(sample["length"])
                or source_sample["token_sha256"] != sample["token_sha256"]):
            raise ValueError(f"Layer {layer}: selected Validation sample identity differs from Capture")
        length = int(sample["length"])
        pre_norm = validation.narrow(0, int(sample["offset"]), length).to(device).contiguous()
        reference_norm = norm(pre_norm)
        reference = mlp.forward(reference_norm)
        gate, up = mlp.gate_proj(reference_norm), mlp.up_proj(reference_norm)
        product = mlp.act_fn(gate) * up
        local_selected = sorted(i - global_cursor for i in val_indices if global_cursor <= i < global_cursor + length)
        if local_selected:
            local_index = torch.tensor(local_selected, dtype=torch.long, device=reference_norm.device)
            val_c_parts.append(reference_norm.index_select(0, local_index).detach().cpu())
            val_d_parts.append(product.index_select(0, local_index).detach().cpu())

        doc_result = {"sample_id": sample["sample_id"], "tokens": length, "results": {}}
        for mode in modes:
            qweights, qnorm = variants[mode.key]
            local_counts = {}
            output = quantized_mlp_forward(
                mlp, norm, pre_norm, qweights, qnorm, qdq,
                proxy=PROXY, counts=local_counts,
            )
            counters["activation_qdq"] += local_counts.get("activation_qdq", 0)
            metric = pooled[mode.key].update(reference, output)
            if not metric["finite"]:
                raise ValueError(f"Layer {layer}/{mode.key}: nonfinite short Validation output")
            doc_result["results"][mode.key] = metric
            if mode.smooth:
                c_scale = c_scales[mode.c_objective] if mode.c_objective else None
                d_scale = d_scales[mode.d_objective] if mode.d_objective else None
                bf_ref, bf_out = transform_equivalence(
                    mlp, norm, pre_norm, base_weights_device,
                    norm.weight.detach(), c_scale, d_scale, dtype=torch.bfloat16,
                )
                if not torch.equal(bf_ref, reference):
                    max_abs = (bf_ref.float() - reference.float()).abs().max().item()
                    raise ValueError(f"Layer {layer}: explicit MLP core differs from native Qwen MLP (max_abs={max_abs})")
                bf16_equivalence[mode.key].update(bf_ref, bf_out)
                if selected_position < fp32_samples:
                    doc_result.setdefault("fp32_equivalence", {})[mode.key] = assert_fp32_equivalence(
                        mlp, norm, pre_norm.float(), base_weights_device,
                        norm.weight.detach(), c_scale, d_scale,
                        tolerance=FP32_EQUIVALENCE_NRMSE_TOLERANCE,
                    )

        if cache_parity is None:
            fresh_weights, fresh_norm = build_variant_weights(
                base_weights_cpu, norm_weight_cpu, None, None, qdq,
                proxy=PROXY, device=device, counts={},
            )
            cached_output = quantized_mlp_forward(
                mlp, norm, pre_norm, variants["NoSmooth"][0], variants["NoSmooth"][1],
                qdq, proxy=PROXY, counts={},
            )
            fresh_output = quantized_mlp_forward(
                mlp, norm, pre_norm, fresh_weights, fresh_norm, qdq,
                proxy=PROXY, counts={},
            )
            difference = (cached_output.float() - fresh_output.float()).abs().max().item()
            cache_parity = {"passed": bool(torch.equal(cached_output, fresh_output)), "max_abs": difference}
            if not cache_parity["passed"]:
                raise ValueError(f"Layer {layer}: cached/fresh MLP QDQ variants differ")
        documents.append(doc_result)
        global_cursor += length
        del pre_norm, reference_norm, reference, gate, up, product

    if global_cursor != selected_total:
        raise ValueError("Short Validation token accounting mismatch")
    if sum(part.shape[0] for part in val_c_parts) != distribution_budget:
        raise ValueError("Short Validation distribution sampling did not produce requested row count")
    validation_c = torch.cat(val_c_parts, dim=0).contiguous()
    validation_d = torch.cat(val_d_parts, dim=0).contiguous()

    distribution_rows = []
    for mapping, calibration, validation, scales in (
        ("C", calibration_c, validation_c, c_scales),
        ("D", calibration_d, validation_d, d_scales),
    ):
        distribution_rows.extend(_activation_distribution_rows(
            layer=layer, mapping=mapping, calibration=calibration,
            validation=validation, scales=scales,
        ))

    summary = []
    for mode in modes:
        summary.append({
            "mode": mode.key,
            "label": mode.label,
            "mapping": "NoSmooth" if not mode.smooth else (
                "C+D" if mode.c_objective and mode.d_objective
                else ("C" if mode.c_objective else "D")
            ),
            "c_objective": mode.c_objective,
            "d_objective": mode.d_objective,
            **pooled[mode.key].result(),
            "activation_qdq_per_document": 2,
            "activation_qdq_total": 2 * len(selected_samples),
            "weight_qdq_total": 3,
        })
    bf16_rows = [{"mode": key, **acc.result()} for key, acc in bf16_equivalence.items()]
    fp32_by_mode: dict[str, list[dict]] = {}
    for doc in documents:
        for key, value in doc.get("fp32_equivalence", {}).items():
            fp32_by_mode.setdefault(key, []).append(value)
    fp32_rows = [{
        "mode": key,
        "samples": len(values),
        "mean_nrmse": sum(v["nrmse"] for v in values) / len(values),
        "max_nrmse": max(v["nrmse"] for v in values),
        "max_abs": max(v["max_abs"] for v in values),
        "tolerance": FP32_EQUIVALENCE_NRMSE_TOLERANCE,
        "passed": all(v["nrmse"] <= FP32_EQUIVALENCE_NRMSE_TOLERANCE for v in values),
    } for key, values in fp32_by_mode.items()]
    baseline = next(row for row in summary if row["mode"] == "NoSmooth")
    for row in summary:
        row["baseline_nrmse"] = baseline["nrmse"]
        row["delta_nrmse"] = row["nrmse"] - baseline["nrmse"]
        row["delta_nmse"] = row["nmse"] - baseline["nmse"]
        row["improved_vs_nosmooth"] = row["nmse"] < baseline["nmse"]

    search_diagnostics = []
    for mapping_type in ("C", "D"):
        for objective in ("W-only", "W+A"):
            run = search["groups"][f"{mapping_type}/layer-{layer:02d}"]["runs"][objective]
            search_diagnostics.append({
                "mapping": mapping_type, "objective": objective,
                "alpha": run["alpha"], "beta": run["beta"],
                "search_loss": run["loss"],
                "selected_raw_loss": run.get("selected_raw_loss"),
                "applied_calibration_loss": run.get("applied_calibration_loss"),
                "boundary": run.get("boundary"),
            })
    return {
        "schema": 1,
        "kind": "qwen38-mlp-cd-short-validation-layer",
        "layer": layer,
        "validation_samples": len(selected_samples),
        "validation_tokens": selected_total,
        "distribution_rows": distribution_budget,
        "summary": summary,
        "documents": documents,
        "activation_distribution": distribution_rows,
        "bf16_equivalence": bf16_rows,
        "fp32_equivalence": fp32_rows,
        "search_diagnostics": search_diagnostics,
        "cache_parity": cache_parity,
        "qdq_counts": counters,
        "fp32_equivalence_tolerance": FP32_EQUIVALENCE_NRMSE_TOLERANCE,
    }


def _check_long_block(long_block: Path, capture_sha: str, search_sha: str) -> tuple[Path, str]:
    manifest_path = long_block / "block_manifest.json"
    csv_path = long_block / "mlp_per_layer.csv"
    if not manifest_path.is_file() or not csv_path.is_file():
        raise FileNotFoundError(
            f"Long Block Forward requires block_manifest.json and mlp_per_layer.csv under {long_block}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = manifest.get("config", {})
    if config.get("capture_sha256") != capture_sha or config.get("search_sha256") != search_sha:
        raise ValueError("Long Block Forward was produced from a different MLP Capture/Search")
    if manifest.get("status") != "complete" or manifest.get("missing_layers"):
        raise ValueError("Layer selection requires a complete 64-layer long Validation Block Forward")
    if sorted(int(layer) for layer in config.get("layers", [])) != list(range(64)):
        raise ValueError("Long Block Forward manifest does not cover all 64 MLP layers")
    expected_sources = {
        "mlp_block_forward.py": file_sha256(Path(block.__file__)),
        "mlp_block_forward_core.py": file_sha256(Path(block_core.__file__)),
        "mlp_mapping.py": file_sha256(Path(mlp_mapping.__file__)),
    }
    if config.get("source_hashes") != expected_sources:
        raise ValueError("Long Block Forward source fingerprints differ from current GitHub code")
    return csv_path, file_sha256(csv_path)


def _write_outputs(output: Path, manifest: dict, long_csv: Path) -> None:
    layer_results = []
    for layer in manifest["config"]["selected_layers"]:
        path = output / "layers" / f"layer-{int(layer):02d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"Missing short Validation layer checkpoint: {path}")
        packet = json.loads(path.read_text(encoding="utf-8"))
        if packet.get("config_sha256") != manifest["config_sha256"] or packet.get("layer") != int(layer):
            raise ValueError(f"Incompatible short Validation layer checkpoint: {path}")
        expected = manifest.get("completed", {}).get(str(layer))
        if expected != file_sha256(path):
            raise ValueError(f"Short Validation layer checkpoint hash mismatch: {path}")
        layer_results.append(packet["result"])

    distribution_rows, block_rows = [], []
    for result in layer_results:
        distribution_rows.extend(result["activation_distribution"])
        baseline = next(row for row in result["summary"] if row["mode"] == "NoSmooth")
        for row in result["summary"]:
            block_rows.append({
                "row_type": "summary", "layer": result["layer"], "sample_id": "",
                "mode": row["mode"], "mapping": row["mapping"],
                "c_objective": row["c_objective"], "d_objective": row["d_objective"],
                "samples": row["samples"], "tokens": result["validation_tokens"],
                "nrmse": row["nrmse"], "nmse": row["nmse"],
                "max_abs": row["max_abs"], "cosine": row["mean_document_cosine"],
                "baseline_nrmse": baseline["nrmse"], "delta_nrmse": row["delta_nrmse"],
                "delta_nmse": row["delta_nmse"],
                "improved_vs_nosmooth": row["improved_vs_nosmooth"],
            })
            for document in result["documents"]:
                metric = document["results"][row["mode"]]
                block_rows.append({
                    "row_type": "document", "layer": result["layer"],
                    "sample_id": document["sample_id"], "mode": row["mode"],
                    "mapping": row["mapping"], "c_objective": row["c_objective"],
                    "d_objective": row["d_objective"], "samples": 1,
                    "tokens": document["tokens"], "nrmse": metric["nrmse"],
                    "nmse": metric["nmse"], "max_abs": metric["max_abs"],
                    "cosine": "", "baseline_nrmse": "", "delta_nrmse": "",
                    "delta_nmse": "", "improved_vs_nosmooth": "",
                })
    _write_csv(output / "activation_distribution.csv", distribution_rows)
    _write_csv(output / "short_validation_block.csv", block_rows)

    with long_csv.open(newline="", encoding="utf-8") as stream:
        long_rows = list(csv.DictReader(stream))
    long_by_key = {(int(row["layer"]), row["mode"]): row for row in long_rows}
    comparison_rows = []
    for result in layer_results:
        for short_row in result["summary"]:
            key = (int(result["layer"]), short_row["mode"])
            long_row = long_by_key.get(key)
            if long_row is None:
                raise ValueError(f"Long Validation result missing layer/mode {key}")
            long_nrmse, long_nmse = _float(long_row, "nrmse"), _float(long_row, "nmse")
            comparison_rows.append({
                "layer": key[0], "mode": key[1],
                "long_nrmse": long_nrmse, "short_nrmse": short_row["nrmse"],
                "delta_nrmse_short_minus_long": short_row["nrmse"] - long_nrmse,
                "long_nmse": long_nmse, "short_nmse": short_row["nmse"],
                "delta_nmse_short_minus_long": short_row["nmse"] - long_nmse,
                "long_delta_nrmse_vs_nosmooth": _float(long_row, "delta_nrmse"),
                "short_delta_nrmse_vs_nosmooth": short_row["delta_nrmse"],
            })
    _write_csv(output / "long_vs_short_comparison.csv", comparison_rows)

    config = manifest["config"]
    lines = [
        "# Qwen3.8 MLP C/D — Short Validation", "",
        f"- Base branch HEAD: `{config['package_base_head']}`",
        f"- Capture SHA256: `{config['capture_sha256']}`",
        f"- Search SHA256: `{config['search_sha256']}`",
        f"- Long Validation source CSV SHA256: `{config['long_block_csv_sha256']}`",
        f"- Complete-document threshold: **{config['max_sample_len']} tokens**",
        f"- Selected short documents: **{len(config['selected_samples'])}**",
        f"- Short Validation tokens: **{sum(row['length'] for row in config['selected_samples'])}**",
        f"- Distribution comparison rows per split: **{config['distribution_rows']}**",
        f"- Selected layers: **{config['selected_layers']}**", "",
        "Only complete documents at or below the configured length threshold were evaluated. "
        "Longer documents were excluded, not truncated.", "",
        "Calibration and Short Validation activation-distribution statistics use the same "
        "deterministically selected token count. Smooth-scale distribution rows apply the "
        "algebraic reciprocal scale in FP32; they are diagnostics, not quantized activations.", "",
        "## Layer selection from the original long Validation", "",
        "|Layer|Reason|Worst ΔNRMSE|Worst mode|Best ΔNRMSE|Best mode|",
        "|---:|---|---:|---|---:|---|",
    ]
    for row in config["layer_selection"]:
        lines.append(
            f"|{row['layer']}|{row['selection_reason']}|{row['worst_delta_nrmse']:.6g}|"
            f"{row['worst_mode']}|{row['best_delta_nrmse']:.6g}|{row['best_mode']}|"
        )
    lines.extend([
        "", "## Activation distribution shift (original, before Smooth scaling)", "",
        "|Layer|Mapping|Max channel ratio|P99 channel ratio|Channels >1.5×|Channels >2×|",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for result in layer_results:
        for row in result["activation_distribution"]:
            if row["row_type"] == "shift" and row["variant"] == "original":
                lines.append(
                    f"|{row['layer']}|{row['mapping']}|{row['max_ratio']:.5g}|"
                    f"{row['p99_ratio']:.5g}|{row['channels_ratio_gt_1_5']}|"
                    f"{row['channels_ratio_gt_2']}|"
                )
    lines.extend([
        "", "## Long vs short Validation", "",
        "|Layer|Mode|Long NRMSE|Short NRMSE|Short − Long|Long Δ vs NoSmooth|Short Δ vs NoSmooth|",
        "|---:|---|---:|---:|---:|---:|---:|",
    ])
    for row in comparison_rows:
        lines.append(
            f"|{row['layer']}|{row['mode']}|{row['long_nrmse']:.6g}|{row['short_nrmse']:.6g}|"
            f"{row['delta_nrmse_short_minus_long']:+.6g}|"
            f"{row['long_delta_nrmse_vs_nosmooth']:+.6g}|"
            f"{row['short_delta_nrmse_vs_nosmooth']:+.6g}|"
        )
    lines.extend([
        "", "## FP32 transform-equivalence gate", "",
        "|Layer|Mode|Samples|Max NRMSE|Tolerance|Pass|",
        "|---:|---|---:|---:|---:|---|",
    ])
    for result in layer_results:
        for row in result["fp32_equivalence"]:
            lines.append(
                f"|{result['layer']}|{row['mode']}|{row['samples']}|"
                f"{row['max_nrmse']:.6g}|{row['tolerance']:.6g}|{row['passed']}|"
            )
    lines.extend([
        "", "## Interpretation limits", "",
        "A change between long and short Validation shows that the result depends on the "
        "evaluated document set/context. It does not by itself separate sequence-length "
        "effects from content-distribution effects.", "",
        "## Output files", "",
        "- `activation_distribution.csv`: Calibration/Short Validation C/D distribution summaries, "
        "scale-equivalent summaries, channel-shift ratios and top changed channels.",
        "- `short_validation_block.csv`: pooled per-layer/mode metrics plus per-document metrics.",
        "- `long_vs_short_comparison.csv`: machine-readable long/short comparison.",
        "- `comparison.md`: concise experiment summary and selected-layer comparison.",
    ])
    (output / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_short_validation(
    capture_dir: Path, search_path: Path, long_block: Path, output: Path, *,
    device: str = "npu:0", max_sample_len: int = DEFAULT_MAX_SAMPLE_LEN,
    min_documents: int = DEFAULT_MIN_DOCUMENTS,
    best_layers: int = DEFAULT_BEST_LAYERS,
    worst_layers: int = DEFAULT_WORST_LAYERS,
    neutral_layers: int = DEFAULT_NEUTRAL_LAYERS,
    fp32_samples: int = 2, resume: bool = False, aggregate_only: bool = False,
) -> dict:
    capture_dir, search_path, long_block, output = map(Path, (capture_dir, search_path, long_block, output))
    capture, capture_sha = _load_capture(capture_dir)
    search, search_sha = block._load_search(search_path, capture_sha)
    if checkpoint_hashes(capture["model_path"]) != capture["model_files"]:
        raise ValueError("BF16 model checkpoint changed since MLP Capture")
    long_csv, long_csv_sha = _check_long_block(long_block, capture_sha, search_sha)
    layer_selection = select_layers_from_long_csv(
        long_csv, best_layers=best_layers, worst_layers=worst_layers,
        neutral_layers=neutral_layers,
    )
    selected_layers = [int(row["layer"]) for row in layer_selection]
    first_packet = block._load_layer_capture(capture_dir, capture, selected_layers[0])
    selected_samples = select_short_samples(
        first_packet["validation_samples"], validation_prefix=capture.get("validation_prefix"),
        max_sample_len=max_sample_len, min_documents=min_documents,
    )
    distribution_rows = min(
        int(capture["selection"]["budget"]),
        sum(int(sample["length"]) for sample in selected_samples),
    )
    if fp32_samples < 0:
        raise ValueError("fp32-samples cannot be negative")

    config = {
        "package_base_head": "f634994ea3cd20eb878b42fb8d7f06411371a86b",
        "capture_sha256": capture_sha,
        "search_sha256": search_sha,
        "long_block_csv_sha256": long_csv_sha,
        "long_block_manifest_sha256": file_sha256(long_block / "block_manifest.json"),
        "max_sample_len": max_sample_len,
        "min_documents": min_documents,
        "fp32_samples": fp32_samples,
        "distribution_rows": distribution_rows,
        "selected_layers": selected_layers,
        "layer_selection": layer_selection,
        "selected_samples": selected_samples,
        "source_hashes": {
            "mlp_short_validation.py": file_sha256(Path(__file__)),
            "mlp_block_forward.py": file_sha256(Path(block.__file__)),
            "mlp_block_forward_core.py": file_sha256(Path(block_core.__file__)),
            "mlp_mapping.py": file_sha256(Path(mlp_mapping.__file__)),
            "mlp_search.py": file_sha256(Path(mlp_search.__file__)),
            "mlp_storage.py": file_sha256(Path(mlp_storage.__file__)),
        },
    }
    config_sha = object_hash(config)
    manifest_path = output / "short_validation_manifest.json"
    output.mkdir(parents=True, exist_ok=True)
    manifest_existed = manifest_path.is_file()
    if manifest_existed:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config_sha256") != config_sha or manifest.get("config") != config:
            raise ValueError("Existing short Validation output has incompatible inputs/config")
        if not resume and not aggregate_only:
            raise FileExistsError("Existing short Validation output requires --resume")
    else:
        if any(output.iterdir()):
            raise ValueError("New short Validation output directory must be empty")
        manifest = {
            "schema": 1, "kind": "qwen38-mlp-cd-short-validation",
            "config": config, "config_sha256": config_sha, "completed": {},
        }
        atomic_json(manifest_path, manifest)

    if aggregate_only:
        if not manifest_existed:
            raise FileNotFoundError("--aggregate-only requires an existing short_validation_manifest.json")
        _write_outputs(output, manifest, long_csv)
        return manifest

    block._MODEL_WEIGHT_MAP, _ = weight_map(capture["model_path"])
    if device.startswith("npu"):
        torch.npu.set_device(torch.device(device))
    elif device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    torch.set_num_threads(1)

    for layer in selected_layers:
        result_path = output / "layers" / f"layer-{layer:02d}.json"
        if result_path.is_file():
            if not resume:
                raise FileExistsError(f"Layer result exists; pass --resume: {result_path}")
            saved = json.loads(result_path.read_text(encoding="utf-8"))
            if saved.get("config_sha256") != config_sha or saved.get("layer") != layer:
                raise ValueError(f"Incompatible short Validation layer checkpoint: {result_path}")
            current_hash = file_sha256(result_path)
            expected = manifest["completed"].get(str(layer))
            if expected is not None and expected != current_hash:
                raise ValueError(f"Short Validation layer checkpoint hash mismatch: {result_path}")
            # Recover the narrow crash window after the atomic layer write but
            # before the shared manifest was updated.
            manifest["completed"][str(layer)] = current_hash
            atomic_json(manifest_path, manifest)
            continue
        packet = block._load_layer_capture(capture_dir, capture, layer)
        if packet["validation_samples"] != first_packet["validation_samples"]:
            raise ValueError(f"Layer {layer}: Validation sample manifests differ across layers")
        result = evaluate_short_layer(
            capture_dir, capture, search, layer, selected_samples,
            device, fp32_samples, distribution_rows,
        )
        result_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(result_path, {
            "schema": 1, "layer": layer, "config_sha256": config_sha, "result": result,
        })
        manifest["completed"][str(layer)] = file_sha256(result_path)
        atomic_json(manifest_path, manifest)
        if device.startswith("npu"):
            torch.npu.synchronize(torch.device(device))
            torch.npu.empty_cache()
        print(
            f"Short Validation MLP layer {layer} complete: "
            f"{result['validation_samples']} docs / {result['validation_tokens']} tokens",
            flush=True,
        )

    _write_outputs(output, manifest, long_csv)
    manifest["status"] = "complete"
    manifest["outputs"] = {
        name: file_sha256(output / name)
        for name in (
            "activation_distribution.csv", "short_validation_block.csv",
            "long_vs_short_comparison.csv", "comparison.md",
        )
    }
    atomic_json(manifest_path, manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--long-block", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--max-sample-len", type=int, default=DEFAULT_MAX_SAMPLE_LEN)
    parser.add_argument("--min-documents", type=int, default=DEFAULT_MIN_DOCUMENTS)
    parser.add_argument("--best-layers", type=int, default=DEFAULT_BEST_LAYERS)
    parser.add_argument("--worst-layers", type=int, default=DEFAULT_WORST_LAYERS)
    parser.add_argument("--neutral-layers", type=int, default=DEFAULT_NEUTRAL_LAYERS)
    parser.add_argument("--fp32-samples", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()
    if args.max_sample_len < 1 or args.min_documents < 1:
        parser.error("--max-sample-len and --min-documents must be positive")
    run_short_validation(
        args.capture, args.search, args.long_block, args.output,
        device=args.device, max_sample_len=args.max_sample_len,
        min_documents=args.min_documents, best_layers=args.best_layers,
        worst_layers=args.worst_layers, neutral_layers=args.neutral_layers,
        fp32_samples=args.fp32_samples, resume=args.resume,
        aggregate_only=args.aggregate_only,
    )


if __name__ == "__main__":
    main()
