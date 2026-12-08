"""Native Qwen3.8 MLP Block Forward for C/D and C+D MXFP4 ablations."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import time
from pathlib import Path

import torch

from .mlp_block_forward_core import (
    EPS,
    FP32_EQUIVALENCE_NRMSE_TOLERANCE,
    MetricAccumulator,
    PROXY,
    assert_fp32_equivalence,
    build_modes,
    build_variant_weights,
    norm_gamma_precision_diagnostics,
    quantized_mlp_forward,
    transform_equivalence,
)
from .mlp_mapping import qwen38_mlp_mappings
from .mlp_search import _load_capture, task_key
from .mlp_storage import (
    atomic_json,
    checkpoint_hashes,
    file_sha256,
    object_hash,
    read_tensors,
    tensor_hash,
    weight_map,
)


def _clean(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    return value


def _load_search(
    search_path: Path, capture_sha: str, capture: dict | None = None,
    *, allow_cross_capture: bool = False,
):
    result = torch.load(search_path, map_location="cpu", weights_only=True)
    if result.get("schema") != 1 or result.get("kind") != "qwen38-mlp-cd-search-results":
        raise ValueError("Expected aggregated MLP C/D Search results")
    if not result.get("complete"):
        raise ValueError("MLP Search is incomplete")
    if result.get("capture_sha256") != capture_sha:
        if not allow_cross_capture or capture is None:
            raise ValueError("MLP Search/Capture manifest mismatch; cross-capture validation was not enabled")
        if (
            result.get("model_sha256") != capture.get("model_sha256")
            or result.get("model_files") != capture.get("model_files")
            or Path(result.get("model_path", "")).resolve() != Path(capture.get("model_path", "")).resolve()
        ):
            raise ValueError("Cross-capture validation requires the exact same BF16 model checkpoint")
        if set(capture.get("mapping_types", ())) != {"C"} or set(result.get("config", {}).get("mappings", ())) != {"C"}:
            raise ValueError("Cross-capture validation is restricted to C-only captures and Search results")
        capture_layers = sorted(int(x) for x in capture.get("layer_records", {}))
        search_hashes = result.get("layer_weight_hashes", {})
        if sorted(int(x) for x in search_hashes) != capture_layers:
            raise ValueError("Cross-capture Search/Capture layer sets differ")
        for layer in capture_layers:
            if search_hashes[str(layer)] != capture["layer_records"][str(layer)].get("weight_hashes"):
                raise ValueError(f"Cross-capture layer {layer} has different source weights")
            key = task_key("C", layer)
            if key not in result.get("groups", {}):
                raise ValueError(f"Cross-capture Search is missing {key}")
    from .mlp_search import _search_source_hashes
    if result.get("sources") != _search_source_hashes():
        raise ValueError("Search source fingerprint changed since Search")
    return result, file_sha256(search_path)


def _load_qwen_modules(model_path: Path, layer: int, model_weight_map: dict, device: str):
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5MLP, Qwen3_5RMSNorm

    config = AutoConfig.from_pretrained(model_path, local_files_only=True)
    text_config = getattr(config, "text_config", config)
    prefix = f"model.language_model.layers.{layer}"
    keys = {
        "norm_weight": prefix + ".post_attention_layernorm.weight",
        "gate_weight": prefix + ".mlp.gate_proj.weight",
        "up_weight": prefix + ".mlp.up_proj.weight",
        "down_weight": prefix + ".mlp.down_proj.weight",
    }
    tensors = read_tensors(model_path, model_weight_map, list(keys.values()))
    values = {name: tensors[key] for name, key in keys.items()}
    if any(value.dtype != torch.bfloat16 for value in values.values()):
        raise ValueError(f"Layer {layer}: expected BF16 source tensors")
    mlp = Qwen3_5MLP(text_config, text_config.intermediate_size)
    norm = Qwen3_5RMSNorm(text_config.hidden_size, eps=text_config.rms_norm_eps)
    mlp.load_state_dict({
        "gate_proj.weight": values["gate_weight"],
        "up_proj.weight": values["up_weight"],
        "down_proj.weight": values["down_weight"],
    })
    norm.load_state_dict({"weight": values["norm_weight"]})
    mlp.eval().to(device=device, dtype=torch.bfloat16)
    norm.eval().to(device=device, dtype=torch.bfloat16)
    base_weights = {
        "gate_weight": mlp.gate_proj.weight.detach().contiguous(),
        "up_weight": mlp.up_proj.weight.detach().contiguous(),
        "down_weight": mlp.down_proj.weight.detach().contiguous(),
    }
    return mlp, norm, values["norm_weight"], base_weights, keys


def _scale(search: dict, mapping_type: str, layer: int, objective: str) -> torch.Tensor:
    key = task_key(mapping_type, layer)
    group = search["groups"].get(key)
    if group is None or objective not in group.get("runs", {}):
        raise ValueError(f"Missing Search scale: {key}/{objective}")
    scale = group["runs"][objective].get("scale")
    if not isinstance(scale, torch.Tensor) or scale.ndim != 1:
        raise ValueError(f"Invalid Search scale: {key}/{objective}")
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"Nonfinite/nonpositive Search scale: {key}/{objective}")
    return scale


def _load_layer_capture(capture_dir: Path, capture: dict, layer: int):
    record = capture["layer_records"].get(str(layer))
    if record is None:
        raise ValueError(f"Capture has no layer {layer}")
    path = capture_dir / record["file"]
    if file_sha256(path) != record["sha256"]:
        raise ValueError(f"MLP layer Capture checksum mismatch: {path}")
    packet = torch.load(path, map_location="cpu", weights_only=True)
    for key, digest in packet["hashes"].items():
        if tensor_hash(packet[key]) != digest:
            raise ValueError(f"MLP layer Capture tensor checksum mismatch: {key}")
    return packet


def _validate_weights(packet: dict, values: dict, layer: int):
    actual = {name: tensor_hash(values[name]) for name in ("norm_weight", "gate_weight", "up_weight", "down_weight")}
    for name, digest in actual.items():
        if packet["weight_hashes"].get(name) != digest:
            raise ValueError(f"Layer {layer}: source checkpoint {name} differs from Capture")


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def evaluate_layer(
    capture_dir: Path,
    capture: dict,
    search: dict,
    layer: int,
    device: str,
    cap: int,
    fp32_samples: int,
    qdq_fn,
    sample_indices: list[int] | None = None,
):
    packet = _load_layer_capture(capture_dir, capture, layer)
    mlp, norm, norm_weight_cpu, base_weights_device, keys = _load_qwen_modules(
        Path(capture["model_path"]), layer, _MODEL_WEIGHT_MAP, device
    )
    _validate_weights(packet, {
        "norm_weight": norm_weight_cpu,
        "gate_weight": base_weights_device["gate_weight"].cpu(),
        "up_weight": base_weights_device["up_weight"].cpu(),
        "down_weight": base_weights_device["down_weight"].cpu(),
    }, layer)

    base_weights_cpu = {
        "gate_weight": base_weights_device["gate_weight"].detach().cpu().contiguous(),
        "up_weight": base_weights_device["up_weight"].detach().cpu().contiguous(),
        "down_weight": base_weights_device["down_weight"].detach().cpu().contiguous(),
    }
    search_mappings = tuple(search["config"]["mappings"])
    if "C" not in search_mappings:
        raise ValueError("This Block Forward implementation requires C Search scales")
    c_scales = {objective: _scale(search, "C", layer, objective) for objective in ("W-only", "W+A")}
    d_scales = (
        {objective: _scale(search, "D", layer, objective) for objective in ("W-only", "W+A")}
        if "D" in search_mappings else {}
    )

    modes = build_modes()
    if "D" not in search_mappings:
        modes = tuple(mode for mode in modes if mode.d_objective is None)
    variants = {}
    build_counts = {"weight_qdq": 0}
    for mode in modes:
        c_scale = c_scales[mode.c_objective] if mode.c_objective else None
        d_scale = d_scales[mode.d_objective] if mode.d_objective else None
        qweights, qnorm = build_variant_weights(
            base_weights_cpu,
            norm_weight_cpu,
            c_scale,
            d_scale,
            qdq_fn,
            proxy=PROXY,
            device=device,
            counts=build_counts,
        )
        variants[mode.key] = (qweights, qnorm)

    validation = packet["validation_pre_norm"]
    sample_manifest = packet["validation_samples"]
    if validation.ndim != 2 or validation.shape[1] != packet["mapping"]["hidden_size"]:
        raise ValueError(f"Layer {layer}: invalid Validation pre-Norm activation shape")
    if validation.dtype != torch.bfloat16:
        raise ValueError(f"Layer {layer}: Validation pre-Norm activations must be BF16")
    if cap > capture["validation_cap"]:
        raise ValueError(f"Requested cap {cap} exceeds captured cap {capture['validation_cap']}")

    quantized_stats = {mode.key: MetricAccumulator() for mode in modes}
    bf16_equivalence = {mode.key: MetricAccumulator() for mode in modes if mode.smooth}
    # Run the old BF16 Norm-offset path only for C-only modes. This isolates
    # the contribution of gamma-1 storage quantization without duplicating all
    # six C-containing C+D variants.
    bf16_legacy_equivalence = {
        key: MetricAccumulator() for key in ("C/W-only", "C/W+A")
    }
    norm_gamma_precision = [
        {"objective": objective, **norm_gamma_precision_diagnostics(norm_weight_cpu, c_scales[objective])}
        for objective in ("W-only", "W+A")
    ]
    documents = []
    counters = dict(weight_qdq=build_counts["weight_qdq"], activation_qdq=0)
    cache_parity = None

    selected_indices = list(range(len(sample_manifest))) if sample_indices is None else [int(x) for x in sample_indices]
    if (
        not selected_indices
        or len(selected_indices) != len(set(selected_indices))
        or any(index < 0 or index >= len(sample_manifest) for index in selected_indices)
    ):
        raise ValueError(f"Layer {layer}: invalid Validation sample index selection")

    for selected_ordinal, sample_index in enumerate(selected_indices):
        sample = sample_manifest[sample_index]
        length = min(int(sample["length"]), cap)
        pre_norm = validation.narrow(0, int(sample["offset"]), length).to(device).contiguous()
        reference_norm = norm(pre_norm)
        reference = mlp.forward(reference_norm)
        doc_result = {
            "sample_id": sample["sample_id"],
            "parent_document_id": sample.get("parent_document_id", sample["sample_id"]),
            "window_index": sample.get("window_index", 0),
            "window_start": sample.get("window_start", 0),
            "window_end": sample.get("window_end", sample.get("source_length", length)),
            "task_type": sample.get("task_type", "unknown"),
            "source_split": sample.get("source_split", "validation"),
            "tokens": length,
            "results": {},
        }

        for mode in modes:
            qweights, qnorm = variants[mode.key]
            local_counts = {}
            output = quantized_mlp_forward(
                mlp, norm, pre_norm, qweights, qnorm, qdq_fn,
                proxy=PROXY, counts=local_counts,
            )
            counters["activation_qdq"] += local_counts.get("activation_qdq", 0)
            metric = quantized_stats[mode.key].update(reference, output)
            if not metric["finite"]:
                raise ValueError(f"Layer {layer}/{mode.key}: nonfinite quantized MLP output")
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
                if mode.key in bf16_legacy_equivalence:
                    legacy_ref, legacy_out = transform_equivalence(
                        mlp, norm, pre_norm, base_weights_device,
                        norm.weight.detach(), c_scale, d_scale,
                        dtype=torch.bfloat16, legacy_norm=True,
                    )
                    if not torch.equal(legacy_ref, reference):
                        max_abs = (legacy_ref.float() - reference.float()).abs().max().item()
                        raise ValueError(
                            f"Layer {layer}: legacy BF16 Norm diagnostic differs from native MLP "
                            f"(max_abs={max_abs})"
                        )
                    bf16_legacy_equivalence[mode.key].update(legacy_ref, legacy_out)
                if selected_ordinal < fp32_samples:
                    fp32_result = assert_fp32_equivalence(
                        mlp, norm, pre_norm.float(), base_weights_device,
                        norm.weight.detach(), c_scale, d_scale,
                        tolerance=FP32_EQUIVALENCE_NRMSE_TOLERANCE,
                    )
                    # Per-sample FP32 NRMSE/absolute error is retained separately.
                    doc_result.setdefault("fp32_equivalence", {})[mode.key] = fp32_result

        if cache_parity is None and selected_ordinal == 0:
            # Independently rebuild one variant and compare with its cached weights.
            fresh_weights, fresh_norm = build_variant_weights(
                base_weights_cpu, norm_weight_cpu, None, None, qdq_fn,
                proxy=PROXY, device=device, counts={},
            )
            cached_output = quantized_mlp_forward(
                mlp, norm, pre_norm, variants["NoSmooth"][0], variants["NoSmooth"][1], qdq_fn,
                proxy=PROXY, counts={},
            )
            fresh_output = quantized_mlp_forward(
                mlp, norm, pre_norm, fresh_weights, fresh_norm, qdq_fn,
                proxy=PROXY, counts={},
            )
            difference = (cached_output.float() - fresh_output.float()).abs().max().item()
            cache_parity = {"passed": bool(torch.equal(cached_output, fresh_output)), "max_abs": difference}
            if not cache_parity["passed"]:
                raise ValueError(f"Layer {layer}: cached/fresh MLP QDQ variants differ")

        documents.append(doc_result)
        del pre_norm, reference_norm, reference

    summary = []
    for mode in modes:
        summary.append({
            "mode": mode.key,
            "label": mode.label,
            "mapping": "NoSmooth" if not mode.smooth else ("C+D" if mode.c_objective and mode.d_objective else ("C" if mode.c_objective else "D")),
            "c_objective": mode.c_objective,
            "d_objective": mode.d_objective,
            **quantized_stats[mode.key].result(),
            "activation_qdq_per_document": 2,
            "activation_qdq_total": 2 * len(documents),
            "weight_qdq_total": 3,
        })
    bf16_rows = [{"mode": key, **acc.result()} for key, acc in bf16_equivalence.items()]
    bf16_legacy_rows = [{"mode": key, **acc.result()} for key, acc in bf16_legacy_equivalence.items()]
    # The hard FP32 gate is checked per sample above; report the observed maximum
    # from those exact per-sample records, not from a dummy pooled accumulator.
    fp32_by_mode = {}
    for doc in documents:
        for key, value in doc.get("fp32_equivalence", {}).items():
            fp32_by_mode.setdefault(key, []).append(value)
    fp32_rows = [
        dict(
            mode=key,
            samples=len(values),
            mean_nrmse=sum(v["nrmse"] for v in values) / len(values),
            max_nrmse=max(v["nrmse"] for v in values),
            max_abs=max(v["max_abs"] for v in values),
            tolerance=FP32_EQUIVALENCE_NRMSE_TOLERANCE,
            passed=all(v["nrmse"] <= FP32_EQUIVALENCE_NRMSE_TOLERANCE for v in values),
        )
        for key, values in fp32_by_mode.items()
    ]
    search_diagnostics = []
    for mapping_type in search["config"]["mappings"]:
        for objective in ("W-only", "W+A"):
            run = search["groups"][task_key(mapping_type, layer)]["runs"][objective]
            search_diagnostics.append({
                "mapping": mapping_type,
                "objective": objective,
                "alpha": run["alpha"],
                "beta": run["beta"],
                "search_loss": run["loss"],
                "selected_raw_loss": run.get("selected_raw_loss"),
                "applied_calibration_loss": run.get("applied_calibration_loss"),
                "boundary": run.get("boundary"),
                "search_seconds": run.get("search_seconds"),
                "candidate_mean_seconds": run.get("candidate_mean_seconds"),
            })

    return {
        "schema": 1,
        "kind": "qwen38-mlp-cd-block-forward",
        "layer": layer,
        "mapping": packet["mapping"],
        "capture_sha256": file_sha256(capture_dir / "mlp_capture.json"),
        "search_sha256": _SEARCH_SHA256,
        "validation_cap": cap,
        "validation_samples": len(documents),
        "validation_sample_indices": selected_indices,
        "summary": summary,
        "documents": documents,
        "bf16_equivalence": bf16_rows,
        "bf16_legacy_equivalence": bf16_legacy_rows,
        "norm_gamma_precision": norm_gamma_precision,
        "fp32_equivalence": fp32_rows,
        "search_diagnostics": search_diagnostics,
        "cache_parity": cache_parity,
        "qdq_counts": counters,
        "fp32_equivalence_tolerance": FP32_EQUIVALENCE_NRMSE_TOLERANCE,
        "block_forward_source_sha256": file_sha256(Path(__file__)),
    }


def _write_report(output: Path, results: list[dict], capture: dict, search: dict):
    rows = []
    for result in results:
        baseline = next(row for row in result["summary"] if row["mode"] == "NoSmooth")
        for row in result["summary"]:
            rows.append({
                "layer": result["layer"],
                "mode": row["mode"],
                "mapping": row["mapping"],
                "c_objective": row["c_objective"],
                "d_objective": row["d_objective"],
                "nrmse": row["nrmse"],
                "nmse": row["nmse"],
                "squared_error_sum": row["squared_error_sum"],
                "reference_energy": row["reference_energy"],
                "baseline_nrmse": baseline["nrmse"],
                "delta_nrmse": row["nrmse"] - baseline["nrmse"],
                "improved_vs_nosmooth": row["nmse"] < baseline["nmse"],
                "max_abs": row["max_abs"],
                "cosine": row["mean_document_cosine"],
            })
    _write_csv(output / "mlp_per_layer.csv", rows)
    grouped = {}
    for row in rows:
        grouped.setdefault(row["mode"], []).append(row)
    summary_rows = []
    for mode, values in sorted(grouped.items()):
        pooled_nmse = sum(v["squared_error_sum"] for v in values) / (sum(v["reference_energy"] for v in values) + EPS)
        summary_rows.append({
            "pooled_nrmse": math.sqrt(pooled_nmse),
            "pooled_nmse": pooled_nmse,
            "mode": mode,
            "layers": len(values),
            "mean_layer_nrmse": sum(v["nrmse"] for v in values) / len(values),
            "mean_delta_nrmse": sum(v["delta_nrmse"] for v in values) / len(values),
            "improved_layers": sum(bool(v["improved_vs_nosmooth"]) for v in values),
            "total_layers": len(values),
        })
    _write_csv(output / "mlp_summary.csv", summary_rows)

    # Task-stratified diagnostics: the new Validation capture has equal token
    # quotas per task, and these rows make task-specific regressions visible.
    task_aggregate = {}
    for result in results:
        for document in result.get("documents", []):
            if "validation_selection" not in capture:
                continue
            task_type = document["task_type"]
            for mode, metric in document.get("results", {}).items():
                item = task_aggregate.setdefault((task_type, mode), {
                    "squared_error_sum": 0.0, "reference_energy": 0.0,
                    "tokens_sum": 0, "document_ids": set(), "layers": set(),
                })
                item["squared_error_sum"] += float(metric["squared_error_sum"])
                item["reference_energy"] += float(metric["reference_energy"])
                item["tokens_sum"] += int(document["tokens"])
                item["document_ids"].add(str(document.get("parent_document_id", document["sample_id"])))
                item["layers"].add(int(result["layer"]))
    task_rows = []
    for (task_type, mode), item in sorted(task_aggregate.items()):
        nmse = item["squared_error_sum"] / (item["reference_energy"] + EPS)
        task_rows.append({
            "task_type": task_type, "mode": mode,
            "layers": len(item["layers"]), "documents": len(item["document_ids"]),
            "tokens_per_layer": item["tokens_sum"] / max(1, len(item["layers"])),
            "pooled_nrmse": math.sqrt(nmse), "pooled_nmse": nmse,
            "squared_error_sum": item["squared_error_sum"],
            "reference_energy": item["reference_energy"],
        })
    task_baseline = {row["task_type"]: row["pooled_nrmse"] for row in task_rows if row["mode"] == "NoSmooth"}
    for row in task_rows:
        baseline = task_baseline.get(row["task_type"])
        row["delta_nrmse_vs_nosmooth"] = None if baseline is None else row["pooled_nrmse"] - baseline
    _write_csv(output / "mlp_task_summary.csv", task_rows)

    norm_gamma_rows = []
    legacy_ablation_rows = []
    for result in results:
        for row in result.get("norm_gamma_precision", []):
            norm_gamma_rows.append({"layer": result["layer"], **row})
        corrected_by_mode = {row["mode"]: row for row in result.get("bf16_equivalence", [])}
        for row in result.get("bf16_legacy_equivalence", []):
            corrected = corrected_by_mode[row["mode"]]
            legacy_ablation_rows.append({
                "layer": result["layer"],
                "mode": row["mode"],
                "legacy_nrmse": row["nrmse"],
                "corrected_nrmse": corrected["nrmse"],
                "legacy_max_abs": row["max_abs"],
                "corrected_max_abs": corrected["max_abs"],
                "legacy_over_corrected_nrmse": (
                    row["nrmse"] / corrected["nrmse"] if corrected["nrmse"] > 0 else None
                ),
            })
    _write_csv(output / "mlp_norm_gamma_precision.csv", norm_gamma_rows)
    _write_csv(output / "mlp_bf16_norm_ablation.csv", legacy_ablation_rows)

    lines = [
        "# Qwen3.8 MLP C/D MXFP4 Block Forward",
        "",
        f"Completed layers: {[r['layer'] for r in results]}",
        f"Validation source max sequence length: {capture['validation_cap']}",
        f"Validation selected rows: {capture.get('validation_selection', {}).get('budget', 'legacy full-prefix')}",
        f"Validation sampling policy: {capture.get('validation_selection', {}).get('policy', 'legacy full-prefix')}",
        "",
        "Activation QDQ is applied for all modes, including Search W-only labels.",
        f"Search mappings: {search['config']['mappings']}.",
        "",
        "|Mode|Layers|Pooled NRMSE|Mean layer NRMSE|Mean ΔNRMSE vs NoSmooth|Improved layers|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"|{row['mode']}|{row['layers']}|{row['pooled_nrmse']:.8g}|{row['mean_layer_nrmse']:.8g}|"
            f"{row['mean_delta_nrmse']:.8g}|{row['improved_layers']}/{row['total_layers']}|"
        )
    lines.extend(["", "## Task-type breakdown", "", "|Task|Mode|Tokens/layer|Pooled NRMSE|Delta vs NoSmooth|", "|---|---|---:|---:|---:|"])
    for row in task_rows:
        delta = row["delta_nrmse_vs_nosmooth"]
        delta_text = "n/a" if delta is None else f"{delta:.8g}"
        lines.append(f"|{row['task_type']}|{row['mode']}|{row['tokens_per_layer']:.1f}|{row['pooled_nrmse']:.8g}|{delta_text}|")
    lines.extend(["", "## FP32 compensation equivalence", "", "|Layer|Mode|Samples|Max NRMSE|Tolerance|Pass|", "|---:|---|---:|---:|---:|---|"])
    for result in results:
        for row in result["fp32_equivalence"]:
            lines.append(
                f"|{result['layer']}|{row['mode']}|{row['samples']}|{row['max_nrmse']:.8g}|"
                f"{row['tolerance']:.8g}|{row['passed']}|"
            )
    (output / "mlp_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def initialize_block_forward(
    capture_dir: Path, search_path: Path, output: Path, *, cap: int | None = None,
    fp32_samples: int = 2, allow_cross_capture: bool = False,
) -> dict:
    """Freeze shared Block Forward identity before disjoint NPU layer workers."""
    capture, capture_sha = _load_capture(Path(capture_dir))
    search, search_sha = _load_search(
        Path(search_path), capture_sha, capture, allow_cross_capture=allow_cross_capture
    )
    cap = int(capture["validation_cap"] if cap is None else cap)
    if cap < 1 or cap > capture["validation_cap"]:
        raise ValueError("Block Forward cap must be within the captured Validation prefix")
    if fp32_samples < 0:
        raise ValueError("fp32-samples cannot be negative")
    from . import mlp_block_forward, mlp_block_forward_core, mlp_mapping
    source_hashes = {
        "mlp_block_forward.py": file_sha256(Path(mlp_block_forward.__file__)),
        "mlp_block_forward_core.py": file_sha256(Path(mlp_block_forward_core.__file__)),
        "mlp_mapping.py": file_sha256(Path(mlp_mapping.__file__)),
    }
    config = {
        "capture_sha256": capture_sha,
        "search_sha256": search_sha,
        "allow_cross_capture": bool(allow_cross_capture),
        "layers": sorted(int(x) for x in capture["layer_records"]),
        "cap": cap,
        "fp32_samples": fp32_samples,
        "fp32_tolerance": FP32_EQUIVALENCE_NRMSE_TOLERANCE,
        "source_hashes": source_hashes,
    }
    config_sha = object_hash(config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "block_manifest.json"
    expected = {"schema": 1, "config": config, "config_sha256": config_sha, "completed": {}}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("config_sha256") != config_sha or old.get("config") != config:
            raise ValueError("Existing MLP Block Forward output has incompatible config")
    else:
        if any(output.iterdir()):
            raise ValueError("New Block Forward output directory must be empty")
        atomic_json(manifest_path, expected)
    return expected


def run_block_forward(
    capture_dir: Path,
    search_path: Path,
    output: Path,
    *,
    device: str = "npu:0",
    layers: list[int] | None = None,
    cap: int | None = None,
    fp32_samples: int = 2,
    resume: bool = False,
    aggregate_after: bool = True,
    allow_cross_capture: bool = False,
):
    from experiments.flexsmooth_proxy.core import qdq

    capture, capture_sha = _load_capture(Path(capture_dir))
    search, search_sha = _load_search(
        Path(search_path), capture_sha, capture, allow_cross_capture=allow_cross_capture
    )
    if checkpoint_hashes(capture["model_path"]) != capture["model_files"]:
        raise ValueError("BF16 model checkpoint changed since MLP Capture")
    chosen = sorted(int(x) for x in capture["layer_records"]) if layers is None else list(layers)
    if not chosen or len(chosen) != len(set(chosen)) or any(str(x) not in capture["layer_records"] for x in chosen):
        raise ValueError("Invalid Block Forward layer selection")
    cap = int(capture["validation_cap"] if cap is None else cap)
    if cap < 1 or cap > capture["validation_cap"]:
        raise ValueError("Block Forward cap must be within the captured Validation prefix")
    if fp32_samples < 0:
        raise ValueError("fp32-samples cannot be negative")

    global _MODEL_WEIGHT_MAP, _SEARCH_SHA256
    _MODEL_WEIGHT_MAP, _ = weight_map(capture["model_path"])
    _SEARCH_SHA256 = search_sha
    if device.startswith("npu"):
        torch.npu.set_device(torch.device(device))
    elif device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    torch.set_num_threads(1)

    output = Path(output)
    manifest_preexisting = (output / "block_manifest.json").is_file()
    initialized = initialize_block_forward(
        Path(capture_dir), Path(search_path), output, cap=cap,
        fp32_samples=fp32_samples, allow_cross_capture=allow_cross_capture,
    )
    if manifest_preexisting and not resume:
        raise FileExistsError("Existing Block Forward run requires --resume")
    config = initialized["config"]
    config_sha = initialized["config_sha256"]
    manifest_path = output / "block_manifest.json"

    completed = []
    for layer in chosen:
        result_path = output / f"layer-{layer:02d}.json"
        if result_path.exists():
            if not resume:
                raise FileExistsError(f"Layer result exists; pass --resume: {result_path}")
            packet = json.loads(result_path.read_text())
            if (packet.get("config_sha256") != config_sha or packet.get("layer") != layer
                    or packet.get("result", {}).get("capture_sha256") != capture_sha
                    or packet.get("result", {}).get("search_sha256") != search_sha):
                raise ValueError(f"Incompatible Block Forward checkpoint: {result_path}")
            with (output / ".manifest.lock").open("a+b") as lock_stream:
                fcntl.flock(lock_stream, fcntl.LOCK_EX)
                manifest = json.loads(manifest_path.read_text())
                previous_hash = manifest.get("completed", {}).get(str(layer))
                current_hash = file_sha256(result_path)
                if previous_hash is not None and previous_hash != current_hash:
                    raise ValueError(f"Block Forward checkpoint hash mismatch: {result_path}")
                manifest["completed"][str(layer)] = current_hash
                atomic_json(manifest_path, manifest)
                fcntl.flock(lock_stream, fcntl.LOCK_UN)
            completed.append(packet["result"])
            continue
        started = time.perf_counter()
        result = evaluate_layer(
            Path(capture_dir), capture, search, layer, device, cap, fp32_samples, qdq
        )
        packet = {
            "schema": 1,
            "kind": "qwen38-mlp-cd-block-forward-layer",
            "layer": layer,
            "config_sha256": config_sha,
            "device": device,
            "result": result,
            "seconds": time.perf_counter() - started,
        }
        atomic_json(result_path, _clean(packet))
        completed.append(result)
        with (output / ".manifest.lock").open("a+b") as lock_stream:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
            manifest = json.loads(manifest_path.read_text())
            manifest["completed"][str(layer)] = file_sha256(result_path)
            atomic_json(manifest_path, manifest)
            fcntl.flock(lock_stream, fcntl.LOCK_UN)
        if device.startswith("npu"):
            torch.npu.synchronize(torch.device(device))
            torch.npu.empty_cache()
        print(f"MLP Block Forward layer {layer} complete in {packet['seconds']:.1f}s", flush=True)

    if aggregate_after:
        aggregate_block_forward(Path(capture_dir), Path(search_path), output, allow_partial=True)
    return completed


def aggregate_block_forward(
    capture_dir: Path, search_path: Path, output: Path, *, allow_partial: bool = False
):
    output = Path(output)
    manifest_path = output / "block_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    config = manifest["config"]
    capture, capture_sha = _load_capture(Path(capture_dir))
    search, search_sha = _load_search(
        Path(search_path), capture_sha, capture,
        allow_cross_capture=bool(config.get("allow_cross_capture", False)),
    )
    if config.get("capture_sha256") != capture_sha or config.get("search_sha256") != search_sha:
        raise ValueError("Block Forward aggregation inputs differ from the frozen manifest")
    results = []
    missing = []
    for layer in config["layers"]:
        path = output / f"layer-{int(layer):02d}.json"
        if not path.is_file():
            missing.append(int(layer))
            continue
        expected = manifest.get("completed", {}).get(str(layer))
        if expected is not None and file_sha256(path) != expected:
            raise ValueError(f"Block Forward layer checkpoint hash mismatch: {path}")
        packet = json.loads(path.read_text())
        if (packet.get("config_sha256") != manifest["config_sha256"] or packet.get("layer") != int(layer)
                or packet.get("result", {}).get("capture_sha256") != capture_sha
                or packet.get("result", {}).get("search_sha256") != search_sha):
            raise ValueError(f"Invalid Block Forward layer checkpoint: {path}")
        if expected is None:
            manifest.setdefault("completed", {})[str(layer)] = file_sha256(path)
        results.append(packet["result"])
    if missing and not allow_partial:
        raise RuntimeError(f"Block Forward is incomplete; missing layers: {missing}")
    _write_report(output, results, capture, search)
    manifest["status"] = "complete" if not missing else "partial"
    manifest["missing_layers"] = missing
    manifest["summary_sha256"] = file_sha256(output / "mlp_summary.md")
    atomic_json(manifest_path, manifest)
    return {"completed_layers": [row["layer"] for row in results], "missing_layers": missing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--search", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--cap", type=int)
    parser.add_argument("--fp32-samples", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-aggregate", action="store_true", help="Skip summary aggregation; use for parallel layer workers")
    parser.add_argument("--aggregate-only", action="store_true", help="Aggregate all completed layer checkpoints")
    parser.add_argument("--init-only", action="store_true", help="Freeze shared manifest before parallel workers")
    parser.add_argument("--allow-cross-capture", action="store_true",
                        help="Allow Search scales from another calibration capture only when model/layer weights match exactly")
    args = parser.parse_args()
    if args.aggregate_only:
        aggregate_block_forward(args.capture, args.search, args.output, allow_partial=False)
    elif args.init_only:
        initialize_block_forward(
            args.capture, args.search, args.output, cap=args.cap,
            fp32_samples=args.fp32_samples, allow_cross_capture=args.allow_cross_capture,
        )
    else:
        run_block_forward(
            args.capture, args.search, args.output,
            device=args.device, layers=args.layers, cap=args.cap,
            fp32_samples=args.fp32_samples, resume=args.resume,
            aggregate_after=not args.no_aggregate,
            allow_cross_capture=args.allow_cross_capture,
        )


if __name__ == "__main__":
    main()
