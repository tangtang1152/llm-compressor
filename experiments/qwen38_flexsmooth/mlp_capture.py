"""Sequential BF16 capture for Qwen3.8 MLP C/D mappings.

Source documents or their configured prefixes are forwarded. Only selected Calibration C/D rows and
selected Validation pre-RMSNorm rows are persisted.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch

from .mlp_mapping import qwen38_mlp_mappings
from .mlp_storage import (
    atomic_json,
    atomic_torch_save,
    checkpoint_hashes,
    file_sha256,
    object_hash,
    read_json,
    tensor_hash,
)
from .mlp_sampling import (
    load_task_categories,
    task_balanced_selection,
    write_task_map_template,
)
from .mlp_fixed_positions import fixed_position_selection, fixed_budget_payload
from .mlp_experiment_split import (
    build_sample_rows,
    validate_validation_repartition,
)


def _source_hashes() -> dict[str, str]:
    from . import mlp_capture, mlp_mapping, mlp_storage, mlp_sampling, mlp_experiment_split, offload, storage, validation_prefix, mlp_fixed_positions
    from experiments.flexsmooth_proxy import capture as proxy_capture, offload as proxy_offload
    from llmcompressor.modifiers.transform.flex_smooth import qwen35 as qwen35_mapping
    from llmcompressor.modifiers.transform.flex_smooth import mappings as flex_mappings
    paths = {
        "mlp_capture.py": Path(mlp_capture.__file__),
        "mlp_mapping.py": Path(mlp_mapping.__file__),
        "mlp_storage.py": Path(mlp_storage.__file__),
        "mlp_sampling.py": Path(mlp_sampling.__file__),
        "mlp_fixed_positions.py": Path(mlp_fixed_positions.__file__),
        "mlp_experiment_split.py": Path(mlp_experiment_split.__file__),
        "offload.py": Path(offload.__file__),
        "storage.py": Path(storage.__file__),
        "validation_prefix.py": Path(validation_prefix.__file__),
        "proxy_capture.py": Path(proxy_capture.__file__),
        "proxy_offload.py": Path(proxy_offload.__file__),
        "qwen35_mapping.py": Path(qwen35_mapping.__file__),
        "flex_mappings.py": Path(flex_mappings.__file__),
    }
    return {name: file_sha256(path) for name, path in paths.items()}


def _records_for_split(dataset_dir: Path, split: str, include_masks: bool):
    from .storage import prepared_splits
    records, hashes = prepared_splits(dataset_dir, (split,), include_masks=include_masks)
    return records[0], hashes[split]


def _ordered_calibration_records(dataset_dir: Path, p0_cache: dict):
    records, dataset_sha = _records_for_split(dataset_dir, "calibration", include_masks=True)
    if p0_cache.get("dataset_hashes", {}).get("calibration") != dataset_sha:
        raise ValueError("Calibration dataset hash differs from the P0 capture")
    by_id = {record[0]: record for record in records}
    ordered = []
    expected = p0_cache.get("samples", {}).get("calibration", [])
    if not expected:
        raise ValueError("P0 Calibration cache has no sample manifest")
    for sample in expected:
        record = by_id.get(sample["sample_id"])
        if record is None:
            raise ValueError(f"Missing Calibration sample {sample['sample_id']}")
        sample_id, token_sha, ids, mask = record
        if token_sha != sample["token_sha256"] or len(ids) != sample["length"]:
            raise ValueError(f"Calibration token identity mismatch: {sample_id}")
        ordered.append((sample_id, token_sha, ids, mask))
    return ordered, dataset_sha


def _calibration_prefix(records, dataset_sha, cap):
    from .validation_prefix import prefix_view

    retained, metadata = prefix_view(
        [(sid, digest, ids) for sid, digest, ids, _ in records], dataset_sha, cap
    )
    batches = [
        (sid, digest, ids, original[3][:cap])
        for (sid, digest, ids), original in zip(retained, records, strict=True)
    ]
    return batches, metadata["samples"]


def _validation_records(dataset_dir: Path, p0_cache: dict, requested_cap: int | None):
    from .storage import prepared_splits
    from .validation_prefix import prefix_view

    records, dataset_sha = _records_for_split(dataset_dir, "validation", include_masks=False)
    expected_dataset_sha = p0_cache.get("dataset_hashes", {}).get("validation")
    if expected_dataset_sha != dataset_sha:
        raise ValueError("Validation dataset hash differs from the P0 capture")

    previous_prefix = p0_cache.get("validation_prefix")
    # The balanced sampler must be able to place selected positions across the
    # entire source document. Default to the longest full document; an explicit
    # cap is available only when the caller accepts prefix-only coverage.
    cap = requested_cap if requested_cap is not None else max(len(record[2]) for record in records)
    if cap < 1:
        raise ValueError("Validation cap must be positive")

    # First verify that the source dataset is the same as the P0 Validation set.
    p0_samples = p0_cache.get("samples", {}).get("validation", [])
    if not p0_samples:
        raise ValueError("P0 Validation cache has no sample manifest")
    by_id = {record[0]: record for record in records}
    prefix_samples = {row["sample_id"]: row for row in previous_prefix["samples"]} if previous_prefix else {}
    if [row["sample_id"] for row in p0_samples] != [record[0] for record in records]:
        raise ValueError("Validation sample IDs/order differ from the P0 capture")
    for sample in p0_samples:
        record = by_id.get(sample["sample_id"])
        if record is None:
            raise ValueError(f"Missing Validation sample {sample['sample_id']}")
        if previous_prefix:
            prefix = prefix_samples[sample["sample_id"]]
            if (sample["token_sha256"], sample["length"]) != (
                prefix["retained_token_sha256"], prefix["retained_length"]
            ):
                raise ValueError(f"Validation retained token identity mismatch: {sample['sample_id']}")
            original_sha = prefix["original_token_sha256"]
            original_len = prefix["original_length"]
        else:
            original_sha = sample["token_sha256"]
            original_len = sample["length"]
        if record[1] != original_sha or len(record[2]) != original_len:
            raise ValueError(f"Validation source token identity mismatch: {sample['sample_id']}")

    retained, prefix_manifest = prefix_view(records, dataset_sha, cap)
    if previous_prefix and cap == int(previous_prefix["max_validation_seq_len"]):
        if previous_prefix != prefix_manifest:
            raise ValueError("Validation prefix manifest differs from P0's accepted prefix")
    ordered = [(sample_id, token_sha, ids, [1] * len(ids)) for sample_id, token_sha, ids in retained]
    samples, offset = [], 0
    for sample_id, token_sha, ids, _ in ordered:
        samples.append(dict(sample_id=sample_id, token_sha256=token_sha, offset=offset, length=len(ids)))
        offset += len(ids)
    return ordered, samples, dataset_sha, prefix_manifest, cap


def _sample_file(root: Path, split: str, layer: int, sample_index: int) -> Path:
    return root / "samples" / split / f"layer-{layer:02d}" / f"sample-{sample_index:03d}.pt"


def _sample_packet_valid(
    path: Path, split: str, layer: int, sample_index: int, sample_id: str,
    source_hash: str, mapping_types: tuple[str, ...] = ("C", "D"),
) -> bool:
    if not path.is_file():
        return False
    packet = torch.load(path, map_location="cpu", weights_only=True)
    if (
        packet.get("schema") != 1
        or packet.get("split") != split
        or packet.get("layer") != layer
        or packet.get("sample_index") != sample_index
        or packet.get("sample_id") != sample_id
        or packet.get("source_hash") != source_hash
    ):
        raise ValueError(f"Incompatible MLP sample checkpoint: {path}")
    if split == "calibration" and tuple(packet.get("mapping_types", ("C", "D"))) != tuple(mapping_types):
        raise ValueError(f"MLP sample packet mapping set differs: {path}")
    required = {key.lower() for key in mapping_types} if split == "calibration" else {"pre_norm"}
    if not required.issubset(packet):
        raise ValueError(f"Incomplete MLP sample packet: {path}")
    for key, expected in packet.get("hashes", {}).items():
        if key not in packet or tensor_hash(packet[key]) != expected:
            raise ValueError(f"Corrupt MLP sample tensor {key}: {path}")
    return True


def _weight_hashes(model, mapping) -> dict:
    from compressed_tensors.offload import align_module_device

    norm = model.get_submodule(mapping.norm_path)
    mlp = model.get_submodule(mapping.mlp_path)
    with align_module_device(norm):
        norm_weight = norm.weight.detach().cpu().contiguous().clone()
    with align_module_device(mlp):
        tensors = {
            "gate_weight": mlp.gate_proj.weight.detach().cpu().contiguous().clone(),
            "up_weight": mlp.up_proj.weight.detach().cpu().contiguous().clone(),
            "down_weight": mlp.down_proj.weight.detach().cpu().contiguous().clone(),
        }
    if any(t.dtype != torch.bfloat16 for t in (norm_weight, *tensors.values())):
        raise ValueError(f"{mapping.key}: Capture requires BF16 baseline weights")
    return {
        "norm_weight": tensor_hash(norm_weight),
        **{name: tensor_hash(value) for name, value in tensors.items()},
        "norm_shape": list(norm_weight.shape),
        **{name + "_shape": list(value.shape) for name, value in tensors.items()},
    }


def _load_model(model_path: Path, device: str, device_map: str, offload_dir: Path | None, max_memory: str | None):
    from transformers import AutoModelForImageTextToText
    from llmcompressor.utils import load_context
    from experiments.flexsmooth_proxy.offload import loader_options
    import contextlib

    dtype = torch.bfloat16
    if device.startswith("npu"):
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch_npu is unavailable")
        torch.npu.set_device(torch.device(device))
    if device_map == "auto_offload":
        if offload_dir is None:
            raise ValueError("auto_offload requires a fresh --offload-dir")
        if isinstance(max_memory, str):
            max_memory = json.loads(max_memory)
        loading = loader_options(dtype, str(offload_dir), max_memory)
        context = load_context(model_cls=AutoModelForImageTextToText)
    elif device_map == "auto":
        loading = dict(local_files_only=True, dtype=dtype, device_map="auto", attn_implementation="eager")
        context = contextlib.nullcontext()
    else:
        raise ValueError("device_map must be auto_offload or auto")
    with context:
        model = AutoModelForImageTextToText.from_pretrained(model_path, **loading).eval()
    return model


@torch.no_grad()
def capture_mlp(
    p0_calibration_cache: Path,
    p0_validation_cache: Path,
    dataset_dir: Path,
    output: Path,
    *,
    device: str = "npu:0",
    device_map: str = "auto_offload",
    offload_dir: Path | None = None,
    max_memory: str | None = None,
    tokens: int = 2048,
    calibration_tokens: int | None = None,
    validation_tokens: int | None = None,
    validation_cap: int | None = None,
    layers: list[int] | None = None,
    resume: bool = False,
    keep_samples: bool = False,
    task_map: Path | None = None,
    seed: int = 42,
    experiment_split: Path | None = None,
    max_seq_len: int | None = None,
    model_path: Path | None = None,
    mapping_types: tuple[str, ...] = ("C", "D"),
    fixed_position_manifest: Path | None = None,
):
    from .offload import QwenSequentialRunner

    if max_seq_len is not None and (max_seq_len < 1 or validation_cap is not None):
        raise ValueError("max_seq_len must be positive and used without validation_cap")
    if not mapping_types or len(set(mapping_types)) != len(mapping_types) or any(x not in ("C", "D") for x in mapping_types):
        raise ValueError("mapping_types must be a nonempty distinct subset of C and D")

    dataset_dir, output = Path(dataset_dir), Path(output)
    direct_dataset = p0_calibration_cache is None and p0_validation_cache is None
    if direct_dataset:
        if model_path is None:
            raise ValueError("Direct prepared-dataset Capture requires --model-path")
        model_path = Path(model_path)
        model_files = checkpoint_hashes(model_path)
        model_sha256 = object_hash(model_files)
        from .storage import prepared_splits
        (cal_rows, val_rows), dataset_hashes = prepared_splits(
            dataset_dir, ("calibration", "validation"), include_masks=True
        )
        def source_samples(rows):
            return [
                {"sample_id": row[0], "token_sha256": row[1], "length": len(row[2])}
                for row in rows
            ]
        base = {
            "model_path": str(model_path),
            "model_sha256": model_sha256,
            "model_files": model_files,
            "dataset_hashes": dataset_hashes,
        }
        # In-memory prepared-dataset identity descriptors; no synthetic P0 capture is created.
        cal_cache = {**base, "samples": {"calibration": source_samples(cal_rows)}}
        val_cache = {**base, "samples": {"validation": source_samples(val_rows)}}
        p0_calibration_sha = None
        p0_validation_sha = None
    else:
        if p0_calibration_cache is None or p0_validation_cache is None:
            raise ValueError("Provide both P0 caches, or provide neither and use --model-path")
        p0_calibration_cache = Path(p0_calibration_cache)
        p0_validation_cache = Path(p0_validation_cache)
        cal_cache = read_json(p0_calibration_cache)
        val_cache = read_json(p0_validation_cache)
        for label, cache in (("Calibration", cal_cache), ("Validation", val_cache)):
            if cache.get("schema") != 2 or cache.get("kind") != "real":
                raise ValueError(f"{label}: expected the real P0 schema-2 capture")
            if cache.get("experiment_manifest", {}).get("experiment") != "qwen38-flexsmooth":
                raise ValueError(f"{label}: not a Qwen3.8 FlexSmooth capture")
        if cal_cache.get("model_sha256") != val_cache.get("model_sha256"):
            raise ValueError("P0 Calibration and Validation captures use different models")
        if cal_cache.get("model_files") != val_cache.get("model_files"):
            raise ValueError("P0 Calibration and Validation model files differ")
        if model_path is not None and Path(model_path).resolve() != Path(cal_cache["model_path"]).resolve():
            raise ValueError("--model-path differs from the model recorded in P0 Capture")
        model_path = Path(cal_cache["model_path"])
        if checkpoint_hashes(model_path) != cal_cache["model_files"]:
            raise ValueError("BF16 model checkpoint changed since P0 Capture")
        p0_calibration_sha = file_sha256(p0_calibration_cache)
        p0_validation_sha = file_sha256(p0_validation_cache)

    calibration_records, calibration_sha = _ordered_calibration_records(dataset_dir, cal_cache)
    validation_records, validation_samples, validation_sha, validation_prefix, cap = _validation_records(
        dataset_dir, val_cache, max_seq_len if max_seq_len is not None else validation_cap
    )
    budgets = {"calibration": tokens if calibration_tokens is None else calibration_tokens,
               "validation": tokens if validation_tokens is None else validation_tokens}
    if any(n < 4 or n % 4 for n in budgets.values()):
        raise ValueError("Split budgets must be positive multiples of four")
    fixed_position_payload = None
    fixed_position_sha = None
    if fixed_position_manifest is not None:
        if not direct_dataset:
            raise ValueError("Frozen token positions are supported only in direct prepared-dataset mode")
        fixed_path = Path(fixed_position_manifest)
        fixed_position_payload = read_json(fixed_path)
        fixed_checksum = fixed_position_payload.pop("manifest_sha256", None)
        if object_hash(fixed_position_payload) != fixed_checksum:
            raise ValueError("Fixed-position manifest checksum mismatch")
        fixed_position_payload["manifest_sha256"] = fixed_checksum
        if fixed_position_payload.get("schema") != 1 or fixed_position_payload.get("kind") != "qwen38-c-scale-fixed-token-position-manifest":
            raise ValueError("Unexpected fixed-position manifest schema/kind")
        if fixed_position_payload.get("prepared_sha256") != dataset_hashes:
            raise ValueError("Fixed-position manifest belongs to different normalized prepared splits")
        if int(seed) != int(fixed_position_payload.get("seed", -1)):
            raise ValueError("Capture seed differs from the frozen dataset seed")
        fixed_position_sha = fixed_checksum
    elif direct_dataset:
        raise ValueError("Direct C scale-study Capture requires --fixed-position-manifest")
    calibration_prefix_samples = None
    if max_seq_len is not None:
        calibration_records, calibration_prefix_samples = _calibration_prefix(
            calibration_records, calibration_sha, max_seq_len
        )
    original_calibration_records = list(calibration_records)
    original_validation_records = list(validation_records)
    try:
        cal_categories, cal_task_map_sha = load_task_categories(dataset_dir, "calibration", task_map)
        val_categories, val_task_map_sha = load_task_categories(dataset_dir, "validation", task_map)
    except ValueError as error:
        template = output.parent / f"{output.name}_task_map_template.json"
        write_task_map_template(dataset_dir, template)
        raise ValueError(f"{error}\nTask-map template written to: {template}") from error
    if cal_task_map_sha != val_task_map_sha:
        raise ValueError("Calibration/Validation task-map fingerprints differ")

    calibration_source_split = {str(record[0]): "calibration" for record in original_calibration_records}
    validation_source_split = {str(record[0]): "validation" for record in original_validation_records}
    experiment_split_manifest = None
    if experiment_split is not None:
        experiment_split = Path(experiment_split)
        experiment_split_manifest = read_json(experiment_split)
        extra_ids, heldout_ids = validate_validation_repartition(
            experiment_split_manifest,
            original_validation_records,
            dataset_dir,
            val_categories,
            validation_sha,
            val_task_map_sha,
        )
        validation_by_id = {str(record[0]): record for record in original_validation_records}
        extra_records = [validation_by_id[sample_id] for sample_id in extra_ids]
        validation_records = [validation_by_id[sample_id] for sample_id in heldout_ids]
        calibration_records = original_calibration_records + extra_records
        for sample_id in extra_ids:
            calibration_source_split[sample_id] = "validation"
            cal_categories[sample_id] = val_categories[sample_id]
    else:
        calibration_records = original_calibration_records
        validation_records = original_validation_records

    calibration_source_samples = build_sample_rows(calibration_records, calibration_source_split)
    validation_source_samples = build_sample_rows(validation_records, validation_source_split)
    for key in ("sample_id", "token_sha256"):
        if {row[key] for row in calibration_source_samples}.intersection(
            row[key] for row in validation_source_samples
        ):
            raise ValueError(f"Calibration and Validation overlap on {key}")
    if fixed_position_payload is None:
        selection, cal_samples, positions = task_balanced_selection(
            calibration_source_samples, cal_categories, total_budget=budgets["calibration"], seed=seed, split="calibration"
        )
        validation_selection, validation_samples, validation_positions = task_balanced_selection(
            validation_source_samples, val_categories, total_budget=budgets["validation"], seed=seed, split="validation"
        )
    else:
        selection, cal_samples, positions = fixed_position_selection(
            calibration_source_samples, cal_categories,
            fixed_budget_payload(fixed_position_payload["splits"]["calibration"], budgets["calibration"]), split="calibration",
        )
        validation_selection, validation_samples, validation_positions = fixed_position_selection(
            validation_source_samples, val_categories,
            fixed_budget_payload(fixed_position_payload["splits"]["validation"], budgets["validation"]), split="validation",
        )
    selection["source_samples_sha256"] = object_hash(calibration_source_samples)
    validation_selection["source_samples_sha256"] = object_hash(validation_source_samples)
    for plan in (selection, validation_selection):
        print(f"{plan['split']}: {plan['effective_budget']}/{plan['requested_budget']} tokens per task, "
              f"{plan['budget']} rows; available={plan['available_tokens_per_task']}", flush=True)
    cal_by_id = {str(record[0]): record for record in calibration_records}
    val_by_id = {str(record[0]): record for record in validation_records}
    calibration_records = [cal_by_id[sample["sample_id"]] for sample in cal_samples]
    validation_records = [val_by_id[sample["sample_id"]] for sample in validation_samples]

    model = _load_model(model_path, device, device_map, offload_dir, max_memory)
    if model.training or any(getattr(model.config, key, None) for key in ("quarot_config", "flex_smooth_config", "quantization_config")):
        raise ValueError("MLP Capture requires an eval, untransformed, unquantized BF16 baseline")
    mappings = qwen38_mlp_mappings(model, layers)
    selected_layers = [mapping.layer for mapping in mappings]
    source_hashes = _source_hashes()
    identity_data = {
        "schema": 1,
        "kind": "qwen38-mlp-cd-capture",
        "model_path": str(model_path.resolve()),
        "model_sha256": cal_cache["model_sha256"],
        "model_files": cal_cache["model_files"],
        "capture_source": "prepared_dataset_direct" if direct_dataset else "p0_capture",
        "p0_calibration_sha256": p0_calibration_sha,
        "p0_validation_sha256": p0_validation_sha,
        "mapping_types": list(mapping_types),
        "fixed_position_manifest_sha256": fixed_position_sha,
        "fixed_position_manifest_path": str(Path(fixed_position_manifest).resolve()) if fixed_position_manifest is not None else None,
        "dataset_hashes": {"calibration": calibration_sha, "validation": validation_sha},
        "selection": selection,
        "validation_selection": validation_selection,
        "task_map_sha256": cal_task_map_sha,
        "sampling_seed": int(seed),
        "experiment_split_sha256": file_sha256(experiment_split) if experiment_split is not None else None,
        "experiment_split": experiment_split_manifest,
        "validation_cap": cap,
        "validation_prefix": validation_prefix,
        "layers": [mapping.metadata() for mapping in mappings],
        "source_hashes": source_hashes,
        "dtype": "torch.bfloat16",
        "device_map": device_map,
    }
    if max_seq_len is not None:
        identity_data.update(
            max_seq_len=max_seq_len,
            forward_sequence_policy="per_document_prefix_v1",
            source_calibration_prefix_samples=calibration_prefix_samples,
        )
    identity = object_hash(identity_data)
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "mlp_capture.json"
    progress_path = output / "progress.json"
    if manifest_path.exists():
        if not resume:
            raise FileExistsError(manifest_path)
        existing = read_json(manifest_path)
        checksum = existing.pop("manifest_sha256", None)
        if existing.get("identity") != identity or object_hash(existing) != checksum:
            raise ValueError("Existing completed MLP Capture has incompatible identity or checksum")
        for record in existing.get("layer_records", {}).values():
            path = output / record["file"]
            if not path.is_file() or file_sha256(path) != record["sha256"]:
                raise ValueError(f"Completed MLP Capture layer shard is missing/corrupt: {path}")
        existing["manifest_sha256"] = checksum
        return existing
    if not resume and any(output.iterdir()):
        raise ValueError(f"New MLP Capture output must be empty: {output}")

    if progress_path.exists():
        if not resume:
            raise FileExistsError(progress_path)
        progress = read_json(progress_path)
        if progress.get("identity") != identity:
            raise ValueError("Existing MLP Capture progress has incompatible model/data/source/config")
    else:
        progress = {"identity": identity, "completed": {"calibration": {}, "validation": {}}}
        atomic_json(progress_path, progress)

    weight_hashes = {mapping.key: _weight_hashes(model, mapping) for mapping in mappings}
    plan_by_layer = {mapping.layer: mapping for mapping in mappings}

    def run_split(split: str, records, sample_manifest, local_positions):
        if not (len(records) == len(sample_manifest) == len(local_positions)):
            raise ValueError(f"{split}: selected records, sample manifest and positions differ in length")
        for sample_index, (record, sample_info, local) in enumerate(zip(records, sample_manifest, local_positions)):
            sample_id, token_sha, ids, attention_mask = record
            if sample_id != sample_info["sample_id"] or len(local) != int(sample_info["length"]) or not local:
                raise ValueError(f"{split}: invalid selected-token identity/count for {sample_id}")
            task_type = sample_info["task_type"]
            source_split = sample_info.get("source_split", split)
            completed = progress["completed"][split].get(str(sample_index))
            if completed is not None:
                file_map = completed.get("files", {})
                valid = True
                for mapping in mappings:
                    path = _sample_file(output, split, mapping.layer, sample_index)
                    expected_sha = file_map.get(str(mapping.layer))
                    if not path.is_file() or file_sha256(path) != expected_sha:
                        valid = False
                        break
                    if not _sample_packet_valid(
                        path, split, mapping.layer, sample_index, sample_id,
                        source_hashes["mlp_capture.py"], mapping_types,
                    ):
                        valid = False
                        break
                if valid:
                    continue
                raise ValueError(f"Completed {split} sample {sample_index} has a missing/corrupt layer shard")

            # A sample is the durable unit. Remove any uncommitted partial layer
            # files before replaying it, then commit all layer shards before progress.
            for mapping in mappings:
                _sample_file(output, split, mapping.layer, sample_index).unlink(missing_ok=True)

            batch = {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
            }
            runner = QwenSequentialRunner(model, [batch], mappings, device)
            current: dict[int, dict[str, torch.Tensor]] = {mapping.layer: {} for mapping in mappings}
            calls: dict[tuple[int, str], int] = {}
            def selected_rows(value: torch.Tensor) -> torch.Tensor:
                if value.ndim != 3 or value.shape[0] != 1 or value.shape[1] != len(ids):
                    raise ValueError("Expected full unpadded [1, source_sequence, channels] MLP hook input")
                flat = value.detach().reshape(-1, value.shape[-1])
                index = torch.tensor(local, dtype=torch.long, device=flat.device)
                flat = flat.index_select(0, index)
                return flat.cpu().contiguous()

            handles = []
            for mapping in mappings:
                layer = mapping.layer
                if split == "calibration":
                    gate = model.get_submodule(mapping.gate_path)
                    up = model.get_submodule(mapping.up_path)
                    down = model.get_submodule(mapping.down_path)

                    def gate_hook(module, args, kwargs, layer=layer):
                        value = args[0] if args else kwargs.get("input")
                        current[layer]["c"] = selected_rows(value)
                        calls[(layer, "gate")] = calls.get((layer, "gate"), 0) + 1

                    def up_hook(module, args, kwargs, layer=layer):
                        value = args[0] if args else kwargs.get("input")
                        observed = selected_rows(value)
                        calls[(layer, "up")] = calls.get((layer, "up"), 0) + 1
                        if "c" not in current[layer] or not torch.equal(current[layer]["c"], observed):
                            raise ValueError(f"Layer {layer}: gate_proj/up_proj inputs are not identical")
                        if "D" not in mapping_types:
                            c_value = current[layer]["c"]
                            packet = {
                                "schema": 1,
                                "split": split,
                                "layer": layer,
                                "sample_index": sample_index,
                                "sample_id": sample_id,
                                "task_type": task_type,
                                "source_split": source_split,
                                "source_length": len(ids),
                                "selected_positions": local,
                                "source_hash": source_hashes["mlp_capture.py"],
                                "mapping_types": list(mapping_types),
                                "c": c_value,
                                "hashes": {"c": tensor_hash(c_value)},
                            }
                            atomic_torch_save(_sample_file(output, split, layer, sample_index), packet)
                            current[layer].clear()

                    def down_hook(module, args, kwargs, layer=layer, mapping=mapping):
                        value = args[0] if args else kwargs.get("input")
                        d_value = selected_rows(value)
                        calls[(layer, "down")] = calls.get((layer, "down"), 0) + 1
                        c_value = current[layer].get("c")
                        if "C" in mapping_types and c_value is None:
                            raise ValueError(f"Layer {layer}: missing C activation before down_proj")
                        if c_value is not None and c_value.shape[0] != d_value.shape[0]:
                            raise ValueError(f"Layer {layer}: C/D selected row counts differ")
                        packet = {
                            "schema": 1,
                            "split": split,
                            "layer": layer,
                            "sample_index": sample_index,
                            "sample_id": sample_id,
                            "task_type": task_type,
                            "source_split": source_split,
                            "source_length": len(ids),
                            "selected_positions": local,
                            "source_hash": source_hashes["mlp_capture.py"],
                            "mapping_types": list(mapping_types),
                            "d": d_value,
                            "hashes": {"d": tensor_hash(d_value)},
                        }
                        if c_value is not None:
                            packet["c"] = c_value
                            packet["hashes"]["c"] = tensor_hash(c_value)
                        atomic_torch_save(_sample_file(output, split, layer, sample_index), packet)
                        current[layer].clear()

                    if "C" in mapping_types:
                        handles.extend([gate.register_forward_pre_hook(gate_hook, with_kwargs=True),
                                        up.register_forward_pre_hook(up_hook, with_kwargs=True)])
                    if "D" in mapping_types:
                        handles.append(down.register_forward_pre_hook(down_hook, with_kwargs=True))
                else:
                    norm = model.get_submodule(mapping.norm_path)

                    def norm_pre_hook(module, args, kwargs, layer=layer):
                        value = args[0] if args else kwargs.get("input")
                        pre = selected_rows(value)
                        calls[(layer, "pre_norm")] = calls.get((layer, "pre_norm"), 0) + 1
                        packet = {
                            "schema": 1,
                            "split": split,
                            "layer": layer,
                            "sample_index": sample_index,
                            "sample_id": sample_id,
                            "task_type": task_type,
                            "source_split": source_split,
                            "source_length": len(ids),
                            "selected_positions": local,
                            "source_hash": source_hashes["mlp_capture.py"],
                            "pre_norm": pre,
                            "hashes": {"pre_norm": tensor_hash(pre)},
                        }
                        atomic_torch_save(_sample_file(output, split, layer, sample_index), packet)

                    handles.append(norm.register_forward_pre_hook(norm_pre_hook, with_kwargs=True))

            started = time.perf_counter()
            try:
                runner.run([batch], lambda _: None)
            finally:
                for handle in handles:
                    handle.remove()
            for mapping in mappings:
                expected_roles = (
                    (("gate", "up") if "C" in mapping_types else ()) + (("down",) if "D" in mapping_types else ())
                ) if split == "calibration" else ("pre_norm",)
                for role in expected_roles:
                    if calls.get((mapping.layer, role), 0) != 1:
                        raise ValueError(
                            f"Layer {mapping.layer}/{split}: expected one {role} hook, "
                            f"got {calls.get((mapping.layer, role), 0)}"
                        )
                path = _sample_file(output, split, mapping.layer, sample_index)
                if not path.is_file():
                    raise ValueError(f"Missing committed sample shard: {path}")
            files = {str(mapping.layer): file_sha256(_sample_file(output, split, mapping.layer, sample_index)) for mapping in mappings}
            progress["completed"][split][str(sample_index)] = {
                "sample_id": sample_id,
                "task_type": task_type,
                "source_split": source_split,
                "source_length": len(ids),
                "selected_rows": len(local),
                "selected_positions": local,
                "files": files,
                "seconds": time.perf_counter() - started,
            }
            atomic_json(progress_path, progress)
            print(
                f"MLP {split} sample {sample_index + 1}/{len(records)} "
                f"{sample_id} selected={len(local)}/{len(ids)} tokens committed",
                flush=True,
            )

    run_split("calibration", calibration_records, cal_samples, positions)
    run_split("validation", validation_records, validation_samples, validation_positions)

    # Aggregate one layer of selected rows at a time.
    layer_records = {}
    for mapping in mappings:
        c_chunks, d_chunks, val_chunks = [], [], []
        val_sample_manifest = []
        offset = 0
        for sample_index, sample in enumerate(cal_samples):
            packet = torch.load(_sample_file(output, "calibration", mapping.layer, sample_index), map_location="cpu", weights_only=True)
            if "C" in mapping_types:
                c_chunks.append(packet["c"])
            if "D" in mapping_types:
                d_chunks.append(packet["d"])
        for sample_index, sample in enumerate(validation_samples):
            packet = torch.load(_sample_file(output, "validation", mapping.layer, sample_index), map_location="cpu", weights_only=True)
            pre = packet["pre_norm"]
            if pre.shape != (int(sample["length"]), mapping.hidden_size) or pre.dtype != torch.bfloat16:
                raise ValueError(f"Layer {mapping.layer}: invalid selected Validation pre-Norm activation")
            if packet.get("task_type") != sample["task_type"] or packet.get("selected_positions") != sample["selected_positions"]:
                raise ValueError(f"Layer {mapping.layer}: Validation sample selection metadata mismatch")
            val_chunks.append(pre)
            if int(sample["offset"]) != offset:
                raise ValueError(f"Layer {mapping.layer}: Validation selected-row offsets are not contiguous")
            val_sample_manifest.append(dict(sample))
            offset += int(sample["length"])
        cal_c = torch.cat(c_chunks, dim=0).contiguous() if c_chunks else None
        cal_d = torch.cat(d_chunks, dim=0).contiguous() if "D" in mapping_types else None
        val_pre = torch.cat(val_chunks, dim=0).contiguous()
        if (cal_c is not None and cal_c.dtype != torch.bfloat16) or (cal_d is not None and cal_d.dtype != torch.bfloat16):
            raise ValueError(f"Layer {mapping.layer}: Calibration activations must be BF16")
        if (cal_c is not None and not torch.isfinite(cal_c).all()) or (cal_d is not None and not torch.isfinite(cal_d).all()) or not torch.isfinite(val_pre).all():
            raise ValueError(f"Layer {mapping.layer}: nonfinite captured MLP activations")
        cal_rows = selection["budget"]
        if val_pre.shape != (validation_selection["budget"], mapping.hidden_size):
            raise ValueError(f"Layer {mapping.layer}: Validation shape differs from the selected row budget")
        if cal_c is not None and cal_c.shape != (cal_rows, mapping.hidden_size):
            raise ValueError(f"Layer {mapping.layer}: C rows {tuple(cal_c.shape)} != ({cal_rows}, {mapping.hidden_size})")
        if cal_d is not None and cal_d.shape != (cal_rows, mapping.intermediate_size):
            raise ValueError(f"Layer {mapping.layer}: D rows {tuple(cal_d.shape)} != ({cal_rows}, {mapping.intermediate_size})")
        payload = {
            "schema": 1,
            "kind": "qwen38-mlp-cd-layer-capture",
            "mapping": mapping.metadata(),
            "mapping_types": list(mapping_types),
            "weight_hashes": weight_hashes[mapping.key],
            "validation_pre_norm": val_pre,
            "calibration_samples": cal_samples,
            "validation_samples": val_sample_manifest,
            "hashes": {
                "validation_pre_norm": tensor_hash(val_pre),
            },
        }
        if cal_c is not None:
            payload["calibration_c"] = cal_c
            payload["hashes"]["calibration_c"] = tensor_hash(cal_c)
        if cal_d is not None:
            payload["calibration_d"] = cal_d
            payload["hashes"]["calibration_d"] = tensor_hash(cal_d)
        target = output / "layers" / f"layer-{mapping.layer:02d}.pt"
        atomic_torch_save(target, payload)
        layer_records[str(mapping.layer)] = {
            "file": str(target.relative_to(output)),
            "sha256": file_sha256(target),
            "mapping": mapping.metadata(),
            "mapping_types": list(mapping_types),
            "weight_hashes": weight_hashes[mapping.key],
            "hashes": payload["hashes"],
            "calibration_rows": cal_rows,
            "validation_rows": len(val_pre),
        }
        del c_chunks, d_chunks, val_chunks, cal_c, cal_d, val_pre, payload
        print(f"Aggregated MLP layer {mapping.layer}", flush=True)

    manifest = dict(identity_data, identity=identity, layer_records=layer_records)
    manifest["manifest_sha256"] = object_hash(manifest)
    atomic_json(manifest_path, manifest)
    if not keep_samples:
        shutil.rmtree(output / "samples", ignore_errors=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p0-calibration-cache", type=Path)
    parser.add_argument("--p0-validation-cache", type=Path)
    parser.add_argument("--model-path", type=Path, help="Direct prepared-dataset mode; does not require a P0 capture cache")
    parser.add_argument("--mappings", nargs="+", choices=("C", "D"), default=("C", "D"))
    parser.add_argument("--fixed-position-manifest", type=Path,
                        help="Frozen per-window exact token positions for the C scale study")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--device-map", choices=("auto_offload", "auto"), default="auto_offload")
    parser.add_argument("--offload-dir", type=Path, help="Fresh dedicated directory; required for auto_offload")
    parser.add_argument("--max-memory", help="Optional JSON object passed to the HF loader")
    parser.add_argument("--calibration-tokens", type=int)
    parser.add_argument("--validation-tokens", type=int)
    parser.add_argument("--tokens", type=int, default=2048, help="Maximum rows per split; divided evenly across the four tasks and limited by the smallest task")
    parser.add_argument("--task-map", type=Path, help="Optional JSON sample_id-to-task_type mapping when prepared metadata is insufficient")
    parser.add_argument("--experiment-split", type=Path, help="Experiment-only Validation repartition manifest; borrows General/LongText docs into C/D Calibration")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic document/position sampling seed")
    caps = parser.add_mutually_exclusive_group()
    caps.add_argument("--max-seq-len", type=int, help="Forward at most this many prefix tokens per document in both splits")
    caps.add_argument("--validation-cap", type=int, help="Optional per-document prefix cap; omit to cover full documents")
    parser.add_argument("--layers", type=int, nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--keep-samples", action="store_true")
    args = parser.parse_args()
    if (args.p0_calibration_cache is None) != (args.p0_validation_cache is None):
        parser.error("provide both P0 cache paths, or neither")
    if args.p0_calibration_cache is None and args.model_path is None:
        parser.error("direct prepared-dataset mode requires --model-path")
    if args.p0_calibration_cache is not None and args.model_path is not None:
        parser.error("do not combine --model-path with P0 cache paths")
    if args.tokens < 4 or args.tokens % 4 or (args.validation_cap is not None and args.validation_cap < 1):
        parser.error("tokens must be positive and divisible by four; validation-cap must be positive when supplied")
    if args.device_map == "auto_offload" and args.offload_dir is None:
        parser.error("--offload-dir is required with --device-map auto_offload")
    if args.max_memory is not None:
        try:
            parsed = json.loads(args.max_memory)
            if not isinstance(parsed, dict):
                raise ValueError("expected a JSON object")
            args.max_memory = parsed
        except Exception as error:
            parser.error(f"--max-memory must be a JSON object: {error}")
    capture_mlp(
        args.p0_calibration_cache,
        args.p0_validation_cache,
        args.dataset_dir,
        args.output,
        device=args.device,
        device_map=args.device_map,
        offload_dir=args.offload_dir,
        max_memory=args.max_memory,
        tokens=args.tokens,
        calibration_tokens=args.calibration_tokens, validation_tokens=args.validation_tokens,
        validation_cap=args.validation_cap,
        max_seq_len=args.max_seq_len,
        layers=args.layers,
        task_map=args.task_map,
        seed=args.seed,
        experiment_split=args.experiment_split,
        resume=args.resume,
        keep_samples=args.keep_samples,
        model_path=args.model_path,
        mapping_types=tuple(args.mappings),
        fixed_position_manifest=args.fixed_position_manifest,
    )


if __name__ == "__main__":
    main()
