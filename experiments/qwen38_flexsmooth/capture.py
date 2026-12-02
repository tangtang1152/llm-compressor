"""Capture real Qwen3.8 full-attention QKV inputs and weights for MXFP search."""

import hashlib
import time
from pathlib import Path

import torch
from compressed_tensors.offload import align_module_device

from llmcompressor.modifiers.transform.flex_smooth import qwen35 as qwen35_mapping
from llmcompressor.modifiers.transform.flex_smooth.qwen35 import (
    qwen35_full_attention_qkv_mappings,
)

from experiments.flexsmooth_proxy.capture import split_records as split_proxy_records
from experiments.flexsmooth_proxy.core import (
    digest,
    memory,
    provenance,
    sync,
    validate_cache,
)
from .manifest import resolved_manifest
from .storage import SPLITS, ShardWriter, checkpoint_hashes, file_sha256, object_hash


class _CaptureTokenizer:
    """Keep the shared document splitter's token-ID contract on Transformers 5."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def apply_chat_template(self, *args, **kwargs):
        return self.tokenizer.apply_chat_template(*args, return_dict=False, **kwargs)


def split_records(path, tokenizer, seed=42):
    return split_proxy_records(path, _CaptureTokenizer(tokenizer), seed)


def capture_source_hashes():
    """Fingerprint every Qwen-specific and shared capture dependency."""
    experiment_dir = Path(__file__).parent
    shared_dir = experiment_dir.parent / "flexsmooth_proxy"
    mapping_dir = Path(qwen35_mapping.__file__).parent
    source_paths = {
        "capture.py": experiment_dir / "capture.py",
        "calibration.py": experiment_dir / "calibration.py",
        "storage.py": experiment_dir / "storage.py",
        "offload.py": experiment_dir / "offload.py",
        "manifest.py": experiment_dir / "manifest.py",
        "run.py": experiment_dir / "run.py",
        "validation_prefix.py": experiment_dir / "validation_prefix.py",
        "qwen35.py": Path(qwen35_mapping.__file__),
        "mappings.py": mapping_dir / "mappings.py",
        "shared_capture.py": shared_dir / "capture.py",
        "shared_offload.py": shared_dir / "offload.py",
    }
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in source_paths.items()
    }


class _PreflightWriter:
    """Exercise the usual projection hooks and release each activation without publishing shards."""

    def weight(self, mapping, weight, group):
        pass

    def activation(self, source, split, index, tensor):
        if tensor.dtype != torch.bfloat16 or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid preflight activation at {source}")


@torch.no_grad()
def capture(
    model,
    splits,
    output,
    layers=None,
    tokens=2048,
    context=2048,
    device="cpu",
    model_path="",
    data_path=None,
    seed=42,
    sequential=False,
    loading=None,
    dataset_hashes=None,
    calibration_only=False,
    resume=False,
    validation_only=False,
    validation_prefix=None,
    preflight=False,
):
    sharded = Path(output).suffix == ".json"
    if not sharded and (tokens < 1 or context < 1):
        raise ValueError("Positive tokens/context required")
    if model.training or any(
        getattr(model.config, key, None)
        for key in ("quarot_config", "flex_smooth_config", "quantization_config")
    ):
        raise ValueError(
            "Capture requires an eval, untransformed, unquantized baseline"
        )

    split_names = ("calibration",) if calibration_only else SPLITS
    if validation_only:
        if calibration_only or not sharded or not sequential or resume or layers is not None:
            raise ValueError("Validation-only requires a fresh full sequential sharded capture")
        split_names = ("validation",)
    if calibration_only and not (sharded and sequential):
        raise ValueError("Calibration-only requires prepared data and sequential capture")
    if len(splits) != len(split_names):
        raise ValueError("Unexpected number of input splits")
    if (preflight or validation_prefix is not None) and not validation_only:
        raise ValueError("Validation prefix and preflight require validation-only capture")
    manifest = resolved_manifest(model)
    plan = qwen35_full_attention_qkv_mappings(model, layers)
    if validation_only and len(plan) != 16:
        raise ValueError("Expected 16 validation QKV mappings")
    if len(plan) != len({mapping.source for mapping in plan}):
        raise ValueError("Duplicate Qwen mapping source")
    if len(splits) == 2 and set(record[1] for record in splits[0]) & set(record[1] for record in splits[1]):
        raise ValueError("Calibration/validation document overlap")

    prepared, samples = [], {}
    for split, records in zip(split_names, splits):
        batches, identities = [], []
        samples[split] = []
        offset = 0
        for record in records:
            sample_id, key, ids = record[:3]
            if not sharded:
                ids = ids[: min(context, tokens - offset)]
            if not ids:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long)
            mask = torch.tensor([record[3]], dtype=torch.long) if calibration_only else torch.ones_like(input_ids)
            batches.append(dict(input_ids=input_ids, attention_mask=mask))
            if sharded:
                samples[split].append(dict(
                    sample_id=sample_id, token_sha256=key, offset=offset, length=len(ids)
                ))
            else:
                identities.extend(f"{key}:{position}" for position in range(len(ids)))
            offset += len(ids)
            if not sharded and offset == tokens:
                break
        if not batches or (not sharded and offset != tokens):
            raise ValueError(f"Insufficient independent split tokens: {offset}/{tokens}")
        prepared.append((batches, identities))

    writer = None
    if sharded:
        if not dataset_hashes or set(dataset_hashes) != set(split_names):
            raise ValueError("Sharded captures require the selected dataset hashes")
        model_files = None if preflight else checkpoint_hashes(model_path)
        if preflight:
            writer = _PreflightWriter()
        elif calibration_only:
            from .calibration import CalibrationWriter, runtime
            identity = dict(model_files=model_files, dataset_hashes=dataset_hashes,
                            sources=capture_source_hashes(), samples=samples,
                            layers=[m.source for m in plan], runtime=runtime(device),
                            loading={k: v for k, v in (loading or {}).items() if k != "offload_folder"},
                            seed=seed)
            writer = CalibrationWriter(output, samples, identity, resume)
        else:
            writer = ShardWriter(output, samples)
    groups = {}
    for mapping in plan:
        weights = []
        for name in mapping.consumers:
            module = model.get_submodule(name)
            with align_module_device(module):
                weights.append(module.weight.detach().cpu().clone())
        if validation_only and any(weight.dtype != torch.bfloat16 for weight in weights):
            raise ValueError("Validation-only capture requires BF16 weights")
        if len({weight.dtype for weight in weights}) != 1:
            raise ValueError(f"{mapping.source}: Q/K/V weight dtypes differ")
        group = dict(
            consumers=list(mapping.consumers),
            consumer_rows=[len(weight) for weight in weights],
            source_weight_offset=mapping.source_weight_offset,
        )
        weight = torch.cat(weights)
        if not torch.isfinite(weight).all():
            raise ValueError(f"{mapping.source}: nonfinite QKV weights")
        if writer:
            writer.weight(mapping, weight, group)
        else:
            groups[mapping.source] = dict(group, weight=weight)
        del weight, weights

    sync(device)
    start = time.perf_counter()
    execution = []
    consumers = {mapping.source: mapping.consumers for mapping in plan}
    for split, (batches, identities) in zip(split_names, prepared):
        collected = {mapping.source: [] for mapping in plan}
        first_inputs = {}
        seen = set()
        runner = None
        if sequential:
            from .offload import QwenSequentialRunner

            if not writer:
                runner = QwenSequentialRunner(model, batches, plan, device)
        execution.append(
            dict(split=split, subgraphs=len(runner.subgraphs) if runner else None)
        )
        current = [0]
        current_batch = [0]
        handles = []

        def before_batch(index):
            current_batch[0] = index
            current[0] = batches[index]["input_ids"].shape[1]

        def hook(source, consumer):
            def receive(module, args, kwargs):
                value = args[0] if args else kwargs.get("input")
                if not isinstance(value, torch.Tensor):
                    raise ValueError(f"{consumer}: missing tensor input")
                if (
                    value.ndim != 3
                    or value.shape[0] != 1
                    or value.shape[1] != current[0]
                ):
                    raise ValueError(f"{consumer}: expected one unpadded prefill")
                identity = (source, consumer, current_batch[0])
                if identity in seen:
                    raise ValueError(
                        f"Duplicate Qwen projection input capture: {identity}"
                    )
                seen.add(identity)
                key = (source, current_batch[0])
                tensor = value.detach().reshape(-1, value.shape[-1]).cpu()
                if key not in first_inputs:
                    first_inputs[key] = tensor.clone()
                elif not torch.equal(first_inputs[key], tensor):
                    raise ValueError(
                        f"{source}: Q/K/V consumers do not share identical "
                        "input tensors"
                    )

                if writer and all(
                    (source, name, current_batch[0]) in seen for name in consumers[source]
                ):
                    writer.activation(source, split, current_batch[0], first_inputs.pop(key))

            return receive

        try:
            for mapping in plan:
                for consumer in mapping.consumers:
                    handles.append(
                        model.get_submodule(consumer).register_forward_pre_hook(
                            hook(mapping.source, consumer), with_kwargs=True
                        )
                    )
            if sequential and writer:
                initial = len(writer.history) if calibration_only else 0
                for index in range(initial, len(batches)):
                    batch = batches[index]
                    if calibration_only:
                        sample_start = time.perf_counter()
                        if torch.device(device).type == "npu":
                            torch.npu.reset_peak_memory_stats(device)
                    runner = QwenSequentialRunner(model, [batch], plan, device)
                    runner.run([batch], lambda _, index=index: before_batch(index))
                    execution[-1]["subgraphs"] = len(runner.subgraphs)
                    if calibration_only:
                        sync(device)
                        writer.commit(index, memory(device), time.perf_counter() - sample_start, len(runner.subgraphs))
                if calibration_only:
                    execution[-1]["subgraphs"] = writer.history[-1]["subgraphs"]
            elif runner:
                runner.run(batches, before_batch)
            else:
                for index, batch in enumerate(batches):
                    before_batch(index)
                    model(
                        **{key: value.to(device) for key, value in batch.items()},
                        use_cache=False,
                    )

            for mapping in plan:
                for batch_index in range(initial if calibration_only else 0, len(batches)):
                    for consumer in mapping.consumers:
                        if (mapping.source, consumer, batch_index) not in seen:
                            raise ValueError(
                                f"Missing Qwen consumer input: {mapping.source} -> "
                                f"{consumer}, batch={batch_index}"
                            )
                    if not writer:
                        collected[mapping.source].append(first_inputs[(mapping.source, batch_index)])
        finally:
            for handle in handles:
                handle.remove()

        if writer:
            continue
        for mapping in plan:
            group = groups[mapping.source]
            group[split] = torch.cat(collected[mapping.source]).to(
                group["weight"].dtype
            )
            group[split + "_ids"] = identities

    sync(device)
    if preflight:
        return dict(execution=execution, mappings=len(plan), sample=samples["validation"][0],
                    memory=memory(device), forward_seconds=time.perf_counter()-start)
    cache = dict(
        schema=1,
        execution_device=str(device),
        capture_backend="sequential" if sequential else "direct",
        execution=execution,
        loading=loading,
        capture_source_sha256=capture_source_hashes(),
        kind="real",
        groups=groups,
        seed=seed,
        model_path=str(model_path),
        data_sha256=file_sha256(data_path) if data_path is not None else None,
        capture_seconds=time.perf_counter() - start,
        memory=memory(device),
        provenance=provenance(),
        experiment_manifest=manifest,
    )
    if writer:
        cache.update(dataset_hashes=dataset_hashes, data_sha256=object_hash(dataset_hashes),
                     model_files=model_files, model_sha256=object_hash(model_files))
        if validation_prefix is not None:
            cache["validation_prefix"] = validation_prefix
        return writer.finish(cache)
    validate_cache(cache)
    for group in groups.values():
        group["hashes"] = {
            key: digest(group[key]) for key in ("weight", "calibration", "validation")
        }
    torch.save(cache, output)
    return cache
