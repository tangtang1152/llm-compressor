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


def file_sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def capture_source_hashes():
    """Fingerprint every Qwen-specific and shared capture dependency."""
    experiment_dir = Path(__file__).parent
    shared_dir = experiment_dir.parent / "flexsmooth_proxy"
    mapping_dir = Path(qwen35_mapping.__file__).parent
    source_paths = {
        "capture.py": experiment_dir / "capture.py",
        "offload.py": experiment_dir / "offload.py",
        "manifest.py": experiment_dir / "manifest.py",
        "run.py": experiment_dir / "run.py",
        "qwen35.py": Path(qwen35_mapping.__file__),
        "mappings.py": mapping_dir / "mappings.py",
        "shared_capture.py": shared_dir / "capture.py",
        "shared_offload.py": shared_dir / "offload.py",
    }
    return {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in source_paths.items()
    }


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
):
    if tokens < 1 or context < 1:
        raise ValueError("Positive tokens/context required")
    if model.training or any(
        getattr(model.config, key, None)
        for key in ("quarot_config", "flex_smooth_config", "quantization_config")
    ):
        raise ValueError(
            "Capture requires an eval, untransformed, unquantized baseline"
        )

    if len(splits) != 2:
        raise ValueError("Exactly calibration and validation splits are required")
    manifest = resolved_manifest(model)
    plan = qwen35_full_attention_qkv_mappings(model, layers)
    if len(plan) != len({mapping.source for mapping in plan}):
        raise ValueError("Duplicate Qwen mapping source")
    if set(record[1] for record in splits[0]) & set(record[1] for record in splits[1]):
        raise ValueError("Calibration/validation document overlap")

    prepared = []
    for records in splits:
        batches, identities = [], []
        for _, key, ids in records:
            remaining = tokens - len(identities)
            if not remaining:
                break
            ids = ids[: min(context, remaining)]
            if not ids:
                continue
            input_ids = torch.tensor([ids], dtype=torch.long)
            batches.append(
                dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
            )
            identities.extend(f"{key}:{position}" for position in range(len(ids)))
        if len(identities) != tokens:
            raise ValueError(
                f"Insufficient independent split tokens: {len(identities)}/{tokens}"
            )
        prepared.append((batches, identities))
    if len(prepared) != 2:
        raise ValueError("Exactly calibration and validation splits are required")

    groups = {}
    for mapping in plan:
        weights = []
        for name in mapping.consumers:
            module = model.get_submodule(name)
            with align_module_device(module):
                weights.append(module.weight.detach().cpu().clone())
        if len({weight.dtype for weight in weights}) != 1:
            raise ValueError(f"{mapping.source}: Q/K/V weight dtypes differ")
        groups[mapping.source] = dict(
            consumers=list(mapping.consumers),
            consumer_rows=[len(weight) for weight in weights],
            source_weight_offset=mapping.source_weight_offset,
            weight=torch.cat(weights),
        )

    sync(device)
    start = time.perf_counter()
    execution = []
    for split, (batches, identities) in zip(("calibration", "validation"), prepared):
        collected = {mapping.source: [] for mapping in plan}
        first_inputs = {}
        seen = set()
        runner = None
        if sequential:
            from .offload import QwenSequentialRunner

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

            return receive

        try:
            for mapping in plan:
                for consumer in mapping.consumers:
                    handles.append(
                        model.get_submodule(consumer).register_forward_pre_hook(
                            hook(mapping.source, consumer), with_kwargs=True
                        )
                    )
            if runner:
                runner.run(batches, before_batch)
            else:
                for index, batch in enumerate(batches):
                    before_batch(index)
                    model(
                        **{key: value.to(device) for key, value in batch.items()},
                        use_cache=False,
                    )

            for mapping in plan:
                for batch_index in range(len(batches)):
                    for consumer in mapping.consumers:
                        if (mapping.source, consumer, batch_index) not in seen:
                            raise ValueError(
                                f"Missing Qwen consumer input: {mapping.source} -> "
                                f"{consumer}, batch={batch_index}"
                            )
                    collected[mapping.source].append(
                        first_inputs[(mapping.source, batch_index)]
                    )
        finally:
            for handle in handles:
                handle.remove()

        for mapping in plan:
            group = groups[mapping.source]
            group[split] = torch.cat(collected[mapping.source]).to(
                group["weight"].dtype
            )
            group[split + "_ids"] = identities

    sync(device)
    cache = dict(
        schema=1,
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
    validate_cache(cache)
    for group in groups.values():
        group["hashes"] = {
            key: digest(group[key]) for key in ("weight", "calibration", "validation")
        }
    torch.save(cache, output)
    return cache
