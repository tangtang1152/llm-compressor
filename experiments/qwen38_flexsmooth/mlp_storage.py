"""Durable storage, hashing and safetensors helpers for Qwen MLP C/D experiments."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import torch


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def tensor_hash(value: torch.Tensor) -> str:
    data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def atomic_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_torch_save(path: str | Path, value: Any) -> None:
    path = Path(path)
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
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def systematic_selection(samples: list[dict], budget: int) -> dict:
    ids: list[str] = []
    for sample in samples:
        if sample["offset"] != len(ids) or sample["length"] <= 0:
            raise ValueError("Invalid sample offsets in calibration cache")
        ids.extend(f"{sample['token_sha256']}:{i}" for i in range(sample["length"]))
    if not 0 < budget <= len(ids):
        raise ValueError(f"Invalid token budget {budget}/{len(ids)}")
    indices = [((2 * k + 1) * len(ids)) // (2 * budget) for k in range(budget)]
    selected_ids = [ids[i] for i in indices]
    return {
        "policy": "systematic_evenly_spaced_v1",
        "total_rows": len(ids),
        "budget": budget,
        "indices": indices,
        "indices_sha256": object_hash(indices),
        "ids": selected_ids,
        "ids_sha256": object_hash(selected_ids),
    }


def selected_local_positions(samples: list[dict], selected_indices: list[int]) -> list[list[int]]:
    result = []
    cursor = 0
    for sample in samples:
        start, end = sample["offset"], sample["offset"] + sample["length"]
        if start != cursor:
            raise ValueError("Sample offsets are not contiguous")
        result.append([index - start for index in selected_indices if start <= index < end])
        cursor = end
    return result


def checkpoint_hashes(model_dir: str | Path) -> dict[str, str]:
    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    files = {"config.json"}
    if index.is_file():
        files.add(index.name)
        weight_map = read_json(index).get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError(f"Invalid safetensors index: {index}")
        files.update(weight_map.values())
    else:
        files.add("model.safetensors")
    return {name: file_sha256(root / name) for name in sorted(files)}


def weight_map(model_dir: str | Path) -> tuple[dict[str, str], str | None]:
    from safetensors import safe_open

    root = Path(model_dir)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"Invalid safetensors weight map: {index}")
        return {str(k): str(v) for k, v in mapping.items()}, index.name
    single = root / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"No safetensors weights under {root}")
    with safe_open(single, framework="pt", device="cpu") as stream:
        return {key: single.name for key in stream.keys()}, None


def read_tensors(model_dir: str | Path, mapping: dict[str, str], keys: list[str]) -> dict[str, torch.Tensor]:
    from safetensors import safe_open

    root = Path(model_dir).resolve()
    missing = [key for key in keys if key not in mapping]
    if missing:
        raise KeyError(f"Missing checkpoint tensors: {missing[:12]}")
    by_shard: dict[str, list[str]] = {}
    for key in keys:
        by_shard.setdefault(mapping[key], []).append(key)
    result = {}
    for shard, shard_keys in by_shard.items():
        path = (root / shard).resolve()
        if root not in path.parents:
            raise ValueError(f"Unsafe safetensors shard path: {shard}")
        with safe_open(path, framework="pt", device="cpu") as stream:
            available = set(stream.keys())
            absent = [key for key in shard_keys if key not in available]
            if absent:
                raise ValueError(f"Index/shard mismatch in {shard}: {absent[:8]}")
            for key in shard_keys:
                result[key] = stream.get_tensor(key)
    return result
