"""Unpadded Qwen captures, stored as CPU tensor bytes per layer and split."""

import hashlib
import json
import math
from collections.abc import Mapping
from pathlib import Path

import torch

SPLITS = ("calibration", "validation")
DTYPES = {str(dtype): dtype for dtype in (torch.bfloat16, torch.float16, torch.float32)}


def file_sha256(path):
    with Path(path).open("rb") as stream:
        hasher = hashlib.sha256()
        for block in iter(lambda: stream.read(1024**2), b""):
            hasher.update(block)
        return hasher.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tensor_hash(value):
    data = value.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).hexdigest()


def checkpoint_hashes(path):
    root = Path(path)
    index = root / "model.safetensors.index.json"
    files = {"config.json"}
    if index.exists():
        files.add(index.name)
        files.update(json.loads(index.read_text())["weight_map"].values())
    else:
        files.add("model.safetensors")
    return {name: file_sha256(root / name) for name in sorted(files)}


def prepared_splits(root, split_names=SPLITS, *, include_masks=False):
    """Consume the original pre-tokenized split manifests without retokenizing."""
    root = Path(root)
    splits, hashes = [], {}
    seen_ids, seen_tokens = set(), set()
    for split in split_names:
        path = root / "processed" / f"{split}.jsonl"
        hashes[split] = file_sha256(path)
        records = []
        for line in path.read_text().splitlines():
            row = json.loads(line)
            record = json.loads((root / row["tokenized_file"]).read_text())
            (ids,) = record["input_ids"]
            (mask,) = record["attention_mask"]
            sample = row["sample_id"]
            encoded_ids = json.dumps(ids, separators=(",", ":")).encode()
            token_hash = hashlib.sha256(encoded_ids).hexdigest()
            if (
                not ids
                or any(type(i) is not int or i < 0 for i in ids)
                or mask != [1] * len(ids)
                or sample != record["sample_id"]
                or len(ids) != row["num_tokens"]
                or len(ids) != record["num_tokens"]
                or token_hash != row["input_ids_sha256"]
            ):
                raise ValueError(f"Invalid prepared token record: {sample}")
            if sample in seen_ids or token_hash in seen_tokens:
                raise ValueError(f"Duplicate prepared sample: {sample}")
            seen_ids.add(sample)
            seen_tokens.add(token_hash)
            record = (sample, token_hash, ids)
            records.append((*record, mask) if include_masks else record)
        if not records:
            raise ValueError(f"Empty {split} split")
        splits.append(records)
    return splits, hashes


def shard_path(root, source, key):
    parts = source.split(".")
    if (
        len(parts) != 5
        or parts[:3] != ["model", "language_model", "layers"]
        or not parts[3].isdecimal()
        or parts[4] != "input_layernorm"
        or key not in ("weight", *SPLITS)
    ):
        raise ValueError(f"Invalid layer shard: {source}/{key}")
    return root / "layers" / parts[3] / f"{key}.bin"


class ShardWriter:
    def __init__(self, output, samples):
        self.output = Path(output)
        (self.output.parent / "layers").mkdir(exist_ok=False)
        self.samples = samples
        self.groups = {}
        self.written = {}

    def weight(self, mapping, weight, group):
        path = shard_path(self.output.parent, mapping.source, "weight")
        path.parent.mkdir()
        with path.open("xb") as stream:
            stream.write(memoryview(weight.view(torch.uint8).numpy()))
        self.groups[mapping.source] = dict(
            group, dtype=str(weight.dtype), width=weight.shape[1],
            hashes={"weight": tensor_hash(weight)},
            sample_sha256={split: [] for split in self.samples},
        )

    def activation(self, source, split, index, tensor):
        samples = self.samples[split]
        key = (source, split)
        group = self.groups[source]
        if (
            index != self.written.get(key, 0)
            or tensor.shape != (samples[index]["length"], group["width"])
            or str(tensor.dtype) != group["dtype"]
            or not torch.isfinite(tensor).all()
        ):
            raise ValueError(f"Unexpected {source}/{split} activation for sample {index}")
        with shard_path(self.output.parent, source, split).open("ab") as stream:
            data = memoryview(tensor.contiguous().view(torch.uint8).numpy())
            stream.write(data)
            group["sample_sha256"][split].append(hashlib.sha256(data).hexdigest())
        self.written[key] = index + 1

    def finish(self, metadata):
        for source, group in self.groups.items():
            for split in self.samples:
                if self.written.get((source, split)) != len(self.samples[split]):
                    raise ValueError(f"Incomplete shard: {source}/{split}")
                path = shard_path(self.output.parent, source, split)
                group["hashes"][split] = file_sha256(path)
        cache = dict(metadata, schema=2, samples=self.samples, groups=self.groups)
        pending = self.output.with_suffix(".pending")
        pending.write_text(json.dumps(cache, indent=2))
        pending.replace(self.output)
        return cache


class _Layer(dict):
    def __init__(self, root, source, info, lengths):
        super().__init__(info)
        self.root, self.source, self.lengths = root, source, lengths

    def __missing__(self, key):
        path = shard_path(self.root, self.source, key)
        rows = sum(self["consumer_rows"]) if key == "weight" else self.lengths[key]
        shape = (rows, self["width"])
        dtype = DTYPES[self["dtype"]]
        if (
            path.stat().st_size != math.prod(shape) * dtype.itemsize
            or file_sha256(path) != self["hashes"][key]
        ):
            raise ValueError(f"Invalid size or tensor hash: {path}")
        value = torch.from_file(str(path), size=math.prod(shape), dtype=dtype).view(shape)
        self[key] = value
        return value


class LayerShards(Mapping):
    """A group is mapped on demand and is owned only by the current caller."""

    def __init__(self, root, cache):
        if (
            object_hash(cache["model_files"]) != cache["model_sha256"]
            or object_hash(cache["dataset_hashes"]) != cache["data_sha256"]
        ):
            raise ValueError("Model or dataset fingerprint mismatch")
        self.root, self.groups = root, cache["groups"]
        self.lengths = {}
        seen = set()
        sample_ids = set()
        for split in cache["dataset_hashes"]:
            offset = 0
            for sample in cache["samples"][split]:
                if (
                    sample["length"] <= 0
                    or sample["offset"] != offset
                    or sample["token_sha256"] in seen
                    or sample["sample_id"] in sample_ids
                ):
                    raise ValueError(f"Invalid {split} sample boundaries or duplicate")
                seen.add(sample["token_sha256"])
                sample_ids.add(sample["sample_id"])
                offset += sample["length"]
            if not offset:
                raise ValueError(f"Empty {split} split")
            self.lengths[split] = offset

    def __len__(self):
        return len(self.groups)

    def __iter__(self):
        return iter(self.groups)

    def __getitem__(self, source):
        return _Layer(self.root, source, self.groups[source], self.lengths)
