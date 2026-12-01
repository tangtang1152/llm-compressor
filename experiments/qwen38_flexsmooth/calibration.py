"""Verified sample checkpoints for the calibration-only layer shard writer."""

import hashlib
import json
import os
import platform
from importlib.metadata import version
from pathlib import Path

import torch

from .storage import DTYPES, ShardWriter, file_sha256, object_hash, shard_path, tensor_hash


def atomic_text(path, text):
    pending = path.with_name(path.name + ".pending")
    with pending.open("w") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(path)


def save_json(path, value):
    atomic_text(path, json.dumps(value, indent=2) + "\n")


def runtime(device):
    return dict(device=str(device), visible_devices=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                python=platform.python_version(),
                packages={p: version(p) for p in ("torch", "transformers", "compressed-tensors", "torch-npu")
                          if p != "torch-npu" or str(device).startswith("npu")})


class CalibrationWriter(ShardWriter):
    def __init__(self, output, samples, identity, resume):
        self.output = Path(output)
        self.samples, self.groups, self.written = samples, {}, {}
        self.progress = self.output.parent / "progress.json"
        self.identity = object_hash(identity)
        if resume and self.progress.exists():
            previous = json.loads(self.progress.read_text())
            if previous["identity"] != self.identity:
                raise ValueError("Checkpoint data, model, source, or runtime differs")
            self.history = previous["completed"]
        else:
            self.history = []
            self.publish()
        (self.output.parent / "layers").mkdir(exist_ok=True)

    def publish(self):
        save_json(self.progress, dict(identity=self.identity, completed=self.history))

    def weight(self, mapping, weight, group):
        source = mapping.source
        weight_path = shard_path(self.output.parent, source, "weight")
        weight_path.parent.mkdir(exist_ok=True)
        digest = tensor_hash(weight)
        if not self.history:
            # Interrupted initialization may leave an unpublished partial weight.
            pending = weight_path.with_suffix(".pending")
            with pending.open("wb") as stream:
                stream.write(memoryview(weight.contiguous().view(torch.uint8).numpy()))
                stream.flush()
                os.fsync(stream.fileno())
            pending.replace(weight_path)
        if file_sha256(weight_path) != digest:
            raise ValueError(f"Weight checksum mismatch: {weight_path}")
        hashes = []
        info = dict(group, dtype=str(weight.dtype), width=weight.shape[1],
                    hashes={"weight": digest}, sample_sha256={"calibration": hashes})
        self.groups[source] = info
        path = shard_path(self.output.parent, source, "calibration")
        if self.history and not path.exists():
            raise ValueError(f"Missing committed shard: {path}")
        if path.exists():
            with path.open("r+b") as stream:
                for index, step in enumerate(self.history):
                    expected = step["sha256"][source]
                    self.verify_sample(stream, index, info, expected)
                    hashes.append(expected)
                # Discard only the suffix beyond the verified, committed samples.
                stream.truncate(stream.tell())
        if self.history:
            self.written[(source, "calibration")] = len(self.history)

    def verify_sample(self, stream, index, info, expected):
        sample = self.samples["calibration"][index]
        size = sample["length"] * info["width"] * DTYPES[info["dtype"]].itemsize
        data = stream.read(size)
        if len(data) != size or hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Activation checksum mismatch: {stream.name}, {sample['sample_id']}")

    def commit(self, index, memory, seconds, subgraphs):
        sample = self.samples["calibration"][index]
        hashes = {}
        for source, info in self.groups.items():
            if self.written.get((source, "calibration")) != index + 1:
                raise ValueError(f"Incomplete sample {index}: {source}")
            hashes[source] = info["sample_sha256"]["calibration"][index]
            path = shard_path(self.output.parent, source, "calibration")
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
                stream.seek(sample["offset"] * info["width"] * DTYPES[info["dtype"]].itemsize)
                self.verify_sample(stream, index, info, hashes[source])
        step = dict(**sample, memory=memory, seconds=seconds, subgraphs=subgraphs, sha256=hashes)
        self.history.append(step)
        self.publish()
        print(f"COMMITTED {index + 1}/{len(self.samples['calibration'])} "
              f"{sample['sample_id']} tokens={sample['length']} "
              f"peak_allocated_bytes={memory.get('device_peak_allocated_bytes')} "
              f"peak_reserved_bytes={memory.get('device_peak_reserved_bytes')}", flush=True)


def write_report(output, dataset_dir, cache):
    samples = cache["samples"]["calibration"]
    rows = {r["sample_id"]: r for r in map(json.loads, (dataset_dir / "processed/calibration.jsonl").read_text().splitlines())}
    save_json(output / "sample_manifest.json", [
        dict(**sample, input_record={k: v for k, v in rows[sample["sample_id"]].items() if k != "rendered_text"})
        for sample in samples
    ])
    steps = json.loads((output / "progress.json").read_text())["completed"]
    report = dict(status="complete", runtime=runtime(cache["execution_device"]), model=cache["model_path"],
                  samples=len(samples), tokens=sum(s["length"] for s in samples), layers=len(cache["groups"]),
                  first_sample=steps[0], forward_and_capture_seconds=sum(s["seconds"] for s in steps),
                  max_allocated_bytes=max(s["memory"].get("device_peak_allocated_bytes", 0) for s in steps),
                  max_reserved_bytes=max(s["memory"].get("device_peak_reserved_bytes", 0) for s in steps))
    save_json(output / "run_report.json", report)
    files = {name: file_sha256(output / name) for name in (
        "cache.json", "manifest.json", "sample_manifest.json", "progress.json", "run_report.json")}
    for source, group in cache["groups"].items():
        for key, digest in group["hashes"].items():
            files[str(shard_path(output, source, key).relative_to(output))] = digest
    atomic_text(output / "SHA256SUMS", "".join(f"{digest}  {path}\n" for path, digest in sorted(files.items())))
