"""Durable stage boundaries around the production coordinate-search callback."""
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import memory, sync
from experiments.flexsmooth_proxy.run import clean
from llmcompressor.modifiers.transform.flex_smooth.search import _search_candidates
from .storage import file_sha256, object_hash, tensor_hash

GRID = [round(i / 20, 2) for i in range(21)]


def publish(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as f:
        tmp = Path(f.name)
        try:
            if path.suffix == ".pt":
                torch.save(value, f)
            else:
                f.write(json.dumps(clean(value), indent=2, allow_nan=False).encode())
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def seal(path, data):
    data = clean(data)
    publish(path, dict(data, record_sha256=object_hash(data)))


def read_record(path, task, status):
    data = json.loads(path.read_text())
    checksum = data.pop("record_sha256")
    if (object_hash(data) != checksum or data["task"] != task or data["status"] != status):
        raise ValueError(f"Invalid or incompatible checkpoint: {path}")
    return data


def arm_path(root, task):
    return root / "tasks" / task["mapping"] / task["proxy"] / task["objective"]


def completed(root, task):
    directory = arm_path(root, task)
    path = directory / "result.json"
    if not path.exists():
        return None
    data = read_record(path, task, "complete")
    payload = directory / "result.pt"
    if file_sha256(payload) != data["result_sha256"]:
        raise ValueError(f"Damaged result payload: {payload}")
    run = torch.load(payload, weights_only=True, map_location="cpu")
    if (len(run["candidates"]) != 42 or run["proxy"] != task["proxy"]
        or run["objective"] != task["objective"] or tensor_hash(run["scale"]) != data["scale_sha256"]):
        raise ValueError(f"Invalid arm result: {payload}")
    return run


def staged_search(obj, root, task):
    saved = completed(root, task)
    if saved is not None:
        return saved
    directory = arm_path(root, task)
    alpha_path = directory / "alpha.json"
    prefix = []
    if alpha_path.exists():
        state = read_record(alpha_path, task, "alpha_complete")
        for a, row in zip(GRID, state["alpha_candidates"], strict=True):
            if (row["alpha"], row["beta"], row["stage"]) != (a, 1.0-a, "alpha"):
                raise ValueError(f"Invalid alpha grid: {alpha_path}")
            prefix.append(dict(row, loss=math.inf if row["loss"] is None else row["loss"]))
    proxy, activation = task["proxy"], task["objective"] == "W+A"
    records = []
    started = time.perf_counter()

    def assess(a, b):
        index = len(records)
        if index < len(prefix):
            row = prefix[index]
        else:
            sync(obj.device)
            start = time.perf_counter()
            loss = obj.assess(obj.amax.pow(a) * obj.wmax.pow(-b), proxy, activation)["nrmse"]
            sync(obj.device)
            row = dict(stage="alpha" if index < 21 else "beta", alpha=a, beta=b,
                       loss=loss, seconds=time.perf_counter()-start)
        records.append(row)
        if len(records) == 21 and not prefix:
            finite = [r for r in records if math.isfinite(r["loss"])]
            best = min(reversed(finite), key=lambda r: r["loss"], default=None)
            seal(alpha_path, dict(status="alpha_complete", task=task, alpha_candidates=records,
                                  best_alpha=best["alpha"] if best else 0.0,
                                  best_loss=best["loss"] if best else None,
                                  alpha_stage_seconds=sum(r["seconds"] for r in records)))
        return row["loss"]

    result = _search_candidates(assess)
    elapsed = time.perf_counter()-started + sum(r["seconds"] for r in prefix)
    scale = obj.applied_scale(result.alpha, result.beta)
    if not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError("Invalid applied scale")
    run = dict(proxy=proxy, objective=task["objective"], alpha=result.alpha, beta=result.beta,
               loss=result.loss, scale=scale, candidates=records, search_seconds=elapsed,
               candidate_mean_seconds=sum(r["seconds"] for r in records)/42,
               selected_raw_loss=obj.assess(obj.amax.pow(result.alpha)*obj.wmax.pow(-result.beta),
                                            proxy, activation)["nrmse"],
               applied_calibration_loss=obj.assess(scale, proxy, activation)["nrmse"],
               boundary=result.alpha in (0, 1) or result.beta in (0, 1), memory=memory(obj.device))
    publish(directory/"result.pt", run)
    seal(directory/"result.json", dict(status="complete", task=task,
         result_sha256=file_sha256(directory/"result.pt"), scale_sha256=tensor_hash(scale),
         **{k:v for k,v in run.items() if k != "scale"}))
    return run
