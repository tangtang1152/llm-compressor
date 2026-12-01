"""Derive a mapping-local, immutable search/evaluation view from verified rows."""
from itertools import chain

import torch

from experiments.flexsmooth_proxy.core import validate_cache
from .storage import file_sha256, object_hash, tensor_hash


def select_rows(ids, budget):
    n = len(ids)
    if not 0 < budget <= n or len(set(ids)) != n:
        raise ValueError(f"Invalid row identities or token budget: {budget}/{n}")
    indices = [((2*k+1)*n)//(2*budget) for k in range(budget)]
    selected = [ids[i] for i in indices]
    return dict(total=n, budget=budget, indices=indices, indices_sha256=object_hash(indices),
                ids=selected, ids_sha256=object_hash(selected))


def split_ids(samples):
    ids = []
    for sample in samples:
        if sample["offset"] != len(ids) or sample["length"] <= 0:
            raise ValueError("Ambiguous source row boundaries")
        ids.extend(f"{sample['token_sha256']}:{i}" for i in range(sample["length"]))
    return ids


def selection(cache, path, budget, layers, calibration_only):
    groups = cache["groups"]
    splits = ["calibration"] if calibration_only else ["calibration", "validation"]
    names = list(groups)
    if layers is not None:
        names = [f"model.language_model.layers.{i}.input_layernorm" for i in layers]
    if not names or len(names) != len(set(names)) or any(name not in groups for name in names):
        raise ValueError("Invalid or duplicate mapping selection")
    selected = {}
    for split in splits:
        if cache["schema"] == 2:
            if split not in cache["samples"]:
                raise ValueError(f"Missing captured {split} activation shards; cannot derive the requested view")
            ids = split_ids(cache["samples"][split])
        else:
            ids = groups[names[0]][split+"_ids"]
        selected[split] = select_rows(ids, budget)
    all_ids = list(chain.from_iterable(s["ids"] for s in selected.values()))
    if len(set(all_ids)) != len(all_ids):
        raise ValueError("Overlapping split identities")
    result = dict(policy="systematic_evenly_spaced_v1", capture_sha256=file_sha256(path),
                  splits=selected, mappings=names,
                  shard_hashes={n:groups[n]["hashes"] for n in names})
    return dict(result, selection_sha256=object_hash(result))


def mapping_view(cache, selection, name):
    group = cache["groups"][name]
    weight = group["weight"]
    view = {key:group[key] for key in ("consumer_rows","consumers","source_weight_offset")}
    base = name.rsplit(".", 1)[0]
    if (group["consumers"] != [f"{base}.self_attn.{k}_proj" for k in "qkv"]
        or sum(group["consumer_rows"]) != len(weight) or len(group["consumer_rows"]) != 3
        or weight.ndim != 2 or weight.shape[1] % 32 or not torch.isfinite(weight).all()
        or tensor_hash(weight) != group["hashes"]["weight"]):
        raise ValueError(f"{name}: invalid weight or consumer layout")
    view["weight"] = weight
    for split, spec in selection["splits"].items():
        full = group[split]
        if cache["schema"] == 2:
            samples = cache["samples"][split]
            ids = split_ids(samples)
            for sample, expected in zip(samples, group["sample_sha256"][split], strict=True):
                if tensor_hash(full.narrow(0,sample["offset"],sample["length"])) != expected:
                    raise ValueError(f"{name}: sample bytes do not match {sample['sample_id']}")
        else:
            ids = group[split+"_ids"]
            if tensor_hash(full) != group["hashes"][split]:
                raise ValueError(f"{name}: source hash mismatch")
        chosen = [ids[i] for i in spec["indices"]]
        if (chosen != spec["ids"] or full.shape != (spec["total"], weight.shape[1])
            or full.dtype != weight.dtype or len(ids) != len(full)):
            raise ValueError(f"{name}: inconsistent identities, dtype or shape")
        view[split] = full.index_select(0, torch.tensor(spec["indices"]))
        if not torch.isfinite(view[split]).all():
            raise ValueError(f"{name}: non-finite selected rows")
        view[split+"_ids"] = chosen
    if "validation" in view:
        validate_cache(dict(schema=1,groups={name:view}))
    view["hashes"] = {k:tensor_hash(view[k]) for k in ("weight", *selection["splits"])}
    return view
