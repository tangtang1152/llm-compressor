"""Shared frozen selection and window-local BF16 capture for the joint study."""
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from .mlp_capture import _load_model
from .mlp_fixed_positions import TASK_TYPES
from .mlp_mapping import qwen38_mlp_mappings
from .mlp_storage import atomic_json, atomic_torch_save, file_sha256, object_hash
from .storage import prepared_splits

ATTENTION = (3, 11, 19, 27, 35, 43, 51, 59)
MLP = tuple(sorted((*ATTENTION, 0, 2, 14, 32, 33)))


def check_layers(types, attention=ATTENTION, mlp=MLP):
    if len(types) != 64 or any(types[i] != "full_attention" for i in attention):
        raise ValueError("QKV and OV require actual full-attention decoder layers")
    if any(not 0 <= i < len(types) for i in mlp):
        raise ValueError("Invalid MLP layer")


def select(dataset):
    splits, prepared = prepared_splits(dataset, include_masks=True)
    fixed = json.loads((dataset / "fixed_position_manifest.json").read_text())
    digest = fixed.pop("manifest_sha256")
    if object_hash(fixed) != digest or fixed["prepared_sha256"] != prepared or fixed["seed"] != 42:
        raise ValueError("Frozen manifest or prepared files differ")
    selection = {"seed": 42, "scheme": "B", "fixed_position_manifest_sha256": digest}
    inputs = {}
    for split, records, tier, quota in zip(("calibration", "validation"), splits,
                                           ("medium", "small"), (4096, 1024)):
        table = {r["sample_id"]: r for r in fixed["splits"][split]["samples"]}
        if len(table) != len(records):
            raise ValueError("Window count mismatch")
        rows = []
        counts = Counter()
        inputs[split] = records
        for name, token_hash, ids, mask in records:
            src = table[name]
            positions = src[tier + "_positions"]
            if (not positions or positions != sorted(set(positions)) or positions[0] < 0
                    or positions[-1] >= len(ids) or len(ids) != src["window_length"]
                    or token_hash != src["window_token_sha256"]
                    or src[tier + "_global_positions"] != [src["window_start"] + i for i in positions]):
                raise ValueError(f"Invalid position selection for {name}")
            row = {k: src[k] for k in ("sample_id", "parent_document_id", "parent_token_sha256",
                                       "window_token_sha256", "window_start", "window_end",
                                       "window_index", "task_type")}
            rows.append(dict(row, positions=positions, count=len(positions)))
            counts[row["task_type"]] += len(positions)
        if counts != {t: quota for t in TASK_TYPES}:
            raise ValueError(f"Unexpected {split} task counts {counts}")
        selection[split] = dict(windows=rows, counts=dict(counts))
    return selection, inputs


def immutable(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Provenance mismatch: {path}")
    else:
        atomic_json(path, value)


def packet_path(root, layer, split, index):
    return root / "capture" / f"layer-{layer:02}" / split / f"{index:04}.pt"


def load_packet(path, identity):
    meta = json.loads(path.with_suffix(".json").read_text())
    if meta["identity"] != identity or file_sha256(path) != meta["sha256"]:
        raise ValueError(f"Incompatible capture packet {path}")
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.inference_mode()
def capture(root, model_path, selection, inputs, layers, identity, reuse=None):
    from .offload import QwenSequentialRunner
    device = "npu:0"
    selection_sha = object_hash(selection)
    model = None
    reused = {}
    for split in ("calibration", "validation"):
        if split == "validation" and reuse:
            from .mlp_search import _load_capture
            from .mlp_block_forward import _load_layer_capture
            parent, _ = _load_capture(reuse)
            identity_doc = json.loads((root/"run_manifest.json").read_text())
            if (parent["model_files"] != identity_doc["model_files"]
                    or parent["fixed_position_manifest_sha256"] != selection["fixed_position_manifest_sha256"]):
                raise ValueError("Incompatible reusable validation capture")
            for layer in set(layers).intersection(map(int,parent["layer_records"])):
                packet = _load_layer_capture(reuse,parent,layer)
                samples = packet["validation_samples"]
                xs = packet["validation_pre_norm"]
                offset = 0
                rows = []
                for source, window in zip(samples, selection[split]["windows"], strict=True):
                    positions = window["positions"]
                    if (source["selected_positions"] != positions or source["sample_id"] != window["sample_id"]
                            or source["token_sha256"] != window["window_token_sha256"] or source["offset"] != offset
                            or source["length"] != len(positions)):
                        raise ValueError("Reusable Validation rows differ")
                    rows.append(xs.narrow(0, offset, len(positions)))
                    offset += len(positions)
                if offset != len(xs):
                    raise ValueError("Invalid reusable tensor shape")
                reused[layer] = rows
        for index, (sample, record) in enumerate(zip(selection[split]["windows"], inputs[split], strict=True)):
            pending = []
            for layer in layers:
                path = packet_path(root, layer, split, index)
                if path.with_suffix(".json").exists():
                    load_packet(path, identity)
                else:
                    pending.append(layer)
            if not pending:
                continue
            if model is None:
                scratch = Path(tempfile.mkdtemp(prefix="three-mapping-offload-", dir=root))
                model = _load_model(model_path, device, "auto_offload", scratch / "weights", {"cpu": 107374182400})
            mappings = qwen38_mlp_mappings(model, pending)
            check_layers(model.config.text_config.layer_types)
            _, _, ids, mask = record
            batch = {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}
            runner = QwenSequentialRunner(model, [batch], mappings, device)
            values = {layer: {} for layer in pending}
            handles = []

            def install(path, layer, key, full=False):
                def hook(module, args):
                    x = args[0].detach()
                    if x.shape[:2] != (1, len(ids)) or x.dtype != torch.bfloat16 or key in values[layer]:
                        raise ValueError(f"Unexpected {path} capture")
                    x = x[0] if full else x[0].index_select(0, torch.tensor(sample["positions"], device=x.device))
                    values[layer][key] = x.cpu().contiguous()
                handles.append(model.get_submodule(path).register_forward_pre_hook(hook))

            try:
                for m in mappings:
                    if split == "validation" and m.layer in reused:
                        values[m.layer]["d"] = reused[m.layer][index].clone()
                    else:
                        install(m.down_path if split == "calibration" else m.norm_path, m.layer, "d")
                    if m.layer in ATTENTION:
                        prefix = m.mlp_path.rsplit(".", 1)[0] + ".self_attn."
                        install(prefix + "v_proj", m.layer, "qkv", split == "validation")
                        if split == "calibration":
                            install(prefix + "o_proj", m.layer, "ov")
                runner.run([batch], lambda _: None)
            finally:
                for handle in handles:
                    handle.remove()
            for layer in pending:
                expected = {"d"}
                if layer in ATTENTION:
                    expected.add("qkv")
                    if split == "calibration":
                        expected.add("ov")
                if set(values[layer]) != expected:
                    raise ValueError(f"Missing capture hook for layer {layer}")
                path = packet_path(root, layer, split, index)
                atomic_torch_save(path, values[layer])
                atomic_json(path.with_suffix(".json"), dict(identity=identity, selection_sha256=selection_sha, schema=2, layer=layer, split=split, window=index, sha256=file_sha256(path)))
            print(f"{split} {index+1}/{len(inputs[split])} {sample['sample_id']}", flush=True)
    for layer in layers:
        immutable(root / "capture" / f"layer-{layer:02}" / "manifest.json",
                  dict(layer=layer, layer_type=model.config.text_config.layer_types[layer] if model else
                       json.loads((model_path/"config.json").read_text())["text_config"]["layer_types"][layer],
                       identity=identity, selection_sha256=object_hash(selection)))
