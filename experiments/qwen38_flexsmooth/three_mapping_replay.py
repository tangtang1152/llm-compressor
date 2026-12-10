"""Native per-layer search, block replay and paired Ascend timing."""
import copy
import json
import statistics
import time
from collections import Counter
from functools import partial
from types import SimpleNamespace

import torch

from experiments.flexsmooth_proxy.core import qdq
from . import block_forward_core as core
from . import ov_block_forward as ov
from .block_mapping import load_attention
from .mlp_block_forward import _load_qwen_modules
from .mlp_block_forward_core import build_variant_weights, quantized_mlp_forward, assert_fp32_equivalence
from .mlp_storage import atomic_json, atomic_torch_save, file_sha256, object_hash, weight_map
from .ov_mapping import _resolve_mapping
from .ov_search import search_layer
from .search import QwenObjective
from .three_mapping_capture import ATTENTION, immutable, load_packet, packet_path

ARMS = ("W-only", "W+A")
DEV = "npu:0"


def describe(values):
    t = torch.tensor(values, dtype=torch.float64)
    return dict(mean=statistics.mean(values), std=statistics.pstdev(values),
                median=statistics.median(values), p10=t.quantile(.1).item(), p90=t.quantile(.9).item())


def benchmark(calls, timer):
    for _ in range(10):
        for call in calls:
            call()
    samples = []
    for i in range(30):
        pair = {"empty": timer(lambda: None)}
        for j in ((0, 1) if i % 2 == 0 else (1, 0)):
            pair[ARMS[j]] = timer(calls[j])
        samples.append(pair)
    summary = {}
    for name in samples[0]["empty"]:
        metrics = {k: [row[k][name] for row in samples] for k in (*ARMS, "empty")}
        a, b, e = (metrics[k] for k in (*ARMS, "empty"))
        delta = [y-x for x, y in zip(a, b)]
        item = {k: describe(v) for k, v in metrics.items()}
        item["delta_ms"] = describe(delta)
        item["delta_percent"] = describe([100*d/x for d,x in zip(delta,a)]) if min(a)>0 else None
        item["adjusted_ms"] = None
        if (max(e) < min(min(a), min(b)) and max(e) < abs(statistics.median(delta))
                and statistics.pstdev(e) < .1 * statistics.mean(e)):
            item["adjusted_ms"] = {k: describe([x-y for x,y in zip(metrics[k],e)]) for k in ARMS}
        summary[name] = item
    return dict(raw_pairs=samples, summary=summary, warmup=10, repeats=30)


def npu_timer(fn):
    begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
    torch.npu.synchronize()
    start = time.perf_counter_ns()
    begin.record()
    fn()
    end.record()
    wait = time.perf_counter_ns()
    torch.npu.synchronize()
    done = time.perf_counter_ns()
    return dict(device=(begin.elapsed_time(end)), wall=(done-start)/1e6, synchronize=(done-wait)/1e6)


def scores(ref, out):
    ref = ref.detach().cpu().double()
    err = (out.detach().cpu().double()-ref).square().sum().item()
    energy = ref.square().sum().item()
    if not (0 <= err < float("inf") and 0 < energy < float("inf")):
        raise ValueError("Invalid block metric")
    return dict(error=err, energy=energy, nrmse=(err/energy)**.5)


def attention_layer(model, layer):
    return load_attention(model, f"model.language_model.layers.{layer}.input_layernorm", DEV)


def mlp_layer(model, layer):
    return _load_qwen_modules(model, layer, weight_map(model)[0], DEV)[:4]


def read_rows(root, selection, identity, layer, split):
    for i, window in enumerate(selection[split]["windows"]):
        path = packet_path(root, layer, split, i)
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["layer"], meta["split"], meta["window"]) != (layer,split,i):
            raise ValueError(f"Capture order differs: {path}")
        yield window, load_packet(path, identity)


def groups(layer):
    return ("A", "B", "D") if layer in ATTENTION else ("D",)


def search(root, selection, identity, model, layer, group, proxy=None, output_root=None):
    if proxy is None:
        proxy = "MXFP4" if group == "D" else "MXFP8"
    if proxy not in ("MXFP4", "MXFP8"):
        raise ValueError(f"Unsupported attention proxy: {proxy}")
    result_root = root if output_root is None else output_root
    path = result_root/group/"search"/f"layer-{layer:02}.pt"
    if path.with_suffix(".json").exists():
        load_packet(path, identity)
        return
    chunks = {}
    needed = {"A": ("qkv",), "B": ("qkv","ov"), "D": ("d",)}[group]
    for row, values in read_rows(root, selection, identity, layer, "calibration"):
        for key in needed:
            x = values[key]
            if x.shape[0] != row["count"]:
                raise ValueError("Calibration order/count mismatch")
            chunks.setdefault(key, []).append(x)
    xs = {key: torch.cat(parts) for key,parts in chunks.items()}
    if any(x.shape[0] != 16384 for x in xs.values()):
        raise ValueError("Incomplete Calibration")
    if group == "D":
        weights = mlp_layer(model, layer)[3]["down_weight"].cpu()
    else:
        att, language = attention_layer(model, layer)
        if group == "A":
            weights = torch.cat([getattr(att,k).weight.detach().cpu() for k in core.QKV])
    if group == "B":
        mapping = _resolve_mapping(layer, language.config, att)
        payload = dict(calibration=xs["ov"], v_input=xs["qkv"], o_weight=att.o_proj.weight.cpu(),
                       v_weight=att.v_proj.weight.cpu(), v_bias=None if att.v_proj.bias is None else att.v_proj.bias.cpu())
        results = search_layer(mapping, payload, capture_sha=identity, checkpoint_root=path.parent,
                               source_hashes={"identity":identity}, search_config={"tokens":16384},
                               device=DEV, batch=128, rows=256, cache_mib=2048, activation_cache=True,
                               strategies=("B",), proxies=(proxy,), objectives=("W-only", "W+A"), resume=True)
    else:
        obj = QwenObjective(xs[needed[0]], weights, DEV, 128, 256, cache_on=True, cache_mib=2048)
        results = {arm: obj.search(proxy, arm=="W+A") for arm in ARMS}
        if group == "A" and proxy == "MXFP4":
            results = {f"{proxy}/{arm}": run for arm, run in results.items()}
    if any(len(run["candidates"]) != 42 for run in results.values()):
        raise ValueError("Incomplete Search grid")
    atomic_torch_save(path, results)
    atomic_json(path.with_suffix(".json"), dict(identity=identity, sha256=file_sha256(path)))


def _attention_proxy_runs(group, runs):
    """Resolve the single proxy represented by an isolated attention Search packet."""
    if group == "A":
        if set(runs) == set(ARMS):
            return "MXFP8", runs  # legacy joint-study packet
        proxies = {key.split("/", 1)[0] for key in runs}
        if len(proxies) != 1 or not proxies.issubset({"MXFP4", "MXFP8"}):
            raise ValueError(f"Invalid QKV Search proxy keys: {sorted(runs)}")
        proxy = proxies.pop()
        arms = {arm: runs[f"{proxy}/{arm}"] for arm in ARMS}
        return proxy, arms
    if group == "B":
        proxies = {key.split("/")[2] for key in runs
                   if key.startswith("B/") and len(key.split("/")) == 4}
        if len(proxies) != 1 or not proxies.issubset({"MXFP4", "MXFP8"}):
            raise ValueError(f"Invalid V/O Search proxy keys: {sorted(runs)}")
        return proxies.pop(), runs
    raise ValueError(f"Not an attention mapping: {group}")


def evaluators(model, layer, group, runs):
    if group == "D":
        mlp, norm, nw, weights = mlp_layer(model, layer)
        variants = {a: build_variant_weights(weights, nw, None, runs[a]["scale"] if a in runs else None,
                                             qdq, device=DEV) for a in ("NoSmooth", *ARMS)}
        def prepare(packet, gate):
            x = packet["d"].to(DEV)
            if gate:
                for run in runs.values():
                    assert_fp32_equivalence(mlp,norm,x,weights,norm.weight.detach(),None,run["scale"])
            return mlp(norm(x)), {a:partial(quantized_mlp_forward,mlp,norm,x,*v,qdq) for a,v in variants.items()}
        return {"up-down":prepare}
    att, lang = attention_layer(model,layer)
    def context(x):
        return core.build_native_position_context(lang,x.to(DEV).unsqueeze(0))
    if group == "A":
        base = core.snapshot_attention_weights(att)
        variants = {}
        proxy, arm_runs = _attention_proxy_runs("A", runs)
        for mode in core.build_block_modes():
            if mode.proxy != proxy:
                continue
            arm = mode.objective or "NoSmooth"
            scale = arm_runs[arm]["scale"].cpu().to(torch.bfloat16) if mode.smooth else torch.ones(base["q_proj"].shape[1],dtype=torch.bfloat16)
            v = {key: qdq((w*scale if key in core.QKV and mode.smooth else w).to(DEV),proxy) for key,w in base.items()}
            variants[arm] = (mode,scale,v)
        def prepare(packet, gate):
            x = packet["qkv"]
            ctx = context(x)
            return core.bf16_block_reference(att,x,*ctx,DEV), {
                a:partial(core.quantized_block_forward,att,x,*v,*ctx,qdq,DEV) for a,v in variants.items()}
        return {"qkv":prepare}

    proxy, _ = _attention_proxy_runs("B", runs)
    mapping = _resolve_mapping(layer,lang.config,att)
    att32 = copy.deepcopy(att).float()
    lang32 = SimpleNamespace(config=lang.config,rotary_emb=copy.deepcopy(lang.rotary_emb).float())
    def setup(scope):
        variants, gates = {}, {}
        for a in ("NoSmooth",*ARMS):
            run = None if a == "NoSmooth" else runs[f"B/{scope}/{proxy}/{a}"]
            so = run["output_scale"] if run else torch.ones(mapping.query_width)
            sv = run["value_scale"] if run else torch.ones(att.v_proj.out_features)
            variants[a] = ov._build_quantized_weights(att,mapping,so,sv,proxy,DEV)
            if run:
                gates[a] = ov._build_transformed_weights(att32,mapping,so,sv,DEV,torch.float32)
        def prepare(packet, gate):
            x = packet["qkv"]
            ctx = context(x)
            if gate:
                z = x.float()
                ctx32 = core.build_native_position_context(lang32,z.to(DEV).unsqueeze(0))
                ref = core.bf16_block_reference(att32,z,*ctx32,DEV)
                for v in gates.values():
                    if scores(ref,ov._fp32_ov_forward(att32,z,ctx32,v,DEV))["nrmse"] > ov.FP32_EQUIVALENCE_NRMSE_TOLERANCE:
                        raise ValueError("OV FP32 transform equivalence failed")
            return core.bf16_block_reference(att,x,*ctx,DEV), {
                a:partial(ov._quantized_ov_forward,att,x,ctx,v,proxy,DEV,Counter()) for a,v in variants.items()}
        return prepare
    return {s:setup(s) for s in ("o-only","v-plus-o")}


def evaluate(root, selection, identity, model, layer, group, stage, card, output_root=None):
    result_root = root if output_root is None else output_root
    result = result_root/group/stage/f"layer-{layer:02}.json"
    if result.exists():
        if json.loads(result.read_text())["identity"] != identity:
            raise ValueError("Result provenance mismatch")
        return
    runs = load_packet(result_root/group/"search"/f"layer-{layer:02}.pt",identity)
    scopes = evaluators(model,layer,group,runs)
    rows = []
    measured = set()
    for i,(window,packet) in enumerate(read_rows(root,selection,identity,layer,"validation")):
        task = window["task_type"]
        if stage=="performance" and task in measured:
            continue
        measured.add(task)
        for scope,prepare in scopes.items():
            ref, calls = prepare(packet, i<2 and stage=="block_forward")
            common = dict(scope=scope,task=task,sample=window["sample_id"],document=window["parent_document_id"],
                          count=window["count"])
            if stage=="performance":
                rows.append(dict(**common,shape=list(ref.shape),card=card,dtype=str(ref.dtype),
                                 timing=benchmark([calls[a] for a in ARMS],npu_timer)))
                # Both Search objectives deploy activation QDQ. B/D scales
                # are folded offline. A replays the real X/S preparation.
                rows[-1]["extra_activation_operations_WA_vs_Wonly"] = 0
                if group == "A":
                    x = packet["qkv"]
                    proxy, arm_runs = _attention_proxy_runs("A", runs)
                    modes = {m.objective:m for m in core.build_block_modes() if m.proxy==proxy and m.smooth}
                    prep = [partial(core.prepare_qkv_activation,x,modes[a],arm_runs[a]["scale"],qdq,DEV) for a in ARMS]
                    rows[-1]["activation_preparation"] = benchmark(prep,npu_timer)
            else:
                indices = torch.tensor(window["positions"], device=DEV)
                for arm,call in calls.items():
                    y = call()
                    r = ref
                    if group!="D":
                        r,y = [t.index_select(1,indices) for t in (ref,y)]
                    if r.reshape(-1,r.shape[-1]).shape[0]!=window["count"]:
                        raise ValueError("Validation rows differ")
                    rows.append(dict(**common,arm=arm,**scores(r,y)))
        if stage=="performance" and len(measured)==4:
            break
    atomic_json(result,dict(identity=identity,selection_sha256=object_hash(selection),rows=rows))
