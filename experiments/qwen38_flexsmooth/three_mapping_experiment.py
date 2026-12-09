"""Joint A/B/D revalidation on frozen 16K Calibration and 4K Validation."""
import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import torch

from .mlp_storage import atomic_json, checkpoint_hashes, file_sha256, object_hash
from .three_mapping_capture import ATTENTION, MLP, capture, check_layers, immutable, select
from .three_mapping_replay import evaluate, groups, search

STAGES = ("capture", "search", "block_forward", "performance")


def report(root, layers):
    totals = defaultdict(lambda:[0.,0.,0])
    for layer in layers:
        for group in groups(layer):
            path = root/group/"block_forward"/f"layer-{layer:02}.json"
            result = json.loads(path.read_text())
            for row in result["rows"]:
                base = (group,row["scope"],row["arm"])
                for field,key in (("document",row["document"]), ("task",row["task"]),("layer",layer),("pooled","all")):
                    values = totals[(*base,field,key)]
                    for i,k in enumerate(("error","energy","count")):
                        values[i] += row[k]
    path = root/("summary.csv" if tuple(layers)==MLP else "smoke_summary.csv")
    temp = path.with_suffix(".tmp")
    with temp.open("w") as f:
        w = csv.writer(f)
        w.writerow(("mapping","scope","arm","group_by","key","tokens_across_layers","squared_error","energy","nrmse"))
        for key,(error,energy,count) in totals.items():
            w.writerow((*key,count,error,energy,(error/energy)**.5))
    temp.replace(path)


def performance_report(root, layers):
    path = root/("performance.csv" if tuple(layers)==MLP else "smoke_performance.csv")
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        w = csv.writer(stream)
        w.writerow(("mapping","layer","scope","task","window","shape","physical_card","region",
                    "clock","series","mean","std","median","p10","p90"))
        for layer in layers:
            for group in groups(layer):
                data = json.loads((root/group/"performance"/f"layer-{layer:02}.json").read_text())
                for r in data["rows"]:
                    for region in ("timing", "activation_preparation"):
                        if region not in r:
                            continue
                        for clock, metrics in r[region]["summary"].items():
                            for series, stats in metrics.items():
                                if stats is None:
                                    continue
                                series_items = stats.items() if series=="adjusted_ms" else [(series,stats)]
                                for label, values in series_items:
                                    w.writerow((group,layer,r["scope"],r["task"],r["sample"],r["shape"],r["card"],
                                                region,clock,series+"_"+label if series=="adjusted_ms" else label,
                                                *(values[k] for k in ("mean","std","median","p10","p90"))))
    temp.replace(path)


def parallel(root, layers, devices, stage):
    procs = []
    for i,card in enumerate(devices):
        assigned = layers[i::len(devices)]
        if not assigned:
            continue
        log = root/"logs"/f"{stage}-npu-{card}.log"
        log.parent.mkdir(exist_ok=True)
        cmd = [sys.executable, "-m", "experiments.qwen38_flexsmooth.three_mapping_experiment",
               "--output",str(root),"--worker",stage,"--layers",*map(str,assigned)]
        with log.open("a") as stream:
            proc = subprocess.Popen(cmd,env={**os.environ,"ASCEND_RT_VISIBLE_DEVICES":str(card)},
                                    stdout=stream,stderr=subprocess.STDOUT)
        print(f"{stage} card={card} layers={assigned} pid={proc.pid}",flush=True)
        procs.append((proc,log))
    failed = [str(log) for proc,log in procs if proc.wait()]
    if failed:
        raise RuntimeError(f"{stage} workers failed: {failed}")


def pipeline(root, layers, stages, capture_fn, parallel_fn, devices):
    for stage in stages:
        print(f"Starting {stage}, layers={layers}",flush=True)
        if stage=="capture":
            capture_fn(layers)
        else:
            parallel_fn(root,layers,devices,stage)


@torch.inference_mode()
def worker(args):
    root = args.output
    run = json.loads((root/"run_manifest.json").read_text())
    selection = json.loads((root/"selection.json").read_text())
    sha = object_hash(selection)
    identity = object_hash(run)
    if sha != run["selection_sha256"]:
        raise ValueError("Frozen selection changed")
    torch.npu.set_device(0)
    for layer in args.layers:
        captured = json.loads((root/"capture"/f"layer-{layer:02}"/"manifest.json").read_text())
        if (captured["identity"] != identity or captured["selection_sha256"] != sha or captured["layer"]!=layer
                or (layer in ATTENTION and captured["layer_type"]!="full_attention")):
            raise ValueError("Incompatible layer manifest")
        for group in groups(layer):
            immutable(root/group/"manifest.json",dict(identity=identity,selection_sha256=sha,
                                                      layers=list(MLP if group=="D" else ATTENTION)))
            params = (root,selection,identity,Path(run["model"]),layer,group)
            if args.worker=="search":
                search(*params)
            else:
                evaluate(*params,args.worker,os.environ["ASCEND_RT_VISIBLE_DEVICES"])
            print(f"{args.worker} {group} layer {layer} complete",flush=True)


def run(args):
    root = args.output
    if len(set(args.devices))!=len(args.devices) or any(x not in range(8) for x in args.devices):
        raise ValueError("Expected unique physical NPU IDs in [0,7]")
    if root.exists() and any(root.iterdir()) and not args.resume:
        raise FileExistsError("Use --resume on an existing run")
    root.mkdir(parents=True,exist_ok=True)
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads((args.model/"config.json").read_text())["text_config"]
        check_layers(config["layer_types"])
        selection, inputs = select(args.dataset)
        here = Path(__file__).parent
        sources = {p.name:file_sha256(p) for p in here.glob("*.py") if not p.name.startswith("test_")}
        for p in (here.parent/"flexsmooth_proxy").glob("*.py"):
            if not p.name.startswith("test_"):
                sources["proxy/"+p.name] = file_sha256(p)
        model_files = checkpoint_hashes(args.model)
        manifest = dict(model=str(args.model.resolve()),model_files=model_files,selection_sha256=object_hash(selection),
                        code=sources, layers=list(MLP), attention_layers=list(ATTENTION),
                        validation_parent=file_sha256(args.validation_parent/"mlp_capture.json") if args.validation_parent else None)
        immutable(root/"selection.json",selection)
        immutable(root/"run_manifest.json",manifest)
        if args.stage=="preflight":
            return
        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(args.devices[0])
        def collect(layers):
            capture(root,args.model,selection,inputs,layers,object_hash(manifest),args.validation_parent)
        for group in ("A", "B", "D"):
            immutable(root/group/"manifest.json",
                      dict(identity=object_hash(manifest), selection_sha256=object_hash(selection),
                           layers=list(MLP if group=="D" else ATTENTION)))
        stages = [args.stage] if args.stage else STAGES
        batches = [(3,)] if args.smoke else ([(3,), tuple(x for x in MLP if x!=3)] if not args.stage else [MLP])
        for layers in batches:
            pipeline(root,layers,stages,collect,parallel,args.devices)
            if layers==(3,) and "block_forward" in stages:
                report(root,layers)
            if layers==(3,) and "performance" in stages:
                performance_report(root,layers)
        if not args.smoke and "block_forward" in stages:
            report(root,MLP)
        if not args.smoke and "performance" in stages:
            performance_report(root,MLP)
        print("Completed requested stages",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path)
    p.add_argument("--model",type=Path)
    p.add_argument("--validation-parent",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--devices",type=int,nargs="+",default=[0])
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--resume",action="store_true")
    modes = p.add_mutually_exclusive_group()
    for name in ("preflight",*STAGES):
        modes.add_argument("--only-"+name.replace("_","-"),dest="stage",action="store_const",const=name)
    p.add_argument("--worker",choices=STAGES[1:],help=argparse.SUPPRESS)
    p.add_argument("--layers",type=int,nargs="+",help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        worker(args)
    else:
        if not args.model or not args.dataset:
            p.error("--model and --dataset are required")
        run(args)


if __name__=="__main__":
    main()
