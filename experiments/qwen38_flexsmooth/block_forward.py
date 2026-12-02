"""Local Full Attention evaluation of frozen QKV scales on complete document prefixes."""
import argparse
import csv
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch

from experiments.flexsmooth_proxy.core import provenance
from . import block_forward_core as core
from .block_mapping import mapping_result
from .block_replay import replay
from .evaluate_validation import check_search, validation_selection
from .parallel_search import read
from .run import load_capture
from .storage import checkpoint_hashes, file_sha256, object_hash, prepared_splits, tensor_hash
from .validation_prefix import prefix_view

CAPS = (12288, 10240, 8192, 6144, 4096, 2048)
HEADROOM = 16 * 2**30


def publish(path, value, *, replace=False):
    path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
            if replace:
                os.replace(tmp, path)
            else:
                os.link(tmp, path)
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink(missing_ok=True)


@contextmanager
def lock(path):
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def sources():
    folder = Path(__file__).parent
    names = ["block_forward", "block_forward_core", "block_mapping", "block_replay", "offload",
             "storage", "validation_prefix", "evaluate_validation", "source_compat", "run", "capture"]
    return {n:file_sha256(folder/(n+".py")) for n in names}


def inputs(root):
    data = read(root / "inputs.json")
    cache = load_capture(Path(data["validation"]))
    search = torch.load(data["search"], mmap=True, weights_only=True, map_location="cpu")
    return data, cache, search


def prepare(args):
    root = args.output
    if root.exists() and any(root.iterdir()):
        raise ValueError("Prepare requires an empty output directory")
    cfg = {k:str(getattr(args,k).resolve()) for k in ("validation","calibration","search","dataset")}
    val, cal = [load_capture(Path(cfg[k])) for k in ("validation","calibration")]
    search = torch.load(args.search, mmap=True, weights_only=True, map_location="cpu")
    parent = args.search.parent
    from experiments.flexsmooth_proxy.run import clean
    if clean(search) != read(parent/"search.json"):
        raise ValueError("Frozen Search PT/JSON mismatch")
    check_search(cal, file_sha256(args.calibration), search, read(parent/"run_manifest.json"),
                 read(parent/"selection_manifest.json"))
    validation_selection(cal, val, args.dataset)
    if checkpoint_hashes(val["model_path"]) != val["model_files"]:
        raise ValueError("Model checkpoint changed")
    protected = [args.validation,args.calibration,args.search,parent/"search.json",parent/"run_manifest.json",
                 parent/"selection_manifest.json"]
    for index in (args.validation,args.calibration):
        protected.extend(sorted((index.parent/"layers").rglob("*.bin")))
    cfg.update(hashes={str(p.resolve()):file_sha256(p) for p in protected},
               sources=sources(),numerics=provenance(),transformers=version("transformers"),
               torch_npu=version("torch-npu"),model=val["model_sha256"],scales={})
    for n in core.expected_mapping_names():
        g = val["groups"][n]
        if g["hashes"]["weight"] != search["hashes"][n]["weight"]:
            raise ValueError(f"{n}: mismatched weight hash")
        actual = cfg["hashes"]
        for key in ("weight","validation"):
            from .storage import shard_path
            if actual[str(shard_path(args.validation.resolve().parent,n,key))] != g["hashes"][key]:
                raise ValueError(f"{n}: shard digest mismatch")
        cfg["scales"][n]={f"{p}/{o}":tensor_hash(r["scale"]) for (p,o),r in
                        core.validate_search_runs(search["groups"][n]["runs"],g["width"]).items()}
    publish(root/"inputs.json",cfg)


def device():
    if len(os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(","))!=1:
        raise ValueError("Worker requires a single visible physical NPU")
    torch.npu.set_device(0)
    torch.set_num_threads(1)
    return "npu:0"


def cap_view(data,cache,cap):
    (records,),sha=prepared_splits(data["dataset"],("validation",))
    _,view=prefix_view(records,sha["validation"],cap)
    if any(row["retained_length"] > s["length"] or row["sample_id"]!=s["sample_id"]
           for row,s in zip(view["samples"],cache["samples"]["validation"],strict=True)):
        raise ValueError("Derived view exceeds Validation capture")
    return view


def gate(root):
    dev=device()
    data,cache,search=inputs(root)
    samples=cache["samples"]["validation"]
    longest=max(samples,key=lambda s:s["length"])
    shortest=min(samples,key=lambda s:s["length"])
    pre=root/"preflight"
    pre.mkdir(exist_ok=True)
    if (root/"run_manifest.json").exists():
        raise ValueError("Run manifest already frozen")
    for cap in CAPS:
        if cap>cache["validation_prefix"]["max_validation_seq_len"]:
            continue
        report=dict(cap=cap,physical_device=os.environ["ASCEND_RT_VISIBLE_DEVICES"],
                    device_model=torch.npu.get_device_name(), observations=[])
        save=lambda:publish(pre/f"cap-{cap}.json",report,replace=True)
        try:
            for n in core.expected_mapping_names():
                torch.npu.empty_cache()
                torch.npu.reset_peak_memory_stats()
                free,total=torch.npu.mem_get_info()
                baseline=torch.npu.memory_reserved()
                start=time.monotonic()
                result=mapping_result(cache,search,n,[longest],cap,dev)
                torch.npu.synchronize()
                reserved=torch.npu.max_memory_reserved()
                after,_=torch.npu.mem_get_info()
                headroom=min(after,free-(reserved-baseline))
                report["observations"].append(dict(mapping=n,free_before=free,free_after=after,total=total,
                    allocated=torch.npu.max_memory_allocated(),reserved=reserved,headroom=headroom,
                    seconds=time.monotonic()-start,counts=result["counts"]))
                save()
                if headroom < HEADROOM:
                    raise MemoryError("Less than 16 GiB headroom")
        except (MemoryError,RuntimeError) as exc:
            if not isinstance(exc,MemoryError) and "out of memory" not in str(exc).lower(): raise
            report["rejected"]=str(exc)
            save()
            continue
        break
    else:
        raise RuntimeError("All approved prefix lengths failed")
    torch.npu.empty_cache()
    (records,),_=prepared_splits(data["dataset"],("validation",))
    replay(cache,records,cap,dev,lambda r:publish(pre/"replay.json",r,replace=True))
    torch.npu.empty_cache()
    smoke=mapping_result(cache,search,core.expected_mapping_names()[0],[shortest,longest],cap,dev,compare=True)
    publish(pre/"cache-parity.json",smoke)
    view=cap_view(data,cache,cap)
    publish(root/"sequence_cap_manifest.json",view)
    manifest=dict(label=f"Validation Block Forward (per-document prefix cap = {cap})",schema=1,cap=cap,
                  inputs_sha256=file_sha256(root/"inputs.json"),view_sha256=file_sha256(root/"sequence_cap_manifest.json"),
                  gates={p.name:file_sha256(p) for p in pre.glob("*.json")},device_model=report["device_model"])
    publish(root/"run_manifest.json",manifest)


def checkpoint(path,identity,name,sample_ids):
    packet=read(path)
    result=packet["result"]
    if (packet["identity"]!=identity or result["mapping"]!=name or packet["digest"]!=object_hash(result)
            or [d["sample_id"] for d in result["documents"]]!=sample_ids
            or len(result["summary"])!=6 or any(len(d["results"])!=6 for d in result["documents"])):
        raise ValueError(f"Invalid mapping checkpoint {path}")
    return result


def worker(root,phase,names,interrupt):
    dev=device()
    data,cache,search=inputs(root)
    manifest=read(root/"run_manifest.json")
    if torch.npu.get_device_name()!=manifest["device_model"]:
        raise ValueError("Device model mismatch")
    samples=cache["samples"]["validation"]
    if phase=="smoke": samples=[min(samples,key=lambda s:s["length"])]
    identity=object_hash(dict(manifest=manifest,phase=phase))
    folder=root/phase
    for n in names:
        out=folder/(n+".json")
        try:
            if out.exists():
                checkpoint(out,identity,n,[s["sample_id"] for s in samples])
                continue
            result=mapping_result(cache,search,n,samples,manifest["cap"],dev)
            if interrupt:
                return 75
            publish(out,dict(identity=identity,result=result,digest=object_hash(result)))
            torch.npu.empty_cache()
        except Exception:
            publish(folder/f"error-{os.getpid()}.json",dict(mapping=n,device=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                    traceback=traceback.format_exc(),log=str(root/f"{phase}-{os.getpid()}.log")))
            raise
    return 0


def coordinate(root,cards,resume):
    if len(cards)!=4 or len(set(cards))!=4:
        raise ValueError("Four distinct idle physical NPUs required")
    data=read(root/"inputs.json")
    manifest=read(root/"run_manifest.json")
    if (file_sha256(root/"inputs.json")!=manifest["inputs_sha256"] or data["sources"]!=sources()
            or data["numerics"]!=provenance() or version("transformers")!=data["transformers"]
            or version("torch-npu")!=data["torch_npu"]
            or file_sha256(root/"sequence_cap_manifest.json")!=manifest["view_sha256"]
            or any(file_sha256(root/"preflight"/p)!=v for p,v in manifest["gates"].items())):
        raise ValueError("Frozen run provenance mismatch")
    def verify_inputs():
        for p,v in data["hashes"].items():
            if file_sha256(p)!=v: raise ValueError(f"Changed source {p}")
    verify_inputs()
    names=core.expected_mapping_names()
    view=read(root/"sequence_cap_manifest.json")
    samples=view["samples"]
    with lock(root/".coordinator.lock"):
        smi=subprocess.check_output(["/usr/local/bin/npu-smi","info"],text=True)
        if any(f"No running processes found in NPU {card} " not in smi for card in cards):
            raise RuntimeError("Requested devices are occupied")
        for phase in ("smoke","formal"):
            folder=root/phase
            if folder.exists() and not resume: raise ValueError("Existing mapping output requires --resume")
            folder.mkdir(exist_ok=True)
            ids=[s["sample_id"] for s in samples]
            mappings=names
            if phase=="smoke":
                mappings=names[:4]
                ids=[min(samples,key=lambda s:s["original_length"])["sample_id"]]
            identity=object_hash(dict(manifest=manifest,phase=phase))
            skipped={}
            for attempt in range(2 if phase=="smoke" else 1):
                pending=[]
                for n in mappings:
                    path=folder/(n+".json")
                    if path.exists():
                        checkpoint(path,identity,n,ids)
                        if n in skipped and skipped[n]!=file_sha256(path): raise ValueError("Checkpoint replaced")
                        skipped[n]=file_sha256(path)
                    else: pending.append(n)
                children=[]
                for i,card in enumerate(cards):
                    assigned=pending[i::4]
                    if not assigned: continue
                    stop=phase=="smoke" and attempt==0 and len(pending)==4 and i==3
                    cmd=[sys.executable,"-m",__package__+".block_forward","worker","--output",str(root),
                         "--phase",phase,"--names",*assigned]
                    if stop: cmd+=["--interrupt"]
                    with tempfile.NamedTemporaryFile(dir=root,prefix=f"{phase}-{card}-",suffix=".log",delete=False) as log:
                        child=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,
                                               env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=str(card)))
                        children.append((child,75 if stop else 0,log.name))
                failures=[(c.pid,log) for c,status,log in children if c.wait()!=status]
                if failures: raise RuntimeError(f"Block worker failed: {failures}")
            completed=[checkpoint(folder/(n+".json"),identity,n,ids) for n in mappings]
        rows=[dict(label=manifest["label"],mapping=r["mapping"],**s) for r in completed for s in r["summary"]]
        publish(root/"summary.json",rows,replace=resume)
        with (root/"summary.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        verify_inputs()
        files=sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in (".json",".csv"))
        (root/"SHA256SUMS").write_text("".join(f"{file_sha256(p)}  {p.relative_to(root)}\n" for p in files))


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("stage",choices=["prepare","gate","run","worker"])
    p.add_argument("--output",required=True,type=Path)
    for k in ("validation","calibration","search","dataset"): p.add_argument("--"+k,type=Path)
    p.add_argument("--cards",nargs=4)
    p.add_argument("--names",nargs="+")
    p.add_argument("--phase",choices=["smoke","formal"])
    p.add_argument("--resume",action="store_true")
    p.add_argument("--interrupt",action="store_true")
    a=p.parse_args()
    if a.stage=="prepare": prepare(a)
    elif a.stage=="gate": gate(a.output)
    elif a.stage=="run": coordinate(a.output,a.cards,a.resume)
    else: return worker(a.output,a.phase,a.names,a.interrupt)


if __name__=="__main__":
    sys.exit(main())
