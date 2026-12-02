"""Mapping-level subprocess workers for restartable Qwen P0 coordinate search."""
import fcntl
import json
import os
import platform
import subprocess
import sys
import traceback
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import torch
from compressed_tensors.quantization.quant_scheme import MXFP4, MXFP8

from experiments.flexsmooth_proxy.core import provenance
from .runner_stages import GRID, arm_path, completed, publish, staged_search
from .runner_view import mapping_view, selection
from .search import QwenObjective, search_sources
from .source_compat import compatible_sources
from .storage import file_sha256, object_hash


@contextmanager
def lock(path, blocking=True):
    with path.open("a+b") as f:
        flag = 0 if blocking else fcntl.LOCK_NB
        try:
            fcntl.flock(f, fcntl.LOCK_EX | flag)
        except BlockingIOError:
            yield None
            return
        yield f


def read(path):
    return json.loads(path.read_text())


def sources():
    paths = [Path(__file__).with_name(name+".py") for name in
             ("parallel_search","runner_view","runner_stages","run","storage")]
    return {**search_sources(), **{p.name:file_sha256(p) for p in paths}}


def git_state():
    repo = Path(__file__).resolve().parents[2]
    def git(*args):
        return subprocess.check_output(["git","-C",repo,*args])
    import hashlib
    digest = hashlib.sha256(git("diff","--binary","HEAD"))
    for item in sorted(git("ls-files","--others","--exclude-standard","-z").split(b"\0")):
        if item:
            digest.update(item+b"\0"+file_sha256(repo/os.fsdecode(item)).encode())
    return dict(branch=git("branch","--show-current").decode().strip(),
                head=git("rev-parse","HEAD").decode().strip(),dirty_diff_sha256=digest.hexdigest())


def tasks(manifest, mapping):
    for proxy in manifest["math"]["proxies"]:
        for objective in ("W-only","W+A"):
            yield dict(run_id=manifest["run_id"], mapping=mapping, proxy=proxy, objective=objective,
                       task_id=f"{mapping}/{proxy}/{objective}",
                       selection_sha256=manifest["math"]["selection_sha256"],
                       capture_sha256=manifest["math"]["capture_sha256"])


def aggregate(root, manifest, final=False):
    with lock(root/".aggregate.lock"):
        groups = {}
        n = 0
        for name in manifest["mappings"]:
            runs = [r for task in tasks(manifest,name) if (r:=completed(root,task)) is not None]
            if runs:
                groups[name] = dict(runs=runs)
                n += len(runs)
        total = len(manifest["mappings"])*len(manifest["math"]["proxies"])*2
        if final and total != n:
            raise RuntimeError(f"Incomplete run: {n}/{total}")
        result = dict(schema=1,runner_schema=2,kind=manifest["kind"],run_id=manifest["run_id"],
                      complete=final,groups=groups,hashes=manifest["view_hashes"],
                      search_config=manifest["math"], capture_index_sha256=manifest["math"]["capture_sha256"],
                      capture_source_sha256=manifest["capture_sources"], search_sources=manifest["math"]["sources"],
                      experiment_manifest=manifest["experiment_manifest"],
                      provenance=manifest["math"]["provenance"])
        for stem in (["search.partial","search"] if final else ["search.partial"]):
            publish(root/(stem+".pt"),result)
            publish(root/(stem+".json"),result)
        publish(root/"progress.json",dict(completed=n,total=total,status="complete" if final else "partial"))


def worker(root, index):
    manifest = read(root/"run_manifest.json")
    config = manifest["math"]
    schedule = manifest["schedule"]
    threads = schedule["threads_per_worker"]
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    assigned = schedule["devices"][index]
    device = "cpu" if assigned=="cpu" else "npu:0"
    info = dict(pid=os.getpid(), assigned=assigned, device=device, threads=torch.get_num_threads(),
                interop=torch.get_num_interop_threads(), affinity=sorted(os.sched_getaffinity(0)),
                visible_devices=os.getenv("ASCEND_RT_VISIBLE_DEVICES"),
                numa_allowed=next((r.split()[-1] for r in Path("/proc/self/status").read_text().splitlines()
                                   if r.startswith("Mems_allowed_list:")),None))
    info_path = root/"workers"/f"worker-{index}.json"
    publish(info_path,dict(info,status="initializing"))
    if device != "cpu":
        try:
            torch.npu.set_device(device)
        except Exception:
            publish(info_path,dict(info,status="failed",phase="set_device",mapping=None,task=None,
                                   log=str(root/"workers"/f"worker-{index}.log"),traceback=traceback.format_exc()))
            raise
    names = manifest["mappings"]
    for name in names[index:]+names[:index]:
        with lock(root/"tasks"/(name+".lock"),False) as acquired:
            if acquired is None:
                continue
            try:
                obj = None
                for task in tasks(manifest,name):
                    if completed(root,task) is not None:
                        continue
                    publish(info_path,dict(info,status="running",task=task))
                    if obj is None:
                        group = load_view(root,manifest,name)
                        obj = QwenObjective(group["calibration"],group["weight"],device,config["batch"],
                                            config["rows"],cache_on=config["activation_cache"],
                                            cache_mib=config["cache_mib"],scratch=schedule["cache_dir"])
                        obj.device_reduce = config["loss_reduction_policy"] == "device_fp32"
                    print("START",task["task_id"],flush=True)
                    run = staged_search(obj,root,task)
                    print("DONE",task["task_id"],run["search_seconds"],flush=True)
                    aggregate(root,manifest)
                del obj
            except BaseException:
                publish(info_path,dict(info,status="failed",mapping=name,task=task,
                                       log=str(root/"workers"/f"worker-{index}.log"),
                                       traceback=traceback.format_exc()))
                raise
    publish(info_path,dict(info,status="done"))


def load_view(root, manifest, name):
    path = root/"views"/(name+".pt")
    if file_sha256(path) != manifest["view_files"][name]:
        raise ValueError(f"Staged mapping hash mismatch: {path}")
    return torch.load(path,mmap=True,map_location="cpu",weights_only=True)


def coordinate(args,cache):
    devices = args.devices or [args.device or "cpu"]
    if not devices or any(d!="cpu" and not (d.startswith("npu:") and d[4:].isdecimal()) for d in devices):
        raise ValueError("Expected cpu or numbered npu devices")
    npus = [d for d in devices if d != "cpu"]
    if len(set(npus)) != len(npus) or len(set(args.proxies)) != len(args.proxies):
        raise ValueError("Duplicate NPU or proxy")
    if args.threads_per_worker < 1:
        raise ValueError("Expected positive threads-per-worker")
    root = args.output.resolve()
    if args.resume and not (root/"run_manifest.json").is_file():
        raise ValueError("Missing run manifest for resume")
    root.mkdir(exist_ok=True,parents=True)
    with lock(root.parent/("."+root.name+".lock"),False) as owner:
        if owner is None:
            raise ValueError("Another coordinator or worker owns this run")
        if not args.resume and any(root.iterdir()):
            raise ValueError(f"New output must be empty: {root}")
        view = selection(cache,args.cache,args.search_tokens,args.layers,args.calibration_only)
        prov = provenance()
        math = dict(selection_sha256=view["selection_sha256"],capture_sha256=view["capture_sha256"],
                    proxies=args.proxies,objectives=["W-only","W+A"],grid=GRID,batch=args.batch,rows=args.rows,
                    activation_cache=args.activation_cache,cache_mib=args.cache_mib,p1="candidate-local slab-major",
                    qdq={p:{r:a.model_dump(mode="json") for r,a in fmt.items() if hasattr(a,"model_dump")}
                         for p,fmt in (("MXFP8",MXFP8),("MXFP4",MXFP4))},
                    loss_reduction_policy=args.loss_reduction or "cpu_fp64",sources=sources(),provenance=prov,
                    tie_policy="later finite tie wins; beta starts at alpha minimum")
        stack = dict(python=platform.python_version(),torch=torch.__version__,
                     torch_npu=version("torch-npu") if npus else None,ct=version("compressed-tensors"),
                     models=sorted({torch.npu.get_device_name(int(d[4:])) if d!="cpu" else "cpu" for d in devices}))
        schedule = dict(devices=devices,threads_per_worker=args.threads_per_worker,cache_dir=args.cache_dir)
        if args.resume:
            manifest = read(root/"run_manifest.json")
            recorded = manifest["math"]["sources"]
            if not compatible_sources(recorded, math["sources"]):
                raise ValueError("Incompatible search sources")
            math["sources"] = recorded
            identity = object_hash(math)
            if (manifest["run_id"] != identity or object_hash(manifest["math"])!=identity or
                read(root/"selection_manifest.json")!=view):
                raise ValueError("Incompatible source, selection, numerical config or provenance")
            if stack != manifest["stack"] and not args.accept_runtime_change:
                raise ValueError("Hardware/software stack changed; --accept-runtime-change required")
            if stack != manifest["stack"]:
                print("Confirmed runtime change",stack,flush=True)
            for name in view["mappings"]:
                if file_sha256(root/"views"/(name+".pt")) != manifest["view_files"][name]:
                    raise ValueError(f"Corrupt staged mapping {name}")
            manifest.setdefault("resume_history",[]).append(dict(stack=stack,schedule=schedule))
        else:
            manifest = dict(schema_version=2,run_id=object_hash(math),math=math,stack=stack,git=git_state(),
                            mappings=view["mappings"],kind=cache["kind"],experiment_manifest=cache["experiment_manifest"],
                            capture_sources=cache["capture_source_sha256"],view_hashes={},view_files={})
            publish(root/"selection_manifest.json",view)
            for name in manifest["mappings"]:
                group = mapping_view(cache,view,name)
                path = root/"views"/(name+".pt")
                publish(path,group)
                manifest["view_files"][name]=file_sha256(path)
                manifest["view_hashes"][name]=group["hashes"]
                del group
        manifest["schedule"]=schedule
        publish(root/"run_manifest.json",manifest)
        (root/"tasks").mkdir(exist_ok=True)
        (root/"workers").mkdir(exist_ok=True)
        aggregate(root, manifest)
        print(f"Starting {len(devices)} workers in {root}", flush=True)
        children=[]
        visible=os.getenv("ASCEND_RT_VISIBLE_DEVICES")
        try:
            for index,d in enumerate(devices):
                env=os.environ.copy()
                for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
                    env[key]=str(args.threads_per_worker)
                if d!="cpu":
                    number=int(d[4:])
                    env["ASCEND_RT_VISIBLE_DEVICES"]=visible.split(",")[number] if visible else str(number)
                with (root/"workers"/f"worker-{index}.log").open("a") as log:
                    children.append(subprocess.Popen([sys.executable,"-u","-m","experiments.qwen38_flexsmooth.parallel_search",
                                         str(root),str(index)],env=env,stdout=log,stderr=subprocess.STDOUT,
                                         pass_fds=(owner.fileno(),)))
            codes=[p.wait() for p in children]
        finally:
            for child in children:
                if child.poll() is None:
                    child.terminate()
                    child.wait()
        if any(codes):
            aggregate(root,manifest)
            progress = read(root/"progress.json")
            publish(root/"progress.json",dict(progress,status="failed",worker_exit_codes=codes))
            raise RuntimeError(f"Worker exit codes {codes}; see {root}/workers")
        aggregate(root,manifest,final=True)


def evaluate_run(cache, found, args):
    from experiments.flexsmooth_proxy.run import evaluate, write_json
    root = args.search.parent
    manifest = read(root / "run_manifest.json")
    view = read(root / "selection_manifest.json")
    if "validation" not in view["splits"]:
        raise ValueError("Validation activations are missing from this capture")
    if (not found["complete"] or found["run_id"] != object_hash(manifest["math"])
        or found["search_sources"] != manifest["math"]["sources"]
        or not compatible_sources(found["search_sources"], sources()) or found["hashes"] != manifest["view_hashes"]
        or found["capture_index_sha256"] != file_sha256(args.cache)
        or found["capture_source_sha256"] != cache["capture_source_sha256"]
        or found["search_config"]["selection_sha256"] != object_hash({k:v for k,v in view.items() if k!="selection_sha256"})
        or set(found["groups"]) != set(view["mappings"])):
        raise ValueError("Search result / selected evaluation view provenance mismatch")
    from collections.abc import Mapping
    class Views(Mapping):
        def __len__(self):
            return len(view["mappings"])
        def __iter__(self):
            return iter(view["mappings"])
        def __getitem__(self, name):
            return load_view(root,manifest,name)
    evaluate(dict(cache, groups=Views()),found,args)
    write_json(args.output/"manifest.json",cache["experiment_manifest"])


if __name__ == "__main__":
    worker(Path(sys.argv[1]),int(sys.argv[2]))
