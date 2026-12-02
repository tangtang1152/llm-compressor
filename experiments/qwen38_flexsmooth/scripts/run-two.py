"""Dispatch the frozen Block Forward workers on physical NPUs 4 and 5."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from importlib.metadata import version
from experiments.qwen38_flexsmooth import block_forward as b

root = Path(sys.argv[1])
cards = ("4", "5")
names = b.core.expected_mapping_names()
data = b.read(root/"inputs.json")
manifest = b.read(root/"run_manifest.json")
samples = b.read(root/"sequence_cap_manifest.json")["samples"]
ids = [s["sample_id"] for s in samples]
identity = b.object_hash(dict(manifest=manifest, phase="formal"))
d = Path(__file__).resolve().parent
smoke = Path((d/"resume-smoke.txt").read_text().strip())

def verify():
    if (b.file_sha256(root/"inputs.json") != manifest["inputs_sha256"]
        or b.file_sha256(root/"sequence_cap_manifest.json") != manifest["view_sha256"]
        or data["sources"] != b.sources() or data["numerics"] != b.provenance()
        or version("torch-npu") != data["torch_npu"] or version("transformers") != data["transformers"]):
        raise ValueError("Frozen run provenance mismatch")
    for name, digest in manifest["gates"].items():
        if b.file_sha256(root/"preflight"/name) != digest:
            raise ValueError(f"Gate digest mismatch: {name}")
    for path, digest in data["hashes"].items():
        if b.file_sha256(path) != digest:
            raise ValueError(f"Input digest mismatch: {path}")
    if (smoke/"passed.txt").read_text().strip() != "interrupted=75 completed=2 preserved=1":
        raise ValueError("Two-device recovery smoke incomplete")
    for name in names[:2]:
        b.checkpoint(smoke/"smoke"/(name+".json"), b.object_hash(dict(manifest=manifest,phase="smoke")),
                     name,[min(samples,key=lambda s:s["original_length"])["sample_id"]])

def main():
    with b.lock(root/".coordinator.lock"):
        print("Verifying frozen inputs and gates",flush=True)
        verify()
        folder = root/"formal"
        folder.mkdir(exist_ok=True)
        pending = []
        for name in names:
            path=folder/(name+".json")
            if path.exists(): b.checkpoint(path,identity,name,ids)
            else: pending.append(name)
        smi=subprocess.check_output(["/usr/local/bin/npu-smi","info"],text=True)
        children=[]
        if pending and any(f"No running processes found in NPU {i} " not in smi for i in cards):
            raise RuntimeError("Requested physical device is busy")
        try:
            for card in cards:
                tasks=pending[int(card)-4::2]
                if not tasks: continue
                log=root/f"formal-npu{card}-{time.time_ns()}.log"
                with log.open("x") as f:
                    p=subprocess.Popen([sys.executable,"-u","-m","experiments.qwen38_flexsmooth.block_forward",
                        "worker","--phase","formal","--output",str(root),"--names",*tasks],
                        env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=card),stdout=f,stderr=subprocess.STDOUT)
                children.append((p,log))
                print(f"NPU {card}, PID {p.pid}, {len(tasks)} mappings, log {log}",flush=True)
            while children:
                print(f"{time.strftime('%F %T')}  complete {len(list(folder.glob('model.*.json')))}/16",flush=True)
                for p,log in children[:]:
                    rc=p.poll()
                    if rc is None: continue
                    if rc: raise RuntimeError(f"Worker {p.pid} failed ({rc}): {log}")
                    children.remove((p,log))
                if children: time.sleep(15)
        finally:
            for p,_ in children:
                if p.poll() is None: p.terminate()
            for p,_ in children: p.wait()
        rows=[dict(label=manifest["label"],mapping=n,**s) for n in names for s in
              b.checkpoint(folder/(n+".json"),identity,n,ids)["summary"]]
        b.publish(root/"summary.json",rows,replace=True)
        with (root/"summary.csv.pending").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        (root/"summary.csv.pending").replace(root/"summary.csv")
        print("Validating outputs and protected inputs",flush=True)
        verify()
        files=sorted(p for p in root.rglob("*") if p.suffix in (".json",".csv"))
        (root/"SHA256SUMS").write_text("".join(f"{b.file_sha256(p)}  {p.relative_to(root)}\n" for p in files))
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],cwd=root,check=True)
        subprocess.run(["sha256sum","--quiet","-c","qwen38_validation_prereq_ma1gshte/protected-files.sha256"],
                       cwd=d.parent,check=True)
        print("Complete: 16 mappings, 96 summary rows",flush=True)

if __name__=="__main__":
    main()
