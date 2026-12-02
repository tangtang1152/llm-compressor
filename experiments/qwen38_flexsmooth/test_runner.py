import json
import math
import multiprocessing
import os
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from experiments.flexsmooth_proxy.core import Objective
from llmcompressor.modifiers.transform.flex_smooth.search import _search_candidates
from .parallel_search import coordinate, evaluate_run, read
from .runner_stages import arm_path, completed, publish, staged_search
from .runner_view import select_rows
from .search import QwenObjective


TASK = dict(mapping="layer3",proxy="MXFP8",objective="W+A",run_id="test")
def toy():
    g=torch.Generator().manual_seed(9)
    return QwenObjective(torch.randn(8,32,generator=g).bfloat16(),
                         torch.randn(16,32,generator=g).bfloat16(),batch=8,rows=16)


def interrupted(root, at, kill):
    obj=toy()
    original=obj.assess
    calls=[]
    def assess(scale,proxy,active):
        calls.append(1)
        if kill and len(calls)==at:
            os.kill(os.getpid(),signal.SIGKILL)
        return original(scale,proxy,active)
    obj.assess=assess
    return staged_search(obj,root,TASK), len(calls)


@pytest.mark.parametrize("at,expected",[(17,44),(22,23),(38,23)])
def test_stage_restart(tmp_path,at,expected):
    p=multiprocessing.get_context("fork").Process(target=interrupted,args=(tmp_path,at,True))
    p.start()
    p.join(20)
    assert p.exitcode==-signal.SIGKILL
    got,calls=interrupted(tmp_path,0,False)
    assert calls==expected
    oracle=toy().search("MXFP8",True)
    for k in ("alpha","beta","loss","applied_calibration_loss","selected_raw_loss"):
        assert got[k]==oracle[k]
    assert torch.equal(got["scale"],oracle["scale"])
    assert [(c["stage"],c["alpha"],c["beta"],c["loss"]) for c in got["candidates"]]==[
        (c["stage"],c["alpha"],c["beta"],c["loss"]) for c in oracle["candidates"]]
    assert interrupted(tmp_path,0,False)[1]==0
    path=arm_path(tmp_path,TASK)/"result.pt"
    with path.open("ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError,match="Damaged"):
        completed(tmp_path,TASK)


def test_ties(tmp_path):
    obj=toy()
    obj.assess=lambda scale,*args: {"nrmse":1.0 if torch.isfinite(scale).all() else math.inf}
    result=staged_search(obj,tmp_path,TASK)
    assert result["alpha"]==result["beta"]==1.0
    assert len(result["candidates"])==42


def test_exact_selection():
    ids=[f"id:{i}" for i in range(129695)]
    a=select_rows(ids,2048)
    assert a==select_rows(ids,2048)
    assert len(set(a["indices"]))==len(a["ids"])==2048
    assert a["indices"]==[((2*k+1)*129695)//4096 for k in range(2048)]


@pytest.mark.parametrize("legacy_sources", [False, True])
def test_cpu_coordinator_resume_and_evaluate(tmp_path, monkeypatch, legacy_sources):
    from . import parallel_search
    from .source_compat import compatible_sources

    model="model.language_model.layers"
    groups={}
    from .storage import tensor_hash
    for layer in (3,7):
        base=f"{model}.{layer}"
        obj=toy()
        group=dict(weight=obj.w,calibration=obj.x,validation=obj.x.clone(),
                   calibration_ids=[f"c{i}" for i in range(8)],validation_ids=[f"v{i}" for i in range(8)],
                   consumers=[f"{base}.self_attn.{q}_proj" for q in "qkv"],consumer_rows=[8,4,4],
                   source_weight_offset=1)
        group["hashes"]={k:tensor_hash(group[k]) for k in ("weight","calibration","validation")}
        groups[base+".input_layernorm"]=group
    cache=dict(schema=1,groups=groups,kind="synthetic",experiment_manifest={},capture_source_sha256={})
    source=tmp_path/"cache.pt"
    publish(source,cache)
    args=SimpleNamespace(devices=["cpu","cpu"],device=None,cache=source,output=tmp_path/"run",
                         search_tokens=4,calibration_only=False,threads_per_worker=2,resume=False,
                         proxies=["MXFP8","MXFP4"],batch=4,rows=16,activation_cache=True,cache_mib=64,
                         cache_dir=None,layers=None,accept_runtime_change=False,loss_reduction=None)
    current = parallel_search.sources()
    recorded = dict(current)
    if legacy_sources:
        recorded.update({
            "search.py": "256b11cdb6d4ee289d0907a22e960503348c82fbdc4fa8338fec3898c0c080dc",
            "run.py": "9b2429767017872d935498502a9dbc44ecb9a3b39903f77024a38af0e52af630",
            "parallel_search.py": "9a17e05721dca52635bb684c6f46a3a3229c659a51f06a39b2c088590f4ca853",
        })
        assert compatible_sources(recorded, current)
        for filename in current:
            assert not compatible_sources(dict(recorded, **{filename: "unknown"}), current)
            assert not compatible_sources(recorded, dict(current, **{filename: "unknown"}))
    with monkeypatch.context() as scoped:
        scoped.setattr(parallel_search, "sources", lambda: recorded)
        coordinate(args,cache)
    root=args.output
    original_math = read(root/"run_manifest.json")["math"]
    original_run = read(root/"run_manifest.json")["run_id"]
    assert read(root/"progress.json")==dict(completed=8,total=8,status="complete")
    for i in range(2):
        assert read(root/"workers"/f"worker-{i}.json")["threads"]==2
    assert read(root/"search.partial.json")["groups"]==read(root/"search.json")["groups"]
    files={p:p.stat().st_mtime_ns for p in (root/"tasks").rglob("result.pt")}
    args.resume=True
    args.devices=["cpu"]
    args.threads_per_worker=1
    coordinate(args,cache)
    assert all(p.stat().st_mtime_ns==t for p,t in files.items())
    assert read(root/"run_manifest.json")["math"] == original_math
    assert read(root/"search.json")["run_id"] == original_run
    assert read(root/"search.json")["search_sources"] == recorded
    args.search=root/"search.pt"
    args.device="cpu"
    args.output=tmp_path/"evaluation"
    args.output.mkdir()
    evaluate_run(cache,torch.load(args.search,weights_only=True),args)
    assert len(read(args.output/"evaluation.json")["groups"])==2


def test_nonfinite_ties_and_alpha_threshold(tmp_path):
    obj = toy()
    # The beta-stage candidates are all worse than the alpha optimum.
    losses = [math.inf, 1.0, math.nan] + [1.0]*18 + [2.0]*21
    expected = _search_candidates(lambda a,b,values=iter(losses): next(values))
    values = iter(losses + [2.0,2.0])
    obj.assess = lambda *args: {"nrmse":next(values)}
    result = staged_search(obj,tmp_path,TASK)
    assert (result["alpha"],result["beta"],result["loss"]) == (
        expected.alpha,expected.beta,expected.loss)


def test_reject_invalid_alpha(tmp_path):
    p=multiprocessing.get_context("fork").Process(target=interrupted,args=(tmp_path,22,True))
    p.start()
    p.join(20)
    assert p.exitcode==-signal.SIGKILL
    path=arm_path(tmp_path,TASK)/"alpha.json"
    data=json.loads(path.read_text())
    data["best_alpha"]=1.23
    path.write_text(json.dumps(data))
    damaged=path.read_bytes()
    with pytest.raises(ValueError,match="Invalid"):
        staged_search(toy(),tmp_path,TASK)
    assert path.read_bytes()==damaged


def test_mapping_selection_rejects_wrong_row_id(tmp_path):
    from .runner_view import mapping_view, selection
    from .storage import tensor_hash
    obj=toy()
    names=[f"model.language_model.layers.{i}.input_layernorm" for i in (3,7)]
    groups={}
    for name in names:
        base=name.rsplit(".",1)[0]
        group=dict(weight=obj.w,calibration=obj.x,calibration_ids=list(range(len(obj.x))),
                   consumers=[f"{base}.self_attn.{k}_proj" for k in "qkv"],
                   consumer_rows=[8,4,4],source_weight_offset=1)
        group["hashes"]={k:tensor_hash(group[k]) for k in ("calibration","weight")}
        groups[name]=group
    source=tmp_path/"cache.pt"
    cache=dict(schema=1,groups=groups)
    publish(source,cache)
    before=source.read_bytes()
    spec=selection(cache,source,4,None,True)
    assert torch.equal(mapping_view(cache,spec,names[0])["calibration"],obj.x[[1,3,5,7]])
    groups[names[1]]["calibration_ids"]=[9]*len(obj.x)
    with pytest.raises(ValueError,match="identities"):
        mapping_view(cache,spec,names[1])
    assert source.read_bytes()==before
