import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from experiments.flexsmooth_proxy.run import write_json
from . import evaluate_validation as ev
from .manifest import MANIFEST
from .runner_view import select_rows, split_ids
from .storage import ShardWriter, file_sha256, object_hash, tensor_hash


def tree_hash(root):
    return {str(p.relative_to(root)):file_sha256(p) for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    root = tmp_path_factory.mktemp("validation")
    dataset = root/"data"
    (dataset/"processed").mkdir(parents=True)
    rows = []
    for sid, ids in (("val1", [1]*1000), ("val2", [2]*1051)):
        digest = hashlib.sha256(json.dumps(ids, separators=(",",":")).encode()).hexdigest()
        row = dict(sample_id=sid, input_ids_sha256=digest, tokenized_file=sid+".json", num_tokens=len(ids))
        rows.append(row)
        (dataset/row["tokenized_file"]).write_text(json.dumps(dict(sample_id=sid,num_tokens=len(ids),
                    input_ids=[ids],attention_mask=[[1]*len(ids)])))
    val_jsonl = dataset/"processed/validation.jsonl"
    val_jsonl.write_text("\n".join(map(json.dumps, rows)))
    val_samples = [dict(sample_id=r["sample_id"], length=r["num_tokens"], token_sha256=r["input_ids_sha256"],
                        offset=0 if i==0 else 1000) for i,r in enumerate(rows)]
    cal_samples = [dict(sample_id="cal",length=2048,offset=0,token_sha256="c")]
    search = root/"results"
    (search/"views").mkdir(parents=True)
    rng = torch.Generator().manual_seed(9)
    weight = torch.randn(12,32,generator=rng).bfloat16()
    x = torch.randn(2051,32,generator=rng).bfloat16()
    sorted_names = sorted(ev.NAMES)
    view_hashes, view_files, groups = {}, {}, {}
    for split,samples in (("calibration",cal_samples),("validation",val_samples)):
        index = root/split/"cache.json"
        index.parent.mkdir()
        writer = ShardWriter(index,{split:samples})
        for name in sorted_names:
            info=dict(consumers=[name.rsplit(".",1)[0]+f".self_attn.{q}_proj" for q in "qkv"],
                      consumer_rows=[4,4,4],source_weight_offset=1)
            writer.weight(SimpleNamespace(source=name),weight,info)
            for i,s in enumerate(samples):
                writer.activation(name,split,i,x.narrow(0,s["offset"],s["length"]))
            if split == "calibration":
                view_hashes[name]=dict(weight=tensor_hash(weight), calibration=tensor_hash(x[:2048]))
                view=dict(info,weight=weight,calibration=x[:2048],calibration_ids=split_ids(samples),
                          hashes=view_hashes[name])
                path=search/"views"/(name+".pt")
                torch.save(view,path)
                view_files[name]=file_sha256(path)
                groups[name]=dict(runs=[dict(proxy=p,objective=o,alpha=0.5,beta=0.5,loss=0.1,
                          scale=torch.ones(32,dtype=torch.bfloat16),search_seconds=1,
                          candidates=[dict(stage="alpha" if j<21 else "beta",alpha=0.5,beta=0.5,
                                           loss=0.1,seconds=1) for j in range(42)])
                          for p,o in sorted(ev.ARMS)])
        hashes={split:file_sha256(val_jsonl) if split=="validation" else "c"}
        files={"model.safetensors":"m"}
        writer.finish(dict(model_files=files,model_sha256=object_hash(files),dataset_hashes=hashes,
                           data_sha256=object_hash(hashes),experiment_manifest=MANIFEST,kind="synthetic",
                           capture_source_sha256=ev.capture_source_hashes()))
    cal=root/"calibration/cache.json"
    sha=file_sha256(cal)
    selection=dict(policy="systematic_evenly_spaced_v1",splits=dict(calibration=select_rows(split_ids(cal_samples),2048)),
                   mappings=sorted_names,capture_sha256=sha)
    selection["selection_sha256"]=object_hash(selection)
    math=dict(capture_sha256=sha,selection_sha256=selection["selection_sha256"])
    run=dict(math=math,run_id=object_hash(math),view_hashes=view_hashes,view_files=view_files)
    found=dict(complete=True,runner_schema=2,capture_index_sha256=sha,groups=groups,
               capture_source_sha256=ev.capture_source_hashes(),experiment_manifest=MANIFEST,
               hashes=view_hashes,search_config=math,run_id=run["run_id"],provenance=ev.provenance(),
               search_sources=dict(ev.sources(),**{"run.py":"prior","parallel_search.py":"prior"}))
    for n,v in (("search.json",found),("run_manifest.json",run),("selection_manifest.json",selection)):
        write_json(search/n,v)
    torch.save(found,search/"search.pt")
    return SimpleNamespace(cache=cal,validation_cache=root/"validation/cache.json",dataset_dir=dataset,
                           search=search/"search.pt",device="cpu",batch=128,rows=256)


def test_validation_report(inputs,tmp_path):
    args=SimpleNamespace(**vars(inputs),output=tmp_path/"out")
    before=tree_hash(args.search.parent)
    ev.evaluate_validation(args)
    assert before==tree_hash(args.search.parent)
    report=ev.read_json(args.output/"manifest.json")
    assert len(report["composite_hashes"])==16
    assert report["selection"]["splits"]["validation"]["indices"]==[(2*k+1)*2051//4096 for k in range(2048)]
    assert set(report["allowed_drift"])=={"run.py","parallel_search.py"}
    assert len(ev.read_json(args.output/"evaluation.json")["groups"])==16
    for line in (args.output/"SHA256SUMS").read_text().splitlines():
        expected,n=line.split("  ")
        assert file_sha256(args.output/n)==expected


@pytest.mark.parametrize("fault",["mapping","provenance","source_key","source_hash","view_hash"])
def test_search_rejections(inputs,fault):
    root=inputs.search.parent
    f=ev.read_json(root/"search.json")
    m=ev.read_json(root/"run_manifest.json")
    if fault=="mapping": f["groups"].pop(next(iter(f["groups"])))
    if fault=="provenance": f["provenance"]["torch"]="other"
    if fault=="source_key": del f["search_sources"]["run.py"]
    if fault=="source_hash": f["search_sources"]["search.py"]="other"
    if fault=="view_hash": f["hashes"]={}
    with pytest.raises(ValueError):
        ev.check_search(ev.load_capture(inputs.cache),file_sha256(inputs.cache),f,m,
                        ev.read_json(root/"selection_manifest.json"))


@pytest.mark.parametrize("fault",["order","missing","duplicate","model_files","model_sha256","dataset_hashes"])
def test_validation_rejections(inputs,fault):
    val=ev.load_capture(inputs.validation_cache)
    rows=val["samples"]["validation"]
    if fault=="order": rows.reverse()
    elif fault=="missing": rows.pop()
    elif fault=="duplicate": rows[1]["sample_id"]=rows[0]["sample_id"]
    else: val[fault]="unexpected"
    with pytest.raises(ValueError):
        ev.validation_selection(ev.load_capture(inputs.cache),val,inputs.dataset_dir)


def test_bad_weight_rejected(inputs):
    val=ev.load_capture(inputs.validation_cache)
    cal=ev.load_capture(inputs.cache)
    first=sorted(ev.NAMES)[0]
    cal["groups"].groups[first]["hashes"]["weight"]="bad"
    root=inputs.search.parent
    with pytest.raises(ValueError,match="weight hash mismatch"):
        ev.composite_groups(cal,val,root,ev.read_json(root/"run_manifest.json"),
                            ev.read_json(root/"selection_manifest.json"),
                            ev.validation_selection(cal,val,inputs.dataset_dir),
                            torch.load(inputs.search,weights_only=True,map_location="cpu"))


def test_capture_reads_validation_only(inputs,monkeypatch):
    from . import run
    real=run.prepared_splits
    class ReachedLoader(Exception): pass
    def check(dataset,splits,*,include_masks):
        assert splits==("validation",) and include_masks is False
        (records,),_=real(dataset,splits,include_masks=include_masks)
        assert [r[0] for r in records]==["val1","val2"]
        raise ReachedLoader
    monkeypatch.setattr(run,"prepared_splits",check)
    with pytest.raises(ReachedLoader):
        run._capture(SimpleNamespace(model_path="model",data=None,dataset_dir=inputs.dataset_dir,
                                     validation_only=True), inputs.dataset_dir)


@pytest.mark.parametrize("fault", ["sample_sha", "nonfinite", "dtype", "calibration_ids", "shape"])
def test_composite_rejects_invalid_inputs(inputs,monkeypatch,fault):
    val=ev.load_capture(inputs.validation_cache)
    cal=ev.load_capture(inputs.cache)
    root=inputs.search.parent
    found=torch.load(inputs.search,weights_only=True)
    first=next(iter(found["groups"]))
    selected=ev.validation_selection(cal,val,inputs.dataset_dir)
    if fault=="sample_sha":
        val["groups"].groups[first]["sample_sha256"]["validation"][0]="unverified"
    elif fault=="nonfinite":
        g=val["groups"][first]
        t=g["validation"].clone()
        t[0,0]=float("nan")
        val["groups"]={first:dict(g,validation=t,weight=g["weight"])}
    else:
        load=ev.load_view
        def changed(*args):
            g=load(*args)
            if fault=="dtype": g["calibration"]=g["calibration"].float()
            if fault=="calibration_ids": g["calibration_ids"]=[]
            if fault=="shape": g["calibration"]=g["calibration"][:-1]
            return g
        monkeypatch.setattr(ev,"load_view",changed)
    with pytest.raises(ValueError):
        ev.composite_groups(cal,val,root,ev.read_json(root/"run_manifest.json"),
                            ev.read_json(root/"selection_manifest.json"),selected,found)


def test_validation_prefix_end_to_end(inputs, tmp_path):
    from shutil import copytree
    from .validation_prefix import prefix_view
    from .storage import prepared_splits, shard_path

    before = {path: tree_hash(path) for path in (inputs.dataset_dir, inputs.cache.parent, inputs.search.parent)}
    (records,), hashes = prepared_splits(inputs.dataset_dir, ("validation",))
    trimmed, prefix = prefix_view(records, hashes["validation"], 1049)
    assert prefix_view(records, hashes["validation"], 1049) == (trimmed, prefix)
    assert [r[0] for r in trimmed] == [r[0] for r in records]
    assert trimmed[0] == records[0] and trimmed[1][2] == records[1][2][:1049]
    assert prefix["source_tokens"] == 2051 and prefix["retained_tokens"] == 2049
    assert prefix["dropped_tokens"] == 2 and prefix["samples"][1]["original_token_sha256"] == records[1][1]
    assert trimmed[1][1] == hashlib.sha256(json.dumps(trimmed[1][2], separators=(",", ":")).encode()).hexdigest()
    val = tmp_path / "val"
    copytree(inputs.validation_cache.parent, val)
    index = val / "cache.json"
    cache = ev.read_json(index)
    sample = cache["samples"]["validation"][1]
    sample.update(length=1049, token_sha256=trimmed[1][1])
    for name, group in cache["groups"].items():
        path = shard_path(val, name, "validation")
        width_bytes = group["width"] * 2
        with path.open("r+b") as stream:
            stream.truncate(2049 * width_bytes)
        group["hashes"]["validation"] = file_sha256(path)
        group["sample_sha256"]["validation"][1] = hashlib.sha256(path.read_bytes()[1000 * width_bytes:]).hexdigest()
    cal = ev.load_capture(inputs.cache)
    for broken in (None, dict(prefix, dropped_tokens=0)):
        if broken is not None:
            cache["validation_prefix"] = broken
        index.write_text(json.dumps(cache))
        with pytest.raises(ValueError):
            ev.validation_selection(cal, ev.load_capture(index), inputs.dataset_dir)
    cache["validation_prefix"] = prefix
    index.write_text(json.dumps(cache))
    args = SimpleNamespace(**{**vars(inputs), "validation_cache": index}, output=tmp_path / "out")
    ev.evaluate_validation(args)
    report = ev.read_json(args.output / "manifest.json")
    assert report["validation_prefix"] == prefix
    assert report["selection"]["splits"]["validation"] == select_rows(split_ids(cache["samples"]["validation"]), 2048)
    for name in ev.OUTPUTS:
        assert prefix["label"] in (args.output / name).read_text()
    for path, hashes_before in before.items():
        assert tree_hash(path) == hashes_before
