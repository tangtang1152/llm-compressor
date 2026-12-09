import json

import pytest
import torch

from . import three_mapping_capture as cap
from . import three_mapping_experiment as ex
from . import three_mapping_replay as replay
from .mlp_fixed_positions import fixed_budget_payload
from .mlp_storage import atomic_json, atomic_torch_save, object_hash, file_sha256
from .test_mlp_block_forward_core import FakeMLP, FakeNorm


def test_attention_layer_guard():
    types = ["full_attention" if i%4==3 else "linear_attention" for i in range(64)]
    cap.check_layers(types)
    with pytest.raises(ValueError):
        cap.check_layers(types, (7,14))


def test_exact_budgets(tmp_path,monkeypatch):
    splits, sides = [], {}
    for split in ("calibration","validation"):
        records, rows = [], []
        for task in cap.TASK_TYPES:
            name = split+task
            medium = list(range(4096))
            small = medium[::4]
            records.append((name,name,medium,[1]*4096))
            rows.append(dict(sample_id=name,parent_document_id=name,task_type=task,window_index=0,
                             parent_token_sha256=name,window_token_sha256=name,window_length=4096,
                             window_start=0,window_end=4096,medium_positions=medium,small_positions=small,
                             small_global_positions=small,medium_global_positions=medium))
        splits.append(records)
        sides[split] = dict(samples=rows,medium_budget=16384,small_budget=4096,
                            task_small_counts={t:1024 for t in cap.TASK_TYPES})
    frozen = dict(seed=42,prepared_sha256={},splits=sides)
    frozen["manifest_sha256"] = object_hash(frozen)
    path = tmp_path/"fixed_position_manifest.json"
    atomic_json(path,frozen)
    sha = file_sha256(path)
    monkeypatch.setattr(cap,"prepared_splits",lambda *a,**kw:(splits,{}))
    result,_ = cap.select(tmp_path)
    assert set(result["validation"]["counts"].values())=={1024}
    assert set(result["calibration"]["counts"].values())=={4096}
    assert fixed_budget_payload(sides["validation"],4096)["samples"][0]["medium_positions"] == list(range(0,4096,4))
    assert file_sha256(path)==sha


def test_resume_rejects_provenance(tmp_path):
    path = tmp_path/"manifest.json"
    cap.immutable(path,{"sha":"a"})
    cap.immutable(path,{"sha":"a"})
    with pytest.raises(ValueError):
        cap.immutable(path,{"sha":"b"})


def test_timer_pairing():
    order = []
    calls = [lambda:order.append(1),lambda:order.append(2)]
    def timer(f):
        before = len(order)
        f()
        return {"wall":order[-1] if len(order)>before else .01}
    result = replay.benchmark(calls,timer)
    assert order[20:24]==[1,2,2,1]
    assert result["summary"]["wall"]["delta_ms"]["median"]==1
    assert result["summary"]["wall"]["empty"]["median"]==.01
    assert len(result["raw_pairs"])==30


def test_synthetic_d_pipeline(tmp_path,monkeypatch):
    torch.manual_seed(9)
    monkeypatch.setattr(replay,"DEV","cpu")
    mlp,norm = FakeMLP(32,32).bfloat16(),FakeNorm(32).bfloat16()
    norm.forward=lambda x: replay_norm(norm,x,norm.weight)
    mlp.forward=lambda x:mlp.down_proj(mlp.act_fn(mlp.gate_proj(x))*mlp.up_proj(x))
    from .mlp_block_forward_core import norm_forward_with_weight as replay_norm
    weights={key+"_weight":getattr(mlp,key+"_proj").weight.detach() for key in ("gate","up","down")}
    monkeypatch.setattr(replay,"mlp_layer",lambda *args:(mlp,norm,norm.weight,weights))
    sel={s:{"windows":[dict(count=n,task_type="general",sample_id=s,parent_document_id=s,positions=list(range(n)))]}
         for s,n in (("calibration",16384),("validation",32))}
    identity=object_hash(sel)
    def capture(layers):
        for s in sel:
            p=cap.packet_path(tmp_path,0,s,0)
            atomic_torch_save(p,{"d":torch.randn(sel[s]["windows"][0]["count"],32).bfloat16()})
            atomic_json(p.with_suffix(".json"),dict(identity=identity,layer=0,split=s,window=0,sha256=file_sha256(p)))
    def local(root,layers,devices,stage):
        args=(root,sel,identity,tmp_path,0,"D")
        if stage=="search":
            replay.search(*args)
        else:
            replay.evaluate(*args,stage,"cpu")
    with torch.inference_mode():
        ex.pipeline(tmp_path,(0,),("capture","search","block_forward"),capture,local,[0])
    ex.report(tmp_path,(0,))
    rows=json.loads((tmp_path/"D/block_forward/layer-00.json").read_text())["rows"]
    assert {r["arm"] for r in rows}=={"NoSmooth","W-only","W+A"}
    assert all(r["count"]==32 for r in rows)


@pytest.mark.parametrize("group", ["A","B"])
def test_native_attention_scored_after_full_window(monkeypatch,tmp_path,group):
    from types import SimpleNamespace
    from transformers import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention,Qwen3_5TextRotaryEmbedding
    cfg = Qwen3_5TextConfig(hidden_size=64,num_attention_heads=2,num_key_value_heads=1,
                            head_dim=32,num_hidden_layers=4,layer_types=["linear_attention"]*3+["full_attention"])
    cfg._attn_implementation="eager"
    att=Qwen3_5Attention(cfg,3).eval().bfloat16()
    lang=SimpleNamespace(config=cfg,rotary_emb=Qwen3_5TextRotaryEmbedding(cfg))
    monkeypatch.setattr(replay,"DEV","cpu")
    monkeypatch.setattr(replay,"attention_layer",lambda *a:(att,lang))
    runs={a:{"scale":torch.ones(64)} for a in replay.ARMS}
    if group=="B":
        runs={f"B/{s}/MXFP8/{a}":{"output_scale":torch.ones(64),"value_scale":torch.ones(32)}
              for s in ("o-only","v-plus-o") for a in replay.ARMS}
    path=tmp_path/group/"search/layer-03.pt"
    atomic_torch_save(path,runs)
    atomic_json(path.with_suffix(".json"),{"identity":"id","sha256":file_sha256(path)})
    path=cap.packet_path(tmp_path,3,"validation",0)
    atomic_torch_save(path,{"qkv":torch.randn(8,64).bfloat16()})
    atomic_json(path.with_suffix(".json"),{"identity":"id","layer":3,"split":"validation","window":0,"sha256":file_sha256(path)})
    sel={"validation":{"windows":[dict(task_type="code",sample_id="window",parent_document_id="parent",
                                       positions=[1,6],count=2)]}}
    with torch.inference_mode():
        replay.evaluate(tmp_path,sel,"id",tmp_path,3,group,"block_forward","cpu")
    rows=json.loads((tmp_path/group/"block_forward/layer-03.json").read_text())["rows"]
    assert len(rows)==(3 if group=="A" else 6)
    assert all(r["count"]==2 and r["energy"]>0 for r in rows)


def test_mappings_use_same_identity(tmp_path,monkeypatch):
    from types import SimpleNamespace
    selection={"validation":{"windows":[]}}
    run={"selection_sha256":object_hash(selection),"model":"fake"}
    atomic_json(tmp_path/"run_manifest.json",run)
    atomic_json(tmp_path/"selection.json",selection)
    atomic_json(tmp_path/"capture/layer-03/manifest.json",dict(identity=object_hash(run),
                layer=3,layer_type="full_attention",selection_sha256=object_hash(selection)))
    monkeypatch.setattr(torch.npu,"set_device",lambda _:None)
    seen=[]
    monkeypatch.setattr(ex,"search",lambda *args:seen.append(args[-1]))
    ex.worker(SimpleNamespace(output=tmp_path,layers=[3],worker="search"))
    assert seen==["A","B","D"]
    assert {json.loads((tmp_path/k/"manifest.json").read_text())["selection_sha256"] for k in seen}=={object_hash(selection)}
