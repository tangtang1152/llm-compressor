import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Attention, Qwen3_5TextRotaryEmbedding

from . import block_forward_core as core
from . import block_mapping
from .block_forward import checkpoint, publish
from .storage import object_hash, tensor_hash


def test_native_mapping_cache_parity(monkeypatch):
    config = Qwen3_5TextConfig(hidden_size=64, num_attention_heads=2, num_key_value_heads=1, head_dim=32,
                               num_hidden_layers=4, layer_types=["linear_attention"]*3+["full_attention"])
    config._attn_implementation = "eager"
    attention = Qwen3_5Attention(config,3).eval().bfloat16()
    lang = SimpleNamespace(config=config, rotary_emb=Qwen3_5TextRotaryEmbedding(config))
    monkeypatch.setattr(block_mapping, "load_attention", lambda *args: (attention, lang))
    name=core.expected_mapping_names()[0]
    samples=[dict(sample_id="short",length=3,offset=0),dict(sample_id="long",length=8,offset=3)]
    x=torch.randn(11,64).bfloat16()
    weights=[getattr(attention,k).weight.detach() for k in core.QKV]
    weight=torch.cat(weights)
    group=dict(weight=weight, validation=x, consumers=core.expected_consumers(name), consumer_rows=list(map(len,weights)))
    runs=[dict(proxy=p,objective=o,scale=torch.linspace(0.5,1+i/4,64).bfloat16())
          for i,(p,o) in enumerate((p,o) for p in core.FORMATS for o in core.OBJECTIVES)]
    search=dict(groups={name:dict(runs=runs)},hashes={name:dict(weight=tensor_hash(weight))})
    result=block_mapping.mapping_result(dict(groups={name:group},model_path="toy"),search,name,samples,5,"cpu",compare=True)
    assert len(result["summary"])==6
    assert all(s["tokens"]==8 and s["samples"]==2 for s in result["summary"])
    assert [d["activation_sha256"] for d in result["documents"]]==[tensor_hash(x[:3]),tensor_hash(x[3:8])]
    assert all(result["counts"][f"{p}/weights"]==10 and result["counts"][f"{p}/input_activations"]==12 for p in core.FORMATS)
    assert result["cache_parity"]


def test_mapping_checkpoint_integrity(tmp_path):
    path=tmp_path/"mapping.json"
    name=core.expected_mapping_names()[0]
    row=dict(mapping=name,documents=[dict(sample_id="d",results=[{}]*6)],summary=[{}]*6)
    packet=dict(identity="run-A",result=row,digest=object_hash(row))
    publish(path,packet)
    original=path.read_bytes()
    with pytest.raises(FileExistsError):
        publish(path,packet)
    with pytest.raises(ValueError):
        checkpoint(path,"run-B",name,["d"])
    with pytest.raises(ValueError):
        checkpoint(path,"run-A",name,["missing"])
    # Failed serialization for an unfinished mapping must not publish a checkpoint.
    with pytest.raises(ValueError):
        publish(tmp_path/"unfinished.json",dict(metric=float("nan")))
    assert not (tmp_path/"unfinished.json").exists() and path.read_bytes()==original
    assert checkpoint(path,"run-A",name,["d"])==row
    packet["result"]["documents"][0]["results"].pop()
    path.write_text(json.dumps(packet))
    with pytest.raises(ValueError):
        checkpoint(path,"run-A",name,["d"])


def test_block_shared_input_lifetime():
    config = Qwen3_5TextConfig(hidden_size=64, num_attention_heads=2, num_key_value_heads=1,
                               head_dim=32, num_hidden_layers=4, layer_types=["linear_attention"]*3+["full_attention"])
    config._attn_implementation = "eager"
    attn = Qwen3_5Attention(config,3).eval().bfloat16()
    language = SimpleNamespace(config=config, rotary_emb=Qwen3_5TextRotaryEmbedding(config))
    weights = core.snapshot_attention_weights(attn)
    x = torch.randn(3,64).bfloat16()
    ctx = core.build_native_position_context(language, x[None])
    observed = []
    handles = [getattr(attn,k).register_forward_pre_hook(lambda _,args:observed.append(args[0])) for k in core.QKV]
    previous = None
    try:
        for fmt, scale, sample in [("MXFP8",1,x),("MXFP4",1,x),("MXFP4",2,x),("MXFP4",2,x+1)]:
            observed.clear()
            calls = []
            def spy(value, proxy, role):
                calls.append((proxy,role))
                return value.clone()
            mode = core.BlockMode("W-only",fmt,"W-only",True)
            core.quantized_block_forward(attn,sample,mode,torch.full((64,),scale,dtype=x.dtype),
                                         weights,*ctx,spy,"cpu")
            assert calls == [(fmt,"input_activations")]*2
            assert len(observed)==3 and all(t is observed[0] for t in observed)
            assert observed[0] is not previous
            assert torch.equal(observed[0], (sample/scale)[None])
            previous = observed[0]
    finally:
        for handle in handles:
            handle.remove()
