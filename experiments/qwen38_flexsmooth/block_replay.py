"""Independent BF16 replay gate using the original model and token inputs."""

import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForImageTextToText

from llmcompressor.utils import load_context
from llmcompressor.modifiers.transform.flex_smooth.qwen35 import qwen35_full_attention_qkv_mappings
from experiments.flexsmooth_proxy.offload import loader_options
from . import block_forward_core as core
from .block_mapping import load_attention
from .offload import QwenSequentialRunner


@torch.inference_mode()
def replay(cache, tokens, cap, device, save):
    samples = cache["samples"]["validation"]
    indices = sorted({min(range(len(samples)), key=lambda i:samples[i]["length"]),
                      max(range(len(samples)), key=lambda i:samples[i]["length"])})
    reports = []
    with tempfile.TemporaryDirectory(prefix="qwen-block-replay-") as scratch:
        options = loader_options(torch.bfloat16, str(Path(scratch)/"weights"), cache["loading"]["max_memory"])
        with load_context(model_cls=AutoModelForImageTextToText):
            model = AutoModelForImageTextToText.from_pretrained(cache["model_path"], **options).eval()
        plan = qwen35_full_attention_qkv_mappings(model)
        for i in indices:
            sample = samples[i]
            ids = torch.tensor([tokens[i][2][:min(cap, sample["length"])]])
            batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids))
            runner = QwenSequentialRunner(model, [batch], plan, device)
            captured = {}
            handles = []
            for m in plan:
                def hook(module, args, kw, result, name=m.source):
                    x = kw["hidden_states"] if "hidden_states" in kw else args[0]
                    captured[name] = (x.detach().cpu(), result[0].detach().cpu())
                module = model.get_submodule(m.consumers[0].rsplit(".", 1)[0])
                handles.append(module.register_forward_hook(hook, with_kwargs=True))
            try:
                runner.run([batch], lambda _: None)
            finally:
                for h in handles:
                    h.remove()
            for m in plan:
                attention, language = load_attention(cache["model_path"], m.source, device)
                x = core.sample_activation_view(cache["groups"][m.source]["validation"], sample, cap)
                ctx = core.build_native_position_context(language, x.to(device)[None])
                y = core.bf16_block_reference(attention, x, *ctx, device)
                orig, ref = captured.pop(m.source)
                metrics = core.MetricAccumulator().update(ref, y)
                row = dict(sample_id=sample["sample_id"], mapping=m.source, shape=list(y.shape),
                           dtype=str(y.dtype), input_equal=torch.equal(x[None], orig),
                           output_equal=torch.equal(y.cpu(), ref), **metrics)
                bypass = core.quantized_block_forward(attention, x, core.BlockMode("identity","MXFP8","W-only",True),
                          torch.ones(x.shape[1],dtype=x.dtype), {k:getattr(attention,k).weight for k in core.LINEARS},
                          *ctx, lambda t,*args:t, device)
                row["identity_equal"] = torch.equal(bypass.cpu(), ref)
                reports.append(row)
                save(reports)
                if not row["identity_equal"] or not row["output_equal"] or not row["input_equal"]:
                    raise ValueError(f"BF16 replay mismatch: {row}")
    return reports
