# Qwen3.8-27B FlexSmooth experiments

This package is isolated from the historical GLM-5.2 experiments in
`experiments/flexsmooth_proxy`. It reuses their already implemented
compressed-tensors MXFP4/MXFP8 QDQ, W-only/W+A search, held-out evaluation,
and candidate-performance code. It does not add an INT8 proxy or modify the
GLM-5.2 capture/search results.

## Audited model contract

- Checkpoint architecture: `Qwen3_5ForConditionalGeneration`.
- Transformers module root: `model.language_model.layers`.
- Decoder layout: 64 layers; 16 executed `full_attention` layers and 48
  `linear_attention` (GDN) layers.
- Layer type is read from `config.text_config.layer_types` and cross-checked
  against each decoder layer's `block_type`/`layer_type`. The fallback uses
  `full_attention_interval` only when `layer_types` is absent.
- Qwen3.5 RMSNorm stores an offset parameter and computes
  `normalized_x * (1 + weight)`. Norm-to-linear scale application must therefore
  use `(1 + weight) / scale - 1`, not `weight / scale`.

## P0: official Full Attention QKV path

The initial supported mapping is only:

`model.language_model.layers.{i}.input_layernorm -> self_attn.{q_proj,k_proj,v_proj}`

It is resolved only for layers that actually execute Full Attention. All three
consumer inputs are hooked and checked for exact equality; one shared activation
matrix is stored per mapping. Search defaults to MXFP8 and evaluates W-only and
W+A. The existing proxy uses compressed-tensors' MXFP8 quantization arguments
and QDQ implementation; no local rounding/scale implementation is introduced.

The sequential capture runner treats each decoder layer as one target. It runs
one layer at a time and stops after the last selected Full Attention layer,
which preserves the real preceding GDN/MLP computations while bounding resident
weights. It loads the text path through `AutoModelForImageTextToText` and uses
text-only tokenizer inputs; vision/image branches are intentionally outside P0.
The output is a schema-1 cache compatible with the existing Objective and
evaluation implementation, with an additional Qwen experiment manifest and
hashes for the dataset and all Qwen/shared capture source files.

## Baseline quantization policy recorded by the manifest

- Dense MLP `gate_proj`, `up_proj`, `down_proj`: MXFP4 W4A4.
- Full Attention Q/K/V/O: MXFP8 W8A8.
- GDN `in_proj_qkv`, `in_proj_z`, `out_proj`: MXFP8 W8A8.
- GDN `in_proj_a`, `in_proj_b`: BF16.
- MTP: BF16.

This is the user's mixed-MXFP RTN baseline policy, not a claim that every item
is already covered by P0 FlexSmooth.

## P1: planned mappings, deliberately not enabled by P0

- GDN input: `input_layernorm` to `in_proj_qkv`, `in_proj_z`, `in_proj_a`,
  `in_proj_b`. The `a`/`b` weights remain BF16 but still require compensation
  when the shared input is transformed; they must not be QDQ'd in the MXFP8
  proxy objective. Full Attention and GDN target formats may later be compared
  under both MXFP8 and MXFP4; MLP remains MXFP4 only.
- GDN output: `linear_attn.norm` to `linear_attn.out_proj`.
- MLP norm-linear: `post_attention_layernorm` to `gate_proj` and `up_proj`.
- MLP up-down: `up_proj`/`gate_proj` to `down_proj`.
- Full Attention V/O: requires explicit GQA head-repeat geometry and is not
  inferred from the ordinary QKV mapping.

P1 mappings are metadata only until their separate capture, compensation, and
full-block equivalence tests are implemented. No QuaRot, AWQ, MLP MXFP8, or
sensitivity-based layer selection is included here.

## Capture/search/evaluate

Run from the LLMC repository root with the target environment installed:

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m experiments.qwen38_flexsmooth.run capture \
  --model-path /path/to/Qwen3.8-27B \
  --data /path/to/calibration.json \
  --device npu:0 --device-map auto_offload \
  --offload-dir /path/to/new-qwen38-offload \
  --dtype bfloat16 --tokens 2048 --context 2048 \
  --output /path/to/new-qwen38-p0/capture

python -m experiments.qwen38_flexsmooth.run search \
  --cache /path/to/new-qwen38-p0/capture/cache.pt \
  --device npu:0 --proxies MXFP8 --batch 128 --rows 256 \
  --output /path/to/new-qwen38-p0/search

python -m experiments.qwen38_flexsmooth.run evaluate \
  --cache /path/to/new-qwen38-p0/capture/cache.pt \
  --search /path/to/new-qwen38-p0/search/search.pt \
  --device npu:0 --batch 128 --rows 256 \
  --output /path/to/new-qwen38-p0/evaluation
```

All output directories must be new/empty. Use `--layers` for a small explicit
smoke subset; the default captures all 16 Full Attention layers. Search defaults
to MXFP8 only and reuses the existing 42-candidate W-only/W+A implementation.
The existing evaluation reports both MXFP4 and MXFP8 reconstruction metrics;
P0 conclusions must be based on the MXFP8 target corresponding to the selected
proxy. No real Qwen3.8 NPU capture or search is claimed by this code change.
