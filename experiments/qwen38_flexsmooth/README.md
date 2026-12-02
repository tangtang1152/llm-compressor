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

### Prepared datasets and layer shards

Pass `--dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets` in place
of `--data` for the formal capture. This mode reads the two prepared JSONL
manifests and their token files, verifies each sample ID, token hash, length
and unpadded mask, and uses all tokens in their original split. The token and
context limits apply only to the older single-corpus `--data` mode.

Use the resulting `cache.json` as `--cache` for search and evaluate. The index
is published after all shards have been completed. Each layer directory holds
one concatenated Q/K/V weight tensor and separate calibration and validation
activation files. The three projections must receive identical inputs before
one sample is appended. Samples are contiguous rows in capture order. The
index records sample IDs, row offsets, actual lengths, token hashes, split
dataset hashes, model config and checkpoint file hashes, tensor dtype and
shape information, and SHA-256 for each shard and each activation sample.
The pinned P0 schema-1 capture is also accepted.

| Split | Samples | Tokens | BF16 activations across 16 layers |
| --- | ---: | ---: | ---: |
| Calibration | 58 | 129695 | 19.79 GiB |
| Validation | 32 | 136146 | 20.77 GiB |

The 40.56 GiB total covers shared activations alone (`tokens × 5120 × 2 × 16`
bytes). The 16 concatenated weight tensors add 2.19 GiB. Search verifies and
memory-maps the current calibration and weight shards on first access. It keeps
one layer's CPU reference outputs at a time (about 3.46 GiB at the formal
calibration size). Capture runs each prepared sample at its true length;
attention workspace still depends on the longest sample.

### Candidate-local QDQ reuse

Search defaults to the historical P1 slab-major evaluator. Each weight slab is
scaled and QDQ'd once per candidate and reused for all token batches. W-only
does no activation QDQ. In W+A, each scaled and QDQ'd activation batch serves
all weight slabs. Each assessment creates its own store, scoped to the current
mapping, candidate, proxy and quantization specification.

`--cache-mib` (default 64) sets the activation-cache payload budget. When the
whole mapping fits, batches stay on the execution device. Otherwise, batches
are written and read individually in a private temporary directory and removed
after the candidate, including on failure. The batch itself must fit the
budget. `--cache-dir` selects an existing parent for these temporary files.
For the formal calibration split, allow about 1.24 GiB of scratch per concurrent
candidate plus serialization overhead. This budget excludes weight slabs,
reference outputs, GEMM workspace and CT's own temporaries. Use
`--no-activation-cache` to measure the same slab-major computation with reuse
disabled.

## Validation Block Forward: frozen-scale full-attention evaluation

The numerical path remains in `block_forward.py`, `block_forward_core.py`, and
`block_mapping.py`. The runtime wrapper below only changes result metadata,
worker scheduling, checkpoint attribution, and execution reporting. It reuses
the frozen Search scales and the captured Validation activations.

Use the shared runtime entry point for all stages:

```bash
python -m experiments.qwen38_flexsmooth.block_forward_runtime prepare \
  --output /path/to/block-forward \
  --validation /path/to/validation/cache.json \
  --calibration /path/to/calibration/cache.json \
  --search /path/to/search/search.pt \
  --dataset /path/to/prepared-datasets

python -m experiments.qwen38_flexsmooth.block_forward_runtime gate \
  --output /path/to/block-forward

# Two physical NPUs
python -m experiments.qwen38_flexsmooth.block_forward_runtime run \
  --output /path/to/block-forward --cards 4 5

# Four physical NPUs; add --resume when continuing an existing run
python -m experiments.qwen38_flexsmooth.block_forward_runtime run \
  --output /path/to/block-forward --cards 4 5 6 7 --resume
```

The compatibility launcher `experiments/qwen38_flexsmooth/scripts/run-two.py`
defaults to physical NPUs 4 and 5, accepts `--cards` to override that list, and
no longer reads an external `resume-smoke.txt` file. It resumes existing
checkpoints by default; pass `--no-resume` to refuse existing output.

Each newly written mapping checkpoint records the physical NPU, worker PID,
phase, complete mapping assignment, and a digest of that attribution.
`execution_manifest.json` records the requested and actually used physical
NPUs, worker process exit codes, log paths, mapping-to-worker attribution,
frozen input/manifest hashes, and the runtime source hash. Checkpoints created
by the older launcher remain resumable; because they lack worker metadata,
their physical NPU attribution is explicitly marked as unavailable rather
than inferred.

Formal mapping results use `cache_parity_status` with `passed` or `not_run`.
The companion `cache_parity` field is `true` when the independent uncached
comparison ran and passed, and `null` when it was not run. A failed comparison
still raises and cannot be published as a completed mapping. The independent
Cache Parity preflight remains recorded separately under `preflight/`.

The wrapper deliberately leaves the original numerical modules and their
source fingerprints unchanged. It does not change the six evaluation modes,
QDQ implementation, frozen scales, document prefixes, or attention execution.


To normalize existing legacy mapping checkpoints without rerunning any NPU
work, first perform a dry run and then explicitly apply the migration:

```bash
python -m experiments.qwen38_flexsmooth.migrate_cache_parity \
  --output /path/to/block-forward --phase both
python -m experiments.qwen38_flexsmooth.migrate_cache_parity \
  --output /path/to/block-forward --phase both --apply
```

The migration verifies each checkpoint digest, backs up every changed JSON
file, changes only the parity metadata and its digest, and regenerates
`SHA256SUMS`.
