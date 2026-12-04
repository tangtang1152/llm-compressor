# Qwen3.8-27B MLP C/D FlexSmooth experiment package

This is an experiment-only implementation for the next Qwen3.8-27B stage. It adds **C (MLP Norm-Linear)** and **D (MLP Up-Down)** end to end, reusing the current `qwen3.8-flexsmooth-experiments` infrastructure.

## Frozen source baseline

- Repository: `tangtang1152/llm-compressor`
- Branch: `qwen3.8-flexsmooth-experiments`
- GitHub HEAD checked: `aa9a2717cbdfef154ac6cff9c8b07db8f26c35e0`
- Transformers reference: 5.14.1 Qwen3.5/Qwen3.8 implementation
- Intended CT runtime: the project's existing compressed-tensors MXFP4 group32 path

The package adds new `experiments/qwen38_flexsmooth/mlp_*.py` modules and tests. It does **not** modify the production FlexSmooth modifier, the existing QKV P0 implementation, the OV implementation, or model/runtime source code.

## What is implemented

| Stage | Implementation |
|---|---|
| Step 0 | C/D Resolver for all 64 decoder layers; C, D and C+D transforms; Qwen RMSNorm `weight = gamma - 1` handling; FP32 equivalence tests |
| Step 1 | Sequential BF16 Capture; 2048-row Calibration C/D activations; Validation pre-RMSNorm inputs; sample-level atomic checkpoints and resume; per-layer aggregate shards |
| Step 2 | MXFP4 W-only/W+A Search; 21 alpha + 21 beta candidates; existing `QwenObjective` and staged search; P1 activation-QDQ cache; mapping-level NPU workers; durable alpha-stage checkpoints |
| Step 3 | Native Qwen3_5MLP Block Forward; NoSmooth, C, D and four C+D objective pairings; BF16/FP32 equivalence; actual MXFP4 weight and activation QDQ; per-layer and pooled reports |
| Step 4 | Export into a copy of the existing Mixed MXFP RTN checkpoint; CT MXFP4 pack/depack parity; baseline packed-weight parity; checkpoint audit; export manifest |

The package does not run the final vLLM-Ascend/AisBench full-model evaluation. Codex should use the existing deployment and GPQA Diamond/AIME 2026 evaluation recipes after selecting finalists from Block Forward.

## Mapping definitions

**C — Norm-Linear**

```text
post_attention_layernorm
       ├── gate_proj
       └── up_proj
```

For scale `s_C`:

- RMSNorm effective gamma is transformed by `gamma' = gamma * reciprocal(s_C)`.
- Since Qwen stores `weight = gamma - 1`, the stored parameter becomes `(weight + 1) * reciprocal(s_C) - 1`.
- `gate_proj.weight` and `up_proj.weight` are multiplied by `s_C` on their input-channel axis.
- gate/up share one scale vector and one Search objective.

**D — Up-Down**

```text
SiLU(gate_proj(x)) * up_proj(x) -> down_proj
```

For scale `s_D`:

- `up_proj.weight` (and bias if present) is multiplied by `reciprocal(s_D)` on its output-channel axis.
- `down_proj.weight` is multiplied by `s_D` on its input-channel axis.
- Search Activation is the actual BF16 `down_proj` input, i.e. the gated product, not `up_proj` output.

**C+D** applies D first and C second, matching ModelSlim's Up-Down-before-Norm-Linear fusion priority. The two searches remain independent; Block Forward measures the combined result, including their interaction.

## Search and Block Forward scope

- 64 layers, both Full-Attention and GDN layers.
- MXFP4 symmetric group32 weights and dynamic group32 activations.
- Calibration Search rows: 2048, selected with the same systematic-evenly-spaced policy as the existing runner.
- Search arms: `64 layers × 2 mappings × 2 objectives = 256`.
- Candidates per arm: 42 (21 alpha-stage + 21 beta-stage).
- Total candidate evaluations: 10,752.
- Block Forward modes: NoSmooth; C W-only/W+A; D W-only/W+A; four C+D pairings.
- Block Forward applies Activation QDQ in every mode, including W-only Search labels, consistent with the existing Qwen P0/OV evaluation convention.
- FP32 transform-equivalence gate: NRMSE `<= 5e-5`.

## Capture storage strategy

Calibration stores only selected C and D activation rows (2048 rows per layer). Validation stores the **pre-RMSNorm** input per layer and per document. Block Forward recomputes the native Qwen RMSNorm and MLP from that input, so it does not need to persist the much larger Validation down-projection activation.

The Validation prefix cap is inherited from the P0 Validation cache when that cache has a `validation_prefix` manifest. Otherwise the default cap is 8192 tokens per document; Codex can pass `--validation-cap` explicitly. Validation storage is disk-heavy but the capture is sequential and saves one layer/sample shard at a time. At the uncapped 136,146-token Validation size, pre-RMSNorm storage would be about 83 GiB (`tokens × 5120 × 2 bytes × 64 layers`); the inherited/default prefix cap reduces this.

## Apply to the repository

From the target repository root:

```bash
bash /path/to/qwen38_mlp_cd_package/apply.sh
```

The script checks the branch, prints the pinned baseline SHA, runs `git apply --check`, then applies `PATCH.diff`. It refuses to overwrite existing files. If the branch has advanced, inspect the new HEAD and apply the additive patch only after confirming no filename collision.

## CPU acceptance tests

The package was syntax-compiled and tested in the local CPU environment:

```bash
cd /path/to/qwen38_mlp_cd_package
python run_cpu_tests.py
```

Expected result at package creation: **18 passed**. These tests cover mapping geometry (including all 64 Qwen3.8 layers on meta tensors), C/D/C+D FP32 equivalence, gamma-minus-one RMSNorm scaling, bias rules, capture-shard integrity, Search task/candidate layout, W4A4 config gates, and QDQ/metric primitives.

No NPU execution, Transformers model loading, CT packer execution, model export, serving, or AisBench accuracy run has been performed in this package-building environment. Those are the Codex/NPU integration gates below.

## Important hard-fail gates

1. Capture must use the original BF16 Qwen3.8-27B checkpoint and must match both existing P0 cache model fingerprints.
2. Calibration/Validation data hashes and sample identities must match the existing prepared datasets/P0 captures.
3. Search uses the existing `QwenObjective`; do not replace it with a new objective or alter the 42-candidate staged search.
4. Block Forward must use the actual Transformers `Qwen3_5MLP` and `Qwen3_5RMSNorm` implementations.
5. Export must prove that the existing Mixed RTN MLP packed weights dequantize exactly to the current CT MXFP4 QDQ baseline. If this fails, stop and diagnose; do not silently repack with another quantizer.
6. Export may change only MLP gate/up/down MXFP4 tensors and, for C-containing variants, the corresponding `post_attention_layernorm.weight`. Attention, GDN, MTP, vision, embedding, and all other tensors must remain unchanged.
7. Full-model accuracy must use the same AisBench datasets, prompts/templates, sampling settings, and baseline checkpoint as the established Mixed RTN result.
