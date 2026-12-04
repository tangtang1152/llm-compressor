# Codex task: integrate and run Qwen3.8 MLP C/D Steps 0–4

## Goal

Integrate this package into the latest `qwen3.8-flexsmooth-experiments` branch, then run the Qwen3.8-27B MLP C/D experiment on Ascend. Return code changes as a clean diff/package and the actual NPU/accuracy evidence. Do not modify the completed QKV P0 or OV experiment implementations.

## 1. Repository and patch integration

1. Fetch the latest `tangtang1152/llm-compressor` branch `qwen3.8-flexsmooth-experiments`.
2. The package was authored against `aa9a2717cbdfef154ac6cff9c8b07db8f26c35e0`. Record the actual checked-out HEAD. If it differs, inspect the delta before applying; the patch is additive and should not overwrite existing files.
3. Apply `PATCH.diff` or run `apply.sh` from the package.
4. Run:
   ```bash
   python -m compileall -q experiments/qwen38_flexsmooth
   pytest -q experiments/qwen38_flexsmooth/test_mlp_*.py
   ```
5. Review the code against the actual branch APIs, especially `QwenSequentialRunner`, `loader_options`, `QwenObjective`, `runner_stages`, `export_model.write_merged_checkpoint`, Transformers 5.14.1 `Qwen3_5MLP`/`Qwen3_5RMSNorm`, and the installed CT version. Fix integration mismatches without changing the experiment semantics.
6. Do not commit or push unless explicitly asked.

## 2. Resolve actual input paths

Use the already completed Qwen3.8 P0 artifacts and the prepared dataset. The prepared dataset directory is:

```text
/mnt/share/t50065065/weight/qwen3_8_datasets/
```

Resolve the actual P0 Calibration `cache.json`, P0 Validation `cache.json`, BF16 model path, and Mixed MXFP RTN checkpoint from the existing experiment records. Do not guess checkpoint paths. Confirm both P0 caches refer to the same BF16 model and that model/data hashes still match.

Use fresh output directories under `/mnt/share/t50065065/weight/` (or the existing experiment output convention):

```text
qwen38_mlp_cd_capture/
qwen38_mlp_cd_search/
qwen38_mlp_cd_block/
qwen38_mlp_cd_exports/
```

Do not reuse or overwrite the QKV/OV artifacts.

## 3. Step 0 — mapping and transform acceptance

The package adds:

- `mlp_mapping.py`
- `mlp_block_forward_core.py`
- `test_mlp_*.py`

Verify on the actual loaded Qwen3.8 model:

- Exactly 64 layers resolve.
- C resolves `post_attention_layernorm -> gate_proj/up_proj` for every layer.
- D resolves `up_proj -> down_proj` for every layer.
- Hidden/intermediate widths are 5120/17408.
- The Qwen RMSNorm stored parameter is `gamma - 1`; C uses `(weight + 1) * reciprocal(scale) - 1`.
- D uses `up_proj * reciprocal(scale)` and `down_proj * scale`.
- C+D applies D first, then C.

The package CPU tests already exercise the mathematical transforms. Preserve the hard FP32 NRMSE gate of `5e-5` in Block Forward.

## 4. Step 1 — BF16 Capture

Capture is a single-process sequential run. Use one available physical NPU, with `--device npu:0` inside the process. `auto_offload` requires a **fresh, non-existing** `--offload-dir`; the loader creates it. Do not point it at an existing directory.

Example (replace cache paths and choose an available physical NPU):

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m experiments.qwen38_flexsmooth.mlp_capture \
  --p0-calibration-cache /path/to/p0_calibration/cache.json \
  --p0-validation-cache /path/to/p0_validation/cache.json \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --device npu:0 \
  --device-map auto_offload \
  --offload-dir /mnt/share/t50065065/qwen38_mlp_cd_offload_fresh \
  --tokens 2048
```

If the run is interrupted, rerun with `--resume` and the same paths/options. Do not change `--tokens`, `--validation-cap`, selected layers, model, dataset, or source files when resuming.

The cap is inherited from the P0 Validation prefix manifest if available; otherwise the package defaults to 8192. If the accepted P0 cap needs to be pinned explicitly, pass `--validation-cap N`.

Capture outputs:

- `mlp_capture.json`: model/data/source identities, selected rows, Validation cap, per-layer hashes.
- `layers/layer-XX.pt`: C/D Calibration activations and Validation pre-RMSNorm inputs.
- `progress.json`: durable sample-level progress during Capture.

Acceptance:

- Calibration selected rows exactly 2048 per layer.
- C activation shape `[2048, 5120]`; D activation shape `[2048, 17408]`.
- Validation pre-Norm shape `[retained_tokens, 5120]` per layer.
- All 64 layers complete, finite, BF16, and weight hashes match the BF16 checkpoint.
- Sample IDs/token hashes match the existing P0/data manifests.

## 5. Step 2 — MXFP4 Search

Search has a shared manifest initializer so four disjoint NPU workers can start safely.

Initialize once:

```bash
python -m experiments.qwen38_flexsmooth.mlp_search init \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_search \
  --mappings C D \
  --batch 128 --rows 256 --cache-mib 128
```

Then launch four workers with **disjoint layer ranges** and the same output directory. Replace physical NPU IDs if necessary:

```bash
# Worker 0
ASCEND_RT_VISIBLE_DEVICES=4 python -m experiments.qwen38_flexsmooth.mlp_search run \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_search \
  --device npu:0 --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 --resume

# Worker 1: layers 16–31, physical NPU 5
# Worker 2: layers 32–47, physical NPU 6
# Worker 3: layers 48–63, physical NPU 7
```

All workers pass `--resume` because the shared run manifest has already been initialized. Each worker owns one mapping/layer lock at a time. Alpha-stage checkpoints are written after the 21 alpha candidates; interrupted beta stages can resume from that durable alpha record.

After all workers finish:

```bash
python -m experiments.qwen38_flexsmooth.mlp_search aggregate \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --search-dir /mnt/share/t50065065/weight/qwen38_mlp_cd_search
```

Acceptance:

- 256/256 Search arms complete.
- 42 candidates per arm; alpha and beta stages preserved.
- Both objectives (`W-only`, `W+A`) exist for C and D on every layer.
- Search PT/JSON, scales, capture fingerprints and task manifests validate.
- P1 activation-QDQ cache remains enabled; default 128 MiB is large enough to retain the 2048×17408 BF16 D activation matrix (~71 MiB) in memory.

## 6. Step 3 — Native MLP Block Forward

Initialize the shared manifest:

```bash
python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_search/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_block \
  --init-only
```

Run four workers over disjoint layer ranges. Use `--resume --no-aggregate` for each worker:

```bash
ASCEND_RT_VISIBLE_DEVICES=4 python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_search/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_block \
  --device npu:0 --layers 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
  --resume --no-aggregate
```

Repeat for layers 16–31, 32–47, and 48–63 on other available physical NPUs. Then aggregate once:

```bash
python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_search/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_block \
  --aggregate-only
```

The evaluation uses the actual Transformers `Qwen3_5RMSNorm`/`Qwen3_5MLP` structure. It evaluates NoSmooth, C W-only/W+A, D W-only/W+A, and all four C+D cross-pairs. Activation QDQ is always enabled in Block Forward, including W-only Search labels.

Acceptance:

- All 64 layer results complete.
- Every smooth mode passes FP32 transform equivalence (`NRMSE <= 5e-5`) on the configured Validation samples.
- BF16 equivalence is reported, not silently assumed exact.
- Cache parity is exact.
- Per-layer and pooled NRMSE/NMSE/max-abs/cosine reports are produced.
- Select C-only, D-only and C+D finalists based on pooled and per-layer evidence; do not select solely on Search loss.

## 7. Step 4 — Export and full-model accuracy

Export one selected finalist at a time. Example C+D:

```bash
python -m experiments.qwen38_flexsmooth.mlp_export \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_search/search.pt \
  --mixed-model /path/to/existing/qwen38-27B-mixed-mxfp-rtn \
  --output-model /mnt/share/t50065065/weight/qwen38_mlp_cd_exports/cd-c-wa-d-wa \
  --mapping CD --c-objective W+A --d-objective W+A --device npu:0
```

Other forms:

- C only: `--mapping C --c-objective W+A`
- D only: `--mapping D --d-objective W+A`
- C+D cross-pair: choose each objective independently.

The exporter hard-fails unless:

- Mixed checkpoint geometry matches the BF16 source.
- Mixed config has symmetric group32 MXFP4 W4A4.
- Existing Mixed RTN MLP packed weights dequantize exactly to the installed CT MXFP4 QDQ of the BF16 weights.
- New CT packed weights dequantize exactly to the Block Forward QDQ result.
- Packed/scales shapes and dtypes match the existing Mixed RTN tensors.
- Only MLP gate/up/down packed tensors/scales and C Norm weights are replaced.
- `write_merged_checkpoint` audit passes.

Then use the existing Qwen3.8 vLLM-Ascend deployment and AisBench recipes to evaluate each finalist against the exact same Mixed RTN baseline. At minimum run GPQA Diamond and AIME 2026. Preserve the same model serving settings, prompts/templates, sampling parameters, question order and scoring. Record output checkpoint hashes and complete prediction files.

## 8. Required return package

Return:

1. Git diff and final HEAD.
2. CPU test log.
3. Capture manifest and all 64 layer shard hashes.
4. Search manifest, aggregate PT/JSON, and a count proving 256/256 arms and 42 candidates each.
5. Block Forward `mlp_summary.md`, `mlp_summary.csv`, `mlp_per_layer.csv`, and all layer JSONs.
6. Export manifest and checkpoint audit for each finalist.
7. GPQA Diamond/AIME 2026 prediction artifacts and score comparison against Mixed RTN.
8. A concise recommendation: C, D, C+D, or no gain; include layer-wise exceptions and any search-boundary behavior.

Do not commit/push, change QKV/OV code, or alter the baseline quantization recipe without explicit approval.
