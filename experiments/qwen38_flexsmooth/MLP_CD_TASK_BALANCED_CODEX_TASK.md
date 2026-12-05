# Codex task — final task-balanced MLP C/D experiment

## Goal

Apply this package to the latest `qwen3.8-flexsmooth-experiments` branch and run one final A/B experiment comparing the previous global-token Calibration against task-balanced discrete sampling. The final output should be a clean code diff/package plus actual NPU, Block Forward, export and full-model accuracy evidence.

Pinned baseline checked: `c36e46977ed7f03ef45f6d9993e633e387a01dab`.

## 1. Integrate and test

1. Fetch latest branch and record HEAD. Apply `apply.py` from the package. If HEAD moved, inspect branch changes and use `--allow-newer-head` only if all exact anchors still match.
2. Run:
   ```bash
   python -m compileall -q experiments/qwen38_flexsmooth
   pytest -q experiments/qwen38_flexsmooth/test_mlp_*.py
   ```
3. Do not alter the existing Search objective, search grid, C/D transform, QDQ implementation, QKV P0 or OV code.

## 2. Resolve data categories

Prepared data directory:

```text
/mnt/share/t50065065/weight/qwen3_8_datasets/
```

The four strata are `general`, `math`, `code`, `long_text`.

Try the built-in metadata inference first. If it cannot classify every Calibration and Validation sample, run:

```bash
python -m experiments.qwen38_flexsmooth.mlp_sampling inspect \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map.json
```

Inspect the generated sample IDs and metadata; fill every `task_type` explicitly. Do not infer category from arbitrary text content or silently assign unknown rows to `general`. Confirm each split has enough documents/tokens to supply 512 tokens per task. Save the task-map SHA256 with the run record.

## 3. Step 1 — new task-balanced Capture

Resolve the actual P0 Calibration/Validation cache paths and original BF16 checkpoint from prior experiment manifests. Verify both P0 caches refer to the same model and the prepared dataset hashes still match.

Use a fresh output directory and fresh offload directory:

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m experiments.qwen38_flexsmooth.mlp_capture \
  --p0-calibration-cache /actual/path/p0_calibration/cache.json \
  --p0-validation-cache /actual/path/p0_validation/cache.json \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --device npu:0 --device-map auto_offload \
  --offload-dir /mnt/share/t50065065/qwen38_mlp_cd_task_balanced_offload_fresh \
  --tokens 2048 --seed 42 \
  --task-map /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map.json
```

Omit `--task-map` if metadata inference fully succeeds. Omit `--validation-cap` to cover full original documents. If the full-document forward fails due sequence memory, stop and report the offending sample/length before changing the cap; a cap changes the intended global-position coverage.

Expected selection:

- Calibration: 512 tokens per task, total 2048.
- Validation: 512 tokens per task, total 2048.
- Within each task, token counts distributed as evenly as possible over its documents.
- Within each selected document, discrete no-replacement positions spread over the entire document.
- Full document input_ids are forwarded; only selected C/D rows and selected Validation pre-Norm rows are persisted.
- All 64 layers, BF16, finite, weight hashes matching the original BF16 checkpoint.

Check `mlp_capture.json` for `selection`, `validation_selection`, exact task counts, document counts, selected positions and hashes. Verify every layer has C `[2048,5120]`, D `[2048,17408]`, and Validation pre-Norm `[2048,5120]`.

## 4. Step 2 — fair A/B Search comparison

A is the prior global-token Search; B is the new task-balanced Search.

First locate the previous C/D Capture and aggregated Search result. Verify it is the previous global-token run and record its manifest/search hashes. Do not guess paths. If the prior Search sources or checkpoint do not match the current branch/model, stop and report why the paired comparison cannot be made.

Retarget A scales to the new Capture's Validation view:

```bash
python -m experiments.qwen38_flexsmooth.mlp_retarget_search \
  --old-capture /actual/path/old_global_token_capture \
  --new-capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /actual/path/old_global_token_search/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_A_old_scales.pt
```

The tool must pass exact model-file fingerprints, layer geometry, source fingerprint and all 256 C/D scale shape/value checks. It does not rerun or alter A Search; it only binds those old scales to the new balanced Validation Capture.

Run B Search using the existing four-worker procedure:

```bash
python -m experiments.qwen38_flexsmooth.mlp_search init \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_B \
  --mappings C D --batch 128 --rows 256 --cache-mib 128
```

Then launch 4 workers on disjoint layer ranges (0–15, 16–31, 32–47, 48–63) and aggregate:

```bash
python -m experiments.qwen38_flexsmooth.mlp_search aggregate \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search-dir /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_B
```

Acceptance: 256/256 arms, 42 candidates each, both objectives for C and D, and all manifests/checksums valid.

## 5. Step 3 — evaluate both scale sets on identical Validation

Run Block Forward A and B against the exact same new Capture:

```bash
python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_A_old_scales.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_block_A

python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_B/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_block_B
```

Use the established 4-worker block-forward split for 64 layers. Each run must complete all layers and pass the FP32 equivalence gate. Compare:

- `mlp_summary.csv` and `mlp_per_layer.csv`.
- New `mlp_task_summary.csv` for General/Math/Code/LongText.
- Per-layer JSON only where the summary shows meaningful gain/regression.
- Same NoSmooth baseline and same 2048-token Validation rows for A and B.

Do not compare A's old full Validation report against B's new balanced Validation report as the primary A/B; that would confound Search sampling and Validation sampling.

## 6. Step 4 — export and full-model accuracy

Select one strongest finalist from A and one from B based on Block Forward, including task-level regressions. Export each into a separate copy of the same existing Mixed MXFP RTN checkpoint. Reuse the existing `mlp_export` command and hard parity gates; do not change the baseline quantization recipe.

Run the established vLLM-Ascend/AisBench GPQA Diamond and AIME 2026 evaluations on:

- Original Mixed MXFP RTN baseline.
- A finalist.
- B finalist.

Keep serving parameters, prompt templates, scoring, question order and model checkpoint provenance identical. If one method is clearly worse at Block Forward, document the reason before deciding whether to spend the full-model evaluation budget.

## 7. Return only core evidence

Return:

1. Final HEAD and code diff.
2. CPU test result.
3. Capture task quotas and per-document allocation summary.
4. Search summary (256 arms, candidates, selected alpha/beta and boundary counts).
5. A/B Block Forward overall and task-wise results, plus only exceptional per-layer JSONs.
6. Export parity/audit result.
7. GPQA Diamond/AIME score deltas against Mixed RTN.
8. A short conclusion: whether task-balanced sampling improved scale quality and whether the improvement transferred to full-model accuracy.

Do not commit/push unless explicitly asked.
