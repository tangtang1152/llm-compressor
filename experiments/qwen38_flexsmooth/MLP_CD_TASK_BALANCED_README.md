# Qwen3.8 MLP C/D task-balanced sampling package

This package adds one controlled sampling experiment to the existing Qwen3.8 MLP C/D pipeline. It is based on the latest GitHub branch checked on 2026-12-05.

- Repository: `tangtang1152/llm-compressor`
- Branch: `qwen3.8-flexsmooth-experiments`
- Checked HEAD: `c36e46977ed7f03ef45f6d9993e633e387a01dab`
- Scope: task-balanced Calibration and Validation sampling for MLP C/D only
- No QKV/OV changes, no runtime changes, no KV Cache work

## Sampling design

Four strata are fixed for this experiment:

| Task stratum | Calibration | Validation |
|---|---:|---:|
| General knowledge and instruction | 512 | 512 |
| Math and logical reasoning | 512 | 512 |
| Code and programming | 512 | 512 |
| Long-context text | 512 | 512 |
| **Total** | **2048** | **2048** |

Within each task stratum:

1. The 512-token quota is distributed as evenly as possible across documents. A short document is capped at its length and the remaining quota is redistributed.
2. Within each selected document, discrete positions are sampled without replacement from equal-width bins spanning the entire document. This spreads samples from the beginning to the end without selecting contiguous windows.
3. Sampling is deterministic for a fixed seed and split.

**Important context guarantee:** every selected document is still passed to the model as its complete sequence. The hook selects activation rows only after the full BF16 causal forward. A selected position therefore retains the contextualized hidden state computed from its preceding document context. The model is not fed isolated token IDs.

The default capture uses full source documents. `--validation-cap` is an optional escape hatch for a memory-limited run; using it means the sampler covers only the retained prefix, not the full original document. Omit it for the intended full-document experiment.

## Storage

Only selected activations are persisted:

- Calibration: C activation `[2048, 5120]` and D activation `[2048, 17408]` per layer.
- Validation: selected pre-RMSNorm MLP inputs `[2048, 5120]` per layer.
- Original document lengths, selected positions, task labels, offsets, hashes and sample identities are kept in manifests.

The stored activation payload is approximately 6.75 GiB across 64 layers, excluding metadata and checkpoint overhead. The model still performs a full forward on each selected document, so peak runtime memory depends on the longest document in the split.

## Task metadata

The sampler first tries to infer the task stratum from prepared JSONL metadata (`task_type`, `task_category`, `category`, `domain`, `dataset`, `source`, etc.) and known dataset names. It deliberately fails rather than guessing when a sample cannot be classified.

If inference is insufficient, create a task-map template:

```bash
python -m experiments.qwen38_flexsmooth.mlp_sampling inspect \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map.json
```

Fill each `task_type` with exactly one of `general`, `math`, `code`, or `long_text`, then pass `--task-map` to Capture. The template contains sample IDs and available metadata to make classification auditable.

## Apply

From the LLMC repository root:

```bash
python /path/to/package/apply.py --repo .
```

The script checks the branch and pinned HEAD, requires exact source anchors, refuses to overwrite new files, and patches only:

- `experiments/qwen38_flexsmooth/mlp_capture.py`
- `experiments/qwen38_flexsmooth/mlp_block_forward.py`
- `experiments/qwen38_flexsmooth/test_mlp_capture_packet.py`

It adds:

- `mlp_sampling.py`
- `mlp_retarget_search.py`
- `test_mlp_sampling.py`

If the branch HEAD has advanced beyond the pinned commit, inspect the diff first and use `--allow-newer-head` only after confirming the exact anchors remain valid.

## Capture command

Resolve the existing P0 cache paths and model path from the actual experiment artifacts; do not guess them.

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m experiments.qwen38_flexsmooth.mlp_capture \
  --p0-calibration-cache /path/to/p0_calibration/cache.json \
  --p0-validation-cache /path/to/p0_validation/cache.json \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --device npu:0 \
  --device-map auto_offload \
  --offload-dir /mnt/share/t50065065/qwen38_mlp_cd_task_balanced_offload_fresh \
  --tokens 2048 --seed 42
```

Omit `--validation-cap` to sample across the full original document. Add `--task-map /path/to/qwen38_mlp_cd_task_map.json` only if metadata inference cannot classify all samples. The same task-map file is used for both splits.

The Capture manifest records:

- `selection`: Calibration's task-balanced plan and 512-token task quotas.
- `validation_selection`: Validation's independent plan and quotas.
- `task_map_sha256`, seed, task labels, document-level selected counts and selected positions.

Each layer shard contains only the selected C/D and Validation rows. Resume is safe only with identical model, dataset, task map, source code, token budget, seed and validation cap.

## A/B experiment: same Validation for both searches

The A/B comparison should isolate the Calibration sampling policy. Do not compare the old Search on its old Validation against the new Search on the new Validation.

- **A:** existing global-token Calibration Search result (old scales).
- **B:** new task-balanced Calibration Search result.
- **Shared evaluation set:** the new 2048-token task-balanced Validation capture.

First locate the previous systematic-sampling C/D Capture and its complete `search.pt`. Verify the old run's manifest says `systematic_evenly_spaced_v1` (or otherwise document its actual policy). Do not use a different BF16 model checkpoint.

Rebind the old Search result to the new Capture's Validation view without changing any scale values:

```bash
python -m experiments.qwen38_flexsmooth.mlp_retarget_search \
  --old-capture /path/to/old_global_token_capture \
  --new-capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /path/to/old_global_token_search/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_A_old_scales.pt
```

The retargeter hard-fails unless the old/new captures have identical BF16 checkpoint fingerprints, layer geometry and the Search implementation fingerprint. It checks every C/D scale shape and positivity. It changes only the capture binding/provenance in a copy of `search.pt`; it does not modify the scales.

Then run the ordinary C/D Search on the new Capture (B), using the existing 256 arms / 42 candidates per arm / 4-worker layer partition workflow. Aggregate to `search.pt`.

Run Block Forward twice against the same new Capture:

```bash
# A: old global-token scales, new task-balanced Validation
python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_A_old_scales.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_block_A

# B: task-balanced Calibration scales, same Validation
python -m experiments.qwen38_flexsmooth.mlp_block_forward \
  --capture /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_capture \
  --search /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_search_B/search.pt \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_balanced_block_B
```

Use the existing four-worker block-forward procedure for 64 layers. The updated Block Forward writes `mlp_task_summary.csv` in addition to the existing overall and per-layer reports. Each per-layer JSON also carries `task_type` on every Validation document.

## Interpretation constraints

This changes the sampling distribution only. It does **not** change `QwenObjective`, `amax`, the W-only/W+A definitions, the 42-candidate grid, MXFP4 QDQ, or Block Forward math. Equal token counts per task make the sample counts balanced; they do not force the loss terms to have identical numeric weight because the existing NMSE still pools squared error and reference energy. Global channel `amax` is still computed across the selected 2048 rows.

The experiment answers whether task/document-balanced discrete sampling finds better C/D scales than the prior global-token sample. It does not claim the four task quotas equal production traffic proportions.

## Final evaluation

After A/B Block Forward:

1. Compare overall pooled metrics, equal-layer mean metrics, and `mlp_task_summary.csv` by task.
2. Inspect per-layer JSON only for layers that show meaningful regressions or improvements.
3. Select the strongest A and B finalist modes from Block Forward, not Search loss alone.
4. Export each finalist into a copy of the same Mixed MXFP RTN baseline using the existing `mlp_export` path.
5. Run the established full-model GPQA Diamond and AIME 2026 evaluation recipes with identical serving and scoring settings. Compare against the established Mixed RTN baseline and, if practical, compare A and B finalists directly.

Do not change QKV/OV, runtime code, model config, or the baseline quantization recipe in this experiment.
