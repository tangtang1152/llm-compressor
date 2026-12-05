# Qwen3.8 MLP C/D — experiment-only General + LongText Calibration supplement

This is an **incremental patch on top of the previous task-balanced MLP C/D package**. It does not reapply or replace that package.

- Repository: `tangtang1152/llm-compressor`
- Branch: `qwen3.8-flexsmooth-experiments`
- Expected Git HEAD: `c36e46977ed7f03ef45f6d9993e633e387a01dab`
- Required worktree state: previous task-balanced C/D integration is already applied and its 36 CPU tests pass.
- Scope: create an experiment-only repartition of the existing Validation documents for MLP C/D.
- No QKV/OV/runtime/production/model changes.

## 1. Experimental split

The original prepared Calibration and Validation files remain untouched. The existing Validation set has 32 documents: 8 per task. This experiment creates a separate manifest that moves only a small subset of General and LongText documents into a **C/D-only Calibration view**.

| Source/task | Original docs | C/D Calibration view | Held-out Validation |
|---|---:|---:|---:|
| Original Calibration — Math | 17 candidate labels | 17 | 0 |
| Original Calibration — Code | 41 candidate labels | 41 | 0 |
| Validation — General | 8 | 4 | 4 |
| Validation — Math | 8 | 0 | 8 |
| Validation — Code | 8 | 0 | 8 |
| Validation — LongBench-E | 4 | 2 | 2 |
| Validation — RULER | 4 | 2 | 2 |
| **Total Calibration view** | — | **66** | — |
| **Total held-out Validation** | — | — | **24** |

The LongText split deliberately preserves both sources: two LongBench-E documents go to the Calibration supplement and two remain held out; the same 2/2 split is used for RULER.

### Token budget

Both sides use the already agreed 2,048-token budget:

| Task | Calibration tokens | Validation tokens |
|---|---:|---:|
| General | 512 | 512 |
| Math | 512 | 512 |
| Code | 512 | 512 |
| LongText | 512 | 512 |
| **Total** | **2,048** | **2,048** |

Within each task, the 512 tokens are distributed as evenly as possible over the documents. Within each document, selected positions are discrete, unique and spread across equal-width bins covering the full document.

## 2. What is and is not stored

- The model still receives each selected document as its **complete token sequence**. The selected hidden states therefore retain the causal context of preceding tokens; tokens are not forwarded in isolation.
- Only the selected activation rows are retained. No full-sequence C/D activation matrices are written.
- Per layer, the final Capture contains exactly:
  - Calibration C: `[2048, 5120]` BF16
  - Calibration D: `[2048, 17408]` BF16
  - Validation pre-RMSNorm input: `[2048, 5120]` BF16
- The selected sample positions, source split, task labels, token hashes and document lengths are recorded in the Capture manifest.
- Per-document activation packets are deleted after aggregation by default. Do not pass `--keep-samples`.
- The original 58-document Calibration and 32-document Validation JSONL files are not rewritten. The new split manifest and Capture live in a new experiment-only output directory.
- No KV Cache capture or KV Cache quantization is introduced.

## 3. Apply the incremental code change

Run this from the existing LLMC checkout. Do **not** run the previous package's `apply.py` again.

```bash
python /path/to/package/apply_incremental.py --repo .
python -m compileall -q experiments/qwen38_flexsmooth
pytest -q experiments/qwen38_flexsmooth/test_mlp_*.py
```

The apply script checks the expected branch/HEAD and confirms that the previous task-balanced code, selected-row capture and task-level Block Forward report are already present. It patches only:

- `experiments/qwen38_flexsmooth/mlp_sampling.py`
- `experiments/qwen38_flexsmooth/mlp_capture.py`
- `experiments/qwen38_flexsmooth/mlp_block_forward.py`

It adds:

- `mlp_experiment_split.py`
- `test_mlp_experiment_split.py`
- two experiment instructions under `experiments/qwen38_flexsmooth/`

It refuses to overwrite an existing file or apply over an unrecognized source state.

## 4. Prepare an experiment-only task map

The package includes `calibration_task_labels.json`, a content-review candidate for the original 58 `qwen3_cot_vlm_text` samples (17 Math, 41 Code). It is not upstream metadata. The merge command checks that the task-map IDs are exactly `cal-001` through `cal-058`, and that each `source_row` matches the numeric ID. It writes a new task map; it never overwrites the original.

```bash
python -m experiments.qwen38_flexsmooth.mlp_experiment_split merge-calibration-labels \
  --task-map /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map.json \
  --calibration-labels experiments/qwen38_flexsmooth/calibration_task_labels.json \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map_experiment.json
```

The original Validation labels are preserved. The merge fails on ID mismatch or conflicting existing Math/Code labels.

## 5. Split Validation without changing the source dataset

```bash
python -m experiments.qwen38_flexsmooth.mlp_experiment_split split-validation \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --task-map /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map_experiment.json \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_validation_repartition.json \
  --seed 42
```

The command requires exactly 8 documents per task and identifies LongBench-E/RULER from prepared source metadata or sample IDs. If that provenance is unavailable, it writes a `*_longtext_source_map_template.json` next to the requested output and fails instead of guessing. Fill its `source_type` fields with `longbench_e` or `ruler`, then rerun with `--long-text-source-map`.

Example source-map shape:

```json
{
  "validation": {
    "<longtext-sample-id-1>": {"source_type": "longbench_e"},
    "<longtext-sample-id-2>": {"source_type": "ruler"}
  }
}
```

The output is a small metadata-only manifest. It contains the 8 borrowed sample IDs and 24 held-out IDs, the source split, task counts, hashes and exact source allocation. It does not copy or alter tokenized source files.

### Capacity on the frozen Qwen3.8 dataset

With seed 42, the four borrowed General documents contain 284 tokens and
the four held-out General documents contain 258. The two disjoint views
would need 1,024 General tokens in total to sample 512 per view without
replacement. The sampler rejects both views before model loading. This split
requires additional General data or an explicitly revised sampling budget
before Capture can produce layer tensors.

## 6. Run the new MLP C/D Capture

Resolve the real P0 Calibration/Validation cache paths from their manifests; do not guess them. Use a **new output directory** and a fresh offload directory.

```bash
export ASCEND_RT_VISIBLE_DEVICES=3
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -m experiments.qwen38_flexsmooth.mlp_capture \
  --p0-calibration-cache /actual/path/p0_calibration/cache.json \
  --p0-validation-cache /actual/path/p0_validation/cache.json \
  --dataset-dir /mnt/share/t50065065/weight/qwen3_8_datasets \
  --task-map /mnt/share/t50065065/weight/qwen38_mlp_cd_task_map_experiment.json \
  --experiment-split /mnt/share/t50065065/weight/qwen38_mlp_cd_validation_repartition.json \
  --output /mnt/share/t50065065/weight/qwen38_mlp_cd_general_longtext_trial_capture \
  --device npu:0 --device-map auto_offload \
  --offload-dir /mnt/share/t50065065/qwen38_mlp_cd_general_longtext_trial_offload_fresh \
  --tokens 2048 --seed 42
```

Omit `--validation-cap` for full-document position coverage. If memory forces a cap, make that a deliberate recorded experiment choice; the cap limits the region from which positions are sampled. Do not pass `--keep-samples`.

The Capture must hard-fail if the split manifest, task-map hash, Validation source hash, IDs/order, category counts or LongText source split no longer match. It must also preserve the original P0 cache and model fingerprint checks.

## 7. Acceptance checks before Search

For the new Capture only:

1. `selection.task_counts` is exactly 512 for each of General/Math/Code/LongText.
2. `validation_selection.task_counts` is exactly 512 for each task.
3. Calibration selection contains 66 source documents: 58 original Calibration + 8 borrowed Validation docs. Validation contains the other 24 documents.
4. Calibration `source_split` identifies the 8 borrowed docs as `validation`; Validation has no overlap with them.
5. LongText borrowed source counts are exactly 2 LongBench-E + 2 RULER; held-out Validation has the other 2 + 2.
6. Every layer has C `[2048,5120]`, D `[2048,17408]`, and Validation pre-Norm `[2048,5120]`, all BF16 and finite.
7. Recompute all tensor/file hashes. The original Calibration/Validation source JSONL and all existing QKV/OV/C/D outputs remain unchanged.

Only after these checks pass should this Capture be used for a new C/D Search. Keep all Search/Block Forward/export outputs under a separate `general_longtext_trial_*` namespace.
