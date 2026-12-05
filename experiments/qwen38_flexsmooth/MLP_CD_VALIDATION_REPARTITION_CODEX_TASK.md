# Codex task — experiment-only General + LongText supplement for Qwen3.8 MLP C/D

## Goal

Continue from the previous task-balanced C/D integration in the existing worktree. Temporarily split the existing 32-document Validation set so that four General and four LongText documents supplement the original 58-document Calibration for this C/D experiment only. Keep the other 24 Validation documents independent. Capture only the 2,048 selected tokens per split, not full-document activations.

## Non-negotiable constraints

- Branch: `qwen3.8-flexsmooth-experiments`; expected HEAD `c36e46977ed7f03ef45f6d9993e633e387a01dab`.
- Previous task-balanced package is already applied; 36 existing MLP CPU tests passed. Do not run its `apply.py` again.
- Apply only `apply_incremental.py` from this package.
- Do not commit or push.
- Do not change original prepared Calibration/Validation JSONL files.
- Do not overwrite existing QKV, OV, P0, C/D capture, Search, Block Forward, export or benchmark outputs.
- No QKV/OV/runtime/model/quantization-recipe changes; no KV Cache work.
- All new outputs use a new `general_longtext_trial_*` directory namespace.

## 1. Integrate and run CPU tests

```bash
python /path/to/package/apply_incremental.py --repo .
python -m compileall -q experiments/qwen38_flexsmooth
pytest -q experiments/qwen38_flexsmooth/test_mlp_*.py
```

The apply script must verify the previous task-balanced code is present. Preserve all pre-existing user modifications. If a source anchor does not match exactly, stop and report the diff; do not broaden or force a replacement.

## 2. Build the experiment-only task map

The package contains candidate labels for the original 58 `cal-001`–`cal-058` Calibration samples (17 Math, 41 Code). Use the merge command from README to create a new map at:

`/mnt/share/t50065065/weight/qwen38_mlp_cd_task_map_experiment.json`

Do not overwrite `/mnt/share/t50065065/weight/qwen38_mlp_cd_task_map.json`. Verify all 58 IDs/source rows and ensure Validation's already-reviewed labels remain unchanged. If an ID/source-row mismatch or conflicting label occurs, stop for manual reconciliation.

## 3. Create the Validation repartition manifest

Use the `split-validation` command in README. The expected split is:

- Borrowed into Calibration: 4 General + 2 LongBench-E + 2 RULER = 8 documents.
- Remain in Validation: 4 General + 8 Math + 8 Code + 2 LongBench-E + 2 RULER = 24 documents.

Verify all 32 source IDs occur exactly once across the two new views. The manifest must bind the exact Validation JSONL hash and merged task-map hash. If LongBench-E/RULER source provenance is not available from metadata/sample IDs, stop and create an explicit source map; do not guess.

## 4. Capture

Resolve the actual P0 cache paths and model checkpoint from existing manifests. Reuse the original P0 caches read-only. Run the new Capture command in README with:

- `--tokens 2048 --seed 42`
- merged task map
- experiment-only Validation repartition manifest
- new Capture output `/mnt/share/t50065065/weight/qwen38_mlp_cd_general_longtext_trial_capture`
- fresh offload directory `/mnt/share/t50065065/qwen38_mlp_cd_general_longtext_trial_offload_fresh`
- no `--keep-samples`
- no `--validation-cap` unless memory forces a deliberate cap and the resulting coverage is documented.

Full source documents are forwarded to preserve context; hooks select the sampled positions only after the full forward. Persist only selected C/D Calibration rows and selected Validation pre-Norm rows. The final layer tensors must have exactly 2,048 rows per split, not full sequence lengths.

## 5. Verify before Search

- Exact 512 tokens per task in Calibration and Validation.
- Calibration source documents: 58 original Calibration + 8 borrowed Validation; Validation: 24 held-out docs.
- No sample ID or token-hash overlap between the borrowed and held-out Validation sets.
- The 8 borrowed docs are recorded as `source_split="validation"` in Calibration metadata.
- LongText source split is 2 LongBench-E + 2 RULER on each side.
- All 64 layers and exact BF16 tensor shapes/hashes pass.
- Existing QKV/OV and previous C/D files are unchanged.

Do not start Search until the user has the Capture summary. If Search is later requested, use only the new `general_longtext_trial_*` namespace and keep the previous C/D run intact.

## Deliverables

Return the incremental diff, CPU test results, split manifest summary, exact per-task token counts, selected-doc/source allocation, per-layer tensor shapes and hashes, and confirmation that original data/outputs were not modified. Do not claim NPU Capture passed unless it was actually run.
