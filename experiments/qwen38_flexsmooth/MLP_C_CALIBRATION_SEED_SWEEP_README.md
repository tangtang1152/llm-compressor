# Qwen3.8 C Mapping — Multi-seed 4K Calibration / 4K Validation P1

## Base and scope

- Repository: `tangtang1152/llm-compressor`
- Branch: `qwen3.8-flexsmooth-experiments`
- Latest GitHub HEAD checked while generating this package: `5a1cb0ff89ff39d220dda9552698c522b6eb6481`
- Package is additive: one execution module, one CPU test, and this README.
- Existing Capture, Search, Block Forward, production FlexSmooth, vLLM and vLLM-Ascend code are not modified.

P1 tests whether the observed 4K C/W+A regression depends on the particular frozen Small Calibration positions or is stable across different 4K subsets.

## Experimental design

Use the existing completed C-only Medium Capture:

- Parent Calibration: 16,384 rows, 4,096 per task.
- Parent Validation: 16,384 rows, 4,096 per task.
- Layers: `[3, 11, 19, 27, 35, 43, 51, 59]`.

Create three new 4K Calibration views using deterministic seeds `123`, `2026`, and `3407`.

For every Calibration window, preserve the number of selected rows from the frozen Small manifest quota. Each seed hash-ranks candidate token positions from that window's captured 16K Medium positions and takes exactly that quota. The document/window composition and per-window contribution remain fixed; only Calibration token positions change.

Validation is **4K, not 16K**:
- Derive the frozen Small Validation positions from the same Medium Capture using the repository's existing `_nested_selection` implementation.
- Validation has exactly 1,024 rows per task.
- The same Validation positions, sample metadata, and BF16 `validation_pre_norm` tensors are reused for all three seeds.
- No Validation resampling occurs between seeds.

This is a controlled test of Calibration token-position/subset sensitivity at fixed document/window composition and fixed 4K Validation. It does not test sensitivity to changing the document/window composition.

No BF16 model forward, NPU Capture, or dataset preparation is performed. The view builder only reads the existing Medium layer shards and indexes their captured activation rows.

## Apply

Unzip, then run from the repository root:

```bash
bash /path/to/package/apply.sh .
```

The script requires the exact branch and HEAD above, refuses to overwrite existing files, and adds:

```text
experiments/qwen38_flexsmooth/mlp_calibration_seed_sweep.py
experiments/qwen38_flexsmooth/test_mlp_calibration_seed_sweep.py
experiments/qwen38_flexsmooth/MLP_C_CALIBRATION_SEED_SWEEP_README.md
```

It does not commit or push.

## CPU acceptance

```bash
python -m compileall -q \
  experiments/qwen38_flexsmooth/mlp_calibration_seed_sweep.py \
  experiments/qwen38_flexsmooth/test_mlp_calibration_seed_sweep.py

pytest -q experiments/qwen38_flexsmooth/test_mlp_calibration_seed_sweep.py
```

Tests cover deterministic hash-ranked selection, exact task/per-window quotas, distinct Calibration selections, fixed 4K Validation selection and tensors, parent-row indexing, shard hashes, idempotent view generation, report aggregation, and three-seed `--only-derive` orchestration without NPU workers.

## Execute

Point `--medium-capture` to the existing completed Medium Capture directory containing `mlp_capture.json` and `layers/`:

```bash
python -m experiments.qwen38_flexsmooth.mlp_calibration_seed_sweep \
  --medium-capture /mnt/share/t50065065/weight/qwen38_c_calibval_scale_study/run/capture/medium \
  --output-root /mnt/share/t50065065/weight/qwen38_c_calibval_scale_study/p1_seed_sweep \
  --seeds 123 2026 3407 \
  --devices 0 1 2 3 4 5 6 7 \
  --only-derive
```

First use `--only-derive`. It creates and validates all three seed views without starting NPU Search or Block Forward.

After checking the three views, run the same command without `--only-derive`:

```bash
python -m experiments.qwen38_flexsmooth.mlp_calibration_seed_sweep \
  --medium-capture /mnt/share/t50065065/weight/qwen38_c_calibval_scale_study/run/capture/medium \
  --output-root /mnt/share/t50065065/weight/qwen38_c_calibval_scale_study/p1_seed_sweep \
  --seeds 123 2026 3407 \
  --devices 0 1 2 3 4 5 6 7
```

For four cards, use `--devices 0 1 2 3`. The runner executes seeds sequentially and distributes the eight layers across the requested physical devices. Existing Search/Block Forward resume behavior is retained.

Runtime controls:
- `--layers`: exactly eight distinct layer IDs; defaults to `[3, 11, 19, 27, 35, 43, 51, 59]`.
- `--batch`: Search batch size, default `128`.
- `--rows`: Search row chunk size, default `256`.
- `--cache-mib`: Search activation cache, default `2048`.
- `--fp32-samples`: Block Forward FP32 equivalence samples, default `2`.
- `--skip-search`: reuse existing `search/seed_<seed>/search.pt`.
- `--skip-block-forward`: stop after Search.

## Outputs

```text
p1_seed_sweep/
├── captures/
│   ├── seed_123/
│   ├── seed_2026/
│   └── seed_3407/
├── search/
│   ├── seed_123/
│   ├── seed_2026/
│   └── seed_3407/
├── block_forward/
│   ├── seed_123_val_small/
│   ├── seed_2026_val_small/
│   └── seed_3407_val_small/
├── seed_sweep_manifest.json
├── seed_sweep_report.md
├── seed_sweep_summary.csv
├── seed_sweep_per_layer.csv
├── seed_sweep_task_summary.csv
├── seed_sweep_selection_overlap.csv
└── seed_sweep_objective_comparison.csv
```

The aggregate report includes per-seed pooled NRMSE, per-layer metrics, task metrics, cross-seed mean/std/min/max, and pairwise Calibration-token overlap/Jaccard against both the frozen-manifest 4K baseline and other seeds. It verifies that all seed views share identical 4K Validation selection and per-layer Validation tensor hashes.

## Interpretation

- If W+A is consistently better/worse across seeds, the original 4K result is less likely to be an artifact of one Calibration token-position draw.
- If W+A varies materially across seeds while W-only remains stable, this supports higher W+A sensitivity to the 4K Calibration subset.
- If both vary, 4K Calibration is generally unstable for this mapping under the current fixed document/window mix.
- Compare with the original frozen-manifest 4K baseline. The new seeded positions use a different selection policy; disclose this when interpreting differences.
- Validation is always the same frozen 4K Small subset. This P1 experiment does not compare Validation sizes.

## Provenance and safety gates

The view builder hard-fails unless the source is a C-only 16K/16K Capture bound to the fixed-position manifest, with exactly eight layer shards. It verifies parent shard file hashes, activation tensor hashes, BF16 dtype, finite values, exact task counts, and all per-window quotas before writing views.

Each seed view records:
- parent Medium Capture manifest SHA256;
- Calibration seed and deterministic SHA256 position-ranking policy;
- Calibration selected-token and parent-row-index hashes;
- fixed 4K Validation selection and parent-row-index hashes;
- per-layer shard and activation tensor hashes.

The builder uses atomic staging-directory replacement. It never modifies the parent Medium Capture.
