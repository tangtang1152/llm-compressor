# Qwen3.8 A/B/D joint revalidation

Integration base is `b4875f0c18ab74b1f9c47764126bc4374df185e1` on `qwen3.8-flexsmooth-experiments`. From that checkout, verify the ZIP's SHA256SUMS in the extracted directory and copy the listed experiment files into the same repository-relative paths. The archive contains complete versions of the modified Python files.

## Ascend execution

Run the following in Bash. Set the physical card list to the cards assigned to the experiment. The first card handles the sequential Capture. The same command runs layer 3 through all stages, then evaluates the other selected layers. The canonical selection uses the prepared Medium calibration positions and Small validation positions. Each split uses the original frozen window order.

```bash
source /mnt/share/t50065065/weight/qwen38_mlp_cd_H8v6Bbru/env.sh
base=/mnt/share/t50065065
study=(python -m experiments.qwen38_flexsmooth.three_mapping_experiment
  --model /mnt/weight/Qwen3.8-27B
  --dataset "$base/weight/qwen38_c_calibval_scale_study/llmc_dataset"
  --validation-parent "$base/results/qwen38_c_scale_study_fixed_v2/capture/small"
  --output "$base/results/qwen38_three_mapping_16k4k"
  --devices 0 1 2 3 4 5 6 7)
export ASCEND_RT_VISIBLE_DEVICES=0
"${study[@]}"
```

Use `--smoke` to stop after layer 3. Use `--resume` to verify existing output and continue after interruption. Independent entry points are `--only-preflight`, `--only-capture`, `--only-search`, `--only-block-forward` and `--only-performance`. A stage requires its preceding on-disk inputs. A file lock serializes coordinators sharing an output directory.

## Numeric contract

A and B cover layers 3, 11, 19, 27, 35, 43, 51 and 59 with MXFP8. D adds layers 0, 2, 14, 32 and 33 and uses MXFP4. Calibration comprises 4,096 rows per task and Validation comprises 1,024 per task. Search has two 42-candidate arms. Block Forward evaluates NoSmooth, W-only and W+A with weight and activation QDQ. B uses Strategy B and scores the `o-only` and `v-plus-o` search scopes independently. The O activation hook reads the native post-gate input. The V activation hook reads the native V projection input.

All three mappings share `selection.json`. Capture stores BF16 direct-hook tensors per window and layer, with checksummed sidecars. Attention validation retains the full window input so the rotary and causal attention operations see the original context. Scores use only the selected output rows. D validation reuses matching pre-Norm tensors from the Small capture on the eight shared layers and selects the remaining five layers' inputs during Capture. The older MLP CLI also accepts independent `--calibration-tokens` and `--validation-tokens`.

## Results and timing

`summary.csv` contains document, task, layer and pooled NRMSE from summed squared error and reference energy. When pooling layers the row count counts each layer's observations. `A/`, `B/` and `D/` contain the layer search results, validation window metrics and timings. `smoke_summary.csv` and `smoke_performance.csv` are produced during the first stage.

`performance.csv` summarizes 10 warm-ups and 30 alternating pairs per arm on the first validation window of each task at each layer. Per-layer JSON contains raw pairs, shapes, physical card, host wall time, device event time, synchronization wait and empty timer envelope. Adjusted arm times are published only when the observed envelope is stable, smaller than every arm time and smaller than the median paired delta. Percent delta uses W-only as the denominator. Both objectives use the same inference operations with their respective searched weights and scales. A's input compensation and activation QDQ are additionally timed on their own. B and D fold compensation into the weights before timing. Measured differences in full forward latency include device/runtime variability.

## CPU verification

```bash
python -m compileall -q experiments/qwen38_flexsmooth
QWEN_P0_CACHE=/tmp/qwen-three-p0-fixture-oFxuCSzM/capture/cache.pt \
  python -m pytest -q experiments/qwen38_flexsmooth
```

The two-token P0 regression reads a schema-1 capture made by the current writer. To regenerate the test input on this host, choose a fresh temporary directory and run the following before pytest.

```bash
fixture_dir=$(mktemp -d /tmp/qwen-three-p0-fixture-XXXXXXXX)
python -m experiments.qwen38_flexsmooth.run capture --device cpu \
  --model-path /mnt/weight/Qwen3.8-27B --device-map auto_offload \
  --offload-dir "$fixture_dir/offload" --max-memory '{"cpu":107374182400}' \
  --tokens 2 --context 2 --layers 3 --data /tmp/qwen38-p0-5GGVrwY8/smoke.json \
  --output "$fixture_dir/capture"
QWEN_P0_CACHE="$fixture_dir/capture/cache.pt" python -m pytest -q experiments/qwen38_flexsmooth
```
