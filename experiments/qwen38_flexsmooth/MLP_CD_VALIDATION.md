# Package validation record

## Local checks completed

- `python -m compileall -q experiments tests run_cpu_tests.py`: passed.
- `python run_cpu_tests.py`: **18 passed**.
- Module CLI imports/help: `mlp_capture`, `mlp_search`, `mlp_block_forward`, and `mlp_export` all import and render `--help` without loading Transformers, torch_npu, or compressed-tensors at module import time.

## Covered by CPU tests

- 64-layer Qwen3.8 MLP mapping geometry using meta-device Linear modules.
- C Norm-Linear, D Up-Down, and C+D FP32 compensation equivalence.
- Qwen RMSNorm gamma-minus-one offset.
- D up-bias compensation and C bias invariance.
- Invalid scale rejection.
- Search task count, 42-candidate grid, and 2048-row systematic selection primitives.
- Capture sample packet checksum and sample identity validation.
- MLP QDQ primitive: three weight tensors and two activation QDQs per sample (gate/up input shared, down input separate).
- W4A4 MXFP4 configuration gate.
- Metric aggregation.

## Not run here

- Actual Transformers model load against the BF16 Qwen3.8-27B checkpoint.
- torch_npu / Ascend `QwenSequentialRunner` Capture.
- NPU Search and Block Forward.
- compressed-tensors MXFP4 pack/depack parity against the installed CT build.
- Mixed RTN checkpoint export and `write_merged_checkpoint` audit.
- vLLM-Ascend serving or AisBench GPQA/AIME accuracy.

These are deliberately assigned to Codex in the NPU environment. All integration/format mismatches must be reported and fixed before claiming Step 1–4 completion.
