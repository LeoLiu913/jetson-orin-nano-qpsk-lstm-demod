# Legacy Orin 0730 CPU Evidence

This is normalized evidence from the returned Orin working directory. It proves real AArch64/Orin CPU execution, but it is not the new raw-receiver acceptance bundle.

## Correctness

| Gate | Result |
|---|---|
| `host_is_aarch64` | PASS |
| `passband_63_stages_complete` | PASS |
| `passband_onnx_zero_mismatch` | PASS |
| `passband_comparison_zero_deterministic_mismatch` | PASS |
| `baseband_21_stages_complete` | PASS |
| `baseband_zero_matlab_reference_mismatch` | PASS |
| `provider_predictions_zero_mismatch` | PASS |

## CPU timing on Orin

| Model | Median ms | P95 ms | Median Msym/s | Air-time ratio |
|---|---:|---:|---:|---:|
| passband_fs10k_h32 | 24.1394 | 38.8961 | 0.518 | 0.001 |
| passband_fs20k_h32 | 27.4881 | 39.1542 | 0.455 | 0.001 |
| passband_fs40k_h32 | 29.1761 | 41.7362 | 0.428 | 0.001 |
| baseband_8sps_h32 | 0.9349 | 1.0721 | 0.546 | 3.520 |

## Limitations

- This is the returned feature-level 0730 bundle, not the raw-sample professor receiver bundle.
- Baseband starts after MATLAB preprocessing/matched filtering and does not prove receiver preprocessing on Orin.
- Only CPUExecutionProvider was available; CUDA and TensorRT were not measured.
- The sweeps use archived realizations rather than 30 independent trials per condition.
- The working directory contains virtual environments and generated outputs; eight manifest-listed result files changed after the original manifest was created.
