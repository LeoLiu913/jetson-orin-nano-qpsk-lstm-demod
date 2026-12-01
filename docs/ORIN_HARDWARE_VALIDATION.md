# Jetson Orin Nano 15W Hardware Validation Notes (`orin_nano_jp72_15w_run1`)

This document records the exact hardware environment, precision gate, benchmark methodology, and measurement caveats for the returned Jetson Orin Nano acceptance archive stored under [`evidence/orin_nano_jp72_15w_run1/`](../evidence/orin_nano_jp72_15w_run1/).

## 1. Verified Board Environment

| Item | Recorded Value (`environment.json`) |
| :--- | :--- |
| **Target Board** | NVIDIA Jetson Orin Nano Developer Kit (`aarch64`, **15 W** power mode) |
| **OS / Kernel** | Ubuntu 24.04 LTS, Linux `6.8.12-1021-tegra` (L4T **R39.2**) |
| **CUDA / Driver** | CUDA **13.2** (`nvcc 13.2.78`), NVIDIA Driver **595.78** |
| **Python / ONNX Runtime** | Python **3.12.3**, `onnxruntime-gpu` **1.24.0** |
| **Active Execution Providers** | `TensorrtExecutionProvider`, `CUDAExecutionProvider`, `CPUExecutionProvider` |
| **System Memory** | `7,486 MB` unified LPDDR5 |
| **PyTorch (`torch`)** | Not installed (`0` on-board training runs executed) |

## 2. TensorRT TF32 Precision Pitfall & Mandatory Gate

During the initial automated acceptance pass on Orin Nano, `TensorrtExecutionProvider` enabled Ampere **TF32** math by default on FP32 GEMM/LSTM nodes:
- **Observed Defect**: On `passband_fs10k_h32`, TensorRT TF32 rounding produced a `1 / 12,500` symbol decision mismatch (`max |ΔP| = 1.98e-3`) relative to the MATLAB/CPU FP32 golden reference (`evidence/orin_nano_jp72_15w_run1/results/provider_benchmark.json`).
- **Root-Cause Fix**: Disabling TF32 via `export NVIDIA_TF32_OVERRIDE=0` (and clearing cached TensorRT engines before rebuilding) restored **exact `0` decision mismatches** across all `12 / 12` fixed-model provider rows (`provider_benchmark_no_tf32.json`) and all `36 / 36` baseband acceleration configurations (`baseband_acceleration_no_tf32.json`), including explicit TensorRT FP16 with `IOBinding` (`max |ΔP| = 1.34e-3`, `0` argmax flips).

Always invoke TensorRT benchmarks on Ampere/Orin hardware with:

```bash
export NVIDIA_TF32_OVERRIDE=0
python3 python/benchmark_orin_models.py \
  --bundle-root /path/to/model_bundle \
  --providers CPUExecutionProvider CUDAExecutionProvider TensorrtExecutionProvider \
  --warmup 50 --iterations 500 \
  --output provider_benchmark_no_tf32.json
```

## 3. Measurement Caveats & Scope Boundaries

1. **Aggregate `tegrastats` Logging Window**:
   - `evidence/orin_nano_jp72_15w_run1/tegrastats.log` records `2,542` 1-second samples (`42m 35s`) captured continuously during the primary acceptance run (`VDD_IN` mean `4.928 W`, min `4.280 W`, peak `6.752 W`; CPU max `43.97 °C`; GPU/Tj max `45.03 °C`; RAM peak `6,897 / 7,486 MB`).
   - It was not re-recorded separately during the manual `NVIDIA_TF32_OVERRIDE=0` provider rerun and does not isolate per-provider power rails.
2. **Clock-Lock Inspection (`jetson_clocks`)**:
   - Clocks were locked manually prior to launching the suite, but the non-root metadata collector could not run `sudo jetson_clocks --show` inside `environment.json`.
3. **Single-Stream (`B=1`) vs. Dynamic-Batch (`B=16`) Semantics**:
   - Dynamic-batch throughput (`1.582 Msym/s` on CPU `B=16`, `0.778 Msym/s` on TensorRT FP16 IOB `B=16`) measures **multi-frame / multi-channel aggregate throughput**. Because `16` independent `510`-symbol frames must buffer before dispatch (`5.156 ms` inference wall time vs. `0.2656 ms` single-frame arrival period at `1.92 Msym/s`), batching alone does not close single-carrier real-time latency without multi-frame buffering.
4. **Host-Only Complementary Studies (`evidence/local_completion_host_only/`)**:
   - Dynamic INT8 ONNX quantization (`quantize_and_validate_int8.py`), fixed-arrival-rate queue/drop stress (`benchmark_baseband_stream_drop.py`), arbitrary frame-length chunk adaptation (`fixed_sequence_adapter.py`), and CPU DSP kernel vectorization (`baseband_runtime_optimized.py`) were executed on an x86 Linux host (`HOST_ONLY_NOTICE.txt`), not on the Orin Nano board.
