# Jetson Orin Nano QPSK LSTM Demodulator — Edge Inference & Hardware Telemetry

Edge deployment, vectorized complex-baseband preprocessing, ONNX Runtime / TensorRT execution-provider benchmarking, and on-board power/thermal telemetry for end-to-end LSTM QPSK demodulation on **NVIDIA Jetson Orin Nano (15W)**.

> **Related Publication & Hardware Track**
> - **Published Paper (*Advances in Space Research*, 2026)**: G.-L. Liu, C.-Y. Shih, and C. Y. Lin, *"End-to-End Deep Learning Quadrature Phase Shift Keying Demodulation with Channel and Receiver Impairments,"* *Advances in Space Research*, vol. 78, no. 4, pp. 3655–3672, 2026. [[DOI: 10.1016/j.asr.2026.05.094](https://doi.org/10.1016/j.asr.2026.05.094)] [[ScienceDirect](https://www.sciencedirect.com/science/article/pii/S0273117726007659)]
> - **Companion FPGA RTL Accelerator**: [`LeoLiu913/folded-cifg-lstm-fpga-rtl`](https://github.com/LeoLiu913/folded-cifg-lstm-fpga-rtl) — Custom SystemVerilog folded CIFG-LSTM receiver (`H=20`, `II = 104` cycles @ `100 MHz`, `0.9615 Mvec/s`) on Xilinx Zynq-7020 ZedBoard, motivated directly by the single-stream (`B=1`) recurrent launch bottleneck quantified on Jetson Orin Nano in this repository.
> - **Repository Asset Policy**: Pretrained `.onnx` model weights and binary `.h5`/`.mat` waveform captures are intentionally omitted from this public release. All runtime, synchronization, TensorRT/ONNX benchmarking, INT8 validation, and plotting tools are standalone, and full hardware telemetry (`JSON`, `CSV`, `tegrastats.log`) is archived under [`evidence/`](evidence/).

---

## 1. Deployment Architecture & Execution Flow

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/figures/orin_deployment_architecture.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/figures/light/orin_deployment_architecture_light.png">
    <img alt="Jetson Orin Nano 15W QPSK LSTM Edge Deployment Architecture" src="docs/figures/orin_deployment_architecture.png" width="100%">
  </picture>
</p>

<p align="center">
  <sub>Editable Draw.io diagrams: <a href="docs/figures/orin_deployment_architecture.drawio">Dark theme (.drawio)</a> · <a href="docs/figures/light/orin_deployment_architecture_light.drawio">Light theme (.drawio)</a></sub>
</p>

This repository evaluates a frozen `H=32` sequence-to-sequence LSTM QPSK classifier (`LSTM(32) -> LayerNorm -> FC(4) -> Softmax -> Argmax`, `510` symbols/frame) across two receiver operating regimes:

1. **Real-Passband Paper-Parity Track (`500 sym/s`)**: Evaluates `Fs = 10 / 20 / 40 kHz` (`D = 21 / 41 / 81` sliding-window features, `12,500` symbols per trial) for direct numerical parity and out-of-distribution (OOD) Monte Carlo validation against Matched Filter (MF), paper RLS-DFE, and batch MMSE-DFE baselines.
2. **High-Rate Complex-Baseband Track (`8 sps`, `1.92 Msym/s` target)**: Processes complex I/Q samples (`15.36 MS/s`) through blind fourth-power CFO estimation + NCO derotation, matched SRRC filtering (`α = 0.25`) with fixed `/4` decimation (`2 sps`), causal running-sum AGC, DVB-S2 PL-header SOF synchronization, and `[B, 510, 48]` feature framing (`0.2656 ms` frame budget at `1.92 Msym/s`).

---

## 2. Verification Scope (`ON-BOARD` vs. `HOST-ONLY`)

Every claim in this repository is strictly separated by execution target:

| Evaluation Item | Target | Status | Evidence Path |
| :--- | :---: | :---: | :--- |
| **Passband Golden Parity (`3 Fs × 21 SNR × 3` runs)** | **Jetson Orin Nano 15W** | `0` LSTM/MF decision mismatch vs. MATLAB | [`evidence/orin_nano_jp72_15w_run1/results/passband_paper_replay/`](evidence/orin_nano_jp72_15w_run1/results/passband_paper_replay/) |
| **Passband Independent Monte Carlo (`1,890` trials)** | **Jetson Orin Nano 15W** | Beats MF (`63/63`), RLS-DFE (`63/63`), MMSE-DFE (`45/63`) | [`evidence/orin_nano_jp72_15w_run1/results/passband_native_fixed_model_monte_carlo/`](evidence/orin_nano_jp72_15w_run1/results/passband_native_fixed_model_monte_carlo/) |
| **Baseband Raw-I/Q Parity & SER (`630` frames, `241,920` sym)** | **Jetson Orin Nano 15W** | `0` mismatch vs. MATLAB; beats MF/RLS/MMSE (`21/21` SNR) | [`evidence/orin_nano_jp72_15w_run1/results/baseband_independent_trials/`](evidence/orin_nano_jp72_15w_run1/results/baseband_independent_trials/) |
| **ORT Provider Latency (`CPU`, `CUDA`, `TensorRT`, `no_tf32`)** | **Jetson Orin Nano 15W** | `50` warmup + `500` timed iterations; `0` mismatch | [`evidence/orin_nano_jp72_15w_run1/results/provider_benchmark_no_tf32.json`](evidence/orin_nano_jp72_15w_run1/results/provider_benchmark_no_tf32.json) |
| **Dynamic Batch (`B=1..16`), FP16 & `IOBinding` Sweep** | **Jetson Orin Nano 15W** | `36 / 36` rows exact (`0` argmax flip with `TF32=0`) | [`evidence/orin_nano_jp72_15w_run1/results/baseband_acceleration_no_tf32.json`](evidence/orin_nano_jp72_15w_run1/results/baseband_acceleration_no_tf32.json) |
| **Board Power, Thermal & RAM Telemetry (`tegrastats`)** | **Jetson Orin Nano 15W** | `2,542` samples (`42m 35s`), `VDD_IN` **`4.93 W`** mean | [`evidence/orin_nano_jp72_15w_run1/tegrastats.log`](evidence/orin_nano_jp72_15w_run1/tegrastats.log) |
| **Dynamic INT8 ONNX Quantization Validation** | **x86 Linux Host (`CPU`)** | `72.9–75.5%` smaller, max `|ΔSER| ≤ 4.34e-4` | [`evidence/local_completion_host_only/int8_validation/`](evidence/local_completion_host_only/int8_validation/) |
| **Fixed-Rate Stream-Drop & Queue Backpressure Matrix** | **x86 Linux Host (`CPU`)** | `0.08%` drop @ `0.50M`, `2.09%` @ `0.742M`, `66.4%` @ `1.92M` | [`evidence/local_completion_host_only/stream_drop/`](evidence/local_completion_host_only/stream_drop/) |
| **Arbitrary Frame-Length (`16,200` sym) & Rate Adapter** | **x86 Linux Host (`CPU`)** | Stateless `510`-symbol chunking + cold-start SER study | [`evidence/local_completion_host_only/variable_frame_rate/`](evidence/local_completion_host_only/variable_frame_rate/) |
| **On-Board PyTorch Training / Live RF SDR Capture** | — | **Not Performed** (`torch` not installed on Orin) | Documented in [`docs/ORIN_HARDWARE_VALIDATION.md`](docs/ORIN_HARDWARE_VALIDATION.md) |

---

## 3. Jetson Orin Nano 15W Benchmark Summary

**Board Configuration**: Jetson Orin Nano Developer Kit (`aarch64`, 15W mode, `7,486 MB` RAM), Ubuntu 24.04, L4T R39.2 (`6.8.12-1021-tegra`), CUDA 13.2 (`nvcc 13.2.78`), Driver 595.78, `onnxruntime-gpu 1.24.0`, `NVIDIA_TF32_OVERRIDE=0`.

### 3.1 Single-Stream (`B=1`) & Multi-Stream (`B=16`) Inference Performance

| Model / Workload | Sequence Shape | Provider & Precision (`TF32=0`) | Mean Latency (ms) | p95 Latency (ms) | Throughput (sym/s) | Golden Mismatch |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Passband `Fs=10 kHz` H32** | `[1, 12500, 21]` | **CPU FP32** | **20.83** | 21.15 | **600.2k** (`1200×` of `500`) | `0 / 12,500` |
| Passband `Fs=10 kHz` H32 | `[1, 12500, 21]` | TensorRT FP32 | 202.82 | 203.90 | 61.6k | `0 / 12,500` |
| Passband `Fs=10 kHz` H32 | `[1, 12500, 21]` | CUDA FP32 | 230.83 | 232.04 | 54.2k | `0 / 12,500` |
| **Passband `Fs=40 kHz` H32** | `[1, 12500, 81]` | **CPU FP32** | **26.34** | 26.86 | **474.6k** (`949×` of `500`) | `0 / 12,500` |
| **Baseband `8 sps` H32 (`B=1`)** | `[1, 510, 48]` | **CPU FP32** | **0.912** | **0.948** | **559.2k** (`29.1%` of `1.92M`) | `0 / 510` |
| Baseband `8 sps` H32 (`B=1`) | `[1, 510, 48]` | TensorRT FP16 + `IOBinding` | 6.649 | 6.840 | 76.7k (`4.0%` of `1.92M`) | `0 / 510` |
| Baseband `8 sps` H32 (`B=1`) | `[1, 510, 48]` | TensorRT FP32 | 7.325 | 7.456 | 69.6k (`3.6%` of `1.92M`) | `0 / 510` |
| Baseband `8 sps` H32 (`B=1`) | `[1, 510, 48]` | CUDA FP32 | 10.564 | 10.742 | 48.3k (`2.5%` of `1.92M`) | `0 / 510` |
| **Baseband Dynamic (`B=16`)** | `[16, 510, 48]` | **CPU FP32** | **5.156** | 5.385 | **1.582M** (aggregate) | `0 / 8,160` |
| Baseband Dynamic (`B=16`) | `[16, 510, 48]` | TensorRT FP16 + `IOBinding` | 10.487 | 10.793 | 778.1k (aggregate) | `0 / 8,160` |
| Baseband Dynamic (`B=16`) | `[16, 510, 48]` | CUDA FP32 + `IOBinding` | 10.815 | 11.018 | 754.5k (aggregate) | `0 / 8,160` |

### 3.2 Key Architectural Takeaways

1. **Why ARM CPU Beats Embedded Ampere GPU at `B=1` (`7.3×–11.6×` faster)**:
   A single `H=32` LSTM step performs only `~2 × 4 × 32 × (48 + 32) ≈ 20.5k` FLOPs across `510` strictly sequential recurrent steps. On embedded GPUs, per-step kernel scheduling and synchronization latency dominate arithmetic time, whereas the 6-core Cortex-A78AE keeps the tiny weight matrices hot in L1/L2 cache with zero host-device launch overhead.
2. **Mandatory TensorRT Precision Gate (`NVIDIA_TF32_OVERRIDE=0`)**:
   Default Ampere TensorRT TF32 rounding caused `1 / 12,500` symbol mismatch on `passband_fs10k_h32`. Setting `NVIDIA_TF32_OVERRIDE=0` restored `0` mismatches across every provider and precision mode, including TensorRT FP16 (`max |ΔP| = 1.34e-3`).
3. **Power & Thermal Efficiency vs. Real-Time Single-Carrier Gap**:
   Across `42m 35s` of continuous benchmarking, total board input power `VDD_IN` averaged **`4.928 W`** (`4.280–6.752 W`) with peak temperatures below **`45.03 °C`**. However, even the fastest on-board `B=1` path (`0.912 ms` = `0.559 Msym/s`) reaches only **`29.1%`** of the `1.92 Msym/s` (`0.2656 ms`/frame) single-carrier baseband target—directly motivating the custom deterministic [`folded-cifg-lstm-fpga-rtl`](https://github.com/LeoLiu913/folded-cifg-lstm-fpga-rtl) hardware datapath (`II = 104` cycles = `1.04 µs`/symbol = `0.9615 Mvec/s` at `100 MHz` with deterministic cycle-accurate state persistence).

---

## 4. On-Board Hardware Results (`orin_nano_jp72_15w_run1`)

### 4.1 Passband Paper Parity & Independent Monte Carlo SER (`Fs = 10 / 20 / 40 kHz`)

<p align="center">
  <img src="docs/figures/orin_formal/fig01a_passband_paper_parity.png" alt="Passband Paper Golden Parity on Jetson Orin Nano" width="100%">
</p>

<p align="center">
  <img src="docs/figures/orin_formal/fig01b_passband_frozen_model_ood.png" alt="Passband Independent Monte Carlo OOD SER on Jetson Orin Nano" width="100%">
</p>

### 4.2 Complex-Baseband SER (`8 sps`) & Dynamic-Batch Scaling (`B = 1..16`)

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/figures/orin_formal/fig02_baseband_ser_native.png" alt="Baseband 8-sps Raw-IQ SER on Jetson Orin Nano" width="100%"><br>
      <sub><b>Baseband 8-sps Raw-I/Q SER</b> (`630` frames, `0` MATLAB mismatch; beats MF, RLS-DFE &amp; MMSE-DFE across `21/21` SNR points)</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/figures/orin_formal/fig05_baseband_batch_throughput.png" alt="Baseband Dynamic Batch Throughput Scaling on Jetson Orin Nano" width="100%"><br>
      <sub><b>Dynamic Batch Scaling (`B = 1..16`)</b> (CPU reaches `1.582 Msym/s` and TRT FP16 IOB reaches `0.778 Msym/s` aggregate throughput)</sub>
    </td>
  </tr>
</table>

### 4.3 Single-Stream (`B=1`) Provider Latency, Throughput & `tegrastats` Power/Thermal Timeline

<p align="center">
  <img src="docs/figures/orin_formal/fig03_fixed_batch1_latency.png" alt="Fixed B=1 Inference Latency Across Providers" width="100%">
</p>

<p align="center">
  <img src="docs/figures/orin_formal/fig04_fixed_batch1_throughput.png" alt="Fixed B=1 Throughput vs Target Symbol Rate" width="100%">
</p>

<p align="center">
  <img src="docs/figures/orin_formal/fig06_power_thermal_timeline.png" alt="Jetson Orin Nano 15W Power, Thermal, and Memory Timeline" width="88%">
</p>

---

## 5. Complementary Host-CPU Deployment Studies (`x86_64`)

To isolate software preprocessing bottlenecks, quantization sensitivity, frame-boundary state effects, and sustained queue drop behavior prior to FPGA RTL migration, five complementary engineering studies were executed on an x86 Linux host ([`evidence/local_completion_host_only/`](evidence/local_completion_host_only/)):

- **Vectorized Receiver Preprocessing (`python/baseband_runtime_optimized.py`)**: Replaced scalar causal AGC loops with `O(N)` running-sum power tracking (`134×` speedup), switched matched SRRC filtering + `/4` decimation to `scipy.signal.upfirdn` (`2.16×` speedup), and used zero-copy strided `48-D` feature windows—accelerating full single-core raw-I/Q to decision throughput from `0.023 Msym/s` to **`0.742 Msym/s`** with exact `0` decision drift.
- **Dynamic INT8 ONNX Validation (`python/quantize_and_validate_int8.py`)**: Quantizing `LSTM` + `MatMul` weights to dynamic `QUInt8`/`QInt8` shrank `.onnx` size by **`72.9–75.5%`** while holding worst-case SER shift to **`|ΔSER| ≤ 4.34e-4`** (`max` decision diff `0.477%`).
- **Fixed-Rate Stream-Drop Matrix (`python/benchmark_baseband_stream_drop.py`)**: Driving the full receiver pipeline at fixed arrival rates confirmed stable queuing at `0.50 Msym/s` (`0.08%` drop) and `0.742 Msym/s` (`2.09%` drop), vs. `66.35–67.27%` frame drop at `1.92 Msym/s` regardless of ring-buffer depth (`4`, `16`, or `64` slots).
- **Arbitrary Frame Adapter & LSTM Cold-Start Window (`python/fixed_sequence_adapter.py`)**: Chunking `16,200`-symbol DVB-S2 frames into stateless `510`-symbol ONNX blocks incurs zero boundary loss beyond the initial `~5–8` symbol recurrent warm-up transient quantified in `fig09_frame_position_ser.png`.

<p align="center">
  <img src="docs/figures/host_studies/fig01_cross_runtime_consistency.png" alt="Cross-Runtime Numerical Consistency" width="100%">
</p>

<p align="center">
  <img src="docs/figures/host_studies/fig04_int8_functional_validation.png" alt="Dynamic INT8 ONNX Functional Validation" width="100%">
</p>

<p align="center">
  <img src="docs/figures/host_studies/fig05_stream_drop_matrix.png" alt="Sustained Fixed-Rate Stream Drop Matrix" width="100%">
</p>

<p align="center">
  <img src="docs/figures/host_studies/fig03_variable_rate_and_frame_adapter.png" alt="Variable Symbol Rate and DVB-S2 Short-Frame Chunk Adapter" width="100%">
</p>

<p align="center">
  <img src="docs/figures/host_studies/fig09_frame_position_ser.png" alt="Intra-Frame Symbol Position SER and LSTM Cold-Start Transient" width="100%">
</p>

---

## 6. Repository Layout & Quick Start

```text
jetson-orin-nano-qpsk-lstm-demod/
├── python/                         # Standalone Orin/ONNX runtime, DSP, sync, benchmarks & unit tests
│   ├── baseband_runtime.py         # Reference 8-sps complex-baseband CFO + SRRC + causal AGC + framing
│   ├── baseband_runtime_optimized.py # Vectorized running-sum AGC (134x), polyphase SRRC & strided windows
│   ├── dvb_s2_header_sync.py       # Fixed-grid DVB-S2 PL-header SOF/PLSC synchronizer
│   ├── fixed_sequence_adapter.py   # Stateless [B, 510, D] chunk adapter for arbitrary frame lengths
│   ├── onnx_runtime_utils.py       # Explicit ORT session builder, layout auto-detection & latency stats
│   ├── benchmark_orin_models.py    # Multi-provider (CPU / CUDA / TensorRT) parity & latency benchmark
│   ├── benchmark_onnx_acceleration.py # FP16, dynamic-batch, IOBinding & node-placement profiler
│   ├── benchmark_tensorrt_startup.py  # Cold-start vs. content-addressed TensorRT engine cache profiler
│   ├── benchmark_baseband_pipeline.py # Sequential, threaded & shared-memory receiver pipeline benchmark
│   ├── benchmark_baseband_stream_drop.py # Fixed-arrival-rate real-time queue & frame-drop harness
│   ├── quantize_and_validate_int8.py  # Dynamic INT8 ONNX quantization & parity validator
│   └── test_*.py                   # Self-contained unit tests (runnable without .onnx weights)
├── matlab/                         # Baseband DSP reference utilities & publication figure scripts
├── evidence/                       # Returned Jetson Orin Nano 15W logs, JSON/CSV metrics & host studies
│   ├── orin_nano_jp72_15w_run1/    # Complete 15W board telemetry, tegrastats.log & no_tf32 JSONs
│   ├── orin_legacy_0730/           # Earlier CPU-only Orin Nano baseline summary
│   ├── local_completion_host_only/ # Host INT8, stream-drop, cross-runtime & frame-adapter CSV/JSONs
│   └── frame_position_study/       # Per-symbol-index SER cold-start data
├── docs/
│   ├── ORIN_HARDWARE_VALIDATION.md # Detailed environment, NVIDIA_TF32_OVERRIDE=0 gate & caveats
│   └── figures/                    # Dual-theme Draw.io diagrams + formal MATLAB result plots
└── requirements.txt
```

### Run Standalone Unit Tests (No `.onnx` Model Required)

```bash
PYTHONPATH=python python3 -m unittest discover -s python -p "test_*.py" -v
```

### Benchmark User-Supplied `[B, 510, D]` ONNX Models on Jetson Orin Nano

```bash
# Always disable Ampere TF32 rounding for exact LSTM decision parity under TensorRT
export NVIDIA_TF32_OVERRIDE=0

# Single-model baseband acceleration matrix (CPU / CUDA / TensorRT, FP32 / FP16, IOBinding, B=1..16)
python3 python/benchmark_onnx_acceleration.py \
  --model /path/to/model.onnx \
  --vectors /path/to/test_vectors_golden.h5 \
  --providers CPUExecutionProvider CUDAExecutionProvider TensorrtExecutionProvider \
  --output baseband_acceleration_no_tf32.json

# Re-generate formal figures from archived Jetson Orin Nano evidence
python3 python/generate_orin_formal_figures.py \
  --evidence-dir evidence/orin_nano_jp72_15w_run1 \
  --output-dir /tmp/orin_figures
```

---

## 7. Related Publication & Companion Hardware Track

- **Companion FPGA RTL Implementation**: [`LeoLiu913/folded-cifg-lstm-fpga-rtl`](https://github.com/LeoLiu913/folded-cifg-lstm-fpga-rtl) — Translates the complex-baseband QPSK neural receiver into a deterministic SystemVerilog AXI4-Stream pipeline (`stage5` portable fixed-point NCO + 257-tap SRRC + causal AGC + `A2` overlapped folded CIFG-LSTM IP) verified bit-accurate on a Xilinx Zynq-7020 ZedBoard.

If you reference the end-to-end LSTM QPSK demodulation formulation or baseline comparisons in academic work, please cite:

```bibtex
@article{liu2026qpsk_lstm_demod,
  author  = {Liu, G.-L. and Shih, C.-Y. and Lin, C. Y.},
  title   = {End-to-End Deep Learning Quadrature Phase Shift Keying Demodulation with Channel and Receiver Impairments},
  journal = {Advances in Space Research},
  volume  = {78},
  number  = {4},
  pages   = {3655--3672},
  year    = {2026},
  doi     = {10.1016/j.asr.2026.05.094},
  url     = {https://www.sciencedirect.com/science/article/pii/S0273117726007659}
}
```
