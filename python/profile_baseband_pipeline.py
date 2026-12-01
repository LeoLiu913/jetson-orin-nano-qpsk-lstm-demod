#!/usr/bin/env python3
"""Profile the raw-I/Q to H32 decision path with correctness gates.

This script measures the actual deployment stages rather than only
``InferenceSession.run``.  It supports the frozen NumPy reference, a vectorized
NumPy frontend, and an optional device-resident CuPy frontend.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable

import h5py
import numpy as np

from baseband_runtime import (
    CausalPowerAgc,
    FixedGridFeatureAssembler,
    FixedGridWindowConfig,
    pre_mf_cfo_filter_decimate,
)
from baseband_runtime_optimized import (
    FixedGridSpec,
    causal_power_agc_cupy,
    causal_power_agc_numpy,
    fixed_grid_features_cupy,
    fixed_grid_features_numpy,
    pre_mf_cfo_filter_decimate_cupy,
    require_cupy,
    synchronize_cupy,
)
from onnx_runtime_utils import probabilities_from_output


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY = (
    REPO_ROOT
    / "baseband_deployment/artifacts/orin_professor_e2e/baseband/all_snr"
    / "comparison_snr_p10.h5"
)
DEFAULT_MODEL = (
    REPO_ROOT
    / "baseband_deployment/artifacts/baseband_lstm_v3_latency1_full"
    / "python_export/model.onnx"
)
TARGET_SYMBOL_RATE_HZ = 1.92e6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=DEFAULT_REPLAY)
    parser.add_argument("--frame-index", type=int, default=0)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument(
        "--backend",
        choices=("numpy-reference", "numpy-vectorized", "cupy"),
        default="numpy-vectorized",
    )
    parser.add_argument(
        "--provider",
        default="CPUExecutionProvider",
        choices=(
            "CPUExecutionProvider",
            "CUDAExecutionProvider",
            "TensorrtExecutionProvider",
        ),
    )
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--ort-intra-threads", type=int, default=0)
    parser.add_argument("--ort-inter-threads", type=int, default=1)
    parser.add_argument("--ort-profile", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT
        / "baseband_deployment/artifacts/orin_pipeline_optimization/profile.json",
    )
    return parser.parse_args()


def scalar(handle: h5py.File, key: str) -> float:
    return float(np.asarray(handle[key]).reshape(-1)[0])


def read_complex(handle: h5py.File, prefix: str) -> np.ndarray:
    return (
        np.asarray(handle[prefix + "_real"], dtype=np.float64).reshape(-1)
        + 1j * np.asarray(handle[prefix + "_imag"], dtype=np.float64).reshape(-1)
    )


def load_replay(path: Path, frame_index: int) -> dict:
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    with h5py.File(path, "r") as handle:
        frame_count = int(scalar(handle, "/num_frames"))
        if frame_index >= frame_count:
            raise ValueError(
                f"frame_index {frame_index} is outside the {frame_count} replay frames"
            )
        prefix = f"/frame_{frame_index:03d}"
        model_sps = int(scalar(handle, "/model_sps"))
        sequence_len = int(scalar(handle, "/sequence_len"))
        feature_dim = int(scalar(handle, "/feature_dim"))
        window_samples = int(scalar(handle, "/window_symbols")) * model_sps
        expected_features = np.asarray(handle[prefix + "/X_norm"], dtype=np.float32)
        if expected_features.shape == (feature_dim, sequence_len):
            expected_features = expected_features.T
        if expected_features.shape != (sequence_len, feature_dim):
            raise ValueError(
                f"unexpected golden feature shape {expected_features.shape}"
            )
        return {
            "raw": read_complex(handle, prefix + "/rx_raw_iq"),
            "taps": np.asarray(handle["/rx_srrc_taps"], dtype=np.float64).reshape(-1),
            "sample_rate_hz": scalar(handle, "/adc_sample_rate_hz"),
            "cfo_hz": scalar(handle, prefix + "/cfo_estimate_hz"),
            "decimation": int(scalar(handle, "/decimation")),
            "agc_update_rate": scalar(handle, "/agc_update_rate"),
            "agc_power_floor": scalar(handle, "/agc_power_floor"),
            "grid": FixedGridSpec(
                first_window_start_sample=int(
                    scalar(handle, prefix + "/feature_window_start_zero_based")
                ),
                window_samples=window_samples,
                step_samples=model_sps,
                max_windows=sequence_len,
            ),
            "expected_features": np.ascontiguousarray(expected_features),
            "expected_prediction": np.asarray(
                handle[prefix + "/matlab_lstm_pred"], dtype=np.int32
            ).reshape(-1),
            "sequence_len": sequence_len,
            "feature_dim": feature_dim,
            "seed": int(scalar(handle, prefix + "/seed")),
        }


def create_session(
    model: Path,
    provider: str,
    intra_threads: int,
    inter_threads: int,
    profile: bool,
    profile_prefix: Path,
):
    import onnxruntime as ort

    available = ort.get_available_providers()
    if provider not in available:
        raise RuntimeError(f"{provider} unavailable; available providers: {available}")
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.intra_op_num_threads = intra_threads
    options.inter_op_num_threads = inter_threads
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(profile_prefix)
    providers = [provider]
    if provider != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    session = ort.InferenceSession(
        str(model), sess_options=options, providers=providers
    )
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(
            f"requested provider {provider} did not activate; active chain: {active}"
        )
    return session


def timed_call(
    function: Callable,
    *args,
    synchronize: Callable[[], None] | None = None,
    **kwargs,
):
    if synchronize is not None:
        synchronize()
    started = time.perf_counter_ns()
    value = function(*args, **kwargs)
    if synchronize is not None:
        synchronize()
    return value, (time.perf_counter_ns() - started) / 1e6


def run_frontend(replay: dict, backend: str) -> tuple[object, dict[str, float]]:
    timings: dict[str, float] = {}
    if backend in {"numpy-reference", "numpy-vectorized"}:
        pre_agc, timings["cfo_mf_decimate_ms"] = timed_call(
            pre_mf_cfo_filter_decimate,
            replay["raw"],
            replay["taps"],
            replay["sample_rate_hz"],
            replay["cfo_hz"],
            replay["decimation"],
        )
        if backend == "numpy-reference":
            agc = CausalPowerAgc(
                replay["agc_update_rate"], replay["agc_power_floor"]
            )
            post_agc, timings["agc_ms"] = timed_call(agc.process, pre_agc)
            config = FixedGridWindowConfig(
                first_window_start_sample=replay["grid"].first_window_start_sample,
                window_samples=replay["grid"].window_samples,
                step_samples=replay["grid"].step_samples,
                max_windows=replay["grid"].max_windows,
            )
            assembler = FixedGridFeatureAssembler(config)
            features, timings["feature_assembly_ms"] = timed_call(
                assembler.append, post_agc
            )
        else:
            agc_result, timings["agc_ms"] = timed_call(
                causal_power_agc_numpy,
                pre_agc,
                replay["agc_update_rate"],
                replay["agc_power_floor"],
            )
            post_agc, _ = agc_result
            features, timings["feature_assembly_ms"] = timed_call(
                fixed_grid_features_numpy, post_agc, replay["grid"]
            )
        return features, timings

    pre_agc, timings["cfo_mf_decimate_ms"] = timed_call(
        pre_mf_cfo_filter_decimate_cupy,
        replay["raw"],
        replay["taps"],
        replay["sample_rate_hz"],
        replay["cfo_hz"],
        replay["decimation"],
        synchronize=synchronize_cupy,
    )
    agc_result, timings["agc_ms"] = timed_call(
        causal_power_agc_cupy,
        pre_agc,
        replay["agc_update_rate"],
        replay["agc_power_floor"],
        synchronize=synchronize_cupy,
    )
    post_agc, _ = agc_result
    features, timings["feature_assembly_ms"] = timed_call(
        fixed_grid_features_cupy,
        post_agc,
        replay["grid"],
        synchronize=synchronize_cupy,
    )
    return features, timings


def run_numpy_inference(session, features: np.ndarray) -> np.ndarray:
    tensor = np.ascontiguousarray(features[None, :, :], dtype=np.float32)
    input_info = session.get_inputs()[0]
    output = session.run(None, {input_info.name: tensor})[0]
    return probabilities_from_output(output, expected_len=features.shape[0])


def run_cupy_inference(session, features) -> np.ndarray:
    cp = require_cupy()
    tensor = cp.ascontiguousarray(features[None, :, :], dtype=cp.float32)
    sequence_len = int(features.shape[0])
    output = cp.empty((1, sequence_len, 4), dtype=cp.float32)
    binding = session.io_binding()
    binding.bind_input(
        session.get_inputs()[0].name,
        "cuda",
        0,
        np.float32,
        tuple(tensor.shape),
        int(tensor.data.ptr),
    )
    binding.bind_output(
        session.get_outputs()[0].name,
        "cuda",
        0,
        np.float32,
        tuple(output.shape),
        int(output.data.ptr),
    )
    synchronize_cupy()
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    return cp.asnumpy(output[0])


def summarize(values: list[float]) -> dict[str, float]:
    samples = np.asarray(values, dtype=np.float64)
    return {
        "mean_ms": float(np.mean(samples)),
        "median_ms": float(np.median(samples)),
        "p95_ms": float(np.percentile(samples, 95)),
        "p99_ms": float(np.percentile(samples, 99)),
        "min_ms": float(np.min(samples)),
        "max_ms": float(np.max(samples)),
    }


def summarize_ort_profile(path: Path) -> dict:
    events = json.loads(path.read_text(encoding="utf-8"))
    by_provider: dict[str, int] = defaultdict(int)
    by_node: dict[str, int] = defaultdict(int)
    for event in events:
        duration = int(event.get("dur", 0))
        provider = event.get("args", {}).get("provider")
        if provider:
            by_provider[str(provider)] += duration
            by_node[str(event.get("name", "unknown"))] += duration
    slowest = sorted(by_node.items(), key=lambda item: item[1], reverse=True)[:20]
    return {
        "profile_path": str(path),
        "provider_duration_us": dict(sorted(by_provider.items())),
        "slowest_node_events_us": dict(slowest),
    }


def main() -> None:
    args = parse_args()
    if args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("warmup must be non-negative and iterations must be positive")
    if args.ort_intra_threads < 0 or args.ort_inter_threads <= 0:
        raise SystemExit("invalid ONNX Runtime thread configuration")
    if args.backend == "cupy" and args.provider == "CPUExecutionProvider":
        raise SystemExit("CuPy backend requires CUDAExecutionProvider or TensorrtExecutionProvider")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    replay = load_replay(args.replay.resolve(), args.frame_index)
    session = create_session(
        args.model.resolve(),
        args.provider,
        args.ort_intra_threads,
        args.ort_inter_threads,
        args.ort_profile,
        args.output.parent / "onnxruntime_profile",
    )

    durations: dict[str, list[float]] = defaultdict(list)
    final_features = None
    final_probabilities = None
    total_runs = args.warmup + args.iterations
    for index in range(total_runs):
        total_started = time.perf_counter_ns()
        features, frontend_times = run_frontend(replay, args.backend)
        if args.backend == "cupy":
            probabilities, inference_ms = timed_call(
                run_cupy_inference,
                session,
                features,
                synchronize=synchronize_cupy,
            )
        else:
            probabilities, inference_ms = timed_call(
                run_numpy_inference, session, features
            )
        _, argmax_ms = timed_call(np.argmax, probabilities, axis=1)
        total_ms = (time.perf_counter_ns() - total_started) / 1e6
        final_features = features
        final_probabilities = probabilities
        if index >= args.warmup:
            for name, value in frontend_times.items():
                durations[name].append(value)
            durations["inference_ms"].append(inference_ms)
            durations["argmax_ms"].append(argmax_ms)
            durations["receiver_total_ms"].append(total_ms)

    if args.backend == "cupy":
        feature_host = require_cupy().asnumpy(final_features)
    else:
        feature_host = np.asarray(final_features)
    predictions = np.argmax(final_probabilities, axis=1).astype(np.int32)
    feature_error = float(
        np.max(np.abs(feature_host - replay["expected_features"]))
    )
    prediction_mismatches = int(
        np.count_nonzero(predictions != replay["expected_prediction"])
    )
    stage_summary = {name: summarize(values) for name, values in durations.items()}
    total_median_ms = stage_summary["receiver_total_ms"]["median_ms"]
    throughput = replay["sequence_len"] / (total_median_ms * 1e-3)
    report = {
        "schema_version": 1,
        "experiment": "baseband_receiver_stage_profile",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "input": {
            "replay": str(args.replay.resolve()),
            "frame_index": args.frame_index,
            "seed": replay["seed"],
            "raw_samples": int(replay["raw"].size),
            "sequence_symbols": replay["sequence_len"],
            "feature_dim": replay["feature_dim"],
        },
        "runtime": {
            "backend": args.backend,
            "provider_requested": args.provider,
            "provider_chain": session.get_providers(),
            "model": str(args.model.resolve()),
            "warmup": args.warmup,
            "iterations": args.iterations,
            "ort_intra_threads": args.ort_intra_threads,
            "ort_inter_threads": args.ort_inter_threads,
        },
        "correctness": {
            "feature_max_abs_error_vs_matlab": feature_error,
            "prediction_mismatches_vs_matlab": prediction_mismatches,
            "all_decisions_match": prediction_mismatches == 0,
        },
        "stages": stage_summary,
        "throughput": {
            "symbols_per_second_median": throughput,
            "target_symbols_per_second": TARGET_SYMBOL_RATE_HZ,
            "fraction_of_target": throughput / TARGET_SYMBOL_RATE_HZ,
            "meets_realtime_target": throughput >= TARGET_SYMBOL_RATE_HZ,
        },
    }
    if args.ort_profile:
        profile_path = Path(session.end_profiling())
        report["onnxruntime_profile"] = summarize_ort_profile(profile_path)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"backend: {args.backend}")
    print(f"provider chain: {session.get_providers()}")
    print(f"feature max abs error: {feature_error:.3e}")
    print(f"prediction mismatches: {prediction_mismatches}")
    for name, stats in stage_summary.items():
        print(f"{name:24s} median {stats['median_ms']:.4f} ms, p95 {stats['p95_ms']:.4f} ms")
    print(f"throughput: {throughput / 1e6:.3f} Msym/s")
    print(f"wrote: {args.output}")


if __name__ == "__main__":
    main()
