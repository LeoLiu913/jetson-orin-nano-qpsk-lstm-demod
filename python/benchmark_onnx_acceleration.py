#!/usr/bin/env python3
"""Benchmark baseband ONNX precision, batching, I/O copies, and node placement."""

from __future__ import annotations

import argparse
import collections
import json
import platform
import tempfile
import time
from pathlib import Path

import h5py
import numpy as np

from deployment_paths import (
    default_artifact_dir,
    resolve_artifact_file,
)
from onnx_runtime_utils import summarize_latency


VARIANTS = (
    ("fp32_fixed", "metadata.json", False, "fp32"),
    ("fp16_fixed", "metadata_fp16.json", False, "fp16"),
    ("fp32_dynamic_batch", "metadata_batch.json", True, "fp32"),
    ("fp16_dynamic_batch", "metadata_batch_fp16.json", True, "fp16"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8])
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("baseband_acceleration_benchmark.json"),
    )
    return parser.parse_args()


def load_golden(
    path: Path,
    feature_dim: int,
    sequence_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["/X_norm"], dtype=np.float32)
        matlab_pred = np.asarray(handle["/matlab_pred"], dtype=np.int32).reshape(-1)
        matlab_probs = np.asarray(handle["/matlab_probs"], dtype=np.float32)
        truth = np.asarray(handle["/y_true"], dtype=np.int32).reshape(-1)
    if features.shape == (sequence_len, feature_dim):
        features = features.T
    if matlab_probs.shape == (4, sequence_len):
        matlab_probs = matlab_probs.T
    if features.shape != (feature_dim, sequence_len):
        raise ValueError(f"unexpected feature shape {features.shape}")
    if matlab_probs.shape != (sequence_len, 4):
        raise ValueError(f"unexpected MATLAB probability shape {matlab_probs.shape}")
    return features, matlab_pred, matlab_probs, truth


def provider_chain(provider: str, precision: str):
    if provider == "TensorrtExecutionProvider":
        options = {
            "trt_fp16_enable": precision == "fp16",
            "trt_engine_cache_enable": False,
            # Keep benchmark runs self-contained instead of writing an implicit
            # TensorRT timing-cache file into the caller's working directory.
            "trt_timing_cache_enable": False,
        }
        return [
            ("TensorrtExecutionProvider", options),
            "CUDAExecutionProvider",
            "CPUExecutionProvider",
        ]
    if provider == "CUDAExecutionProvider":
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return [provider]


def make_tensor(features: np.ndarray, batch_size: int) -> np.ndarray:
    single = np.ascontiguousarray(features.T[None, :, :], dtype=np.float32)
    return np.repeat(single, batch_size, axis=0)


def normalize_output(output: np.ndarray, batch_size: int, sequence_len: int) -> np.ndarray:
    values = np.asarray(output, dtype=np.float32)
    if values.shape == (batch_size, sequence_len, 4):
        return values
    if values.shape == (sequence_len, batch_size, 4):
        return np.transpose(values, (1, 0, 2))
    raise ValueError(f"unexpected ONNX output shape {values.shape}")


def timed_host_runs(session, tensor: np.ndarray, warmup: int, iterations: int):
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: tensor})
    durations = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        started = time.perf_counter()
        session.run(None, {input_name: tensor})
        durations[index] = time.perf_counter() - started
    return durations


def timed_device_runs(
    session,
    tensor: np.ndarray,
    output_shape: tuple[int, int, int],
    warmup: int,
    iterations: int,
):
    import onnxruntime as ort

    input_value = ort.OrtValue.ortvalue_from_numpy(tensor, "cuda", 0)
    output_value = ort.OrtValue.ortvalue_from_shape_and_type(
        output_shape,
        np.float32,
        "cuda",
        0,
    )
    binding = session.io_binding()
    binding.bind_ortvalue_input(session.get_inputs()[0].name, input_value)
    binding.bind_ortvalue_output(session.get_outputs()[0].name, output_value)
    for _ in range(warmup):
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
    durations = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        started = time.perf_counter()
        session.run_with_iobinding(binding)
        binding.synchronize_outputs()
        durations[index] = time.perf_counter() - started
    return durations, normalize_output(
        binding.copy_outputs_to_cpu()[0],
        output_shape[0],
        output_shape[1],
    )


def node_provider_counts(model: Path, providers, tensor: np.ndarray) -> dict[str, int]:
    import onnxruntime as ort

    with tempfile.TemporaryDirectory(prefix="ort_profile_") as directory:
        options = ort.SessionOptions()
        options.enable_profiling = True
        options.profile_file_prefix = str(Path(directory) / "profile")
        session = ort.InferenceSession(
            str(model),
            sess_options=options,
            providers=providers,
        )
        session.run(None, {session.get_inputs()[0].name: tensor})
        profile_path = Path(session.end_profiling())
        events = json.loads(profile_path.read_text(encoding="utf-8"))
    counts: collections.Counter[str] = collections.Counter()
    for event in events:
        provider = event.get("args", {}).get("provider")
        if provider:
            counts[str(provider)] += 1
    return dict(sorted(counts.items()))


def benchmark_combination(
    model: Path,
    provider: str,
    precision: str,
    tensor: np.ndarray,
    matlab_pred: np.ndarray,
    matlab_probs: np.ndarray,
    truth: np.ndarray,
    symbol_rate_hz: float,
    warmup: int,
    iterations: int,
) -> dict[str, object]:
    import onnxruntime as ort

    providers = provider_chain(provider, precision)
    started = time.perf_counter()
    session = ort.InferenceSession(str(model), providers=providers)
    session_creation_seconds = time.perf_counter() - started
    active = session.get_providers()
    if not active or active[0] != provider:
        raise RuntimeError(f"requested {provider}, active chain is {active}")
    sequence_len = matlab_pred.size
    batch_size = tensor.shape[0]
    output = normalize_output(
        session.run(None, {session.get_inputs()[0].name: tensor})[0],
        batch_size,
        sequence_len,
    )
    expected_pred = np.broadcast_to(matlab_pred, (batch_size, sequence_len))
    expected_probs = np.broadcast_to(
        matlab_probs,
        (batch_size, sequence_len, 4),
    )
    predictions = np.argmax(output, axis=2).astype(np.int32)
    total_symbols = batch_size * sequence_len
    air_time_ms = 1e3 * total_symbols / symbol_rate_hz
    row: dict[str, object] = {
        "provider_chain": active,
        "session_creation_seconds": session_creation_seconds,
        "input_shape": list(tensor.shape),
        "prediction_mismatches_vs_matlab": int(
            np.count_nonzero(predictions != expected_pred)
        ),
        "max_probability_abs_error_vs_matlab": float(
            np.max(np.abs(output - expected_probs))
        ),
        "ser": float(np.mean(predictions != truth[None, :])),
        "total_symbols": total_symbols,
        "batch_air_time_ms": air_time_ms,
        "node_provider_counts": node_provider_counts(model, providers, tensor),
    }
    host = summarize_latency(
        timed_host_runs(session, tensor, warmup, iterations),
        total_symbols,
    )
    host["latency_to_airtime_ratio"] = host["median_ms"] / air_time_ms
    row["blocking_session_run"] = host
    if provider in {"CUDAExecutionProvider", "TensorrtExecutionProvider"}:
        device_durations, device_output = timed_device_runs(
            session,
            tensor,
            (batch_size, sequence_len, 4),
            warmup,
            iterations,
        )
        device_predictions = np.argmax(device_output, axis=2).astype(np.int32)
        device = summarize_latency(device_durations, total_symbols)
        device["latency_to_airtime_ratio"] = device["median_ms"] / air_time_ms
        device["prediction_mismatches_vs_matlab"] = int(
            np.count_nonzero(device_predictions != expected_pred)
        )
        row["device_resident_io_binding"] = device
    return row


def main() -> None:
    args = parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise SystemExit("iterations must be positive and warmup non-negative")
    if not args.batch_sizes or any(value <= 0 for value in args.batch_sizes):
        raise SystemExit("batch sizes must be positive")
    artifact_dir = args.artifact_dir.resolve()

    import onnxruntime as ort

    missing = [name for name in args.providers if name not in ort.get_available_providers()]
    if missing:
        raise SystemExit(
            f"requested providers unavailable: {missing}; "
            f"available: {ort.get_available_providers()}"
        )

    rows: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []
    for variant, metadata_name, dynamic_batch, precision in VARIANTS:
        metadata_path = artifact_dir / metadata_name
        if not metadata_path.is_file():
            skipped.append({"variant": variant, "reason": f"missing {metadata_name}"})
            continue
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        model = resolve_artifact_file(artifact_dir, metadata["modelFile"])
        vectors = resolve_artifact_file(artifact_dir, metadata["testVectorFile"])
        feature_dim = int(metadata["featureDim"])
        sequence_len = int(metadata["sequenceLen"])
        symbol_rate_hz = float(metadata["symbolRateHz"])
        features, matlab_pred, matlab_probs, truth = load_golden(
            vectors,
            feature_dim,
            sequence_len,
        )
        batches = args.batch_sizes if dynamic_batch else [1]
        for provider in args.providers:
            for batch_size in batches:
                print(
                    f"{variant:20s} {provider:27s} batch={batch_size}",
                    flush=True,
                )
                tensor = make_tensor(features, batch_size)
                base = {
                    "variant": variant,
                    "precision": precision,
                    "dynamic_batch": dynamic_batch,
                    "model": str(model),
                    "provider": provider,
                    "batch_size": batch_size,
                }
                try:
                    result = benchmark_combination(
                        model,
                        provider,
                        precision,
                        tensor,
                        matlab_pred,
                        matlab_probs,
                        truth,
                        symbol_rate_hz,
                        args.warmup,
                        args.iterations,
                    )
                    rows.append({**base, "status": "ok", **result})
                except Exception as exc:
                    rows.append({**base, "status": "error", "error": repr(exc)})
                    print(f"  ERROR: {exc!r}", flush=True)

    report = {
        "schema_version": 1,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "available_providers": ort.get_available_providers(),
        },
        "artifact_dir": str(artifact_dir),
        "warmup": args.warmup,
        "iterations": args.iterations,
        "measurement_contract": {
            "blocking_session_run": "CPU NumPy input and CPU output; includes transfers",
            "device_resident_io_binding": (
                "input/output preallocated on CUDA device; excludes steady-state host transfers"
            ),
            "session_creation_excluded": True,
        },
        "rows": rows,
        "skipped_variants": skipped,
        "all_successful_predictions_match_matlab": all(
            row.get("prediction_mismatches_vs_matlab", 0) == 0
            for row in rows
            if row["status"] == "ok"
        ),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {args.json_out}")


if __name__ == "__main__":
    main()
