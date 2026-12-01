#!/usr/bin/env python3
"""Benchmark dynamic-batch baseband ONNX throughput and golden correctness."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import h5py
import numpy as np

from deployment_paths import default_artifact_dir, resolve_artifact_file
from onnx_runtime_utils import (
    benchmark_session,
    create_onnx_session,
    run_batched_btl,
    summarize_latency,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument("--metadata-name", default="metadata_batch.json")
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
        help=(
            "Ordered provider chain, for example TensorrtExecutionProvider "
            "CUDAExecutionProvider CPUExecutionProvider"
        ),
    )
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 2, 4, 8, 16])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--json-out", type=Path, default=Path("benchmark_batch.json"))
    return parser.parse_args()


def load_golden_vectors(
    path: Path,
    feature_dim: int,
    sequence_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["/X_norm"], dtype=np.float32)
        matlab_pred = np.asarray(handle["/matlab_pred"], dtype=np.int32).reshape(-1)
        truth = np.asarray(handle["/y_true"], dtype=np.int32).reshape(-1)
    if features.shape == (sequence_len, feature_dim):
        features = features.T
    if features.shape != (feature_dim, sequence_len):
        raise ValueError(
            f"Golden feature shape {features.shape} does not match "
            f"({feature_dim}, {sequence_len})"
        )
    if matlab_pred.size != sequence_len or truth.size != sequence_len:
        raise ValueError("Golden prediction/label length does not match metadata")
    return features, matlab_pred, truth


def main() -> None:
    args = parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise SystemExit("iterations must be positive and warmup non-negative")
    if not args.batch_sizes or any(size <= 0 for size in args.batch_sizes):
        raise SystemExit("batch sizes must be positive")
    if len(set(args.batch_sizes)) != len(args.batch_sizes):
        raise SystemExit("batch sizes must not contain duplicates")

    artifact_dir = args.artifact_dir.resolve()
    metadata_path = artifact_dir / args.metadata_name
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if not metadata.get("dynamicBatch", False) and len(args.batch_sizes) > 1:
        raise SystemExit(f"{metadata_path} does not describe a dynamic-batch model")

    model_path = resolve_artifact_file(artifact_dir, metadata["modelFile"])
    vector_path = resolve_artifact_file(artifact_dir, metadata["testVectorFile"])
    feature_dim = int(metadata["featureDim"])
    sequence_len = int(metadata["sequenceLen"])
    symbol_rate_hz = float(metadata["symbolRateHz"])
    features, matlab_pred, truth = load_golden_vectors(
        vector_path,
        feature_dim,
        sequence_len,
    )

    session_started = time.perf_counter()
    session = create_onnx_session(model_path, provider=args.providers)
    session_creation_seconds = time.perf_counter() - session_started
    provider_chain = session.get_providers()
    if provider_chain[: len(args.providers)] != args.providers:
        raise RuntimeError(
            f"Requested provider chain {args.providers}, got {provider_chain}"
        )

    rows = []
    frame_air_time_ms = 1e3 * sequence_len / symbol_rate_hz
    for batch_size in args.batch_sizes:
        first_run_started = time.perf_counter()
        tensor, probabilities = run_batched_btl(session, features, batch_size)
        first_run_seconds = time.perf_counter() - first_run_started
        predictions = np.argmax(probabilities, axis=2).astype(np.int32)
        expected_predictions = np.broadcast_to(matlab_pred, predictions.shape)
        mismatch_count = int(np.count_nonzero(predictions != expected_predictions))
        if mismatch_count:
            raise RuntimeError(
                f"Batch {batch_size} has {mismatch_count} prediction mismatches vs MATLAB"
            )

        durations = benchmark_session(
            session,
            tensor,
            iterations=args.iterations,
            warmup=args.warmup,
        )
        total_symbols = batch_size * sequence_len
        latency = summarize_latency(durations, total_symbols)
        batch_air_time_ms = 1e3 * total_symbols / symbol_rate_hz
        median_ms = latency["median_ms"]
        rows.append(
            {
                "batch_size": batch_size,
                "input_shape": list(tensor.shape),
                "first_run_ms": first_run_seconds * 1e3,
                "prediction_mismatches_vs_matlab": mismatch_count,
                "ser": float(np.mean(predictions != truth[None, :])),
                "total_symbols": total_symbols,
                "batch_air_time_ms": batch_air_time_ms,
                "mean_batch_fill_wait_ms": 0.5 * (batch_size - 1) * frame_air_time_ms,
                "max_batch_fill_wait_ms": (batch_size - 1) * frame_air_time_ms,
                "median_latency_to_airtime_ratio": median_ms / batch_air_time_ms,
                "realtime_throughput_margin": batch_air_time_ms / median_ms,
                "amortized_compute_ms_per_frame": median_ms / batch_size,
                "oldest_frame_completion_ms": (
                    (batch_size - 1) * frame_air_time_ms + median_ms
                ),
                **latency,
            }
        )

    baseline = next((row for row in rows if row["batch_size"] == 1), None)
    for row in rows:
        row["throughput_speedup_vs_batch_1"] = (
            row["symbols_per_second_median"] / baseline["symbols_per_second_median"]
            if baseline is not None
            else None
        )

    import onnxruntime as ort

    report = {
        "schema_version": 1,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "onnxruntime": ort.__version__,
        },
        "model": str(model_path),
        "metadata": str(metadata_path),
        "provider_chain": provider_chain,
        "session_creation_seconds": session_creation_seconds,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "symbol_rate_hz": symbol_rate_hz,
        "sequence_symbols": sequence_len,
        "batch_data": "one MATLAB golden frame repeated independently",
        "results": rows,
    }

    print(f"Provider chain:   {', '.join(provider_chain)}")
    print(f"Session creation: {session_creation_seconds:.3f} s")
    print()
    print(
        " B   median ms   compute/frame   max fill   speedup   "
        "deadline ratio   margin   mismatch"
    )
    for row in rows:
        speedup = row["throughput_speedup_vs_batch_1"]
        speedup_text = f"{speedup:7.3f}x" if speedup is not None else "      -"
        print(
            f"{row['batch_size']:2d}   "
            f"{row['median_ms']:9.4f}   "
            f"{row['amortized_compute_ms_per_frame']:13.4f}   "
            f"{row['max_batch_fill_wait_ms']:8.4f}   "
            f"{speedup_text}   "
            f"{row['median_latency_to_airtime_ratio']:12.4f}   "
            f"{row['realtime_throughput_margin']:6.3f}x   "
            f"{row['prediction_mismatches_vs_matlab']:8d}"
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {args.json_out}")


if __name__ == "__main__":
    main()
