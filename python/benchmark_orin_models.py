#!/usr/bin/env python3
"""Benchmark every passband/baseband H32 ONNX model with explicit providers."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
from onnx_runtime_utils import (  # noqa: E402
    benchmark_session,
    create_onnx_session,
    run_with_auto_layout,
    summarize_latency,
)


MODEL_SPECS = (
    {
        "name": "passband_fs10k_h32",
        "domain": "real_passband",
        "model": "edge_deployment/artifacts/Fs10k_Causal/model.onnx",
        "vectors": (
            "edge_deployment/artifacts/Fs10k_Causal/all_snr/"
            "test_vectors_snr_p10.h5"
        ),
        "symbol_rate_hz": 500.0,
    },
    {
        "name": "passband_fs20k_h32",
        "domain": "real_passband",
        "model": "edge_deployment/artifacts/Fs20k_Causal/model.onnx",
        "vectors": (
            "edge_deployment/artifacts/Fs20k_Causal/all_snr/"
            "test_vectors_snr_p10.h5"
        ),
        "symbol_rate_hz": 500.0,
    },
    {
        "name": "passband_fs40k_h32",
        "domain": "real_passband",
        "model": "edge_deployment/artifacts/Fs40k_Causal/model.onnx",
        "vectors": (
            "edge_deployment/artifacts/Fs40k_Causal/all_snr/"
            "test_vectors_snr_p10.h5"
        ),
        "symbol_rate_hz": 500.0,
    },
    {
        "name": "baseband_8sps_h32",
        "domain": "complex_baseband_iq_features",
        "model": (
            "baseband_deployment/artifacts/baseband_lstm_v3_latency1_full/"
            "python_export/model.onnx"
        ),
        "vectors": (
            "baseband_deployment/artifacts/baseband_lstm_v3_latency1_full/"
            "python_export/test_vectors_golden.h5"
        ),
        "symbol_rate_hz": 1_920_000.0,
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository or extracted bundle root",
    )
    parser.add_argument(
        "--providers",
        nargs="+",
        default=["CPUExecutionProvider"],
        help="Explicit ONNX Runtime providers to benchmark",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("orin_provider_benchmark.json"),
    )
    return parser.parse_args()


def load_vectors(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as handle:
        feature_dim = int(np.asarray(handle["/feature_dim"]).reshape(-1)[0])
        sequence_len = int(np.asarray(handle["/sequence_len"]).reshape(-1)[0])
        features = np.asarray(handle["/X_norm"], dtype=np.float32)
        if features.shape == (sequence_len, feature_dim):
            features = features.T
        if features.shape != (feature_dim, sequence_len):
            raise ValueError(f"{path}: unexpected X_norm shape {features.shape}")
        truth = np.asarray(handle["/y_true"], dtype=np.int32).reshape(-1)
        matlab_pred = np.asarray(
            handle["/matlab_pred"], dtype=np.int32
        ).reshape(-1)
    return features, truth, matlab_pred


def benchmark_one(
    root: Path,
    spec: dict,
    provider: str,
    warmup: int,
    iterations: int,
) -> dict:
    model_path = root / spec["model"]
    vector_path = root / spec["vectors"]
    features, truth, matlab_pred = load_vectors(vector_path)
    session = create_onnx_session(model_path, provider)
    provider_chain = session.get_providers()
    if not provider_chain or provider_chain[0] != provider:
        raise RuntimeError(
            f"{spec['name']}: requested {provider}, got {provider_chain}"
        )

    layout, tensor, probabilities = run_with_auto_layout(session, features)
    predictions = np.argmax(probabilities, axis=1).astype(np.int32)
    mismatch_count = int(np.count_nonzero(predictions != matlab_pred))
    durations = benchmark_session(session, tensor, iterations, warmup)
    latency = summarize_latency(durations, truth.size)
    air_time_ms = 1e3 * truth.size / float(spec["symbol_rate_hz"])
    result = {
        "model": spec["name"],
        "domain": spec["domain"],
        "requested_provider": provider,
        "provider_chain": provider_chain,
        "layout": layout,
        "input_shape": list(tensor.shape),
        "sequence_symbols": int(truth.size),
        "symbol_rate_hz": float(spec["symbol_rate_hz"]),
        "sequence_air_time_ms": air_time_ms,
        "prediction_mismatches_vs_matlab": mismatch_count,
        "ser": float(np.mean(predictions != truth)),
        **latency,
    }
    result["median_latency_to_airtime_ratio"] = (
        result["median_ms"] / air_time_ms
    )
    if mismatch_count:
        raise RuntimeError(
            f"{spec['name']} on {provider}: {mismatch_count} golden mismatches"
        )
    return result


def main() -> None:
    args = parse_args()
    if args.iterations <= 0 or args.warmup < 0:
        raise SystemExit("iterations must be positive and warmup non-negative")
    root = args.bundle_root.resolve()

    import onnxruntime as ort

    available = ort.get_available_providers()
    missing = [provider for provider in args.providers if provider not in available]
    if missing:
        raise SystemExit(
            f"Requested providers unavailable: {missing}; available: {available}"
        )

    rows = []
    for provider in args.providers:
        for spec in MODEL_SPECS:
            result = benchmark_one(
                root, spec, provider, args.warmup, args.iterations
            )
            rows.append(result)
            print(
                f"{provider:27s} {spec['name']:22s} "
                f"median {result['median_ms']:.4f} ms, "
                f"{result['symbols_per_second_median']:.0f} sym/s, "
                f"mismatch {result['prediction_mismatches_vs_matlab']}"
            )

    report = {
        "schema_version": 1,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version,
            "onnxruntime": ort.__version__,
            "available_providers": available,
        },
        "requested_providers": args.providers,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "results": rows,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote: {args.json_out}")


if __name__ == "__main__":
    main()
