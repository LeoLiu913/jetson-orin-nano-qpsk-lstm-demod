#!/usr/bin/env python3
"""Benchmark the validated 510-symbol baseband ONNX sequence on this host."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from deployment_paths import default_artifact_dir, resolve_artifact_file
from onnx_runtime_utils import (
    benchmark_session,
    create_onnx_session,
    run_with_auto_layout,
    summarize_latency,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument("--provider", default="auto", help="Exact ONNX Runtime provider name or 'auto'")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def load_golden_features(path: Path, feature_dim: int, sequence_len: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        features = np.asarray(handle["/X_norm"], dtype=np.float32)
    if features.shape == (sequence_len, feature_dim):
        return features.T
    if features.shape == (feature_dim, sequence_len):
        return features
    raise ValueError(
        f"Golden feature shape {features.shape} does not match "
        f"({sequence_len}, {feature_dim}) or ({feature_dim}, {sequence_len})"
    )


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    model_path = resolve_artifact_file(artifact_dir, metadata["modelFile"])
    vector_path = resolve_artifact_file(artifact_dir, metadata["testVectorFile"])
    features = load_golden_features(vector_path, int(metadata["featureDim"]), int(metadata["sequenceLen"]))

    session = create_onnx_session(model_path, provider=args.provider)
    layout, tensor, _ = run_with_auto_layout(session, features)
    durations = benchmark_session(session, tensor, args.iterations, args.warmup)
    summary = summarize_latency(durations, int(metadata["sequenceLen"]))

    sequence_duration_ms = 1e3 * float(metadata["sequenceLen"]) / float(metadata["symbolRateHz"])
    summary.update(
        {
            "provider_chain": session.get_providers(),
            "layout": layout,
            "iterations": args.iterations,
            "warmup": args.warmup,
            "sequence_symbols": int(metadata["sequenceLen"]),
            "sequence_duration_ms_at_symbol_rate": sequence_duration_ms,
            "median_deadline_ratio": summary["median_ms"] / sequence_duration_ms,
        }
    )

    print(f"Provider chain:              {', '.join(summary['provider_chain'])}")
    print(f"ONNX layout/tensor:          {layout} / {tuple(tensor.shape)}")
    print(f"Warmup / measured runs:      {args.warmup} / {args.iterations}")
    print(f"Mean latency:                {summary['mean_ms']:.6f} ms")
    print(f"Median latency:              {summary['median_ms']:.6f} ms")
    print(f"P95 latency:                 {summary['p95_ms']:.6f} ms")
    print(f"Median throughput:           {summary['symbols_per_second_median']:.3f} symbols/s")
    print(f"510-symbol air time:         {sequence_duration_ms:.6f} ms")
    print(f"Median latency / air time:   {summary['median_deadline_ratio']:.6f}x")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote:                       {args.json_out}")


if __name__ == "__main__":
    main()
