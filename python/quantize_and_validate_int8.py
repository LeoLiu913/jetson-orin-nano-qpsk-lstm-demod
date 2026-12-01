#!/usr/bin/env python3
"""Create CPU INT8 ONNX models and validate them on every archived condition."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import h5py
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.quantization.shape_inference import quant_pre_process


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "baseband_deployment"
    / "artifacts"
    / "local_completion"
    / "int8_validation"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--iterations", type=int, default=500)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_session(path: Path) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


def probabilities(session: ort.InferenceSession, features: np.ndarray) -> np.ndarray:
    tensor = np.ascontiguousarray(features[None, :, :], dtype=np.float32)
    output = np.asarray(
        session.run(None, {session.get_inputs()[0].name: tensor})[0]
    )
    output = np.squeeze(output, axis=0)
    if output.ndim != 2 or output.shape[1] != 4:
        raise ValueError(f"unexpected probability shape {output.shape}")
    return output.astype(np.float64)


class PairAccumulator:
    def __init__(self) -> None:
        self.count = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_xx = 0.0
        self.sum_yy = 0.0
        self.sum_xy = 0.0
        self.sum_sq_error = 0.0
        self.sum_abs_error = 0.0
        self.max_abs_error = 0.0

    def add(self, reference: np.ndarray, actual: np.ndarray) -> None:
        x = np.asarray(reference, dtype=np.float64).reshape(-1)
        y = np.asarray(actual, dtype=np.float64).reshape(-1)
        if x.shape != y.shape:
            raise ValueError("probability shapes do not match")
        delta = y - x
        self.count += int(x.size)
        self.sum_x += float(np.sum(x))
        self.sum_y += float(np.sum(y))
        self.sum_xx += float(np.dot(x, x))
        self.sum_yy += float(np.dot(y, y))
        self.sum_xy += float(np.dot(x, y))
        self.sum_sq_error += float(np.dot(delta, delta))
        self.sum_abs_error += float(np.sum(np.abs(delta)))
        self.max_abs_error = max(self.max_abs_error, float(np.max(np.abs(delta))))

    def report(self) -> dict[str, float | int]:
        if self.count == 0:
            raise RuntimeError("no probability values were accumulated")
        numerator = self.count * self.sum_xy - self.sum_x * self.sum_y
        denominator = np.sqrt(
            (self.count * self.sum_xx - self.sum_x**2)
            * (self.count * self.sum_yy - self.sum_y**2)
        )
        return {
            "probability_values": self.count,
            "max_abs_probability_error": self.max_abs_error,
            "mean_abs_probability_error": self.sum_abs_error / self.count,
            "probability_rmse": np.sqrt(self.sum_sq_error / self.count),
            "probability_pearson": float(numerator / denominator),
        }


def quantize_model(source: Path, output_dir: Path) -> tuple[Path, dict[str, object]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    preprocessed = output_dir / "model_preprocessed.onnx"
    quantized = output_dir / "model_int8.onnx"
    quant_pre_process(
        str(source),
        str(preprocessed),
        skip_optimization=False,
        skip_onnx_shape=False,
        skip_symbolic_shape=False,
    )
    quantize_dynamic(
        str(preprocessed),
        str(quantized),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["LSTM", "MatMul", "Gemm"],
    )
    onnx.checker.check_model(onnx.load(quantized))
    return quantized, {
        "source_model": str(source.resolve()),
        "source_sha256": sha256_file(source),
        "source_bytes": source.stat().st_size,
        "int8_model": str(quantized.resolve()),
        "int8_sha256": sha256_file(quantized),
        "int8_bytes": quantized.stat().st_size,
        "size_reduction_percent": 100.0
        * (1.0 - quantized.stat().st_size / source.stat().st_size),
        "method": "ONNX Runtime dynamic signed-INT8 weights for LSTM/MatMul/Gemm",
        "runtime_scope": "CPUExecutionProvider local functional proof",
    }


def read_snr(handle: h5py.File) -> float:
    return float(np.asarray(handle["snr_db"]).reshape(-1)[0])


def evaluate_passband(
    tag: str,
    fp32: ort.InferenceSession,
    int8: ort.InferenceSession,
    accumulator: PairAccumulator,
) -> list[dict[str, object]]:
    all_snr = REPO_ROOT / "edge_deployment" / "artifacts" / tag / "all_snr"
    rows: list[dict[str, object]] = []
    for path in sorted(all_snr.glob("test_vectors_snr_*.h5")):
        with h5py.File(path, "r") as handle:
            features = np.asarray(handle["X_norm"], dtype=np.float32)
            truth = np.asarray(handle["y_true"], dtype=np.int32).reshape(-1)
        reference = probabilities(fp32, features)
        actual = probabilities(int8, features)
        accumulator.add(reference, actual)
        reference_pred = np.argmax(reference, axis=1).astype(np.int32)
        actual_pred = np.argmax(actual, axis=1).astype(np.int32)
        with h5py.File(path, "r") as handle:
            snr_db = read_snr(handle)
            matlab_pred = np.asarray(handle["matlab_pred"], dtype=np.int32).reshape(-1)
        rows.append(
            {
                "family": "passband",
                "model_tag": tag,
                "snr_db": snr_db,
                "sequences": 1,
                "symbols": int(truth.size),
                "fp32_errors": int(np.count_nonzero(reference_pred != truth)),
                "int8_errors": int(np.count_nonzero(actual_pred != truth)),
                "fp32_ser": float(np.mean(reference_pred != truth)),
                "int8_ser": float(np.mean(actual_pred != truth)),
                "ser_delta": float(
                    np.mean(actual_pred != truth) - np.mean(reference_pred != truth)
                ),
                "int8_vs_fp32_mismatches": int(
                    np.count_nonzero(actual_pred != reference_pred)
                ),
                "fp32_vs_matlab_mismatches": int(
                    np.count_nonzero(reference_pred != matlab_pred)
                ),
            }
        )
    return rows


def evaluate_baseband(
    fp32: ort.InferenceSession,
    int8: ort.InferenceSession,
    accumulator: PairAccumulator,
) -> list[dict[str, object]]:
    all_snr = (
        REPO_ROOT
        / "baseband_deployment"
        / "artifacts"
        / "orin_professor_e2e"
        / "baseband"
        / "all_snr"
    )
    rows: list[dict[str, object]] = []
    for path in sorted(all_snr.glob("comparison_snr_*.h5")):
        fp32_errors = int8_errors = mismatch = fp32_matlab_mismatch = 0
        symbols = 0
        with h5py.File(path, "r") as handle:
            snr_db = read_snr(handle)
            frame_names = sorted(name for name in handle if name.startswith("frame_"))
            for frame_name in frame_names:
                group = handle[frame_name]
                features = np.asarray(group["X_norm"], dtype=np.float32)
                truth_full = np.asarray(group["labels_lstm"], dtype=np.int32).reshape(-1)
                indices = np.asarray(
                    group["eval_lstm_index_zero_based"], dtype=np.int32
                ).reshape(-1)
                reference = probabilities(fp32, features)
                actual = probabilities(int8, features)
                accumulator.add(reference, actual)
                reference_pred_full = np.argmax(reference, axis=1).astype(np.int32)
                actual_pred_full = np.argmax(actual, axis=1).astype(np.int32)
                matlab_pred_full = np.asarray(
                    group["matlab_lstm_pred"], dtype=np.int32
                ).reshape(-1)
                truth = truth_full[indices]
                reference_pred = reference_pred_full[indices]
                actual_pred = actual_pred_full[indices]
                symbols += int(indices.size)
                fp32_errors += int(np.count_nonzero(reference_pred != truth))
                int8_errors += int(np.count_nonzero(actual_pred != truth))
                mismatch += int(np.count_nonzero(actual_pred != reference_pred))
                fp32_matlab_mismatch += int(
                    np.count_nonzero(reference_pred_full != matlab_pred_full)
                )
        rows.append(
            {
                "family": "baseband",
                "model_tag": "Baseband_H32_v3",
                "snr_db": snr_db,
                "sequences": len(frame_names),
                "symbols": symbols,
                "fp32_errors": fp32_errors,
                "int8_errors": int8_errors,
                "fp32_ser": fp32_errors / symbols,
                "int8_ser": int8_errors / symbols,
                "ser_delta": (int8_errors - fp32_errors) / symbols,
                "int8_vs_fp32_mismatches": mismatch,
                "fp32_vs_matlab_mismatches": fp32_matlab_mismatch,
            }
        )
    return rows


def latency(
    session: ort.InferenceSession,
    features: np.ndarray,
    warmup: int,
    iterations: int,
) -> dict[str, float | int]:
    tensor = np.ascontiguousarray(features[None, :, :], dtype=np.float32)
    name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {name: tensor})
    durations: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        session.run(None, {name: tensor})
        durations.append((time.perf_counter_ns() - started) / 1e6)
    values = np.asarray(durations, dtype=np.float64)
    return {
        "iterations": iterations,
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": float(np.min(values)),
        "max_ms": float(np.max(values)),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_specs = {
        "Fs10k_Causal": REPO_ROOT / "edge_deployment/artifacts/Fs10k_Causal/model.onnx",
        "Fs20k_Causal": REPO_ROOT / "edge_deployment/artifacts/Fs20k_Causal/model.onnx",
        "Fs40k_Causal": REPO_ROOT / "edge_deployment/artifacts/Fs40k_Causal/model.onnx",
        "Baseband_H32_v3": (
            REPO_ROOT
            / "baseband_deployment/artifacts/baseband_lstm_v3_latency1_full/python_export/model.onnx"
        ),
    }
    condition_rows: list[dict[str, object]] = []
    model_rows: list[dict[str, object]] = []
    for tag, source in model_specs.items():
        print(f"[{tag}] preprocessing and quantizing ...", flush=True)
        quantized, metadata = quantize_model(source, output_dir / tag)
        fp32_session = create_session(source)
        int8_session = create_session(quantized)
        accumulator = PairAccumulator()
        if tag.startswith("Fs"):
            rows = evaluate_passband(tag, fp32_session, int8_session, accumulator)
            first_path = sorted(
                (source.parent / "all_snr").glob("test_vectors_snr_*.h5")
            )[0]
            with h5py.File(first_path, "r") as handle:
                latency_features = np.asarray(handle["X_norm"], dtype=np.float32)
        else:
            rows = evaluate_baseband(fp32_session, int8_session, accumulator)
            first_path = sorted(
                (
                    REPO_ROOT
                    / "baseband_deployment/artifacts/orin_professor_e2e/baseband/all_snr"
                ).glob("comparison_snr_*.h5")
            )[0]
            with h5py.File(first_path, "r") as handle:
                latency_features = np.asarray(handle["frame_000/X_norm"], dtype=np.float32)
        condition_rows.extend(rows)
        total_symbols = int(sum(int(row["symbols"]) for row in rows))
        fp32_errors = int(sum(int(row["fp32_errors"]) for row in rows))
        int8_errors = int(sum(int(row["int8_errors"]) for row in rows))
        mismatches = int(
            sum(int(row["int8_vs_fp32_mismatches"]) for row in rows)
        )
        fp32_matlab = int(
            sum(int(row["fp32_vs_matlab_mismatches"]) for row in rows)
        )
        probability_metrics = accumulator.report()
        fp32_latency = latency(fp32_session, latency_features, args.warmup, args.iterations)
        int8_latency = latency(int8_session, latency_features, args.warmup, args.iterations)
        model_row = {
            "model_tag": tag,
            **metadata,
            "conditions": len(rows),
            "sequences": int(sum(int(row["sequences"]) for row in rows)),
            "evaluated_symbols": total_symbols,
            "fp32_errors": fp32_errors,
            "int8_errors": int8_errors,
            "fp32_ser": fp32_errors / total_symbols,
            "int8_ser": int8_errors / total_symbols,
            "ser_delta": (int8_errors - fp32_errors) / total_symbols,
            "int8_vs_fp32_mismatches": mismatches,
            "int8_vs_fp32_mismatch_rate": mismatches / total_symbols,
            "fp32_vs_matlab_mismatches": fp32_matlab,
            **probability_metrics,
            "fp32_latency_median_ms": fp32_latency["median_ms"],
            "fp32_latency_p99_ms": fp32_latency["p99_ms"],
            "int8_latency_median_ms": int8_latency["median_ms"],
            "int8_latency_p99_ms": int8_latency["p99_ms"],
            "int8_vs_fp32_median_speedup": (
                fp32_latency["median_ms"] / int8_latency["median_ms"]
            ),
        }
        model_rows.append(model_row)
        (output_dir / tag / "validation_summary.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "status": "complete",
                    "model": model_row,
                    "fp32_latency": fp32_latency,
                    "int8_latency": int8_latency,
                    "conditions": rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"[{tag}] {total_symbols} symbols, mismatches {mismatches} "
            f"({100*mismatches/total_symbols:.4f}%), SER delta "
            f"{model_row['ser_delta']:+.3e}, median speedup "
            f"{model_row['int8_vs_fp32_median_speedup']:.2f}x",
            flush=True,
        )

    write_csv(output_dir / "int8_by_condition.csv", condition_rows)
    write_csv(output_dir / "int8_model_summary.csv", model_rows)
    result = {
        "schema_version": 1,
        "experiment": "local_dynamic_int8_full_archived_suite",
        "status": "complete",
        "scope": (
            "Local ONNX Runtime CPU functional validation. TensorRT INT8 latency, "
            "power, and thermals still require the target Orin."
        ),
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "provider": "CPUExecutionProvider",
        },
        "models": model_rows,
        "acceptance": {
            "all_models_execute": len(model_rows) == 4,
            "fp32_matches_matlab_everywhere": all(
                int(row["fp32_vs_matlab_mismatches"]) == 0 for row in model_rows
            ),
            "max_absolute_ser_delta": max(
                abs(float(row["ser_delta"])) for row in model_rows
            ),
            "max_decision_mismatch_rate": max(
                float(row["int8_vs_fp32_mismatch_rate"]) for row in model_rows
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Complete: {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
