#!/usr/bin/env python3
"""Measure H32 ONNX cold start, TensorRT cache reuse, and resident inference."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from deployment_paths import default_artifact_dir, resolve_artifact_file


TRT_PROVIDER = "TensorrtExecutionProvider"
CUDA_PROVIDER = "CUDAExecutionProvider"
CPU_PROVIDER = "CPUExecutionProvider"
EXPECTED_HIDDEN_UNITS = 32


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument("--metadata", default="metadata_fp16.json")
    parser.add_argument("--provider", default=TRT_PROVIDER)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("orin_tensorrt_startup_h32"),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Enable TensorRT EP CUDA graph capture for the startup trials",
    )
    parser.add_argument("--worker-config", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", type=Path, help=argparse.SUPPRESS)
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    return {
        "count": len(values),
        "mean_seconds": statistics.fmean(values),
        "median_seconds": statistics.median(values),
        "p95_seconds": percentile(values, 0.95),
        "min_seconds": min(values),
        "max_seconds": max(values),
    }


def validate_h32_metadata(metadata: dict[str, object]) -> None:
    hidden_units = int(metadata.get("hiddenUnits", -1))
    if hidden_units != EXPECTED_HIDDEN_UNITS:
        raise ValueError(
            f"Orin paper/baseband deployment contract requires H32, got H{hidden_units}"
        )


def cache_prefix(model: Path, precision: str) -> str:
    return f"h32_{precision}_{sha256(model)[:16]}"


def provider_configuration(
    provider: str,
    precision: str,
    cache_enabled: bool,
    cache_dir: Path | None,
    prefix: str,
    cuda_graph: bool,
) -> list[object]:
    if provider == TRT_PROVIDER:
        options: dict[str, object] = {
            "trt_fp16_enable": precision == "fp16",
            "trt_engine_cache_enable": cache_enabled,
            "trt_timing_cache_enable": cache_enabled,
            "trt_cuda_graph_enable": cuda_graph,
        }
        if cache_enabled:
            if cache_dir is None:
                raise ValueError("TensorRT cache requires a cache directory")
            options.update(
                {
                    "trt_engine_cache_path": str(cache_dir),
                    "trt_timing_cache_path": str(cache_dir),
                    "trt_engine_cache_prefix": prefix,
                }
            )
        return [
            (TRT_PROVIDER, options),
            CUDA_PROVIDER,
            CPU_PROVIDER,
        ]
    if cache_enabled:
        raise ValueError("TensorRT cache can only be enabled for TensorRT provider")
    if provider == CUDA_PROVIDER:
        return [CUDA_PROVIDER, CPU_PROVIDER]
    if provider == CPU_PROVIDER:
        return [CPU_PROVIDER]
    raise ValueError(f"unsupported provider: {provider}")


def normalize_output(output, sequence_len: int):
    import numpy as np

    values = np.asarray(output, dtype=np.float32)
    if values.shape == (1, sequence_len, 4):
        return values[0]
    if values.shape == (sequence_len, 1, 4):
        return values[:, 0, :]
    raise ValueError(f"unexpected ONNX output shape {values.shape}")


def profile_provider_counts(profile_path: Path) -> dict[str, int]:
    events = json.loads(profile_path.read_text(encoding="utf-8"))
    counts: collections.Counter[str] = collections.Counter()
    for event in events:
        provider = event.get("args", {}).get("provider")
        if provider:
            counts[str(provider)] += 1
    return dict(sorted(counts.items()))


def worker_main(config_path: Path, output_path: Path) -> None:
    process_started = time.perf_counter()
    import_started = time.perf_counter()
    import h5py
    import numpy as np
    import onnxruntime as ort

    import_seconds = time.perf_counter() - import_started
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = Path(config["model"])
    vectors = Path(config["vectors"])
    cache_dir = Path(config["cache_dir"]) if config.get("cache_dir") else None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    load_started = time.perf_counter()
    with h5py.File(vectors, "r") as handle:
        features = np.asarray(handle["/X_norm"], dtype=np.float32)
        matlab_pred = np.asarray(handle["/matlab_pred"], dtype=np.int32).reshape(-1)
    feature_dim = int(config["feature_dim"])
    sequence_len = int(config["sequence_len"])
    if features.shape == (sequence_len, feature_dim):
        features = features.T
    if features.shape != (feature_dim, sequence_len):
        raise ValueError(f"unexpected feature shape {features.shape}")
    tensor = np.ascontiguousarray(features.T[None, :, :], dtype=np.float32)
    artifact_load_seconds = time.perf_counter() - load_started

    profile_prefix = Path(config["profile_prefix"])
    profile_prefix.parent.mkdir(parents=True, exist_ok=True)
    session_options = ort.SessionOptions()
    session_options.enable_profiling = True
    session_options.profile_file_prefix = str(profile_prefix)
    providers = provider_configuration(
        provider=str(config["provider"]),
        precision=str(config["precision"]),
        cache_enabled=bool(config["cache_enabled"]),
        cache_dir=cache_dir,
        prefix=str(config["cache_prefix"]),
        cuda_graph=bool(config["cuda_graph"]),
    )

    session_started = time.perf_counter()
    session = ort.InferenceSession(
        str(model),
        sess_options=session_options,
        providers=providers,
    )
    session_creation_seconds = time.perf_counter() - session_started
    active_providers = session.get_providers()
    requested_provider = str(config["provider"])
    if not active_providers or active_providers[0] != requested_provider:
        raise RuntimeError(
            f"requested {requested_provider}, active chain is {active_providers}"
        )

    input_name = session.get_inputs()[0].name
    first_started = time.perf_counter()
    output = normalize_output(
        session.run(None, {input_name: tensor})[0],
        sequence_len,
    )
    first_inference_seconds = time.perf_counter() - first_started
    predictions = np.argmax(output, axis=1).astype(np.int32)
    mismatch_count = int(np.count_nonzero(predictions != matlab_pred))
    worker_time_to_first_decision_seconds = time.perf_counter() - process_started

    warmup_started = time.perf_counter()
    for _ in range(int(config["warmup"])):
        session.run(None, {input_name: tensor})
    warmup_seconds = time.perf_counter() - warmup_started
    worker_ready_after_warmup_seconds = time.perf_counter() - process_started
    durations: list[float] = []
    for _ in range(int(config["iterations"])):
        started = time.perf_counter()
        session.run(None, {input_name: tensor})
        durations.append(time.perf_counter() - started)

    profile_path = Path(session.end_profiling())
    provider_counts = profile_provider_counts(profile_path)
    provider_gate = provider_counts.get(requested_provider, 0) > 0
    report = {
        "schema_version": 1,
        "phase": config["phase"],
        "trial": config["trial"],
        "provider": requested_provider,
        "precision": config["precision"],
        "cache_enabled": bool(config["cache_enabled"]),
        "cuda_graph": bool(config["cuda_graph"]),
        "model": str(model),
        "model_sha256": config["model_sha256"],
        "cache_prefix": config["cache_prefix"],
        "active_providers": active_providers,
        "provider_node_counts": provider_counts,
        "provider_gate_passed": provider_gate,
        "prediction_mismatches_vs_matlab": mismatch_count,
        "python_package_import_seconds": import_seconds,
        "artifact_load_seconds": artifact_load_seconds,
        "session_creation_seconds": session_creation_seconds,
        "first_inference_seconds": first_inference_seconds,
        "worker_time_to_first_decision_seconds": (
            worker_time_to_first_decision_seconds
        ),
        "warmup_seconds": warmup_seconds,
        "worker_ready_after_warmup_seconds": worker_ready_after_warmup_seconds,
        "steady_state": summarize(durations),
        "worker_elapsed_seconds": time.perf_counter() - process_started,
        "profile": str(profile_path),
        "onnxruntime_version": ort.__version__,
        "available_providers": ort.get_available_providers(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def run_worker(config: dict[str, object], output_dir: Path) -> dict[str, object]:
    phase = str(config["phase"])
    trial = int(config["trial"])
    trial_dir = output_dir / "trials" / phase / f"trial_{trial:02d}"
    trial_dir.mkdir(parents=True, exist_ok=True)
    config_path = trial_dir / "worker_config.json"
    output_path = trial_dir / "worker_result.json"
    config["profile_prefix"] = str(trial_dir / "ort_profile")
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-config",
        str(config_path),
        "--worker-output",
        str(output_path),
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=os.environ.copy(),
        check=False,
    )
    process_wall_seconds = time.perf_counter() - started
    (trial_dir / "worker.log").write_text(completed.stdout, encoding="utf-8")
    if completed.returncode != 0 or not output_path.is_file():
        return {
            "phase": phase,
            "trial": trial,
            "status": "error",
            "returncode": completed.returncode,
            "process_wall_seconds": process_wall_seconds,
            "error": completed.stdout.strip(),
        }
    result = json.loads(output_path.read_text(encoding="utf-8"))
    result.update(
        {
            "status": "ok",
            "returncode": completed.returncode,
            "process_wall_seconds": process_wall_seconds,
        }
    )
    return result


def phase_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    successful = [row for row in rows if row["status"] == "ok"]
    keys = (
        "process_wall_seconds",
        "python_package_import_seconds",
        "artifact_load_seconds",
        "session_creation_seconds",
        "first_inference_seconds",
        "worker_time_to_first_decision_seconds",
        "worker_ready_after_warmup_seconds",
    )
    return {
        "attempted": len(rows),
        "successful": len(successful),
        "metrics": {
            key: summarize([float(row[key]) for row in successful])
            for key in keys
        },
        "all_predictions_match_matlab": bool(successful)
        and all(int(row["prediction_mismatches_vs_matlab"]) == 0 for row in successful),
        "all_provider_gates_passed": bool(successful)
        and all(bool(row["provider_gate_passed"]) for row in successful),
    }


def cache_inventory(cache_dir: Path) -> list[dict[str, object]]:
    return [
        {
            "path": str(path.relative_to(cache_dir)),
            "bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in sorted(cache_dir.rglob("*"))
        if path.is_file()
    ]


def cache_effect(phase_summaries: dict[str, dict[str, object]]) -> dict[str, object]:
    if "uncached" not in phase_summaries or "cache_warm" not in phase_summaries:
        return {}
    result: dict[str, object] = {}
    for metric in (
        "session_creation_seconds",
        "worker_time_to_first_decision_seconds",
        "worker_ready_after_warmup_seconds",
    ):
        uncached = float(
            phase_summaries["uncached"]["metrics"][metric]["median_seconds"]
        )
        cached = float(
            phase_summaries["cache_warm"]["metrics"][metric]["median_seconds"]
        )
        result[metric] = {
            "uncached_median_seconds": uncached,
            "warm_cache_median_seconds": cached,
            "seconds_saved": uncached - cached,
            "speedup": uncached / cached if cached > 0 else None,
        }
    return result


def main() -> None:
    args = parse_args()
    if args.worker_config is not None or args.worker_output is not None:
        if args.worker_config is None or args.worker_output is None:
            raise SystemExit("worker config and output must be supplied together")
        worker_main(args.worker_config, args.worker_output)
        return
    if args.repeats <= 0 or args.warmup < 0 or args.iterations <= 0:
        raise SystemExit("repeats/iterations must be positive and warmup non-negative")

    artifact_dir = args.artifact_dir.resolve()
    metadata_path = artifact_dir / args.metadata
    if not metadata_path.is_file():
        raise SystemExit(f"metadata not found: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    validate_h32_metadata(metadata)
    model = resolve_artifact_file(artifact_dir, str(metadata["modelFile"]))
    vectors = resolve_artifact_file(artifact_dir, str(metadata["testVectorFile"]))
    if not model.is_file() or not vectors.is_file():
        raise SystemExit(f"missing model or golden vectors: {model}, {vectors}")
    precision = "fp16" if "fp16" in args.metadata.lower() else "fp32"

    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"refusing to overwrite non-empty output: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "trt_cache"
    cache_dir.mkdir()
    model_digest = sha256(model)
    prefix = cache_prefix(model, precision)
    common: dict[str, object] = {
        "provider": args.provider,
        "precision": precision,
        "model": str(model),
        "vectors": str(vectors),
        "model_sha256": model_digest,
        "feature_dim": int(metadata["featureDim"]),
        "sequence_len": int(metadata["sequenceLen"]),
        "hidden_units": int(metadata["hiddenUnits"]),
        "cache_prefix": prefix,
        "cuda_graph": args.cuda_graph,
        "warmup": args.warmup,
        "iterations": args.iterations,
    }

    rows: list[dict[str, object]] = []
    for trial in range(1, args.repeats + 1):
        config = {
            **common,
            "phase": "uncached",
            "trial": trial,
            "cache_enabled": False,
            "cache_dir": None,
        }
        row = run_worker(config, output_dir)
        rows.append(row)
        print(
            f"uncached trial {trial}/{args.repeats}: {row['status']}",
            flush=True,
        )

    if args.provider == TRT_PROVIDER:
        build_config = {
            **common,
            "phase": "cache_build",
            "trial": 1,
            "cache_enabled": True,
            "cache_dir": str(cache_dir),
        }
        row = run_worker(build_config, output_dir)
        rows.append(row)
        print(f"cache_build trial 1/1: {row['status']}", flush=True)
        if row["status"] == "ok" and not any(cache_dir.iterdir()):
            row["status"] = "error"
            row["error"] = "TensorRT reported success but wrote no cache artifacts"

        for trial in range(1, args.repeats + 1):
            config = {
                **common,
                "phase": "cache_warm",
                "trial": trial,
                "cache_enabled": True,
                "cache_dir": str(cache_dir),
            }
            row = run_worker(config, output_dir)
            rows.append(row)
            print(
                f"cache_warm trial {trial}/{args.repeats}: {row['status']}",
                flush=True,
            )

    phases = sorted({str(row["phase"]) for row in rows})
    summaries = {
        phase: phase_summary([row for row in rows if row["phase"] == phase])
        for phase in phases
    }
    successful = [row for row in rows if row["status"] == "ok"]
    report = {
        "schema_version": 1,
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "research_contract": {
            "hidden_units": EXPECTED_HIDDEN_UNITS,
            "hidden_units_frozen": True,
            "model_architecture_reduction_allowed": False,
            "startup_latency_is_separate_from_steady_state_throughput": True,
        },
        "artifact_dir": str(artifact_dir),
        "metadata": str(metadata_path),
        "model": str(model),
        "model_sha256": model_digest,
        "provider": args.provider,
        "precision": precision,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "iterations": args.iterations,
        "cuda_graph": args.cuda_graph,
        "cache_prefix": prefix,
        "cache_inventory": cache_inventory(cache_dir),
        "phase_summaries": summaries,
        "warm_cache_effect": cache_effect(summaries),
        "rows": rows,
        "acceptance": {
            "all_trials_completed": len(successful) == len(rows),
            "all_predictions_match_matlab": bool(successful)
            and all(
                int(row["prediction_mismatches_vs_matlab"]) == 0
                for row in successful
            ),
            "all_provider_gates_passed": bool(successful)
            and all(bool(row["provider_gate_passed"]) for row in successful),
            "cache_artifacts_created": (
                bool(cache_inventory(cache_dir))
                if args.provider == TRT_PROVIDER
                else None
            ),
        },
    }
    report_path = output_dir / "startup_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {report_path}")
    if not all(
        value is not False and value is not None
        for key, value in report["acceptance"].items()
        if key != "cache_artifacts_created" or args.provider == TRT_PROVIDER
    ):
        raise SystemExit("startup benchmark correctness gate failed")


if __name__ == "__main__":
    main()
