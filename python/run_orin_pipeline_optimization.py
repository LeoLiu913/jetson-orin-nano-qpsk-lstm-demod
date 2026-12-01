#!/usr/bin/env python3
"""Run the complete Orin receiver optimization and profiling matrix."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


PYTHON_DIR = Path(__file__).resolve().parent
REPO_ROOT = PYTHON_DIR.parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "baseband_deployment/artifacts/orin_pipeline_optimization/run"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--skip-torch", action="store_true")
    parser.add_argument("--skip-cupy", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def module_status(name: str) -> tuple[bool, str | None]:
    try:
        module = __import__(name)
    except Exception as exc:
        return False, repr(exc)
    return True, str(getattr(module, "__version__", "available"))


def cupy_runtime_status() -> tuple[bool, str | None]:
    try:
        import cupy as cp

        if cp.cuda.runtime.getDeviceCount() <= 0:
            return False, "CuPy imported but no CUDA device is visible"
        probe = cp.arange(4, dtype=cp.float32)
        if float(cp.sum(probe).item()) != 6.0:
            return False, "CuPy runtime probe returned an incorrect result"
        cp.cuda.get_current_stream().synchronize()
        return True, str(cp.__version__)
    except Exception as exc:
        return False, repr(exc)


def run_command(
    name: str,
    arguments: list[str],
    output_dir: Path,
    expected_json: Path | None,
) -> dict:
    command = [sys.executable, *arguments]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        check=False,
    )
    log_path = output_dir / f"{name}.log"
    log_path.write_text(completed.stdout, encoding="utf-8")
    row = {
        "name": name,
        "command": command,
        "returncode": completed.returncode,
        "status": "ok" if completed.returncode == 0 else "failed",
        "log": str(log_path),
        "result_json": str(expected_json) if expected_json else None,
    }
    if completed.returncode == 0 and expected_json is not None:
        if not expected_json.is_file():
            row["status"] = "failed"
            row["error"] = f"expected result was not written: {expected_json}"
        else:
            row["result"] = json.loads(expected_json.read_text(encoding="utf-8"))
    print(f"{name:40s} {row['status']}")
    return row


def correctness_passed(row: dict) -> bool:
    result = row.get("result", {})
    if "correctness" in result:
        return bool(result["correctness"].get("all_decisions_match", False))
    if "result" in result:
        return bool(result["result"].get("all_decisions_match", False))
    return row.get("status") == "ok"


def throughput(row: dict) -> float | None:
    result = row.get("result", {})
    if "throughput" in result:
        return float(result["throughput"]["symbols_per_second_median"])
    if "result" in result:
        return float(result["result"]["symbols_per_second"])
    if "latency" in result:
        return float(result["latency"]["symbols_per_second_median"])
    return None


def latency_summary(row: dict) -> tuple[float | None, float | None]:
    result = row.get("result", {})
    if "stages" in result:
        values = result["stages"]["receiver_total_ms"]
        return float(values["median_ms"]), float(values["p95_ms"])
    if "result" in result:
        values = result["result"]["frame_latency"]
        return float(values["median_ms"]), float(values["p95_ms"])
    if "latency" in result:
        values = result["latency"]
        return float(values["median_ms"]), float(values["p95_ms"])
    return None, None


def write_markdown_report(summary: dict, path: Path) -> None:
    lines = [
        "# Baseband Pipeline Optimization",
        "",
        f"Host: `{summary['host']['machine']}` / `{summary['host']['platform']}`  ",
        f"Profile: `{summary['profile']}`  ",
        f"Providers: `{', '.join(summary['host']['providers'])}`",
        "",
        "| Experiment | Status | Throughput (Msym/s) | Median (ms) | P95 (ms) | Decisions |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["commands"]:
        rate = throughput(row)
        median, p95 = latency_summary(row)
        decisions = "PASS" if correctness_passed(row) else "FAIL"
        lines.append(
            "| {name} | {status} | {rate} | {median} | {p95} | {decisions} |".format(
                name=row["name"],
                status=row["status"],
                rate=f"{rate / 1e6:.3f}" if rate is not None else "n/a",
                median=f"{median:.3f}" if median is not None else "n/a",
                p95=f"{p95:.3f}" if p95 is not None else "n/a",
                decisions=decisions,
            )
        )
    lines.extend(
        [
            "",
            "The target is `1.920 Msym/s`. Stage and pipeline rows include raw-I/Q "
            "preprocessing; PyTorch rows profile model inference only.",
            "",
            "## Skipped",
            "",
        ]
    )
    if summary["skipped"]:
        for item in summary["skipped"]:
            lines.append(f"- `{item['experiment']}`: {item['reason']}")
    else:
        lines.append("- None")
    lines.extend(
        [
            "",
            "## Acceptance",
            "",
            f"- All commands completed: `{summary['acceptance']['all_commands_ok']}`",
            "- All decision gates passed: "
            f"`{summary['acceptance']['all_correctness_gates_passed']}`",
            f"- Best experiment: `{summary['acceptance']['best_experiment']}`",
            "- Best meets 1.92 Msym/s: "
            f"`{summary['acceptance']['best_meets_target']}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(
                f"refusing to overwrite non-empty output directory: {output_dir}"
            )
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    iterations = 10 if args.quick else 100
    reference_iterations = 3 if args.quick else 20
    measured_frames = 20 if args.quick else 300
    warmup_frames = 2 if args.quick else 20

    import onnxruntime as ort

    providers = ort.get_available_providers()
    cupy_ok, cupy_version = cupy_runtime_status()
    torch_ok, torch_version = module_status("torch")
    commands: list[dict] = []

    def profile(name: str, backend: str, provider: str, count: int, ort_profile: bool = False):
        result_path = output_dir / f"{name}.json"
        command = [
            str(PYTHON_DIR / "profile_baseband_pipeline.py"),
            "--backend",
            backend,
            "--provider",
            provider,
            "--warmup",
            "2" if args.quick else "10",
            "--iterations",
            str(count),
            "--output",
            str(result_path),
        ]
        if ort_profile:
            command.append("--ort-profile")
        commands.append(run_command(name, command, output_dir, result_path))

    if not args.skip_reference:
        profile(
            "stage_numpy_reference_cpu",
            "numpy-reference",
            "CPUExecutionProvider",
            reference_iterations,
        )
    profile(
        "stage_numpy_vectorized_cpu",
        "numpy-vectorized",
        "CPUExecutionProvider",
        iterations,
        ort_profile=True,
    )

    for mode in ("sequential", "threaded", "multiprocess"):
        result_path = output_dir / f"pipeline_{mode}_cpu.json"
        commands.append(
            run_command(
                f"pipeline_{mode}_cpu",
                [
                    str(PYTHON_DIR / "benchmark_baseband_pipeline.py"),
                    "--mode",
                    mode,
                    "--frontend",
                    "numpy-vectorized",
                    "--provider",
                    "CPUExecutionProvider",
                    "--warmup-frames",
                    str(warmup_frames),
                    "--measured-frames",
                    str(measured_frames),
                    "--slots",
                    "4",
                    "--ort-intra-threads",
                    "1",
                    "--output",
                    str(result_path),
                ],
                output_dir,
                result_path,
            )
        )

    skipped = []
    if args.skip_cupy:
        skipped.append({"experiment": "cupy", "reason": "disabled by --skip-cupy"})
    elif not cupy_ok:
        skipped.append({"experiment": "cupy", "reason": cupy_version})
    else:
        for provider in ("CUDAExecutionProvider", "TensorrtExecutionProvider"):
            if provider not in providers:
                skipped.append(
                    {"experiment": f"cupy/{provider}", "reason": "provider unavailable"}
                )
                continue
            profile(
                f"stage_cupy_{provider}",
                "cupy",
                provider,
                iterations,
                ort_profile=True,
            )

    if args.skip_torch:
        skipped.append({"experiment": "torch", "reason": "disabled by --skip-torch"})
    elif not torch_ok:
        skipped.append({"experiment": "torch", "reason": torch_version})
    else:
        import torch

        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for device in devices:
            profile_dir = output_dir / f"torch_{device}_fp32"
            expected = profile_dir / f"torch_{device}_fp32_summary.json"
            commands.append(
                run_command(
                    f"torch_{device}_fp32",
                    [
                        str(PYTHON_DIR / "profile_baseband_torch.py"),
                        "--device",
                        device,
                        "--precision",
                        "fp32",
                        "--warmup",
                        "2" if args.quick else "10",
                        "--iterations",
                        str(iterations),
                        "--output-dir",
                        str(profile_dir),
                    ],
                    output_dir,
                    expected,
                )
            )

    successful = [row for row in commands if row["status"] == "ok"]
    with_throughput = [
        (throughput(row), row["name"])
        for row in successful
        if throughput(row) is not None
    ]
    best = max(with_throughput) if with_throughput else (None, None)
    summary = {
        "schema_version": 1,
        "experiment": "orin_baseband_pipeline_optimization_matrix",
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "providers": providers,
            "cupy": cupy_version if cupy_ok else None,
            "torch": torch_version if torch_ok else None,
        },
        "profile": "quick" if args.quick else "full",
        "commands": commands,
        "skipped": skipped,
        "acceptance": {
            "commands_total": len(commands),
            "commands_ok": len(successful),
            "all_commands_ok": len(successful) == len(commands),
            "all_correctness_gates_passed": all(
                correctness_passed(row) for row in successful
            )
            and len(successful) == len(commands),
            "best_experiment": best[1],
            "best_symbols_per_second": best[0],
            "target_symbols_per_second": 1.92e6,
            "best_meets_target": bool(best[0] is not None and best[0] >= 1.92e6),
        },
    }
    summary_path = output_dir / "optimization_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    markdown_path = output_dir / "README.md"
    write_markdown_report(summary, markdown_path)
    print(f"summary: {summary_path}")
    print(f"report:  {markdown_path}")
    if not summary["acceptance"]["all_correctness_gates_passed"]:
        raise SystemExit("one or more optimization correctness gates failed")


if __name__ == "__main__":
    main()
