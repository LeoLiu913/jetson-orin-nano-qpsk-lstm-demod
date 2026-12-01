#!/usr/bin/env python3
"""Run the Orin acceptance suite and package a portable evidence archive."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import TextIO


REPO_ROOT = Path(__file__).resolve().parents[2]
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-root", type=Path, default=Path("orin_runs"))
    parser.add_argument(
        "--run-id",
        help="Portable run identifier; defaults to an UTC timestamp",
    )
    parser.add_argument("--provider", default="CPUExecutionProvider")
    parser.add_argument(
        "--benchmark-providers",
        nargs="+",
        help="Optional CPU/CUDA/TensorRT providers to benchmark",
    )
    parser.add_argument("--passband-golden-execution-repeats", type=int, default=3)
    parser.add_argument("--passband-native-trials", type=int, default=30)
    parser.add_argument("--passband-native-sequence-length", type=int, default=12_500)
    parser.add_argument("--passband-native-training-symbols", type=int, default=2_000)
    parser.add_argument("--baseband-minimum-trials", type=int, default=30)
    parser.add_argument("--paper-retraining-study-dir", type=Path)
    parser.add_argument(
        "--pipeline-optimization",
        action="store_true",
        help="Run the baseband stage/thread/process/CuPy/PyTorch profiling matrix",
    )
    parser.add_argument(
        "--pipeline-optimization-quick",
        action="store_true",
        help="Run the short pipeline optimization smoke matrix",
    )
    parser.add_argument(
        "--tensorrt-startup",
        action="store_true",
        help="Measure H32 uncached build, warm engine cache, and first inference",
    )
    parser.add_argument("--tensorrt-startup-repeats", type=int, default=10)
    parser.add_argument(
        "--tensorrt-startup-cuda-graph",
        action="store_true",
        help="Enable CUDA graph capture in the TensorRT startup experiment",
    )
    parser.add_argument(
        "--no-tegrastats",
        action="store_true",
        help="Do not sample tegrastats while the acceptance command runs",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved acceptance command without running it",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(root: Path) -> dict[str, object]:
    manifest = root / "MANIFEST.sha256"
    if not manifest.is_file():
        return {
            "manifest": None,
            "checked_files": 0,
            "missing_files": [],
            "hash_mismatches": [],
            "ok": False,
            "note": "MANIFEST.sha256 is absent",
        }

    missing: list[str] = []
    mismatched: list[str] = []
    checked = 0
    for line_number, raw_line in enumerate(
        manifest.read_text(encoding="ascii").splitlines(), start=1
    ):
        if not raw_line.strip():
            continue
        try:
            expected, relative = raw_line.split("  ", maxsplit=1)
        except ValueError as exc:
            raise ValueError(
                f"{manifest}:{line_number}: malformed manifest row"
            ) from exc
        candidate = root / relative
        if not candidate.is_file():
            missing.append(relative)
            continue
        checked += 1
        if sha256(candidate) != expected:
            mismatched.append(relative)
    return {
        "manifest": str(manifest),
        "manifest_sha256": sha256(manifest),
        "checked_files": checked,
        "missing_files": missing,
        "hash_mismatches": mismatched,
        "ok": not missing and not mismatched,
    }


def command_record(command: list[str]) -> dict[str, object]:
    executable = shutil.which(command[0])
    if executable is None:
        return {
            "command": command,
            "available": False,
            "return_code": None,
            "output": "",
        }
    completed = subprocess.run(
        [executable, *command[1:]],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return {
        "command": [executable, *command[1:]],
        "available": True,
        "return_code": completed.returncode,
        "output": completed.stdout.strip(),
    }


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment(root: Path) -> dict[str, object]:
    disk = shutil.disk_usage(root)
    report: dict[str, object] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "hostname": platform.node(),
        "python": sys.version,
        "python_executable": sys.executable,
        "environment": {
            "CUDA_HOME": os.environ.get("CUDA_HOME"),
            "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH"),
        },
        "disk_bytes": {
            "total": disk.total,
            "used": disk.used,
            "free": disk.free,
        },
        "packages": {
            name: package_version(name)
            for name in (
                "numpy",
                "h5py",
                "onnx",
                "onnxruntime",
                "onnxruntime-gpu",
                "cupy",
                "torch",
            )
        },
        "commands": {
            "uname": command_record(["uname", "-a"]),
            "nvcc": command_record(["nvcc", "--version"]),
            "nvpmodel": command_record(["nvpmodel", "-q"]),
            "jetson_clocks": command_record(["jetson_clocks", "--show"]),
            "nvidia_smi": command_record(
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ]
            ),
        },
    }
    tegra_release = Path("/etc/nv_tegra_release")
    report["nv_tegra_release"] = (
        tegra_release.read_text(encoding="utf-8", errors="replace").strip()
        if tegra_release.is_file()
        else None
    )
    try:
        import onnxruntime as ort

        report["onnxruntime"] = {
            "version": ort.__version__,
            "device": ort.get_device(),
            "available_providers": ort.get_available_providers(),
        }
    except Exception as exc:  # pragma: no cover - environment diagnostic
        report["onnxruntime"] = {"import_error": repr(exc)}
    try:
        import torch

        cuda_available = bool(torch.cuda.is_available())
        report["torch"] = {
            "version": torch.__version__,
            "cuda_available": cuda_available,
            "torch_cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0) if cuda_available else None,
        }
    except Exception as exc:  # pragma: no cover - environment diagnostic
        report["torch"] = {"import_error": repr(exc)}
    return report


def acceptance_command(args: argparse.Namespace, root: Path, result_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(root / "baseband_deployment/python/run_orin_professor_acceptance.py"),
        "--bundle-root",
        str(root),
        "--provider",
        args.provider,
        "--passband-golden-execution-repeats",
        str(args.passband_golden_execution_repeats),
        "--passband-native-trials",
        str(args.passband_native_trials),
        "--passband-native-sequence-length",
        str(args.passband_native_sequence_length),
        "--passband-native-training-symbols",
        str(args.passband_native_training_symbols),
        "--baseband-minimum-trials",
        str(args.baseband_minimum_trials),
        "--output-dir",
        str(result_dir),
    ]
    if args.benchmark_providers:
        command.extend(["--benchmark-providers", *args.benchmark_providers])
    if args.paper_retraining_study_dir is not None:
        study = args.paper_retraining_study_dir
        if not study.is_absolute():
            study = root / study
        command.extend(["--paper-retraining-study-dir", str(study)])
    return command


def pipeline_optimization_command(
    args: argparse.Namespace, root: Path, result_dir: Path
) -> list[str]:
    command = [
        sys.executable,
        str(root / "baseband_deployment/python/run_orin_pipeline_optimization.py"),
        "--output-dir",
        str(result_dir / "pipeline_optimization"),
    ]
    if args.pipeline_optimization_quick:
        command.append("--quick")
    return command


def tensorrt_startup_command(
    args: argparse.Namespace, root: Path, result_dir: Path
) -> list[str]:
    command = [
        sys.executable,
        str(root / "baseband_deployment/python/benchmark_tensorrt_startup.py"),
        "--provider",
        "TensorrtExecutionProvider",
        "--repeats",
        str(args.tensorrt_startup_repeats),
        "--output-dir",
        str(result_dir / "tensorrt_startup_h32"),
    ]
    if args.tensorrt_startup_cuda_graph:
        command.append("--cuda-graph")
    return command


def run_with_log(command: list[str], root: Path, log_path: Path) -> int:
    print("+", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
        return process.wait()


def start_tegrastats(path: Path) -> tuple[subprocess.Popen[str] | None, TextIO | None]:
    executable = shutil.which("tegrastats")
    if executable is None:
        return None, None
    handle = path.open("w", encoding="utf-8")
    process = subprocess.Popen(
        [executable, "--interval", "1000"],
        stdout=handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return process, handle


def stop_tegrastats(
    process: subprocess.Popen[str] | None,
    handle: TextIO | None,
) -> None:
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)
    if handle is not None:
        handle.close()


def write_archive(run_dir: Path, output_root: Path, run_id: str) -> tuple[Path, str]:
    archive = output_root / f"orin_evidence_{run_id}.tar.gz"
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(run_dir, arcname=f"orin_evidence_{run_id}")
    digest = sha256(archive)
    checksum = archive.with_suffix(archive.suffix + ".sha256")
    checksum.write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    return archive, digest


def main() -> None:
    args = parse_args()
    if args.passband_golden_execution_repeats < 2:
        raise SystemExit("--passband-golden-execution-repeats must be at least 2")
    if args.passband_native_trials <= 0 or args.baseband_minimum_trials <= 0:
        raise SystemExit("trial counts must be positive")
    if args.tensorrt_startup_repeats <= 0:
        raise SystemExit("--tensorrt-startup-repeats must be positive")
    if (
        args.passband_native_sequence_length <= 0
        or args.passband_native_training_symbols < 0
        or args.passband_native_training_symbols
        >= args.passband_native_sequence_length
    ):
        raise SystemExit(
            "passband training symbols must be non-negative and smaller than "
            "the native sequence length"
        )
    root = args.bundle_root.resolve()
    if not root.is_dir():
        raise SystemExit(f"bundle root does not exist: {root}")
    run_id = args.run_id or dt.datetime.now(dt.timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ"
    )
    if not RUN_ID_PATTERN.fullmatch(run_id):
        raise SystemExit("--run-id may contain only letters, numbers, dot, dash, underscore")
    output_root = args.output_root
    if not output_root.is_absolute():
        output_root = root / output_root
    run_dir = output_root / run_id
    result_dir = run_dir / "results"
    command = acceptance_command(args, root, result_dir)
    optimization_command = pipeline_optimization_command(args, root, result_dir)
    startup_command = tensorrt_startup_command(args, root, result_dir)
    if args.dry_run:
        print(" ".join(command))
        if args.pipeline_optimization or args.pipeline_optimization_quick:
            print(" ".join(optimization_command))
        if args.tensorrt_startup:
            print(" ".join(startup_command))
        return
    if run_dir.exists():
        raise SystemExit(f"refusing to overwrite existing run: {run_dir}")
    result_dir.mkdir(parents=True)

    started = dt.datetime.now(dt.timezone.utc)
    manifest = verify_manifest(root)
    (run_dir / "manifest_check.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    environment = collect_environment(root)
    (run_dir / "environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )

    tegra_process: subprocess.Popen[str] | None = None
    tegra_handle: TextIO | None = None
    if not args.no_tegrastats:
        tegra_process, tegra_handle = start_tegrastats(run_dir / "tegrastats.log")
    try:
        return_code = run_with_log(command, root, run_dir / "run.log")
        optimization_return_code: int | None = None
        if return_code == 0 and (
            args.pipeline_optimization or args.pipeline_optimization_quick
        ):
            optimization_return_code = run_with_log(
                optimization_command,
                root,
                run_dir / "pipeline_optimization.log",
            )
        startup_return_code: int | None = None
        if (
            return_code == 0
            and (optimization_return_code is None or optimization_return_code == 0)
            and args.tensorrt_startup
        ):
            startup_return_code = run_with_log(
                startup_command,
                root,
                run_dir / "tensorrt_startup.log",
            )
    finally:
        stop_tegrastats(tegra_process, tegra_handle)

    finished = dt.datetime.now(dt.timezone.utc)
    metadata = {
        "schema_version": 3,
        "run_id": run_id,
        "started_utc": started.isoformat(),
        "finished_utc": finished.isoformat(),
        "elapsed_seconds": (finished - started).total_seconds(),
        "acceptance_command": command,
        "acceptance_return_code": return_code,
        "pipeline_optimization_command": (
            optimization_command
            if args.pipeline_optimization or args.pipeline_optimization_quick
            else None
        ),
        "pipeline_optimization_return_code": optimization_return_code,
        "tensorrt_startup_command": (
            startup_command if args.tensorrt_startup else None
        ),
        "tensorrt_startup_return_code": startup_return_code,
        "bundle_root": str(root),
        "bundle_manifest_ok": manifest["ok"],
    }
    (run_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    archive, digest = write_archive(run_dir, output_root, run_id)
    print(f"Evidence directory: {run_dir}")
    print(f"Evidence archive:   {archive}")
    print(f"Archive SHA-256:    {digest}")
    final_return_code = (
        return_code or optimization_return_code or startup_return_code or 0
    )
    if final_return_code != 0:
        raise SystemExit(final_return_code)


if __name__ == "__main__":
    main()
