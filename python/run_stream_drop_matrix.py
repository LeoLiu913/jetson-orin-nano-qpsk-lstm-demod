#!/usr/bin/env python3
"""Run a repeatable local fixed-rate streaming/drop validation matrix."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "baseband_deployment"
    / "artifacts"
    / "local_completion"
    / "stream_drop"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--duration-seconds", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios = [
        (500_000.0, 4),
        (742_000.0, 4),
        (1_920_000.0, 4),
        (1_920_000.0, 16),
        (1_920_000.0, 64),
    ]
    rows: list[dict[str, object]] = []
    script = Path(__file__).with_name("benchmark_baseband_stream_drop.py")
    for rate, slots in scenarios:
        tag = f"rate_{int(rate)}_slots_{slots}"
        report_path = output_dir / f"{tag}.json"
        command = [
            sys.executable,
            str(script),
            "--symbol-rate",
            str(rate),
            "--slots",
            str(slots),
            "--duration-seconds",
            str(args.duration_seconds),
            "--output",
            str(report_path),
        ]
        print(f"[{tag}] starting", flush=True)
        subprocess.run(command, check=True)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        result = report["result"]
        rows.append(
            {
                "symbol_rate_hz": rate,
                "slots": slots,
                "duration_seconds": args.duration_seconds,
                "frame_interval_ms": report["configuration"]["frame_interval_ms"],
                "scheduled_frames": result["scheduled_frames"],
                "processed_frames": result["processed_frames"],
                "dropped_frames": result["dropped_frames"],
                "drop_rate": result["drop_rate"],
                "processed_symbols_per_second": result[
                    "processed_symbols_per_second_during_arrival_window"
                ],
                "latency_median_ms": result["frame_latency"]["median_ms"],
                "latency_p99_ms": result["frame_latency"]["p99_ms"],
                "preprocess_median_ms": result["preprocessing"]["median_ms"],
                "inference_median_ms": result["inference"]["median_ms"],
                "prediction_mismatches": result["prediction_mismatches"],
                "all_decisions_match": result["all_decisions_match"],
                "report": str(report_path),
            }
        )

    csv_path = output_dir / "stream_drop_matrix.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "schema_version": 1,
        "experiment": "local_fixed_rate_stream_drop_matrix",
        "status": "complete",
        "scope": "local x86 CPU reference; not an Orin real-time claim",
        "duration_seconds_per_scenario": args.duration_seconds,
        "scenarios": rows,
        "acceptance": {
            "all_scenarios_complete": len(rows) == len(scenarios),
            "all_processed_decisions_match": all(
                bool(row["all_decisions_match"]) for row in rows
            ),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Complete: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
