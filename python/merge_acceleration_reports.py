#!/usr/bin/env python3
"""Merge disjoint benchmark_onnx_acceleration.py provider reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    parser.add_argument("--json-out", required=True, type=Path)
    return parser.parse_args()


def row_key(row: dict) -> tuple:
    return (
        row.get("variant"),
        row.get("provider"),
        int(row.get("batch_size", 0)),
    )


def main() -> None:
    args = parse_args()
    inputs = [
        json.loads(path.read_text(encoding="utf-8")) for path in args.reports
    ]
    if not inputs:
        raise SystemExit("at least one report is required")
    first = inputs[0]
    for index, report in enumerate(inputs[1:], start=2):
        for field in ("host", "artifact_dir", "warmup", "iterations"):
            if report[field] != first[field]:
                raise RuntimeError(f"report {index} differs in {field}")

    rows: list[dict] = []
    seen: set[tuple] = set()
    for report in inputs:
        for row in report["rows"]:
            key = row_key(row)
            if key in seen:
                raise RuntimeError(f"duplicate benchmark row: {key}")
            seen.add(key)
            rows.append(row)
    rows.sort(key=row_key)
    skipped = [item for report in inputs for item in report["skipped_variants"]]
    output = {
        "schema_version": 1,
        "host": first["host"],
        "artifact_dir": first["artifact_dir"],
        "warmup": first["warmup"],
        "iterations": first["iterations"],
        "measurement_contract": first["measurement_contract"],
        "merged_from": [str(path.resolve()) for path in args.reports],
        "rows": rows,
        "skipped_variants": skipped,
        "all_successful_predictions_match_matlab": (
            all(
                report.get("all_successful_predictions_match_matlab", False)
                for report in inputs
            )
            and all(row.get("status") == "ok" for row in rows)
        ),
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote: {args.json_out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
