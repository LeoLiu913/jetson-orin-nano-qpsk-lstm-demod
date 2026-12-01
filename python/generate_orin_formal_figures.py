#!/usr/bin/env python3
"""Generate publication-ready figures from returned Orin evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections.abc import Iterable, Sequence
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


REPO_ROOT = Path(__file__).resolve().parents[2]
RETURNED_EVIDENCE = (
    REPO_ROOT / "baseband_deployment/artifacts/orin_returned_evidence"
)

METHODS = {
    "lstm": {
        "label": "LSTM H32",
        "color": "#0072B2",
        "marker": "o",
        "linestyle": "-",
    },
    "matched_filter": {
        "label": "Matched filter",
        "color": "#D55E00",
        "marker": "s",
        "linestyle": "--",
    },
    "paper_rls_dfe": {
        "label": "Paper RLS-DFE",
        "color": "#009E73",
        "marker": "^",
        "linestyle": "-.",
    },
    "batch_mmse_dfe": {
        "label": "Batch MMSE-DFE",
        "color": "#CC79A7",
        "marker": "D",
        "linestyle": ":",
    },
}

PROVIDERS = {
    "CPUExecutionProvider": {"label": "CPU", "color": "#0072B2"},
    "CUDAExecutionProvider": {"label": "CUDA", "color": "#E69F00"},
    "TensorrtExecutionProvider": {"label": "TensorRT", "color": "#009E73"},
}

FIXED_MODELS = (
    ("passband_fs10k_h32", "Passband\n10 kHz"),
    ("passband_fs20k_h32", "Passband\n20 kHz"),
    ("passband_fs40k_h32", "Passband\n40 kHz"),
    ("baseband_8sps_h32", "Baseband\n8 sps"),
)

PHASE_LABELS = (
    "Paper replay",
    "Passband MC",
    "Baseband E2E",
    "Provider benchmark",
)

PHASE_COLORS = ("#DCEAF7", "#F9E4CF", "#DDEFE6", "#ECE4F1")

TIMESTAMP_RE = re.compile(r"^(\d{2}-\d{2}-\d{4} \d{2}:\d{2}:\d{2})")
LOG_TIMESTAMP_RE = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")
CPU_RE = re.compile(r"CPU \[([^]]+)\]")
GPU_RE = re.compile(r"GR3D_FREQ (\d+)%")
CPU_TEMP_RE = re.compile(r"cpu@([\d.]+)C")
GPU_TEMP_RE = re.compile(r"gpu@([\d.]+)C")
VDD_RE = re.compile(r"VDD_IN (\d+)mW/(\d+)mW/(\d+)mW")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--evidence-dir",
        type=Path,
        help="Extracted Orin evidence directory containing environment.json and results/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Output directory. Defaults to artifacts/orin_formal_figures/<run-id>.",
    )
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args()


def discover_evidence_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        evidence = explicit.resolve()
    else:
        summaries = sorted(
            RETURNED_EVIDENCE.glob(
                "**/results/resumed_acceptance/professor_acceptance_summary.json"
            ),
            key=lambda path: path.stat().st_mtime,
        )
        if not summaries:
            raise FileNotFoundError(
                f"no returned Orin acceptance summary found under {RETURNED_EVIDENCE}"
            )
        evidence = summaries[-1].parents[2]
    required = (
        evidence / "environment.json",
        evidence / "run.log",
        evidence / "tegrastats.log",
        evidence / "results/provider_benchmark_no_tf32.json",
        evidence / "results/baseband_acceleration_no_tf32.json",
        evidence
        / "results/passband_native_fixed_model_monte_carlo/summary.json",
        evidence / "results/passband_paper_replay/summary.json",
        evidence / "results/baseband_independent_trials/summary.json",
        evidence
        / "results/resumed_acceptance/professor_acceptance_summary.json",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("missing required evidence:\n" + "\n".join(missing))
    return evidence


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def add_y_grid(axis, *, which: str = "major") -> None:
    axis.grid(axis="y", which=which, color="#D7DCE1", linewidth=0.65, alpha=0.8)
    axis.set_axisbelow(True)


def save_figure(
    figure,
    output_dir: Path,
    stem: str,
    dpi: int,
    generated: list[Path],
) -> None:
    for suffix in ("png", "pdf"):
        path = output_dir / f"{stem}.{suffix}"
        figure.savefig(path, dpi=dpi if suffix == "png" else None, bbox_inches="tight")
        generated.append(path)
    plt.close(figure)


def statistic_interval(stats: dict) -> tuple[float, float, float]:
    mean = float(stats["mean"])
    low = float(stats.get("mean_ci95_low", stats.get("ci95_low", mean)))
    high = float(stats.get("mean_ci95_high", stats.get("ci95_high", mean)))
    return mean, low, high


def export_ser_csv(path: Path, stages: Sequence[dict], domain: str) -> None:
    fieldnames = (
        "domain",
        "sample_rate_hz",
        "snr_db",
        "independent_trials",
        "symbols_per_trial",
        "method",
        "mean_ser",
        "ci95_low",
        "ci95_high",
        "median_ser",
        "q25_ser",
        "q75_ser",
        "pooled_ser",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for stage in stages:
            for method in METHODS:
                mean, low, high = statistic_interval(stage[method])
                writer.writerow(
                    {
                        "domain": domain,
                        "sample_rate_hz": stage.get("sample_rate_hz", ""),
                        "snr_db": stage["snr_db"],
                        "independent_trials": stage["independent_trials"],
                        "symbols_per_trial": stage["symbols_per_trial"],
                        "method": method,
                        "mean_ser": f"{mean:.12g}",
                        "ci95_low": f"{low:.12g}",
                        "ci95_high": f"{high:.12g}",
                        "median_ser": f"{float(stage[method].get('median', mean)):.12g}",
                        "q25_ser": f"{float(stage[method].get('q25', mean)):.12g}",
                        "q75_ser": f"{float(stage[method].get('q75', mean)):.12g}",
                        "pooled_ser": f"{float(stage[method].get('pooled_ser', mean)):.12g}",
                    }
                )


def export_passband_parity_csv(path: Path, rows: Sequence[dict]) -> None:
    fieldnames = (
        "model",
        "sample_rate_hz",
        "snr_db",
        "evaluated_symbols",
        "matlab_lstm_ser_common",
        "orin_lstm_ser_common",
        "ser_delta",
        "decision_mismatches",
    )
    fs_by_model = {
        "Fs10k_Causal": 10_000,
        "Fs20k_Causal": 20_000,
        "Fs40k_Causal": 40_000,
    }
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "model": row["model"],
                    "sample_rate_hz": fs_by_model[row["model"]],
                    "snr_db": row["snr_db"],
                    "evaluated_symbols": row["evaluated_symbols"],
                    "matlab_lstm_ser_common": f"{float(row['matlab_lstm_ser_common']):.12g}",
                    "orin_lstm_ser_common": f"{float(row['orin_lstm_ser_common']):.12g}",
                    "ser_delta": f"{float(row['lstm_ser_delta_vs_matlab_common']):.12g}",
                    "decision_mismatches": row["lstm_mismatch_vs_matlab"],
                }
            )


def plot_ser_method(axis, stages: Sequence[dict], method: str) -> None:
    style = METHODS[method]
    ordered = sorted(stages, key=lambda row: float(row["snr_db"]))
    x = np.asarray([float(row["snr_db"]) for row in ordered])
    values = [statistic_interval(row[method]) for row in ordered]
    mean = np.asarray([item[0] for item in values])
    low = np.maximum(np.asarray([item[1] for item in values]), 1e-5)
    high = np.maximum(np.asarray([item[2] for item in values]), 1e-5)
    axis.fill_between(x, low, high, color=style["color"], alpha=0.10, linewidth=0)
    axis.plot(
        x,
        mean,
        label=style["label"],
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=1.55,
        markersize=3.4,
        markevery=2,
    )


def _ser_plot_value(value: float, evaluated_symbols: int) -> float:
    """Place zero-error observations at a visible half-error plotting floor."""
    return max(float(value), 0.5 / int(evaluated_symbols))


def plot_passband_paper_parity(
    summary: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    rows = summary["rows"]
    if len(rows) != 63:
        raise ValueError(f"expected 63 passband paper-replay rows, got {len(rows)}")
    if summary.get("total_lstm_mismatches_vs_matlab") != 0:
        raise ValueError("paper replay contains an Orin/MATLAB LSTM mismatch")

    model_by_fs = {
        10_000: "Fs10k_Causal",
        20_000: "Fs20k_Causal",
        40_000: "Fs40k_Causal",
    }
    figure, axes = plt.subplots(1, 3, figsize=(12.2, 4.0), sharey=True)
    for axis, fs_hz in zip(axes, model_by_fs, strict=True):
        model = model_by_fs[fs_hz]
        subset = sorted(
            (row for row in rows if row["model"] == model),
            key=lambda row: float(row["snr_db"]),
        )
        if len(subset) != 21:
            raise ValueError(f"expected 21 paper-replay rows for {model}, got {len(subset)}")
        x = np.asarray([float(row["snr_db"]) for row in subset])
        matlab = np.asarray(
            [
                _ser_plot_value(row["matlab_lstm_ser_common"], row["evaluated_symbols"])
                for row in subset
            ]
        )
        orin = np.asarray(
            [
                _ser_plot_value(row["orin_lstm_ser_common"], row["evaluated_symbols"])
                for row in subset
            ]
        )
        axis.plot(
            x,
            matlab,
            color="#1F2937",
            linewidth=1.8,
            label="MATLAB published waveform",
        )
        axis.plot(
            x,
            orin,
            linestyle="none",
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#0072B2",
            markeredgewidth=1.2,
            markersize=4.2,
            markevery=1,
            label="Orin ONNX replay",
        )
        last = subset[-1]
        raw_last = float(last["orin_lstm_ser_common"])
        last_label = "0 errors" if raw_last == 0.0 else f"{raw_last:.2e}"
        axis.annotate(
            f"15 dB: {last_label}",
            xy=(15, orin[-1]),
            xytext=(8.2, max(orin[-1] * 3.0, 2.0e-4)),
            arrowprops={"arrowstyle": "-", "color": "#6B7280", "linewidth": 0.7},
            fontsize=8,
            color="#374151",
        )
        axis.set_title(f"Fs = {fs_hz // 1000} kHz")
        axis.set_xlabel("Es/N0 (dB)")
        axis.set_xticks((-5, 0, 5, 10, 15))
        axis.set_yscale("log")
        axis.set_ylim(3e-5, 1.0)
        add_y_grid(axis, which="both")
    axes[0].set_ylabel("Symbol error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle("Paper-equivalent passband replay: MATLAB and Jetson Orin", y=0.98)
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=2,
        frameon=False,
    )
    figure.text(
        0.5,
        0.01,
        "Same archived waveform and evaluation indices; 0 LSTM decision mismatches over all 63 conditions. "
        "Zero-error points are shown at a half-error plotting floor.",
        ha="center",
        fontsize=8.3,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.78, bottom=0.18, wspace=0.10)
    save_figure(figure, output_dir, "fig01a_passband_paper_parity", dpi, generated)


def plot_frozen_ood_method(axis, stages: Sequence[dict], method: str) -> None:
    style = METHODS[method]
    ordered = sorted(stages, key=lambda row: float(row["snr_db"]))
    x = np.asarray([float(row["snr_db"]) for row in ordered])
    median = np.asarray(
        [
            _ser_plot_value(row[method]["median"], row["symbols_per_trial"])
            for row in ordered
        ]
    )
    q25 = np.asarray(
        [
            _ser_plot_value(row[method]["q25"], row["symbols_per_trial"])
            for row in ordered
        ]
    )
    q75 = np.asarray(
        [
            _ser_plot_value(row[method]["q75"], row["symbols_per_trial"])
            for row in ordered
        ]
    )
    axis.fill_between(x, q25, q75, color=style["color"], alpha=0.11, linewidth=0)
    axis.plot(
        x,
        median,
        label=style["label"],
        color=style["color"],
        marker=style["marker"],
        linestyle=style["linestyle"],
        linewidth=1.55,
        markersize=3.4,
        markevery=2,
    )


def plot_passband_frozen_ood(
    summary: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    stages = summary["stages"]
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    for axis, fs_hz in zip(axes, (10_000, 20_000, 40_000), strict=True):
        subset = [row for row in stages if int(row["sample_rate_hz"]) == fs_hz]
        if len(subset) != 21:
            raise ValueError(f"expected 21 passband stages for Fs={fs_hz}, got {len(subset)}")
        for method in METHODS:
            plot_frozen_ood_method(axis, subset, method)
        axis.set_title(f"Fs = {fs_hz // 1000} kHz")
        axis.set_xlabel("Es/N0 (dB)")
        axis.set_xticks((-5, 0, 5, 10, 15))
        axis.set_yscale("log")
        axis.set_ylim(3e-5, 1.0)
        add_y_grid(axis, which="both")
    axes[0].set_ylabel("Symbol error rate")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle("Frozen-model unseen-channel stress test on Jetson Orin", y=0.98)
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=4,
        frameon=False,
    )
    figure.text(
        0.5,
        0.01,
        "Median across 30 unseen-channel trials per Fs/SNR; shading denotes IQR. "
        "This is not the paper's retrain-every-run statistic.",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.76, bottom=0.18, wspace=0.18)
    save_figure(figure, output_dir, "fig01b_passband_frozen_model_ood", dpi, generated)


def plot_baseband_ser(
    summary: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    stages = summary["stages"]
    if len(stages) != 21:
        raise ValueError(f"expected 21 baseband stages, got {len(stages)}")
    figure, axis = plt.subplots(figsize=(7.2, 4.7))
    for method in METHODS:
        plot_ser_method(axis, stages, method)
    axis.set_xlabel("Es/N0 (dB)")
    axis.set_ylabel("Symbol error rate")
    axis.set_xticks((-5, 0, 5, 10, 15))
    axis.set_yscale("log")
    axis.set_ylim(5e-4, 1.0)
    add_y_grid(axis, which="both")
    axis.set_title("Complex-baseband raw-I/Q receiver on Jetson Orin Nano", pad=13)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.88),
        ncol=4,
        frameon=False,
    )
    figure.text(
        0.5,
        0.015,
        "Mean across 30 independent frames per SNR; shading denotes 95% CI.",
        ha="center",
        fontsize=8.5,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.76, bottom=0.16)
    save_figure(figure, output_dir, "fig02_baseband_ser_native", dpi, generated)


def fixed_result_map(report: dict) -> dict[tuple[str, str], dict]:
    rows = report["results"]
    if len(rows) != 12:
        raise ValueError(f"expected 12 fixed benchmark rows, got {len(rows)}")
    mapped = {(row["model"], row["requested_provider"]): row for row in rows}
    expected = {
        (model, provider) for model, _ in FIXED_MODELS for provider in PROVIDERS
    }
    if set(mapped) != expected:
        raise ValueError("fixed benchmark model/provider matrix is incomplete")
    if any(row["prediction_mismatches_vs_matlab"] != 0 for row in rows):
        raise ValueError("fixed benchmark contains a prediction mismatch")
    return mapped


def export_fixed_csv(path: Path, report: dict) -> None:
    fields = (
        "model",
        "domain",
        "provider",
        "sequence_symbols",
        "symbol_rate_hz",
        "median_ms",
        "p95_ms",
        "symbols_per_second_median",
        "latency_to_airtime_ratio",
        "prediction_mismatches_vs_matlab",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["results"]:
            writer.writerow(
                {
                    "model": row["model"],
                    "domain": row["domain"],
                    "provider": row["requested_provider"],
                    "sequence_symbols": row["sequence_symbols"],
                    "symbol_rate_hz": row["symbol_rate_hz"],
                    "median_ms": row["median_ms"],
                    "p95_ms": row["p95_ms"],
                    "symbols_per_second_median": row["symbols_per_second_median"],
                    "latency_to_airtime_ratio": row["median_latency_to_airtime_ratio"],
                    "prediction_mismatches_vs_matlab": row[
                        "prediction_mismatches_vs_matlab"
                    ],
                }
            )


def grouped_bars(
    axis,
    model_ids: Sequence[str],
    mapped: dict[tuple[str, str], dict],
    value_key: str,
    labels: Sequence[str],
    *,
    scale: float = 1.0,
    p95: bool = False,
) -> list:
    x = np.arange(len(model_ids), dtype=float)
    width = 0.23
    containers = []
    for index, (provider, style) in enumerate(PROVIDERS.items()):
        values = np.asarray([mapped[(model, provider)][value_key] for model in model_ids])
        values = values / scale
        upper = None
        if p95:
            p95_values = np.asarray([mapped[(model, provider)]["p95_ms"] for model in model_ids])
            p95_values = p95_values / scale
            upper = np.vstack((np.zeros_like(values), np.maximum(p95_values - values, 0)))
        container = axis.bar(
            x + (index - 1) * width,
            values,
            width,
            color=style["color"],
            label=style["label"],
            yerr=upper,
            capsize=2.2 if p95 else 0,
            error_kw={"elinewidth": 0.8, "ecolor": "#374151"},
        )
        containers.append(container)
    axis.set_xticks(x, labels)
    return containers


def annotate_bars(axis, containers: Iterable, formatter, *, fontsize: float = 7.2) -> None:
    for container in containers:
        axis.bar_label(
            container,
            labels=[formatter(patch.get_height()) for patch in container],
            padding=2,
            fontsize=fontsize,
            rotation=90,
            color="#374151",
        )


def plot_fixed_latency(
    report: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    mapped = fixed_result_map(report)
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw={"width_ratios": [1.8, 1]})
    passband_ids = [item[0] for item in FIXED_MODELS[:3]]
    passband_labels = [item[1].replace("Passband\n", "") for item in FIXED_MODELS[:3]]
    containers = grouped_bars(
        axes[0],
        passband_ids,
        mapped,
        "median_ms",
        passband_labels,
        p95=True,
    )
    annotate_bars(axes[0], containers, lambda value: f"{value:.1f}")
    axes[0].set_title("Passband, 12,500-symbol sequence")
    axes[0].set_ylabel("Inference latency (ms)")
    axes[0].set_xlabel("Input sample rate")
    axes[0].set_yscale("log")
    axes[0].set_ylim(10, 420)
    add_y_grid(axes[0], which="both")

    containers = grouped_bars(
        axes[1],
        ["baseband_8sps_h32"],
        mapped,
        "median_ms",
        ["8 sps"],
        p95=True,
    )
    annotate_bars(axes[1], containers, lambda value: f"{value:.2f}")
    axes[1].set_title("Baseband, 510-symbol frame")
    axes[1].set_xlabel("Model input")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.55, 25)
    add_y_grid(axes[1], which="both")

    handles = [
        Line2D([0], [0], color=style["color"], linewidth=7, label=style["label"])
        for style in PROVIDERS.values()
    ]
    figure.suptitle("ONNX Runtime fixed-model latency on Jetson Orin Nano", y=0.98)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False)
    figure.text(
        0.5,
        0.01,
        "Bars: median of 500 runs after 50 warmups; whiskers: p95. Session creation excluded.",
        ha="center",
        fontsize=8.3,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.77, bottom=0.17, wspace=0.28)
    save_figure(figure, output_dir, "fig03_fixed_batch1_latency", dpi, generated)


def short_rate(value: float) -> str:
    if value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if value >= 1e3:
        return f"{value / 1e3:.0f}k"
    return f"{value:.0f}"


def plot_fixed_throughput(
    report: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    mapped = fixed_result_map(report)
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), gridspec_kw={"width_ratios": [1.65, 1]})
    passband_ids = [item[0] for item in FIXED_MODELS[:3]]
    passband_labels = [item[1].replace("Passband\n", "") for item in FIXED_MODELS[:3]]
    containers = grouped_bars(
        axes[0],
        passband_ids,
        mapped,
        "symbols_per_second_median",
        passband_labels,
    )
    annotate_bars(axes[0], containers, short_rate)
    axes[0].axhline(500, color="#222222", linestyle=(0, (4, 3)), linewidth=1.2, label="500 sym/s target")
    axes[0].text(2.48, 560, "Real-time target", ha="right", va="bottom", fontsize=7.8)
    axes[0].set_title("Passband throughput")
    axes[0].set_ylabel("Throughput (symbols/s)")
    axes[0].set_xlabel("Input sample rate")
    axes[0].set_yscale("log")
    axes[0].set_ylim(300, 1.5e6)
    add_y_grid(axes[0], which="both")

    containers = grouped_bars(
        axes[1],
        ["baseband_8sps_h32"],
        mapped,
        "symbols_per_second_median",
        ["8 sps H32"],
        scale=1e6,
    )
    target_msps = 1.92
    axes[1].axhline(target_msps, color="#222222", linestyle=(0, (4, 3)), linewidth=1.2)
    axes[1].text(0.36, target_msps + 0.05, "1.92 Msym/s target", ha="right", va="bottom", fontsize=7.8)
    axes[1].set_title("Baseband single-stream throughput")
    axes[1].set_ylabel("Throughput (Msym/s)")
    axes[1].set_ylim(0, 2.2)
    add_y_grid(axes[1])
    label_offsets = (0.035, 0.040, 0.185)
    for index, (provider, offset) in enumerate(zip(PROVIDERS, label_offsets, strict=True)):
        value = mapped[("baseband_8sps_h32", provider)]["symbols_per_second_median"]
        axes[1].text(
            (index - 1) * 0.23,
            value / 1e6 + offset,
            f"{value / 1e6:.3f}\n({100 * value / 1.92e6:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            color="#374151",
        )

    handles = [
        Line2D([0], [0], color=style["color"], linewidth=7, label=style["label"])
        for style in PROVIDERS.values()
    ]
    figure.suptitle("Fixed-model inference throughput on Jetson Orin Nano", y=0.98)
    figure.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncol=3, frameon=False)
    figure.text(
        0.5,
        0.01,
        "Median throughput from blocking batch-1 inference; zero decision mismatches for all rows.",
        ha="center",
        fontsize=8.3,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.77, bottom=0.17, wspace=0.28)
    save_figure(figure, output_dir, "fig04_fixed_batch1_throughput", dpi, generated)


def export_acceleration_csv(path: Path, report: dict) -> None:
    fields = (
        "variant",
        "precision",
        "dynamic_batch",
        "provider",
        "batch_size",
        "host_median_ms",
        "host_symbols_per_second",
        "device_median_ms",
        "device_symbols_per_second",
        "prediction_mismatches_vs_matlab",
        "max_probability_abs_error_vs_matlab",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in report["rows"]:
            host = row.get("blocking_session_run", {})
            device = row.get("device_resident_io_binding", {})
            writer.writerow(
                {
                    "variant": row["variant"],
                    "precision": row["precision"],
                    "dynamic_batch": row["dynamic_batch"],
                    "provider": row["provider"],
                    "batch_size": row["batch_size"],
                    "host_median_ms": host.get("median_ms", ""),
                    "host_symbols_per_second": host.get("symbols_per_second_median", ""),
                    "device_median_ms": device.get("median_ms", ""),
                    "device_symbols_per_second": device.get("symbols_per_second_median", ""),
                    "prediction_mismatches_vs_matlab": row.get(
                        "prediction_mismatches_vs_matlab", ""
                    ),
                    "max_probability_abs_error_vs_matlab": row.get(
                        "max_probability_abs_error_vs_matlab", ""
                    ),
                }
            )


def plot_acceleration(
    report: dict,
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> None:
    rows = [row for row in report["rows"] if row.get("status") == "ok"]
    if len(rows) != 36:
        raise ValueError(f"expected 36 successful acceleration rows, got {len(rows)}")
    if any(row["prediction_mismatches_vs_matlab"] != 0 for row in rows):
        raise ValueError("acceleration report contains a prediction mismatch")
    figure, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), sharey=True)
    for axis, precision in zip(axes, ("fp32", "fp16"), strict=True):
        subset = [
            row for row in rows if row["precision"] == precision and row["dynamic_batch"]
        ]
        for provider, style in PROVIDERS.items():
            provider_rows = sorted(
                (row for row in subset if row["provider"] == provider),
                key=lambda row: row["batch_size"],
            )
            batches = np.asarray([row["batch_size"] for row in provider_rows])
            host = np.asarray(
                [row["blocking_session_run"]["symbols_per_second_median"] for row in provider_rows]
            ) / 1e6
            axis.plot(
                batches,
                host,
                color=style["color"],
                marker="o",
                linewidth=1.7,
                markersize=4.2,
                label=f"{style['label']} host I/O",
            )
            if provider != "CPUExecutionProvider":
                device = np.asarray(
                    [
                        row["device_resident_io_binding"]["symbols_per_second_median"]
                        for row in provider_rows
                    ]
                ) / 1e6
                axis.plot(
                    batches,
                    device,
                    color=style["color"],
                    marker="s",
                    markerfacecolor="white",
                    linestyle="--",
                    linewidth=1.25,
                    markersize=3.8,
                    label=f"{style['label']} device I/O",
                )
        axis.axhline(1.92, color="#222222", linestyle=(0, (4, 3)), linewidth=1.2)
        axis.text(16.5, 1.94, "1.92 Msym/s", ha="right", va="bottom", fontsize=7.8)
        axis.set_title(precision.upper())
        axis.set_xlabel("Independent sequences per batch")
        axis.set_xticks((1, 2, 4, 8, 16))
        axis.set_xlim(0.5, 16.6)
        axis.set_ylim(0, 2.1)
        add_y_grid(axis)
    axes[0].set_ylabel("Aggregate throughput (Msym/s)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.suptitle("Baseband H32 dynamic-batch throughput on Jetson Orin Nano", y=0.98)
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.91),
        ncol=3,
        frameon=False,
    )
    figure.text(
        0.5,
        0.01,
        "Aggregate batching is not equivalent to one continuous live stream; all 30 dynamic rows have zero argmax mismatch.",
        ha="center",
        fontsize=8.2,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.72, bottom=0.17, wspace=0.12)
    save_figure(figure, output_dir, "fig05_baseband_batch_throughput", dpi, generated)


def parse_cpu_utilization(text: str) -> float:
    values = [float(value) for value in re.findall(r"(\d+)%", text)]
    return float(np.mean(values)) if values else 0.0


def parse_tegrastats(path: Path) -> list[dict]:
    rows: list[dict] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        timestamp = TIMESTAMP_RE.search(line)
        ram = RAM_RE.search(line)
        cpu = CPU_RE.search(line)
        gpu = GPU_RE.search(line)
        cpu_temp = CPU_TEMP_RE.search(line)
        gpu_temp = GPU_TEMP_RE.search(line)
        vdd = VDD_RE.search(line)
        matches = (timestamp, ram, cpu, gpu, cpu_temp, gpu_temp, vdd)
        if not all(matches):
            raise ValueError(f"unrecognized tegrastats line {line_number}: {line[:160]}")
        rows.append(
            {
                "timestamp": datetime.strptime(timestamp.group(1), "%m-%d-%Y %H:%M:%S"),
                "ram_used_mb": int(ram.group(1)),
                "ram_total_mb": int(ram.group(2)),
                "cpu_util_mean_pct": parse_cpu_utilization(cpu.group(1)),
                "gpu_util_pct": float(gpu.group(1)),
                "cpu_temp_c": float(cpu_temp.group(1)),
                "gpu_temp_c": float(gpu_temp.group(1)),
                "vdd_in_w": float(vdd.group(1)) / 1000.0,
                "vdd_in_running_mean_w": float(vdd.group(2)) / 1000.0,
                "vdd_in_running_max_w": float(vdd.group(3)) / 1000.0,
            }
        )
    if not rows:
        raise ValueError("tegrastats log is empty")
    origin = rows[0]["timestamp"]
    for row in rows:
        row["elapsed_minutes"] = (row["timestamp"] - origin).total_seconds() / 60.0
    return rows


def parse_phase_starts(run_log: Path, tegra_origin: datetime) -> list[float]:
    timestamps: list[datetime] = []
    for line in run_log.read_text(encoding="utf-8").splitlines():
        match = LOG_TIMESTAMP_RE.search(line)
        if match:
            value = datetime.strptime(match.group(1), "%Y-%m-%d %H:%M:%S")
            if not timestamps or value != timestamps[-1]:
                timestamps.append(value)
    if len(timestamps) < 4:
        raise ValueError(f"expected at least four run-phase timestamps, got {len(timestamps)}")
    return [(value - tegra_origin).total_seconds() / 60.0 for value in timestamps[:4]]


def rolling_mean(values: np.ndarray, window: int) -> np.ndarray:
    if values.size < window:
        return values.copy()
    kernel = np.ones(window, dtype=float) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def export_tegrastats_csv(path: Path, rows: Sequence[dict]) -> None:
    fields = tuple(key for key in rows[0] if key != "timestamp") + ("timestamp",)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["timestamp"] = row["timestamp"].isoformat(sep=" ")
            writer.writerow(output)


def shade_phases(axes: Sequence, starts: Sequence[float], end: float) -> None:
    stops = list(starts[1:]) + [end]
    for axis in axes:
        for start, stop, color in zip(starts, stops, PHASE_COLORS, strict=True):
            axis.axvspan(start, stop, color=color, alpha=0.32, linewidth=0, zorder=0)
    first_axis = axes[0]
    for start, stop, label in zip(starts, stops, PHASE_LABELS, strict=True):
        first_axis.text(
            (start + stop) / 2,
            0.96,
            label,
            transform=first_axis.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7.5,
            color="#374151",
        )


def plot_power_thermal(
    rows: Sequence[dict],
    phase_starts: Sequence[float],
    output_dir: Path,
    dpi: int,
    generated: list[Path],
) -> dict:
    elapsed = np.asarray([row["elapsed_minutes"] for row in rows])
    power = np.asarray([row["vdd_in_w"] for row in rows])
    cpu_util = np.asarray([row["cpu_util_mean_pct"] for row in rows])
    gpu_util = np.asarray([row["gpu_util_pct"] for row in rows])
    cpu_temp = np.asarray([row["cpu_temp_c"] for row in rows])
    gpu_temp = np.asarray([row["gpu_temp_c"] for row in rows])
    figure, axes = plt.subplots(3, 1, figsize=(11.2, 7.0), sharex=True)
    shade_phases(axes, phase_starts, float(elapsed[-1]))

    axes[0].plot(elapsed, power, color="#7C8796", linewidth=0.55, alpha=0.35, label="1 s samples")
    axes[0].plot(elapsed, rolling_mean(power, 15), color="#0072B2", linewidth=1.4, label="15 s moving mean")
    axes[0].axhline(float(np.mean(power)), color="#222222", linestyle="--", linewidth=0.9)
    axes[0].set_ylabel("VDD_IN (W)")
    axes[0].set_ylim(max(0, float(np.min(power)) - 0.35), float(np.max(power)) + 0.55)
    axes[0].legend(loc="lower right", frameon=False, ncol=2)
    add_y_grid(axes[0])

    axes[1].plot(elapsed, cpu_util, color="#D55E00", linewidth=0.8, label="Mean CPU utilization")
    axes[1].plot(elapsed, gpu_util, color="#009E73", linewidth=0.8, label="GPU utilization")
    axes[1].set_ylabel("Utilization (%)")
    axes[1].set_ylim(0, 105)
    axes[1].legend(loc="upper left", frameon=False, ncol=2)
    add_y_grid(axes[1])

    axes[2].plot(elapsed, cpu_temp, color="#D55E00", linewidth=1.1, label="CPU")
    axes[2].plot(elapsed, gpu_temp, color="#CC79A7", linewidth=1.1, label="GPU")
    axes[2].set_ylabel("Temperature (C)")
    axes[2].set_xlabel("Elapsed time (minutes)")
    axes[2].set_ylim(math.floor(min(np.min(cpu_temp), np.min(gpu_temp)) - 1), math.ceil(max(np.max(cpu_temp), np.max(gpu_temp)) + 1))
    axes[2].legend(loc="upper left", frameon=False, ncol=2)
    add_y_grid(axes[2])

    figure.suptitle("Jetson Orin Nano power, utilization, and thermal timeline", y=0.985)
    figure.text(
        0.5,
        0.01,
        "15 W mode. Timeline covers the initial acceptance run; later manual no-TF32 reruns were not sampled by this log.",
        ha="center",
        fontsize=8.2,
        color="#4B5563",
    )
    figure.subplots_adjust(top=0.92, bottom=0.09, hspace=0.13)
    save_figure(figure, output_dir, "fig06_power_thermal_timeline", dpi, generated)
    return {
        "samples": len(rows),
        "duration_minutes": float(elapsed[-1]),
        "vdd_in_mean_w": float(np.mean(power)),
        "vdd_in_median_w": float(np.median(power)),
        "vdd_in_p95_w": float(np.percentile(power, 95)),
        "vdd_in_max_w": float(np.max(power)),
        "cpu_temp_max_c": float(np.max(cpu_temp)),
        "gpu_temp_max_c": float(np.max(gpu_temp)),
        "cpu_util_mean_pct": float(np.mean(cpu_util)),
        "gpu_util_mean_pct": float(np.mean(gpu_util)),
    }


def best_acceleration(report: dict, measurement: str) -> dict:
    rows = [
        row
        for row in report["rows"]
        if row.get("status") == "ok" and measurement in row
    ]
    return max(rows, key=lambda row: row[measurement]["symbols_per_second_median"])


def write_readme(
    path: Path,
    evidence: Path,
    passband_parity: dict,
    passband_ood: dict,
    fixed: dict,
    acceleration: dict,
    power: dict,
) -> None:
    mapped = fixed_result_map(fixed)
    baseband = {
        PROVIDERS[provider]["label"]: mapped[("baseband_8sps_h32", provider)]
        for provider in PROVIDERS
    }
    best_host = best_acceleration(acceleration, "blocking_session_run")
    best_device = best_acceleration(acceleration, "device_resident_io_binding")
    parity_15db = {
        row["model"]: row
        for row in passband_parity["rows"]
        if float(row["snr_db"]) == 15.0
    }
    ood_15db = {
        row["model"]: row
        for row in passband_ood["stages"]
        if float(row["snr_db"]) == 15.0
    }
    text = f"""# Orin Nano 正式實驗圖表

Run ID：`{evidence.name}`  
資料來源：`{evidence}`

所有圖由 `baseband_deployment/python/generate_orin_formal_figures.py` 直接讀取
回傳 evidence 生成。PNG 為 300 dpi，PDF 為向量版本；`data/` 保存作圖用 CSV。

## Figure 1A：Passband paper-equivalent parity

![Passband paper parity](fig01a_passband_paper_parity.png)

MATLAB 與 Orin 使用同一份 archived passband waveform、相同 normalization 與相同
evaluation indices。3 個 Fs、21 個 SNR 合計 63 個條件的 LSTM decision mismatch 為
`{passband_parity['total_lstm_mismatches_vs_matlab']}`。15 dB 的 Orin SER 分別為
Fs10k `{float(parity_15db['Fs10k_Causal']['orin_lstm_ser_common']):.6g}`、Fs20k
`{float(parity_15db['Fs20k_Causal']['orin_lstm_ser_common']):.6g}`、Fs40k
`{float(parity_15db['Fs40k_Causal']['orin_lstm_ser_common']):.6g}`。

這張圖回答「MATLAB 模型轉成 ONNX 後在 Orin 是否保持論文判決」；execution repeats
只驗證 deterministic reproduction，不視為獨立通道實驗。

## Figure 1B：Passband frozen-model OOD robustness

![Passband frozen-model OOD](fig01b_passband_frozen_model_ood.png)

每個 Fs/SNR 使用同一個 frozen Causal H32 模型測試 30 組 independently generated
unseen TO/SFO/ISI channels。曲線為 trial median，陰影為 IQR。15 dB 的
mean/median 分別為 Fs10k
`{float(ood_15db['Fs10k_Causal']['lstm']['mean']):.4f}` / `{float(ood_15db['Fs10k_Causal']['lstm']['median']):.4f}`、
Fs20k `{float(ood_15db['Fs20k_Causal']['lstm']['mean']):.4f}` / `{float(ood_15db['Fs20k_Causal']['lstm']['median']):.4f}`、
Fs40k `{float(ood_15db['Fs40k_Causal']['lstm']['mean']):.4f}` / `{float(ood_15db['Fs40k_Causal']['lstm']['median']):.4f}`。
此實驗衡量固定模型跨通道泛化，不是論文每個 outer run 重新訓練後取 median 的統計量。

## Figure 2：Baseband SER

![Baseband SER](fig02_baseband_ser_native.png)

21 個 SNR，每個點 30 個 independent raw-I/Q frames。Orin 執行 CFO correction、
RX SRRC MF、decimation、causal AGC、window、ONNX LSTM 與 baselines。

## Figure 3：Fixed batch-1 latency

![Latency](fig03_fixed_batch1_latency.png)

50 warmups 後量測 500 次。柱為 median，whisker 為 p95，session creation 不計入。
Passband 與 baseband 的 sequence length 不同，因此分成兩個 panel。

## Figure 4：Fixed batch-1 throughput

![Throughput](fig04_fixed_batch1_throughput.png)

Passband 三種 provider 均超過 500 sym/s。Baseband 1.92 Msym/s 工作點：CPU
`{baseband['CPU']['symbols_per_second_median'] / 1e6:.3f}` Msym/s、CUDA
`{baseband['CUDA']['symbols_per_second_median'] / 1e6:.3f}` Msym/s、TensorRT
`{baseband['TensorRT']['symbols_per_second_median'] / 1e6:.3f}` Msym/s，均未達
single-stream real-time。

## Figure 5：Dynamic-batch aggregate throughput

![Batch throughput](fig05_baseband_batch_throughput.png)

最佳 host 結果為 `{best_host['provider']}` / `{best_host['variant']}` /
batch `{best_host['batch_size']}`：
`{best_host['blocking_session_run']['symbols_per_second_median'] / 1e6:.3f}` Msym/s。
最佳 device-resident GPU 結果為 `{best_device['provider']}` /
`{best_device['variant']}` / batch `{best_device['batch_size']}`：
`{best_device['device_resident_io_binding']['symbols_per_second_median'] / 1e6:.3f}`
Msym/s。這是多序列 aggregate throughput，不代表單一 live stream。

## Figure 6：Power and thermal timeline

![Power and thermal](fig06_power_thermal_timeline.png)

`tegrastats` 共 `{power['samples']}` 筆、`{power['duration_minutes']:.2f}` 分鐘。
VDD_IN 平均 `{power['vdd_in_mean_w']:.3f}` W、最大
`{power['vdd_in_max_w']:.3f}` W；CPU/GPU 最高溫分別為
`{power['cpu_temp_max_c']:.2f}` C 與 `{power['gpu_temp_max_c']:.2f}` C。
這份 log 涵蓋 initial acceptance，未涵蓋後續手動 no-TF32 rerun，因此不能由此
拆出最終 strict CPU/CUDA/TensorRT 的個別能耗。

## 報告原則

- Figure 1A 是相同 waveform 的 decision parity，不把 deterministic repeats 當成 Monte Carlo。
- Figure 1B 與 Figure 2 的分布單位才是 independent trials/frames。
- Fixed 與 acceleration benchmark 均使用最終 no-TF32、零 mismatch JSON。
- Batch throughput 與 single-stream real-time 分開解讀。
- 圖表不主張 Orin 上重新訓練；paper parity 與 frozen-model OOD 分開報告。
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.dpi <= 0:
        raise SystemExit("dpi must be positive")
    evidence = discover_evidence_dir(args.evidence_dir)
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else REPO_ROOT
        / "baseband_deployment/artifacts/orin_formal_figures"
        / evidence.name
    )
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for legacy in (
        output_dir / "fig01_passband_ser_native.png",
        output_dir / "fig01_passband_ser_native.pdf",
        data_dir / "passband_ser.csv",
    ):
        legacy.unlink(missing_ok=True)

    results = evidence / "results"
    source_paths = {
        "acceptance": results
        / "resumed_acceptance/professor_acceptance_summary.json",
        "passband_ood": results
        / "passband_native_fixed_model_monte_carlo/summary.json",
        "passband_parity": results / "passband_paper_replay/summary.json",
        "baseband_ser": results / "baseband_independent_trials/summary.json",
        "fixed_benchmark": results / "provider_benchmark_no_tf32.json",
        "acceleration": results / "baseband_acceleration_no_tf32.json",
        "environment": evidence / "environment.json",
        "run_log": evidence / "run.log",
        "tegrastats": evidence / "tegrastats.log",
    }
    loaded = {name: load_json(path) for name, path in source_paths.items() if path.suffix == ".json"}
    acceptance = loaded["acceptance"]
    if not acceptance["acceptance"]["all_correctness_gates_passed"]:
        raise ValueError("refusing to plot evidence that failed correctness acceptance")

    configure_style()
    generated: list[Path] = []
    passband_ood = loaded["passband_ood"]
    passband_parity = loaded["passband_parity"]
    baseband_summary = loaded["baseband_ser"]
    fixed = loaded["fixed_benchmark"]
    acceleration = loaded["acceleration"]

    export_passband_parity_csv(
        data_dir / "passband_paper_parity.csv", passband_parity["rows"]
    )
    export_ser_csv(
        data_dir / "passband_frozen_model_ood.csv",
        passband_ood["stages"],
        "passband_frozen_model_ood",
    )
    export_ser_csv(data_dir / "baseband_ser.csv", baseband_summary["stages"], "baseband")
    export_fixed_csv(data_dir / "fixed_benchmark.csv", fixed)
    export_acceleration_csv(data_dir / "baseband_acceleration.csv", acceleration)

    plot_passband_paper_parity(passband_parity, output_dir, args.dpi, generated)
    plot_passband_frozen_ood(passband_ood, output_dir, args.dpi, generated)
    plot_baseband_ser(baseband_summary, output_dir, args.dpi, generated)
    plot_fixed_latency(fixed, output_dir, args.dpi, generated)
    plot_fixed_throughput(fixed, output_dir, args.dpi, generated)
    plot_acceleration(acceleration, output_dir, args.dpi, generated)

    tegra_rows = parse_tegrastats(source_paths["tegrastats"])
    export_tegrastats_csv(data_dir / "tegrastats.csv", tegra_rows)
    phase_starts = parse_phase_starts(source_paths["run_log"], tegra_rows[0]["timestamp"])
    power_summary = plot_power_thermal(
        tegra_rows,
        phase_starts,
        output_dir,
        args.dpi,
        generated,
    )

    readme_path = output_dir / "README.md"
    write_readme(
        readme_path,
        evidence,
        passband_parity,
        passband_ood,
        fixed,
        acceleration,
        power_summary,
    )
    generated.append(readme_path)
    generated.extend(sorted(data_dir.glob("*.csv")))

    manifest = {
        "schema_version": 2,
        "run_id": evidence.name,
        "evidence_dir": str(evidence),
        "correctness_gates_passed": True,
        "source_files": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in source_paths.items()
        },
        "power_summary": power_summary,
        "generated_files": {},
        "figure_contract": {
            "passband_paper_parity": (
                "same archived waveform and evaluation indices; decision-for-decision equality"
            ),
            "passband_frozen_model_ood": (
                "median and IQR over 30 independently generated unseen-channel trials"
            ),
            "baseband_ser_statistical_unit": (
                "mean over 30 independent frames with 95% CI"
            ),
            "performance_source": "final no-TF32 benchmark JSON",
            "power_scope": "initial acceptance run only; manual no-TF32 reruns excluded",
        },
    }
    manifest_path = output_dir / "figure_manifest.json"
    for path in generated:
        manifest["generated_files"][str(path.relative_to(output_dir))] = sha256(path)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Evidence: {evidence}")
    print(f"Output:   {output_dir}")
    print(f"Figures:  {sum(path.suffix in {'.png', '.pdf'} for path in generated)} files")
    print(f"Power:    mean {power_summary['vdd_in_mean_w']:.3f} W, max {power_summary['vdd_in_max_w']:.3f} W")


if __name__ == "__main__":
    main()
