"""Portable path resolution for repo and standalone Orin layouts."""

from __future__ import annotations

from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACT_RELATIVE_DIR = Path("artifacts/baseband_lstm_v3_latency1_full/python_export")
Q17_VECTOR_NAME = "srrc_rx_16sps_q17_vector.txt"


def default_artifact_dir() -> Path:
    """Find model metadata beside the script or in the source repository."""
    candidates = (
        SCRIPT_DIR,
        SCRIPT_DIR.parent / ARTIFACT_RELATIVE_DIR,
    )
    for candidate in candidates:
        if (candidate / "metadata.json").is_file():
            return candidate
    return candidates[-1]


def default_srrc_q17_vector() -> Path:
    """Find the exact FPGA coefficient vector in either deployment layout."""
    candidates = (
        SCRIPT_DIR / Q17_VECTOR_NAME,
        SCRIPT_DIR.parent / "fpga_rx_frontend" / "artifacts" / Q17_VECTOR_NAME,
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[-1]


def resolve_artifact_file(artifact_dir: str | Path, metadata_value: str | Path) -> Path:
    """Resolve old absolute metadata paths and portable package basenames."""
    artifact_dir = Path(artifact_dir)
    value = Path(metadata_value)
    if value.is_absolute() and value.is_file():
        return value

    direct = artifact_dir / value
    if direct.is_file():
        return direct

    same_name = artifact_dir / value.name
    if same_name.is_file():
        return same_name
    return same_name
