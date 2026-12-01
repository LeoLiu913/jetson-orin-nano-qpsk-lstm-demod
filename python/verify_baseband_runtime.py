#!/usr/bin/env python3
"""Verify MATLAB -> Python preprocessing and ONNX inference for baseband LSTM."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from baseband_runtime import (
    CausalPowerAgc,
    FixedGridFeatureAssembler,
    FixedGridWindowConfig,
    correct_post_mf_cfo,
    estimate_qpsk_cfo_fourth_power,
    process_chunks,
)
from deployment_paths import default_artifact_dir, resolve_artifact_file
from onnx_runtime_utils import create_onnx_session, run_with_auto_layout, symbol_error_rate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, default=default_artifact_dir())
    parser.add_argument("--chunk-sizes", default="1,37,511,13,257,1024,73", help="Comma-separated DMA-like chunk sizes")
    parser.add_argument("--skip-onnx", action="store_true")
    return parser.parse_args()


def read_scalar(handle: h5py.File, key: str) -> int:
    return int(np.asarray(handle[key]).reshape(-1)[0])


def read_complex(handle: h5py.File, i_key: str, q_key: str) -> np.ndarray:
    return (
        np.asarray(handle[i_key], dtype=np.float32).reshape(-1)
        + 1j * np.asarray(handle[q_key], dtype=np.float32).reshape(-1)
    ).astype(np.complex64)


def read_probabilities(handle: h5py.File, key: str, sequence_len: int) -> np.ndarray:
    probabilities = np.asarray(handle[key], dtype=np.float32)
    if probabilities.shape == (4, sequence_len):
        probabilities = probabilities.T
    if probabilities.shape != (sequence_len, 4):
        raise ValueError(f"Unexpected probability shape {probabilities.shape} for {key}")
    return probabilities


def main() -> None:
    args = parse_args()
    artifact_dir = args.artifact_dir.resolve()
    numpy_metadata = json.loads((artifact_dir / "metadata_numpy_lstm.json").read_text(encoding="utf-8"))
    vector_path = resolve_artifact_file(artifact_dir, numpy_metadata["testVectorFile"])

    with h5py.File(vector_path, "r") as handle:
        pre_agc = read_complex(handle, "/rx_pre_agc_i", "/rx_pre_agc_q")
        matlab_post_agc = read_complex(handle, "/rx_post_agc_i", "/rx_post_agc_q")
        expected_features = np.asarray(handle["/X_norm"], dtype=np.float32)
        y_true = np.asarray(handle["/y_true"], dtype=np.int32).reshape(-1)
        matlab_pred = np.asarray(handle["/matlab_pred"], dtype=np.int32).reshape(-1)
        config = FixedGridWindowConfig(
            first_window_start_sample=read_scalar(handle, "/feature_window_start_sample_zero_based"),
            window_samples=read_scalar(handle, "/feature_window_samples"),
            step_samples=read_scalar(handle, "/feature_window_step_samples"),
            max_windows=expected_features.shape[0],
        )
        runtime_pre_cfo = read_complex(handle, "/runtime_rx_pre_cfo_i", "/runtime_rx_pre_cfo_q")
        runtime_expected_after_cfo = read_complex(
            handle, "/runtime_expected_after_cfo_i", "/runtime_expected_after_cfo_q"
        )
        runtime_expected_features = np.asarray(handle["/runtime_X_norm"], dtype=np.float32)
        runtime_matlab_pred = np.asarray(handle["/runtime_matlab_pred"], dtype=np.int32).reshape(-1)
        runtime_oracle_cfo_hz = float(np.asarray(handle["/runtime_cfo_oracle_hz"]).reshape(-1)[0])
        runtime_group_delay = float(np.asarray(handle["/runtime_mf_group_delay_model_samples"]).reshape(-1)[0])

    agc_one_shot = CausalPowerAgc(numpy_metadata["agcUpdateRate"], numpy_metadata["agcPowerFloor"])
    python_post_agc = agc_one_shot.process(pre_agc)
    agc_error = float(np.max(np.abs(python_post_agc - matlab_post_agc)))

    one_shot_assembler = FixedGridFeatureAssembler(config)
    one_shot_features = one_shot_assembler.append(python_post_agc)
    one_shot_error = float(np.max(np.abs(one_shot_features - expected_features)))

    chunk_sizes = [int(value) for value in args.chunk_sizes.split(",") if value]
    chunked_features = process_chunks(
        pre_agc,
        chunk_sizes,
        CausalPowerAgc(numpy_metadata["agcUpdateRate"], numpy_metadata["agcPowerFloor"]),
        FixedGridFeatureAssembler(config),
    )
    chunk_error = float(np.max(np.abs(chunked_features - expected_features)))
    chunk_layout_error = float(np.max(np.abs(chunked_features - one_shot_features)))

    print(f"Golden stream samples:       {pre_agc.size}")
    print(f"AGC max complex error:       {agc_error:.8g}")
    print(f"Feature shape:               {tuple(chunked_features.shape)}")
    print(f"One-shot feature max error:  {one_shot_error:.8g}")
    print(f"Chunked feature max error:   {chunk_error:.8g}")
    print(f"Chunk vs one-shot max error: {chunk_layout_error:.8g}")

    tolerance = 2e-6
    if agc_error > tolerance or one_shot_error > tolerance or chunk_error > tolerance:
        raise SystemExit("MATLAB/Python baseband preprocessing mismatch")

    exact_runtime_after_cfo = correct_post_mf_cfo(
        runtime_pre_cfo,
        numpy_metadata["modelSampleRateHz"],
        runtime_oracle_cfo_hz,
        runtime_group_delay,
    )
    runtime_cfo_error = float(np.max(np.abs(exact_runtime_after_cfo - runtime_expected_after_cfo)))
    runtime_agc = CausalPowerAgc(numpy_metadata["agcUpdateRate"], numpy_metadata["agcPowerFloor"])
    runtime_features = FixedGridFeatureAssembler(config).append(runtime_agc.process(exact_runtime_after_cfo))
    runtime_feature_error = float(np.max(np.abs(runtime_features - runtime_expected_features)))

    estimated_cfo = estimate_qpsk_cfo_fourth_power(
        runtime_pre_cfo,
        numpy_metadata["modelSampleRateHz"],
        numpy_metadata["runtimeCfoEstimatorMaxAbsHz"],
    )
    estimated_cfo_error = estimated_cfo.frequency_hz - runtime_oracle_cfo_hz
    print(f"Post-MF CFO oracle/estimate: {runtime_oracle_cfo_hz:.6f} / {estimated_cfo.frequency_hz:.6f} Hz")
    print(f"Post-MF CFO estimate error:  {estimated_cfo_error:.8g} Hz")
    print(f"Post-MF CFO quality:         {estimated_cfo.quality_db:.4f} dB")
    print(f"Post-MF CFO max sample error:{runtime_cfo_error:.8g}")
    print(f"Post-MF feature max error:   {runtime_feature_error:.8g}")
    if runtime_cfo_error > tolerance or runtime_feature_error > tolerance:
        raise SystemExit("MATLAB/Python post-MF CFO correction mismatch")
    if abs(estimated_cfo_error) > 10.0:
        raise SystemExit("Post-MF CFO estimator exceeds the trained residual-CFO range")

    if args.skip_onnx:
        return

    onnx_metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    if onnx_metadata.get("normalizationMode") != "causal_running_power":
        raise SystemExit("ONNX metadata lost the required AGC contract")
    onnx_path = resolve_artifact_file(artifact_dir, onnx_metadata["modelFile"])
    session = create_onnx_session(onnx_path, provider="auto")
    layout, _, probabilities = run_with_auto_layout(session, chunked_features.T)
    predicted = np.argmax(probabilities, axis=1).astype(np.int32)
    mismatch = float(np.mean(predicted != matlab_pred))
    ser = symbol_error_rate(predicted, y_true)
    print(f"ONNX provider/layout:        {session.get_providers()[0]} / {layout}")
    print(f"ONNX SER:                    {ser:.8g}")
    print(f"ONNX mismatch vs MATLAB:     {mismatch:.8g}")
    if mismatch != 0.0:
        raise SystemExit("ONNX predictions do not match MATLAB after runtime preprocessing")

    runtime_layout, _, runtime_probabilities = run_with_auto_layout(session, runtime_features.T)
    runtime_predicted = np.argmax(runtime_probabilities, axis=1).astype(np.int32)
    runtime_mismatch = float(np.mean(runtime_predicted != runtime_matlab_pred))
    runtime_ser = symbol_error_rate(runtime_predicted, y_true)
    print(f"Post-MF ONNX layout:         {runtime_layout}")
    print(f"Post-MF ONNX SER:            {runtime_ser:.8g}")
    print(f"Post-MF ONNX mismatch:       {runtime_mismatch:.8g}")
    if runtime_mismatch != 0.0:
        raise SystemExit("ONNX predictions do not match MATLAB on post-MF runtime input")


if __name__ == "__main__":
    main()
