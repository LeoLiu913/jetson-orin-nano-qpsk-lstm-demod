"""ONNX Runtime helpers owned by the baseband deployment path."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Iterable

import numpy as np


PROVIDER_PRIORITY = (
    "TensorrtExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
)


def create_onnx_session(
    onnx_path: str | Path,
    provider: str | Iterable[str] = "auto",
    provider_options: dict[str, dict[str, object]] | None = None,
):
    """Create an ONNX session, preferring TensorRT/CUDA in auto mode."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    provider_options = provider_options or {}

    def configured(name: str):
        options = provider_options.get(name)
        return (name, options) if options is not None else name

    if not isinstance(provider, str):
        providers = list(provider)
        if not providers:
            raise ValueError("Provider chain cannot be empty")
        names = [entry[0] if isinstance(entry, tuple) else entry for entry in providers]
        missing = [name for name in names if name not in available]
        if missing:
            raise RuntimeError(f"Requested providers unavailable: {missing}. Available: {available}")
        return ort.InferenceSession(str(onnx_path), providers=providers)

    if provider != "auto":
        if provider not in available:
            raise RuntimeError(f"Requested provider {provider!r} not available. Available: {available}")
        providers = [configured(provider)]
        if provider != "CPUExecutionProvider" and "CPUExecutionProvider" in available:
            providers.append(configured("CPUExecutionProvider"))
        return ort.InferenceSession(str(onnx_path), providers=providers)

    provider_names = [name for name in PROVIDER_PRIORITY if name in available]
    providers = [configured(name) for name in provider_names]
    if not providers:
        raise RuntimeError(f"No supported ONNX Runtime provider available. Available: {available}")

    last_error: Exception | None = None
    for first_provider in range(len(providers)):
        try:
            return ort.InferenceSession(str(onnx_path), providers=providers[first_provider:])
        except Exception as exc:
            last_error = exc
    raise RuntimeError(f"Could not initialize ONNX Runtime with providers {providers}: {last_error}")


def _shape_matches(actual: tuple[int, ...], expected: Iterable[object]) -> bool:
    expected = tuple(expected)
    if len(actual) != len(expected):
        return False
    for got, wanted in zip(actual, expected):
        if isinstance(wanted, int) and wanted > 0 and got != wanted:
            return False
    return True


def candidate_inputs(x_norm: np.ndarray, expected_shape: Iterable[object]):
    """Yield plausible MATLAB-sequence layouts accepted by the ONNX graph."""
    x = np.asarray(x_norm, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected X_norm as [featureDim, sequenceLen], got shape {x.shape}")

    candidates = (
        ("BTL", x.T[None, :, :]),
        ("TBL", x.T[:, None, :]),
        ("BLT", x[None, :, :]),
        ("LTB", x[:, :, None]),
        ("TL", x.T),
        ("LT", x),
    )
    for layout, tensor in candidates:
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        if _shape_matches(tensor.shape, expected_shape):
            yield layout, tensor


def probabilities_from_output(output: np.ndarray, expected_len: int) -> np.ndarray:
    """Normalize common ONNX output layouts to [sequenceLen, 4]."""
    array = np.squeeze(np.asarray(output))
    if array.ndim == 1 and array.size % 4 == 0:
        array = array.reshape((-1, 4))
    elif array.ndim == 2 and array.shape[-1] == 4:
        pass
    elif array.ndim == 2 and array.shape[0] == 4:
        array = array.T
    else:
        raise ValueError(f"Cannot interpret ONNX output shape {np.asarray(output).shape}")

    if array.shape[0] != expected_len:
        raise ValueError(f"Output length {array.shape[0]} does not match expected length {expected_len}")
    return np.asarray(array, dtype=np.float32)


def run_with_auto_layout(session, x_norm: np.ndarray):
    """Run a sequence while discovering the exported MATLAB input layout."""
    input_info = session.get_inputs()[0]
    last_error: Exception | None = None
    for layout, tensor in candidate_inputs(x_norm, input_info.shape):
        try:
            outputs = session.run(None, {input_info.name: tensor})
            probabilities = probabilities_from_output(outputs[0], expected_len=x_norm.shape[1])
            return layout, tensor, probabilities
        except Exception as exc:
            last_error = exc
    raise RuntimeError(
        "Could not run ONNX model with a known sequence layout. "
        f"Graph input shape: {input_info.shape}. Last error: {last_error}"
    )


def make_batched_btl_input(x_norm: np.ndarray, batch_size: int) -> np.ndarray:
    """Repeat one [featureDim, sequenceLen] frame into [batch, sequenceLen, featureDim]."""
    x = np.asarray(x_norm, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected X_norm as [featureDim, sequenceLen], got shape {x.shape}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    single = np.ascontiguousarray(x.T[None, :, :], dtype=np.float32)
    return np.repeat(single, batch_size, axis=0)


def batched_probabilities_from_output(
    output: np.ndarray,
    batch_size: int,
    expected_len: int,
) -> np.ndarray:
    """Normalize a batched output to [batch, sequenceLen, 4]."""
    array = np.asarray(output)
    if array.shape == (batch_size, expected_len, 4):
        pass
    elif array.shape == (expected_len, batch_size, 4):
        array = np.transpose(array, (1, 0, 2))
    else:
        raise ValueError(
            "Cannot interpret ONNX output shape "
            f"{array.shape} as [{batch_size}, {expected_len}, 4]"
        )
    return np.ascontiguousarray(array, dtype=np.float32)


def run_batched_btl(session, x_norm: np.ndarray, batch_size: int):
    """Run a BTL model with repeated independent copies of one golden frame."""
    tensor = make_batched_btl_input(x_norm, batch_size)
    input_info = session.get_inputs()[0]
    if not _shape_matches(tensor.shape, input_info.shape):
        raise ValueError(
            f"Batch tensor shape {tensor.shape} does not match graph input {input_info.shape}"
        )
    outputs = session.run(None, {input_info.name: tensor})
    probabilities = batched_probabilities_from_output(
        outputs[0],
        batch_size=batch_size,
        expected_len=x_norm.shape[1],
    )
    return tensor, probabilities


def symbol_error_rate(predicted: np.ndarray, truth: np.ndarray) -> float:
    predicted = np.asarray(predicted).reshape(-1)
    truth = np.asarray(truth).reshape(-1)
    if predicted.shape != truth.shape:
        raise ValueError(f"Prediction shape {predicted.shape} does not match truth shape {truth.shape}")
    return float(np.mean(predicted != truth))


def benchmark_session(session, tensor: np.ndarray, iterations: int, warmup: int) -> np.ndarray:
    """Measure blocking end-to-end session.run latency."""
    if iterations <= 0 or warmup < 0:
        raise ValueError("iterations must be positive and warmup cannot be negative")
    input_name = session.get_inputs()[0].name
    for _ in range(warmup):
        session.run(None, {input_name: tensor})

    durations = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        started = time.perf_counter()
        session.run(None, {input_name: tensor})
        durations[index] = time.perf_counter() - started
    return durations


def summarize_latency(durations: np.ndarray, sequence_len: int) -> dict[str, float]:
    values = np.asarray(durations, dtype=np.float64)
    median = float(np.median(values))
    return {
        "mean_ms": float(np.mean(values) * 1e3),
        "median_ms": median * 1e3,
        "p95_ms": float(np.percentile(values, 95) * 1e3),
        "min_ms": float(np.min(values) * 1e3),
        "max_ms": float(np.max(values) * 1e3),
        "symbols_per_second_median": float(sequence_len / median),
    }
