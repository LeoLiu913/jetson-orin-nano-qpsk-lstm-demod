"""Optional accelerated kernels for the complex-baseband receiver.

The reference contract remains in :mod:`baseband_runtime`.  Every function in
this module is an optimization candidate and must pass feature and decision
parity before deployment.  CuPy is imported lazily so the CPU bundle remains
usable without a CUDA Python package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FixedGridSpec:
    first_window_start_sample: int
    window_samples: int
    step_samples: int
    max_windows: int

    def __post_init__(self) -> None:
        if self.first_window_start_sample < 0:
            raise ValueError("first_window_start_sample must be non-negative")
        if self.window_samples <= 0 or self.step_samples <= 0:
            raise ValueError("window_samples and step_samples must be positive")
        if self.max_windows <= 0:
            raise ValueError("max_windows must be positive")


def _effective_block_size(decay: float, requested: int) -> int:
    if requested <= 0:
        raise ValueError("block_size must be positive")
    if not 0.0 < decay < 1.0:
        return requested
    # Keep reciprocal powers finite with margin for the weighted cumulative sum.
    stable_limit = max(1, int(np.log(1e-100) / np.log(decay)))
    return min(requested, stable_limit)


def causal_power_agc_numpy(
    samples: np.ndarray,
    update_rate: float,
    power_floor: float,
    *,
    initial_power: float | None = None,
    block_size: int = 16_384,
) -> tuple[np.ndarray, float | None]:
    """Vectorized NumPy form of the causal running-power AGC.

    The recurrence is evaluated as a weighted cumulative sum inside bounded
    blocks.  A scalar fallback preserves the floor semantics for silent input.
    Floating-point reduction order differs slightly from the MATLAB/reference
    loop, so callers must retain the feature and decision parity gates.
    """
    if not 0.0 < update_rate <= 1.0:
        raise ValueError("update_rate must be in (0, 1]")
    if power_floor <= 0.0:
        raise ValueError("power_floor must be positive")
    source = np.asarray(samples, dtype=np.complex64).reshape(-1)
    output = np.empty(source.size, dtype=np.complex64)
    if source.size == 0:
        return output, initial_power

    energy = np.abs(source.astype(np.complex128)) ** 2
    previous = (
        max(float(energy[0]), power_floor)
        if initial_power is None
        else max(float(initial_power), power_floor)
    )
    if update_rate == 1.0:
        power = np.maximum(energy, power_floor)
        output[:] = source / np.sqrt(power)
        return output, float(power[-1])

    decay = 1.0 - float(update_rate)
    actual_block = _effective_block_size(decay, block_size)
    for start in range(0, source.size, actual_block):
        stop = min(start + actual_block, source.size)
        local_energy = energy[start:stop]
        exponent = np.arange(1, local_energy.size + 1, dtype=np.float64)
        decay_power = np.power(decay, exponent)
        power = decay_power * (
            previous
            + update_rate
            * np.cumsum(local_energy / decay_power, dtype=np.float64)
        )
        if np.any(power < power_floor):
            for index, value in enumerate(local_energy):
                previous = max(
                    decay * previous + update_rate * float(value),
                    power_floor,
                )
                power[index] = previous
        else:
            previous = float(power[-1])
        output[start:stop] = source[start:stop] / np.sqrt(power)
    return output, previous


def fixed_grid_features_numpy(
    samples: np.ndarray,
    spec: FixedGridSpec,
) -> np.ndarray:
    """Build all fixed-grid I/Q windows without a Python window loop."""
    source = np.asarray(samples, dtype=np.complex64).reshape(-1)
    required_end = (
        spec.first_window_start_sample
        + (spec.max_windows - 1) * spec.step_samples
        + spec.window_samples
    )
    if required_end > source.size:
        raise ValueError(
            f"input has {source.size} samples but fixed grid requires {required_end}"
        )
    windows = np.lib.stride_tricks.sliding_window_view(
        source, spec.window_samples
    )[spec.first_window_start_sample :: spec.step_samples][: spec.max_windows]
    features = np.empty(
        (spec.max_windows, 2 * spec.window_samples), dtype=np.float32
    )
    features[:, 0::2] = windows.real
    features[:, 1::2] = windows.imag
    return features


def require_cupy():
    try:
        import cupy as cp
    except Exception as exc:
        raise RuntimeError(
            "CuPy backend requested but CuPy is unavailable. Install a "
            "JetPack/CUDA-compatible CuPy build on the Orin."
        ) from exc
    return cp


def cupy_available() -> bool:
    try:
        cp = require_cupy()
        if cp.cuda.runtime.getDeviceCount() <= 0:
            return False
        probe = cp.arange(4, dtype=cp.float32)
        if float(cp.sum(probe).item()) != 6.0:
            return False
        cp.cuda.get_current_stream().synchronize()
    except Exception:
        return False
    return True


def pre_mf_cfo_filter_decimate_cupy(
    samples: np.ndarray | Any,
    srrc_taps: np.ndarray,
    input_sample_rate_hz: float,
    cfo_hz: float,
    decimation: int,
    *,
    initial_phase_rad: float = 0.0,
):
    """CuPy NCO, FIR, and fixed decimation with reference-compatible types."""
    if input_sample_rate_hz <= 0.0:
        raise ValueError("input_sample_rate_hz must be positive")
    if decimation <= 0 or decimation != int(decimation):
        raise ValueError("decimation must be a positive integer")
    cp = require_cupy()
    source = cp.asarray(samples, dtype=cp.complex64).reshape(-1)
    taps = cp.asarray(srrc_taps, dtype=cp.float64).reshape(-1)
    sample_index = cp.arange(source.size, dtype=cp.float64)
    phase = (
        float(initial_phase_rad)
        + 2.0 * cp.pi * float(cfo_hz) * sample_index / float(input_sample_rate_hz)
    )
    corrected = source * cp.exp(-1j * phase)
    matched = cp.convolve(corrected.astype(cp.complex128), taps, mode="full")
    return matched[:: int(decimation)].astype(cp.complex64)


def causal_power_agc_cupy(
    samples,
    update_rate: float,
    power_floor: float,
    *,
    initial_power: float | None = None,
    block_size: int = 16_384,
):
    """CuPy weighted-scan AGC; returns a device array and final scalar state."""
    if not 0.0 < update_rate <= 1.0:
        raise ValueError("update_rate must be in (0, 1]")
    if power_floor <= 0.0:
        raise ValueError("power_floor must be positive")
    cp = require_cupy()
    source = cp.asarray(samples, dtype=cp.complex64).reshape(-1)
    output = cp.empty(source.size, dtype=cp.complex64)
    if source.size == 0:
        return output, initial_power

    energy = cp.abs(source.astype(cp.complex128)) ** 2
    previous = (
        max(float(energy[0].item()), power_floor)
        if initial_power is None
        else max(float(initial_power), power_floor)
    )
    if update_rate == 1.0:
        power = cp.maximum(energy, power_floor)
        output[:] = source / cp.sqrt(power)
        return output, float(power[-1].item())

    decay = 1.0 - float(update_rate)
    actual_block = _effective_block_size(decay, block_size)
    for start in range(0, source.size, actual_block):
        stop = min(start + actual_block, source.size)
        local_energy = energy[start:stop]
        exponent = cp.arange(1, local_energy.size + 1, dtype=cp.float64)
        decay_power = cp.power(decay, exponent)
        power = decay_power * (
            previous + update_rate * cp.cumsum(local_energy / decay_power)
        )
        if bool(cp.any(power < power_floor).item()):
            # Silence is rare in the receiver waveform.  Keep exact floor
            # semantics through the verified CPU path instead of hiding a
            # different GPU state update rule.
            host_output, previous = causal_power_agc_numpy(
                cp.asnumpy(source[start:stop]),
                update_rate,
                power_floor,
                initial_power=previous,
                block_size=actual_block,
            )
            output[start:stop] = cp.asarray(host_output)
        else:
            previous = float(power[-1].item())
            output[start:stop] = source[start:stop] / cp.sqrt(power)
    return output, previous


def fixed_grid_features_cupy(samples, spec: FixedGridSpec):
    """Build fixed-grid I/Q features while retaining CUDA residency."""
    cp = require_cupy()
    source = cp.asarray(samples, dtype=cp.complex64).reshape(-1)
    required_end = (
        spec.first_window_start_sample
        + (spec.max_windows - 1) * spec.step_samples
        + spec.window_samples
    )
    if required_end > source.size:
        raise ValueError(
            f"input has {source.size} samples but fixed grid requires {required_end}"
        )
    windows = cp.lib.stride_tricks.sliding_window_view(
        source, spec.window_samples
    )[spec.first_window_start_sample :: spec.step_samples][: spec.max_windows]
    features = cp.empty(
        (spec.max_windows, 2 * spec.window_samples), dtype=cp.float32
    )
    features[:, 0::2] = windows.real
    features[:, 1::2] = windows.imag
    return features


def synchronize_cupy() -> None:
    require_cupy().cuda.get_current_stream().synchronize()
