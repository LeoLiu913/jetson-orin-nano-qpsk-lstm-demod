"""Stateful preprocessing for the 8-sps complex-baseband LSTM receiver.

The input contract is deliberately narrow:
  CFO corrected -> SRRC matched filter -> fixed decimation to 8 sps
  -> causal running-power AGC -> three-symbol fixed-grid I/Q windows.

Timing recovery must not precede this module.  A frame detector supplies the
fixed-grid origin; TO/SFO remain in the windows for the neural demodulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


@dataclass(frozen=True)
class CfoEstimate:
    """Fourth-power CFO estimate and diagnostics in physical units."""

    frequency_hz: float
    quality_db: float
    input_sample_offset: int
    input_sample_count: int
    bin_resolution_hz: float


def estimate_qpsk_cfo_fourth_power(
    samples: np.ndarray,
    sample_rate_hz: float,
    max_abs_cfo_hz: float,
    *,
    max_samples: int = 131_072,
    nfft_oversample: int = 8,
    max_nfft: int = 1 << 22,
    amplitude_floor_ratio: float = 0.08,
) -> CfoEstimate:
    """Estimate QPSK CFO without timing recovery, matching the MATLAB rule.

    The fourth power removes ideal QPSK data phase.  This function operates
    directly on the post-MF 8-sps stream, so it does not require Blind Symbol
    Sync and is suitable for the current FPGA->Orin handoff.
    """
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    if not 0.0 < max_abs_cfo_hz < sample_rate_hz / 8.0:
        raise ValueError("max_abs_cfo_hz must be in (0, sample_rate_hz/8)")
    if max_samples < 32 or nfft_oversample <= 0 or max_nfft < 32:
        raise ValueError("invalid fourth-power estimator configuration")

    source = np.asarray(samples, dtype=np.complex128).reshape(-1)
    source = source[np.isfinite(source.real) & np.isfinite(source.imag)]
    if source.size < 32:
        raise ValueError("at least 32 finite complex samples are required")

    if source.size > max_samples:
        first = (source.size - max_samples) // 2
        source = source[first : first + max_samples]
    else:
        first = 0

    centered = source - np.mean(source)
    rms_amplitude = float(np.sqrt(np.mean(np.abs(centered) ** 2)))
    amplitude_floor = max(amplitude_floor_ratio * rms_amplitude, np.finfo(np.float64).eps)
    amplitude = np.abs(centered)
    z = centered**4 / np.maximum(amplitude**3, amplitude_floor**3)

    count = z.size
    window = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(count) / (count - 1))
    requested_nfft = count * nfft_oversample
    nfft = 1 << int(np.ceil(np.log2(requested_nfft)))
    nfft = min(nfft, max_nfft)
    nfft = max(nfft, 1 << int(np.ceil(np.log2(count))))

    spectrum = np.fft.fftshift(np.fft.fft(z * window, nfft))
    power = np.abs(spectrum) ** 2
    fourth_power_frequency = np.arange(-nfft // 2, nfft // 2, dtype=np.float64) * (sample_rate_hz / nfft)
    search_indices = np.flatnonzero(np.abs(fourth_power_frequency) <= 4.0 * max_abs_cfo_hz)
    if search_indices.size == 0:
        raise ValueError("fourth-power CFO search range is empty")

    local_power = power[search_indices]
    peak_index = int(search_indices[int(np.argmax(local_power))])
    offset = _parabolic_bin_offset(power, peak_index)
    fourth_power_hz = fourth_power_frequency[peak_index] + offset * (sample_rate_hz / nfft)
    peak_power = float(power[peak_index])
    noise_floor = float(np.median(local_power))
    quality_db = 10.0 * np.log10(max(peak_power, np.finfo(np.float64).tiny) / max(noise_floor, np.finfo(np.float64).tiny))

    return CfoEstimate(
        frequency_hz=float(fourth_power_hz / 4.0),
        quality_db=float(quality_db),
        input_sample_offset=first,
        input_sample_count=count,
        bin_resolution_hz=float(sample_rate_hz / (4.0 * nfft)),
    )


def correct_cfo_nco(
    samples: np.ndarray,
    sample_rate_hz: float,
    cfo_hz: float,
    *,
    initial_phase_rad: float = 0.0,
    start_sample_index: int = 0,
) -> np.ndarray:
    """Apply a complex CFO NCO to a contiguous sample-rate stream."""
    if sample_rate_hz <= 0.0:
        raise ValueError("sample_rate_hz must be positive")
    source = np.asarray(samples, dtype=np.complex64).reshape(-1)
    sample_index = start_sample_index + np.arange(source.size, dtype=np.float64)
    phase = initial_phase_rad + 2.0 * np.pi * float(cfo_hz) * sample_index / sample_rate_hz
    return (source * np.exp(-1j * phase)).astype(np.complex64)


def correct_post_mf_cfo(
    samples: np.ndarray,
    sample_rate_hz: float,
    cfo_hz: float,
    matched_filter_group_delay_samples: float,
    *,
    initial_phase_rad: float = 0.0,
    start_sample_index: int = 0,
) -> np.ndarray:
    """Correct post-MF CFO and its known symmetric-FIR phase term.

    For a symmetric matched filter, applying the NCO after filtering leaves
    ``exp(-j*2*pi*f_cfo*group_delay/Fs)``.  The final scalar restores the
    phase reference expected by the model trained with pre-MF correction.
    """
    corrected = correct_cfo_nco(
        samples,
        sample_rate_hz,
        cfo_hz,
        initial_phase_rad=initial_phase_rad,
        start_sample_index=start_sample_index,
    )
    delay_phase = 2.0 * np.pi * float(cfo_hz) * float(matched_filter_group_delay_samples) / sample_rate_hz
    return (corrected * np.exp(1j * delay_phase)).astype(np.complex64)


def pre_mf_cfo_filter_decimate(
    samples: np.ndarray,
    srrc_taps: np.ndarray,
    input_sample_rate_hz: float,
    cfo_hz: float,
    decimation: int,
    *,
    initial_phase_rad: float = 0.0,
) -> np.ndarray:
    """Run the simulation-equivalent raw-I/Q front end.

    This is the Orin-only validation path: NCO correction precedes the RX
    SRRC matched filter, and fixed decimation retains sample index zero.  The
    live ZedBoard split remains separately validated at the post-MF boundary.
    """
    if decimation <= 0 or decimation != int(decimation):
        raise ValueError("decimation must be a positive integer")
    taps = np.asarray(srrc_taps, dtype=np.float64).reshape(-1)
    if taps.size == 0 or np.any(~np.isfinite(taps)):
        raise ValueError("srrc_taps must be a finite, non-empty vector")
    corrected = correct_cfo_nco(
        samples,
        input_sample_rate_hz,
        cfo_hz,
        initial_phase_rad=initial_phase_rad,
    )
    matched = np.convolve(
        np.asarray(corrected, dtype=np.complex128), taps, mode="full"
    )
    return np.asarray(matched[:: int(decimation)], dtype=np.complex64)


def _parabolic_bin_offset(power: np.ndarray, index: int) -> float:
    if index <= 0 or index >= power.size - 1:
        return 0.0
    y1 = np.log(max(float(power[index - 1]), np.finfo(np.float64).tiny))
    y2 = np.log(max(float(power[index]), np.finfo(np.float64).tiny))
    y3 = np.log(max(float(power[index + 1]), np.finfo(np.float64).tiny))
    denominator = y1 - 2.0 * y2 + y3
    if abs(denominator) <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.clip(0.5 * (y1 - y3) / denominator, -0.5, 0.5))


def unpack_post_mf_iq16(words: np.ndarray) -> np.ndarray:
    """Decode FPGA words encoded as ``uint32={I int16, Q int16}``."""
    packed = np.asarray(words, dtype=np.uint32).reshape(-1)
    i = ((packed >> 16) & 0xFFFF).astype(np.uint16).view(np.int16)
    q = (packed & 0xFFFF).astype(np.uint16).view(np.int16)
    return i.astype(np.float32) + 1j * q.astype(np.float32)


class CausalPowerAgc:
    """MATLAB-identical running-power normalization with retained state."""

    def __init__(self, update_rate: float, power_floor: float) -> None:
        if not 0.0 < update_rate <= 1.0:
            raise ValueError("update_rate must be in (0, 1]")
        if power_floor <= 0.0:
            raise ValueError("power_floor must be positive")
        self.update_rate = float(update_rate)
        self.power_floor = float(power_floor)
        self.power: float | None = None

    def reset(self) -> None:
        self.power = None

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Normalize a contiguous complex chunk without resetting state."""
        incoming = np.asarray(samples, dtype=np.complex64).reshape(-1)
        normalized = np.empty(incoming.size, dtype=np.complex64)
        if incoming.size == 0:
            return normalized

        if self.power is None:
            self.power = max(float(np.abs(incoming[0]) ** 2), self.power_floor)

        power = self.power
        for index, sample in enumerate(incoming):
            power = (1.0 - self.update_rate) * power + self.update_rate * float(np.abs(sample) ** 2)
            power = max(power, self.power_floor)
            normalized[index] = sample / np.sqrt(power)
        self.power = power
        return normalized


def iq_interleaved(window: np.ndarray) -> np.ndarray:
    """Return one ``[I0,Q0,I1,Q1,...]`` float32 LSTM feature vector."""
    samples = np.asarray(window, dtype=np.complex64).reshape(-1)
    features = np.empty(2 * samples.size, dtype=np.float32)
    features[0::2] = samples.real
    features[1::2] = samples.imag
    return features


@dataclass(frozen=True)
class FixedGridWindowConfig:
    """Frame-local window geometry supplied by the deployment metadata."""

    first_window_start_sample: int
    window_samples: int
    step_samples: int
    max_windows: int | None = None

    def __post_init__(self) -> None:
        if self.first_window_start_sample < 0:
            raise ValueError("first_window_start_sample must be non-negative")
        if self.window_samples <= 0 or self.step_samples <= 0:
            raise ValueError("window_samples and step_samples must be positive")
        if self.max_windows is not None and self.max_windows <= 0:
            raise ValueError("max_windows must be positive when supplied")


class FixedGridFeatureAssembler:
    """Assemble LSTM features identically for one-shot or arbitrary chunks.

    ``stream_start_sample`` is the absolute sample index of the first chunk.
    In live use it is normally zero at the start of the CFO-corrected,
    post-MF frame.  The frame detector determines the corresponding
    ``first_window_start_sample``; no adaptive symbol synchronizer is used.
    """

    def __init__(self, config: FixedGridWindowConfig, stream_start_sample: int = 0) -> None:
        self.config = config
        self._buffer = np.empty(0, dtype=np.complex64)
        self._buffer_start = int(stream_start_sample)
        self._next_window_start = config.first_window_start_sample
        self._emitted_windows = 0

    @property
    def next_window_start_sample(self) -> int:
        return self._next_window_start

    def append(self, samples: np.ndarray) -> np.ndarray:
        """Append contiguous post-AGC samples and return completed features.

        Output is ``[num_windows, feature_dim]`` and may have zero rows.
        """
        incoming = np.asarray(samples, dtype=np.complex64).reshape(-1)
        if incoming.size:
            self._buffer = np.concatenate((self._buffer, incoming))

        complete_until = self._buffer_start + self._buffer.size
        output: list[np.ndarray] = []
        while (
            self._next_window_start + self.config.window_samples <= complete_until
            and (self.config.max_windows is None or self._emitted_windows < self.config.max_windows)
        ):
            relative_start = self._next_window_start - self._buffer_start
            if relative_start < 0:
                raise RuntimeError("Input stream began after the requested first window.")
            window = self._buffer[relative_start : relative_start + self.config.window_samples]
            output.append(iq_interleaved(window))
            self._next_window_start += self.config.step_samples
            self._emitted_windows += 1

        # No future window needs samples older than its own first sample.
        # At frame start, ``next_window_start`` can lie beyond the samples
        # received so far.  Only discard samples actually present in the
        # buffer; otherwise small DMA chunks would skip the required prefix.
        discard_count = min(
            self._buffer.size,
            max(0, self._next_window_start - self._buffer_start),
        )
        if discard_count:
            self._buffer = self._buffer[discard_count:]
            self._buffer_start += discard_count

        if self.config.max_windows is not None and self._emitted_windows == self.config.max_windows:
            # This frame is complete; do not retain its trailing guard samples.
            self._buffer = np.empty(0, dtype=np.complex64)
            self._buffer_start = complete_until

        feature_dim = 2 * self.config.window_samples
        if not output:
            return np.empty((0, feature_dim), dtype=np.float32)
        return np.stack(output, axis=0).astype(np.float32, copy=False)


def process_chunks(
    samples: np.ndarray,
    chunk_sizes: Iterable[int],
    agc: CausalPowerAgc,
    assembler: FixedGridFeatureAssembler,
) -> np.ndarray:
    """Reference helper used by verification and future DMA replay tools."""
    source = np.asarray(samples, dtype=np.complex64).reshape(-1)
    feature_chunks: list[np.ndarray] = []
    offset = 0
    for requested_size in chunk_sizes:
        if offset >= source.size:
            break
        size = int(requested_size)
        if size <= 0:
            raise ValueError("chunk sizes must be positive")
        chunk = source[offset : offset + size]
        offset += chunk.size
        features = assembler.append(agc.process(chunk))
        if features.size:
            feature_chunks.append(features)
    if offset != source.size:
        features = assembler.append(agc.process(source[offset:]))
        if features.size:
            feature_chunks.append(features)

    feature_dim = 2 * assembler.config.window_samples
    if not feature_chunks:
        return np.empty((0, feature_dim), dtype=np.float32)
    return np.concatenate(feature_chunks, axis=0)
