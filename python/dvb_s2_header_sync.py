"""Fixed-grid DVB-S2 PL-header synchronization for the neural RX path.

This module deliberately does *not* perform symbol-timing recovery.  It
correlates a known PL-header waveform on the existing 8-sps sample grid and
returns only a frame origin plus a constant carrier phase estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


SOF_BITS = np.array([int(bit) for bit in f"{0x18D2E82:026b}"], dtype=np.uint8)
PLS_SCRAMBLE_BITS = np.array([int(bit) for bit in f"{0x719D83C9:032b}{0x53422DFA:032b}"], dtype=np.uint8)


@dataclass(frozen=True)
class PlHeaderSync:
    """Peak result expressed in post-MF, model-rate sample coordinates."""

    header_start_sample: int
    phase_rad: float
    normalized_metric: float
    correlation_magnitude: float
    template_start_offset_samples: int


def dvb_s2_pl_header_symbols(modcod: int = 1, short_frame: bool = True, pilots: bool = False) -> np.ndarray:
    """Generate the 90-symbol DVB-S2 PL header used by the legacy TX."""
    if not 0 <= modcod <= 31:
        raise ValueError("modcod must be between 0 and 31")
    modcod_bits = np.array([int(bit) for bit in f"{modcod:05b}"], dtype=np.uint8)
    pls_data = np.concatenate((modcod_bits, [int(short_frame), int(pilots)])).astype(np.uint8)
    generator = np.vstack(
        (
            np.tile([0, 1], 16),
            np.tile([0, 0, 1, 1], 8),
            np.tile([0, 0, 0, 0, 1, 1, 1, 1], 4),
            np.tile([0] * 8 + [1] * 8, 2),
            np.array([0] * 16 + [1] * 16, dtype=np.uint8),
            np.ones(32, dtype=np.uint8),
        )
    ).astype(np.uint8)
    first_half = np.mod(pls_data[:6] @ generator, 2).astype(np.uint8)
    pls_code = np.concatenate((first_half, np.mod(first_half + pls_data[6], 2))).astype(np.uint8)
    header_bits = np.concatenate((SOF_BITS, np.mod(pls_code + PLS_SCRAMBLE_BITS, 2))).astype(np.uint8)

    even_lut = np.asarray([(1 + 1j) / np.sqrt(2), (-1 - 1j) / np.sqrt(2)], dtype=np.complex64)
    odd_lut = np.asarray([(-1 + 1j) / np.sqrt(2), (1 - 1j) / np.sqrt(2)], dtype=np.complex64)
    symbols = np.empty(header_bits.size, dtype=np.complex64)
    symbols[0::2] = even_lut[header_bits[0::2]]
    symbols[1::2] = odd_lut[header_bits[1::2]]
    return symbols


def load_quantized_srrc_coefficients(path: str | Path, fractional_bits: int) -> np.ndarray:
    """Load integer SRRC coefficients used by the FPGA FIR Compiler."""
    text = Path(path).read_text(encoding="ascii")
    values = np.fromstring(text.replace("\n", ","), sep=",", dtype=np.float64)
    # The .txt file is a plain comma-separated vector.  Give a clear error if
    # a Vivado .coe file was supplied by mistake.
    if values.size == 0:
        raise ValueError(f"No comma-separated coefficients found in {path}")
    return values / float(1 << fractional_bits)


def load_q17_srrc_coefficients(path: str | Path, fractional_bits: int = 17) -> np.ndarray:
    """Backward-compatible Q17 coefficient loader."""
    return load_quantized_srrc_coefficients(path, fractional_bits)


def make_pl_header_template(
    coefficients: np.ndarray,
    *,
    input_sps: int = 16,
    decimation: int = 2,
    modcod: int = 1,
    short_frame: bool = True,
    pilots: bool = False,
    match_symbols: int = 26,
) -> tuple[np.ndarray, int]:
    """Build a central 8-sps PL-header template and its frame-start offset.

    The 26-symbol span matches the legacy receiver's header correlation
    length.  It is taken from the steady central part of the double-SRRC
    response, avoiding an unknown payload contribution at the header tail.
    """
    h = np.asarray(coefficients, dtype=np.float64).reshape(-1)
    if h.size % 2 != 1 or input_sps <= 0 or decimation <= 0:
        raise ValueError("SRRC length must be odd and rates must be positive")
    output_sps = input_sps // decimation
    if input_sps % decimation != 0:
        raise ValueError("input_sps must divide by decimation")
    header = dvb_s2_pl_header_symbols(modcod, short_frame, pilots)
    if not 1 <= match_symbols <= header.size:
        raise ValueError("match_symbols must be between 1 and the 90-symbol header length")

    upsampled = np.zeros((header.size - 1) * input_sps + 1, dtype=np.complex128)
    upsampled[::input_sps] = header
    matched = np.convolve(np.convolve(upsampled, h), h)[::decimation]

    single_filter_delay = (h.size - 1) // 2
    total_model_delay = (2 * single_filter_delay) // decimation
    template_start = total_model_delay - output_sps // 2
    template_length = match_symbols * output_sps
    template = matched[template_start : template_start + template_length]
    if template.size != template_length:
        raise RuntimeError("PL-header template unexpectedly extends past its waveform")
    return template.astype(np.complex64), int(template_start)


def detect_pl_header(samples: np.ndarray, template: np.ndarray, template_start_offset_samples: int) -> PlHeaderSync:
    """Locate the fixed-grid PL header and estimate its constant carrier phase."""
    signal = np.asarray(samples, dtype=np.complex64).reshape(-1)
    reference = np.asarray(template, dtype=np.complex64).reshape(-1)
    if signal.size < reference.size:
        raise ValueError("Capture is shorter than the PL-header template")

    correlation = np.convolve(signal, np.conj(reference[::-1]), mode="valid")
    window_energy = np.convolve(np.abs(signal) ** 2, np.ones(reference.size, dtype=np.float32), mode="valid")
    reference_energy = float(np.sum(np.abs(reference) ** 2))
    normalized_metric = np.abs(correlation) ** 2 / np.maximum(window_energy * reference_energy, np.finfo(np.float32).tiny)
    peak = int(np.argmax(normalized_metric))
    return PlHeaderSync(
        header_start_sample=int(peak - template_start_offset_samples),
        phase_rad=float(np.angle(correlation[peak])),
        normalized_metric=float(normalized_metric[peak]),
        correlation_magnitude=float(np.abs(correlation[peak])),
        template_start_offset_samples=int(template_start_offset_samples),
    )


def first_lstm_window_for_payload(
    header_start_sample: int,
    *,
    header_symbols: int,
    payload_symbol_offset: int,
    samples_per_symbol: int,
    total_matched_filter_delay_samples: int,
    window_k: int = 1,
    decision_latency_symbols: int = 1,
) -> int:
    """Map the PL-header origin to the first v3 LSTM feature window."""
    target_symbol = header_symbols + payload_symbol_offset
    first_window_symbol = target_symbol - 2 * window_k + decision_latency_symbols
    nominal_block_start = total_matched_filter_delay_samples - samples_per_symbol // 2
    return int(header_start_sample + nominal_block_start + first_window_symbol * samples_per_symbol)
