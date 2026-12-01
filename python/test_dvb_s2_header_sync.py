"""Unit tests for the fixed-grid DVB-S2 PL-header synchronizer."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dvb_s2_header_sync import (  # noqa: E402
    detect_pl_header,
    dvb_s2_pl_header_symbols,
    first_lstm_window_for_payload,
    load_q17_srrc_coefficients,
    make_pl_header_template,
)
from deployment_paths import default_srrc_q17_vector  # noqa: E402


Q17_VECTOR = default_srrc_q17_vector()


class PlHeaderSyncTest(unittest.TestCase):
    def test_legacy_matlab_symbol_prefix(self) -> None:
        symbols = dvb_s2_pl_header_symbols(modcod=1, short_frame=True, pilots=False)
        expected = np.asarray(
            [
                (1 + 1j) / np.sqrt(2),
                (1 - 1j) / np.sqrt(2),
                (-1 - 1j) / np.sqrt(2),
                (-1 + 1j) / np.sqrt(2),
                (1 + 1j) / np.sqrt(2),
                (-1 + 1j) / np.sqrt(2),
            ],
            dtype=np.complex64,
        )
        self.assertEqual(symbols.size, 90)
        np.testing.assert_allclose(symbols[: expected.size], expected, rtol=0.0, atol=1e-7)

    def test_fixed_grid_peak_phase_and_window_origin(self) -> None:
        if not Q17_VECTOR.exists():
            self.skipTest("Q17 SRRC vector unavailable")
        coefficients = load_q17_srrc_coefficients(Q17_VECTOR)
        self.assertEqual(coefficients.size, 129)
        template, offset = make_pl_header_template(coefficients)
        self.assertEqual(template.size, 26 * 8)
        self.assertEqual(offset, 60)

        header_start = 137
        phase = 0.73
        signal = np.zeros(header_start + offset, dtype=np.complex64)
        signal = np.concatenate(
            (signal, template * np.exp(1j * phase), np.zeros(300, dtype=np.complex64))
        )
        result = detect_pl_header(signal, template, offset)
        self.assertEqual(result.header_start_sample, header_start)
        self.assertAlmostEqual(result.phase_rad, phase, places=5)
        self.assertGreater(result.normalized_metric, 0.999)

        first_window = first_lstm_window_for_payload(
            result.header_start_sample,
            header_symbols=90,
            payload_symbol_offset=2,
            samples_per_symbol=8,
            total_matched_filter_delay_samples=64,
            decision_latency_symbols=1,
        )
        self.assertEqual(first_window, header_start + 788)


if __name__ == "__main__":
    unittest.main()
