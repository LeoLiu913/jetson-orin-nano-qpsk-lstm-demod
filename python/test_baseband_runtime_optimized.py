#!/usr/bin/env python3
"""Correctness gates for accelerated baseband receiver kernels."""

from __future__ import annotations

import unittest
import sys
from pathlib import Path

import numpy as np


PYTHON_DIR = Path(__file__).resolve().parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from baseband_runtime import CausalPowerAgc
from baseband_runtime_optimized import (
    FixedGridSpec,
    causal_power_agc_numpy,
    cupy_available,
    fixed_grid_features_cupy,
    fixed_grid_features_numpy,
)
from benchmark_baseband_pipeline import infer, preprocess
from profile_baseband_pipeline import (
    DEFAULT_MODEL,
    DEFAULT_REPLAY,
    create_session,
    load_replay,
    run_frontend,
)


class AcceleratedAgcTest(unittest.TestCase):
    def test_vectorized_agc_matches_reference(self) -> None:
        rng = np.random.default_rng(20260806)
        samples = (
            rng.standard_normal(8192) + 1j * rng.standard_normal(8192)
        ).astype(np.complex64)
        for update_rate in (1.0 / 256.0, 0.05, 0.5, 1.0):
            with self.subTest(update_rate=update_rate):
                reference_agc = CausalPowerAgc(update_rate, 1e-8)
                reference = reference_agc.process(samples)
                accelerated, final_power = causal_power_agc_numpy(
                    samples, update_rate, 1e-8
                )
                self.assertLessEqual(
                    float(np.max(np.abs(accelerated - reference))), 2e-6
                )
                self.assertLessEqual(
                    abs(float(final_power) - float(reference_agc.power)), 1e-7
                )

    def test_floor_and_stream_state(self) -> None:
        samples = np.zeros(2048, dtype=np.complex64)
        reference_agc = CausalPowerAgc(1.0 / 256.0, 1e-8)
        reference = reference_agc.process(samples)
        accelerated, final_power = causal_power_agc_numpy(
            samples, 1.0 / 256.0, 1e-8
        )
        np.testing.assert_array_equal(accelerated, reference)
        self.assertEqual(final_power, 1e-8)

        rng = np.random.default_rng(7)
        stream = (
            rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
        ).astype(np.complex64)
        reference_agc.reset()
        reference_chunks = np.concatenate(
            (reference_agc.process(stream[:1000]), reference_agc.process(stream[1000:]))
        )
        first, state = causal_power_agc_numpy(stream[:1000], 1.0 / 256.0, 1e-8)
        second, state = causal_power_agc_numpy(
            stream[1000:], 1.0 / 256.0, 1e-8, initial_power=state
        )
        self.assertLessEqual(
            float(np.max(np.abs(np.concatenate((first, second)) - reference_chunks))),
            2e-6,
        )
        self.assertLessEqual(abs(float(state) - float(reference_agc.power)), 1e-7)


class AcceleratedWindowTest(unittest.TestCase):
    def test_fixed_grid_layout(self) -> None:
        samples = (
            np.arange(128, dtype=np.float32)
            + 1j * np.arange(1000, 1128, dtype=np.float32)
        ).astype(np.complex64)
        spec = FixedGridSpec(3, 24, 8, 10)
        features = fixed_grid_features_numpy(samples, spec)
        expected = np.empty((10, 48), dtype=np.float32)
        for index in range(10):
            start = 3 + 8 * index
            window = samples[start : start + 24]
            expected[index, 0::2] = window.real
            expected[index, 1::2] = window.imag
        np.testing.assert_array_equal(features, expected)

    @unittest.skipUnless(cupy_available(), "CuPy is unavailable")
    def test_cupy_fixed_grid_matches_numpy(self) -> None:
        import cupy as cp

        rng = np.random.default_rng(5)
        samples = (
            rng.standard_normal(256) + 1j * rng.standard_normal(256)
        ).astype(np.complex64)
        spec = FixedGridSpec(5, 24, 8, 20)
        expected = fixed_grid_features_numpy(samples, spec)
        actual = cp.asnumpy(fixed_grid_features_cupy(cp.asarray(samples), spec))
        np.testing.assert_array_equal(actual, expected)


@unittest.skipUnless(DEFAULT_REPLAY.is_file() and DEFAULT_MODEL.is_file(), "golden replay unavailable")
class ReplayParityTest(unittest.TestCase):
    def test_vectorized_receiver_preserves_matlab_decisions(self) -> None:
        replay = load_replay(DEFAULT_REPLAY, 0)
        reference = preprocess(replay["raw"], replay, "numpy-reference")
        accelerated = preprocess(replay["raw"], replay, "numpy-vectorized")
        self.assertLessEqual(
            float(np.max(np.abs(accelerated - reference))), 2e-6
        )
        self.assertLessEqual(
            float(np.max(np.abs(accelerated - replay["expected_features"]))),
            2e-6,
        )
        session = create_session(
            DEFAULT_MODEL,
            "CPUExecutionProvider",
            1,
            1,
            False,
            DEFAULT_MODEL.parent / "unused_profile",
        )
        prediction = infer(session, accelerated)
        self.assertEqual(
            int(np.count_nonzero(prediction != replay["expected_prediction"])), 0
        )

    @unittest.skipUnless(cupy_available(), "functional CuPy runtime unavailable")
    def test_cupy_frontend_preserves_matlab_features(self) -> None:
        import cupy as cp

        replay = load_replay(DEFAULT_REPLAY, 0)
        features, _ = run_frontend(replay, "cupy")
        actual = cp.asnumpy(features)
        self.assertLessEqual(
            float(np.max(np.abs(actual - replay["expected_features"]))), 2e-6
        )


if __name__ == "__main__":
    unittest.main()
