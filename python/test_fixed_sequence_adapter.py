from __future__ import annotations

import unittest

import numpy as np

from fixed_sequence_adapter import pack_fixed_sequences, unpack_fixed_sequences


class FixedSequenceAdapterTest(unittest.TestCase):
    def test_8100_qpsk_payload_decisions(self) -> None:
        source = np.arange(8098 * 48, dtype=np.float32).reshape(8098, 48)
        packed = pack_fixed_sequences(source, 510)
        self.assertEqual(packed.tensor.shape, (16, 510, 48))
        self.assertEqual(packed.valid_lengths.tolist(), [510] * 15 + [448])
        self.assertEqual(packed.padded_symbols, 62)
        restored = unpack_fixed_sequences(packed.tensor, packed)
        np.testing.assert_array_equal(restored, source)

    def test_exact_length(self) -> None:
        source = np.ones((510, 48), dtype=np.float32)
        packed = pack_fixed_sequences(source, 510)
        self.assertEqual(packed.tensor.shape, (1, 510, 48))
        self.assertEqual(packed.padded_symbols, 0)


if __name__ == "__main__":
    unittest.main()
