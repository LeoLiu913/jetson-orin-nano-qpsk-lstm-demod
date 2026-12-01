"""Pack an arbitrary feature sequence into fixed-length stateless LSTM chunks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PackedFixedSequences:
    tensor: np.ndarray
    valid_lengths: np.ndarray
    original_length: int

    @property
    def sequence_length(self) -> int:
        return int(self.tensor.shape[1])

    @property
    def padded_symbols(self) -> int:
        return int(self.tensor.shape[0] * self.tensor.shape[1] - self.original_length)


def pack_fixed_sequences(
    features: np.ndarray,
    sequence_length: int,
    *,
    pad_value: float = 0.0,
) -> PackedFixedSequences:
    """Return ``[batch, sequence_length, feature_dim]`` plus a valid mask length."""
    source = np.asarray(features, dtype=np.float32)
    if source.ndim != 2 or source.shape[0] <= 0 or source.shape[1] <= 0:
        raise ValueError("features must be a non-empty [time, feature] matrix")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    batch = int(np.ceil(source.shape[0] / sequence_length))
    tensor = np.full(
        (batch, sequence_length, source.shape[1]),
        np.float32(pad_value),
        dtype=np.float32,
    )
    valid_lengths = np.empty(batch, dtype=np.int32)
    for index in range(batch):
        start = index * sequence_length
        stop = min(source.shape[0], start + sequence_length)
        valid = stop - start
        tensor[index, :valid] = source[start:stop]
        valid_lengths[index] = valid
    return PackedFixedSequences(
        tensor=np.ascontiguousarray(tensor),
        valid_lengths=valid_lengths,
        original_length=int(source.shape[0]),
    )


def unpack_fixed_sequences(
    values: np.ndarray,
    packed: PackedFixedSequences,
) -> np.ndarray:
    """Remove padding from a model output with matching batch/time axes."""
    source = np.asarray(values)
    if source.ndim < 2 or source.shape[:2] != packed.tensor.shape[:2]:
        raise ValueError(
            f"model output axes {source.shape[:2]} do not match "
            f"packed input {packed.tensor.shape[:2]}"
        )
    chunks = [source[i, : int(length)] for i, length in enumerate(packed.valid_lengths)]
    output = np.concatenate(chunks, axis=0)
    if output.shape[0] != packed.original_length:
        raise RuntimeError("unpacked output length changed")
    return output
