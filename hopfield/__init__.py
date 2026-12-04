"""Classical Hopfield network (Hopfield, 1982), implemented from scratch with NumPy."""

from .network import HopfieldNetwork, RecallResult
from .patterns import (
    flip_bits,
    hamming,
    random_patterns,
    to_binary,
    to_bipolar,
)

__all__ = [
    "HopfieldNetwork",
    "RecallResult",
    "flip_bits",
    "hamming",
    "random_patterns",
    "to_binary",
    "to_bipolar",
]
