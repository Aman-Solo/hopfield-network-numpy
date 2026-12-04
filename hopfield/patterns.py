"""Small helpers for creating and comparing patterns (lists of neuron states).

The paper uses neurons with states 0 ("not firing") and 1 ("firing").
Several helpers also support the equivalent -1/+1 form through the `low`
argument (low=0 -> states are {0, 1}, low=-1 -> states are {-1, +1}).
"""

import numpy as np


def to_bipolar(v):
    """Convert 0/1 states to -1/+1 states: the "2V - 1" trick from Eq. 2."""
    return 2 * np.asarray(v) - 1


def to_binary(mu):
    """Convert -1/+1 states back to 0/1 states."""
    return (np.asarray(mu) + 1) // 2


def random_patterns(n, N, rng, low=0):
    """Return an (n, N) array of n random patterns, each with N neurons.

    Every neuron is "on" (1) or "off" (`low`) with probability 1/2, which is
    how the paper generates its random memories.
    """
    bits = rng.integers(0, 2, size=(n, N))
    return bits if low == 0 else 2 * bits - 1


def flip_bits(pattern, k, rng, low=0):
    """Return a copy of `pattern` with exactly k randomly chosen neurons flipped."""
    out = np.array(pattern, copy=True)
    if k > out.size:
        raise ValueError("cannot flip more bits than the pattern has")
    idx = rng.choice(out.size, size=k, replace=False)
    # 0 <-> 1 when low == 0, and -1 <-> +1 when low == -1
    out[idx] = (1 + low) - out[idx]
    return out


def hamming(a, b):
    """Hamming distance: the number of positions where a and b differ."""
    return int(np.sum(np.asarray(a) != np.asarray(b)))
