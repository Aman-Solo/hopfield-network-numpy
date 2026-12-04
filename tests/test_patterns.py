import numpy as np

from hopfield import flip_bits, hamming, random_patterns, to_binary, to_bipolar


def test_hamming_example_from_phase_0():
    assert hamming([1, 0, 1, 1], [1, 1, 1, 0]) == 2


def test_bipolar_conversion_round_trip():
    v = np.array([1, 0, 1, 1])
    assert list(to_bipolar(v)) == [1, -1, 1, 1]
    assert list(to_binary(to_bipolar(v))) == list(v)


def test_flip_bits_changes_exactly_k_positions():
    rng = np.random.default_rng(0)
    p = random_patterns(1, 50, rng)[0]
    for k in (0, 1, 7, 50):
        assert hamming(p, flip_bits(p, k, rng)) == k


def test_flip_bits_does_not_modify_the_original():
    rng = np.random.default_rng(1)
    p = np.array([1, 0, 1, 1])
    flip_bits(p, 2, rng)
    assert list(p) == [1, 0, 1, 1]


def test_flip_bits_bipolar_stays_bipolar():
    rng = np.random.default_rng(2)
    p = random_patterns(1, 20, rng, low=-1)[0]
    q = flip_bits(p, 5, rng, low=-1)
    assert set(q) <= {-1, 1}
    assert hamming(p, q) == 5


def test_random_patterns_shape_and_values():
    rng = np.random.default_rng(3)
    P = random_patterns(6, 30, rng)
    assert P.shape == (6, 30)
    assert set(np.unique(P)) <= {0, 1}
