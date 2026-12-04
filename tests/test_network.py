"""Tests built from the hand calculations we did while studying the paper."""

import numpy as np

from hopfield import HopfieldNetwork, flip_bits, random_patterns

# The made-up 3-neuron network from Phase 2.
T3 = [[0, 2, -1],
      [2, 0, 3],
      [-1, 3, 0]]

# The one-pattern network from Phase 3: pattern [1, 0, 1, 1].
T_1011 = [[0, -1, 1, 1],
          [-1, 0, -1, -1],
          [1, -1, 0, 1],
          [1, -1, 1, 0]]


def make_1011():
    net = HopfieldNetwork(4)
    net.train([[1, 0, 1, 1]])
    return net


# ---------------------------------------------------------------- storing (Eq. 2)
def test_train_matches_hand_calculation_1011():
    assert np.array_equal(make_1011().T, T_1011)


def test_train_matches_hand_calculation_0110():
    net = HopfieldNetwork(4)
    net.train([[0, 1, 1, 0]])
    expected = [[0, -1, -1, 1],
                [-1, 0, 1, -1],
                [-1, 1, 0, -1],
                [1, -1, -1, 0]]
    assert np.array_equal(net.T, expected)


def test_weights_are_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(0)
    net = HopfieldNetwork(30)
    net.train(random_patterns(5, 30, rng))
    assert np.array_equal(net.T, net.T.T)
    assert np.all(np.diag(net.T) == 0)


def test_several_patterns_add_up():
    a = HopfieldNetwork(4)
    a.train([[1, 0, 1, 1], [0, 1, 1, 0]])
    b, c = HopfieldNetwork(4), HopfieldNetwork(4)
    b.train([[1, 0, 1, 1]])
    c.train([[0, 1, 1, 0]])
    assert np.array_equal(a.T, b.T + c.T)


# --------------------------------------------------------------- updating (Eq. 1)
def test_phase_2_run_by_hand():
    net = HopfieldNetwork(3)
    net.set_weights(T3)
    V = np.array([1, 0, 1])
    states = []
    for i in (0, 1, 2, 0):               # neurons 1, 2, 3, 1 in the paper's numbering
        V[i] = net.update_neuron(V, i)
        states.append(list(V))
    assert states == [[0, 0, 1], [0, 1, 1], [0, 1, 1], [1, 1, 1]]
    assert net.is_stable(V)


def test_phase_2_exercise_start_100():
    net = HopfieldNetwork(3)
    net.set_weights(T3)
    V = np.array([1, 0, 0])
    for i in (1, 2, 0):                  # neurons 2, 3, 1
        V[i] = net.update_neuron(V, i)
    assert list(V) == [1, 1, 1]


def test_inputs_from_phase_3_stability_table():
    net = make_1011()
    V = np.array([1, 0, 1, 1])
    assert [net.input_to(V, i) for i in range(4)] == [2, -3, 2, 2]


def test_tie_leaves_neuron_unchanged():
    net = HopfieldNetwork(3)                  # all weights are 0, so every input is a tie
    for v in ([0, 1, 0], [1, 1, 0], [0, 0, 0]):
        V = np.array(v)
        for i in range(3):
            assert net.update_neuron(V, i) == V[i]


def test_update_neuron_does_not_modify_state():
    net = make_1011()
    V = np.array([1, 0, 0, 0])
    net.update_neuron(V, 2)
    assert list(V) == [1, 0, 0, 0]


# ------------------------------------------------------------------ stability
def test_stored_pattern_is_stable():
    assert make_1011().is_stable(np.array([1, 0, 1, 1]))


def test_corrupted_pattern_is_not_stable():
    assert not make_1011().is_stable(np.array([1, 0, 0, 0]))


def test_stored_pattern_does_not_change_when_recalled():
    net = make_1011()
    result = net.recall([1, 0, 1, 1], np.random.default_rng(0))
    assert result.converged and result.sweeps == 0
    assert list(result.state) == [1, 0, 1, 1]


def test_all_zero_state_is_stable_in_binary_mode():
    # Every input is a tie, so nothing changes (the paper notes 0000... is always stable).
    assert make_1011().is_stable(np.zeros(4, dtype=int))


def test_repair_from_phase_3_by_hand():
    net = make_1011()
    V = np.array([1, 0, 0, 0])
    V[2] = net.update_neuron(V, 2)          # neuron 3 turns on
    assert list(V) == [1, 0, 1, 0]
    V[3] = net.update_neuron(V, 3)          # neuron 4 turns on
    assert list(V) == [1, 0, 1, 1]


def test_recall_repairs_corrupted_pattern_for_any_update_order():
    net = make_1011()
    for seed in range(20):
        result = net.recall([1, 0, 0, 0], np.random.default_rng(seed))
        assert result.converged
        assert list(result.state) == [1, 0, 1, 1]


def test_recall_returns_a_copy_of_the_input():
    net = make_1011()
    V0 = np.array([1, 0, 0, 0])
    net.recall(V0, np.random.default_rng(0))
    assert list(V0) == [1, 0, 0, 0]


def test_recall_rejects_invalid_states():
    net = make_1011()
    try:
        net.recall([1, 2, 0, 0], np.random.default_rng(0))
    except ValueError:
        return
    raise AssertionError("expected a ValueError")


# --------------------------------------------------------------- energy (Eq. 7, 8)
def test_energy_values_from_phase_2():
    net = HopfieldNetwork(3)
    net.set_weights(T3)
    energies = [net.energy(np.array(s)) for s in ([1, 0, 1], [0, 0, 1], [0, 1, 1], [1, 1, 1])]
    assert energies == [1, 0, -3, -4]


def test_energy_values_from_phase_4_exercise():
    net = make_1011()
    assert net.energy(np.array([1, 0, 0, 0])) == 0
    assert net.energy(np.array([1, 0, 1, 0])) == -1
    assert net.energy(np.array([1, 0, 1, 1])) == -3


def test_energy_change_formula_eq_8():
    # Delta E = - (change in V_i) * (input to neuron i), for every possible update.
    rng = np.random.default_rng(0)
    net = HopfieldNetwork(20)
    net.train(random_patterns(4, 20, rng))
    for _ in range(200):
        V = rng.integers(0, 2, size=20)
        i = int(rng.integers(20))
        new_V = V.copy()
        new_V[i] = net.update_neuron(V, i)
        predicted = -(new_V[i] - V[i]) * net.input_to(V, i)
        assert abs((net.energy(new_V) - net.energy(V)) - predicted) < 1e-9


def test_energy_never_increases_during_recall():
    # The key property of the paper: with symmetric T, every update lowers E or keeps it.
    for mode, low in (("binary", 0), ("bipolar", -1)):
        for seed in range(25):
            rng = np.random.default_rng(seed)
            net = HopfieldNetwork(40, mode=mode)
            net.train(random_patterns(6, 40, rng, low=low))
            V0 = rng.integers(0, 2, size=40)
            V0 = V0 if low == 0 else 2 * V0 - 1
            result = net.recall(V0, rng, record_energy=True)
            diffs = np.diff(result.energies)
            assert np.all(diffs <= 1e-9), f"energy rose in {mode} mode, seed {seed}"
            assert result.converged


def test_recall_always_stops_for_symmetric_weights():
    rng = np.random.default_rng(5)
    net = HopfieldNetwork(30)
    net.train(random_patterns(10, 30, rng))
    for _ in range(30):
        V0 = rng.integers(0, 2, size=30)
        assert net.recall(V0, rng, max_sweeps=500).converged


# ----------------------------------------------------------------- recall quality
def test_recall_fixes_a_few_flipped_bits_with_one_memory():
    rng = np.random.default_rng(7)
    N = 50
    for mode, low in (("binary", 0), ("bipolar", -1)):
        net = HopfieldNetwork(N, mode=mode)
        memory = random_patterns(1, N, rng, low=low)
        net.train(memory)
        noisy = flip_bits(memory[0], 8, rng, low=low)
        result = net.recall(noisy, rng)
        assert np.array_equal(result.state, memory[0])


def test_bipolar_mirror_of_a_memory_is_stable():
    # In -1/+1 form the mirror image gives exactly the same T, so it is stable too.
    rng = np.random.default_rng(8)
    net = HopfieldNetwork(40, mode="bipolar")
    memories = random_patterns(3, 40, rng, low=-1)
    net.train(memories)
    for m in memories:
        assert net.is_stable(m)
        assert net.is_stable(-m)


def test_bipolar_mode_rejects_binary_states():
    net = HopfieldNetwork(4, mode="bipolar")
    try:
        net.train([[1, 0, 1, 1]])
    except ValueError:
        return
    raise AssertionError("expected a ValueError")
