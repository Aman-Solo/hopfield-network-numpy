"""The Hopfield network of the 1982 paper.

Equation numbers in the comments refer to Hopfield (1982), PNAS 79, 2554-2558.
"""

from dataclasses import dataclass, field

import numpy as np

from .patterns import to_bipolar


@dataclass
class RecallResult:
    """What `HopfieldNetwork.recall` returns."""

    state: np.ndarray          # the final state of the network
    converged: bool            # True if the final state is stable
    sweeps: int                # number of sweeps (N random updates each) performed
    energies: list = field(default_factory=list)  # energy after each update (if recorded)


class HopfieldNetwork:
    """N on/off neurons connected by symmetric weights T[i, j].

    mode="binary"  : neuron states are 0 or 1 (the paper's main model).
    mode="bipolar" : neuron states are -1 or +1 (the paper mentions this as an
                     equivalent form that stores about twice as much).

    threshold is U_i from Eq. 1, the same number for every neuron
    (the paper uses 0 unless stated otherwise).
    """

    def __init__(self, N, mode="binary", threshold=0.0):
        if mode not in ("binary", "bipolar"):
            raise ValueError("mode must be 'binary' or 'bipolar'")
        self.N = N
        self.mode = mode
        self.low = 0 if mode == "binary" else -1   # the value of an "off" neuron
        self.threshold = threshold
        self.T = np.zeros((N, N))                  # no memories stored yet

    # ------------------------------------------------------------------ storing
    def train(self, patterns):
        """Store memories with the Hebbian rule of Eq. 2.

        T_ij = sum over stored patterns s of (2*V_i^s - 1) * (2*V_j^s - 1), T_ii = 0.
        `patterns` has one pattern per row, using this network's state values.
        """
        patterns = np.atleast_2d(patterns)
        self._check_states(patterns)
        mu = to_bipolar(patterns) if self.mode == "binary" else patterns  # the 2V - 1 trick
        T = mu.T @ mu                      # sum of outer products: one per stored pattern
        np.fill_diagonal(T, 0)             # no neuron connects to itself
        self.T = T.astype(float)

    def set_weights(self, T):
        """Use a given weight matrix directly (for hand examples and experiments)."""
        T = np.array(T, dtype=float)
        if T.shape != (self.N, self.N):
            raise ValueError("T must have shape (N, N)")
        self.T = T

    # ----------------------------------------------------------------- updating
    def input_to(self, V, i):
        """Total input to neuron i: sum over j of T_ij * V_j (Eq. 5)."""
        return float(self.T[i] @ V)

    def update_neuron(self, V, i):
        """The new value of neuron i by the rule of Eq. 1 (V itself is not changed).

        Input above the threshold -> on, below -> off. The paper does not say what
        happens when the input equals the threshold exactly, so we leave the neuron
        unchanged.
        """
        h = self.input_to(V, i)
        if h > self.threshold:
            return 1
        if h < self.threshold:
            return self.low
        return V[i]

    def is_stable(self, V):
        """True if no neuron would change its state, i.e. V is a local minimum."""
        h = self.T @ V
        wanted = np.where(h > self.threshold, 1,
                          np.where(h < self.threshold, self.low, V))
        return bool(np.array_equal(wanted, V))

    # ------------------------------------------------------------------- energy
    def energy(self, V):
        """E = -1/2 * sum_{i != j} T_ij V_i V_j (Eq. 7), plus threshold * sum(V).

        The threshold term is 0 in the paper's default (U = 0). T has a zero
        diagonal, so the i != j condition is automatic.
        """
        V = np.asarray(V)
        return float(-0.5 * V @ self.T @ V + self.threshold * V.sum())

    # ------------------------------------------------------------------- recall
    def recall(self, V0, rng, max_sweeps=100, record_energy=False):
        """Run asynchronous updates from V0 until the state is stable.

        One sweep = N updates, each on a randomly chosen neuron (the paper's
        asynchronous dynamics). Before every sweep we check the whole network for
        stability, because random picks could otherwise miss a neuron that wants
        to change.
        """
        V = np.array(V0, dtype=int, copy=True)
        self._check_states(V)
        energies = [self.energy(V)] if record_energy else []

        for sweep in range(max_sweeps):
            if self.is_stable(V):
                return RecallResult(V, True, sweep, energies)
            for _ in range(self.N):
                i = rng.integers(self.N)
                V[i] = self.update_neuron(V, i)
                if record_energy:
                    energies.append(self.energy(V))

        return RecallResult(V, self.is_stable(V), max_sweeps, energies)

    # ------------------------------------------------------------------ helpers
    def _check_states(self, states):
        allowed = np.isin(np.asarray(states), (self.low, 1))
        if not allowed.all():
            raise ValueError(f"states must be {self.low} or 1 in {self.mode} mode")
