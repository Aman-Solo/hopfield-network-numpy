# Classical Hopfield network from scratch (NumPy)

An implementation of the network in J. J. Hopfield, *Neural networks and physical
systems with emergent collective computational abilities*, PNAS 79 (1982) 2554-2558,
plus experiments that try to reproduce the paper's simulations.
Only NumPy is used for the model (matplotlib for plots, pytest for tests).

## Layout

```
hopfield/
  patterns.py      helpers: random patterns, flipping bits, Hamming distance, 0/1 <-> -1/+1
  network.py       HopfieldNetwork: train (Eq. 2), update_neuron (Eq. 1), energy (Eq. 7), recall
  experiments.py   the paper's simulations; run with  python -m hopfield.experiments
tests/             pytest tests (many use the hand calculations from our study notes)
plots/             figures written by the experiments
results.md         numbers written by the experiments
```

## Run it

```
pip install -r requirements.txt
pytest                              # 31 tests
python -m hopfield.experiments      # about 30 seconds, writes results.md and plots/
```

```python
import numpy as np
from hopfield import HopfieldNetwork

net = HopfieldNetwork(4)
net.train([[1, 0, 1, 1]])
result = net.recall([1, 0, 0, 0], np.random.default_rng(0), record_energy=True)
result.state      # array([1, 0, 1, 1])
result.energies   # [0.0, -1.0, -3.0, ...]  never goes up
```

## Design decisions

| Decision | Choice |
|---|---|
| Neuron states | 0/1 (`mode="binary"`, the paper's main model); -1/+1 also available (`mode="bipolar"`) |
| Weights | Eq. 2: T = sum over patterns of (2V-1)(2V-1)^T, diagonal set to 0, so T is symmetric |
| Threshold | 0 (the paper's default), the same for every neuron |
| Update | asynchronous: one randomly chosen neuron at a time; one sweep = N updates |
| Tie (input exactly equals the threshold) | the paper does not say, so the neuron is left unchanged |
| Stopping | before each sweep, check the whole network for stability (random picks could miss a neuron); stop at a stable state or after `max_sweeps` |
| Randomness | every experiment takes a seeded `numpy.random.Generator`, so results repeat exactly |

## Results compared with the paper

Each experiment is repeated over many random matrices, so numbers match the paper in
trend, not to the last digit.

**A. Capacity (N = 100, start at each stored memory).** Share of memories recalled with zero errors:

| n memories | paper | 0/1 neurons (ours) | -1/+1 neurons (ours) |
|---|---|---|---|
| 5 | almost always stable | 0.99 | 1.00 |
| 10 | about 0.6 | **0.60** | 0.97 |
| 15 | about half end with fewer than 5 errors | 0.30 end with fewer than 5 errors | 0.89 end with fewer than 5 errors |

**B. Basin of attraction (N = 30, n = 5).** Share of runs that end nearest the right valley:
paper reports more than 0.9 up to 5 bits flipped, falling to 0.2 at 12 bits.

| bits flipped | 0 | 3 | 5 | 8 | 10 | 12 | 15 |
|---|---|---|---|---|---|---|---|
| 0/1 neurons | 0.72 | 0.57 | 0.49 | 0.30 | 0.23 | 0.17 | 0.07 |
| -1/+1 neurons | 0.98 | 0.94 | 0.87 | 0.68 | 0.44 | 0.22 | 0.04 |

**C. Random starts (N = 30, n = 5).** The paper reports 85% memory, 10% spurious, 5% near-memory.
Ours (memory + mirror / near / spurious): 0/1 neurons 0.48 / 0.23 / 0.29; -1/+1 neurons 0.63 / 0.17 / 0.21. **Not reproduced.**

**D. Two similar memories (N = 100, 8 memories stored).** Paper: at 30 bits both usually stable,
at 20 bits distinct but displaced, at 10 bits often fused.

| distance | -1/+1 stable / displaced / fused | 0/1 stable / displaced / fused |
|---|---|---|
| 30 | 0.77 / 0.23 / 0.00 | 0.20 / 0.66 / 0.14 |
| 20 | 0.30 / 0.62 / 0.08 | 0.06 / 0.69 / 0.25 |
| 10 | 0.02 / 0.43 / 0.55 | 0.00 / 0.48 / 0.52 |

**E. Random non-symmetric weights (N = 30).** 48% of runs reached a stable state within 100 sweeps; the rest cycled or wandered. The median number of different stable end states per matrix (50 starts) was 1 (max 4); the paper reports two or three.

**Energy.** In every test and trace the energy never increased during recall with symmetric weights (the paper's central property).

## Notes and caveats

- With 0/1 neurons and threshold 0, the mirror image of a memory is **not** exactly stable
  (stable in about 60% of cases at N = 30, n = 5), because the sum of each row of T is not 0.
  With -1/+1 neurons the mirror has exactly the same weights and is stable as often as the memory itself.
- The paper's -1/+1 remark (page 4, up to twice the storage) shows up clearly: the -1/+1 results
  are much better than the 0/1 results in A, B and D.
- Experiments B, C and D score outcomes with our own definitions (explained in the docstrings),
  because the paper does not give exact ones.
- N = 30 with n = 5 is already above 0.15 N, which may explain part of the gap in experiment C.
