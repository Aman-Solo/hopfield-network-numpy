import numpy as np
from hopfield import HopfieldNetwork

net = HopfieldNetwork(4)
net.train([[1, 0, 1, 1]])
result = net.recall([1, 0, 0, 0], np.random.default_rng(0), record_energy=True)
print(result.state)      # [1 0 1 1]
print(result.energies)   # [0.0, -1.0, -3.0, -3.0, -3.0]