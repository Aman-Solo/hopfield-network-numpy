# Results

## A. Capacity (N = 100; start at each stored memory)

binary mode:
| n | zero errors | fewer than 5 errors | mean errors |
|---|---|---|---|
| 5 | 0.99 | 0.99 | 0.07 |
| 10 | 0.60 | 0.73 | 9.17 |
| 15 | 0.17 | 0.30 | 26.04 |

bipolar mode:
| n | zero errors | fewer than 5 errors | mean errors |
|---|---|---|---|
| 5 | 1.00 | 1.00 | 0.00 |
| 10 | 0.97 | 1.00 | 0.09 |
| 15 | 0.72 | 0.89 | 1.90 |

## B. Basin of attraction (N = 30, n = 5)
| bits flipped | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| binary, nearest | 0.72 | 0.66 | 0.62 | 0.57 | 0.53 | 0.49 | 0.42 | 0.38 | 0.30 | 0.28 | 0.23 | 0.19 | 0.17 | 0.14 | 0.11 | 0.07 |
| binary, exact | 0.56 | 0.50 | 0.46 | 0.41 | 0.37 | 0.34 | 0.27 | 0.25 | 0.20 | 0.17 | 0.14 | 0.11 | 0.09 | 0.07 | 0.05 | 0.04 |
| bipolar, nearest | 0.98 | 0.97 | 0.95 | 0.94 | 0.90 | 0.87 | 0.81 | 0.73 | 0.68 | 0.55 | 0.44 | 0.30 | 0.22 | 0.13 | 0.07 | 0.04 |
| bipolar, exact | 0.91 | 0.88 | 0.86 | 0.82 | 0.78 | 0.74 | 0.68 | 0.60 | 0.54 | 0.43 | 0.32 | 0.20 | 0.14 | 0.08 | 0.03 | 0.02 |

## C. Random starting states (N = 30, n = 5)

binary: memory: 0.241, mirror: 0.241, near: 0.228, spurious: 0.289, not_converged: 0.000
binary stability of memory / mirror image: memory stable: 0.602, mirror stable: 0.596

bipolar: memory: 0.323, mirror: 0.305, near: 0.165, spurious: 0.207, not_converged: 0.000
bipolar stability of memory / mirror image: memory stable: 0.949, mirror stable: 0.949

## D. Two similar memories (N = 100, 8 memories stored)

binary:
- 30 bits apart: stable: 0.200, displaced: 0.660, fused: 0.140, mean total shift (bits): 13.840
- 20 bits apart: stable: 0.060, displaced: 0.690, fused: 0.250, mean total shift (bits): 12.340
- 10 bits apart: stable: 0.000, displaced: 0.480, fused: 0.520, mean total shift (bits): 8.540

bipolar:
- 30 bits apart: stable: 0.770, displaced: 0.230, fused: 0.000, mean total shift (bits): 0.980
- 20 bits apart: stable: 0.300, displaced: 0.620, fused: 0.080, mean total shift (bits): 6.540
- 10 bits apart: stable: 0.020, displaced: 0.430, fused: 0.550, mean total shift (bits): 8.090

## E. Random non-symmetric weights (N = 30)
fraction of runs reaching a stable state: 0.476, median number of different stable end states per matrix (50 starts): 1.000, max: 4

## Energy trace
Start energy -495, end energy -1025, number of updates that raised the energy: 0, final errors vs memory: 0

(total run time 144 s)
