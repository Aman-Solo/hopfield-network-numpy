"""Experiments that try to reproduce the simulations in Hopfield (1982).

Run everything with:   python -m hopfield.experiments
Results are printed, saved to results.md, and plotted into the plots/ folder.
Every experiment uses its own seeded random generator, so results are repeatable.
"""

import pathlib
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .network import HopfieldNetwork
from .patterns import flip_bits, hamming, random_patterns

PLOTS = pathlib.Path("plots")
LOW = {"binary": 0, "bipolar": -1}


def mirror(v, mode):
    """The 'mirror image' of a pattern: every bit flipped."""
    return 1 - v if mode == "binary" else -v


def random_state(N, rng, mode):
    bits = rng.integers(0, 2, size=N)
    return bits if mode == "binary" else 2 * bits - 1


# ------------------------------------------------------------ A: capacity (Fig. 2)
def capacity(N=100, ns=(5, 10, 15), n_matrices=100, mode="binary", seed=0):
    """Start the network at each stored memory and count the errors left at the end.

    Returns {n: array of error counts, one per (matrix, memory)}.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for n in ns:
        errors = []
        for _ in range(n_matrices):
            net = HopfieldNetwork(N, mode=mode)
            memories = random_patterns(n, N, rng, low=LOW[mode])
            net.train(memories)
            for m in memories:
                result = net.recall(m, rng, max_sweeps=50)
                errors.append(hamming(result.state, m))
        out[n] = np.array(errors)
    return out


# --------------------------------------------------- B: basin of attraction
def basin(N=30, n=5, ks=range(16), n_matrices=200, mode="binary", seed=1):
    """Corrupt a memory in k places; how often does recall end up in that memory's valley?

    Two ways of scoring a run (the paper does not say exactly which it used):
      exact   : the final state is exactly the original memory
      nearest : the final state is closer to the original memory than to any other
                of the 2n "nominal stable states" (the n memories and their n mirrors).
                This allows a few leftover bit errors.
    Random guessing among the 2n states would score 1 / (2n).
    """
    rng = np.random.default_rng(seed)
    exact = {k: 0 for k in ks}
    nearest = {k: 0 for k in ks}
    total = {k: 0 for k in ks}
    for _ in range(n_matrices):
        net = HopfieldNetwork(N, mode=mode)
        memories = random_patterns(n, N, rng, low=LOW[mode])
        net.train(memories)
        mirrors = [mirror(m, mode) for m in memories]
        for idx, m in enumerate(memories):
            others = [x for j, x in enumerate(memories) if j != idx] + mirrors
            for k in ks:
                noisy = flip_bits(m, k, rng, low=LOW[mode])
                final = net.recall(noisy, rng, max_sweeps=50).state
                exact[k] += int(np.array_equal(final, m))
                nearest[k] += int(hamming(final, m) < min(hamming(final, o) for o in others))
                total[k] += 1
    return {"exact": {k: exact[k] / total[k] for k in ks},
            "nearest": {k: nearest[k] / total[k] for k in ks}}


# ------------------------------------------------------------- C: random starts
def random_starts(N=30, n=5, n_matrices=200, starts=20, near=3, mode="binary", seed=2):
    """Where do random starting states end up?

    Categories (our own definitions, the paper gives no exact ones):
      memory   : final state equals a stored memory
      mirror   : final state equals the mirror image of a stored memory
      near     : within `near` bits of a memory or mirror, but not equal to one
      spurious : anything else
    """
    rng = np.random.default_rng(seed)
    counts = {"memory": 0, "mirror": 0, "near": 0, "spurious": 0}
    not_converged = 0
    total = 0
    for _ in range(n_matrices):
        net = HopfieldNetwork(N, mode=mode)
        memories = random_patterns(n, N, rng, low=LOW[mode])
        net.train(memories)
        mirrors = np.array([mirror(m, mode) for m in memories])
        for _ in range(starts):
            result = net.recall(random_state(N, rng, mode), rng, max_sweeps=100)
            not_converged += not result.converged
            f = result.state
            d_mem = min(hamming(f, m) for m in memories)
            d_mir = min(hamming(f, m) for m in mirrors)
            if d_mem == 0:
                counts["memory"] += 1
            elif d_mir == 0:
                counts["mirror"] += 1
            elif min(d_mem, d_mir) <= near:
                counts["near"] += 1
            else:
                counts["spurious"] += 1
            total += 1
    fractions = {k: v / total for k, v in counts.items()}
    fractions["not_converged"] = not_converged / total
    return fractions


def stored_and_mirror_stability(N=30, n=5, n_matrices=200, mode="binary", seed=3):
    """How often is a stored memory (and its mirror image) an exactly stable state?"""
    rng = np.random.default_rng(seed)
    mem = mir = total = 0
    for _ in range(n_matrices):
        net = HopfieldNetwork(N, mode=mode)
        memories = random_patterns(n, N, rng, low=LOW[mode])
        net.train(memories)
        for m in memories:
            mem += net.is_stable(m)
            mir += net.is_stable(mirror(m, mode))
            total += 1
    return {"memory stable": mem / total, "mirror stable": mir / total}


# -------------------------------------------------------- D: memories too close
def close_memories(N=100, distances=(30, 20, 10), n_matrices=100, mode="binary", seed=4):
    """Store 7 random memories plus an 8th that is `d` bits away from the first.

    Start at each of the two similar memories and look at where the network ends:
      stable    : both return exactly to themselves
      displaced : the two end in different states, but not both exactly at the memory
      fused     : both end in the same state
    """
    rng = np.random.default_rng(seed)
    out = {}
    for d in distances:
        counts = {"stable": 0, "displaced": 0, "fused": 0}
        shifts = []
        for _ in range(n_matrices):
            net = HopfieldNetwork(N, mode=mode)
            memories = random_patterns(7, N, rng, low=LOW[mode])
            eighth = flip_bits(memories[0], d, rng, low=LOW[mode])
            net.train(np.vstack([memories, eighth]))
            a = net.recall(memories[0], rng, max_sweeps=50).state
            b = net.recall(eighth, rng, max_sweeps=50).state
            shifts.append(hamming(a, memories[0]) + hamming(b, eighth))
            if np.array_equal(a, b):
                counts["fused"] += 1
            elif np.array_equal(a, memories[0]) and np.array_equal(b, eighth):
                counts["stable"] += 1
            else:
                counts["displaced"] += 1
        res = {k: v / n_matrices for k, v in counts.items()}
        res["mean total shift (bits)"] = float(np.mean(shifts))
        out[d] = res
    return out


# ------------------------------------------- E: random non-symmetric weights
def asymmetric_weights(N=30, n_matrices=50, starts=50, seed=5):
    """Random T with entries in [-1, 1] and T_ij != T_ji, as in the paper (page 3).

    From `starts` random starting states per matrix (the paper used 50), report how
    often the dynamics reach a stable state within 100 sweeps (the rest cycle or
    wander) and how many different stable end states one matrix has.
    """
    rng = np.random.default_rng(seed)
    converged = total = 0
    distinct = []
    for _ in range(n_matrices):
        net = HopfieldNetwork(N)
        T = rng.uniform(-1, 1, size=(N, N))
        np.fill_diagonal(T, 0)
        net.set_weights(T)
        ends = set()
        for _ in range(starts):
            result = net.recall(random_state(N, rng, "binary"), rng, max_sweeps=100)
            total += 1
            if result.converged:
                converged += 1
                ends.add(tuple(result.state))
        distinct.append(len(ends))
    return {"fraction of runs reaching a stable state": converged / total,
            "median number of different stable end states per matrix (50 starts)": float(np.median(distinct)),
            "max": int(max(distinct))}


# ================================================================== plotting
FIG2_BINS = [(0, 0, "0"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 9, "6-9"), (10, 19, "10-19"),
             (20, 29, "20-29"), (30, 39, "30-39"), (40, 49, "40-49"), (50, 10**9, ">49")]


def binned(errors):
    return [np.mean((errors >= lo) & (errors <= hi)) for lo, hi, _ in FIG2_BINS]


def plot_capacity(results, title, filename):
    fig, axes = plt.subplots(len(results), 1, figsize=(7, 2.6 * len(results)), sharex=True)
    for ax, (n, errors) in zip(np.atleast_1d(axes), results.items()):
        ax.bar(range(len(FIG2_BINS)), binned(errors), color="#4C72B0")
        ax.set_ylim(0, 1)
        ax.set_ylabel("probability")
        ax.text(0.97, 0.8, f"n = {n}, N = 100", transform=ax.transAxes, ha="right")
    np.atleast_1d(axes)[-1].set_xticks(range(len(FIG2_BINS)))
    np.atleast_1d(axes)[-1].set_xticklabels([b[2] for b in FIG2_BINS])
    np.atleast_1d(axes)[-1].set_xlabel("number of errors in the final state")
    np.atleast_1d(axes)[0].set_title(title)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=130)
    plt.close(fig)


def plot_basin(curves, n_states, filename):
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    colors = {"binary": "#4C72B0", "bipolar": "#DD8452"}
    for mode, scores in curves.items():
        ax.plot(list(scores["nearest"]), list(scores["nearest"].values()), marker="o",
                color=colors[mode], label=f"{mode}: ends nearest the right valley")
        ax.plot(list(scores["exact"]), list(scores["exact"].values()), linestyle="--",
                color=colors[mode], label=f"{mode}: exactly the memory")
    ax.axhline(1 / n_states, color="gray", linestyle=":", label=f"random chance (1/{n_states})")
    ax.set_xlabel("bits flipped in the starting state")
    ax.set_ylabel("fraction of runs")
    ax.set_title("Basin of attraction (N = 30, n = 5)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=130)
    plt.close(fig)


def plot_energy_trace(filename, seed=10):
    rng = np.random.default_rng(seed)
    N = 100
    net = HopfieldNetwork(N)
    memories = random_patterns(5, N, rng)
    net.train(memories)
    noisy = flip_bits(memories[0], 15, rng)
    result = net.recall(noisy, rng, record_energy=True)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(result.energies)
    ax.set_xlabel("number of single-neuron updates")
    ax.set_ylabel("energy E")
    ax.set_title("Energy during recall (N = 100, n = 5, 15 bits flipped)")
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=130)
    plt.close(fig)
    final_err = hamming(result.state, memories[0])
    return result.energies, final_err


def plot_bar(values, title, ylabel, filename):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.bar(list(values), list(values.values()), color="#55A868")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=130)
    plt.close(fig)


def plot_close(results, filename):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ds = list(results)
    x = np.arange(len(ds))
    bottom = np.zeros(len(ds))
    for key, color in (("stable", "#55A868"), ("displaced", "#CCB974"), ("fused", "#C44E52")):
        vals = np.array([results[d][key] for d in ds])
        ax.bar(x, vals, bottom=bottom, label=key, color=color)
        bottom += vals
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d} bits apart" for d in ds])
    ax.set_ylabel("fraction of runs")
    ax.set_title("Two similar memories (N = 100, 8 memories stored)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS / filename, dpi=130)
    plt.close(fig)


# ===================================================================== main
def fmt(d):
    return ", ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in d.items())


def main():
    PLOTS.mkdir(exist_ok=True)
    lines = []

    def log(text=""):
        print(text)
        lines.append(text)

    t0 = time.time()
    log("# Results\n")

    # A: capacity
    log("## A. Capacity (N = 100; start at each stored memory)")
    cap = {m: capacity(mode=m) for m in ("binary", "bipolar")}
    for mode, res in cap.items():
        log(f"\n{mode} mode:")
        log("| n | zero errors | fewer than 5 errors | mean errors |")
        log("|---|---|---|---|")
        for n, e in res.items():
            log(f"| {n} | {np.mean(e == 0):.2f} | {np.mean(e < 5):.2f} | {e.mean():.2f} |")
    plot_capacity(cap["binary"], "Errors after recall, 0/1 neurons (like Fig. 2)", "fig2_capacity_binary.png")
    plot_capacity(cap["bipolar"], "Errors after recall, -1/+1 neurons", "fig2_capacity_bipolar.png")

    # B: basin
    log("\n## B. Basin of attraction (N = 30, n = 5)")
    bas = {m: basin(mode=m) for m in ("binary", "bipolar")}
    ks = list(bas["binary"]["exact"])
    log("| bits flipped | " + " | ".join(str(k) for k in ks) + " |")
    log("|---|" + "---|" * len(ks))
    for mode, res in bas.items():
        for score in ("nearest", "exact"):
            log(f"| {mode}, {score} | " + " | ".join(f"{v:.2f}" for v in res[score].values()) + " |")
    plot_basin(bas, 10, "basin_of_attraction.png")

    # C: random starts
    log("\n## C. Random starting states (N = 30, n = 5)")
    for mode in ("binary", "bipolar"):
        log(f"\n{mode}: " + fmt(random_starts(mode=mode)))
        log(f"{mode} stability of memory / mirror image: " + fmt(stored_and_mirror_stability(mode=mode)))
    rs = random_starts(mode="binary")
    plot_bar({k: v for k, v in rs.items() if k != "not_converged"},
             "Where random starts end (0/1 neurons)", "fraction of runs", "random_starts_binary.png")
    rs2 = random_starts(mode="bipolar")
    plot_bar({k: v for k, v in rs2.items() if k != "not_converged"},
             "Where random starts end (-1/+1 neurons)", "fraction of runs", "random_starts_bipolar.png")

    # D: close memories
    log("\n## D. Two similar memories (N = 100, 8 memories stored)")
    for mode in ("binary", "bipolar"):
        res = close_memories(mode=mode)
        log(f"\n{mode}:")
        for d, r in res.items():
            log(f"- {d} bits apart: " + fmt(r))
        if mode == "binary":
            plot_close(res, "close_memories_binary.png")

    # E: asymmetric
    log("\n## E. Random non-symmetric weights (N = 30)")
    log(fmt(asymmetric_weights()))

    # energy trace
    energies, err = plot_energy_trace("energy_trace.png")
    rises = int(np.sum(np.diff(energies) > 1e-9))
    log(f"\n## Energy trace\nStart energy {energies[0]:.0f}, end energy {energies[-1]:.0f}, "
        f"number of updates that raised the energy: {rises}, final errors vs memory: {err}")

    log(f"\n(total run time {time.time() - t0:.0f} s)")
    pathlib.Path("results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
