"""k-lines with rank positions and a growing cluster count K.

Each series is a line x = B_k + n * A_k, where n = 0..len-1 is the rank of the
value inside its series (no gaps). The cost of a series is the SSE of that line
fit; the cost of a split is the sum over series.

For a fixed K, the cost is minimized by coordinate descent over the labels: the
label of each value is one coordinate, and the line parameters A_k, B_k are not
searched but solved in closed form inside every cost evaluation. A change is kept
only if the total cost falls. Since the lines are refit after every single label
change, this is Hartigan-style k-means; Lloyd-style updates (all labels at once,
then refit) collapse on lines (_dev/disentangler_klines_kmeans.py). Three rules:
  1. batch_moves: greedy (Gauss-Southwell) block step: every value's best single
     move is scored and the BATCH_M best are applied at once (halved if they
     interact badly through the ranks);
  2. single moves: cyclic descent in random order, one coordinate at a time;
  3. swaps: two-coordinate steps (exchange the labels of two values); they escape
     points where no single move helps, e.g. when it would leave a series shorter
     than MIN_LEN or shift the ranks of a whole series.
The cost strictly falls and there are finitely many splits, so the search stops,
at a local minimum with respect to moves and swaps, not necessarily the global
one. Hence restarts and smart initialization: RESTARTS * INIT_SAMPLES random
splits are sampled and scored by the cost; local search runs from the RESTARTS
cheapest, best kept. Each step recomputes the SSE of the two series it touches
from scratch (O(n log n)); an incremental update would make it O(1).

K starts at 1 (one line for all values) and grows while a larger K pays for
itself: K -> K' is accepted if the cost falls below (K / K')^2 of the current
cost (description length: N log(K'/K) for the labels against (N/2) log of the
cost ratio, i.e. a cut of 75 % for 1 -> 2, 56 % for 2 -> 3). K + 1 and K + 2 are
tried (LOOKAHEAD), so a K + 1 that only fits part of the data does not stop the
growth. It stops early when the fit is already within the noise.
"""

import numpy as np

MIN_LEN = 3      # a line through 2 points is always exact, so require 3
RESTARTS = 16
INIT_SAMPLES = 16
BATCH_M = 4      # moves applied at once in the best-improvement phase
LOOKAHEAD = 2    # K + 1 .. K + LOOKAHEAD are tried before the growth stops
NOISE_RMS = 0.5  # per-value residual RMS that counts as "fits"; generator noise is U[0, 1), RMS ~0.29


def ranks(v):
    return np.argsort(np.argsort(v))


def cluster_cost(v):
    """SSE of the least-squares line through sorted(v) against 0..n-1."""
    n = len(v)
    if n < MIN_LEN:
        return np.inf
    v = np.sort(v)
    p = np.arange(n) - (n - 1) / 2
    v = v - v.sum() / n                                   # faster than v.mean() for short arrays
    return float(v @ v - (p @ v) ** 2 / (p @ p))


def fits(cost, n):
    return cost <= NOISE_RMS ** 2 * n


def batch_moves(x, labels, K, costs, m=BATCH_M):
    """Best-improvement phase: score every value's best single move against the current split,
    apply the m best improving moves at once; if the total cost does not fall (moves interact
    through the ranks), halve m (m = 1 always improves). Repeat until no single move helps.
    Returns (labels, per-series costs)."""
    idx = np.arange(len(x))
    while np.isfinite(costs).all():                       # with a series shorter than MIN_LEN the total is inf:
        members = [x[labels == k] for k in range(K)]      # leave it to the single-move phase
        best = {}                                         # value index -> (cost change, target series)
        for i in idx:
            a = labels[i]
            ca = cluster_cost(x[(labels == a) & (idx != i)])
            for b in range(K):
                if b != a:
                    d = ca + cluster_cost(np.append(members[b], x[i])) - costs[a] - costs[b]
                    if d < -1e-9 and (i not in best or d < best[i][0]):
                        best[i] = (d, b)
        if not best:
            return labels, costs
        order = sorted(best, key=lambda i: best[i][0])
        k = min(m, len(order))
        while True:
            trial = labels.copy()
            for i in order[:k]:
                trial[i] = best[i][1]
            trial_costs = np.array([cluster_cost(x[trial == j]) for j in range(K)])
            if trial_costs.sum() < costs.sum() - 1e-9:
                labels, costs = trial, trial_costs
                break
            k //= 2
            if k == 0:                                    # safety: should not happen with finite costs
                return labels, costs
    return labels, costs


def local_search(x, labels, K, rng):
    """Coordinate descent over the labels (one coordinate = the label of one value): batch moves
    first, then single moves / swaps until the cost stops falling. Returns (labels, cost)."""
    labels = labels.copy()
    costs = np.array([cluster_cost(x[labels == k]) for k in range(K)])
    labels, costs = batch_moves(x, labels, K, costs)
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(len(x)):                 # move one value: one coordinate, random cyclic order
            a = labels[i]
            for b in range(K):
                if b == a:
                    continue
                labels[i] = b
                ca, cb = cluster_cost(x[labels == a]), cluster_cost(x[labels == b])
                if ca + cb < costs[a] + costs[b] - 1e-9:
                    costs[a], costs[b], improved = ca, cb, True
                    a = b
                else:
                    labels[i] = a
        for i in range(len(x)):                           # swap two values: a two-coordinate step
            for j in range(i + 1, len(x)):
                a, b = labels[i], labels[j]
                if a == b:
                    continue
                labels[i], labels[j] = b, a
                ca, cb = cluster_cost(x[labels == a]), cluster_cost(x[labels == b])
                if ca + cb < costs[a] + costs[b] - 1e-9:
                    costs[a], costs[b], improved = ca, cb, True
                else:
                    labels[i], labels[j] = a, b
    return labels, costs.sum()


def total_cost(x, labels, K):
    return sum(cluster_cost(x[labels == k]) for k in range(K))


def initial_labels(x, K, rng, restarts=RESTARTS, samples=INIT_SAMPLES):
    """Smart initialization: sample restarts * samples random splits (any cluster sizes; positions
    follow as ranks), score each with the cost function, keep the `restarts` cheapest."""
    starts = rng.integers(K, size=(restarts * samples, len(x)))
    costs = np.array([total_cost(x, s, K) for s in starts])   # inf if a cluster has < MIN_LEN values
    return starts[np.argsort(costs)[:restarts]]


def fit_k(x, K, rng, restarts=RESTARTS):
    """Best of `restarts` local searches, started from the cheapest sampled splits."""
    best_labels, best_cost = None, np.inf
    for start in initial_labels(x, K, rng, restarts):
        labels, cost = local_search(x, start, K, rng)
        if cost < best_cost:
            best_labels, best_cost = labels, cost
            if fits(cost, len(x)):
                break
    return best_labels, best_cost


def disentangle(x, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)

    # 1) one series: if one line already fits, stop here
    labels, cost, K = np.zeros(len(x), int), cluster_cost(x), 1

    # 2) grow K while a larger K cuts the cost enough: cost' <= (K / K')^2 * cost
    while not fits(cost, len(x)):
        for K2 in range(K + 1, K + 1 + LOOKAHEAD):
            if K2 * MIN_LEN > len(x):
                return labels
            new_labels, new_cost = fit_k(x, K2, rng)
            if new_cost <= cost * (K / K2) ** 2:
                labels, cost, K = new_labels, new_cost, K2
                break
        else:
            return labels
    return labels


def positions(x, labels):
    """Index of each value inside its series (0..len-1)."""
    x = np.asarray(x, float)
    p = np.zeros(len(x), int)
    for k in np.unique(labels):
        p[labels == k] = ranks(x[labels == k])
    return p


def disentangle_algorithm(sequence_entangled):
    a = np.asarray(sequence_entangled, float)
    labels = disentangle(a)
    order = np.lexsort((a, labels))
    return a[order], labels[order], labels


if __name__ == "__main__":
    # Imported here to avoid a circular import: main.py imports this module.
    from generator import generate_sample
    from main import check_disentanglement

    x = np.array([25.5, 40.0, 51.0, 76.5, 80.0, 102.0, 120.0, 160.0])
    _, _, p = disentangle_algorithm(x)
    print("example:", p, positions(x, p))

    np.random.seed(777)
    x, y = generate_sample(offset_config=(0, 100), noise_level_config=(0, 1.0))
    _, _, p = disentangle_algorithm(x)  # labels in the original order of x
    print("success:", check_disentanglement(y, p))
