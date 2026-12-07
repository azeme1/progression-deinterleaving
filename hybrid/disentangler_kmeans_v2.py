"""k-lines with rank positions and a growing cluster count K.

Each series is a line x = B_k + n * A_k, where n = 0..len-1 is the rank of the
value inside its series (no gaps). The cost of a series is the SSE of that line
fit; the cost of a split is the sum over series.

For a fixed K, labels are improved by local search (move one value to another
series, or swap two values between series) until no move lowers the cost.
Smart initialization: RESTARTS * INIT_SAMPLES random splits are sampled and
scored by the cost; local search runs from the RESTARTS cheapest, best kept.

K starts at 1 (one line for all values) and grows while the cost keeps falling
by at least MIN_GAIN; it stops early when the fit is already within the noise.
"""

import numpy as np

MIN_LEN = 3      # a line through 2 points is always exact, so require 3
RESTARTS = 16
INIT_SAMPLES = 16
MIN_GAIN = 0.5   # K + 1 must cut the cost by at least this fraction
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
    v = v - v.mean()
    return float(v @ v - (p @ v) ** 2 / (p @ p))


def fits(cost, n):
    return cost <= NOISE_RMS ** 2 * n


def local_search(x, labels, K, rng):
    """Move / swap values between series until the cost stops falling. Returns (labels, cost)."""
    labels = labels.copy()
    costs = np.array([cluster_cost(x[labels == k]) for k in range(K)])
    improved = True
    while improved:
        improved = False
        for i in rng.permutation(len(x)):                 # move one value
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
        for i in range(len(x)):                           # swap two values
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

    # 2) grow K until the cost stops improving
    while not fits(cost, len(x)) and (K + 1) * MIN_LEN <= len(x):
        new_labels, new_cost = fit_k(x, K + 1, rng)
        if new_cost > cost * (1 - MIN_GAIN):
            break
        labels, cost, K = new_labels, new_cost, K + 1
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
