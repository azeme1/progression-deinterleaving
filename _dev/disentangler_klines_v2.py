"""k-lines v2: the fixes for klines tried one by one, selectable as variants.

Same model and local search as hybrid/disentangler_klines.py, with switches:

stop    1) stopping rule: "fits" uses a residual RMS threshold of min(NOISE_RMS, NOISE_REL * mean gap)
           (the absolute 0.5 alone accepts K = 1 on dense, noiseless data), and K grows by look-ahead:
           K' = K+1..K+LOOKAHEAD are tried and the first that cuts the cost by MIN_GAIN is taken.
split   2) search: K+1 starts from the K solution with one series split in two (each series tried),
           besides the sampled random starts, so the cost cannot rise when K grows.
absdiff    cost term n * D^2 per series, D = mean ("mean") or max ("max") over all pairs of
           |gap_i - gap_j|, gaps = consecutive differences inside the series (0 for a progression).
           The "fits" test still uses the line SSE alone.
switch  3) model: a series may switch between two steps; its cost is the smaller of the line SSE
           and the 2-level fit of its gaps (1-D 2-means) plus a penalty for the second level.
"""

from dataclasses import dataclass

import numpy as np

MIN_LEN = 3
RESTARTS = 16
INIT_SAMPLES = 16
BATCH_M = 4
MIN_GAIN = 0.5
NOISE_RMS = 0.5
NOISE_REL = 0.1   # fits threshold relative to the mean gap of the whole sequence
LOOKAHEAD = 2


@dataclass(frozen=True)
class Opts:
    stop: bool = False
    split: bool = False
    absdiff: str = ""      # "", "mean" or "max"
    absdiff_w: float = 1.0
    switch: bool = False


def line_sse(v):
    n = len(v)
    if n < MIN_LEN:
        return np.inf
    v = np.sort(v)
    p = np.arange(n) - (n - 1) / 2
    v = v - v.mean()
    return float(v @ v - (p @ v) ** 2 / (p @ p))


def pair_absdiff(g, how):
    """mean or max over all pairs i < j of |g_i - g_j|."""
    if len(g) < 2:
        return 0.0
    if how == "max":
        return float(g.max() - g.min())
    g = np.sort(g)
    m = len(g)
    return float((g * (2 * np.arange(m) - m + 1)).sum() / (m * (m - 1) / 2))


def two_level_sse(g):
    """SSE of the best fit of the gaps by two levels (optimal 1-D 2-means: a threshold on sorted gaps)."""
    g = np.sort(g)
    m = len(g)
    if m < 2:
        return np.inf
    c1, c2 = np.cumsum(g), np.cumsum(g ** 2)
    k = np.arange(1, m)                                          # left part g[:k]
    left = c2[k - 1] - c1[k - 1] ** 2 / k
    right = (c2[-1] - c2[k - 1]) - (c1[-1] - c1[k - 1]) ** 2 / (m - k)
    return float((left + right).min())


class KLines:
    def __init__(self, x, opts, seed=0):
        self.x = np.asarray(x, float)
        self.o = opts
        self.rng = np.random.default_rng(seed)
        n = len(self.x)
        self.scale = (self.x.max() - self.x.min()) / max(n - 1, 1)   # mean gap of the whole sequence
        thr = min(NOISE_RMS, NOISE_REL * self.scale) if opts.stop else NOISE_RMS
        self.thr2 = thr ** 2
        self.switch_pen = (NOISE_REL * self.scale) ** 2             # per value, for the second step level

    # ---- cost -------------------------------------------------------------------------------
    def cost(self, v):
        n = len(v)
        if n < MIN_LEN:
            return np.inf
        c = line_sse(v)
        if self.o.switch or self.o.absdiff:
            g = np.diff(np.sort(v))
            if self.o.switch:
                c = min(c, two_level_sse(g) + self.switch_pen * n)
            if self.o.absdiff:
                c += self.o.absdiff_w * n * pair_absdiff(g, self.o.absdiff) ** 2
        return c

    def costs(self, labels, K):
        return np.array([self.cost(self.x[labels == k]) for k in range(K)])

    def fits(self, labels, K):
        """Residual check on the line SSE alone (the extra cost terms are not noise)."""
        if self.o.switch:
            sse = self.costs(labels, K).sum()
        else:
            sse = sum(line_sse(self.x[labels == k]) for k in range(K))
        return sse <= self.thr2 * len(self.x)

    # ---- local search (as in klines) --------------------------------------------------------
    def batch_moves(self, labels, K, costs, m=BATCH_M):
        x, idx = self.x, np.arange(len(self.x))
        while np.isfinite(costs).all():
            members = [x[labels == k] for k in range(K)]
            best = {}
            for i in idx:
                a = labels[i]
                ca = self.cost(x[(labels == a) & (idx != i)])
                for b in range(K):
                    if b != a:
                        d = ca + self.cost(np.append(members[b], x[i])) - costs[a] - costs[b]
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
                trial_costs = self.costs(trial, K)
                if trial_costs.sum() < costs.sum() - 1e-9:
                    labels, costs = trial, trial_costs
                    break
                k //= 2
                if k == 0:
                    return labels, costs
        return labels, costs

    def local_search(self, labels, K):
        x = self.x
        labels = labels.copy()
        costs = self.costs(labels, K)
        labels, costs = self.batch_moves(labels, K, costs)
        improved = True
        while improved:
            improved = False
            for i in self.rng.permutation(len(x)):
                a = labels[i]
                for b in range(K):
                    if b == a:
                        continue
                    labels[i] = b
                    ca, cb = self.cost(x[labels == a]), self.cost(x[labels == b])
                    if ca + cb < costs[a] + costs[b] - 1e-9:
                        costs[a], costs[b], improved = ca, cb, True
                        a = b
                    else:
                        labels[i] = a
            for i in range(len(x)):
                for j in range(i + 1, len(x)):
                    a, b = labels[i], labels[j]
                    if a == b:
                        continue
                    labels[i], labels[j] = b, a
                    ca, cb = self.cost(x[labels == a]), self.cost(x[labels == b])
                    if ca + cb < costs[a] + costs[b] - 1e-9:
                        costs[a], costs[b], improved = ca, cb, True
                    else:
                        labels[i], labels[j] = a, b
        return labels, costs.sum()

    # ---- starts -------------------------------------------------------------------------------
    def random_starts(self, K, restarts):
        starts = self.rng.integers(K, size=(restarts * INIT_SAMPLES, len(self.x)))
        c = np.array([self.costs(s, K).sum() for s in starts])
        return list(starts[np.argsort(c)[:restarts]])

    def split_starts(self, labels, K):
        """K+1 starts: series c split in two by a 2-line fit of its own values, for each series c."""
        out = []
        for c in range(K):
            idx = np.flatnonzero(labels == c)
            if len(idx) < 2 * MIN_LEN:
                continue
            sub = KLines(self.x[idx], self.o, seed=int(self.rng.integers(1 << 31)))
            sub_labels, _ = sub.fit_k(2, restarts=4)
            new = labels.copy()
            new[idx[sub_labels == 1]] = K
            out.append(new)
        return out

    def fit_k(self, K, prev=None, restarts=RESTARTS):
        starts = []
        if self.o.split and prev is not None:
            starts = self.split_starts(prev, K - 1)
            restarts = max(restarts // 2, 1)
        starts += self.random_starts(K, restarts)
        best_labels, best_cost = None, np.inf
        for s in starts:
            labels, cost = self.local_search(s, K)
            if cost < best_cost:
                best_labels, best_cost = labels, cost
                if self.fits(labels, K):
                    break
        return best_labels, best_cost

    # ---- K selection --------------------------------------------------------------------------
    def run(self):
        n = len(self.x)
        labels, K = np.zeros(n, int), 1
        cost = self.cost(self.x)
        lookahead = LOOKAHEAD if self.o.stop else 1
        while not self.fits(labels, K):
            prev, accepted = labels, False
            for K2 in range(K + 1, K + 1 + lookahead):
                if K2 * MIN_LEN > n:
                    break
                new_labels, new_cost = self.fit_k(K2, prev)
                if new_labels is None:
                    break
                if new_cost <= cost * (1 - MIN_GAIN):
                    labels, cost, K, accepted = new_labels, new_cost, K2, True
                    break
                prev = new_labels                      # chain the warm start through the look-ahead
            if not accepted:
                break
        return np.unique(labels, return_inverse=True)[1]


VARIANTS = {
    "baseline": Opts(),                       # identical to hybrid/disentangler_klines.py
    "stop": Opts(stop=True),
    "stop_split": Opts(stop=True, split=True),
    "stop_split_absmean": Opts(stop=True, split=True, absdiff="mean"),
    "stop_split_absmax": Opts(stop=True, split=True, absdiff="max"),
    "stop_split_switch": Opts(stop=True, split=True, switch=True),
}


def make_algorithm(opts):
    def disentangle_algorithm(sequence_entangled):
        a = np.asarray(sequence_entangled, float)
        labels = KLines(a, opts).run()
        order = np.lexsort((a, labels))
        return a[order], labels[order], labels
    return disentangle_algorithm


disentangle_algorithm = make_algorithm(VARIANTS["stop_split"])

if __name__ == "__main__":
    x = np.array([25.5, 40.0, 51.0, 76.5, 80.0, 102.0, 120.0, 160.0])
    for name, o in VARIANTS.items():
        print(name, make_algorithm(o)(x)[2])
