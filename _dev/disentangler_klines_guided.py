"""k-lines with guided moves (experimental): candidates from the leave-one-out gain instead of brute force.

Same model and cost as hybrid/disentangler_klines.py (line-only cost).
The leave-one-out gain of value j in series a is cost(a) - cost(a without j): how much cheaper the
series gets without it. With running sums it is computed for all values of a series in O(n)
(line part only). The TOP values of every series are the move candidates; each goes to the series
where inserting it costs least. Swaps are tried only between candidates.

fallback=True: when no guided move or swap helps, one brute-force pass (all moves, all swaps) checks
the result, so it ends in the same kind of local optimum as klines. fallback=False: guided only.
"""

import numpy as np

import hybrid.disentangler_klines as kl

TOP = 3


def loo_gain(v):
    """cost(v) - cost(v without v[j]) for every j (line part), v sorted, len(v) >= MIN_LEN + 1."""
    n = len(v)
    m = n - 1
    i = np.arange(n)
    Sv, Svv, Spv = v.sum(), v @ v, i @ v
    suffix = np.cumsum(v[::-1])[::-1] - v                     # sum of the values above j
    sv = Sv - v
    svv = Svv - v * v
    spv = Spv - i * v - suffix                                # ranks above j shift down by one
    p = np.arange(m)
    sp, spp = p.sum(), p @ p
    cxx = spp - sp * sp / m
    cxy = spv - sp * sv / m
    sse = svv - sv * sv / m - cxy * cxy / cxx
    return kl.cluster_cost(v) - sse


def guided_round(x, labels, K, costs, top=TOP):
    """Best guided move or swap among the candidates; returns (labels, costs, improved)."""
    cand = {}
    for a in range(K):
        idx = np.flatnonzero(labels == a)
        if len(idx) <= kl.MIN_LEN:                           # removing a value would make it too short
            continue
        o = idx[np.argsort(x[idx])]
        g = loo_gain(x[o]) if getattr(kl, "W_GAP", 0) == 0 else np.array([costs[a] - kl.cluster_cost(np.delete(x[o], j)) for j in range(len(o))])
        cand[a] = o[np.argsort(-g)[:top]]
    best = (-1e-9, None)
    members = [x[labels == k] for k in range(K)]
    for a, ids in cand.items():                              # moves
        for i in ids:
            ca = kl.cluster_cost(x[(labels == a) & (np.arange(len(x)) != i)])
            for b in range(K):
                if b != a:
                    cb = kl.cluster_cost(np.append(members[b], x[i]))
                    d = ca + cb - costs[a] - costs[b]
                    if d < best[0]:
                        best = (d, ("move", i, a, b, ca, cb))
    keys = list(cand)
    for s, a in enumerate(keys):                             # swaps between candidates
        for b in keys[s + 1:]:
            for i in cand[a]:
                for j in cand[b]:
                    t = labels.copy(); t[i], t[j] = b, a
                    ca, cb = kl.cluster_cost(x[t == a]), kl.cluster_cost(x[t == b])
                    d = ca + cb - costs[a] - costs[b]
                    if d < best[0]:
                        best = (d, ("swap", i, j, a, b, ca, cb))
    if best[1] is None:
        return labels, costs, False
    labels, costs = labels.copy(), costs.copy()
    if best[1][0] == "move":
        _, i, a, b, ca, cb = best[1]
        labels[i] = b
    else:
        _, i, j, a, b, ca, cb = best[1]
        labels[i], labels[j] = b, a
    costs[a], costs[b] = ca, cb
    return labels, costs, True


def brute_pass(x, labels, K, costs, rng):
    """One pass of klines' single moves and swaps; returns (labels, costs, improved)."""
    labels, costs, improved = labels.copy(), costs.copy(), False
    for i in rng.permutation(len(x)):
        a = labels[i]
        for b in range(K):
            if b == a:
                continue
            labels[i] = b
            ca, cb = kl.cluster_cost(x[labels == a]), kl.cluster_cost(x[labels == b])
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
            ca, cb = kl.cluster_cost(x[labels == a]), kl.cluster_cost(x[labels == b])
            if ca + cb < costs[a] + costs[b] - 1e-9:
                costs[a], costs[b], improved = ca, cb, True
            else:
                labels[i], labels[j] = a, b
    return labels, costs, improved


def make_local_search(fallback):
    def local_search(x, labels, K, rng):
        labels = labels.copy()
        costs = np.array([kl.cluster_cost(x[labels == k]) for k in range(K)])
        while True:
            if not np.isfinite(costs).all():                 # a series shorter than MIN_LEN: brute force
                labels, costs, improved = brute_pass(x, labels, K, costs, rng)
                if improved:
                    continue
                return labels, costs.sum()
            labels, costs, improved = guided_round(x, labels, K, costs)
            if improved:
                continue
            if not fallback:
                return labels, costs.sum()
            labels, costs, improved = brute_pass(x, labels, K, costs, rng)
            if not improved:
                return labels, costs.sum()
    return local_search


def use(fallback):
    """Patch klines to use the guided local search (for benchmarking)."""
    kl.local_search = make_local_search(fallback)
