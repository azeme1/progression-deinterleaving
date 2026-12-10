"""k-lines with a pure k-means (Lloyd) search (experimental).

Same model, cost, starts and K selection as hybrid/disentangler_klines.py (line-only cost); only the
local search for a fixed K is replaced:

1. centroid step: fit the line x = B_k + n * A_k to each series over its ranks n = 0..len-1
2. assignment step: every value goes to the series whose nearest lattice point B_k + n * A_k is
   closest, with n in -1..len_k (a series may grow by one value at either end; an unlimited n would
   let a small step fit anything)
3. repeat until the assignment does not change (at most MAX_ITER rounds)

polish=True: the k-means result is then improved by klines' own local search (moves / swaps).
"""

import numpy as np

import hybrid.disentangler_klines as kl

MAX_ITER = 50


def fit_lines(x, labels, K):
    """(A, B, n) per series; None for a series shorter than 2 values."""
    lines = []
    for k in range(K):
        v = np.sort(x[labels == k])
        if len(v) < 2:
            lines.append(None)
            continue
        A, B = np.polyfit(np.arange(len(v)), v, 1)
        lines.append((A, B, len(v)))
    return lines


def assign(x, lines):
    D = np.full((len(x), len(lines)), np.inf)
    for k, ln in enumerate(lines):
        if ln is None or ln[0] <= 0:
            continue
        A, B, n = ln
        m = np.clip(np.rint((x - B) / A), -1, n)          # nearest lattice index, at most one step outside
        D[:, k] = (x - B - m * A) ** 2
    return D.argmin(1)


def kmeans(x, labels, K):
    labels = labels.copy()
    for _ in range(MAX_ITER):
        lines = fit_lines(x, labels, K)
        if all(ln is None for ln in lines):
            break
        new = assign(x, lines)
        if np.array_equal(new, labels):
            break
        labels = new
    return labels


def make_local_search(polish):
    brute = kl.local_search

    def local_search(x, labels, K, rng):
        labels = kmeans(x, labels, K)
        if polish:
            return brute(x, labels, K, rng)
        return labels, kl.total_cost(x, labels, K)
    return local_search


def use(polish):
    """Patch klines to use the k-means search (for benchmarking)."""
    kl.local_search = make_local_search(polish)
