"""Differentiable k-lines (torch): the line coefficients are fitted by gradient descent.

Line k is the lattice x = B_k + n * A_k with a gate g_k in (0, 1). K_MAX lines are fitted at once:

loss = N / b * sum_{i in batch} softmin_k (r_ik - T log g_k)   each value goes to its best line
     + sum_k g_k * sum_n gap_kn^2     no gaps: each lattice point between the line's first and last value
                                      needs a value nearby (otherwise step A/2 would fit anything)
     + LAMBDA * sum_k g_k             L1 on the gates: fewer lines
     + MU * sum_k g_k * smooth_k      even spacing: smooth_k = sum_i | |v_i - v_i+1| - |v_i+1 - v_i+2| |
                                      over the line's own values v in sorted order

Each step samples a batch of b values from the sequence for the fit term. Adam runs RESTARTS starts
at once; the lowest full loss wins. LAMBDA is fitted on training seeds: `python -m hybrid.disentangler_dklines`.
Membership is a hard argmax (no gradient), so like the gap term the smoothness term trains only the gates
and takes part in choosing the best restart.
"""

import numpy as np
import torch

K_MAX, RESTARTS, STEPS, BATCH = 5, 64, 300, 16
T = 0.5          # softmin temperature, 2 * sigma^2 with sigma = 0.5
LAMBDA = 30.0    # L1 weight on the gates (fitted by fit_lambda)
MU = 0.3         # weight of the even-spacing term (0 = off); best of 0, 0.3, 1, 3, 10 on training seeds 1000..1099


def smoothness(x, own):
    """Per line: sum_i | |v[i] - v[i+1]| - |v[i+1] - v[i+2]| | over the line's own values v."""
    v = torch.where(own, x, torch.inf).sort(-1).values             # own values first, ascending
    dist = (v[..., :-1] - v[..., 1:]).abs()                        # |v[i] - v[i+1]|
    dd = (dist[..., :-1] - dist[..., 1:]).abs()                    # | |v[i] - v[i+1]| - |v[i+1] - v[i+2]| |
    valid = torch.arange(dd.shape[-1]) < own.sum(-1, keepdim=True) - 2
    return torch.where(valid, dd, 0).sum(-1)


def SCHEDULE(t):
    """LR multiplier at step t: cosine annealing 1 -> 0.1."""
    return 0.1 + 0.45 * (1 + np.cos(np.pi * t / STEPS))


def loss_fn(x, xb, B, A, g, lam, mu=MU):
    """Loss per restart (fit on the batch xb, gaps and spacing on all of x) and the fit logits on xb."""
    B, A = B[..., None], A[..., None]
    n = torch.round((xb - B) / A)                                  # nearest lattice index
    z = torch.log(g)[..., None] - (xb - B - n * A) ** 2 / T        # (restarts, K, b)
    fit = -T * torch.logsumexp(z, 1).sum(-1) * len(x) / len(xb)

    with torch.no_grad():                                          # lattice range of each line's values
        nx = torch.round((x - B) / A)
        own = (torch.log(g)[..., None] - (x - B - nx * A) ** 2 / T).argmax(1, keepdim=True)
        own = own == torch.arange(B.shape[1])[:, None]
        lo = torch.where(own, nx, torch.inf).amin(-1, keepdim=True)
        hi = torch.where(own, nx, -torch.inf).amax(-1, keepdim=True)
        m = lo + torch.arange(2 * len(x))                          # capped at 2N lattice points
        mask = m <= hi
        m = torch.where(mask, m, 0)
        i = torch.searchsorted(x, (B + m * A).contiguous()).clamp(1, len(x) - 1)
        smooth = smoothness(x, own) if mu else 0
    p = B + m * A
    near = torch.where(p - x[i - 1] < x[i] - p, x[i - 1], x[i])
    gaps = ((near - p) ** 2 * mask).sum(-1)
    return fit + (g * gaps).sum(-1) + mu * (g * smooth).sum(-1) + lam * g.sum(-1), z


def disentangle(x, lam=LAMBDA, seed=0, batch=BATCH, mu=MU):
    torch.manual_seed(seed)
    x = torch.as_tensor(np.sort(np.asarray(x, float)))
    N = len(x)
    j = torch.randint(0, N - 1, (RESTARTS, K_MAX))                 # start: B at a value, A = gap to one of
    k = (j + torch.randint(1, K_MAX + 1, j.shape)).clamp(max=N - 1)  # the next K_MAX values
    A0 = (x[k] - x[j]).clamp(min=1e-3)
    u = torch.zeros_like(A0, requires_grad=True)                  # B = x_j + u * A0
    a = A0.log().requires_grad_()                                  # A = exp(a)
    s = torch.zeros_like(A0, requires_grad=True)                  # g = sigmoid(s)
    params = lambda: (x[j] + u * A0, a.exp(), torch.sigmoid(s))
    opt = torch.optim.Adam([{"params": [u], "lr": 0.05}, {"params": [a], "lr": 0.02}, {"params": [s], "lr": 0.1}])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, SCHEDULE)
    for _ in range(STEPS):
        xb = x[torch.randperm(N)[:batch]]                          # batch of values from the sequence
        loss, _ = loss_fn(x, xb, *params(), lam, mu)
        opt.zero_grad()
        loss.sum().backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        loss, z = loss_fn(x, x, *params(), lam, mu)
    labels = z[loss.argmin()].argmax(0).numpy()
    return np.unique(labels, return_inverse=True)[1]               # used lines -> 0..K-1


def disentangle_algorithm(sequence_entangled):
    a = np.asarray(sequence_entangled, float)
    order = np.argsort(a)
    labels = np.empty(len(a), int)
    labels[order] = disentangle(a[order])
    order = np.lexsort((a, labels))
    return a[order], labels[order], labels


def fit_lambda(lams=(1, 3, 10, 30, 100), seeds=range(1000, 1100)):
    """LAMBDA with the best success on training seeds (disjoint from the benchmark seeds 0..49)."""
    from generator import generate_sample
    from main import MODES, check_disentanglement

    data = []
    for mode in MODES.values():
        for seed in seeds:
            np.random.seed(seed)
            data.append(generate_sample(offset_config=mode))
    score = {lam: np.mean([check_disentanglement(y, disentangle(x, lam)) for x, y in data]) for lam in lams}
    for lam, sc in score.items():
        print(f"lambda {lam:5g}: train success {sc:.1%}")
    return max(score, key=score.get)


if __name__ == "__main__":
    print("example:", disentangle([25.5, 40.0, 51.0, 76.5, 80.0, 102.0, 120.0, 160.0]))
    print("best lambda:", fit_lambda())
