# progression-deinterleaving

Split a sorted mix of noisy arithmetic progressions back into its series, without knowing K, steps or noise.

## Layout

| Path | Content |
|---|---|
| `generator.py` | `generate_sample(..., offset_config=None)`; `offset_config=(lo, hi)` adds a random start per series |
| `human/disentangler.py` | v1: multiples of `a[j]` |
| `human/disentangler_v2.py` | v2: difference voting + adaptive per-series tolerance |
| `agent/` | baseline versions written by a neural network (LLM) |
| `hybrid/disentangler_kmeans.py` | human_v2 + k-lines refinement (Hungarian matching to slots), written by an agent from the author's idea |
| `hybrid/disentangler_klines.py` | k-lines over rank positions: local search (move / swap) from smart-initialized restarts, K grown from 1 |
| `_dev/klines-visualization.ipynb` | step-by-step visualization of klines (toy example and a harder one); exports slides and the movie human v1 → human v2 → klines to `hybrid/viz_klines/` |
| `_dev/v1-visualization.ipynb`, `_dev/v2-visualization.ipynb` | step-by-step visualization of human v1 / v2; frames for the movie in `human/viz_v1/`, `human/viz_v2/` |
| `main.py` | benchmark: success rate and timing, both modes |
| `tests/` | pytest, without and with offset |

Code in `human/` is written by a person. Code in `agent/` is a neural-network baseline for comparison.

## human v2

human_v2 is a generalization of human_v1. v1 checks `a[k] ≈ i * a[j]`, so it assumes the series starts at 0 and its step equals the first value `a[j]`. v2 checks differences `a[k] - a[j] ≈ m * d` and finds `d` by voting, so the start can be anything. With start = 0, the difference from 0 to `a[j]` is the step, which gives v1 back.

1. Differences `a[j] - a[i]` cancel the series start.
2. Each difference `D` votes `D / m`, `m = 1..10`, weight `1 / m`; histogram peaks are candidate steps.
3. A step is accepted by the longest chain `x -> x + d` (graph connected components); the series is removed and voting repeats, so K is found without being given.
4. Refinement: each value joins the series with the nearest predicted neighbour `P_k ± d_k`; noise sigma is re-estimated from in-series gaps and the tolerance only shrinks; unassigned values are voted again and may form new series.

## klines

klines does not use human_v2. It is k-means where each cluster is a line instead of a point.

1. A series of length n is the line `x = B + i * A` over its rank positions `i = 0..n-1` (sorted values, no gaps). Its cost has two parts: the **line** part, the SSE of the least-squares fit, and the **equidistance** part, `W_GAP = 1` times the SSE of its consecutive gaps around their mean gap (0 for an arithmetic progression). The cost of a split is the sum over series.
2. For a fixed K, a split is improved by local search. First batch moves (best improvement): every value's best single move is scored against the current split and the `BATCH_M = 4` best are applied at once; if that does not lower the cost (moves interact through the ranks), the batch is halved, down to one move. Then single moves (one value to another series) and swaps (two values between series) while the cost falls. The best of `RESTARTS = 16` searches is kept.
3. Smart initialization: `RESTARTS * INIT_SAMPLES` (16 × 16) random splits with any cluster sizes are sampled (positions follow as ranks) and scored by the cost; local search starts only from the `RESTARTS` cheapest. Same accuracy as plain random starts, about 25 % faster on average and with shorter worst cases.
4. K starts at 1 and grows while K + 1 cuts the cost by at least half (`MIN_GAIN`). It stops early once the residual RMS of the line part alone is below `NOISE_RMS = 0.5`, which is set from the generator's noise level (the equidistance part is not residual noise, so it is left out of that test).
5. Every series needs at least 3 values (`MIN_LEN`), since a line through 2 points always fits exactly.

## Run

```bash
pip install -r requirements.txt
python main.py                      # 50 seeds, 5 s budget per algorithm and mode
python main.py --seeds 200 --budget 30 --algorithms human_v2 agent_v3 --modes offset
python main.py --noise 0 --budget 300      # noise uniform in [0, noise), default 1
pytest -q
```

## Benchmark data

Every sample comes from `generate_sample` in `generator.py`, seeded with `np.random.seed(seed)` for `seed = 0..49` (`--seeds`). Series k is `offset_k + n * step_k + noise`, `n = 1..size`; the values of all series are mixed and sorted.

| parameter | argument | default | drawn |
|---|---|---|---|
| number of series K | `sequence_count_config` | `(1, 3)` | integer, uniform in [1, 3] |
| series length | `sequence_size_config` | `(4, 20)` | integer, uniform in [4, 20], one length for all series of a sample |
| step | `sequence_step_config` | `(10, 100)` | float, uniform in [10, 100), per series |
| noise | `noise_level_config` | `(0, 1.0)` | float, uniform in [0, a) per value; `a` = `--noise`, default 1 |
| offset | `offset_config` | `None` | mode `no_offset`: 0 (series starts at its step); mode `offset`: `(0, 100)`, uniform per series |

So a sample has 4–60 values. The "different lengths" table below draws one length per series (`np.random.randint(4, 21, size=K)`); the "longer sequences" table uses `sequence_size_config = (20, 40)` and `(40, 60)` with the offset mode.

## Results (50 seeds, `--budget 300`)

Noise is uniform in [0, 1) per value (`python main.py`); `--noise 0` turns it off. Best value per column in bold.

| algorithm | noise, no_offset | noise, offset | no noise, no_offset | no noise, offset | mean ms |
|---|---|---|---|---|---|
| human_v1 | 36% | 0% | **100%** | 0% | **0.2–1.5** |
| human_v2 | 80% | 68% | 98% | **96%** | 10–11 |
| agent_v2 | 92% | 82% | **100%** | **96%** | 215–220 |
| agent_v3 | 64% | 54% | 68% | 64% | 2100–2250 |
| agent_v4 | 82% | 78% | 94% | 94% | 4 |
| hybrid_kmeans | **94%** | 78% | **100%** | **96%** | 10–11 |
| klines | **94%** | **88%** | 98% | **96%** | 165–210 |

Success = exact one-to-one label match. The generator gives all series in a sample the same length (4–20), but no algorithm uses that.
agent_v3 takes about 2 s per sample, so the default 5 s budget stops it after a few seeds.
klines averages about 0.2 s but its worst samples take 1.2–2 s, so the default 5 s budget also cuts it short.
human_v2 failures without noise come mostly from near-integer step ratios (harmonics).

## Degradation with noise (`python main.py --noise a --budget 300`, 50 seeds)

Noise is uniform in [0, a) per value, its standard deviation is sigma = a / sqrt(12). Cells: no_offset / offset. Best per mode in bold.

| algorithm | a = 0 | a = 0.5 (sigma 0.14) | a = 1 (sigma 0.29) | a = 2 (sigma 0.58) | a = 4 (sigma 1.15) |
|---|---|---|---|---|---|
| human_v1 | **100%** / 0% | 42% / 0% | 36% / 0% | 28% / 0% | 22% / 0% |
| human_v2 | 98% / **96%** | 90% / 78% | 80% / 68% | 60% / 48% | 38% / 34% |
| agent_v2 | **100%** / **96%** | 94% / 90% | 92% / 82% | **82%** / 76% | 24% / 20% |
| agent_v3 | 68% / 64% | 64% / 58% | 64% / 54% | 58% / 56% | 22% / 24% |
| agent_v4 | 94% / 94% | 92% / 82% | 82% / 78% | 56% / 50% | 10% / 10% |
| hybrid_kmeans | **100%** / **96%** | **98%** / **92%** | **94%** / 78% | 80% / 54% | 60% / 46% |
| klines | 98% / **96%** | 96% / **92%** | **94%** / **88%** | **82%** / **78%** | **74%** / **66%** |

klines is best or tied with offset at every noise level and degrades slowest (74% / 66% at a = 4), but it is about 20× slower than hybrid_kmeans (0.17–0.76 s mean, up to 5 s per sample at a ≥ 2). Without noise and without offset it is 2 points below the best (98% vs 100%). Without offset, hybrid_kmeans is best or tied up to a = 1 and stays fast. agent_v2 collapses at a = 4 and slows to about 1.2 s per sample.

## Equal vs different series lengths (noise a = 1, 50 seeds)

`generate_sample` gives all series one length. Here each series draws its own length in 4–20 (`np.random.randint(4, 21, size=K)`, otherwise the same generator). Cells: no_offset / offset. Best per column in bold.

| algorithm | equal lengths | different lengths |
|---|---|---|
| human_v2 | 80% / 68% | 76% / 80% |
| agent_v2 | 92% / 82% | **94%** / **92%** |
| agent_v3 | 64% / 54% | 54% / 54% |
| agent_v4 | 82% / 78% | 86% / 82% |
| hybrid_kmeans | **94%** / 78% | 86% / 82% |
| klines | **94%** / **88%** | 90% / 86% |

## Batch moves on longer sequences (klines, noise a = 1, offset)

Batch size M of the best-improvement phase (before single moves and swaps); "none" = single moves and swaps only. Generator with longer series (`sequence_size_config`), 30 / 20 / 10 seeds. Cells: success, mean / max seconds per sample.

| M | length 4–20 | length 20–40 | length 40–60 |
|---|---|---|---|
| none | 25/30, 0.23 / 2.2 s | 14/20, 2.84 / 16.8 s | 9/10, 7.09 / 27.8 s |
| 1 | 25/30, 0.18 / 1.1 s | 14/20, 1.64 / 6.2 s | 9/10, 7.14 / 21.4 s |
| **4 (default)** | 25/30, 0.19 / 1.0 s | 15/20, 1.72 / 7.5 s | 9/10, 6.50 / 16.7 s |
| 16 | 24/30, 0.20 / 1.4 s | 14/20, 2.21 / 16.2 s | 9/10, 8.12 / 46.8 s |
| N / 4 | 22/30, 0.38 / 3.4 s | 14/20, 1.91 / 12.3 s | 8/10, 7.74 / 34.4 s |

Batches of a few moves converge faster and cut the worst cases; large batches move many ranks at once, fail and get halved repeatedly, so they are slower. For 40–60 values the O(N²) swap pass dominates the time.
