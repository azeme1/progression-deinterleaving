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
3. A step is accepted by the longest chain `x -> x + d` (graph connected components); the series is removed and voting repeats, so K is found without being given. A chain holds one value per lattice slot `B + n * d`. Where it reaches two values (harmonics: 42.72 = 4 × 10.68 next to 42.80), it keeps the one on its line and leaves the other for its own series.
4. Refinement: each value joins the series with the nearest predicted neighbour `P_k ± d_k`; noise sigma is re-estimated from in-series gaps and the tolerance only shrinks; unassigned values are voted again and may form new series.

## klines

klines does not use human_v2. It is k-means where each cluster is a line instead of a point.

1. A series of length n is the line `x = B + i * A` over its rank positions `i = 0..n-1` (sorted values, no gaps). Its cost is the SSE of the least-squares fit; the cost of a split is the sum over series.
2. For a fixed K, the cost is minimized by coordinate descent over the labels: the label of each value is one coordinate. The line parameters A and B are not searched; they are solved in closed form inside every cost evaluation, and a change is kept only if the total cost falls. The lines are refit after every single label change, so this is Hartigan-style k-means. Lloyd-style updates (all labels at once, then refit the lines) collapse to one dense line (about 36 %, `_dev/disentangler_klines_kmeans.py`). Three update rules:
   - batch moves, a greedy block step: every value's best single move is scored against the current split and the `BATCH_M = 4` best are applied at once; if that does not lower the cost (moves interact through the ranks), the batch is halved, down to one move;
   - single moves: one value to another series, values visited in random order;
   - swaps: two values exchange their series, a two-coordinate step for points where no single move helps (e.g. a move would leave a series shorter than `MIN_LEN`).

   The cost strictly falls over a finite set of splits, so the search stops, at a local minimum with respect to moves and swaps. The best of `RESTARTS = 16` searches is kept. In the benchmark the search itself is rarely the problem: of 74 failures over all noise levels, only 1 is a split the search missed; the rest come from the cost or from the choice of K.
3. Smart initialization: `RESTARTS * INIT_SAMPLES` (16 × 16) random splits with any cluster sizes are sampled (positions follow as ranks) and scored by the cost; local search starts only from the `RESTARTS` cheapest. Same accuracy as plain random starts, about 25 % faster on average and with shorter worst cases.
4. K starts at 1 and grows while a larger K pays for itself: K → K' is accepted if the cost falls to (K / K')² of the current cost, i.e. a cut of 75 % for 1 → 2 and 56 % for 2 → 3. This is a description-length rule: the extra labels cost N log(K'/K), the better fit saves (N/2) log of the cost ratio. More clusters can always split noise, so a flat 50 % cut accepted too many series at high noise. K + 1 and K + 2 are tried (`LOOKAHEAD = 2`), so a K + 1 that only fits part of the data does not stop the growth. It stops early once the residual RMS is below `NOISE_RMS = 0.5`, which is set from the generator's noise level.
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
| human_v1 | 36% | 0% | **100%** | 0% | **0.2–1.7** |
| human_v2 | 84% | 72% | **100%** | **100%** | 11–12 |
| agent_v2 | 92% | 82% | **100%** | 96% | 190–205 |
| agent_v3 | 64% | 54% | 70% | 64% | 1750–2120 |
| agent_v4 | 82% | 78% | 94% | 94% | 3–4 |
| hybrid_kmeans | 94% | 84% | **100%** | **100%** | 12 |
| klines | **96%** | **88%** | **100%** | 98% | 150–190 |

Success = exact one-to-one label match. The generator gives all series in a sample the same length (4–20), but no algorithm uses that.
agent_v3 takes about 2 s per sample, so the default 5 s budget stops it after a few seeds.
klines averages about 0.15–0.2 s but its worst samples take 1–2 s, so the default 5 s budget also cuts it short.
human_v2 used to fail without noise on near-integer step ratios (harmonics); one value per lattice slot fixed that (98 / 96 → 100 / 100).

## Degradation with noise (`python main.py --noise a --budget 300`, 50 seeds)

Noise is uniform in [0, a) per value, its standard deviation is sigma = a / sqrt(12). Cells: no_offset / offset. Best per mode in bold.

| algorithm | a = 0 | a = 0.5 (sigma 0.14) | a = 1 (sigma 0.29) | a = 2 (sigma 0.58) | a = 4 (sigma 1.15) |
|---|---|---|---|---|---|
| human_v1 | **100%** / 0% | 42% / 0% | 36% / 0% | 28% / 0% | 22% / 0% |
| human_v2 | **100%** / **100%** | 92% / 78% | 84% / 72% | 62% / 48% | 40% / 38% |
| agent_v2 | **100%** / 96% | 94% / 90% | 92% / 82% | 82% / 76% | 24% / 20% |
| agent_v3 | 70% / 64% | 64% / 58% | 64% / 54% | 58% / 56% | 22% / 24% |
| agent_v4 | 94% / 94% | 92% / 82% | 82% / 78% | 56% / 50% | 10% / 10% |
| hybrid_kmeans | **100%** / **100%** | **98%** / **92%** | 94% / 84% | 80% / 68% | 66% / 48% |
| klines | **100%** / 98% | **98%** / **92%** | **96%** / **88%** | **88%** / **84%** | **80%** / **72%** |

klines is best or tied at every noise level from a = 0.5 and degrades slowest (80% / 72% at a = 4), but it is 10–70× slower than hybrid_kmeans (0.15–1.2 s mean, up to 6.6 s per sample at a ≥ 2; its K rule tries K + 2 when K + 1 is rejected, which costs time at high noise). Without noise and with offset it is 2 points below the best (98% vs 100%). hybrid_kmeans is close to klines up to a = 1 and stays fast (12–17 ms). agent_v2 collapses at a = 4 and slows to about 1 s per sample.

## Equal vs different series lengths (noise a = 1, 50 seeds)

`generate_sample` gives all series one length. Here each series draws its own length in 4–20 (`np.random.randint(4, 21, size=K)`, otherwise the same generator). Cells: no_offset / offset. Best per column in bold.

| algorithm | equal lengths | different lengths |
|---|---|---|
| human_v2 | 84% / 72% | 76% / 84% |
| agent_v2 | 92% / 82% | **94%** / **92%** |
| agent_v3 | 64% / 54% | 54% / 54% |
| agent_v4 | 82% / 78% | 86% / 82% |
| hybrid_kmeans | 94% / 84% | 88% / 84% |
| klines | **96%** / **88%** | 90% / 86% |

## Batch moves on longer sequences (klines, noise a = 1, offset)

Batch size M of the best-improvement phase (before single moves and swaps); "none" = single moves and swaps only. Generator with longer series (`sequence_size_config`), 30 / 20 / 10 seeds. Cells: success, mean / max seconds per sample.

| M | length 4–20 | length 20–40 | length 40–60 |
|---|---|---|---|
| none | 25/30, 0.24 / 2.3 s | 14/20, 3.94 / 25.1 s | 9/10, 9.43 / 49.6 s |
| 1 | 25/30, 0.19 / 1.1 s | 14/20, 1.67 / 6.1 s | 9/10, 7.52 / 22.5 s |
| **4 (default)** | 25/30, 0.22 / 1.3 s | 15/20, 2.06 / 13.6 s | 9/10, 6.68 / 17.1 s |
| 16 | 24/30, 0.21 / 1.4 s | 14/20, 2.70 / 25.3 s | 9/10, 11.22 / 75.4 s |
| N / 4 | 22/30, 0.41 / 3.6 s | 14/20, 2.88 / 22.5 s | 8/10, 11.45 / 58.6 s |

Batches of a few moves converge faster and cut the worst cases; large batches move many ranks at once, fail and get halved repeatedly, so they are slower. For 40–60 values the O(N²) swap pass dominates the time.
