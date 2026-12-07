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
| `hybrid/disentangler_kmeans_v2.py` | k-lines over rank positions: local search (move / swap) from smart-initialized restarts, K grown from 1 |
| `k-means-visualization.ipynb` | step-by-step visualization of hybrid_kmeans_v2 (toy example and a harder one); exports slides and a movie to `hybrid/viz_kmeans_v2/` |
| `main.py` | benchmark: success rate and timing, both modes |
| `tests/` | pytest, without and with offset |

Code in `human/` is written by a person. Code in `agent/` is a neural-network baseline for comparison.

## human v2

human_v2 is a generalization of human_v1. v1 checks `a[k] ≈ i * a[j]`, so it assumes the series starts at 0 and its step equals the first value `a[j]`. v2 checks differences `a[k] - a[j] ≈ m * d` and finds `d` by voting, so the start can be anything. With start = 0, the difference from 0 to `a[j]` is the step, which gives v1 back.

1. Differences `a[j] - a[i]` cancel the series start.
2. Each difference `D` votes `D / m`, `m = 1..10`, weight `1 / m`; histogram peaks are candidate steps.
3. A step is accepted by the longest chain `x -> x + d` (graph connected components); the series is removed and voting repeats, so K is found without being given.
4. Refinement: each value joins the series with the nearest predicted neighbour `P_k ± d_k`; noise sigma is re-estimated from in-series gaps and the tolerance only shrinks; unassigned values are voted again and may form new series.

## hybrid kmeans v2

hybrid_kmeans_v2 does not use human_v2. It is k-means where each cluster is a line instead of a point.

1. A series of length n is the line `x = B + i * A` over its rank positions `i = 0..n-1` (sorted values, no gaps). Its cost is the SSE of the least-squares fit; the cost of a split is the sum over series.
2. For a fixed K, a split is improved by local search: move one value to another series, or swap two values between series, while the cost falls. The best of `RESTARTS = 16` searches is kept.
3. Smart initialization: `RESTARTS * INIT_SAMPLES` (16 × 16) random splits with any cluster sizes are sampled (positions follow as ranks) and scored by the cost; local search starts only from the `RESTARTS` cheapest. Same accuracy as plain random starts, about 25 % faster on average and with shorter worst cases.
4. K starts at 1 and grows while K + 1 cuts the cost by at least half (`MIN_GAIN`). It stops early once the residual RMS is below `NOISE_RMS = 0.5`, which is set from the generator's noise level.
5. Every series needs at least 3 values (`MIN_LEN`), since a line through 2 points always fits exactly.

## Run

```bash
pip install -r requirements.txt
python main.py                      # 50 seeds, 5 s budget per algorithm and mode
python main.py --seeds 200 --budget 30 --algorithms human_v2 agent_v3 --modes offset
python main.py --noise 0 --budget 300      # noise uniform in [0, noise), default 1
pytest -q
```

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
| hybrid_kmeans_v2 | **94%** | **88%** | 98% | 94% | 180–210 |

Success = exact one-to-one label match. The generator gives all series in a sample the same length (4–20), but no algorithm uses that.
agent_v3 takes about 2 s per sample, so the default 5 s budget stops it after a few seeds.
hybrid_kmeans_v2 averages about 0.2 s but its worst samples take 1.5–2.2 s, so the default 5 s budget also cuts it short.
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
| hybrid_kmeans_v2 | 98% / 94% | 96% / **92%** | **94%** / **88%** | 80% / **78%** | **74%** / **66%** |

hybrid_kmeans_v2 is best or tied with offset from a = 0.5 up and degrades slowest (74% / 66% at a = 4), but it is about 20× slower than hybrid_kmeans (0.2–0.75 s mean, up to 4.6 s per sample at a ≥ 2). Without noise it loses 2–4 points to the best. Without offset, hybrid_kmeans is best or tied up to a = 1 and stays fast. agent_v2 collapses at a = 4 and slows to about 1.2 s per sample.

## Equal vs different series lengths (noise a = 1, 50 seeds)

`generate_sample` gives all series one length. Here each series draws its own length in 4–20 (`np.random.randint(4, 21, size=K)`, otherwise the same generator). Cells: no_offset / offset. Best per column in bold.

| algorithm | equal lengths | different lengths |
|---|---|---|
| human_v2 | 80% / 68% | 76% / 80% |
| agent_v2 | 92% / 82% | **94%** / **92%** |
| agent_v3 | 64% / 54% | 54% / 54% |
| agent_v4 | 82% / 78% | 86% / 82% |
| hybrid_kmeans | **94%** / 78% | 86% / 82% |
| hybrid_kmeans_v2 | **94%** / **88%** | 90% / 88% |
