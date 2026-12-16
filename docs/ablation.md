# Ablation of the miner (weeks 11-12)

`python -m rmslices.ablation` (about 5 min on 4 cores) moves one design choice at a time away
from the default and scores every configuration three ways:

- **Planted:** the same 50 semi-synthetic tasks for every configuration (`baselines.planted_tasks`).
  Labels are resampled from RM-Gemma-2B's per-subset error rates, plus extra error delta on a
  random 2-condition slice with 3-10% support. Numeric thresholds are drawn at a random quantile,
  not at the miner's bin edges. Recovered = a significant slice with Jaccard >= 0.5 to the truth.
  The delta = 0 runs give the false-alarm rate.
- **Real:** all 105 usable RMs on RewardBench: significant slices per RM, their mean excess error
  over the subset baseline, and the share of holdout pairs they cover.
- **Shuffled:** the same 105 RMs with labels shuffled within subsets: the share of RMs with any
  significant slice. BH makes this about 5% if the test is calibrated.

Default: quality exponent a = 0.5, depth 2, minimum support 30, 5 quantile bins per feature,
beam width 30, split seed 0. Raw rows: `results/ablation/runs.csv`. Table: `results/ablation/summary.csv`.

| configuration | recovered, +10 pts | recovered, +20 pts | false alarm, planted null | significant / RM | excess (pts) | coverage | false alarm, shuffled RMs |
|---|---|---|---|---|---|---|---|
| **default** | 0% | **66%** | 2% | 11.6 | 12.7 | 0.35 | 5.7% |
| a = 0.25 | 0% | 56% | 4% | 9.4 | 17.9 | 0.17 | 9.5% |
| a = 0.75 | 2% | 46% | 4% | 12.3 | 7.7 | 0.60 | 4.8% |
| a = 1 (WRAcc, old default) | 0% | 16% | 4% | 11.9 | 4.8 | 0.75 | 6.7% |
| depth 1 | 6% | 16% | 2% | 5.9 | 6.2 | 0.56 | 5.7% |
| depth 3 | 2% | 48% | 10% | 12.5 | 15.7 | 0.24 | 4.8% |
| min support 15 | 0% | 64% | 4% | 11.4 | 13.9 | 0.33 | 3.8% |
| min support 60 | 4% | 66% | 2% | 12.1 | 11.7 | 0.37 | 6.7% |
| 3 bins | 6% | 52% | 6% | 11.8 | 11.5 | 0.40 | 5.7% |
| 10 bins | 0% | 76% | 0% | 11.9 | 14.1 | 0.32 | 7.6% |
| beam width 10 | 2% | 64% | 4% | 11.6 | 12.6 | 0.33 | 4.8% |
| beam width 100 | 0% | 66% | 2% | 11.5 | 12.8 | 0.35 | 8.6% |
| split seed 1 | 2% | 60% | 6% | 11.2 | 13.9 | 0.32 | 8.6% |
| split seed 2 | 6% | 64% | 2% | 11.8 | 12.7 | 0.37 | 4.8% |

Paired McNemar tests against the default on the +20-pt tasks (wins / losses for the variant):

| variant | wins | losses | p |
|---|---|---|---|
| a = 1 | 0 | 25 | < 0.001 |
| a = 0.75 | 2 | 12 | 0.013 |
| a = 0.25 | 1 | 6 | 0.125 |
| depth 1 | 0 | 25 | < 0.001 |
| depth 3 | 2 | 11 | 0.022 |
| 10 bins | 11 | 6 | 0.33 |
| 3 bins | 3 | 10 | 0.09 |
| min support 15 / 60, beam width 10 / 100, seeds 1 / 2 | 0-5 | 0-6 | >= 0.5 |

## What it shows
1. **The quality exponent matters most.** WRAcc (a = 1) recovers 16% of planted slices against
   66% for a = 0.5 (25 losses, 0 wins). It picks broad supersets: 0.75 of the holdout covered at
   4.8 pts excess. a = 0.25 swings the other way, to small, extreme slices (17.9 pts, 17% coverage),
   and has the highest shuffled false-alarm rate (9.5%). a = 0.5 is the default.
2. **Depth 2 is right.** Depth 1 cannot express a 2-condition slice. Depth 3 recovers less (48%),
   because a third condition usually carves the planted slice down, and it has the highest planted
   false-alarm rate (10%).
3. **Minimum support, beam width and the split seed barely matter** (recovery within 60-66%).
   The miner is not tuned to one split.
4. **Binning is a mild knob.** 10 bins recovered 76% against 66%, but the paired test is not
   significant (11 wins, 6 losses, p = 0.33). It also costs 1.5x the run time and has a slightly
   higher shuffled false-alarm rate. The default stays at 5. Picking the best of 14 configurations
   on the same 50 tasks would inflate the reported number anyway.
5. **The test stays calibrated.** Across all configurations, the shuffled false-alarm rate is
   3.8-9.5% of RMs (binomial SE ~2.2 points around 5% with 105 RMs). The planted null is 0-10%
   (SE ~3 points with 50 tasks).
6. **No configuration finds +10-pt slices** of 3-10% support (0-6%). That is the detection limit
   of RewardBench's 1,490 holdout pairs, not a tuning problem.
