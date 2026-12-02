# Router scale-up on GSM8K train, and GSM8K for seeds 1 and 2 (pre-registered 2026-11-22)

Background (`router_nonlinear_2026-11-18.md`): with loop-1/2 hidden states of the 48-token
probe, an MLP router reaches AUC .664 for "4 loops help" at ~2,025 training problems (2,531 in
total), still rising ~.03 per doubling; extrapolated, ~8,000 problems would give ~.72. The
pre-registered rule said a large collection was not worthwhile (.664 < .70); the authors chose to
run it anyway to measure the curve rather than extrapolate it. This is that run, plus GSM8K test
for training seeds 1 and 2, so the second benchmark covers all three seeds like NESTful.

## Data (`run_stages.py --plan router-scale`, one job, sequential)

1. GSM8K test (800, depth-balanced order) for chain v3 seeds 1 and 2: greedy dialogues at 2, 4, 6
   loops, the 48-token probe, and the full-plan condition at 2 and 4 loops (as seed 0's
   `gsm8k-p4` stages, without depths 1 and 3).
2. GSM8K train (openai/gsm8k @ 740312a, `make_gsm8k.py --split train`: 5,510 of 7,473 problems
   kept by the same conversion and filters as the test split; 2–15 calls), chain v3 seed 0, in
   chunks of 1,000: greedy dialogues at 2 and 4 loops (`router_smoke.py`), then the 48-token probe
   with loop-1/2 hidden states on the same requests (`router_probe2.py --hidden`). No model is
   fine-tuned on GSM8K train; it only supplies router labels. GSM8K train and test are disjoint
   by construction of the dataset. The depth-balanced order interleaves dependency depths over the
whole file, so the late chunks hold mostly 2–3-deep problems; an early stop gives a sample deeper
than GSM8K overall (reported if it happens).

With the existing 2,531 problems (NESTful [0, 1200), GSM8K test 800, MathQA 531), 8,041 problems
have hidden states and 2-/4-loop outcomes.

## Analysis 1: the learning curve (answers "do we reach .72?")

Exactly the follow-up protocol of `router_nonlinear.py --hidden-followup` (inputs: mean loop-2
state and mean h_2 − h_1 over the probe tokens plus the benchmark one-hot; label "4 helps" =
wrong at 2, right at 4; PCA32/PCA64-logistic and the MLP; 5 seeds x 5 folds over problems), on all
8,041 problems, training sizes 250, 500, 1,000, 2,000, 4,000 and the full fold (~6,430).

Reading: the best model's mean AUC at full size >= .72 means the extrapolation held; below it, the
curve flattened. Reported with the seed sd, per-benchmark AUC of the out-of-fold scores, and the
rescue AUC (4 right among 2-loop failures). The earlier analyses put the AUC a router needs to
match fixed-4 at ~0.8x compute near .75.

## Analysis 2: held-out routing (does the bigger router beat the random mix?)

Router trained only on GSM8K train + MathQA (6,041 problems; no benchmark one-hot): the MLP,
fixed now (the best hidden-state model of the 2026-11-18 follow-up), not chosen by Analysis 1,
whose cross-validation includes the test problems. Policy (as `router_confirm2`): start at 2 loops;
escalate the requests scoring above a threshold; cost stay 2·T_2, escalate 4·T_4 + 2·48 (probe),
T = prompt + generated tokens of the greedy dialogue at that depth. The threshold is fixed on the
training set from out-of-fold scores (5 folds) so that the policy spends 0.85x of fixed-4 cost
there; it is applied unchanged to the test sets.

* Primary: GSM8K test (800, in distribution for the training labels). Gain = policy accuracy
  minus the best random mix of fixed depths at the policy's realised cost (upper concave hull of
  fixed 1–4 loops, as `router_confirm2`; if the cost exceeds fixed-4's, the difference from
  fixed-4); paired bootstrap 90% interval over
  requests (scores fixed, 2,000 resamples, seed 0). CONFIRMED if the lower bound > 0, else NOT
  CONFIRMED.
* Secondary: the same on NESTful [0, 1200) (cross-benchmark); the gain against the 2–4 chord;
  a quantile threshold (escalate the same share of test requests as the out-of-fold training
  policy did), since a refitted MLP's score scale can shift the realised cost; AUC on each test
  set; the accuracy-cost curve over all thresholds; the oracle 2-vs-4 router.

Code: a new `scripts/lab/router_scale.py` (reusing `router_nonlinear`'s loading, MLP and
training), so the published `router_nonlinear.py` numbers are untouched (its SOURCES, one-hot
width and RNG sequence over SIZES stay as they were). GSM8K train rows get the GSM8K benchmark
one-hot and a separate split field for Analysis 2's train/test selection.

Review before queueing (2026-11-22, applied): model pre-committed instead of selected on data
that includes the test sets; the baseline kept as the 1–4 hull of the earlier confirmation (the
chord would be softer); quantile threshold added as a secondary; analysis code separated.

## Analysis 3: GSM8K on three seeds

`replication_metrics.py` for seeds 1 and 2 on GSM8K (`--tasks results/gsm8k/test_tasks.jsonl
--nestful-tag gsm8k --plan-tag gsm8k_plan_full --start 0 --n 800`), predictions P1–P5 with the
rules of `replication_2026-11-04.md`; a prediction replicates on GSM8K if SUPPORTED for at least
two of the three seeds (seed 0 supported all five).

## Cost

From the earlier GSM8K job (~1.7 s per request-loop on the lab), ~6 h per seed for step 1 and
~10 s per request for 2 + 4 loops, so ~16–18 h for GSM8K train: ~29 h in total. Each train chunk is
usable on its own if the run is stopped early; the analyses then use the chunks that finished.

## Results, Analysis 3 (job be26f74b, 2026-11-24; `results/replication/gsm8k_s{1,2}.json`)

GSM8K test (800) for chain v3 seeds 1 / 2: accuracy at 2/4/6 loops .598/.785/.789 and
.600/.776/.785; with the full plan at 2/4 .954/.983 and .944/.978.

| Prediction | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| P1 formulation share | ✓ .92 | ✓ .92 | ✓ .89 |
| P2 compounding (6–8 minus 2–3 calls) | ✓ +.254 | ✓ +.320 (CI +.235 to +.407) | ✓ +.178 (CI +.104 to +.254) |
| P3 plan ablation | ✓ +.109 | ✓ +.159 (CI +.130 to +.188) | ✓ +.143 (CI +.115 to +.170) |
| P4 stability (right at 6) | ✓ .79 | ✓ .90 | ✓ .81 |
| P5 rescue AUC <= .72 | ✓ .61 | ✓ .53 | ✓ .50 |

All five predictions replicate on GSM8K on all three seeds; no collapse from 4 to 6 loops (+.004,
+.009). The GSM8K-train stages of the same job failed before any GPU work (a query containing
U+2028, split by `str.splitlines()` when loading the tasks); fixed (readers split on "\n" only;
the test-set order is unchanged) and requeued alone as job e84e11bd (`--plan router-scale-train`).

## Results, Analyses 1 and 2 (job e84e11bd, finished 2026-11-29; `results/router_scale/report.json`)

All 5,510 GSM8K-train problems labelled with hidden states; 8,041 problems in total (NESTful 1,200,
GSM8K 6,310, MathQA 531; "4 helps" 17.7%).

Analysis 1, AUC for "4 helps" (mean over 5 seeds, sd <= .004 from 2,000 on), training size
250 / 500 / 1,000 / 2,000 / 4,000 / full (~6,430):

| Model | 250 | 500 | 1,000 | 2,000 | 4,000 | full |
|---|---|---|---|---|---|---|
| PCA32-logistic | .638 | .657 | .673 | .687 | .694 | .698 |
| PCA64-logistic | .617 | .644 | .662 | .684 | .693 | .699 |
| MLP | .616 | .644 | .663 | .685 | .699 | .706 |

Best (MLP) .706: below .72, the extrapolation did not hold. The curve flattens: +.022 from 1,000
to 2,000, +.014 to 4,000, +.007 to ~6,430. Out-of-fold AUC by benchmark: GSM8K .718, NESTful .652,
MathQA .635. Rescue AUC (4 right among 2-loop failures) .566: the router mostly predicts which
requests fail at 2 loops, not which ones 4 loops rescue.

Analysis 2, held out (MLP trained on GSM8K train + MathQA, 6,041 problems, out-of-fold AUC .712;
threshold at 0.85x fixed-4 cost on training, 64.8% escalated):

| Test set | AUC | rescue AUC | policy accuracy (cost) | gain vs 1–4 hull (90% CI) | vs 2–4 chord (90% CI) |
|---|---|---|---|---|---|
| GSM8K test (primary) | .693 | .474 | .748 (0.87x) | −.003 (−.015 to +.009) | +.024 (+.015 to +.033) |
| GSM8K, quantile threshold | | | .739 (0.85x) | −.009 (−.024 to +.004) | +.022 (+.012 to +.032) |
| NESTful [0, 1200) | .624 | .540 | .518 (0.90x) | +.001 (−.008 to +.009) | +.007 (−.000 to +.014) |
| NESTful, quantile threshold | | | .516 (0.85x) | +.008 (−.004 to +.020) | +.017 (+.008 to +.025) |
| Oracle 2-vs-4 (GSM8K / NESTful) | | | .799 (0.61x) / .576 (0.59x) | +.137 / +.141 | +.160 / +.146 |

Fixed depths, GSM8K: 1–4 loops .295 / .605 / .738 / .764 at 0.26 / 0.50 / 0.75 / 1.0x; NESTful .186
/ .407 / .488 / .537.

Primary: NOT CONFIRMED (GSM8K gain over the 1–4 hull −.003, CI −.015 to +.009); NESTful NOT
CONFIRMED. Secondary: the router does beat the random 2/4-loop mix (GSM8K +.024, CI excludes 0;
NESTful +.017 with the quantile threshold), but not fixed 3 loops, which sits above that chord at
the same cost. The threshold transferred well within GSM8K (0.87x realised vs 0.85x target).

Reading: with 6,000 training problems the hidden-state router is the first to beat a fixed 2/4
mix on held-out problems, by about 2 points, but running every request at 3 loops is as good, so
per-request routing still adds nothing over choosing one intermediate depth. The learning curve
flattens near .70, short of the ~.75 needed, and the router detects 2-loop failure rather than
rescuability (rescue AUC .47–.57), consistent with the late-switch and window analyses.
