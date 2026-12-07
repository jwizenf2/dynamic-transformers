# Seed and model robustness for the single-seed results (pre-registered 2026-12-04)

The analysis predictions P1–P5 hold on three training seeds on NESTful and GSM8K. Four results
rest on chain v3 seed 0 only: the hidden-state router's AUC, the late-switch recovery rate, Ouro-1.4B
on the second benchmark (it was run on NESTful only), and the collapse at 8 loops. This run
replicates them (`run_stages.py --plan seed-robustness`, one sequential job, ~45–50 h).

## Runs

1. Hidden-state probes (`router_probe2 --hidden`, 48 tokens, loop-1/2 states) on already-labelled
   problems: NESTful [0, 720) and GSM8K test (800) for seeds 1 and 2; NESTful [0, 720) for
   Ouro-1.4B (GSM8K after run 2).
2. Ouro-1.4B (chain v3 recipe) on GSM8K test (800): 2, 4, 6 loops, the probe, the full plan at 2
   and 4 loops (as the seeds' GSM8K stages).
3. Depth 8 for seeds 1 and 2 on NESTful [0, 720) (greedy; seed 0 ran depths 5, 6, 8 on the same
   720 in `depth_extrapolation.py`).
4. Late switch (`late_switch.py`, T = 64 and 128) for seeds 1 and 2 on NESTful [0, 720) and GSM8K
   (800), same protocol as seed 0 (longest stage, run last).

## Predictions and rules (decided now, before any of these runs)

R1, hidden-state router (protocol of `router_nonlinear.py --hidden-followup`: mean loop-2 state and
mean h_2 − h_1 over the probe tokens plus the benchmark, PCA32/64-logistic and MLP, 5 seeds x 5
folds), per model on the same 1,520 problems (NESTful [0, 720) + GSM8K 800; seed 0 recomputed on
exactly these): the MLP (pre-committed, seed 0's best; MLP compared with MLP) has a full-size AUC
for "4 helps" within ±.05 of seed 0's, and a rescue AUC (4 right among 2-loop failures) within
±.10 of seed 0's (a fixed <= .72 bound would be trivial: hidden-state rescue AUCs are .47–.57). SUPPORTED per model if
both hold; replicates if SUPPORTED for at least two of the three non-zero models (seeds 1, 2,
Ouro-1.4B), reported for each.

R2, Ouro-1.4B on GSM8K: P1–P5 and P7 with the rules of `replication_2026-11-04.md`
(`replication_metrics.py`). Reported per prediction; together with NESTful this gives Ouro-1.4B on
both benchmarks.

R3, late switch, seeds 1 and 2: `late_switch_analysis.py` with the seed-0 selection frozen
(T = 64, MLP; selected on MathQA, which the seeds lack), per seed and set:
* recovery (share of requests wrong at 2 and right at 4 loops that the switch at T = 64 gets right)
  between .35 and .65 (seed 0: NESTful .52, GSM8K .54);
* the router's gain over the 2/4 mix at <= 0.90x fixed-4 cost has a point estimate <= 0 and a 90%
  upper bound < +.02 (seed 0: −.031 and −.030, whole intervals below 0).
The seed-0 reading (about half recoverable after divergence; no useful late router) replicates if
both hold on both sets for both seeds. Also reported: recovery at T = 128, the validation agreement
(switch before divergence = the stored 4-loop outcome) and the oracle.

R4, depth 8, seeds 1 and 2 on NESTful [0, 720): accuracy at 8 loops is more than .10 below 4 loops
(seed 0 on the same 720: collapse, .198 at 8 vs .504 at 4 on [240, 720)), paired bootstrap 90%
interval of d8 − d4 with upper bound < −.10. SUPPORTED per seed.

Review before queueing (2026-12-04, applied): late_switch.py's resume reader split on
`str.splitlines()` (model texts may contain U+2028), now "\n" only; depth 8 moved before the late
switch so the cheap result is not lost if the job is cut short; R1 pre-commits the MLP and makes
the rescue clause relative; R3's router clause tightened (a lower bound <= 0 alone is a null
prediction); `late_switch_analysis.py` gained `--frozen` and `--out` and skips absent NESTful
folders (re-run on seed 0 reproduces `results/late_switch/analysis.json` exactly).

## Analysis code

`late_switch_analysis.py --model <seed> --base-model <seed> --frozen 64 mlp --out
results/late_switch/analysis_<seed>.json` (sets without data are skipped); a small `router_seed_hidden.py` (reusing `router_scale.py`'s loading and models)
for R1; `replication_metrics.py` for R2; a paired bootstrap of d8 − d4 for R4. Written before the
results and committed separately.

## Results (job 172aee44, finished 2026-12-06, 52.8 h; `results/seed_robustness/r1_r4.json`,
## `results/replication/gsm8k_ouro14.json`, `results/late_switch/analysis_chain-depth-v3-s{1,2}.json`)

R1, hidden-state router on the same 1,520 problems (MLP, mean of 5 seeds x 5 folds):

| Model | "4 helps" rate | AUC MLP | rescue AUC | vs seed 0 (AUC / rescue) | Verdict |
|---|---|---|---|---|---|
| Seed 0 | .179 | .680 | .608 | — | reference |
| Seed 1 | .197 | .662 | .557 | −.018 / −.051 | SUPPORTED |
| Seed 2 | .181 | .686 | .616 | +.006 / +.008 | SUPPORTED |
| Ouro-1.4B | .203 | .630 | .626 | −.050 / +.018 | SUPPORTED (at the edge) |

Replicates (3 of 3). The early hidden-state router ranks "4 helps" at AUC .63–.69 and rescuable
failures at .56–.63 across seeds and model size.

R2, Ouro-1.4B on GSM8K (800): accuracy at 2/4/6 loops .428/.628/.515; full plan at 2/4 .858/.924.
P1 SUPPORTED (.87), P2 SUPPORTED (+.125, CI +.041 to +.210), P3 SUPPORTED (+.134, CI +.100 to
+.168), P5 SUPPORTED (rescue AUC .64); P4 NOT SUPPORTED (.54 of 4-loop fixes right at 6) and P7 NOT
SUPPORTED (6 minus 4 loops −.113, CI −.136 to −.088): the smaller model already degrades at 6
loops, where the 2.6B models are flat, so the stability of the need for depth holds only within
the depths a model can use. With NESTful, Ouro-1.4B supports P1, P2 and P6 on both benchmarks
and P3 and P5 on GSM8K (they missed narrowly on NESTful).

R3, late switch (frozen T = 64, MLP):

| Seed, set | recovery at 64 / 128 | validation | router gain vs 2/4 mix (90% CI) | oracle | R3 |
|---|---|---|---|---|---|
| Seed 0 NESTful (ref.) | .52 / .42 | .987 / .990 | −.031 (−.046 to −.007) | +.07–.11 | — |
| Seed 1 NESTful | .45 / .44 | .980 / .985 | −.042 (−.059 to −.017) | +.083 | ✓ |
| Seed 1 GSM8K | .57 / .37 | .990 / .996 | −.012 (−.032 to +.006) | +.112 | ✓ |
| Seed 2 NESTful | .55 / .45 | .982 / .989 | −.018 (−.032 to +.006) | +.094 | ✓ |
| Seed 2 GSM8K | .57 / .42 | .988 / .992 | −.035 (−.049 to −.005) | +.105 | ✓ |

Replicates on both sets for both seeds: 45–57% of the requests 4 loops fix are still recovered by
switching at 64 trace steps, fewer at 128, and the late router never beats the mix (MLP AUC for
"the switch rescues" .60–.73).

R4, NESTful [0, 720), accuracy at 8 minus 4 loops (paired, 90% CI):

| Seed | 4 loops | 8 loops | d8 − d4 | Verdict |
|---|---|---|---|---|
| Seed 0 (ref.) | .500 | .196 | −.304 (−.336 to −.274) | SUPPORTED |
| Seed 1 | .522 | .103 | −.419 (−.451 to −.388) | SUPPORTED |
| Seed 2 | .494 | .376 | −.118 (−.143 to −.093) | NOT SUPPORTED (upper bound −.093 > −.10) |

Accuracy falls at 8 loops for every seed (all intervals well below 0), but the size varies
(−.12 to −.42); seed 2 misses the pre-registered "more than 10 points" by .007. The paper states
the drop as replicated in sign on three seeds with the magnitude seed-dependent.
