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
