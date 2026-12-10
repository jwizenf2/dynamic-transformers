"""Write paper/numbers.tex: every number quoted in the paper, as a LaTeX macro, read from results.

    python scripts/paper/make_numbers.py

Each macro is computed from a result file written by a pre-registered analysis (see the
docs/research/*.md that produced it), so the text never carries a hand-copied number. Macro names
are letters only (LaTeX); a missing file leaves its macros out and is listed in the header, so the
paper shows an undefined-control-sequence error instead of a stale value.
"""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
OUT = Path("paper/numbers.tex")
macros: dict[str, str] = {}
missing: list[str] = []


def load(path: str):
    p = R / path
    if not p.exists():
        missing.append(path)
        return None
    return json.loads(p.read_text())


def acc(x: float) -> str:
    """Accuracy/share as .xyz (the paper's style for proportions)."""
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "$-$.")


def signed(x: float) -> str:
    s = f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")
    return s


def ci(v: list[float]) -> str:
    return f"{signed(v[0])} to {signed(v[1])}"


def put(name: str, value: str) -> None:
    assert name.isalpha(), name
    macros[name] = value


# Seeds and models on NESTful and GSM8K (replication_metrics.py outputs)
REP = {
    # seed 0 on NESTful [0, 720): the [0, 240) and [240, 720) folders concatenated (same rows)
    "SzeroN": "replication/ouro-chain-depth-v3_nestful0720.json",
    "SoneN": "replication/chain-depth-v3-s1_nestful.json",
    "StwoN": "replication/chain-depth-v3-s2_nestful.json",
    "OoneN": "replication/ouro14-chain-depth-v3_nestful.json",
    "SzeroU": "replication/ouro-chain-depth-v3_nestful720.json",
    "SzeroG": "replication/ouro-chain-depth-v3_gsm8k.json",
    "SoneG": "replication/gsm8k_s1.json",
    "StwoG": "replication/gsm8k_s2.json",
    "OoneG": "replication/gsm8k_ouro14.json",
    "HugN": "replication/huginn-chain_nestful.json",
    "SoneD": "replication/chain-depth-v3-s1_nestful_d6.json",
    "StwoD": "replication/chain-depth-v3-s2_nestful_d6.json",
}
DIGITS = {
    "1": "One",
    "2": "Two",
    "3": "Three",
    "4": "Four",
    "6": "Six",
    "8": "Eight",
    "16": "Sixteen",
    "32": "ThirtyTwo",
    "64": "SixtyFour",
}
for tag, path in REP.items():
    r = load(path)
    if r is None:
        continue
    for d, a in r.get("accuracy", {}).items():
        if d in DIGITS:
            put(f"acc{tag}{DIGITS[d]}", acc(a))
    for d, a in r.get("plan_accuracy", {}).items():
        if d in DIGITS:
            put(f"plan{tag}{DIGITS[d]}", acc(a))
    if "P1_formulation" in r:
        put(f"formShare{tag}", acc(r["P1_formulation"]["share"]))
        put(f"formN{tag}", str(r["P1_formulation"]["n_fixed"]))
    if "P2_compounding" in r and "difference" in r["P2_compounding"]:
        put(f"compound{tag}", signed(r["P2_compounding"]["difference"]))
        put(f"compoundCI{tag}", ci(r["P2_compounding"]["ci90"]))
    if "P3_plan_ablation" in r and "difference" in r["P3_plan_ablation"]:
        put(f"planGain{tag}", signed(r["P3_plan_ablation"]["difference"]))
        put(f"planCI{tag}", ci(r["P3_plan_ablation"]["ci90"]))
    if "P4_stability" in r and "share_right_at_6" in r["P4_stability"]:
        put(f"stable{tag}", acc(r["P4_stability"]["share_right_at_6"]))
    if "P4_stability" in r and "share_right_at_64" in r["P4_stability"]:  # Huginn: 32 -> 64
        put(f"stable{tag}", acc(r["P4_stability"]["share_right_at_64"]))
    if "P5_rescue_limit" in r and "rescue_auc" in r["P5_rescue_limit"]:
        put(f"rescue{tag}", acc(r["P5_rescue_limit"]["rescue_auc"]))
    if "P7_no_collapse" in r and "difference" in r["P7_no_collapse"]:
        put(f"sixMinusFour{tag}", signed(r["P7_no_collapse"]["difference"]))

# Held-out confirmation of the early-signal router (router_confirm2.py)
c = load("router_confirm2/confirm.json")
if c is not None and "primary_0.75x" in c:
    put("confirmGain", signed(c["primary_0.75x"]["gain_vs_random_mix"]))
    put("confirmCI", ci(c["primary_0.75x"]["ci90"]))

# Router scale-up (router_scale.py)
s = load("router_scale/report.json")
if s is not None:
    a1 = s["analysis1_curve"]
    put("scaleN", f"{a1['n']:,}")
    put("scaleAUC", acc(a1["auc_full"]))
    put("scaleRescue", acc(a1["best_rescue_auc_full"]))
    for size, name in (("1000", "OneK"), ("2000", "TwoK"), ("4000", "FourK")):
        put(f"scaleAUC{name}", acc(a1["curves"]["mlp"][size]["mean"]))
    h = s["analysis2_held_out"]
    g = h["gsm8k"]["threshold_policy"]
    put("heldGainHull", signed(g["gain_vs_hull_1_4"]))
    put("heldGainHullCI", ci(g["ci90"]))
    put("heldGainChord", signed(g["gain_vs_chord_2_4"]))
    put("heldGainChordCI", ci(g["ci90_chord"]))
    put("heldOracle", signed(h["gsm8k"]["oracle"]["gain_vs_hull_1_4"]))

# Late switch (late_switch_analysis.py), seed 0 and seeds 1, 2
recover128 = []
for tag, path in (
    ("Szero", "late_switch/analysis.json"),
    ("Sone", "late_switch/analysis_chain-depth-v3-s1.json"),
    ("Stwo", "late_switch/analysis_chain-depth-v3-s2.json"),
):
    r = load(path)
    if r is None:
        continue
    for bench, b in (("nestful", "N"), ("gsm8k", "G")):
        x = r.get(bench, {})
        if "64" not in x:
            continue
        put(f"recover{tag}{b}", acc(x["64"]["recovery"]["wrong_at_2_and_4_right"]))
        if "128" in x:
            recover128.append(x["128"]["recovery"]["wrong_at_2_and_4_right"])
        pr = x.get("primary") or x.get("secondary_test")
        if pr:
            put(f"lateGain{tag}{b}", signed(pr["gain_vs_mix"]))
            put(f"lateCI{tag}{b}", ci(pr["ci90"]))

# Hidden-state router across seeds and model size; depth 8 (seed_robustness_analysis.py)
r = load("seed_robustness/r1_r4.json")
if r is not None:
    for k, t in (("seed0", "Szero"), ("seed1", "Sone"), ("seed2", "Stwo"), ("ouro14", "Oone")):
        v = r["R1_hidden_router"][k]
        put(f"hidAUC{t}", acc(v["auc_full"]["mlp"]))
        put(f"hidRescue{t}", acc(v["mlp_rescue_auc"]))
    for k, t in (("seed0", "Szero"), ("seed1", "Sone"), ("seed2", "Stwo")):
        v = r["R4_depth8"][k]
        put(f"eightAcc{t}", acc(v["acc_d8"]))
        put(f"eightFourAcc{t}", acc(v["acc_d4"]))
        put(f"eightDrop{t}", signed(v["d8_minus_d4"]))
        put(f"eightDropCI{t}", ci(v["ci90"]))

if recover128:
    put("recoverLateMin", acc(min(recover128)))
    put("recoverLateMax", acc(max(recover128)))

# Exit gate in multi-turn dialogues (gate_multiturn_analysis.py)
g = load("gate_multiturn/analysis.json")
if g is not None:
    for bench, b in (("nestful", "N"), ("gsm8k", "G")):
        x = g[bench]
        put(f"promptShare{b}", acc(x["prompt_share_d4"]))
        q = x["q0.5"]
        put(f"gateAcc{b}", acc(q["accuracy"]))
        put(f"gateCost{b}", f"{q['cost_ratio_vs_fixed4']:.2f}")
        put(f"gateSaving{b}", f"{100 * (1 - q['cost_ratio_vs_fixed4']):.0f}\\%")
        put(f"gateExit{b}", f"{q['mean_exit_per_generated_token']:.2f}")
        put(f"gateHull{b}", signed(q["gain_vs_hull_1_4"]))
        put(f"gateHullCI{b}", ci(q["ci90_hull"]))
        put(f"gateVsFour{b}", signed(q["gate_minus_d4"]))
        put(f"gateVsFourCI{b}", ci(q["ci90_gate_minus_d4"]))
        for d in ("1", "2", "3", "4"):
            put(f"fixed{b}{DIGITS[d]}", acc(x["fixed"][d]["accuracy"]))

# Decision window (router_window_hidden.py) and nonlinear routers (router_nonlinear.py)
w = load("router_nonlinear/window_hidden.json")
if w is not None:
    W = w["W_window"]
    for k, name in (
        ("16", "Sixteen"),
        ("64", "SixtyFour"),
        ("192", "OneNinetyTwo"),
        ("256", "Last"),
        ("end", "End"),
    ):
        put(f"winAUC{name}", acc(W[k]["mlp"]["auc_4_helps"]))
        put(f"winTimely{name}", f"{100 * W[k]['timely_share_of_helps']:.0f}\\%")
nl = load("router_nonlinear/report.json")
if nl is not None:
    c = nl["curves_auc_4_helps"]
    put("nlLinear", acc(c["linear"]["full"]["mean"]))
    put("nlMLP", acc(c["mlp"]["full"]["mean"]))
    put("nlSeq", acc(c["sequence"]["full"]["mean"]))
    put("nlInter", acc(c["interactions"]["full"]["mean"]))

# BFCL contrast, seed 0 (bfcl_router.py)
b = load("bfcl_router/report.json")
if b is not None:
    put("bfclAUC", acc(b["2v4"]["auc_helps"]))
    put("bfclAUCCI", f"{acc(b['2v4']['auc_helps_ci90'][0])}--{acc(b['2v4']['auc_helps_ci90'][1])}")
    put("bfclRescue", acc(b["2v4"]["rescue_auc_among_failures"]))
    put("bfclNestfulRef", acc(b["primary"]["nestful_reference"]))

# MathQA leakage audit (make_mathqa_clean_val.py)
m = load("mathqa_lab/validation_clean_stats.json")
if m is not None:
    put("mqaVal", f"{m['validation']:,}")
    put("mqaClean", f"{m['clean']:,}")
    put("mqaLeak", f"{m['validation'] - m['clean']:,}")

# Unseen NESTful slice: requests with 6--8 gold calls (P2's long bucket)
p720 = R / "router_smoke/ouro-chain-depth-v3_nestful720/examples.jsonl"
if p720.exists():
    rows720 = [json.loads(x) for x in p720.read_text().split("\n") if x]
    put("unseenLongN", str(sum(6 <= r["gold_calls"] <= 8 for r in rows720)))

# Retrofitted OLMo-2 pilot (router_smoke rows of huginn_nestful.py), accuracy by recurrences
for bench, b in (("nestful", "N"), ("gsm8k", "G")):
    p = R / f"router_smoke/retrofit-chain_{bench}/examples.jsonl"
    if not p.exists():
        missing.append(str(p))
        continue
    rows = [json.loads(x) for x in p.read_text().split("\n") if x]
    for d in ("2", "4", "8", "16", "32"):
        a = sum(r["runs"][f"d{d}_greedy"]["correct"] for r in rows) / len(rows)
        put(f"retro{b}{DIGITS[d]}", acc(a))

# Chain length of the evaluation slices (gold calls per request)
for folder, b in (
    ("ouro-chain-depth-v3_nestful0720", "N"),
    ("ouro-chain-depth-v3_nestful720", "U"),
    ("ouro-chain-depth-v3_gsm8k", "G"),
):
    p = R / f"router_smoke/{folder}/examples.jsonl"
    if not p.exists():
        missing.append(str(p))
        continue
    calls = sorted(json.loads(x)["gold_calls"] for x in p.read_text().split("\n") if x)
    put(f"medCalls{b}", f"{calls[len(calls) // 2]:g}")
    put(f"longShare{b}", f"{round(100 * sum(c >= 9 for c in calls) / len(calls))}\\%")

# Base rate for P1: formulation share among ALL two-loop failures (fixed or not), and how often
# four loops fix a formulation error vs any other error. Exploratory (not pre-registered).
base, rate_f, rate_o = [], [], []
for tag, path in REP.items():
    if tag in ("HugN", "SoneD", "StwoD"):  # Huginn has no 2/4 pair; D files repeat s1/s2 rows
        continue
    r = load(path)
    if r is None or "2" not in r.get("error_share", {}) or "P1_formulation" not in r:
        continue
    e = r["error_share"]["2"]
    fails = sum(v for k, v in e.items() if k != "correct")
    form = e.get("wrong_plan", 0) + e.get("wrong_operation", 0)
    fixed = r["P1_formulation"]["n_fixed"]
    fixed_form = r["P1_formulation"]["types"].get("wrong_plan", 0) + r["P1_formulation"][
        "types"
    ].get("wrong_operation", 0)
    base.append(form / fails)
    rate_f.append(fixed_form / form)
    rate_o.append((fixed - fixed_form) / (fails - form))
if base:
    put("formBaseMin", acc(min(base)))
    put("formBaseMax", acc(max(base)))
    put("fixRateFormMin", acc(min(rate_f)))
    put("fixRateFormMax", acc(max(rate_f)))
    put("fixRateOtherMin", acc(min(rate_o)))
    put("fixRateOtherMax", acc(max(rate_o)))
    put("fixRateHigherRuns", str(sum(f > o for f, o in zip(rate_f, rate_o, strict=True))))
    put("fixRateRuns", str(len(base)))

lines = [
    "% Generated by scripts/paper/make_numbers.py from results/; do not edit by hand.",
    f"% Missing result files: {', '.join(missing) if missing else 'none'}",
]
lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())]
OUT.write_text("\n".join(lines) + "\n")
print(f"{len(macros)} macros, missing: {missing}")
