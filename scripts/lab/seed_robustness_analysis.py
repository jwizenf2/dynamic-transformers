"""R1 (hidden-state router per seed/model) and R4 (depth 8 vs 4) of the seed-robustness run.

    PYTHONPATH=scripts/lab python scripts/lab/seed_robustness_analysis.py

Rules: docs/research/seed_robustness_2026-12-04.md (fixed before the runs). R2 uses
``replication_metrics.py`` and R3 ``late_switch_analysis.py --frozen 64 mlp``.

R1: per model, the same 1,520 problems (NESTful [0, 720) + GSM8K test 800); inputs and protocol of
``router_scale.curve`` (mean loop-2 state and mean h_2 − h_1 over the 48 probe tokens plus the
benchmark one-hot; 5 seeds x 5 folds; full training fold only). The MLP is pre-committed: its AUC
for "4 helps" within ±.05 of seed 0's and its rescue AUC (out-of-fold scores among 2-loop
failures, label right at 4) within ±.10 of seed 0's → SUPPORTED. Replicates if SUPPORTED for at
least two of seeds 1, 2 and Ouro-1.4B.

R4: per seed, NESTful [0, 720) accuracy at 8 loops minus at 4 loops (greedy, joined by id), paired
bootstrap 90% interval (2,000 resamples, seed 0); SUPPORTED if the upper bound < −.10. Seed 0 on
the same 720 (``depth_extrapolation`` rows) is reported for reference.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import router_scale as rs

S0 = "ouro-chain-depth-v3"
MODELS = {
    "seed0": [
        ("nestful", "test", f"{S0}_nestful", f"{S0}_nestful_hid"),
        ("nestful", "test", f"{S0}_nestful240", f"{S0}_nestful240_hid"),
        ("gsm8k", "test", f"{S0}_gsm8k", f"{S0}_gsm8k_hid"),
    ],
    **{
        key: [
            ("nestful", "test", f"{name}_nestful", f"{name}_nestful_hid"),
            ("gsm8k", "test", f"{name}_gsm8k", f"{name}_gsm8k_hid"),
        ]
        for key, name in (
            ("seed1", "chain-depth-v3-s1"),
            ("seed2", "chain-depth-v3-s2"),
            ("ouro14", "ouro14-chain-depth-v3"),
        )
    },
}
D8 = {
    "seed0": (
        [f"{S0}_nestful", f"{S0}_nestful240"],
        [f"{S0}_nestful_deep", f"{S0}_nestful240_deep"],
    ),
    "seed1": (["chain-depth-v3-s1_nestful"], ["chain-depth-v3-s1_nestful_d8"]),
    "seed2": (["chain-depth-v3-s2_nestful"], ["chain-depth-v3-s2_nestful_d8"]),
}


def r1() -> dict:
    rs.SIZES = (None,)
    out = {}
    for key, parts in MODELS.items():
        rs.PARTS = parts
        rows = rs.load()
        x = rs.features(rows)
        y = np.array([r["y"][2] == 0 and r["y"][4] == 1 for r in rows], float)
        c = rs.curve(rows, x, y)
        out[key] = {
            "n": c["n"],
            "by_bench": c["by_bench"],
            "helps_rate": c["helps_rate"],
            "auc_full": {m: v["full"]["mean"] for m, v in c["curves"].items()},
            "auc_sd": {m: v["full"]["sd"] for m, v in c["curves"].items()},
            "best": c["best"],
        }
        # rescue AUC of the pre-committed MLP (curve() reports it for its best model only)
        out[key]["mlp_rescue_auc"] = mlp_rescue(rows, x, y)
    ref = out["seed0"]
    for key in ("seed1", "seed2", "ouro14"):
        d_auc = out[key]["auc_full"]["mlp"] - ref["auc_full"]["mlp"]
        d_res = out[key]["mlp_rescue_auc"] - ref["mlp_rescue_auc"]
        out[key]["vs_seed0"] = {
            "auc_diff": d_auc,
            "rescue_diff": d_res,
            "verdict": "SUPPORTED"
            if abs(d_auc) <= 0.05 and abs(d_res) <= 0.10
            else "NOT SUPPORTED",
        }
    n_sup = sum(out[k]["vs_seed0"]["verdict"] == "SUPPORTED" for k in ("seed1", "seed2", "ouro14"))
    out["replicates"] = bool(n_sup >= 2)
    return out


def mlp_rescue(rows, x, y) -> float:
    """Out-of-fold MLP scores (same seeds/folds as ``curve``), rescue AUC averaged over seeds."""
    x = np.hstack([x, rs.onehot(rows)])
    n = len(rows)
    y2 = np.array([r["y"][2] for r in rows])
    vals = []
    for seed in range(rs.SEEDS):
        rng = np.random.default_rng(seed)
        order = rng.permutation(n)
        p = np.zeros(n)
        for f in range(rs.FOLDS):
            te = order[f :: rs.FOLDS]
            tr = np.setdiff1d(order, te)
            a, b = rs.standardise(x[tr], x[te])
            p[te] = rs.mlp(a, y[tr], b, seed * 100 + f)
        fail = y2 == 0
        vals.append(rs.auc(p[fail], y[fail]))
    return float(np.mean(vals))


def runs(folders: list[str], depth: int) -> dict[str, float]:
    out = {}
    for f in folders:
        for r in map(json.loads, open(f"results/router_smoke/{f}/examples.jsonl")):
            k = f"d{depth}_greedy"
            if k in r["runs"]:
                out[r["id"]] = float(r["runs"][k]["correct"])
    return out


def r4() -> dict:
    out = {}
    for key, (shallow, deep) in D8.items():
        a4, a8 = runs(shallow, 4), runs(deep, 8)
        ids = [i for i in a4 if i in a8]
        d = np.array([a8[i] - a4[i] for i in ids])
        rng = np.random.default_rng(0)
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        ci = [float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]
        out[key] = {
            "n": len(ids),
            "acc_d4": float(np.mean([a4[i] for i in ids])),
            "acc_d8": float(np.mean([a8[i] for i in ids])),
            "d8_minus_d4": float(d.mean()),
            "ci90": ci,
            "verdict": "SUPPORTED" if ci[1] < -0.10 else "NOT SUPPORTED",
        }
    return out


def main() -> None:
    report = {"R4_depth8": r4(), "R1_hidden_router": r1()}
    out = Path("results/seed_robustness")
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, default=float)
    (out / "r1_r4.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
