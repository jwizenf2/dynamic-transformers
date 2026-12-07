"""Pre-registered analysis of the multi-turn exit-gate runs (gate_retrofit_2026-12-07.md).

    PYTHONPATH=scripts/lab python scripts/lab/gate_multiturn_analysis.py

Per set (NESTful [0, 720), GSM8K test 800; chain v3 seed 0) and threshold q: accuracy, cost in
loop-tokens (prompt tokens x 4 + the exit pass of every generated token; fixed depth d:
d x (prompt + generated tokens) of its own dialogue), the related paper's metric (mean exit pass per
generated token), the gain over the best mix of fixed depths 1–4 (upper concave hull) and over the
2/4-loop chord at the gate's own cost, with paired bootstrap 90% intervals (2,000 resamples, seed
0); whether the request-level mean exit tracks the gold chain length; and the validation rate
(q = 1.0 reproduces the stored 4-loop dialogue).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from router_probe2_analysis import hull_interp

M = "ouro-chain-depth-v3"
SETS = {"nestful": ["_nestful", "_nestful240"], "gsm8k": ["_gsm8k"]}
BUCKETS = ((2, 3), (4, 5), (6, 8), (9, 99))


def load(name: str) -> list[dict]:
    fixed = {}
    for t in SETS[name]:
        for r in map(json.loads, open(f"results/router_smoke/{M}{t}/examples.jsonl")):
            fixed[r["id"]] = r
    rows = []
    for r in map(json.loads, open(f"results/gate_multiturn/{M}_{name}/examples.jsonl")):
        f = fixed[r["id"]]["runs"]
        rows.append(
            {
                "id": r["id"],
                "calls": r["gold_calls"],
                "gate": r["runs"],
                "y": {d: float(f[f"d{d}_greedy"]["correct"]) for d in (1, 2, 3, 4)},
                "c": {
                    d: d * float(f[f"d{d}_greedy"]["prompt_tokens"] + f[f"d{d}_greedy"]["tokens"])
                    for d in (1, 2, 3, 4)
                },
                "d4_texts": f["d4_greedy"]["texts"],
                "prompt_share": f["d4_greedy"]["prompt_tokens"]
                / (f["d4_greedy"]["prompt_tokens"] + f["d4_greedy"]["tokens"]),
            }
        )
    return rows


def gate_cost(g: dict) -> float:
    return 4.0 * g["prompt_tokens"] + g["exit_sum"]


def gains(rows, key, idx) -> tuple[float, float]:
    R = [rows[i] for i in idx]
    acc = np.mean([r["gate"][key]["correct"] for r in R])
    cost = np.mean([gate_cost(r["gate"][key]) for r in R])
    pts = {
        d: (np.mean([r["c"][d] for r in R]), np.mean([r["y"][d] for r in R])) for d in (1, 2, 3, 4)
    }
    if cost > pts[4][0]:
        return float(acc - pts[4][1]), float(acc - pts[4][1])
    hull = hull_interp(list(pts.values()), cost)
    (c2, a2), (c4, a4) = pts[2], pts[4]
    chord = a2 + (a4 - a2) * (cost - c2) / (c4 - c2) if cost >= c2 else a2
    return float(acc - hull), float(acc - chord)


def avg_rank(v: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (for Spearman's correlation)."""
    order = np.argsort(v, kind="stable")
    r = np.empty(len(v))
    r[order] = np.arange(len(v))
    for x in np.unique(v):
        m = v == x
        r[m] = r[m].mean()
    return r


def analyse(rows) -> dict:
    n = len(rows)
    f4 = np.mean([r["c"][4] for r in rows])
    out = {
        "n": n,
        "fixed": {
            d: {
                "accuracy": float(np.mean([r["y"][d] for r in rows])),
                "cost_ratio": float(np.mean([r["c"][d] for r in rows]) / f4),
            }
            for d in (1, 2, 3, 4)
        },
        "prompt_share_d4": float(np.mean([r["prompt_share"] for r in rows])),
    }
    val = [r for r in rows if "q1.0" in r["gate"]]
    out["validation_q1_equals_d4"] = {
        "n": len(val),
        "texts_equal": float(np.mean([r["gate"]["q1.0"]["texts"] == r["d4_texts"] for r in val]))
        if val
        else None,
        "correct_equal": float(
            np.mean([r["gate"]["q1.0"]["correct"] == bool(r["y"][4]) for r in val])
        )
        if val
        else None,
    }
    keys = sorted(k for k in rows[0]["gate"] if k != "q1.0")
    rng = np.random.default_rng(0)
    boots = [rng.integers(0, n, n) for _ in range(2000)]
    for k in keys:
        g = [r["gate"][k] for r in rows]
        hull, chord = gains(rows, k, np.arange(n))
        bh = [gains(rows, k, b) for b in boots]
        exits = np.array([x["exit_sum"] / max(1, x["tokens"]) for x in g])
        calls = np.array([r["calls"] for r in rows])
        by_len = {
            f"{lo}-{hi}": float(exits[(calls >= lo) & (calls <= hi)].mean())
            for lo, hi in BUCKETS
            if ((calls >= lo) & (calls <= hi)).any()
        }
        short, long_ = (calls >= 2) & (calls <= 3), (calls >= 6) & (calls <= 8)
        diffs = [exits[b][long_[b]].mean() - exits[b][short[b]].mean() for b in boots]
        y4 = np.array([r["y"][4] for r in rows])
        yg = np.array([x["correct"] for x in g], float)
        vs4 = [float((yg[b] - y4[b]).mean()) for b in boots]
        out[k] = {
            "accuracy": float(np.mean([x["correct"] for x in g])),
            "cost_ratio_vs_fixed4": float(np.mean([gate_cost(x) for x in g]) / f4),
            "mean_exit_per_generated_token": float(
                sum(x["exit_sum"] for x in g) / max(1, sum(x["tokens"] for x in g))
            ),
            "generated_share_of_tokens": float(
                sum(x["tokens"] for x in g) / sum(x["tokens"] + x["prompt_tokens"] for x in g)
            ),
            "gain_vs_hull_1_4": hull,
            "ci90_hull": [float(np.percentile([b[0] for b in bh], p)) for p in (5, 95)],
            "gain_vs_chord_2_4": chord,
            "ci90_chord": [float(np.percentile([b[1] for b in bh], p)) for p in (5, 95)],
            "mean_exit_by_gold_calls": by_len,
            "spearman_exit_vs_calls": float(
                np.corrcoef(avg_rank(exits), avg_rank(calls.astype(float)))[0, 1]
            ),
            "exit_6_8_minus_2_3": float(exits[long_].mean() - exits[short].mean()),
            "ci90_exit_6_8_minus_2_3": [float(np.percentile(diffs, p)) for p in (5, 95)],
            "exit_hist": [int(sum(x["exit_hist"][j] for x in g)) for j in range(4)],
            "gate_minus_d4": float((yg - y4).mean()),
            "ci90_gate_minus_d4": [float(np.percentile(vs4, p)) for p in (5, 95)],
        }
        o = out[k]
        lo, hi = o["ci90_hull"]
        o["G1"] = (
            "GATE BEATS MIX"
            if lo > 0
            else "NOT BETTER THAN MIX"
            if hi < 0.02 and hull <= 0
            else "INCONCLUSIVE"
        )
        o["G2_cost_at_least_0.90"] = bool(o["cost_ratio_vs_fixed4"] >= 0.90)
        d_lo, d_hi = o["ci90_exit_6_8_minus_2_3"]
        o["G3_no_difficulty_allocation"] = bool(-0.2 < d_lo and d_hi < 0.2)
    return out


def main() -> None:
    report = {}
    for name in SETS:
        p = Path(f"results/gate_multiturn/{M}_{name}/examples.jsonl")
        report[name] = analyse(load(name)) if p.exists() else {"missing": str(p)}
    out = Path("results/gate_multiturn")
    out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(report, indent=1, default=float)
    (out / "analysis.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
