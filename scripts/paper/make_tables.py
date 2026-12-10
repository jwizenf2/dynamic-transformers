"""Write the paper's tables and figure data (paper/tables/*.tex) from results.

    python scripts/paper/make_tables.py

Like ``make_numbers.py``: every cell is read from a result file of a pre-registered analysis, so
tables never carry hand-copied numbers. Tables: accuracy by loop count (tab:depth), error types of
the requests four loops fix (tab:errors), replication of the predictions (tab:replication),
allocation policies against the fixed-depth mix (tab:policies); figure: the decision window
(fig:window, pgfplots).
"""

from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
OUT = Path("paper/tables")


def load(path: str):
    p = R / path
    return json.loads(p.read_text()) if p.exists() else None


def f3(x) -> str:
    if x is None:
        return "--"
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s.replace("-0.", "$-$.")


def sg(x) -> str:
    return f"{x:+.3f}".replace("+0.", "+.").replace("-0.", "$-$.")


RUNS = [  # label, benchmark, replication file
    ("Ouro-2.6B s0", "NESTful", "replication/ouro-chain-depth-v3_nestful0720.json"),
    ("Ouro-2.6B s1", "NESTful", "replication/chain-depth-v3-s1_nestful.json"),
    ("Ouro-2.6B s2", "NESTful", "replication/chain-depth-v3-s2_nestful.json"),
    ("Ouro-1.4B", "NESTful", "replication/ouro14-chain-depth-v3_nestful.json"),
    ("Ouro-2.6B s0 (unseen)", "NESTful", "replication/ouro-chain-depth-v3_nestful720.json"),
    ("Ouro-2.6B s0", "GSM8K", "replication/ouro-chain-depth-v3_gsm8k.json"),
    ("Ouro-2.6B s1", "GSM8K", "replication/gsm8k_s1.json"),
    ("Ouro-2.6B s2", "GSM8K", "replication/gsm8k_s2.json"),
    ("Ouro-1.4B", "GSM8K", "replication/gsm8k_ouro14.json"),
]
D6 = {  # seeds 1 and 2 ran depth 6 on NESTful in a separate job
    "replication/chain-depth-v3-s1_nestful.json": "replication/chain-depth-v3-s1_nestful_d6.json",
    "replication/chain-depth-v3-s2_nestful.json": "replication/chain-depth-v3-s2_nestful_d6.json",
}
D8 = {"Ouro-2.6B s1": "seed1", "Ouro-2.6B s2": "seed2"}


def table_depth() -> str:
    r8 = load("seed_robustness/r1_r4.json")
    rows = []
    for label, bench, path in RUNS:
        r = load(path)
        if r is None:
            continue
        a = dict(r["accuracy"])
        if path in D6 and (d6 := load(D6[path])):
            a.setdefault("6", d6["accuracy"].get("6"))
        if bench == "NESTful" and label in D8 and r8:
            a.setdefault("8", r8["R4_depth8"][D8[label]]["acc_d8"])
        p = r.get("plan_accuracy", {})
        cells = [f3(a.get(d)) for d in ("1", "2", "3", "4", "6", "8")]
        cells += [f3(p.get("2")), f3(p.get("4"))]
        rows.append(f"{bench} & {label} & " + " & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering\small",
            r"\begin{tabular}{llcccccccc}",
            r"\toprule",
            r" & & \multicolumn{6}{c}{Loops} & \multicolumn{2}{c}{Plan given} \\",
            r"\cmidrule(lr){3-8}\cmidrule(lr){9-10}",
            r"Benchmark & Model & 1 & 2 & 3 & 4 & 6 & 8 & 2 & 4 \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Accuracy by loop count (multi-turn, every call executed). NESTful: requests"
            r" [0, 720), unseen: [720, 1200); GSM8K: first 800 converted test problems. Ouro was"
            r" trained with up to 4 loops. Plan given: the gold sequence of operations is stated"
            r" in the prompt. --: not run.}",
            r"\label{tab:depth}",
            r"\end{table*}",
        ]
    )


CATS = [
    ("wrong_plan", "Wrong plan"),
    ("wrong_operation", "Wrong operation"),
    ("invented_value", "Invented value"),
    ("argument_order", "Argument order"),
    ("stopped_early", "Stopped early"),
    ("unfinished", "Unfinished"),
    ("exec_error", "Execution error"),
    ("format", "Format"),
    ("other", "Other"),
]


def table_errors() -> str:
    cols, data, bases = [], [], []
    for label, bench, path in RUNS:
        r = load(path)
        if r is None or "P1_formulation" not in r:
            continue
        cols.append(f"{bench[0]} {label.replace('Ouro-2.6B ', '').replace(' (unseen)', 'u')}")
        data.append(r["P1_formulation"])
        e = r["error_share"]["2"]
        bases.append(
            (e.get("wrong_plan", 0) + e.get("wrong_operation", 0))
            / sum(v for k, v in e.items() if k != "correct")
        )
    lines = []
    for key, name in CATS:
        vals = [d["types"].get(key, 0) for d in data]
        if any(vals):
            lines.append(f"{name} & " + " & ".join(str(v) for v in vals) + r" \\")
    lines.append(r"\midrule")
    lines.append("Fixed (total) & " + " & ".join(str(d["n_fixed"]) for d in data) + r" \\")
    lines.append(
        "Formulation share of fixes & " + " & ".join(f3(d["share"]) for d in data) + r" \\"
    )
    lines.append(r"\quad of all 2-loop failures & " + " & ".join(f3(b) for b in bases) + r" \\")
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering\small",
            r"\begin{tabular}{l" + "c" * len(cols) + "}",
            r"\toprule",
            "Error at 2 loops & " + " & ".join(cols) + r" \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Errors at two loops of the requests that four loops fix (wrong at 2, right"
            r" at 4), classified by replaying the two-loop dialogue against the gold chain."
            r" N: NESTful, G: GSM8K; s0--s2: Ouro-2.6B seeds, 1.4B: Ouro-1.4B, s0u: unseen NESTful"
            r" slice. Formulation = wrong plan + wrong operation. The last row gives the"
            r" formulation share among all two-loop failures, fixed or not: two-loop failures are"
            r" mostly formulation errors, and the fixes come from them.}",
            r"\label{tab:errors}",
            r"\end{table*}",
        ]
    )


PRED = [
    ("P1_formulation", "P1 formulation share", lambda v: f3(v["share"])),
    ("P2_compounding", "P2 gain 6--8 minus 2--3 calls", lambda v: sg(v["difference"])),
    ("P3_plan_ablation", "P3 gain without minus with plan", lambda v: sg(v["difference"])),
    ("P4_stability", "P4 fixes right at 6 loops", lambda v: f3(v["share_right_at_6"])),
    ("P5_rescue_limit", "P5 rescue AUC ($\\le$ .72)", lambda v: f3(v["rescue_auc"])),
    ("P7_no_collapse", "P7 6 minus 4 loops", lambda v: sg(v["difference"])),
]


def table_replication() -> str:
    data, cols = [], []
    for label, bench, path in RUNS:
        r = load(path)
        if r is None:
            continue
        if path in D6 and (d6 := load(D6[path])):
            r = {**r, **{k: d6[k] for k in ("P4_stability", "P7_no_collapse") if k in d6}}
        col = f"{bench[0]} {label.replace('Ouro-2.6B ', '').replace(' (unseen)', 'u')}"
        # NESTful s0 [0, 720) is the development set on which P1-P5 were formulated
        cols.append(col + (r"$^\dagger$" if (bench, label) == ("NESTful", "Ouro-2.6B s0") else ""))
        data.append(r)
    lines = []
    for key, name, fmt in PRED:
        cells = []
        for r in data:
            v = r.get(key, {})
            verdict = v.get("verdict", "N/A")
            if verdict in ("N/A", None) or not any(
                k in v for k in ("share", "difference", "share_right_at_6", "rescue_auc")
            ):
                cells.append("--")
                continue
            mark = r"\checkmark" if verdict == "SUPPORTED" else r"$\times$"
            cells.append(f"{fmt(v)}\\,{mark}")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering\small",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{l" + "c" * len(cols) + "}",
            r"\toprule",
            "Prediction & " + " & ".join(cols) + r" \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\caption{Pre-registered predictions and their outcomes (\checkmark{} supported by the"
            r" rule fixed in advance, $\times$ not supported). P1: depth fixes formulation"
            r" (\S\ref{sec:buys}); P2: longer chains gain more; P3: the plan shrinks the gain;"
            r" P4: the need for depth is stable; P5: early signals do not identify the requests"
            r" four loops rescue (\S\ref{sec:allocate}); P6 (single-turn BFCL) is reported in"
            r" \S\ref{sec:general}; P7: no collapse beyond the trained depth. Differences are"
            r" paired; P2 and P3 also require the 90\% interval to exclude 0, P4 a share $\ge$ .6,"
            r" P7 a 90\% lower bound above $-$.03. $^\dagger$Development set on which P1--P5 were"
            r" formulated, shown for reference; P7 was registered for Ouro-1.4B, so its Ouro-2.6B"
            r" cells are post hoc. --: not run.}",
            r"\label{tab:replication}",
            r"\end{table*}",
        ]
    )


def table_policies() -> str:
    rows = []
    c = load("router_confirm2/confirm.json")
    if c:
        p = c["primary_0.75x"]
        rows.append(
            (
                "Early signals, logistic (48 tokens)",
                "NESTful s0",
                p["cost_ratio_vs_fixed4"],
                p["gain_vs_random_mix"],
                p["ci90"],
                "hull",
            )
        )
    s = load("router_scale/report.json")
    if s:
        for bench, name in (("gsm8k", "GSM8K s0"), ("nestful", "NESTful s0")):
            p = s["analysis2_held_out"][bench]["threshold_policy"]
            rows.append(
                (
                    r"Hidden states, MLP, 6k labels (48 tokens)",
                    name,
                    p["cost_ratio_vs_fixed4"],
                    p["gain_vs_hull_1_4"],
                    p["ci90"],
                    "hull",
                )
            )
    for tag, path in (
        ("s0", "late_switch/analysis.json"),
        ("s1", "late_switch/analysis_chain-depth-v3-s1.json"),
        ("s2", "late_switch/analysis_chain-depth-v3-s2.json"),
    ):
        a = load(path)
        if not a:
            continue
        for bench, bname in (("nestful", "NESTful"), ("gsm8k", "GSM8K")):
            x = a.get(bench, {})
            pr = x.get("primary") or x.get("secondary_test")
            if pr:
                cost = x[pr["point"]][pr["model"]]["cost"]
                rows.append(
                    (
                        "Late switch, MLP (64 tokens)",
                        f"{bname} {tag}",
                        cost,
                        pr["gain_vs_mix"],
                        pr["ci90"],
                        "chord",
                    )
                )
    g = load("gate_multiturn/analysis.json")
    if g:
        for bench, bname in (("nestful", "NESTful"), ("gsm8k", "GSM8K")):
            q = g[bench]["q0.5"]
            rows.append(
                (
                    "Ouro exit gate, $q=0.5$ (per token)",
                    f"{bname} s0",
                    q["cost_ratio_vs_fixed4"],
                    q["gain_vs_hull_1_4"],
                    q["ci90_hull"],
                    "hull",
                )
            )
    lines = [
        f"{a} & {b} & {c:.2f} & {sg(d)} & [{sg(e[0])}, {sg(e[1])}] & {m} \\\\"
        for a, b, c, d, e, m in rows
    ]
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"\centering\small",
            r"\begin{tabular}{llcccc}",
            r"\toprule",
            r"Policy (decision point) & Test set & Cost & Gain vs mix & 90\% CI & Mix \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{Allocation policies on held-out requests, each pre-registered. Cost: share"
            r" of fixed four loops (loop-tokens). Gain: accuracy minus the random mix of fixed"
            r" depths at the same cost (hull: best mix of 1--4 loops; chord: mix of 2 and 4"
            r" loops). No policy's interval lies above zero.}",
            r"\label{tab:policies}",
            r"\end{table*}",
        ]
    )


def figure_window() -> str:
    w = load("router_nonlinear/window_hidden.json")
    pts = [(k, v) for k, v in w["W_window"].items() if k.isdigit()]
    pts.sort(key=lambda kv: int(kv[0]))
    auc = " ".join(f"({k},{v['mlp']['auc_4_helps']:.3f})" for k, v in pts)
    timely = " ".join(f"({k},{v['timely_share_of_helps']:.3f})" for k, v in pts)
    return "\n".join(
        [
            r"\begin{figure}[t]",
            r"\centering",
            r"\begin{tikzpicture}",
            r"\begin{axis}[width=\columnwidth, height=4.6cm, xmode=log, log basis x=2,"
            r" xtick={16,32,64,128,256}, xticklabels={16,32,64,128,256},"
            r" xlabel={Decision point (two-loop tokens)}, ymin=0, ymax=1,"
            r" legend style={font=\footnotesize, at={(0.5,-0.42)}, anchor=north, draw=none},"
            r" tick label style={font=\footnotesize}, label style={font=\small}]",
            r"\addplot[mark=*, thick] coordinates {" + auc + "};",
            r"\addlegendentry{Router AUC (``4 loops help'')}",
            r"\addplot[mark=square*, dashed, thick] coordinates {" + timely + "};",
            r"\addlegendentry{Rescuable requests not yet diverged}",
            r"\end{axis}",
            r"\end{tikzpicture}",
            r"\caption{Waiting improves the router's ranking, but the requests it should rescue"
            r" leave the four-loop trajectory at the same pace (MathQA development set, 531"
            r" problems; MLP on loop-1/2 signals and hidden states).}",
            r"\label{fig:window}",
            r"\end{figure}",
        ]
    )


def figure_overview() -> str:
    """Figure 1: (a) accuracy by loops, with and without the plan; (b) error types of the fixes;
    (c) every allocation policy on GSM8K s0 against the fixed depths on the cost-accuracy plane.

    Panel (c) uses one test set (the 800 GSM8K problems) so that every point shares the fixed-depth
    costs of ``router_scale``; costs are shares of fixed four loops in loop-tokens.
    """
    runs = {
        "N": load("replication/ouro-chain-depth-v3_nestful0720.json"),
        "G": load("replication/ouro-chain-depth-v3_gsm8k.json"),
    }

    def curve(r, key):
        return " ".join(f"({d},{r[key][d]:.3f})" for d in ("1", "2", "3", "4") if d in r[key])

    def plan(r):
        return " ".join(f"({d},{r['plan_accuracy'][d]:.3f})" for d in ("2", "4"))

    # (b) formulation / other shares among the fixes, per run of Table 2
    err_cols = []
    for label, path in (
        ("N s0", "replication/ouro-chain-depth-v3_nestful0720.json"),
        ("N s1", "replication/chain-depth-v3-s1_nestful.json"),
        ("N s2", "replication/chain-depth-v3-s2_nestful.json"),
        ("N 1.4B", "replication/ouro14-chain-depth-v3_nestful.json"),
        ("G s0", "replication/ouro-chain-depth-v3_gsm8k.json"),
        ("G s1", "replication/gsm8k_s1.json"),
        ("G s2", "replication/gsm8k_s2.json"),
        ("G 1.4B", "replication/gsm8k_ouro14.json"),
    ):
        r = load(path)
        if r is None:
            continue
        t = r["P1_formulation"]["types"]
        n = sum(t.values())
        plan_s = t.get("wrong_plan", 0) / n
        op_s = t.get("wrong_operation", 0) / n
        err_cols.append((label, plan_s, op_s, 1 - plan_s - op_s))
    xs = ",".join("{" + c[0] + "}" for c in err_cols)

    def bar(i):
        return " ".join(f"({{{c[0]}}},{c[i]:.3f})" for c in err_cols)

    # (c) policies on GSM8K s0
    s = load("router_scale/report.json")["analysis2_held_out"]["gsm8k"]
    fixed = s["fixed"]
    fx = " ".join(f"({fixed[d]['cost_ratio']:.3f},{fixed[d]['accuracy']:.3f})" for d in "1234")
    lab = " ".join(
        rf"\node[font=\scriptsize, anchor={'south east' if d == '2' else 'north west'}]"
        rf" at (axis cs:{fixed[d]['cost_ratio']:.3f},"
        rf"{fixed[d]['accuracy']:.3f}) {{{d}}};"
        for d in "234"
    )
    router = s["threshold_policy"]
    oracle = s["oracle"]
    ls = load("late_switch/analysis.json")["gsm8k"]
    pr = ls["secondary_test"]
    late = ls[pr["point"]][pr["model"]]
    gate = load("gate_multiturn/analysis.json")["gsm8k"]["q0.5"]
    pol = [
        ("Router (hidden states)", "*", router["cost_ratio_vs_fixed4"], router["accuracy"]),
        ("Late switch", "triangle*", late["cost"], late["acc"]),
        ("Exit gate", "diamond*", gate["cost_ratio_vs_fixed4"], gate["accuracy"]),
    ]
    pol_plots = "\n".join(
        rf"\addplot[only marks, mark={m}, mark size=2.2pt, c{i}] coordinates "
        rf"{{({c:.3f},{a:.3f})}}; \addlegendentry{{{n}}}"
        for i, (n, m, c, a) in enumerate(pol)
    )
    common = (
        r"tick label style={font=\scriptsize}, label style={font=\footnotesize},"
        r" title style={font=\footnotesize\bfseries, yshift=-4pt}, width=0.36\textwidth,"
        r" height=4.4cm"
    )
    return "\n".join(
        [
            r"\definecolor{cN}{HTML}{1F5A8C}\definecolor{cG}{HTML}{B5532A}",
            r"\colorlet{c0}{cN}\definecolor{c1}{HTML}{6A3D9A}\colorlet{c2}{cG}",
            r"\begin{figure*}[t]",
            r"\centering",
            r"\begin{tikzpicture}",
            r"\begin{axis}[name=a, " + common + r", title={(a) More loops, more accuracy},"
            r" xlabel={Loops}, ylabel={Accuracy}, xtick={1,2,3,4}, ymin=0, ymax=1,"
            r" legend style={font=\scriptsize, at={(0.98,0.02)}, anchor=south east,"
            r" draw=none, fill=none}, legend cell align=left]",
            r"\addplot[cN, thick, mark=*] coordinates {" + curve(runs["N"], "accuracy") + "};",
            r"\addlegendentry{NESTful}",
            r"\addplot[cG, thick, mark=square*] coordinates {"
            + curve(runs["G"], "accuracy")
            + "};",
            r"\addlegendentry{GSM8K}",
            r"\addplot[cN, dashed, mark=*, mark options={fill=white, solid}] coordinates {"
            + plan(runs["N"])
            + "};",
            r"\addlegendentry{plan given}",
            r"\addplot[cG, dashed, mark=square*, mark options={fill=white, solid}, forget plot]"
            r" coordinates {" + plan(runs["G"]) + "};",
            r"\end{axis}",
            r"\begin{axis}[name=b, at={(a.east)}, anchor=west, xshift=1.1cm, " + common + ","
            r" title={(b) What four loops fix}, ybar stacked, bar width=7pt, ymin=0, ymax=1.3,"
            r" ytick={0,0.2,0.4,0.6,0.8,1},"
            r" ylabel={Share of fixes}, symbolic x coords={" + xs + r"}, xtick=data,"
            r" x tick label style={rotate=60, anchor=east, font=\tiny}, enlarge x limits=0.08,"
            r" legend style={font=\scriptsize, at={(0.5,0.98)}, anchor=north, draw=none,"
            r" fill=none, legend columns=3}, area legend]",
            r"\addplot[fill=cN, draw=none] coordinates {" + bar(1) + "}; \\addlegendentry{plan}",
            r"\addplot[fill=cN!45, draw=none] coordinates {" + bar(2) + "};"
            r" \addlegendentry{operation}",
            r"\addplot[fill=black!15, draw=none] coordinates {" + bar(3) + "};"
            r" \addlegendentry{other}",
            r"\end{axis}",
            r"\begin{axis}[name=c, at={(b.east)}, anchor=west, xshift=1.2cm, " + common + ","
            r" title={(c) No policy beats fixed depth}, xlabel={Cost (share of 4 loops)},"
            r" ylabel={Accuracy}, xmin=0.2, xmax=1.08, ymin=0, ymax=0.9,"
            r" legend style={font=\tiny, at={(0.98,0.02)}, anchor=south east, draw=none,"
            r" fill=white, fill opacity=0.8, text opacity=1}, legend cell align=left]",
            r"\addplot[black!60, thick, mark=*, mark size=1.5pt] coordinates {" + fx + "};",
            r"\addlegendentry{Fixed depth (1--4)}",
            pol_plots,
            rf"\addplot[only marks, mark=star, mark size=3pt, black] coordinates "
            rf"{{({oracle['cost_ratio_vs_fixed4']:.3f},{oracle['accuracy']:.3f})}};"
            r" \addlegendentry{Oracle router}",
            lab,
            r"\end{axis}",
            r"\end{tikzpicture}",
            r"\caption{The paper in one figure. (a) Going from two to four loops adds 12--19"
            r" points; with the gold plan in the prompt (dashed) two loops already come close"
            r" (seed 0). (b) Of the requests four loops fix, most were a wrong \emph{plan} or"
            r" \emph{operation} at two loops; malformed or mis-filled calls (other) are rare"
            r" (N: NESTful, G: GSM8K; s0--s2: Ouro-2.6B seeds; 1.4B: Ouro-1.4B)."
            r" (c) On GSM8K, every policy that"
            r" allocates depth per request or per token lies on the line through the fixed depths"
            r" (labelled by loop count), which a random mix of depths achieves, or below it"
            r" (the exit gate's small gain is within its interval);"
            r" a router that knew which requests need depth (star) would lie far above it.}",
            r"\label{fig:overview}",
            r"\end{figure*}",
        ]
    )


PLAN_RUNS = [  # label, (no-plan folder, plan folder) under results/router_smoke
    ("N s0", "ouro-chain-depth-v3_nestful0720", "ouro-chain-depth-v3_plan_full"),
    ("N s1", "chain-depth-v3-s1_nestful", "chain-depth-v3-s1_plan_full"),
    ("N s2", "chain-depth-v3-s2_nestful", "chain-depth-v3-s2_plan_full"),
    ("N 1.4B", "ouro14-chain-depth-v3_nestful", "ouro14-chain-depth-v3_plan_full"),
    ("N s0u", "ouro-chain-depth-v3_nestful720", "ouro-chain-depth-v3_plan_full720"),
    ("G s0", "ouro-chain-depth-v3_gsm8k", "ouro-chain-depth-v3_gsm8k_plan_full"),
    ("G s1", "chain-depth-v3-s1_gsm8k", "chain-depth-v3-s1_gsm8k_plan_full"),
    ("G s2", "chain-depth-v3-s2_gsm8k", "chain-depth-v3-s2_gsm8k_plan_full"),
    ("G 1.4B", "ouro14-chain-depth-v3_gsm8k", "ouro14-chain-depth-v3_gsm8k_plan_full"),
]
BUCKETS = (("2--5", 2, 5), ("6--8", 6, 8), ("9+", 9, 999))


def table_plan_by_length() -> str:
    """Exploratory: the 2 -> 4 loop gain without / with the plan, by gold chain length."""

    def rows(folder):
        p = R / "router_smoke" / folder / "examples.jsonl"
        if not p.exists():
            return None
        return {r["id"]: r for r in map(json.loads, filter(None, p.read_text().split("\n")))}

    lines = []
    for label, base_f, plan_f in PLAN_RUNS:
        base, plan = rows(base_f), rows(plan_f)
        if base is None or plan is None:
            continue
        cells = []
        for _, lo, hi in BUCKETS:
            ids = [i for i, r in base.items() if i in plan and lo <= r["gold_calls"] <= hi]
            if len(ids) < 10:
                cells.append("--")
                continue

            def gain(src, ids=ids):
                return sum(
                    src[i]["runs"]["d4_greedy"]["correct"] - src[i]["runs"]["d2_greedy"]["correct"]
                    for i in ids
                ) / len(ids)

            cells.append(f"{sg(gain(base))} / {sg(gain(plan))} ({len(ids)})")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering\footnotesize",
            r"\resizebox{\columnwidth}{!}{%",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Run & 2--5 calls & 6--8 calls & 9+ calls \\",
            r"\midrule",
            *lines,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\caption{Two-to-four-loop gain without / with the plan in the prompt, by gold chain"
            r" length (number of requests). Exploratory.}",
            r"\label{tab:planlength}",
            r"\end{table}",
        ]
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in (
        ("depth", table_depth),
        ("errors", table_errors),
        ("replication", table_replication),
        ("policies", table_policies),
        ("window", figure_window),
        ("planlength", table_plan_by_length),
        ("overview", figure_overview),
    ):
        (OUT / f"{name}.tex").write_text(
            "% Generated by scripts/paper/make_tables.py; do not edit by hand.\n" + fn() + "\n"
        )
        print("wrote", name)


if __name__ == "__main__":
    main()
