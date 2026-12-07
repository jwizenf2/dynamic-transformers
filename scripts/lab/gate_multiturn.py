"""Ouro's per-token exit gate in multi-turn executed dialogues (collection).

    python scripts/lab/gate_multiturn.py --adapters A --tasks nestful --n 720 --tag nestful \
        --q 0.5 0.8 --smoke results/router_smoke/ouro-chain-depth-v3_nestful/examples.jsonl ...

Question (docs/research/gate_retrofit_2026-12-07.md): 2608.18171 reports that Ouro's per-token
exit gate matches fixed 4 loops on NESTful with fewer loops per token (single-turn, compared with
fixed depths only). This measures the same mechanism in our protocol (multi-turn Hermes
dialogues, every call executed, NESTful-style grading, as ``router_smoke.py``) so it can be
compared with the fixed-depth mix at equal loop-token cost.

Decoding (``ouro_token_gate.py``'s Q-exit): every chunk (first prompt, then each tool turn) is
prefilled through all 4 passes; at each generated position the gate values λ_1..λ_4 give the exit
distribution p_k = λ_k ∏_{j<k}(1 − λ_j) (remaining mass at pass 4) and the token comes from the
first pass whose cumulative probability reaches q (greedy). Every pass is still computed for
every token ("full KV"), so accuracy is exact and the savings are nominal: the analysis charges
prompt tokens 4 loops and each generated token its exit pass. q = 1.0 always exits at pass 4 and
must reproduce the stored ``d4_greedy`` dialogue (validation, ``--validate`` requests).

Rows: ``results/gate_multiturn/<adapters parent>_<tag>/examples.jsonl``: id, query, gold_calls and
per q: correct, value, turns, calls, errors, finished, tokens, prompt_tokens, exit_sum (sum of exit
passes over generated tokens), exit_hist (count per pass), texts (first 300 characters per turn).
Appended; a restart skips done ids.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ouro_nestful_multiturn import requests  # noqa: E402
from ouro_sft_eval import SYSTEM, load_model, parse_hermes  # noqa: E402
from ouro_token_gate import exit_pass  # noqa: E402

from dht.toolcall.nestful import answers_match, run_dialogue  # noqa: E402


def all_passes(model, tokens: mx.array, caches) -> tuple[list, list]:
    """Every pass; per pass, the last position's logits and exit-gate value.

    As ``ouro_token_gate.all_passes``, except that lm_head runs on the whole [1, L, H] chunk and the
    last row is taken, like ``OuroForCausalLM.__call__``: on a multi-token prefill the bf16 GEMM
    of one row can round differently from the full-chunk GEMM, which would let the first token of
    a turn differ from the stored fixed-depth run on near-ties."""
    h = model.model.embed_tokens(tokens)
    mask = "causal" if tokens.shape[1] > 1 else None
    n_layers = model.cfg.num_hidden_layers
    logits, gates = [], []
    for step in range(model.ut_steps):
        for i, layer in enumerate(model.model.layers):
            h = layer(h, mask, caches[step * n_layers + i])
        h = model.model.norm(h)
        logits.append(model.lm_head(h)[:, -1])
        gates.append(mx.sigmoid(model.model.early_exit_gate(h[:, -1]))[0, 0])
    return logits, gates


def gate_assistant(model, tok, caches, first, stop_ids, max_tokens, q, log):
    """``run_dialogue`` callback decoding with Q-exit on shared full-depth caches."""

    def assistant(feedback: str | None) -> list[dict]:
        chunk = (
            first
            if feedback is None
            else f"<|im_end|>\n<|im_start|>tool\n{feedback}<|im_end|>\n<|im_start|>assistant\n"
        )
        ids = tok.encode(chunk, add_special_tokens=False)
        logits, gates = all_passes(model, mx.array([ids]), caches)
        out: list[int] = []
        for _ in range(max_tokens):
            k = exit_pass([g.item() for g in gates], q)
            tid = int(mx.argmax(logits[k - 1], axis=-1).item())
            if tid in stop_ids:
                break
            out.append(tid)
            log["exit_sum"] += k
            log["exit_hist"][k - 1] += 1
            logits, gates = all_passes(model, mx.array([[tid]]), caches)
        log["tokens"] += len(out)
        log["prompt_tokens"] += len(ids)
        text = tok.decode(out)
        log["texts"].append(text[:300])
        return [{"name": c["name"], "arguments": c["arguments"]} for c in parse_hermes(text)]

    return assistant


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="ByteDance/Ouro-2.6B")
    ap.add_argument("--adapters", required=True)
    ap.add_argument("--tasks", default="nestful")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=720)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--q", type=float, nargs="+", default=[0.3, 0.5, 0.65, 0.8])
    ap.add_argument("--validate", type=int, default=0, help="first N requests also at q = 1.0")
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--cache-limit-gb", type=float, default=2.0)
    ap.add_argument("--smoke", nargs="+", required=True, help="labelled rows the tasks must match")
    args = ap.parse_args()

    mx.set_cache_limit(int(args.cache_limit_gb * 1024**3))
    model, tok = load_model(args.model, None, args.adapters)
    model.ut_steps = 4
    stop_ids = {0, tok.convert_tokens_to_ids("<|im_end|>")}
    examples, functions = requests(
        args.start + args.n, None if args.tasks == "nestful" else args.tasks
    )
    examples = examples[args.start :]
    smoke = {}
    for f in args.smoke:
        smoke.update(
            {r["id"]: r for r in map(json.loads, filter(None, Path(f).read_text().split("\n")))}
        )
    for e in examples:  # same task as the labelled fixed-depth runs
        r = smoke.get(e.id)
        assert r and (r["query"], r["gold_calls"]) == (e.query, len(e.calls)), e.id
    out = Path(f"results/gate_multiturn/{Path(args.adapters).parent.name}_{args.tag}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "examples.jsonl"
    done, good = set(), []
    if path.exists():
        for line in path.read_text().split("\n"):
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                break
            good.append(line)
        path.write_text("".join(x + "\n" for x in good))
    (out / "args.json").write_text(json.dumps(vars(args), indent=1))
    t0 = time.perf_counter()
    with open(path, "a") as rows:
        for i, e in enumerate(examples, 1):
            if e.id in done:
                continue
            system = SYSTEM.format(tools=json.dumps(e.tools, ensure_ascii=False))
            first = (
                f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{e.query}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            qs = list(args.q) + ([1.0] if i <= args.validate else [])
            runs = {}
            for q in qs:
                caches = model.make_cache()
                log = {"tokens": 0, "prompt_tokens": 0, "exit_sum": 0, "exit_hist": [0] * 4}
                log["texts"] = []
                assistant = gate_assistant(
                    model, tok, caches, first, stop_ids, args.max_tokens, q, log
                )
                res = run_dialogue(assistant, e.tools, functions, args.max_turns)
                runs[f"q{q}"] = {
                    "correct": bool(res["ok"] and answers_match(res["value"], e.answer)),
                    "value": repr(res["value"])[:80],
                    **{k: res[k] for k in ("turns", "calls", "errors", "finished")},
                    **log,
                }
                mx.clear_cache()
            row = {"id": e.id, "query": e.query, "gold_calls": len(e.calls), "runs": runs}
            rows.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows.flush()
            print(f"::progress {i}/{len(examples)} requests", flush=True)
            if i % 10 == 0:
                print(json.dumps({"done": i, "s": round(time.perf_counter() - t0)}), flush=True)


if __name__ == "__main__":
    main()
