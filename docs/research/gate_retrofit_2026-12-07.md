# Exit gate in multi-turn dialogues, and a retrofitted-recurrence pilot (pre-registered 2026-12-07)

Context: Popescu et al. (arXiv 2608.18171, Aug 2026) show that depth helps compositional tool
calling for Ouro and for retrofitted Llama-3.2-1B / OLMo-2-1B (single-turn NESTful, BFCL,
API-Bank), and that Ouro's per-token exit gate matches fixed 4 loops with fewer loops per token.
Their adaptive result is compared with fixed depths only, measured in loops per generated token.
Our routing results say per-request depth cannot beat the mix of fixed depths; this run tests
their mechanism in our protocol and adds a second model family.

## Part A: Ouro's exit gate in multi-turn executed dialogues

Collection (`gate_multiturn.py`): chain v3 seed 0, NESTful [0, 720) and GSM8K test (800), the same
tasks, prompts, execution and grading as the stored fixed-depth runs (asserted per task). Q-exit
per generated token (`ouro_token_gate.py`'s rule, Ouro's released gate: chain v3 was trained with
the depth-aware loss, which keeps the pretrained gate on LoRA-shifted states; 2608.18171
fine-tuned with Ouro's original objective, whose gate term can move the gate, a stated difference)
at q in {0.3, 0.5, 0.65, 0.8} (theirs: 0.1–0.8; 0.65 replaced a planned 0.95 after the local smoke test showed mean exits 1.1–1.25 / 2.0–2.1 / 3.94–3.98 / 4.00 at q = 0.3 / 0.5 / 0.8 / 0.95 on 3 requests, exit depths only); every pass is computed for every token ("full
KV"), so accuracy is exact and savings nominal, as in their measurement (loops per token, no
latency). Validation: the first 20 requests per set
also at q = 1.0, which must reproduce the stored 4-loop dialogue (local smoke test: 3/3 identical).

Analysis (`gate_multiturn_analysis.py`): cost = 4 x prompt tokens + the exit pass of each
generated token (prefill must run every pass so later tokens see full caches); fixed depth d costs
d x (prompt + generated tokens). Per q: accuracy, cost ratio vs fixed 4, mean exit per generated
token (the related paper's metric), gain over the 1–4 hull and over the 2/4 chord at the gate's
cost (paired bootstrap 90%, 2,000 resamples, seed 0), mean exit by gold chain length and its
Spearman correlation with chain length.

Predictions (computed by the script, not read by hand):
* G1 (primary, NESTful, q = 0.5, Ouro's default), three outcomes fixed now: GATE BEATS MIX if the
  90% lower bound of the gain over the 1–4 hull at the gate's cost is > 0; NOT BETTER THAN MIX if
  the point estimate is <= 0 and the upper bound < +.02 (predicted); otherwise INCONCLUSIVE (the
  hull between 3 and 4 loops is shallow, so a gate that keeps 4-loop accuracy at ~0.94x lands
  here). Reported per q and on GSM8K, together with the paired gate − fixed-4 accuracy and its 90%
  interval (2608.18171's claim is "matches fixed 4 with fewer loops").
* G2: the gate's cost is >= 0.90x fixed-4 at q = 0.5 (prompt tokens, which it cannot skip, are
  85–87% of the stored 4-loop dialogues' tokens, so a smaller ratio needs much shorter dialogues;
  the generated-token share is reported as a measurement).
* G3: the gate does not allocate depth by difficulty: the 90% interval of (mean exit on 6–8-call
  requests − on 2–3-call requests) lies within ±0.2 passes (earlier single-turn NESTful run
  8989781a: 3.11–3.13 for every dependency depth). Longer chains have more turns and a different
  token mix (more JSON syntax), so a difference would conflate difficulty with token type.

Accounting note: the first token of a turn is charged its exit pass although its logits come
from the 4-pass prefill, and the stop-token decision is not charged; the net error is within ±3
loop-tokens per turn (< 0.2% of a dialogue). Expected runtime ~30–40 h (4 thresholds x a 4-pass
dialogue per request). Single seed (chain v3 seed 0), a stated limitation; a gate trained with
Ouro's loss on our chain data would need its own fixed-depth runs and is left out.

Review before queueing (2026-12-07, applied): logits computed from lm_head on the whole chunk, as
the stored runs (bf16 GEMM rounding could otherwise flip the first token of a turn); Spearman
with average ranks; explicit G1–G3 flags, G3 interval, gate − fixed-4 interval; three-way G1;
G2 sharpened (>= 0.85x was implied by the prompt share); q = 0.3 added.

Reading: G1–G3 together mean the per-token gate saves loops on generated tokens without
targeting the requests that need depth, so in agentic multi-turn use its savings are small and
not difficulty-aware; this qualifies 2608.18171's adaptive result rather than contradicting its
single-turn measurement. A gate that beats the hull would be reported as such and would be the
first adaptive policy to do so in our setting. Batched serving (lockstep decoding) is not re-run;
our October serving benchmark (d3b2bc00: gate speedup over fixed 4 ×1.20/1.06/1.03/1.01 at batch
1/4/8/16, older fine-tune) is cited with that caveat.

## Part B: retrofitted recurrence (pilot)

Pending the port (vendored, audited Raven code for `smcleish/Recurrent-OLMo-2-0425-train-recurrence-16`,
loader, SFT and evaluation): pilot plan, go/no-go rule and costs are added here before queueing.
