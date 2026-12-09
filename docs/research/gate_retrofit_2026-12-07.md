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

## Part B: retrofitted recurrence, OLMo-2 (pilot)

Model: `smcleish/Recurrent-OLMo-2-0425-train-recurrence-16` (McLeish et al., arXiv 2511.07384;
OLMo-2-0425-1B converted to prelude 4 / recurrent block 6 / coda 4 layers, trained with random
recurrence, mean 16; Apache-2.0; revision bdfef4da). Code vendored unmodified and audited in
`third_party/retrofit_olmo2/` (patches only in `scripts/lab/huginn_model.py`'s loader; Huginn's
behaviour verified unchanged). The same family of checkpoints was evaluated single-turn by
2608.18171.

Fine-tune (`huginn_sft.py --model retrofit-olmo2`): LoRA r32/α64 on prelude, core, coda and
adapter; chain v3's stage-2 data mix (Hermes FC + synthetic chains + MathQA train, 6,000
conversations, max 2,048 tokens), 1,500 optimizer steps; recurrence sampled as in the checkpoint's
training (mean 16, gradient through the last 8). Chat format: OLMo-2-Instruct's Tulu template with
a tool role, tags as plain text, stop at the trained EOS. Not the identical recipe to Huginn's run
(8 vs 4 backpropagated steps, a different template): model-matched choices, stated as such.

Pilot evaluation (`huginn_nestful.py`, multi-turn, every call executed, NESTful grading): NESTful
[0, 240) and the first 240 GSM8K test tasks in the depth-balanced order (as Ouro's runs) at 2, 4,
8, 16, 32 recurrences. Shallow = 4, deep = 16 (the trained mean), stable = 32 (2x); 2 is far
outside the trained depth distribution (a floor reading, like Huginn's 4). Before the evaluation,
the fine-tune's held-out validation CE at 4/16/32 is reported (a cheap check that depth still
lowers the loss after LoRA).

Go/no-go per benchmark, fixed now: continue to the full evaluation (the remaining requests of
NESTful [0, 720) or GSM8K 800, the full-plan condition at 4 and 16, P1–P5 and P7 by
`replication_metrics.py --shallow 4 --deep 16 --stable 32`, and the non-looped parent
OLMo-2-0425-1B with the same LoRA recipe as 2608.18171's control) only if (a) accuracy at 16
recurrences is >= .10, (b) at least 12 of the 240 requests are wrong at 4 and right at 16 (5%,
Huginn's rate: 24 of 480), and (c) the paired 4 → 16 gain has a 90% bootstrap lower bound > 0
(the reverse count, right at 4 and wrong at 16, is reported). The parent control is deferred to the
full evaluation because it needs a separate non-looped pipeline and only matters if the retrofit
is usable. If neither benchmark passes, the retrofit is reported as too weak for the analysis (with
its accuracy by depth), as 2608.18171 found retrofitted models far weaker than Ouro on NESTful.
Secondary: accuracy split by whether the dialogue stayed within 1,024 positions (the retrofit's
training length; nearly all NESTful dialogues exceed it, fewer GSM8K ones).

Risks stated before running: the retrofit was trained on 1,024-token sequences while NESTful
prompts are 850–1,000 tokens and dialogues run longer (evaluation cap 4,096 positions, as for
Huginn); a 1B model may sit at the floor. Cost estimate: fine-tune 6–15 h, pilot evaluation
~5–10 h on the lab (MacBook: 2–3 min per request for all five depths). Runs after the exit-gate
job (GPU jobs strictly sequential). The adapters, training state and pilot rows are copied to
`~/AI/keep/retrofit-chain` by hand after each stage (the lab sandbox blocks writes outside the
project); the plan restores them into a fresh folder.

Review before queueing (2026-12-07, applied): restore stages for a kept state/adapters; stale
comments fixed; the 20/240 bar lowered to Huginn's 5% rate with a paired-gain condition; the
non-looped parent control scheduled for the full evaluation; the 1,024-position split and the
depth-2 floor note added. Huginn's SFT/eval code paths verified unchanged (prompt and stop ids,
defaults, output folders).

## Results, Part A (job 3e5ed1c0, finished 2026-12-08; `results/gate_multiturn/analysis.json`)

Validation: q = 1.0 reproduced the stored 4-loop dialogue on 20/20 requests per set (texts and
outcomes). Prompt tokens are 85% (NESTful) and 87% (GSM8K) of a 4-loop dialogue's tokens.

| Set, q | accuracy | cost vs fixed 4 | exit/generated token | gain vs 1–4 hull (90% CI) | gate − fixed 4 (90% CI) | G1 |
|---|---|---|---|---|---|---|
| NESTful 0.3 | .453 | .896 | 1.20 | −.025 (−.043 to −.007) | −.047 (−.069 to −.025) | not better |
| **NESTful 0.5 (primary)** | .457 | .931 | 2.09 | **−.028 (−.043 to −.014)** | −.043 (−.061 to −.025) | **NOT BETTER THAN MIX** |
| NESTful 0.65 | .492 | .964 | 3.04 | −.001 (−.012 to +.011) | −.008 (−.021 to +.004) | not better |
| NESTful 0.8 | .500 | .999 | 3.98 | +.0002 | .000 | = fixed 4 |
| GSM8K 0.3 | .723 | .906 | 1.20 | −.031 (−.048 to −.014) | −.041 (−.061 to −.020) | not better |
| GSM8K 0.5 | .765 | .932 | 2.09 | +.008 (−.004 to +.021) | +.001 (−.014 to +.016) | inconclusive |
| GSM8K 0.65 | .760 | .966 | 3.03 | −.000 (−.008 to +.007) | −.004 (−.013 to +.005) | not better |
| GSM8K 0.8 | .764 | .999 | 3.98 | +.0001 | .000 | = fixed 4 |

Fixed depths 1–4: NESTful .168/.374/.449/.500 at .25/.51/.76/1.0x; GSM8K .295/.605/.738/.764.
At q = 0.8 the gate exits at pass ~4 on almost every token, i.e. it is fixed 4 loops; the script's
flag reads "GATE BEATS MIX" from a +.0002 hull-interpolation artifact (interval +.0001 to +.0002),
reported here as equal to fixed 4.

G1 (primary, NESTful q = 0.5): NOT BETTER THAN MIX (−.028, CI −.043 to −.014); the gate loses
4.3 points against fixed 4 at 0.93x cost. On GSM8K at q = 0.5 it matches fixed 4 (+.001) at 0.93x
cost and beats the 2/4 chord (+.023, CI +.008 to +.037), but not the 1–4 hull (inconclusive).
G2 SUPPORTED: cost >= 0.90x at q = 0.5 on both sets (.931, .932); even at q = 0.3, where generated
tokens exit at pass 1.2, the cost is .90x, because the prompt (85–87% of tokens) must run every
pass. G3 SUPPORTED on both sets at every q: mean exit on 6–8-call minus 2–3-call requests
+.010 to +.043 passes (all intervals within ±0.2; Spearman .18–.79 with chain length reflects
these tiny, consistent shifts).

Reading: in multi-turn executed dialogues the per-token gate halves the loops per generated token
(2.09 at q = 0.5, the metric 2608.18171 reports) but saves only ~7% of loop-tokens, and it does not
give harder requests more depth. On GSM8K it matches fixed 4 at 0.93x, consistent with
2608.18171's single-turn claim; on NESTful's longer chains it costs 4 points; at no threshold does
it beat the best mix of fixed depths. Per-token adaptivity therefore does not rescue per-request
allocation: it trims depth uniformly where the shared prompt dominates the cost.

## Results, Part B pilot (job c50bc88d, finished 2026-12-09, 11.2 h; adapters and rows kept in
## `~/AI/keep/retrofit-chain`)

Fine-tune: 1,500 steps; held-out validation CE at 4/16/32 recurrences .404/.397/.397 (step 250)
→ .328/.324/.323 (step 1,500): depth barely lowers the loss beyond 4.

Accuracy by recurrences 2 / 4 / 8 / 16 / 32 (240 requests each; ~5 calls per dialogue, tool
errors <= .07):

| Set | 2 | 4 | 8 | 16 | 32 | 4 → 16: wins / losses | gain (90% CI) | Go/no-go |
|---|---|---|---|---|---|---|---|---|
| NESTful [0, 240) | .025 | .146 | .175 | .158 | .154 | 9 / 6 | +.013 (−.013 to +.042) | NO-GO |
| GSM8K first 240 | .067 | .212 | .229 | .221 | .221 | 13 / 11 | +.008 (−.025 to +.042) | NO-GO |

NESTful fails (a) is met (.158 >= .10) but (b) 9 < 12 wins and (c) the interval includes 0;
GSM8K meets (a) and (b) (13 wins) but fails (c). By the pre-registered rule the retrofit is not
carried to the full evaluation. Secondary: only 4% (NESTful) and 2% (GSM8K) of dialogues stay
within the 1,024 training positions, so the split is uninformative (accuracy at 16 inside /
outside .22/.16 and .50/.22 on 9 and 5 requests).

Exploratory (not pre-registered): the retrofit is stronger than Huginn on NESTful (.15–.18 vs
.04–.09) but its depth benefit is spent by 4–8 recurrences, well below its training mean of 16:
2 → 8 recurrences gains +.150 (NESTful) and +.162 (GSM8K), 8 → 32 nothing. The requests that
2 → 8 fixes were mostly formulation errors at 2 (wrong plan or operation: NESTful 31/36, .86;
GSM8K 34/43, .79, with 9 unfinished), the same pattern as P1 for Ouro and Huginn; 2 is outside the
trained depth distribution, so this is a floor comparison and not a test.

Reading: a second pretrained family (OLMo-2, retrofitted) shows depth helping tool calling only up
to a few recurrences and the fixes being formulation errors, but it has too little depth headroom
in the trained range for the chain-length, plan and routing analyses. Reported as partial,
exploratory support alongside Huginn; the non-looped parent control and the Llama-3.2 retrofit
are not run.
