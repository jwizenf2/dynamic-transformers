"""Load a Raven-architecture recurrent-depth model from vendored code and decode at a fixed depth.

    from huginn_model import load_model, greedy, StepCache, CHAT
    model, tok = load_model("huginn")              # or "retrofit-olmo2"; bfloat16 on MPS (or CPU)
    ids = greedy(model, prompt_ids, StepCache(), num_steps=32, max_tokens=256, stop_ids={...})

Two models share the Raven architecture (prelude, a recurrent block applied ``num_steps`` times
with the embedded input re-injected through an adapter, coda):

* ``huginn``: Huginn-0125 (Geiping et al. 2025), ``tomg-group-umd/huginn-0125``, code in
  ``third_party/huginn``; ``load_huginn`` is unchanged from the first Huginn runs.
* ``retrofit-olmo2``: OLMo-2-0425-1B with retrofitted recurrence (McLeish et al. 2025, arXiv
  2511.07384), ``smcleish/Recurrent-OLMo-2-0425-train-recurrence-16``, code in
  ``third_party/retrofit_olmo2`` (see its README for the audit and the loader patches).

Weights are pinned revisions (safetensors, float32 on disk, cast to bfloat16); only weight, config
and tokenizer files are downloaded, the modeling code is the audited vendored copy, never
``trust_remote_code``. The two vendored modules both register ``huginn_raven`` with
``transformers``' Auto classes at import, so each is imported lazily inside its loader and only
one of them can be loaded per process.

``StepCache`` replaces the upstream per-token ``HuginnDynamicCache`` for fixed-depth decoding:
one preallocated key/value buffer per cache index (prelude blocks 0, 1, ..., recurrent block calls
P + L·step + layer for P prelude and L recurrent layers, coda blocks −1, −2, ...), appended along
the sequence axis. Every token is decoded with the same ``num_steps`` within a dialogue, so every
index has an entry for every earlier position (asserted). The random initial state of the
recurrence is made reproducible by seeding torch before every forward call (``seed``).

``CHAT`` holds each model's dialogue format (training encoding and evaluation prompt chunks).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party"))

REPO = "tomg-group-umd/huginn-0125"
REVISION = "bb6621b65e90b6a4b9b29ef88dc83866d450470c"
RETROFIT_REPO = "smcleish/Recurrent-OLMo-2-0425-train-recurrence-16"
RETROFIT_REVISION = "bdfef4da163a85ea5a7fc0765dab6a19a3a6c43e"

# Dialogue length limit used by the evaluation (a dialogue that reaches it ends unfinished).
# Huginn: its precomputed rotary table has 4,096 positions. Retrofit OLMo-2: rotary is computed
# on the fly (no hard limit); 4,096 is OLMo-2-0425's pretraining context (max_position_embeddings),
# while the recurrence retrofit itself trained on 1,024-token sequences (authors' shells/olmo.sh).
BLOCK_SIZE = {"huginn": 4096, "retrofit-olmo2": 4096}


class StepCache:
    """Preallocated KV cache keyed by the Raven block index (fixed number of steps per call).

    Each index gets one buffer [B, heads, capacity, head_dim] filled in place; capacity doubles
    when exceeded, so appending a token copies only that token (``torch.cat`` per token would copy
    the whole cache for each of the L·num_steps + P + C indices on every decoding step)."""

    def __init__(self, capacity: int = 0) -> None:
        self.capacity = capacity
        self.k: dict[int, torch.Tensor] = {}
        self.v: dict[int, torch.Tensor] = {}
        self.n: dict[int, int] = {}
        self._seen = 0

    def update(self, key_states, value_states, step_idx_tensor, lookup_strategy=None):
        i = int(step_idx_tensor)
        if i == 0:
            self._seen += key_states.shape[-2]
        b, h, t, d = key_states.shape
        if i not in self.k:
            shape = (b, h, max(self.capacity, t + 512), d)  # prompt + room to decode
            self.k[i] = key_states.new_empty(shape)
            self.v[i] = value_states.new_empty(shape)
            self.n[i] = 0
        n = self.n[i]
        if n + t > self.k[i].shape[2]:
            grow = max(n + t, 2 * self.k[i].shape[2])
            for buf in (self.k, self.v):
                new = buf[i].new_empty((b, h, grow, d))
                new[:, :, :n] = buf[i][:, :, :n]
                buf[i] = new
        self.k[i][:, :, n : n + t] = key_states
        self.v[i][:, :, n : n + t] = value_states
        self.n[i] = n + t
        assert self.n[i] == self._seen, f"cache index {i} is missing positions"
        return self.k[i][:, :, : n + t], self.v[i][:, :, : n + t]

    def get_seq_length(self, step_idx: int = 0) -> int:
        return self._seen


def _snapshot(repo: str, revision: str) -> Path:
    return Path(
        snapshot_download(
            repo,
            revision=revision,
            allow_patterns=["*.safetensors", "*.json", "*.txt"]
            if repo == RETROFIT_REPO
            else ["*.safetensors", "*.json"],
        )
    )


def _load_state(model_cls, cfg, snap: Path, dtype):
    with torch.device("meta"):
        model = model_cls(cfg)
    state = {}
    for shard in sorted(snap.glob("model-*.safetensors")):
        state.update({k: v.to(dtype) for k, v in load_file(str(shard)).items()})
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    return model, missing, unexpected


def load_huginn(device: str | None = None, dtype=torch.bfloat16):
    from huginn.raven_config_minimal import RavenConfig
    from huginn.raven_modeling_minimal import RavenForCausalLM
    from transformers import AutoTokenizer

    # transformers >= 5 expects tied weights as {target: source}; the vendored class still uses the
    # 4.x list form, which 5.17 rejects in ``tie_weights`` (patched here, vendored file unchanged)
    RavenForCausalLM._tied_weights_keys = {"lm_head.weight": "transformer.wte.weight"}

    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    snap = _snapshot(REPO, REVISION)
    cfg = RavenConfig(**json.loads((snap / "config.json").read_text()))
    model, missing, unexpected = _load_state(RavenForCausalLM, cfg, snap, dtype)
    # tied embeddings: lm_head shares wte; freqs_cis is a persistent buffer in the checkpoint
    if "lm_head.weight" in missing:
        model.lm_head.weight = model.transformer.wte.weight
        missing = [m for m in missing if m != "lm_head.weight"]
    assert not missing and not unexpected, (missing, unexpected)
    model = model.to(device).eval()
    tok = AutoTokenizer.from_pretrained(snap)
    return model, tok


def retrofit_classes():
    """(RavenConfig, RavenForCausalLM, Olmo2RotaryEmbedding) of the vendored retrofit code, with
    the import-time patches applied (the vendored file is unchanged; see
    third_party/retrofit_olmo2/README.md): its ``torch.backends.cuda.enable_math_sdp(False)`` at
    import is undone, and the 4.x list form of ``_tied_weights_keys`` (which transformers 5 would
    read as a mapping) is cleared: embeddings are untied in this checkpoint."""
    math_sdp = torch.backends.cuda.math_sdp_enabled()
    from retrofit_olmo2.raven_config_minimal import RavenConfig
    from retrofit_olmo2.raven_modeling_minimal import RavenForCausalLM

    torch.backends.cuda.enable_math_sdp(math_sdp)  # undo the vendored import-time switch
    from transformers.models.olmo2.modeling_olmo2 import Olmo2RotaryEmbedding

    RavenForCausalLM._tied_weights_keys = None
    return RavenConfig, RavenForCausalLM, Olmo2RotaryEmbedding


def retrofit_config(raw: dict):
    """RavenConfig from a config.json dict, checked and patched for transformers 5.17."""
    RavenConfig, _, _ = retrofit_classes()
    cfg = RavenConfig(**raw)
    # RavenConfig derives init_values (embed_scale sqrt(n_embd)) itself; the checkpoint's values
    # (embed_scale 1, state-init std .0087) must win, as they do through PretrainedConfig kwargs
    if "init_values" in raw:
        assert cfg.init_values == raw["init_values"], cfg.init_values
    assert not cfg.tie_embeddings and cfg.test_time_noise == 0
    # transformers 5.17's Olmo2RotaryEmbedding reads rope_parameters (4.x read rope_theta)
    cfg.rope_parameters = {"rope_type": "default", "rope_theta": float(raw["rope_theta"])}
    return cfg


def load_retrofit_olmo2(device: str | None = None, dtype=torch.bfloat16):
    """Retrofitted-recurrence OLMo-2-0425-1B (prelude 4, recurrent block 6, coda 4 layers).

    Besides ``retrofit_classes``/``retrofit_config``: the rotary module is rebuilt after the
    meta-device construction (its ``inv_freq`` buffer is not persistent, so it is not in the
    checkpoint), and the tokenizer is loaded through its concrete class (``AutoTokenizer`` on this
    snapshot consults the ``auto_map`` remote-code entry of config.json)."""
    from transformers import GPT2TokenizerFast

    _, RavenForCausalLM, Olmo2RotaryEmbedding = retrofit_classes()
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    snap = _snapshot(RETROFIT_REPO, RETROFIT_REVISION)
    cfg = retrofit_config(json.loads((snap / "config.json").read_text()))
    model, missing, unexpected = _load_state(RavenForCausalLM, cfg, snap, dtype)
    assert not missing and not unexpected, (missing, unexpected)
    model.rotary_emb = Olmo2RotaryEmbedding(config=cfg)
    model = model.to(device).eval()
    tok = GPT2TokenizerFast.from_pretrained(snap)
    assert tok.eos_token_id == EOS_OLMO2, tok.eos_token_id
    return model, tok


LOADERS = {"huginn": load_huginn, "retrofit-olmo2": load_retrofit_olmo2}


def load_model(name: str, device: str | None = None, dtype=torch.bfloat16):
    return LOADERS[name](device=device, dtype=dtype)


def enable_core_checkpointing(model) -> None:
    """Activation checkpointing per recurrence step for the retrofit model (its vendored code has
    none; Huginn's has ``model.gradient_checkpointing``). Wraps ``core_block_forward`` on the
    instance: with gradients enabled and no KV cache, one step (adapter + recurrent layers) is
    recomputed in the backward pass. The block index is a CPU tensor the original increments in
    place, so the recomputation starts from a fresh copy and the caller's index is advanced once.
    RNG state is preserved by ``checkpoint`` (no test-time noise is configured anyway)."""
    from torch.utils.checkpoint import checkpoint

    orig = model.core_block_forward
    n_layers = len(model.transformer.core_block)

    def forward(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step):
        if not torch.is_grad_enabled() or past_key_values is not None:
            return orig(x, input_embeds, freqs_cis, mask, past_key_values, block_idx, current_step)
        start = int(block_idx)

        def run(x, e, cos, sin):
            idx = torch.tensor(start, dtype=torch.long)
            return orig(x, e, (cos, sin), mask, None, idx, current_step)[0]

        y = checkpoint(run, x, input_embeds, *freqs_cis, use_reentrant=False)
        block_idx += n_layers
        return y, block_idx

    model.core_block_forward = forward


# ---------------------------------------------------------------------------------------------
# Dialogue formats. ``encode`` renders a Hermes-style conversation ({"from", "value"} turns) to
# (ids, assistant-target mask) for training; ``first_ids``/``feedback_ids`` give the evaluation
# prompt chunks (the first chunk, and the chunk after a tool result that starts with the stop
# token the decoder did not feed); ``stop_ids`` end an assistant turn.

ROLES = {"system": "system", "human": "user", "gpt": "assistant", "tool": "tool"}


class HuginnChat:
    """Huginn's own template: ``<|begin_header|>{role}<|end_header|>\\n\\n{text}<|end_turn|>``,
    assistant role "Huginn", BOS before the first turn (as in the first Huginn runs)."""

    @staticmethod
    def header(role: str) -> str:
        return f"<|begin_header|>{role}<|end_header|>\n\n"

    def encode(self, tok, row: dict, max_len: int):
        ids, mask = [tok.bos_token_id], [0]
        for m in row["conversations"]:
            role = ROLES[m["from"]]
            head = tok.encode(
                self.header("Huginn" if role == "assistant" else role), add_special_tokens=False
            )
            body = tok.encode(m["value"].strip() + "<|end_turn|>", add_special_tokens=False)
            ids += head + body
            mask += [0] * len(head) + [int(role == "assistant")] * len(body)
        return (ids, mask) if len(ids) <= max_len else None

    def first_ids(self, tok, system: str, query: str) -> list[int]:
        chunk = (
            tok.bos_token
            + self.header("system")
            + system.strip()
            + "<|end_turn|>"
            + self.header("user")
            + query.strip()
            + "<|end_turn|>"
            + self.header("Huginn")
        )
        return tok.encode(chunk, add_special_tokens=False)

    def feedback_ids(self, tok, feedback: str) -> list[int]:
        chunk = (
            "<|end_turn|>" + self.header("tool") + feedback.strip() + "<|end_turn|>"
        ) + self.header("Huginn")
        return tok.encode(chunk, add_special_tokens=False)

    def stop_ids(self, tok) -> set[int]:
        return {tok.convert_tokens_to_ids(t) for t in ("<|end_turn|>", "<|end_text|>")}


EOS_OLMO2 = 100257  # <|endoftext|>, OLMo-2's document separator (trained)


class TuluChat:
    """OLMo-2-Instruct's (Tulu 3) template, plus a ``tool`` role, all role tags as plain text:

        <|endoftext|><|system|>\\n{system}\\n<|user|>\\n{query}\\n<|assistant|>\\n{reply}<|endoftext|>
        \\n<|tool|>\\n{result}\\n<|assistant|>\\n{reply}<|endoftext|> ...

    Why: the checkpoint is a base model; its tokenizer does contain ChatML ``<|im_start|>`` and
    ``<|im_end|>`` as added tokens, but their embedding and output rows are untrained (norms equal
    to the unused ``<|extra_id_*|>`` rows) and LoRA leaves both matrices frozen. The tags here are
    ordinary text, and an assistant turn ends with the trained EOS token (OLMo-2-Instruct's
    convention), a single stop token like Huginn's ``<|end_turn|>`` and Ouro's ``<|im_end|>``.
    The leading ``<|endoftext|>`` is OLMo-2-Instruct's ``bos_token`` (pretraining documents are
    packed after EOS). Every piece (tag, text, separator) is tokenised separately, the same way in
    training and evaluation, so both see identical ids; the loss covers the assistant text and its
    EOS, not the newline after it (the evaluation feeds that with the next chunk)."""

    @staticmethod
    def _enc(tok, text: str) -> list[int]:
        return tok.encode(text, add_special_tokens=False, split_special_tokens=True)

    def tag(self, tok, role: str) -> list[int]:
        return self._enc(tok, f"<|{role}|>\n")

    def encode(self, tok, row: dict, max_len: int):
        ids, mask = [EOS_OLMO2], [0]
        prev_assistant = False
        for m in row["conversations"]:
            role = ROLES[m["from"]]
            if prev_assistant:  # newline after the assistant's EOS
                nl = self._enc(tok, "\n")
                ids += nl
                mask += [0] * len(nl)
            head = self.tag(tok, role)
            if role == "assistant":
                body = self._enc(tok, m["value"].strip()) + [EOS_OLMO2]
            else:
                body = self._enc(tok, m["value"].strip() + "\n")
            ids += head + body
            mask += [0] * len(head) + [int(role == "assistant")] * len(body)
            prev_assistant = role == "assistant"
        return (ids, mask) if len(ids) <= max_len else None

    def first_ids(self, tok, system: str, query: str) -> list[int]:
        return (
            [EOS_OLMO2]
            + self.tag(tok, "system")
            + self._enc(tok, system.strip() + "\n")
            + self.tag(tok, "user")
            + self._enc(tok, query.strip() + "\n")
            + self.tag(tok, "assistant")
        )

    def feedback_ids(self, tok, feedback: str) -> list[int]:
        return (
            [EOS_OLMO2]
            + self._enc(tok, "\n")
            + self.tag(tok, "tool")
            + self._enc(tok, feedback.strip() + "\n")
            + self.tag(tok, "assistant")
        )

    def stop_ids(self, tok) -> set[int]:
        return {EOS_OLMO2}


CHAT = {"huginn": HuginnChat(), "retrofit-olmo2": TuluChat()}


@torch.no_grad()
def greedy(
    model,
    ids: list[int],
    cache: StepCache,
    num_steps: int,
    max_tokens: int,
    stop_ids: set[int],
    seed: int = 0,
) -> list[int]:
    """Feed ``ids`` after what ``cache`` holds, then greedy-decode until a stop token."""
    device = next(model.parameters()).device
    steps = int(num_steps)  # a plain int: the vendored forward calls len() on tensors
    pos = cache.get_seq_length()
    out: list[int] = []
    x = torch.tensor([ids], device=device)
    for t in range(max_tokens + 1):
        torch.manual_seed(seed + pos)
        cache_position = torch.arange(pos, pos + x.shape[1], device=device)
        logits = model(
            input_ids=x,
            num_steps=steps,
            past_key_values=cache,
            use_cache=True,
            cache_position=cache_position,
            output_details={
                "return_logits": True,
                "return_latents": False,
                "return_head": False,
                "return_stats": False,
            },
        ).logits
        pos += x.shape[1]
        tid = int(logits[0, -1].argmax())
        if tid in stop_ids or t == max_tokens:
            break
        out.append(tid)
        x = torch.tensor([[tid]], device=device)
    return out
