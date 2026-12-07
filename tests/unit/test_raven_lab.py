"""Lab code for Raven-architecture recurrent models (scripts/lab/huginn_model.py), no downloads.

A tiny randomly initialised model built from the vendored retrofitted-recurrence OLMo-2 code
(third_party/retrofit_olmo2) checks the parts the real checkpoint relies on: StepCache decoding
equals one uncached forward pass, greedy decoding is reproducible with a seed, activation
checkpointing does not change gradients; a character-level stand-in tokenizer checks that the
OLMo-2 dialogue format gives the evaluation the same ids as training.
"""

import sys
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts/lab"))
import huginn_model as hm  # noqa: E402

OD = {"return_logits": True, "return_latents": False, "return_head": False, "return_stats": False}


@pytest.fixture(scope="module")
def tiny():
    _, RavenForCausalLM, Olmo2RotaryEmbedding = hm.retrofit_classes()
    raw = dict(
        n_embd=64,
        n_heads=4,
        n_layers=5,
        n_layers_in_prelude=1,
        n_layers_in_recurrent_block=2,
        n_layers_in_coda=2,
        intermediate_size=96,
        vocab_size=128,
        padded_vocab_size=128,
        tie_embeddings=False,
        qk_bias=False,
        block_size=256,
        max_position_embeddings=256,
        mean_recurrence=4,
        mean_backprop_depth=2,
        rope_theta=10000.0,
        init_values={"embed_scale": 1.0, "embedding": 0.02, "out_proj": 0.02, "std": 0.02},
    )
    cfg = hm.retrofit_config(raw)
    torch.manual_seed(0)
    model = RavenForCausalLM(cfg).float().eval()
    model.rotary_emb = Olmo2RotaryEmbedding(config=cfg)
    return model


def test_step_cache_matches_uncached_forward(tiny):
    ids = torch.randint(0, 128, (1, 11), generator=torch.Generator().manual_seed(1))
    for steps in (1, 3):
        with torch.no_grad():
            full = tiny(input_ids=ids, num_steps=steps, init_scale=0.0, output_details=OD).logits
            cache, pos, parts = hm.StepCache(), 0, []
            for a, b in ((0, 5), (5, 8), (8, 9), (9, 10), (10, 11)):  # prompt, chunk, tokens
                parts.append(
                    tiny(
                        input_ids=ids[:, a:b],
                        num_steps=steps,
                        init_scale=0.0,
                        past_key_values=cache,
                        use_cache=True,
                        cache_position=torch.arange(a, b),
                        output_details=OD,
                    ).logits
                )
                pos = b
        assert cache.get_seq_length() == pos == 11
        # prelude 1 + 2·steps recurrent + coda 2 cache indices
        assert len(cache.k) == 1 + 2 * steps + 2
        torch.testing.assert_close(torch.cat(parts, dim=1), full, rtol=1e-4, atol=1e-4)


def test_greedy_is_reproducible_with_seed(tiny):
    prompt = [3, 14, 15, 92, 65]
    a = hm.greedy(tiny, prompt, hm.StepCache(), 3, 6, stop_ids=set(), seed=7)
    b = hm.greedy(tiny, prompt, hm.StepCache(), 3, 6, stop_ids=set(), seed=7)
    assert a == b and len(a) == 6


def test_core_checkpointing_keeps_gradients(tiny):
    import copy

    ids = torch.randint(0, 128, (1, 9), generator=torch.Generator().manual_seed(2))
    grads = []
    for ckpt in (False, True):
        model = copy.deepcopy(tiny).train()
        if ckpt:
            hm.enable_core_checkpointing(model)
        torch.manual_seed(3)
        out = model(input_ids=ids, num_steps=(1, 2), output_details=OD).logits
        torch.nn.functional.cross_entropy(out[0, :-1], ids[0, 1:]).backward()
        grads.append({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert any("core_block" in k for k in grads[0])
    for k in grads[0]:
        torch.testing.assert_close(grads[0][k], grads[1][k], rtol=0, atol=0)


class CharTokenizer:
    """Stand-in for the OLMo-2 tokenizer: one id per character (no merges, no special tokens)."""

    def encode(self, text, add_special_tokens=False, split_special_tokens=False):
        assert split_special_tokens, "role tags must be tokenised as text"
        return [ord(c) for c in text]


def test_tulu_chat_training_ids_equal_evaluation_ids():
    fmt, tok = hm.TuluChat(), CharTokenizer()
    row = {
        "conversations": [
            {"from": "system", "value": "Tools: add. "},
            {"from": "human", "value": "1+2?"},
            {"from": "gpt", "value": "<tool_call>add</tool_call>"},
            {"from": "tool", "value": " 3 "},
            {"from": "gpt", "value": "3"},
        ]
    }
    ids, mask = fmt.encode(tok, row, 10_000)
    # what the evaluation feeds: first chunk, reply (stop token not fed), feedback chunk, reply
    reply1, reply2 = tok.encode("<tool_call>add</tool_call>", split_special_tokens=True), [ord("3")]
    fed = (
        fmt.first_ids(tok, "Tools: add. ", "1+2?")
        + reply1
        + fmt.feedback_ids(tok, " 3 ")
        + reply2
        + [hm.EOS_OLMO2]
    )
    assert ids == fed
    assert ids[0] == hm.EOS_OLMO2 and fmt.stop_ids(tok) == {hm.EOS_OLMO2}
    # loss on the assistant replies and their EOS only
    targets = [t for t, m in zip(ids, mask, strict=True) if m]
    assert targets == reply1 + [hm.EOS_OLMO2] + reply2 + [hm.EOS_OLMO2]
    text = "".join(chr(t) if t != hm.EOS_OLMO2 else "<EOS>" for t in ids)
    assert text == (
        "<EOS><|system|>\nTools: add.\n<|user|>\n1+2?\n<|assistant|>\n"
        "<tool_call>add</tool_call><EOS>\n<|tool|>\n3\n<|assistant|>\n3<EOS>"
    )
    assert fmt.encode(tok, row, len(ids) - 1) is None
