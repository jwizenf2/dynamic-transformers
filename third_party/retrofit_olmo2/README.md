# retrofit_olmo2 (vendored)

Modeling code of the retrofitted-recurrence OLMo-2 model (McLeish et al. 2025, "Teaching
Pretrained Language Models to Think Deeper with Retrofitted Recurrence", arXiv 2511.07384):
OLMo-2-0425-1B's layers rearranged into a Raven/Huginn-style recurrent-depth model with a 4-layer
prelude, a 6-layer recurrent block applied `num_steps` times with the embedded input re-injected at
every step (a linear adapter on `[state, embedding]`), and a 4-layer coda; 1.36B parameters,
untied embeddings, vocabulary 100,352, OLMo-2 attention (q/k RMSNorm, rotary base 500,000) and
post-norm blocks. Then trained further on Nemotron-CC-Math-v1 with a random number of recurrences
per step (log-normal Poisson, mean 16 after a curriculum, gradient through the last 8 steps;
`max_length=1024`; authors' `shells/olmo.sh` and `train.py`). Not an instruction model.

Copied unmodified from the Hugging Face repo `smcleish/Recurrent-OLMo-2-0425-train-recurrence-16`
at revision `bdfef4da163a85ea5a7fc0765dab6a19a3a6c43e` (last modified 2025-11-11; licence
Apache-2.0 per the model card; the HF repo has no separate LICENSE file, the authors' GitHub repo
`mcleish7/retrofitting-recurrence` is Apache-2.0). The modeling file is byte-identical to
`convert_pretrained_model/raven_modeling_minimal_olmo.py` in that GitHub repo (commit
`e21042a6f4708b9f1ad2ca1f767948debe5a9289`), and the config module is byte-identical to Huginn's
(`third_party/huginn`). Vendored so the model is loaded from audited, pinned code instead of
`trust_remote_code`.

| File | Upstream path | SHA256 |
|---|---|---|
| `raven_modeling_minimal.py` | `raven_modeling_minimal.py` | `69c25e60c9f16daf431d378fbe89abe620ea2ea8cbdb529e96f4d98a30139f9a` |
| `raven_config_minimal.py` | `raven_config_minimal.py` | `36a39939e76dc9e8f7563187c6498e012ca7f64a3d86b32ff1daa7f4c41a4278` |

Weights at the same revision (checked against the Hub's LFS SHA256 after download):
`model-00001-of-00002.safetensors` `1ea886ce27364279ba08986685b675c8c31622fc0290bcee9bade4c31d77ade9`,
`model-00002-of-00002.safetensors` `1f5c14015cc03f30fd68a86206f21378c36d3b87aeb99f247af4c9e8463aa9fb`
(float32 on disk, 5.4 GB).

Audit (2026-12-06, whole file read): imports only `torch` (including
`torch.nn.attention.flex_attention` and `torch.nn.attention.bias`), `math`, `dataclasses`,
`typing`, `transformers` (cache classes, `PreTrainedModel`, `GenerationMixin`, output classes,
`GenerationConfig`, and `Olmo2RotaryEmbedding`/`apply_rotary_pos_emb` from
`transformers.models.olmo2.modeling_olmo2`) and the sibling config module (relative import, so the
directory is a package). No file, network, subprocess, `eval`/`exec`, pickle or dynamic-import
code. Import-time side effects: (1) `torch.backends.cuda.enable_math_sdp(False)`, a process-wide
switch of the SDPA math backend; (2) registration of the classes with `transformers`' Auto
classes under `huginn_raven` (the same name Huginn's copy registers, so the two vendored modules
cannot both be imported in one process). `_init_weights` only prints. Attention uses
`scaled_dot_product_attention` unless a `flex_attention` block mask is passed (the forward pass
never builds one: `prepared_attn_mask = None`). Verdict: safe to import.

Loader patches (`scripts/lab/huginn_model.py`: `retrofit_classes`, `retrofit_config`,
`load_retrofit_olmo2`; this file stays unchanged):
* the import-time `enable_math_sdp(False)` is undone (the previous value restored);
* `_tied_weights_keys` (the 4.x list form, which transformers 5 reads as a mapping) is cleared:
  embeddings are untied in this checkpoint (`tie_embeddings: false`, `lm_head.weight` present);
* `config.rope_parameters = {"rope_type": "default", "rope_theta": 500000.0}`: transformers 5.17's
  `Olmo2RotaryEmbedding` reads `rope_parameters` (4.53, the checkpoint's version, read
  `rope_theta`). Note 5.17 returns cos/sin in float32 (4.53 cast them to the activation dtype);
  `apply_rotary_pos_emb` casts the result back, so only the rounding of the rotation differs;
* the rotary module is rebuilt after constructing the model on the meta device (its `inv_freq`
  buffer is not persistent and not in the checkpoint);
* the tokenizer is loaded with `GPT2TokenizerFast` directly: `AutoTokenizer` on the snapshot
  consults config.json's `auto_map` and asks to run remote code;
* activation checkpointing per recurrence step for training (`enable_core_checkpointing`; the
  OLMo variant dropped Huginn's `gradient_checkpointing` path), gradients verified identical.

Notes for use (from the code, config and checkpoint):
* `RavenConfig.__init__` derives `init_values` (embedding scale `sqrt(n_embd)` ≈ 45, state-init
  std .014) but the checkpoint's config.json values (`embed_scale` 1.0, std .0087) override them
  through `PretrainedConfig` kwargs; the loader asserts this.
* The recurrent state is initialised with truncated-normal noise on every forward call
  (`initialize_state`; `state_init: like-init` is not read by the code), so greedy decoding is
  deterministic only with a fixed torch seed per call (`huginn_model.greedy` seeds per position).
* `num_steps` is an int (all steps without gradient at inference) or a pair (no-grad, with-grad).
  KV-cache indices: prelude 0–3, recurrent block 4 + 6·step + layer, coda −1…−4.
* Context: rotary is computed on the fly (no table); `max_position_embeddings` 4096 is
  OLMo-2-0425's pretraining context, `block_size` 1024 matches the retrofit training length.
* config.json's `bos_token_id`/`eos_token_id` (65504/65505) and the hard-coded stop/pad ids in
  `_get_stops`, `compile_mask` and `generate_speculative` are Huginn's vocabulary, not OLMo-2's (EOS
  is `<|endoftext|>` = 100257, no BOS is added): do not use the upstream `generate` paths. The
  adaptive-compute, continuous-compute and speculative paths (`iterate_one_step`,
  `predict_from_latents`, `embed_inputs`) reference a `freqs_cis` buffer this variant does not
  have and would fail; only `forward` is used here.
* The tokenizer contains ChatML `<|im_start|>`/`<|im_end|>` (100264/100265), but their embedding
  and output rows are untrained (same norms as the unused `<|extra_id_*|>` rows).
