# GLM-5 DSA indexer and MTP contract

The hybrid GLM-5 loader handles the `glm5next` and `glm5-next` GGUF architecture tags.
`glm_moe_dsa` dispatches through the DeepSeek2 loader. The rules below apply to the
hybrid loader's main and MTP DSA blocks.
[Architecture tags](../crates/rustymetal/src/gguf/config.rs) · [Loader dispatch](../crates/rustymetal/src/gguf/model.rs)

## Projections and key preprocessing

- When `indexer_q.weight` takes the MLA query-LoRA rank and that rank differs from
  `hidden_size`, the indexer projects `q_resid = q_a_norm(q_a(h_in))`, the same normalized
  intermediate fed to `q_b`. A width equal to `hidden_size` selects `h_in`, including
  when the two widths coincide. Any other width is refused. `indexer_k` and
  `indexer_weights` always project `h_in`. The projections are widened to `F32`
  for indexer preprocessing and scoring.
  [GGUF loader](../crates/rustymetal/src/gguf/glm5.rs) · [Projections](../crates/rustymetal/src/glm5/mix.rs)
- A key norm weight with a bias selects `F32` LayerNorm. A weight alone selects
  RMSNorm. With neither tensor, key normalization is skipped. A bias alone is
  refused. `attention.index_k_norm_eps` (or `index_k_norm_eps`) defaults to `1e-6`
  for LayerNorm. The indexer rotates the configured leading or trailing channels
  after key normalization. `attention.index_rope_dim` defaults to the indexer
  head dimension. `attention.index_rope_traditional` (also `attention.indexer_rope_interleave`)
  and `attention.index_rope_at_tail` default to false, selecting split-half pairing
  and leading channels. The loader also accepts these suffixes without `attention.`.
  `attention.index_weights_scale` (or `index_weights_scale`) defaults to `1.0`.
  [RoPE and normalization contract](FP_CONTRACT_ROPE.md)
- For `kpool == 1`, each new projected key is normalized when configured and
  rotated before append, including before the context reaches `top_k`. The
  selector sees the populated prefix of the `F32` buffer. Length-dependent
  `Scaling::Dynamic` is refused. For `kpool > 1`, complete pools are formed by
  adding raw keys in ascending token order in `F32` and multiplying by the `F32`
  reciprocal of `kpool`. The pool is then normalized when configured and rotated
  at the first token's position. The default GGUF `index_kpool` is `4`.
  [Pooling and scoring](../crates/rustymetal/src/glm5/kpool.rs) · [Cache layout](fp-contract/kvcache.md#persisted-glm-5-dsa-indexer-keys)

## Causal selection and sharing

- For each pool `j`, score `sum_h(ReLU(q_h · k_j) * w_h)` in `F32`, applying the
  configured `weights_scale` to the projected head weights before scoring. The
  ReLU keeps the dot only when it compares greater than zero. A query at absolute
  position `p` can select only pools `j < floor((p + 1) / kpool)`. The selected
  pool count is `min(n_pool, max(1, floor(top_k / kpool)))`. The selector gives
  ties to the lower index and emits the selected indices in ascending order.
  Causal selections outside the visible range expand to sentinel `T_kv`. With
  `kpool > 1`, `always_select_tail` also appends the visible incomplete local
  tail. With no complete pools in the cache, selection returns the raw-key range
  and sparse MLA masks future positions. When tail selection is disabled but an
  early causal row has no complete pool yet, selection supplies its visible raw keys.
  [Scoring and selection](../crates/rustymetal/src/glm5/kpool.rs) · [Long-row top-k](../crates/rustymetal/src/eval/qsa_select.rs)
- Main-model `attention.index_share_groups` takes precedence over `attention.indexer_types`
  or `indexer_types`. In the string array, `full` starts a group, `shared` uses the most
  recent `full` group, and `none`, `dense`, and the empty string leave the layer ungrouped.
  A `shared` entry before any `full` is refused. Within a forward pass, a layer with
  cached group indices attends to those indices using its own MLA latent keys and
  skips its indexer. A grouped DSA layer with neither cached indices nor an
  indexer errors. Ragged batching tracks groups independently for each slot.
  [Metadata parsing](../crates/rustymetal/src/gguf/glm5.rs) · [Single-slot forward](../crates/rustymetal/src/glm5/model.rs) · [Batched forward](../crates/rustymetal/src/glm5/batch_decode.rs)
- `index_share_for_mtp_iteration` defaults to false. When enabled, later draft
  iterations can reuse iteration zero's top-k for the same MTP block, taking the
  last `T_q` rows if there are enough rows. Otherwise the block runs its indexer.
  A reuse hit advances MLA state and the block's logical length while leaving
  the indexer stores as they were. Verified state population runs the indexer.
  Draft and population entry points preflight every block's `kpool == 1` Dynamic
  RoPE and legacy `idx_pool` refusals before running the cascade. Each block
  publishes new handles, length, and shared indices only after its graph is built.
  [Share lookup](../crates/rustymetal/src/glm5.rs) · [MTP forward and preflight](../crates/rustymetal/src/glm5/mtp.rs)
