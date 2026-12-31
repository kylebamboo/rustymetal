# GLM-5 DSA indexer, looped decoder, and MTP contract

The hybrid GLM-5 loader handles the `glm5next`, `glm5-next`, and `glm_loop` GGUF architecture tags.
For the `glm_moe_dsa` and `deepseek2` tags, the loader selects the GLM-5 path when the
architecture namespace contains indexer head-count or type metadata, or any tensor name ends in
`.indexer_q.weight`, `.indexer_k.weight`, or `.indexer_weights.weight`. Without those
markers, both tags use the DeepSeek2 path. For promoted DeepSeek2, the main decoder
and the MTP head have distinct indexer loading rules. The [MTP serving contract](FP_CONTRACT_SAMPLING_EXT.md#4-mtp-depth-and-draft-head-in-serve)
covers adaptive depth and the optional draft projection gathered from the first MTP block's
head projection, with the main LM head as fallback.
[Architecture tags](../crates/rustymetal/src/gguf/config.rs) · [Loader dispatch](../crates/rustymetal/src/gguf/model.rs)

## DeepSeek2 GGUFs with DSA

For a promoted `deepseek2` file, `hc_mult` and `index_kpool` default to 1. The
geometry scan covers the first `block_count - nextn_predict_layers` blocks, which
are the main decoder stack. Indexer head count and dimension come from positive
metadata or consistent main-block producer geometry. For a main-block producer,
the Q, K, and head-weight projections must all be present and 2D. Their output
widths are `head_count * head_dim`, `head_dim`, and `head_count`, respectively.
The K and head-weight inputs must match `hidden_size`. The Q input can also match
the query-LoRA rank. The scan requires shape `[head_dim]` for each main-block
indexer key norm weight or bias it finds. The file is refused if supplied geometry
conflicts with the projections or main-block producers disagree. With no main-block
producer geometry to infer from, positive head-count metadata is required and an
omitted head dimension defaults to 64.

A main DSA block without its own indexer must either reuse an earlier producer of
its share group or be ungrouped and explicitly marked dense (`none`, `dense`, or
an empty string) in the indexer-type array. A share-group value of `-1` by itself
leaves a block ungrouped. The loader returns `Error::Format` for a missing required
main-block producer or a main stack with no active indexer.

[Geometry validation](../crates/rustymetal/src/gguf/glm5/config.rs) ·
[Block layout validation](../crates/rustymetal/src/gguf/glm5/mod.rs)

The MTP loader loads each DSA block separately with no share group. An absent
`indexer_q.weight` is accepted and yields no indexer. To load an indexer, the block
loader checks the Q, K, and head-weight projection widths using the resolved
geometry. MTP key norm tensors load through the tensor loader without the
main-stack `[head_dim]` scan. The MTP loader assigns share group `0` only after
an indexer loads successfully.

[MTP block loader](../crates/rustymetal/src/gguf/glm5/blocks.rs) ·
[Key norm tensor loading](../crates/rustymetal/src/gguf/tensor_load.rs)

## DSA metadata validation

When the indexer head count is positive, a zero or odd head dimension or a zero
`index_topk` returns `Error::Format`. The RoPE dimension must be positive, even,
and at most the head dimension. Enabling Hadamard preprocessing requires a
power-of-two head dimension. Both of those geometry checks return
`Error::InvalidArgument`. The resolved key norm epsilon must be finite and
strictly positive, including when the head count is zero. Invalid epsilon
metadata returns `Error::Format`.
[Metadata parser](../crates/rustymetal/src/gguf/glm5/config.rs)

## Projections and key preprocessing

- When `indexer_q.weight` takes the MLA query-LoRA rank and that rank differs from
  `hidden_size`, the indexer projects `q_resid = q_a_norm(q_a(h_in))`, the same normalized
  intermediate fed to `q_b`. A width equal to `hidden_size` selects `h_in`, including
  when the two widths coincide. Any other width is refused. `indexer_k` and
  `indexer_weights` always project `h_in`. The projections are widened to `F32`
  for indexer preprocessing and scoring.
  [GGUF loader](../crates/rustymetal/src/gguf/glm5/blocks.rs) · [Projections](../crates/rustymetal/src/glm5/mix.rs)
- For unlooped GLM-5, a key norm weight with a bias selects `F32` LayerNorm. A weight alone selects
  RMSNorm. With neither tensor, key normalization is skipped. A bias alone is
  refused. `attention.index_k_norm_eps` (or `index_k_norm_eps`) defaults to `1e-6`
  for LayerNorm. The indexer rotates the configured leading or trailing channels
  after key normalization. `attention.index_rope_dim` defaults to the indexer
  head dimension. `attention.index_rope_traditional` (also `attention.indexer_rope_interleave`)
  and `attention.index_rope_at_tail` default to false, selecting split-half pairing
  and leading channels. The loader also accepts these suffixes without `attention.`.
  These rotation defaults are for unlooped GLM-5, as is the default `1.0` for both
  `attention.index_weights_scale` and `attention.index_score_scale` (also accepted without
  the `attention.` prefix).
  [RoPE and normalization contract](FP_CONTRACT_ROPE.md)
- For `kpool == 1`, each new projected key is normalized when configured and
  rotated before append, including before the context reaches `top_k`. The
  selector sees the populated prefix of the `F32` buffer. Length-dependent
  `Scaling::Dynamic` is refused. For `kpool > 1`, complete pools are formed by
  adding raw keys in ascending token order in `F32` and multiplying by the `F32`
  reciprocal of `kpool`. The pool is then normalized when configured and rotated
  at the first token's position. The unlooped GGUF default for `index_kpool` is `4`, or `1` for promoted `deepseek2`.
  [Pooling and scoring](../crates/rustymetal/src/glm5/kpool.rs) · [Cache layout](fp-contract/kvcache.md#persisted-glm-5-dsa-indexer-keys)

## Causal selection and sharing

- For each pool `j`, score `sum_h(ReLU(score_scale * (q_h · k_j)) * w_h)` in `F32`.
  Apply `weights_scale` to the projected head weights before scoring. Both scale multiplies
  are skipped when their respective factor is `1.0`. The
  ReLU keeps the dot only when it compares greater than zero. A query at absolute
  position `p` can select only pools `j < floor((p + 1) / kpool)`. The selected
  pool count is `min(n_pool, max(1, floor(top_k / kpool)))`. The selector gives
  ties to the lower index and emits the selected indices in ascending order.
  Causal selection uses `Prim::QsaSelect` over visible pools only. Unfilled output lanes carry
  sentinel `T_kv`, even when a selected visible score is NaN. With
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
  [Metadata parsing](../crates/rustymetal/src/gguf/glm5/config.rs) · [Single-slot forward](../crates/rustymetal/src/glm5/model.rs) · [Batched forward](../crates/rustymetal/src/glm5/batch_decode.rs)
- `index_share_for_mtp_iteration` defaults to false. When enabled, later draft
  iterations can reuse iteration zero's top-k for the same MTP block, taking the
  last `T_q` rows if there are enough rows. Otherwise the block runs its indexer.
  A reuse hit advances MLA state and the block's logical length while leaving
  the indexer stores as they were. Verified state population runs the indexer.
  Draft and population entry points preflight every block's `kpool == 1` Dynamic
  RoPE and legacy `idx_pool` refusals before running the cascade. Each block
  publishes new handles, length, and shared indices only after its graph is built.
  [Share lookup](../crates/rustymetal/src/glm5.rs) · [MTP forward and preflight](../crates/rustymetal/src/glm5/mtp.rs)

## GLM-5.4 looped decoder

- `glm_loop` defaults to two cycles, a 128-token Pass-2 window, and `hc_mult = 1`.
  With 78 physical layers, the default core is `26..54`. Other layer counts need a
  valid explicit range. The loader requires `loop_cycles >= 2`, a nonempty range
  within the physical layers, a positive window, and `hc_mult == 1`. It reuses
  the physical weights on each cycle and assigns separate logical cache slots,
  giving 106 slots for the 78-layer layout. Later DSA passes use the same
  physical layer’s Pass-1 KV and selection plus their own causal window.
  A dense Pass-1 DSA block supplies a full-prefix index table, masked causally
  by Two-Bank Sparse MLA. A missing Pass-1 snapshot is an error.
  [Schedule and snapshot](../crates/rustymetal/src/glm5/loop_core.rs) ·
  [Cache and Two-Bank arithmetic](fp-contract/kvcache.md#glm-54-glm_loop-106-slot-kv-storage-and-two-bank-sparse-mla)
- Every cycle needs one unquantized `F32`, `F16`, or `BF16` gate weight `[1, hidden_size]`
  and bias `[1]`. Aliases use either `loop_region_gate_1_{c}` or `loop_damp_gates.{c}`
  with an empty, `model.`, or `model.language_model.` prefix. Missing pairs, duplicate
  aliases for the same tensor, and wrong shapes are refused. At cycle exit, the scalar
  gate blends `x_prev + beta * (h - x_prev)` with the activation-dtype boundaries in the
  [RoPE and gate contract](FP_CONTRACT_ROPE.md).
  [Gate loader](../crates/rustymetal/src/gguf/glm5/blocks.rs)
- Looped models require `index_kpool = 1` and biased key LayerNorm for each loaded
  indexer, including MTP. For the `glm_loop` tag, defaults include head width 128,
  leading interleaved RoPE over `min(64, index_head_dim)` channels, full-width Hadamard
  preprocessing, and `top_k = 2048`. The default score scale is
  `rsqrt(index_head_dim)`, and the default projected-weight scale is
  `rsqrt(index_num_heads)` when indexer heads are configured.
  [GGUF metadata](../crates/rustymetal/src/gguf/glm5/config.rs) ·
  [RoPE and Hadamard order](FP_CONTRACT_ROPE.md)

### Runtime KV memory estimate

`LlamaModel::kv_estimate` walks the logical execution schedule. Each DSA slot
bills a latent row of `(kv_lora_rank + qk_rope_head_dim) * store_dtype.size()` bytes.
`KvCacheConfig::store_dt` resolves that dtype from the cache configuration and
activation dtype. With default unquantised storage it uses BF16 for F32 activations
and the activation dtype for F16 or BF16 activations. Full backing uses the cache
growth schedule at `max(context, reserve)`. In GLM Loop, the estimate
puts the Pass-2 window's share in `bytes` and the rest of the flat MLA backing
in `growth_bytes`. If the first allocation is smaller than the final capacity,
`growth_bytes` also includes overlap with the preceding allocation size.
The overlap counts at most `ceil(512 MiB / new backing bytes)` old stores,
capped at the number of logical MLA stores.

With `dyadic_sparse` configured, each non-Pass-2 MLA slot without an indexer
or a share group adds the bucketed packed tree and coefficients to `bytes` and
145 bytes per token to `bytes_per_token`. The resident metadata estimate starts
at 80 context rows and uses a 256-row minimum capacity.
[Sparse MLA metadata estimate](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)

Each non-Pass-2 indexer without a share group is counted once, and each populated
share group is counted once across the schedule. Indexer keys use F32 rows of
`index_head_dim` elements. With `kpool == 1` their capacity is the next power of
two of the context with a minimum of 64 rows. With `kpool > 1`, the estimate bills
the context rows plus a separate `floor(context / kpool)`-row pool. Each logical
KDA slot adds the bucketed F32 recurrent matrix and convolution history, plus
one copy of both under `KvUse::MultiTurn`. The recurrent matrix has
`hv * dk * dv` elements and the history has
`(conv_kernel - 1) * (2 * hk * dk + hv * dv)` elements.
For Two-Bank Sparse MLA, the transient estimate adds the maximum across Pass-2
slots of the two bucketed F32 latent banks, each with one pad row. The estimate
uses `context` rows for the first bank and `min(context, loop_swa_window)` rows
for the second.
[Runtime estimate](../crates/rustymetal/src/glm5/kv_estimate.rs) ·
[Header-only serving estimate](SERVE_TUNING.md#header-only-memory-sizing-api)

### Streaming Hugging Face conversion

The converter recognizes `model_type` `glm_loop` or `glm_loop_text` at the root or in
`text_config`, or `architectures[0]` `GlmLoopForCausalLM` or
`GlmLoopForConditionalGeneration`. It emits a text GGUF tagged `glm_loop`, preserving
gate source dtypes and names in canonical `loop_region_gate_1_{c}.{weight,bias}` form.
It skips `model.visual.*` and `visual.*` tensors and maps inline NextN blocks when
present. Before tensor streaming it requires both key norm tensors for every
planned `indexer_q.weight`, including those in MTP blocks. It accepts `default` or
`yarn` RoPE types when specified. The output type is `f16`, `bf16`, or `f32`.

Unstacked routed experts and direct tensors stream through zero-GPU, zero-`mmap`
`DiskSafeTensors` positioned reads (`read_range_into`) using `SLAB_BUDGET_BYTES = 64 MiB`
as a per-slab sizing budget: rank-`>= 2` direct tensors and unstacked routed experts
size ascending row slabs via `gguf_write::slab_rows_for_budget` (emitting unstacked
routed experts in ascending expert ID order into 3-D GGUF tensors), while rank-1 direct
tensors stream in element chunks sized by `SLAB_BUDGET_BYTES / per_elem`
(`glm_loop/io.rs:226-248`). Because `64 MiB` is a per-slab sizing budget rather than an
absolute live-buffer ceiling across dtype transitions, a single stacked tensor containing
mixed `F8_E4M3` (`MXFP8`) and plain float (`BF16`/`F16`/`F32`) experts
(`glm_loop/mod.rs:471-525`) retains the outer-loop `raw_s`, `out_f32`, and `enc` buffers
allocated for an earlier `MXFP8` expert when `raw_w` grows for a subsequent passthrough
expert (`glm_loop/io.rs:252-302, 322-339`; for consecutive `4096×4096` `MXFP8` + `BF16`
experts with `BF16` output, the `MXFP8` step is `floor(64 MiB / 28,928) = 2,319` rows,
giving a source-derived live-buffer lower bound of `90,546,176` bytes / `86.35 MiB`
before `raw_s` or `Vec` spare capacity).
For `F8_E4M3` expert weights the companion `weight_scale_inv` must be `U8` or
`F8_E8M0`. Each scale covers 32 contiguous input columns and either one output
row or a group of 32 output rows. The converter multiplies the decoded float by
`2^(e - 127)` in `F32` (two ordered multiplies for `e < 2`), then encodes to the
requested outtype. Scale byte `0xff`, nonfinite decoded values, and scale tensors
on float unstacked experts are refused. The destination is replaced after the writer
finishes successfully.
[Converter](../crates/rustymetal/src/hf_to_gguf/glm_loop/mod.rs) ·
[Expert decoding and streaming](../crates/rustymetal/src/hf_to_gguf/glm_loop/io.rs)

### Readout WSP on non-looped GLM-5

The [WSP probe contract](FP_CONTRACT_WSP.md#24-exact-mla-and-kda-readout-probes)
covers Exact KDA and DSA readouts and FFN taps. Eligible float projections
support [transactional edits and checkpoint writeback](FP_CONTRACT_WSP.md#8-weighteditsession-editops--t0-locators).
Multi-stream mHC refuses directional locators, projections, rank-one edits,
and MGS because the token-dependent `H_post` gain changes the pullback.
Session restore refuses a nonempty protected FFN or committed basis before
detaching targets or replaying edits.
[Portable adapter export](FP_CONTRACT_WSP.md#portable-adapter-export) also refuses
`ProjectColumns` pullback when GLM stream metadata or a recognized mHC tensor in
any layer indicates multistream mixing. The refusal precedes output writes in all
three formats. Export can use precomputed low-rank factors.
Looped GLM-5 remains outside the live probe and edit-session gate.

### Streamed WSP prelude

The HF GLM Loop prelude accepts `1 <= slot <= loop_start` within
the physical layer count and requires `hc_mult == 1`. It runs Exact MLA and, when
configured, DSA with `index_kpool == 1`. A shared DSA layer requires a preceding
`full` producer and a populated index entry for that group at execution. The cached
output is the residual after layer `slot - 1`, rounded to BF16 if necessary.
[Prelude cache schema](FP_CONTRACT_WSP.md#13-streamed-exact-prelude-cache)

For GLM Loop scale tuning, the cached slot must equal `loop_start`. The
[streamed Exact tuner](FP_CONTRACT_WSP.md#15-streamed-exact-loop-tuning) reads
from that residual through both loop cycles, then the coda and optional
teacher-forced MTP.

For routed layers the planner checks the router shape `[n_routed_experts, hidden_size]`,
the optional correction-bias shape `[n_routed_experts]`, and each gate/up/down projection's
expert count and coverage. A stacked projection must have that leading dimension.
An unstacked projection needs every numbered expert from 0 through `n_routed_experts - 1`.

For unstacked MXFP8, each E4M3 weight uses an `F8_E8M0` or `U8` scale per 32 input
columns, with scale rows either per output row or per 32 output rows. The input width
must be divisible by 32. The loader checks shape and byte lengths and rejects `0xff`
scale bytes and non-finite decoded elements. For scale exponents `e = 0, 1` it
multiplies the decoded value by `2^-64` then `2^(e-63)` using reference F32 multiply,
so a subnormal scale operand never enters the DAZ path. For `e >= 2` it multiplies
once by the F32 scale `2^(e-127)`. Each multiply follows the
[T2 F32 rules](FP_CONTRACT.md#f32-arithmetic-semantics-referenceops), treating
subnormal inputs as signed zero (DAZ) and flushing tiny results to signed zero
before rounding (FTZ). The loader narrows each finite result to BF16 with
[round-to-nearest-even](FP_CONTRACT.md#conversions) before creating the dense expert
stack. [GLM-5.4 prelude executor](../crates/rustymetal/src/wsp/prelude_glm5.rs)


### Serving a read-only WSP overlay

GLM-5 trunk single-slot and ragged batched forwards apply adapters at the DSA
or KDA output projection and the FFN, using the physical block index even
when the loop revisits a block. GLM-5 MTP blocks use a separate adapter
lookup at the DSA output and shared-expert down projections. Serve supplies
the active set to the GLM-5 MTP forward, including the per-slot path within
a mixed decode tick. [WSP format and rounding](FP_CONTRACT_WSP.md#1131-read-only-glm-5-serving-overlay) ·
[GLM-5 trunk](../crates/rustymetal/src/glm5/model.rs) ·
[GLM-5 batched decode](../crates/rustymetal/src/glm5/batch_decode.rs) ·
[GLM-5 MTP](../crates/rustymetal/src/glm5/mtp.rs).

### Looped-span preflight and `--loop-passes` clamping (`glm_loop`)

- **Header-only looped span (`nn::looped_header_from_path`, `nn/loop_spans.rs`):** recognizes
  `glm_loop` in GGUF headers and HF `config.json` aliases (`loop_start`/`loop_region_start`/`loop_start_layer`,
  `loop_end`/`loop_region_end`/`loop_end_layer`, `loop_cycles`/`num_loop_cycles`/`num_loops`, and the
  78-layer `glm_loop` default `26..54 x 2`). Used by `wsp edit` (`--allow-looped-layer` preflight for
  explicit `--layer` inside the looped core) and by `--loop-passes` validation.
- **Runtime pass clamping (`LlamaModel::set_loop_passes`, `--loop-passes N`):** clamps `loop_cycles`
  to `N in 1..=P` and truncates `g5.loop_gates` to `passes` (`nn/loop_spans.rs`), validated at
  execution time by `Glm5LoopConfig::validate_exec` (`loop_cycles >= 1`, `glm5/loop_core.rs`) in both
  single-slot and batched forwards and folded into `serve` persisted KV `model_id` as `;loop_passes=N`.
- **Training aux-exit refusal:** `lora-train --loop-aux-exit-weight > 0` fails closed pre-load
  (`exit 2`, `precheck_loop_flags_from_path` in `examples/lora_train_support/loop_guard.rs`) and
  post-load (`validate_loop_aux_exit_weight` in `lora/batch.rs`) on GLM 5.4 (only trainable
  Inkling-2 and Nanbeige looped models are accepted).
- **Classic absorbed MLA sparse KV eligibility (`--kv-sparse-top-k N`):** `validate_mla_sparse`
  (`kvcache/tq4/load.rs`) refuses `--kv-sparse-top-k` whenever `loop_cfg.is_some()`
  (`"dyadic sparse MLA does not support looped two-bank attention"`) or
  `Glm5Extra::has_trained_dsa_indexer()` is true
  (`"dyadic sparse MLA does not support trained DSA indexer attention"`). Unlooped GLM-5 layers
  without trained DSA indexers and with `512+64` latent geometry remain eligible on Fast GPU
  ([Classic absorbed MLA sparse KV](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)).
