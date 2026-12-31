# DeepSeek V4.1 text decoder

Under Tier T2 (`ExecMode::Exact`), the decoder uses Exact graph operations where CPU and Metal
agree bit for bit (`0 ULP`). Eligible GPU calls under Tier T1 (`ExecMode::Fast`) use the fused
CSA2 and mHC paths below. Positions and the visible attention set depend on the absolute token position.
Each of the 40 layers processes every token, including during last-logit-only prefill.

## Attention and compression

Each layer owns a single RMS-normalized K/V projection shared across query heads.
Queries use the low-rank query projection with RMSNorm between its two weights.
Apply NeoX RoPE to trailing channels of queries and keys. Uncompressed layers use plain
RoPE. Compressed layers use the alternate base and unit-amplitude YaRN. The weighted
value is inverse-rotated before contiguous head-group projection and ascending concatenation.
The GGUF group projection may store output rows flattened across groups or as an explicit
group axis. Both layouts use the same consecutive rows for each group.

A ratio-two owner buffers an odd final projected value and gate. Completed blocks cast
their channel-wise gate to F32, take softmax across the two tokens, multiply the projected
values, sum, and RMS-normalize. Ratio one applies the same normalization to its single row.
The index key is projected from the unrotated compressed row and RMS-normalized. Both keys
rotate at the block's first position. Consumers share compressed keys and index selections
through the declared source schedules. Incomplete blocks are invisible.

The indexer sums rectified query-key scores across heads after weighting by the index
projection scaled by `1 / sqrt(D_idx * H_idx)`. Candidate selection max-pools consecutive
blocks, adds `+1e30f` to the block containing the newest visible row, and picks the top
candidate blocks. Later index sources mask other blocks before selecting rows.
Use ascending selected row indices. Concatenate raw SWA keys and selected compressed
keys with their overlapping ranges intact. Scale scores by `1 / sqrt(D_h)` and include
the per-head sink as a direct logit with zero value. Use a single softmax over the union.

## Hyper-connections and Engram

RMS-normalize the flattened streams with unit gamma before the HC projection.
Apply separate scale and bias to the pre, post and mixing slices in F32. The pre slice
is sigmoid plus epsilon and the post slice is twice sigmoid. Apply row softmax plus
epsilon to the source-by-destination mixing matrix. Normalize columns first, then
alternate rows and columns for the remaining iterations. Each divisor adds epsilon.
For each destination, start with the post-scaled output and add each source stream
multiplied by its matrix entry in ascending source order. Pre-mixing starts with the
weighted first stream and adds the remaining weighted streams in ascending order.
Multiply and add separately in F32 and round at the output.

Layer zero reads stream zero. Each FFN reads the same layer's attention pre mix, and
the next layer's attention reads the preceding FFN pre mix. The final FFN pre mix
collapses the residual before the decoder's output RMSNorm.

Engram uses the compressed pad ID (`engram.token_map[engram.pad_token_id]`, required `>= 0`) as a monotonic lag latch for dead tokens and missing
history. Hash with wrapping U64 multiplication and XOR and bounds-check the row offset.
When explicit checkpoint hash metadata (`ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`) is present, explicit values govern (partial or malformed metadata fails closed); when the entire optional hash metadata group is absent, `reference::ngram` deterministically derives NumPy-compatible PCG64 odd `u64` multipliers seeded by `10007 * layer_id` using `compressed_vocab = max_live(deepseek41.engram.token_map) + 1` (`99_092` canonically) and `layers.len() * (ngram - 1) * heads_per_ngram` consecutive prime bucket moduli starting at `16_000_000` with cumulative prefix offsets from `0` (canonically `48` primes partitioned into consecutive `24`-head groups: `384,006,168` rows for L1 and `384,016,682` for L14), validated against the actual physical tensor row count while `deepseek41.engram.token_map` remains strictly mandatory fail-closed.
All configured Engram layers (`deepseek41.ple.layers`, strictly ascending; omitted or empty disables Engram) read the same immutable `ngram - 1`-token history via read-only `plan_step`, which commits atomically once via `commit_step` after all 40 layers finish (preserving full history when `ngram > 9` without truncation). Project the gathered rows
to HC keys and one value. Multiply unit-gamma RMS-normalized input and key by the gate
weights, sum over channels and scale by `1 / sqrt(D)`. Compute the magnitude as
`sqrt(max(abs(dot), 1e-6))` with sign positive for either zero. Apply sigmoid and add
the gated value to the per-stream residual.

GGUF DeepSeek-V4.1 requires baked `deepseek41.engram.token_map` and
`deepseek41.engram.pad_token_id` (`gguf/deepseek41/engram.rs`). The Safetensors
token-map contract accepts a validated `engram.token_map`
(`reference::engram_vocab::validate_prebaked_token_map`) or derives one from
`tokenizer.json` (`rustymetal::tokenizer::engram_map::{build_engram_token_map_checked,
build_engram_token_map_from_file}`) before opening Engram tables. Both Safetensors
paths require the configured raw and compressed vocabulary sizes
(`DEEPSEEK41_RAW_VOCAB_SIZE = 129_280`, `DEEPSEEK41_COMPRESSED_VOCAB_SIZE = 99_092`
via `EngramTokenMapSpec::deepseek41`; raw size in `1..=MAX_VOCAB` with
`MAX_VOCAB = 1 << 24`) and a live pad ID (`>= 0`, checked when supplied and
mandatory when masking `dead_raw_ids`). The checked token-map API implements these
checks for the downstream Safetensors loader.

Derivation (`reference::engram_vocab`, `reference::unicode_nfkc_tables` generated
by `scripts/gen_engram_unicode_tables.py`, `tokenizer/engram_map{,/decoder}.rs`)
reads `model.vocab` (object `piece -> id` or Unigram `[piece, score]` array) and
optional `added_tokens` (`id`, `content`, optional boolean `special`), refusing
conflicting pieces for the same raw ID (`added_tokens` may overlay an identical
piece from `model.vocab` and marks it added). Each defined ID is decoded in
isolation through the supported `tokenizer.json` decoder subset — `null`/absent,
`ByteLevel`, `ByteFallback` (strict 6-byte `<0xHH>`: ASCII to char, `>= 0x80` to
U+FFFD), `Fuse`, `Metaspace` (default `replacement = '▁'`, case-insensitive
`prepend_scheme` `"always"|"first"` vs `"never"`, falling back to
`add_prefix_space`, default `true`), `Replace` (literal `{"String": "<non-empty>"}`
only; regex patterns fail closed as `Error::Unsupported`, empty patterns as
`Error::Format`, and patterns longer than the current piece skip search while
retaining the unchanged-stage budget charge), `Strip` (single-char `content`,
non-negative `start`/`stop`), and nested `Sequence` (depth `< json::MAX_DEPTH`).
Any other decoder type fails closed with `Error::Unsupported`. `ByteLevel` runs on
all entries (non-byte-alphabet scalars pass verbatim; byte runs decode via UTF-8
chunks with U+FFFD per invalid chunk), while `ByteFallback`, `Metaspace`, `Strip`,
and `Replace` skip `added_tokens`. Default decoding and interning budgets cap
parsed decoder nodes at `MAX_DECODER_STEPS = 64`, per-piece bytes at
`MAX_DECODED_PIECE_BYTES = 64 KiB`, cumulative decoded bytes across initial pieces
and every stage (including unchanged stages) at `MAX_TOTAL_DECODED_BYTES = 64 MiB`,
and total unique interned key bytes at `DEFAULT_MAX_RETAINED_KEY_BYTES = 64 MiB`.

After decoding, `normalize_engram_text` applies Unicode 15.1.0 NFKC, NFD (evaluated
as canonically ordered NFKD), removal of `Mn` marks, unconditional lowercase
(including `U+0130 -> "i\u{0307}"`), ASCII space/tab/CR/LF run collapse to a space,
replacement of a lone space by `SPACE_SENTINEL` (U+E000), Unicode `White_Space`
trimming, and replacement of U+E000 by a space, in that order. Decoded text
containing U+FFFD keys by its raw piece. Empty normalization keys by the decoded
text. Assign compressed IDs by first occurrence in ascending raw ID order, refusing
tables with zero live entries. Undefined IDs map to `-1` (`DEAD_TOKEN_ID`), while a
defined empty piece stays live. Validation accepts `-1` or IDs in
`0..expected_compressed_vocab_size` (with `expected_compressed_vocab_size` in
`1..=i32::MAX`), refuses masking `pad_token_id` or out-of-range raw IDs in
`with_dead_token_ids`, and preserves `compressed_vocab_size` when entries are
masked. These are exact integer and string contracts. Full checkpoint parity
requires an independent fixture.

## Experts

Preserve F32 router weights from GGUF and compute router logits with F32 accumulation. Compute scores as
`sqrt(relu(x) + log(1 + exp(-abs(x))))`. Selection bias only affects selection,
including the sum of the top two scores per expert group. Gather unbiased scores.
For normalized routing with more than one chosen expert, divide by
`sum(weights) + 1e-20`, then apply the routed scaling factor.

When a SwiGLU limit exceeds `1e-6`, cap the F32 gate operand above by the limit,
clamp the up operand symmetrically, compute `(g / (1 + exp(-g))) * u`, and cast
once to the activation dtype. The ungated shared expert inherits the routed limit
when its own limit is absent. Add the shared output after the routed combination.

## Loader validation, KV cache, and Slice 1 boundaries

- **GGUF metadata and geometry (`gguf/config.rs`, `gguf/deepseek41/{config,engram,mod,tensors}.rs`, `gguf/moe.rs`):**
  Requires `general.architecture = "deepseek41"`, `block_count == 40`, `nextn_predict_layers == 0`,
  `num_kv_heads == 1`, `head_dim <= 640`, `context_length <= 2^24` (`16777216`),
  `expert_gating_func == 4` (`sqrtsoftplus`), `hyper_connection.count` in `1..=16`,
  `hyper_connection.sinkhorn_iterations` in `1..=64` (default `20`), finite positive
  `hyper_connection.epsilon` (default `1e-20`), `hyper_connection.single_pass` true or absent,
  `attention.compress_ratios[i]` in `{0, 1, 2}`, and RoPE scaling absent, `"none"`, or `"yarn"`
  without `rope_freqs` or `scale_linear != 1.0`. Refuses multimodal GGUFs (`clip.has_vision_encoder = true`
  or `v.` / `mm.` / `vision.` / `audio.` / `blk.*.vis_*` tensors), SSD weight offload
  (`--offload` outside `None`/`Auto`, `--ple`/`--engram`, `--moe-cache-mib`, `--pin-moe-layers`,
  `--mem-budget*`), unknown tensors, and non-finite F32 parameter tensors (`attn_sinks`, `hc_*`,
  `engram_gate`, `exp_probs_b`, `per_layer_token_embd.scale`). Optional dormant
  `blk.{i}.exp_probs_b_vl.bias` is validated as finite `F32` and ignored with a `stderr` warning.
- **Exact execution:** T2 uses Exact projections, attention and HC. The explicit
  `exact_logits_from_hidden` entry point always uses Exact projections.
- **Runtime and KV lifecycle (`deepseek41/mod.rs`, `kvcache/{deepseek41,checkpoint,persist,pool,rewind,shift,shrink,store}.rs`):**
  Refuses multimodal / `image_token_id` inputs, `pad_mask`, residual steering/tapping, poisoned
  caches, `offset + T > 2^24`, `--kv-window` / `--kv-quant` / `--kv-sparse-top-k`
  (`"deepseek41: CSA2 refuses --kv-sparse-top-k"`), `PagedKvPool`, `shrink_to` /
  `shrink_to_fit`, `--context-shift`, KV persistence (`write_state` / `read_state`), turn-rewind
  checkpoints (`capture_turn_checkpoint` returns `Error::Unsupported`; `restore_checkpoint_into_cache`
  rejects atomically with `RestoreRejectReason::PartialLayerOrShapeMismatch` without mutating cache),
  `truncate_stateless`, speculative verification (`--draft-model`), LoRA / IA³ / full fine-tuning,
  WSP, `excise_model`, `imatrix`, and `prune width-ridge`. Supports atomic chunked rollback
  (`checkpoint_chunk` / `rollback`), graph undo, and exact-boundary `KvSharedPrefix` export/import
  (including reset to an empty prefix). `KvCache::capacity()` reports live `len`.

## Tier T1 (ExecMode::Fast)

Fast uses mode-aware projections. Router logits retain Exact F32 accumulation.
DSV4.1 gate and up clamping remains in the separate SwiGLU operation.
The indexer scoring and candidate selection use the existing Exact schedule.

CSA2 (`Prim::FastCsa2Attention`, `deepseek41/csa2_t1.rs`, `eval/fast_csa2.rs`, `csa2_attn_t1.metal`)
groups eight query heads over a single shared K/V plane. The raw window and
selected compressed rows remain separate operands, including overlaps. Invalid sparse
indices contribute neither score nor value. VO-RoPE remains a separate inverse rotation.
F16 uses half matrix tiles. BF16 uses bfloat matrix tiles on Apple9 and later.
F32 and BF16 on earlier GPUs use F32 staging and F32 dot products. Mixed query and KV
types widen to F32. CPU, unsupported SIMD-group capability, mismatched raw and compressed
KV types, and head widths outside the aligned 8–512 range use the Exact graph; direct
`csa2_t1::attention` refuses dimensions or offsets `>= 1 << 30` with `SCRATCH_OVERFLOW`.
The absolute error bounds against Exact before VO-RoPE are 1e-4/2e-3/1e-2
(F32/F16/BF16) in decode and 2e-2/2e-2/4e-2 in prefill.

Split-K (`eval/fast_csa2.rs`) targets 256 threadgroups when the unsplit grid
`t * ceil(h / 8)` is smaller and `slots = min(raw_rows, window) + picks >= 32`.
The schedule allows one split per 16 slots up to 32 splits and caps partial storage
(`t * h * splits * (d + 3) * 4` bytes) at the smaller of 64 MiB and the device buffer
limit. The single-pass path uses no partial storage.

A single split includes the sink logit with a zero value. With multiple splits each
partial starts at (-infinity, 0), and the merge (`t1_attn_csa2_reduce_*`) includes the sink once. No visible keys
produces positive zero. A -infinity sink contributes zero mass. NaN, +infinity, or all-`-infinity`
effective logits (sink plus visible scores) produce canonical NaN when keys are visible.

Fast reuses fused F32 HC pre-mixing (`Prim::FastMhcPreMix`, `mhc/fast.rs`) and fuses the DSV4 row
softmax plus epsilon, column-first Sinkhorn, and transposed residual update
(`Prim::FastMhcSinkhornPost { dsv4: true }`, `t1_mhc_dsv4_*` in `mhc_t1.metal`, requiring `n <= 16`).
The standard mHC Fast kernel also shifts logits per row and uses its configured epsilon. Both
schedules keep NaN, +infinity, and all-`-infinity`-row logit propagation inside the affected token
(emitting canonical NaN). DSV4 post-mix absolute error
bounds are 1e-4/2e-2/3e-2 (F32/F16/BF16). The synthetic decoder's greedy log-probability
gap is bounded by 0.025 nats. T0 repeatability and T2 CPU/Metal agreement remain bit-exact.
