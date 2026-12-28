# `rustymetal serve`: KV persistence & context management

Code: `crates/rustymetal/src/serve/{slot_store,disk_cache,ctx_shift}.rs`,
`crates/rustymetal/src/kvcache/{persist,shift}.rs`. Tests: `crates/rustymetal/tests/serve_tools_and_spec/persist/`.

## Slot save / restore / erase (`--slot-save-path DIR`, llama.cpp API)

| Request | Body | Reply |
|---|---|---|
| `POST /slots/{id}?action=save` | `{"filename": "f.bin"}` | `{id_slot, filename, n_saved, n_written, timings: {save_ms}}` |
| `POST /slots/{id}?action=restore` | `{"filename": "f.bin"}` | `{id_slot, filename, n_restored, n_read, timings: {restore_ms}}` |
| `POST /slots/{id}?action=erase` | – | `{id_slot, n_erased}` (in-memory KV only; files are kept) |

- `filename` is one plain path component (no `/`, `\`, `..`, leading `.`, `:` or control
  characters; 400 otherwise); 404 for a missing file, 409 if the slot is processing a request,
  501 without `--slot-save-path` (except `POST /slots/{id}?action=erase`, which is also enabled
  under `--paged-kv` without `--slot-save-path` to release an idle slot's physical blocks back to
  the pool; `save` and `restore` still return 501 because `--slot-save-path` cannot be combined
  with `--paged-kv`).
- Saved: the slot's token ids, its full KV cache (K/V rows exactly as stored, i.e. bf16/f16/f32
  or packed `--kv-quant` rows), recurrent / conv / Qwen4 indexer / MLA states, and the MTP
  state (Qwen4, DeepSeek2 / GLM, GLM-5, NemoChonk). Direct restore preserves the stored KV
  bits. For the supported legacy protected TQ4 layouts, restore can rebuild the
  KV cache by replaying the saved tokens using the current layout. A later request
  whose prompt extends the restored tokens can reuse them. Hybrid models also get
  an anchor at the restored boundary.
- Not supported: `--kv-window` caches.

## Persistent prompt cache (`--cache-disk DIR`)

`--cache-disk-max-size BYTES` (K/M/G suffixes; default 0 = unbounded, LRU deletion by last use)
and `--cache-disk-min-tokens N` (default 1024). Write-through: prefix entries published to the
in-RAM prefix cache (system/shared anchors, completed prompts) are written to `DIR` in a
background thread when they are at least N tokens long and extend the prefix already on disk by
at least N tokens (a shared system prompt is written once, not once per document; a longer
stateless entry replaces the shorter one it extends). On startup the directory is indexed;
a request whose prompt matches a disk entry better than the slot and RAM caches loads it instead
of prefilling (stateless models: any common prefix, also when the entry carries MTP state, which
is cut to the hit and completed by re-running its last tokens; recurrent models: the exact entry). Files of
other models/configurations in the same directory are ignored during indexing. Pending writes
finish on clean shutdown; a kill right after a request may lose its entry. Disabled where
prefix reuse is (`--kv-window`, dynamic NTK RoPE).

The cache directory must be readable as a directory. Startup indexes `.rmxkv`
files that pass the regular-file check and have a readable header with the
configured fingerprint and a prompt entry kind. Skipped files are left in place.
If a selected entry fails full decoding or hydration, for example because of a
bad checksum or a version that disagrees with the cache mode, serve drops it
from the index and attempts to delete the file. The request proceeds using the
available slot or RAM prefix, or prefills if neither supplies a hit.
[Disk cache indexing and promotion](../crates/rustymetal/src/serve/disk_cache.rs)

The `code` serving profile changes the RAM Radix cache limits. Disk retention is configured
with the `--cache-disk*` flags. [Serving profiles](SERVE_REFERENCE.md#serving-profiles)

## File format and fingerprint

Slot and disk prompt-cache writes stage the file beside its destination under a hidden name
with the process ID and a per-process sequence number. Each write has its own temporary
file, and the last successful rename wins when writers target the same destination. If writing
or renaming fails, the writer attempts to remove its temporary file.

`"RMXKVST\0"`, `u32` version, kind (`slot`, `prompt`, `prompt-exact`), fingerprint, token
ids, tagged sections (`kv`, and `mtp` / `mtp_ds2` / `mtp_glm5` / `mtp_nemochonk` for the Qwen4 /
DeepSeek2-GLM / GLM-5 / NemoChonk MTP state; a reader refuses unknown tags), trailing 64-bit checksum
(corrupt or truncated files are refused). The writer (`state_version_for` / `KvCacheConfig::state_version`)
stores version `3` for sealed Block-H64 KV (`SealedTq4`, `TqK4V2`, `TqK3V2`), version `2` for
legacy `Tq4` or `TqK8V4`, and version `1` otherwise (`FORMAT_VERSION = 3`). The reader accepts
`1..=3`; any other version is `"KV state file version {v}, this build reads versions 1..=3"`. A file
whose version is not the one this cache mode would write is `"KV state file version {v} does not match cache mode (expected version {expected})"`.
Non-TQ4/non-sealed fingerprints start `v1;`. A legacy TQ4 fingerprint starts
`v2;` and appends `;tq4_protect={0|1};tq4_schema=tq4_v1`. A sealed KV fingerprint starts
`v3;` and appends `;tq4_schema=sealed_bms_h64_v1`. `--kv-quant` accepts `auto` / `tq4` / `tq-k8v4` / `tq-k4v2` / `tq-k3v2`
(resolving `auto`, and upgrading `tq4` to sealed `SealedTq4` on eligible models, once at load), so
`v1`, legacy `v2` (`tq4_protect=0` vs `1`), and sealed `v3` entries are isolated by the fingerprint and never cross-match
([FP_CONTRACT_TQ4.md](FP_CONTRACT_TQ4.md) §6–§7, [Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv)). The fingerprint covers the architecture family, layer
count, hidden / head / KV-head / head dims, FFN size, vocab, RoPE theta, activation dtype, KV
quantisation, KV store dtype, KV window, the model's own sliding window (Mistral / Mixtral v0.1, when
set), the LoRA adapter config, a digest of the residual
steering (control vectors; none = no steering), and the model identity (CLI: canonical path +
size + mtime of the GGUF or of each file of a model directory, plus each startup adapter's with
its scale, multimodal projector identities, `+mtp:<id>` for an external `--mtp-model` sidecar, `;loop_passes=N` when `--loop-passes N` / `"loop_passes": N` is configured, and `;extents=<sha256_16>` when virtual MoE extents or staging are mounted (`extent::extents_fingerprint_tag` over `rustymetal.extent.mount_set.v1`, folded by `serve::extent::fold_extent_identity`);
the multi-model router sets it the same way per model). Any difference refuses the
restore (400, naming the differing fields). Files written before the steering digest was added
no longer match (cache misses).

Serving with `--fuse-adapter DIR` or `models[].fuse_adapter` appends `;fuse_adapter=<sha256_16>`
to the model ID for slot saves and the disk prompt cache. The tag uses the first 16 lowercase hex
characters of the [adapter content digest](FP_CONTRACT_LORA_MERGE.md#serving-load-time-fusion).
The digest includes the raw config and weights file bytes. The adapter directory path appears
in `GET /props` and is excluded from the digest.

Version 1 files use KV plane tag `2` for populated model-defined SWA slots. The tag is
followed by the ring capacity `R` and the highest possible written endpoint `ring_end` as
little-endian `u64` values, then by K/V arrays with `min(len, R)` saved rows in physical
order. Hydration checks that the capacity matches the current slot, `ring_end >= len`, and
`ring_end.saturating_sub(R) <= len.saturating_add(1).saturating_sub(W)`. It also refuses
missing planes, stores shorter than `min(len, R)` or longer than `R`, and invalid trim
metadata. Legacy tag `1` stores flat token-order K/V rows. On a ring slot, the reader places
the retained suffix in modulo-row order.
[Model-defined SWA rings](fp-contract/kvcache.md#model-defined-swa-rings)

Version 3 files store populated sealed global slots with KV plane tag `3` (`TAG_SEALED`), followed by
`sealed_len`, `tail_len` (`u64` LE), K/V code widths (`u8`), and five trimmed arrays per side (`sinks`
to `min(len, 16)`, `qs` and `meta` to `sealed_len`, `blk_mean` to `sealed_len / 64`, `tail` to
`tail_len`). For Gemma 4 Fast shared-plane sealed layers (`rotary_half.is_some()` with equal K/V widths),
the V code-width byte sets bit `0x80`, `rotary_half` (`u64` LE) follows the widths, the V payload stores
only `sinks` and `tail` (2 arrays), and restore aliases V's packed arrays (`qs`, `meta`, `blk_mean`) from
K while refusing to hydrate a shared-plane layer into a `dyadic_sparse` cache (`"KV state: dyadic sparse
attention does not support shared-plane sealed KV"`). Populated SWA ring slots in v3 use tag `2` and scrub rejected physical rows to zero bytes
before writing (`scrub_ring_rows`). Hydration checks the v3 version match (`"KV state file version does
not match sealed KV mode"`), requires tag `3` on sealed slots, validates strict array trim counts and
plane geometry, and checks every required attention slot against the model's per-layer `(Hkv, D,
store_dtype)` geometry (`validate_slots`).
[Sealed Block-H64 global KV](fp-contract/kvcache.md#sealed-block-h64-global-kv)

For protected TQ4 v2 files, restore can recognise older boundary layouts for looped
Nanbeige, Nemotron-H, and LFM2 when the old and current protected slot pairs differ.
A populated cache must contain both K and V at each required attention slot. When
only the legacy layout validates, restore releases the legacy buffers and, after
file validation, replays the saved tokens into a fresh cache in bounded chunks.
[Legacy v2 boundary layouts](FP_CONTRACT_TQ4.md#legacy-v2-boundary-layouts)

Slot and disk prompt-cache restores replay the saved tokens in a fresh cache when the
configured storage resolves to BF16 and any hydrated MLA latent store is F32. Replay
rebuilds the layer histories and drops saved MTP state. An explicit F32 configuration
keeps the persisted F32 history. [KV storage dtype](FP_CONTRACT_KV_DTYPE.md#write-one-rounding-per-element)

When a loaded GLM-5 main or MTP DSA indexer uses `kpool == 1`, the fingerprint includes
`;glm5_idx_k=rot_v1`. Slot saves with an older fingerprint are refused, and disk entries with
that fingerprint miss the lookup. With a matching fingerprint, hydration still checks legacy
`idx_pool`, required key stores, and the key and latent shapes.
[GLM-5 cache validation](fp-contract/kvcache.md#persisted-glm-5-dsa-indexer-keys)

For a populated `glm_loop` cache, each DSA slot in the second or later pass must contain
its own shape-checked MLA latent store. Those slots must omit indexer stores even when
the cache is empty.
[Looped GLM-5.4 cache validation](fp-contract/kvcache.md#glm-54-glm_loop-106-slot-kv-storage-and-two-bank-sparse-mla)

For Classic absorbed MLA sparse KV, persistence stores the latent rows and omits
the derived page sketches, moment tree, and coefficients. An eligible Fast GPU
forward after restore rebuilds the metadata from the latent rows when it encounters
a complete page.
[Classic absorbed MLA sparse KV](fp-contract/kvcache.md#classic-absorbed-mla-sparse-kv-t0-reference-and-t1-decode)

For a shared radix trunk, slot saves write the logical trunk and tail rows in token order.
Disk prompt-cache promotion attaches the receiving scheduler's owner ID before publishing
the prefix to the RAM radix cache. Eligible slots can share that prefix on reuse.
[Shared radix KV trunk](fp-contract/kvcache.md#shared-radix-kv-trunk)

When a WSP overlay replays at least one operation, its digest is included as
`wsp=<64-hex>` in the fingerprint and in the model identity. The digest includes the effective
`collinearity_floor` when it differs from the default. Saved slots and disk prompt caches are
matched against this identity, so unpatched and differently patched models have separate cache
entries. A mounted GLM-5 low-rank overlay adds
`;lowrank=<64-hex-file-sha256>@<loop>,<coda>,<mtp>` to the model identity
used by both slot persistence and the disk prompt cache. Each region is the
eight-digit hex encoding of its resolved F32 scale bits, with negative zero
normalized to positive zero. RAM Radix also keys reuse by the static overlay.
[WSP contract](FP_CONTRACT_WSP.md#1131-read-only-glm-5-serving-overlay).

The KV array reader validates each shape before allocating storage and checks its stride span
against `2^32 - 1`, counting zero-sized dimensions as one for that check. Valid trimmed tensors
with zero bytes per saved row restore without per-row reads. [KV state reader](../crates/rustymetal/src/kvcache/persist.rs)

## Context shift (`--context-shift`, `--keep N`; default off)

When a decoding slot reaches `--ctx-size`, the tokens after the first `N` (`--keep`, default 0,
`-1` = the whole prompt) are halved: the oldest half is discarded and the cached keys of the
rest are re-rotated by `-n_discard` positions (no recompute). With it on, `max_tokens` is not
capped at `ctx_size - prompt` for text-only requests, and a text-only prompt of `ctx_size` tokens or more is truncated to its
first `N` tokens plus a tail (llama.cpp's block erase) instead of refused (every generation
endpoint: `/v1/chat/completions`, `/v1/completions`, `/completion`, `/v1/responses`,
`/v1/messages`, `/api/chat`, `/api/generate`). Requests carrying images or audio fail closed: over-long media prompts are rejected with HTTP 400 before prompt truncation (zero truncation stderr log), admitted media requests cap `max_new` at `ctx_size - prompt_len` (HTTP 200 finishing with `finish_reason: "length"`, Anthropic `"max_tokens"`, Ollama `"length"`), and `shift_full_slots` skips media slots silently while text-only requests on the same server (including after rewinding past media rows) continue shifting normally. A shifted slot is cut back to `N` rows before any later
reuse, save or prefix publication (its later rows no longer equal a fresh prefill). While `shifted_keep == Some(k)`,
prefix-reuse planning and idle-slot selection only ever consider `cached_tokens[..k]` (`reusable_cached_tokens`,
`radix/reuse.rs`; an empty reusable prefix is a `Fresh` plan), a failed request clears `shifted_keep` (`fail_slot`),
and a context shift with an empty tail (`n_keep + n_discard == len`) truncates without re-rotating kept keys
(`kvcache/shift.rs`). Both prompt truncation and decode-time context shifting record `X-RustyMetal-Kv-Spill: ctx_shift;mass=<f32>;churn=<u32>;top_k=<k>;total_blocks=<b_t>` on `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, and `/v1/responses` (delaying SSE headers until the first post-admission event when `--context-shift` is enabled) and increment `rustymetal:kv_spill_events_total`.
Context shift requires a full unquantised cache and standard RoPE (no, linear, Llama-3 or YaRN
scaling). Startup refuses hybrid/recurrent models, Qwen4, Llama 4, Inkling 2, Muse, Gemma 4,
DeepSeek2, DeepSeek-V4.1, GLM-5, Nemotron-H / LFM2, NemoChonk and gpt-oss. The same check rejects per-layer
attention layouts, a model-level sliding window, position-dependent attention temperature, dynamic
NTK, `--kv-window` and quantised caches. Looped Nanbeige is subject to the general model and cache
checks. Shifting or saving a live cache also requires a consistent pure-attention cache without M-RoPE image positions or 1-D RoPE image/audio rows (`has_media_rows`); rewinding to `len <= first_media_pos` clears the marker and restores text-only shiftability.
[Context-shift implementation](../crates/rustymetal/src/kvcache/shift.rs)

## Separate K / V cache types (`-ctk` / `-ctv`): not implemented

K and V share one store dtype and one quantisation throughout: `operand_ok` requires
`v.dtype() == k.dtype()`, and every KV attention kernel (`kv_scores*`, `kv_pv*`, flash KV, the
T1 Q8 FlashDecode, `kv_dequantize`) is instantiated per single `(activation, kv)` dtype pair.
Mixed K/V would need a per-operand quant/dtype in `KvCacheConfig`, separate store rows in
`append_kv_raw`, and new mixed-operand kernel instantiations; use `--kv-dtype` / `--kv-quant`
(built-in asymmetric presets `tq-k8v4`, `tq-k4v2`, and `tq-k3v2` cover the supported mixed-width K/V combinations).
