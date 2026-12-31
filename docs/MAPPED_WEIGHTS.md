# Weights used in place from the mapped file

A GGUF load used to copy every block-quantised tensor into new anonymous memory (a repack), so a 72 GB model
held 72 GB of anonymous memory next to its page cache: it loaded in minutes and, on a 96 GB machine, swapped. Q4_0, Q8_0, Q2_K, Q3_K, Q4_K,
Q5_K, Q6_K and Q1_0 tensors are now **the file's own bytes** ([QUANT_LAYOUT.md](QUANT_LAYOUT.md)), so the mapped file serves as
the weight: no copy, no load time, the pages are clean file pages (resident on demand, shared with the page cache,
evictable under pressure, not part of the process footprint).

## What is used in place

| Tensor | In place? |
|---|---|
| Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and Q1_0 matrices and expert stacks (`[E, N, K]`, one tensor of the file) | yes, unless the loader stacks them (below) |
| F32 / F16 / BF16 tensors | yes (as before), when aligned |
| IQ4_NL and other non-verbatim formats | no: repacked into planes and the original file pages are released |
| Q4_0 / Q8_0 / Q2_K / Q3_K / Q4_K / Q5_K / Q6_K / Q1_0 rows that must be permuted at load (Llama `attn_q` / `attn_k` un-permute, Qwen3.5 tiled value heads) | no: copied |
| `Linear::fuse` stacks (fused QKV, gate/up of a dense layer) and legacy per-expert tensors stacked into one | no: a stack of tensors that sit apart in the file is a copy by construction (Qwen3-8B Q4_K_M: 2.5 of its 4.7 GiB) |
| Fused `ffn_gate_up_exps` (`[E, 2I, D]`, gate rows then up rows per expert; Mistral Small 4, Gemma 4 MoE) | yes, for aligned verbatim formats. The gathered kernels read gate and up as strided row views. If either half would begin at `2 mod 4` bytes (odd prefix rows and odd blocks per row for a 16-bit carrier), the loader copies both halves to preserve equal expert strides |

A weight is `GgufWeight` over `Array`s; for a mapped tensor the array is a view of one file window at a buffer-local
element offset (`FileImage::words_view` for 4-byte `Dtype::U32` Q2_K, Q4_K and Q5_K, `FileImage::u16_view` for 2-byte `Dtype::F16`
raw-bit-carrier Q3_K, Q4_0, Q8_0, Q6_K and Q1_0), exactly as the float tensors have always been. The file is mapped in
page-aligned windows (`HostMem::map_file_range`, `newBufferWithBytesNoCopy` on each). Each window is at most
`min(maxBufferLength, 8 GiB)` — the cap is 2·(2^32 − 1) bytes (just under 8 GiB), the largest page multiple that
keeps every buffer-local element index in a `u32` for 1-, 2- and 4-byte elements: BF16/F16 (`esize = 2`) index
`(local + n) / 2 <= u32::MAX`, and a 4-byte word index (`words_view`) fits inside it too. Without this cap a
BF16 tensor past 8 GiB in a ~16 GiB window overflowed the `u32` element index and was silently copied. A cut moves
to a page boundary so a tensor that fits in one
window is never split (one shared page when two tensors meet on that boundary). Element-indexed operations (slice, concatenate, copy)
stay 32-bit because the index is local to the window, not to the file. Requirements for a tensor to be used in place, otherwise it is copied and counted as owned:

- the tensor's bytes lie wholly inside one window (a tensor longer than the window, or one that still crosses a cut, is copied). A span whose page-aligned length is over the window cap is dropped before planning (since `60688c44`): no window can hold it, so a file whose only span is that long gets no window and no Metal buffer at all — `locate` returns `None` and the caller copies it from the read-only map for `slice()`. The cap stays `window_cap(max_buffer)`, so the rule is cap-generic;
- a single buffer used to be the whole file, so only the first 2^32 words (16 GiB) could be viewed. Mistral Small 4 Q4_K_M (39 GB and 33 GB shards) then kept **25.7 GB of its 72.6 GB mapped** (the Q4_K inside the first 16 GiB of each shard) and copied 29.0 GB of later Q4_K. Windows are what lift that cap (each now at most ~8 GiB so 2-byte BF16/F16 element indices stay in `u32`); the 25.7 GB figure is the single-buffer measurement, not the windowed one;
- the tensor starts on the alignment required by its kernels: 16 bytes for `Q4_K` and `Q5_K` (`words_view`, header loaded as one
  16-byte vector. GGUF default alignment is 32 and the block strides for `Q4_K` (144 B) and `Q5_K` (176 B)
  are multiples of 16), and 4 bytes for `Q8_0`, `Q6_K` and `Q1_0` (`u16_view`, satisfying Metal `set_buffer`
  4-byte alignment while the kernels load 2-byte-aligned 34-byte `Q8_0`, 210-byte `Q6_K`, or
  18-byte `Q1_0` blocks via `ushort` / `packed_ushort2/4`; GGUF default alignment is 32).
  Q2_K also uses the 16-byte `words_view` guard at its base with 4-byte-aligned internal
  84-byte blocks. Q3_K uses the 4-byte `u16_view` guard with 2-byte-aligned internal
  110-byte blocks. Their original bytes can also be read straight into the Class 1 SSD
  offload arena. A Q3_K expert half with a +2-byte binding offset takes the owned verbatim
  path. An aligned arena can hold the same expert half at a +2-byte internal offset.
- rows were not permuted (no `owned_raw`).

Everything else that consumes a weight sees the same arrays as before: slicing and row gathers are views or copies as
they were; `Linear::fuse`, the CPU executors, the T2 and T1 kernels, MoE gathers, MTP, tensor splits, abliterate and
LoRA / DoRA read it (LoRA keeps the base frozen: an adapter never writes into a weight; a merge builds new arrays).
For Q4_K, `tests/quant_layouts/q4k_layout.rs` and `tests/quant_layouts/q4k_fast_golden.rs` pin
consumer output hashes from before the layout change. `tests/gguf_mapped/mapped_q4k.rs` compares
in-place and copied logits on GPU and CPU. Greedy generation of Qwen3-8B Q4_K_M and
GLM-4.7-Flash UD-Q4_K_XL (`--exact` and the default tier) produced the same text in the
pre- and post-change builds.
The [Q5_K mapped tests](../crates/rustymetal/tests/gguf_mapped/q5k_mapped.rs) compare Exact logits
across the mapped and copied paths on CPU and GPU. They cover buffer-limit and misalignment
fallbacks, `--no-mmap`, and sparse file offsets beyond 16 GiB.

### Fused gate/up expert stacks

`try_split_expert_rows(&[I, I])` returns two `[E, I, K]` weights whose planes are the stack's storage. The gathered
GGUF kernels (T2 `gather_gguf_*`, T1 `t1_moe_gguf_*` including the bucketed and the fused-activation kernels, the
transposed product of the autodiff, the CPU executor) take the expert stride in rows from the weight's array strides
(`GatherParams::w_es`, 0 = the expert's own rows) and offset expert `e` by `e * stride` rows; the up half starts `I` rows
in through the buffer offset. Everything else that reads such a weight's planes (`planes()`, `try_dequantize`: LoRA
and DoRA merges, abliterate, per-expert reads) gets contiguous planes copied once from the rows and kept: the copy is
paid only by a consumer that needs it, never by the decode and prefill kernels. `tests/quant_layouts/q4k_expert_views.rs` compares a
view with the separately built gate and up weights, bit for bit, on the decode, bucketed and prefill row counts of
both tiers, the fused SwiGLU, dequantisation, the autodiff and a move to the CPU stream, on GPU and CPU (reverting
the stride in either the Metal dispatch or the CPU executor fails it).
`tests/fast_t1_moe/mm16_act.rs` also compares the split gate/up view and separate weights
under the same Fast `mm16_act` schedule. [Fast MoE prefill contract](fp-contract/moe.md#fast-mm16-and-fused-mm16_act-prefill-t1-only)

## Accounting

| Quantity | Meaning |
|---|---|
| `alloc::owned_bytes()` | buffers this process owns: repacked or copied weights, KV, activations |
| `alloc::mapped_bytes()` | the mapped weight windows (page-rounded; together the whole file, aside from a leading hole that holds no tensor; a shared boundary page is counted in both windows), part of `live_bytes()` |
| `alloc::host_staging_bytes()`, `alloc::peak_host_staging_bytes()` | reserved host-staging bytes for active `StagedPinnedRing` transports (`0` on `UmaCoherent` and `TmpfsDirectDma`; `3 × slab_bytes` while the ring lives; peak reset by `alloc::reset_peak()`) |
| `alloc::device_vram_live_bytes()`, `alloc::device_vram_peak_bytes()` | device-resident bytes (`live_bytes()` / `peak_bytes()` on Metal UMA; tracks device VRAM on discrete backends) |
| `LlamaModel::weight_bytes_split()` | `(owned, mapped)` weight bytes of one model; `weight_bytes()` is their sum |

`weight_bytes()` counts, for a mapped file, the bytes of the tensors the model views (deduplicated by storage and
offset), not the file: a tensor that was repacked or fused out of the file no longer counts, so the file's unused
rest is not counted twice (counting the whole file next to the tensors copied out of it gave 8.9 GB for Qwen3-8B Q4_K_M, whose weights are 5.0 GB). `check_memory` (the context
check of `generate` and `serve`, 90 % of the recommended working set), `--slots auto` and the router's memory-budget
reservations use `weight_bytes()`: mapped bytes count in full, because the
decode step reads them all, but they are resident on demand: a model whose weights exceed the free memory runs by
paging (slowly) instead of failing at load. `batch_prefill.rs` sized its chunk ceiling from `alloc::live_bytes()`, which counted every mapped file whole; it now uses the
owned bytes of the process plus `alloc::mapped_view_bytes()`, a process-wide count of the quantised weights viewed in place
by every loaded model (registered when a weight is made, released with its last clone), or this model's own mapped
bytes if more, so several mapped models in a router add up. A router that evicts a
model drops its `Storage`: the mapping is unmapped and its pages leave the process; they stay in the page cache until
the OS needs the memory.

The [header-only sizing API](SERVE_TUNING.md#header-only-memory-sizing-api) estimates weight
and KV bytes before load. For split GGUF inventory, open shard 1. If present, `split.count`
must be in `1..=1024` and agree with the total encoded in a recognised shard-1 filename,
including when the declared count is 1. A positive `split.no` is refused. When the count is
absent and shard 1 has no tensors, inventory can infer the count from its filename if shard 2 exists.

## Opening split GGUF

Pass shard 1 (`*-00001-of-NNNNN.gguf`) to `Gguf::open`. A positive `split.no`
with no declared count, or with `split.no < split.count`, returns
`Error::InvalidArgument` and directs you to shard 1. The loader prints the
one-based shard number by adding 1 in `u128`, including when the index is
`usize::MAX` and the count is absent. A zero count or an index at or beyond
a declared count returns `Error::Format`.

Within a GGUF file, the directory parser checks for duplicate metadata keys and tensor names,
limits metadata array nesting to 8 levels and tensor rank to 1–4, and requires each tensor
offset to be a multiple of `general.alignment` (32 bytes by default). It rejects payload
spans outside the data section or overlapping other nonempty spans. An empty tensor has a
zero-length span and can share an offset with the next tensor. On the pre-open planning path
(`GgufHeaderPlan::read` / `Gguf::open_planned`), each shard's cross-platform `FileStamp`
(`kernels::metal::sys::fs::file_stamp`, comparing file identity, length, and timestamps) is
verified before and after header parsing (`GGUF changed during header validation`) and again
before mapping weight windows (`GGUF changed after header validation`).

## Loading flags

| Flag | Effect |
|---|---|
| (default) | map each weight file privately; first touch of a weight reads its pages from the file |
| `--prefetch` | after opening a GGUF, `madvise(MADV_WILLNEED)` over all of its tensor data: the kernel reads the file into the page cache in the background, sequentially. Advisory, never waits; it evicts other cached files if the weights do not fit |
| `--no-mmap` | read each weight file into page-aligned anonymous memory instead of mapping it (`rustymetal::set_map_weight_files(false)`); the image is the loaders' only source (the file is not mapped at all), every tensor is copied or repacked out of it as the load did before tensors were used in place, and the image is freed when loading ends: nothing reads the file afterwards, the steady memory is the weights, the load peaks near twice the file (Qwen3-8B Q4_K_M: 4.7 GiB owned afterwards, footprint peak 10.5 GB). The Qwen4 `per_layer_token_embd.weight` (the ~20 GiB `Q8_0` PLE table) is slice-read the same way — only the table's own `[offset, offset + table_bytes)` bytes are read, never the whole shard, into an owned buffer with stored offset 0, so it costs one table in anonymous memory, not the shard |

`--prefetch` does not pin excluded ranges: `Gguf::prefetch_weights` skips every
`per_layer_token_embd.*` range (the PLE warmup gate below is the sole authority for their
residency), `token_embd.weight` when a host-only embedding barrier is active
(`embed_barrier_active`), and bundled MTP tensor ranges (`mtp.*`, `nextn.*`, and
`blk.{physical_layers..block_count}.*`) when MTP is skipped before open (`mtp_skipped`), advising
only carved spans that overlap at least one remaining non-empty tensor — every other shard is
prefetched whole.

GGUF weight estimates (`preflight::estimate_weight_split` / `estimate_weight_bytes_with`, used by the router's memory estimates) and external `--mmproj` attachment read single and split-shard tensor headers without mapping (`gguf::read_split_tensor_header`), falling back to `Gguf::open_header_only` only when a model header exceeds the bounded reader's limits. Other metadata-only opens (`Gguf::open_header_only`, such as encoder/sidecar/draft header sniffs) map the file and touch only the header whatever these flags say, so a router config of many GGUFs reads and prefetches only the models it loads. Both flags are on `rustymetal generate`, `rustymetal serve` (single model, router and `--models-config`) and `rustymetal eval-ppl`;
`rustymetal::set_prefetch_weight_files` / `set_map_weight_files` are the library switches.

When a **safetensors** file cannot be mapped (unpadded header, as MLX writes; no window fitting the device's largest buffer; or `--no-mmap`), `SafeTensors::open` prints one line to stderr naming the file — `warning: <path>: safetensors weights are not mapped (unpadded header, no window fit, or --no-mmap); copied into anonymous memory instead of viewed zero-copy` — and its tensors are copied into anonymous memory rather than viewed zero-copy.

The safetensors reader accepts headers up to 100 MiB. It checks that tensor shapes and dtypes
agree with their declared byte lengths, all spans fit inside the data section, and nonempty
spans do not overlap. For known dtypes without a rustymetal array dtype, such as `U64`,
`SafeTensors::raw_bytes` returns the payload and `SafeTensors::get` returns `Error::Unsupported`.

For offline conversion and export without mapping or GPU initialization, `rustymetal::safetensors`
also exposes zero-`mmap`, zero-GPU M2 streaming primitives (`safetensors/{disk,sharded,writer,publish}.rs`):
`DiskSafeTensors` opens shards via `open_read_nonblock`, parses only the JSON header, and serves
arbitrary slices and bounded slabs through positioned `read_exact_at` I/O (safe on unpadded MLX
shards without full-shard host copies); `ShardedSafetensorsWriter` (`ShardedWriteOptions`,
`ShardedWriteReport`, `RawTensorSpec`) greedily packs ordered tensors into `1..=99_999` shards
bounded by `max_shard_bytes` in `[1 MiB, 64 GiB]` (default `5 GiB`), writes 8-byte space-padded
JSON headers through a `4 MiB` `BufWriter` with `O(1)` open descriptors, enforces `FileId` +
canonical-path input-collision and symlink/unsafe-path refusals, and commits atomically via
journaled non-clobbering rollback (`model.safetensors.index.json` last for `N >= 2`, or
`model.safetensors` for `N == 1`).

When loading a model directory, `Weights::open_dir` (`nn/weights.rs`) skips indexed safetensors
shards whose tensors all match `is_skipped_multimodal_safetensor` (`audio_tower.`, `embed_audio.`,
`vision_tower.`, `embed_vision.`, `multi_modal_projector.`, with or without a `model.` prefix) and
opens remaining shards via `SafeTensors::open_excluding`, placing skipped multimodal spans in
`OpenBarrier::skip` barriers (`filemap::BarrierKind::Skip`). `GgufHeaderPlan::open` uses the same
barrier mechanism (`FileImage::open_prepared`): `OpenBarrier::skip` excludes disabled bundled MTP
tensor ranges (`mtp.*`, `nextn.*`, `blk.{physical_layers..block_count}.*`), and
`OpenBarrier::host_table` (`BarrierKind::HostTable`) excludes both PLE tables and host-offloaded
untied GGUF `token_embd.weight` ranges from Metal weight windows. Interior pages of `Skip` barriers
are excluded from Metal weight windows and left as unread holes under `--no-mmap`; accessing a
skipped range fails closed (`FileImage::locate` returns `None`, and `FileImage::slice` /
`ple_bytes` return `Error::Unsupported`). Public `SafeTensors::open` and `Weights::open_dir_all`
(used by `finetune::export` checkpoint passthrough) keep every shard and tensor readable.

## The PLE table (`per_layer_token_embd.weight`)

The Qwen4 PLE table is a `Q8_0` `[rows, head_dim]` table of ~160M rows (~20.3 GiB) that `PleTable` opens
directly from its shard (`qwen4/ple.rs`), not through the mapped weight windows above. Gemma 4 `E4B` / `E2B`
checkpoints carry the same kind of host-only table (`embed_tokens_per_layer.weight` in safetensors,
`per_layer_token_embd.weight` in GGUF — `5.250 GiB` on `E4B`, `4.375 GiB` on `E2B`), opened through
`crate::ple::PleTable` ([FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md) §2.4, §3.5):

- **Window barriers.** The Gemma 4 PLE table is registered as a host-only **barrier** in `filemap::plan_windows`:
  its interior pages `[align_up(b), align_down(e))` are carved out of the Metal `Storage::from_mapped_file`
  windows (the mapping bytes are read by the host only), so the table adds `0 B` of Metal `MTLBuffer` allocation
  and stays demand-paged on the host via `ReadOnlyMap`. A `FileImage::slice` wholly inside a barrier resolves
  from the barrier's own bytes; a partial overlap fails closed (`Error::Internal`).
- **Unmapped barriers.** With `--no-mmap` (or when no read-only map is available) the barrier span is read once
  into an owned `Arc<Box<[u8]>>` clone handed to `PleTable` (`PleSource::Owned`), never copied twice; when the
  map exists but mmap is requested and unavailable, `PleTable` prints
  `warning: {path}: PLE table mmap unavailable; reading {bytes} bytes into host memory` (W1) and reads the table
  slice once into host memory.

- **Range checked first.** The row and table byte ranges (`rows * row_bytes`, `offset + table_bytes`) are
  computed and validated against the file size before any allocation or mapping, so a table that runs past
  the end of the file fails as `Error::Format`, not as a short read or a panic.
- **Mapped by default.** The file is mapped read-only and every call slices just the indexed rows out of the
  page cache. RAM that comfortably holds the model and the clean shard (`RAM >= 3x` the table) lets a
  background warmup stream the shard into the page cache; the same gate is the sole authority for the
  table's residency, which is why `Gguf::prefetch_weights` leaves the table's bytes out of its hints.
- **Read once under `--no-mmap`.** With `set_map_weight_files(false)` — or on a host whose read-only map is
  not available (`Error::Unsupported`, e.g. unknown or unsupported `< 4 KiB` / non-power-of-two VM page size;
  `ReadOnlyMap::map_file` aligns to runtime `sys::vm_page_size()` on `4 KiB`, `16 KiB`, and `64 KiB` hosts) — only
  the table's own bytes are read into an owned buffer: the stored offset is 0 and the shard's leading and trailing
  data is never touched. No file access happens after load, so `--no-mmap` removes the `SIGBUS` exposure of the PLE
  table on a removable volume too, at the price of the table in anonymous memory.

## Streaming the PLE / Engram tables from NVMe (`--offload`)

Override the working-set budget with `--mem-budget BYTES` (for example, `48G`)
or `--mem-budget-mib N`. [Offload CLI](CLI_REFERENCE.md#11-rustymetal-generate-cli-reference)

`--offload engram` (or `--offload auto` when the tables do not fit the usable budget) streams PLE and
Engram lookup rows from the shard instead of holding the table resident: `ple_store::StreamedPleStore`
reads rows through `TableLayout` (`ShardMap` + `8 KiB` `build_coalesced_4k_reads` with multi-page
wide-row fragment fallback), the 2-slot `HostVecRingChannel`-pipelined `ScatterPrefetchPool`
(`1` I/O producer + `1` decode consumer driving `metal::sys::scatter::ScatterReadBackend` with
`DedupeArena` and leaf symlink resolution before `O_NOFOLLOW`), and the active-dtype 64-shard 16-way
W-TinyLFU `ShardedRowCache` (with scoped `MetalUmaTableChannel` zero-copy publication in `ple_ring` /
`ple_overlay`), and `--ple`/`--shard`/`--engram` point the store at an external GGUF shard
([FP_CONTRACT_SSD_OFFLOAD.md](FP_CONTRACT_SSD_OFFLOAD.md)). Streamed shards on macOS use
`open_darwin_scatter_backend` with the 3-mode `DarwinCachePolicy::{Disabled, Preferred, Required}`
(`F_NOCACHE = 48` and `F_RDAHEAD = 45`; a fallback under `Preferred` prints
`warning: offload: F_NOCACHE unavailable for {path} ({errno}); continuing with OS page cache` and
continues). Streaming needs mapped weights: `--no-mmap` cannot be combined with `--offload engram|moe|layer`
(exit `2`) and exits `1` if `--offload auto` planned `StreamEngramOnly`; `--prefetch` applies to resident
mapped weights only and prints a note when a table is streamed.

### Streaming WSP calibration

`wsp cache-prelude` reads HF shards without mapping them. It uses dedicated handles,
attempts Darwin `F_NOCACHE`, and streams the requested layers through two unpooled
slots. For in-memory WSP mutation, mapped float targets must be detached before the
edit session captures them. [WSP CLI](CLI_WSP.md#7-cli-rustymetal-wsp-cache-prelude)

## Safety

- The mapping is `MAP_PRIVATE`: a write by the process would land in an anonymous copy-on-write page and never reach
  the file. The loaders and kernels never write to a weight (verified by `tests/gguf_mapped/mapped_q4k.rs`, which hashes the file
  before and after a load and two forward passes). The read-only view the loaders parse from is `PROT_READ`.
- When `mmap` is unavailable (on macOS, any VM page size other than `16 KiB`, because Metal no-copy strictly
  requires `PAGE_SIZE`; on Linux and Windows, `HostMem::map_file_range` and `filemap` align window offsets to runtime
  `sys::vm_alloc_granularity()` — `4 KiB`, `16 KiB`, or `64 KiB`, keeping `HostMem` lengths `sys::vm_page_size()`-rounded
  and clamping Windows `MapViewOfFile` views to `file_len - offset` — and fall back only on `Error::Unsupported`) and a
  file fits within `max_buffer_length`, `filemap::finish_read` hardware write-protects the anonymous `HostMem` with
  `mprotect(PROT_READ)` (`HostMem::protect_read_only`) and shares one `Arc<HostMem>` zero-copy between host reads
  (`ReadOnlyBytes::AlignedHost`) and Metal (`Device::new_buffer_no_copy_shared` / `StorageKind::SharedHostReadOnly`,
  counted in `owned_bytes()`) instead of cloning the file bytes. `Buffer::write`, `Buffer::read_exact_from_file_at`,
  `Storage::write`, `Storage::read_exact_from_file_at`, in-place donation/projection-fusion guards, and WSP
  exclusivity/detachment checks enforce immutability across both `Mapped` and `SharedHostReadOnly`
  (`Storage::is_immutable_backing()`, `Array::is_immutable_weight()`).
- **A file that is truncated, deleted from a volume that goes away, or overwritten in place while a model is loaded
  breaks the model.** Truncation or an unplugged volume raises `SIGBUS` in the first thread that touches a missing page
  (a GPU read of an unavailable page of a no-copy buffer is a device fault: a failed command buffer or a killed
  process); an in-place rewrite silently changes weights the process has not copied yet. The workspace's own writers
  replace files by rename, which leaves a mapping intact; `rm` of a mapped file is safe (the inode lives until unmapped).
- **Models on an external, network or removable volume: use `--no-mmap`** (or copy the file to the internal disk).
  Mapped weights are read lazily for as long as the process runs, so a disconnected volume kills a server hours after
  it loaded; `--no-mmap` reads the file once at load (a disconnect then fails the load with an I/O error). The
  file is never mapped in this mode, so a volume lost during the load is an I/O error and nothing touches it afterwards. Cost: the
  weights as anonymous memory the OS cannot drop, and at load the image plus the copies at once (about twice the
  file): a model over half the memory cannot load this way.
- Memory is never wired (`mlock` is not used): mapped weights can be paged out and read again under pressure, which is
  the designed behaviour; a model larger than the available memory is slow, not refused.

## Weight transport substrate (`rustymetal::transport`)

`rustymetal::transport` (`crates/rustymetal/src/transport.rs`, `transport/{backends,ring,staged,ticket,tmpfs,uma}.rs`,
zero `unsafe`, registered in `M0`) provides the backend-agnostic `WeightTransport` library substrate (not yet wired to
CLI flags) across three tiers selected by `resolve_tier(policy, caps, shard_is_ram_backed)`:

- **Path 1 (`UmaCoherentTransport` / `TransportTier::UmaCoherent`):** Apple Silicon `16 KiB` no-copy UMA (`0 B` host
  staging).
- **Path 2 (`TmpfsDirectDmaTransport` / `TransportTier::TmpfsDirectDma`):** fd-based `fstatfs` `tmpfs`/`ramfs`
  (`TMPFS_MAGIC` / `RAMFS_MAGIC`) detection with `0 B` host staging and automatic fallback to
  `StagedPinnedRingTransport` on registration failure unless `TransportPolicy::TmpfsStrict` is selected.
- **Path 3 (`StagedPinnedRingTransport` / `TransportTier::StagedPinnedRing`):** bounded `64–256 MiB` triple-buffered
  registered-slab host staging ring (`RING_SLOTS = 3`, default `192 MiB`, or `96 MiB` when host RAM `< 32 GiB`, capped by
  `RLIMIT_MEMLOCK` and `25%` of host RAM; `PinnedHostSlab` on CUDA or `AlignedBounceSlab` otherwise) bound into
  `metal::sys::scatter` (`IoUringScatter::with_registered_slabs` with `MAX_REGISTERED_SQE_BYTES = 4 MiB` and
  `MAX_REGISTERED_QD = 32`, downgrading cleanly to `IoUringRead` on `RLIMIT_MEMLOCK`/`ENOMEM` or ringless
  `PreadFallback(RegisteredSlabSet)` with slot quarantine on unconfirmed DMA drain). Verbatim loads perform full-slab
  outward-`4 KiB` chunking with `Condvar` backpressure, 2-deep (`RING_SLOTS - 1`) deadlock-free async H2D pipelining
  (`RegisteredSlabTransfer` on CUDA via non-blocking `acquire_pipelined_slot`), RAII `alloc::host_staging_bytes()`
  accounting, a separate `MAX_COMPAT_BATCH_BUDGET_BYTES = 64 MiB` cap for `PinnedBatchGuard::slices` compatibility
  copies, and opt-in Linux CUDA `cuFile` GPUDirect Storage (`metal::cuda::gds`, lazy `libcufile.so.0`) for
  `4 KiB`-aligned verbatim single-plane transfers (`GdsController` deregisters buffer before handle, quarantines on
  deregister failure, emits one stderr warning and permanently disables GDS on any error or short read, replaying the
  full range through `StagedPinnedRing`).

`FutureTensor` (alias `FutureWeight`) and `TransferTicket` synchronously drain any pending transfer on drop before
releasing destination `Storage` or ring slab leases. `CollectiveWeightBroadcaster` and `validate_world_topology` bound
local single-node collectives to `1..=8` GPUs and refuse multi-node RDMA/Mooncake with `Error::Unsupported`.
`preflight::assess_with_staging` charges `TransportTier::host_staging_bytes()` strictly against host RAM / reclaimable
memory (never Metal wired/VRAM), and `preflight::check_vram_and_staging_budget` enforces single-copy discrete VRAM and
conditional host-staging limits.

`TransportCapabilities::probe` probes `io_uring_available` live via `metal::sys::scatter::io_uring_available()`
(`false` on macOS/Windows), and `transport::outward_align_direct_window` (re-exporting `DirectReadWindow`) preserves an
unclamped block-multiple `direct_read_len` alongside EOF-clamped `valid_bytes` for `O_DIRECT` /
`FILE_FLAG_NO_BUFFERING` reads at non-4 KiB file ends. Below `transport`, `crates/metal/src/host_scatter/`
(`metal::sys::scatter`, zero external crates) provides the cross-OS random-access scatter I/O substrate
(`ScatterReadBackend`, `AlignedDiskRead`, `DIRECT_ALIGN = 4096`, `BOUNCE_SLOT_STRIDE = 8192`, `DEFAULT_WAVE_SLOTS = 256`,
`validate_aligned_reads`, `build_coalesced_4k_reads`, `AlignedBounceSlab`, `RegisteredSlab` / `RegisteredSlabHandle` /
`SlabConsumerLease`, `WaveGate`, `drain_or_leak_resources`):

- **Linux (`IoUringScatter` / `LinuxPreadPool`):** raw `SYS_io_uring_{setup,enter,register}` syscalls with
  `IoUringFixed` (`IORING_OP_READ_FIXED`) → `IoUringRead` (`IORING_OP_READ`) → `LinuxPreadPool` fallback, `O_NOFOLLOW` /
  `O_DIRECT` shard opening, and slab quarantine on unconfirmed drain.
- **Windows (`x86_64-pc-windows-msvc`):** `WinIocpUnbuffered` → `WinIocpBuffered` (`FILE_FLAG_OVERLAPPED`,
  `FILE_FLAG_OPEN_REPARSE_POINT` + `FILE_TYPE_DISK` no-follow checks, `GetQueuedCompletionStatusEx` batches up to `64`,
  non-short-circuiting completion accounting, and bounded cleanup drains with `5 s` poll timeout / `3` timeouts / `4`
  errors before poison-and-leak).
- **macOS (`open_darwin_scatter_backend`):** `DarwinCachePolicy::{Disabled, Preferred, Required}` over
  `DarwinNocachePool` / `DarwinBufferedPool` using `set_file_nocache` (`F_NOCACHE = 48`) and opt-in `set_file_rdahead`
  (`F_RDAHEAD = 45`, strictly separate so sequential streamers retain read-ahead), `QOS_CLASS_USER_INITIATED` (`0x19`)
  worker threads, and `preadv` span coalescing (up to `MAX_SPAN_IOVS = 32`). Separately, `serve` calls opt-in
  `metal::sys::raise_nofile_soft_limit(DARWIN_OPEN_MAX)` (`10_240`, clamped to `rlim_max` without lowering a higher
  limit) at CLI startup.

## Measurements

M3 Ultra 96 GB, shared machine (load average 8 to 13, other agents running), release builds of the commit before and after,
interleaved runs, `/usr/bin/time -l`, load plus 128 (Qwen3) or 64 (GLM) greedy tokens, `RX_STATS=1`:

| Model | | load | peak footprint | max RSS | decode tok/s | weights counted |
|---|---|---|---|---|---|
| Qwen3-8B Q4_K_M (4.9 GiB) | before | 1.2 to 1.6 s | 5.62 GB | 5.12 GB | 59.8 to 75.5 (best 75.5) | 4.7 GiB owned |
| | after | 0.73 to 1.08 s | 4.42 GB | 1.46 GB | 58.7 to 76.1 (best 76.1) | 3.57 owned + 1.12 mapped |
| GLM-4.7-Flash UD-Q4_K_XL (15.2 GiB, MoE) | before | 13.9, 23.6 s | 18.99 GB | 17.3, 8.5 GB | 45.8, 44.0 | 16.97 GiB owned |
| | after | 6.8, 3.9 s | 4.09 GB | 2.46 GB | 45.7, 50.6 | 3.14 owned + mapped experts |

The footprint falls by the size of the Q4_K tensors that are not fused (Qwen3-8B: embedding, `o_proj`, `down_proj`
= 1.2 GB; the experts of a MoE are the bulk and are all unfused). Greedy text equals the build before in every run.

### Gemma 4 26B-A4B Q4_0

Paired runs on an M3 Ultra with 96 GB unified memory compared `241d4415` (repacked) with
`fef125dc` (mapped). Both builds used `gemma-4-26B-A4B-it-Q4_0.gguf` in Fast mode.

| Metric | Repacked | Mapped | Change |
|---|---:|---:|---:|
| Tracked peak memory | 28.47 GB | 15.29 GB | −13.18 GB (−46.3%) |
| Model load | 2.03 s | 1.45 s | −28.8% |
| Prefill at 512 tokens | 1,767.3 tok/s | 1,811.7 tok/s | +2.5% |
| Prefill at 4,096 tokens | 1,811.5 tok/s | 1,882.8 tok/s | +3.9% |
| Decode at 64 tokens of context | 115.6 tok/s | 115.5 tok/s | −0.13% |
| GPU time per decode token | 7.705 ms | 7.705 ms | 0.00% |

`bench_matrix --prefill 512,4096 --decode 64 --steps 128 --reps 3 --profile --kv-quant none`
ran in repacked–mapped–mapped–repacked order under the same GPU lock. The peaks are
allocator-tracked `live_gb` values, which include mapped buffer windows as described in
[Accounting](#accounting). Process RSS and total system memory use are separate measurements.
This run used the text checkpoint without a vision projector. The same-schedule final-logit
hash matched between builds.

## A model larger than the free memory

Mapping removes the second copy and the load-time repack; it does not make the GPU read weights it has not been
given. The GPU takes no page faults: a mapped buffer that a command buffer binds is paged in and wired before the
command buffer runs, so a decode step needs every weight it binds resident, mapped or not. What the mapping changes
is who holds them: clean file pages (evictable once the process is idle, no swap writes for weights, no repack copy
next to the page cache) instead of dirty anonymous pages. A 73 GB model (Mistral Small 4 Q4_K_M, 72.97 GB counted)
therefore needs about 73 GB free while it decodes, as with any engine that maps the file. Observed on the shared
96 GB machine with other processes holding 30 to 45 GB wired (test runs of other work): the system wired memory rose
from 42 to 78 GB during our prefill, swap-ins ran at about 0.3 GB/s and the first prefill had not finished after 7
minutes; the run was stopped to not disturb the other work, so no decode number exists for this model on this build.
The load itself took 62.7 s (the build before: 201 s), and the model was not refused: `check_memory` counts the
mapped weights (72.97 GB) against 90 % of the recommended working set (75.1 GB), which leaves 2.1 GB of KV cache.

Q1_0 maps in place through `FileImage::u16_view` using the same raw 16-bit carrier as Q6_K.
Each 128-weight block uses its original 18 bytes. A tensor outside a single mapping window or
at a file offset that cannot be bound on a 4-byte boundary is copied. Class 1 SSD offload can
read the same bytes directly into its arena.

## What remains

- **Other quantized formats.** The loader repacks formats whose working layout differs from
  GGUF. Q4_0 maps its original 18-byte blocks through `FileImage::u16_view` and uses Class 1 SSD offload.
- **Fused tensors.** The decode projection fusions (QKV, dense gate/up) copy their parts; an activation or matvec kernel
  that took two or three weight buffers would keep the parts in the file.
- First-token latency on a cold, large mapped model is the read of the experts it touches (random-ish): `--prefetch`
  starts the sequential read at open.
