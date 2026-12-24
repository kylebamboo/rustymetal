# Audio Front-End & Multimodal Embedding FP Contract (`reference::audio`, `embed`, `bert`, `mmproj`)

This document pins the numerical semantics for host-side audio preprocessing (Tier T0 across machines), multimodal `inputs_embeds` splicing, post-splice pooling, and zero-KV multimodal embedding readout (Tier T2 `Device::Gpu == Device::Cpu`, strict `0-ULP`).

The Exact path composes existing contracted Tier T2 primitives. Fast vision attention can dispatch T1 kernels or fall back to T2 online-softmax attention.

`serve`, `embed`, and `generate` classify repeatable `--mmproj` files and attach vision (`vision::attach`) and/or `qwen2.5o` Whisper audio (`audio::attach`) projectors onto a unified [`MediaStore`](../crates/rustymetal/src/vision/media.rs) sharing a single `256 MiB` LRU cache (`AUDIO_BIT = 1 << 29`, zero KV persistence with media handles). Audio inputs are accepted via `--audio <WAV>` (`embed` / `generate`) and `input_audio` / `audio_url` (`data:audio/wav;base64,...`) on `/v1/embeddings` (`<= 4` clips/req, `<= 1500` tokens/clip).

---

## 1. Contract Tiers

- **Tier T0 (Cross-Machine Host Front-End — `crates/reference/src/audio.rs`):** Pure IEEE-754 `f64` arithmetic (`+`, `-`, `*`, `/`, no FMA, no platform `libm`) using `reference::rope::{sin_cos_f64, ln_f64, exp_f64, PI}` and `reference::ops::{mul, div, flush}`. Produces identical `f32` bit patterns on macOS arm64 and Linux x86_64/aarch64. Uploaded to device as row-major `F32` `[T_frames, 128]`.
- **Tier T2 (`ExecMode::Exact` — Encoders, Splicing, Pooling, Readout):** Strict **0-ULP** bit equality (`Device::Gpu == Device::Cpu`). Never substitute `cos_sim` for the `T2 Exact` gate.
- **Tier T1 (`ExecMode::Fast`):** Reproducible per chip/OS (T0 per machine); bounded cross-engine tolerances (`T3`) apply only when comparing against external engines (`feat-v5-omni`, `v5.1-omni-*-mlx`, PyTorch `BF16`).

---

## 2. Host T0 16 kHz Mono 128-Bin Log-Mel Front-End (`reference::audio`)

### 2.1 Input Validation (Fail Closed)
- Sample rate: exact `16_000` Hz (no resampling). Refused with:
  `audio: sample rate {r} Hz is not 16000 Hz (resampling is not supported)`
- Sample count: `1 <= N <= 480_000` (`<= 30 s` at `16_000` Hz). Above `480_000`, refused with:
  `audio: {n} samples exceeds the limit (480000 samples, 30 s at 16000 Hz)`
- Finiteness: every input PCM sample must satisfy `s.is_finite()`. Non-finite samples fail closed with:
  `audio: non-finite PCM sample at index {i}`
- PCM16 conversion helper: `pcm16_to_f32(s) = ops::div(s as f32, 32768.0)`.

### 2.2 Framing, Periodic Hann Window & Direct 400-Point `f64` DFT
1. **Parameters:** `N_FFT = 400`, `N_BINS = 201` (`k = 0..=200`), `HOP_LENGTH = 160`, `PAD = 200` per side, `N_MELS = 128`.
2. **Periodic Hann window (`n = 0..400`):**
   $$w[n] = \operatorname{flush}\!\left(\operatorname{f32}\!\left(0.5 - 0.5 \cdot \cos_{\text{f64}}\!\left(\frac{2\pi}{400}\cdot n\right)\right)\right)$$
   evaluated using `reference::rope::sin_cos_f64` and `reference::rope::PI` (`0x400921fb54442d18`). Denominator is `400.0` (periodic), never `399.0` (symmetric).
3. **Reflect padding (`200` samples on each side):** `padded[p] = pcm[reflect(p - 200, L)]` for `p = 0..(L + 400)`, mirroring around endpoints `0` and `L - 1`.
4. **Frame count:** `T_frames = (L / 160).max(1)` (`3000` frames for a full 30 s / `480_000`-sample chunk; `stft[..., :-1]` convention). Frame `t` takes `padded[160 * t .. 160 * t + 400]`.
5. **Windowed frame (`n = 0..400`):** `xw[n] = reference::ops::mul(padded[160 * t + n], w[n])`.
6. **Direct 400-point `f64` DFT (no zero-padding, no FMA, no `libm`):**
   - Precompute `sin_tab[m], cos_tab[m] = sin_cos_f64(((2.0 * PI) / 400.0) * m)` for `m = 0..400`.
   - For each bin `k = 0..=200`, accumulate in strictly ascending `n = 0..400` from `+0.0_f64`:
     - `m = (k * n) % 400`
     - `re = re + (xw[n] as f64) * cos_tab[m]`
     - `im_pos = im_pos + (xw[n] as f64) * sin_tab[m]`
   - `im = -im_pos`, `power[k] = (re * re) + (im * im)`.

### 2.3 Slaney 128-Bin Mel Filterbank & Whisper Log-Mel Normalization
1. **Slaney Mel scale (`fmin = 0.0`, `fmax = 8000.0`, `n_mels = 128`):**
   - Linear below `1000.0` Hz (`F_SP = 200.0 / 3.0`), logarithmic at and above `1000.0` Hz (`MIN_LOG_MEL = 15.0`, `LOGSTEP = ln_f64(6.4) / 27.0`), inverted via `exp_f64`.
   - `130` linearly spaced Mel edges converted to Hz (`f_pts[0..=129]`), triangular responses over `fft_freqs[k] = 40.0 * k` (`k = 0..=200`), Slaney area normalization `2.0 / (f_pts[m + 2] - f_pts[m])`.
2. **Mel power projection (ascending `k = 0..=200` from `+0.0_f64`, no FMA):**
   $$\text{mel}[t, m] = \sum_{k=0}^{200} F[m, k] \cdot \text{power}[t, k]$$
3. **Log-10, global chunk max, dynamic-range clamp, affine scaling, single RNE store:**
   - `LOG10E = f64::from_bits(0x3fdbcb7b1526e50d)`
   - `L[t, m] = ln_f64(max(mel[t, m], 1e-10)) * LOG10E`
   - `M = max_{t, m} L[t, m]` (global max over the entire chunk)
   - `C[t, m] = max(L[t, m], M - 8.0)` (strictly `max(L, M - 8.0)`, never `max(L, M) - 8.0`)
   - `out[t * 128 + m] = flush(f32((C[t, m] + 4.0) / 4.0))` — row-major `F32` `[T_frames, 128]`.

---

## 2.4 Zero-Crate WAV Decoder & `qwen2.5o` Whisper Audio Tower (`src/audio/`)

1. **Header-before-alloc WAV validation (`audio/wav.rs`):**
   - `MAX_WAV_BYTES = 16 MiB` (`16_777_216`), `<= 64` RIFF chunks with checked offsets and even RIFF padding, `1..=2` channels, exact `16_000` Hz (no resampling), `data_len % block_align == 0`, `1..=480_000` samples (`<= 30 s`), format tags `0x0001` (PCM 16-bit via `reference::audio::pcm16_to_f32`) and `0x0003` (IEEE float 32-bit, rejecting non-finite samples with index). Stereo channels average to mono via `reference::fp::flush(((l as f64 + r as f64) * 0.5) as f32)`.
   - `plan_wav` validates all headers and returns the exact token budget with zero PCM heap allocation.
2. **Conv1D Stem & Single-FMA-Chain im2col (`audio/mel.rs`, `audio/whisper.rs`):**
   - Dense 3-D `a.conv1d.{0,1}.weight` (`F32`/`F16`/`BF16`, shape `[C_out, C_in, 3]`) are transposed once at load time into tap-major `[C_out, 3 * C_in]` (`[tap0, tap1, tap2]`).
   - **Conv1 (`128 -> C, k=3, s=1, p=1`):** host im2col `[T_in, 384]` -> one `Linear::forward_with` + GELU (`clip.use_gelu_erf` -> `Erf`, `clip.use_gelu=true`/absent -> `Tanh`, `clip.use_silu=true` and `clip.use_gelu=false` refused fail-closed).
   - **Conv2 (`C -> C, k=3, s=2, p=1`):** `Prim::Concat` zero-pad (`1` left, `1 + (T_in & 1)` right) + 3 zero-copy stride-2 `Prim::View` taps + `Prim::Concat` (`[T_out, 3 * C]`, `T_out = ceil(T_in / 2)`) -> one `Linear::forward_with` + GELU (single FMA chain; per-tap partial sums are forbidden).
3. **Chunked Bidirectional Encoder, `AvgPool1d(k=2, s=2)` & Projector:**
   - Positional table (`a.position_embd.weight`, or host T0 `f64` Whisper sinusoidal fallback) added once after Conv2 + GELU.
   - Pre-LN bidirectional transformer layers (`optional a.blk.{i}.attn_k.bias`) run chunked attention (`W = clip.audio.n_window / 2`, positive & even, default `100` -> `W = 50`): full chunks batched `[num_chunks, H, W, D]` + tail chunk `[1, H, T_rem, D]` concatenated along time via `nn::activations::bidirectional_attention_unbiased` (`T1` flash in `Fast`, where `t1_attn_flash_prefill_d64_f32` stages `Q`/`K`/`V` in `half` for hardware `simdgroup_half8x8` + `fast::exp2` online softmax yielding `< 1e-4` synthetic `Fast` vs `Exact` rel. RMS; `0-ULP` `Prim::Attention` in `Exact`).
   - `a.post_ln` -> `AvgPool1d(k=2, s=2)` via zero-copy `(x_even + x_odd) * 0.5` in `F32` (refusing `t < 2` verbatim `"audio avg_pool1d: input length {t} < 2"`) -> `fc_audio` (`mm.a.mlp.{0,2}`, `mm.a.{0,2}`, `mm.a.0`, or `a.proj`) via `Linear::forward_with` -> `F32`.

---

## 3. Multimodal `inputs_embeds` Splicing & Post-Splice Readout (Tier T2)

**Vision planning and frame order.** Each image or frame sequence contributes one
vision placeholder. The tokenizer must emit exactly one placeholder per media item
with the opening and closing delimiter immediately adjacent. The delimiter IDs must
be distinct. The expansion length is the raw token count minus the placeholder count
plus the total planned projector rows. Each frame is encoded independently using the
image path. Its `[n_i, D]` rows are concatenated along axis 0 in supplied frame order
with a single-frame clone fast path. Each frame's slice is bit-identical to its standalone
image encode with the same image bytes, projector, execution mode and device. Under
those same conditions, a one-frame video is 0-ULP identical to the single-image
embedding with the same text, host model and readout options. The expanded span has one
delimiter pair around the whole sequence.
See [expansion and concatenation](../crates/rustymetal/src/embed.rs),
[HTTP planning](../crates/rustymetal/src/serve/embed_parse.rs), and
[parity tests](../crates/rustymetal/tests/multimodal/multimodal_embed.rs).

1. **Delimiter retention & interior splicing (`embed::splice_inputs_embeds`):**
   - Trained boundary tokens (`vis_start`, `vis_end`, `aud_start`, `aud_end`) are looked up from the text token embedding table and **retained** untouched.
   - Each `MediaSpan { modality, start, end, embeds }` splices **only interior rows** `(start + 1)..end` (`len == end - start - 1 == embeds.shape()[0]`) with a single RNE cast (`try_astype`) to the base activation dtype followed by `Prim::Concat`.
   - Spans must be strictly sorted, pairwise disjoint (`next.start > prev.end`), and in bounds (`end < seq_len`).
   - Empty `spans` returns a clone of the base embedding table output with identical bits.
     In Exact mode the end-to-end embedding is 0-ULP identical to the text-only readout
     for the same tokens, model and options, including truncation and normalization.
2. **1D Sequential RoPE & Context Bounds:**
   - Both `Qwen3` (`LlamaModel::hidden_from_embeds`) and `EuroBert` (`BertModel::encode_inputs_embeds`) apply 1D sequential RoPE over positions `0..expanded_seq_len` (no 3D M-RoPE on text embedding backbones).
   - The embedding forward entry points must unconditionally enforce a finite context
     bound on each expanded sequence before RoPE or attention allocation. The length
     `T` must satisfy `1 <= T <= max_position_embeddings`, with BERT's position-ID
     offset included in the upper-bound check.
   - HTTP planning checks the expanded length before pixel decoding against
     `min(configured model limit, ctx_size)`, or `ctx_size` for a causal model without
     limit metadata. For BERT the model limit used in planning deducts `pos_id_offset`
     with saturating subtraction, and the encoder HTTP limit has a floor of 1.
     An input over the effective limit is refused with HTTP 400
     `context_length_exceeded` and a message containing
     `multimodal sequence length {expanded} exceeds max_position_embeddings {max_pos}`.
   - Single-sequence and batched BERT forward entry points check
     `T + pos_id_offset <= max_position_embeddings` per row when the configured limit
     is positive. Causal direct readout checks the upper bound when the metadata is
     present. Causal CLI planning falls back to `usize::MAX` when metadata is absent.
     The missing-metadata gap in causal CLI planning and direct readout, and the
     zero-limit gap in BERT direct readout, are tracked in `mmproj-context-bound-hardening`.
   - Causal `LlamaModel::hidden_from_embeds` runs with `cache: None` (zero KV cache allocation, zero `lm_head` evaluation).
3. **Post-Splice Pooling, Dense Head, Matryoshka & L2 Norm:**
   - `Pooling::Last` selects index `expanded_seq_len - 1` (per-row `len - 1` in a ragged batch). Causal `embed_inputs_embeds` passes the original token length `t` into the readout: splicing replaces interior rows and does not change length (`embed.rs`).
   - Single-sequence encoder `Pooling::Mean` is `try_mean_axes(&[0], false)` (`bert/ops.rs` `pool_and_project`). Causal `Pooling::Mean` is `try_mean(0)` on the post-norm `F32` rows (`embed.rs` `readout_causal_embedding`).
   - Ragged-batch encoder `Pooling::Mean` (`pool_and_project_batch`) is a different reduction: cast to `F32`, multiply by a `{1, 0}` validity mask, `try_sum_axes` on axis 1, multiply by the host `f32` reciprocal `1/len`, then cast back to the activation dtype. It is not `ReduceOp::Mean` / `try_mean`. `Pooling::None` clones `[T, D]` for one sequence; the batch path rejects it with `"batched pooling requires Cls, Mean, or Last"`.
   - Optional SentenceTransformers `Dense` head -> Matryoshka slice `0..dimensions` -> shared `embed::l2_normalize_f32` (`eps = 1e-12`, `FP_CONTRACT_EMBED_RERANK.md` §3).

---

For `qwen3vl_merger`, `clip.use_silu = true` is refused. With
`clip.use_gelu_erf = true`, both the ViT FFN and the merger use the owned F32
erf GELU shared with [BERT](FP_CONTRACT_BERT.md#1-post-layernorm-bidirectional-encoder-rustymetalbert).
Otherwise, `clip.use_gelu = false` is refused and the default is tanh GELU.
The activation widens non-F32 inputs and casts the result back once.
[Projector selection](../crates/rustymetal/src/vision/qwen.rs) ·
[Shared activation](../crates/rustymetal/src/nn/activations.rs)

## 4. Non-0-ULP Boundaries & Mutants

- **Not 0-ULP-stable:** Re-chunking audio across different chunk boundaries (global per-chunk max `M`), short-clip zero-padding, resampling, or cross-engine DSP comparison (T3).
- **Must-fail mutants:** Reversing the DFT fold order; using a symmetric Hann window (`399.0`); reversing or FMA-fusing the Mel dot product; clamping with `max(L, M) - 8.0`; splicing over delimiter rows; Matryoshka truncation after L2 normalization; pre-splice `Pooling::Last`.
