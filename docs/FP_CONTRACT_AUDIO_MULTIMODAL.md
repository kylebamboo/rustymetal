# Audio Front-End & Multimodal Embedding FP Contract (`reference::audio`, `embed`, `bert`, `mmproj`)

This document pins the numerical semantics for host-side audio preprocessing (Tier T0 across machines), multimodal `inputs_embeds` splicing, post-splice pooling, and zero-KV multimodal embedding readout (Tier T2 `Device::Gpu == Device::Cpu`, strict `0-ULP`).

No new Metal shaders and no new `Prim` ops are introduced in Slices 1–3: every GPU graph composes existing contracted Tier T2 primitives.

`serve` and `generate` classify a repeatable `--mmproj` and call `vision::attach` only for the vision projector. A `qwen2.5o` audio header is dimension-checked (`audio projection_dim == hidden_size`) and counted in the media byte budget. `log_mel_spectrogram` is this host library (`tests/multimodal/audio_mel.rs`); serve and generate do not call it, and chat audio input is not wired.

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

## 3. Multimodal `inputs_embeds` Splicing & Post-Splice Readout (Tier T2)

1. **Delimiter retention & interior splicing (`embed::splice_inputs_embeds`):**
   - Trained boundary tokens (`vis_start`, `vis_end`, `aud_start`, `aud_end`) are looked up from the text token embedding table and **retained** untouched.
   - Each `MediaSpan { modality, start, end, embeds }` splices **only interior rows** `(start + 1)..end` (`len == end - start - 1 == embeds.shape()[0]`) with a single RNE cast (`try_astype`) to the base activation dtype followed by `Prim::Concat`.
   - Spans must be strictly sorted, pairwise disjoint (`next.start > prev.end`), and in bounds (`end < seq_len`).
   - Empty `spans` returns `base` unchanged (`0-ULP` bit-identical to text-only `embed_tokens` / `BertModel::embed`).
2. **1D Sequential RoPE & Context Bounds:**
   - Both `Qwen3` (`LlamaModel::hidden_from_embeds`) and `EuroBert` (`BertModel::encode_inputs_embeds`) apply 1D sequential RoPE over positions `0..expanded_seq_len` (no 3D M-RoPE on text embedding backbones).
   - Post-splice `1 <= expanded_seq_len <= max_position_embeddings` is checked unconditionally before RoPE or attention allocation (failing closed with `multimodal sequence length {expanded} exceeds max_position_embeddings {max_pos}`).
   - Causal `LlamaModel::hidden_from_embeds` runs with `cache: None` (zero KV cache allocation, zero `lm_head` evaluation).
3. **Post-Splice Pooling, Dense Head, Matryoshka & L2 Norm:**
   - `Pooling::Last` selects index `expanded_seq_len - 1` (per-row `len - 1` in a ragged batch). Causal `embed_inputs_embeds` passes the original token length `t` into the readout: splicing replaces interior rows and does not change length (`embed.rs`).
   - Single-sequence encoder `Pooling::Mean` is `try_mean_axes(&[0], false)` (`bert/ops.rs` `pool_and_project`). Causal `Pooling::Mean` is `try_mean(0)` on the post-norm `F32` rows (`embed.rs` `readout_causal_embedding`).
   - Ragged-batch encoder `Pooling::Mean` (`pool_and_project_batch`) is a different reduction: cast to `F32`, multiply by a `{1, 0}` validity mask, `try_sum_axes` on axis 1, multiply by the host `f32` reciprocal `1/len`, then cast back to the activation dtype. It is not `ReduceOp::Mean` / `try_mean`. `Pooling::None` clones `[T, D]` for one sequence; the batch path rejects it with `"batched pooling requires Cls, Mean, or Last"`.
   - Optional SentenceTransformers `Dense` head -> Matryoshka slice `0..dimensions` -> shared `embed::l2_normalize_f32` (`eps = 1e-12`, `FP_CONTRACT_EMBED_RERANK.md` §3).

---

## 4. Non-0-ULP Boundaries & Mutants

- **Not 0-ULP-stable:** Re-chunking audio across different chunk boundaries (global per-chunk max `M`), short-clip zero-padding, resampling, or cross-engine DSP comparison (T3).
- **Must-fail mutants:** Reversing the DFT fold order; using a symmetric Hann window (`399.0`); reversing or FMA-fusing the Mel dot product; clamping with `max(L, M) - 8.0`; splicing over delimiter rows; Matryoshka truncation after L2 normalization; pre-splice `Pooling::Last`.
