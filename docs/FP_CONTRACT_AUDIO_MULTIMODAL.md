# Audio Front-End & Multimodal Embedding FP Contract (`reference::audio`, `embed`, `bert`, `mmproj`)

This document pins the numerical semantics for host-side audio preprocessing (Tier T0 across machines), multimodal `inputs_embeds` splicing, post-splice pooling, and zero-KV multimodal embedding readout (Tier T2 `Device::Gpu == Device::Cpu`, strict `0-ULP`).

The Exact path composes existing contracted Tier T2 primitives. Fast vision attention can dispatch T1 kernels or fall back to T2 online-softmax attention.

`serve`, `embed`, and `generate` classify repeatable `--mmproj` files. Causal vision
and audio attachment use `vision::attach` and `audio::attach` on compatible hosts;
BERT-family encoder embeddings use `vision::load_store_for_encoder` and
`audio::load_store_for_encoder` (and standalone audio attachment uses
`audio::attach_to_store`). Attachment validates single and split-shard projector
metadata, activation/rotary rules, projection width, token limits, tokenizer markers,
and tensor shapes/dtypes/data-section bounds from unmapped GGUF headers
(`gguf::read_split_tensor_header` + `vision::weights::HeaderWeights`), while summing
each attached modality's materialized logical tensor bytes (including dense `F32`
widening, quantized tensor byte sizes, and generated `F32` tensors such as Whisper
sinusoids) for `MediaStore::vision_projector_bytes()` and standalone causal startup
admission (`MediaStore::projector_reservation`). `MediaStore` request planning and
preparation (`plan`, `prepare`, `plan_audio`, `prepare_audio`) stay weight-free. Both
towers share a [`MediaStore`](../crates/rustymetal/src/vision/media.rs) with one 256 MiB
projector-output LRU and, by default, materialize projector weights lazily on the first
vision or audio encode (`ensure`, `encode_image`, `ensure_audio`, `encode_audio_pcm`,
`encode_audio_mel`) via retryable single-flight `LazySlot` loading
([`vision/lazy.rs`](../crates/rustymetal/src/vision/lazy.rs)), except when standalone
`serve` configures `VisionResidency::Eager` to materialize the vision projector at
startup. Standalone `serve` supports `VisionResidency::{Lazy, LazyUnreserved, Eager}`
(`--vision-residency`) and idle eviction (`--vision-idle-ttl`,
`MediaStore::evict_idle_encoders`): in standalone causal serving, `LazyUnreserved` omits
vision from startup reservation (`MediaStore::projector_reservation`) while preserving
any attached audio reservation (the bidirectional encoder startup path configures vision
residency without startup reservation). On both standalone causal and bidirectional
encoder paths, `LazyUnreserved` checks live memory headroom against
`vision_projector_bytes() + budget_bytes()` immediately before opening vision projector
weights (`Error::ResourceExhausted` -> HTTP `503` `vision_projector_oom`), and idle
eviction drops the vision projector and unheld shared cached media rows (leaving any
loaded audio projector resident) once zero `VisionRequestLease` leases remain and `ttl`
has elapsed (keeping the handle table intact so reloaded images preserve KV prefix
reuse). After eager reload (`VisionModel::load` / `AudioModel::load`) and reapplying any
configured vision token limits succeed, materialization checks the compared
configuration fields and fails closed without marking the slot loaded on a mismatch:
`VisionConfig` (with `mean`/`std` compared by `f32::to_bits`) returns
`"mmproj: vision configuration changed after attach"`, and `AudioConfig` plus
positional table row count (`enc.position_rows()`) returns
`"mmproj: audio configuration changed after attach"` (metadata outside those compared
fields, such as a valid `clip.use_gelu_erf` change, is not checked by that guard).
With matching projector files, backend, inputs, token limits, and host separator rows
where applicable (Llama 4 full-image encode uses host separator rows captured at
attach, which a bare `VisionModel::load` lacks), first-use lazy vision and audio
encodes match eager encodes at **0 ULP** (`to_bits()`) in `ExecMode::Exact` (pinned for
tiny Qwen3-VL and Whisper on GPU in [`tests/multimodal/lazy_mmproj.rs`](../crates/rustymetal/tests/multimodal/lazy_mmproj.rs)).
Under the same matching-input and configuration conditions, post-eviction vision reload
matches its own pre-eviction lazy output at **0 ULP** (`to_bits()`) with the same handle
and token IDs in `ExecMode::Exact` (pinned for vision-only tiny Qwen3-VL on GPU in
[`tests/multimodal/lazy_mmproj.rs`](../crates/rustymetal/tests/multimodal/lazy_mmproj.rs)).
The handle lookup uses both modality and content digest, so
audio and vision with the same digest use distinct handles and projected rows.
Audio handles and continuation IDs carry `AUDIO_BIT = 1 << 29`. KV state with
media handles is in-memory only.
`embed` and `generate` accept `--audio FILE`. `/v1/embeddings` and
`/v1/chat/completions`, `/v1/responses`, and `/v1/messages` accept `input_audio`
and `audio_url`. Generation supports JSON and SSE, including mixed text, image,
and audio turns on single-model and routed servers. Responses audio requires an
explicit boolean `store` on fresh and inherited audio turns. Stored turns replay
the original validated WAV bytes through the same full-render and media admission
path. Responses and Messages accept direct audio parts inside tool-output arrays.
Their token-count routes refuse audio before preparation.

Each request admits up to 4 clips and each clip produces up to 1500 projector
tokens. Responses and Messages check projector presence, the request-wide clip
count, and a 24 MiB aggregate WAV limit before base64 decoding. Inherited and
repeated clips each count toward these limits. Media markers in Jinja output
must occur exactly once in rendered clip order before tokenization. The tagged
render must reproduce the ordinary render after the tags are removed. Replay
preserves the original WAV bytes and content digest, including when the current
input is text only. Eviction of an unheld handle lookup can assign a new numeric
handle to the same digest; live KV rows keep their handle lookup pinned. Chat Completions checks projector presence
before decoding audio in each message and checks the clip cap before decoding each
part. The WAV parser scans for decoded length and rejects
payloads above 16 MiB before reserving the base64 output buffer. Generation checks
placeholder counts and header-only `plan` / `plan_audio` budgets before pixel or
PCM decode. The expanded prompt must be strictly shorter than `ctx_size`.
Under `ExecMode::Exact`, WAV+mel is Tier T0 (`0-ULP`) and `AudioModel` + `LlamaModel` prefill and greedy decode
(`temperature: 0`) are Tier T2 (`0-ULP` GPU == CPU); `ExecMode::Fast` is Tier T1
(`< 1e-4` rel. RMS). Under `serve --context-shift`, media requests fail closed across
ingress (`400` pre-truncation for over-long prompts; `max_new <= ctx_size - prompt_len`
with `finish_reason: "length"`), scheduler (`shift_full_slots` skips media slots), and
`KvCache` (`first_media_pos` refuses `shift_context` and `write_state` until rewound to
`len <= first_media_pos`), keeping `ExecMode::Exact` media prefill/decode `0-ULP`
bit-identical to `--context-shift` off. The mixed-media Exact serving fixture checks
bitwise pre-sampling logits and selected token IDs against direct CPU and GPU
forward with matching call boundaries. It exercises JSON on Chat Completions,
Responses, and Messages and SSE on Responses and Messages through the router.
Slice 2 also checks cold Responses continuation after projector eviction and Messages
tool-output audio with nested and enclosing cache breakpoints in both renderers.
The cached cases check the expanded prefix and reused rows for a byte-identical WAV alias
and an equal-length changed WAV. Their direct CPU and GPU calls use the same prefill
and decode boundaries as serving.
[HTTP input formats](SERVE_REFERENCE.md#image-and-audio-input---mmproj)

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

### 2.4 Zero-Crate WAV Decoder & `qwen2.5o` Whisper Audio Tower (`src/audio/`)

1. **Header-before-alloc WAV validation (`audio/wav.rs`):**
   - The RIFF/WAVE buffer is at most 16 MiB (`16_777_216` bytes), with at most 64 chunks and exactly one `fmt ` and one `data` chunk within the declared RIFF extent. Unknown chunks are skipped. The next chunk offset is `data_end + (size & 1)` with checked addition. The next offset, including any odd-sized chunk's pad byte, must be within the declared RIFF extent. A missing pad or a pad outside RIFF is `Error::Format("wav: truncated chunk")`, including for the terminal chunk. The parser ignores trailing bytes outside RIFF.
   - The format permits one or two channels at exactly 16,000 Hz, using little-endian PCM16 (tag `0x0001`) or IEEE float32 (tag `0x0003`). `block_align` must equal channels times bytes per sample, and `data_len` must be its multiple. There must be 1 to 480,000 sample frames. PCM16 uses `reference::audio::pcm16_to_f32`. Float32 finiteness is checked during decoding, with stereo error indices in interleaved channel order. Stereo averages to mono via `reference::fp::flush(((l as f64 + r as f64) * 0.5) as f32)`.
   - `wav::plan_wav` validates headers and computes `T_mel = max(1, floor(n_samples / 160))` without allocating PCM. `AudioModel::plan_wav` then computes `T_conv = ceil(T_mel / 2)` and checks `T_conv <= position_table_rows`. `clip.audio.stack_factor` defaults to 2 and accepts 1 or 2. Factor 1 emits `T_conv` tokens. Factor 2 emits `floor(T_conv / 2)` tokens and refuses `T_conv < 2`. Both paths enforce 1 to 1500 output tokens before convolution allocation. [WAV planner](../crates/rustymetal/src/audio/wav.rs) · [Tower planner](../crates/rustymetal/src/audio/whisper.rs)
2. **Conv1D Stem & Single-FMA-Chain im2col (`audio/mel.rs`, `audio/whisper.rs`):**
   - Dense 3-D `a.conv1d.{0,1}.weight` (`F32`/`F16`/`BF16`, shape `[C_out, C_in, 3]`) are transposed once at load time into tap-major `[C_out, 3 * C_in]` (`[tap0, tap1, tap2]`).
   - **Conv1 (`128 -> C, k=3, s=1, p=1`):** host im2col `[T_in, 384]` -> one `Linear::forward_with` + GELU. The loader first refuses `clip.use_silu=true`. It then selects `Erf` for `clip.use_gelu_erf=true`. Otherwise `clip.use_gelu=false` is refused and the default is `Tanh`.
   - **Conv2 (`C -> C, k=3, s=2, p=1`):** `Prim::Concat` zero-pad (`1` left, `1 + (T_in & 1)` right) + 3 zero-copy stride-2 `Prim::View` taps + `Prim::Concat` (`[T_out, 3 * C]`, `T_out = ceil(T_in / 2)`) -> one `Linear::forward_with` + GELU (single FMA chain; per-tap partial sums are forbidden).
3. **Chunked Bidirectional Encoder, `AvgPool1d(k=2, s=2)` & Projector:**
   - The positional table is added once after Conv2 + GELU. The fallback for absent `a.position_embd.weight` uses 1500 positions. For `h = floor(n_embd / 2)`, let `g = ln_f64(10000) / d`, where `d = h - 1` for `h > 1` and `d = 1` otherwise. At position `p`, evaluate `sin_cos_f64(p * exp_f64(-g * i))` for `i = 0..h`. Store sine at `i` and cosine at `h + i`, each with one `f32` cast and subnormal flush. An unpaired trailing channel stays `+0.0`.
   - Pre-LN bidirectional transformer layers (`optional a.blk.{i}.attn_k.bias`) run chunked attention (`W = clip.audio.n_window / 2`, positive & even, default `100` -> `W = 50`): full chunks batched `[num_chunks, H, W, D]` + tail chunk `[1, H, T_rem, D]` concatenated along time via `nn::activations::bidirectional_attention_unbiased` (`T1` flash in `Fast`, where `t1_attn_flash_prefill_d64_f32` stages `Q`/`K`/`V` in `half` for hardware `simdgroup_half8x8` + `fast::exp2` online softmax yielding `< 1e-4` synthetic `Fast` vs `Exact` rel. RMS; `0-ULP` `Prim::Attention` in `Exact`).
   - After `a.post_ln`, factor 2 applies `AvgPool1d(k=2, s=2)` using strided views and `(x_even + x_odd) * 0.5` in `F32`, discarding an unpaired trailing row. The refusal for `t < 2` is `"audio avg_pool1d: input length {t} < 2"`. Factor 1 passes the normalized rows directly to the projector. The loader tries `mm.a.mlp.{0,2}`, `mm.a.{0,2}`, `mm.a.0`, then `a.proj`. Two-layer projectors apply the selected GELU between linear layers. Output is cast to `F32` when needed.

---

## 3. Multimodal `inputs_embeds` Splicing & Post-Splice Readout (Tier T2)

**Motion JPEG AVI.** A single-stream AVI 1.0 clip in `embed --video-frames` or
HTTP `POST /v1/embeddings` (`/embeddings`, plus `POST /api/embed` on the standalone
bidirectional encoder server) `video_frames` (`data:video/x-msvideo;base64,...`,
at most one clip per request) contributes one ordered vision span in physical frame
order. Each complete baseline JPEG sample uses the standalone JPEG integer
reconstruction and content digest. RGB8 bytes, projector token counts, and
frame order match the same samples supplied as separate JPEG files. For each
backend in Exact mode, the final embedding matches the ordered JPEG list at
**0 ULP** (`to_bits()`), including a one-frame clip and cold replay.

**HTTP admission for AVI, GIF, and APNG.** The server checks the base64 decoded length
(`<= 16_777_216` bytes) and acquires one `67_108_864`-byte slot from the process-wide
`268_435_456`-byte `VideoPrepLease` pool before allocating the decoded file buffer.
The pool admits up to four concurrent clips and returns HTTP 429 `rate_limit_error`
with `Retry-After: 1` when full. The lease is held until the prepared span is dropped.
The server validates the AVI container and baseline JPEG headers, the GIF container
and LZW stream, or the APNG container and every displayed frame's zlib stream.
With an encoded clip present, it enforces combined request caps of
`<= 32` total frames and `<= 8_388_608` total pixels across standalone images, image/WebP
frames, and clip frames. It checks expanded sequence length and encoder batch work limits
before decoding pixels.
The server decodes and resizes the entire clip before reserving `MediaStore` handles or
preparing sibling parts so corrupt trailing frames cannot leak handles. Unrecognized
encoded video containers in `video_frames` return HTTP 400
(`"video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation"`). Unsupported
AVI streams retain `"video: expected AVI with one baseline MJPEG stream"`.
`input_video` / `video_url` parts or encoded video in image slots on embedding endpoints
return HTTP 400
(`"encoded video input is supported only in video_frames on embedding endpoints"`).
Handlers that reach the structured-video refusal check — causal single-model and router
non-embedding routes (including causal/router `/api/embed` and `/api/embeddings`) plus
standalone encoder `/v1/rerank` (`/rerank`) — return that video-specific HTTP 400 in
their native error format while preserving mode and endpoint precedence: causal
`--embeddings` and routed embeddings-only models return the generation-only HTTP 400 on
generation/rerank routes (e.g. `/v1/chat/completions`), and the standalone bidirectional
encoder returns its bidirectional-encoder HTTP 400 on `/v1/chat/completions` (and
`/v1/completions`, `/completion`, `/v1/messages`) and HTTP 404 on unsupported routes such
as `/v1/responses`.
[Encoded video parser](../crates/rustymetal/src/video.rs) ·
[Video lease pool](../crates/rustymetal/src/video/lease.rs) ·
[HTTP video admission](../crates/rustymetal/src/serve/embed_parse.rs) ·
[Route video refusal](../crates/rustymetal/src/serve/media.rs) ·
[Encoder dispatch](../crates/rustymetal/src/serve/encoder.rs)

**GIF animation.** A GIF with at least two reachable image descriptors in
`embed --video-frames` or HTTP `video_frames` contributes one ordered vision span
of full RGB8 logical-screen canvases in physical file order. HTTP requires
`data:image/gif;base64,...` as the sole entry in that `video_frames` part.
The canvas starts at the global background color or black without a global table.
Draw each frame rectangle using its local palette when present, map interlaced rows
in GIF pass order, and leave transparent pixels unchanged. Emit the canvas before
disposal. Methods 0 and 1 keep it, method 2 fills the rectangle with the background, and method 3
restores its contents from before the draw. Delays and loop counts have no effect.
T0 canvas bytes are exact. On CPU and Metal in `ExecMode::Exact` (T2), cold replay
with an empty projector cache matches both the initial cold GIF embedding and
the ordered lossless PNG canvas embedding at **0 ULP** (`to_bits()`).
Every animation frame, including frame zero, uses the domain-separated `MediaStore`
key `sha256(b"rmx-gif-anim-frame-v1\0" || file_sha256 || (i as u32).to_le_bytes())`.
The 64 MiB preparation check charges
`encoded_bytes + retained + decode_retained + max(decode_peak, preprocess_peak)`.
For a multi-frame GIF, `decode_retained` is the live RGB8 canvas plus any disposal-3
snapshot. It is zero for AVI and a one-frame GIF.
[GIF parser and compositor](../crates/rustymetal/src/video/gif.rs)

**APNG animation.** In `embed --video-frames` and HTTP `video_frames`, a pre-IDAT
`acTL` declaring at least two frames selects strict APNG decoding. HTTP accepts
`data:image/png;base64,...` and `data:image/apng;base64,...` as the sole entry in
the part. The explicit `image/apng` type requires a valid animation and also
accepts one frame. Use `image/png` to receive the legacy still IDAT image in still
slots or for one-frame clips in frame lists.

The canvas starts at transparent black. When the first `fcTL` precedes IDAT,
IDAT supplies the full-canvas first frame. Otherwise IDAT is the default still
and the animation starts with the first fdAT frame. Each frame unfilters its
own rows or Adam7 passes, with the prior row treated as zero at the start of
each pass. Average uses `floor((left + up) / 2)` as its predictor. Reconstruct
each byte by adding the predictor to the filtered byte modulo 256. Use raw
samples to match grayscale and RGB transparency keys. Convert 16-bit channels
to their high byte, scale packed grayscale to 8 bits, and use palette alpha where
supplied. SOURCE replaces RGBA8 pixels. OVER uses the WebP animation integer
source-over rule. [WebP `src_over`](../crates/rustymetal/src/image/webp/anim.rs#L159)

Emit RGB8 by dropping alpha before disposal. NONE keeps the canvas, BACKGROUND
clears the rectangle to transparent black, and PREVIOUS restores the rectangle.
First-frame PREVIOUS acts as BACKGROUND. Delays and play counts have no effect.

T0 canvas bytes are exact. On CPU and Metal in `ExecMode::Exact` (T2), the
ordered lossless PNG canvas embedding and cold replay match the APNG embedding
at **0 ULP** (`to_bits()`). Every frame including frame zero uses the
`MediaStore` key
`sha256(b"rmx-apng-anim-frame-v1\0" || file_sha256 || (i as u32).to_le_bytes())`.
For canvas size `px = width * height`, a one-frame APNG charges zero
`decode_retained` and `7 * px` for `decode_peak`. A multi-frame APNG charges
`4 * px + saved_rgba` for `decode_retained` and `3 * px` for `decode_peak`.
The snapshot size is the largest PREVIOUS rectangle in bytes among frames
after the first and before the last.
[APNG parser and compositor](../crates/rustymetal/src/video/apng.rs)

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

**Audio planning and mixed inputs.** One clip contributes one audio placeholder.
The tokenizer resolves `<|audio_bos|>/<|AUDIO|>/<|audio_eos|>` first, then
`<|audio_start|>/<|audio_pad|>/<|audio_end|>`. Expansion validates the placeholder
count and modality order, adjacency to the delimiters, and distinct delimiter
IDs across active modalities. HTTP plans the full expanded input before PCM
decode. The model thread materializes projector rows and splices them into the
corresponding audio span. [Marker resolution](../crates/rustymetal/src/audio/mod.rs) ·
[Expansion](../crates/rustymetal/src/embed.rs) ·
[HTTP planning](../crates/rustymetal/src/serve/embed_parse.rs)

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
     `T` must satisfy `1 <= T <= max_position_embeddings`. For BERT the upper-bound
     check uses `T + pos_id_offset <= max_position_embeddings`.
   - Causal HTTP checks host admission, then the presence of explicit
     `max_position_embeddings` metadata, before planning media headers. Either
     refusal returns HTTP 400 `invalid_request_error`. HTTP planning checks the
     expanded length against `min(configured model limit, ctx_size)` after header
     planning and before pixel or PCM decoding. An explicit zero bound follows
     this length check. BERT deducts `pos_id_offset` with saturating subtraction
     when computing the model limit, and the encoder HTTP limit can be zero.
     An input over the effective limit is refused with HTTP 400
     `context_length_exceeded` and a message containing
     `multimodal sequence length {expanded} exceeds max_position_embeddings {max_pos}`.
   - The causal CLI checks host admission, projector presence, and a positive
     position limit in that order before reading media files. The causal Rust
     readout rejects absent metadata with `Error::InvalidArgument` and rejects a
     zero bound with the sequence-length error. BERT's single-sequence and
     batched splice entry points reject a zero bound, checked-add overflow for
     `T + pos_id_offset`, or a sum above the bound before splicing. The batched
     entry point checks every input length before building any splice.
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
