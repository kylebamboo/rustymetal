# Vision input (`--mmproj`): design and reference notes

Status: **shipped** (image decode, `--mmproj` for Qwen4, Gemma 4, Mistral Small 4, Muse Glimmer 1.5 and Llama 4, end to end in §8, plus [image and ordered frame embeddings](SERVE_REFERENCE.md#multimodal-embeddings)). This document records what the reference does, measured on this machine,
and how rustymetal reproduces it. Later phases update the "Status" lines as pieces land.

Reference: llama.cpp **1.2.0** (Homebrew bottle, build 13368, commit `7b923e60a`), the binary the user's
`llama-server --mmproj` runs. Source reading used the closest local tree (commit `3a4d304`, 2026-12-09);
wherever the bottle behaves differently from that tree (image decoding, below) the bottle wins, and the
difference was measured, not assumed. Harnesses used for the measurements link the bottle's own
`libmtmd` / `libllama` (scratch C++ programs, run offline; nothing is vendored).

## 1. The two projector files

| | Qwen4-35B-A3B `mmproj-BF16.gguf` | Gemma 4 26B-A4B `mmproj-BF16.gguf` |
|---|---|---|
| `clip.projector_type` | `qwen3vl_merger` | `gemma4v` (key `clip.vision.projector_type`; Mistral Small 4 writes `pixtral`, §5.3b; Llama 4 writes `llama4`, §5.3c) |
| tensors | 334 (224 F32, 110 BF16) | 356 (166 F32, 190 BF16) |
| ViT | 27 blocks, `n_embd` 1152, 16 heads (`d_head` 72), FFN 4304, LayerNorm (w+b), eps 1e-6 | 27 blocks, 1152, 16 heads (72), FFN 4304 (gated), RMSNorm, eps 1e-6 |
| patch | 16×16, two Conv3D temporal kernels `v.patch_embd.weight{,.1}` F32 `[16,16,3,1152]` + bias | 16×16 conv, no bias |
| positions | learned `v.position_embd` `[1152, 2304]` (48×48 grid, bilinear align-corners resize) + 2D vision RoPE | learned 2-axis table `[1152, 10240, 2]` (x row, y row) + 2D NeoX RoPE θ=100 |
| attention | fused `attn_qkv` + bias, out + bias | separate q/k/v (no bias), per-head `q_norm`/`k_norm` (RMS, w), **V RMS-normed without weight**, `kq_scale = 1` |
| block extras | — | `attn_post_norm`, `ffn_post_norm` (sandwich) |
| FFN | `gelu(up x + b)` → down + b (`clip.use_gelu`, tanh GELU) | `gelu(gate x) * (up x)` → down (GeGLU, tanh GELU) |
| head | `post_ln` (w+b); 2×2 spatial merge → `mm.0` 4608→4608 + b, GELU, `mm.2` 4608→2048 + b | 3×3 avg-pool, `× sqrt(1152)`, `(x - std_bias) * std_scale`, RMSNorm (no w), `mm.input_projection` 1152→2816 (no clamp scalars in this file) |
| deepstack | `clip.vision.is_deepstack_layers` all false: none | — |
| mean / std | 0.5 / 0.5 | 0 / 1, then the graph maps `x → 2x − 1` |
| output | 2048 = Qwen4 `n_embd` | 2816 = Gemma 4 `n_embd` |

Both files store only F32 and BF16 tensors; the loader also accepts F16 and the GGUF quant types
rustymetal already dequantises (a quantised mmproj is legal GGUF), and refuses anything else by name.

## 2. Image decoding (measured)

The reference turns the request bytes into packed RGB8 (`mtmd_helper_bitmap_init_from_buf`), then
hashes the **file bytes** with SHA-256 (the bitmap id, used by the prompt cache).

The local tree calls `stbi_load_from_memory(.., 3)`; the 1.2.0 bottle links **Wuffs** decoders (JPEG, PNG,
GIF, BMP, ...) ahead of stb_image (`nm libmtmd.dylib`: `wuffs_jpeg__decoder__*`, `wuffs_png__*`,
`_stbi_load_from_memory` both present). Decoding 29 generated fixtures with the bottle and with stb
(NEON and `STBI_NO_SIMD` builds, which agree with each other) gave:

| format | bottle vs stb_image 2.34 | bottle vs other decoders |
|---|---|---|
| PNG (8/16-bit, gray, gray+alpha, RGBA, palette, 1-bit, Adam7) | identical | — |
| GIF (first frame), BMP 24-bit and 8-bit palette | identical | — |
| JPEG baseline / progressive, 4:4:4, 4:2:2, 4:2:0, 4:1:1, 1×2, gray, restart markers, CMYK | **differs** (up to 96 levels on 4:2:2 edges, IDCT ±1–3 elsewhere) | **identical to libjpeg-turbo `djpeg` defaults** (`-dct int` islow IDCT, fancy upsampling) on every fixture, CMYK included; `-nosmooth`, `-dct fast`, `-dct float` all differ |
| WebP lossy, lossless, lossy+alpha | stb cannot decode | the system `ffmpeg` (`-f rawvideo -pix_fmt rgb24`, what the helper spawns): lossless is identical to it and to `dwebp`; lossy decodes to identical YUV planes but ffmpeg's swscale RGB conversion differs from `dwebp`'s (machine dependent); rustymetal follows `dwebp` (below) |

Consequences for rustymetal (zero crates, so every decoder is ours). **Status: JPEG, PNG, GIF, BMP done; WebP done, verified against libwebp (lossy) and ffmpeg / libwebp (lossless), not against the reference's lossy route**
(`rustymetal::image`, `crates/rustymetal/tests/multimodal/image_decode.rs`): 110 fixtures — every JPEG sampling factor
(4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1, 4:2:1-style 4x2), baseline / progressive / restart intervals, gray, CMYK,
image sizes from 1×1 to 640×481, PNG of every colour type and depth incl. Adam7 and odd widths at 1/2/4 bits,
GIF transparency / background / interlace, BMP 1/4/8/16 (565, 4444)/24/32-bit — decode to exactly the
reference's bytes (FNV-1a hashes of the bottle's output in `tests/fixtures/images/expected.txt`); a real
3840×2160 photo also matches (0.2 s).

- **PNG**: zlib inflate (stored / fixed / dynamic Huffman; the Adler-32 and CRCs are not checked, as the
  reference's decoders accept such files), the five filters, bit depths 1/2/4/8/16, palette (`tRNS` ignored),
  gray, gray+alpha, RGB, RGBA, Adam7. RGB conversion: alpha dropped (no compositing), gray replicated,
  16-bit → high byte, sub-byte gray scaled by 255/(2^d − 1).
- **APNG** in embedding frame lists: the strict decoder validates every displayed frame's
  zlib stream without allocating raster buffers. It composites frame rectangles onto an
  RGBA8 canvas, honors `tRNS`, and emits each RGB8 canvas before disposal.
  The fallback IDAT image is the still PNG image when IDAT is outside the animation.
  [APNG canvas and embedding contract](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)
- **JPEG**: libjpeg-turbo's arithmetic: Huffman (baseline + progressive incl. successive approximation,
  restart intervals; corrupt data reads as zeros as in libjpeg), `jidctint` islow IDCT (13-bit constants,
  `DESCALE` rounding, the wrapping range-limit table), fancy upsampling (`h2v1`, `h2v2`, `h1v2` triangle
  filters with their bias constants; box replication for other ratios), `jdcolor` YCbCr→RGB (`SCALEBITS` 16,
  `ONE_HALF` rounding), JFIF / Adobe / component-id colour-space rules, CMYK and YCCK (Adobe-inverted,
  `c·k/255` rounded). **Measured divergence from libjpeg-turbo**: at chroma widths ≤ 2 (images 1–4 px wide)
  libjpeg-turbo switches to box replication; the reference keeps the triangle filter with clamped edges, and
  so does rustymetal. Arithmetic coding, lossless / hierarchical and 12-bit JPEG are refused.
- **GIF** first frame: LZW, global / local palette, interlace. The canvas starts black; transparent pixels of
  the frame and pixels with an out-of-range palette index stay black. A frame outside the canvas is
  refused. Pixels outside the frame take the global background colour when its index is non-zero and valid.
  For embedding `video_frames`, two reachable image descriptors select the strict GIF animation decoder.
  It checks the entire GIF87a/89a container and LZW stream before raster allocation. It emits each
  logical screen in file order with transparency, interlacing, and disposal methods 0 through 3.
  The GIF must supply one canvas per frame and fit the encoded-video preparation budget. Delays
  and application loop counts are ignored. [GIF canvas and embedding contract](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2)
- **BMP**: 1/4/8-bit palette, 16/32-bit bit fields (channels widened by bit replication), 24/32-bit; RLE refused.
- **WebP** (phase 2b, **done**): the reference result depends on the machine's `ffmpeg` (its native VP8
  decoder + swscale to rgb24); without ffmpeg the reference itself cannot decode WebP. So rustymetal's WebP is an
  extension, verified against **libwebp 1.6.0** (`dwebp -nodither`, default fancy upsampling; Pillow 13's
  bundled libwebp agrees) rather than against the bottle. `rustymetal::image::webp` (tests: `tests/multimodal/image_webp.rs`, fixtures in `tests/fixtures/images/webp/` with libwebp's hashes; a lossless WebP of `p_rgb.png` is also pinned to the PNG's pixels through the media store):
  - *Container*: RIFF with VP8 or VP8L. A static `VP8X` canvas must match the image dimensions.
    Static WebP drops lossless alpha and skips top-level `ALPH` chunks.
  - *Animated WebP*: `image::info` reads the canvas and frame count from the headers.
    `image::decode` composites frame zero. `image::decode_frames` emits ordered full-canvas RGB8
    images. Frame rectangles must fit the canvas and agree with their bitstream dimensions.
    Frame extraction admits at most 32 frames and 2^25 canvas pixels across all emitted frames.
    Each frame may carry VP8L alpha or a raw or losslessly compressed VP8 `ALPH` plane.
    Per [RFC 9649 §2.7.1](https://www.rfc-editor.org/rfc/rfc9649.html#section-2.7.1),
    the RGBA canvas starts at the `ANIM` BGRA color. Frames either overwrite or use integer
    SrcOver. With source and destination alpha `sa` and `da`, the blend uses
    `ba = sa*255 + da*(255-sa)`, channel `(sc*sa*255 + dc*da*(255-sa) + ba/2) / ba`,
    and alpha `(ba+127) / 255`. Zero source alpha preserves the destination, and opaque source
    or transparent destination takes the source. After emitting RGB8, disposal to background
    restores the frame rectangle before the next frame.
  - *Lossless VP8L*: prefix codes (normal / simple, one-symbol codes cost zero bits, incomplete or
    over-subscribed codes refused), meta prefix groups, LZ77 with the 120 plane-code shortcuts, colour cache,
    predictor (14 modes) / cross-colour / subtract-green / colour-index transforms (1, 2, 4, 8 bit packing).
    Byte-identical to libwebp **and** to the machine's ffmpeg on all 16 lossless fixtures and 280 generated
    files (`cwebp -lossless` with `-z 0..9`, `-exact`, `-near_lossless`, palettes of 2 to 200 colours, alpha).
  - *Lossy VP8*: boolean decoder with libwebp's end-of-data rule (a token partition that runs dry is an error),
    key-frame header, segments, 1/2/4/8 token partitions, intra 16x16 / 4x4 / chroma prediction, DC / AC / WHT
    dequantisation and inverse transforms, simple and complex loop filters (frame-wide in macroblock raster
    order over unfiltered predictions), then libwebp's fancy (triangle) chroma upsampling and its 14-bit BT.601
    YUV to RGB. Byte-identical to libwebp on 18 lossy fixtures and 352 generated files (`cwebp` qualities 5 to
    100, `-nostrong`, `-f 0..100`, sharpness 0..7, 1 to 4 segments, SNS, odd and tiny sizes, 1x1 to 3840x2160)
    plus libvpx-encoded frames with 2 / 4 / 8 token partitions.
  - *Versus ffmpeg*: lossless is identical; lossy is **not**: the decoded YUV planes are identical, but
    swscale's conversion differs (nearest-neighbour chroma on the NEON / table paths for even heights, a
    scaled path for odd heights, all machine dependent), by up to ~100 levels on saturated chroma edges
    (7 to 12 levels on smooth libvpx content). Parity with the bottle on lossy WebP is therefore not claimed.
- **TGA, PSD, HDR, PIC, PNM**: out of scope by decision; detected by magic bytes (TGA by its header fields)
  and refused with `Error::Unsupported` naming the format. Anything else: "unsupported image format".

### Image admission and decode errors

`image::dimensions` reads the declared width and height for planning. Decoding enforces the image
allocation limits. A zero dimension is `Error::Format`. An edge over 65,536 pixels or a pixel count
over `2^25` is `Error::InvalidArgument` before any image-sized allocation. With
`image::decode_with_limit`, the pixel limit is `min(max_pixels, 2^25)`. For WebP, both header
inspection and decoding validate the RIFF chunk bounds and VP8 or VP8L frame header.

PNG inflate output must match the row budget exactly, including one filter byte per row in each
non-empty pass. An output overrun or underrun is `Error::Format`, as are out-of-range PNG and BMP
palette indices. GIF leaves an out-of-range palette pixel black as described above.

The decoder fuzz test mutates 13 fixtures 1,500 times each and checks for panics. A recorded
330,000-mutation run of every fixture under overflow checks also passed.

## 3. Preprocessing (both projectors)

All integer / host work; deterministic on every machine (T0).

1. **Target size** (`calc_size_preserved_ratio`, f32 arithmetic as written):
   align `f = patch_size × n_merge`; `w̄ = max(f, round(w / f) · f)`, `h̄` likewise; if `w̄·h̄ > max_pixels`:
   `β = sqrt(h·w / max_pixels)` (f32), `h̄ = max(f, floor(h/β / f)·f)`; else if `< min_pixels`:
   `β = sqrt(min_pixels / (h·w))`, `h̄ = ceil(h·β / f)·f`. Qwen rounds half-to-even (`nearbyint`, Python
   `round`), Gemma half-away (`std::round`).
   - Qwen (`qwen3vl_merger`): `f = 32`, min 8 tokens (8 192 px), max capped by default to 46×46 = 2116
     merged tokens (2 166 784 px; the model allows 4096). Output grid `(w̄/32) × (h̄/32)` tokens.
   - Gemma 4 (`gemma4v`): `f = 48`, min 70 tokens (161 280 px), max capped to 280 (645 120 px; model
     allows 1120). Output `(w̄/48)·(h̄/48)` tokens.
   - `--image-min-tokens` / `--image-max-tokens` override the token counts (reference semantics).
2. **Resize**: Pillow-compatible separable bicubic (`a = −0.5`, support 2 scaled by the downscale factor),
   weights in f64 then fixed-point 22 fractional bits (`± 0.5` then truncate), horizontal pass then vertical
   pass on RGB8 with clip to [0, 255]; skipped when the size is unchanged. No padding (`PAD_NONE`).
3. **Normalise**: `x = u8 / 255.0f` then `(x − mean) / std` per channel, f32. For Gemma 4, the graph's
   `x · 2 − 1` follows.

## 4. Vision encoders

Shapes in row-major `[tokens, features]`; `P = (w̄/16)·(h̄/16)` patches.

### 4.1 Qwen (`qwen3vl_merger`)

- Patch embedding: dual-kernel `conv(K0, img) + conv(K1, img)` when `v.patch_embd.weight.1` is present (a still
  image feeds both temporal kernels, e.g. Qwen4), or single-kernel `conv(K0, img)` when `v.patch_embd.weight.1`
  is absent (`Qwen3.5` / `SigLIP2` / `v5.1-omni` vision towers). Patches are **reordered into 2×2 merge blocks**
  (block-major: for each merged row `ty`, merged column `tx`, then `dy`, `dx`), `+ patch_bias`.
- Learned positions: the square position table (48×48 on Qwen4; inferred as `sqrt(N)` on general checkpoints)
  resized to `(gw, gh)` patches by bilinear interpolation with aligned corners (`sf = (n−1)/(side−1)`,
  `x = i/sf`, `floor`, clamp, weights `(1−dx)(1−dy)…` in f32), reordered into the same 2×2 block order, added.
  Computed on the host once per grid size (input-independent).
- Pre-LN blocks: `x += o(attn(LN1(x)))`, `x += down(gelu(up(LN2(x))))`; bidirectional full attention over
  all patches, scale `1/sqrt(d_head)`.
  - **GELU selection (GGUF metadata):** `clip.use_silu == true` is refused fail-closed; `clip.use_gelu_erf == true`
    uses the owned `erf` GELU approximation (`nn::activations::gelu_erf_f32`, matching `SigLIP2`/`Qwen3.5`); `clip.use_gelu == false`
    without `clip.use_gelu_erf == true` (QuickGELU) is refused fail-closed; `clip.use_gelu == true` or absent uses
    tanh GELU (`gemma4::gelu_tanh_f32`, preserving Qwen4 `0-ULP` Exact bit-identity).
  - **Exact vs Fast attention schedule boundary:** `ExecMode::Exact` uses materialized `Array::try_attention`
    (`AttnMask::None`), preserving `0-ULP` GPU == CPU bit-identity (including legacy Qwen4 `D=72`). `ExecMode::Fast`
    routes through `Array::try_fast_flash_attention`. Tier-1 prefill can run for
    `D ∈ {64, 72, 128, 256, 512}` with at least 16 query rows, a GPU with
    `simdgroup_f16_f32`, and compatible layouts. The online-softmax Tier-2
    fallback has GPU profile label `t1_flash_attn_t2_fallback`.
    [D = 72 schedule](fp-contract/attention.md#fast-flash-prefill-at-d--72)
- Vision RoPE (`GGML_ROPE_TYPE_VISION`, θ = 10 000, `n_dims = d_head / 2`): NeoX pairing `(i, i + d_head/2)` over
  the whole head; pair `j < d_head/4` rotates by `y · θ^(−2j / (d_head/2))`, pair `j ≥ d_head/4` by
  `x · θ^(−2(j − d_head/4) / (d_head/2))`, where `(y, x)` are the patch row / column in the block order above.
  In rustymetal this is the ordinary `rope` rotation with host cos/sin tables built per patch.
- `post_ln`; view `[P/4, 4·n_embd]` (the 4 patches of a block concatenated); `mm.0` + b, GELU, `mm.2` + b →
  `[P/4, projection_dim]` (with `mm.0.out == mm.2.in` checked at load). Merged-token order is row-major over the
  `(gw/2) × (gh/2)` grid.

**Status (Qwen): done** — `rustymetal::vision::VisionModel` (`crates/rustymetal/src/vision/`). Tests
(`tests/multimodal/vision_encoder.rs`, `tests/multimodal/vision_preprocess.rs`): GPU == CPU 0 ULP under `ExecMode::Exact` on
synthetic BF16 and Q8_0 mmproj files and on the real file (`#[ignore]`d, `RUSTYMETAL_QWEN_MMPROJ`); an
independent f64 forward written from this section agrees to 7e-8 relative RMS (swapping the RoPE axes,
the 2×2 order, the merger layout or the position interpolation each fail it by 2.6e-2 or more); token grids
equal the reference's for 13 image sizes (1×1 to 4000×3000, extreme aspect ratios); the resampler equals
Pillow byte for byte.

Parity with the reference (Metal, 1.2.0 bottle) on the real Qwen4 mmproj, 2048-d rows:

| image | tokens | rel. RMS diff | max abs diff (max abs value) | min per-token cosine |
|---|---|---|---|---|
| 67×45 synthetic | 4×3 | 0.67 % | 0.0053 (0.60) | 0.99996 |
| 800×450 photo | 25×14 | 1.13 % | 0.018 (0.98) | 0.9953 |
| 1920×1080 photo | 60×34 | 0.87 % | 0.076 (3.05) | 0.9952 |
| 640×488 photo | 20×15 | 8.8 % | 0.48 (0.92) | 0.648 |

The last row is the reference's own instability: on that image its Metal and CPU backends differ by the same
8.8 % (min cosine 0.642) on the same few high-norm tokens; rustymetal is closer to the reference's CPU result
(3.8 %). The reference's GPU-vs-CPU spread is the tolerance class (≈ 1 % typical). Encode time (M3 Ultra,
1920×1080 → 8160 patches): rustymetal 3.0 s, reference 1.5 s; `ExecMode::Fast` is not faster yet (head dim 72
has no T1 flash-attention kernel) — a known gap.

### 4.2 Gemma 4 (`gemma4v`)

- `x = 2·pixel − 1`; 16×16 conv (no bias) → `[P, 1152]` raster order; add `tbl_x[col] + tbl_y[row]`.
- 27 blocks, RMSNorm everywhere: `h = RMS(x)·ln1`; q, k, v; `q = RMS_head(q)·q_norm`, `k = RMS_head(k)·k_norm`,
  `v = RMS_head(v)` (no weight); 2D NeoX RoPE θ = 100 on each half of the head (dims `[0,36)` by column,
  `[36,72)` by row, each NeoX-paired within its half); attention with scale 1; `o`; `RMS(·)·attn_post_norm`;
  residual; `RMS(x)·ln2`; `down(gelu(gate h) · up h)`; `RMS(·)·ffn_post_norm`; residual.
- Pooler: 3×3 average pool over the `(gw, gh)` grid, `× sqrt(1152)`, `(x − std_bias)·std_scale`, RMSNorm
  (no weight), `mm.input_projection` → `[gw·gh/9, 2816]`.

**Status (Gemma 4): done** — same tests pattern; parity with the reference (Metal) on the real file:

| image | tokens | rel. RMS diff | min per-token cosine | reference GPU vs its CPU |
|---|---|---|---|---|
| 67×45 synthetic | 11×7 | 0.75 % | 0.99987 | 0.68 % |
| 1920×1080 photo | 22×12 | 2.8 % | 0.988 | — |
| 800×450 photo | 17×9 | 3.3 % | 0.960 | — |
| 640×488 photo | 13×10 | 6.5 % | 0.933 | 3.35 % (min cos 0.975) |

As for Qwen, the large differences sit on a few high-norm tokens (most tokens agree to cosine ≥ 0.999); on the
640×488 image rustymetal is 5.3 % from the reference's CPU result and the reference's own backends differ by 3.35 %.
Rounding the K/V to f16 (the reference's flash-attention path) or keeping matmul inputs in f32 does not narrow it.

### 4.3 Muse Glimmer 1.5 (`muse-glimmer-1.5`)

`Muse-Glimmer-1.5-30B-INT4` `mmproj` (810 tensors: F32 norms / patch kernels / positions, Q4_1 and Q8_0 ViT
matrices, BF16 adapter), 1.9 B parameters, projection 6656. Preprocessing: Pillow-exact **Lanczos** (byte for byte against Pillow 13.0.0)
(support 3) resize to the grid below (a stretch, no padding), `(u8 / 255 - 0.5) / 0.5`. Grid: cells of
`f = 14 x 2 = 28` px, aspect-preserving size in cells (`get_aspect_ratio_preserving_size`: scaled down by
`sqrt(max_tokens / ratio)` past `max_tokens`, default 32 x 32 = 1024, `--image-max-tokens` up to 4096), then the floor / ceil
pair whose aspect ratio is closest to the image's (ties: more cells), at most `max_tokens`; 800 x 500 gives 29 x 18.

Encoder (`vision/glimmer.rs`), tokens in raster order of 14 x 14 patches:

- `x = conv(patch_embd.weight, p) + conv(patch_embd.weight.1, p)` (the two temporal kernels on the same still
  frame; no bias), `+` the learned 32 x 32 table resized bilinearly with **pixel centres** (`(i + 0.5) / s - 0.5`, edges
  clamped; Qwen's is aligned-corner), then `pre_ln`.
- Tokens are grouped into 32 x 32-patch windows (raster of windows, raster inside); layers 3, 7, ... and the last
  attend over the whole image, the others inside their window. 50 pre-LN blocks, 16 heads of 96, separate
  q / k / v / out with biases, `1/sqrt(96)`; **interleaved-pair RoPE** (theta 10000) with 48 dims by 1-based column
  then 48 by row (each half pairs `(2i, 2i + 1)`; a constant offset of the positions changes nothing);
  FFN `up -> GELU(erf) -> down`; LayerNorm eps 1e-5; `post_ln`.
- Back to raster order, 2 x 2 pixel shuffle with the block's four patches (row-major) **channel-outer**
  (`out[c * 4 + s]`, 6144 wide), then `mm.0` (6144 -> 4096), GELU, `mm.1` (4096 -> 4096), GELU, `mm.2`
  (4096 -> 6656), no biases. `erf` is the 1.5e-7 rational approximation the reference's Metal kernel uses.
- Muse text rows pass the parameterless embedding RMSNorm; image rows enter before it, as in the reference
  graph. Positions stay 1-D (`p0 + i`); images decode causally.

Prompt: the chat template neutralises `<|` in message text, so an image is a random per-process marker
(`<__media_` + 128 bits + `__>`, `vision::media_marker`; unguessable, like the reference server's) through the template and
becomes `<|image_start|>` + `<|patch|>` (expanded to the image's token ids) + `<|image_end|>` after rendering
(`vision::expand_media_marker`, also applied on the `generate` paths that skip the template: `--raw`, `--no-jinja`, the
built-in Muse layout). Text that looks like a marker, `<__media__>` included, stays text. `--image-min-tokens` above 1 is
refused (the sizing rule has no minimum); an image whose aspect ratio cannot fit `--image-max-tokens` (a 60000 x 28 strip
at 1024) is refused with the cap in the message. Video (`<|vid_start|>`, two-frame patches, 2 x 2 pooling) is not supported.

**Status: done (images).** Tests: `tests/multimodal/vision_glimmer.rs` (GPU == CPU 0 ULP on F32 and Q8_0 synthetic files; an
independent f64 forward in raster order with window ids agrees to 5e-7 relative RMS, and split-half RoPE,
swapped axes, no windows, aligned-corner positions and a spatial-outer shuffle each fail it; token grids),
`tests/models_misc/muse_glimmer.rs` (image rows replace embedding rows), `tests/tools_and_templates/muse15_template.rs` (marker expansion, on a synthetic template; the real one is checked locally, see [FP_CONTRACT_MUSE_GLIMMER.md](FP_CONTRACT_MUSE_GLIMMER.md)).
End to end against llama.cpp master (2026-12-19, Metal) on the real `Muse-Glimmer-1.5-30B-INT4-Q4_K` + mmproj,
a Golden Gate photo at three sizes (800x500, 300x200, 1600x400), `reasoning_effort: low`, first answer token
(`Golden`, after ` to=user<|message|>`): prompt token counts identical (695 / 250 / 971), first-token KL
(top 20, reference vs rustymetal Fast) 2e-5 on all three, same top-1 and 10 of 10 top-10; greedy descriptions agree in
content and diverge in wording after 24 to 300 characters (near ties).
A 3840 x 2160 photo at `--image-max-tokens 4096` (4096 image tokens, 16 384 patches, flash attention): 31 s cold
request (about 11 s of it decode + encode), 1 s when the image repeats; peak footprint 23.8 GB (15.0 GB resident).

## 5. How the embeddings enter the LLM

**Status: done for both models** (model side; end-to-end numbers in §8). Media token ids
(`vision::media`, §5.4) carry images through the token stream; `KvCache::mm_pos`
holds `(t, h, w)` rows once an image entered a cache (cloned with prefix snapshots; refused by disk
persistence and context shift). Tests: `tests/multimodal/qwen4_vision.rs`, `tests/gemma4/vision.rs` (a 1-token image of a
vocabulary row equals the text token; GPU == CPU 0 ULP; chunked == one-shot with the chunk boundary inside / at
the image; prefill + decode == one prefill; batched == single decode; Gemma 4 non-causality with a mutation
check), `qwen4::mm` unit tests (the position rule, the IMRoPE axis cycle).

### 5.1 Prompt construction (server)

- OpenAI `content` parts `{"type":"image_url","image_url":{"url":...}}`: `data:image/...;base64,` URIs,
  bare base64, `http(s)://` (reference downloads public hosts only, 10 MB / 10 s) and `file://` (only with
  `--media-path`). rustymetal: data URIs and bare base64; **`file://` and remote URLs are
  refused** (`file:// image URLs are not supported: send the image as a data: URI`; no TLS without crates; documented divergence).
- Each image part becomes a media marker text; a message with media is flattened to one string, parts
  joined by `\n` except next to a marker; the chat template renders that string. The marker is then split
  out of the rendered prompt and replaced by `img_beg` + the image tokens + `img_end`:
  Qwen `<|vision_start|>` (248053) … `<|vision_end|>` (248054); Gemma 4 `<|image>` (255999) … `<image|>` (258882).
- Router mode (`-m ALIAS=PATH,mmproj=PATH`, or `mmproj` in a `--models-config` entry): each routed model
  attaches and header-validates its own projector with the model (materializing projector weights on first
  encode and dropping them when unloaded); a sibling without one answers as below.
- No mmproj loaded: the request fails with "image input is not supported - hint: if this is unexpected,
  you may need to provide the mmproj" (the reference's text), HTTP 400.
- Anthropic `{"type":"image","source":{"type":"base64","media_type":...,"data":...}}` and Ollama
  `"images": [base64...]` map onto the same path.

### 5.2 Qwen4 (`qwen4exp`): IMRoPE positions, PLE

- `qwen4exp` uses **interleaved M-RoPE** (`LLAMA_ROPE_TYPE_IMROPE`), sections `[11, 11, 10, 0]` over the 64
  rotary dims (32 pairs). Pair `s` takes its position from section `t` if `s % 3 == 0 && s < 33`, `h` if
  `s % 3 == 1 && s < 33`, `w` if `s % 3 == 2 && s < 30`, else `e` (never reached here). Text tokens carry
  `(p, p, p, 0)`, which is exactly the 1-D table rustymetal uses today — text-only prompts are unchanged, bit
  for bit.
- An image of `nx × ny` merged tokens starting at position `p0` gives token `i` the positions
  `t = p0`, `h = p0 + i / nx`, `w = p0 + i % nx`, and the image advances the position counter by
  `max(nx, ny)` (not by its token count). So after an image, **RoPE position ≠ KV index**: rustymetal keeps a
  per-sequence `pos_delta` (sum over images of `max(nx,ny) − nx·ny`) and builds cos/sin tables per token from
  `(t, h, w)` (`reference::rope` gains a per-pair-position table builder; same `sin_cos_f64(pos · inv_j)`
  per entry, so text rows stay bit-identical). The causal mask stays on KV indices.
- QSA (the lightning-indexer sparse attention) pools keys in blocks of 4 and ropes each pooled key at the
  **M-RoPE position of the block's first member**; rustymetal's strided pool tables become per-block position
  lookups through the same builder.
- PLE (per-layer n-gram hash embeddings): an image position hashes as token `ple.image_token_id` = 248056
  (`<|image_pad|>`), both as the current token and as a predecessor in later windows. rustymetal feeds image
  positions with token id 248056 in the token stream, so the existing PLE path is right without change.
- Causal attention throughout (no bidirectional image block for this model).

### 5.3 Gemma 4

- Positions stay 1-D (`p0 + i`, the image advances by its token count).
- Text rows are scaled by `sqrt(n_embd)` at the input; **image rows are not** (the projector output is
  already in model scale).
- For the 26B-A4B (`mmproj n_embd` 2816, i.e. not E2B/E4B) the image block is decoded **non-causally**: every
  image token attends to all tokens of its own image (and everything before), still causal across the rest.
  rustymetal: a mask variant "causal except bidirectional inside `[a, b)`" for the image span; the image span
  must be prefilled in one chunk.
- No PLE on this model (`embedding_length_per_layer_input = 0`).

### 5.3b Mistral Small 4 & NemoChonk (`pixtral`)

Encoder (`vision/pixtral.rs`): a bias-free RMSNorm ViT (14-pixel patch convolution, `v.pre_ln`, SwiGLU
blocks, 16 heads of 64; requires positive `head_dim % 4 == 0`) with 2-D RoPE over adjacent feature pairs
(first `head_dim / 4` pairs rotate by the patch row, the last `head_dim / 4` by the column, shifted by
`theta^(-2/head_dim)`; the file stores `attn_q` / `attn_k` permuted for it), then the projector: RMSNorm
(`mm.input_norm`), 2x2 `unfold` (channel-major) + `mm.patch_merger`, `mm.1` (optional paired bias), tanh
GELU, `mm.2` (optional paired bias; providing only one of `mm.1.bias`/`mm.2.bias` or a mismatched bias
shape fails closed with `Error::Format`). After every row of merged tokens except the last the
`v.token_embd.img_break` row (shape `[projection_dim]`) follows, so an image is `rows * cols + rows - 1`
media tokens (`VisionConfig::tokens_for`). Resize: bilinear, edges multiples of 28, 8..1024 merged
patches (`--image-min-tokens` / `--image-max-tokens` count the patches, not the break rows: a capped
image has `rows - 1` more tokens). An `ImageEmbedding` is `nx = tokens, ny = 1`.
`clip.vision.rope_theta` is read when present (default 10000). Prompt: `[IMG]` x tokens then `[IMG_END]`
(no start token). On Mistral Small 4 (`mistral4`), the rows replace the embedding in the MLA forward
(positions stay 1-D). On NemoChonk (`nemochonk`), `vision::attach` first runs `validate_nemochonk_mmproj`
to enforce adjacent-pair (`traditional = true`) 2-D rotary metadata (`head_dim % 4 == 0`,
`clip.vision.rope.dimension_count == head_dim` when present, normal/interleaved `rope_type`, no NeoX
half-split flags; mismatch fails closed with `"mmproj: pixtral rotary pair layout mismatch for nemochonk"`),
validates `v.token_embd.img_break` and paired biases, and splices embeddings via `qwen4::mm::embed` in
`nemochonk::forward` (`qwen4::mm::model_tokens` in `nemochonk::mtp`; [FP_CONTRACT_NEMOCHONK.md](FP_CONTRACT_NEMOCHONK.md) §8).
Checked against transformers on a tiny random tower (`tests/multimodal/pixtral_vision.rs`, f32 round-off,
GPU == CPU) and on NemoChonk (`tests/nemochonk/vision_offload_rewind.rs`, `0-ULP` GPU == CPU in Exact).

### 5.3c Llama 4 (`llama4`)

Encoder (`vision/llama4.rs`, [FP_CONTRACT_LLAMA4.md](FP_CONTRACT_LLAMA4.md) §3): tiled square-canvas ViT
(`clip.vision.image_size`, default 336; `clip.vision.projector.scale_factor`, default 2;
`clip.vision.image_max_tiles`, default 16). Canvas selection picks the smallest fitting scale `>= 1`
(or largest `< 1` when shrinking; ties prefer fewer tiles), bilinearly resizes without upscaling past
`max(orig, tile_side)`, and zero-pads on the right and bottom; multi-tile images also compute a bilinear
square thumbnail of the original image. Each tile runs patch projection + trailing `v.class_embd` +
learned `v.position_embd.weight` + optional `v.pre_ln`, pre-LN bidirectional ViT blocks with adjacent-pair
2-D RoPE (first `head_dim / 4` pairs by `X + 1`, second by `Y + 1`, CLS at `0`) and erf GELU (`clip.use_silu = true`
and QuickGELU `clip.use_gelu = false` without `clip.use_gelu_erf = true` are refused), optional `v.post_ln`,
pixel shuffle `(output_y, output_x, inner_y, inner_x, channel)`, and bias-free `mm.model.mlp.1 -> erf GELU -> mm.model.mlp.2 -> erf GELU -> mm.model.fc` emitting F32.

Host attachment caches F32 embeddings for `<|tile_x_separator|>`, `<|tile_y_separator|>`, and `<|image|>`
once from the language model (`tpt + 1` tokens for one tile, `(tiles + 1) * (tpt + 1)` for multiple tiles;
`ImageEmbedding` uses `nx = tokens, ny = 1`). `--image-min-tokens` is refused; `--image-max-tokens`
must be at least `tpt + 1` and caps the tile budget. Prompt rendering uses the per-process random
`vision::media_marker()` and disarms literal vision markers/separators with U+200B before expanding to
`<|image_start|><|patch|><|image_end|>`. Spliced rows advance 1-D positions in the `llama4` forward;
batched multimodal forward (`b > 1`) is refused, and Fast attention falls back to T2 at head dimension 88.
Tested on synthetic F32/BF16/Q8_0 fixtures (GPU == CPU 0 ULP, chunked == one-shot prefill, independent F64
oracle with mutations, and header/sizing/host refusals: `tests/multimodal/llama4_vision.rs`,
`tests/multimodal/llama4_vision_oracle.rs`).

### 5.4 Prompt / prefix cache, persistence and request limits

The reference keys cached image chunks by the SHA-256 of the file bytes. rustymetal's caches key on token ids, so
an image of `n` tokens becomes `n` *media ids* (bit 31, outside every vocabulary): a start id
`bit31 | bit30 | handle` and then `bit31 | k` for `k = 1 .. n-1`. The handle comes from a per-run table
SHA-256 → handle (30 bits, never reused within a run): the same image gets the same ids and reuses its KV in
the same place. The table is bounded (`MAX_REMEMBERED_IMAGES` = 4096 contents, ~100 B each, least recently
used first, never a content with a held projector entry); an image seen again after its key was forgotten gets
a new handle, which costs only its KV reuse; two different images differ at their start id, so they never share a
prefix past it. The model sees the placeholder id (PLE) and the projector rows.

- **Not persisted.** Handles are per run (after a restart another image could get the same ids), so a KV
  state whose tokens hold media ids is never written (`--slot-save-path` saves and `--cache-disk` spills are
  refused / skipped) and a state file holding them is not loaded. Content-hash-derived ids were rejected: 30
  hash bits collide by the birthday bound (≈ 1 % after ~4,600 distinct images), and a collision means one
  image's KV answering for another.
- **Whole images.** An image is always inside one forward call: prefill chunks and prefix snapshots (radix
  anchors) end before or after an image, never inside (a later call would lack its start id; Gemma 4 also
  needs the whole block for non-causal attention). A chunk holding an image may exceed `--prefill-chunk`.
- **Rewinds.** `KvCache::mm_pos` is cut to the cache length on every rewind and forgotten when only text rows
  remain, so a cache rewound before its first image is a text cache again.
- **Request limits.** At most 16 images per request (`serve::media::MAX_IMAGES_PER_REQUEST`); their token
  counts are read from the file headers and checked against the context size before any pixel is decoded;
  each image is decoded and resized one at a time and only its projector-size copy is kept until it is
  encoded (≤ 6.5 MiB for Qwen at the default budget).
- **Speculative draft models** (`--draft-model`) have no projector: they see the target's placeholder token at
  image rows when their vocabulary holds it, else token 0; draft failures follow the serve draft-model policy
  ([SERVE_REFERENCE.md](SERVE_REFERENCE.md#speculative-decoding)): they cost speculation only, and the
  output stays exact.
- **Pre-sized images.** A prepared image is stored at its planned size and encoded at exactly that grid: the
  sizing rule is not idempotent at the max-pixels clamp (Gemma 4, 20000×60: 305 tokens, re-sized 292), so it
  is never applied twice.
- **M-RoPE sections** are checked when image input is attached (`--mmproj`), not at model load: sections that
  leave rotary pairs without a t / h / w axis (Qwen3-VL-style layouts) still load for text.
- **Lazy projector materialization, residency policies & idle eviction.** `vision::attach`,
  `vision::load_store_for_encoder`, and `audio::attach*` validate projector metadata and tensor
  shapes/dtypes/bounds across single or split shards from unmapped GGUF headers
  (`gguf::read_split_tensor_header` + `vision::weights::HeaderWeights`), sum each modality's materialized
  logical tensor bytes (including dense `F32` widening, quantized tensor byte sizes, and generated `F32`
  tensors) for `MediaStore::vision_projector_bytes()` and `MediaStore::projector_reservation(residency)`,
  capture Llama 4 host separator rows once from the host embedding table, and keep `MediaStore` planning and
  preparation (`plan`, `prepare`, `plan_audio`, `prepare_audio`) weight-free. Projector weights map and
  materialize on the first encode (`ensure`, `encode_image`, `ensure_audio`, `encode_audio_pcm`,
  `encode_audio_mel`) via retryable single-flight `LazySlot` loading (`vision/lazy.rs`). After eager reload
  and reapplying any vision token limits succeed, materialization checks the compared `VisionConfig` (with
  `mean`/`std` compared by `f32::to_bits`) or `AudioConfig` plus positional row count (`enc.position_rows()`)
  and fails closed without marking the slot loaded on a mismatch (`"mmproj: vision configuration changed after
  attach"` / `"mmproj: audio configuration changed after attach"`; metadata outside those compared fields,
  such as a valid `clip.use_gelu_erf` change, is not checked by that guard). Standalone `serve` (causal and
  bidirectional encoder) exposes `--vision-residency lazy|lazy-unreserved|eager` (default `lazy`;
  `VisionResidency`) and `--vision-idle-ttl SECONDS` (default `0`, disabled; `eager` requires `0`): `lazy`
  and `eager` reserve the vision projector bytes plus `256 MiB` at startup (`eager` loads immediately);
  `lazy-unreserved` omits the vision startup reservation (preserving any audio reservation) and checks live
  headroom (`vision_projector_bytes() + budget_bytes()`) immediately before opening projector weights, failing
  closed with `Error::ResourceExhausted` (HTTP `503` `vision_projector_oom`) before opening the file. Prepared
  and in-flight image requests hold a `VisionRequestLease` until `ensure` finishes; with `--vision-idle-ttl > 0`,
  `MediaStore::evict_idle_encoders` unloads an idle projector after `ttl`, drops unheld cached media rows
  while keeping the handle table intact for KV prefix reuse across reloads, and calls `alloc::clear_cache()`.
  Residency is observable via `MediaStore::{is_vision_loaded, vision_resident_bytes, vision_residency,
  is_audio_loaded, audio_resident_bytes}` (`VisionResidencySnapshot`), `GET /props`, and `GET /metrics`.
  Direct `VisionModel::load` / `AudioModel::load` remain eager (bare `VisionModel::load` lacks Llama 4 host
  separator rows captured at `vision::attach`).

## 6. FP contract (T2 vs T1)

- Decoding, resizing, normalising, position tables (pos-embed bilinear, RoPE tables): host code, T0 on every
  machine, tested against the reference's own outputs (bit-exact pixels, see §2).
- Vision encoder: composed only of existing T2 primitives (dense BF16/F32 matmul, `layer_norm`, `rms_norm`,
  `rope` with host tables, bidirectional `attention`, owned `gelu_tanh_f32`, elementwise ops, reshape/
  transpose/concat). Under `ExecMode::Exact` the encoder is **GPU == CPU, 0 ULP** (a test pins it on small
  synthetic mmproj files and on real ones at a small image). Under `ExecMode::Fast` (serve/generate default)
  it uses the T1 matmul / flash attention paths; deterministic per chip/OS (T0) only.
- Parity with the reference is a tolerance, not a contract: the reference itself differs GPU vs CPU by
  **0.68 % relative RMS (max abs 0.18 on |x| ≤ 18.8)** on the Gemma 4 projector for a 67×45 image (77 tokens).
  Phase 3/5 report rustymetal vs reference (Metal) as max abs / relative RMS and hold the T1 path within a
  stated bound of the same order.
- LLM side: image rows enter as embeddings (dtype of the model's embedding rows); the M-RoPE table builder is
  a host T0 function; everything after is the existing T2 / T1 model path.

## 7. What rustymetal needs (plan)

| phase | work |
|---|---|
| 2 | **done** (incl. WebP, 2b): `rustymetal::image`: PNG, JPEG (libjpeg-turbo arithmetic), GIF, BMP, WebP (libwebp), magic-byte refusal of TGA/PSD/HDR/PIC/PNM; fixtures + expected-pixel hashes from the bottle; fuzz test. |
| 3 | **done** (Qwen): `rustymetal::vision`: mmproj GGUF loader (`clip.*` keys, both projector types), preprocessing, Qwen encoder; GPU == CPU test; parity vs the bottle's embeddings (harness dump). |
| 4 | **done** (e2e: §8) Qwen4 integration: multimodal prompt type (tokens + image spans), M-RoPE tables + `pos_delta` in the KV cache, QSA pool positions, `generate --image`, `serve --mmproj` with OpenAI / Anthropic / Ollama image parts, cache keys, refusals; end-to-end vs `llama-mtmd-cli` at temperature 0. |
| 5 | **done** (e2e: §8) Gemma 4 encoder, non-causal image block, unscaled image rows; same checks. |

The embedding interfaces (`embed --video-frames` and HTTP `/v1/embeddings` `video_frames`)
accept ordered still image frames, animated WebP files, a bounded single-stream
baseline Motion JPEG AVI 1.0 clip, a GIF animation, or an APNG animation.
In HTTP `video_frames`, GIF animation uses `data:image/gif;base64,...` and APNG
animation uses `data:image/png;base64,...` or `data:image/apng;base64,...`.
Either animation occupies the entire part.
Non-embedding HTTP routes refuse encoded video inputs.
See [embedding formats](SERVE_REFERENCE.md#multimodal-embeddings)
and the [FP contract](FP_CONTRACT_AUDIO_MULTIMODAL.md#3-multimodal-inputs_embeds-splicing--post-splice-readout-tier-t2).
Vision uses local files or inline data. The `qwen2.5o` WAV tower can share the same media store on compatible hosts. See [chat image and audio input](SERVE_REFERENCE.md#image-and-audio-input---mmproj) and [multimodal embeddings](SERVE_REFERENCE.md#multimodal-embeddings).
`--image-min-tokens` and `--image-max-tokens` are available in `serve`, `generate`, and `embed`
with a vision `--mmproj` (refused with audio-only `--mmproj`). The router configures them per model.

## 8. End to end (M3 Ultra, 2026-12-18)

The reference side is a harness on the 1.2.0 bottle's `libmtmd` / `libllama` (prompt text with the media
marker → `mtmd_tokenize` → `mtmd_helper_eval_chunks`, greedy); the rustymetal side renders the same text with the
projector's placeholder, under the serve/generate default `ExecMode::Fast` (`--exact` / `--t2` select T2; there is no `--exec` flag). Token sequences are identical (image positions included: the reference's
`n_past` after the 640×488 image is 47 = 4 + max(20, 15) + 23, the same as `KvCache::mm_next_pos`).

| model, prompt | first-token KL(ref ‖ rustymetal) | top-1 / top-10 overlap | greedy answer |
|---|---|---|---|
| Qwen4-35B Q6_K, newspaper (640×488): "main headline?" | 0.17 (0.055 with the reference's own image rows) | same / 6 | "…is "Men Walk on Moon."" — reference continues "; Astronauts Land on Planet, …"; with the reference's image rows the whole answer is identical |
| Qwen4-35B, Golden Gate (800×450): "describe" | 0.017 | same / 10 | first 17 words identical |
| Qwen4-35B, text only ("capital of France") | 0.0014 | same / 8 | identical |
| Gemma 4 26B-A4B Q4_0, newspaper | 0.0000 | same / 10 | "…is "MEN WALK ON MOON."" (reference: "this newspaper" vs "the newspaper") |
| Gemma 4 26B, Golden Gate | 0.0002 | same / 10 | first 6 words identical |
| Gemma 4 26B, text only | 0.0000 | same / 10 | identical |

On the Qwen newspaper prompt the image rows themselves differ by 8.8 % rel. RMS on a few unstable tokens (§4.1);
feeding rustymetal the reference's image rows leaves KL 0.055. Checks that the remainder is numerical, not a position
error: swapping the h / w M-RoPE axes raises it to 0.21, placing all image rows on the t axis to 0.15, and
`ExecMode::Exact` gives 0.058.

Server (`serve --mmproj`, Qwen4, 2 slots, ctx 8192): OpenAI, Anthropic and Ollama requests with the newspaper image
all answer "Men Walk On Moon"; the second request with the same image reuses 339 of 340 prompt tokens (any API);
a different image shares only the 13-token template prefix; a remote URL is refused. Resident: 22.5 GB RSS,
34 GB physical footprint (the 20 GiB PLE table stays a file-backed lookup), the same class as the reference
server's ~30 GB.

Times: image encode (projector) 0.25–0.8 s for 300–350 Qwen tokens (reference: 0.41 s encode + 0.27 s decode of
the image batch); 1920×1080 → 2040 tokens: 3.0 s (reference 1.5 s). A first request in a fresh process also pays
Metal pipeline compilation (the server warms up text pipelines only). Gemma 4: warm prefill of the 160-token image
prompt 0.18 s.
