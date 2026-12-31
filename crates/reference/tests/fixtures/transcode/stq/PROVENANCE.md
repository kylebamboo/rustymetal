# Sushi STQ Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream oracle:** `beamivalice/sushi` commit `0a692570748786dbfa4b176230b47bda1916ab97` (MIT)
  - Codebook tables & canonical digest: `src/trellis_spec.zig`
  - Bit-ring unpack, codeword decode, `TENSOR_CORE_PERM`, ordered F32 `H128`: `src/trellis/sources/expert_trellis.zig`
  - Dense/strip reconstruction & folded scale order: `src/trellis/linear.zig`
  - `Pack`/`PairMajor` layout: `src/trellis/layout.zig`
  - Standalone CLI dequantizer: `src/bento/codecs/stq_tensor.zig`
- **Toolchain:** Zig `0.17.1` (`zig build bento -Doptimize=ReleaseSafe` for stock `bento` binary; `zig run -O ReleaseSafe` against unmodified upstream `trellis_spec.zig` + `expert_trellis.zig` for exhaustive `2^W` state captures).
- **Verbatim stock `bento dequant` capture invocations:**
  ```sh
  bento dequant --in stq-killer.safetensors --out stq-killer-f32.safetensors --dtype f32
  bento dequant --in stq-killer.safetensors --out stq-killer-f16.safetensors --dtype f16
  ```
- **Synthetic input PRNG:** Deterministic `SplitMix64` (`state += 0x9e3779b97f4a7c15`, shift-mul constants `0xbf58476d1ce4e5b9`, `0x94d049bb133111eb`) generating LE `U16` trellis payloads and LE `F16` `.suh`/`.svh` scale vectors (leading 12 special lanes `[0x3c00, 0xbc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3800, 0xb800, 0x4200, 0xc000]` covering `±1`, `±0`, min/max subnormals, min normal, and negative/positive normals, followed by seeded normal F16 values).
- **Orientation normalization:** All frozen `.f32.bin` files store little-endian `f32` bits in logical row-major `[out, in]` order (`[E, out, in]` for 3-D expert banks). For tensors with `transposed == false`, stock `bento dequant` writes `[in, out]`, which is transposed once (bit-exact `u32` transpose preserving `-0.0`) before freezing.
- **Hash definition:** 64-bit FNV-1a (`offset = 0xcbf29ce484222325`, `prime = 0x00000100000001b3`) over raw LE bytes; SHA-256 reported below for file integrity.

## Verified Stock `bento dequant` Arithmetic Witnesses (`SPEC1 w15 n16`, tile `(0,0)` final LE halfword `= 1`)

- Unit scales (`suh = svh = 0x3c00`): F32 `[0, 0] == 0x3c8b87ff` (F32 FWHT butterfly diverges to `0x3c8b8800`).
- Folded scale order (`suh = 0x3c01`, `svh = 0x3e00`): F32 `[0, 0] == 0x3cd18051` (reassociated `(v * suh) * svh` diverges to `0x3cd18052`).
- Subnormal scale (`suh = 0x0001`, `svh = 0x5400 = 64.0`): `--dtype f16` `[0, 0] == 0x0001`, `[0, 1] == 0x8001`.
- Signed zero (`suh = 0x8000`, `svh = 0x3c00`): F32 `[0, 2] == 0x80000000` (`-0.0`).
- Max finite scales (`suh = svh = 0x7bff`): F32 `[0, 0] == 0x4c8b651f` (finite F32; F16 narrowing refuses overflow).

## Frozen Stock `bento dequant --dtype f32` Golden Captures

| File | Table / Window / `n` | Order / `transposed` / Shape | Seeds (`t, u, v`) | Bytes | FNV-1a-64 | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `golden_spec1_w15_pack_t.f32.bin` | `spec1-w15` / W15 / `n=16` | `pack` / `true` / `[140, 200]` (`pad [256, 256]`) | `0x1001, 0x1002, 0x1003` | `112,000` | `0xf6eefe881afc1392` | `b593b40fa9b225fe25e980d14ea23a73fa8ca9fcfe6564fa1de756855d35f1dd` |
| `golden_spec1_w16_pm_nt.f32.bin` | `spec1-w16` / W16 / `n=38` | `pair_major` / `false` / `[200, 140]` -> `[140, 200]` (`pad [256, 256]`) | `0x2001, 0x2002, 0x2003` | `112,000` | `0x252a50da8ee016d4` | `8c74fc1b4181bf5378b3c9966407e02627300b264d3a205605327abb221be11f` |
| `golden_pair1_v1_pm_2e.f32.bin` | `pair1-w16-v1` / W16 / `n=48` | `pair_major` / `true` / `[2, 128, 128]` | `0x3001, 0x3002, 0x3003` | `131,072` | `0x26df0abe737b98a1` | `10971e08f56f34f9d0630a1b85357d3ad0f9f85ba9fb05c25823dcf80a01ec0d` |
| `golden_pair1_v3_pm_n48.f32.bin` | `pair1-w18-v3` / W18 / `n=48` | `pair_major` / `true` / `[128, 128]` | `0x4001, 0x4002, 0x4003` | `65,536` | `0x8e3bf9611f7ed006` | `bd196ae79830ebb923845883fdad8825f6ea5bb6b08c216361c491188d3ef877` |
| `golden_pair1_v2_w18_n48.f32.bin` | `pair1-v2` / W18 / `n=48` | `pack` / `false` / `[128, 128]` (same bytes as `v3`, diverges) | `0x4001, 0x4002, 0x4003` | `65,536` | `0x2de058c9ad6afda7` | `557cbd3873470d28edf686757161e72041498c3608327c32d3a49c93d801cdf6` |
| `golden_pair1_v2_w16_n22.f32.bin` | `pair1-v2` / W16 / `n=22` | `pair_major` / `true` / `[128, 128]` | `0x5001, 0x5002, 0x5003` | `65,536` | `0xf64bb1cf3461773e` | `3c9bb81c9cf5b5354b89e05a34fea70265c24b1e4d0ae2a10db468a26982c45a` |

## Frozen Exhaustive `2^W` Codebook State Digests (`exhaustive_state_digests.bin`)

- **Bytes:** `4,680` (`195` fixed `24`-byte LE records: `[table_id: u8, eff_w: u8, n: u8, 0u8, s0..s3: [u16; 4], 0u32, fnv1a64: u64]`).
- **Coverage:** All `2^W` ascending states for every admitted `(table, effective_window, n)` row across all 5 tables, including both `W16` and `W18` for `pair1-v2` at `n = 44, 46` (`57 + 57 + 21 + 25 + 16 + 19 = 195` exhaustive sweeps, streaming even then odd LE `u16` halves for `PAIR1` plus 4 direct raw-bit control samples per row).
- **SHA-256:** `123ea077155de7dea4e57911c99b50f2d7ab50da6ba251211b530b01a4d2079b`.
