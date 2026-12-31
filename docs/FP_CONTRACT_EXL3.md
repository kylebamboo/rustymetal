# FP Contract — EXL3 Pure-Rust Reference Decoder (`reference::transcode::exl3`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [fp-contract/quant.md](fp-contract/quant.md#quantisation-transcode-codecs-and-fidelity-proofs-referencetranscode) (which also specifies sibling [EXL2 serialized reconstruction](fp-contract/quant.md#exl2-pre-shuffle-serialized-reconstruction-referencetranscodeexl2)).

- **Crate & layer:** `C0` (`crates/reference/src/ops/half.rs`, `crates/reference/src/transcode/exl3/**`) — zero external crates, `#![deny(unsafe_code)]`, zero file I/O, zero GPU/Metal/CUDA.
- **Pinned upstream oracle:** `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
  - Codebooks: `exllamav3/exllamav3_ext/quant/codebook.cuh:69-102`
  - Ring unpack & lane bijection: `exllamav3/exllamav3_ext/quant/pack.cu:28-56,121-135`, `exl3_dq.cuh:15-29,267-319`
  - Dense `128 × 128` scalar Hadamard reconstruction: `exllamav3/exllamav3_ext/quant/reconstruct.cu:622-752` (`reconstruct_had_tile` **scalar fallback branch**), `hadamard_inner.cuh:164-174`
- **Oracle scope:** This contract pins the **scalar fallback** branch of `reconstruct_had_tile`, NOT SM80+ tensor-core/WMMA fused paths or Python `get_weight_tensor` (which use different rounding schedules and carry a `< 2e-3` relative error tolerance upstream). Native GPU EXL3 kernels (`convert-s6`) are governed by a separate slice/contract, and Sushi STQ (`convert-s3b`) is pinned in [FP_CONTRACT_STQ.md](FP_CONTRACT_STQ.md). Under the 2026-12-31 Design Lock Amendment, Gate #1 parity on Apple Silicon (no local CUDA GPU) is certified by the checked-in reproducible dual-oracle harnesses (ARMv8.2-A `FEAT_FP16` C + Python 3 exact `fractions.Fraction`) against these pinned equations, with live NVIDIA CUDA cross-verification explicitly deferred to the `v0.6.0` CUDA CI track.

---

## 1. Exact Software Binary16 Arithmetic (`reference::ops::half`)

All binary16 operations in `reference::transcode::{exl3, exl2, stq}` execute through exact signed `i128` dyadic accumulation in `crates/reference/src/ops/half.rs`, rounded **once** to IEEE-754 binary16 round-to-nearest-even (RNE) with gradual underflow (subnormals preserved) and overflow to signed infinity.

- **Finite decoding (`n(h) = h * 2^24`):**
  - Sign `s = (h >> 15) != 0`, exponent field `e = (h >> 10) & 0x1f`, fraction `f = h & 0x3ff`.
  - Magnitude in units of `2^-24`: `f` when `e == 0` (subnormal/zero), `(1024 + f) << (e - 1)` when `1 <= e <= 30`.
  - Signed dyadic `n(h) = if s { -mag } else { mag }` (`|n(h)| < 2^40`).
- **Operations (exact accumulator in units of `2^-48`, magnitude `< 2^81`):**
  - `f16_add_rn(a, b)`: `(n(a) + n(b)) << 24`, rounded once. Nonzero exact cancellation produces `+0.0` (`0x0000`); `(-0.0) + (-0.0) = -0.0` (`0x8000`); all other zero sums produce `+0.0`.
  - `f16_sub_rn(a, b)`: `f16_add_rn(a, b ^ 0x8000)`.
  - `f16_mul_rn(a, b)`: `n(a) * n(b)`, rounded once. Exact zero products carry `sign(a) ^ sign(b)`.
  - `f16_fma_rn(a, b, c)`: `n(a) * n(b) + (n(c) << 24)`, rounded **once** (no intermediate product underflow/overflow or F32 narrowing). Exact zero sum produces `-0.0` iff both the exact product is `-0.0` (`a * b == 0` with `sign(a) ^ sign(b) == 1`) and `c == 0x8000`; nonzero cancellation produces `+0.0`.
- **Single-round witness (forbidden `f32`-FMA-then-narrow):**
  - `f16_fma_rn(0x2401, 0x27fe, 0x3c01) == 0x3c01` (`0-ULP`).
  - Widening to `f32`, performing `f32` FMA, and narrowing to `f16` double-rounds to `0x3c02` and is strictly forbidden.
- **Special values:** Any NaN operand or invalid arithmetic (`+Inf + -Inf`, `0 * Inf`, infinite product + opposite infinite addend) canonicalizes to `fp::CANONICAL_NAN_F16` (`0x7e00`). Tiny nonzero rounded underflows keep the exact result's sign (`±0.0`). Overflow boundary `65520.0` ties to even (`±Inf`, `0x7c00` / `0xfc00`); `65519.0` rounds to `±65504.0` (`0x7bff` / `0xfbff`).

---

## 2. EXL3 Codebook LUTs (`[u16; 65_536]`)

Each supported codebook builds one immutable `[u16; 65_536]` table in ascending state order `x = 0..=65535` (initialized once via `OnceLock`, `128 KiB` per codebook):

| Codebook | Marker | Width admission | State-to-half formula (wrapping `u32` arithmetic) | Frozen FNV-1a-64 (LE bytes) |
| --- | --- | --- | --- | --- |
| `ThreeInst` | none | `W = 16 * b`, `b in 1..=8` | `t = x * 89_226_354 + 64_248_484`; `t = (t & 0x8fff_8fff) ^ 0x3b60_3b60`; `f16_add_rn(t as u16, (t >> 16) as u16)` | `0xfad431e7e9266898` |
| `Mcg` | `.mcg` | `W = 16 * b`, `b in 1..=8` | `t = x * 0xCBAC_1FED`; `t = (t & 0x8fff_8fff) ^ 0x3b60_3b60`; `f16_add_rn(t as u16, (t >> 16) as u16)` | `0x7bb36b05a3b885a7` |
| `Mul1` | `.mul1` | `W = 16 * b` (`b in 1..=8`) or `W = 16 * a + 8` (`a in {1, 2, 3}`) | `t = x * 0x83DC_D12D`; `a = 0x6400 + sum_4_unsigned_bytes(t)`; `f16_fma_rn(a, 0x1eee, 0xc931)` | `0x55e1c748ed9f0cd7` |

- **Codebook gating:** Fractional rates `1.5`, `2.5`, `3.5` (`W in {24, 40, 56}`) are strictly `Mul1`-only. Simultaneous `.mcg` + `.mul1`, presence of `.q4nx` or `.r4nx` (or any unsupported marker), or a valid fractional width paired with `ThreeInst`/`Mcg` fail closed with `TranscodeError::UnsupportedExl3Codebook` (`"unsupported EXL3 codebook"`).

---

## 3. Geometry, Circular Ring Unpack & Dense `128 × 128` FWHT

1. **Tensor layout preflight:**
   - Dense plane dimensions `K, N` must be nonzero multiples of `128`.
   - `.trellis`: little-endian `I16 [K/16, N/16, W]`, exact byte count `(K/16) * (N/16) * W * 2` (`2 * W` bytes per `16 × 16` subtile).
   - Axis scale carriers (exclusive per axis; missing or both present -> `InvalidExl3TensorLayout`):
     - Modern: finite signed LE `F16` vector `.suh[K]` / `.svh[N]` (admits finite `±0.0` and subnormals; any Inf/NaN -> `NonFiniteDecodedWeightOrScale`).
     - Legacy: packed LE `I16`/`U16` sign words `.su[K/16]` / `.sv[N/16]`, LSB-first bit `i % 16`: `0 -> +1.0` (`0x3c00`), `1 -> -1.0` (`0xbc00`).
2. **Circular tile ring & lane bijection (`16 × 16` subtile):**
   - Read the subtile's `2 * W` bytes as `W / 2` little-endian `u32` words MSB-first (the upstream writer already swapped adjacent `u16` halves).
   - Period `P = 16 * W` bits. For `i = 0..255`:
     - Integer rate `b`: exclusive end `e = (i + 1) * b`.
     - Fractional rate `a + 0.5` (`a in {1, 2, 3}`): exclusive end `e = (i + 1) * a + (i + 1) / 2` (odd step consumes `a + 1` bits).
     - Gather 16 bits `[e - 16, e) mod P` within the tile, first bit as state MSB (`start = (P + e - 16) % P`).
   - Scatter `lut[state]` via the validated `256`-element bijection `perm[8 * l + j]` (`l = 0..32`, `j = 0..8`):
     - `r = 2 * (l % 4)`, `rows = [r, r + 1, r + 8, r + 9]`, `c0 = l / 4`.
     - `j < 4 -> (rows[j], c0)`, `j >= 4 -> (rows[j - 4], c0 + 8)`.
3. **Dense `128 × 128` Hadamard schedule (`reconstruct.cu:686-752`):**
   - Assemble `[K_local = 128, N_local = 128]` from `8 × 8` subtiles at `(k_start, n_start)` (both `128`-aligned).
   - Apply `fwht_128_norm` along the **left** (input/row, varying `k` at fixed `n`) axis first, then along the **right** (output/column, varying `n` at fixed `k`) axis:
     - **Local 4-point butterfly** on each contiguous quad `[x0, x1, x2, x3]`:
       `s0 = x0 + x1`, `d0 = x0 - x1`, `s1 = x2 + x3`, `d1 = x2 - x3` -> `[s0 + s1, d0 + d1, s0 - s1, d0 - d1]`.
       - **Left axis:** every `+`/`-` rounds in binary16 (`f16_add_rn` / `f16_sub_rn`).
       - **Right axis:** widen `x0..x3` via `fp::f16_to_f32`, compute the 4-point butterfly in IEEE binary32 (`ops::ieee::{add, sub}`), and narrow once per output via `fp::f32_to_f16`.
     - **Normalization:** multiply all `128` elements by `half(0x2da8)` (`RN16(1 / sqrt(128))`) via `f16_mul_rn` **before** the remaining 5 stages.
     - **5 XOR butterfly stages** (`mask in [4, 8, 16, 32, 64]`): snapshot the `128`-element vector before each stage; for each `idx in 0..128`, set `own = if (idx & mask) != 0 { prev[idx] ^ 0x8000 } else { prev[idx] }` and `next[idx] = f16_add_rn(own, prev[idx ^ mask])`.
4. **Final scaling, finite check & transposed publication:**
   - Compute `v = f16_mul_rn(f16_mul_rn(tile[rk][rn], suh[k_start + rk]), svh[n_start + rn])`.
   - Validate every element in the `128 × 128` tile is finite before writing caller output (`NonFiniteDecodedWeightOrScale` leaves caller buffer untouched).
   - Publish in transposed `[N_local = 128, K_local = 128]` row-major order (`out[rn * 128 + rk] = v`).
   - Scratch budget stays well under `64 MiB` (`32 KiB` tile + `< 1 KiB` butterfly & active-128-scale stack buffers + `<= 384 KiB` resident LUTs; both axis scale vectors remain borrowed zero-copy views with zero `O(K + N)` heap expansion).

---

## 4. Verification & Acceptance Criteria

- **Parity tolerance:** `0-ULP` raw binary16 bit equality (including `-0.0` vs `+0.0`) and `max_abs_err == 0.0` over finite outputs widened to `f64`.
- **Pinned diagnostics (`TranscodeError::Display` verbatim base strings):**
  - `UnsupportedExl3Codebook`: `"unsupported EXL3 codebook"`
  - `InvalidExl3TensorLayout`: `"invalid EXL3 tensor layout"`
  - `NonFiniteDecodedWeightOrScale`: `"non-finite decoded weight or scale"`
- **Killer test:** `cargo test -p rustymetal-reference transcode::exl3::exact_killer` (covers all 3 LUTs bit-for-bit + FNV-1a-64, FMA double-rounding witness `(0x2401, 0x27fe, 0x3c01)`, all 27 `(codebook, rate)` combinations, `256 × 256` nonzero offset + legacy packed scales, mutation divergence tests, and typed refusal/untouched-output checks).
- **Oracle provenance:** Frozen fixtures, checked-in reproducible dual-oracle harnesses (`oracle_hw_fp16.c` ARMv8.2-A `FEAT_FP16` + `oracle_py_exact.py` Python 3 exact `fractions.Fraction`), verbatim CLI verification commands, and deferred `v0.6.0` CUDA CI tracking live in `crates/reference/tests/fixtures/transcode/exl3/PROVENANCE.md`.
