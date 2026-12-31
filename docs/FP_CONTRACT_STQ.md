# FP Contract — Sushi STQ Pure-Rust Reference Decoder (`reference::transcode::stq`)

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) and [fp-contract/quant.md](fp-contract/quant.md#quantisation-transcode-codecs-and-fidelity-proofs-referencetranscode) (distinct from [EXL3](FP_CONTRACT_EXL3.md) and [EXL2](fp-contract/quant.md#exl2-pre-shuffle-serialized-reconstruction-referencetranscodeexl2)).

- **Crate & layer:** `C0` (`crates/reference/src/transcode/stq.rs`, `crates/reference/src/transcode/stq/**`) — zero external crates, `#![deny(unsafe_code)]`, zero runtime file I/O, zero GPU/Metal/CUDA. Reuses `reference::ops::half::{is_finite_f16, f16_add_rn, f16_mul_rn}`, `reference::ops::ieee::{add, mul}`, `reference::fp::{f16_to_f32, f32_to_f16, f32_to_bf16}`, and `reference::transcode::exl3::trellis::LANE_PERM`.
- **Pinned upstream oracle:** `beamivalice/sushi` commit `0a692570748786dbfa4b176230b47bda1916ab97` (MIT)
  - Codebook tables, window rules & canonical digest: `src/trellis_spec.zig:14-54,137-386,401-772`
  - Circular ring unpack, `D(T)` decode, `TENSOR_CORE_PERM`, ordered F32 `H128`: `src/trellis/sources/expert_trellis.zig:55-106,189-259,412-476`
  - Dense/strip F32 reconstruction & folded scale order: `src/trellis/linear.zig:873-930`
  - `Pack` vs `PairMajor` tile layout & group naming: `src/trellis/layout.zig:6-168`
  - Standalone `stq_tensors` admission, padding & orientation: `src/bento/codecs/stq_tensor.zig:425-692,759-769,821-828,980-1003,1211-1467`
- **Oracle scope:** This contract pins stock `bento dequant --dtype f32` (`sushi@0a692570748786dbfa4b176230b47bda1916ab97`) after orientation normalization to `[out, in]`. EXL3's half-precision FWHT butterfly (`0x81ba` witness), runtime GPU T1/T2 kernels (`convert-s6`), and quantization NMSE tolerances do NOT transfer to STQ.

---

## 1. Strict Five-Table Codebook Admission & Digest Verification

STQ identifies codebooks strictly by family (`Spec1` or `Pair1`), explicit table identity, scope (`Pack` or `Standalone`), window (`W15`, `W16`, `W18`, or `W16_18`), and canonical SHA-256-8 digest — never by rate `n` or width alone (`pair1-v2` and `pair1-w18-v3` share `n = 48` with distinct constants).

| Table | Family | Canonical Digest | Even `n` (Rows) | Window & Scope Admission |
| --- | --- | --- | --- | --- |
| `spec1-w15` | `Spec1` | `37f72431` | `16..=128` (57) | `W15` only; `Pack` and `Standalone` |
| `spec1-w16` | `Spec1` | `a8acacfc` | `16..=128` (57) | `W16` only; `Pack` and `Standalone` |
| `pair1-w16-v1` | `Pair1` | `c089b4eb` | `24..=64` (21) | `W16` only (incl. unstamped legacy W16 when unambiguous); `Pack` and `Standalone` |
| `pair1-w18-v3` | `Pair1` | `9ed5fd49` | `32..=80` (25) | `W18` only; `Pack` and `Standalone`; **mandatory bidirectional** table name + digest match (in `Pack` scope, required independently on both config/tensor and enclosing shard stamps) |
| `pair1-v2` | `Pair1` | `8ce0c41f` | `16..=80` (33) | **`Standalone` only**; **mandatory** matching digest; `W16` (`n <= 46`), explicit `W18` (`n >= 44`), mixed `16+18` (`n < 48 -> W16`, `n >= 48 -> W18`) |

- **Canonical digest:** First 8 lowercase hex characters (`SHA-256[0..4]`) over lines `<n decimal>,<c0:08x>,...\n` in ascending even `n` order (2 fields for `Spec1`, 4 fields for `Pair1`).
- **Admission refusals:**
  - `UnsupportedStqCodebook` (`"unsupported STQ codebook"`): missing codebook family, retired/legacy families (`std1` `c5dba171`, `mcg`, `mul1`, `alpha`, `andonly`, `s1`, `dd1`, `beta`, `sushi1`, `cantona`, `exs`) or `"mixed"` supplied as the tensor family, absent table name for `SPEC1`, `*-partial` or unknown tables, `SPEC1` windows `8..=14` or cross-window table/window pairs, legacy `pair1-w16-v1` at `W18` or `16+18`, `pair1-v2` in `Pack` scope, `pair1-v2` `W16` at `n >= 48` or `W18` at `n < 44`, or any legal even `n` lacking a row in the selected table.
  - `StqCodebookTableMismatch` (`"STQ codebook table mismatch"`): contradictory tensor vs enclosing shard/pack stamps (table name, family, window — including a tensor window conflicting with an enclosing `16+18` split at `n` — or digest), table/family mismatch or `StqBankDesc` disagreeing with resolved stamps, wrong or superseded digests (`2ac2594d`, `753ffa03`), missing mandatory table name or digest for `pair1-w18-v3` (including missing config/tensor or shard table/digest in `Pack` scope), missing mandatory digest for `pair1-v2`, or a `pair1-w18-v3` / `pair1-v2` table name or digest paired with a different or absent table identity.
  - Enclosing shard family `"mixed"` acts as context only and does not override an explicit per-tensor family; every supplied digest must match the selected table's pinned digest.

---

## 2. Layout, Direct Tile Addressing & Bit-Ring Unpack

- **Tensor geometry (`HAD_DIM = 128`, `TILE = 16`):**
  - `experts >= 1`, `pad_in > 0`, `pad_out > 0`, both multiples of `128` (`IT = pad_in / 16`, `OT = pad_out / 16` even), `1 <= orig_in <= pad_in`, `1 <= orig_out <= pad_out`.
  - `.trellis` (`StqTileOrder::Pack`): LE `U16 [IT, OT, n]` or `[E, IT, OT, n]`.
  - `.trellis_pm` (`StqTileOrder::PairMajor`): LE `U16 [OT/2, IT, 2, n]` or `[E, OT/2, IT, 2, n]`, enforcing `pair_dim == 2` and `checked_mul(ot_half, 2) == Some(OT)`.
  - `.suh`: LE `F16 [pad_in]` or `[E, pad_in]`; `.svh`: LE `F16 [pad_out]` or `[E, pad_out]`. No `g_scale` tensor exists on disk; any separate/unfolded global scale request fails with `UnsupportedSeparateStqGlobalScale`.
  - Rate `K = n / 16` (`0.125 bpw` step): even `n in 16..=128` (`words = n / 2`, `total = 16 * n` bits, `2 * n` bytes per `16 × 16` subtile). Odd or out-of-range `n` fails at the layout boundary with `InvalidStqTensorLayout`.
- **Direct subtile addressing (`0 B` unpack buffer):** Within an expert's validated trellis slice:
  - `Pack`: `((tk * OT) + tn) * 2 * n` bytes.
  - `PairMajor`: `((((tn >> 1) * IT) + tk) * 2 + (tn & 1)) * 2 * n` bytes.
  - Off-16KiB-page `trellis_pm` views decode cleanly via byte-wise LE `u16` reads.
- **Padding tensor filter (`is_stq_pad_tensor`):** Skips ONLY tensors matching `name.starts_with("__pad__.") && dtype == "U8" && shape.len() == 1 && (1..16384).contains(&shape[0])`. Any `"__pad__."` lookalike (`shape == [0]`, `[16384]`, non-`U8`, rank != 1) fails with `InvalidStqTensorLayout`.
- **Routed MoE layer & Mistral-5 metadata (`classify_stq_tensor_name`, `validate_routed_moe_layer_entries`, `parse_mistral5_pair1_meta`):**
  - Routed `*.mlp.switch_mlp.{gate_proj,up_proj,down_proj}[.g{0..31}].{trellis|trellis_pm,suh,svh}` layers enforce a single uniform layer stem identity `(stem, prefix, layer, is_mtp)` across all entries (rejecting cross-layer, mixed-prefix, trunk-vs-MTP, and `mtp.0` vs `mtp.layers.0` mixes), canonical unpadded group indices `g0..g31` (`STQ_MAX_GROUPS = 32`) with contiguous groups from `g0`, no mixed grouped/ungrouped or `Pack`/`PairMajor` tile orders, `U16` rank-4/5 trellis and `F16` rank-2 scale headers, matching non-zero per-group expert count `E`, and complete non-duplicate 9-role group coverage (`InvalidStqTensorLayout` on any violation).
  - Mistral-5 `experts.pair1_meta` requires LE `U32 [G, 4]` (`[count, padded_H, n1, n2]`) or legacy `[G, 3]` (`n2 = n1`) with `1 <= G <= 32`, `count > 0`, `padded_H > 0` divisible by `128`, even `n1, n2 in 24..=64`, and `.trellis_pm` (refusing `.trellis`) on `g{0..31}.{w1,w2}.*`.
- **Circular ring extraction (`0 B` LUT, `6 ops/pair`):**
  - Recombine adjacent LE halfwords as `word(w) = u16_le[2*w] | (u16_le[2*w + 1] << 16)`, traversed MSB-first. Exclusive bit end: `bit_end(t) = ((t + 1) * n) >> 4`.
  - `w in {15, 16}`: for pair `j in 0..128`, `e0 = bit_end(2j)`, `e1 = bit_end(2j + 1)`, `bit0 = e0 + total - 16`, `bit2 = e1 + total`, `i0 = bit0 / 32`, `i1 = (bit2 - 1) / 32`, `shift = (i1 + 1) * 32 - bit2` (`0..=31`), `funnel = (((word(i0 % words) << 32) | word(i1 % words)) >> shift) as u32`.
    - `Spec1`: `cw0 = (funnel >> (e1 - e0)) & mask`, `cw1 = funnel & mask`.
    - `Pair1` `W16`: both `(2j, 2j + 1)` decode from odd-window state `cw1 = funnel & 0xFFFF`.
  - `Pair1` `W18`: `end = bit_end(2j + 1)`, `last = (end - 1) / 32`, `prev = if last == 0 { words - 1 } else { last - 1 }`, `shift = 32 * (last + 1) - end` (`0..=31`), `cw = ((((word(prev) << 32) | word(last)) >> shift) as u32) & 0x3FFFF`.
- **Codeword-to-F16 decode & scatter:**
  - `D(T) = f16_mul_rn(f16_add_rn(T as u16, (T >> 16) as u16), 0x6c00)` (`0x6c00 == 4096.0f16`), preserving both binary16 rounding points and signed zero via `ops::half` exact `i128` dyadics.
  - `Spec1`: `D(cw.wrapping_mul(mult) & mask)`.
  - `Pair1`: `p = cw.wrapping_mul(mult)`; emit `D(p & mask0)` and `D(p.rotate_left(rot) & mask1)` in order.
  - Scatter index `t = 8 * l + j` (`l = t / 8`, `j = t % 8`) to `row = 2 * (l % 4) + (j % 2) + 8 * ((j / 2) % 2)`, `col = l / 4 + 8 * (j / 4)` (`LANE_PERM` / `TENSOR_CORE_PERM`).

---

## 3. Exact Ordered F32 `H128` Schedule, Folded Scales & Bounded Streaming

1. **Whole-expert scale preflight:** Before emitting any output for an expert, scan all `pad_in` entries of `.suh` and all `pad_out` entries of `.svh` (including padding lanes). Any NaN, sNaN, or Inf (`0x7c00`, `0xfc00`, `0x7e01`, `0x7c01`, etc.) fails with `NonFiniteDecodedWeightOrScale`. Signed zero (`-0.0`) and finite subnormals are admitted.
2. **Per-`128 × 128` macro-tile schedule (`<= 72 KiB` scratch):**
   - Assemble `8 × 8` subtiles into `[128, 128]` binary16, widening each value exactly via `fp::f16_to_f32` into one `64 KiB` F32 `[in_local, out_local]` tile.
   - **Ordered F32 `H128` transform (input axis first, then output axis):** For each 128-element line, snapshot the line before transforming, then for `r = 0..128`, initialize `acc = +0.0f32` and for `k = 0..128` in ascending order compute:
     - `h = f32::from_bits(0x3db5_04f3 ^ (((r & k).count_ones() & 1) << 31))` (`±RN32(1 / sqrt(128))`)
     - `acc = ops::ieee::add(acc, ops::ieee::mul(h, line[k]))` (no FMA contraction, no butterfly reassociation).
   - **Folded scale applied LAST:** For absolute expert-local `(i, o)`, compute `s = ops::ieee::mul(fp::f16_to_f32(suh[i]), fp::f16_to_f32(svh[o]))` and `w = ops::ieee::mul(v, s)`. Reject any non-finite `w` with `NonFiniteDecodedWeightOrScale`.
   - **Orientation & cropping:** Standalone `orig_shape` leaves `E` in place; its final pair `(d0, d1)` maps to `(orig_out, orig_in) = (d0, d1)` when `transposed == true` and `(d1, d0)` when `transposed == false`. All decode APIs work on physical `[pad_in, pad_out]` and publish clipped row-major logical `[out, in]` F32. Stock `bento dequant --dtype f32` writes `[out, in]` when `transposed == true` and `[in, out]` when `transposed == false`; golden normalization transposes the latter once.
3. **Bounded streaming & atomic publication (`SLAB_BUDGET_BYTES = 64 MiB`):**
   - `try_decode_tile(expert, k0, n0, out_f32)`: `128`-aligned starts, `67,072 B <= 72 KiB` explicit scratch (`64 KiB` F32 tile + `512 B` F16 subtile + `1,024 B` line buffers, with `line_in` reused for widened `svh` after H128 + `0 B` LUT), copies clipped `[clipped_out, clipped_in]` only after all values validate finite.
   - `try_decode_out_strip(expert, n0, max_bytes, out_f32)`: decodes up to `128` output rows across all `orig_in` columns (`4` adjacent `PairMajor` runs; `4 MiB` at `K = 8192`, `32 MiB <= 64 MiB` at `K = 65536`), checks `strip_bytes <= min(max_bytes, 64 MiB)` and exact destination length, and validates every macro-tile before writing `out_f32` so any error leaves `out_f32` completely untouched.
   - Optional F16/BF16 narrowing helpers round once with RNE (`fp::{f32_to_f16, f32_to_bf16}`) and reject any non-finite input or overflow to non-finite before touching caller output.

---

## 4. Pinned Witnesses, Parity Tolerance & Verification

- **Parity tolerance:** `0-ULP` raw F32 `to_bits()` equality (including `-0.0` vs `+0.0`), invariant across slab cuts, `Pack` vs `PairMajor`, and expert grouping, verified against pinned stock `bento dequant --dtype f32` (`sushi@0a692570`).
- **Pinned arithmetic witnesses** (`SPEC1 w15 n16`, single `128 × 128` tile `(0, 0)` with all words `0` except final LE halfword `= 1`):
  - Unit scales (`suh = svh = 1.0`): `[out=0, in=0] == 0x3c8b_87ff` (F32 FWHT butterfly gives `0x3c8b_8800`).
  - Folded scale associativity (`suh = 0x3c01`, `svh = 0x3e00`): `[0, 0] == 0x3cd1_8051` (reassociated `(v * suh) * svh` gives `0x3cd1_8052`).
  - Subnormal scale (`suh = 0x0001`, `svh = 64.0`): narrowed F16 `[0, 0] == 0x0001`, `[0, 1] == 0x8001`.
  - Signed zero (`suh = 0x8000`, `svh > 0`): F32 `[0, 2] == 0x8000_0000` (`-0.0`).
  - Max finite scales (`suh = svh = 0x7bff`): F32 `[0, 0] == 0x4c8b_651f` (finite F32; F16 narrowing refuses with `NonFiniteDecodedWeightOrScale`).
- **Pinned `TranscodeError::Display` strings:**
  - `UnsupportedStqCodebook`: `"unsupported STQ codebook"`
  - `StqCodebookTableMismatch`: `"STQ codebook table mismatch"`
  - `InvalidStqTensorLayout`: `"invalid STQ tensor layout"`
  - `UnsupportedSeparateStqGlobalScale`: `"unsupported separate STQ global scale"`
  - `NonFiniteDecodedWeightOrScale`: `"non-finite decoded weight or scale"`
- **Killer tests:** `cargo test -p rustymetal-reference transcode::stq::exact_killer`, `cargo test -p rustymetal-reference transcode::stq::layout_killer`, and `cargo test -p policy --test policy --test size_caps --test arch_layers`.
- **Oracle provenance:** Stock `bento dequant --dtype f32` golden captures, exhaustive `2^W` state digests, and reproducible commands live in `crates/reference/tests/fixtures/transcode/stq/PROVENANCE.md`.
