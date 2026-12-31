# EXL2 Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream source:** `turboderp-org/exllamav2` commit `7dc12af3a81f34ac3f27cd7602ed539b638933ca`
  - `exllamav2/conversion/adaptivegptq.py:565-672` (serialized pre-shuffle `q_weight`, `q_groups`, 32-column padding)
  - `exllamav2/ext.py:301-350` (raw `q_scale_max` single prescale `h = RN16(max * 2^-8)`)
  - `exllamav2/exllamav2_ext/ext_qmatrix.cpp:341-360` and `q_matrix.cu:389-401` (16-bit per-group remaining rows -> per-group decoded length `<= 65_504`)
  - `exllamav2/exllamav2_ext/cuda/quant/qdq_util.cuh:22-39` (`s = RN16(((nibble + 1)^2) * h)`)
  - `exllamav2/exllamav2_ext/cuda/q_matrix.cu:349-430` (`v = RN16((code - (1 << (b - 1))) * s)` + `q_invperm` reconstruction)
- **Approved dual-oracle substitute (2026-12-31 Design Lock Amendment):** This Apple Silicon Mac Studio host has no local NVIDIA CUDA device. Gate #1 parity is certified by two independent checked-in harnesses in this directory cross-checked at `0-ULP` against the pinned stock reconstruction equations, with live NVIDIA CUDA hardware cross-verification explicitly deferred to the `v0.6.0` CUDA CI runner track:
  1. **ARM64 hardware IEEE-754 binary16 oracle (`oracle_hw_fp16.c`):** Apple Clang `21.0.0` (`-O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16`), asserting `FPCR.FZ16 == 0` and executing native ARMv8.2-A `FEAT_FP16` `fmul %h` across all three binary16 rounding points (preserving subnormal `h`).
  2. **Python 3 exact-rational oracle (`oracle_py_exact.py`):** Python `3.15.3` arbitrary-precision `fractions.Fraction` single-round IEEE-754 binary16 RNE, verified `0-ULP` bit-identical over all `257 × 192 = 49,344` outputs.
- **Verbatim reproducible verification commands (run from repository root):**
  ```sh
  cc -O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16 \
    crates/reference/tests/fixtures/transcode/exl2/oracle_hw_fp16.c \
    -o /tmp/exl2_oracle_hw_fp16
  /tmp/exl2_oracle_hw_fp16 --verify crates/reference/tests/fixtures/transcode/exl2
  python3 crates/reference/tests/fixtures/transcode/exl2/oracle_py_exact.py \
    --verify crates/reference/tests/fixtures/transcode/exl2
  ```
- **Dataset parameters:**
  - `K = 192`, `N = 257`, `Npad = 288` (`32`-column exporter padding), `G = 6`, `K' = 28`
  - `q_groups` (6 pairs `(b, start)`): `(8, 0), (6, 8), (5, 14), (4, 19), (3, 23), (2, 26)` — `32` decoded rows per group
  - `q_scale_max` (raw F16 bits): `[0x3c00, 0x0100, 0x3c01, 0x0081, 0x3400, 0xba00]` — all 6 bit-widths have nonzero scales (normal, subnormal `h = 0x0001`, non-power-of-two normal `h = 0x1c01` on 5-bit group covering all 5-bit word seams, subnormal round-up `h = 0x0001`, positive, negative). The tie-to-zero `0x0080 -> h = 0x0000` witness is verified separately in `scale_rounding_and_seams`.
  - `q_invperm` (`I32[192]`): non-involutive cross-group bijection `k -> (k * 37 + 13) % 192`
  - PRNG seed for `q_weight` and `q_scale`: `SplitMix64(0xE212000020261231)`
- **Orientation:** `expected_nk.bin` stores little-endian `u16` binary16 bits in trimmed, un-permuted, transposed `[N, K]` (`257 × 192`, `98,688` bytes) row-major order.
- **Verified FNV-1a-64 (`expected_nk.bin`, `oracle_hw_fp16.c` = `oracle_py_exact.py`):** `0x165657e916967134`
