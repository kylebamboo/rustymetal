# EXL2 Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream source:** `turboderp-org/exllamav2` commit `7dc12af3a81f34ac3f27cd7602ed539b638933ca`
  - `exllamav2/conversion/adaptivegptq.py:565-672` (serialized pre-shuffle `q_weight`, `q_groups`, 32-column padding)
  - `exllamav2/ext.py:301-350` (raw `q_scale_max` single prescale `h = RN16(max * 2^-8)`)
  - `exllamav2/exllamav2_ext/cuda/quant/qdq_util.cuh:22-39` (`s = RN16(((nibble + 1)^2) * h)`)
  - `exllamav2/exllamav2_ext/cuda/q_matrix.cu:349-430` (`v = RN16((code - (1 << (b - 1))) * s)` + `q_invperm` reconstruction)
- **Independent dual-oracle capture (this Mac Studio arm64 host has no NVIDIA CUDA device):**
  1. **ARM64 hardware IEEE-754 binary16 oracle (`oracle_hw_fp16.c`):** Apple Clang `21.0.0` (`-O2 -march=armv8.2-a+fp16`, `FPCR.FZ16=0`), preserving all three binary16 rounding points (including subnormal `h`).
  2. **Python 3.15 exact-rational oracle (`oracle_py_exact.py`):** arbitrary-precision `fractions.Fraction` binary16 RNE, verified `0-ULP` bit-identical over all `257 × 192 = 49,344` outputs.
- **Dataset parameters:**
  - `K = 192`, `N = 257`, `Npad = 288` (`32`-column exporter padding), `G = 6`, `K' = 28`
  - `q_groups` (6 pairs `(b, start)`): `(8, 0), (6, 8), (5, 14), (4, 19), (3, 23), (2, 26)` — `32` decoded rows per group
  - `q_scale_max` (raw F16 bits): `[0x3c00, 0x0100, 0x0080, 0x0081, 0x3400, 0xba00]` (normal, subnormal `h = 0x0001`, tie-to-zero `h = 0x0000`, round-up `h = 0x0001`, positive, negative)
  - `q_invperm` (`I32[192]`): non-involutive cross-group bijection `k -> (k * 37 + 13) % 192`
  - PRNG seed for `q_weight` and `q_scale`: `SplitMix64(0xE212000020261231)`
- **Orientation:** `expected_nk.bin` stores little-endian `u16` binary16 bits in trimmed, un-permuted, transposed `[N, K]` (`257 × 192`, `98,688` bytes) row-major order.
- **FNV-1a-64 (`expected_nk.bin`):** `0x7950f49510567a60`
