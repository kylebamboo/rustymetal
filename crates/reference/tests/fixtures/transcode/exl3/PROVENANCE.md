# EXL3 Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream source:** `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
  - `exllamav3/exllamav3_ext/quant/codebook.cuh:69-102` (`ThreeInst`, `Mcg`, `Mul1`)
  - `exllamav3/exllamav3_ext/quant/pack.cu:28-56,121-135` and `exl3_dq.cuh:15-29,267-319` (circular tile ring + lane bijection)
  - `exllamav3/exllamav3_ext/quant/reconstruct.cu:622-752` and `hadamard_inner.cuh:164-174` (`reconstruct_had_tile` scalar fallback branch)
- **Independent dual-oracle capture (this Mac Studio arm64 host has no NVIDIA CUDA device):**
  1. **ARM64 hardware IEEE-754 binary16 oracle (`oracle_hw_fp16.c`):** compiled with Apple Clang `21.0.0` (`-O2 -march=armv8.2-a+fp16`, `FPCR.FZ16=0`), executing native ARMv8.2-A `FEAT_FP16` `fadd %h`, `fmul %h`, `fmadd %h`, and `fcvt` instructions directly on the pinned scalar fallback equations.
  2. **Python 3.15 exact-rational oracle (`oracle_py_exact.py` / `verify_exl3_py.py`):** arbitrary-precision `fractions.Fraction` single-round IEEE-754 binary16 RNE (zero shared code with C or Rust), verified `0-ULP` bit-identical across all `3 × 65,536 = 196,608` LUT entries and dense `[128, 128]` scalar reconstructions.
- **Orientation:** All golden output binaries store little-endian `u16` binary16 bits in transposed `[N, K]` row-major order (`128 × 128 = 16,384` halves = `32,768` bytes per macro-tile).
- **Hash definition:** 64-bit FNV-1a (`offset = 0xcbf29ce484222325`, `prime = 0x00000100000001b3`), XOR each byte before wrapping multiply over ascending LE `u16` bytes.

## Frozen LUT Captures & Digests (`[u16; 65536]`, `131,072` bytes each)

| File | Codebook | FNV-1a-64 |
| --- | --- | --- |
| `lut_threeinst.bin` | `ThreeInst` | `0xfad431e7e9266898` |
| `lut_mcg.bin` | `Mcg` | `0x7bb36b05a3b885a7` |
| `lut_mul1.bin` | `Mul1` | `0x55e1c748ed9f0cd7` |

## Frozen Dense `[128, 128]` Golden Captures (`SplitMix64` deterministic synthetic inputs)

- `tile_threeinst_2k2.out.bin`: `ThreeInst`, `1.0 bpw` (`W = 16`), FNV-1a-64 `0x208fe8a463f6969c`
- `tile_mcg_2k14.out.bin`: `Mcg`, `7.0 bpw` (`W = 112`), FNV-1a-64 `0x3b257fb05c02bc8a`
- `tile_mul1_2k3.out.bin`: `Mul1`, `1.5 bpw` (`W = 24`), FNV-1a-64 `0x299b9e2d7f892591`
- `tile_mul1_2k5.out.bin`: `Mul1`, `2.5 bpw` (`W = 40`), FNV-1a-64 `0x01bbdaf59878bae6`
- `tile_mul1_2k7.out.bin`: `Mul1`, `3.5 bpw` (`W = 56`), FNV-1a-64 `0x0c3905c7b9be88ad`
- `tile_mul1_2k8.out.bin`: `Mul1`, `4.0 bpw` (`W = 64`), FNV-1a-64 `0x00b8ba4234e23425`
- `plane256_mul1_2k5_off128_128.out.bin`: `256 × 256` plane, `Mul1`, `2.5 bpw` (`W = 40`), legacy packed `.su`/`.sv` sign words with forced LSB/MSB boundary bits at word 8, decoded at `(k_start = 128, n_start = 128)`, FNV-1a-64 `0xb806575e427fce04`
