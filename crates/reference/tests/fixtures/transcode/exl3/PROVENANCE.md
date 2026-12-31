# EXL3 Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream source:** `turboderp-org/exllamav3` commit `a7c9ade2940f58281d77a556699ccb3c1bfe8454`
  - `exllamav3/exllamav3_ext/quant/codebook.cuh:69-102` (`ThreeInst`, `Mcg`, `Mul1`)
  - `exllamav3/exllamav3_ext/quant/pack.cu:28-56,121-135` and `exl3_dq.cuh:15-29,267-319` (circular tile ring + lane bijection)
  - `exllamav3/exllamav3_ext/quant/reconstruct.cu:622-752` and `hadamard_inner.cuh:164-174` (`reconstruct_had_tile` scalar fallback branch)
- **Approved dual-oracle substitute (2026-12-31 Design Lock Amendment):** This Apple Silicon Mac Studio host has no local NVIDIA CUDA device. Gate #1 parity is certified by two independent checked-in harnesses in this directory cross-checked at `0-ULP` against the pinned scalar fallback equations, with live NVIDIA CUDA hardware cross-verification explicitly deferred to the `v0.6.0` CUDA CI runner track:
  1. **ARM64 hardware IEEE-754 binary16 oracle (`oracle_hw_fp16.c`):** Apple Clang `21.0.0` (`-O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16`), asserting `FPCR.FZ16 == 0` and executing native ARMv8.2-A `FEAT_FP16` `fadd`/`fsub`/`fmul`/`fmadd`/`fcvt` instructions directly.
  2. **Python 3 exact-rational oracle (`oracle_py_exact.py`):** Python `3.15.3` arbitrary-precision `fractions.Fraction` single-round IEEE-754 binary16 RNE (zero shared code with C or Rust), verified `0-ULP` bit-identical across all `3 × 65,536 = 196,608` LUT entries and all 7 frozen dense `[128, 128]` scalar reconstructions.
- **Verbatim reproducible verification commands (run from repository root):**
  ```sh
  cc -O2 -Wall -Wextra -Werror -march=armv8.2-a+fp16 \
    crates/reference/tests/fixtures/transcode/exl3/oracle_hw_fp16.c \
    -o /tmp/exl3_oracle_hw_fp16
  /tmp/exl3_oracle_hw_fp16 --verify crates/reference/tests/fixtures/transcode/exl3
  python3 crates/reference/tests/fixtures/transcode/exl3/oracle_py_exact.py \
    --verify crates/reference/tests/fixtures/transcode/exl3
  ```
- **Orientation:** All golden output binaries store little-endian `u16` binary16 bits in transposed `[N, K]` row-major order (`128 × 128 = 16,384` halves = `32,768` bytes per macro-tile).
- **Hash definition:** 64-bit FNV-1a (`offset = 0xcbf29ce484222325`, `prime = 0x00000100000001b3`), XOR each byte before wrapping multiply over ascending LE `u16` bytes.

## Frozen LUT Captures & Verified Digests (`[u16; 65536]`, `131,072` bytes each)

| File | Codebook | Verified FNV-1a-64 (`oracle_hw_fp16.c` = `oracle_py_exact.py`) |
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

## Verified All-27 `(Codebook, 2*k)` Tile Digests (`oracle_hw_fp16.c`)

- `ThreeInst` (`2k = 2,4,6,8,10,12,14,16`): `0x208fe8a463f6969c`, `0x6de3792c20d21819`, `0x92702c15b32b8561`, `0x3680f9bde96416c9`, `0x140824b913651d4e`, `0xd5e71d0da634c637`, `0xe6c86bf3e3b768aa`, `0xa6a8ef0a33a4eab7`
- `Mcg` (`2k = 2,4,6,8,10,12,14,16`): `0x14d0539216ad7bde`, `0x80e5b71d4cc3e014`, `0x0ac8fa30d43380a3`, `0x1ce02f274c51303f`, `0xc90b1ee5a6829b5f`, `0xcabf187b0e0f6991`, `0x3b257fb05c02bc8a`, `0x3aca4b4a15a700f9`
- `Mul1` (`2k = 2,3,4,5,6,7,8,10,12,14,16`): `0x6b955870b8990d47`, `0x299b9e2d7f892591`, `0x1d80cc3ac4e3d34d`, `0x01bbdaf59878bae6`, `0x7c546e71435944e8`, `0x0c3905c7b9be88ad`, `0x00b8ba4234e23425`, `0xe552fe4a271779eb`, `0xd8a0b686a9931c7a`, `0xf8a18c43fde630c6`, `0x9ba10b2d119bcb2c`
