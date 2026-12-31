#!/usr/bin/env python3
"""Independent Python 3 exact-rational (`fractions.Fraction`) IEEE-754 binary16
oracle for EXL3 scalar fallback reconstruction (`ExLlamaV3@a7c9ade2940f5828`).

Run from repo root:
  python3 crates/reference/tests/fixtures/transcode/exl3/oracle_py_exact.py \
      --verify crates/reference/tests/fixtures/transcode/exl3
"""

from fractions import Fraction
from pathlib import Path
import struct
import sys


def f16_to_frac(h: int) -> Fraction:
    s = -1 if (h >> 15) else 1
    e = (h >> 10) & 0x1F
    f = h & 0x3FF
    if e == 0:
        return Fraction(s * f, 1 << 24)
    if e == 31:
        raise ValueError(f"non-finite f16: 0x{h:04x}")
    return Fraction(s * (1024 + f) * (1 << (e - 1)), 1 << 24)


def frac_to_f16_rn(x: Fraction, neg_zero: bool = False) -> int:
    if x == 0:
        return 0x8000 if neg_zero else 0x0000
    sign = 0x8000 if x < 0 else 0x0000
    ax = -x if x < 0 else x
    # Subnormal range: ax < 2^-14 -> round to nearest multiple of 2^-24 (ties to even).
    scaled = ax * (1 << 24)
    if scaled < (1 << 10):
        q = int(round(scaled))
        if q == 0:
            return sign
        if q == 1024:
            return sign | 0x0400
        return sign | q
    # Normal range: find integer exponent e in -14..=15 such that 2^e <= ax < 2^(e+1).
    num, den = ax.numerator, ax.denominator
    e = num.bit_length() - den.bit_length()
    if (num << max(0, -e)) < (den << max(0, e)):
        e -= 1
    if e > 15:
        return sign | 0x7C00
    shift = 10 - e
    m_frac = ax * (1 << shift) if shift >= 0 else ax / (1 << (-shift))
    m = int(round(m_frac))
    if m == 2048:
        m = 1024
        e += 1
    if e > 15:
        return sign | 0x7C00
    return sign | ((e + 15) << 10) | (m - 1024)


def f16_add_rn(a: int, b: int) -> int:
    fa, fb = f16_to_frac(a), f16_to_frac(b)
    return frac_to_f16_rn(fa + fb, neg_zero=(a == 0x8000 and b == 0x8000))


def f16_sub_rn(a: int, b: int) -> int:
    return f16_add_rn(a, b ^ 0x8000)


def f16_mul_rn(a: int, b: int) -> int:
    fa, fb = f16_to_frac(a), f16_to_frac(b)
    return frac_to_f16_rn(fa * fb, neg_zero=bool((a ^ b) & 0x8000))


def f16_fma_rn(a: int, b: int, c: int) -> int:
    fa, fb, fc = f16_to_frac(a), f16_to_frac(b), f16_to_frac(c)
    prod = fa * fb
    neg_zero = (prod == 0) and bool((a ^ b) & 0x8000) and (c == 0x8000)
    return frac_to_f16_rn(prod + fc, neg_zero=neg_zero)


def f16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h))[0]


def f32_to_f16(x: float) -> int:
    # Exact binary32 float value narrowed once to binary16 via exact Fraction RNE.
    f32_bits = struct.unpack("<I", struct.pack("<f", x))[0]
    f32_val = struct.unpack("<f", struct.pack("<I", f32_bits))[0]
    return frac_to_f16_rn(Fraction.from_float(f32_val), neg_zero=bool(f32_bits >> 31))


def fnv1a64(vals: list[int]) -> int:
    h = 0xCBF29CE484222325
    for v in vals:
        h = ((h ^ (v & 0xFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ (v >> 8)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def splitmix64(state: list[int]) -> int:
    state[0] = (state[0] + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state[0]
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def build_lut(cb: int) -> list[int]:
    out = [0] * 65536
    for x in range(65536):
        if cb == 0:
            t = (x * 89226354 + 64248484) & 0xFFFFFFFF
            t = (t & 0x8FFF8FFF) ^ 0x3B603B60
            out[x] = f16_add_rn(t & 0xFFFF, t >> 16)
        elif cb == 1:
            t = (x * 0xCBAC1FED) & 0xFFFFFFFF
            t = (t & 0x8FFF8FFF) ^ 0x3B603B60
            out[x] = f16_add_rn(t & 0xFFFF, t >> 16)
        else:
            t = (x * 0x83DCD12D) & 0xFFFFFFFF
            bsum = (t & 0xFF) + ((t >> 8) & 0xFF) + ((t >> 16) & 0xFF) + ((t >> 24) & 0xFF)
            out[x] = f16_fma_rn(0x6400 + bsum, 0x1EEE, 0xC931)
    return out


def build_lane_perm() -> list[tuple[int, int]]:
    perm = []
    for l in range(32):
        r = 2 * (l % 4)
        rows = (r, r + 1, r + 8, r + 9)
        c0 = l // 4
        for j in range(8):
            perm.append((rows[j & 3], c0 if j < 4 else c0 + 8))
    return perm


def state_at(sub: bytes, two_k: int, i: int) -> int:
    w = 8 * two_k
    period = 16 * w
    wcount = w // 2
    end = (i + 1) * (two_k // 2) if (two_k % 2 == 0) else (i + 1) * (two_k // 2) + (i + 1) // 2
    start = (period + end - 16) % period
    widx, boff = divmod(start, 32)
    w0 = int.from_bytes(sub[widx * 4 : widx * 4 + 4], "little")
    if boff <= 16:
        return (w0 >> (16 - boff)) & 0xFFFF
    w1_idx = (widx + 1) % wcount
    w1 = int.from_bytes(sub[w1_idx * 4 : w1_idx * 4 + 4], "little")
    return ((w0 << (boff - 16)) | (w1 >> (48 - boff))) & 0xFFFF


def fwht_128_norm(v: list[int], right_axis: bool) -> list[int]:
    v = list(v)
    if right_axis:
        for i in range(0, 128, 4):
            x0, x1, x2, x3 = (f16_to_f32(v[i + j]) for j in range(4))
            s0 = struct.unpack("<f", struct.pack("<f", x0 + x1))[0]
            d0 = struct.unpack("<f", struct.pack("<f", x0 - x1))[0]
            s1 = struct.unpack("<f", struct.pack("<f", x2 + x3))[0]
            d1 = struct.unpack("<f", struct.pack("<f", x2 - x3))[0]
            v[i] = f32_to_f16(s0 + s1)
            v[i + 1] = f32_to_f16(d0 + d1)
            v[i + 2] = f32_to_f16(s0 - s1)
            v[i + 3] = f32_to_f16(d0 - d1)
    else:
        for i in range(0, 128, 4):
            x0, x1, x2, x3 = v[i], v[i + 1], v[i + 2], v[i + 3]
            s0, d0 = f16_add_rn(x0, x1), f16_sub_rn(x0, x1)
            s1, d1 = f16_add_rn(x2, x3), f16_sub_rn(x2, x3)
            v[i] = f16_add_rn(s0, s1)
            v[i + 1] = f16_add_rn(d0, d1)
            v[i + 2] = f16_sub_rn(s0, s1)
            v[i + 3] = f16_sub_rn(d0, d1)
    v = [f16_mul_rn(x, 0x2DA8) for x in v]
    for m in (4, 8, 16, 32, 64):
        prev = v
        v = [f16_add_rn(prev[idx] ^ 0x8000 if (idx & m) else prev[idx], prev[idx ^ m]) for idx in range(128)]
    return v


def decode_tile(trellis: bytes, n_tiles: int, k0: int, n0: int, two_k: int,
                lut: list[int], suh: list[int], svh: list[int],
                perm: list[tuple[int, int]]) -> list[int]:
    tile = [0] * 16384
    sub_bytes = 16 * two_k
    for tr in range(8):
        for tc in range(8):
            sub_idx = (k0 // 16 + tr) * n_tiles + (n0 // 16 + tc)
            sub = trellis[sub_idx * sub_bytes : (sub_idx + 1) * sub_bytes]
            for i, (r, c) in enumerate(perm):
                tile[(tr * 16 + r) * 128 + (tc * 16 + c)] = lut[state_at(sub, two_k, i)]
    for c in range(128):
        col = fwht_128_norm([tile[r * 128 + c] for r in range(128)], False)
        for r in range(128):
            tile[r * 128 + c] = col[r]
    for r in range(128):
        tile[r * 128 : (r + 1) * 128] = fwht_128_norm(tile[r * 128 : (r + 1) * 128], True)
    out = [0] * 16384
    for r in range(128):
        sk = suh[r]
        for c in range(128):
            out[c * 128 + r] = f16_mul_rn(f16_mul_rn(tile[r * 128 + c], sk), svh[c])
    return out


def fill_scales(rng: list[int]) -> list[int]:
    specials = [0x3C00, 0xBC00, 0x0000, 0x8000, 0x0001, 0x8001,
                0x03FF, 0x0400, 0x3800, 0xB800, 0x4200, 0xC000]
    out = list(specials)
    for _ in range(128 - len(specials)):
        r = splitmix64(rng)
        sign = 0x8000 if (r & 1) else 0
        exp = 10 + ((r >> 1) % 8)
        man = (r >> 8) & 0x3FF
        out.append(sign | (exp << 10) | man)
    return out


def verify_bin(path: Path, vals: list[int]) -> None:
    expected = struct.pack(f"<{len(vals)}H", *vals)
    got = path.read_bytes()
    if got != expected:
        raise AssertionError(f"MISMATCH in {path}")


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--verify":
        print(f"usage: {sys.argv[0]} --verify <fixture_dir>", file=sys.stderr)
        return 2
    assert f16_fma_rn(0x2401, 0x27FE, 0x3C01) == 0x3C01
    assert f16_mul_rn(0x0100, 0x1C00) == 0x0001
    fdir = Path(sys.argv[2])
    luts = [build_lut(0), build_lut(1), build_lut(2)]
    for name, fname, lut in (
        ("ThreeInst", "lut_threeinst.bin", luts[0]),
        ("Mcg", "lut_mcg.bin", luts[1]),
        ("Mul1", "lut_mul1.bin", luts[2]),
    ):
        verify_bin(fdir / fname, lut)
        print(f"LUT {name:9s} FNV-1a-64=0x{fnv1a64(lut):016x}")

    perm = build_lane_perm()
    golden_tiles = [
        (0, 2, "tile_threeinst_2k2.out.bin"),
        (1, 14, "tile_mcg_2k14.out.bin"),
        (2, 3, "tile_mul1_2k3.out.bin"),
        (2, 5, "tile_mul1_2k5.out.bin"),
        (2, 7, "tile_mul1_2k7.out.bin"),
        (2, 8, "tile_mul1_2k8.out.bin"),
    ]
    for cb, two_k, fname in golden_tiles:
        rng = [0xE313000000000000 ^ (cb << 32) ^ (two_k << 16) ^ 0x5A5A]
        tbytes = 64 * 16 * two_k
        trellis = bytes(splitmix64(rng) & 0xFF for _ in range(tbytes))
        suh = fill_scales(rng)
        svh = fill_scales(rng)
        out = decode_tile(trellis, 8, 0, 0, two_k, luts[cb], suh, svh, perm)
        verify_bin(fdir / fname, out)
        print(f"TILE cb={cb} 2k={two_k:2d} FNV-1a-64=0x{fnv1a64(out):016x} ({fname})")

    rng = [0xCAFEBABE25625600]
    trellis = bytes(splitmix64(rng) & 0xFF for _ in range(16 * 16 * 80))
    su_w, sv_w = [], []
    for _ in range(16):
        su_w.append(splitmix64(rng) & 0xFFFF)
        sv_w.append(splitmix64(rng) & 0xFFFF)
    su_w[8] = (su_w[8] & 0x7FFE) | 0x0001
    sv_w[8] = (sv_w[8] & 0x7FFE) | 0x8000
    suh = [0xBC00 if ((su_w[8 + w] >> b) & 1) else 0x3C00 for w in range(8) for b in range(16)]
    svh = [0xBC00 if ((sv_w[8 + w] >> b) & 1) else 0x3C00 for w in range(8) for b in range(16)]
    out256 = decode_tile(trellis, 16, 128, 128, 5, luts[2], suh, svh, perm)
    verify_bin(fdir / "plane256_mul1_2k5_off128_128.out.bin", out256)
    print(f"PLANE256 off(128,128) FNV-1a-64=0x{fnv1a64(out256):016x}")
    print("EXL3 Python exact-rational oracle: ALL CHECKS PASSED (0-ULP)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
