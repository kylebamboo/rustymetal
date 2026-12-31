#!/usr/bin/env python3
"""Independent Python 3 exact-rational (`fractions.Fraction`) IEEE-754 binary16
oracle for EXL2 pre-shuffle serialized reconstruction (`ExLlamaV2@7dc12af3a81f`).

Run from repo root:
  python3 crates/reference/tests/fixtures/transcode/exl2/oracle_py_exact.py \
      --verify crates/reference/tests/fixtures/transcode/exl2
"""

from fractions import Fraction
from pathlib import Path
import struct
import sys

K = 192
N = 257
NPAD = 288
G = 6
KPRIME = 28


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
    scaled = ax * (1 << 24)
    if scaled < (1 << 10):
        q = int(round(scaled))
        if q == 0:
            return sign
        if q == 1024:
            return sign | 0x0400
        return sign | q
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


def f16_mul_rn(a: int, b: int) -> int:
    return frac_to_f16_rn(f16_to_frac(a) * f16_to_frac(b), neg_zero=bool((a ^ b) & 0x8000))


def i16_to_f16_exact(x: int) -> int:
    return frac_to_f16_rn(Fraction(x), neg_zero=False)


def fnv1a64(vals: list[int]) -> int:
    h = 0xCBF29CE484222325
    for v in vals:
        h = ((h ^ (v & 0xFF)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
        h = ((h ^ (v >> 8)) * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def main() -> int:
    if len(sys.argv) != 3 or sys.argv[1] != "--verify":
        print(f"usage: {sys.argv[0]} --verify <fixture_dir>", file=sys.stderr)
        return 2
    assert f16_mul_rn(0x0100, 0x1C00) == 0x0001
    assert f16_mul_rn(0x0080, 0x1C00) == 0x0000
    assert f16_mul_rn(0x0081, 0x1C00) == 0x0001

    fdir = Path(sys.argv[2])
    q_weight = struct.unpack(f"<{KPRIME * NPAD}I", (fdir / "q_weight.bin").read_bytes())
    q_groups = struct.unpack(f"<{G * 2}H", (fdir / "q_groups.bin").read_bytes())
    q_scale = struct.unpack(f"<{G * (NPAD // 8)}I", (fdir / "q_scale.bin").read_bytes())
    q_scale_max = struct.unpack(f"<{G}H", (fdir / "q_scale_max.bin").read_bytes())
    q_invperm = struct.unpack(f"<{K}i", (fdir / "q_invperm.bin").read_bytes())
    packed_to_logical = [0] * K
    for k, p in enumerate(q_invperm):
        packed_to_logical[p] = k

    expected_nk = [0] * (N * K)
    for c in range(N):
        decoded_acc = 0
        for g in range(G):
            b = q_groups[2 * g]
            start = q_groups[2 * g + 1]
            end = q_groups[2 * (g + 1) + 1] if g + 1 < G else KPRIME
            rows = ((end - start) * 32) // b
            h = f16_mul_rn(q_scale_max[g], 0x1C00)
            sw = q_scale[g * (NPAD // 8) + c // 8]
            nib = (sw >> (4 * (c % 8))) & 0xF
            s = f16_mul_rn(i16_to_f16_exact((nib + 1) * (nib + 1)), h)
            half_center = 1 << (b - 1)
            mask = (1 << b) - 1
            for j in range(rows):
                bp = j * b
                pr = start + bp // 32
                bo = bp % 32
                w0 = q_weight[pr * NPAD + c]
                if bo + b <= 32:
                    code = (w0 >> bo) & mask
                else:
                    w1 = q_weight[(pr + 1) * NPAD + c]
                    code = ((w0 >> bo) | (w1 << (32 - bo))) & mask
                v = f16_mul_rn(i16_to_f16_exact(code - half_center), s)
                expected_nk[c * K + packed_to_logical[decoded_acc + j]] = v
            decoded_acc += rows

    got = (fdir / "expected_nk.bin").read_bytes()
    want = struct.pack(f"<{len(expected_nk)}H", *expected_nk)
    if got != want:
        raise AssertionError("MISMATCH in expected_nk.bin")
    print(f"EXL2 expected_nk FNV-1a-64=0x{fnv1a64(expected_nk):016x}")
    print("EXL2 Python exact-rational oracle: ALL CHECKS PASSED (0-ULP)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
