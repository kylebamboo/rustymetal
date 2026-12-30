#!/usr/bin/env python3
"""Generate Engram's Unicode 15.1.0 tables from CPython or the official UCD."""

import argparse
import hashlib
from pathlib import Path
import sys
import unicodedata as ud

VERSION = "15.1.0"
UCD_15_1_0_UNICODE_DATA_SHA256 = (
    "2fc713e6a31a87c4850a37fe2caffa4218180fadb5de86b43a143ddb4581fb86"
)


def stdlib_rows():
    if ud.unidata_version != VERSION:
        raise ValueError(
            f"need Unicode {VERSION}, found {ud.unidata_version}; "
            "use python3.13 or --ucd-dir with the official Unicode 15.1.0 files"
        )
    for cp in range(0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        char = chr(cp)
        assert ud.normalize("NFD", ud.normalize("NFKC", char)) == ud.normalize("NFKD", char)
        lower = char.lower()
        if len(lower) > 1:
            assert (char, lower) == ("İ", "i\u0307")
            assert ud.normalize("NFKD", char) == "I\u0307" and ud.category("\u0307") == "Mn"
        yield cp, ud.category(char), ud.combining(char), ud.decomposition(char), ord(lower[0])


def ucd_rows(directory):
    data = (directory / "UnicodeData.txt").read_bytes()
    if hashlib.sha256(data).hexdigest() != UCD_15_1_0_UNICODE_DATA_SHA256:
        raise ValueError("UnicodeData.txt does not match the official Unicode 15.1.0 file")
    for line in data.decode("ascii").splitlines():
        fields = line.split(";")
        cp = int(fields[0], 16)
        category, ccc, decomposition = fields[2], int(fields[3]), fields[5]
        # Reserved First/Last ranges carry none of the properties emitted here.
        if fields[1].endswith((", First>", ", Last>")):
            assert category != "Mn" and not (ccc or decomposition or fields[13])
            continue
        yield cp, category, ccc, decomposition, int(fields[13], 16) if fields[13] else cp


def add_range(ranges, cp, *values):
    if ranges and ranges[-1][1] + 1 == cp and ranges[-1][2:] == values:
        ranges[-1] = (ranges[-1][0], cp, *values)
    else:
        ranges.append((cp, cp, *values))


def lowercase_runs(mappings):
    runs = []
    idx = 0
    while idx < len(mappings):
        lo, delta = mappings[idx]
        hi = lo
        step = 1
        idx += 1
        if idx < len(mappings):
            next_cp, next_delta = mappings[idx]
            if next_delta == delta and next_cp - lo in (1, 2):
                step = next_cp - lo
                while idx < len(mappings) and mappings[idx] == (hi + step, delta):
                    hi += step
                    idx += 1
        runs.append((lo, hi, step, delta))
    assert [
        (cp, delta)
        for lo, hi, step, delta in runs
        for cp in range(lo, hi + 1, step)
    ] == mappings
    return runs


def emit_table(name, rust_type, rows, hex_fields):
    yield "#[rustfmt::skip]"
    yield f"pub(crate) static {name}: &[{rust_type}] = &["
    line = "   "
    for row in rows:
        fields = [f"0x{value:x}" if idx in hex_fields else str(value)
                  for idx, value in enumerate(row)]
        entry = "(" + ", ".join(fields) + ")," if rust_type.startswith("(") else fields[0] + ","
        if len(line) + 1 + len(entry) > 110:
            yield line
            line = "   "
        line += " " + entry
    if line.strip():
        yield line
    yield "];"
    yield ""


def generate(rows):
    ccc_ranges, mn_ranges, lower = [], [], []
    canonical, compat_one, compat_many, pool = [], [], [], []
    previous = -1
    for cp, category, ccc, decomposition, lowercase in rows:
        assert cp > previous
        previous = cp
        if ccc:
            add_range(ccc_ranges, cp, ccc)
        if category == "Mn":
            add_range(mn_ranges, cp)
        if lowercase != cp and cp != 0x130:
            lower.append((cp, lowercase - cp))
        if not decomposition or 0xAC00 <= cp <= 0xD7A3:
            continue
        fields = decomposition.split()
        if fields[0].startswith("<"):
            targets = [int(field, 16) for field in fields[1:]]
            if len(targets) == 1:
                compat_one.append((cp, targets[0]))
            else:
                assert len(pool) <= 0xFFFF and 2 <= len(targets) <= 0xFF
                compat_many.append((cp, len(pool), len(targets)))
                pool.extend((target,) for target in targets)
        else:
            targets = [int(field, 16) for field in fields]
            assert 1 <= len(targets) <= 2 and all(targets)
            canonical.append((cp, targets[0], targets[1] if len(targets) == 2 else 0))

    runs = lowercase_runs(lower)
    assert len(lower) == 1432
    # UnicodeData supplies the simple mapping. Rust handles the one full lowercase expansion.
    assert (len(ccc_ranges), len(mn_ranges), len(canonical)) == (388, 346, 2061)
    assert (len(compat_one), len(compat_many), len(pool)) == (2648, 1148, 2928)
    for ranges in (ccc_ranges, mn_ranges, runs):
        assert all(a[0] <= a[1] < b[0] for a, b in zip(ranges, ranges[1:]))
    for entries in (canonical, compat_one, compat_many):
        assert all(a[0] < b[0] for a, b in zip(entries, entries[1:]))

    lines = [
        "// @generated by scripts/gen_engram_unicode_tables.py. Do not edit.",
        "// Unicode data copyright © 1991-2023 Unicode, Inc. See THIRD_PARTY_NOTICES.md.",
        "",
        "/// Unicode version used by the Engram normalizer.",
        f'pub const UNICODE_VERSION: &str = "{VERSION}";',
        "",
    ]
    for table in (
        ("CCC_RANGES", "(u32, u32, u8)", ccc_ranges, (0, 1)),
        ("CANON_DECOMP", "(u32, u32, u32)", canonical, (0, 1, 2)),
        ("COMPAT_DECOMP_1", "(u32, u32)", compat_one, (0, 1)),
        ("COMPAT_DECOMP_N", "(u32, u16, u8)", compat_many, (0,)),
        ("COMPAT_POOL", "u32", pool, (0,)),
        ("MN_RANGES", "(u32, u32)", mn_ranges, (0, 1)),
        ("LOWERCASE_15_1_RUNS", "(u32, u32, u8, i32)", runs, (0, 1)),
    ):
        lines.extend(emit_table(*table))
    assert all(len(line.encode("utf-8")) <= 110 for line in lines)
    return "\n".join(lines).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--from-stdlib", action="store_true", help="use Unicode 15.1.0 unicodedata (default)")
    source.add_argument("--ucd-dir", type=Path, help="directory with official Unicode 15.1.0 UnicodeData.txt")
    parser.add_argument("--check", type=Path, help="check this file byte for byte instead of emitting")
    options = parser.parse_args()
    try:
        output = generate(ucd_rows(options.ucd_dir) if options.ucd_dir else stdlib_rows())
        if options.check:
            if options.check.read_bytes() != output:
                parser.exit(1, f"{options.check}: generated Engram Unicode tables differ\n")
        else:
            sys.stdout.buffer.write(output)
    except (OSError, ValueError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
