# Sushi STQ Frozen Oracle Fixtures — Provenance & Manifest

- **Pinned upstream oracle:** `beamivalice/sushi` commit `0a692570748786dbfa4b176230b47bda1916ab97` (MIT)
  - Codebook tables & canonical digest: `src/trellis_spec.zig`
  - Bit-ring unpack, codeword decode, `TENSOR_CORE_PERM`, ordered F32 `H128`: `src/trellis/sources/expert_trellis.zig`
  - Dense/strip reconstruction & folded scale order: `src/trellis/linear.zig`
  - `Pack`/`PairMajor` layout: `src/trellis/layout.zig`
  - Standalone CLI dequantizer: `src/bento/codecs/stq_tensor.zig`
- **Toolchain:** Zig `0.17.1` (`zig build bento -Doptimize=ReleaseSafe` for stock `bento` binary; `zig run -O ReleaseSafe` against unmodified upstream `src/trellis_spec.zig` + `src/trellis/sources/expert_trellis.zig` via the harness in §"Frozen Exhaustive `2^W` Codebook State Digests" below).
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
- **Reproducible capture invocation** (given `SUSHI` checked out at `0a692570748786dbfa4b176230b47bda1916ab97` and the snippet below saved as `stq_state_capture.zig`):
  ```sh
  zig run -O ReleaseSafe \
    --dep sushi_trellis_spec --dep expert_trellis \
    -Mroot=stq_state_capture.zig \
    -Msushi_trellis_spec="$SUSHI/src/trellis_spec.zig" \
    --dep sushi_trellis_spec -Mexpert_trellis="$SUSHI/src/trellis/sources/expert_trellis.zig"
  ```
- **Capture harness (`stq_state_capture.zig`):**
  ```zig
  const std = @import("std");
  const spec = @import("sushi_trellis_spec");
  const et = @import("expert_trellis");

  fn fnv1a64UpdateU16(h: *u64, v: u16) void {
      const b0: u8 = @truncate(v);
      const b1: u8 = @truncate(v >> 8);
      h.* ^= b0;
      h.* *%= 0x0000_0100_0000_01b3;
      h.* ^= b1;
      h.* *%= 0x0000_0100_0000_01b3;
  }

  pub fn main(init: std.process.Init) !void {
      const tbls = [_]struct { tid: u8, name: []const u8, eff_w: u8, n_lo: u32, n_hi: u32, win: spec.Window }{
          .{ .tid = 0, .name = "spec1-w15", .eff_w = 15, .n_lo = 16, .n_hi = 128, .win = .w15 },
          .{ .tid = 1, .name = "spec1-w16", .eff_w = 16, .n_lo = 16, .n_hi = 128, .win = .w16 },
          .{ .tid = 2, .name = "pair1-w16-v1", .eff_w = 16, .n_lo = 24, .n_hi = 64, .win = .w16 },
          .{ .tid = 3, .name = "pair1-w18-v3", .eff_w = 18, .n_lo = 32, .n_hi = 80, .win = .w18 },
          .{ .tid = 4, .name = "pair1-v2", .eff_w = 16, .n_lo = 16, .n_hi = 46, .win = .w16 },
          .{ .tid = 4, .name = "pair1-v2", .eff_w = 18, .n_lo = 44, .n_hi = 80, .win = .w18 },
      };
      var out_buf: [195 * 24]u8 = undefined;
      var pos: usize = 0;
      for (tbls) |cfg| {
          const tb = spec.codebook_tables.lookup(cfg.name).?;
          const idx = spec.codebook_tables.index(tb);
          const dec: spec.Decode = .{ .codebook = tb.codebook, .window = cfg.win, .table = idx };
          const limit: u32 = @as(u32, 1) << @intCast(cfg.eff_w);
          var n: u32 = cfg.n_lo;
          while (n <= cfg.n_hi) : (n += 2) {
              const rate: spec.Rate = .{ .n = n };
              var h: u64 = 0xcbf2_9ce4_8422_2325;
              var s0: u16 = 0;
              var s1: u16 = 0;
              var s2: u16 = 0;
              var s3: u16 = 0;
              if (tb.codebook == .spec1) {
                  const hm = dec.hashMask(rate).?;
                  var cw: u32 = 0;
                  while (cw < limit) : (cw += 1) {
                      const v = et.decodeHashMask(@intCast(cw), hm);
                      fnv1a64UpdateU16(&h, v);
                      if (cw == 0) s0 = v;
                      if (cw == 1) s1 = v;
                      if (cw == 0x1234) s2 = v;
                      if (cw == limit - 1) s3 = v;
                  }
              } else {
                  const pr = dec.pairForRate(rate).?;
                  var cw: u32 = 0;
                  while (cw < limit) : (cw += 1) {
                      const pair = et.decodePair(cw, pr);
                      fnv1a64UpdateU16(&h, pair[0]);
                      fnv1a64UpdateU16(&h, pair[1]);
                      if (cw == 0) { s0 = pair[0]; s1 = pair[1]; }
                      if (cw == limit - 1) { s2 = pair[0]; s3 = pair[1]; }
                  }
              }
              out_buf[pos + 0] = cfg.tid;
              out_buf[pos + 1] = cfg.eff_w;
              out_buf[pos + 2] = @intCast(n);
              out_buf[pos + 3] = 0;
              std.mem.writeInt(u16, out_buf[pos + 4 ..][0..2], s0, .little);
              std.mem.writeInt(u16, out_buf[pos + 6 ..][0..2], s1, .little);
              std.mem.writeInt(u16, out_buf[pos + 8 ..][0..2], s2, .little);
              std.mem.writeInt(u16, out_buf[pos + 10 ..][0..2], s3, .little);
              std.mem.writeInt(u32, out_buf[pos + 12 ..][0..4], 0, .little);
              std.mem.writeInt(u64, out_buf[pos + 16 ..][0..8], h, .little);
              pos += 24;
          }
      }
      var file = try std.Io.Dir.cwd().createFile(init.io, "exhaustive_state_digests.bin", .{});
      defer file.close(init.io);
      try file.writeStreamingAll(init.io, &out_buf);
  }
  ```
