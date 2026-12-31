//! Mandatory CPU-only `transcode::stq::exact_killer` suite and shared helpers for `layout_killer`.
//!
//! Verifies 0-ULP raw F32 bit parity (including `-0.0`) against pinned stock
//! `beamivalice/sushi@0a692570748786dbfa4b176230b47bda1916ab97` (`bento dequant --dtype f32`)
//! and exhaustive `2^W` state sweeps across all 5 admitted STQ tables.

#[path = "tests/digest/tests.rs"]
mod digest;
#[path = "tests/layout/tests.rs"]
mod layout;

use super::*;
use crate::fp::{f16_to_f32, f32_to_bf16, f32_to_f16};
use crate::ops::ieee;
use crate::transcode::{ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE, TranscodeError};
use digest::extract_state_bit_by_bit;

pub(super) fn run_layout_killer() {
    layout::run_layout_killer();
}

const FIX_STATES: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/exhaustive_state_digests.bin");
const FIX_SPEC1_W15_PACK_T: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_spec1_w15_pack_t.f32.bin");
const FIX_SPEC1_W16_PM_NT: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_spec1_w16_pm_nt.f32.bin");
const FIX_PAIR1_V1_PM_2E: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_pair1_v1_pm_2e.f32.bin");
const FIX_PAIR1_V3_PM_N48: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_pair1_v3_pm_n48.f32.bin");
const FIX_PAIR1_V2_W18_N48: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_pair1_v2_w18_n48.f32.bin");
const FIX_PAIR1_V2_W16_N22: &[u8] =
    include_bytes!("../../../tests/fixtures/transcode/stq/golden_pair1_v2_w16_n22.f32.bin");

pub(super) fn must_ok<T, E: std::fmt::Debug>(r: Result<T, E>, ctx: &str) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{ctx}: unexpected Err({e:?})"),
    }
}

pub(super) fn assert_err_variant<T: std::fmt::Debug>(
    r: Result<T, TranscodeError>,
    want_display: &str,
    ctx: &str,
) {
    match r {
        Ok(v) => panic!("{ctx}: expected Err({want_display:?}), got Ok({v:?})"),
        Err(e) => {
            assert_eq!(e.to_string(), want_display, "{ctx}: Display mismatch ({e:?})");
            assert!(!e.detail().is_empty(), "{ctx}: empty detail on {e:?}");
        }
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

pub(super) fn gen_u16_bytes(mut seed: u64, count: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let v = (splitmix64(&mut seed) & 0xffff) as u16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub(super) fn gen_f16_scale_bytes(mut seed: u64, count: usize) -> Vec<u8> {
    const SPECIALS: [u16; 12] = [
        0x3c00, 0xbc00, 0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x0400, 0x3800, 0xb800, 0x4200,
        0xc000,
    ];
    let mut out = Vec::with_capacity(count * 2);
    for i in 0..count {
        let bits = if let Some(&s) = SPECIALS.get(i) {
            s
        } else {
            let r = splitmix64(&mut seed);
            let sign = if (r & 1) != 0 { 0x8000u16 } else { 0u16 };
            let exp = (10 + ((r >> 1) % 8)) as u16;
            let man = ((r >> 8) & 0x3ff) as u16;
            sign | (exp << 10) | man
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

pub(super) fn tile_major(
    pack_bytes: &[u8],
    experts: usize,
    it: usize,
    ot: usize,
    n: usize,
) -> Vec<u8> {
    let sub = n * 2;
    let per_e = it * ot * sub;
    let mut out = vec![0u8; pack_bytes.len()];
    for e in 0..experts {
        let eb = e * per_e;
        for pair in 0..(ot / 2) {
            for tk in 0..it {
                for o in 0..2 {
                    let src = eb + (tk * ot + pair * 2 + o) * sub;
                    let dst = eb + ((pair * it + tk) * 2 + o) * sub;
                    out[dst..dst + sub].copy_from_slice(&pack_bytes[src..src + sub]);
                }
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn make_exact_decoder<'a>(
    experts: usize,
    pad_in: usize,
    pad_out: usize,
    orig_in: usize,
    orig_out: usize,
    n_halfwords: u8,
    table: StqTable,
    scope: StqScope,
    window: StqWindow,
    tile_order: StqTileOrder,
    transposed: bool,
    trellis: &'a [u8],
    suh: &'a [u8],
    svh: &'a [u8],
) -> StqDecoder<'a> {
    let it = pad_in / 16;
    let ot = pad_out / 16;
    let n = usize::from(n_halfwords);
    let batched = experts > 1;
    let t_shape: Vec<usize> = match (batched, tile_order) {
        (false, StqTileOrder::Pack) => vec![it, ot, n],
        (true, StqTileOrder::Pack) => vec![experts, it, ot, n],
        (false, StqTileOrder::PairMajor) => vec![ot / 2, it, 2, n],
        (true, StqTileOrder::PairMajor) => vec![experts, ot / 2, it, 2, n],
    };
    let u_shape: Vec<usize> = if batched { vec![experts, pad_in] } else { vec![pad_in] };
    let v_shape: Vec<usize> = if batched { vec![experts, pad_out] } else { vec![pad_out] };
    let desc = StqBankDesc {
        trellis_off: 0,
        suh_off: 0,
        svh_off: 0,
        experts,
        pad_in,
        pad_out,
        orig_in,
        orig_out,
        n_halfwords,
        codebook: table.codebook(),
        table,
        scope,
        window,
        tile_order,
        transposed,
    };
    let stamp = StqStamp {
        codebook: Some(table.codebook().name()),
        table: Some(table.name()),
        digest: Some(table.digest()),
        window: Some(window.text()),
        has_separate_global_scale: false,
    };
    let enclosing_stamp = if scope == StqScope::Pack && table == StqTable::Pair1W18V3 {
        stamp
    } else {
        StqStamp::default()
    };
    must_ok(
        StqDecoder::try_new(StqInput {
            desc,
            buffers: StqBankBuffers::Exact { trellis, suh, svh },
            trellis_dtype: StqTrellisDtype::U16,
            trellis_shape: &t_shape,
            suh_dtype: StqScaleDtype::F16,
            suh_shape: &u_shape,
            svh_dtype: StqScaleDtype::F16,
            svh_shape: &v_shape,
            tensor_stamp: stamp,
            enclosing_stamp,
        }),
        "make_exact_decoder",
    )
}

fn assert_f32_bits_match(got: &[f32], expected_le: &[u8], ctx: &str) {
    assert_eq!(got.len() * 4, expected_le.len(), "{ctx}: byte length mismatch");
    for (i, (&g, chunk)) in got.iter().zip(expected_le.as_chunks::<4>().0.iter()).enumerate() {
        let want = u32::from_le_bytes(*chunk);
        assert!(g.is_finite(), "{ctx}[{i}]: non-finite output {:#010x}", g.to_bits());
        assert_eq!(g.to_bits(), want, "{ctx}[{i}]: got {:#010x} != want {want:#010x}", g.to_bits());
    }
}

pub(super) fn run_exact_killer() {
    ordered_h128_and_folded_scale_witnesses();
    codeword_states_match_bento();
    stock_golden_tiles_and_strips();
    nonfinite_rejections_are_atomic();
}

/// Mutant: F32 FWHT butterfly followed by normalization (`0x3db504f3`), proving divergence on witness.
fn fwht_128_butterfly_mutant(line: &mut [f32; STQ_HAD_DIM]) {
    let mut step = 1usize;
    while step < STQ_HAD_DIM {
        let mut i = 0usize;
        while i < STQ_HAD_DIM {
            for j in 0..step {
                let a = line[i + j];
                let b = line[i + j + step];
                line[i + j] = ieee::add(a, b);
                line[i + j + step] = ieee::sub(a, b);
            }
            i += step * 2;
        }
        step *= 2;
    }
    let scale = f32::from_bits(STQ_HAD_SCALE_BITS);
    for x in line.iter_mut() {
        *x = ieee::mul(*x, scale);
    }
}

fn ordered_h128_and_folded_scale_witnesses() {
    // Witness plane: SPEC1 w15 n16, 128x128, all zero except tile (0,0) final LE halfword = 1.
    let mut trellis = vec![0u8; 8 * 8 * 16 * 2];
    trellis[15 * 2..16 * 2].copy_from_slice(&1u16.to_le_bytes());

    let fill_const = |bits: u16| -> Vec<u8> {
        let mut v = Vec::with_capacity(256);
        for _ in 0..128 {
            v.extend_from_slice(&bits.to_le_bytes());
        }
        v
    };
    let ones = fill_const(0x3c00);

    // 1. Unit scales: ordered H128 gives 0x3c8b_87ff vs F32 butterfly mutant 0x3c8b_8800.
    let dec_unit = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &trellis, &ones, &ones,
    );
    let mut out_unit = vec![0.0_f32; 128 * 128];
    must_ok(dec_unit.try_decode_tile(0, 0, 0, &mut out_unit), "witness unit");
    assert_eq!(out_unit[0].to_bits(), 0x3c8b_87ff);

    // Explicitly run F32 butterfly mutant on the exact same unpacked subtiles -> 0x3c8b_8800.
    let (_, row15) = must_ok(select_row(StqTable::Spec1W15, StqScope::Pack, StqWindow::W15, 16), "row15");
    let mut sub = [0u16; STQ_TILE_ELEMS];
    let mut mut_tile = vec![0.0_f32; STQ_MACRO_ELEMS];
    for tr in 0..8 {
        for tc in 0..8 {
            let off = (tr * 8 + tc) * 32;
            must_ok(unpack_subtile(&trellis[off..off + 32], 16, EffectiveWindow::W15, row15, &mut sub), "mut sub");
            for r in 0..16 {
                for c in 0..16 {
                    mut_tile[(tr * 16 + r) * 128 + tc * 16 + c] = f16_to_f32(sub[r * 16 + c]);
                }
            }
        }
    }
    for c in 0..128 {
        let mut col = [0.0_f32; 128];
        for r in 0..128 {
            col[r] = mut_tile[r * 128 + c];
        }
        fwht_128_butterfly_mutant(&mut col);
        for r in 0..128 {
            mut_tile[r * 128 + c] = col[r];
        }
    }
    for r in 0..128 {
        let mut row = [0.0_f32; 128];
        row.copy_from_slice(&mut_tile[r * 128..(r + 1) * 128]);
        fwht_128_butterfly_mutant(&mut row);
        mut_tile[r * 128..(r + 1) * 128].copy_from_slice(&row);
    }
    assert_eq!(mut_tile[0].to_bits(), 0x3c8b_8800, "butterfly mutant must produce 0x3c8b8800");

    // 2. Folded scale order: suh=0x3c01, svh=0x3e00 -> 0x3cd1_8051 vs sequential mul 0x3cd1_8052.
    let suh_3c01 = fill_const(0x3c01);
    let svh_3e00 = fill_const(0x3e00);
    let dec_scale = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &trellis, &suh_3c01, &svh_3e00,
    );
    let mut out_scale = vec![0.0_f32; 128 * 128];
    must_ok(dec_scale.try_decode_tile(0, 0, 0, &mut out_scale), "witness scale");
    assert_eq!(out_scale[0].to_bits(), 0x3cd1_8051);
    let seq_mutant = ieee::mul(ieee::mul(out_unit[0], f16_to_f32(0x3c01)), f16_to_f32(0x3e00));
    assert_eq!(seq_mutant.to_bits(), 0x3cd1_8052, "sequential scale mutant must produce 0x3cd18052");

    // 3. Subnormal scale: suh=0x0001, svh=64.0 (0x5400) -> F16 [0,0]=0x0001, [0,1]=0x8001.
    let suh_sub = fill_const(0x0001);
    let svh_64 = fill_const(0x5400);
    let dec_sub = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &trellis, &suh_sub, &svh_64,
    );
    let mut out_sub = vec![0.0_f32; 128 * 128];
    let mut out_sub_f16 = vec![0u16; 128 * 128];
    must_ok(dec_sub.try_decode_tile(0, 0, 0, &mut out_sub), "witness subnorm");
    must_ok(try_narrow_f32_to_f16(&out_sub, &mut out_sub_f16), "narrow subnorm");
    assert_eq!(out_sub_f16[0], 0x0001);
    assert_eq!(out_sub_f16[1], 0x8001);

    // 4. Signed zero: suh=0x8000, svh=1.0 -> F32 -0.0 (0x8000_0000) at [0, 2].
    let suh_nz = fill_const(0x8000);
    let dec_nz = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &trellis, &suh_nz, &ones,
    );
    let mut out_nz = vec![0.0_f32; 128 * 128];
    must_ok(dec_nz.try_decode_tile(0, 0, 0, &mut out_nz), "witness negzero");
    assert_eq!(out_nz[2].to_bits(), 0x8000_0000);

    // 5. Max finite scales (0x7bff, 0x7bff): finite F32 0x4c8b_651f + F16 narrow overflow refusal.
    let max_s = fill_const(0x7bff);
    let dec_max = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &trellis, &max_s, &max_s,
    );
    let mut out_max = vec![0.0_f32; 128 * 128];
    must_ok(dec_max.try_decode_tile(0, 0, 0, &mut out_max), "witness max");
    assert_eq!(out_max[0].to_bits(), 0x4c8b_651f);
    let mut sentinel_f16 = vec![0xbeefu16; 128 * 128];
    assert_err_variant(
        try_narrow_f32_to_f16(&out_max, &mut sentinel_f16),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        "F16 overflow on max-scale witness",
    );
    assert!(sentinel_f16.iter().all(|&b| b == 0xbeef), "sentinel modified on F16 overflow");

    // 6. Asymmetric fixture: verify axis order (input first, then output) and prior-line snapshot.
    let asym_t = gen_u16_bytes(0xabcd, 8 * 8 * 16);
    let dec_asym = make_exact_decoder(
        1, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &asym_t, &ones, &ones,
    );
    let mut out_asym = vec![0.0_f32; 128 * 128];
    must_ok(dec_asym.try_decode_tile(0, 0, 0, &mut out_asym), "asym exact");
    let mut rev_tile = vec![0.0_f32; STQ_MACRO_ELEMS];
    for tr in 0..8 {
        for tc in 0..8 {
            let off = (tr * 8 + tc) * 32;
            must_ok(unpack_subtile(&asym_t[off..off + 32], 16, EffectiveWindow::W15, row15, &mut sub), "asym sub");
            for r in 0..16 {
                for c in 0..16 {
                    rev_tile[(tr * 16 + r) * 128 + tc * 16 + c] = f16_to_f32(sub[r * 16 + c]);
                }
            }
        }
    }
    let mut inplace_tile = rev_tile.clone();
    // Mutant A: output axis first, then input axis.
    let (mut li, mut lo) = ([0.0_f32; 128], [0.0_f32; 128]);
    for r in 0..128 {
        li.copy_from_slice(&rev_tile[r * 128..(r + 1) * 128]);
        hadamard128_ordered_f32(&li, &mut lo);
        rev_tile[r * 128..(r + 1) * 128].copy_from_slice(&lo);
    }
    for c in 0..128 {
        for r in 0..128 {
            li[r] = rev_tile[r * 128 + c];
        }
        hadamard128_ordered_f32(&li, &mut lo);
        for r in 0..128 {
            rev_tile[r * 128 + c] = lo[r];
        }
    }
    let rev_diffs = (0..128)
        .flat_map(|ro| (0..128).map(move |ri| (ro, ri)))
        .filter(|&(ro, ri)| rev_tile[ri * 128 + ro].to_bits() != out_asym[ro * 128 + ri].to_bits())
        .count();
    assert!(rev_diffs > 0, "reversing H128 axes must diverge on asymmetric fixture");
    // Mutant B: overwrite line in-place instead of snapshotting.
    for r in 0..128usize {
        let mut acc = 0.0_f32;
        for k in 0..128usize {
            let sign = ((r & k).count_ones() & 1) << 31;
            let h = f32::from_bits(STQ_HAD_SCALE_BITS ^ sign);
            acc = ieee::add(acc, ieee::mul(h, inplace_tile[k * 128]));
        }
        inplace_tile[r * 128] = acc;
    }
    assert_ne!(inplace_tile[128].to_bits(), out_asym[1].to_bits());
}

fn fnv1a64_u16_update(h: &mut u64, v: u16) {
    for b in v.to_le_bytes() {
        *h ^= u64::from(b);
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn codeword_states_match_bento() {
    assert_eq!(FIX_STATES.len(), 195 * 24, "exhaustive state fixture size");
    let tables = StqTable::ALL;
    for chunk in FIX_STATES.as_chunks::<24>().0 {
        let tid = usize::from(chunk[0]);
        let eff_w = chunk[1];
        let n = chunk[2];
        let want_s0 = u16::from_le_bytes([chunk[4], chunk[5]]);
        let want_s1 = u16::from_le_bytes([chunk[6], chunk[7]]);
        let want_s2 = u16::from_le_bytes([chunk[8], chunk[9]]);
        let want_s3 = u16::from_le_bytes([chunk[10], chunk[11]]);
        let want_fnv = u64::from_le_bytes([
            chunk[16], chunk[17], chunk[18], chunk[19], chunk[20], chunk[21], chunk[22], chunk[23],
        ]);
        let tbl = tables[tid];
        let win = match eff_w {
            15 => StqWindow::W15,
            16 => StqWindow::W16,
            18 => StqWindow::W18,
            _ => panic!("unexpected fixture window {eff_w}"),
        };
        let scope = if tbl == StqTable::Pair1V2 { StqScope::Standalone } else { StqScope::Pack };
        let (eff, row) = must_ok(select_row(tbl, scope, win, n), "state sweep select");
        assert_eq!(eff.bits(), eff_w);
        let limit = 1u32 << eff_w;
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        let (mut s0, mut s1, mut s2, mut s3) = (0u16, 0u16, 0u16, 0u16);
        match row {
            StqCodebookRow::Spec1(sr) => {
                for cw in 0..limit {
                    let v = decode_spec1_state(cw, sr);
                    fnv1a64_u16_update(&mut h, v);
                    if cw == 0 { s0 = v; }
                    if cw == 1 { s1 = v; }
                    if cw == 0x1234 { s2 = v; }
                    if cw == limit - 1 { s3 = v; }
                }
            }
            StqCodebookRow::Pair1(pr) => {
                for cw in 0..limit {
                    let [w0, w1] = decode_pair1_state(cw, pr);
                    fnv1a64_u16_update(&mut h, w0);
                    fnv1a64_u16_update(&mut h, w1);
                    if cw == 0 { s0 = w0; s1 = w1; }
                    if cw == limit - 1 { s2 = w0; s3 = w1; }
                }
            }
        }
        assert_eq!((s0, s1, s2, s3), (want_s0, want_s1, want_s2, want_s3), "samples {} W{eff_w} n={n}", tbl.name());
        assert_eq!(h, want_fnv, "exhaustive 2^W FNV mismatch {} W{eff_w} n={n}", tbl.name());
    }

    // W18 high-bit wrap at j=0 and j=127 verified against one-bit-at-a-time ring oracle.
    let tile_w18 = gen_u16_bytes(0xfeed_beef, 48);
    let (_, row_v3) = must_ok(select_row(StqTable::Pair1W18V3, StqScope::Pack, StqWindow::W18, 48), "v3 n48");
    let (_, row_v2) = must_ok(select_row(StqTable::Pair1V2, StqScope::Standalone, StqWindow::W18, 48), "v2 n48");
    let mut sub_v3 = [0u16; STQ_TILE_ELEMS];
    let mut sub_v2 = [0u16; STQ_TILE_ELEMS];
    must_ok(unpack_subtile(&tile_w18, 48, EffectiveWindow::W18, row_v3, &mut sub_v3), "unpack v3");
    must_ok(unpack_subtile(&tile_w18, 48, EffectiveWindow::W18, row_v2, &mut sub_v2), "unpack v2");
    assert_ne!(sub_v3, sub_v2, "n=48 v2 and v3 must diverge");
    for j in [0usize, 127usize] {
        let cw_oracle = extract_state_bit_by_bit(&tile_w18, 48, 2 * j + 1, 18);
        assert_ne!(cw_oracle >> 16, 0, "fixture should exercise high W18 bits or check exact equality");
        let StqCodebookRow::Pair1(pr) = row_v3 else { panic!("expected Pair1") };
        let [w0, w1] = decode_pair1_state(cw_oracle, pr);
        let (r0, c0) = crate::transcode::exl3::trellis::LANE_PERM[2 * j];
        let (r1, c1) = crate::transcode::exl3::trellis::LANE_PERM[2 * j + 1];
        assert_eq!(sub_v3[usize::from(r0) * 16 + usize::from(c0)], w0);
        assert_eq!(sub_v3[usize::from(r1) * 16 + usize::from(c1)], w1);
    }
}

fn stock_golden_tiles_and_strips() {
    // 1. spec1-w15 n16 pack transposed=true [140, 200] padded [256, 256]: verify tiles AND strips!
    let t1 = gen_u16_bytes(0x1001, 16 * 16 * 16);
    let u1 = gen_f16_scale_bytes(0x1002, 256);
    let v1 = gen_f16_scale_bytes(0x1003, 256);
    let dec1 = make_exact_decoder(
        1, 256, 256, 200, 140, 16, StqTable::Spec1W15, StqScope::Standalone, StqWindow::W15,
        StqTileOrder::Pack, true, &t1, &u1, &v1,
    );
    let mut from_strips = vec![0.0_f32; 140 * 200];
    let r0 = must_ok(dec1.try_decode_out_strip(0, 0, SLAB_BUDGET_BYTES, &mut from_strips[..128 * 200]), "strip0");
    let r1 = must_ok(dec1.try_decode_out_strip(0, 128, SLAB_BUDGET_BYTES, &mut from_strips[128 * 200..]), "strip1");
    assert_eq!((r0, r1), (128, 12));
    assert_f32_bits_match(&from_strips, FIX_SPEC1_W15_PACK_T, "spec1-w15 strips vs Bento");

    // Reassemble from 4 clipped tiles and verify 0-ULP slab-cut invariance.
    let mut from_tiles = vec![0.0_f32; 140 * 200];
    for n0 in [0usize, 128] {
        for k0 in [0usize, 128] {
            let co = 140usize.saturating_sub(n0).min(128);
            let ci = 200usize.saturating_sub(k0).min(128);
            let mut tile_out = vec![0.0_f32; co * ci];
            let got_dims = must_ok(dec1.try_decode_tile(0, k0, n0, &mut tile_out), "clipped tile");
            assert_eq!(got_dims, (co, ci));
            for r in 0..co {
                from_tiles[(n0 + r) * 200 + k0..(n0 + r) * 200 + k0 + ci]
                    .copy_from_slice(&tile_out[r * ci..(r + 1) * ci]);
            }
        }
    }
    assert_f32_bits_match(&from_tiles, FIX_SPEC1_W15_PACK_T, "spec1-w15 tiles vs Bento");

    // 2. spec1-w16 n38 pair_major transposed=false orig_shape=[200, 140] -> logical [140, 200].
    let t2_pack = gen_u16_bytes(0x2001, 16 * 16 * 38);
    let t2_pm = tile_major(&t2_pack, 1, 16, 16, 38);
    let u2 = gen_f16_scale_bytes(0x2002, 256);
    let v2 = gen_f16_scale_bytes(0x2003, 256);
    let (_, orig_in2, orig_out2) = must_ok(normalize_standalone_orig_shape(&[200, 140], 256, 256, false), "norm2");
    assert_eq!((orig_in2, orig_out2), (200, 140));
    // Also exercise nonzero Backed offsets for all three buffers.
    let mut t2_off = vec![0x77u8; 37];
    t2_off.extend_from_slice(&t2_pm);
    let mut u2_off = vec![0x88u8; 19];
    u2_off.extend_from_slice(&u2);
    let mut v2_off = vec![0x99u8; 23];
    v2_off.extend_from_slice(&v2);
    let dec2 = must_ok(
        StqDecoder::try_new(StqInput {
            desc: StqBankDesc {
                trellis_off: 37,
                suh_off: 19,
                svh_off: 23,
                experts: 1,
                pad_in: 256,
                pad_out: 256,
                orig_in: orig_in2,
                orig_out: orig_out2,
                n_halfwords: 38,
                codebook: StqCodebook::Spec1,
                table: StqTable::Spec1W16,
                scope: StqScope::Standalone,
                window: StqWindow::W16,
                tile_order: StqTileOrder::PairMajor,
                transposed: false,
            },
            buffers: StqBankBuffers::Backed { trellis: &t2_off, suh: &u2_off, svh: &v2_off },
            trellis_dtype: StqTrellisDtype::U16,
            trellis_shape: &[8, 16, 2, 38],
            suh_dtype: StqScaleDtype::F16,
            suh_shape: &[256],
            svh_dtype: StqScaleDtype::F16,
            svh_shape: &[256],
            tensor_stamp: StqStamp {
                codebook: Some("spec1"),
                table: Some("spec1-w16"),
                digest: Some("a8acacfc"),
                window: Some("16"),
                has_separate_global_scale: false,
            },
            enclosing_stamp: StqStamp::default(),
        }),
        "spec1-w16 off-page",
    );
    let mut out2 = vec![0.0_f32; 140 * 200];
    must_ok(dec2.try_decode_out_strip(0, 0, SLAB_BUDGET_BYTES, &mut out2[..128 * 200]), "w16 s0");
    must_ok(dec2.try_decode_out_strip(0, 128, SLAB_BUDGET_BYTES, &mut out2[128 * 200..]), "w16 s1");
    assert_f32_bits_match(&out2, FIX_SPEC1_W16_PM_NT, "spec1-w16 pm nt vs Bento");

    // 3. pair1-w16-v1 n48 pair_major E=2 distinct scales.
    let t3_pm = tile_major(&gen_u16_bytes(0x3001, 2 * 8 * 8 * 48), 2, 8, 8, 48);
    let u3 = gen_f16_scale_bytes(0x3002, 2 * 128);
    let v3 = gen_f16_scale_bytes(0x3003, 2 * 128);
    let dec3 = make_exact_decoder(
        2, 128, 128, 128, 128, 48, StqTable::Pair1W16V1, StqScope::Standalone, StqWindow::W16,
        StqTileOrder::PairMajor, true, &t3_pm, &u3, &v3,
    );
    let mut out3 = vec![0.0_f32; 2 * 128 * 128];
    must_ok(dec3.try_decode_out_strip(0, 0, SLAB_BUDGET_BYTES, &mut out3[..128 * 128]), "v1 e0");
    must_ok(dec3.try_decode_out_strip(1, 0, SLAB_BUDGET_BYTES, &mut out3[128 * 128..]), "v1 e1");
    assert_f32_bits_match(&out3, FIX_PAIR1_V1_PM_2E, "pair1-w16-v1 E=2 vs Bento");

    // 4 & 5. pair1-w18-v3 vs pair1-v2 at n=48 W18 (same bytes, distinct Bento goldens!).
    let t4_pack = gen_u16_bytes(0x4001, 8 * 8 * 48);
    let t4_pm = tile_major(&t4_pack, 1, 8, 8, 48);
    let u4 = gen_f16_scale_bytes(0x4002, 128);
    let v4 = gen_f16_scale_bytes(0x4003, 128);
    let dec4 = make_exact_decoder(
        1, 128, 128, 128, 128, 48, StqTable::Pair1W18V3, StqScope::Standalone, StqWindow::W18,
        StqTileOrder::PairMajor, true, &t4_pm, &u4, &v4,
    );
    let dec5 = make_exact_decoder(
        1, 128, 128, 128, 128, 48, StqTable::Pair1V2, StqScope::Standalone, StqWindow::W18,
        StqTileOrder::Pack, false, &t4_pack, &u4, &v4,
    );
    let mut out4 = vec![0.0_f32; 128 * 128];
    let mut out5 = vec![0.0_f32; 128 * 128];
    must_ok(dec4.try_decode_tile(0, 0, 0, &mut out4), "v3 n48");
    must_ok(dec5.try_decode_tile(0, 0, 0, &mut out5), "v2 w18 n48");
    assert_f32_bits_match(&out4, FIX_PAIR1_V3_PM_N48, "pair1-w18-v3 n48 vs Bento");
    assert_f32_bits_match(&out5, FIX_PAIR1_V2_W18_N48, "pair1-v2 w18 n48 vs Bento");
    assert_ne!(
        out4.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        out5.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
    );

    // 6. pair1-v2 W16 n=22 pair_major.
    let t6_pm = tile_major(&gen_u16_bytes(0x5001, 8 * 8 * 22), 1, 8, 8, 22);
    let u6 = gen_f16_scale_bytes(0x5002, 128);
    let v6 = gen_f16_scale_bytes(0x5003, 128);
    let dec6 = make_exact_decoder(
        1, 128, 128, 128, 128, 22, StqTable::Pair1V2, StqScope::Standalone, StqWindow::W16,
        StqTileOrder::PairMajor, true, &t6_pm, &u6, &v6,
    );
    let mut out6 = vec![0.0_f32; 128 * 128];
    must_ok(dec6.try_decode_tile(0, 0, 0, &mut out6), "v2 w16 n22");
    assert_f32_bits_match(&out6, FIX_PAIR1_V2_W16_N22, "pair1-v2 w16 n22 vs Bento");
}

fn nonfinite_rejections_are_atomic() {
    // 256x256 padded -> [140, 200] logical: poison scales outside first tile AND inside pad lane!
    let t = gen_u16_bytes(0x6001, 16 * 16 * 16);
    let u_base = gen_f16_scale_bytes(0x6002, 256);
    let v_base = gen_f16_scale_bytes(0x6003, 256);
    let sentinel = f32::from_bits(0x4123_4567);

    for bad_bits in [0x7c00u16, 0xfc00, 0x7e01, 0x7c01] {
        for &(plane, lane) in &[("suh", 0usize), ("suh", 130), ("suh", 250), ("svh", 0), ("svh", 250)] {
            let mut u = u_base.clone();
            let mut v = v_base.clone();
            if plane == "suh" {
                u[lane * 2..lane * 2 + 2].copy_from_slice(&bad_bits.to_le_bytes());
            } else {
                v[lane * 2..lane * 2 + 2].copy_from_slice(&bad_bits.to_le_bytes());
            }
            let dec = make_exact_decoder(
                1, 256, 256, 200, 140, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
                StqTileOrder::Pack, true, &t, &u, &v,
            );
            let mut tile_buf = vec![sentinel; 128 * 128];
            assert_err_variant(
                dec.try_decode_tile(0, 0, 0, &mut tile_buf),
                ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
                &format!("poison {plane}[{lane}]={bad_bits:#06x} tile"),
            );
            assert!(tile_buf.iter().all(|x| x.to_bits() == sentinel.to_bits()));
            let mut strip_buf = vec![sentinel; 128 * 200];
            assert_err_variant(
                dec.try_decode_out_strip(0, 0, SLAB_BUDGET_BYTES, &mut strip_buf),
                ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
                &format!("poison {plane}[{lane}]={bad_bits:#06x} strip"),
            );
            assert!(strip_buf.iter().all(|x| x.to_bits() == sentinel.to_bits()));
        }
    }

    // Multi-expert active-plane isolation: poisoned expert 1 refuses atomically while expert 0 succeeds.
    let t2e = gen_u16_bytes(0x6101, 2 * 8 * 8 * 16);
    let mut u2e = gen_f16_scale_bytes(0x6102, 2 * 128);
    let v2e = gen_f16_scale_bytes(0x6103, 2 * 128);
    u2e[(128 + 127) * 2..(128 + 128) * 2].copy_from_slice(&0x7c01u16.to_le_bytes());
    let dec2e = make_exact_decoder(
        2, 128, 128, 128, 128, 16, StqTable::Spec1W15, StqScope::Pack, StqWindow::W15,
        StqTileOrder::Pack, true, &t2e, &u2e, &v2e,
    );
    let mut ok_e0 = vec![0.0_f32; 128 * 128];
    must_ok(dec2e.try_decode_tile(0, 0, 0, &mut ok_e0), "finite expert 0 ok");
    let mut sent_e1 = vec![sentinel; 128 * 128];
    assert_err_variant(
        dec2e.try_decode_tile(1, 0, 0, &mut sent_e1),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        "poisoned expert 1 sNaN",
    );
    assert!(sent_e1.iter().all(|x| x.to_bits() == sentinel.to_bits()));

    // F16 & BF16 narrowing: RNE ties, signed zero, non-finite source, and finite overflow atomicity.
    let src_ok = [0.0_f32, -0.0_f32, 1.0 + f32::from_bits(0x3a00_0000), f32::from_bits(0x3f80_8000)];
    let mut dst_f16 = [0u16; 4];
    let mut dst_bf16 = [0u16; 4];
    must_ok(try_narrow_f32_to_f16(&src_ok, &mut dst_f16), "f16 narrow ok");
    must_ok(try_narrow_f32_to_bf16(&src_ok, &mut dst_bf16), "bf16 narrow ok");
    assert_eq!(dst_f16[0], 0x0000);
    assert_eq!(dst_f16[1], 0x8000);
    assert_eq!(dst_f16[2], f32_to_f16(src_ok[2]));
    assert_eq!(dst_bf16[1], 0x8000);
    assert_eq!(dst_bf16[3], f32_to_bf16(src_ok[3]));

    let mut sent16 = [0xaaaa_u16; 2];
    assert_err_variant(
        try_narrow_f32_to_f16(&[1.0_f32, 65520.0_f32], &mut sent16),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        "F16 overflow tie",
    );
    assert_eq!(sent16, [0xaaaa, 0xaaaa]);
    assert_err_variant(
        try_narrow_f32_to_bf16(&[1.0_f32, f32::MAX], &mut sent16),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        "BF16 overflow on f32::MAX",
    );
    assert_eq!(sent16, [0xaaaa, 0xaaaa]);
    assert_err_variant(
        try_narrow_f32_to_bf16(&[1.0_f32, f32::NAN], &mut sent16),
        ERR_NON_FINITE_DECODED_WEIGHT_OR_SCALE,
        "BF16 NaN input",
    );
    assert_eq!(sent16, [0xaaaa, 0xaaaa]);
}
