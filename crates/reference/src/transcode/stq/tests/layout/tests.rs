//! Mandatory CPU-only `transcode::stq::layout_killer` suite covering all 5 table digests,
//! strict admission/stamp reconciliation, circular bit-ring shifts, Pack == PairMajor parity,
//! naming/pad/Mistral-5 helpers, checked geometry/overflow bounds, and budget atomicity.

use super::super::*;
use super::digest::{compute_table_digest, hex_lower, sha256, unpack_subtile_bit_oracle};
use super::{
    assert_err_variant, gen_f16_scale_bytes, gen_u16_bytes, make_exact_decoder, must_ok,
    tile_major,
};
use crate::transcode::exl3::trellis::LANE_PERM;
use crate::transcode::{
    ERR_INVALID_STQ_TENSOR_LAYOUT, ERR_STQ_CODEBOOK_TABLE_MISMATCH,
    ERR_UNSUPPORTED_SEPARATE_STQ_GLOBAL_SCALE, ERR_UNSUPPORTED_STQ_CODEBOOK,
};

pub(super) fn run_layout_killer() {
    five_table_digests_and_admission();
    circular_shifts_and_tile_order();
    tensor_names_and_pad_layout();
    checked_geometry_and_budget_are_atomic();
}

fn stamp(
    codebook: Option<&'static str>,
    table: Option<&'static str>,
    digest: Option<&'static str>,
    window: Option<&'static str>,
) -> StqStamp<'static> {
    StqStamp { codebook, table, digest, window, has_separate_global_scale: false }
}

fn five_table_digests_and_admission() {
    // Self-check buffer-only SHA-256 against NIST FIPS 180-4 vectors.
    assert_eq!(
        hex_lower(&sha256(b"")),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex_lower(&sha256(b"abc")),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );

    // Verify all 5 canonical table digests, row counts, and endpoint rows.
    let expected = [
        (StqTable::Spec1W15, "37f72431", 57usize, 16u8, 128u8),
        (StqTable::Spec1W16, "a8acacfc", 57, 16, 128),
        (StqTable::Pair1W16V1, "c089b4eb", 21, 24, 64),
        (StqTable::Pair1W18V3, "9ed5fd49", 25, 32, 80),
        (StqTable::Pair1V2, "8ce0c41f", 33, 16, 80),
    ];
    for (tbl, want_digest, want_rows, lo, hi) in expected {
        assert_eq!(tbl.digest(), want_digest);
        assert_eq!(tbl.row_count(), want_rows);
        assert_eq!(tbl.n_lo(), lo);
        assert_eq!(tbl.n_hi(), hi);
        assert_eq!(compute_table_digest(tbl), want_digest, "digest mismatch for {}", tbl.name());
        assert!(tbl.row_fields(lo).is_some());
        assert!(tbl.row_fields(hi).is_some());
        assert!(tbl.row_fields(lo - 2).is_none());
        if hi < 128 {
            assert!(tbl.row_fields(hi + 2).is_none());
        }
    }

    // pair1-w18-v3 n=48 W18 allow (dual config+shard stamps in Pack; single stamp in Standalone)
    // + mandatory bidirectional table/digest checks.
    let v3_full = stamp(Some("pair1"), Some("pair1-w18-v3"), Some("9ed5fd49"), Some("18"));
    let v3_shard_min = stamp(None, Some("pair1-w18-v3"), Some("9ed5fd49"), None);
    let v3_ok = must_ok(
        resolve_stq_codebook(StqScope::Pack, 48, v3_full, v3_full),
        "v3 valid dual-stamp pack",
    );
    assert_eq!(v3_ok.table, StqTable::Pair1W18V3);
    assert_eq!(v3_ok.effective_window, EffectiveWindow::W18);
    let v3_ok_min_shard = must_ok(
        resolve_stq_codebook(StqScope::Pack, 48, v3_full, v3_shard_min),
        "v3 valid pack with minimal shard table+digest",
    );
    assert_eq!(v3_ok_min_shard.table, StqTable::Pair1W18V3);
    let v3_standalone = must_ok(
        resolve_stq_codebook(StqScope::Standalone, 48, v3_full, StqStamp::default()),
        "v3 valid single-stamp standalone",
    );
    assert_eq!(v3_standalone.table, StqTable::Pair1W18V3);
    must_ok(
        check_pack_shard_v3_stamp(StqTable::Pair1W18V3, Some("pair1-w18-v3"), Some("9ed5fd49")),
        "pack shard v3 bidirectional ok",
    );
    assert_err_variant(
        check_pack_shard_v3_stamp(StqTable::Pair1W18V3, Some("pair1-w18-v3"), None),
        ERR_STQ_CODEBOOK_TABLE_MISMATCH,
        "v3 shard missing digest",
    );
    assert_err_variant(
        check_pack_shard_v3_stamp(StqTable::Pair1W16V1, None, Some("9ed5fd49")),
        ERR_STQ_CODEBOOK_TABLE_MISMATCH,
        "v1 shard carrying v3 digest",
    );

    // v3 missing digest, wrong digest, digest-only, contradictory stamps, wrong windows.
    for (lbl, t, e) in [
        (
            "v3 missing digest",
            stamp(Some("pair1"), Some("pair1-w18-v3"), None, Some("18")),
            StqStamp::default(),
        ),
        (
            "v3 wrong digest",
            stamp(Some("pair1"), Some("pair1-w18-v3"), Some("deadbeef"), Some("18")),
            StqStamp::default(),
        ),
        (
            "v3 digest without table",
            stamp(Some("pair1"), None, Some("9ed5fd49"), Some("18")),
            StqStamp::default(),
        ),
        (
            "v3 digest paired with v1 table",
            stamp(Some("pair1"), Some("pair1-w16-v1"), Some("9ed5fd49"), Some("16")),
            StqStamp::default(),
        ),
        (
            "contradictory tensor vs enclosing table",
            stamp(Some("pair1"), Some("pair1-w18-v3"), Some("9ed5fd49"), Some("18")),
            stamp(Some("pair1"), Some("pair1-w16-v1"), None, Some("18")),
        ),
        (
            "contradictory tensor vs enclosing digest",
            stamp(Some("pair1"), Some("pair1-w18-v3"), Some("9ed5fd49"), Some("18")),
            stamp(Some("pair1"), Some("pair1-w18-v3"), Some("c089b4eb"), Some("18")),
        ),
        (
            "contradictory tensor vs enclosing family",
            stamp(Some("pair1"), Some("pair1-w18-v3"), Some("9ed5fd49"), Some("18")),
            stamp(Some("spec1"), None, None, None),
        ),
        (
            "contradictory tensor vs enclosing window",
            stamp(Some("spec1"), Some("spec1-w15"), Some("37f72431"), Some("15")),
            stamp(Some("spec1"), Some("spec1-w15"), Some("37f72431"), Some("16")),
        ),
        (
            "superseded spec1-w15 digest 2ac2594d",
            stamp(Some("spec1"), Some("spec1-w15"), Some("2ac2594d"), Some("15")),
            StqStamp::default(),
        ),
        (
            "superseded spec1-w16 digest 753ffa03",
            stamp(Some("spec1"), Some("spec1-w16"), Some("753ffa03"), Some("16")),
            StqStamp::default(),
        ),
        (
            "v2 missing mandatory digest",
            stamp(Some("pair1"), Some("pair1-v2"), None, Some("16")),
            StqStamp::default(),
        ),
        (
            "v2 digest without table",
            stamp(Some("pair1"), None, Some("8ce0c41f"), Some("16")),
            StqStamp::default(),
        ),
    ] {
        assert_err_variant(
            resolve_stq_codebook(StqScope::Standalone, 48, t, e),
            ERR_STQ_CODEBOOK_TABLE_MISMATCH,
            lbl,
        );
    }

    // Legacy unstamped pair1 W16 admitted; legacy v1 W18 at n=48 refused; v2 pack refused.
    let v1_implicit = must_ok(
        resolve_stq_codebook(
            StqScope::Pack,
            48,
            stamp(Some("pair1"), None, None, None),
            StqStamp::default(),
        ),
        "unstamped legacy pair1 W16",
    );
    assert_eq!(v1_implicit.table, StqTable::Pair1W16V1);
    assert_eq!(v1_implicit.effective_window, EffectiveWindow::W16);

    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Pack,
            48,
            stamp(Some("pair1"), Some("pair1-w16-v1"), Some("c089b4eb"), Some("18")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "legacy v1 W18 collision refused",
    );
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Pack,
            44,
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "pair1-v2 pack scope refused",
    );

    // pair1-v2 standalone: explicit W18 at n=44/46 allowed, mixed 16+18 splits at n=46->W16 / n=48->W18,
    // W16@48 refused, mixed-conflict W18@44 under enclosing 16+18 refused.
    let v2_w18_44 = must_ok(
        resolve_stq_codebook(
            StqScope::Standalone,
            44,
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("18")),
            stamp(Some("mixed"), None, None, None),
        ),
        "v2 explicit W18 at n=44",
    );
    assert_eq!(v2_w18_44.effective_window, EffectiveWindow::W18);
    let v2_mix_46 = must_ok(
        resolve_stq_codebook(
            StqScope::Standalone,
            46,
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16")),
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16+18")),
        ),
        "v2 mixed 16+18 at n=46 -> W16",
    );
    assert_eq!(v2_mix_46.effective_window, EffectiveWindow::W16);
    let v2_mix_48 = must_ok(
        resolve_stq_codebook(
            StqScope::Standalone,
            48,
            stamp(Some("pair1"), Some("pair1-v2"), None, None),
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16+18")),
        ),
        "v2 mixed 16+18 at n=48 -> W18",
    );
    assert_eq!(v2_mix_48.effective_window, EffectiveWindow::W18);
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Standalone,
            48,
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "v2 W16@48 refused",
    );
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Standalone,
            44,
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("18")),
            stamp(Some("pair1"), Some("pair1-v2"), Some("8ce0c41f"), Some("16+18")),
        ),
        ERR_STQ_CODEBOOK_TABLE_MISMATCH,
        "v2 tensor W18 conflicts with enclosing 16+18 at n=44",
    );

    // Retired families, partial tables, mismatched SPEC1 windows (8..=14 + cross), absent SPEC1 table.
    for retired in ["std1", "mcg", "mul1", "alpha", "andonly", "s1", "dd1", "beta", "sushi1", "cantona", "exs", "mixed"] {
        assert_err_variant(
            resolve_stq_codebook(
                StqScope::Standalone,
                32,
                stamp(Some(retired), None, None, Some("16")),
                StqStamp::default(),
            ),
            ERR_UNSUPPORTED_STQ_CODEBOOK,
            retired,
        );
    }
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Pack,
            32,
            stamp(Some("spec1"), Some("spec1-w15-partial"), Some("37f72431"), Some("15")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "partial table refused",
    );
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Pack,
            32,
            stamp(Some("spec1"), None, None, Some("15")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "absent required SPEC1 table",
    );
    for w in ["8", "9", "10", "11", "12", "13", "14", "16", "18"] {
        assert_err_variant(
            resolve_stq_codebook(
                StqScope::Pack,
                32,
                stamp(Some("spec1"), Some("spec1-w15"), Some("37f72431"), Some(w)),
                StqStamp::default(),
            ),
            ERR_UNSUPPORTED_STQ_CODEBOOK,
            w,
        );
    }
    assert_err_variant(
        resolve_stq_codebook(
            StqScope::Pack,
            32,
            stamp(Some("spec1"), Some("spec1-w16"), Some("a8acacfc"), Some("15")),
            StqStamp::default(),
        ),
        ERR_UNSUPPORTED_STQ_CODEBOOK,
        "spec1-w16 cross-window W15",
    );

    // Separate global scale refusal.
    let sep_stamp = StqStamp {
        codebook: Some("spec1"),
        table: Some("spec1-w15"),
        digest: Some("37f72431"),
        window: Some("15"),
        has_separate_global_scale: true,
    };
    assert_err_variant(
        resolve_stq_codebook(StqScope::Pack, 16, sep_stamp, StqStamp::default()),
        ERR_UNSUPPORTED_SEPARATE_STQ_GLOBAL_SCALE,
        "separate global scale refused",
    );
}

fn circular_shifts_and_tile_order() {
    // Verify LANE_PERM is a complete 256-slot bijection onto 16x16.
    let mut seen = [false; 256];
    for &(r, c) in &LANE_PERM {
        assert!(r < 16 && c < 16);
        let idx = usize::from(r) * 16 + usize::from(c);
        assert!(!seen[idx], "duplicate LANE_PERM slot ({r}, {c})");
        seen[idx] = true;
    }
    assert!(seen.iter().all(|&b| b));

    // Exercise debug-build circular shifts across fractional & integer rates against bit oracle.
    let rates = [16u8, 18, 22, 24, 38, 44, 46, 48, 80, 128];
    for &n in &rates {
        let tile = gen_u16_bytes(0x7000 + u64::from(n), usize::from(n));
        // SPEC1 W15 & W16
        for (tbl, win) in [(StqTable::Spec1W15, StqWindow::W15), (StqTable::Spec1W16, StqWindow::W16)] {
            let (eff, row) = must_ok(select_row(tbl, StqScope::Pack, win, n), "spec1 select");
            let mut got = [0u16; STQ_TILE_ELEMS];
            must_ok(unpack_subtile(&tile, n, eff, row, &mut got), "spec1 unpack");
            let want = unpack_subtile_bit_oracle(&tile, usize::from(n), eff, row);
            assert_eq!(got, want, "SPEC1 ring mismatch at n={n}, win={eff:?}");
        }
        // PAIR1 W16 (v2)
        if n <= 46 {
            let (eff, row) = must_ok(select_row(StqTable::Pair1V2, StqScope::Standalone, StqWindow::W16, n), "v2 w16");
            let mut got = [0u16; STQ_TILE_ELEMS];
            must_ok(unpack_subtile(&tile, n, eff, row, &mut got), "pair1 w16 unpack");
            let want = unpack_subtile_bit_oracle(&tile, usize::from(n), eff, row);
            assert_eq!(got, want, "PAIR1 W16 ring mismatch at n={n}");
        }
        // PAIR1 W18 (v3)
        if (32..=80).contains(&n) {
            let (eff, row) = must_ok(select_row(StqTable::Pair1W18V3, StqScope::Pack, StqWindow::W18, n), "v3 w18");
            let mut got = [0u16; STQ_TILE_ELEMS];
            must_ok(unpack_subtile(&tile, n, eff, row, &mut got), "pair1 w18 unpack");
            let want = unpack_subtile_bit_oracle(&tile, usize::from(n), eff, row);
            assert_eq!(got, want, "PAIR1 W18 ring mismatch at n={n}");
        }
    }

    // Refuse odd and out-of-range n as layout errors.
    for bad_n in [14u8, 41, 130] {
        assert_err_variant(validate_n_halfwords(bad_n), ERR_INVALID_STQ_TENSOR_LAYOUT, "bad n");
        let dummy = vec![0u8; usize::from(bad_n) * 2];
        let mut out = [0u16; STQ_TILE_ELEMS];
        let (_, row) = must_ok(select_row(StqTable::Spec1W15, StqScope::Pack, StqWindow::W15, 16), "row");
        assert_err_variant(
            unpack_subtile(&dummy, bad_n, EffectiveWindow::W15, row, &mut out),
            ERR_INVALID_STQ_TENSOR_LAYOUT,
            "unpack bad n",
        );
    }

    // Pack == PairMajor raw F32 bits across E=2 (pad-free exact + off-page Backed at offset 13).
    let (e, pin, pout, n) = (2usize, 128usize, 128usize, 48u8);
    let t_pack = gen_u16_bytes(0x8801, e * 8 * 8 * usize::from(n));
    let t_pm = tile_major(&t_pack, e, 8, 8, usize::from(n));
    let suh = gen_f16_scale_bytes(0x8802, e * pin);
    let svh = gen_f16_scale_bytes(0x8803, e * pout);
    let dec_pack = make_exact_decoder(
        e, pin, pout, pin, pout, n, StqTable::Pair1W18V3, StqScope::Pack, StqWindow::W18,
        StqTileOrder::Pack, true, &t_pack, &suh, &svh,
    );
    let dec_pm = make_exact_decoder(
        e, pin, pout, pin, pout, n, StqTable::Pair1W18V3, StqScope::Pack, StqWindow::W18,
        StqTileOrder::PairMajor, true, &t_pm, &suh, &svh,
    );
    // Off-page Backed PairMajor starting at byte offset 13.
    let mut backed_pm = vec![0xa5u8; 13];
    backed_pm.extend_from_slice(&t_pm);
    backed_pm.extend_from_slice(&[0x5au8; 7]);
    let desc_off = StqBankDesc {
        trellis_off: 13,
        suh_off: 0,
        svh_off: 0,
        experts: e,
        pad_in: pin,
        pad_out: pout,
        orig_in: pin,
        orig_out: pout,
        n_halfwords: n,
        codebook: StqCodebook::Pair1,
        table: StqTable::Pair1W18V3,
        scope: StqScope::Pack,
        window: StqWindow::W18,
        tile_order: StqTileOrder::PairMajor,
        transposed: true,
    };
    let v3_full = stamp(Some("pair1"), Some("pair1-w18-v3"), Some("9ed5fd49"), Some("18"));
    let v3_no_digest = stamp(Some("pair1"), Some("pair1-w18-v3"), None, Some("18"));
    let v3_no_table = stamp(Some("pair1"), None, Some("9ed5fd49"), Some("18"));
    let off_base = StqInput {
        desc: desc_off,
        buffers: StqBankBuffers::Backed { trellis: &backed_pm, suh: &suh, svh: &svh },
        trellis_dtype: StqTrellisDtype::U16,
        trellis_shape: &[e, 4, 8, 2, usize::from(n)],
        suh_dtype: StqScaleDtype::F16,
        suh_shape: &[e, pin],
        svh_dtype: StqScaleDtype::F16,
        svh_shape: &[e, pout],
        tensor_stamp: v3_full,
        enclosing_stamp: v3_full,
    };
    let dec_pm_off = must_ok(StqDecoder::try_new(off_base), "off-page PairMajor decoder");
    // Pack-scope StqDecoder::try_new enforces dual v3 stamps on BOTH config/tensor and shard.
    must_ok(
        StqDecoder::try_new(StqInput {
            enclosing_stamp: stamp(None, Some("pair1-w18-v3"), Some("9ed5fd49"), None),
            ..off_base
        }),
        "pack v3 with minimal shard table+digest",
    );
    for (lbl, t_st, e_st) in [
        ("pack v3 missing shard stamp", v3_full, StqStamp::default()),
        ("pack v3 missing config stamp", StqStamp::default(), v3_full),
        ("pack v3 missing shard digest", v3_full, v3_no_digest),
        ("pack v3 missing config digest", v3_no_digest, v3_full),
        ("pack v3 missing shard table", v3_full, v3_no_table),
        ("pack v3 missing config table", v3_no_table, v3_full),
        ("pack v3 bare legacy config + v3 shard", stamp(Some("pair1"), None, None, Some("16")), v3_full),
    ] {
        assert_err_variant(
            StqDecoder::try_new(StqInput { tensor_stamp: t_st, enclosing_stamp: e_st, ..off_base }),
            ERR_STQ_CODEBOOK_TABLE_MISMATCH,
            lbl,
        );
    }
    // Standalone single-stamp v3 and Pack legacy pair1-w16-v1 remain admitted via try_new.
    must_ok(
        StqDecoder::try_new(StqInput {
            desc: StqBankDesc { scope: StqScope::Standalone, ..desc_off },
            enclosing_stamp: StqStamp::default(),
            ..off_base
        }),
        "standalone single-stamp v3 try_new",
    );
    must_ok(
        StqDecoder::try_new(StqInput {
            desc: StqBankDesc { table: StqTable::Pair1W16V1, window: StqWindow::W16, ..desc_off },
            tensor_stamp: stamp(Some("pair1"), None, None, None),
            enclosing_stamp: StqStamp::default(),
            ..off_base
        }),
        "pack legacy unstamped pair1-w16-v1 try_new",
    );
    for expert in 0..e {
        let mut out_pack = vec![0.0_f32; pin * pout];
        let mut out_pm = vec![0.0_f32; pin * pout];
        let mut out_off = vec![0.0_f32; pin * pout];
        must_ok(dec_pack.try_decode_out_strip(expert, 0, SLAB_BUDGET_BYTES, &mut out_pack), "pack");
        must_ok(dec_pm.try_decode_out_strip(expert, 0, SLAB_BUDGET_BYTES, &mut out_pm), "pm");
        must_ok(dec_pm_off.try_decode_out_strip(expert, 0, SLAB_BUDGET_BYTES, &mut out_off), "pm off");
        let b_pack: Vec<u32> = out_pack.iter().map(|v| v.to_bits()).collect();
        let b_pm: Vec<u32> = out_pm.iter().map(|v| v.to_bits()).collect();
        let b_off: Vec<u32> = out_off.iter().map(|v| v.to_bits()).collect();
        assert_eq!(b_pack, b_pm, "Pack != PairMajor at expert {expert}");
        assert_eq!(b_pack, b_off, "Pack != off-page PairMajor at expert {expert}");
    }
}

fn tensor_names_and_pad_layout() {
    // Pad classifier: U8[1]/[16383] pass; [0]/[16384]/F16/2D fail; ordinary passes through.
    assert!(must_ok(is_stq_pad_tensor("__pad__.shard.0", "U8", &[1]), "pad 1"));
    assert!(must_ok(is_stq_pad_tensor("__pad__.shard.9", "U8", &[16_383]), "pad 16383"));
    assert!(!must_ok(is_stq_pad_tensor("model.embed_tokens.weight", "BF16", &[1024, 128]), "ordinary"));
    for (lbl, dt, sh) in [
        ("pad 0", "U8", &[0usize][..]),
        ("pad 16384", "U8", &[16_384][..]),
        ("pad F16", "F16", &[8][..]),
        ("pad 2D", "U8", &[1, 8][..]),
    ] {
        assert_err_variant(is_stq_pad_tensor("__pad__.bad.0", dt, sh), ERR_INVALID_STQ_TENSOR_LAYOUT, lbl);
    }

    // Classify dense, routed, MTP, standalone, Mistral-5, ordinary, and bad names.
    assert!(matches!(
        must_ok(classify_stq_tensor_name("model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis_pm"), "routed"),
        Some(StqTensorKind::RoutedMoe { prefix: "model", layer: 3, is_mtp: false, proj: StqRoutedProj::Gate, group: Some(0), role: StqTensorRole::TrellisPm })
    ));
    assert!(matches!(
        must_ok(classify_stq_tensor_name("language_model.mtp.layers.0.mlp.switch_mlp.down_proj.suh"), "qwen4 mtp"),
        Some(StqTensorKind::RoutedMoe { prefix: "language_model.mtp", layer: 0, is_mtp: true, proj: StqRoutedProj::Down, group: None, role: StqTensorRole::Suh })
    ));
    assert!(matches!(
        must_ok(classify_stq_tensor_name("mtp.1.mlp.switch_mlp.up_proj.g31.svh"), "dspark mtp g31"),
        Some(StqTensorKind::RoutedMoe { prefix: "mtp", layer: 1, is_mtp: true, proj: StqRoutedProj::Up, group: Some(31), role: StqTensorRole::Svh })
    ));
    assert!(matches!(
        must_ok(classify_stq_tensor_name("model.layers.0.self_attn.q_proj.trellis"), "dense"),
        Some(StqTensorKind::DenseOrStandalone { base: "model.layers.0.self_attn.q_proj", role: StqTensorRole::Trellis })
    ));
    assert!(matches!(
        must_ok(classify_stq_tensor_name("layers.0.experts.pair1_meta"), "m5 meta"),
        Some(StqTensorKind::Mistral5Pair1Meta { prefix: "layers.0" })
    ));
    assert!(matches!(
        must_ok(classify_stq_tensor_name("g31.w2.trellis_pm"), "m5 g31"),
        Some(StqTensorKind::Mistral5Group { prefix: "", group: 31, proj: StqMistral5Proj::W2, role: StqTensorRole::TrellisPm })
    ));
    assert_eq!(must_ok(classify_stq_tensor_name("model.norm.weight"), "ordinary"), None);

    for bad_name in [
        "__pad__.x.0",
        "model.layers.0.mlp.switch_mlp.gate_proj.g01.trellis",
        "model.layers.0.mlp.switch_mlp.gate_proj.g32.trellis",
        "model.layers.0.mlp.switch_mlp.gate_proj.suh_pm",
        "g01.w1.trellis_pm",
        "g32.w1.trellis_pm",
        "g0.w1.trellis",
    ] {
        assert_err_variant(classify_stq_tensor_name(bad_name), ERR_INVALID_STQ_TENSOR_LAYOUT, bad_name);
    }

    // Routed layer group validation: valid g0/g1, valid contiguous g0..g31, and invalid variants.
    let mut g32_names: Vec<String> = Vec::new();
    for g in 0..32usize {
        for p in ["gate_proj", "up_proj", "down_proj"] {
            g32_names.push(format!("model.layers.0.mlp.switch_mlp.{p}.g{g}.trellis_pm"));
            g32_names.push(format!("model.layers.0.mlp.switch_mlp.{p}.g{g}.suh"));
            g32_names.push(format!("model.layers.0.mlp.switch_mlp.{p}.g{g}.svh"));
        }
    }
    let pm_sh = [2usize, 4, 8, 2, 32];
    let s_sh = [2usize, 128];
    let g32_entries: Vec<StqLayerEntry<'_>> = g32_names
        .iter()
        .map(|name| {
            if name.ends_with(".trellis_pm") {
                StqLayerEntry { name, dtype: "U16", shape: &pm_sh }
            } else {
                StqLayerEntry { name, dtype: "F16", shape: &s_sh }
            }
        })
        .collect();
    let sum32 = must_ok(validate_routed_moe_layer_entries(&g32_entries), "contiguous g0..g31");
    assert!(sum32.grouped && sum32.group_count == 32 && sum32.tile_order == StqTileOrder::PairMajor);

    // Gap (g0 + g2 without g1), duplicate, orphan, mixed grouped/ungrouped, mixed order, wrong dtype.
    let g0_ok = &g32_entries[..9];
    let sum1 = must_ok(validate_routed_moe_layer_entries(g0_ok), "valid g0");
    assert_eq!(sum1.group_count, 1);
    let mut with_gap = g0_ok.to_vec();
    with_gap.extend_from_slice(&g32_entries[18..27]); // g2
    assert_err_variant(validate_routed_moe_layer_entries(&with_gap), ERR_INVALID_STQ_TENSOR_LAYOUT, "gap g0+g2");
    let mut with_dup = g0_ok.to_vec();
    with_dup.push(g0_ok[0]);
    assert_err_variant(validate_routed_moe_layer_entries(&with_dup), ERR_INVALID_STQ_TENSOR_LAYOUT, "dup role");
    assert_err_variant(validate_routed_moe_layer_entries(&g0_ok[..8]), ERR_INVALID_STQ_TENSOR_LAYOUT, "orphan group");
    let mut mixed_grp = g0_ok.to_vec();
    mixed_grp.push(StqLayerEntry { name: "model.layers.0.mlp.switch_mlp.gate_proj.trellis_pm", dtype: "U16", shape: &pm_sh });
    assert_err_variant(validate_routed_moe_layer_entries(&mixed_grp), ERR_INVALID_STQ_TENSOR_LAYOUT, "mixed group");
    let mut mixed_ord = g0_ok.to_vec();
    mixed_ord[0] = StqLayerEntry { name: "model.layers.0.mlp.switch_mlp.gate_proj.g0.trellis", dtype: "U16", shape: &[2, 8, 8, 32] };
    assert_err_variant(validate_routed_moe_layer_entries(&mixed_ord), ERR_INVALID_STQ_TENSOR_LAYOUT, "mixed order");
    let mut bad_dt = g0_ok.to_vec();
    bad_dt[0].dtype = "I16";
    assert_err_variant(validate_routed_moe_layer_entries(&bad_dt), ERR_INVALID_STQ_TENSOR_LAYOUT, "I16 trellis");

    // Cross-layer, mixed-prefix, trunk/MTP, and foreign-group substitutions must all fail.
    let mut single_role_layer = g0_ok.to_vec();
    single_role_layer[1].name = "model.layers.1.mlp.switch_mlp.gate_proj.g0.suh";
    assert_err_variant(
        validate_routed_moe_layer_entries(&single_role_layer),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "single-role layer substitution",
    );
    let split_names: Vec<String> = g0_ok
        .iter()
        .map(|e| {
            if e.name.ends_with(".trellis_pm") {
                e.name.to_owned()
            } else {
                e.name.replacen("model.layers.0.", "model.layers.1.", 1)
            }
        })
        .collect();
    let split_entries: Vec<StqLayerEntry<'_>> = g0_ok
        .iter()
        .zip(split_names.iter())
        .map(|(e, name)| StqLayerEntry { name, dtype: e.dtype, shape: e.shape })
        .collect();
    assert_err_variant(
        validate_routed_moe_layer_entries(&split_entries),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "3-trellis layer 0 + 6-scale layer 1 split",
    );
    let mut mixed_prefix = g0_ok.to_vec();
    mixed_prefix[1].name = "language_model.layers.0.mlp.switch_mlp.gate_proj.g0.suh";
    assert_err_variant(
        validate_routed_moe_layer_entries(&mixed_prefix),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "mixed routed prefix",
    );
    let mut trunk_vs_mtp = g0_ok.to_vec();
    trunk_vs_mtp[1].name = "mtp.0.mlp.switch_mlp.gate_proj.g0.suh";
    assert_err_variant(
        validate_routed_moe_layer_entries(&trunk_vs_mtp),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "trunk vs MTP substitution",
    );
    let mtp_names: Vec<String> = g0_ok
        .iter()
        .enumerate()
        .map(|(i, e)| {
            let stem = if i == 1 { "mtp.layers.0." } else { "mtp.0." };
            e.name.replacen("model.layers.0.", stem, 1)
        })
        .collect();
    let mtp_entries: Vec<StqLayerEntry<'_>> = g0_ok
        .iter()
        .zip(mtp_names.iter())
        .map(|(e, name)| StqLayerEntry { name, dtype: e.dtype, shape: e.shape })
        .collect();
    assert_err_variant(
        validate_routed_moe_layer_entries(&mtp_entries),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "mixed MTP stem syntax (mtp.0 vs mtp.layers.0)",
    );
    let foreign_g1_names: Vec<String> = g32_entries[9..18]
        .iter()
        .map(|e| e.name.replacen("model.layers.0.", "model.layers.1.", 1))
        .collect();
    let mut foreign_g1 = g0_ok.to_vec();
    foreign_g1.extend(
        g32_entries[9..18]
            .iter()
            .zip(foreign_g1_names.iter())
            .map(|(e, name)| StqLayerEntry { name, dtype: e.dtype, shape: e.shape }),
    );
    assert_err_variant(
        validate_routed_moe_layer_entries(&foreign_g1),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "complete second group g1 from foreign layer",
    );

    // Mistral-5 pair1_meta: [G, 4] and legacy [G, 3].
    let mut m4 = Vec::new();
    for v in [4u32, 256, 32, 48] {
        m4.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(
        must_ok(parse_mistral5_pair1_meta("U32", &[1, 4], &m4), "m5 [1,4]"),
        vec![Mistral5GroupMeta { count: 4, padded_h: 256, n1: 32, n2: 48 }]
    );
    let mut m3 = Vec::new();
    for v in [2u32, 128, 40] {
        m3.extend_from_slice(&v.to_le_bytes());
    }
    assert_eq!(
        must_ok(parse_mistral5_pair1_meta("U32", &[1, 3], &m3), "m5 [1,3]"),
        vec![Mistral5GroupMeta { count: 2, padded_h: 128, n1: 40, n2: 40 }]
    );
    assert_err_variant(parse_mistral5_pair1_meta("U16", &[1, 4], &m4), ERR_INVALID_STQ_TENSOR_LAYOUT, "m5 bad dtype");

    // Standalone orig_shape normalization.
    assert_eq!(must_ok(normalize_standalone_orig_shape(&[140, 200], 256, 256, true), "2D T"), (1, 200, 140));
    assert_eq!(must_ok(normalize_standalone_orig_shape(&[200, 140], 256, 256, false), "2D F"), (1, 200, 140));
    assert_eq!(must_ok(normalize_standalone_orig_shape(&[3, 140, 200], 256, 256, true), "3D T"), (3, 200, 140));
    assert_err_variant(normalize_standalone_orig_shape(&[260, 200], 256, 256, true), ERR_INVALID_STQ_TENSOR_LAYOUT, "orig > pad");
}

fn checked_geometry_and_budget_are_atomic() {
    // Overflow checks without large allocations: PairMajor OT/2 = (1<<63)+4 on 64-bit.
    if usize::BITS == 64 {
        let ovf_ot_half = (1usize << 63) + 4;
        assert_err_variant(
            validate_trellis_shape(StqTileOrder::PairMajor, &[1, ovf_ot_half, 8, 2, 32], true, 1, 128, 128, 32),
            ERR_INVALID_STQ_TENSOR_LAYOUT,
            "PairMajor OT/2 * 2 overflow",
        );
    }
    assert_err_variant(
        validate_trellis_shape(StqTileOrder::PairMajor, &[4, 8, 3, 32], false, 1, 128, 128, 32),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "PairMajor pair_dim != 2",
    );

    // Checked strip budget: exact 64 MiB passes, +4 B fails, wrapped products fail.
    assert_eq!(must_ok(checked_strip_f32_bytes(128, 131_072, SLAB_BUDGET_BYTES), "exact 64 MiB"), SLAB_BUDGET_BYTES);
    assert_err_variant(
        checked_strip_f32_bytes(128, 131_073, SLAB_BUDGET_BYTES),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "64 MiB + 1 col",
    );
    assert_err_variant(
        checked_strip_f32_bytes(128, usize::MAX / 64, SLAB_BUDGET_BYTES),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "strip mul overflow",
    );

    // Build a valid tiny decoder and test layout refusals + sentinel preservation.
    let trellis = gen_u16_bytes(0x9901, 8 * 8 * 16);
    let suh = gen_f16_scale_bytes(0x9902, 128);
    let svh = gen_f16_scale_bytes(0x9903, 128);
    let base_desc = StqBankDesc {
        trellis_off: 0,
        suh_off: 0,
        svh_off: 0,
        experts: 1,
        pad_in: 128,
        pad_out: 128,
        orig_in: 128,
        orig_out: 128,
        n_halfwords: 16,
        codebook: StqCodebook::Spec1,
        table: StqTable::Spec1W15,
        scope: StqScope::Pack,
        window: StqWindow::W15,
        tile_order: StqTileOrder::Pack,
        transposed: true,
    };
    let ok_stamp = stamp(Some("spec1"), Some("spec1-w15"), Some("37f72431"), Some("15"));
    let base_in = StqInput {
        desc: base_desc,
        buffers: StqBankBuffers::Exact { trellis: &trellis, suh: &suh, svh: &svh },
        trellis_dtype: StqTrellisDtype::U16,
        trellis_shape: &[8, 8, 16],
        suh_dtype: StqScaleDtype::F16,
        suh_shape: &[128],
        svh_dtype: StqScaleDtype::F16,
        svh_shape: &[128],
        tensor_stamp: ok_stamp,
        enclosing_stamp: StqStamp::default(),
    };

    // Refuse I16 trellis, bad scale dtype, short/long slices, non-128 pad, orig > pad, off-end/overflow offset.
    assert_err_variant(StqDecoder::try_new(StqInput { trellis_dtype: StqTrellisDtype::Other, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "I16 trellis");
    assert_err_variant(StqDecoder::try_new(StqInput { suh_dtype: StqScaleDtype::Other, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "bad suh dtype");
    assert_err_variant(StqDecoder::try_new(StqInput { buffers: StqBankBuffers::Exact { trellis: &trellis[..trellis.len() - 2], suh: &suh, svh: &svh }, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "short trellis");
    let mut long_t = trellis.clone();
    long_t.extend_from_slice(&[0u8; 2]);
    assert_err_variant(StqDecoder::try_new(StqInput { buffers: StqBankBuffers::Exact { trellis: &long_t, suh: &suh, svh: &svh }, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "long trellis");
    assert_err_variant(StqDecoder::try_new(StqInput { desc: StqBankDesc { pad_in: 96, ..base_desc }, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "non-128 pad");
    assert_err_variant(StqDecoder::try_new(StqInput { desc: StqBankDesc { orig_in: 129, ..base_desc }, ..base_in }), ERR_INVALID_STQ_TENSOR_LAYOUT, "orig > pad");
    assert_err_variant(
        StqDecoder::try_new(StqInput {
            desc: StqBankDesc { trellis_off: u64::MAX - 8, ..base_desc },
            buffers: StqBankBuffers::Backed { trellis: &trellis, suh: &suh, svh: &svh },
            ..base_in
        }),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "overflowing u64 offset",
    );

    let dec = must_ok(StqDecoder::try_new(base_in), "valid decoder");
    let sentinel = f32::from_bits(0x3f12_3456);
    let mut buf = vec![sentinel; 128 * 128];

    // Expert out of range, misaligned start, aligned usize::MAX - 127 overflow, wrong output len.
    assert_err_variant(dec.try_decode_tile(1, 0, 0, &mut buf), ERR_INVALID_STQ_TENSOR_LAYOUT, "expert OOB");
    assert_err_variant(dec.try_decode_tile(0, 64, 0, &mut buf), ERR_INVALID_STQ_TENSOR_LAYOUT, "misaligned k0");
    assert_err_variant(dec.try_decode_tile(0, usize::MAX - 127, 0, &mut buf), ERR_INVALID_STQ_TENSOR_LAYOUT, "usize::MAX - 127 overflow");
    assert_err_variant(dec.try_decode_tile(0, 0, 0, &mut buf[..100]), ERR_INVALID_STQ_TENSOR_LAYOUT, "wrong dst len");
    assert!(buf.iter().all(|v| v.to_bits() == sentinel.to_bits()), "sentinel touched on tile error");

    // Strip at exact caller budget succeeds; one byte short fails without touching sentinel.
    let exact_bytes = 128 * 128 * 4;
    assert_err_variant(
        dec.try_decode_out_strip(0, 0, exact_bytes - 1, &mut buf),
        ERR_INVALID_STQ_TENSOR_LAYOUT,
        "strip 1 B short of budget",
    );
    assert!(buf.iter().all(|v| v.to_bits() == sentinel.to_bits()), "sentinel touched on budget error");
    assert_eq!(must_ok(dec.try_decode_out_strip(0, 0, exact_bytes, &mut buf), "exact budget strip"), 128);
}
