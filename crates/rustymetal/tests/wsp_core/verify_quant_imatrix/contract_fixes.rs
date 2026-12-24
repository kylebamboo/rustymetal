//! Regression tests for `wsp-verify-quant-contract-fixes`:
//! 1. `p05` NaN bypass: exact ranks, equal/mixed infinite endpoints, unordered `p05` flagging,
//!    zero-delta + two exact edits, exact `10.0` dB acceptance, and failed-report JSON / exit 0.
//! 2. Split GGUF tensor reads via `Gguf::tensor_file_offset` for both scalar (float) and block
//!    (quantised) paths with differing shard header lengths and valid decoy bytes in shard 0.
//! 3. Non-finite raw F32 imatrix counts (`+Inf`, `-Inf`, `NaN`) rejected before rounding/casting
//!    with offending tensor name & index, preserving finite half-away-from-zero rounding.
//! 4. Non-finite positive-weight column powers and non-finite pooled powers rejected before the
//!    `1e-30` denominator floor while preserving `h == 0.0` drop and finite T0 operation order.

use super::tmp_path::TmpPath;
use super::{
    independent_pooled_snr_t0, run_vq, write_f32_gguf, write_q8_gguf, write_raw_gguf_imatrix,
};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::encode as gguf_encode;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::imatrix::Imatrix;
use rustymetal::json::{self, Json};
use rustymetal::wsp::{
    ActEditSnrAccum, ColumnQuantAudit, imatrix_column_weight_t0, power_ratio_to_db_t0,
    read_float_gguf_column_streaming, read_gguf_column_streaming, summarize_column_audits_t0,
    verify_column_edit_snr_with_power_t0,
};
use rustymetal::{Array, Device, Dtype, Error};
use std::path::{Path, PathBuf};

fn make_audit(snr: f64, cos: f64) -> ColumnQuantAudit {
    ColumnQuantAudit { whole_col_snr_db: 30.0, edit_delta_snr_db: snr, delta_cosine: cos }
}

/// Find 4 `f32` values whose `f64` sum of squares yields `power_ratio_to_db_t0(sum, 1.0)` at exact
/// `target_db` (exact 0-ULP for `10.0` and `10.0 - 1 ULP`).
fn f32_squares_for_exact_db(target_db: f64) -> [f32; 4] {
    let base_bits = 10.0_f64.powf(target_db / 10.0).to_bits();
    let mut best_r = f64::from_bits(base_bits);
    let mut best_err = (power_ratio_to_db_t0(best_r, 1.0) - target_db).abs();
    for delta in -32_i64..=32_i64 {
        let cand_r = f64::from_bits(base_bits.wrapping_add_signed(delta));
        let cand_db = power_ratio_to_db_t0(cand_r, 1.0);
        let err = (cand_db - target_db).abs();
        if err < best_err {
            best_r = cand_r;
            best_err = err;
            if cand_db.to_bits() == target_db.to_bits() {
                break;
            }
        }
    }
    let mut rem = best_r;
    let mut dws = [0.0_f32; 4];
    for slot in &mut dws {
        if rem <= 0.0 {
            break;
        }
        let mut x = rem.sqrt() as f32;
        while f64::from(x) * f64::from(x) > rem {
            x = f32::from_bits(x.to_bits() - 1);
        }
        *slot = x;
        rem -= f64::from(x) * f64::from(x);
    }
    let sum: f64 = dws.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    assert_eq!(power_ratio_to_db_t0(sum, 1.0).to_bits(), target_db.to_bits());
    dws
}

#[test]
fn verify_quant_p05_nan_bypass_exact_ranks_infinities_and_10db_boundary() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Unit: zero-delta column (-Inf SNR) plus two exact edits (~300 dB) must yield p05 == -Inf
    //    and outlier_flagged == true (never Inf - Inf = NaN -> outlier_flagged == false).
    let zero_col =
        verify_column_edit_snr_with_power_t0(&[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0])
            .unwrap()
            .audit;
    let exact_edit =
        verify_column_edit_snr_with_power_t0(&[1.0, 2.0], &[2.0, 3.0], &[1.0, 2.0], &[2.0, 3.0])
            .unwrap()
            .audit;
    assert_eq!(zero_col.edit_delta_snr_db, f64::NEG_INFINITY);
    let s_zero = summarize_column_audits_t0(&[zero_col, exact_edit, exact_edit]).unwrap();
    assert_eq!(s_zero.p05_snr_delta_db, f64::NEG_INFINITY);
    assert!(s_zero.outlier_flagged);
    assert!(s_zero.median_snr_delta_db >= 15.0);
    assert!(s_zero.median_delta_cosine >= 0.97);

    // 2. Unit: exact rank (n = 21 -> pos = 0.05 * 20 = 1.0, lo = 1, frac = 0.0) must NOT perform
    //    0.0 * (hi - lo) when hi is +Inf or lo is -Inf, and exact 10.0 dB must be accepted.
    let mut exact_rank_10 = vec![make_audit(f64::INFINITY, 1.0); 21];
    exact_rank_10[0] = make_audit(f64::NEG_INFINITY, 1.0);
    exact_rank_10[1] = make_audit(10.0, 1.0);
    let s_rank_10 = summarize_column_audits_t0(&exact_rank_10).unwrap();
    assert_eq!(s_rank_10.p05_snr_delta_db.to_bits(), 10.0_f64.to_bits());
    assert!(!s_rank_10.outlier_flagged, "exact 10.0 dB at exact rank must not be flagged");

    let mut exact_rank_ninf = vec![make_audit(25.0, 1.0); 21];
    exact_rank_ninf[0] = make_audit(f64::NEG_INFINITY, 1.0);
    exact_rank_ninf[1] = make_audit(f64::NEG_INFINITY, 1.0);
    let s_rank_ninf = summarize_column_audits_t0(&exact_rank_ninf).unwrap();
    assert_eq!(s_rank_ninf.p05_snr_delta_db, f64::NEG_INFINITY);
    assert!(s_rank_ninf.outlier_flagged);

    let below_10 = f64::from_bits(10.0_f64.to_bits() - 1);
    let mut exact_rank_below = vec![make_audit(25.0, 1.0); 21];
    exact_rank_below[0] = make_audit(5.0, 1.0);
    exact_rank_below[1] = make_audit(below_10, 1.0);
    let s_rank_below = summarize_column_audits_t0(&exact_rank_below).unwrap();
    assert_eq!(s_rank_below.p05_snr_delta_db.to_bits(), below_10.to_bits());
    assert!(s_rank_below.outlier_flagged, "10.0 - 1 ULP must be flagged");

    // 3. Unit: equal infinities & mixed infinite endpoints & NaN.
    let s_ninf_eq = summarize_column_audits_t0(&[
        make_audit(f64::NEG_INFINITY, 1.0),
        make_audit(f64::NEG_INFINITY, 1.0),
    ])
    .unwrap();
    assert_eq!(s_ninf_eq.p05_snr_delta_db, f64::NEG_INFINITY);
    assert!(s_ninf_eq.outlier_flagged);

    let s_pinf_eq = summarize_column_audits_t0(&[
        make_audit(f64::INFINITY, 1.0),
        make_audit(f64::INFINITY, 1.0),
    ])
    .unwrap();
    assert_eq!(s_pinf_eq.p05_snr_delta_db, f64::INFINITY);
    assert!(!s_pinf_eq.outlier_flagged);

    let s_fin_pinf =
        summarize_column_audits_t0(&[make_audit(12.0, 1.0), make_audit(f64::INFINITY, 1.0)])
            .unwrap();
    assert_eq!(s_fin_pinf.p05_snr_delta_db, f64::INFINITY);
    assert!(!s_fin_pinf.outlier_flagged);

    let s_opp_inf = summarize_column_audits_t0(&[
        make_audit(f64::NEG_INFINITY, 1.0),
        make_audit(f64::INFINITY, 1.0),
    ])
    .unwrap();
    assert!(s_opp_inf.p05_snr_delta_db.is_nan());
    assert!(s_opp_inf.outlier_flagged, "unordered NaN p05 must be flagged");

    let s_nan = summarize_column_audits_t0(&[make_audit(f64::NAN, 1.0)]).unwrap();
    assert!(s_nan.p05_snr_delta_db.is_nan());
    assert!(s_nan.outlier_flagged, "NaN p05 must be flagged");

    // 4. End-to-end CLI: zero-delta column plus two exact edits -> exit 0, JSON p05=null,
    //    outlier_flagged=true, passed=false (preserving failed-report JSON & exit behavior).
    let work = TmpPath::dir("wsp-vq-p05-fix", "work");
    let (d_ff, d_model) = (32usize, 8usize);
    let w_base = vec![0.0_f32; d_model * d_ff];
    let mut w_new = w_base.clone();
    // Col 0: zero delta; Cols 1 & 2: exact edits.
    for r in 0..d_model {
        w_new[r * d_ff + 1] = 1.0;
        w_new[r * d_ff + 2] = 1.0;
    }
    let base_p = work.join("base_zero.gguf");
    let edit_p = work.join("edit_zero.gguf");
    write_f32_gguf(&base_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_f32_gguf(&edit_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);
    let edits_zero = work.join("edits_zero.json");
    std::fs::write(
        &edits_zero,
        r#"{"targets":[{"layer":0,"gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[0,1,2]}]}"#,
    )
    .unwrap();

    let out_zero = run_vq(&[
        "--base-float-gguf", base_p.to_str().unwrap(),
        "--edited-float-gguf", edit_p.to_str().unwrap(),
        "--edits", edits_zero.to_str().unwrap(),
        "--base-gguf", base_p.to_str().unwrap(),
        "--edited-gguf", edit_p.to_str().unwrap(),
    ]);
    assert!(out_zero.status.success(), "failed report must still exit 0");
    let doc_zero = json::parse_bytes(&out_zero.stdout).unwrap();
    assert_eq!(doc_zero.get("column_count").and_then(Json::as_u64), Some(3));
    assert_eq!(doc_zero.get("p05_snr_delta_db"), Some(&Json::Null));
    assert_eq!(doc_zero.get("outlier_flagged"), Some(&Json::Bool(true)));
    assert_eq!(doc_zero.get("passed"), Some(&Json::Bool(false)));
    assert!(doc_zero.get("median_snr_delta_db").and_then(Json::as_f64).unwrap() >= 15.0);
    assert!(doc_zero.get("median_delta_cosine").and_then(Json::as_f64).unwrap() >= 0.97);

    // 5. End-to-end CLI: exact 10.0 dB vs 10.0 - 1 ULP at exact p05 rank (n = 21).
    let dws_10 = f32_squares_for_exact_db(10.0);
    let dws_below = f32_squares_for_exact_db(below_10);
    let edits_21 = work.join("edits_21.json");
    std::fs::write(
        &edits_21,
        r#"{"targets":[{"layer":0,"gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]}]}"#,
    )
    .unwrap();
    for (tag, col1_dws, want_db, want_flagged, want_passed) in [
        ("exact_10", dws_10, 10.0_f64, false, true),
        ("below_10", dws_below, below_10, true, false),
    ] {
        let mut wn = vec![0.0_f32; d_model * d_ff];
        let mut qn = vec![0.0_f32; d_model * d_ff];
        // Col 0: low SNR (sig = 1, err = 1 -> 0 dB).
        wn[0] = 1.0;
        qn[0] = 0.0;
        // Col 1: exact `want_db` (rows 0..4 hold dw, row 4 holds de = 1.0 -> err_sq = 1.0).
        for r in 0..4 {
            wn[r * d_ff + 1] = col1_dws[r];
            qn[r * d_ff + 1] = col1_dws[r];
        }
        qn[4 * d_ff + 1] = 1.0;
        // Cols 2..21: exact edits (> 200 dB, cos = 1.0).
        for c in 2..21 {
            wn[c] = 1.0;
            qn[c] = 1.0;
        }
        let wn_p = work.join(format!("wn_{tag}.gguf"));
        let qn_p = work.join(format!("qn_{tag}.gguf"));
        write_f32_gguf(&wn_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &wn);
        write_f32_gguf(&qn_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &qn);
        let out = run_vq(&[
            "--base-float-gguf", base_p.to_str().unwrap(),
            "--edited-float-gguf", wn_p.to_str().unwrap(),
            "--edits", edits_21.to_str().unwrap(),
            "--base-gguf", base_p.to_str().unwrap(),
            "--edited-gguf", qn_p.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "{tag}: {}", String::from_utf8_lossy(&out.stderr));
        let doc = json::parse_bytes(&out.stdout).unwrap();
        let got_p05 = doc.get("p05_snr_delta_db").and_then(Json::as_f64).unwrap();
        assert_eq!(got_p05.to_bits(), want_db.to_bits(), "{tag}: got {got_p05}, want {want_db}");
        assert_eq!(doc.get("outlier_flagged"), Some(&Json::Bool(want_flagged)), "{tag}");
        assert_eq!(doc.get("passed"), Some(&Json::Bool(want_passed)), "{tag}");
    }
}

/// Write a 2-shard split GGUF where shard 1 has a larger header (4 KiB pad metadata) and holds
/// valid decoy bytes at shard-local offset 0 (`blk.0.decoy.weight`), while shard 2 has a smaller
/// header and holds the real target tensor (`target_name`) at shard-local offset 0.
fn write_two_shard_split_gguf(
    dir: &Path,
    stem: &str,
    ty: GgmlType,
    dims: Vec<usize>,
    decoy_raw: &[u8],
    target_name: &str,
    target_raw: &[u8],
) -> (PathBuf, PathBuf) {
    let s1 = dir.join(format!("{stem}-00001-of-00002.gguf"));
    let s2 = dir.join(format!("{stem}-00002-of-00002.gguf"));
    let md1 = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("split.no".into(), Value::U32(0)),
        ("split.count".into(), Value::U32(2)),
        ("split.tensors.count".into(), Value::U32(2)),
        // Push shard 1 `data_start` far beyond shard 2 `data_start`.
        ("custom.header_pad".into(), Value::String("P".repeat(4096))),
    ];
    let md2 = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("split.no".into(), Value::U32(1)),
        ("split.count".into(), Value::U32(2)),
        ("split.tensors.count".into(), Value::U32(2)),
    ];
    let spec1 = TensorSpec { name: "blk.0.decoy.weight".into(), ty, dims: dims.clone() };
    let mut w1 = GgufWriter::new(std::fs::File::create(&s1).unwrap(), &md1, vec![spec1]).unwrap();
    w1.write_tensor(decoy_raw).unwrap();
    w1.finish().unwrap();

    let spec2 = TensorSpec { name: target_name.into(), ty, dims };
    let mut w2 = GgufWriter::new(std::fs::File::create(&s2).unwrap(), &md2, vec![spec2]).unwrap();
    w2.write_tensor(target_raw).unwrap();
    w2.finish().unwrap();
    (s1, s2)
}

fn f32_le_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bf16_le_bytes(vals: &[f32]) -> Vec<u8> {
    let bits = Array::from_slice(vals, &[vals.len()], Device::Cpu)
        .unwrap()
        .astype(Dtype::BF16)
        .to_bits()
        .unwrap();
    let mut out = Vec::with_capacity(bits.len() * 2);
    for b in bits {
        out.extend_from_slice(&(b as u16).to_le_bytes());
    }
    out
}

#[test]
fn verify_quant_split_gguf_scalar_and_block_reads_ignore_shard0_decoys() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-vq-split-gguf", "work");
    let (d_ff, d_model) = (32usize, 8usize);

    // Distinct valid decoy values in shard 1 vs real target values in shard 2.
    let mut decoy_base = vec![0.0_f32; d_model * d_ff];
    let mut decoy_edit = vec![0.0_f32; d_model * d_ff];
    let mut real_base = vec![0.0_f32; d_model * d_ff];
    let mut real_edit = vec![0.0_f32; d_model * d_ff];
    for r in 0..d_model {
        decoy_base[r * d_ff + 3] = 5.0 + 0.1 * (r as f32);
        // Decoy edit is a huge clean delta (would falsely pass if read from shard 1!).
        decoy_edit[r * d_ff + 3] = decoy_base[r * d_ff + 3] + if r % 2 == 0 { 0.5 } else { -0.5 };
        real_base[r * d_ff + 3] = -0.25 + 0.02 * (r as f32);
        real_edit[r * d_ff + 3] = real_base[r * d_ff + 3] + if r % 2 == 0 { 0.08 } else { -0.07 };
    }

    // 1. Direct scalar (F32 & BF16) + block (Q8_0) streaming reads across differing shard header
    //    lengths (explicitly asserting shard1.data_start != shard2.data_start).
    let (base_f32_s1, base_f32_s2) = write_two_shard_split_gguf(
        &work,
        "base-f32",
        GgmlType::F32,
        vec![d_ff, d_model],
        &f32_le_bytes(&decoy_base),
        "blk.1.ffn_down.weight",
        &f32_le_bytes(&real_base),
    );
    let (edit_f32_s1, _) = write_two_shard_split_gguf(
        &work,
        "edit-f32",
        GgmlType::F32,
        vec![d_ff, d_model],
        &f32_le_bytes(&decoy_edit),
        "blk.1.ffn_down.weight",
        &f32_le_bytes(&real_edit),
    );
    let hdr_s1 = rustymetal::gguf::parse_header(&std::fs::read(&base_f32_s1).unwrap()).unwrap();
    let hdr_s2 = rustymetal::gguf::parse_header(&std::fs::read(&base_f32_s2).unwrap()).unwrap();
    assert_ne!(hdr_s1.data_start, hdr_s2.data_start, "shards must have differing header lengths");
    assert!(hdr_s1.data_start > hdr_s2.data_start + 3000);

    let gg_f32 = Gguf::open_header_only(&base_f32_s1, Device::Cpu).unwrap();
    let got_f32 =
        read_float_gguf_column_streaming(&base_f32_s1, &gg_f32, "blk.1.ffn_down.weight", 0, 3)
            .unwrap();
    let want_real_base: Vec<f64> = (0..d_model).map(|r| f64::from(real_base[r * d_ff + 3])).collect();
    let decoy_col: Vec<f64> = (0..d_model).map(|r| f64::from(decoy_base[r * d_ff + 3])).collect();
    assert_eq!(got_f32, want_real_base, "scalar F32 split read must read shard 2, not shard 1");
    assert_ne!(got_f32, decoy_col);

    // BF16 3D MoE tensor in shard 2 (expert = 1) with differing shard header lengths.
    let mut moe_decoy = vec![7.0_f32; 2 * d_model * d_ff];
    let mut moe_real = vec![0.0_f32; 2 * d_model * d_ff];
    for r in 0..d_model {
        moe_decoy[d_model * d_ff + r * d_ff + 5] = 9.0;
        moe_real[d_model * d_ff + r * d_ff + 5] = -1.5 + 0.25 * (r as f32);
    }
    let (moe_bf16_s1, _) = write_two_shard_split_gguf(
        &work,
        "moe-bf16",
        GgmlType::BF16,
        vec![d_ff, d_model, 2],
        &bf16_le_bytes(&moe_decoy),
        "blk.1.ffn_down_exps.weight",
        &bf16_le_bytes(&moe_real),
    );
    let gg_moe = Gguf::open_header_only(&moe_bf16_s1, Device::Cpu).unwrap();
    let got_moe = read_float_gguf_column_streaming(
        &moe_bf16_s1,
        &gg_moe,
        "blk.1.ffn_down_exps.weight",
        1,
        5,
    )
    .unwrap();
    let want_moe: Vec<f64> = (0..d_model).map(|r| f64::from(-1.5_f32 + 0.25 * (r as f32))).collect();
    assert_eq!(got_moe, want_moe, "scalar 3D BF16 split read must read shard 2 expert 1");

    // Quantised Q8_0 block reads across split shards with valid Q8_0 decoy bytes in shard 1.
    let q_decoy_base = gguf_encode(GgmlType::Q8_0, &decoy_base, d_ff, 1, None).unwrap();
    let q_decoy_edit = gguf_encode(GgmlType::Q8_0, &decoy_edit, d_ff, 1, None).unwrap();
    let q_real_base = gguf_encode(GgmlType::Q8_0, &real_base, d_ff, 1, None).unwrap();
    let q_real_edit = gguf_encode(GgmlType::Q8_0, &real_edit, d_ff, 1, None).unwrap();
    let (base_q8_s1, _) = write_two_shard_split_gguf(
        &work,
        "base-q8",
        GgmlType::Q8_0,
        vec![d_ff, d_model],
        &q_decoy_base,
        "blk.1.ffn_down.weight",
        &q_real_base,
    );
    let (edit_q8_ok_s1, _) = write_two_shard_split_gguf(
        &work,
        "edit-q8-ok",
        GgmlType::Q8_0,
        vec![d_ff, d_model],
        &q_decoy_edit,
        "blk.1.ffn_down.weight",
        &q_real_edit,
    );
    // Decoy trap: shard 1 has the clean surviving decoy edit, while shard 2's real tensor is
    // unedited (real_base instead of real_edit -> 0 dB SNR, must FAIL, never falsely pass!).
    let (edit_q8_trap_s1, _) = write_two_shard_split_gguf(
        &work,
        "edit-q8-trap",
        GgmlType::Q8_0,
        vec![d_ff, d_model],
        &q_decoy_edit,
        "blk.1.ffn_down.weight",
        &q_real_base,
    );

    let gg_q8_base = Gguf::open_header_only(&base_q8_s1, Device::Cpu).unwrap();
    let gg_q8_edit = Gguf::open_header_only(&edit_q8_ok_s1, Device::Cpu).unwrap();
    let qb_col =
        read_gguf_column_streaming(&base_q8_s1, &gg_q8_base, "blk.1.ffn_down.weight", 0, 3).unwrap();
    let qn_col =
        read_gguf_column_streaming(&edit_q8_ok_s1, &gg_q8_edit, "blk.1.ffn_down.weight", 0, 3)
            .unwrap();
    for r in 0..d_model {
        assert!((qb_col[r] - want_real_base[r]).abs() < 0.02, "block Q8_0 split read mismatch at row {r}");
        assert!((qb_col[r] - decoy_col[r]).abs() > 4.0, "block Q8_0 split read hit shard 1 decoy");
    }

    // 2. End-to-end CLI with all 4 inputs as 2-shard split GGUFs: passing + decoy-trap failing.
    let edits_file = work.join("edits_split.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[{"layer":1,"gguf_tensor_name":"blk.1.ffn_down.weight","col_indices":[3]}]}"#,
    )
    .unwrap();
    let want_real_edit: Vec<f64> = (0..d_model).map(|r| f64::from(real_edit[r * d_ff + 3])).collect();
    let want_pa =
        verify_column_edit_snr_with_power_t0(&want_real_base, &want_real_edit, &qb_col, &qn_col)
            .unwrap();

    let out_ok = run_vq(&[
        "--base-float-gguf", base_f32_s1.to_str().unwrap(),
        "--edited-float-gguf", edit_f32_s1.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8_s1.to_str().unwrap(),
        "--edited-gguf", edit_q8_ok_s1.to_str().unwrap(),
    ]);
    assert!(out_ok.status.success(), "split pass failed: {}", String::from_utf8_lossy(&out_ok.stderr));
    let doc_ok = json::parse_bytes(&out_ok.stdout).unwrap();
    assert_eq!(doc_ok.get("passed"), Some(&Json::Bool(true)));
    assert_eq!(
        doc_ok.get("median_snr_delta_db").and_then(Json::as_f64).unwrap().to_bits(),
        want_pa.audit.edit_delta_snr_db.to_bits()
    );

    let out_trap = run_vq(&[
        "--base-float-gguf", base_f32_s1.to_str().unwrap(),
        "--edited-float-gguf", edit_f32_s1.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8_s1.to_str().unwrap(),
        "--edited-gguf", edit_q8_trap_s1.to_str().unwrap(),
    ]);
    assert!(out_trap.status.success(), "split decoy trap report must exit 0");
    let doc_trap = json::parse_bytes(&out_trap.stdout).unwrap();
    assert_eq!(
        doc_trap.get("passed"),
        Some(&Json::Bool(false)),
        "split GGUF must read shard 2 and fail rather than reading shard 1 valid decoy bytes"
    );
    assert!(doc_trap.get("median_snr_delta_db").and_then(Json::as_f64).unwrap() < 1.0);
}

#[test]
fn verify_quant_imatrix_raw_f32_nonfinite_counts_and_rounding_on_disk() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-vq-imatrix-counts", "work");
    let (d_ff, d_model) = (32usize, 8usize);
    let mut w_base = vec![0.0_f32; d_model * d_ff];
    let mut w_new = vec![0.0_f32; d_model * d_ff];
    for r in 0..d_model {
        w_base[r * d_ff + 2] = 0.5;
        w_new[r * d_ff + 2] = 0.5 + if r % 2 == 0 { 0.1 } else { -0.1 };
    }
    let base_f32 = work.join("base.gguf");
    let edit_f32 = work.join("edit.gguf");
    let base_q8 = work.join("base_q8.gguf");
    let edit_q8 = work.join("edit_q8.gguf");
    write_f32_gguf(&base_f32, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_f32_gguf(&edit_f32, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);
    write_q8_gguf(&base_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_q8_gguf(&edit_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);
    let edits_file = work.join("edits.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[{"layer":0,"gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[2]}]}"#,
    )
    .unwrap();

    // 1. On-disk raw F32 non-finite counts (+Inf, -Inf, NaN) must be rejected BEFORE rounding/cast
    //    with offending tensor name & index in both `Imatrix::open` and CLI `verify-quant`.
    for (tag, bad_val) in [("pos_inf", f32::INFINITY), ("neg_inf", f32::NEG_INFINITY), ("nan", f32::NAN)] {
        let p_moe = work.join(format!("im_moe_{tag}.gguf"));
        write_raw_gguf_imatrix(
            &p_moe,
            "blk.0.ffn_down_exps.weight",
            d_ff,
            2,
            &vec![1.0_f32; d_ff * 2],
            &[4.0_f32, bad_val],
        );
        let err = Imatrix::open(&p_moe).unwrap_err();
        assert!(matches!(err, Error::Format(_)), "{tag}: expected Error::Format, got {err:?}");
        let msg = err.to_string();
        assert!(
            msg.contains("blk.0.ffn_down_exps.weight") && msg.contains("index 1"),
            "{tag}: expected tensor name and index 1 in error: {msg}"
        );

        let p_dense = work.join(format!("im_dense_{tag}.gguf"));
        write_raw_gguf_imatrix(
            &p_dense,
            "blk.0.ffn_down.weight",
            d_ff,
            1,
            &vec![2.0_f32; d_ff],
            &[bad_val],
        );
        let out = run_vq(&[
            "--base-float-gguf", base_f32.to_str().unwrap(),
            "--edited-float-gguf", edit_f32.to_str().unwrap(),
            "--edits", edits_file.to_str().unwrap(),
            "--base-gguf", base_q8.to_str().unwrap(),
            "--edited-gguf", edit_q8.to_str().unwrap(),
            "--imatrix", p_dense.to_str().unwrap(),
        ]);
        assert_eq!(out.status.code(), Some(1), "{tag}: non-finite raw count must exit 1");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("blk.0.ffn_down.weight") && stderr.contains("index 0"),
            "{tag}: expected tensor name and index 0 in stderr: {stderr}"
        );
    }

    // 2. On-disk finite fractional counts preserve half-away-from-zero rounding and decoded-count
    //    validation: [2.5, 3.5, 0.4, -2.5] -> [3, 4, 0, -3].
    let p_round = work.join("im_round.gguf");
    let mut sum2_4 = vec![1.0_f32; d_ff * 4];
    sum2_4[2] = 6.0; // expert 0 col 2 -> 6 / 3 = 2.0
    sum2_4[d_ff + 2] = 8.0; // expert 1 col 2 -> 8 / 4 = 2.0
    write_raw_gguf_imatrix(
        &p_round,
        "blk.0.ffn_down_exps.weight",
        d_ff,
        4,
        &sum2_4,
        &[2.5_f32, 3.5_f32, 0.4_f32, -2.5_f32],
    );
    let parsed = Imatrix::open(&p_round).unwrap();
    let entry = &parsed.entries["blk.0.ffn_down_exps.weight"];
    assert_eq!(entry.counts, vec![3, 4, 0, -3], "half-away-from-zero rounding must be preserved");
    assert_eq!(
        imatrix_column_weight_t0(true, &entry.in_sum2, &entry.counts, "blk.0.ffn_down_exps.weight", 0, 2, d_ff)
            .unwrap()
            .to_bits(),
        (6.0_f64 / 3.0_f64).to_bits()
    );
    assert_eq!(
        imatrix_column_weight_t0(true, &entry.in_sum2, &entry.counts, "blk.0.ffn_down_exps.weight", 1, 2, d_ff)
            .unwrap()
            .to_bits(),
        (8.0_f64 / 4.0_f64).to_bits()
    );
    assert!(
        imatrix_column_weight_t0(true, &entry.in_sum2, &entry.counts, "blk.0.ffn_down_exps.weight", 2, 2, d_ff)
            .unwrap_err()
            .to_string()
            .contains("has non-positive count 0")
    );
    assert!(
        imatrix_column_weight_t0(true, &entry.in_sum2, &entry.counts, "blk.0.ffn_down_exps.weight", 3, 2, d_ff)
            .unwrap_err()
            .to_string()
            .contains("has non-positive count -3")
    );

    // End-to-end CLI with finite 2.5 -> 3 (passes) and 0.4 -> 0 (rejected by decoded-count check).
    let p_25 = work.join("im_25.gguf");
    write_raw_gguf_imatrix(&p_25, "blk.0.ffn_down.weight", d_ff, 1, &vec![3.0_f32; d_ff], &[2.5_f32]);
    let ok_25 = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
        "--imatrix", p_25.to_str().unwrap(),
    ]);
    assert!(ok_25.status.success(), "count 2.5 should round to 3 and pass: {}", String::from_utf8_lossy(&ok_25.stderr));

    let p_04 = work.join("im_04.gguf");
    write_raw_gguf_imatrix(&p_04, "blk.0.ffn_down.weight", d_ff, 1, &vec![3.0_f32; d_ff], &[0.4_f32]);
    let bad_04 = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
        "--imatrix", p_04.to_str().unwrap(),
    ]);
    assert_eq!(bad_04.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&bad_04.stderr)
            .contains("verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 has non-positive count 0")
    );
}

#[test]
fn verify_quant_act_snr_rejects_nonfinite_positive_weight_and_pooled_powers() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Unit: `power_ratio_to_db_t0` must not collapse NaN err_sq to the 1e-30 floor.
    assert!(power_ratio_to_db_t0(100.0, f64::NAN).is_nan());

    // 2. Unit: positive-weight NaN error contribution amid healthy columns rejected immediately.
    let mut acc = ActEditSnrAccum::new();
    acc.push(2.0, 100.0, 1.0).unwrap();
    let err = acc.push(1.5, 50.0, f64::NAN).unwrap_err();
    assert!(
        err.to_string().contains("verify-quant: activation-weighted SNR received non-finite column power"),
        "unexpected error: {err}"
    );
    for (sig, er) in [
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (f64::NEG_INFINITY, 1.0),
        (1.0, f64::INFINITY),
        (1.0, f64::NEG_INFINITY),
    ] {
        let mut a = ActEditSnrAccum::new();
        assert!(a.push(1.0, sig, er).is_err(), "positive weight must reject ({sig}, {er})");
    }

    // 3. Unit: finite positive-weight inputs that overflow pooled `num` or `den` rejected in
    //    `finish_t0` BEFORE denominator flooring.
    let mut ovf_num = ActEditSnrAccum::new();
    ovf_num.push(1e200, 1e200, 1.0).unwrap();
    assert!(
        ovf_num.finish_t0().unwrap_err().to_string().contains("verify-quant: non-finite activation-weighted SNR")
    );
    let mut ovf_den = ActEditSnrAccum::new();
    ovf_den.push(1e200, 1.0, 1e200).unwrap();
    assert!(
        ovf_den.finish_t0().unwrap_err().to_string().contains("verify-quant: non-finite activation-weighted SNR")
    );
    let mut ovf_sum_den = ActEditSnrAccum::new();
    ovf_sum_den.push(1.0, 10.0, 1e308).unwrap();
    ovf_sum_den.push(1.0, 10.0, 1e308).unwrap();
    assert!(
        ovf_sum_den.finish_t0().unwrap_err().to_string().contains("verify-quant: non-finite activation-weighted SNR")
    );

    // 4. Unit: h == 0.0 / -0.0 with non-finite powers still drops cleanly & preserves T0 order.
    let half_ulp = f64::from_bits(0x3ca0_0000_0000_0000);
    let mut acc_z = ActEditSnrAccum::new();
    acc_z.push(0.0, f64::NAN, f64::INFINITY).unwrap();
    acc_z.push(1.0, 1.0, 1.0).unwrap();
    acc_z.push(-0.0, f64::INFINITY, f64::NAN).unwrap();
    acc_z.push(1.0, half_ulp, 0.0).unwrap();
    acc_z.push(1.0, half_ulp, 0.0).unwrap();
    assert_eq!(acc_z.finish_t0().unwrap().to_bits(), power_ratio_to_db_t0(1.0, 1.0).to_bits());

    // 5. End-to-end CLI: positive-weight NaN error contribution amid healthy columns (cols 0, 1, 2
    //    where col 1 has NaN in `--edited-gguf`) must fail closed (exit 1), whereas h == 0.0 on
    //    col 1 drops col 1 cleanly and matches exact pooled SNR of cols 0 & 2.
    let work = TmpPath::dir("wsp-vq-nan-err", "work");
    let (d_ff, d_model) = (32usize, 8usize);
    let w_base = vec![0.0_f32; d_model * d_ff];
    let mut w_new = w_base.clone();
    let mut q_new = w_base.clone();
    for r in 0..d_model {
        // Col 0 & Col 2: healthy finite edits with small finite quant error (> 25 dB).
        w_new[r * d_ff] = 1.0;
        q_new[r * d_ff] = 1.0 + if r == 0 { 0.05 } else { 0.0 };
        w_new[r * d_ff + 2] = 2.0;
        q_new[r * d_ff + 2] = 2.0 + if r == 0 { 0.05 } else { 0.0 };
        // Col 1: finite true delta, NaN in edited export -> finite sig, NaN err!
        w_new[r * d_ff + 1] = 1.5;
        q_new[r * d_ff + 1] = if r == 0 { f32::NAN } else { 1.5 };
    }
    let base_p = work.join("base.gguf");
    let wnew_p = work.join("wnew.gguf");
    let qnew_p = work.join("qnew.gguf");
    write_f32_gguf(&base_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_f32_gguf(&wnew_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);
    write_f32_gguf(&qnew_p, "blk.0.ffn_down.weight", vec![d_ff, d_model], &q_new);
    let edits_p = work.join("edits.json");
    std::fs::write(
        &edits_p,
        r#"{"targets":[{"layer":0,"gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[0,1,2]}]}"#,
    )
    .unwrap();

    // Positive weight on col 1 -> MUST fail closed with exit 1!
    let mut sum2_pos = vec![0.0_f32; d_ff];
    sum2_pos[0] = 4.0;
    sum2_pos[1] = 2.0;
    sum2_pos[2] = 6.0;
    let im_pos = work.join("im_pos.gguf");
    write_raw_gguf_imatrix(&im_pos, "blk.0.ffn_down.weight", d_ff, 1, &sum2_pos, &[2.0]);
    let bad = run_vq(&[
        "--base-float-gguf", base_p.to_str().unwrap(),
        "--edited-float-gguf", wnew_p.to_str().unwrap(),
        "--edits", edits_p.to_str().unwrap(),
        "--base-gguf", base_p.to_str().unwrap(),
        "--edited-gguf", qnew_p.to_str().unwrap(),
        "--imatrix", im_pos.to_str().unwrap(),
    ]);
    assert_eq!(bad.status.code(), Some(1), "positive-weight NaN error must exit 1");
    assert!(
        String::from_utf8_lossy(&bad.stderr)
            .contains("verify-quant: activation-weighted SNR received non-finite column power")
    );

    // Zero weight on col 1 -> drops col 1 cleanly and computes exact bit-identical SNR of cols 0 & 2.
    let mut sum2_zero1 = sum2_pos;
    sum2_zero1[1] = 0.0;
    let im_zero1 = work.join("im_zero1.gguf");
    write_raw_gguf_imatrix(&im_zero1, "blk.0.ffn_down.weight", d_ff, 1, &sum2_zero1, &[2.0]);
    let ok = run_vq(&[
        "--base-float-gguf", base_p.to_str().unwrap(),
        "--edited-float-gguf", wnew_p.to_str().unwrap(),
        "--edits", edits_p.to_str().unwrap(),
        "--base-gguf", base_p.to_str().unwrap(),
        "--edited-gguf", qnew_p.to_str().unwrap(),
        "--imatrix", im_zero1.to_str().unwrap(),
    ]);
    assert!(ok.status.success(), "h == 0 on NaN col must drop cleanly: {}", String::from_utf8_lossy(&ok.stderr));
    let doc = json::parse_bytes(&ok.stdout).unwrap();
    assert_eq!(doc.get("column_count").and_then(Json::as_u64), Some(3));
    let pa0 = verify_column_edit_snr_with_power_t0(
        &vec![0.0_f64; d_model],
        &vec![1.0_f64; d_model],
        &vec![0.0_f64; d_model],
        &(0..d_model).map(|r| f64::from(q_new[r * d_ff])).collect::<Vec<_>>(),
    )
    .unwrap();
    let pa2 = verify_column_edit_snr_with_power_t0(
        &vec![0.0_f64; d_model],
        &vec![2.0_f64; d_model],
        &vec![0.0_f64; d_model],
        &(0..d_model).map(|r| f64::from(q_new[r * d_ff + 2])).collect::<Vec<_>>(),
    )
    .unwrap();
    let want = independent_pooled_snr_t0(&[
        (4.0_f64 / 2.0_f64, pa0.true_delta_sq, pa0.delta_err_sq),
        (6.0_f64 / 2.0_f64, pa2.true_delta_sq, pa2.delta_err_sq),
    ]);
    assert_eq!(doc.get("act_edit_snr_db").and_then(Json::as_f64).unwrap().to_bits(), want.to_bits());
}
