//! Directed T0 `f64` unit and CLI proofs for `wsp verify-quant --imatrix`:
//! - Exact `f64` division, pinned errors, non-finite `h == 0` column drop, 3-term non-associative
//!   ordering, and separate `f64` mul/add vs FMA discrimination on both numerator and denominator.
//! - Multi-tensor / multi-expert / multi-column scrambled CLI ordering with independent exact-bits
//!   oracle discriminating every sort key.
//! - Production default `18.0` dB gate (omitting `--min-act-snr-db`) at exact `18.0`,
//!   `18.0 - 1 ULP`, and `17.999` dB.

use super::tmp_path::TmpPath;
use super::{
    independent_pooled_snr_t0, run_vq, write_f32_gguf, write_f32_gguf_multi, write_legacy_imatrix,
};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::json::{self, Json};
use rustymetal::wsp::{ActEditSnrAccum, imatrix_column_weight_t0, power_ratio_to_db_t0};
use std::collections::BTreeMap;

/// Find four `f32` values whose `f64` sum of squares yields `power_ratio_to_db_t0(sum, 1.0)`
/// at the closest representable output of `power_ratio_to_db_t0(*, 1.0)` to `target_db`
/// (exact 0-ULP for `18.0` and `18.0 - 1 ULP`; <= 1 ULP for `17.999`).
fn f32_squares_for_db(target_db: f64) -> ([f32; 4], f64) {
    let base_bits = 10.0_f64.powf(target_db / 10.0).to_bits();
    let mut best_r = f64::from_bits(base_bits);
    let mut best_db = power_ratio_to_db_t0(best_r, 1.0);
    let mut best_err = (best_db - target_db).abs();
    for delta in -32_i64..=32_i64 {
        let cand_r = f64::from_bits(base_bits.wrapping_add_signed(delta));
        let cand_db = power_ratio_to_db_t0(cand_r, 1.0);
        let err = (cand_db - target_db).abs();
        if err < best_err {
            best_r = cand_r;
            best_db = cand_db;
            best_err = err;
            if best_db.to_bits() == target_db.to_bits() {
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
    let mut sum = 0.0_f64;
    for &x in &dws {
        sum += f64::from(x) * f64::from(x);
    }
    assert_eq!(sum.to_bits(), best_r.to_bits(), "f32 square sum must match best_r bit-exact");
    assert_eq!(
        power_ratio_to_db_t0(sum, 1.0).to_bits(),
        best_db.to_bits(),
        "power_ratio_to_db_t0(sum, 1.0) must match best_db bit-exact"
    );
    (dws, best_db)
}

#[test]
fn verify_quant_imatrix_t0_f64_unit_formula_boundaries_and_errors() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Exact T0 f64 division (NOT f32 quant_weights division): 1.0_f32 / 3_i64 in f64 vs f32.
    let h_gguf = imatrix_column_weight_t0(
        true,
        &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[3, 7],
        "blk.0.ffn_down_exps.weight",
        0,
        0,
        3,
    )
    .unwrap();
    let want_f64 = 1.0_f64 / 3.0_f64;
    let wrong_f32 = f64::from(1.0_f32 / 3.0_f32);
    assert_eq!(h_gguf.to_bits(), want_f64.to_bits());
    assert_ne!(h_gguf.to_bits(), wrong_f32.to_bits(), "must divide in f64, not f32");

    let h_exp1 = imatrix_column_weight_t0(
        true,
        &[1.0_f32, 2.0, 3.0, 4.0, 5.0, 6.0],
        &[3, 7],
        "blk.0.ffn_down_exps.weight",
        1,
        2,
        3,
    )
    .unwrap();
    assert_eq!(h_exp1.to_bits(), (6.0_f64 / 7.0_f64).to_bits());

    // Legacy .dat: stored[m * K + j] / (ncall as f64).
    let h_leg = imatrix_column_weight_t0(
        false,
        &[10.0_f32, 20.0, 30.0],
        &[6],
        "blk.0.ffn_down.weight",
        0,
        1,
        3,
    )
    .unwrap();
    assert_eq!(h_leg.to_bits(), (20.0_f64 / 6.0_f64).to_bits());

    // 2. Pinned error strings on invalid count, OOB, and invalid weight.
    assert_eq!(
        imatrix_column_weight_t0(true, &[1.0; 6], &[3, 0], "blk.0.ffn_down_exps.weight", 1, 0, 3)
            .unwrap_err()
            .to_string(),
        "invalid argument: verify-quant: imatrix entry blk.0.ffn_down_exps.weight matrix 1 has non-positive count 0"
    );
    assert_eq!(
        imatrix_column_weight_t0(false, &[1.0; 3], &[-2], "blk.0.ffn_down.weight", 0, 1, 3)
            .unwrap_err()
            .to_string(),
        "invalid argument: verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 has non-positive count -2"
    );
    assert_eq!(
        imatrix_column_weight_t0(true, &[1.0; 6], &[3, 3], "blk.0.ffn_down_exps.weight", 2, 0, 3)
            .unwrap_err()
            .to_string(),
        "invalid argument: verify-quant: imatrix entry blk.0.ffn_down_exps.weight (expert=2, col=0) out of bounds"
    );
    assert_eq!(
        imatrix_column_weight_t0(true, &[1.0, -0.5, 1.0], &[3], "blk.0.ffn_down.weight", 0, 1, 3)
            .unwrap_err()
            .to_string(),
        "invalid argument: verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 col 1 has invalid weight"
    );
    assert_eq!(
        imatrix_column_weight_t0(true, &[1.0, f32::NAN, 1.0], &[3], "blk.0.ffn_down.weight", 0, 1, 3)
            .unwrap_err()
            .to_string(),
        "invalid argument: verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 col 1 has invalid weight"
    );

    // 3. h == 0 drops column cleanly (including non-finite NaN/+Inf powers so `0.0 * power`
    //    would poison the sum immediately); all-zero weights refuse; non-finite SNR refuses.
    let mut acc = ActEditSnrAccum::new();
    acc.push(0.0, f64::NAN, f64::INFINITY).unwrap(); // dropped: must NOT evaluate 0.0 * NaN/Inf
    acc.push(0.0, f64::INFINITY, f64::NAN).unwrap(); // dropped: must NOT evaluate 0.0 * Inf/NaN
    acc.push(-0.0, f64::NAN, f64::INFINITY).unwrap(); // canonical zero weight dropped cleanly
    acc.push(0.0, 1.0, 1e9).unwrap(); // dropped noisy finite column
    acc.push(2.5, 100.0, 1.0).unwrap(); // exact 20 dB
    let snr = acc.finish_t0().unwrap();
    assert_eq!(snr.to_bits(), power_ratio_to_db_t0(250.0, 2.5).to_bits());

    // 4. Non-associative 3-term ordering `[1.0, 2^-53, 2^-53]` vs reversed `[2^-53, 2^-53, 1.0]`:
    //    ascending sums to `1.0` (0 dB), reversed sums to `1.0 + 2^-52` (> 0 dB).
    let half_ulp = f64::from_bits(0x3ca0_0000_0000_0000); // 2^-53
    let one_plus_ulp = f64::from_bits(0x3ff0_0000_0000_0001); // 1.0 + 2^-52
    let mut ord_asc = ActEditSnrAccum::new();
    ord_asc.push(1.0, 1.0, 1.0).unwrap();
    ord_asc.push(1.0, half_ulp, 0.0).unwrap();
    ord_asc.push(1.0, half_ulp, 0.0).unwrap();
    let snr_asc = ord_asc.finish_t0().unwrap();
    let mut ord_rev = ActEditSnrAccum::new();
    ord_rev.push(1.0, half_ulp, 0.0).unwrap();
    ord_rev.push(1.0, half_ulp, 0.0).unwrap();
    ord_rev.push(1.0, 1.0, 1.0).unwrap();
    let snr_rev = ord_rev.finish_t0().unwrap();
    assert_eq!(snr_asc.to_bits(), power_ratio_to_db_t0(1.0, 1.0).to_bits());
    assert_eq!(snr_rev.to_bits(), power_ratio_to_db_t0(one_plus_ulp, 1.0).to_bits());
    assert_ne!(snr_asc.to_bits(), snr_rev.to_bits(), "3-term non-associative order must change bits");

    // 5. Separate `f64` mul/add vs FMA discrimination on BOTH numerator and denominator:
    //    `(1 + 2^-27) * (1 - 2^-27) = 1 - 2^-54` rounds to `1.0` under separate mul (tie-to-even),
    //    then `3*2^-53 + 1.0 -> 1.0 + 2*2^-52`; FMA yields `(1 - 2^-54) + 3*2^-53 -> 1.0 + 2^-52`.
    let h_fma = 1.0_f64 + f64::from_bits(0x3e40_0000_0000_0000); // 1 + 2^-27
    let x_fma = 1.0_f64 - f64::from_bits(0x3e40_0000_0000_0000); // 1 - 2^-27
    let init_3half = 3.0_f64 * half_ulp; // 3 * 2^-53
    let sep_sum = f64::from_bits(0x3ff0_0000_0000_0002); // 1.0 + 2 * 2^-52
    let fma_sum = f64::from_bits(0x3ff0_0000_0000_0001); // 1.0 + 1 * 2^-52
    assert_eq!(h_fma.mul_add(x_fma, init_3half).to_bits(), fma_sum.to_bits());

    let mut num_sep_acc = ActEditSnrAccum::new();
    num_sep_acc.push(1.0, init_3half, 1.0).unwrap();
    num_sep_acc.push(h_fma, x_fma, 0.0).unwrap();
    let snr_num_sep = num_sep_acc.finish_t0().unwrap();
    assert_eq!(snr_num_sep.to_bits(), power_ratio_to_db_t0(sep_sum, 1.0).to_bits());
    assert_ne!(snr_num_sep.to_bits(), power_ratio_to_db_t0(fma_sum, 1.0).to_bits());

    let mut den_sep_acc = ActEditSnrAccum::new();
    den_sep_acc.push(1.0, 1.0, init_3half).unwrap();
    den_sep_acc.push(h_fma, 0.0, x_fma).unwrap();
    let snr_den_sep = den_sep_acc.finish_t0().unwrap();
    assert_eq!(snr_den_sep.to_bits(), power_ratio_to_db_t0(1.0, sep_sum).to_bits());
    assert_ne!(snr_den_sep.to_bits(), power_ratio_to_db_t0(1.0, fma_sum).to_bits());

    let mut zero_acc = ActEditSnrAccum::new();
    zero_acc.push(0.0, 10.0, 0.1).unwrap();
    assert_eq!(
        zero_acc.finish_t0().unwrap_err().to_string(),
        "invalid argument: verify-quant: activation-weighted SNR has zero weight on every edited column"
    );

    let mut nonfinite_acc = ActEditSnrAccum::new();
    nonfinite_acc.push(1.0, 0.0, 1.0).unwrap(); // ln_f64(0.0) = -inf
    assert_eq!(
        nonfinite_acc.finish_t0().unwrap_err().to_string(),
        "invalid argument: verify-quant: non-finite activation-weighted SNR"
    );
}

#[test]
fn verify_quant_cli_t0_nonassociative_ordering_and_default_18db_gate() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-vq-t0-order-gate", "work");
    let (d_model, d_ff, n_exp) = (16usize, 64usize, 17usize);

    // -------------------------------------------------------------------------
    // Part A: End-to-end CLI exact-bits (`to_bits()`) non-associative ordering
    // spanning tensor names (`blk.0` vs `blk.1`), experts (`0..=16`), and
    // columns (`1..=33`), with `edits.json` scrambled on every key!
    //
    // In true ascending `(gguf_name, expert, col)` order:
    //   - `blk.0.ffn_down.weight` col 1:       h = 1.0,   sig = 1.0, err = 2^-7
    //   - `blk.0.ffn_down.weight` cols 2..=17: h = 2^-53, sig = 1.0, err = 2^-5 (16 cols)
    //   - `blk.0.ffn_down.weight` cols 18..=33: h = 2^-52, sig = 1.0, err = 2^-5 (16 cols)
    //   - `blk.1.ffn_down_exps.weight` exp 0 col 1:      h = 1.0,   sig = 1.0, err = 2^-7
    //   - `blk.1.ffn_down_exps.weight` exps 1..=16 col 1: h = 2^-52, sig = 1.0, err = 2^-5 (16 exps)
    //
    // In production ascending order, cols `18..=33` (`2^-52`) contribute after the first `1.0`
    // (`num = 2.0 + 8 * 2^-51`), whereas dropping the leading `gguf_name` key sorts stably by
    // `(expert, col)` putting both `1.0` terms first so `cols 18..=33` absorb into `2.0`
    // (`num = 2.0`). Dropping `expert`, dropping `col`, or skipping the sort all produce distinct
    // `act_edit_snr_db` bits as well!
    // -------------------------------------------------------------------------
    let w0_base = vec![0.0_f32; d_model * d_ff];
    let mut w0_new = vec![0.0_f32; d_model * d_ff];
    let mut q0_new = vec![0.0_f32; d_model * d_ff];

    // Large col 1 on blk.0: dw[0] = 1.0 -> sig = 1.0; de[1] = de[2] = 2^-4 -> err = 2^-7 (21.07 dB)
    w0_new[1] = 1.0;
    q0_new[1] = 1.0;
    q0_new[d_ff + 1] = 0.0625; // 2^-4
    q0_new[2 * d_ff + 1] = 0.0625;

    // 32 tiny cols 2..=33 on blk.0: dw[0] = 1.0 -> sig = 1.0; de[1] = de[2] = 2^-3 -> err = 2^-5 (15.05 dB)
    for col in 2..=33 {
        w0_new[col] = 1.0;
        q0_new[col] = 1.0;
        q0_new[d_ff + col] = 0.125; // 2^-3
        q0_new[2 * d_ff + col] = 0.125;
    }

    let w1_base = vec![0.0_f32; n_exp * d_model * d_ff];
    let mut w1_new = vec![0.0_f32; n_exp * d_model * d_ff];
    let mut q1_new = vec![0.0_f32; n_exp * d_model * d_ff];

    // Expert 0 col 1 on blk.1: sig = 1.0, err = 2^-7
    w1_new[1] = 1.0;
    q1_new[1] = 1.0;
    q1_new[d_ff + 1] = 0.0625;
    q1_new[2 * d_ff + 1] = 0.0625;

    // Experts 1..=16 col 1 on blk.1: sig = 1.0, err = 2^-5
    for e in 1..n_exp {
        let base = e * d_model * d_ff;
        w1_new[base + 1] = 1.0;
        q1_new[base + 1] = 1.0;
        q1_new[base + d_ff + 1] = 0.125;
        q1_new[base + 2 * d_ff + 1] = 0.125;
    }

    let ord_base_ref = work.join("ord_base_ref.gguf");
    let ord_edit_ref = work.join("ord_edit_ref.gguf");
    let ord_edit_q = work.join("ord_edit_q.gguf");
    write_f32_gguf_multi(
        &ord_base_ref,
        &[
            ("blk.0.ffn_down.weight", vec![d_ff, d_model], &w0_base),
            ("blk.1.ffn_down_exps.weight", vec![d_ff, d_model, n_exp], &w1_base),
        ],
    );
    write_f32_gguf_multi(
        &ord_edit_ref,
        &[
            ("blk.0.ffn_down.weight", vec![d_ff, d_model], &w0_new),
            ("blk.1.ffn_down_exps.weight", vec![d_ff, d_model, n_exp], &w1_new),
        ],
    );
    write_f32_gguf_multi(
        &ord_edit_q,
        &[
            ("blk.0.ffn_down.weight", vec![d_ff, d_model], &q0_new),
            ("blk.1.ffn_down_exps.weight", vec![d_ff, d_model, n_exp], &q1_new),
        ],
    );

    // Build GGUF imatrix with exact powers-of-two weights (`2^-53` and `2^-52` are exact normal f32).
    let w_2m53_f32 = f32::from_bits((127 - 53) << 23); // 2^-53
    let w_2m52_f32 = f32::from_bits((127 - 52) << 23); // 2^-52
    let mut sum2_b0 = vec![0.0_f32; d_ff];
    sum2_b0[1] = 1.0;
    sum2_b0[2..=17].fill(w_2m53_f32);
    sum2_b0[18..=33].fill(w_2m52_f32);
    let mut sum2_b1 = vec![0.0_f32; n_exp * d_ff];
    sum2_b1[1] = 1.0;
    for e in 1..n_exp {
        sum2_b1[e * d_ff + 1] = w_2m52_f32;
    }
    let mut im_entries = BTreeMap::new();
    im_entries.insert(
        "blk.0.ffn_down.weight".into(),
        ImatrixEntry { in_sum2: sum2_b0, counts: vec![1], in_sum: None },
    );
    im_entries.insert(
        "blk.1.ffn_down_exps.weight".into(),
        ImatrixEntry { in_sum2: sum2_b1, counts: vec![1; n_exp], in_sum: None },
    );
    let ord_im_path = work.join("ord_im.gguf");
    let ord_im = Imatrix {
        format: ImatrixFormat::Gguf,
        entries: im_entries,
        datasets: vec!["calib.txt".into()],
        chunk_count: 1,
        chunk_size: 64,
    };
    std::fs::write(&ord_im_path, ord_im.to_gguf_bytes().unwrap()).unwrap();

    // Scrambled `edits.json`: `blk.1` listed BEFORE `blk.0`, experts descending `16..=0`,
    // and `blk.0` `col_indices` descending `33..=1`.
    let mut target_objs: Vec<String> = Vec::new();
    for e in (0..n_exp).rev() {
        target_objs.push(format!(
            r#"{{"layer":1,"expert":{e},"target_kind":"moe_down","gguf_tensor_name":"blk.1.ffn_down_exps.weight","col_indices":[1]}}"#
        ));
    }
    let desc_cols: Vec<String> = (1..=33).rev().map(|c| c.to_string()).collect();
    target_objs.push(format!(
        r#"{{"layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[{}]}}"#,
        desc_cols.join(",")
    ));
    let ord_edits_path = work.join("ord_edits.json");
    std::fs::write(&ord_edits_path, format!(r#"{{"targets":[{}]}}"#, target_objs.join(","))).unwrap();

    let out_ord = run_vq(&[
        "--base-float-gguf", ord_base_ref.to_str().unwrap(),
        "--edited-float-gguf", ord_edit_ref.to_str().unwrap(),
        "--edits", ord_edits_path.to_str().unwrap(),
        "--base-gguf", ord_base_ref.to_str().unwrap(),
        "--edited-gguf", ord_edit_q.to_str().unwrap(),
        "--imatrix", ord_im_path.to_str().unwrap(),
    ]);
    assert!(out_ord.status.success(), "ordering CLI failed:\n{}", String::from_utf8_lossy(&out_ord.stderr));
    let doc_ord = json::parse_bytes(&out_ord.stdout).unwrap();
    assert_eq!(doc_ord.get("column_count").and_then(Json::as_u64), Some(50));
    assert_eq!(doc_ord.get("passed"), Some(&Json::Bool(true)));
    assert_eq!(doc_ord.get("min_act_snr_db").and_then(Json::as_f64), Some(18.0));

    // Build the exact JSON-order key/term list and derive production + reduced-comparator orders
    // via Rust's actual stable `sort_by` (matching `examples/wsp/verify_quant.rs:231-235`).
    type KeyTerm = (&'static str, usize, usize, (f64, f64, f64));
    type KeyCmp = fn(&KeyTerm, &KeyTerm) -> std::cmp::Ordering;
    let err_lg = 2.0_f64.powi(-7);
    let err_sm = 2.0_f64.powi(-5);
    let mut json_items: Vec<KeyTerm> = Vec::with_capacity(50);
    for e in (0..n_exp).rev() {
        let term = if e == 0 {
            (1.0_f64, 1.0_f64, err_lg)
        } else {
            (f64::from(w_2m52_f32), 1.0_f64, err_sm)
        };
        json_items.push(("blk.1.ffn_down_exps.weight", e, 1, term));
    }
    for col in (1..=33).rev() {
        let term = if col == 1 {
            (1.0_f64, 1.0_f64, err_lg)
        } else if col <= 17 {
            (f64::from(w_2m53_f32), 1.0_f64, err_sm)
        } else {
            (f64::from(w_2m52_f32), 1.0_f64, err_sm)
        };
        json_items.push(("blk.0.ffn_down.weight", 0, col, term));
    }

    let eval_with = |mut items: Vec<KeyTerm>, cmp: Option<KeyCmp>| {
        if let Some(f) = cmp {
            items.sort_by(f);
        }
        let terms: Vec<(f64, f64, f64)> = items.into_iter().map(|x| x.3).collect();
        independent_pooled_snr_t0(&terms)
    };

    let want_asc_snr = eval_with(
        json_items.clone(),
        Some(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1)).then_with(|| a.2.cmp(&b.2))),
    );
    let got_ord_snr = doc_ord.get("act_edit_snr_db").and_then(Json::as_f64).unwrap();
    assert_eq!(want_asc_snr.to_bits(), 0x4035_1275_202e_6d5b);
    assert_eq!(
        got_ord_snr.to_bits(),
        want_asc_snr.to_bits(),
        "CLI pooled SNR must match independent ascending T0 f64 oracle bit-exact"
    );

    let snr_raw_json = eval_with(json_items.clone(), None);
    let snr_no_name = eval_with(
        json_items.clone(),
        Some(|a, b| a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2))),
    );
    let snr_no_exp = eval_with(
        json_items.clone(),
        Some(|a, b| a.0.cmp(b.0).then_with(|| a.2.cmp(&b.2))),
    );
    let snr_no_col = eval_with(
        json_items,
        Some(|a, b| a.0.cmp(b.0).then_with(|| a.1.cmp(&b.1))),
    );
    for (label, bad_snr, want_bad_bits) in [
        ("unsorted_json", snr_raw_json, 0x4035_1275_202e_6d5c_u64),
        ("name_omitted_(expert,col)", snr_no_name, 0x4035_1275_202e_6d58_u64),
        ("expert_omitted_(name,col)", snr_no_exp, 0x4035_1275_202e_6d5c_u64),
        ("col_omitted_(name,expert)", snr_no_col, 0x4035_1275_202e_6d5c_u64),
    ] {
        assert_eq!(bad_snr.to_bits(), want_bad_bits, "{label}: unexpected oracle bits");
        assert_ne!(
            want_asc_snr.to_bits(),
            bad_snr.to_bits(),
            "fixture must discriminate {label} in exact dB bits"
        );
    }

    // -------------------------------------------------------------------------
    // Part B: Production default `18.0` dB gate (OMITTING `--min-act-snr-db`):
    //   - computed exact `18.0` dB (`0x4032_0000_0000_0000`) -> `passed: true`
    //   - computed `18.0 - 1 ULP` (`0x4031_ffff_ffff_ffff`) -> `passed: false`
    //   - computed `17.999` dB (nearest `power_ratio_to_db_t0` image, <= 1 ULP) -> `passed: false`
    // -------------------------------------------------------------------------
    let gate_base = work.join("gate_base.gguf");
    let zeros = vec![0.0_f32; d_model * d_ff];
    write_f32_gguf(&gate_base, "blk.0.ffn_down.weight", vec![d_ff, d_model], &zeros);

    let gate_edits = work.join("gate_edits.json");
    std::fs::write(
        &gate_edits,
        r#"{"targets":[{"layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[5]}]}"#,
    )
    .unwrap();

    let mut gate_sum2 = vec![0.0_f32; d_ff];
    gate_sum2[5] = 1.0;
    let gate_im = work.join("gate_im.dat");
    write_legacy_imatrix(&gate_im, &[("blk.0.ffn_down.weight", 1, &gate_sum2)]);

    let below_18_by_1ulp = f64::from_bits(18.0_f64.to_bits() - 1);
    for (tag, target_db, require_exact_target_bits, want_passed) in [
        ("exact_18", 18.0_f64, true, true),
        ("below_18_by_1ulp", below_18_by_1ulp, true, false),
        ("below_17_999", 17.999_f64, false, false),
    ] {
        let (dws, want_db) = f32_squares_for_db(target_db);
        if require_exact_target_bits {
            assert_eq!(want_db.to_bits(), target_db.to_bits(), "{tag}: must hit exact target bits");
        } else {
            assert!(
                (want_db - target_db).abs() <= 4e-15 && want_db < 18.0,
                "{tag}: expected within 1 ULP of {target_db}, got {want_db}"
            );
        }
        let mut w_new = vec![0.0_f32; d_model * d_ff];
        let mut q_new = vec![0.0_f32; d_model * d_ff];
        for (r, &dw) in dws.iter().enumerate() {
            w_new[r * d_ff + 5] = dw;
            q_new[r * d_ff + 5] = dw;
        }
        q_new[4 * d_ff + 5] = 1.0; // delta_err_sq = 1.0 exact

        let edit_ref_path = work.join(format!("gate_{tag}_ref.gguf"));
        let edit_q_path = work.join(format!("gate_{tag}_q.gguf"));
        write_f32_gguf(&edit_ref_path, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);
        write_f32_gguf(&edit_q_path, "blk.0.ffn_down.weight", vec![d_ff, d_model], &q_new);

        // Intentionally omit `--min-act-snr-db` to exercise the production default 18.0 dB gate!
        let out = run_vq(&[
            "--base-float-gguf", gate_base.to_str().unwrap(),
            "--edited-float-gguf", edit_ref_path.to_str().unwrap(),
            "--edits", gate_edits.to_str().unwrap(),
            "--base-gguf", gate_base.to_str().unwrap(),
            "--edited-gguf", edit_q_path.to_str().unwrap(),
            "--imatrix", gate_im.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "{tag} default-gate CLI failed:\n{}", String::from_utf8_lossy(&out.stderr));
        let doc = json::parse_bytes(&out.stdout).unwrap();
        let got_snr = doc.get("act_edit_snr_db").and_then(Json::as_f64).unwrap();
        let got_min = doc.get("min_act_snr_db").and_then(Json::as_f64).unwrap();
        assert_eq!(
            got_snr.to_bits(),
            want_db.to_bits(),
            "{tag}: expected exact act_edit_snr_db={want_db}, got {got_snr}"
        );
        assert_eq!(got_min.to_bits(), 18.0_f64.to_bits(), "{tag}: default min_act_snr_db must be 18.0");
        assert_eq!(
            doc.get("passed"),
            Some(&Json::Bool(want_passed)),
            "{tag}: default 18.0 dB gate passed mismatch for act_edit_snr_db={got_snr}"
        );
    }
}
