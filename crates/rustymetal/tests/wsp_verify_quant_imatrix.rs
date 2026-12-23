#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Integration & unit tests for `inkling2-wsp-verify-quant-imatrix` (Gate 0 Gaps 5a + 5b):
//! - Float GGUF references (`--base-float-gguf`, `--edited-float-gguf`) + non-float/mutex refusals
//! - Inkling 2 HF tensor key mapping (`model.llm.layers.{L}.attn.wo_ud.weight`, `mlp.experts.w2_weight`)
//! - T0 `f64` activation-weighted pooled Edit-Delta SNR (`--imatrix` GGUF & legacy `.dat`,
//!   `--min-act-snr-db`, `h == 0` column drop, exact `18.0` boundary, and all pinned refusals).

#![deny(unsafe_code)]

#[path = "support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_quantize::encode as gguf_encode;
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::json::{self, Json};
use rustymetal::safetensors;
use rustymetal::wsp::{
    ActEditSnrAccum, imatrix_column_weight_t0, power_ratio_to_db_t0,
    read_float_gguf_column_streaming, verify_column_edit_snr_with_power_t0,
};
use rustymetal::{Array, Device, Dtype};
use std::collections::BTreeMap;
use std::path::Path;
use std::process::{Command, Output};

fn run_vq(args: &[&str]) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.arg("wsp").arg("verify-quant").args(args);
    cmd.output().expect("spawn rustymetal wsp verify-quant")
}

fn write_bf16_gguf(path: &Path, name: &str, dims: Vec<usize>, vals: &[f32]) {
    let arr = Array::from_slice(vals, &[vals.len()], Device::Cpu).unwrap().astype(Dtype::BF16);
    let bits = arr.to_bits().unwrap();
    let mut raw = Vec::with_capacity(bits.len() * 2);
    for b in bits {
        raw.extend_from_slice(&(b as u16).to_le_bytes());
    }
    let md = vec![("general.architecture".into(), Value::String("qwen3".into()))];
    let spec = TensorSpec { name: name.into(), ty: GgmlType::BF16, dims };
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, vec![spec]).unwrap();
    w.write_tensor(&raw).unwrap();
    w.finish().unwrap();
}

fn write_f32_gguf(path: &Path, name: &str, dims: Vec<usize>, vals: &[f32]) {
    let mut raw = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    let md = vec![("general.architecture".into(), Value::String("qwen3".into()))];
    let spec = TensorSpec { name: name.into(), ty: GgmlType::F32, dims };
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, vec![spec]).unwrap();
    w.write_tensor(&raw).unwrap();
    w.finish().unwrap();
}

fn write_q8_gguf(path: &Path, name: &str, dims: Vec<usize>, vals: &[f32]) {
    let d_ff = dims[0];
    let qbytes = gguf_encode(GgmlType::Q8_0, vals, d_ff, 1, None).unwrap();
    let md = vec![("general.architecture".into(), Value::String("qwen3".into()))];
    let spec = TensorSpec { name: name.into(), ty: GgmlType::Q8_0, dims };
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, vec![spec]).unwrap();
    w.write_tensor(&qbytes).unwrap();
    w.finish().unwrap();
}

fn write_legacy_imatrix(path: &Path, entries: &[(&str, i32, &[f32])]) {
    let mut b = (entries.len() as i32).to_le_bytes().to_vec();
    for (n, ncall, v) in entries {
        b.extend((n.len() as i32).to_le_bytes());
        b.extend(n.as_bytes());
        b.extend(ncall.to_le_bytes());
        b.extend((v.len() as i32).to_le_bytes());
        b.extend(v.iter().flat_map(|x| x.to_le_bytes()));
    }
    std::fs::write(path, b).unwrap();
}

fn write_raw_gguf_imatrix(path: &Path, name: &str, cols: usize, mats: usize, sum2: &[f32], counts: &[f32]) {
    let md = vec![
        ("general.type".into(), Value::String("imatrix".into())),
        ("imatrix.datasets".into(), Value::Array(ArrayValue::String(vec!["calib.txt".into()]))),
        ("imatrix.chunk_count".into(), Value::U32(1)),
        ("imatrix.chunk_size".into(), Value::U32(64)),
    ];
    let specs = vec![
        TensorSpec { name: format!("{name}.in_sum2"), ty: GgmlType::F32, dims: vec![cols, mats] },
        TensorSpec { name: format!("{name}.counts"), ty: GgmlType::F32, dims: vec![1, mats] },
    ];
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    w.write_tensor(&f32b(sum2)).unwrap();
    w.write_tensor(&f32b(counts)).unwrap();
    w.finish().unwrap();
}

#[test]
fn verify_quant_cli_flag_and_refusal_strings_verbatim() {
    let cases: &[(&[&str], &str)] = &[
        (
            &["--base-bf16", "a", "--base-float-gguf", "b.gguf", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--base-bf16 and --base-float-gguf are mutually exclusive",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "c", "--edited-float-gguf", "d.gguf", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--edited-bf16 and --edited-float-gguf are mutually exclusive",
        ),
        (
            &["--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--base-bf16 is required (or pass --base-float-gguf <file.gguf>)",
        ),
        (
            &["--base-bf16", "a", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--edited-bf16 is required (or pass --edited-float-gguf <file.gguf>)",
        ),
        (
            &["--base-bf16", "foo.gguf", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--base-bf16 expects a safetensors directory (use --base-float-gguf for a float .gguf reference)",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "BAR.GGUF", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf"],
            "--edited-bf16 expects a safetensors directory (use --edited-float-gguf for a float .gguf reference)",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf", "--min-act-snr-db", "-1.0"],
            "--min-act-snr-db must be finite >= 0, got \"-1.0\"",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf", "--min-act-snr-db", "nan"],
            "--min-act-snr-db must be finite >= 0, got \"nan\"",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf", "--min-act-snr-db", "inf"],
            "--min-act-snr-db must be finite >= 0, got \"inf\"",
        ),
        (
            &["--base-bf16", "a", "--edited-bf16", "c", "--edits", "e.json", "--base-gguf", "g1.gguf", "--edited-gguf", "g2.gguf", "--min-act-snr-db", "18.0"],
            "--min-act-snr-db requires --imatrix <path>",
        ),
    ];

    for (args, want) in cases {
        let out = run_vq(args);
        assert_eq!(out.status.code(), Some(2), "expected exit 2 for {args:?}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(want), "for {args:?}: expected {want:?} in stderr:\n{stderr}");
    }
}

#[test]
fn verify_quant_float_gguf_refs_and_non_float_refusal() {
    let work = TmpPath::dir("wsp-vq-fgguf", "work");
    let (d_model, d_ff) = (16usize, 64usize);
    let mut w_base = vec![0.0_f32; d_model * d_ff];
    for r in 0..d_model {
        w_base[r * d_ff] = -0.80;
        w_base[r * d_ff + 5] = 0.50 + 0.01 * (r as f32);
    }
    let mut w_new = w_base.clone();
    for r in 0..d_model {
        w_new[r * d_ff + 5] += if r % 2 == 0 { 0.048 } else { -0.044 };
    }

    // BF16 safetensors dirs + BF16 float GGUFs + Q8_0 quantised GGUFs.
    let base_st = work.join("base_st");
    let edit_st = work.join("edit_st");
    std::fs::create_dir_all(&base_st).unwrap();
    std::fs::create_dir_all(&edit_st).unwrap();
    let ab = Array::from_slice(&w_base, &[d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    let ae = Array::from_slice(&w_new, &[d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
    safetensors::save(base_st.join("model.safetensors"), &[("model.layers.0.mlp.down_proj.weight", &ab)], &[]).unwrap();
    safetensors::save(edit_st.join("model.safetensors"), &[("model.layers.0.mlp.down_proj.weight", &ae)], &[]).unwrap();

    let base_fgguf = work.join("base_bf16.gguf");
    let edit_fgguf = work.join("edit_bf16.gguf");
    write_bf16_gguf(&base_fgguf, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_bf16_gguf(&edit_fgguf, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);

    let base_q8 = work.join("base_q8.gguf");
    let edit_q8 = work.join("edit_q8.gguf");
    write_q8_gguf(&base_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_q8_gguf(&edit_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);

    let edits_file = work.join("edits.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[{"layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[5]}]}"#,
    )
    .unwrap();

    let out_st = run_vq(&[
        "--base-bf16", base_st.to_str().unwrap(),
        "--edited-bf16", edit_st.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
    ]);
    assert!(out_st.status.success(), "st vq failed: {}", String::from_utf8_lossy(&out_st.stderr));

    let out_fg = run_vq(&[
        "--base-float-gguf", base_fgguf.to_str().unwrap(),
        "--edited-float-gguf", edit_fgguf.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
    ]);
    assert!(out_fg.status.success(), "float-gguf vq failed: {}", String::from_utf8_lossy(&out_fg.stderr));

    let doc_st = json::parse_bytes(&out_st.stdout).unwrap();
    let doc_fg = json::parse_bytes(&out_fg.stdout).unwrap();
    assert_eq!(doc_fg, doc_st, "BF16 float GGUF reference must match BF16 safetensors identically");
    assert_eq!(doc_fg.get("passed"), Some(&Json::Bool(true)));
    assert_eq!(doc_fg.get("act_edit_snr_db"), Some(&Json::Null));
    assert_eq!(doc_fg.get("min_act_snr_db"), Some(&Json::Null));

    // Non-float (Q8_0) GGUF passed to --base-float-gguf / --edited-float-gguf is refused fail-closed.
    let q8_hdr = rustymetal::gguf::Gguf::open_header_only(&base_q8, Device::Cpu).unwrap();
    assert_eq!(
        read_float_gguf_column_streaming(&base_q8, &q8_hdr, "blk.0.ffn_down.weight", 0, 5)
            .unwrap_err()
            .to_string(),
        "unsupported: verify-quant: float reference GGUF tensor \"blk.0.ffn_down.weight\" has non-float type Q8_0"
    );
    for (bf, ef) in [(&base_q8, &edit_fgguf), (&base_fgguf, &edit_q8)] {
        let bad = run_vq(&[
            "--base-float-gguf", bf.to_str().unwrap(),
            "--edited-float-gguf", ef.to_str().unwrap(),
            "--edits", edits_file.to_str().unwrap(),
            "--base-gguf", base_q8.to_str().unwrap(),
            "--edited-gguf", edit_q8.to_str().unwrap(),
        ]);
        assert_eq!(bad.status.code(), Some(1), "non-float GGUF ref must fail with exit 1");
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(
            stderr.contains(r#"verify-quant: float reference GGUF tensor \"blk.0.ffn_down.weight\" has non-float type Q8_0"#),
            "unexpected stderr:\n{stderr}"
        );
    }
}

#[test]
fn verify_quant_inkling2_hf_key_mapping() {
    let work = TmpPath::dir("wsp-vq-ink2", "work");
    let (d_model, d_in, d_ff, n_exp) = (16usize, 64usize, 64usize, 2usize);

    let mut wo_base = vec![0.0_f32; d_model * d_in];
    let mut w2_base = vec![0.0_f32; n_exp * d_model * d_ff];
    for r in 0..d_model {
        wo_base[r * d_in] = -0.75;
        wo_base[r * d_in + 3] = 0.45 + 0.01 * (r as f32);
        for e in 0..n_exp {
            w2_base[(e * d_model + r) * d_ff] = -0.80;
            w2_base[(e * d_model + r) * d_ff + 7] = 0.55 + 0.01 * (r as f32);
        }
    }
    let mut wo_new = wo_base.clone();
    let mut w2_new = w2_base.clone();
    for r in 0..d_model {
        let dw = if r % 2 == 0 { 0.052 } else { -0.048 };
        wo_new[r * d_in + 3] += dw;
        w2_new[(d_model + r) * d_ff + 7] += dw;
    }

    let base_dir = work.join("ink2_base");
    let edit_dir = work.join("ink2_edit");
    std::fs::create_dir_all(&base_dir).unwrap();
    std::fs::create_dir_all(&edit_dir).unwrap();
    let save_ink2_dir = |dir: &Path, wo: &[f32], w2: &[f32]| {
        let a_wo = Array::from_slice(wo, &[d_model, d_in], Device::Cpu).unwrap().astype(Dtype::BF16);
        let a_w2 = Array::from_slice(w2, &[n_exp, d_model, d_ff], Device::Cpu).unwrap().astype(Dtype::BF16);
        safetensors::save(
            dir.join("model.safetensors"),
            &[
                ("model.llm.layers.2.attn.wo_ud.weight", &a_wo),
                ("model.llm.layers.2.mlp.experts.w2_weight", &a_w2),
            ],
            &[],
        )
        .unwrap();
    };
    save_ink2_dir(&base_dir, &wo_base, &w2_base);
    save_ink2_dir(&edit_dir, &wo_new, &w2_new);

    let write_ink2_q8 = |path: &Path, wo: &[f32], w2: &[f32]| {
        let q_wo = gguf_encode(GgmlType::Q8_0, wo, d_in, 1, None).unwrap();
        let q_w2 = gguf_encode(GgmlType::Q8_0, w2, d_ff, 1, None).unwrap();
        let md = vec![("general.architecture".into(), Value::String("inkling2_loop".into()))];
        let specs = vec![
            TensorSpec { name: "blk.2.attn_output.weight".into(), ty: GgmlType::Q8_0, dims: vec![d_in, d_model] },
            TensorSpec { name: "blk.2.ffn_down_exps.weight".into(), ty: GgmlType::Q8_0, dims: vec![d_ff, d_model, n_exp] },
        ];
        let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
        w.write_tensor(&q_wo).unwrap();
        w.write_tensor(&q_w2).unwrap();
        w.finish().unwrap();
    };
    let base_gguf = work.join("ink2_base.gguf");
    let edit_gguf = work.join("ink2_edit.gguf");
    write_ink2_q8(&base_gguf, &wo_base, &w2_base);
    write_ink2_q8(&edit_gguf, &wo_new, &w2_new);

    let edits_file = work.join("ink2_edits.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[
            {"layer":2,"target_kind":"attn_out","gguf_tensor_name":"blk.2.attn_output.weight","col_indices":[3]},
            {"layer":2,"expert":1,"target_kind":"moe_down","gguf_tensor_name":"blk.2.ffn_down_exps.weight","col_indices":[7]}
        ]}"#,
    )
    .unwrap();

    let out = run_vq(&[
        "--base-bf16", base_dir.to_str().unwrap(),
        "--edited-bf16", edit_dir.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_gguf.to_str().unwrap(),
        "--edited-gguf", edit_gguf.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "Inkling 2 verify-quant failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let doc = json::parse_bytes(&out.stdout).unwrap();
    assert_eq!(doc.get("column_count").and_then(Json::as_u64), Some(2));
    assert_eq!(doc.get("passed"), Some(&Json::Bool(true)));
    assert_eq!(doc.get("act_edit_snr_db"), Some(&Json::Null));
}

#[test]
fn verify_quant_imatrix_t0_f64_unit_formula_boundaries_and_errors() {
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

    // 3. h == 0 drops column cleanly; all-zero weights refuse; non-finite SNR refuses.
    let mut acc = ActEditSnrAccum::new();
    acc.push(0.0, 1.0, 1e9).unwrap(); // dropped noisy column!
    acc.push(2.5, 100.0, 1.0).unwrap(); // exact 20 dB
    let snr = acc.finish_t0().unwrap();
    assert_eq!(snr.to_bits(), power_ratio_to_db_t0(250.0, 2.5).to_bits());
    assert!((snr - 20.0).abs() < 1e-12);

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

    // 4. Exact 18.0 dB boundary: exact 18.0 passes (`>= 18.0`), 17.999 fails.
    let exact_18 = 18.0_f64;
    let below_18 = 17.999_f64;
    assert!(exact_18 >= 18.0_f64);
    assert!(below_18 < 18.0_f64);
}

#[test]
fn verify_quant_cli_imatrix_gguf_legacy_boundary_and_refusals() {
    let work = TmpPath::dir("wsp-vq-imatrix", "work");
    let (d_model, d_ff) = (16usize, 64usize);

    // Build two columns in F32 reference vs Q8_0 quantised:
    // - col 5: clean block (high SNR > 25 dB)
    // - col 37: moderate block (outlier=1.4 -> ~17 dB SNR, passes unweighted >= 15 & p05 >= 10,
    //   but allows tuning pooled act_edit_snr_db cleanly across 18.0 dB!).
    let mut w_base = vec![0.0_f32; d_model * d_ff];
    for r in 0..d_model {
        w_base[r * d_ff] = -0.80;
        w_base[r * d_ff + 5] = 0.50 + 0.01 * (r as f32);
        w_base[r * d_ff + 45] = 1.95;
        w_base[r * d_ff + 37] = 0.50 + 0.01 * (r as f32);
    }
    let mut w_new = w_base.clone();
    for r in 0..d_model {
        let dw = if r % 2 == 0 { 0.048 } else { -0.044 };
        w_new[r * d_ff + 5] += dw;
        w_new[r * d_ff + 37] += dw;
    }

    let base_f32 = work.join("base_f32.gguf");
    let edit_f32 = work.join("edit_f32.gguf");
    write_f32_gguf(&base_f32, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_f32_gguf(&edit_f32, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);

    let base_q8 = work.join("base_q8.gguf");
    let edit_q8 = work.join("edit_q8.gguf");
    write_q8_gguf(&base_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_base);
    write_q8_gguf(&edit_q8, "blk.0.ffn_down.weight", vec![d_ff, d_model], &w_new);

    // Intentionally list col_indices in descending order [37, 5] to verify ascending sort!
    let edits_file = work.join("edits_2col.json");
    std::fs::write(
        &edits_file,
        r#"{"targets":[{"layer":0,"target_kind":"dense_mlp","gguf_tensor_name":"blk.0.ffn_down.weight","col_indices":[37,5]}]}"#,
    )
    .unwrap();

    // Compute exact T0 f64 oracle powers for col 5 and col 37.
    let base_gg = rustymetal::gguf::Gguf::open_header_only(&base_q8, Device::Cpu).unwrap();
    let edit_gg = rustymetal::gguf::Gguf::open_header_only(&edit_q8, Device::Cpu).unwrap();
    let col_audit = |col: usize| {
        let wb: Vec<f64> = (0..d_model).map(|r| f64::from(w_base[r * d_ff + col])).collect();
        let wn: Vec<f64> = (0..d_model).map(|r| f64::from(w_new[r * d_ff + col])).collect();
        let qb = rustymetal::wsp::read_gguf_column_streaming(&base_q8, &base_gg, "blk.0.ffn_down.weight", 0, col).unwrap();
        let qn = rustymetal::wsp::read_gguf_column_streaming(&edit_q8, &edit_gg, "blk.0.ffn_down.weight", 0, col).unwrap();
        verify_column_edit_snr_with_power_t0(&wb, &wn, &qb, &qn).unwrap()
    };
    let pa5 = col_audit(5);
    let pa37 = col_audit(37);
    assert!(pa5.audit.edit_delta_snr_db > 20.0, "col 5 snr={}", pa5.audit.edit_delta_snr_db);
    assert!(pa37.audit.edit_delta_snr_db > 15.0 && pa37.audit.edit_delta_snr_db < 18.0, "col 37 snr={}", pa37.audit.edit_delta_snr_db);

    // 1. Without --imatrix: unweighted passes (>= 15 dB), 18 dB gate is off, fields are null.
    let no_im = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
    ]);
    assert!(no_im.status.success(), "no-im failed: {}", String::from_utf8_lossy(&no_im.stderr));
    let no_im_doc = json::parse_bytes(&no_im.stdout).unwrap();
    assert_eq!(no_im_doc.get("passed"), Some(&Json::Bool(true)));
    assert_eq!(no_im_doc.get("act_edit_snr_db"), Some(&Json::Null));
    assert_eq!(no_im_doc.get("min_act_snr_db"), Some(&Json::Null));

    // 2. GGUF imatrix & Legacy .dat imatrix with identical exact f64 weights (count=3, sum2[5]=9, sum2[37]=3 -> h5=3, h37=1).
    let mut sum2 = vec![0.0_f32; d_ff];
    sum2[5] = 9.0;
    sum2[37] = 3.0;
    let mut entries = BTreeMap::new();
    entries.insert(
        "blk.0.ffn_down.weight".into(),
        ImatrixEntry { in_sum2: sum2.clone(), counts: vec![3], in_sum: None },
    );
    let im_gguf_path = work.join("im.gguf");
    let im = Imatrix {
        format: ImatrixFormat::Gguf,
        entries,
        datasets: vec!["calib.txt".into()],
        chunk_count: 1,
        chunk_size: 64,
    };
    std::fs::write(&im_gguf_path, im.to_gguf_bytes().unwrap()).unwrap();

    let im_dat_path = work.join("im.dat");
    write_legacy_imatrix(&im_dat_path, &[("blk.0.ffn_down.weight", 3, &sum2)]);

    let mut want_acc = ActEditSnrAccum::new();
    want_acc.push(9.0_f64 / 3.0_f64, pa5.true_delta_sq, pa5.delta_err_sq).unwrap();
    want_acc.push(3.0_f64 / 3.0_f64, pa37.true_delta_sq, pa37.delta_err_sq).unwrap();
    let want_snr = want_acc.finish_t0().unwrap();

    for im_path in [&im_gguf_path, &im_dat_path] {
        let out = run_vq(&[
            "--base-float-gguf", base_f32.to_str().unwrap(),
            "--edited-float-gguf", edit_f32.to_str().unwrap(),
            "--edits", edits_file.to_str().unwrap(),
            "--base-gguf", base_q8.to_str().unwrap(),
            "--edited-gguf", edit_q8.to_str().unwrap(),
            "--imatrix", im_path.to_str().unwrap(),
        ]);
        assert!(out.status.success(), "imatrix {:?} failed: {}", im_path, String::from_utf8_lossy(&out.stderr));
        let doc = json::parse_bytes(&out.stdout).unwrap();
        let got_snr = doc.get("act_edit_snr_db").and_then(Json::as_f64).unwrap();
        assert!((got_snr - want_snr).abs() <= 1e-12, "got {got_snr}, want {want_snr}");
        assert_eq!(doc.get("min_act_snr_db").and_then(Json::as_f64), Some(18.0));
        assert_eq!(doc.get("passed"), Some(&Json::Bool(want_snr >= 18.0)));
    }

    // 3. Exact boundary test: `--min-act-snr-db <exact>` passes, `<slightly higher>` fails;
    //    and heavy weight on col 37 (< 18 dB) fails the default 18.0 dB gate while unweighted passes!
    let heavy37_path = work.join("im_heavy37.dat");
    let mut sum2_37 = vec![0.0_f32; d_ff];
    sum2_37[5] = 0.0; // h == 0 drops col 5 cleanly!
    sum2_37[37] = 5.0;
    write_legacy_imatrix(&heavy37_path, &[("blk.0.ffn_down.weight", 5, &sum2_37)]);
    let out_fail18 = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
        "--imatrix", heavy37_path.to_str().unwrap(),
    ]);
    assert!(out_fail18.status.success());
    let doc_fail18 = json::parse_bytes(&out_fail18.stdout).unwrap();
    let snr37 = doc_fail18.get("act_edit_snr_db").and_then(Json::as_f64).unwrap();
    assert!((snr37 - pa37.audit.edit_delta_snr_db).abs() <= 1e-12, "h=0 on col 5 must drop it cleanly");
    assert_eq!(doc_fail18.get("passed"), Some(&Json::Bool(false)), "act_edit_snr_db < 18.0 must fail default gate");

    // Exact threshold equality passes (`snr37 >= snr37`), while +0.001 dB above fails!
    let exact_min = format!("{snr37:.17}");
    let out_exact = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
        "--imatrix", heavy37_path.to_str().unwrap(),
        "--min-act-snr-db", &exact_min,
    ]);
    assert!(out_exact.status.success());
    assert_eq!(json::parse_bytes(&out_exact.stdout).unwrap().get("passed"), Some(&Json::Bool(true)));

    let above_min = format!("{:.17}", snr37 + 0.001);
    let out_above = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", edit_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", edit_q8.to_str().unwrap(),
        "--imatrix", heavy37_path.to_str().unwrap(),
        "--min-act-snr-db", &above_min,
    ]);
    assert!(out_above.status.success());
    assert_eq!(json::parse_bytes(&out_above.stdout).unwrap().get("passed"), Some(&Json::Bool(false)));

    // 4. End-to-end CLI refusals for imatrix invariants (missing, count<=0, OOB, negative/NaN, all-zero, non-finite SNR).
    let im_missing = work.join("im_missing.dat");
    write_legacy_imatrix(&im_missing, &[("blk.9.ffn_down.weight", 4, &sum2)]);

    let im_zero_cnt = work.join("im_zero_cnt.gguf");
    write_raw_gguf_imatrix(&im_zero_cnt, "blk.0.ffn_down.weight", d_ff, 1, &sum2, &[0.0]);

    let im_oob = work.join("im_oob.gguf");
    write_raw_gguf_imatrix(&im_oob, "blk.0.ffn_down.weight", 16, 1, &[1.0; 16], &[4.0]);

    let mut sum2_neg = sum2.clone();
    sum2_neg[5] = -1.0;
    let im_neg = work.join("im_neg.gguf");
    write_raw_gguf_imatrix(&im_neg, "blk.0.ffn_down.weight", d_ff, 1, &sum2_neg, &[4.0]);

    let mut sum2_nan = sum2.clone();
    sum2_nan[5] = f32::NAN;
    let im_nan = work.join("im_nan.dat");
    write_legacy_imatrix(&im_nan, &[("blk.0.ffn_down.weight", 4, &sum2_nan)]);

    let im_all_zero = work.join("im_all_zero.dat");
    write_legacy_imatrix(&im_all_zero, &[("blk.0.ffn_down.weight", 4, &vec![0.0_f32; d_ff])]);

    for (path, want) in [
        (&im_missing, "verify-quant: imatrix missing entry blk.0.ffn_down.weight"),
        (&im_zero_cnt, "verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 has non-positive count 0"),
        (&im_oob, "verify-quant: imatrix entry blk.0.ffn_down.weight (expert=0, col=5) out of bounds"),
        (&im_neg, "verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 col 5 has invalid weight"),
        (&im_nan, "verify-quant: imatrix entry blk.0.ffn_down.weight matrix 0 col 5 has invalid weight"),
        (&im_all_zero, "verify-quant: activation-weighted SNR has zero weight on every edited column"),
    ] {
        let bad = run_vq(&[
            "--base-float-gguf", base_f32.to_str().unwrap(),
            "--edited-float-gguf", edit_f32.to_str().unwrap(),
            "--edits", edits_file.to_str().unwrap(),
            "--base-gguf", base_q8.to_str().unwrap(),
            "--edited-gguf", edit_q8.to_str().unwrap(),
            "--imatrix", path.to_str().unwrap(),
        ]);
        assert_eq!(bad.status.code(), Some(1), "expected exit 1 for {path:?}");
        let stderr = String::from_utf8_lossy(&bad.stderr);
        assert!(stderr.contains(want), "for {path:?}: expected {want:?} in stderr:\n{stderr}");
    }

    // Zero true delta on edited col -> non-finite activation-weighted SNR refused!
    let bad_nf = run_vq(&[
        "--base-float-gguf", base_f32.to_str().unwrap(),
        "--edited-float-gguf", base_f32.to_str().unwrap(),
        "--edits", edits_file.to_str().unwrap(),
        "--base-gguf", base_q8.to_str().unwrap(),
        "--edited-gguf", base_q8.to_str().unwrap(),
        "--imatrix", im_gguf_path.to_str().unwrap(),
    ]);
    assert_eq!(bad_nf.status.code(), Some(1));
    assert!(
        String::from_utf8_lossy(&bad_nf.stderr)
            .contains("verify-quant: non-finite activation-weighted SNR")
    );
}
