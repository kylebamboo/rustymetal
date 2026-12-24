#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Fix Packet Round 1 regressions for `wsp-hybrid-gdn-readout`:
//! - GGUF-backed portable `wsp export` refusal on `LinearAttnOut` (no output written)
//! - `wsp verify-quant` CLI fail-closed refusal on `linear_attn_out` / `ssm_out`
//! - §10 chain-rule directional-slope verification through a real GDN projection + residual add

use crate::hybrid_gdn_readout::{
    D, DV, build_qwen35_hybrid, write_qwen35_gguf,
};
use crate::tmp_path::TmpPath;
use crate::{TELEMETRY_LOCK, bin, err_msg};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::nn::{Linear, LlamaModel, Mixer};
use rustymetal::wsp::edit_bundle::{ExportEditsOpts, ExportFormat, export_edits_to_adapter};
use rustymetal::wsp::{
    ColumnTarget, EditOp, WeightEditSession, detach_mapped_float_wsp_targets, dot_f64,
    normalize_f64,
};
use rustymetal::{BinaryOp, Device, Dtype, Error};
use std::process::Command;

#[test]
fn portable_export_refuses_gguf_backed_linear_attn_out_without_writing_output() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-gdn-export-refuse", "gguf");
    let hf_dir = dir.join("hf");
    let spec = build_qwen35_hybrid(&hf_dir, Dtype::BF16, 2, 6, 0x3510);
    let base_gguf = dir.join("base.gguf");
    write_qwen35_gguf(&base_gguf, &spec, GgmlType::BF16, None);

    let mut m = Gguf::open(&base_gguf, Device::Gpu).unwrap().load_model().unwrap();
    detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    sess.apply(
        &mut m,
        &EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::LinearAttnOut,
            cols: vec![0, DV + 1, 5 * DV],
            scale: 0.5,
        },
    )
    .unwrap();
    let edits_path = dir.join("edits.json");
    std::fs::write(&edits_path, sess.edits_json()).unwrap();

    // GGUF-backed portable export MUST fail closed with verbatim Error::Unsupported and zero output.
    for (tag, fmt) in [
        ("peft", ExportFormat::Peft),
        ("gguf-lora", ExportFormat::GgufLora),
        ("edit-st", ExportFormat::EditSafetensors),
    ] {
        let out_path = dir.join(format!("should-not-exist-{tag}.safetensors"));
        let opts = ExportEditsOpts { format: fmt, ..ExportEditsOpts::default() };
        let err = export_edits_to_adapter(&base_gguf, &edits_path, &out_path, &opts).unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{tag}: got {err:?}");
        assert_eq!(
            err_msg(err),
            "wsp export: LinearAttnOut portable export from GGUF-backed models is unsupported (on-disk ssm_out is tiled)"
        );
        assert!(!out_path.exists(), "{tag}: must not create output file");
    }

    // Safetensors-backed portable export (untiled HF layout) still succeeds cleanly.
    let st_out = dir.join("ok-edit-bundle.safetensors");
    let st_opts = ExportEditsOpts { format: ExportFormat::EditSafetensors, ..ExportEditsOpts::default() };
    let sum = export_edits_to_adapter(&hf_dir, &edits_path, &st_out, &st_opts).unwrap();
    assert_eq!(sum.tensors_exported, 1);
    assert!(st_out.exists());
}

#[test]
fn verify_quant_cli_refuses_linear_attn_out_ssm_out_fail_closed() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-gdn-vq-refuse", "cli");
    let hf_dir = dir.join("hf");
    let spec = build_qwen35_hybrid(&hf_dir, Dtype::BF16, 2, 6, 0x3511);
    let base_gguf = dir.join("base.gguf");
    write_qwen35_gguf(&base_gguf, &spec, GgmlType::BF16, None);

    let mut m = Gguf::open(&base_gguf, Device::Gpu).unwrap().load_model().unwrap();
    detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    sess.apply(
        &mut m,
        &EditOp::ScaleColumns {
            layer: 0,
            target: ColumnTarget::LinearAttnOut,
            cols: vec![0, DV + 2],
            scale: 0.75,
        },
    )
    .unwrap();
    let edits_path = dir.join("edits.json");
    std::fs::write(&edits_path, sess.edits_json()).unwrap();

    let out = Command::new(bin())
        .args([
            "wsp",
            "verify-quant",
            "--base-float-gguf",
            base_gguf.to_str().unwrap(),
            "--edited-float-gguf",
            base_gguf.to_str().unwrap(),
            "--edits",
            edits_path.to_str().unwrap(),
            "--base-gguf",
            base_gguf.to_str().unwrap(),
            "--edited-gguf",
            base_gguf.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!out.status.success(), "verify-quant must refuse LinearAttnOut / ssm_out");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("verify-quant: LinearAttnOut / ssm_out target (blk.0.ssm_out.weight) is unsupported"),
        "unexpected stderr: {stderr}"
    );
}

#[test]
fn gdn_linear_attn_out_chain_rule_directional_slope_matches_probe_wire() {
    let _g = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("wsp-gdn-slope", "f32");
    let hf_dir = dir.join("hf");
    let hv = 6usize;
    let _ = build_qwen35_hybrid(&hf_dir, Dtype::F32, 2, hv, 0x3512);

    let toks = [3u32, 11, 19, 27, 4];
    let pos = [1usize, 4];
    let mut m = LlamaModel::load(&hf_dir, Device::Gpu).unwrap();
    detach_mapped_float_wsp_targets(&mut m).unwrap();

    // 1. Capture pre-`out_proj` wire `a_t` via `attention_o_inputs_at` (Exact tier).
    let tap = m.attention_o_inputs_at(&toks, &[0], Some(&pos), 1).unwrap()[0].clone().unwrap();
    assert_eq!(tap.o_input.shape(), &[pos.len(), hv * DV]);
    let a_vals = tap.o_input.to_vec().unwrap();

    // 2. Compute baseline post-GDN residual `x_mid0 = x0 + gdn(h0)` and extract W0 columns.
    let x0 = m.embed.forward(&toks, Device::Gpu).unwrap().try_reshape(&[1, toks.len(), D]).unwrap();
    let h0 = m.layers[0].input_norm.forward(&x0).unwrap();
    let (y0, w0_vals) = {
        let Mixer::Linear(la) = &m.layers[0].mixer else { panic!() };
        let (y, _) = la.forward(&h0, None).unwrap();
        let Linear::Dense { w, .. } = &la.out else { panic!() };
        (x0.try_binary(&y, BinaryOp::Add).unwrap().to_vec().unwrap(), w.to_vec().unwrap())
    };

    // 3. Build unit direction `u_hat`, select nontrivial columns across heads, compute exact analytic
    //    signed slope `<u_hat, (W_new - W_0) a_t> = -alpha * sum_{c in C} (u_hat^T w_c) * a_t[c]`.
    let raw_dir: Vec<f64> = (0..D).map(|r| ((r as f64) * 0.37 - 5.1).sin()).collect();
    let u_hat = normalize_f64(&raw_dir).unwrap();
    let dir_f32: Vec<f32> = u_hat.iter().map(|&x| x as f32).collect();
    let cols = vec![0usize, 3, DV + 2, 3 * DV + 5, 5 * DV + 1];
    let alpha = 0.5_f32;
    let nv = hv * DV;

    let mut analytic_deltas = Vec::with_capacity(pos.len());
    for qi in 0..pos.len() {
        let mut s = 0.0_f64;
        for &c in &cols {
            let w_col: Vec<f64> = (0..D).map(|r| f64::from(w0_vals[r * nv + c])).collect();
            let proj = dot_f64(&u_hat, &w_col);
            let a_tc = f64::from(a_vals[qi * nv + c]);
            s += proj * a_tc;
        }
        analytic_deltas.push(-f64::from(alpha) * s);
    }

    // 4. Apply `EditOp::ProjectColumns` on `ColumnTarget::LinearAttnOut` and re-run post-GDN residual.
    let mut sess = WeightEditSession::new(&m).unwrap();
    sess.snapshot();
    sess.apply(
        &mut m,
        &EditOp::ProjectColumns {
            layer: 0,
            target: ColumnTarget::LinearAttnOut,
            cols,
            dir_f32,
            alpha,
            norm_preserving: false,
        },
    )
    .unwrap();

    let y1 = {
        let Mixer::Linear(la) = &m.layers[0].mixer else { panic!() };
        let (y, _) = la.forward(&h0, None).unwrap();
        x0.try_binary(&y, BinaryOp::Add).unwrap().to_vec().unwrap()
    };

    for (qi, &p) in pos.iter().enumerate() {
        let diff: Vec<f64> = (0..D)
            .map(|r| f64::from(y1[p * D + r]) - f64::from(y0[p * D + r]))
            .collect();
        let measured = dot_f64(&u_hat, &diff);
        let analytic = analytic_deltas[qi];
        assert!(analytic.abs() > 1e-4, "pos {p}: expected nontrivial slope, got {analytic}");
        assert!(
            (measured - analytic).abs() < 1e-5,
            "pos {p}: measured directional change {measured:.8} != analytic {analytic:.8}"
        );
    }

    assert!(sess.rollback(&mut m).unwrap());
}
