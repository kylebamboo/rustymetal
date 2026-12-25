#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice B (`wsp-contrastive-and-capi`) unit & CLI integration tests (`approved-spec.md` §3.1–§3.5):
//! - `WeightEditSession::seed_protected_ffn_direction` `hidden_size ± 1` guard before basis check,
//!   non-finite/zero refusal, and `SnapshotFrame` LIFO rollback (`snapshot -> seed -> rollback`,
//!   `snapshot -> inner -> seed -> commit -> outer rollback`, atomic failed-rollback preservation).
//! - `rustymetal wsp edit` missing-flag & malformed-JSONL exit-2 verbatim refusal strings.
//! - End-to-end `rustymetal wsp edit --contrastive-spans [--protect-spans] --save-checkpoint` on
//!   non-loop dense BF16 and 2-shard BF16 Gemma 4 Parallel-MoE fixtures + 0-ULP `apply-edits` replay.

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use reference::ops::sqrt_f64;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::wsp::{
    ColumnTarget, EditOp, TensorTarget, WeightEditSession, dot_f64,
};
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

fn run_wsp(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .arg("wsp")
        .args(args)
        .output()
        .unwrap()
}

fn write_nonloop_dense_bf16(dir: &Path) {
    let (v, d, h, hkv, hd, f) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    let mut s = 0x5753_5045_4449_5401u64;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..2usize {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

#[test]
fn seed_protected_ffn_direction_hidden_size_guard_and_lifo_snapshot_rollback() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-seed-lifo", "work");
    let model_dir = work.join("dense");
    write_nonloop_dense_bf16(&model_dir);
    let mut model = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();

    // 1. Rejects `hidden_size - 1` (15) and `hidden_size + 1` (17) on FIRST seed before basis check.
    let err_short = sess.seed_protected_ffn_direction(0, &[1.0_f64; 15]).unwrap_err();
    assert_eq!(
        err_short.to_string(),
        "invalid argument: seed_protected_ffn_direction: direction length 15 != hidden_size 16"
    );
    let err_long = sess.seed_protected_ffn_direction(0, &[1.0_f64; 17]).unwrap_err();
    assert_eq!(
        err_long.to_string(),
        "invalid argument: seed_protected_ffn_direction: direction length 17 != hidden_size 16"
    );
    assert!(sess.protected_ffn_basis(0).is_empty(), "failed seed must not poison basis");

    // 2. Rejects non-finite and zero vectors of length `hidden_size`.
    let err_zero = sess.seed_protected_ffn_direction(0, &[0.0_f64; 16]).unwrap_err();
    assert_eq!(
        err_zero.to_string(),
        "invalid argument: seed_protected_ffn_direction: direction must be finite and non-zero"
    );
    let mut nan_v = [1.0_f64; 16];
    nan_v[3] = f64::NAN;
    let err_nan = sess.seed_protected_ffn_direction(0, &nan_v).unwrap_err();
    assert_eq!(
        err_nan.to_string(),
        "invalid argument: seed_protected_ffn_direction: direction must be finite and non-zero"
    );

    // 3. `snapshot -> seed -> rollback` pops the seeded direction cleanly.
    let mut e0 = [0.0_f64; 16];
    e0[0] = 2.0;
    let mut near_e0 = [0.0_f64; 16];
    near_e0[0] = sqrt_f64(1.0 - 0.01);
    near_e0[1] = 0.10;

    sess.snapshot();
    sess.seed_protected_ffn_direction(0, &e0).unwrap();
    assert_eq!(sess.protected_ffn_basis(0).len(), 1);
    assert!(sess.project_candidate(0, TensorTarget::SharedDown, &near_e0).is_err());
    assert!(sess.rollback(&mut model).unwrap());
    assert!(sess.protected_ffn_basis(0).is_empty(), "rollback must pop protected seed");
    assert!(
        sess.project_candidate(0, TensorTarget::SharedDown, &near_e0).is_ok(),
        "unwound protected seed must no longer block candidate projection"
    );

    // 4. Session-level seed + nested `outer snapshot -> inner snapshot -> seed2 -> commit -> seed3 -> outer rollback`
    //    preserves session-level seed bit-for-bit (`to_bits()`) and unwinds both inner-committed and outer seeds.
    sess.seed_protected_ffn_direction(1, &e0).unwrap();
    let base_b0_bits: Vec<u64> =
        sess.protected_ffn_basis(1)[0].iter().map(|x| x.to_bits()).collect();

    let mut e1 = [0.0_f64; 16];
    e1[1] = 3.0;
    let mut e2 = [0.0_f64; 16];
    e2[2] = -1.5;

    sess.snapshot(); // outer
    sess.snapshot(); // inner
    sess.seed_protected_ffn_direction(1, &e1).unwrap();
    assert_eq!(sess.protected_ffn_basis(1).len(), 2);
    assert!(sess.commit(), "inner commit merges protected_dirs_pushed into outer frame");
    sess.seed_protected_ffn_direction(1, &e2).unwrap();
    assert_eq!(sess.protected_ffn_basis(1).len(), 3);

    // Failed rollback pre-validation (external clone on edited weight) must NOT pop protected seeds!
    sess.apply(
        &mut model,
        &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
    )
    .unwrap();
    let leaked = match &model.layers[1].mlp {
        FeedForward::Dense(m) => match &m.down {
            Linear::Dense { w, .. } => w.clone(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    };
    assert!(matches!(sess.rollback(&mut model), Err(Error::Unsupported(_))));
    assert_eq!(
        sess.protected_ffn_basis(1).len(),
        3,
        "failed rollback must keep protected_ffn_basis intact"
    );
    drop(leaked);

    assert!(sess.rollback(&mut model).unwrap());
    assert_eq!(sess.protected_ffn_basis(1).len(), 1);
    let after_b0_bits: Vec<u64> =
        sess.protected_ffn_basis(1)[0].iter().map(|x| x.to_bits()).collect();
    assert_eq!(base_b0_bits, after_b0_bits, "session-level seed bits must be 0-ULP preserved");
}

#[test]
fn wsp_edit_cli_missing_flags_and_jsonl_refusals_verbatim() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-edit-refusals", "work");
    let fake_model = work.join("m");
    let fm = fake_model.to_str().unwrap();

    // 1. Missing subcommand verbatim message (preserving `missing wsp subcommand` prefix).
    let no_sub = run_wsp(&[]);
    assert_eq!(no_sub.status.code(), Some(2));
    let s_no_sub = String::from_utf8_lossy(&no_sub.stderr);
    assert!(
        s_no_sub.starts_with(
            "error: missing wsp subcommand (expected auto-deloop, edit, build-cov, unlearn, probe-depth, implant, discover, cache-prelude, tune-loop, apply-edits, export, or verify-quant)\n"
        ),
        "unexpected stderr: {s_no_sub:?}"
    );

    // 2. Missing required flags on `wsp edit`.
    for args in [
        vec!["edit"],
        vec!["edit", "--model", fm],
        vec!["edit", "--contrastive-spans", "x.jsonl"],
    ] {
        let out = run_wsp(&args);
        assert_eq!(out.status.code(), Some(2));
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            err.starts_with("error: edit requires --model and --contrastive-spans\n"),
            "args={args:?} -> {err:?}"
        );
    }

    // 3. Empty JSONL file.
    let empty_p = work.join("empty.jsonl");
    std::fs::write(&empty_p, "   \n\t\n").unwrap();
    let out_empty = run_wsp(&["edit", "--model", fm, "--contrastive-spans", empty_p.to_str().unwrap()]);
    assert_eq!(out_empty.status.code(), Some(2));
    let expected_empty = format!("error: --contrastive-spans {} contains no spans\n", empty_p.display());
    assert!(
        String::from_utf8_lossy(&out_empty.stderr).starts_with(&expected_empty),
        "got {:?}",
        String::from_utf8_lossy(&out_empty.stderr)
    );

    // 4. All 3 pinned `{why}` JSONL error variants with exact 1-based line numbers.
    let cases: &[(&str, &str, usize, &str)] = &[
        ("bad_json.jsonl", "\n{not valid json\n", 2, "malformed JSON"),
        ("not_obj.jsonl", "[1, 2, 3]\n", 1, "malformed JSON"),
        (
            "empty_toks.jsonl",
            "{\"prompt_tokens\":[],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            1,
            "prompt_tokens must be a non-empty array of u32",
        ),
        (
            "neg_tok.jsonl",
            "{\"prompt_tokens\":[1,-2],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            1,
            "prompt_tokens must be a non-empty array of u32",
        ),
        (
            "float_tok.jsonl",
            "{\"prompt_tokens\":[1.5],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            1,
            "prompt_tokens must be a non-empty array of u32",
        ),
        (
            "overflow_tok.jsonl",
            "{\"prompt_tokens\":[4294967296],\"neg_span\":[0,1],\"pos_span\":[0,1]}\n",
            1,
            "prompt_tokens must be a non-empty array of u32",
        ),
        (
            "eq_span.jsonl",
            "{\"prompt_tokens\":[1,2,3],\"neg_span\":[1,1],\"pos_span\":[0,1]}\n",
            1,
            "neg_span and pos_span must be [start, end] with 0 <= start < end <= prompt_tokens.len()",
        ),
        (
            "inv_span.jsonl",
            "{\"prompt_tokens\":[1,2,3],\"neg_span\":[2,1],\"pos_span\":[0,1]}\n",
            1,
            "neg_span and pos_span must be [start, end] with 0 <= start < end <= prompt_tokens.len()",
        ),
        (
            "oob_span.jsonl",
            "{\"prompt_tokens\":[1,2,3],\"neg_span\":[0,2],\"pos_span\":[0,4]}\n",
            1,
            "neg_span and pos_span must be [start, end] with 0 <= start < end <= prompt_tokens.len()",
        ),
        (
            "missing_pos.jsonl",
            "{\"prompt_tokens\":[1,2,3],\"neg_span\":[0,2]}\n",
            1,
            "neg_span and pos_span must be [start, end] with 0 <= start < end <= prompt_tokens.len()",
        ),
    ];
    for &(fname, body, line_no, why) in cases {
        let p = work.join(fname);
        std::fs::write(&p, body).unwrap();
        let out = run_wsp(&["edit", "--model", fm, "--contrastive-spans", p.to_str().unwrap()]);
        assert_eq!(out.status.code(), Some(2), "{fname}: expected exit 2");
        let want = format!("error: --contrastive-spans {} line {line_no}: {why}\n", p.display());
        let got = String::from_utf8_lossy(&out.stderr);
        assert!(got.starts_with(&want), "{fname}:\nwant prefix: {want:?}\ngot: {got:?}");
    }

    // 5. Option validation refusals on `wsp edit` (all exit 2).
    let valid_p = work.join("valid.jsonl");
    std::fs::write(&valid_p, "{\"prompt_tokens\":[1,2,3,4],\"neg_span\":[2,4],\"pos_span\":[0,2]}\n").unwrap();
    let vp = valid_p.to_str().unwrap();
    for bad in [
        vec!["edit", "--bogus"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--save-gguf", "out.gguf"],
        vec!["edit", "--model", "foo.gguf", "--contrastive-spans", vp, "--save-gguf", "out.gguf", "--save-checkpoint", "ckpt"],
        vec!["edit", "--model", "foo.gguf", "--contrastive-spans", vp, "--save-gguf", "out.gguf", "--copy-shards"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--budget", "7"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--top-cols", "0"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--max-kl", "nan"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--max-kl", "-0.1"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--save-checkpoint"],
        vec!["edit", "--model", fm, "--contrastive-spans", vp, "--protect-spans", empty_p.to_str().unwrap()],
    ] {
        let out = run_wsp(&bad);
        assert_eq!(out.status.code(), Some(2), "expected exit 2 for {bad:?}");
    }
}

#[test]
fn wsp_edit_contrastive_and_protect_spans_end_to_end_replay_0_ulp() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-edit-e2e", "work");

    // 1. Non-loop Dense BF16 checkpoint: run WITH and WITHOUT `--protect-spans`, verify orthogonalization
    //     against mined protected direction and 0-ULP `wsp apply-edits` replay.
    let dense_dir = work.join("dense_model");
    write_nonloop_dense_bf16(&dense_dir);
    let spans_jsonl = work.join("contrastive.jsonl");
    let protect_jsonl = work.join("protect.jsonl");
    std::fs::write(
        &spans_jsonl,
        "{\"prompt_tokens\":[1,3,5,7,9,11],\"neg_span\":[3,6],\"pos_span\":[0,3]}\n\
         {\"prompt_tokens\":[2,4,6,8,10,12],\"neg_span\":[4,6],\"pos_span\":[1,3]}\n",
    )
    .unwrap();
    std::fs::write(
        &protect_jsonl,
        "{\"prompt_tokens\":[14,13,12,2,5,8],\"neg_span\":[4,6],\"pos_span\":[0,2]}\n",
    )
    .unwrap();

    let out_unprot = work.join("out_unprot");
    let r_unprot = run_wsp(&[
        "edit",
        "--model",
        dense_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans_jsonl.to_str().unwrap(),
        "--top-cols",
        "4",
        "--max-kl",
        "1.0",
        "--budget",
        "10",
        "--out",
        out_unprot.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(
        r_unprot.status.success(),
        "unprotected wsp edit failed:\n{}",
        String::from_utf8_lossy(&r_unprot.stderr)
    );

    let out_prot = work.join("out_prot");
    let ckpt_prot = work.join("ckpt_prot");
    let replay_prot = work.join("replay_prot");
    let r_prot = run_wsp(&[
        "edit",
        "--model",
        dense_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans_jsonl.to_str().unwrap(),
        "--protect-spans",
        protect_jsonl.to_str().unwrap(),
        "--top-cols",
        "4",
        "--max-kl",
        "1.0",
        "--budget",
        "10",
        "--out",
        out_prot.to_str().unwrap(),
        "--save-checkpoint",
        ckpt_prot.to_str().unwrap(),
        "--copy-shards",
        "--cpu",
    ]);
    assert!(
        r_prot.status.success(),
        "protected wsp edit failed:\n{}",
        String::from_utf8_lossy(&r_prot.stderr)
    );
    let stdout_lines: Vec<&str> = std::str::from_utf8(&r_prot.stdout).unwrap().lines().collect();
    assert_eq!(stdout_lines, vec![
        out_prot.join("edits.json").display().to_string(),
        format!("checkpoint: {}", ckpt_prot.display()),
    ]);

    let doc_unprot = json::parse_bytes(&std::fs::read(out_unprot.join("edits.json")).unwrap()).unwrap();
    let doc_prot = json::parse_bytes(&std::fs::read(out_prot.join("edits.json")).unwrap()).unwrap();
    assert_eq!(doc_prot.get("schema_version").unwrap().as_u64(), Some(2));
    assert_eq!(doc_prot.get("protected_directions_seeded").unwrap().as_u64(), Some(1));
    assert_eq!(doc_prot.get("guards").unwrap().get("accepted").unwrap().as_bool(), Some(true));
    assert!(doc_prot.get("forwards_used").unwrap().as_u64().unwrap() <= 10);

    let ops_unprot = doc_unprot.get("ops").unwrap().as_array().unwrap();
    let ops_prot = doc_prot.get("ops").unwrap().as_array().unwrap();
    assert_eq!(ops_unprot.len(), 1);
    assert_eq!(ops_prot.len(), 1);
    let dir_bits_unprot = ops_unprot[0].get("dir_f32_bits").unwrap();
    let dir_bits_prot = ops_prot[0].get("dir_f32_bits").unwrap();
    assert_ne!(dir_bits_unprot, dir_bits_prot, "--protect-spans must orthogonalize edit direction");

    // Verify orthogonalization directly against mined post-block hidden direction at target_layer = 1 (L1).
    let m_base = LlamaModel::load(&dense_dir, Device::Cpu).unwrap();
    let hid = m_base.hidden_states_at(&[14, 13, 12, 2, 5, 8], &[1]).unwrap();
    let pv = hid[0].try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let d_prot: Vec<f64> = (0..16)
        .map(|j| {
            let neg = (f64::from(pv[4 * 16 + j]) + f64::from(pv[5 * 16 + j])) * 0.5;
            let pos = (f64::from(pv[j]) + f64::from(pv[16 + j])) * 0.5;
            neg - pos
        })
        .collect();
    let mut check_sess = WeightEditSession::new(&m_base).unwrap();
    check_sess.seed_protected_ffn_direction(1, &d_prot).unwrap();
    let prot_unit = &check_sess.protected_ffn_basis(1)[0];
    let dir_prot_f64: Vec<f64> = dir_bits_prot
        .as_array()
        .unwrap()
        .iter()
        .map(|v| f64::from(f32::from_bits(v.as_u64().unwrap() as u32)))
        .collect();
    assert!(
        dot_f64(prot_unit, &dir_prot_f64).abs() < 1e-6,
        "projected f32 edit direction must be orthogonal to seeded protected basis"
    );

    // Replay `edits.json` v2 via `wsp apply-edits` and assert 0-ULP forward + weight bits!
    let ae = run_wsp(&[
        "apply-edits",
        "--model",
        dense_dir.to_str().unwrap(),
        "--edits",
        out_prot.join("edits.json").to_str().unwrap(),
        "--out",
        replay_prot.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(ae.status.success(), "apply-edits failed: {}", String::from_utf8_lossy(&ae.stderr));
    let m_ckpt = LlamaModel::load(&ckpt_prot, Device::Cpu).unwrap();
    let m_rep = LlamaModel::load(&replay_prot, Device::Cpu).unwrap();
    let probe_toks = [1u32, 3, 5, 7, 9, 11];
    let base_l = m_base.forward(&probe_toks, &mut m_base.new_cache(), false).unwrap().to_bits().unwrap();
    let ckpt_l = m_ckpt.forward(&probe_toks, &mut m_ckpt.new_cache(), false).unwrap().to_bits().unwrap();
    let rep_l = m_rep.forward(&probe_toks, &mut m_rep.new_cache(), false).unwrap().to_bits().unwrap();
    assert_ne!(base_l, ckpt_l, "accepted edit must change forward logits");
    assert_eq!(ckpt_l, rep_l, "apply-edits replay must match --save-checkpoint 0-ULP");

    // 2. Multi-shard BF16 Gemma 4 Parallel-MoE checkpoint (`wsp edit --target dense` -> `wsp apply-edits` 0-ULP).
    let g4_dir = work.join("g4_base");
    g4st::write_checkpoint(&g4_dir);
    let g4_out = work.join("g4_out");
    let g4_ckpt = work.join("g4_ckpt");
    let g4_rep = work.join("g4_rep");
    let r_g4 = run_wsp(&[
        "edit",
        "--model",
        g4_dir.to_str().unwrap(),
        "--contrastive-spans",
        spans_jsonl.to_str().unwrap(),
        "--protect-spans",
        protect_jsonl.to_str().unwrap(),
        "--target",
        "dense",
        "--top-cols",
        "3",
        "--max-kl",
        "1.0",
        "--budget",
        "25",
        "--out",
        g4_out.to_str().unwrap(),
        "--save-checkpoint",
        g4_ckpt.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(r_g4.status.success(), "g4 wsp edit failed:\n{}", String::from_utf8_lossy(&r_g4.stderr));
    let ae_g4 = run_wsp(&[
        "apply-edits",
        "--model",
        g4_dir.to_str().unwrap(),
        "--edits",
        g4_out.join("edits.json").to_str().unwrap(),
        "--out",
        g4_rep.to_str().unwrap(),
        "--cpu",
    ]);
    assert!(ae_g4.status.success(), "g4 apply-edits failed:\n{}", String::from_utf8_lossy(&ae_g4.stderr));
    let g4_m_ckpt = LlamaModel::load(&g4_ckpt, Device::Cpu).unwrap();
    let g4_m_rep = LlamaModel::load(&g4_rep, Device::Cpu).unwrap();
    assert_eq!(
        g4_m_ckpt.forward(&probe_toks, &mut g4_m_ckpt.new_cache(), false).unwrap().to_bits().unwrap(),
        g4_m_rep.forward(&probe_toks, &mut g4_m_rep.new_cache(), false).unwrap().to_bits().unwrap()
    );
}

#[test]
fn wsp_edit_refuses_domain_buckets_on_non_inkling2() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-edit-non-ink2-buckets", "work");
    let dense_dir = work.join("dense_model");
    write_nonloop_dense_bf16(&dense_dir);

    let buckets_jsonl = work.join("five_buckets.jsonl");
    std::fs::write(
        &buckets_jsonl,
        "{\"prompt_tokens\":[1,3,5,7],\"neg_span\":[2,4],\"pos_span\":[0,2],\"domain_bucket\":\"cli_devops\"}\n\
         {\"prompt_tokens\":[2,4,6,8],\"neg_span\":[2,4],\"pos_span\":[0,2],\"domain_bucket\":\"code_refactoring\"}\n\
         {\"prompt_tokens\":[3,5,7,9],\"neg_span\":[2,4],\"pos_span\":[0,2],\"domain_bucket\":\"multi_agent_coordination\"}\n\
         {\"prompt_tokens\":[4,6,8,10],\"neg_span\":[2,4],\"pos_span\":[0,2],\"domain_bucket\":\"osworld_gui\"}\n\
         {\"prompt_tokens\":[5,7,9,11],\"neg_span\":[2,4],\"pos_span\":[0,2],\"domain_bucket\":\"sql_api_data\"}\n",
    )
    .unwrap();

    let want = "wsp edit: domain_bucket / --min-domain-consistency filtering is currently supported only on Inkling 2 models";

    // Both implicit `domain_bucket` and explicit `--min-domain-consistency` must fail closed before forwards.
    for (tag, extra) in [("implicit", &[][..]), ("explicit_min_c", &["--min-domain-consistency", "0.80"][..])] {
        let out_dir = work.join(format!("out_{tag}"));
        let mut args = vec![
            "edit",
            "--model",
            dense_dir.to_str().unwrap(),
            "--contrastive-spans",
            buckets_jsonl.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
            "--cpu",
        ];
        args.extend_from_slice(extra);
        let out = run_wsp(&args);
        assert_eq!(
            out.status.code(),
            Some(1),
            "{tag}: expected exit 1, got {:?}, stderr={:?}",
            out.status.code(),
            String::from_utf8_lossy(&out.stderr)
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(stderr.contains(want), "{tag}: stderr missing pinned refusal:\nwant: {want:?}\ngot: {stderr:?}");
        assert!(
            !out_dir.join("edits.json").exists(),
            "{tag}: fail-closed refusal must not write edits.json"
        );
    }
}
