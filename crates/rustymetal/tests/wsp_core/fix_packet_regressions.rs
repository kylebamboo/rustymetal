use crate::tmp_path::TmpPath;
use crate::{bin, write_dense_bf16, write_moe_bf16};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, LlamaModel};
use rustymetal::ple::PleTable;
use rustymetal::ple_store::{
    PleTensorDescriptor, RowKey, StreamedPleStore, descriptor_from_gguf,
};
use rustymetal::qwen4::PleConfig;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    EditOp, ExpertTarget, WeightEditSession, decode_f64_hex,
    set_write_slice_post_submit_fail_for_test,
};
use rustymetal::{Device, Dtype};
use std::collections::BTreeMap;
use std::process::Command;

#[test]
fn ple_streamed_vs_hostmap_cross_dtype_single_rdt_fractional_parity() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Regression for Fix Packet #6: F32 source 1.0029296875 * damp 0.75 -> BF16 must be 0x3f41
    // (single-R_dt), NOT 0x3f40 (double-rounded BF16 intermediate), matching HostMap bit-for-bit
    // on both cold miss and 2Q cache hit, and rolling back 0-ULP.
    let work = TmpPath::dir("wsp-ple-rdt", "work");
    let f32_path = work.join("ple_f32.gguf");
    let rows = 12usize;
    let cols = 32usize;
    let probe_val: f32 = f32::from_bits(0x3f80_6000); // exact 1.0029296875; BF16(probe_val)=0x3f80, BF16(probe_val*0.75)=0x3f41
    let mut raw = Vec::with_capacity(rows * cols * 4);
    for r in 0..rows {
        for c in 0..cols {
            let v = if c == 0 { probe_val } else { probe_val + (r as f32) * 0.001 + (c as f32) * 0.0003 };
            raw.extend_from_slice(&v.to_le_bytes());
        }
    }
    let md = vec![("general.architecture".into(), Value::String("qwen4exp".into()))];
    let specs = vec![TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        ty: GgmlType::F32,
        dims: vec![cols, rows],
    }];
    let f = std::fs::File::create(&f32_path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    w.write_tensor(&raw).unwrap();
    w.finish().unwrap();

    let cfg = PleConfig {
        layer: 0,
        ngram_size: 2,
        heads_per_ngram: 1,
        head_dim: cols,
        conv_kernel: 2,
        eos_token_id: 0,
        layer_multipliers: vec![3, 5],
        head_offsets: vec![0],
        head_vocab_sizes: vec![rows as u64],
    };
    let gg = Gguf::open(&f32_path, Device::Cpu).unwrap();
    let desc: PleTensorDescriptor =
        descriptor_from_gguf(&gg, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale")
            .unwrap();
    let data_off = desc.data_offset as usize;

    let tbl_stream =
        PleTable::from_streamed_descriptor(desc, 1 << 20, Dtype::BF16, 16 << 30).unwrap();
    let tbl_host =
        PleTable::from_mapped_file(&f32_path, data_off, rows, cols, GgmlType::F32, None).unwrap();

    let toks = vec![1u32, 2, 3, 4];
    let all_rows: Vec<u64> = (0..rows as u64).collect();

    for dst_dt in [Dtype::BF16, Dtype::F16] {
        let base_host = tbl_host.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        let base_stream = tbl_stream.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(base_stream, base_host, "baseline HostMap == Streamed ({dst_dt:?})");

        let undo_h = tbl_host.apply_row_damping(0, &all_rows, 0.75).unwrap();
        let undo_s = tbl_stream.apply_row_damping(0, &all_rows, 0.75).unwrap();

        let damped_host = tbl_host.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        let damped_stream_miss = tbl_stream.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        let damped_stream_hit = tbl_stream.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(damped_stream_miss, damped_host, "cold-miss single-R_dt parity ({dst_dt:?})");
        assert_eq!(damped_stream_hit, damped_host, "2Q-hit single-R_dt parity ({dst_dt:?})");
        if dst_dt == Dtype::BF16 {
            // Token 0 col 0 is `probe_val * 0.75` -> must be exact BF16 0x3f41 (NOT 0x3f40).
            assert_eq!(damped_stream_miss[0], 0x3f41u32, "expected single-R_dt BF16 0x3f41");
        }

        tbl_host.restore_row_overlay(&undo_h);
        tbl_stream.restore_row_overlay(&undo_s);
        let rest_stream = tbl_stream.gather(&[], &toks, 1, &cfg, dst_dt, Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(rest_stream, base_host, "rollback restores exact baseline ({dst_dt:?})");
    }
}

#[test]
fn apply_damp_ple_rows_fails_closed_when_shard_sha_is_none() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Regression for Fix Packet #5: non-empty ple_shard_sha256 with loaded shard_header_sha256 == None
    // must fail closed with `got none`.
    let work = TmpPath::dir("wsp-ple-none-sha", "work");
    let q4_path = work.join("tiny_q4.gguf");
    crate::tiny_qwen4::write(&q4_path, &[]).unwrap();
    let mut q4_model = Gguf::open(&q4_path, Device::Cpu).unwrap().load_model().unwrap();
    // Replace PLE table with an in-memory dense table that has shard_header_sha256 == None,
    // and attach it to a supported dense model via Gemma 4? Wait: Qwen4 is refused by WeightEditSession::new,
    // so test via Gemma 4 PLE? Instead verify resolve_ple_table + Gemma 4 / test directly:
    // Actually `tiny_qwen4` has `q4.ple_table`; verify `shard_header_sha256()` is None on `PleTable::from_f32`.
    let rows = q4_model.qwen4.as_ref().unwrap().ple_table.as_ref().unwrap().rows();
    let cols = q4_model.qwen4.as_ref().unwrap().ple_table.as_ref().unwrap().cols();
    let mem_tbl = PleTable::from_f32(vec![1.0_f32; rows * cols], rows, cols).unwrap();
    assert_eq!(mem_tbl.shard_header_sha256(), None);

    // Build a dense Gemma 4 checkpoint (without PLE in config, so WeightEditSession::new succeeds)
    // and attach the in-memory PleTable (`shard_header_sha256 == None`) to exercise `apply_damp_ple_rows`.
    let g4_dir = work.join("gemma4");
    crate::gemma4_safetensors::write_checkpoint(&g4_dir);
    let mut g4_model = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4_model).unwrap();
    let fake_sha = "cd".repeat(32);
    // Attach synthetic in-memory PLE table onto g4_model.gemma4.ple before creating the session.
    g4_model.gemma4.as_mut().unwrap().ple = Some(rustymetal::gemma4::Gemma4Ple {
        dim: 1,
        table: mem_tbl,
        model_projection: rustymetal::nn::Linear::Dense {
            w: rustymetal::Array::from_slice(&[0.0_f32, 0.0], &[1, 2], Device::Cpu).unwrap(),
            bias: None,
        },
        projection_norm: rustymetal::nn::RmsNorm::new(
            rustymetal::Array::from_slice(&[1.0_f32], &[1], Device::Cpu).unwrap(),
            1e-6,
        ),
        s_p: 1.0,
        s_ctx: 1.0,
        s_comb: 1.0,
    });
    let mut sess = WeightEditSession::new(&g4_model).unwrap();
    let err = crate::err_msg(
        sess.apply(
            &mut g4_model,
            &EditOp::DampPleRows {
                table_id: 0,
                rows: vec![0],
                scale_f32_bits: 0.0_f32.to_bits(),
                ple_shard_sha256: fake_sha.clone(),
            },
        )
        .unwrap_err(),
    );
    assert_eq!(err, format!("WSP PLE shard identity mismatch (expected {fake_sha}, got none)"));
    let _ = &mut q4_model;
}

#[test]
fn cli_fix_packet_refusals_kv_axioms_unlearn_implant_and_slice3_flags() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-cli-fp", "work");
    let moe_dir = work.join("moe");
    write_moe_bf16(&moe_dir, 2, 16, 12, 4, 2, 0x1357_2468_9abc_def0);
    let corpus_path = work.join("corpus.txt");
    std::fs::write(&corpus_path, "abcdefghijklmnopabcdefgh").unwrap();
    let cov_path = work.join("moe.cov");
    let cov_l0_only = work.join("moe_l0.cov");

    // Build full 2-layer MoE .cov and capture corpus_sha256.
    let bc = Command::new(bin())
        .args([
            "wsp", "build-cov", "--model", moe_dir.to_str().unwrap(),
            "--corpus", corpus_path.to_str().unwrap(),
            "--save-cov", cov_path.to_str().unwrap(),
            "--target", "moe", "--layers", "0,1", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(bc.status.success(), "build-cov failed: {}", String::from_utf8_lossy(&bc.stderr));
    let cov_reader = rustymetal::wsp::CovCacheReader::open(&cov_path).unwrap();
    let good_corpus_sha = cov_reader.header().corpus_sha256.clone();

    // Build layer-0-only .cov for missing-entry unlearn refusal test.
    let bc0 = Command::new(bin())
        .args([
            "wsp", "build-cov", "--model", moe_dir.to_str().unwrap(),
            "--corpus", corpus_path.to_str().unwrap(),
            "--save-cov", cov_l0_only.to_str().unwrap(),
            "--target", "moe", "--layers", "0", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(bc0.status.success());

    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        "{\"prompt_tokens\":[1,2,3,4,5,6,7,8],\"neg_span\":[2,5],\"pos_span\":[5,8]}\n",
    )
    .unwrap();

    // 1. Item 10: missing wsp subcommand lists all subcommands.
    let no_sub = Command::new(bin()).args(["wsp"]).output().unwrap();
    assert_eq!(no_sub.status.code(), Some(2));
    let ns_err = String::from_utf8_lossy(&no_sub.stderr);
    for kw in ["build-cov", "unlearn", "probe-depth", "implant"] {
        assert!(ns_err.contains(kw), "missing {kw} in {ns_err}");
    }

    // 2. Qwen4 offload flags are parsed by each command and refuse malformed values.
    for sub in ["probe-depth", "unlearn", "implant"] {
        for (flags, expected) in [
            (&["--ple"][..], "--ple requires a value"),
            (&["--offload", "x"][..], "--offload: expected auto, engram or none"),
        ] {
            let out = Command::new(bin()).args(["wsp", sub]).args(flags).output().unwrap();
            assert_eq!(out.status.code(), Some(2), "{sub} {flags:?} must exit 2");
            let s = String::from_utf8_lossy(&out.stderr);
            assert!(s.contains(expected), "{sub} {flags:?} stderr={s}");
        }
    }

    // 3. Item 4: unlearn propagates missing .cov entry and corrupted .cov payload (non-zero exit!).
    let un_missing = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_l0_only.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--layer-range", "1..2", "--target", "moe", "--top-experts", "4", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(!un_missing.status.success(), "missing .cov layer entry must fail");
    assert!(String::from_utf8_lossy(&un_missing.stderr).contains("key mismatch"));

    let bad_cov = work.join("corrupt.cov");
    let mut bad_bytes = std::fs::read(&cov_path).unwrap();
    let last = bad_bytes.len() - 1;
    bad_bytes[last] ^= 0xff;
    std::fs::write(&bad_cov, &bad_bytes).unwrap();
    let un_corrupt = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", bad_cov.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--layer-range", "0..2", "--target", "moe", "--top-experts", "4", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(!un_corrupt.status.success(), "corrupted .cov must fail");
    assert!(String::from_utf8_lossy(&un_corrupt.stderr).contains("integrity check failed"));

    // 4. Item 4 & Round-2 Item 3: default unlearn path enforces retain-corpus provenance:
    //    (a) omitting both --cov-corpus-sha256 and --retain-corpus is refused (exit 2);
    //    (b) valid same-W0 .cov built from a DIFFERENT (forget) corpus is rejected under --retain-corpus;
    //    (c) mismatched --cov-corpus-sha256 is rejected; matching --retain-corpus and --cov-corpus-sha256 succeed.
    let un_no_prov = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--layer-range", "0..1", "--target", "moe", "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(un_no_prov.status.code(), Some(2), "default unlearn without provenance must exit 2");
    assert!(
        String::from_utf8_lossy(&un_no_prov.stderr).contains("retain-corpus provenance is required")
    );

    let other_corpus_path = work.join("forget_corpus.txt");
    std::fs::write(&other_corpus_path, "zyxwvutsrqponmlkzyxwvuts").unwrap();
    let other_cov_path = work.join("forget_same_w0.cov");
    let bc_other = Command::new(bin())
        .args([
            "wsp", "build-cov", "--model", moe_dir.to_str().unwrap(),
            "--corpus", other_corpus_path.to_str().unwrap(),
            "--save-cov", other_cov_path.to_str().unwrap(),
            "--target", "moe", "--layers", "0,1", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(bc_other.status.success());
    let un_wrong_corpus = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", other_cov_path.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--layer-range", "0..1", "--target", "moe", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        !un_wrong_corpus.status.success(),
        "valid same-W0 .cov keyed to a different corpus must be rejected"
    );
    assert!(String::from_utf8_lossy(&un_wrong_corpus.stderr).contains("key mismatch"));

    let wrong_sha = "00".repeat(32);
    let un_bad_sha = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--cov-corpus-sha256", &wrong_sha,
            "--layer-range", "0..1", "--target", "moe", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(!un_bad_sha.status.success(), "mismatched --cov-corpus-sha256 must fail");
    assert!(String::from_utf8_lossy(&un_bad_sha.stderr).contains("key mismatch"));

    let un_ok_out = work.join("un_ok_sha");
    let un_ok_sha = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--cov-corpus-sha256", &good_corpus_sha,
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--layer-range", "0..1", "--target", "moe", "--max-kl", "10.0",
            "--out", un_ok_out.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(un_ok_sha.status.success(), "matching --cov-corpus-sha256 + --retain-corpus failed: {}", String::from_utf8_lossy(&un_ok_sha.stderr));

    // 5. Item 2a & 2b: `wsp edit --kv-axioms` refuses OOB layer (no panic) and inactive MoE expert!
    let moe_model = LlamaModel::load(&moe_dir, Device::Cpu).unwrap();
    let p0 = vec![1u32, 2, 3, 4, 5, 6];
    let p1 = vec![7u32, 8, 9, 10, 11, 12];
    let tap0 = moe_model.mlp_activations_at(&p0, &[0], Some(&[3]), 1).unwrap();
    let tap1 = moe_model.mlp_activations_at(&p1, &[1], Some(&[4]), 1).unwrap();
    let (active_l0, act_l0_f32, d_ff_exp) = match &tap0[0].kind {
        MlpActivationKind::Moe { idx, expert_act, .. } => {
            (idx.to_bits().unwrap(), expert_act.try_astype(Dtype::F32).unwrap().to_vec().unwrap(), expert_act.shape()[2])
        }
        _ => unreachable!(),
    };
    let inactive_e = (0u32..4).find(|e| !active_l0.contains(e)).unwrap();
    let vd_hex: Vec<String> = (0..16).map(|i| format!("\"{:016x}\"", ((i as f64) * 0.01).to_bits())).collect();
    let vd_str = vd_hex.join(",");

    let oob_ax = work.join("oob_layer.jsonl");
    std::fs::write(
        &oob_ax,
        format!("{{\"prompt_tokens\":[1,2,3,4,5,6],\"key_pos\":3,\"target_prompt_tokens\":[1,2,3,4,5,6],\"target_pos\":3,\"layer\":99,\"expert\":0,\"v_delta_f64_bits_hex\":[{vd_str}]}}\n"),
    )
    .unwrap();
    let oob_res = Command::new(bin())
        .args([
            "wsp", "edit", "--model", moe_dir.to_str().unwrap(),
            "--kv-axioms", oob_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(!oob_res.status.success(), "OOB layer must fail cleanly without panic");
    assert!(String::from_utf8_lossy(&oob_res.stderr).contains("out of range"));

    let inact_ax = work.join("inactive_exp.jsonl");
    std::fs::write(
        &inact_ax,
        format!("{{\"prompt_tokens\":[1,2,3,4,5,6],\"key_pos\":3,\"target_prompt_tokens\":[1,2,3,4,5,6],\"target_pos\":3,\"layer\":0,\"expert\":{inactive_e},\"v_delta_f64_bits_hex\":[{vd_str}]}}\n"),
    )
    .unwrap();
    let inact_res = Command::new(bin())
        .args([
            "wsp", "edit", "--model", moe_dir.to_str().unwrap(),
            "--kv-axioms", inact_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(!inact_res.status.success(), "inactive explicit expert must be refused");
    assert!(
        String::from_utf8_lossy(&inact_res.stderr)
            .contains(&format!("expert {inactive_e} was not routed at layer 0 pos 3"))
    );

    // 6. Items 2c & 3: 2-record / 2-layer MoE distinct-route implant + exact K1 verification +
    //    rejection preserving prior session/bits + budget-exhaustion no-op + symlink refusal.
    let two_rec_ax = work.join("two_rec.jsonl");
    std::fs::write(
        &two_rec_ax,
        format!(
            "{{\"prompt_tokens\":[1,2,3,4,5,6],\"key_pos\":3,\"target_prompt_tokens\":[1,2,3,4,5,6],\"target_pos\":3,\"layer\":0,\"v_delta_f64_bits_hex\":[{vd_str}]}}\n\
             {{\"prompt_tokens\":[7,8,9,10,11,12],\"key_pos\":4,\"target_prompt_tokens\":[7,8,9,10,11,12],\"target_pos\":4,\"layer\":1,\"v_delta_f64_bits_hex\":[{vd_str}]}}\n"
        ),
    )
    .unwrap();
    let state_path = work.join("moe_state.json");
    let out_acc = work.join("imp_2rec_acc");
    let imp_acc = Command::new(bin())
        .args([
            "wsp", "implant", "--model", moe_dir.to_str().unwrap(),
            "--axioms", two_rec_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--top-cols", "4", "--max-kl", "10.0", "--budget", "30",
            "--out", out_acc.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(imp_acc.status.success(), "2-rec implant failed: {}", String::from_utf8_lossy(&imp_acc.stderr));
    let acc_doc = json::parse(&std::fs::read_to_string(out_acc.join("edits.json")).unwrap()).unwrap();
    assert_eq!(acc_doc.get("accepted").and_then(Json::as_bool), Some(true));

    // Verify stored K1 in session.json matches edited expert's exact pre-down activation (0-ULP)!
    let state_bytes_before = std::fs::read(&state_path).unwrap();
    let state_doc = json::parse(std::str::from_utf8(&state_bytes_before).unwrap()).unwrap();
    let ck_arr = state_doc.get("committed_keys").and_then(Json::as_array).unwrap();
    // Check slot 1's active expert at layer 0 (not slot 0!) matches act_l0_f32[1*d_ff_exp..2*d_ff_exp].
    let exp_slot1 = active_l0[1] as usize;
    let entry = ck_arr
        .iter()
        .find(|e| {
            e.get("layer").and_then(Json::as_u64) == Some(0)
                && e.get("target_kind").and_then(Json::as_str) == Some("moe_down")
                && e.get("expert").and_then(Json::as_u64) == Some(exp_slot1 as u64)
        })
        .expect("expected committed_keys entry for slot 1 expert");
    let saved_k1_hex =
        entry.get("keys_f64_bits_hex").and_then(Json::as_array).unwrap()[0].as_array().unwrap();
    let saved_k1: Vec<f64> = saved_k1_hex.iter().map(|v| decode_f64_hex(v).unwrap()).collect();
    let expected_k1: Vec<f64> =
        act_l0_f32[d_ff_exp..2 * d_ff_exp].iter().map(|&v| f64::from(v)).collect();
    for (j, (&g, &w)) in saved_k1.iter().zip(&expected_k1).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "K1[{j}] must match slot 1's actual pre-down activation 0-ULP");
    }
    let _ = tap1;

    // Rejection test (max_kl = 0.0 on large delta): prior session.json preserved byte-for-byte & accepted == false!
    let big_vd_hex: Vec<String> = (0..16).map(|i| format!("\"{:016x}\"", (2.5 + (i as f64) * 0.1).to_bits())).collect();
    let big_ax = work.join("big_ax.jsonl");
    std::fs::write(
        &big_ax,
        format!("{{\"prompt_tokens\":[1,2,3,4,5,6],\"key_pos\":3,\"target_prompt_tokens\":[1,2,3,4,5,6],\"target_pos\":3,\"layer\":0,\"v_delta_f64_bits_hex\":[{}]}}\n", big_vd_hex.join(",")),
    )
    .unwrap();
    let out_rej = work.join("imp_rej");
    let imp_rej = Command::new(bin())
        .args([
            "wsp", "implant", "--model", moe_dir.to_str().unwrap(),
            "--axioms", big_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--top-cols", "4", "--max-kl", "0.0", "--budget", "30",
            "--out", out_rej.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(imp_rej.status.success(), "rejected implant failed: {}", String::from_utf8_lossy(&imp_rej.stderr));
    let rej_doc = json::parse(&std::fs::read_to_string(out_rej.join("edits.json")).unwrap()).unwrap();
    assert_eq!(rej_doc.get("accepted").and_then(Json::as_bool), Some(false));
    assert_eq!(
        std::fs::read(&state_path).unwrap(),
        state_bytes_before,
        "rejected implant MUST leave prior session.json byte-identical"
    );
    let acc_ops = acc_doc.get("ops").and_then(Json::as_array).unwrap().len();
    let rej_ops = rej_doc.get("ops").and_then(Json::as_array).unwrap().len();
    assert_eq!(rej_ops, acc_ops, "rejected implant MUST NOT append spurious ops");

    // Budget exhaustion test (--budget 1): zero mutation, accepted == false.
    let out_bud = work.join("imp_bud");
    let imp_bud = Command::new(bin())
        .args([
            "wsp", "implant", "--model", moe_dir.to_str().unwrap(),
            "--axioms", two_rec_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--top-cols", "4", "--max-kl", "10.0", "--budget", "1",
            "--out", out_bud.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(imp_bud.status.success());
    let bud_doc = json::parse(&std::fs::read_to_string(out_bud.join("edits.json")).unwrap()).unwrap();
    assert_eq!(bud_doc.get("accepted").and_then(Json::as_bool), Some(false));
    assert!(bud_doc.get("ops").and_then(Json::as_array).unwrap().is_empty());

    // Item 10: symlink `<out>/edits.json` refused when `--session-state` is active.
    let sym_dir = work.join("sym_out");
    std::fs::create_dir_all(&sym_dir).unwrap();
    let victim = work.join("victim.json");
    std::fs::write(&victim, "{}").unwrap();
    std::os::unix::fs::symlink(&victim, sym_dir.join("edits.json")).unwrap();
    let sym_imp = Command::new(bin())
        .args([
            "wsp", "implant", "--model", moe_dir.to_str().unwrap(),
            "--axioms", two_rec_ax.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--out", sym_dir.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(sym_imp.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&sym_imp.stderr).contains("refusing to write WSP state/cov to symlink"));

    let sym_un = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--out", sym_dir.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(sym_un.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&sym_un.stderr).contains("refusing to write WSP state/cov to symlink"));

    // Round-3 Item 1: `--retain-corpus` aliasing `<out>/edits.json` (direct path AND hardlink,
    // even without `--session-state`) must be refused before editing and preserve exact bytes.
    let alias_dir = work.join("alias_out");
    std::fs::create_dir_all(&alias_dir).unwrap();
    let alias_edits = alias_dir.join("edits.json");
    let orig_corpus_bytes = std::fs::read(&corpus_path).unwrap();
    std::fs::write(&alias_edits, &orig_corpus_bytes).unwrap();
    let un_direct_alias = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", alias_edits.to_str().unwrap(),
            "--out", alias_dir.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(un_direct_alias.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&un_direct_alias.stderr).contains("refusing to overwrite active input file"));
    assert_eq!(std::fs::read(&alias_edits).unwrap(), orig_corpus_bytes, "direct alias corpus preserved byte-for-byte");

    let hl_corpus = work.join("corpus_hardlink.txt");
    std::fs::hard_link(&alias_edits, &hl_corpus).unwrap();
    let un_hl_alias = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", hl_corpus.to_str().unwrap(),
            "--out", alias_dir.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(un_hl_alias.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&un_hl_alias.stderr).contains("refusing to overwrite active input file"));
    assert_eq!(std::fs::read(&hl_corpus).unwrap(), orig_corpus_bytes, "hardlink alias corpus preserved byte-for-byte");
    let _ = write_dense_bf16;
}

#[test]
fn ple_streamed_pending_step_overlay_change_excludes_stale_cache() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Regression for Fix Packet round 2 #1: submit -> apply_overlay / restore_overlay -> finish -> next gather.
    // Verifies BF16 single-R_dt values (undamped 0x3f80 vs damp=0.75 -> 0x3f41) and zero stale 2Q poisoning.
    let work = TmpPath::dir("wsp-ple-pending", "work");
    let f32_path = work.join("ple_f32.gguf");
    let rows = 8usize;
    let cols = 32usize;
    let probe_val: f32 = f32::from_bits(0x3f80_6000); // 1.0029296875 -> BF16 0x3f80; *0.75 -> BF16 0x3f41
    let mut raw = Vec::with_capacity(rows * cols * 4);
    for _ in 0..rows {
        for _ in 0..cols {
            raw.extend_from_slice(&probe_val.to_le_bytes());
        }
    }
    let md = vec![("general.architecture".into(), Value::String("qwen4exp".into()))];
    let specs = vec![TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        ty: GgmlType::F32,
        dims: vec![cols, rows],
    }];
    let f = std::fs::File::create(&f32_path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    w.write_tensor(&raw).unwrap();
    w.finish().unwrap();

    let gg = Gguf::open(&f32_path, Device::Cpu).unwrap();
    let desc =
        descriptor_from_gguf(&gg, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale")
            .unwrap();
    let mut descs = BTreeMap::new();
    descs.insert(0u16, desc);
    let mut store = StreamedPleStore::open(descs, 1 << 20, Dtype::BF16, 16 << 30).unwrap();

    let rk0 = RowKey { table_id: 0, row_idx: 0 };
    let rk1 = RowKey { table_id: 0, row_idx: 1 };

    // Case A: cold miss (undamped) -> apply_overlay(0.75) while pending -> finish -> next gather.
    store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::BF16).unwrap();
    let undo0 = store.apply_overlay(0, &[0], 0.75).unwrap();
    let step1 = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(step1[0], 0x3f80u32, "in-flight step returns consistent submitted undamped snapshot");
    assert!(!store.cache_contains(&rk0), "stale undamped completion must NOT enter 2Q cache");

    store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::BF16).unwrap();
    let step2 = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(step2[0], 0x3f41u32, "next gather after apply_overlay must observe BF16 0x3f41");
    assert!(store.cache_contains(&rk0), "fresh damped row enters 2Q cache");

    // Case B: cache hit (damped 0x3f41) -> restore_overlay while pending -> finish -> next gather.
    store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::BF16).unwrap();
    store.restore_overlay(&undo0);
    let step3 = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(step3[0], 0x3f41u32, "in-flight cache-hit step returns consistent submitted snapshot");
    assert!(!store.cache_contains(&rk0), "invalidated row remains absent from 2Q cache");

    store.submit_step(&[(0, Some(0))], 1, 1, cols, Dtype::BF16).unwrap();
    let step4 = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(step4[0], 0x3f80u32, "next gather after restore_overlay must observe BF16 0x3f80");
    assert!(store.cache_contains(&rk0));

    // Case C: cold miss (damped 0.75) -> restore_overlay while pending -> finish -> next gather.
    let undo1 = store.apply_overlay(0, &[1], 0.75).unwrap();
    store.submit_step(&[(0, Some(1))], 1, 1, cols, Dtype::BF16).unwrap();
    store.restore_overlay(&undo1);
    let r1_first = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(r1_first[0], 0x3f41u32, "in-flight cold damped miss returns submitted snapshot");
    assert!(!store.cache_contains(&rk1), "stale damped completion must NOT poison 2Q cache");

    store.submit_step(&[(0, Some(1))], 1, 1, cols, Dtype::BF16).unwrap();
    let r1_next = store.finish_step(Device::Cpu).unwrap().to_bits().unwrap();
    assert_eq!(r1_next[0], 0x3f80u32, "next gather after restore_overlay must observe undamped 0x3f80");
    assert!(store.cache_contains(&rk1));
}

#[test]
fn write_slice_post_submit_error_restores_active_chunk_0_and_later_chunk() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Regression for Fix Packet round 2 #2: post-submit device errors on chunk 0 and chunk 1
    // (after the active chunk was already written to Metal) must restore 0..pos+chunk_len,
    // retain staged undo when restoration fails, and leave edit log empty.
    let work = TmpPath::dir("wsp-post-submit-err", "work");
    let model_dir = work.join("moe");
    write_moe_bf16(&model_dir, 1, 16, 12, 2, 1, 0x3141_5926);
    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let read_bits = |m: &LlamaModel| -> Vec<u32> {
        match &m.layers[0].mlp {
            FeedForward::Moe(moe) => match &moe.down {
                Experts::Dense { w } => w.to_bits().unwrap(),
                _ => unreachable!(),
            },
            _ => unreachable!(),
        }
    };
    let orig_bits = read_bits(&model);
    let (rows, cols, rank) = (16usize, 12usize, 2usize);
    let u_f64: Vec<f64> = (0..rows * rank).map(|i| ((i as f64) * 0.17 + 0.4).sin() * 0.5).collect();
    let v_f64: Vec<f64> = (0..cols * rank).map(|i| ((i as f64) * 0.23 + 0.2).cos() * 0.5).collect();
    let op = EditOp::AddExpertLowRank {
        layer: 0,
        target: ExpertTarget::MoeDown,
        expert: 0,
        cols: None,
        rank,
        u_f64,
        v_f64,
    };

    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.set_allow_routed_experts(true);
    for fail_chunk in [0usize, 1usize] {
        // Subcase 1: post-submit failure on `fail_chunk`, immediate restore succeeds.
        sess.snapshot();
        set_write_slice_post_submit_fail_for_test(Some(64), Some(fail_chunk), false);
        let err = sess.apply(&mut model, &op).unwrap_err();
        set_write_slice_post_submit_fail_for_test(None, None, false);
        assert!(
            crate::err_msg(err).contains(&format!("injected post-submit failure on chunk {fail_chunk}"))
        );
        assert_eq!(
            read_bits(&model),
            orig_bits,
            "active chunk {fail_chunk} must be restored 0-ULP after post-submit error"
        );
        assert_eq!(sess.edit_count(), 0, "failed op must not enter edit log");
        assert!(sess.edits_json().contains("\"ops\":[]"));
        assert_eq!(sess.undo_slice_bytes(), 0, "clean restore releases staged undo");
        sess.rollback(&mut model).unwrap();

        // Subcase 2: post-submit failure on `fail_chunk`, immediate restore FAILS ->
        // active chunk IS dirty, staged undo MUST be retained, and rollback recovers 0-ULP.
        sess.snapshot();
        set_write_slice_post_submit_fail_for_test(Some(64), Some(fail_chunk), true);
        let err2 = sess.apply(&mut model, &op).unwrap_err();
        set_write_slice_post_submit_fail_for_test(None, None, false);
        assert!(
            crate::err_msg(err2).contains(&format!("injected post-submit failure on chunk {fail_chunk}"))
        );
        let dirty_bits = read_bits(&model);
        let chunk_lo = fail_chunk * 64;
        let chunk_hi = chunk_lo + 64;
        assert_ne!(
            dirty_bits[chunk_lo..chunk_hi],
            orig_bits[chunk_lo..chunk_hi],
            "active chunk {fail_chunk} must actually have been written before post-submit error"
        );
        assert_eq!(sess.edit_count(), 0, "failed op must not enter edit log");
        assert!(sess.edits_json().contains("\"ops\":[]"));
        assert!(
            sess.undo_slice_bytes() >= rows * cols * 2,
            "staged undo MUST be preserved when restore fails on chunk {fail_chunk}"
        );
        sess.rollback(&mut model).unwrap();
        assert_eq!(
            read_bits(&model),
            orig_bits,
            "session.rollback recovers 0-ULP original after chunk {fail_chunk} post-submit error"
        );
    }
}
