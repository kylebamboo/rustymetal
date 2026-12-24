use crate::tmp_path::TmpPath;
use crate::{bin, write_dense_bf16, write_moe_bf16};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::LlamaModel;
use rustymetal::ple::PleTable;
use rustymetal::ple_store::{
    MAX_PLE_OVERLAY_ROWS, PleIdentity, PleTensorDescriptor, descriptor_from_gguf,
};
use rustymetal::qwen4::PleConfig;
use rustymetal::sha256::Sha256;
use rustymetal::wsp::miner::LabeledContrastiveSpan;
use rustymetal::wsp::report::parse_edits_json_v2;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_IGD_WARN_THRESHOLD, EditOp, SPECIFICITY_EPS, WeightEditSession,
    compute_expert_specificity_t0, default_unlearn_layer_range, distribute_implant_delta_t0,
    parse_unlearn_layer_range, probe_depth_t0, resolve_ple_table, select_uncollided_ple_rows_t0,
};
use rustymetal::{Device, Dtype, ExecMode};
use std::process::Command;

#[test]
fn span_only_specificity_exact_t0_and_refusals() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(SPECIFICITY_EPS, 1.0_f64 / 1_048_576.0_f64);
    assert_eq!(default_unlearn_layer_range(40), (16, 30));

    let bad_lr = crate::err_msg(parse_unlearn_layer_range("30..45", 40).unwrap_err());
    assert_eq!(bad_lr, "wsp-unlearn: --layer-range 30..45 is outside 0..40");

    // 4 experts: e=2 active only on forget, e=0 tied with e=3 (ascending expert_id tie-break), e=1 retain-heavy.
    let forget = vec![
        vec![(2u16, 0.75_f32), (0u16, 0.25_f32)],
        vec![(2u16, 0.75_f32), (3u16, 0.25_f32)],
    ];
    let retain = vec![
        vec![(1u16, 0.9_f32), (0u16, 0.1_f32)],
        vec![(1u16, 0.9_f32), (3u16, 0.1_f32)],
    ];
    let ranked = compute_expert_specificity_t0(4, &forget, &retain, 16).unwrap();
    assert_eq!(ranked.len(), 3); // e=1 has mean_f=0 -> ratio 0 <= 1.0 -> excluded
    assert_eq!(ranked[0].expert, 2);
    assert_eq!(ranked[0].mean_forget.to_bits(), 0.75_f64.to_bits());
    assert_eq!(ranked[0].mean_retain.to_bits(), 0.0_f64.to_bits());
    assert_eq!(ranked[0].ratio.to_bits(), (0.75_f64 / SPECIFICITY_EPS).to_bits());
    // Tie between e=0 and e=3 orders ascending by expert_id.
    assert_eq!(ranked[1].expert, 0);
    assert_eq!(ranked[2].expert, 3);

    // Non-finite router weight & empty span refusals.
    let nf_err = crate::err_msg(compute_expert_specificity_t0(4, &[vec![(0, f32::NAN)]], &retain, 5).unwrap_err());
    assert_eq!(nf_err, "wsp-unlearn: non-finite router weight at layer 5 record 0 token 0 slot 0");
    let empty_err = crate::err_msg(compute_expert_specificity_t0(4, &[], &retain, 5).unwrap_err());
    assert_eq!(empty_err, "wsp-unlearn: no span tokens");
}

#[test]
fn probe_depth_last_layer_0ulp_vs_exact_forward_and_igd() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-probe-depth", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 4, 16, 24, 0x1010_2020_3030_4040);
    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    // Even if model.exec_mode is Fast, probe_depth_t0 MUST force Exact!
    model.exec_mode = ExecMode::Fast;

    let toks = vec![1u32, 2, 3, 4, 5, 6, 7, 8];
    let rec = LabeledContrastiveSpan {
        prompt_tokens: toks.clone(),
        neg_span: (2, 6),
        pos_span: (2, 6),
        pos_tokens: None,
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    let rep = probe_depth_t0(&model, std::slice::from_ref(&rec), Some(&[1, 2, 3]), DEFAULT_IGD_WARN_THRESHOLD)
        .unwrap();
    assert_eq!(rep.model_layers, 4);
    assert_eq!(rep.layers.len(), 3);
    // Final layer (3) must have IGD == 0.0 exactly (0-ULP).
    let last_entry = rep.layers.iter().find(|e| e.layer == 3).unwrap();
    assert_eq!(last_entry.igd_vs_final.to_bits(), 0.0_f64.to_bits());
    assert_eq!(last_entry.igd_f64_bits_hex, "0000000000000000");

    // Verify last-layer mean_log_prob matches cacheless Exact forward 0-ULP!
    let mut exact_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    exact_model.exec_mode = ExecMode::Exact;
    let fwd_logits = exact_model.forward(&toks, &mut exact_model.new_cache(), false).unwrap();
    let v = fwd_logits.shape()[1];
    let vals = fwd_logits.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let mut sum_lp = 0.0_f64;
    for pos in 2..6 {
        let row = &vals[(pos - 1) * v..pos * v];
        let mut mx = f64::NEG_INFINITY;
        for &x in row {
            mx = mx.max(f64::from(x));
        }
        let mut se = 0.0_f64;
        for &x in row {
            se += reference::rope::exp_f64(f64::from(x) - mx);
        }
        let lse = mx + reference::rope::ln_f64(se);
        sum_lp += f64::from(row[toks[pos] as usize]) - lse;
    }
    let want_final = sum_lp * (1.0 / 4.0);
    assert_eq!(
        rep.final_mean_log_prob.to_bits(),
        want_final.to_bits(),
        "probe-depth last layer 0-ULP vs Exact forward"
    );

    // Multi-chunk streaming residency (`for_each_exact_logits_chunk`) & probe_depth_t0 (> 128 rows)
    // matches unchunked Exact forward 0-ULP while never materializing > 128 rows at once!
    let h_big = rustymetal::Array::from_slice(&vec![0.25_f32; 140 * 16], &[140, 16], Device::Cpu)
        .unwrap()
        .astype(Dtype::BF16);
    let mut chunk_shapes: Vec<(usize, usize, usize)> = Vec::new();
    let mut streamed_bits: Vec<u32> = Vec::new();
    exact_model
        .for_each_exact_logits_chunk(&h_big, |r0, chunk| {
            let &[cr, cv] = chunk.shape() else { panic!("expected 2-D chunk") };
            assert!(cr <= LlamaModel::MAX_EXACT_LOGIT_CHUNK_ROWS);
            chunk_shapes.push((r0, cr, cv));
            streamed_bits.extend(chunk.to_bits().unwrap());
            Ok(())
        })
        .unwrap();
    assert_eq!(chunk_shapes, vec![(0, 128, v), (128, 12, v)]);
    let log_ref = exact_model.logits_from_hidden(&h_big).unwrap();
    assert_eq!(streamed_bits, log_ref.to_bits().unwrap(), "streamed chunks 0-ULP vs full");

    let long_toks: Vec<u32> = (0..142).map(|i| ((i % 26) + 1) as u32).collect();
    let long_rec = LabeledContrastiveSpan {
        prompt_tokens: long_toks.clone(),
        neg_span: (1, 141),
        pos_span: (1, 141),
        pos_tokens: None,
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    let rep_long = probe_depth_t0(&model, &[long_rec], Some(&[3]), DEFAULT_IGD_WARN_THRESHOLD).unwrap();
    let fwd_long = exact_model.forward(&long_toks, &mut exact_model.new_cache(), false).unwrap();
    let long_vals = fwd_long.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    let mut sum_long = 0.0_f64;
    for pos in 1..141 {
        let row = &long_vals[(pos - 1) * v..pos * v];
        let mut mx = f64::NEG_INFINITY;
        for &x in row {
            mx = mx.max(f64::from(x));
        }
        let mut se = 0.0_f64;
        for &x in row {
            se += reference::rope::exp_f64(f64::from(x) - mx);
        }
        let lse = mx + reference::rope::ln_f64(se);
        sum_long += f64::from(row[long_toks[pos] as usize]) - lse;
    }
    let want_long = sum_long * (1.0 / 140.0);
    assert_eq!(
        rep_long.final_mean_log_prob.to_bits(),
        want_long.to_bits(),
        "multi-chunk >128-row probe_depth_t0 0-ULP vs Exact forward"
    );

    // Span starting at 0 refused with pinned string.
    let bad_rec = LabeledContrastiveSpan {
        prompt_tokens: toks,
        neg_span: (0, 3),
        pos_span: (1, 3),
        pos_tokens: None,
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    let e0 = crate::err_msg(probe_depth_t0(&model, &[bad_rec], None, 0.5).unwrap_err());
    assert_eq!(e0, "wsp-probe: span starts at 0; next-token logprob needs a predecessor");

    // Verify no-PLE refusal string on dense model.
    let ple_err = match resolve_ple_table(&model, 0) {
        Ok(_) => panic!("expected no-PLE error"),
        Err(e) => crate::err_msg(e),
    };
    assert_eq!(ple_err, "wsp-ple: model has no PLE table; --ple-damp is refused");

    // Verify Qwen4 logit-lens refusal pinned string.
    let q4_path = work.join("tiny_q4.gguf");
    crate::tiny_qwen4::write(&q4_path, &[]).unwrap();
    let q4_model = Gguf::open(&q4_path, Device::Cpu).unwrap().load_model().unwrap();
    let q4_err = crate::err_msg(probe_depth_t0(&q4_model, std::slice::from_ref(&rec), Some(&[0]), 0.5).unwrap_err());
    assert_eq!(q4_err, "wsp-probe: Qwen4 logit lens must not call hidden_states_at");

    // Verify non-finite logit detection pinned string.
    let mut nan_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let nw = &nan_model.norm.weight;
    nan_model.norm.weight =
        rustymetal::Array::from_slice(&vec![f32::NAN; nw.size()], nw.shape(), Device::Cpu)
            .unwrap()
            .astype(nw.dtype());
    let nf_probe = crate::err_msg(probe_depth_t0(&nan_model, &[rec], Some(&[0]), 0.5).unwrap_err());
    assert_eq!(nf_probe, "wsp-probe: non-finite logit at layer 0 position 2");
}

#[test]
fn implant_gate_weighted_delta_and_routed_experts_freeze() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let delta = vec![1.0_f64, -2.0, 4.0];
    let splits = distribute_implant_delta_t0(&delta, &[3, 1], &[0.25_f32, 0.75_f32], 5, 2, 9).unwrap();
    assert_eq!(splits.len(), 2);
    assert_eq!(splits[0].slot, 0);
    assert_eq!(splits[0].expert, 3);
    assert_eq!(splits[0].delta, vec![0.25, -0.5, 1.0]);
    assert_eq!(splits[1].slot, 1);
    assert_eq!(splits[1].expert, 1);
    assert_eq!(splits[1].delta, vec![0.75, -1.5, 3.0]);

    // Zero-weight slot 0 dropped: surviving expert 1 MUST retain original slot index 1!
    let splits_z = distribute_implant_delta_t0(&delta, &[3, 1], &[0.0_f32, 1.0_f32], 5, 2, 9).unwrap();
    assert_eq!(splits_z.len(), 1);
    assert_eq!(splits_z[0].slot, 1);
    assert_eq!(splits_z[0].expert, 1);
    assert_eq!(splits_z[0].delta, delta);

    let zero_err = crate::err_msg(distribute_implant_delta_t0(&delta, &[0, 1], &[0.0_f32, 0.0_f32], 5, 2, 9).unwrap_err());
    assert_eq!(zero_err, "wsp-implant: gate simplex mass is zero at layer 5 record 2 token 9");

    // Routed-experts-only mode refuses frozen trunk edits.
    let work = TmpPath::dir("wsp-routed-only", "work");
    let model_dir = work.join("moe");
    write_moe_bf16(&model_dir, 1, 16, 12, 4, 2, 0x5151_6262);
    let mut model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.set_routed_experts_only(true);
    let err = crate::err_msg(
        sess.apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err(),
    );
    assert_eq!(err, "wsp: --targets routed-experts forbids frozen trunk target AttnOut");
}

fn write_ple_shard_gguf(path: &std::path::Path, rows: usize, cols: usize, ty: GgmlType) {
    let raw: Vec<u8> = match ty {
        GgmlType::Q8_0 => {
            // Q8_0 block = 32 elems -> 2-byte f16 scale + 32 i8 qs = 34 bytes.
            let blocks_per_row = cols / 32;
            let mut out = Vec::with_capacity(rows * blocks_per_row * 34);
            let sc_f16 = reference::fp::f32_to_f16(0.5);
            for r in 0..rows {
                for b in 0..blocks_per_row {
                    out.extend_from_slice(&sc_f16.to_le_bytes());
                    for q in 0..32u8 {
                        out.push(((r + b + q as usize) % 7 + 1) as u8);
                    }
                }
            }
            out
        }
        GgmlType::BF16 => {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = 0.25 * ((r + 1) as f32) + 0.01 * (c as f32);
                    out.extend_from_slice(&reference::fp::f32_to_bf16(v).to_le_bytes());
                }
            }
            out
        }
        _ => panic!("unsupported test PLE type"),
    };
    let md = vec![("general.architecture".into(), Value::String("qwen4exp".into()))];
    let specs = vec![TensorSpec {
        name: "per_layer_token_embd.weight".into(),
        ty,
        dims: vec![cols, rows],
    }];
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    w.write_tensor(&raw).unwrap();
    w.finish().unwrap();
}

fn sha256_file(path: &std::path::Path) -> String {
    let mut h = Sha256::new();
    h.update(&std::fs::read(path).unwrap());
    h.finalize_hex()
}

#[test]
fn ple_copy_on_read_overlay_2q_invalidate_rollback_and_refusals() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-ple-overlay", "work");
    let cfg = PleConfig {
        layer: 0,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: 32,
        conv_kernel: 2,
        eos_token_id: 0,
        layer_multipliers: vec![3, 5, 7],
        head_offsets: vec![0, 11, 22, 33],
        head_vocab_sizes: vec![11, 11, 11, 11],
    };
    let table_rows = 44usize;

    // 1. Collision-guarded PLE row selection.
    let f_rec = LabeledContrastiveSpan {
        prompt_tokens: vec![1, 2, 3, 4],
        neg_span: (2, 4),
        pos_span: (2, 4),
        pos_tokens: None,
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    let r_rec = LabeledContrastiveSpan {
        prompt_tokens: vec![1, 2, 9, 10],
        neg_span: (0, 2),
        pos_span: (0, 4),
        pos_tokens: None,
        kl_anchor_pos: None,
        domain_bucket: None,
    };
    let (uncollided, total_f) = select_uncollided_ple_rows_t0(&cfg, table_rows, std::slice::from_ref(&f_rec), &[r_rec]).unwrap();
    assert!(total_f > 0);
    assert!(!uncollided.is_empty());
    // When forget == retain, all rows collide -> empty uncollided set.
    let (all_col, _) = select_uncollided_ple_rows_t0(&cfg, table_rows, std::slice::from_ref(&f_rec), std::slice::from_ref(&f_rec)).unwrap();
    assert!(all_col.is_empty());

    // 2. StreamedPleStore Q8_0: populate 2Q cache -> --ple-damp 0 -> 2Q invalidated & 0-ULP +0 ->
    //    rollback -> 2Q invalidated & 0-ULP original -> on-disk SHA-256 unchanged!
    let q8_path = work.join("ple_q8.gguf");
    write_ple_shard_gguf(&q8_path, table_rows, 32, GgmlType::Q8_0);
    let sha_before = sha256_file(&q8_path);
    let gg = Gguf::open(&q8_path, Device::Cpu).unwrap();
    let desc: PleTensorDescriptor =
        descriptor_from_gguf(&gg, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale")
            .unwrap();
    let tbl_q8 = PleTable::from_streamed_descriptor(desc, 1 << 20, Dtype::BF16, 16 << 30).unwrap();

    let toks = vec![1u32, 2, 3, 4];
    let base_arr = tbl_q8.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap();
    let base_bits = base_arr.to_bits().unwrap();
    let target_row = uncollided[0];
    assert_eq!(tbl_q8.streamed_cache_contains(0, target_row), Some(true));

    // Fractional damp on Q8_0 refused verbatim.
    let frac_err = crate::err_msg(tbl_q8.apply_row_damping(0, &[target_row], 0.5).unwrap_err());
    assert_eq!(
        frac_err,
        "wsp-ple: fractional damp 0.5 is refused on quantised PLE ggml type Q8_0; only --ple-damp 0 is legal"
    );

    // Zero damp on Q8_0 legal: evicts 2Q and zeroes ALL targeted rows to canonical +0.0!
    let all_rows: Vec<u64> = (0..table_rows as u64).collect();
    let undo = tbl_q8.apply_row_damping(0, &all_rows, 0.0).unwrap();
    assert_eq!(tbl_q8.streamed_cache_contains(0, target_row), Some(false), "2Q invalidated on apply");
    let zeroed = tbl_q8.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap();
    assert!(zeroed.to_bits().unwrap().iter().all(|&b| b == 0u32), "--ple-damp 0 -> 0-ULP +0");

    // LIFO rollback restores 0-ULP bits and invalidates 2Q.
    tbl_q8.restore_row_overlay(&undo);
    assert_eq!(tbl_q8.streamed_cache_contains(0, target_row), Some(false), "2Q invalidated on rollback");
    let restored = tbl_q8.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap();
    assert_eq!(restored.to_bits().unwrap(), base_bits, "PLE rollback 0-ULP");
    assert_eq!(sha256_file(&q8_path), sha_before, "--ple shard never mutated on disk");

    // 3. Dense BF16 PLE allows fractional damp (0, 1) and checks invalid damp + 65,536 row cap.
    let bf_path = work.join("ple_bf16.gguf");
    write_ple_shard_gguf(&bf_path, table_rows, 32, GgmlType::BF16);
    let gg2 = Gguf::open(&bf_path, Device::Cpu).unwrap();
    let d2 = descriptor_from_gguf(&gg2, 0, "per_layer_token_embd.weight", "per_layer_token_embd.scale").unwrap();
    let tbl_bf = PleTable::from_streamed_descriptor(d2, 1 << 20, Dtype::BF16, 16 << 30).unwrap();
    let bf_base = tbl_bf.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap().to_bits().unwrap();
    let undo_bf = tbl_bf.apply_row_damping(0, &all_rows, 0.5).unwrap();
    let bf_half = tbl_bf.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap().to_bits().unwrap();
    assert_ne!(bf_half, bf_base);
    tbl_bf.restore_row_overlay(&undo_bf);
    assert_eq!(tbl_bf.gather(&[], &toks, 1, &cfg, Dtype::BF16, Device::Cpu).unwrap().to_bits().unwrap(), bf_base);

    let bad_damp = crate::err_msg(tbl_bf.apply_row_damping(0, &[0], 1.5).unwrap_err());
    assert_eq!(bad_damp, "wsp-ple: --ple-damp must be finite and in [0, 1], got 1.5");

    // Cap > 65,536 rows refused verbatim.
    let big_tbl = PleTable::from_f32(vec![1.0; (MAX_PLE_OVERLAY_ROWS + 1) * 2], MAX_PLE_OVERLAY_ROWS + 1, 2).unwrap();
    let big_rows: Vec<u64> = (0..=(MAX_PLE_OVERLAY_ROWS as u64)).collect();
    let cap_err = crate::err_msg(big_tbl.apply_row_damping(0, &big_rows, 0.0).unwrap_err());
    assert_eq!(cap_err, "wsp-ple: overlay rows 65537 > 65536");

    // `damp_ple_rows` refused in edits.json v2 verbatim.
    let v2_ple = r#"{"schema_version":2,"ops":[{"op_kind":"damp_ple_rows","layer":0,"table_id":0,"rows":[0],"scale_f32_bits":0,"ple_shard_sha256":""}]}"#;
    assert_eq!(
        crate::err_msg(parse_edits_json_v2(v2_ple).unwrap_err()),
        "edits.json ops[0]: damp_ple_rows requires schema_version 3"
    );

    // PleIdentity JSON round-trip check.
    let pid = PleIdentity {
        shard_header_sha256: "a".repeat(64),
        table_id: 0,
        rows: table_rows,
        cols: 32,
        format: "Q8_0".into(),
        ngram_size: 3,
        heads_per_ngram: 2,
    };
    assert_eq!(PleIdentity::from_json(&pid.to_json()).unwrap(), pid);
}

#[test]
fn cli_end_to_end_build_cov_edit_unlearn_implant_probe_depth() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-cli-s2", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 2, 16, 24, 0xfeed_face_cafe_babe);

    let corpus_path = work.join("corpus.txt");
    std::fs::write(&corpus_path, "abcdefghijklmnopabcdefgh").unwrap();
    let cov_path = work.join("dense.cov");
    let state_path = work.join("session.json");
    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        "{\"prompt_tokens\":[1,2,3,4,5,6,7,8],\"neg_span\":[2,5],\"pos_span\":[5,8]}\n",
    )
    .unwrap();
    let axioms_path = work.join("axioms.jsonl");
    let vd_hex: Vec<String> = (0..16)
        .map(|i| format!("\"{:016x}\"", ((i as f64) * 0.01).to_bits()))
        .collect();
    std::fs::write(
        &axioms_path,
        format!(
            "{{\"prompt_tokens\":[1,2,3,4,5,6],\"key_pos\":3,\"target_prompt_tokens\":[1,2,3,4,5,6],\"target_pos\":3,\"layer\":0,\"v_delta_f64_bits_hex\":[{}]}}\n",
            vd_hex.join(",")
        ),
    )
    .unwrap();

    // 1. `wsp build-cov`
    let out = Command::new(bin())
        .args([
            "wsp", "build-cov", "--model", model_dir.to_str().unwrap(),
            "--corpus", corpus_path.to_str().unwrap(),
            "--save-cov", cov_path.to_str().unwrap(),
            "--target", "dense", "--layers", "0,1", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "build-cov failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(cov_path.is_file());

    // 2. Pinned CLI refusal: `--kv-axioms` without `--load-cov` exits 2.
    let bad_ax = Command::new(bin())
        .args([
            "wsp", "edit", "--model", model_dir.to_str().unwrap(),
            "--kv-axioms", axioms_path.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_ax.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_ax.stderr).contains("--kv-axioms requires --load-cov <path.cov>"));

    // 3. Pinned CLI refusal: `wsp unlearn --no-span-only` exits 2.
    let bad_un = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", model_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--no-span-only", "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_un.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_un.stderr).contains("wsp-unlearn: --span-only is required"));

    // 4. Pinned CLI refusal: `wsp implant` without `--load-cov` exits 2.
    let bad_imp = Command::new(bin())
        .args([
            "wsp", "implant", "--model", model_dir.to_str().unwrap(),
            "--axioms", axioms_path.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_imp.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&bad_imp.stderr).contains("wsp-implant: requires --load-cov <path.cov>"));

    // 5. `wsp unlearn` with `--audit-layers` + `--session-state` + `--retain-corpus`.
    let out_un = work.join("out_unlearn");
    let u = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", model_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--layer-range", "0..2", "--target", "dense", "--top-cols", "4",
            "--max-kl", "10.0", "--audit-layers", "0,1",
            "--out", out_un.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(u.status.success(), "unlearn failed: {}", String::from_utf8_lossy(&u.stderr));
    let u_json = std::fs::read_to_string(out_un.join("edits.json")).unwrap();
    assert!(u_json.contains("rustymetal.wsp.probe_depth/1"), "missing igd_audit: {u_json}");
    assert!(state_path.is_file(), "session.json should be persisted on accept");

    // 6. `wsp implant` sharing the exact same `--session-state` & `.cov`!
    let out_imp = work.join("out_implant");
    let imp = Command::new(bin())
        .args([
            "wsp", "implant", "--model", model_dir.to_str().unwrap(),
            "--axioms", axioms_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--top-cols", "4", "--max-kl", "10.0",
            "--out", out_imp.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(imp.status.success(), "implant failed: {}", String::from_utf8_lossy(&imp.stderr));
    let imp_json = std::fs::read_to_string(out_imp.join("edits.json")).unwrap();
    let u_doc = rustymetal::json::parse(&u_json).unwrap();
    let imp_doc = rustymetal::json::parse(&imp_json).unwrap();
    assert_eq!(imp_doc.get("schema_version").and_then(rustymetal::json::Json::as_u64), Some(3));
    assert_eq!(imp_doc.get("accepted").and_then(rustymetal::json::Json::as_bool), Some(true), "implant must be accepted: {imp_json}");
    let u_ops = u_doc.get("ops").and_then(rustymetal::json::Json::as_array).unwrap().len();
    let imp_ops = imp_doc.get("ops").and_then(rustymetal::json::Json::as_array).unwrap().len();
    assert!(imp_ops > u_ops, "accepted implant must append new op (before={u_ops}, after={imp_ops})");

    // 7. `wsp probe-depth` with `--wsp-patch session.json`.
    let pd_out = work.join("probe_depth.json");
    let pd = Command::new(bin())
        .args([
            "wsp", "probe-depth", "--model", model_dir.to_str().unwrap(),
            "--spans", spans_path.to_str().unwrap(),
            "--wsp-patch", state_path.to_str().unwrap(),
            "--layers", "0,1", "--out", pd_out.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(pd.status.success(), "probe-depth failed: {}", String::from_utf8_lossy(&pd.stderr));
    let pd_json = std::fs::read_to_string(&pd_out).unwrap();
    assert!(pd_json.contains("rustymetal.wsp.probe_depth/1"));
    assert!(pd_json.contains("igd_f64_bits_hex"));

    // 8. `wsp edit --load-cov ... --kv-axioms ...` end-to-end (Regime-2).
    let out_ed = work.join("out_edit_kv");
    let ed = Command::new(bin())
        .args([
            "wsp", "edit", "--model", model_dir.to_str().unwrap(),
            "--kv-axioms", axioms_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--top-cols", "4", "--max-kl", "10.0",
            "--out", out_ed.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(ed.status.success(), "wsp edit --kv-axioms failed: {}", String::from_utf8_lossy(&ed.stderr));
    let ed_json = std::fs::read_to_string(out_ed.join("edits.json")).unwrap();
    let ed_doc = rustymetal::json::parse(&ed_json).unwrap();
    assert_eq!(ed_doc.get("schema_version").and_then(rustymetal::json::Json::as_u64), Some(3));
    assert_eq!(
        ed_doc.get("guards").and_then(|g| g.get("accepted")).and_then(rustymetal::json::Json::as_bool),
        Some(true),
        "kv-axioms edit must be accepted: {ed_json}"
    );
    assert!(
        !ed_doc.get("ops").and_then(rustymetal::json::Json::as_array).unwrap().is_empty(),
        "kv-axioms edit must record op"
    );

    // 9. Pinned CLI refusals: `wsp implant` rank r=33 > 32 (exit 2) and `wsp unlearn` --layer-range out of bounds (exit 2).
    let axioms33_path = work.join("axioms33.jsonl");
    let one_line = std::fs::read_to_string(&axioms_path).unwrap();
    std::fs::write(&axioms33_path, one_line.repeat(33)).unwrap();
    let bad_r33 = Command::new(bin())
        .args([
            "wsp", "implant", "--model", model_dir.to_str().unwrap(),
            "--axioms", axioms33_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_r33.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&bad_r33.stderr).contains("wsp-implant: rank r=33 exceeds max 32"),
        "stderr={}",
        String::from_utf8_lossy(&bad_r33.stderr)
    );

    let bad_lr_cli = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", model_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", cov_path.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--layer-range", "0..9", "--cpu",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_lr_cli.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&bad_lr_cli.stderr)
            .contains("wsp-unlearn: --layer-range 0..9 is outside 0..2"),
        "stderr={}",
        String::from_utf8_lossy(&bad_lr_cli.stderr)
    );

    // 10. MoE end-to-end: `wsp build-cov --target moe` -> `wsp unlearn` -> `wsp implant` sharing `--session-state`.
    let moe_dir = work.join("moe");
    write_moe_bf16(&moe_dir, 2, 16, 12, 4, 2, 0xabcd_1234_5678_90ef);
    let moe_cov = work.join("moe.cov");
    let moe_state = work.join("moe_session.json");
    let mc = Command::new(bin())
        .args([
            "wsp", "build-cov", "--model", moe_dir.to_str().unwrap(),
            "--corpus", corpus_path.to_str().unwrap(),
            "--save-cov", moe_cov.to_str().unwrap(),
            "--target", "moe", "--layers", "0,1", "--cpu",
        ])
        .output()
        .unwrap();
    assert!(mc.status.success(), "moe build-cov failed: {}", String::from_utf8_lossy(&mc.stderr));

    let moe_un_out = work.join("moe_unlearn");
    let mu = Command::new(bin())
        .args([
            "wsp", "unlearn", "--model", moe_dir.to_str().unwrap(),
            "--forget-spans", spans_path.to_str().unwrap(),
            "--retain-spans", spans_path.to_str().unwrap(),
            "--load-cov", moe_cov.to_str().unwrap(),
            "--retain-corpus", corpus_path.to_str().unwrap(),
            "--session-state", moe_state.to_str().unwrap(),
            "--layer-range", "0..2", "--targets", "routed-experts",
            "--top-experts", "2", "--top-cols", "4", "--max-kl", "10.0",
            "--out", moe_un_out.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(mu.status.success(), "moe unlearn failed: {}", String::from_utf8_lossy(&mu.stderr));

    let moe_imp_out = work.join("moe_implant");
    let mi = Command::new(bin())
        .args([
            "wsp", "implant", "--model", moe_dir.to_str().unwrap(),
            "--axioms", axioms_path.to_str().unwrap(),
            "--load-cov", moe_cov.to_str().unwrap(),
            "--session-state", moe_state.to_str().unwrap(),
            "--targets", "routed-experts", "--top-cols", "4", "--max-kl", "10.0",
            "--out", moe_imp_out.to_str().unwrap(), "--cpu",
        ])
        .output()
        .unwrap();
    assert!(mi.status.success(), "moe implant failed: {}", String::from_utf8_lossy(&mi.stderr));
    let mi_json = std::fs::read_to_string(moe_imp_out.join("edits.json")).unwrap();
    let mi_doc = rustymetal::json::parse(&mi_json).unwrap();
    assert_eq!(mi_doc.get("schema_version").and_then(rustymetal::json::Json::as_u64), Some(3));
    assert_eq!(
        mi_doc.get("accepted").and_then(rustymetal::json::Json::as_bool),
        Some(true),
        "moe implant must be accepted: {mi_json}"
    );
}
