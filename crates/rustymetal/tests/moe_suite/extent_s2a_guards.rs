#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 2a guard & fail-closed regression tests:
//! - `--fast-train` on pure BF16 & non-T1 (`Q8_0`) Cores keeps `"exec_mode":"exact"`, emits
//!   fallback notice, and preserves `Q8_0` T2 scalar warning.
//! - Qwen4 `sigmoid_pre_input` MoE fails closed on extent overlay.
//! - `mount_extents_onto_model_with_transforms` rejects `router_transforms` keys without mounted
//!   extents; `RouterSymmetryTransform::apply_symmetric_f32` validates `[E_tot, D]` and `[E_tot]`.
//! - `seal_extent_workspace` rejects `router_rotation_by_layer` keys outside `target_layers`.
//! - `RMSTREAM` aux header validation rejects flag/count mismatches, zero `hkv`/`hd`, duplicate
//!   donor slots; prefix-stream cache hit refuses symlinked `prefix_stream` directory/file.

use crate::extent_s1b_e2e::write_synth_lfm2_gguf;
use crate::moe_synth::tmp_path::TmpPath;
use crate::tiny_qwen4;
use rustymetal::extent::{
    CoreDriftThresholds, ExtentCliArgs, ExtentInitOptions, ExtentSealOptions, ExtentStepOptions,
    RMTC_K_TOP, RmStreamAuxChunkInput, RmStreamAuxSpec, RmStreamChunkInput, RmStreamReader,
    RmtcRecord, RouterSymmetryTransform, SealQuantPolicy, YocoDonorSpec, cache_teacher_doc,
    forward_with_extent_overlay, init_extent_workspace, mount_extents_onto_model_with_transforms,
    run_extent_step, seal_extent_workspace, write_rmstream_file_with_aux,
};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::{FeedForward, LlamaModel};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode, MatmulImpl};
use std::collections::BTreeMap;
use std::os::unix::fs::symlink;
use std::path::Path;

fn load_exact(path: &Path, dev: Device) -> (LlamaModel, Tokenizer) {
    let g = Gguf::open(path, dev).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    m.matmul_impl = MatmulImpl::Exact;
    (m, tok)
}

fn lax_drift() -> CoreDriftThresholds {
    CoreDriftThresholds {
        max_kl: 100.0,
        max_ppl_rel: 100.0,
        max_router_tv: 1.0,
        min_router_jaccard: 0.0,
        max_router_js: None,
    }
}

#[test]
fn fast_train_falls_back_to_exact_on_bf16_and_q8_cores() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("s2a_guards", "ft_fallback");

    // 1. Pure BF16 Core + `--fast-train` on GPU -> fallback warning + `"exec_mode":"exact"`.
    let bf16_core = dir.join("bf16.gguf");
    write_synth_lfm2_gguf(&bf16_core, GgmlType::BF16, 2);
    let (mut m_bf, tok_bf) = load_exact(&bf16_core, Device::Gpu);
    let ws_bf = dir.join("ws_bf.extent.open");
    let init_bf = ExtentInitOptions {
        extent_id: "bf_ft".into(),
        layers: vec![2, 3],
        experts_per_layer: 1,
        seal_at_docs: 1,
        anchor_probes: Vec::new(),
        index_card: String::new(),
        no_prefix_cache: false,
        allow_t2_quant_backward: false,
        seed: 11,
    };
    init_extent_workspace(&mut m_bf, &bf16_core, &tok_bf, &ws_bf, &init_bf).unwrap();
    cache_teacher_doc(&m_bf, &bf16_core, &tok_bf, &ws_bf, "d1", "bf16 fast train doc", Some(10), &[]).unwrap();
    let out_bf = run_extent_step(
        &mut m_bf,
        &bf16_core,
        &tok_bf,
        &ws_bf,
        &ExtentStepOptions { fast_train: true, skip_preflight: true, drift: lax_drift(), ..Default::default() },
    ).unwrap();
    assert_eq!(out_bf.receipt.exec_mode, "exact");
    assert!(out_bf.receipt.to_json_line().contains("\"exec_mode\":\"exact\""));
    assert!(
        out_bf.warnings.iter().any(|w| w.contains("--fast-train") && w.contains("exact mode")),
        "missing fallback warning on BF16: {:?}",
        out_bf.warnings
    );

    // 2. Q8_0 Core (`--allow-t2-quant-backward`) + `--fast-train` on GPU -> keeps `"exec_mode":"exact"`,
    //    emits fallback notice, and does NOT suppress the Q8_0 T2 scalar warning.
    let q8_core = dir.join("q8.gguf");
    write_synth_lfm2_gguf(&q8_core, GgmlType::Q8_0, 2);
    let (mut m_q8, tok_q8) = load_exact(&q8_core, Device::Gpu);
    let ws_q8 = dir.join("ws_q8.extent.open");
    let init_q8 = ExtentInitOptions {
        extent_id: "q8_ft".into(),
        allow_t2_quant_backward: true,
        ..init_bf
    };
    init_extent_workspace(&mut m_q8, &q8_core, &tok_q8, &ws_q8, &init_q8).unwrap();
    cache_teacher_doc(&m_q8, &q8_core, &tok_q8, &ws_q8, "d1", "q8 fast train doc", Some(10), &[]).unwrap();
    let out_q8 = run_extent_step(
        &mut m_q8,
        &q8_core,
        &tok_q8,
        &ws_q8,
        &ExtentStepOptions {
            fast_train: true,
            allow_t2_quant_backward: true,
            skip_preflight: true,
            drift: lax_drift(),
            ..Default::default()
        },
    ).unwrap();
    assert_eq!(out_q8.receipt.exec_mode, "exact");
    assert!(
        out_q8.warnings.iter().any(|w| w.contains("--fast-train") && w.contains("exact mode")),
        "missing fallback warning on Q8_0: {:?}",
        out_q8.warnings
    );
    assert!(
        out_q8.warnings.iter().any(|w| w.contains("using T2 scalar GgufMatmulT backward on Q8_0 Core")),
        "Q8_0 T2 scalar warning must not be suppressed under --fast-train: {:?}",
        out_q8.warnings
    );
}

#[test]
fn qwen4_sigmoid_pre_input_and_router_transform_and_seal_key_guards() {
    let dir = TmpPath::dir("s2a_guards", "surface");

    // 1. Qwen4 overlay fails closed when `SparseMoe::sigmoid_pre_input == true`.
    let q4_path = dir.join("q4.gguf");
    tiny_qwen4::write_dense(&q4_path, 4).unwrap();
    let (mut m_q4, _) = load_exact(&q4_path, Device::Cpu);
    if let FeedForward::Moe(ref mut moe) = m_q4.layers[2].mlp {
        moe.sigmoid_pre_input = true;
    } else {
        panic!("expected MoE at layer 2");
    }
    let err_q4 = forward_with_extent_overlay(&m_q4, &[1, 2, 3], None, &BTreeMap::new(), &[2], false)
        .err()
        .expect("expected sigmoid_pre_input refusal");
    assert!(
        err_q4.to_string().contains("extent: REFUSED: sigmoid_pre_input MoE is unsupported on Qwen4 extent overlay"),
        "unexpected qwen4 err: {err_q4}"
    );

    // 2. `RouterSymmetryTransform::apply_symmetric_f32` validates 2-D `[E_tot, D]` and `[E_tot]` bias.
    let tf = RouterSymmetryTransform { scale: 2.0, rotation_d_by_d: None };
    let w1d = Array::from_slice(&[1.0_f32; 8], &[8], Device::Cpu).unwrap();
    assert!(tf.apply_symmetric_f32(&w1d, None).unwrap_err().to_string().contains("2-D [E_tot, D]"));
    let w2d = Array::from_slice(&[1.0_f32; 16], &[4, 4], Device::Cpu).unwrap();
    let bad_b = Array::from_slice(&[0.0_f32; 3], &[3], Device::Cpu).unwrap();
    assert!(tf.apply_symmetric_f32(&w2d, Some(&bad_b)).unwrap_err().to_string().contains("router bias shape"));

    // 3. `seal_extent_workspace` rejects `router_rotation_by_layer` outside `target_layers`, and
    //    `mount_extents_onto_model_with_transforms` rejects `router_transforms` outside mounted layers.
    let lfm = dir.join("lfm.gguf");
    write_synth_lfm2_gguf(&lfm, GgmlType::BF16, 2);
    let (mut m, tok) = load_exact(&lfm, Device::Cpu);
    let ws = dir.join("ws.extent.open");
    init_extent_workspace(
        &mut m,
        &lfm,
        &tok,
        &ws,
        &ExtentInitOptions {
            extent_id: "guard_ext".into(),
            layers: vec![2],
            experts_per_layer: 1,
            seal_at_docs: 1,
            anchor_probes: Vec::new(),
            index_card: String::new(),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 5,
        },
    ).unwrap();
    let d = m.config.hidden_size;
    let mut bad_rot = BTreeMap::new();
    bad_rot.insert(3usize, vec![0.0_f32; d * d]);
    let err_seal = seal_extent_workspace(
        &m,
        &lfm,
        &tok,
        &ws,
        &dir.join("bad.extent.gguf"),
        &ExtentSealOptions {
            quant: SealQuantPolicy::Fixed(GgmlType::BF16),
            allow_unexamined: true,
            router_rotation_by_layer: bad_rot,
            ..Default::default()
        },
    )
    .unwrap_err();
    assert!(err_seal.to_string().contains("outside target_layers"), "unexpected seal err: {err_seal}");

    let ext_ok = dir.join("ok.extent.gguf");
    seal_extent_workspace(
        &m,
        &lfm,
        &tok,
        &ws,
        &ext_ok,
        &ExtentSealOptions {
            quant: SealQuantPolicy::Fixed(GgmlType::BF16),
            allow_unexamined: true,
            ..Default::default()
        },
    ).unwrap();
    let mut bad_tf = BTreeMap::new();
    bad_tf.insert(3usize, RouterSymmetryTransform { scale: 1.5, rotation_d_by_d: None });
    let args = ExtentCliArgs { extents: vec![ext_ok], ..Default::default() };
    let err_mt = mount_extents_onto_model_with_transforms(&mut m, &lfm, &args, 1, None, &bad_tf)
        .err()
        .expect("expected mount transform layer refusal");
    assert!(err_mt.to_string().contains("has no mounted extent"), "unexpected mount err: {err_mt}");
}

#[test]
fn rmstream_aux_header_validation_and_prefix_symlink_refusal() {
    let dir = TmpPath::dir("s2a_guards", "rmstream_aux");
    let core_fp = [0x11u8; 32];
    let skey = [0x22u8; 32];
    let spec = RmStreamAuxSpec {
        yoco_donors: vec![YocoDonorSpec { slot: 0, hkv: 2, hd: 4 }],
        ple_layers: 1,
        ple_dim: 4,
    };
    let rec = RmtcRecord {
        top_ids: [0u32; RMTC_K_TOP],
        top_logprobs_f16: [0u16; RMTC_K_TOP],
        logsumexp: 0.0,
        log_p_tail: -5.0,
    };
    let chunk = RmStreamChunkInput {
        h_bytes: vec![0u8; 2 * 8 * 2],
        tokens: vec![1, 2],
        sup_pos: vec![0],
        records: vec![rec],
    };
    let aux = RmStreamAuxChunkInput {
        yoco_kv_bytes: vec![(vec![0u8; 2 * 2 * 4 * 2], vec![0u8; 2 * 2 * 4 * 2])],
        ple_bytes: Some(vec![0u8; 2 * 4 * 2]),
    };
    write_rmstream_file_with_aux(
        &dir, "ok.rmts", 2, 1, 8, Dtype::BF16, 128, core_fp, skey, &[chunk], &spec, &[aux], 1 << 20,
    ).unwrap();
    let orig = std::fs::read(dir.join("ok.rmts")).unwrap();

    // Mutate header to test: (1) donor flag-vs-count mismatch, (2) zero hkv, (3) duplicate donor slot, (4) PLE flag mismatch.
    type HdrMut = fn(&mut [u8]);
    let cases: [(&str, HdrMut); 4] = [
        ("donor_flag_mismatch", |b| b[112..116].copy_from_slice(&2u32.to_le_bytes())),
        ("zero_hkv", |b| b[124..128].copy_from_slice(&0u32.to_le_bytes())),
        ("dup_donor_slot", |b| {
            b[116..120].copy_from_slice(&2u32.to_le_bytes());
            b[132..136].copy_from_slice(&0u32.to_le_bytes());
            b[136..140].copy_from_slice(&2u32.to_le_bytes());
            b[140..144].copy_from_slice(&4u32.to_le_bytes());
        }),
        ("ple_flag_mismatch", |b| b[112..116].copy_from_slice(&1u32.to_le_bytes())),
    ];
    for (name, mutator) in cases {
        let mut bad = orig.clone();
        mutator(&mut bad);
        let p = dir.join(format!("{name}.rmts"));
        std::fs::write(&p, &bad).unwrap();
        assert!(
            RmStreamReader::open(&p, Some(&core_fp), Some(&skey), 1 << 20, Device::Cpu).is_err(),
            "expected RmStreamReader::open refusal for {name}"
        );
    }

    // Prefix-stream cache hit refuses symlinked `prefix_stream` directory.
    let lfm = dir.join("lfm_sym.gguf");
    write_synth_lfm2_gguf(&lfm, GgmlType::BF16, 2);
    let (mut m, tok) = load_exact(&lfm, Device::Cpu);
    let ws = dir.join("ws_sym.extent.open");
    init_extent_workspace(
        &mut m,
        &lfm,
        &tok,
        &ws,
        &ExtentInitOptions {
            extent_id: "sym_ext".into(),
            layers: vec![2],
            experts_per_layer: 1,
            seal_at_docs: 1,
            anchor_probes: Vec::new(),
            index_card: String::new(),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 9,
        },
    ).unwrap();
    cache_teacher_doc(&m, &lfm, &tok, &ws, "d1", "symlink prefix test doc", Some(10), &[]).unwrap();
    let real_pdir = dir.join("real_pdir");
    std::fs::create_dir_all(&real_pdir).unwrap();
    let _ = std::fs::remove_dir_all(ws.join("prefix_stream"));
    symlink(&real_pdir, ws.join("prefix_stream")).unwrap();
    let err_sym = run_extent_step(
        &mut m,
        &lfm,
        &tok,
        &ws,
        &ExtentStepOptions { skip_preflight: true, drift: lax_drift(), ..Default::default() },
    )
    .unwrap_err();
    assert!(err_sym.to_string().contains("unsafe path or symlink"), "unexpected symlink err: {err_sym}");
}

/// Synthetic 4-layer Gemma 4 MoE GGUF with BOTH YOCO (`shared_kv_layers = 2`) AND PLE (`d_ple = 8`).
pub(crate) fn write_gemma4_yoco_ple(path: &Path) {
    let (d, im, h, hd_swa, hd_glo, swa_w, n_layers, vocab, d_ple) =
        (32usize, 32usize, 2usize, 16usize, 32usize, 3usize, 4usize, 264usize, 8usize);
    let is_swa = vec![true, false, true, false];
    let hkv_per_layer = vec![2u32, 1, 2, 1];
    let (n_exp, top_k, eff) = (4usize, 2usize, 32usize);
    let mut toks: Vec<String> = vec!["<pad>".into(), "<eos>".into(), "<bos>".into(), "<unk>".into()];
    let mut tok_types: Vec<i32> = vec![3, 3, 3, 2];
    for b in 0..=255u8 {
        toks.push(format!("<0x{b:02X}>"));
        tok_types.push(6);
    }
    while toks.len() < vocab {
        toks.push(format!("p{}", toks.len()));
        tok_types.push(1);
    }
    let k = |s: &str| format!("gemma4.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.shared_kv_layers"), Value::U32(2)),
        (k("embedding_length_per_layer_input"), Value::U32(d_ple as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 800u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, offset: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let cols = dims[0];
        let v: Vec<f32> = crate::extent_s2a_compat::det_vals(n, seed, scale)
            .into_iter()
            .map(|x| x + offset)
            .collect();
        entries.push((TensorSpec { name, ty, dims }, crate::extent_s2a_compat::encode_ty(&v, cols, ty)));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.35, 0.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    add("rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], 0.0, 1.0);
    add("per_layer_token_embd.weight".into(), GgmlType::BF16, vec![n_layers * d_ple, vocab], 0.25, 0.0);
    add("per_layer_model_proj.weight".into(), GgmlType::BF16, vec![d, n_layers * d_ple], 0.2, 0.0);
    add("per_layer_proj_norm.weight".into(), GgmlType::F32, vec![d_ple], 0.1, 1.0);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.25, 0.0);
        if i < 2 {
            add(p("attn_k.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            if swa {
                add(p("attn_v.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            }
            add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        add(p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.25, 0.0);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(p("ffn_up.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(p("ffn_down.weight"), GgmlType::BF16, vec![im, d], 0.25, 0.0);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("inp_gate.weight"), GgmlType::BF16, vec![d, d_ple], 0.2, 0.0);
        add(p("proj.weight"), GgmlType::BF16, vec![d_ple, d], 0.2, 0.0);
        add(p("post_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("layer_output_scale.weight"), GgmlType::F32, vec![1], 0.0, 0.9);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.6, 0.0);
        add(p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], 0.0, 1.0);
        add(p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_gate_exps.weight"), GgmlType::BF16, vec![d, eff, n_exp], 0.25, 0.0);
        add(p("ffn_up_exps.weight"), GgmlType::BF16, vec![d, eff, n_exp], 0.25, 0.0);
        add(p("ffn_down_exps.weight"), GgmlType::BF16, vec![eff, d, n_exp], 0.25, 0.0);
        add(p("ffn_down_exps.scale"), GgmlType::F32, vec![n_exp], 0.1, 0.5);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}
