#![allow(clippy::unwrap_used, clippy::expect_used)]

//! End-to-end Slice 1b tests on synthetic BF16 `LFM2` (`lfm2moe`) and `Gemma 4` (`gemma4`):
//! activation checkpointing parity, `0..L_start` prefix-cache parity, YOCO boundary guard,
//! `init -> cache-teacher -> step (RMSTREAM + rollback) -> exam -> seal (imatrix + ΔE=1 roundtrip)`.

use crate::moe_synth::tmp_path::TmpPath;
use rustymetal::extent::{
    CoreDriftThresholds, DEFAULT_MIN_DOC_RECALL, DEFAULT_MIN_EXAM_SCORE, EXIT_EXAM_FAILED, EXIT_OK,
    EXIT_ROLLED_BACK, EXIT_STAGED, ExtentCliArgs, ExtentInitOptions, ExtentSealOptions,
    ExtentStepOptions, OpenLayerParams, SealQuantPolicy, StagingDir, cache_teacher_doc,
    check_gemma4_yoco_boundary, forward_prefix_until, forward_with_extent_overlay,
    init_extent_workspace, inspect_extent_gguf, load_open_weights_safetensors,
    mount_extents_onto_model, parse_exam_probes_jsonl, run_extent_exam, run_extent_step,
    seal_extent_workspace,
};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::grad::value_and_grad;
use rustymetal::nn::LlamaModel;
use rustymetal::safetensors::SafeTensors;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode, MatmulImpl};
use std::collections::BTreeMap;
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn det_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

fn encode_vals(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            reference::gguf_quant::quantize(reference::gguf::GgufFormat::Q8_0, vals, None).unwrap()
        }
        other => panic!("unsupported synth tensor ty {other:?}"),
    }
}

/// Write a tiny synthetic `lfm2moe` GGUF (`CCAC`: 2 leading dense + 2 MoE layers, `D=32, E=4, V=264`).
pub(crate) fn write_synth_lfm2_gguf(path: &Path, expert_ty: GgmlType, top_k: usize) {
    let (d, nh, nkv, hd, k_conv, e, ff, fe, vocab) = (32usize, 4usize, 2usize, 8usize, 3usize, 4usize, 32usize, 32usize, 264usize);
    let layers = "CCAC";
    let arch = "lfm2moe";
    let k = |s: &str| format!("{arch}.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    // Standard GPT-2 byte-to-unicode mapping so `"lfm2"` BPE encodes any UTF-8 text (`DEFAULT_ANCHOR_PROBES`).
    let mut byte_chars: Vec<char> = Vec::with_capacity(256);
    let mut bs: Vec<u8> = (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n_extra = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n_extra);
            n_extra += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(&cs) {
        map[b as usize] = char::from_u32(c).unwrap();
    }
    byte_chars.extend(map);
    let mut toks: Vec<String> = vec!["<pad>".into(), "<eos>".into(), "<bos>".into(), "<unk>".into()];
    for ch in byte_chars {
        toks.push(ch.to_string());
    }
    while toks.len() < vocab {
        toks.push(format!("w{}", toks.len()));
    }
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(layers.len() as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(ff as u32)),
        (k("attention.head_count"), Value::U32(nh as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(10_000.0)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        (k("expert_count"), Value::U32(e as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(fe as u32)),
        (k("leading_dense_block_count"), Value::U32(2)),
        (k("expert_gating_func"), Value::U32(2)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("lfm2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, offset: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let v: Vec<f32> = det_vals(n, seed, scale).into_iter().map(|x| x + offset).collect();
        let bytes = encode_vals(&v, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.5, 0.0);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    for (i, c) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        if c == 'C' {
            add(p("shortconv.in_proj.weight"), GgmlType::BF16, vec![d, 3 * d], 0.25, 0.0);
            add(p("shortconv.conv.weight"), GgmlType::F32, vec![k_conv, d], 0.3, 0.0);
            add(p("shortconv.out_proj.weight"), GgmlType::BF16, vec![d, d], 0.25, 0.0);
        } else {
            add(p("attn_q.weight"), GgmlType::BF16, vec![d, nh * hd], 0.25, 0.0);
            add(p("attn_k.weight"), GgmlType::BF16, vec![d, nkv * hd], 0.25, 0.0);
            add(p("attn_v.weight"), GgmlType::BF16, vec![d, nkv * hd], 0.25, 0.0);
            add(p("attn_output.weight"), GgmlType::BF16, vec![nh * hd, d], 0.25, 0.0);
            add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
            add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        if i < 2 {
            add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, ff], 0.25, 0.0);
            add(p("ffn_up.weight"), GgmlType::BF16, vec![d, ff], 0.25, 0.0);
            add(p("ffn_down.weight"), GgmlType::BF16, vec![ff, d], 0.25, 0.0);
        } else {
            add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, e], 0.6, 0.0);
            add(p("exp_probs_b.bias"), GgmlType::F32, vec![e], 0.15, 0.0);
            add(p("ffn_gate_exps.weight"), expert_ty, vec![d, fe, e], 0.25, 0.0);
            add(p("ffn_up_exps.weight"), expert_ty, vec![d, fe, e], 0.25, 0.0);
            add(p("ffn_down_exps.weight"), expert_ty, vec![fe, d, e], 0.25, 0.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

/// Write a tiny synthetic BF16/Q8_0 Gemma 4 MoE GGUF (3 layers: 2 SWA + 1 Global, even E=4
/// with `down_exps_scale = [0.2, 0.4, 0.6, 0.8]` -> median `0.5 != 1.0`, optional YOCO shared KV).
pub(crate) fn write_synth_gemma4_gguf(path: &Path, expert_ty: GgmlType, shared_kv_layers: u32) {
    let (d, im, h, hd_swa, hd_glo, swa_w, n_layers, vocab) = (32usize, 32usize, 2usize, 16usize, 32usize, 3usize, 4usize, 264usize);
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
        toks.push(format!("g{}", toks.len()));
        tok_types.push(1);
    }
    let arch = "gemma4";
    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-gemma4-s1b".into())),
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
        (k("attention.shared_kv_layers"), Value::U32(shared_kv_layers)),
        (k("embedding_length_per_layer_input"), Value::U32(0)),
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
    let mut seed = 500u64;
    let mut add = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, offset: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let v: Vec<f32> = det_vals(n, seed, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name, ty, dims }, encode_vals(&v, ty)));
    };
    let push = |entries: &mut Vec<(TensorSpec, Vec<u8>)>, name: String, ty: GgmlType, dims: Vec<usize>, vals: Vec<f32>| {
        entries.push((TensorSpec { name, ty, dims }, encode_vals(&vals, ty)));
    };

    add(&mut entries, "token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.35, 0.0);
    add(&mut entries, "output_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    push(&mut entries, "rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], vec![1.0; hd_glo / 2]);

    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(&mut entries, p("attn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.25, 0.0);
        if i < n_layers - shared_kv_layers as usize {
            add(&mut entries, p("attn_k.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            if swa {
                add(&mut entries, p("attn_v.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            }
            add(&mut entries, p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        add(&mut entries, p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.25, 0.0);
        add(&mut entries, p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        add(&mut entries, p("post_attention_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("ffn_gate.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(&mut entries, p("ffn_up.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(&mut entries, p("ffn_down.weight"), GgmlType::BF16, vec![im, d], 0.25, 0.0);
        add(&mut entries, p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        push(&mut entries, p("layer_output_scale.weight"), GgmlType::F32, vec![1], vec![0.9]);
        add(&mut entries, p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.6, 0.0);
        push(&mut entries, p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], vec![1.0; d]);
        add(&mut entries, p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(&mut entries, p("ffn_gate_exps.weight"), expert_ty, vec![d, eff, n_exp], 0.25, 0.0);
        add(&mut entries, p("ffn_up_exps.weight"), expert_ty, vec![d, eff, n_exp], 0.25, 0.0);
        add(&mut entries, p("ffn_down_exps.weight"), expert_ty, vec![eff, d, n_exp], 0.25, 0.0);
        // Non-1.0 even-E scale vector: median([0.2, 0.4, 0.6, 0.8]) == 0.5_f32 (NOT 1.0!).
        push(&mut entries, p("ffn_down_exps.scale"), GgmlType::F32, vec![n_exp], vec![0.8, 0.2, 0.6, 0.4]);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

pub(crate) fn load_exact(path: &Path, dev: Device) -> (LlamaModel, Tokenizer) {
    let g = Gguf::open(path, dev).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    m.matmul_impl = MatmulImpl::Exact;
    (m, tok)
}

#[test]
fn extent_s1b_lfm2_checkpoint_and_prefix_cache_0ulp_parity() {
    let dir = TmpPath::dir("rmx-s1b-lfm2", "ckpt");
    let path = dir.join("lfm2.gguf");
    write_synth_lfm2_gguf(&path, GgmlType::BF16, 2);
    let (mut model, _tok) = load_exact(&path, Device::Cpu);
    let tokens = [2u32, 5, 11, 17, 23, 31];

    let make_open = || -> BTreeMap<usize, OpenLayerParams> {
        let mut ov = BTreeMap::new();
        for l in [2usize, 3usize] {
            ov.insert(
                l,
                OpenLayerParams {
                    layer: l,
                    delta_e: 1,
                    router_w: Array::from_slice(&det_vals(32, 10 + l as u64, 0.3), &[1, 32], Device::Cpu).unwrap(),
                    router_b: Array::from_slice(&[0.5], &[1], Device::Cpu).unwrap(),
                    down_exps_scale: None,
                    exp_probs_b: Some(Array::from_slice(&[0.0], &[1], Device::Cpu).unwrap()),
                    gate: Array::from_slice(&det_vals(32 * 32, 20 + l as u64, 0.2), &[1, 32, 32], Device::Cpu)
                        .unwrap()
                        .try_astype(Dtype::BF16)
                        .unwrap(),
                    up: Array::from_slice(&det_vals(32 * 32, 30 + l as u64, 0.2), &[1, 32, 32], Device::Cpu)
                        .unwrap()
                        .try_astype(Dtype::BF16)
                        .unwrap(),
                    down: Array::from_slice(&det_vals(32 * 32, 40 + l as u64, 0.2), &[1, 32, 32], Device::Cpu)
                        .unwrap()
                        .try_astype(Dtype::BF16)
                        .unwrap(),
                },
            );
        }
        ov
    };

    let eval_with = |m: &mut LlamaModel, ckpt: usize, h_start: Option<(&Array, usize)>| {
        m.checkpoint_every = ckpt;
        let ov = make_open();
        let mut leaves = Vec::new();
        for op in ov.values() {
            op.push_trainable_leaves(&mut leaves);
        }
        let (v, gs) = value_and_grad(
            |p| {
                let mut cur = BTreeMap::new();
                let mut idx = 0;
                for (&l, op) in &ov {
                    cur.insert(
                        l,
                        OpenLayerParams {
                            layer: l,
                            delta_e: 1,
                            router_w: p[idx].clone(),
                            router_b: p[idx + 1].clone(),
                            down_exps_scale: None,
                            exp_probs_b: op.exp_probs_b.clone(),
                            gate: p[idx + 2].clone(),
                            up: p[idx + 3].clone(),
                            down: p[idx + 4].clone(),
                        },
                    );
                    idx += 5;
                }
                let (h, _, _) = forward_with_extent_overlay(m, &tokens, h_start, &cur, &[], false)?;
                h.try_astype(Dtype::F32)?.try_reshape(&[h.size()])?.try_sum(0)
            },
            &leaves,
        )
        .unwrap();
        let mut refs: Vec<&Array> = vec![&v];
        refs.extend(gs.iter());
        rustymetal::eval(&refs).unwrap();
        let loss_bits = bits(&v.to_vec().unwrap());
        let grad_bits: Vec<Vec<u32>> = gs
            .iter()
            .map(|g| bits(&g.try_astype(Dtype::F32).unwrap().to_vec().unwrap()))
            .collect();
        (loss_bits, grad_bits)
    };

    // 1. Uncheckpointed vs checkpointed (`checkpoint_every = 1`): 0-ULP identical loss & gradients.
    let (l0, g0) = eval_with(&mut model, 0, None);
    let (l1, g1) = eval_with(&mut model, 1, None);
    assert_eq!(l0, l1, "LFM2 checkpointed vs uncheckpointed loss mismatch");
    assert_eq!(g0, g1, "LFM2 checkpointed vs uncheckpointed grad mismatch");

    // 2. Full `0..N` vs `0..L_start=2` prefix cache: 0-ULP identical loss & gradients.
    let h_pref = forward_prefix_until(&model, &tokens, 2).unwrap();
    rustymetal::eval(&[&h_pref]).unwrap();
    let (lp, gp) = eval_with(&mut model, 1, Some((&h_pref, 2)));
    assert_eq!(l0, lp, "LFM2 prefix-cache loss mismatch");
    assert_eq!(g0, gp, "LFM2 prefix-cache grad mismatch");
}

fn init_opts(id: &str, layers: Vec<u32>, experts_per_layer: u32, seal_at_docs: u32) -> ExtentInitOptions {
    ExtentInitOptions {
        extent_id: id.into(),
        layers,
        experts_per_layer,
        seal_at_docs,
        anchor_probes: Vec::new(),
        index_card: String::new(),
        no_prefix_cache: false,
        allow_t2_quant_backward: false,
        seed: 0,
    }
}

#[test]
fn extent_s1b_lfm2_full_pipeline_rollback_and_refusals() {
    let dir = TmpPath::dir("rmx-s1b-lfm2", "e2e");
    let model_path = dir.join("lfm2_bf16.gguf");
    write_synth_lfm2_gguf(&model_path, GgmlType::BF16, 2);
    let (mut model, tok) = load_exact(&model_path, Device::Cpu);

    // 1. Init refusals: dense layer 0 refused; top_k >= E_core refused; non-BF16 Core refused.
    let ws_bad = dir.join("bad.extent.open");
    let err_dense = init_extent_workspace(
        &mut model,
        &model_path,
        &tok,
        &ws_bad,
        &init_opts("bad_dense", vec![0, 2], 1, 2),
    )
    .unwrap_err()
    .to_string();
    assert!(err_dense.contains("extent init: layer 0 has no router (refusing extent on a dense block)"), "{err_dense}");

    let model_allk_path = dir.join("lfm2_allk.gguf");
    write_synth_lfm2_gguf(&model_allk_path, GgmlType::BF16, 4);
    let (mut model_allk, tok_allk) = load_exact(&model_allk_path, Device::Cpu);
    let err_allk = init_extent_workspace(
        &mut model_allk,
        &model_allk_path,
        &tok_allk,
        &dir.join("allk.extent.open"),
        &init_opts("allk", vec![2], 1, 2),
    )
    .unwrap_err()
    .to_string();
    assert!(err_allk.contains("extent init: top-k covers every core expert; no non-selected anchor logit"), "{err_allk}");

    let model_q8_path = dir.join("lfm2_q8.gguf");
    write_synth_lfm2_gguf(&model_q8_path, GgmlType::Q8_0, 2);
    let (mut model_q8, tok_q8) = load_exact(&model_q8_path, Device::Cpu);
    let err_q8 = init_extent_workspace(
        &mut model_q8,
        &model_q8_path,
        &tok_q8,
        &dir.join("q8.extent.open"),
        &init_opts("q8_refuse", vec![2], 1, 2),
    )
    .unwrap_err()
    .to_string();
    assert!(err_q8.contains("extent: REFUSED: Slice 1 training requires BF16 Core weights (layer 2 is"), "{err_q8}");

    // 2. Valid LFM2 init (ΔE = 1 on layers [2, 3], seal_at_docs = 2).
    let ws = dir.join("lfm2_ext.extent.open");
    let init_rcpt = init_extent_workspace(
        &mut model,
        &model_path,
        &tok,
        &ws,
        &init_opts("lfm2_ext", vec![2, 3], 1, 2),
    )
    .unwrap();
    assert_eq!(init_rcpt.layers, [2, 3]);
    assert!(init_rcpt.to_json_line().contains("\"exit_code\":0"));

    // 3. Fast-mode refusal on cache-teacher, step, exam (verbatim exit-2 strings).
    model.exec_mode = ExecMode::Fast;
    assert!(
        cache_teacher_doc(&model, &model_path, &tok, &ws, "d1", "w10 w11 w12 w13", None, &[])
            .unwrap_err()
            .to_string()
            .contains("extent cache-teacher requires ExecMode::Exact (T2)")
    );
    assert!(
        run_extent_step(&mut model, &model_path, &tok, &ws, &ExtentStepOptions::default())
            .unwrap_err()
            .to_string()
            .contains("extent step requires ExecMode::Exact (T2)")
    );
    model.exec_mode = ExecMode::Exact;

    // 4. cache-teacher + duplicate doc_sha256 refusal.
    let ct1 = cache_teacher_doc(&model, &model_path, &tok, &ws, "doc1", "w10 w11 w12 w13 w14", None, &[]).unwrap();
    assert_eq!(ct1.top_k, 64);
    let ct_dup = cache_teacher_doc(&model, &model_path, &tok, &ws, "doc1_dup", "w10 w11 w12 w13 w14", None, &[])
        .unwrap_err()
        .to_string();
    assert!(ct_dup.contains("extent: REFUSED: duplicate doc_sha256"), "{ct_dup}");

    // 5. Optimizer swap refusal (verbatim §8.4 string).
    let err_swap = run_extent_step(
        &mut model,
        &model_path,
        &tok,
        &ws,
        &ExtentStepOptions { optimizer_offload_requested: true, ..Default::default() },
    )
    .unwrap_err()
    .to_string();
    assert!(
        err_swap.contains("extent: REFUSED: optimizer state offload/swapping is unsupported (Stream #4 must remain resident)"),
        "{err_swap}"
    );

    // 6. Step 1 (staged: doc_count 1 < seal_at_docs 2 -> exit 10), RMSTREAM v1 created, optim omits exp_probs_b.
    let step1 = run_extent_step(
        &mut model,
        &model_path,
        &tok,
        &ws,
        &ExtentStepOptions {
            epochs: 1,
            lr: 1e-4,
            grad_checkpoint: 1,
            skip_preflight: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(step1.receipt.exit_code, EXIT_STAGED);
    assert_eq!(step1.receipt.generation, 1);
    assert_eq!(step1.receipt.step_seq, 1);
    assert!(!step1.receipt.rolled_back);
    assert!(!ws.join("rollback/pending.json").exists());
    // Verify `optim.gen-1.safetensors` strictly omits off-tape `exp_probs_b` (only 5*2 = 10 trainable leaves).
    let opt_st = SafeTensors::open_with_buffer_limit(ws.join("optim.gen-1.safetensors"), Device::Cpu, 1 << 28).unwrap();
    let opt_names: Vec<&str> = opt_st.names().collect();
    assert!(opt_names.iter().all(|n| !n.contains("exp_probs_b")));
    assert_eq!(opt_names.len(), 1 + 3 * 10); // adamw.step + (p, m, v) * 10 leaves
    // Verify ΔE == 1 keeps `exp_probs_b` pinned at +0.0.
    let st_dir = StagingDir::open_shared(&ws).unwrap();
    let loaded_open = load_open_weights_safetensors(&ws.join(&st_dir.manifest.weights_file), &st_dir.manifest, Device::Cpu).unwrap();
    for op in loaded_open.values() {
        assert_eq!(op.exp_probs_b.as_ref().unwrap().to_vec().unwrap(), vec![0.0]);
    }
    let gen1_sha = st_dir.manifest.weights_sha256.clone();
    drop(st_dir);

    // 7. Exit-30 rollback on guard breach: cache doc2, use aggressive lr so anchor probe routing shifts and breaches `max_kl = 0.0`.
    cache_teacher_doc(&model, &model_path, &tok, &ws, "doc2", "w20 w21 w22 w23 w24", None, &[]).unwrap();
    let rb = run_extent_step(
        &mut model,
        &model_path,
        &tok,
        &ws,
        &ExtentStepOptions {
            epochs: 2,
            lr: 5.0,
            grad_checkpoint: 1,
            skip_preflight: true,
            drift: CoreDriftThresholds {
                max_kl: 0.0,
                ..Default::default()
            },
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rb.receipt.exit_code, EXIT_ROLLED_BACK);
    assert!(rb.receipt.rolled_back);
    assert_eq!(rb.receipt.generation, 1, "generation must remain rolled back to 1");
    assert!(
        rb.rollback_stderr
            .as_deref()
            .unwrap()
            .starts_with("extent: ROLLED BACK step gen-2 -> gen-1 (exit 30): breached [")
    );
    assert!(!ws.join("rollback/pending.json").exists());
    let st_after_rb = StagingDir::open_shared(&ws).unwrap();
    assert_eq!(st_after_rb.manifest.generation, 1);
    assert_eq!(st_after_rb.manifest.weights_sha256, gen1_sha);
    drop(st_after_rb);

    // 8. Exam fail (exit 20) + Exam pass (exit 0), then Seal (`--allow-unexamined` check + `ΔE=1` mount).
    let probes_fail = dir.join("probes_fail.jsonl");
    std::fs::write(&probes_fail, "{\"doc_id\":\"doc1\",\"prompt\":\"w10 w11\",\"expected\":\"IMPOSSIBLE_TOKEN_XYZ\",\"max_tokens\":2}\n").unwrap();
    let pf = parse_exam_probes_jsonl(&probes_fail, 2).unwrap();
    let (ex_fail_rcpt, ex_fail_err) = run_extent_exam(
        &model,
        &tok,
        Some(&ws),
        None,
        &pf,
        DEFAULT_MIN_DOC_RECALL,
        DEFAULT_MIN_EXAM_SCORE,
    )
    .unwrap();
    assert_eq!(ex_fail_rcpt.exit_code, EXIT_EXAM_FAILED);
    assert_eq!(ex_fail_rcpt.failing_doc_ids, vec!["doc1".to_string()]);
    assert!(ex_fail_err.as_deref().unwrap().starts_with("extent exam failed: score "));

    // Seal without passing exam refused unless `--allow-unexamined`.
    let out_gguf = dir.join("lfm2_ext.extent.gguf");
    let err_unex = seal_extent_workspace(&model, &model_path, &tok, &ws, &out_gguf, &ExtentSealOptions::default())
        .unwrap_err()
        .to_string();
    assert!(err_unex.contains("has no passing exam for step_seq 1 (pass --allow-unexamined)"), "{err_unex}");

    // Pass exam with empty-substring expectation (matches any greedy output -> score 1.0 -> exit 0).
    let probes_pass = dir.join("probes_pass.jsonl");
    std::fs::write(&probes_pass, "{\"doc_id\":\"doc1\",\"prompt\":\"w10 w11\",\"expected\":\"\",\"max_tokens\":2}\n").unwrap();
    let pp = parse_exam_probes_jsonl(&probes_pass, 2).unwrap();
    let (ex_pass_rcpt, ex_pass_err) = run_extent_exam(
        &model,
        &tok,
        Some(&ws),
        None,
        &pp,
        DEFAULT_MIN_DOC_RECALL,
        DEFAULT_MIN_EXAM_SCORE,
    )
    .unwrap();
    assert_eq!(ex_pass_rcpt.exit_code, EXIT_OK);
    assert!(ex_pass_err.is_none());

    // Seal with local staging-only imatrix + `--quant bf16` (`ΔE = 1` non-collapsed GGUF!).
    let (seal_rcpt, seal_warns) = seal_extent_workspace(
        &model,
        &model_path,
        &tok,
        &ws,
        &out_gguf,
        &ExtentSealOptions {
            quant: SealQuantPolicy::Fixed(GgmlType::BF16),
            use_imatrix: true,
            allow_unexamined: false,
            target_core_path: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(seal_rcpt.quant, "BF16");
    let _ = seal_warns;
    let inspected = inspect_extent_gguf(&out_gguf).unwrap();
    assert_eq!(inspected.meta.experts_added_per_layer, vec![1, 1]);
    let mut m_mount = load_exact(&model_path, Device::Cpu).0;
    let m_args = ExtentCliArgs { extents: vec![out_gguf], ..Default::default() };
    let mounted = mount_extents_onto_model(&mut m_mount, &model_path, &m_args, 2, None).unwrap();
    assert_eq!(mounted.summary.extents.len(), 1);
    assert_eq!(mounted.summary.extents[0].experts_per_layer, vec![1, 1]);
}

#[test]
fn extent_s1b_gemma4_yoco_guard_down_scale_median_and_seal_quants() {
    let dir = TmpPath::dir("rmx-s1b-g4", "e2e");
    // 1. YOCO boundary refusal when `shared_kv_layers > 0` and `L_start > min_donor`.
    let yoco_path = dir.join("g4_yoco.gguf");
    write_synth_gemma4_gguf(&yoco_path, GgmlType::BF16, 1);
    let (yoco_m, _) = load_exact(&yoco_path, Device::Cpu);
    let y_err = check_gemma4_yoco_boundary(&yoco_m, 2, false).unwrap_err().to_string();
    assert!(
        y_err.contains("extent: REFUSED: Gemma 4 YOCO boundary violation (L_start=2 splits donor layer"),
        "{y_err}"
    );
    check_gemma4_yoco_boundary(&yoco_m, 2, true).unwrap();

    // 2. Non-YOCO Gemma 4 BF16 Core (`down_exps_scale` even-E median == 0.5 != 1.0).
    let g4_path = dir.join("g4_bf16.gguf");
    write_synth_gemma4_gguf(&g4_path, GgmlType::BF16, 0);
    let (mut m, tok) = load_exact(&g4_path, Device::Cpu);
    let ws = dir.join("g4_ext.extent.open");
    init_extent_workspace(
        &mut m,
        &g4_path,
        &tok,
        &ws,
        &init_opts("g4_ext", vec![1, 2], 1, 1),
    )
    .unwrap();
    // Verify `down_exps_scale.extent` initialized to Core even-E median `0.5_f32` (NOT `1.0`).
    let st = StagingDir::open_shared(&ws).unwrap();
    let ov = load_open_weights_safetensors(&ws.join(&st.manifest.weights_file), &st.manifest, Device::Cpu).unwrap();
    for l in [1usize, 2usize] {
        assert_eq!(ov[&l].down_exps_scale.as_ref().unwrap().to_vec().unwrap(), vec![0.5_f32]);
    }
    drop(st);

    // 3. Cache teacher, step with RMSTREAM prefix cache + grad_checkpoint=1 (exit 0: ready), then seal.
    cache_teacher_doc(&m, &g4_path, &tok, &ws, "gdoc1", "g10 g11 g12 g13", None, &[]).unwrap();
    let step = run_extent_step(
        &mut m,
        &g4_path,
        &tok,
        &ws,
        &ExtentStepOptions {
            epochs: 1,
            lr: 1e-4,
            grad_checkpoint: 1,
            skip_preflight: true,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(step.receipt.exit_code, EXIT_OK);
    assert_eq!(step.receipt.status, "ready");

    // NVFP4 refused with verbatim §6 string.
    let nv_err = SealQuantPolicy::parse("nvfp4").unwrap_err().to_string();
    assert!(nv_err.contains("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)"), "{nv_err}");

    // Seal with local imatrix + `--quant q4_0` (uses imatrix -> emits verbatim 0-hits warning when open experts have 0 hits on probes).
    let out_q4 = dir.join("g4_q4.extent.gguf");
    let (rcpt_q4, warns_q4) = seal_extent_workspace(
        &m,
        &g4_path,
        &tok,
        &ws,
        &out_q4,
        &ExtentSealOptions {
            quant: SealQuantPolicy::Fixed(GgmlType::Q4_0),
            use_imatrix: true,
            allow_unexamined: true,
            target_core_path: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rcpt_q4.quant, "Q4_0");
    assert!(
        warns_q4.iter().any(|w| w.contains("extent seal: warning: blk.") && w.contains("0 hits; unit imatrix 1.0")),
        "expected 0-hits imatrix warning, got {warns_q4:?}"
    );

    // Seal with `--quant auto` against a Q8_0 target core matches Q8_0 & roundtrips ΔE=1.
    let g4_q8_core = dir.join("g4_q8_core.gguf");
    write_synth_gemma4_gguf(&g4_q8_core, GgmlType::Q8_0, 0);
    let out_auto = dir.join("g4_auto.extent.gguf");
    let (rcpt_auto, _) = seal_extent_workspace(
        &m,
        &g4_path,
        &tok,
        &ws,
        &out_auto,
        &ExtentSealOptions {
            quant: SealQuantPolicy::Auto,
            use_imatrix: false,
            allow_unexamined: true,
            target_core_path: Some(g4_q8_core.clone()),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(rcpt_auto.quant, "auto");
    let mut m_q8 = load_exact(&g4_q8_core, Device::Cpu).0;
    let q8_args = ExtentCliArgs { extents: vec![out_auto], ..Default::default() };
    let mounted = mount_extents_onto_model(&mut m_q8, &g4_q8_core, &q8_args, 2, None).unwrap();
    assert_eq!(mounted.summary.extents.len(), 1);
    assert_eq!(mounted.summary.extents[0].experts_per_layer, vec![1, 1]);
}
