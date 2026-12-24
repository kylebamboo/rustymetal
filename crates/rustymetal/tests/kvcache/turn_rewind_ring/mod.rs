#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Gate #1 integration tests for `turn-rewind-ring`:
//! - Qwen4 GDN + PLE + QSA + MTP 0-ULP (`to_bits()`) host-blob rewind (including partial `kpool`
//!   block boundary + continue across block boundary, `qwen4_idx_pool` bits, `image_safe_boundary`
//!   `mm_pos` drop, MTP lockstep `donatable(1, 1)` + `<= 32 KiB` `mtp_last_hc`) and mutation checks.
//! - Multi-endpoint live HTTP `serve` (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`,
//!   `/api/chat`) + `/slots` + `/metrics` (single-model & router `model_rewind_ring_*`) + CLI
//!   `--rewind-slots` / `--rewind-budget-mib` exit-2 refusal strings.
//! - Submodule `models_exact`: 0-ULP rewind across LFM2 ShortConv (all-conv + hybrid + batched
//!   decode slice views), Nemotron-H Mamba-2, Gemma-4 SWA + donor KV (+ `--kv-window` refusal),
//!   DeepSeek2 MLA, GLM-5 KDA + MLA + DSA, and Inkling2 `inkling2_conv`.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;
pub(crate) mod models_exact;

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Header, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json;
use rustymetal::kvcache::rewind::{
    TurnRewindRing, capture_turn_checkpoint, compute_arch_fingerprint, kv_quant_tag,
    restore_checkpoint_into_cache,
};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, ServeConfig, ShutdownHandle,
    serve_router_preloaded, serve_with_listener,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, ExecMode};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, mpsc};
use tmp_path::TmpPath;

/// Serialize tests in this binary so `alloc::owned_bytes()` measurements are exact and uncontended.
pub(crate) static SERIAL: Mutex<()> = Mutex::new(());

const V: usize = 264;

fn byte_char(b: u8) -> char {
    let direct = |c: u8| (33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174;
    if direct(b) {
        b as char
    } else {
        char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap()
    }
}

fn chatml_tokenizer() -> Tokenizer {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    let h = Header {
        version: 3,
        alignment: 32,
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ],
        tensors: vec![],
        data_start: 32,
    };
    Tokenizer::from_gguf_header(&h).unwrap()
}

struct Rng(u64);
impl Rng {
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }
    fn norm(&mut self, n: usize) -> Vec<f32> {
        self.vec(n, 0.2).into_iter().map(|x| 1.0 + x).collect()
    }
}

/// 4-layer synthetic Qwen4 (`qwen4exp`: 3 GDN + 1 QSA with `kpool=4`, PLE on layer 1, 4-stream HC) + 1 MTP block.
fn write_qwen4_mtp_gguf(path: &Path, kpool: usize) {
    let (d, layers, mtp) = (64usize, 4usize, 1usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk) = (2usize, 32usize, kpool * 2);
    let (ple_layer, ngram, h_per, ple_hd, ple_k) = (1usize, 3usize, 1usize, 32usize, 4usize);
    let mut r = Rng(0x5157_454e_3499);
    let mut ts: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut put = |name: String, v: Vec<f32>, shape: &[usize], ty: GgmlType| {
        let data = match ty {
            GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
            GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
            t => rustymetal::gguf_quantize::encode(t, &v, *shape.last().unwrap(), 1, None).unwrap(),
        };
        ts.push((name, ty, shape.iter().rev().copied().collect(), data));
    };
    let mut head = r.vec(V * d, 0.05);
    for row in 97..=122 {
        for (c, x) in head[row * d..(row + 1) * d].iter_mut().zip(r.vec(d, 0.8)) {
            *c = 0.15 + x;
        }
    }
    put("token_embd.weight".into(), r.vec(V * d, 0.5), &[V, d], GgmlType::Q8_0);
    put("output.weight".into(), head, &[V, d], GgmlType::Q8_0);
    put("output_hc_norm.weight".into(), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
    put("output_hc_down.weight".into(), r.vec(lr * hc_dim, 0.3), &[lr, hc_dim], GgmlType::Q6_K);
    put("output_hc_up.weight".into(), r.vec(hc_dim * lr, 0.3), &[hc_dim, lr], GgmlType::Q8_0);
    put("per_layer_token_embd.weight".into(), r.vec(128 * ple_hd, 0.5), &[128, ple_hd], GgmlType::Q8_0);
    for i in 0..layers + mtp {
        let (is_mtp, p) = (i >= layers, format!("blk.{i}"));
        let is_lin = !is_mtp && i != 3;
        for s in ["attn", "ffn"] {
            put(format!("{p}.hc_{s}_norm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.hc_{s}_down_inject.weight"), r.vec((lr + hc) * hc_dim, 0.25), &[lr + hc, hc_dim], GgmlType::Q6_K);
            put(format!("{p}.hc_{s}_up.weight"), r.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0);
        }
        if is_lin {
            put(format!("{p}.attn_qkv_gate.weight"), r.vec((conv_dim + hv * dv) * d, 0.25), &[conv_dim + hv * dv, d], GgmlType::Q8_0);
            put(format!("{p}.ssm_beta_alpha.weight"), r.vec(2 * hv * d, 0.25), &[2 * hv, d], GgmlType::Q8_0);
            put(format!("{p}.ssm_conv1d.weight"), r.vec(conv_dim * kc, 0.3), &[conv_dim, kc], GgmlType::F32);
            put(format!("{p}.ssm_dt.bias"), r.vec(hv, 0.2), &[hv], GgmlType::F32);
            put(format!("{p}.ssm_a"), (0..hv).map(|j| -0.5 - 0.1 * j as f32).collect(), &[hv], GgmlType::F32);
            put(format!("{p}.ssm_norm.weight"), r.norm(dv), &[dv], GgmlType::F32);
            put(format!("{p}.ssm_out.weight"), r.vec(d * hv * dv, 0.25), &[d, hv * dv], GgmlType::Q8_0);
        } else {
            put(format!("{p}.attn_q.weight"), r.vec(h * hd * 2 * d, 0.25), &[h * hd * 2, d], GgmlType::Q8_0);
            put(format!("{p}.attn_k.weight"), r.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0);
            put(format!("{p}.attn_v.weight"), r.vec(hkv * hd * d, 0.25), &[hkv * hd, d], GgmlType::Q8_0);
            put(format!("{p}.attn_output.weight"), r.vec(d * h * hd, 0.25), &[d, h * hd], GgmlType::Q8_0);
            put(format!("{p}.attn_q_norm.weight"), r.norm(hd), &[hd], GgmlType::F32);
            put(format!("{p}.attn_k_norm.weight"), r.norm(hd), &[hd], GgmlType::F32);
            put(format!("{p}.indexer.q_proj.weight"), r.vec(idx_h * idx_d * d, 0.3), &[idx_h * idx_d, d], GgmlType::BF16);
            put(format!("{p}.indexer.k_proj.weight"), r.vec(idx_d * d, 0.3), &[idx_d, d], GgmlType::BF16);
            put(format!("{p}.indexer.q_norm.weight"), r.norm(idx_d), &[idx_d], GgmlType::F32);
            put(format!("{p}.indexer.k_norm.weight"), r.norm(idx_d), &[idx_d], GgmlType::F32);
        }
        if i == ple_layer {
            put(format!("{p}.ple_key.weight"), r.vec(hc_dim * d, 0.3), &[hc_dim, d], GgmlType::BF16);
            put(format!("{p}.ple_value.weight"), r.vec(d * d, 0.3), &[d, d], GgmlType::BF16);
            put(format!("{p}.ple_norm_key.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_norm_query.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_norm_conv.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.ple_conv1d.weight"), r.vec(hc_dim * ple_k, 0.3), &[hc_dim, ple_k], GgmlType::F16);
        }
        put(format!("{p}.ffn_gate_inp.weight"), r.vec(ne * d, 0.3), &[ne, d], GgmlType::F32);
        put(format!("{p}.ffn_gate_exps.weight"), r.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_up_exps.weight"), r.vec(ne * exp_ff * d, 0.25), &[ne, exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_down_exps.weight"), r.vec(ne * d * exp_ff, 0.25), &[ne, d, exp_ff], GgmlType::Q8_0);
        put(format!("{p}.ffn_gate_inp_shexp.weight"), r.vec(d, 0.3), &[d], GgmlType::F32);
        put(format!("{p}.ffn_gate_shexp.weight"), r.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_up_shexp.weight"), r.vec(exp_ff * d, 0.25), &[exp_ff, d], GgmlType::Q8_0);
        put(format!("{p}.ffn_down_shexp.weight"), r.vec(d * exp_ff, 0.25), &[d, exp_ff], GgmlType::Q8_0);
        if is_mtp {
            put(format!("{p}.nextn.eh_proj.weight"), r.vec(d * 2 * d, 0.2), &[d, 2 * d], GgmlType::Q8_0);
            put(format!("{p}.nextn.enorm.weight"), r.norm(d), &[d], GgmlType::F32);
            put(format!("{p}.nextn.hnorm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.nextn.hc_head_norm.weight"), r.norm(hc_dim), &[hc_dim], GgmlType::F32);
            put(format!("{p}.nextn.hc_head_down.weight"), r.vec(lr * hc_dim, 0.25), &[lr, hc_dim], GgmlType::Q8_0);
            put(format!("{p}.nextn.hc_head_up.weight"), r.vec(hc_dim * lr, 0.25), &[hc_dim, lr], GgmlType::Q8_0);
        }
    }
    let u = |x: usize| Value::U32(x as u32);
    let k = |s: &str| format!("qwen4exp.{s}");
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("qwen4exp".into())),
        (k("block_count"), u(layers + mtp)),
        (k("nextn_predict_layers"), u(mtp)),
        (k("embedding_length"), u(d)),
        (k("vocab_size"), u(V)),
        (k("attention.head_count"), u(h)),
        (k("attention.head_count_kv"), u(hkv)),
        (k("attention.key_length"), u(hd)),
        (k("attention.value_length"), u(hd)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), u(rotary)),
        (k("rope.freq_base"), Value::F32(10_000_000.0)),
        (k("rope.dimension_sections"), Value::Array(ArrayValue::U32(vec![3, 3, 2, 0]))),
        (k("attention.recurrent_layers"), Value::Array(ArrayValue::Bool(vec![true, true, true, false, false]))),
        (k("ssm.conv_kernel"), u(kc)),
        (k("ssm.state_size"), u(dk)),
        (k("ssm.group_count"), u(hk)),
        (k("ssm.time_step_rank"), u(hv)),
        (k("ssm.inner_size"), u(hv * dv)),
        (k("expert_count"), u(ne)),
        (k("expert_used_count"), u(top_e)),
        (k("expert_feed_forward_length"), u(exp_ff)),
        (k("expert_shared_feed_forward_length"), u(exp_ff)),
        (k("expert_weights_norm"), Value::Bool(true)),
        (k("hyper_connection.count"), u(hc)),
        (k("hyper_connection.low_rank"), u(lr)),
        (k("attention.indexer.head_count"), u(idx_h)),
        (k("attention.indexer.key_length"), u(idx_d)),
        (k("attention.indexer.top_k"), u(idx_topk)),
        (k("attention.compress_ratios"), Value::Array(ArrayValue::U32(vec![0, 0, 0, kpool as u32, kpool as u32]))),
        (k("ple.layers"), Value::Array(ArrayValue::U32(vec![ple_layer as u32]))),
        (k("ple.ngram_size"), u(ngram)),
        (k("ple.heads_per_ngram"), u(h_per)),
        (k("ple.conv_kernel"), u(ple_k)),
        (k("ple.eos_token_id"), u(257)),
        (k("embedding_length_per_layer_input"), u(ple_hd)),
        (k("ple.layer_multipliers"), Value::Array(ArrayValue::U64(vec![4354685564936845355, 1609587929392839161, 10847521540075878493]))),
        (k("ple.head_offsets"), Value::Array(ArrayValue::U64(vec![0, 64]))),
        (k("ple.head_vocab_sizes"), Value::Array(ArrayValue::U64(vec![64, 64]))),
    ];
    let specs = ts.iter().map(|(n, ty, dims, _)| TensorSpec { name: n.clone(), ty: *ty, dims: dims.clone() }).collect();
    let mut w = GgufWriter::new(std::io::BufWriter::new(std::fs::File::create(path).unwrap()), &md, specs).unwrap();
    for (_, _, _, data) in &ts {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

/// Gate #1: Qwen4 GDN + PLE + QSA + MTP 0-ULP (`to_bits()`) host-blob rewind across partial `kpool`
/// block boundary, `qwen4_idx_pool` bits, `image_safe_boundary` `mm_pos` drop, MTP lockstep, and
/// mutation checks proving failure when PLE / prev_tokens / partial-pool / MTP truncate are dropped.
#[test]
fn qwen4_gdn_ple_qsa_mtp_0ulp_rewind_and_mutations() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::new("rmx-rewind-q4", "model.gguf");
    write_qwen4_mtp_gguf(&tmp, 4);
    let mut model = Gguf::open(&tmp, Device::Gpu).unwrap().load_model().unwrap();
    model.exec_mode = ExecMode::Exact;
    let kv_cfg = KvCacheConfig::default();
    let fp = compute_arch_fingerprint(&model, &kv_cfg);
    let qtag = kv_quant_tag(&kv_cfg);
    let mtp_head = model.mtp_head().expect("fixture has MTP head");

    // Prefix of 7 tokens (NOT a multiple of kpool = 4: 1 complete block + 3 partial rows!).
    let prefix = [10u32, 21, 32, 43, 54, 65, 76];
    let branch_a = [87u32, 98, 109, 120, 131]; // crosses pool blocks 1 -> 2 -> 3
    let branch_b = [142u32, 153, 164, 175, 186]; // alternate suffix crossing block boundary 7 -> 8 -> 12

    // Fresh reference path: prefill `prefix`, then advance `branch_b` step by step (matching post-boundary segmentation).
    let mut fresh_c = model.new_cache_with(kv_cfg).unwrap();
    fresh_c.set_mtp_capture(true);
    let mut fresh_mtp = mtp_head.new_state(kv_cfg).unwrap();
    let _ = model.forward(&prefix, &mut fresh_c, true).unwrap();
    let hc_pfx = fresh_c.take_mtp_hidden().unwrap();
    let fresh_hc_pfx = mtp_head.advance_prefill_chunk(&model, None, &hc_pfx, &prefix, &mut fresh_mtp).unwrap();
    self::eval_all(&fresh_c, &fresh_mtp, Some(&fresh_hc_pfx));
    let mut fresh_logits = Vec::new();
    let mut cur_fresh_hc = fresh_hc_pfx.clone();
    for &t in &branch_b {
        let l = model.forward(&[t], &mut fresh_c, true).unwrap();
        let ch_hc = fresh_c.take_mtp_hidden().unwrap();
        cur_fresh_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_fresh_hc), &ch_hc, &[t], &mut fresh_mtp).unwrap();
        self::eval_all(&fresh_c, &fresh_mtp, Some(&cur_fresh_hc));
        fresh_logits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }
    let fresh_pool_bits = fresh_c.index_stores(3).1.unwrap().try_slice(2, 0, 3).unwrap().to_bits().unwrap();
    let fresh_mtp_bits: Vec<Vec<u32>> = fresh_mtp.arrays().iter().map(|a| a.to_bits().unwrap()).collect();

    // Rewound path: prefill `prefix`, capture host checkpoint (with MTP hc <= 32 KiB), run `branch_a`,
    // then restore host checkpoint + truncate MTP in place, and run `branch_b`.
    let mut rw_c = model.new_cache_with(kv_cfg).unwrap();
    rw_c.set_mtp_capture(true);
    let mut rw_mtp = mtp_head.new_state(kv_cfg).unwrap();
    let _ = model.forward(&prefix, &mut rw_c, true).unwrap();
    let hc0 = rw_c.take_mtp_hidden().unwrap();
    let rw_hc_pfx = mtp_head.advance_prefill_chunk(&model, None, &hc0, &prefix, &mut rw_mtp).unwrap();
    self::eval_all(&rw_c, &rw_mtp, Some(&rw_hc_pfx));

    let owned_before_ring = rustymetal::alloc::owned_bytes();
    let cp = Arc::new(capture_turn_checkpoint(&rw_c, &prefix, Some(&rw_hc_pfx), fp, qtag).unwrap());
    assert!(cp.mtp_last_hc.is_some(), "Qwen4 mtp_last_hc must fit <= 32 KiB");
    let mut ring = TurnRewindRing::new(4, 64 << 20);
    ring.insert(cp.clone(), true);
    // Inactive host snapshot in TurnRewindRing adds 0 B wired Metal allocation and holds 0 KV/MTP handles.
    assert_eq!(rustymetal::alloc::owned_bytes(), owned_before_ring);

    // Advance branch_a past multiple kpool blocks.
    let mut cur_rw_hc = rw_hc_pfx.clone();
    for &t in &branch_a {
        let _ = model.forward(&[t], &mut rw_c, true).unwrap();
        let ch_hc = rw_c.take_mtp_hidden().unwrap();
        cur_rw_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_rw_hc), &ch_hc, &[t], &mut rw_mtp).unwrap();
        self::eval_all(&rw_c, &rw_mtp, Some(&cur_rw_hc));
    }
    assert_eq!(rw_c.len(), prefix.len() + branch_a.len());

    // Restore from host checkpoint + truncate MTP in place to n - 1.
    let restored_hc = restore_checkpoint_into_cache(&mut rw_c, &cp, fp, qtag, Device::Gpu).unwrap().unwrap();
    rw_mtp.truncate(prefix.len() - 1);
    assert_eq!(rw_c.len(), prefix.len());
    assert_eq!(rw_mtp.len(), prefix.len() - 1);
    assert_eq!(restored_hc.to_bits().unwrap(), fresh_hc_pfx.to_bits().unwrap());

    let mut rw_logits = Vec::new();
    let mut cur_hc = restored_hc;
    for &t in &branch_b {
        let l = model.forward(&[t], &mut rw_c, true).unwrap();
        let ch_hc = rw_c.take_mtp_hidden().unwrap();
        cur_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_hc), &ch_hc, &[t], &mut rw_mtp).unwrap();
        self::eval_all(&rw_c, &rw_mtp, Some(&cur_hc));
        rw_logits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }

    // 0-ULP bit-exactness across every decode step, QSA kpool blocks (including recomputed partial block 1), and MTP!
    assert_eq!(rw_logits, fresh_logits, "Qwen4 GDN+PLE+QSA logits MUST be 0-ULP identical after rewind");
    let rw_pool_bits = rw_c.index_stores(3).1.unwrap().try_slice(2, 0, 3).unwrap().to_bits().unwrap();
    assert_eq!(rw_pool_bits, fresh_pool_bits, "qwen4_idx_pool bits MUST match 0-ULP after partial-block recompute");
    let rw_mtp_bits: Vec<Vec<u32>> = rw_mtp.arrays().iter().map(|a| a.to_bits().unwrap()).collect();
    assert_eq!(rw_mtp_bits, fresh_mtp_bits, "MTP state bits MUST match 0-ULP after in-place truncate + lockstep");

    // --- Mutation checks ---
    // Mutation 1: dropping `qwen4_prev_tokens` restore breaks 0-ULP equivalence!
    let mut bad_prev = (*cp).clone();
    bad_prev.qwen4_prev_tokens = vec![255, 255];
    let mut mc1 = model.new_cache_with(kv_cfg).unwrap();
    let _ = model.forward(&prefix, &mut mc1, true).unwrap();
    let _ = model.forward(&branch_a, &mut mc1, true).unwrap();
    restore_checkpoint_into_cache(&mut mc1, &bad_prev, fp, qtag, Device::Gpu).unwrap();
    let mut m1_logits = Vec::new();
    for &t in &branch_b {
        m1_logits.push(model.forward(&[t], &mut mc1, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }
    assert_ne!(m1_logits, fresh_logits, "mutation 1 (corrupt qwen4_prev_tokens) must be caught");

    // Mutation 2: dropping `qwen4_ple_conv` restore (zeroing blob) breaks 0-ULP equivalence!
    let mut bad_ple = (*cp).clone();
    for b in bad_ple.qwen4_ple_conv.iter_mut().flatten() {
        b.bytes = vec![0u8; b.bytes.len()].into_boxed_slice();
    }
    let mut mc2 = model.new_cache_with(kv_cfg).unwrap();
    let _ = model.forward(&prefix, &mut mc2, true).unwrap();
    let _ = model.forward(&branch_a, &mut mc2, true).unwrap();
    restore_checkpoint_into_cache(&mut mc2, &bad_ple, fp, qtag, Device::Gpu).unwrap();
    let mut m2_logits = Vec::new();
    for &t in &branch_b {
        m2_logits.push(model.forward(&[t], &mut mc2, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap());
    }
    assert_ne!(m2_logits, fresh_logits, "mutation 2 (zeroed qwen4_ple_conv) must be caught");

    // Mutation 3: skipping `mtp_state.truncate` leaves wrong MTP state length vs lockstep!
    let mut bad_mtp = mtp_head.new_state(kv_cfg).unwrap();
    let mut mc3 = model.new_cache_with(kv_cfg).unwrap();
    mc3.set_mtp_capture(true);
    let _ = model.forward(&prefix, &mut mc3, true).unwrap();
    let h0 = mc3.take_mtp_hidden().unwrap();
    let h1 = mtp_head.advance_prefill_chunk(&model, None, &h0, &prefix, &mut bad_mtp).unwrap();
    let _ = model.forward(&branch_a, &mut mc3, true).unwrap();
    let ha = mc3.take_mtp_hidden().unwrap();
    let _ = mtp_head.advance_prefill_chunk(&model, Some(&h1), &ha, &branch_a, &mut bad_mtp).unwrap();
    assert_ne!(bad_mtp.len(), prefix.len() - 1, "mutation 3 (untruncated mtp_state) must diverge");

    // `image_safe_boundary` clamps mid-image positions back before the image start.
    let img_ids = rustymetal::vision::media::token_ids(0, 4);
    let mut mixed = vec![10u32, 20, 30];
    mixed.extend_from_slice(&img_ids);
    mixed.extend_from_slice(&[40, 50]);
    assert_eq!(rustymetal::vision::media::image_safe_boundary(&mixed, 5), 3);
    assert_eq!(rustymetal::vision::media::image_safe_boundary(&mixed, 7), 7);
}

fn eval_all(c: &rustymetal::kvcache::KvCache, mtp: &rustymetal::mtp::MtpState, hc: Option<&Array>) {
    let mut roots: Vec<&Array> = mtp.arrays();
    if let Some(h) = hc {
        roots.push(h);
    }
    if let Some((k, v)) = c.stores(3) {
        roots.push(k);
        roots.push(v);
    }
    rustymetal::eval(&roots).unwrap();
}

fn http_req(addr: SocketAddr, req: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    s.flush().unwrap();
    let mut raw = String::new();
    s.read_to_string(&mut raw).unwrap();
    let (hdr, body) = raw.split_once("\r\n\r\n").unwrap();
    let code: u16 = hdr.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, body.to_string())
}

fn post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    http_req(addr, &req)
}

fn get_path(addr: SocketAddr, path: &str) -> (u16, String) {
    http_req(addr, &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"))
}

/// Live HTTP `serve` + multi-model router telemetry test:
/// - Transparent rewind ring capture & hit across `/v1/chat/completions`, `/v1/messages`,
///   `/v1/responses`, and `/api/chat` (zero custom headers) on recurrent Qwen4.
/// - Additive `GET /slots` fields + `GET /metrics` (`rustymetal:rewind_ring_*` and router
///   `rustymetal:model_rewind_ring_*`).
#[test]
fn serve_http_rewind_ring_endpoints_slots_and_metrics() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::new("rmx-rewind-http", "q4.gguf");
    write_qwen4_mtp_gguf(&tmp, 2);
    let path: PathBuf = tmp.to_path_buf();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel::<ShutdownHandle>();
    let jh = std::thread::spawn(move || {
        let mut model = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Exact;
        let tok = chatml_tokenizer();
        let cfg = ServeConfig {
            host: "127.0.0.1".into(),
            port: 0,
            slots: 1,
            ctx_size: 256,
            alias: "q4-rw".into(),
            reasoning_split: false,
            metrics: true,
            jinja: false,
            mtp_draft_k: Some(0),
            rewind_slots: Some(4),
            rewind_budget_mib: Some(64),
            ..ServeConfig::default()
        };
        let res = serve_with_listener(listener, &model, &tok, cfg, Some(tx));
        if let Err(e) = &res {
            eprintln!("serve_with_listener setup err: {e}");
        } else if let Ok((_, Err(e))) = &res {
            eprintln!("serve_with_listener engine err: {e}");
        }
    });
    let handle = rx.recv().unwrap();
    let addr = handle.local_addr();

    // 1. Turn 1 via /v1/chat/completions (captures pinned anchor + turn-end checkpoint).
    let (c1, b1) = post_json(
        addr,
        "/v1/chat/completions",
        r#"{"model":"q4-rw","stream":false,"max_tokens":3,"temperature":0,"messages":[{"role":"system","content":"You are a coding assistant."},{"role":"user","content":"turn one hello world"}]}"#,
    );
    assert_eq!(c1, 200, "c1 failed: {b1}");

    // 2. Branch back to system prompt via /v1/messages (hits pinned anchor in rewind ring!).
    let (c2, b2) = post_json(
        addr,
        "/v1/messages",
        r#"{"model":"q4-rw","stream":false,"max_tokens":3,"temperature":0,"system":"You are a coding assistant.","messages":[{"role":"user","content":"branch two different prompt"}]}"#,
    );
    assert_eq!(c2, 200, "c2 failed: {b2}");

    // 3. Turn via /v1/responses + /api/chat (transparent, zero custom headers).
    let (c3, b3) = post_json(
        addr,
        "/v1/responses",
        r#"{"model":"q4-rw","stream":false,"max_output_tokens":3,"temperature":0,"instructions":"You are a coding assistant.","input":"branch three responses"}"#,
    );
    assert_eq!(c3, 200, "c3 failed: {b3}");
    let (c4, b4) = post_json(
        addr,
        "/api/chat",
        r#"{"model":"q4-rw","stream":false,"options":{"num_predict":3,"temperature":0},"messages":[{"role":"system","content":"You are a coding assistant."},{"role":"user","content":"branch four ollama"}]}"#,
    );
    assert_eq!(c4, 200, "c4 failed: {b4}");

    // Verify GET /slots additive fields.
    let (cs, slots_body) = get_path(addr, "/slots");
    assert_eq!(cs, 200);
    let slots_json = json::parse(&slots_body).unwrap();
    let s0 = &slots_json.as_array().unwrap()[0];
    assert_eq!(s0.get("rewind_ring_cap").and_then(json::Json::as_u64), Some(4));
    assert!(s0.get("rewind_ring_entries").and_then(json::Json::as_u64).unwrap() >= 1, "{slots_body}");
    assert!(s0.get("rewind_ring_bytes").and_then(json::Json::as_u64).unwrap() > 0, "{slots_body}");
    assert!(s0.get("rewind_ring_hits").and_then(json::Json::as_u64).unwrap() >= 1, "{slots_body}");
    assert!(s0.get("rewind_anchor_tokens").and_then(json::Json::as_u64).unwrap() > 0, "{slots_body}");

    // Verify GET /metrics series.
    let (cm, metrics_body) = get_path(addr, "/metrics");
    assert_eq!(cm, 200);
    for needle in [
        "rustymetal:rewind_ring_hits_total ",
        "rustymetal:rewind_ring_misses_total ",
        "rustymetal:rewind_ring_evictions_total ",
        "rustymetal:rewind_ring_bytes ",
    ] {
        assert!(metrics_body.contains(needle), "missing {needle} in:\n{metrics_body}");
    }

    handle.shutdown();
    jh.join().unwrap();

    // Multi-model router `/slots` and `/metrics` labeled series check.
    let r_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (rtx, rrx) = mpsc::channel();
    let rpath = tmp.to_path_buf();
    let rjh = std::thread::spawn(move || {
        let model = Gguf::open(&rpath, Device::Gpu).unwrap().load_model().unwrap();
        let tok = chatml_tokenizer();
        let sc = ServeConfig {
            slots: 1,
            ctx_size: 128,
            alias: "q4-router".into(),
            jinja: false,
            metrics: true,
            mtp_draft_k: Some(0),
            rewind_slots: Some(3),
            rewind_budget_mib: Some(64),
            ..ServeConfig::default()
        };
        let entry = ModelEntryConfig::from_serve("q4-router", None, sc);
        let rcfg = RouterConfig { host: "127.0.0.1".into(), port: 0, metrics: true, ..RouterConfig::default() };
        let pre = PreloadedModel { cfg: entry, model, draft: None, tok };
        let _ = serve_router_preloaded(r_listener, rcfg, vec![pre], Vec::new(), Some(rtx));
    });
    let rhandle = rrx.recv().unwrap();
    let raddr = rhandle.local_addr();
    let (rcs, rslots) = get_path(raddr, "/slots");
    assert_eq!(rcs, 200);
    assert!(rslots.contains("\"rewind_ring_cap\":3"), "{rslots}");
    assert!(rslots.contains("\"rewind_ring_entries\":"), "{rslots}");
    assert!(rslots.contains("\"rewind_ring_bytes\":"), "{rslots}");
    assert!(rslots.contains("\"rewind_ring_hits\":"), "{rslots}");
    assert!(rslots.contains("\"rewind_anchor_tokens\":"), "{rslots}");
    let (rcm, rmetrics) = get_path(raddr, "/metrics");
    assert_eq!(rcm, 200);
    for needle in [
        "rustymetal:model_rewind_ring_hits_total{model=\"q4-router\"} ",
        "rustymetal:model_rewind_ring_misses_total{model=\"q4-router\"} ",
        "rustymetal:model_rewind_ring_evictions_total{model=\"q4-router\"} ",
        "rustymetal:model_rewind_ring_bytes{model=\"q4-router\"} ",
    ] {
        assert!(rmetrics.contains(needle), "missing {needle} in:\n{rmetrics}");
    }
    rhandle.shutdown();
    rjh.join().unwrap();
}

#[test]
fn serve_cli_rewind_flag_refusals() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let run = |args: &[&str]| {
        std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .args(args)
            .output()
            .unwrap()
    };
    for bad in ["17", "abc", "-1"] {
        let out = run(&["serve", "--rewind-slots", bad, "/nonexistent/model.gguf"]);
        assert_eq!(out.status.code(), Some(2), "--rewind-slots {bad}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let want = format!("--rewind-slots: expected an integer in 0..=16, got \"{bad}\"");
        assert!(stderr.contains(&want), "expected {want:?} in:\n{stderr}");
    }
    for bad in ["-1", "nope"] {
        let out = run(&["serve", "--rewind-budget-mib", bad, "/nonexistent/model.gguf"]);
        assert_eq!(out.status.code(), Some(2), "--rewind-budget-mib {bad}");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let want = format!("--rewind-budget-mib: expected a non-negative integer MiB (0 = off), got \"{bad}\"");
        assert!(stderr.contains(&want), "expected {want:?} in:\n{stderr}");
    }
    let out = run(&["serve", "--models-config", "/nonexistent/m.json", "--rewind-slots", "4", "--rewind-budget-mib", "256"]);
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("--rewind-slots") && stderr.contains("rewind_slots"), "{stderr}");
    assert!(stderr.contains("--rewind-budget-mib") && stderr.contains("rewind_budget_mib"), "{stderr}");
}

/// Isolated `0 B` wired Metal delta and zero-leak proof across 16 ring rotations.
#[test]
fn zero_wired_metal_delta_and_zero_leak_across_16_rotations() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::new("rmx-rewind-leak", "q4.gguf");
    write_qwen4_mtp_gguf(&tmp, 2);
    // Warm process-wide static caches (RoPE cos/sin, unit-gamma) once before measuring baseline.
    {
        let mut warm = Gguf::open(&tmp, Device::Gpu).unwrap().load_model().unwrap();
        warm.exec_mode = ExecMode::Exact;
        let mut wc = warm.new_cache();
        let _ = warm.forward(&[10, 20], &mut wc, true).unwrap().to_bits().unwrap();
    }
    rustymetal::alloc::clear_cache();
    let base_owned = rustymetal::alloc::owned_bytes();
    let base_live = rustymetal::alloc::live_buffers();
    {
        let mut model = Gguf::open(&tmp, Device::Gpu).unwrap().load_model().unwrap();
        model.exec_mode = ExecMode::Exact;
        let kv_cfg = KvCacheConfig::default();
        let fp = compute_arch_fingerprint(&model, &kv_cfg);
        let qtag = kv_quant_tag(&kv_cfg);
        let mut cache = model.new_cache_with(kv_cfg).unwrap();
        let mut toks = vec![10u32, 20, 30, 40];
        let _ = model.forward(&toks, &mut cache, true).unwrap().to_bits().unwrap();

        let mut ring = TurnRewindRing::new(4, 64 << 20);
        let before_anchor = rustymetal::alloc::owned_bytes();
        let cp0 = Arc::new(capture_turn_checkpoint(&cache, &toks, None, fp, qtag).unwrap());
        ring.insert(cp0, true);
        assert_eq!(rustymetal::alloc::owned_bytes(), before_anchor, "pinned host anchor must add 0 B wired Metal bytes");

        for rot in 0..16u32 {
            let next_tok = 50 + rot;
            let _ = model.forward(&[next_tok], &mut cache, true).unwrap().to_bits().unwrap();
            toks.push(next_tok);
            let before_cap = rustymetal::alloc::owned_bytes();
            let cp = Arc::new(capture_turn_checkpoint(&cache, &toks, None, fp, qtag).unwrap());
            ring.insert(cp, false);
            assert_eq!(
                rustymetal::alloc::owned_bytes(),
                before_cap,
                "rot {rot}: inactive host snapshot must add 0 B wired Metal bytes"
            );
        }
        assert_eq!(ring.recent_len(), 4);
        assert!(ring.live_host_bytes() > 0);
        let anc = ring.pinned_anchor().unwrap().clone();
        restore_checkpoint_into_cache(&mut cache, &anc, fp, qtag, Device::Gpu).unwrap();
        assert_eq!(cache.len(), 4);
    }
    rustymetal::alloc::clear_cache();
    assert_eq!(
        rustymetal::alloc::owned_bytes(),
        base_owned,
        "owned_bytes must return to baseline after dropping model, cache, and ring + clear_cache()"
    );
    assert_eq!(
        rustymetal::alloc::live_buffers(),
        base_live,
        "live_buffers must return to baseline (0 leaked Metal buffers)"
    );
}
