#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Synthetic GGUF and SafeTensors fixture builders for `mla_and_kda_spine`.

use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::{Array, safetensors};
use std::path::Path;

fn f32_bytes(xs: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

fn rand_f32(r: &mut Rng, n: usize, scale: f32, center: f32) -> Vec<f32> {
    (0..n).map(|_| center + r.uniform(-scale, scale)).collect()
}

fn push_f32_tensor(
    specs: &mut Vec<TensorSpec>,
    blobs: &mut Vec<Vec<u8>>,
    r: &mut Rng,
    name: String,
    shape: &[usize],
    scale: f32,
    center: f32,
) {
    let n: usize = shape.iter().product();
    let mut dims = shape.to_vec();
    dims.reverse();
    specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    blobs.push(f32_bytes(&rand_f32(r, n, scale, center)));
}

fn write_gguf(md: &[(String, Value)], specs: Vec<TensorSpec>, blobs: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut w = GgufWriter::new(&mut out, md, specs).unwrap();
    for b in blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
    out
}

pub(crate) fn exact_logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let mut cache = m.new_cache();
    m.forward(toks, &mut cache, false).unwrap().to_bits().unwrap()
}

pub(crate) fn lin_bits(l: &Linear) -> Vec<u32> {
    match l {
        Linear::Dense { w, .. } => w.to_bits().unwrap(),
        _ => panic!("expected Linear::Dense"),
    }
}

pub(crate) fn lin_mapped(l: &Linear) -> bool {
    match l {
        Linear::Dense { w, .. } => w.is_mapped_weight(),
        _ => panic!("expected Linear::Dense"),
    }
}

pub(crate) fn ffn_down_bits(f: &FeedForward) -> Vec<u32> {
    match f {
        FeedForward::Dense(m) => lin_bits(&m.down),
        FeedForward::Moe(m) => lin_bits(&m.shared.as_ref().unwrap().mlp.down),
    }
}

pub(crate) fn moe_exps_bits(f: &FeedForward) -> Vec<u32> {
    match f {
        FeedForward::Moe(m) => match &m.down {
            Experts::Dense { w } => w.to_bits().unwrap(),
            _ => panic!("expected Experts::Dense"),
        },
        _ => panic!("expected FeedForward::Moe"),
    }
}

fn poison_first_blob_row(blobs: &mut [Vec<u8>], d: usize, poison: Option<(usize, f32)>) {
    if let Some((tok, val)) = poison {
        let bytes = val.to_le_bytes();
        let row = &mut blobs[0][tok * d * 4..(tok + 1) * d * 4];
        for chunk in row.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&bytes);
        }
    }
}

pub(crate) fn build_deepseek2_gguf(seed: u64) -> Vec<u8> {
    build_deepseek2_gguf_with_poison(seed, None)
}

pub(crate) fn build_deepseek2_gguf_with_poison(seed: u64, poison_embed: Option<(usize, f32)>) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let (vocab, d, h) = (48usize, 32usize, 4usize);
    let (d_c, d_nope, d_r, d_v, q_rank) = (16usize, 8usize, 8usize, 8usize, 16usize);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (48usize, 4usize, 2usize, 24usize, 24usize);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("deepseek2".into())),
        ("deepseek2.block_count".into(), Value::U32(3)), // 2 trunk + 1 MTP
        ("deepseek2.nextn_predict_layers".into(), Value::U32(1)),
        ("deepseek2.embedding_length".into(), Value::U32(d as u32)),
        ("deepseek2.attention.head_count".into(), Value::U32(h as u32)),
        ("deepseek2.attention.head_count_kv".into(), Value::U32(1)),
        ("deepseek2.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
        ("deepseek2.attention.value_length".into(), Value::U32(d_v as u32)),
        ("deepseek2.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("deepseek2.attention.q_lora_rank".into(), Value::U32(q_rank as u32)),
        ("deepseek2.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("deepseek2.rope.freq_base".into(), Value::F32(10000.0)),
        ("deepseek2.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("deepseek2.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("deepseek2.expert_count".into(), Value::U32(e as u32)),
        ("deepseek2.expert_used_count".into(), Value::U32(k_used as u32)),
        ("deepseek2.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("deepseek2.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("deepseek2.expert_weights_norm".into(), Value::Bool(true)),
        ("deepseek2.expert_gating_func".into(), Value::U32(2)),
        ("deepseek2.expert_weights_scale".into(), Value::F32(1.5)),
        ("deepseek2.expert_group_count".into(), Value::U32(2)),
        ("deepseek2.expert_group_used_count".into(), Value::U32(1)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    poison_first_blob_row(&mut blobs, d, poison_embed);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output.weight".into(), &[vocab, d], 0.2, 0.0);
    for (i, use_moe) in [(0usize, false), (1, true), (2, true)] {
        let p = format!("blk.{i}");
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        if use_moe {
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.2, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
        } else {
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.15, 0.0);
        }
    }
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.2.nextn.enorm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.2.nextn.hnorm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.2.nextn.eh_proj.weight".into(), &[d, 2 * d], 0.1, 0.0);
    write_gguf(&md, specs, &blobs)
}

pub(crate) fn build_glm5next_gguf(seed: u64, kda_out_name: &str) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let (vocab, d, h) = (48usize, 32usize, 4usize);
    let (d_c, d_nope, d_r, d_v, q_rank) = (16usize, 8usize, 8usize, 8usize, 16usize);
    let (hk, hv, dk, dv, conv_k, f_rank, g_rank) = (2usize, 4usize, 16usize, 8usize, 4usize, 8usize, 8usize);
    let (idx_h, idx_d, idx_topk, idx_kpool) = (2usize, 16usize, 4usize, 2usize);
    let (hc_mult, n_layers) = (4usize, 4usize);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (48usize, 4usize, 2usize, 24usize, 24usize);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("glm5next".into())),
        ("glm5next.block_count".into(), Value::U32(n_layers as u32)),
        ("glm5next.embedding_length".into(), Value::U32(d as u32)),
        ("glm5next.attention.head_count".into(), Value::U32(h as u32)),
        ("glm5next.attention.head_count_kv".into(), Value::U32(1)),
        ("glm5next.attention.key_length".into(), Value::U32((d_nope + d_r) as u32)),
        ("glm5next.attention.value_length".into(), Value::U32(d_v as u32)),
        ("glm5next.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("glm5next.attention.q_lora_rank".into(), Value::U32(q_rank as u32)),
        ("glm5next.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("glm5next.rope.freq_base".into(), Value::F32(10000.0)),
        ("glm5next.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("glm5next.full_attention_interval".into(), Value::U32(4)),
        ("glm5next.hc_mult".into(), Value::U32(hc_mult as u32)),
        ("glm5next.mhc.sinkhorn_iters".into(), Value::U32(20)),
        ("glm5next.attention.index_head_count".into(), Value::U32(idx_h as u32)),
        ("glm5next.attention.index_head_dim".into(), Value::U32(idx_d as u32)),
        ("glm5next.attention.index_topk".into(), Value::U32(idx_topk as u32)),
        ("glm5next.attention.index_kpool".into(), Value::U32(idx_kpool as u32)),
        ("glm5next.attention.index_kpool_always_select_tail".into(), Value::Bool(true)),
        ("glm5next.attention.index_share_for_mtp_iteration".into(), Value::Bool(true)),
        ("glm5next.kda.num_k_heads".into(), Value::U32(hk as u32)),
        ("glm5next.kda.num_v_heads".into(), Value::U32(hv as u32)),
        ("glm5next.kda.head_k_dim".into(), Value::U32(dk as u32)),
        ("glm5next.kda.head_v_dim".into(), Value::U32(dv as u32)),
        ("glm5next.kda.conv_kernel".into(), Value::U32(conv_k as u32)),
        ("glm5next.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("glm5next.leading_dense_block_count".into(), Value::U32(3)),
        ("glm5next.expert_count".into(), Value::U32(e as u32)),
        ("glm5next.expert_used_count".into(), Value::U32(k_used as u32)),
        ("glm5next.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("glm5next.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("glm5next.expert_weights_norm".into(), Value::Bool(true)),
        ("glm5next.expert_gating_func".into(), Value::U32(2)),
        ("glm5next.expert_weights_scale".into(), Value::F32(1.5)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output.weight".into(), &[vocab, d], 0.2, 0.0);
    let mhc_dim = 2 * hc_mult + hc_mult * hc_mult;
    let c_tot = 2 * hk * dk + hv * dv;
    for i in 0..n_layers {
        let p = format!("blk.{i}");
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        for sub in ["attn_mhc", "ffn_mhc"] {
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.{sub}_proj.weight"), &[mhc_dim, d], 0.05, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.{sub}_pre.bias"), &[hc_mult], 0.1, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.{sub}_post.bias"), &[hc_mult], 0.1, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.{sub}_res.bias"), &[hc_mult, hc_mult], 0.2, 0.0);
        }
        if i < 3 {
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_qkv.weight"), &[c_tot, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_conv1d.weight"), &[c_tot, conv_k], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_f_a.weight"), &[f_rank, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_f_b.weight"), &[hv * dk, f_rank], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_a_log"), &[hv], 0.2, -0.5);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_dt_bias"), &[hv * dk], 0.1, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_beta.weight"), &[hv, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_g_a.weight"), &[g_rank, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_g_b.weight"), &[hv * dv, g_rank], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.kda_norm.weight"), &[dv], 0.1, 1.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.{kda_out_name}"), &[d, hv * dv], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate.weight"), &[ff_dense, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up.weight"), &[ff_dense, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down.weight"), &[d, ff_dense], 0.15, 0.0);
        } else {
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.attn_output.weight"), &[d, h * d_v], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.indexer_q.weight"), &[idx_h * idx_d, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.indexer_k.weight"), &[idx_d, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_inp.weight"), &[e, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.exp_probs_b.bias"), &[e], 0.1, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up_exps.weight"), &[e, ff_moe, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down_exps.weight"), &[e, d, ff_moe], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_gate_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_up_shexp.weight"), &[ff_sh, d], 0.15, 0.0);
            push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("{p}.ffn_down_shexp.weight"), &[d, ff_sh], 0.15, 0.0);
        }
    }
    write_gguf(&md, specs, &blobs)
}

pub(crate) fn build_kimi_linear_gguf(seed: u64) -> Vec<u8> {
    build_kimi_linear_gguf_with_poison(seed, None)
}

pub(crate) fn build_kimi_linear_gguf_with_poison(seed: u64, poison_embed: Option<(usize, f32)>) -> Vec<u8> {
    let mut r = Rng::new(seed);
    let (vocab, d, h) = (48usize, 32usize, 4usize);
    let (d_c, d_nope, d_r, d_v) = (16usize, 8usize, 8usize, 8usize);
    let (dk, conv_k, f_rank, g_rank) = (8usize, 4usize, 8usize, 8usize);
    let (ff_dense, e, k_used, ff_moe, ff_sh) = (48usize, 4usize, 2usize, 24usize, 24usize);
    let md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("kimi-linear".into())),
        ("kimi-linear.block_count".into(), Value::U32(2)),
        ("kimi-linear.embedding_length".into(), Value::U32(d as u32)),
        ("kimi-linear.attention.head_count".into(), Value::U32(h as u32)),
        ("kimi-linear.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![0, 1]))),
        ("kimi-linear.attention.key_length_mla".into(), Value::U32((d_nope + d_r) as u32)),
        ("kimi-linear.attention.value_length_mla".into(), Value::U32(d_v as u32)),
        ("kimi-linear.attention.kv_lora_rank".into(), Value::U32(d_c as u32)),
        ("kimi-linear.rope.dimension_count".into(), Value::U32(d_r as u32)),
        ("kimi-linear.rope.freq_base".into(), Value::F32(10000.0)),
        ("kimi-linear.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("kimi-linear.kda.head_dim".into(), Value::U32(dk as u32)),
        ("kimi-linear.ssm.conv_kernel".into(), Value::U32(conv_k as u32)),
        ("kimi-linear.feed_forward_length".into(), Value::U32(ff_dense as u32)),
        ("kimi-linear.leading_dense_block_count".into(), Value::U32(1)),
        ("kimi-linear.expert_count".into(), Value::U32(e as u32)),
        ("kimi-linear.expert_used_count".into(), Value::U32(k_used as u32)),
        ("kimi-linear.expert_feed_forward_length".into(), Value::U32(ff_moe as u32)),
        ("kimi-linear.expert_shared_feed_forward_length".into(), Value::U32(ff_sh as u32)),
        ("kimi-linear.expert_gating_func".into(), Value::U32(2)),
        ("kimi-linear.expert_weights_scale".into(), Value::F32(1.5)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "token_embd.weight".into(), &[vocab, d], 0.3, 0.0);
    poison_first_blob_row(&mut blobs, d, poison_embed);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "output.weight".into(), &[vocab, d], 0.2, 0.0);
    let w_kda = h * dk;
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.attn_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ffn_norm.weight".into(), &[d], 0.1, 1.0);
    for s in ["q", "k", "v"] {
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("blk.0.attn_{s}.weight"), &[w_kda, d], 0.15, 0.0);
        push_f32_tensor(&mut specs, &mut blobs, &mut r, format!("blk.0.ssm_conv1d_{s}.weight"), &[1, w_kda, conv_k], 0.15, 0.0);
    }
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_f_a.weight".into(), &[f_rank, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_f_b.weight".into(), &[w_kda, f_rank], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_a".into(), &[h], 0.2, -0.5);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_dt.bias".into(), &[w_kda], 0.1, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_beta.weight".into(), &[h, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_g_a.weight".into(), &[g_rank, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_g_b.weight".into(), &[w_kda, g_rank], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ssm_norm.weight".into(), &[dk], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.attn_output.weight".into(), &[d, w_kda], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ffn_gate.weight".into(), &[ff_dense, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ffn_up.weight".into(), &[ff_dense, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.0.ffn_down.weight".into(), &[d, ff_dense], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_norm.weight".into(), &[d], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_q.weight".into(), &[h * (d_nope + d_r), d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_kv_a_mqa.weight".into(), &[d_c + d_r, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_kv_a_norm.weight".into(), &[d_c], 0.1, 1.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_k_b.weight".into(), &[h, d_c, d_nope], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_v_b.weight".into(), &[h, d_v, d_c], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.attn_output.weight".into(), &[d, h * d_v], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_gate_inp.weight".into(), &[e, d], 0.2, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.exp_probs_b.bias".into(), &[e], 0.1, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_gate_exps.weight".into(), &[e, ff_moe, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_up_exps.weight".into(), &[e, ff_moe, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_down_exps.weight".into(), &[e, d, ff_moe], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_gate_shexp.weight".into(), &[ff_sh, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_up_shexp.weight".into(), &[ff_sh, d], 0.15, 0.0);
    push_f32_tensor(&mut specs, &mut blobs, &mut r, "blk.1.ffn_down_shexp.weight".into(), &[d, ff_sh], 0.15, 0.0);
    write_gguf(&md, specs, &blobs)
}

pub(crate) fn write_stub_safetensors_dir(dir: &Path, tensors: &[(&str, &Array)]) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), r#"{"model_type":"deepseek_v3"}"#).unwrap();
    safetensors::save(dir.join("model.safetensors"), tensors, &[("format", "pt")]).unwrap();
}
