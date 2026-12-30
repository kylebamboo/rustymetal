//! Deterministic Qwen4 MTP GGUF shared by the serve and tune tests.
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use std::path::Path;

pub const V: usize = 264;

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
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

fn byte_char(b: u8) -> char {
    let direct = |c: u8| (33..=126).contains(&c) || (161..=172).contains(&c) || c >= 174;
    if direct(b) { b as char } else { char::from_u32(256 + (0..b).filter(|&p| !direct(p)).count() as u32).unwrap_or(char::REPLACEMENT_CHARACTER) }
}

pub fn tokenizer_metadata() -> Vec<(String, Value)> {
    let mut tokens: Vec<String> = (0u8..=255).map(|b| byte_char(b).to_string()).collect();
    let mut types = vec![1i32; 256];
    for sp in ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|endoftext|>", "<pad>", "<extra0>", "<extra1>"] {
        tokens.push(sp.into());
        types.push(3);
    }
    vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
        ]
}

/// A 4-layer `qwen4exp` (3 Gated DeltaNet + 1 QSA attention layer, MoE, PLE, 4-stream
/// hyper-connections) with one MTP block, vocabulary [`V`]; the output head favours `a..z`.
pub fn write_qwen4_mtp_gguf(path: &Path) -> rustymetal::Result<()> {
    let (d, layers, mtp) = (64usize, 4usize, 1usize);
    let (h, hkv, hd, rotary) = (4usize, 2usize, 32usize, 16usize);
    let (hk, hv, dk, dv, kc) = (2usize, 4usize, 32usize, 32usize, 4usize);
    let conv_dim = 2 * hk * dk + hv * dv;
    let (hc, lr) = (4usize, 32usize);
    let hc_dim = hc * d;
    let (ne, top_e, exp_ff) = (4usize, 2usize, 32usize);
    let (idx_h, idx_d, idx_topk, kpool) = (2usize, 32usize, 4usize, 2usize);
    let (ple_layer, ngram, h_per, ple_hd, ple_k) = (1usize, 3usize, 1usize, 32usize, 4usize);
    let mut r = Rng(0x5157_454e_3402);
    let mut ts: Vec<(String, GgmlType, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut put = |name: String, v: Vec<f32>, shape: &[usize], ty: GgmlType| {
        let data = match ty {
            GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            GgmlType::F16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes()).collect(),
            GgmlType::BF16 => v.iter().flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes()).collect(),
            t => rustymetal::gguf_quantize::encode(t, &v, shape[shape.len() - 1], 1, None).unwrap_or_else(|e| panic!("{e}")),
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
    let mut md: Vec<(String, Value)> = vec![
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
    md.extend(tokenizer_metadata());
    let specs = ts.iter().map(|(n, ty, dims, _)| TensorSpec { name: n.clone(), ty: *ty, dims: dims.clone() }).collect();
    let file = std::fs::File::create(path).map_err(|e| rustymetal::Error::Io(e.to_string()))?;
    let mut w = GgufWriter::new(std::io::BufWriter::new(file), &md, specs)?;
    for (_, _, _, data) in &ts {
        w.write_tensor(data)?;
    }
    w.finish()?;
    Ok(())
}
