//! Tier-2 (`0-ULP` GPU == CPU == `crates/reference`) parity, pad-invariance, synthetic
//! tiny-random NemoChonk end-to-end, refusal, memory accounting, `hf_to_gguf`, `plan.rs`, Tekken,
//! `v15` effort, and preset tests (`docs/FP_CONTRACT_NEMOCHONK.md`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod convert_and_surface;
mod fp_invariants;
mod mixed_quant;
mod mtp;
mod safety_and_refusals;
mod t1_kernels;
mod vision_offload_rewind;
#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nemochonk::{
    DEFAULT_RELU_CLAMP, NemoChonkGdpConfig, NemoChonkGdpLayer, NemoChonkWideConn, clamped_relu2,
    wide_read_fold, wide_write_diag,
};
use rustymetal::nn::Linear;
use rustymetal::{Array, Device, Dtype, MatmulImpl};

pub(crate) fn inner_msg(e: rustymetal::Error) -> String {
    match e {
        rustymetal::Error::Format(s)
        | rustymetal::Error::Unsupported(s)
        | rustymetal::Error::InvalidArgument(s)
        | rustymetal::Error::Io(s)
        | rustymetal::Error::Internal(s) => s,
        other => other.to_string(),
    }
}

pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    pub(crate) fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64 / u32::MAX as f64) * 2.0 - 1.0;
        (u as f32) * scale
    }
    pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.f32(scale)).collect()
    }
    pub(crate) fn pos_vec(&mut self, n: usize, base: f32, span: f32) -> Vec<f32> {
        (0..n).map(|_| base + self.f32(span).abs()).collect()
    }
}

pub(crate) struct TinyNcSpec {
    pub(crate) d: usize,
    pub(crate) vocab: usize,
    pub(crate) h_mqa: usize,
    pub(crate) hkv_mqa: usize,
    pub(crate) hd_mqa: usize,
    pub(crate) gdp_h: usize,
    pub(crate) gdp_dk: usize,
    pub(crate) gdp_dv: usize,
    pub(crate) gdp_k: usize,
    pub(crate) dsa_h: usize,
    pub(crate) dsa_d: usize,
    pub(crate) dsa_topk: usize,
    pub(crate) n_exp: usize,
    pub(crate) top_k: usize,
    pub(crate) latent: usize,
    pub(crate) ff_dense: usize,
    pub(crate) ff_exp: usize,
    pub(crate) include_mtp: bool,
    pub(crate) mtp_n_exp: Option<usize>,
    pub(crate) mtp_include_pre_exp_norm: bool,
    pub(crate) weight_ty: GgmlType,
}

impl Default for TinyNcSpec {
    fn default() -> Self {
        Self {
            d: 32,
            vocab: 64,
            h_mqa: 4,
            hkv_mqa: 1,
            hd_mqa: 16,
            gdp_h: 2,
            gdp_dk: 16,
            gdp_dv: 8,
            gdp_k: 4,
            dsa_h: 4,
            dsa_d: 8,
            dsa_topk: 4,
            n_exp: 8,
            top_k: 2,
            latent: 16,
            ff_dense: 32,
            ff_exp: 32,
            include_mtp: true,
            mtp_n_exp: None,
            mtp_include_pre_exp_norm: true,
            weight_ty: GgmlType::F32,
        }
    }
}

pub(crate) fn encode_f32_as(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| reference::fp::f32_to_bf16(v).to_le_bytes())
            .collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|&v| reference::fp::f32_to_f16(v).to_le_bytes())
            .collect(),
        _ => panic!("unsupported synthetic test dtype {ty:?}"),
    }
}

/// Build a synthetic tiny-random NemoChonk GGUF (`5` trunk blocks: `M`, `M-`, `*E`, `M`, `*E`,
/// plus optional inline `blk.5` MTP skipped in Slice 1) into a byte buffer.
pub(crate) fn build_tiny_nemochonk_gguf(
    spec: &TinyNcSpec,
    extra_md: &[(&str, Value)],
    mutate_tensor: impl Fn(&str, &mut Vec<f32>),
    extra_tensors: &[(&str, Vec<usize>, GgmlType, Vec<f32>)],
) -> Vec<u8> {
    let mut rng = Rng::new(0x5EED_CAFE_1234);
    let (d, v) = (spec.d, spec.vocab);
    // 5 trunk blocks: [0: GDP only, 1: GDP+Dense, 2: MQA+MoE, 3: GDP only, 4: MQA+MoE]
    // plus optional inline MTP blk.5 (Sparse-MQA + MoE, no hc_*).
    let mut kv_arr = vec![0u32, 0, spec.hkv_mqa as u32, 0, spec.hkv_mqa as u32];
    let mut ff_arr = vec![0u32, spec.ff_dense as u32, 0, 0, 0];
    let mut ff_exp_arr = vec![0u32, 0, spec.ff_exp as u32, 0, spec.ff_exp as u32];
    let mtp_layers = usize::from(spec.include_mtp);
    if spec.include_mtp {
        kv_arr.push(spec.hkv_mqa as u32);
        ff_arr.push(0);
        ff_exp_arr.push(spec.ff_exp as u32);
    }
    let total_blocks = 5 + mtp_layers;

    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("nemochonk".into())),
        ("nemochonk.block_count".into(), Value::U32(total_blocks as u32)),
        ("nemochonk.nextn_predict_layers".into(), Value::U32(mtp_layers as u32)),
        ("nemochonk.context_length".into(), Value::U32(1024)),
        ("nemochonk.embedding_length".into(), Value::U32(d as u32)),
        ("nemochonk.vocab_size".into(), Value::U32(v as u32)),
        ("nemochonk.attention.head_count".into(), Value::U32(spec.h_mqa as u32)),
        ("nemochonk.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv_arr.clone()))),
        ("nemochonk.attention.key_length".into(), Value::U32(spec.hd_mqa as u32)),
        ("nemochonk.attention.value_length".into(), Value::U32(spec.hd_mqa as u32)),
        ("nemochonk.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nemochonk.attention.layer_norm_epsilon".into(), Value::F32(1e-6)),
        ("nemochonk.feed_forward_length".into(), Value::Array(ArrayValue::U32(ff_arr.clone()))),
        ("nemochonk.expert_feed_forward_length".into(), Value::Array(ArrayValue::U32(ff_exp_arr.clone()))),
        ("nemochonk.expert_count".into(), Value::U32(spec.n_exp as u32)),
        ("nemochonk.expert_used_count".into(), Value::U32(spec.top_k as u32)),
        ("nemochonk.expert_shared_count".into(), Value::U32(1)),
        ("nemochonk.expert_weights_scale".into(), Value::F32(3.16)),
        ("nemochonk.expert_weights_norm".into(), Value::Bool(true)),
        ("nemochonk.expert_gating_func".into(), Value::U32(2)),
        ("nemochonk.moe_latent_size".into(), Value::U32(spec.latent as u32)),
        ("nemochonk.router_bias_space".into(), Value::String("score".into())),
        ("nemochonk.attention.indexer.head_count".into(), Value::U32(spec.dsa_h as u32)),
        ("nemochonk.attention.indexer.key_length".into(), Value::U32(spec.dsa_d as u32)),
        ("nemochonk.attention.indexer.top_k".into(), Value::U32(spec.dsa_topk as u32)),
        ("nemochonk.ssm.conv_kernel".into(), Value::U32(spec.gdp_k as u32)),
        ("nemochonk.ssm.group_count".into(), Value::U32(spec.gdp_h as u32)),
        ("nemochonk.ssm.state_size".into(), Value::U32(spec.gdp_dk as u32)),
        ("nemochonk.ssm.time_step_rank".into(), Value::U32(spec.gdp_h as u32)),
        ("nemochonk.ssm.inner_size".into(), Value::U32((spec.gdp_h * spec.gdp_dv) as u32)),
        ("nemochonk.hyper_connection.count".into(), Value::U32(3)),
    ];
    for (ek, ev) in extra_md {
        md.retain(|(k, _)| k != ek);
        md.push(((*ek).to_string(), ev.clone()));
    }

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, ty: GgmlType, mut data: Vec<f32>| {
        mutate_tensor(&name, &mut data);
        payloads.push(encode_f32_as(&data, ty));
        specs.push(TensorSpec { name, ty, dims });
    };

    let wt = spec.weight_ty;
    add("token_embd.weight".into(), vec![d, v], wt, rng.vec(v * d, 0.2));
    add("output_norm.weight".into(), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
    add("output.weight".into(), vec![d, v], wt, rng.vec(v * d, 0.2));
    add("hc_head_read.weight".into(), vec![3], GgmlType::F32, vec![0.35, 0.33, 0.32]);

    let diag_mix = || vec![0.99, 0.0, 0.0, 0.0, 0.98, 0.0, 0.0, 0.0, 0.97];
    let r = 3usize;
    let conv_dim = spec.gdp_h * (spec.gdp_dk + r * (spec.gdp_dk + spec.gdp_dv));

    for i in 0..5 {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("hc_attn_read.weight"), vec![3], GgmlType::F32, vec![0.4, 0.35, 0.25]);
        add(p("hc_attn_write.weight"), vec![3], GgmlType::F32, vec![0.5, 0.5, 0.5]);
        add(p("hc_attn_mix.weight"), vec![3, 3], GgmlType::F32, diag_mix());

        if kv_arr[i] == 0 {
            let (hn, dk, dv, kk) = (spec.gdp_h, spec.gdp_dk, spec.gdp_dv, spec.gdp_k);
            add(p("attn_q.weight"), vec![d, hn * dk], wt, rng.vec(hn * dk * d, 0.15));
            add(p("attn_k.weight"), vec![d, r * hn * dk], wt, rng.vec(r * hn * dk * d, 0.15));
            add(p("attn_v.weight"), vec![d, r * hn * dv], wt, rng.vec(r * hn * dv * d, 0.15));
            add(p("attn_gate.weight"), vec![d, hn * dv], wt, rng.vec(hn * dv * d, 0.15));
            add(p("attn_output.weight"), vec![hn * dv, d], wt, rng.vec(d * hn * dv, 0.15));
            add(p("ssm_alpha.weight"), vec![d, hn], wt, rng.vec(hn * d, 0.15));
            add(p("ssm_beta.weight"), vec![d, r * hn], wt, rng.vec(r * hn * d, 0.15));
            add(p("ssm_conv1d.weight"), vec![kk, conv_dim], GgmlType::F32, rng.vec(conv_dim * kk, 0.2));
            add(p("ssm_a.weight"), vec![hn], GgmlType::F32, vec![-0.5; hn]);
            add(p("ssm_dt.bias"), vec![hn], GgmlType::F32, vec![-0.1; hn]);
            add(p("ssm_norm.weight"), vec![hn * dv], GgmlType::F32, rng.pos_vec(hn * dv, 0.9, 0.2));
        } else {
            let q_out = spec.h_mqa * spec.hd_mqa;
            let kv_out = spec.hkv_mqa * spec.hd_mqa;
            add(p("attn_q.weight"), vec![d, q_out], wt, rng.vec(q_out * d, 0.15));
            add(p("attn_k.weight"), vec![d, kv_out], wt, rng.vec(kv_out * d, 0.15));
            add(p("attn_v.weight"), vec![d, kv_out], wt, rng.vec(kv_out * d, 0.15));
            add(p("attn_output.weight"), vec![q_out, d], wt, rng.vec(d * q_out, 0.15));
            add(p("indexer.q_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
            add(p("indexer.q_norm.bias"), vec![d], GgmlType::F32, rng.vec(d, 0.05));
            add(p("indexer.k_norm.weight"), vec![spec.dsa_d], GgmlType::F32, rng.pos_vec(spec.dsa_d, 0.9, 0.2));
            add(p("indexer.k_norm.bias"), vec![spec.dsa_d], GgmlType::F32, rng.vec(spec.dsa_d, 0.05));
            add(p("indexer.attn_q_b.weight"), vec![d, spec.dsa_h * spec.dsa_d], wt, rng.vec(spec.dsa_h * spec.dsa_d * d, 0.15));
            add(p("indexer.attn_k.weight"), vec![d, spec.dsa_d], wt, rng.vec(spec.dsa_d * d, 0.15));
            add(p("indexer.proj.weight"), vec![d, spec.dsa_h], GgmlType::F32, rng.vec(spec.dsa_h * d, 0.15));
        }

        if ff_arr[i] > 0 {
            let f = ff_arr[i] as usize;
            add(p("ffn_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
            add(p("hc_ffn_read.weight"), vec![3], GgmlType::F32, vec![0.3, 0.3, 0.4]);
            add(p("hc_ffn_write.weight"), vec![3], GgmlType::F32, vec![0.4, 0.5, 0.6]);
            add(p("hc_ffn_mix.weight"), vec![3, 3], GgmlType::F32, diag_mix());
            add(p("ffn_up.weight"), vec![d, f], wt, rng.vec(f * d, 0.15));
            add(p("ffn_down.weight"), vec![f, d], wt, rng.vec(d * f, 0.15));
        } else if ff_exp_arr[i] > 0 {
            let fe = ff_exp_arr[i] as usize;
            let l = spec.latent;
            let e = spec.n_exp;
            add(p("ffn_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
            add(p("hc_ffn_read.weight"), vec![3], GgmlType::F32, vec![0.3, 0.4, 0.3]);
            add(p("hc_ffn_write.weight"), vec![3], GgmlType::F32, vec![0.5, 0.4, 0.6]);
            add(p("hc_ffn_mix.weight"), vec![3, 3], GgmlType::F32, diag_mix());
            add(p("hc_moe_read.weight"), vec![3], GgmlType::F32, vec![0.35, 0.35, 0.30]);
            add(p("ffn_pre_exp_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
            add(p("ffn_routed_norm.weight"), vec![l], GgmlType::F32, rng.pos_vec(l, 0.9, 0.2));
            add(p("ffn_gate_inp.weight"), vec![d, e], GgmlType::F32, rng.vec(e * d, 0.15));
            add(p("exp_probs_b.bias"), vec![e], GgmlType::F32, rng.vec(e, 0.05));
            add(p("ffn_latent_down.weight"), vec![d, l], wt, rng.vec(l * d, 0.15));
            add(p("ffn_latent_up.weight"), vec![l, d], wt, rng.vec(d * l, 0.15));
            add(p("ffn_up_exps.weight"), vec![l, fe, e], wt, rng.vec(e * fe * l, 0.12));
            add(p("ffn_down_exps.weight"), vec![fe, l, e], wt, rng.vec(e * l * fe, 0.12));
            add(p("ffn_up_shexp.weight"), vec![d, fe], wt, rng.vec(fe * d, 0.12));
            add(p("ffn_down_shexp.weight"), vec![fe, d], wt, rng.vec(d * fe, 0.12));
        }
    }

    if spec.include_mtp {
        // Inline blk.5 MTP block: plain single-stream Sparse-MQA + MoE (no hc_*).
        let p = |s: &str| format!("blk.5.{s}");
        let q_out = spec.h_mqa * spec.hd_mqa;
        let kv_out = spec.hkv_mqa * spec.hd_mqa;
        let fe = spec.ff_exp;
        let l = spec.latent;
        let e = spec.mtp_n_exp.unwrap_or(spec.n_exp);
        add(p("nextn.enorm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("nextn.hnorm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("nextn.eh_proj.weight"), vec![2 * d, d], wt, rng.vec(d * 2 * d, 0.15));
        add(p("nextn.shared_head_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("attn_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("attn_q.weight"), vec![d, q_out], wt, rng.vec(q_out * d, 0.15));
        add(p("attn_k.weight"), vec![d, kv_out], wt, rng.vec(kv_out * d, 0.15));
        add(p("attn_v.weight"), vec![d, kv_out], wt, rng.vec(kv_out * d, 0.15));
        add(p("attn_output.weight"), vec![q_out, d], wt, rng.vec(d * q_out, 0.15));
        add(p("indexer.q_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        add(p("indexer.q_norm.bias"), vec![d], GgmlType::F32, rng.vec(d, 0.05));
        add(p("indexer.k_norm.weight"), vec![spec.dsa_d], GgmlType::F32, rng.pos_vec(spec.dsa_d, 0.9, 0.2));
        add(p("indexer.k_norm.bias"), vec![spec.dsa_d], GgmlType::F32, rng.vec(spec.dsa_d, 0.05));
        add(p("indexer.attn_q_b.weight"), vec![d, spec.dsa_h * spec.dsa_d], wt, rng.vec(spec.dsa_h * spec.dsa_d * d, 0.15));
        add(p("indexer.attn_k.weight"), vec![d, spec.dsa_d], wt, rng.vec(spec.dsa_d * d, 0.15));
        add(p("indexer.proj.weight"), vec![d, spec.dsa_h], GgmlType::F32, rng.vec(spec.dsa_h * d, 0.15));
        add(p("ffn_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        if spec.mtp_include_pre_exp_norm {
            add(p("ffn_pre_exp_norm.weight"), vec![d], GgmlType::F32, rng.pos_vec(d, 0.9, 0.2));
        }
        add(p("ffn_routed_norm.weight"), vec![l], GgmlType::F32, rng.pos_vec(l, 0.9, 0.2));
        add(p("ffn_gate_inp.weight"), vec![d, e], GgmlType::F32, rng.vec(e * d, 0.15));
        add(p("exp_probs_b.bias"), vec![e], GgmlType::F32, rng.vec(e, 0.05));
        add(p("ffn_latent_down.weight"), vec![d, l], wt, rng.vec(l * d, 0.15));
        add(p("ffn_latent_up.weight"), vec![l, d], wt, rng.vec(d * l, 0.15));
        add(p("ffn_up_exps.weight"), vec![l, fe, e], wt, rng.vec(e * fe * l, 0.12));
        add(p("ffn_down_exps.weight"), vec![fe, l, e], wt, rng.vec(e * l * fe, 0.12));
        add(p("ffn_up_shexp.weight"), vec![d, fe], wt, rng.vec(fe * d, 0.12));
        add(p("ffn_down_shexp.weight"), vec![fe, d], wt, rng.vec(d * fe, 0.12));
    }
    for (name, dims, ty, data) in extra_tensors {
        add((*name).to_string(), dims.clone(), *ty, data.clone());
    }

    let mut bytes = Vec::new();
    let mut w = GgufWriter::new(&mut bytes, &md, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
    bytes
}

/// Build a standalone external NemoChonk MTP sidecar GGUF whose `blk.{blk_idx}.*` weights match
/// the inline `blk.5.*` tensors of `build_tiny_nemochonk_gguf` bit-for-bit (for 0-ULP parity).
pub(crate) fn build_tiny_nemochonk_mtp_sidecar_gguf(
    spec: &TinyNcSpec,
    blk_idx: usize,
    extra_md: &[(&str, Value)],
    extra_tensors: &[(&str, Vec<usize>, GgmlType, Vec<f32>)],
) -> Vec<u8> {
    let inline_bytes = build_tiny_nemochonk_gguf(
        &TinyNcSpec { include_mtp: true, ..*spec },
        &[],
        |_, _| {},
        &[],
    );
    let tmp = tmp_path::TmpPath::new("nemochonk-src", "gguf");
    std::fs::write(&tmp, &inline_bytes).unwrap();
    let g = Gguf::open(&tmp, Device::Cpu).unwrap();

    let (d, v) = (spec.d, spec.vocab);
    let e = spec.mtp_n_exp.unwrap_or(spec.n_exp);
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("nemochonk".into())),
        ("nemochonk.block_count".into(), Value::U32(1)),
        ("nemochonk.nextn_predict_layers".into(), Value::U32(1)),
        ("nemochonk.embedding_length".into(), Value::U32(d as u32)),
        ("nemochonk.vocab_size".into(), Value::U32(v as u32)),
        ("nemochonk.attention.head_count".into(), Value::U32(spec.h_mqa as u32)),
        ("nemochonk.attention.head_count_kv".into(), Value::U32(spec.hkv_mqa as u32)),
        ("nemochonk.attention.key_length".into(), Value::U32(spec.hd_mqa as u32)),
        ("nemochonk.attention.value_length".into(), Value::U32(spec.hd_mqa as u32)),
        ("nemochonk.expert_feed_forward_length".into(), Value::U32(spec.ff_exp as u32)),
        ("nemochonk.expert_count".into(), Value::U32(e as u32)),
        ("nemochonk.expert_used_count".into(), Value::U32(spec.top_k as u32)),
        ("nemochonk.expert_shared_count".into(), Value::U32(1)),
        ("nemochonk.expert_gating_func".into(), Value::U32(2)),
        ("nemochonk.moe_latent_size".into(), Value::U32(spec.latent as u32)),
        ("nemochonk.router_bias_space".into(), Value::String("score".into())),
        ("nemochonk.attention.indexer.head_count".into(), Value::U32(spec.dsa_h as u32)),
        ("nemochonk.attention.indexer.key_length".into(), Value::U32(spec.dsa_d as u32)),
        ("nemochonk.attention.indexer.top_k".into(), Value::U32(spec.dsa_topk as u32)),
    ];
    for (ek, ev) in extra_md {
        md.retain(|(k, _)| k != ek);
        md.push(((*ek).to_string(), ev.clone()));
    }

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut payloads: Vec<Vec<u8>> = Vec::new();
    for t in g.tensors() {
        let Some(rest) = t.name.strip_prefix("blk.5.") else { continue };
        let vals = g.array(&t.name).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        payloads.push(encode_f32_as(&vals, t.ty));
        specs.push(TensorSpec { name: format!("blk.{blk_idx}.{rest}"), ty: t.ty, dims: t.dims.clone() });
    }
    for (name, dims, ty, data) in extra_tensors {
        payloads.push(encode_f32_as(data, *ty));
        specs.push(TensorSpec { name: (*name).to_string(), ty: *ty, dims: dims.clone() });
    }
    let mut bytes = Vec::new();
    let mut w = GgufWriter::new(&mut bytes, &md, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
    bytes
}

#[test]
fn clamped_relu2_0ulp_gpu_cpu_reference_and_boundaries() {
    let inputs: Vec<f32> = vec![
        -100.0, -16.0, -1.5, -0.0, 0.0, 0.25, 1.0, 8.0, 16.0, 32.0, 200.0, f32::INFINITY,
        f32::NEG_INFINITY, f32::NAN,
    ];
    let gpu = clamped_relu2(&Array::from_slice(&inputs, &[inputs.len()], Device::Gpu).unwrap(), DEFAULT_RELU_CLAMP)
        .unwrap()
        .to_bits()
        .unwrap();
    let cpu = clamped_relu2(&Array::from_slice(&inputs, &[inputs.len()], Device::Cpu).unwrap(), DEFAULT_RELU_CLAMP)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(gpu, cpu, "ClampedReLU2(16.0) GPU vs CPU must be 0-ULP bit-identical");

    // Verify exact boundary bits.
    assert_eq!(gpu[3], 0.0f32.to_bits(), "-0.0 must map to +0.0");
    assert_eq!(gpu[4], 0.0f32.to_bits(), "+0.0 must map to +0.0");
    assert_eq!(gpu[11], 256.0f32.to_bits(), "+inf must map to 256.0");
    assert_eq!(gpu[12], 0.0f32.to_bits(), "-inf must map to +0.0");
    assert_eq!(gpu[13], 0x7fc0_0000, "NaN must canonicalize to 0x7fc00000");

    // Invalid clamps fail closed with verbatim pinned string.
    for bad in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let a = Array::from_slice(&[1.0f32], &[1], Device::Cpu).unwrap();
        let err = inner_msg(clamped_relu2(&a, bad).unwrap_err());
        assert_eq!(err, format!("nemochonk: ClampedReLU2 clamp {bad} must be finite and > 0"));
    }
}

#[test]
fn wide_residual_0ulp_gpu_cpu_and_reference() {
    let mut rng = Rng::new(77);
    let s_raw: [Vec<f32>; 3] = [rng.vec(24, 2.0), rng.vec(24, 2.0), rng.vec(24, 2.0)];
    let u_raw = rng.vec(24, 1.5);
    let conn = NemoChonkWideConn {
        read: [0.41, 0.33, 0.26],
        write: [0.7, 1.1, 0.9],
        keep: [0.95, 0.97, 0.99],
    };

    // Pure `reference::ops` oracle (3-term left fold, diagonal write, NO FMA).
    let ref_read: Vec<u32> = (0..24)
        .map(|i| {
            let t0 = reference::ops::mul(s_raw[0][i], conn.read[0]);
            let t1 = reference::ops::mul(s_raw[1][i], conn.read[1]);
            let t2 = reference::ops::mul(s_raw[2][i], conn.read[2]);
            reference::ops::add(reference::ops::add(t0, t1), t2).to_bits()
        })
        .collect();

    for dev in [Device::Cpu, Device::Gpu] {
        let mut streams = [
            Array::from_slice(&s_raw[0], &[1, 3, 8], dev).unwrap(),
            Array::from_slice(&s_raw[1], &[1, 3, 8], dev).unwrap(),
            Array::from_slice(&s_raw[2], &[1, 3, 8], dev).unwrap(),
        ];
        let rd = wide_read_fold(&streams, &conn.read).unwrap().to_bits().unwrap();
        assert_eq!(rd, ref_read, "wide_read_fold 0-ULP mismatch on {dev:?}");

        let u = Array::from_slice(&u_raw, &[1, 3, 8], dev).unwrap();
        wide_write_diag(&mut streams, &conn, &u).unwrap();
        for k in 0..3 {
            let got = streams[k].to_bits().unwrap();
            let want: Vec<u32> = (0..24)
                .map(|i| {
                    reference::ops::add(
                        reference::ops::mul(s_raw[k][i], conn.keep[k]),
                        reference::ops::mul(u_raw[i], conn.write[k]),
                    )
                    .to_bits()
                })
                .collect();
            assert_eq!(got, want, "wide_write_diag stream {k} 0-ULP mismatch on {dev:?}");
        }
    }
}

pub(crate) fn make_gdp_layer(dev: Device) -> NemoChonkGdpLayer {
    let mut rng = Rng::new(42);
    let cfg = NemoChonkGdpConfig {
        num_groups: 2,
        num_heads: 2,
        k_head_dim: 8,
        v_head_dim: 4,
        conv_kernel: 4,
        num_householder: 3,
        decay_min: Some(-5.0),
    };
    let d = 16;
    let lin = |r: &mut Rng, out: usize, inp: usize| Linear::Dense {
        w: Array::from_slice(&r.vec(out * inp, 0.2), &[out, inp], dev).unwrap(),
        bias: None,
    };
    let conv_w = Array::from_slice(&rng.vec(cfg.conv_dim() * 4, 0.2), &[cfg.conv_dim(), 4], dev).unwrap();
    NemoChonkGdpLayer {
        conv_taps: NemoChonkGdpLayer::split_conv_taps(&conv_w, cfg.conv_dim(), 4).unwrap(),
        wq: lin(&mut rng, 2 * 8, d),
        wk: lin(&mut rng, 3 * 2 * 8, d),
        wv: lin(&mut rng, 3 * 2 * 4, d),
        wg: lin(&mut rng, 2 * 4, d),
        wo: lin(&mut rng, d, 2 * 4),
        ssm_alpha: lin(&mut rng, 2, d),
        ssm_beta: lin(&mut rng, 3 * 2, d),
        ssm_a: Array::from_slice(&[-0.5f32, -0.7], &[2], dev).unwrap(),
        dt_bias: Array::from_slice(&[-0.2f32, 0.1], &[2], dev).unwrap(),
        ssm_norm: Array::from_slice(&rng.pos_vec(8, 0.9, 0.2), &[8], dev).unwrap(),
        eps: 1e-5,
        cfg,
    }
}

#[test]
fn gdp3_0ulp_gpu_cpu_and_pad_invariance() {
    let mut rng = Rng::new(99);
    let real_x = rng.vec(2 * 16, 0.5);
    // Row 0: 2 real tokens + 2 poisoned pad tokens (NaN, +inf, -inf, -0.0).
    let mut padded_x = real_x.clone();
    padded_x.extend_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1e30, -1e30, f32::NAN, 0.0, -0.0, 1.0, -1.0, f32::NAN, 2.0, -2.0, f32::INFINITY, -0.0]);
    padded_x.extend_from_slice(&[f32::NAN; 16]);

    // Seed initial state containing -0.0 OUTSIDE the device loop so CPU and GPU run identical inputs!
    let conv_dim = make_gdp_layer(Device::Cpu).cfg.conv_dim();
    let mut s0_data = rng.vec(2 * 4 * 8, 0.3);
    s0_data[0] = -0.0;
    let conv0_data = rng.vec(3 * conv_dim, 0.2);

    let mut gpu_out = Vec::new();
    let mut cpu_out = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let gdp = make_gdp_layer(dev);
        let init_st = rustymetal::linear::LinearState {
            conv: Array::from_slice(&conv0_data, &[1, 3, conv_dim], dev).unwrap(),
            s: Array::from_slice(&s0_data, &[1, 2, 4, 8], dev).unwrap(),
        };

        let x_real = Array::from_slice(&real_x, &[1, 2, 16], dev).unwrap();
        let (y_ref, st_ref, _) = gdp.forward(&x_real, Some(&init_st), None, MatmulImpl::Exact, false).unwrap();

        let x_pad = Array::from_slice(&padded_x, &[1, 4, 16], dev).unwrap();
        let mask = Array::from_indices(&[0u32, 0, 1, 1], &[1, 4], dev).unwrap();
        let (y_pad, st_pad, _) = gdp.forward(&x_pad, Some(&init_st), Some(&mask), MatmulImpl::Exact, false).unwrap();

        // Bitwise invariance: real prefix output, final S, and frozen 3-row conv MUST be 0-ULP identical!
        assert_eq!(y_pad.try_slice(1, 0, 2).unwrap().to_bits().unwrap(), y_ref.to_bits().unwrap(), "real rows differ on {dev:?}");
        assert_eq!(st_pad.s.to_bits().unwrap(), st_ref.s.to_bits().unwrap(), "S leaked across pad tokens on {dev:?}");
        assert_eq!(st_pad.conv.to_bits().unwrap(), st_ref.conv.to_bits().unwrap(), "conv mutated across pad tokens on {dev:?}");
        // Pad rows emit exact +0.0.
        let pad_bits = y_pad.try_slice(1, 2, 4).unwrap().to_bits().unwrap();
        assert!(pad_bits.iter().all(|&b| b == 0.0f32.to_bits()), "pad output must be +0.0 on {dev:?}");

        // Bad pad_mask shape error string.
        let bad_mask = Array::from_indices(&[0u32, 0], &[1, 2], dev).unwrap();
        let err = inner_msg(gdp.forward(&x_pad, None, Some(&bad_mask), MatmulImpl::Exact, false).err().unwrap());
        assert_eq!(err, "gdp: pad_mask shape [1, 2] must match [1, 4]");

        if dev == Device::Gpu {
            gpu_out = y_ref.to_bits().unwrap();
        } else {
            cpu_out = y_ref.to_bits().unwrap();
        }
    }
    assert_eq!(gpu_out, cpu_out, "GDP-3 GPU vs CPU must be 0-ULP bit-identical");

    // Validation errors for MAX_DK and num_householder.
    let bad_dk = NemoChonkGdpConfig {
        num_groups: 2, num_heads: 2, k_head_dim: 260, v_head_dim: 64, conv_kernel: 4, num_householder: 3, decay_min: None,
    };
    assert_eq!(inner_msg(bad_dk.validate().unwrap_err()), "gdp: k_head_dim 260 exceeds MAX_DK (256)");
    let bad_nh = NemoChonkGdpConfig {
        num_groups: 2, num_heads: 2, k_head_dim: 128, v_head_dim: 64, conv_kernel: 4, num_householder: 0, decay_min: None,
    };
    assert_eq!(inner_msg(bad_nh.validate().unwrap_err()), "gdp: num_householder (0) must be >= 1");
}

#[test]
fn tiny_random_nemochonk_e2e_0ulp_gpu_cpu_and_prefill_decode_match() {
    let spec = TinyNcSpec::default();
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let tmp = crate::tmp_path::TmpPath::new("nemochonk-e2e", "gguf");
    std::fs::write(&tmp, &bytes).unwrap();

    let tokens: &[u32] = &[1, 5, 12, 3, 9, 20, 7]; // 7 > dsa_topk (4) so both causal & sparse DSA run!

    let m_cpu = Gguf::open(&tmp, Device::Cpu).unwrap().load_model().unwrap();
    let m_gpu = Gguf::open(&tmp, Device::Gpu).unwrap().load_model().unwrap();

    // Verify SamplingArch::NemoChonk wired cleanly.
    assert_eq!(m_cpu.effective_sampling_arch(), Some(rustymetal::serve::SamplingArch::NemoChonk));
    assert_eq!(m_cpu.cache_layers(), 5);
    assert_eq!(m_cpu.moe_geometry(), (8, 2));

    let mut c_cpu = m_cpu.new_cache();
    let mut c_gpu = m_gpu.new_cache();
    let logits_cpu = m_cpu.forward(tokens, &mut c_cpu, false).unwrap();
    let logits_gpu = m_gpu.forward(tokens, &mut c_gpu, false).unwrap();
    assert_eq!(logits_cpu.dtype(), Dtype::F32, "unemb_logits_in_fp32 must produce F32 logits");
    assert_eq!(logits_gpu.to_bits().unwrap(), logits_cpu.to_bits().unwrap(), "E2E GPU vs CPU must be 0-ULP bit-identical");

    // Prefill 4 + decode 3 matches full 7-token forward bit-for-bit on GPU, and last_only slices pre-lm_head.
    let mut c_step = m_gpu.new_cache();
    let _ = m_gpu.forward(&tokens[..4], &mut c_step, true).unwrap();
    let mut last_bits = Vec::new();
    for &tok in &tokens[4..] {
        let out = m_gpu.forward(&[tok], &mut c_step, true).unwrap();
        assert_eq!(out.shape(), [1, spec.vocab]);
        last_bits = out.to_bits().unwrap();
    }
    let full_last = logits_gpu.try_slice(0, tokens.len() - 1, tokens.len()).unwrap().to_bits().unwrap();
    assert_eq!(last_bits, full_last, "incremental decode must match full prefill 0-ULP");

    // Speculative prefix capture & O(1) rewind (m * 3 GDP slicing) matches direct prefix forward 0-ULP.
    let mut c_spec = m_gpu.new_cache();
    let _ = m_gpu.forward(&tokens[..3], &mut c_spec, true).unwrap();
    let _ = c_spec.forward_speculative(&m_gpu, &tokens[3..6]).unwrap();
    c_spec.truncate_speculative(4).unwrap();
    let after_rewind = m_gpu.forward(&[tokens[4]], &mut c_spec, true).unwrap().to_bits().unwrap();

    let mut c_direct = m_gpu.new_cache();
    let _ = m_gpu.forward(&tokens[..4], &mut c_direct, true).unwrap();
    let direct_next = m_gpu.forward(&[tokens[4]], &mut c_direct, true).unwrap().to_bits().unwrap();
    assert_eq!(after_rewind, direct_next, "m*3 speculative GDP rewind must be 0-ULP bit-identical");

    // Padded B=2 hidden_states_batch_padded matches individual unpadded prefixes 0-ULP GPU == CPU.
    let r0 = &[1u32, 5, 12];
    let r1 = &[3u32, 9, 20, 7, 2];
    let batch_toks = [1u32, 5, 12, 0, 0, 3, 9, 20, 7, 2];
    let mask_vals = [0u32, 0, 0, 1, 1, 0, 0, 0, 0, 0];
    let mut bh_cpu = Vec::new();
    let mut bh_gpu = Vec::new();
    for (dev, m) in [(Device::Cpu, &m_cpu), (Device::Gpu, &m_gpu)] {
        let pm = Array::from_indices(&mask_vals, &[2, 5], dev).unwrap();
        let bh = m.hidden_states_batch_padded(&batch_toks, 2, Some(&pm)).unwrap();
        let ref0 = m.hidden_states(r0).unwrap().to_bits().unwrap();
        let ref1 = m.hidden_states(r1).unwrap().to_bits().unwrap();
        let got0 = bh.try_slice(0, 0, 1).unwrap().try_slice(1, 0, 3).unwrap().to_bits().unwrap();
        let got1 = bh.try_slice(0, 1, 2).unwrap().to_bits().unwrap();
        assert_eq!(got0, ref0, "padded batch row 0 prefix mismatch on {dev:?}");
        assert_eq!(got1, ref1, "padded batch row 1 mismatch on {dev:?}");
        if dev == Device::Cpu {
            bh_cpu = bh.to_bits().unwrap();
        } else {
            bh_gpu = bh.to_bits().unwrap();
        }
    }
    assert_eq!(bh_gpu, bh_cpu, "hidden_states_batch_padded GPU vs CPU must be 0-ULP");
}
