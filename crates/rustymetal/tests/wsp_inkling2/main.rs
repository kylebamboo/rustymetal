#![allow(clippy::unwrap_used, clippy::expect_used)] // test code

//! Slice 1 (`inkling2-wsp-and-cow-gguf`) proof suite (`approved-spec.md` §1.6–§1.7 & addendum):
//! - Smoke (a): 24-layer / 48-slot Inkling 2 looped edit (`ip = 10` -> `il = 10, 28, 40`),
//!   0-ULP rollback, APFS CoW GGUF export & 0-ULP reload.
//! - Smoke (b): ShortConv pullback sign (`-0.5` vs `-1.5`), zero-gain (`-1.0`) refusal, and
//!   empty-taps / dual-arch errors.
//! - Router simplex fixture, 48-slot worst-slot (`max`) guard rejection, `|slots| == 1` 0-ULP
//!   locator delegation, 3-pass opposing-sign cancellation, and per-layer `Experts::Dense` boundary.
//! - Mapped-file detach refusals & zero-leak accounting, panic-safe RAII probe unwind,
//!   0-ULP GPU == CPU & Fast == Exact probe parity, CoW GGUF fault matrix, and CLI proofs.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use std::path::Path;
use std::sync::RwLock;

/// Shared lock so global memory/plan-cache counter tests run exclusively (`write`) while all
/// other tests run concurrently (`read`).
pub(crate) static GLOBAL_COUNTERS_LOCK: RwLock<()> = RwLock::new(());

mod cli_and_capi;
mod detach_raii_and_cow;
mod mixed_hf_and_scoped_detach;
mod multirecord_and_domain_filter;
mod smoke_and_pullback;

pub(crate) fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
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

pub(crate) fn encode_tensor_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for block in vals.as_chunks::<32>().0 {
                let amax = reference::check::max_finite_f32(block.iter().map(|&v| v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
                out.extend_from_slice(&d_f16.to_le_bytes());
                for &v in block {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        }
        other => vec![0u8; (vals.len() / other.block_size()) * other.type_size()],
    }
}

#[derive(Clone)]
pub(crate) struct Ink2FixtureOpts {
    pub n_layers: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub loop_passes: u32,
    pub d: usize,
    pub h: usize,
    pub hkv: usize,
    pub hd: usize,
    pub n_exp: usize,
    pub top_k: usize,
    pub im: usize,
    pub quant_non_targets: bool,
    pub quant_o_proj: bool,
    /// Per-layer `true` = `Experts::Dense` float `down_exps`, `false` = Q8_0 quantized.
    pub float_moe_layers: Vec<bool>,
    pub float_ty: GgmlType,
    pub custom_attn_post_conv_last_tap: Option<(usize, Vec<f32>)>,
}

impl Ink2FixtureOpts {
    pub(crate) fn small_mixed() -> Self {
        Self {
            n_layers: 6,
            core_start: 2,
            core_end: 4,
            loop_passes: 3,
            d: 32,
            h: 4,
            hkv: 2,
            hd: 8,
            n_exp: 4,
            top_k: 2,
            im: 32,
            quant_non_targets: true,
            quant_o_proj: false,
            float_moe_layers: vec![false; 6],
            float_ty: GgmlType::BF16,
            custom_attn_post_conv_last_tap: None,
        }
    }

    /// Official 24-layer / 48-slot looped topology (`core = [6, 18) x 3`), tiny hidden width for fast tests.
    pub(crate) fn official_24l_48slot() -> Self {
        Self {
            n_layers: 24,
            core_start: 6,
            core_end: 18,
            loop_passes: 3,
            d: 32,
            h: 4,
            hkv: 2,
            hd: 8,
            n_exp: 4,
            top_k: 2,
            im: 32,
            quant_non_targets: true,
            quant_o_proj: false,
            float_moe_layers: vec![false; 24],
            float_ty: GgmlType::BF16,
            custom_attn_post_conv_last_tap: None,
        }
    }
}

pub(crate) fn write_ink2_gguf(path: &Path, o: &Ink2FixtureOpts) {
    let arch = "inkling2_loop";
    let (d, h, hkv, hd) = (o.d, o.h, o.hkv, o.hd);
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (o.n_layers, 2usize, 4usize);
    let (n_exp, top_k, im) = (o.n_exp, o.top_k, o.im);
    let (v_pad, v_unpad) = (64usize, 50usize);
    let is_swa: Vec<bool> = (0..n_layers).map(|i| i % 2 == 0).collect();

    let tok_strs: Vec<String> = (0..v_unpad)
        .map(|i| match i {
            45 => "<|message_system|>".into(),
            46 => "<|message_user|>".into(),
            47 => "<|message_model|>".into(),
            48 => "<|content_text|>".into(),
            49 => "<|content_model_end_sampling|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..v_unpad).map(|i| if i >= 45 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2-wsp".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
        (k("loop.start"), Value::U32(o.core_start as u32)),
        (k("loop.end"), Value::U32(o.core_end as u32)),
        (k("loop.count"), Value::U32(o.loop_passes)),
        (k("loop.gate_rank"), Value::U32(4)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
    ];

    let f_ty = o.float_ty;
    let w_ty = if o.quant_non_targets { GgmlType::Q8_0 } else { f_ty };
    let o_ty = if o.quant_o_proj { GgmlType::Q8_0 } else { f_ty };

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 1000u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, custom: Option<Vec<f32>>| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = match custom {
            Some(v) => v,
            None if name.ends_with("norm.weight") => {
                synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
            }
            None => synth_vals(n_el, seed, scale),
        };
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    // Embedding is float so activation dtype matches `f_ty` (preserving `w.dtype() == src_dt` for BF16/F32).
    let emb_ty = if o.quant_o_proj && o.quant_non_targets { GgmlType::Q8_0 } else { f_ty };
    add("token_embd.weight".into(), emb_ty, vec![d, v_pad], 0.5, None);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 1.0, None);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0, None);
    add("output_res_query.weight".into(), GgmlType::F32, vec![d], 0.6, None);
    add("output.weight".into(), w_ty, vec![d, v_pad], 0.4, None);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        add(p("attn_q.weight"), w_ty, vec![d, h * hd], 0.4, None);
        add(p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.4, None);
        add(p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.4, None);
        add(p("attn_output.weight"), o_ty, vec![h * hd, d], 0.4, None);
        add(p("attn_gate.weight"), w_ty, vec![d, h * hd], 0.5, None);
        add(p("attn_rel.weight"), w_ty, vec![d, h * d_rel], 0.5, None);
        add(p("attn_sink_proj.weight"), w_ty, vec![d, h], 0.7, None);
        add(p("attn_q_clip.weight"), GgmlType::F32, vec![hd, h], 1.2, None);
        add(p("attn_rel_clip.weight"), GgmlType::F32, vec![d_rel, h], 1.2, None);
        add(p("attn_rel_bias.weight"), GgmlType::F32, vec![d_rel, ext], 0.9, None);
        add(p("attn_k_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35, None);
        add(p("attn_v_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35, None);
        let custom_ap = o.custom_attn_post_conv_last_tap.as_ref().and_then(|(tl, lt)| {
            if *tl == i {
                let mut vals = vec![0.0f32; d * k_conv];
                for ch in 0..d {
                    vals[ch * k_conv + (k_conv - 1)] = lt[ch];
                }
                Some(vals)
            } else {
                None
            }
        });
        add(p("attn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35, custom_ap);
        add(p("ffn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35, None);
        if swa {
            add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0, None);
        } else {
            add(p("attn_q_inp_norm.weight"), GgmlType::F32, vec![d], 1.0, None);
            add(p("attn_k_inp_norm.weight"), GgmlType::F32, vec![d], 1.0, None);
            add(p("attn_v_inp_norm.weight"), GgmlType::F32, vec![d], 1.0, None);
            add(p("attn_k_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5, None);
            add(p("attn_v_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5, None);
        }
        if i > 0 {
            let dims = if swa { vec![d] } else { vec![d, 3] };
            add(p("attn_res_query.weight"), GgmlType::F32, dims, 0.6, None);
        }
        add(p("ffn_res_query.weight"), GgmlType::F32, vec![d], 0.6, None);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0, None);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.8, None);
        add(p("exp_probs_b.bias"), GgmlType::F32, vec![n_exp], 0.15, None);
        let moe_ty = if o.float_moe_layers.get(i).copied().unwrap_or(false) { f_ty } else { w_ty };
        add(p("ffn_gate_up_exps.weight"), moe_ty, vec![d, 2 * im, n_exp], 0.45, None);
        add(p("ffn_down_exps.weight"), moe_ty, vec![im, d, n_exp], 0.45, None);
    }

    let rank = 4usize;
    for ip in o.core_start..o.core_end {
        let p = |s: &str| format!("blk.{ip}.{s}");
        add(p("loop_msg_query.weight"), GgmlType::F32, vec![d, 4], 0.7, None);
        for nm in ["q", "k", "v", "ffn"] {
            add(p(&format!("loop_{nm}_ctrl_down.weight")), f_ty, vec![2 * d, rank], 0.5, None);
            add(p(&format!("loop_{nm}_ctrl_gain.weight")), f_ty, vec![rank, d], 0.8, None);
            add(p(&format!("loop_{nm}_ctrl_forget.weight")), f_ty, vec![rank, d], 0.5, None);
        }
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}
