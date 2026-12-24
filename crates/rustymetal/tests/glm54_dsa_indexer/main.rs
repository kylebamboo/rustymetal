#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! GLM-5.4 (`glm54-dsa-indexer-and-mtp-share`, Slice 1) verification suite:
//! - 0-ULP GPU == CPU for `Glm5IdxNorm::Layer` vs `reference::ops`, `apply_indexer_rope_4d`
//!   (partial interleaved RoPE, `rope_at_tail = false` & `true`), and
//!   `MlaQueryProj::LowRank::forward_with_resid` feeding `q_from_q_lora` + `weights_scale`.
//! - `kpool == 1` `O(T_q)` incremental cache (`qwen4_idx_k` 3-D capacity-doubled, `qwen4_idx_pool = None`)
//!   matching full-sequence prefill, `batch_decode`, and `truncate_stateless` rewind 0-ULP.
//! - `"shared"` DSA layers (`indexer == None, share_group == Some(gid)`) running `dsa_sparse_mla`
//!   (differing from dense MLA when `T_kv > topk`) and failing closed when no producer ran.
//! - MTP `index_share_for_mtp_iteration` engaging when `dsa.share_group == None`, plus
//!   `Glm5MtpState::truncate` rewind and GGUF loader validation refusals.

mod fixes;
#[path = "../support/tmp_path.rs"]
mod tmp_path;

use reference::norm::layer_norm_row;
use reference::rng::Rng;
use rustymetal::deepseek2::MlaQueryProj;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::glm5::model::{Glm5DsaIndexer, Glm5Mixer};
use rustymetal::glm5::{Glm5IdxNorm, apply_indexer_rope_4d};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::{Linear, LlamaModel, RmsNorm};
use rustymetal::rope::Scaling;
use rustymetal::{Array, Device, Error, MatmulImpl, Result};
use tmp_path::TmpPath;

fn load_gguf_bytes(tag: &str, bytes: &[u8], dev: Device) -> Result<LlamaModel> {
    let p = TmpPath::new(tag, "model.gguf");
    std::fs::write(&p, bytes).unwrap();
    Gguf::open(&p, dev)?.load_model()
}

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

/// Independent `reference::norm::layer_norm_row` CPU LayerNorm oracle (`0-ULP` reference).
fn ref_layer_norm_f32(x: &[f32], w: &[f32], b: &[f32], d: usize, eps: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(d) {
        out.extend(layer_norm_row(row, w, b, eps));
    }
    out
}

#[test]
fn glm54_idx_norm_partial_rope_and_q_resid_0ulp_gpu_eq_cpu() -> Result<()> {
    let mut r = Rng::new(5401);

    // 1. `Glm5IdxNorm::Layer` (with non-zero bias, eps = 1e-6): 0-ULP GPU == CPU == reference::ops.
    let (b, t, d) = (2usize, 5usize, 16usize);
    let eps = 1e-6f32;
    let x_v = rand_f32(&mut r, b * t * d, 2.0, 0.35);
    let w_v = rand_f32(&mut r, d, 0.5, 1.0);
    let b_v = rand_f32(&mut r, d, 0.4, -0.2);
    let ref_out = ref_layer_norm_f32(&x_v, &w_v, &b_v, d, eps);
    let ref_bits: Vec<u32> = ref_out.iter().map(|v| v.to_bits()).collect();

    for dev in [Device::Cpu, Device::Gpu] {
        let norm = Glm5IdxNorm::Layer {
            weight: Array::from_slice(&w_v, &[d], dev)?,
            bias: Array::from_slice(&b_v, &[d], dev)?,
            eps,
        };
        let x = Array::from_slice(&x_v, &[b, t, d], dev)?;
        let y = norm.forward_f32(&x)?;
        let y_bits = y.to_bits()?;
        assert_eq!(y_bits, ref_bits, "Glm5IdxNorm::Layer {dev:?} must match reference::ops 0-ULP");
    }

    // 2. `apply_indexer_rope_4d` (rope_dim = 64, head_dim = 128, traditional = true) for both
    //    `rope_at_tail = false` and `rope_at_tail = true`: 0-ULP GPU == CPU, unrotated slice bit-exact.
    let (h_idx, t_q, head_dim, rope_dim) = (2usize, 4usize, 128usize, 64usize);
    let q_v = rand_f32(&mut r, b * h_idx * t_q * head_dim, 1.0, 0.0);
    for rope_at_tail in [false, true] {
        let mut results = Vec::new();
        for dev in [Device::Cpu, Device::Gpu] {
            let x = Array::from_slice(&q_v, &[b, h_idx, t_q, head_dim], dev)?;
            let (cos, sin) =
                rustymetal::rope::scaled_tables(3, t_q, rope_dim, 10000.0, &Scaling::None, 7, dev)?;
            let y = apply_indexer_rope_4d(&x, &cos, &sin, rope_dim, true, rope_at_tail)?;
            let (nope_lo, nope_hi, pe_lo, pe_hi) =
                if rope_at_tail { (0, head_dim - rope_dim, head_dim - rope_dim, head_dim) } else { (rope_dim, head_dim, 0, rope_dim) };
            assert_eq!(
                y.try_slice(3, nope_lo, nope_hi)?.to_bits()?,
                x.try_slice(3, nope_lo, nope_hi)?.to_bits()?,
                "unrotated slice must be 0-ULP identical (rope_at_tail={rope_at_tail}, {dev:?})"
            );
            assert_ne!(
                y.try_slice(3, pe_lo, pe_hi)?.to_bits()?,
                x.try_slice(3, pe_lo, pe_hi)?.to_bits()?,
                "rotated slice must actually rotate (rope_at_tail={rope_at_tail}, {dev:?})"
            );
            results.push(y.to_bits()?);
        }
        assert_eq!(results[0], results[1], "apply_indexer_rope_4d GPU == CPU 0-ULP (tail={rope_at_tail})");
    }

    // Invalid rope_dim refusals (0, odd, > head_dim) -> Error::InvalidArgument.
    let x_cpu = Array::from_slice(&q_v, &[b, h_idx, t_q, head_dim], Device::Cpu)?;
    let (cos2, sin2) = rustymetal::rope::scaled_tables(0, t_q, 2, 10000.0, &Scaling::None, t_q as u64, Device::Cpu)?;
    for bad_rd in [0usize, 63, 130] {
        let err = apply_indexer_rope_4d(&x_cpu, &cos2, &sin2, bad_rd, true, false).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "rope_dim={bad_rd}: got {err:?}");
    }

    // 3. `MlaQueryProj::LowRank::forward_with_resid` feeding `Glm5DsaIndexer::select_with_resid`
    //    with `q_lora_rank (24) != hidden_size (48)`, `q_from_q_lora = true`, `weights_scale = 1/64`.
    let (hid, q_rank, q_out, idx_h, idx_d, idx_rd) = (48usize, 24usize, 32usize, 4usize, 32usize, 16usize);
    let h_v = rand_f32(&mut r, 6 * hid, 0.5, 0.0);
    let qa_w = rand_f32(&mut r, q_rank * hid, 0.2, 0.0);
    let qan_w = rand_f32(&mut r, q_rank, 0.1, 1.0);
    let qb_w = rand_f32(&mut r, q_out * q_rank, 0.2, 0.0);
    let iq_w = rand_f32(&mut r, idx_h * idx_d * q_rank, 0.2, 0.0);
    let ik_w = rand_f32(&mut r, idx_d * hid, 0.2, 0.0);
    let ikn_w = rand_f32(&mut r, idx_d, 0.1, 1.0);
    let ikn_b = rand_f32(&mut r, idx_d, 0.1, 0.05);
    let ihw_w = rand_f32(&mut r, idx_h * hid, 0.2, 0.0);

    let run_on = |dev: Device, w_scale: f32| -> Result<(Vec<u32>, Vec<u32>, Vec<u32>)> {
        let q_proj = MlaQueryProj::LowRank {
            q_a: Linear::Dense { w: Array::from_slice(&qa_w, &[q_rank, hid], dev)?, bias: None },
            q_a_norm: RmsNorm::new(Array::from_slice(&qan_w, &[q_rank], dev)?, 1e-6),
            q_b: Linear::Dense { w: Array::from_slice(&qb_w, &[q_out, q_rank], dev)?, bias: None },
        };
        let indexer = Glm5DsaIndexer {
            q_proj: Linear::Dense { w: Array::from_slice(&iq_w, &[idx_h * idx_d, q_rank], dev)?, bias: None },
            k_proj: Linear::Dense { w: Array::from_slice(&ik_w, &[idx_d, hid], dev)?, bias: None },
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: Array::from_slice(&ikn_w, &[idx_d], dev)?,
                bias: Array::from_slice(&ikn_b, &[idx_d], dev)?,
                eps: 1e-6,
            }),
            head_weights: Linear::Dense { w: Array::from_slice(&ihw_w, &[idx_h, hid], dev)?, bias: None },
            num_heads: idx_h,
            head_dim: idx_d,
            topk: 3,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora: true,
            weights_scale: w_scale,
            score_scale: 1.0,
            hadamard: false,
            rope_dim: idx_rd,
            rope_traditional: true,
            rope_at_tail: false,
        };
        let h_in = Array::from_slice(&h_v, &[1, 6, hid], dev)?;
        let (q_raw, q_resid) = q_proj.forward_with_resid(&h_in, MatmulImpl::Exact)?;
        assert!(q_resid.is_some());
        // Missing `q_resid` when `q_from_q_lora == true` must fail closed with InvalidArgument.
        let miss = indexer.select_with_resid(&h_in, None, None, 0, 10000.0, &Scaling::None, 6, MatmulImpl::Exact);
        assert!(matches!(miss, Err(Error::InvalidArgument(_))));

        let (topk, k_store, k_pool) = indexer.select_with_resid(
            &h_in,
            q_resid.as_ref(),
            None,
            0,
            10000.0,
            &Scaling::None,
            6,
            MatmulImpl::Exact,
        )?;
        assert!(k_pool.is_none(), "kpool == 1 must leave k_pool = None");
        assert_eq!(k_store.shape(), &[1, 64, idx_d], "kpool == 1 must store 3-D capacity-doubled buffer");

        // Cross the 64 -> 128 capacity-doubling boundary via incremental `append_idx_3d` (6 + 58 + 2 = 66).
        let mut h_long = Vec::with_capacity(66 * hid);
        for rep in 0..11 {
            let scale = 1.0f32 + 0.05 * (rep as f32);
            h_long.extend(h_v.iter().map(|&v| v * scale));
        }
        let h_66 = Array::from_slice(&h_long, &[1, 66, hid], dev)?;
        let (_, qr_66) = q_proj.forward_with_resid(&h_66, MatmulImpl::Exact)?;
        let (tk_66_full, k_66_full, kp_66_full) = indexer.select_with_resid(
            &h_66, qr_66.as_ref(), None, 0, 10000.0, &Scaling::None, 66, MatmulImpl::Exact,
        )?;
        assert!(kp_66_full.is_none());
        assert_eq!(k_66_full.shape(), &[1, 128, idx_d]);

        let h_a = h_66.try_slice(1, 0, 64)?;
        let h_b = h_66.try_slice(1, 64, 66)?;
        let (_, qr_a) = q_proj.forward_with_resid(&h_a, MatmulImpl::Exact)?;
        let (_, qr_b) = q_proj.forward_with_resid(&h_b, MatmulImpl::Exact)?;
        let (_, k_64, _) = indexer.select_with_resid(
            &h_a, qr_a.as_ref(), None, 0, 10000.0, &Scaling::None, 64, MatmulImpl::Exact,
        )?;
        assert_eq!(k_64.shape(), &[1, 64, idx_d]);
        let (tk_66_inc, k_66_inc, kp_66_inc) = indexer.select_with_resid(
            &h_b, qr_b.as_ref(), Some(&k_64), 64, 10000.0, &Scaling::None, 66, MatmulImpl::Exact,
        )?;
        assert!(kp_66_inc.is_none());
        assert_eq!(k_66_inc.shape(), &[1, 128, idx_d], "crossing 64 must double cap to 128");
        assert_eq!(
            k_66_inc.try_slice(1, 0, 66)?.to_bits()?,
            k_66_full.try_slice(1, 0, 66)?.to_bits()?,
            "cap 64 -> 128 doubling must preserve 0-ULP key history"
        );
        assert_eq!(
            tk_66_inc.to_bits()?,
            tk_66_full.try_slice(1, 64, 66)?.to_bits()?,
            "cap 64 -> 128 doubling must match full prefill topk 0-ULP"
        );

        Ok((q_raw.to_bits()?, topk.to_bits()?, k_store.try_slice(1, 0, 6)?.to_bits()?))
    };

    let cpu_pos = run_on(Device::Cpu, 1.0 / 64.0)?;
    let gpu_pos = run_on(Device::Gpu, 1.0 / 64.0)?;
    assert_eq!(cpu_pos, gpu_pos, "MlaQueryProj::forward_with_resid + Glm5DsaIndexer GPU == CPU 0-ULP");

    let cpu_neg = run_on(Device::Cpu, -1.0 / 64.0)?;
    assert_ne!(cpu_pos.1, cpu_neg.1, "weights_scale must affect topk scoring");
    Ok(())
}

struct Glm54SynthOpts<'a> {
    seed: u64,
    indexer_types: &'a [&'a str],
    share_groups_override: Option<&'a [i32]>,
    include_k_norm_bias: bool,
    q_in_override: Option<usize>,
    rope_dim: usize,
    mtp_layers: usize,
    index_share_for_mtp: bool,
}

fn build_synthetic_glm54_gguf(opts: &Glm54SynthOpts<'_>) -> Result<Vec<u8>> {
    let mut r = Rng::new(opts.seed);
    let arch = "glm5next";
    let (vocab, d, h) = (48usize, 48usize, 4usize);
    let (d_c, d_nope, d_r, d_v, q_rank) = (24usize, 12usize, 12usize, 12usize, 24usize);
    let (idx_h, idx_d, idx_topk, idx_kpool) = (4usize, 32usize, 4usize, 1usize);
    let n_layers = opts.indexer_types.len();
    let total_blocks = n_layers + opts.mtp_layers;
    let ff = 64usize;

    let layer_types: Vec<String> = vec!["dsa".into(); n_layers];
    let mut md: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(total_blocks as u32)),
        (format!("{arch}.embedding_length"), Value::U32(d as u32)),
        (format!("{arch}.attention.head_count"), Value::U32(h as u32)),
        (format!("{arch}.attention.head_count_kv"), Value::U32(1)),
        (format!("{arch}.attention.key_length"), Value::U32((d_nope + d_r) as u32)),
        (format!("{arch}.attention.value_length"), Value::U32(d_v as u32)),
        (format!("{arch}.attention.kv_lora_rank"), Value::U32(d_c as u32)),
        (format!("{arch}.attention.q_lora_rank"), Value::U32(q_rank as u32)),
        (format!("{arch}.rope.dimension_count"), Value::U32(d_r as u32)),
        (format!("{arch}.rope.freq_base"), Value::F32(10000.0)),
        (format!("{arch}.attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (format!("{arch}.layer_types"), Value::Array(ArrayValue::String(layer_types))),
        (format!("{arch}.hc_mult"), Value::U32(1)),
        (format!("{arch}.attention.index_head_count"), Value::U32(idx_h as u32)),
        (format!("{arch}.attention.index_head_dim"), Value::U32(idx_d as u32)),
        (format!("{arch}.attention.index_rope_dim"), Value::U32(opts.rope_dim as u32)),
        (format!("{arch}.attention.indexer_rope_interleave"), Value::Bool(true)),
        (format!("{arch}.attention.index_k_norm_eps"), Value::F32(1e-6)),
        (format!("{arch}.attention.index_weights_scale"), Value::F32(1.0 / 64.0)),
        (format!("{arch}.attention.index_topk"), Value::U32(idx_topk as u32)),
        (format!("{arch}.attention.index_kpool"), Value::U32(idx_kpool as u32)),
        (format!("{arch}.attention.index_kpool_always_select_tail"), Value::Bool(false)),
        (format!("{arch}.attention.index_share_for_mtp_iteration"), Value::Bool(opts.index_share_for_mtp)),
        (format!("{arch}.feed_forward_length"), Value::U32(ff as u32)),
    ];
    if opts.mtp_layers > 0 {
        md.push((format!("{arch}.nextn_predict_layers"), Value::U32(opts.mtp_layers as u32)));
    }
    if let Some(sg) = opts.share_groups_override {
        md.push((format!("{arch}.attention.index_share_groups"), Value::Array(ArrayValue::I32(sg.to_vec()))));
    } else {
        let it_vals: Vec<String> = opts.indexer_types.iter().map(|&s| s.to_string()).collect();
        md.push((format!("{arch}.attention.indexer_types"), Value::Array(ArrayValue::String(it_vals))));
    }

    let mut specs: Vec<TensorSpec> = Vec::new();
    let mut blobs: Vec<Vec<u8>> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let data = rand_f32(&mut r, n, scale, center);
        let mut dims = shape.to_vec();
        dims.reverse();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        blobs.push(f32_bytes(&data));
    };

    add("token_embd.weight".into(), &[vocab, d], 0.35, 0.0);
    add("output_norm.weight".into(), &[d], 0.1, 1.0);
    add("output.weight".into(), &[vocab, d], 0.25, 0.0);

    let q_in = opts.q_in_override.unwrap_or(q_rank);
    for (i, &kind) in opts.indexer_types.iter().enumerate() {
        let p = format!("blk.{i}");
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.2, 0.0);
        add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
        add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
        add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
        add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.2, 0.0);
        if kind == "full" {
            add(format!("{p}.indexer_q.weight"), &[idx_h * idx_d, q_in], 0.25, 0.0);
            add(format!("{p}.indexer_k.weight"), &[idx_d, d], 0.25, 0.0);
            add(format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
            if opts.include_k_norm_bias {
                add(format!("{p}.indexer_k_norm.bias"), &[idx_d], 0.15, 0.05);
            }
            add(format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.25, 0.0);
        }
        add(format!("{p}.ffn_gate.weight"), &[ff, d], 0.2, 0.0);
        add(format!("{p}.ffn_up.weight"), &[ff, d], 0.2, 0.0);
        add(format!("{p}.ffn_down.weight"), &[d, ff], 0.2, 0.0);
    }

    for m in 0..opts.mtp_layers {
        let p = format!("blk.{}", n_layers + m);
        add(format!("{p}.nextn.enorm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.nextn.hnorm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.nextn.eh_proj.weight"), &[d, 2 * d], 0.2, 0.0);
        add(format!("{p}.attn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.ffn_norm.weight"), &[d], 0.1, 1.0);
        add(format!("{p}.attn_q_a.weight"), &[q_rank, d], 0.2, 0.0);
        add(format!("{p}.attn_q_a_norm.weight"), &[q_rank], 0.1, 1.0);
        add(format!("{p}.attn_q_b.weight"), &[h * (d_nope + d_r), q_rank], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_mqa.weight"), &[d_c + d_r, d], 0.2, 0.0);
        add(format!("{p}.attn_kv_a_norm.weight"), &[d_c], 0.1, 1.0);
        add(format!("{p}.attn_k_b.weight"), &[h, d_c, d_nope], 0.2, 0.0);
        add(format!("{p}.attn_v_b.weight"), &[h, d_v, d_c], 0.2, 0.0);
        add(format!("{p}.attn_output.weight"), &[d, h * d_v], 0.2, 0.0);
        add(format!("{p}.indexer_q.weight"), &[idx_h * idx_d, q_in], 0.25, 0.0);
        add(format!("{p}.indexer_k.weight"), &[idx_d, d], 0.25, 0.0);
        add(format!("{p}.indexer_k_norm.weight"), &[idx_d], 0.1, 1.0);
        if opts.include_k_norm_bias {
            add(format!("{p}.indexer_k_norm.bias"), &[idx_d], 0.15, 0.05);
        }
        add(format!("{p}.indexer_weights.weight"), &[idx_h, d], 0.25, 0.0);
        add(format!("{p}.ffn_gate.weight"), &[ff, d], 0.2, 0.0);
        add(format!("{p}.ffn_up.weight"), &[ff, d], 0.2, 0.0);
        add(format!("{p}.ffn_down.weight"), &[d, ff], 0.2, 0.0);
    }

    let mut buf = Vec::new();
    let mut w = GgufWriter::new(&mut buf, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(buf)
}

#[test]
fn glm54_kpool1_incremental_prefill_batch_and_rewind_0ulp() -> Result<()> {
    let bytes = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5402,
        indexer_types: &["full", "shared"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 0,
        index_share_for_mtp: false,
    })?;
    let tokens = [3u32, 7, 11, 2, 19, 5, 23, 13, 29, 17]; // T = 10 > topk = 4

    let mut prefill_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let model = load_gguf_bytes("glm54-kpool1", &bytes, dev)?;
        let g5 = model.glm5.as_ref().unwrap();
        assert_eq!(g5.config.index_share_groups, vec![Some(0), Some(0)]);
        assert_eq!(g5.config.index_rope_dim, 16);
        assert!(g5.config.index_rope_traditional);
        assert_eq!(g5.config.index_k_norm_eps, 1e-6);
        assert_eq!(g5.config.index_weights_scale, 1.0 / 64.0);
        match &g5.layers[0].mixer {
            Glm5Mixer::Dsa(dsa) => {
                let idx = dsa.indexer.as_ref().unwrap();
                assert!(idx.q_from_q_lora);
                assert!(matches!(idx.k_norm, Some(Glm5IdxNorm::Layer { .. })));
            }
            _ => panic!("expected DSA layer 0"),
        }
        match &g5.layers[1].mixer {
            Glm5Mixer::Dsa(dsa) => {
                assert!(dsa.indexer.is_none());
                assert_eq!(dsa.share_group, Some(0));
            }
            _ => panic!("expected shared DSA layer 1"),
        }

        // 1. Full-sequence prefill (0-ULP reference).
        let mut c_full = model.new_cache_with(KvCacheConfig::default())?;
        let logits_full = model.forward(&tokens, &mut c_full, false)?;
        let full_b = logits_full.to_bits()?;
        let (ik0, ip0) = c_full.index_stores(0);
        assert_eq!(ik0.unwrap().shape(), &[1, 64, 32], "kpool==1 idx_k must be 3-D capacity-doubled");
        assert!(ip0.is_none(), "kpool==1 idx_pool must be None");
        let (ik1, ip1) = c_full.index_stores(1);
        assert!(ik1.is_none() && ip1.is_none(), "shared layer owns no idx cache");

        // 2. Step-by-step incremental decode `1 + 1 + ... + 1` crossing `T_kv <= topk` (4) -> `T_kv = 10`
        //    must match full prefill 0-ULP!
        let mut c_inc = model.new_cache_with(KvCacheConfig::default())?;
        let mut step_rows = Vec::new();
        for &tok in &tokens {
            let row = model.forward(&[tok], &mut c_inc, false)?;
            step_rows.extend(row.to_bits()?);
        }
        assert_eq!(step_rows, full_b, "{dev:?}: kpool==1 1-by-1 incremental decode must match prefill 0-ULP");

        // 3. `KvCache::truncate_stateless` rewind from 10 -> 5 then re-decode 5..10 matches 0-ULP!
        c_inc.truncate_stateless(5)?;
        let mut rew_rows = Vec::new();
        for &tok in &tokens[5..] {
            rew_rows.extend(model.forward(&[tok], &mut c_inc, false)?.to_bits()?);
        }
        let vocab = model.config.vocab_size;
        assert_eq!(
            rew_rows,
            full_b[5 * vocab..],
            "{dev:?}: truncate_stateless(5) + re-decode must match original 0-ULP"
        );

        // 4. Ragged `batch_decode` (`forward_batch_tokens_selected`) matches single-slot 0-ULP!
        let mut s0_ref = model.new_cache_with(KvCacheConfig::default())?;
        let mut s1_ref = model.new_cache_with(KvCacheConfig::default())?;
        let mut s0_bat = model.new_cache_with(KvCacheConfig::default())?;
        let mut s1_bat = model.new_cache_with(KvCacheConfig::default())?;
        let _ = model.forward(&tokens[..5], &mut s0_ref, true)?;
        let _ = model.forward(&tokens[..8], &mut s1_ref, true)?;
        let _ = model.forward(&tokens[..5], &mut s0_bat, true)?;
        let _ = model.forward(&tokens[..8], &mut s1_bat, true)?;
        let r0 = model.forward(&tokens[5..6], &mut s0_ref, false)?.to_bits()?;
        let r1 = model.forward(&tokens[8..10], &mut s1_ref, false)?.to_bits()?;
        let mut refs = [&mut s0_bat, &mut s1_bat];
        let b_out = model.forward_batch_tokens_selected(
            &[&tokens[5..6], &tokens[8..10]],
            &mut refs,
            false,
            &[true, true],
        )?;
        let b_bits = b_out.to_bits()?;
        let mut want_b = r0;
        want_b.extend(r1);
        assert_eq!(b_bits, want_b, "{dev:?}: ragged batch_decode must match single-slot 0-ULP");

        prefill_bits.push(full_b);
    }
    assert_eq!(prefill_bits[0], prefill_bits[1], "GLM-5.4 kpool==1 + shared layer GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_shared_layer_sparse_mla_and_refusals() -> Result<()> {
    // 1. `"shared"` layer (`indexer: None, share_group: Some(0)`) MUST run `dsa_sparse_mla`
    //    using layer 0's `topk_idx` and differ from dense MLA (`share_group: None`) when T_kv > topk.
    let shared_bytes = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5403,
        indexer_types: &["full", "shared"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 0,
        index_share_for_mtp: false,
    })?;
    let dense_bytes = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5403,
        indexer_types: &["full", "none"],
        share_groups_override: Some(&[0, -1]),
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 0,
        index_share_for_mtp: false,
    })?;
    let tokens = [1u32, 4, 9, 2, 15, 6, 21, 8, 27, 10]; // T = 10 > topk = 4
    let m_shared = load_gguf_bytes("glm54-shared", &shared_bytes, Device::Cpu)?;
    let m_dense = load_gguf_bytes("glm54-dense", &dense_bytes, Device::Cpu)?;

    let mut c_s = m_shared.new_cache_with(KvCacheConfig::default())?;
    let mut c_d = m_dense.new_cache_with(KvCacheConfig::default())?;
    let out_s = m_shared.forward(&tokens, &mut c_s, true)?.to_bits()?;
    let out_d = m_dense.forward(&tokens, &mut c_d, true)?.to_bits()?;
    assert_ne!(
        out_s, out_d,
        "shared DSA layer 1 must run dsa_sparse_mla (differing from dense MLA when T_kv > topk)"
    );

    // Also verify in `batch_decode`:
    let mut bs0 = m_shared.new_cache_with(KvCacheConfig::default())?;
    let mut bd0 = m_dense.new_cache_with(KvCacheConfig::default())?;
    let _ = m_shared.forward(&tokens[..8], &mut bs0, true)?;
    let _ = m_dense.forward(&tokens[..8], &mut bd0, true)?;
    let mut r_s = [&mut bs0];
    let mut r_d = [&mut bd0];
    let b_s = m_shared.forward_batch_tokens_selected(&[&tokens[8..10]], &mut r_s, false, &[true])?.to_bits()?;
    let b_d = m_dense.forward_batch_tokens_selected(&[&tokens[8..10]], &mut r_d, false, &[true])?.to_bits()?;
    assert_ne!(b_s, b_d, "shared DSA layer 1 in batch_decode must run dsa_sparse_mla, not dense MLA");

    // 2. Shared layer executed BEFORE its share_group producer must fail closed with pinned string
    //    in BOTH `forward` and `batch_decode`.
    let want_err = "DSA shared layer executed before its share_group producer populated indices";
    let mut m_bad = load_gguf_bytes("glm54-bad-order", &shared_bytes, Device::Cpu)?;
    if let Glm5Mixer::Dsa(dsa) = &mut m_bad.glm5.as_mut().unwrap().layers[0].mixer {
        dsa.indexer = None;
        dsa.share_group = Some(0);
    }
    let mut cb = m_bad.new_cache_with(KvCacheConfig::default())?;
    let err_fwd = m_bad.forward(&tokens[..3], &mut cb, false).unwrap_err();
    assert_eq!(err_fwd, Error::InvalidArgument(want_err.into()));
    let mut cb2 = m_bad.new_cache_with(KvCacheConfig::default())?;
    let mut r_bad = [&mut cb2];
    let err_bat = m_bad
        .forward_batch_tokens_selected(&[&tokens[..3]], &mut r_bad, false, &[true])
        .unwrap_err();
    assert_eq!(err_bat, Error::InvalidArgument(want_err.into()));

    // 3. Loader refusals: leading `"shared"` in `indexer_types`, mismatched `indexer_q` in_features,
    //    and invalid `index_rope_dim` (0, odd, > head_dim).
    let bad_it = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5404,
        indexer_types: &["shared", "full"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 0,
        index_share_for_mtp: false,
    })?;
    let e_it = load_gguf_bytes("glm54-bad-it", &bad_it, Device::Cpu).err().unwrap();
    assert!(matches!(e_it, Error::InvalidArgument(_)), "leading shared must return InvalidArgument, got {e_it:?}");

    let bad_qin = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5405,
        indexer_types: &["full"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: Some(36), // != hidden_size (48) && != q_lora_rank (24)
        rope_dim: 16,
        mtp_layers: 0,
        index_share_for_mtp: false,
    })?;
    let e_qin = load_gguf_bytes("glm54-bad-qin", &bad_qin, Device::Cpu).err().unwrap();
    assert!(matches!(e_qin, Error::InvalidArgument(_)), "bad q_proj in_dim must return InvalidArgument, got {e_qin:?}");

    for bad_rd in [0usize, 15, 34] {
        let bad_rope = build_synthetic_glm54_gguf(&Glm54SynthOpts {
            seed: 5406,
            indexer_types: &["full"],
            share_groups_override: None,
            include_k_norm_bias: true,
            q_in_override: None,
            rope_dim: bad_rd,
            mtp_layers: 0,
            index_share_for_mtp: false,
        })?;
        let e_rd = load_gguf_bytes("glm54-bad-rd", &bad_rope, Device::Cpu).err().unwrap();
        assert!(matches!(e_rd, Error::InvalidArgument(_)), "rope_dim={bad_rd}: got {e_rd:?}");
    }
    Ok(())
}

#[test]
fn glm54_mtp_index_share_none_group_and_kpool1_truncate_0ulp() -> Result<()> {
    let bytes_share = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5407,
        indexer_types: &["full", "shared"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 1,
        index_share_for_mtp: true,
    })?;
    let bytes_noshare = build_synthetic_glm54_gguf(&Glm54SynthOpts {
        seed: 5407,
        indexer_types: &["full", "shared"],
        share_groups_override: None,
        include_k_norm_bias: true,
        q_in_override: None,
        rope_dim: 16,
        mtp_layers: 1,
        index_share_for_mtp: false,
    })?;
    let prompt = [2u32, 5, 9, 14, 18, 21, 25, 30]; // len 8 > topk 4

    let mut gpu_cpu_drafts = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let mut m_sh = load_gguf_bytes("glm54-mtp-sh", &bytes_share, dev)?;
        let mut m_no = load_gguf_bytes("glm54-mtp-no", &bytes_noshare, dev)?;

        // Explicitly clear `dsa.share_group = None` on the MTP block to test the Section 1.4 fix!
        m_sh.glm5.as_mut().unwrap().mtp.as_mut().unwrap().blocks[0].dsa.share_group = None;
        m_no.glm5.as_mut().unwrap().mtp.as_mut().unwrap().blocks[0].dsa.share_group = None;

        let mut c_sh = m_sh.new_cache_with(KvCacheConfig::default())?;
        let mut c_no = m_no.new_cache_with(KvCacheConfig::default())?;
        c_sh.set_mtp_capture(true);
        c_no.set_mtp_capture(true);
        let _ = m_sh.forward(&prompt, &mut c_sh, true)?;
        let _ = m_no.forward(&prompt, &mut c_no, true)?;
        let h_sh = c_sh.take_mtp_hidden().unwrap();
        let h_no = c_no.take_mtp_hidden().unwrap();
        assert_eq!(h_sh.to_bits()?, h_no.to_bits()?);

        let mtp_sh = m_sh.glm5.as_ref().unwrap().mtp.as_ref().unwrap();
        let mtp_no = m_no.glm5.as_ref().unwrap().mtp.as_ref().unwrap();
        let mut st_sh = mtp_sh.new_state(KvCacheConfig::default());
        let mut st_no = mtp_no.new_state(KvCacheConfig::default());

        // Verified positions: populate_state_only always runs the block's own indexer.
        mtp_sh.populate_state_only(&m_sh, &h_sh.try_slice(1, 0, prompt.len() - 1)?, &prompt[1..], &mut st_sh)?;
        mtp_no.populate_state_only(&m_no, &h_no.try_slice(1, 0, prompt.len() - 1)?, &prompt[1..], &mut st_no)?;
        assert_eq!(st_sh.len(), prompt.len() - 1);
        assert_eq!(st_sh.block_kv(0).unwrap().to_bits()?, st_no.block_kv(0).unwrap().to_bits()?);

        let h_last = h_sh.try_slice(1, prompt.len() - 1, prompt.len())?;
        let draft_sh = mtp_sh.propose_draft_with_sampling(&m_sh, &h_last, 11, &mut st_sh, &[], 3, None, None, 0.0)?;
        assert_eq!(draft_sh.len(), 3);
        assert_eq!(st_sh.len(), prompt.len(), "propose appends 1 verified position and rewinds draft steps");

        // Rewind via `Glm5MtpState::truncate`, re-populate, and re-propose -> exact same draft!
        st_sh.truncate(4);
        assert_eq!(st_sh.len(), 4);
        mtp_sh.populate_state_only(&m_sh, &h_sh.try_slice(1, 4, prompt.len() - 1)?, &prompt[5..], &mut st_sh)?;
        let draft_after_trunc =
            mtp_sh.propose_draft_with_sampling(&m_sh, &h_last, 11, &mut st_sh, &[], 3, None, None, 0.0)?;
        assert_eq!(draft_after_trunc, draft_sh, "{dev:?}: Glm5MtpState::truncate + re-populate must match 0-ULP");
        gpu_cpu_drafts.push(draft_sh);
    }
    assert_eq!(gpu_cpu_drafts[0], gpu_cpu_drafts[1], "MTP kpool==1 GPU == CPU draft parity");
    Ok(())
}
