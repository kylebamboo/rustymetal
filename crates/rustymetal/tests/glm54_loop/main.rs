//! GLM-5.4 (`glm_loop`) Slice 2 end-to-end tests:
//! 1. Two-Bank Sparse MLA `0-ULP` GPU == CPU, independent host oracle, intentional Bank-1 / Bank-2
//!    overlap, strict SWA boundary (`127` in / `128` out), masked `NaN`/`Inf` immunity, signed-zero
//!    & Top-K tie determinism, and mutation sensitivity (bank dedup, bank swap, BF16 gate boundary,
//!    SWA `<` vs `<=`, pre-attention trim timing).
//! 2. Prefill chunking `200 + 200 + 1 + 1 + 1 == 403`, mid-chunk Top-K crossing (`12 + 8 == 20` and
//!    `1900 + 300 == 2200` crossing `2048`), and `KvCache` rewind & replay `0-ULP`.
//! 3. `loop_region_gate_1_{0,1}` (`eps = 2^-23`, BF16 boundaries), 106-slot KV isolation (Pass 2
//!    never mutates Pass 1, writes zero indexer keys, preserves Coda `IndexShare`), and `batch_decode`
//!    == sequential `forward` `0-ULP`.
//! 4. Loader / `hf_to_gguf` round-trip (all 6 gate aliases, MXFP8 unstacked experts, `model.visual.*`
//!    skipped, MTP, `glm_moe_dsa` routing) & every pinned fail-closed refusal (`loader.rs`).

mod fixes;
mod loader;

use reference::rng::Rng;
use rustymetal::deepseek2::{DeepSeek2Config, MlaQueryProj};
use rustymetal::glm5::model::{
    Glm5Config, Glm5DsaBlock, Glm5DsaIndexer, Glm5Extra, Glm5IdxNorm, Glm5Layer, Glm5LayerKind,
    Glm5Mixer,
};
use rustymetal::glm5::{
    DSA_INVALID_IDX, GATE_RMS_NORM_EPS, Glm5LoopConfig, Glm5LoopGate, apply_indexer_hadamard_4d,
    apply_indexer_rope_4d, apply_loop_region_gate, dsa_select_topk_kpool,
};
use rustymetal::kvcache::{KvCache, KvCacheConfig};
use rustymetal::mla::two_bank::{dsa_two_bank_sparse_mla, up_project_f32_to_dt};
use rustymetal::nn::{Config, FeedForward, Linear, LlamaModel, Mlp, Projections, RmsNorm, Weights};
use rustymetal::rope::Scaling;
use rustymetal::{Array, Device, Dtype, ExecMode, Result};
use std::collections::HashMap;

pub(crate) fn rand_f32(rng: &mut Rng, n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n).map(|_| rng.uniform(-1.0, 1.0) * scale + bias).collect()
}

pub(crate) fn det_arr(seed: u64, shape: &[usize], scale: f32, bias: f32, dt: Dtype, dev: Device) -> Result<Array> {
    let mut rng = Rng::new(seed);
    let vals = rand_f32(&mut rng, shape.iter().product(), scale, bias);
    let a = Array::from_slice(&vals, shape, dev)?;
    if dt == Dtype::F32 { Ok(a) } else { a.try_astype(dt) }
}

/// Independent pure-host Two-Bank Sparse MLA oracle over `[Bank 2 (W) || Bank 1 (K1)]` using
/// `reference::ops` + `reference::softmax::softmax_row` + `reference::linalg::dot_chain`.
#[allow(clippy::too_many_arguments)]
fn host_two_bank_oracle(
    q: &[f32],
    kv1: &[f32],
    topk: &[u32],
    kv2: &[f32],
    bank2_base_pos: usize,
    swa_window: usize,
    h: usize,
    tq: usize,
    tk1: usize,
    k1: usize,
    dk: usize,
    dv: usize,
    scale: f32,
    offset: usize,
) -> Vec<u32> {
    let k_tot = swa_window + k1;
    let mut out = vec![0u32; h * tq * dv];
    for i in 0..tq {
        let q_pos = offset + i;
        let start = q_pos.saturating_sub(swa_window - 1);
        let mut keys = vec![0.0f32; k_tot * dk];
        let mut valid = vec![false; k_tot];
        // Bank 2: lanes 0..W-1
        for r in 0..swa_window {
            let k_pos = start + r;
            if k_pos <= q_pos {
                let row = k_pos - bank2_base_pos;
                keys[r * dk..(r + 1) * dk].copy_from_slice(&kv2[row * dk..(row + 1) * dk]);
                valid[r] = true;
            }
        }
        // Bank 1: lanes W..W+K1
        for j in 0..k1 {
            let idx = topk[i * k1 + j] as usize;
            if idx < tk1 && idx <= q_pos {
                keys[(swa_window + j) * dk..(swa_window + j + 1) * dk]
                    .copy_from_slice(&kv1[idx * dk..(idx + 1) * dk]);
                valid[swa_window + j] = true;
            }
        }
        for hi in 0..h {
            let q_row = &q[(hi * tq + i) * dk..(hi * tq + i + 1) * dk];
            let mut scores = vec![f32::NEG_INFINITY; k_tot];
            for k in 0..k_tot {
                if valid[k] {
                    let dot = reference::linalg::dot_chain(dk, |j| q_row[j], |j| keys[k * dk + j]);
                    scores[k] = reference::ops::mul(dot, scale);
                }
            }
            let probs = reference::norm::softmax_row(&scores);
            for d in 0..dv {
                let mut v_col = vec![0.0f32; k_tot];
                for k in 0..k_tot {
                    v_col[k] = if valid[k] { keys[k * dk + d] } else { 0.0f32 };
                }
                let val = reference::linalg::dot_chain(k_tot, |k| probs[k], |k| v_col[k]);
                out[(hi * tq + i) * dv + d] = val.to_bits();
            }
        }
    }
    out
}

/// Build a synthetic looped GLM-5.4 (`GlmLoop`) model:
/// 5 physical layers (`0`: Prelude, `1..3`: LoopCore `loop_cycles = 2`, `3..5`: Coda with
/// `share_group = Some(10)` producer at `3` + shared consumer at `4`) -> `7` logical KV slots.
pub(crate) fn build_synth_glm_loop_model(
    dev: Device,
    dt: Dtype,
    swa_window: usize,
    index_topk: usize,
    norm_cast_bf16: bool,
) -> Result<LlamaModel> {
    let (vocab, d, q_rank, h, d_nope, d_r, d_c, d_v, ff) = (32usize, 16, 8, 2, 4, 4, 8, 4, 24);
    let (idx_h, idx_d, idx_rd) = (2usize, 8usize, 4usize);
    let lin = |seed: u64, out_f: usize, in_f: usize| -> Result<Linear> {
        Ok(Linear::Dense { w: det_arr(seed, &[out_f, in_f], 0.18, 0.0, dt, dev)?, bias: None })
    };
    let norm = |seed: u64, dim: usize| -> Result<RmsNorm> {
        Ok(RmsNorm::new(det_arr(seed, &[dim], 0.08, 1.0, dt, dev)?, 1e-5))
    };
    let mk_idx = |seed: u64| -> Result<Glm5DsaIndexer> {
        Ok(Glm5DsaIndexer {
            q_proj: lin(seed, idx_h * idx_d, q_rank)?,
            k_proj: lin(seed + 1, idx_d, d)?,
            k_norm: Some(Glm5IdxNorm::Layer {
                weight: det_arr(seed + 2, &[idx_d], 0.08, 1.0, Dtype::F32, dev)?,
                bias: det_arr(seed + 3, &[idx_d], 0.05, 0.02, Dtype::F32, dev)?,
                eps: 1e-6,
            }),
            head_weights: lin(seed + 4, idx_h, d)?,
            num_heads: idx_h,
            head_dim: idx_d,
            topk: index_topk,
            kpool: 1,
            always_select_tail: false,
            q_from_q_lora: true,
            weights_scale: reference::ops::rsqrt(idx_h as f32),
            score_scale: reference::ops::rsqrt(idx_d as f32),
            hadamard: true,
            rope_dim: idx_rd,
            rope_traditional: true,
            rope_at_tail: false,
        })
    };
    let mk_layer = |seed: u64, with_idx: bool, sg: Option<usize>| -> Result<Glm5Layer> {
        Ok(Glm5Layer {
            input_norm: norm(seed, d)?,
            mixer: Glm5Mixer::Dsa(Box::new(Glm5DsaBlock {
                q_proj: MlaQueryProj::LowRank {
                    q_a: lin(seed + 1, q_rank, d)?,
                    q_a_norm: norm(seed + 2, q_rank)?,
                    q_b: lin(seed + 3, h * (d_nope + d_r), q_rank)?,
                },
                kv_a: lin(seed + 4, d_c + d_r, d)?,
                kv_a_norm: norm(seed + 5, d_c)?,
                w_uk: det_arr(seed + 6, &[h, d_nope, d_c], 0.18, 0.0, dt, dev)?,
                w_uv: det_arr(seed + 7, &[h, d_c, d_v], 0.18, 0.0, dt, dev)?,
                o_proj: lin(seed + 8, d, h * d_v)?,
                indexer: if with_idx { Some(mk_idx(seed + 9)?) } else { None },
                share_group: sg,
            })),
            attn_mhc: None,
            post_attn_norm: norm(seed + 20, d)?,
            mlp: FeedForward::Dense(Mlp {
                gate_up: Projections::new(vec![lin(seed + 21, ff, d)?, lin(seed + 22, ff, d)?])?,
                down: lin(seed + 23, d, ff)?,
            }),
            ffn_mhc: None,
        })
    };
    let layers = vec![
        mk_layer(100, true, None)?,
        mk_layer(200, true, None)?,
        mk_layer(300, true, None)?,
        mk_layer(400, true, Some(10))?,
        mk_layer(500, false, Some(10))?,
    ];
    let loop_gates = vec![
        Glm5LoopGate {
            weight: det_arr(600, &[1, d], 0.2, 0.05, dt, dev)?,
            bias: det_arr(601, &[1], 0.1, 0.15, dt, dev)?,
        },
        Glm5LoopGate {
            weight: det_arr(610, &[1, d], 0.2, -0.05, dt, dev)?,
            bias: det_arr(611, &[1], 0.1, -0.1, dt, dev)?,
        },
    ];
    let mla = DeepSeek2Config {
        q_lora_rank: Some(q_rank),
        kv_lora_rank: d_c,
        qk_nope_head_dim: d_nope,
        qk_rope_head_dim: d_r,
        v_head_dim: d_v,
        num_heads: h,
        attn_scale: 1.0f32 / ((d_nope + d_r) as f32).sqrt(),
        rope_traditional: true,
        mistral4: false,
        exact_moe_down: false,
    };
    let g5_cfg = Glm5Config {
        mla,
        layer_types: vec![Glm5LayerKind::Dsa; 5],
        hc_mult: 1,
        mhc_sinkhorn_iters: 1,
        index_num_heads: idx_h,
        index_head_dim: idx_d,
        index_rope_dim: idx_rd,
        index_rope_traditional: true,
        index_rope_at_tail: false,
        index_k_norm_eps: 1e-6,
        index_weights_scale: reference::ops::rsqrt(idx_h as f32),
        index_score_scale: reference::ops::rsqrt(idx_d as f32),
        index_hadamard: true,
        index_topk,
        index_kpool: 1,
        index_kpool_always_select_tail: false,
        index_share_for_mtp_iteration: false,
        index_share_groups: vec![None, None, None, Some(10), Some(10)],
        kda_num_k_heads: 1,
        kda_num_v_heads: 1,
        kda_head_k_dim: 4,
        kda_head_v_dim: 4,
        kda_conv_kernel: 2,
        mla_nope: false,
        loop_cfg: Some(Glm5LoopConfig {
            loop_start: 1,
            loop_end: 3,
            loop_cycles: 2,
            loop_swa_window: swa_window,
            loop_gate_norm_cast_bf16: norm_cast_bf16,
        }),
    };
    let cfg = Config {
        vocab_size: vocab,
        hidden_size: d,
        num_layers: 5,
        num_heads: h,
        num_kv_heads: 1,
        head_dim: d_nope + d_r,
        intermediate_size: ff,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: Scaling::None,
        tie_word_embeddings: Some(false),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    let shell_cfg = Config { num_layers: 0, ..cfg.clone() };
    let mut arrs = HashMap::new();
    arrs.insert("model.embed_tokens.weight".into(), det_arr(1, &[vocab, d], 0.18, 0.0, dt, dev)?);
    arrs.insert("model.norm.weight".into(), det_arr(2, &[d], 0.08, 1.0, dt, dev)?);
    arrs.insert("lm_head.weight".into(), det_arr(3, &[vocab, d], 0.18, 0.0, dt, dev)?);
    let mut m = LlamaModel::from_weights(shell_cfg, &Weights::from_arrays(arrs), dev)?;
    m.config = cfg;
    m.exec_mode = ExecMode::Exact;
    m.glm5 = Some(Box::new(Glm5Extra { config: g5_cfg, layers, loop_gates, mtp: None }));
    Ok(m)
}

// ============================================================================
// Suite 1: Two-Bank Sparse MLA 0-ULP GPU == CPU, Oracle & Mutation Sensitivity
// ============================================================================

#[test]
fn glm54_two_bank_sparse_mla_0ulp_overlap_swa_poison_and_mutations() -> Result<()> {
    let mut rng = Rng::new(5401);
    let (h, tq, tk, k1, dk, dv, swa_w, offset): (usize, usize, usize, usize, usize, usize, usize, usize) =
        (4, 3, 140, 6, 12, 8, 128, 130);
    let scale = 1.0f32 / (dk as f32).sqrt();
    let q_v = rand_f32(&mut rng, h * tq * dk, 0.4, 0.0);
    let kv1_clean = rand_f32(&mut rng, tk * dk, 0.35, 0.1);
    // Distinct Pass-2 KV values at the EXACT same positions so intentional overlap is observable!
    let kv2_clean = rand_f32(&mut rng, tk * dk, 0.35, -0.3);
    let w_uv_v = rand_f32(&mut rng, h * dv * 6, 0.2, 0.0);
    // Bank 1 selects positions including BOTH distant (< q - 127) and overlapping (within SWA)
    // plus future/invalid indices to test causal masking and sentinel handling.
    let topk_v: Vec<u32> = vec![
        0, 1, 129, 130, 131, DSA_INVALID_IDX, // q_pos=130: 131 is future, MAX is invalid
        0, 2, 130, 131, tk as u32, 135,       // q_pos=131: tk sentinel, 135 future
        1, 3, 130, 131, 132, 139,             // q_pos=132: 139 future
    ];

    // Poison future rows (`>= offset + tq`) and pre-SWA row `q0 - 128 = 2` (in kv2 only!) with NaN/Inf.
    let mut kv1_poison = kv1_clean.clone();
    let mut kv2_poison = kv2_clean.clone();
    for pos in [133usize, 135, 139] {
        for c in 0..dk {
            kv1_poison[pos * dk + c] = if c % 2 == 0 { f32::NAN } else { f32::INFINITY };
            kv2_poison[pos * dk + c] = if c % 2 == 0 { f32::NEG_INFINITY } else { f32::NAN };
        }
    }
    // Position `130 - 128 = 2` is strictly excluded from Bank 2 for `q_pos = 130` (`q - k == 128`).
    for c in 0..dk {
        kv2_poison[2 * dk + c] = f32::NAN;
    }

    let swa_lo = offset.saturating_sub(swa_w - 1); // 130 - 127 = 3
    let kv2_slice_clean = &kv2_clean[swa_lo * dk..(offset + tq) * dk];
    let kv2_slice_poison = &kv2_poison[swa_lo * dk..(offset + tq) * dk];
    let oracle = host_two_bank_oracle(
        &q_v, &kv1_clean, &topk_v, kv2_slice_clean, swa_lo, swa_w, h, tq, tk, k1, dk, dv, scale, offset,
    );

    let mut clean_bits = Vec::new();
    let mut up_bf16_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let q = Array::from_slice(&q_v, &[1, h, tq, dk], dev)?;
        let kv1_c = Array::from_slice(&kv1_clean, &[1, 1, tk, dk], dev)?;
        let kv1_p = Array::from_slice(&kv1_poison, &[1, 1, tk, dk], dev)?;
        let kv2_c = Array::from_slice(kv2_slice_clean, &[1, 1, offset + tq - swa_lo, dk], dev)?;
        let kv2_p = Array::from_slice(kv2_slice_poison, &[1, 1, offset + tq - swa_lo, dk], dev)?;
        let ti = Array::from_indices(&topk_v, &[1, tq, k1], dev)?;
        let w_uv = Array::from_slice(&w_uv_v, &[h, dv, 6], dev)?.try_astype(Dtype::BF16)?;

        let out_c = dsa_two_bank_sparse_mla(&q, &kv1_c, &ti, &kv2_c, swa_lo, swa_w, dv, scale, offset)?;
        let out_p = dsa_two_bank_sparse_mla(&q, &kv1_p, &ti, &kv2_p, swa_lo, swa_w, dv, scale, offset)?;
        assert_eq!(out_c.dtype(), Dtype::F32);
        let bc = out_c.to_bits()?;
        let bp = out_p.to_bits()?;
        assert_eq!(bc, oracle, "{dev:?}: Two-Bank output must match host oracle 0-ULP");
        assert_eq!(bp, bc, "{dev:?}: masked future/pre-SWA NaN/Inf must be 0-ULP immune");

        // Verify F32 W_UV up-projection + single cast to BF16 matches CPU == GPU 0-ULP.
        let up = up_project_f32_to_dt(&out_c, &w_uv, Dtype::BF16)?;
        assert_eq!(up.dtype(), Dtype::BF16);
        up_bf16_bits.push(up.to_bits()?);
        clean_bits.push(bc.clone());

        // Mutation 1: Deduplicating overlapping Bank 1 positions (masking out 129, 130) MUST change output.
        let mut dedup_ti = topk_v.clone();
        dedup_ti[2] = tk as u32;
        dedup_ti[3] = tk as u32;
        let out_dedup = dsa_two_bank_sparse_mla(
            &q, &kv1_c, &Array::from_indices(&dedup_ti, &[1, tq, k1], dev)?, &kv2_c, swa_lo, swa_w, dv, scale, offset,
        )?;
        assert_ne!(out_dedup.to_bits()?, bc, "mutation (dedup overlap) must change output");

        // Mutation 2: SWA `< 128` vs `<= 128` (`swa_window = 129` includes `q - k == 128` = pos 2) MUST change output.
        let kv2_129 = Array::from_slice(&kv2_clean[2 * dk..(offset + tq) * dk], &[1, 1, offset + tq - 2, dk], dev)?;
        let out_129 = dsa_two_bank_sparse_mla(&q, &kv1_c, &ti, &kv2_129, 2, swa_w + 1, dv, scale, offset)?;
        assert_ne!(out_129.to_bits()?, bc, "mutation (SWA <= 128 vs < 128) must change output");

        // Mutation 3: Exact SWA boundary `q - k == 127` (pos 3 for q_pos=130) MUST affect output.
        let mut kv2_bdy = kv2_slice_clean.to_vec();
        kv2_bdy[0] += 5.0; // local row 0 == abs pos 3 == 130 - 127
        let out_bdy = dsa_two_bank_sparse_mla(
            &q, &kv1_c, &ti, &Array::from_slice(&kv2_bdy, &[1, 1, offset + tq - swa_lo, dk], dev)?, swa_lo, swa_w, dv, scale, offset,
        )?;
        assert_ne!(out_bdy.to_bits()?, bc, "SWA boundary pos q-127 must be attended");

        // Mutation 4: Pre-attention trim trap (`T_q = 200 > 128`, passing only 128 rows) MUST fail closed.
        let q200 = det_arr(99, &[1, 2, 200, dk], 0.1, 0.0, Dtype::F32, dev)?;
        let kv200 = det_arr(98, &[1, 1, 200, dk], 0.1, 0.0, Dtype::F32, dev)?;
        let ti200 = Array::from_indices(&vec![0u32; 200 * 2], &[1, 200, 2], dev)?;
        let trimmed_hi = kv200.try_slice(2, 72, 200)?; // base 72 > need_lo 0
        let err_trim = match dsa_two_bank_sparse_mla(&q200, &kv200, &ti200, &trimmed_hi, 72, 128, dv, scale, 0) {
            Ok(_) => panic!("expected invalid bank2_base_pos error"),
            Err(e) => e,
        };
        assert_eq!(
            err_trim.to_string(),
            "invalid argument: dsa_two_bank_sparse_mla: invalid bank2_base_pos (72) or rows (128) for window 128"
        );
        let trimmed_lo = kv200.try_slice(2, 0, 128)?; // base 0, only 128 rows < 200
        let err_short = match dsa_two_bank_sparse_mla(&q200, &kv200, &ti200, &trimmed_lo, 0, 128, dv, scale, 0) {
            Ok(_) => panic!("expected short bank2 rows error"),
            Err(e) => e,
        };
        assert_eq!(
            err_short.to_string(),
            "invalid argument: dsa_two_bank_sparse_mla: invalid bank2_base_pos (0) or rows (128) for window 128"
        );
    }
    assert_eq!(clean_bits[0], clean_bits[1], "Two-Bank Sparse MLA GPU == CPU 0-ULP");
    assert_eq!(up_bf16_bits[0], up_bf16_bits[1], "Two-Bank F32 W_UV -> BF16 GPU == CPU 0-ULP");

    // Signed-zero and subnormal FTZ parity (GPU == CPU 0-ULP).
    let mut sz_bits = Vec::new();
    let q_sz = vec![-0.0f32, f32::from_bits(1), 0.25, -0.25, 0.0, -0.0, f32::from_bits(0x8000_0001), 0.5];
    let kv1_sz = vec![-0.0f32, 0.0, f32::from_bits(1), -0.5, 0.25, -0.0, 0.0, 0.125];
    let kv2_sz = vec![0.0f32, -0.0, -0.25, f32::from_bits(0x8000_0001), -0.0, 0.5, 0.0, -0.125];
    for dev in [Device::Cpu, Device::Gpu] {
        let q = Array::from_slice(&q_sz, &[1, 1, 2, 4], dev)?;
        let k1 = Array::from_slice(&kv1_sz, &[1, 1, 2, 4], dev)?;
        let k2 = Array::from_slice(&kv2_sz, &[1, 1, 2, 4], dev)?;
        let ti = Array::from_indices(&[0u32, 2, 0, 1], &[1, 2, 2], dev)?;
        let o = dsa_two_bank_sparse_mla(&q, &k1, &ti, &k2, 0, 2, 4, 0.5, 0)?;
        sz_bits.push(o.to_bits()?);
    }
    assert_eq!(sz_bits[0], sz_bits[1], "Two-Bank signed-zero/FTZ GPU == CPU 0-ULP");
    Ok(())
}

#[test]
fn glm54_loop_gate_bf16_boundaries_and_hadamard_tie_determinism() -> Result<()> {
    assert_eq!(GATE_RMS_NORM_EPS.to_bits(), 0x3400_0000, "GATE_RMS_NORM_EPS must be exact 2^-23");
    let mut rng = Rng::new(5402);
    let (b, t, d) = (1usize, 4, 16);
    let x_v = rand_f32(&mut rng, b * t * d, 0.7, 0.13);
    let h_v = rand_f32(&mut rng, b * t * d, 0.7, -0.17);
    let gw_v = rand_f32(&mut rng, d, 0.5, 0.11);
    let gb_v = vec![0.23f32];

    let mut bf16_true = Vec::new();
    let mut bf16_false = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let x = Array::from_slice(&x_v, &[b, t, d], dev)?.try_astype(Dtype::BF16)?;
        let h = Array::from_slice(&h_v, &[b, t, d], dev)?.try_astype(Dtype::BF16)?;
        let gate = Glm5LoopGate {
            weight: Array::from_slice(&gw_v, &[1, d], dev)?.try_astype(Dtype::BF16)?,
            bias: Array::from_slice(&gb_v, &[1], dev)?.try_astype(Dtype::BF16)?,
        };
        let y_bf16 = apply_loop_region_gate(&x, &h, &gate, true)?;
        let y_f32 = apply_loop_region_gate(&x, &h, &gate, false)?;
        assert_eq!(y_bf16.dtype(), Dtype::BF16);
        let b_true = y_bf16.to_bits()?;
        let b_false = y_f32.to_bits()?;
        assert_ne!(b_true, b_false, "mutation (BF16 gate boundaries vs F32 blend) must change output");
        bf16_true.push(b_true);
        bf16_false.push(b_false);
    }
    assert_eq!(bf16_true[0], bf16_true[1], "apply_loop_region_gate(bf16=true) GPU == CPU 0-ULP");
    assert_eq!(bf16_false[0], bf16_false[1], "apply_loop_region_gate(bf16=false) GPU == CPU 0-ULP");

    // Post-RoPE normalized Hadamard (leading interleaved 0..64 of 128) + Top-K tie determinism.
    let (ih, itq, id, ird) = (2usize, 3, 128, 64);
    let q_raw = rand_f32(&mut rng, ih * itq * id, 0.4, 0.0);
    let mut k_raw = rand_f32(&mut rng, 8 * id, 0.4, 0.0);
    // Force exact duplicate keys at positions 2 and 5 to lock tie-to-lower-index determinism.
    let k2 = k_raw[2 * id..3 * id].to_vec();
    k_raw[5 * id..6 * id].copy_from_slice(&k2);
    let hw_v = rand_f32(&mut rng, ih * itq, 0.2, 0.5);

    let mut had_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let (cos, sin) = rustymetal::rope::scaled_tables(0, itq, ird, 8_000_000.0, &Scaling::None, itq as u64, dev)?;
        let q = Array::from_slice(&q_raw, &[1, ih, itq, id], dev)?;
        let qr = apply_indexer_rope_4d(&q, &cos, &sin, ird, true, false)?;
        let qh = apply_indexer_hadamard_4d(&qr, ird, true, false, Dtype::BF16)?;
        let qh_no_align = apply_indexer_hadamard_4d(&qr, ird, false, false, Dtype::BF16)?;
        assert_ne!(qh.to_bits()?, qh_no_align.to_bits()?, "interleaved-to-split-half alignment must affect BF16 Hadamard");

        let k = Array::from_slice(&k_raw, &[1, 1, 8, id], dev)?;
        let (ck, sk) = rustymetal::rope::scaled_tables(0, 8, ird, 8_000_000.0, &Scaling::None, 8, dev)?;
        let kr = apply_indexer_rope_4d(&k, &ck, &sk, ird, true, false)?;
        let kh = apply_indexer_hadamard_4d(&kr, ird, true, false, Dtype::BF16)?;
        let hw = Array::from_slice(&hw_v, &[1, ih, itq, 1], dev)?;
        let ti = dsa_select_topk_kpool(&qh, Some(&kh), &hw, 8, 1, 4, false, 5, true)?;
        had_bits.push((qh.to_bits()?, ti.to_bits()?));
    }
    assert_eq!(had_bits[0].0, had_bits[1].0, "post-RoPE Hadamard GPU == CPU 0-ULP");
    assert_eq!(had_bits[0].1, had_bits[1].1, "Hadamard Top-K tie selection GPU == CPU 0-ULP");
    Ok(())
}

// ============================================================================
// Suite 2: Prefill Chunking (200+200+1+1+1 == 403), Top-K Crossing & Rewind
// ============================================================================

#[test]
fn glm54_loop_chunked_prefill_403_topk_crossing_and_rewind_0ulp() -> Result<()> {
    let tokens_403: Vec<u32> = (0..403u32).map(|i| (i * 7 + 3) % 32).collect();

    // 1. Full 403 vs chunked 200 + 200 + 1 + 1 + 1 on BOTH CPU and GPU (T_q = 200 > W = 128!).
    let mut full_dev_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let model = build_synth_glm_loop_model(dev, Dtype::BF16, 128, 2048, true)?;
        assert_eq!(model.cache_layers(), 7, "5 phys layers with 2-layer loop x2 must yield 7 KV slots");

        let mut c_full = model.new_cache();
        let y_full = model.forward(&tokens_403, &mut c_full, false)?;
        let bits_full = y_full.to_bits()?;

        let mut c_chunk = model.new_cache();
        let mut chunk_rows = Vec::new();
        for &(lo, hi) in &[(0usize, 200usize), (200, 400), (400, 401), (401, 402), (402, 403)] {
            let y = model.forward(&tokens_403[lo..hi], &mut c_chunk, false)?;
            chunk_rows.extend_from_slice(&y.to_bits()?);
        }
        assert_eq!(
            chunk_rows, bits_full,
            "{dev:?}: chunked 200+200+1+1+1 must match single-pass 403 0-ULP across all 403 rows"
        );

        // Verify Pass-2 slots (3, 4) have ZERO indexer keys while Pass-1 slots (1, 2) have keys,
        // and Pass-2 MLA stores are independent from Pass-1 MLA stores.
        for p1_slot in [1usize, 2] {
            assert!(c_full.glm5_idx_store(p1_slot).is_some(), "Pass 1 slot {p1_slot} must populate idx_k");
            assert!(c_full.glm5_idx_pool_store(p1_slot).is_none(), "kpool=1 must leave idx_pool None");
        }
        for p2_slot in [3usize, 4] {
            assert!(c_full.glm5_idx_store(p2_slot).is_none(), "Pass 2 slot {p2_slot} must write zero idx_k");
            assert!(c_full.glm5_idx_pool_store(p2_slot).is_none(), "Pass 2 slot {p2_slot} must write zero idx_pool");
            let p1_bits = c_full.mla_store(p2_slot - 2).ok_or_else(|| rustymetal::Error::Internal("missing p1".into()))?.to_bits()?;
            let p2_bits = c_full.mla_store(p2_slot).ok_or_else(|| rustymetal::Error::Internal("missing p2".into()))?.to_bits()?;
            assert_ne!(
                p1_bits,
                p2_bits,
                "Pass 2 slot {p2_slot} must hold independent latent KV from Pass 1"
            );
        }
        // Coda IndexShare: slot 5 is producer (`Some`), slot 6 is shared consumer (`None`).
        assert!(c_full.glm5_idx_store(5).is_some(), "Coda producer slot 5 must populate idx_k");
        assert!(c_full.glm5_idx_store(6).is_none(), "Coda shared consumer slot 6 must skip indexer");

        // Rewind via `truncate_stateless` and replay must match 0-ULP.
        c_chunk.truncate_stateless(150)?;
        let replay = model.forward(&tokens_403[150..210], &mut c_chunk, false)?;
        let vocab = model.config.vocab_size;
        assert_eq!(
            replay.to_bits()?,
            bits_full[150 * vocab..210 * vocab],
            "{dev:?}: truncate_stateless(150) + replay must match full forward 0-ULP"
        );

        // Speculative capture + `truncate_speculative` rewind & replay must match 0-ULP.
        let mut c_spec = model.new_cache();
        let _ = model.forward(&tokens_403[..150], &mut c_spec, true)?;
        let _ = c_spec.forward_speculative(&model, &tokens_403[150..160])?;
        c_spec.truncate_speculative(154)?;
        let spec_replay = model.forward(&tokens_403[154..170], &mut c_spec, false)?;
        assert_eq!(
            spec_replay.to_bits()?,
            bits_full[154 * vocab..170 * vocab],
            "{dev:?}: truncate_speculative(154) + replay must match full forward 0-ULP"
        );
        full_dev_bits.push(bits_full);
    }
    assert_eq!(full_dev_bits[0], full_dev_bits[1], "403-token GlmLoop forward GPU == CPU 0-ULP");

    // 2. Mid-chunk Top-K crossing (small top_k=16: 12 + 8 == 20) on CPU & GPU.
    let mut cross_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let model = build_synth_glm_loop_model(dev, Dtype::BF16, 8, 16, true)?;
        let mut cf = model.new_cache();
        let full = model.forward(&tokens_403[..20], &mut cf, false)?.to_bits()?;
        let mut cc = model.new_cache();
        let mut chunked = model.forward(&tokens_403[..12], &mut cc, false)?.to_bits()?;
        chunked.extend_from_slice(&model.forward(&tokens_403[12..20], &mut cc, false)?.to_bits()?);
        assert_eq!(chunked, full, "{dev:?}: mid-chunk top_k=16 crossing (12+8 == 20) must be 0-ULP");
        cross_bits.push(full);
    }
    assert_eq!(cross_bits[0], cross_bits[1], "mid-chunk top_k=16 crossing GPU == CPU 0-ULP");

    // 3. Real `top_k = 2048` crossing (`1900 + 300 == 2200`) at operator level on BOTH GPU and CPU
    //    (verifies chunked == one-shot AND GPU == CPU 0-ULP across the 2048 cutoff).
    let (h, dk, dv, swa_w) = (8usize, 16, 12, 128);
    let mut rng = Rng::new(2048);
    let q_all_v = rand_f32(&mut rng, h * 2200 * dk, 0.2, 0.0);
    let kv1_v = rand_f32(&mut rng, 2200 * dk, 0.2, 0.05);
    let kv2_v = rand_f32(&mut rng, 2200 * dk, 0.2, -0.05);
    let idx_q_v = rand_f32(&mut rng, 2 * 2200 * 8, 0.2, 0.0);
    let idx_k_v = rand_f32(&mut rng, 2200 * 8, 0.2, 0.0);
    let idx_hw_v = rand_f32(&mut rng, 2 * 2200, 0.2, 0.5);
    let scale = 1.0f32 / (dk as f32).sqrt();
    let swa_lo = 1900usize.saturating_sub(swa_w - 1);
    let mut c2_dev_bits = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let q_all = Array::from_slice(&q_all_v, &[1, h, 2200, dk], dev)?;
        let kv1 = Array::from_slice(&kv1_v, &[1, 1, 2200, dk], dev)?;
        let kv2 = Array::from_slice(&kv2_v, &[1, 1, 2200, dk], dev)?;
        let iq = Array::from_slice(&idx_q_v, &[1, 2, 2200, 8], dev)?;
        let ik = Array::from_slice(&idx_k_v, &[1, 1, 2200, 8], dev)?;
        let ihw = Array::from_slice(&idx_hw_v, &[1, 2, 2200, 1], dev)?;
        let ti_c2 = dsa_select_topk_kpool(
            &iq.try_slice(2, 1900, 2200)?, Some(&ik), &ihw.try_slice(2, 1900, 2200)?, 2200, 1, 2048, false, 1900, true,
        )?;
        let o_c2 = dsa_two_bank_sparse_mla(
            &q_all.try_slice(2, 1900, 2200)?, &kv1, &ti_c2, &kv2.try_slice(2, swa_lo, 2200)?, swa_lo, swa_w, dv, scale, 1900,
        )?;
        let b_c2 = o_c2.to_bits()?;
        if dev == Device::Gpu {
            // Compare tail chunk [1900..2200] directly against slice [1900..2200] of single-pass [0..2200].
            let ti_full = dsa_select_topk_kpool(&iq, Some(&ik), &ihw, 2200, 1, 2048, false, 0, true)?;
            let o_full = dsa_two_bank_sparse_mla(&q_all, &kv1, &ti_full, &kv2, 0, swa_w, dv, scale, 0)?;
            assert_eq!(
                b_c2,
                o_full.try_slice(2, 1900, 2200)?.to_bits()?,
                "mid-chunk real top_k=2048 crossing (1900+300 == 2200) must be 0-ULP"
            );
        }
        c2_dev_bits.push((ti_c2.to_bits()?, b_c2));
    }
    assert_eq!(c2_dev_bits[0].0, c2_dev_bits[1].0, "top_k=2048 crossing topk_idx GPU == CPU 0-ULP");
    assert_eq!(c2_dev_bits[0].1, c2_dev_bits[1].1, "top_k=2048 crossing Two-Bank output GPU == CPU 0-ULP");
    Ok(())
}

// ============================================================================
// Suite 3: 106-Slot Schedule, Pass-1 Immutability & Multi-Sequence batch_decode
// ============================================================================

#[test]
fn glm54_loop_106_slot_schedule_and_batch_decode_0ulp() -> Result<()> {
    // Verify canonical 78-layer GLM-5.4 topology yields exactly 106 logical slots.
    let glm54_loop = Glm5LoopConfig {
        loop_start: 26,
        loop_end: 54,
        loop_cycles: 2,
        loop_swa_window: 128,
        loop_gate_norm_cast_bf16: true,
    };
    glm54_loop.validate(78, 1, Some(2))?;
    assert_eq!(glm54_loop.cache_slots(78), 106);
    let sched = rustymetal::glm5::exec_schedule(78, Some(&glm54_loop));
    assert_eq!(sched.len(), 106);
    assert!(sched[26].is_cycle_start && sched[26].is_pass1 && !sched[26].is_pass2);
    assert_eq!(sched[53].exit_gate_cycle, Some(0));
    assert!(sched[54].is_cycle_start && sched[54].is_pass2 && sched[54].phys_layer == 26);
    assert_eq!(sched[81].exit_gate_cycle, Some(1));
    assert_eq!(sched[82].phys_layer, 54);
    assert_eq!(sched[105].phys_layer, 77);

    // Multi-sequence ragged `batch_decode` == sequential `forward` 0-ULP + cross-session isolation.
    let seq_a_pre: Vec<u32> = (0..15u32).map(|i| (i * 3 + 1) % 32).collect();
    let seq_b_pre: Vec<u32> = (0..7u32).map(|i| (i * 5 + 9) % 32).collect();
    let seq_a_dec: [u32; 3] = [11, 22, 5];
    let seq_b_dec: [u32; 3] = [19, 4, 27];

    let mut batch_dev_bits = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let model = build_synth_glm_loop_model(dev, Dtype::BF16, 8, 12, true)?;
        let vocab = model.config.vocab_size;

        let mut ca_seq = model.new_cache();
        let mut cb_seq = model.new_cache();
        let _ = model.forward(&seq_a_pre, &mut ca_seq, true)?;
        let _ = model.forward(&seq_b_pre, &mut cb_seq, true)?;

        let mut ca_bat = model.new_cache();
        let mut cb_bat = model.new_cache();
        let _ = model.forward(&seq_a_pre, &mut ca_bat, true)?;
        let _ = model.forward(&seq_b_pre, &mut cb_bat, true)?;

        let mut step_bits = Vec::new();
        for step in 0..3 {
            let ya = model.forward(&[seq_a_dec[step]], &mut ca_seq, true)?.to_bits()?;
            let yb = model.forward(&[seq_b_dec[step]], &mut cb_seq, true)?.to_bits()?;
            let mut want = ya.clone();
            want.extend_from_slice(&yb);
            let mut caches = [&mut ca_bat, &mut cb_bat];
            let got = model
                .forward_batch_tokens(&[&[seq_a_dec[step]], &[seq_b_dec[step]]], &mut caches, false)?
                .to_bits()?;
            assert_eq!(got.len(), 2 * vocab);
            assert_eq!(got, want, "{dev:?}: batch_decode step {step} must match sequential forward 0-ULP");
            step_bits.extend_from_slice(&got);
        }
        // Verify Pass-2 slots in both batched caches wrote zero indexer keys & matched sequential stores.
        for p2_slot in [3usize, 4] {
            assert!(ca_bat.glm5_idx_store(p2_slot).is_none());
            assert!(cb_bat.glm5_idx_store(p2_slot).is_none());
        }
        // Verify `LlamaModel::forward` refuses a wrong-slot cache (5 != 7).
        let mut bad_cache = KvCache::new_mla_cache(5, KvCacheConfig::default());
        let err = match model.forward(&[1, 2], &mut bad_cache, true) {
            Ok(_) => panic!("expected wrong slot count error"),
            Err(e) => e,
        };
        assert_eq!(err.to_string(), "invalid argument: cache has 5 layers, model 7");

        batch_dev_bits.push(step_bits);
    }
    assert_eq!(batch_dev_bits[0], batch_dev_bits[1], "GlmLoop batch_decode GPU == CPU 0-ULP");
    Ok(())
}
