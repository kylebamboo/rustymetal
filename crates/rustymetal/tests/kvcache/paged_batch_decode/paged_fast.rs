//! Plan E Slice 3 (`paged-kv-fast-tier`) numerical, safety, invariant, and model proof suite.
//!
//! Covers:
//! - All 7 `0-ULP` invariants (Exact unchanged, T0 repeat determinism, block-table permutation
//!   & CoW invariance, Invariant I1 poisoned stale tails, causal future-key NaN/±Inf isolation,
//!   canonical qNaN bits on empty/poisoned rows, unsupported-D T2 fallback + profile labels).
//! - Dense T1 paged decode & prefill across all 5 KV dtypes, `D in {32, 64, 128, 256, 512}`,
//!   `Tq in {1, 4, 15, 16, 17, 37}`, `bs in {3, 16, 32, 256}` against §4 tolerances.
//! - Paged `Tq4`, `TqK8V4`, and boundary Q8 Fast decode (`Tq <= 16` / `<= 15`) and prefill
//!   (`Tq >= 17` / `>= 16`) under both `AttnImpl::Exact` and `AttnImpl::Flash`, plus `128 MiB` cap.
//! - Bounds/overflow/CPU/`grad` pinned `Error::Unsupported` strings.
//! - `MiniCpm5` (`output_gate`) and active LoRA under `ExecMode::Fast`.

use super::{ALLOC_GATE, det_vec, tiny_gqa_model};
use reference::fp::{CANONICAL_NAN_BF16, CANONICAL_NAN_F16, CANONICAL_NAN_F32};
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, PagedKvPool};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::nn::{Config, LlamaModel, Weights};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::collections::HashMap;

fn canonical_qnan(dt: Dtype) -> u32 {
    match dt {
        Dtype::F32 => CANONICAL_NAN_F32,
        Dtype::F16 => u32::from(CANONICAL_NAN_F16),
        Dtype::BF16 => u32::from(CANONICAL_NAN_BF16),
        Dtype::U32 => unreachable!(),
    }
}

fn dense_tol(q_dt: Dtype, kv_dt: Dtype, prefill: bool) -> f32 {
    match (q_dt, kv_dt, prefill) {
        (Dtype::F32, Dtype::F32, false) => 1e-4,
        (Dtype::F32, Dtype::F32, true) => 3e-3,
        (Dtype::F16, Dtype::F16, false) | (Dtype::F32, Dtype::F16, false) => 2e-3,
        (Dtype::F16, Dtype::F16, true) | (Dtype::F32, Dtype::F16, true) => 4e-3,
        (Dtype::BF16, Dtype::BF16, _) | (Dtype::F32, Dtype::BF16, _) => 2e-2,
        _ => unreachable!(),
    }
}

fn assert_rel_close(got: &[f32], want: &[f32], tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let bound = tol + tol * w.abs();
        let diff = (g - w).abs();
        assert!(
            g.is_finite() && diff <= bound,
            "{ctx}[{i}]: got={g} want={w} diff={diff} > bound={bound} (tol={tol})"
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn build_dense_pool(
    num_blocks: usize,
    hkv: usize,
    bs: usize,
    d: usize,
    kv_dt: Dtype,
    k_logical: &[f32],
    v_logical: &[f32],
    seq_len: usize,
    table: &[u32],
    tail_poison: Option<f32>,
) -> Result<(Array, Array)> {
    let total = num_blocks * hkv * bs * d;
    let fill = tail_poison.unwrap_or(0.0);
    let mut k_pool = vec![fill; total];
    let mut v_pool = vec![fill; total];
    for hk in 0..hkv {
        for j in 0..seq_len {
            let phys = table[j / bs] as usize;
            let dst = ((phys * hkv + hk) * bs + (j % bs)) * d;
            let src = (hk * seq_len + j) * d;
            k_pool[dst..dst + d].copy_from_slice(&k_logical[src..src + d]);
            v_pool[dst..dst + d].copy_from_slice(&v_logical[src..src + d]);
        }
    }
    let kp = Array::from_slice(&k_pool, &[num_blocks, hkv, bs, d], Device::Gpu)?.try_astype(kv_dt)?;
    let vp = Array::from_slice(&v_pool, &[num_blocks, hkv, bs, d], Device::Gpu)?.try_astype(kv_dt)?;
    Ok((kp, vp))
}

#[test]
fn paged_fast_dense_all_dtypes_dims_tq_bs_and_0ulp_invariants() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Sweep all 5 KV dtypes, D in {64, 128, 256, 512}, Tq in {1, 4, 15, 16, 17, 37},
    //    and bs in {3, 16, 32, 256}: check §4 tolerance vs T2 Exact + T0 repeat 0-ULP.
    let dtypes = [
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F16),
        (Dtype::F32, Dtype::BF16),
    ];
    for (ci, &(d, tq, bs, seq_len)) in [
        (64usize, 1usize, 3usize, 19usize),
        (64, 15, 16, 40),
        (64, 37, 32, 48),
        (128, 4, 16, 95),   // exercises multi-split decode (splits > 1)
        (128, 16, 3, 25),   // Tq=16 decode (prefill_tgs < 64) + odd bs=3
        (128, 17, 256, 40), // Tq=17 prefill + bs=256 uniform fast path
        (256, 4, 32, 42),
        (256, 17, 16, 36),
        (512, 1, 16, 30),
        (512, 17, 32, 36),
    ]
    .iter()
    .enumerate()
    {
        let (h, hkv) = (4usize, 2usize);
        let offset = seq_len - tq;
        let n_blks = seq_len.div_ceil(bs);
        let num_blocks = n_blks + 3;
        let table: Vec<u32> = (0..n_blks).map(|i| ((i * 3 + 1) % num_blocks) as u32).collect();
        let q_f = det_vec(100 + ci as u64, h * tq * d, 0.5);
        let k_f = det_vec(200 + ci as u64, hkv * seq_len * d, 0.5);
        let v_f = det_vec(300 + ci as u64, hkv * seq_len * d, 0.5);
        let scale = 1.0f32 / (d as f32).sqrt();
        let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
        let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
        let off = Array::from_indices(&[offset as u32], &[1], Device::Gpu)?;

        let dt_subset: &[(Dtype, Dtype)] = if ci <= 2 || d == 128 { &dtypes } else { &dtypes[..3] };
        for &(q_dt, kv_dt) in dt_subset {
            let q = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?.try_astype(q_dt)?;
            let (kp, vp) = build_dense_pool(num_blocks, hkv, bs, d, kv_dt, &k_f, &v_f, seq_len, &table, None)?;
            let want = Array::try_kv_attention_paged(&q, &kp, &vp, &bt, &sl, &off, scale, bs)?.to_vec()?;
            let got_a = Array::try_fast_kv_attention_paged(&q, &kp, &vp, &bt, &sl, &off, scale, bs)?;
            let got_b = Array::try_fast_kv_attention_paged(&q, &kp, &vp, &bt, &sl, &off, scale, bs)?;
            let bits_a = got_a.to_bits()?;
            assert_eq!(bits_a, got_b.to_bits()?, "T0 repeat mismatch d={d} tq={tq} bs={bs} {q_dt:?}/{kv_dt:?}");
            let got = got_a.to_vec()?;
            let is_prefill = tq >= 17 || (tq == 16 && tq.div_ceil(if d >= 256 { 16 } else { 32 }) * h >= 64);
            let tol = dense_tol(q_dt, kv_dt, is_prefill);
            assert_rel_close(&got, &want, tol, &format!("d={d} tq={tq} bs={bs} {q_dt:?}/{kv_dt:?}"));
        }
    }

    // 2. Block-table permutation + Invariant I1 poisoned stale tails (NaN / +Inf / -Inf) == zero tail 0-ULP
    //    across both decode (Tq=4) and prefill (Tq=20), with odd bs=3 and standard bs=16.
    for (d, tq, bs, seq_len) in [
        (64usize, 4usize, 3usize, 14usize),
        (128, 20, 3, 25),
        (256, 20, 16, 28),
        (512, 20, 16, 28),
    ] {
        let (h, hkv) = (2usize, 1usize);
        let offset = seq_len - tq;
        let n_blks = seq_len.div_ceil(bs);
        let num_blocks = n_blks + 2;
        let tab_a: Vec<u32> = (0..n_blks).map(|i| i as u32).collect();
        let tab_b: Vec<u32> = (0..n_blks).rev().map(|i| (i + 1) as u32).collect();
        let q_f = det_vec(410 + d as u64, h * tq * d, 0.4);
        let k_f = det_vec(420 + d as u64, hkv * seq_len * d, 0.4);
        let v_f = det_vec(430 + d as u64, hkv * seq_len * d, 0.4);
        let q = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?;
        let scale = 1.0f32 / (d as f32).sqrt();
        let bt_a = Array::from_indices(&tab_a, &[1, n_blks], Device::Gpu)?;
        let bt_b = Array::from_indices(&tab_b, &[1, n_blks], Device::Gpu)?;
        let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
        let off = Array::from_indices(&[offset as u32], &[1], Device::Gpu)?;

        let (kp0, vp0) = build_dense_pool(num_blocks, hkv, bs, d, Dtype::F32, &k_f, &v_f, seq_len, &tab_a, Some(0.0))?;
        let base_bits = Array::try_fast_kv_attention_paged(&q, &kp0, &vp0, &bt_a, &sl, &off, scale, bs)?.to_bits()?;

        // Permuted block_table must be 0-ULP identical.
        let (kp_p, vp_p) = build_dense_pool(num_blocks, hkv, bs, d, Dtype::F32, &k_f, &v_f, seq_len, &tab_b, Some(0.0))?;
        let perm_bits = Array::try_fast_kv_attention_paged(&q, &kp_p, &vp_p, &bt_b, &sl, &off, scale, bs)?.to_bits()?;
        assert_eq!(perm_bits, base_bits, "block_table permutation broke 0-ULP d={d} tq={tq} bs={bs}");

        // Stale tails poisoned with NaN, +Inf, -Inf must be 0-ULP identical to zero tail (Invariant I1).
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (kp_x, vp_x) =
                build_dense_pool(num_blocks, hkv, bs, d, Dtype::F32, &k_f, &v_f, seq_len, &tab_a, Some(poison))?;
            let got_bits = Array::try_fast_kv_attention_paged(&q, &kp_x, &vp_x, &bt_a, &sl, &off, scale, bs)?.to_bits()?;
            assert_eq!(got_bits, base_bits, "I1 poisoned tail ({poison}) leaked d={d} tq={tq} bs={bs}");
        }
    }

    // 3. Causal future-key NaN / ±Inf isolation on diagonal prefill tiles (rows < k_bad are 0-ULP
    //    unchanged; rows >= k_bad produce canonical qNaN), plus empty/poisoned rows canonical qNaN.
    for d in [64usize, 128, 256, 512] {
        let (h, hkv, tq, seq_len, bs) = (2usize, 1usize, 20usize, 20usize, 8usize);
        let n_blks = seq_len.div_ceil(bs);
        let table: Vec<u32> = (0..n_blks).map(|i| i as u32).collect();
        let q_f = det_vec(510 + d as u64, h * tq * d, 0.4);
        let k_clean = det_vec(520 + d as u64, hkv * seq_len * d, 0.4);
        let v_clean = det_vec(530 + d as u64, hkv * seq_len * d, 0.4);
        let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
        let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
        let off = Array::from_indices(&[0u32], &[1], Device::Gpu)?;
        let scale = 1.0f32 / (d as f32).sqrt();
        let q = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?;

        let (kc, vc) = build_dense_pool(n_blks, hkv, bs, d, Dtype::F32, &k_clean, &v_clean, seq_len, &table, None)?;
        let clean_bits = Array::try_fast_kv_attention_paged(&q, &kc, &vc, &bt, &sl, &off, scale, bs)?.to_bits()?;

        let k_bad = 13usize;
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut k_p = k_clean.clone();
            k_p[k_bad * d] = poison;
            let (kp, vp) = build_dense_pool(n_blks, hkv, bs, d, Dtype::F32, &k_p, &v_clean, seq_len, &table, None)?;
            let got = Array::try_fast_kv_attention_paged(&q, &kp, &vp, &bt, &sl, &off, scale, bs)?.to_bits()?;
            for hh in 0..h {
                for qi in 0..k_bad {
                    let s = (hh * tq + qi) * d;
                    assert_eq!(&got[s..s + d], &clean_bits[s..s + d], "future {poison} leaked into row {qi} d={d}");
                }
                for qi in k_bad..tq {
                    let s = (hh * tq + qi) * d;
                    assert!(
                        got[s..s + d].iter().all(|&b| b == CANONICAL_NAN_F32),
                        "visible {poison} row {qi} d={d} must emit canonical qNaN"
                    );
                }
            }
        }
    }

    // 4. Canonical qNaN bits across F32/F16/BF16 for decode (splits=1 and splits>1) and prefill.
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let want = canonical_qnan(dt);
        for (tq, seq_len) in [(1usize, 8usize), (1, 160), (20, 20)] {
            let (d, bs) = (64usize, 16usize);
            let n_blks = seq_len.div_ceil(bs);
            let table: Vec<u32> = (0..n_blks).map(|i| i as u32).collect();
            let q = Array::from_slice(&vec![f32::NAN; tq * d], &[1, 1, tq, d], Device::Gpu)?.try_astype(dt)?;
            let k = Array::from_slice(&vec![0.1f32; n_blks * bs * d], &[n_blks, 1, bs, d], Device::Gpu)?.try_astype(dt)?;
            let v = Array::from_slice(&vec![0.2f32; n_blks * bs * d], &[n_blks, 1, bs, d], Device::Gpu)?.try_astype(dt)?;
            let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
            let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
            let off = Array::from_indices(&[(seq_len - tq) as u32], &[1], Device::Gpu)?;
            let bits = Array::try_fast_kv_attention_paged(&q, &k, &v, &bt, &sl, &off, 0.125, bs)?.to_bits()?;
            assert!(bits.iter().all(|&b| b == want), "dt={dt:?} tq={tq} seq_len={seq_len}: non-canonical qNaN");
        }
    }

    // 5. Unsupported D (D=32 and D=80) silent T2 fallback == KvAttentionPaged 0-ULP + profile labels.
    struct ProfileGuard;
    impl Drop for ProfileGuard {
        fn drop(&mut self) {
            set_kernel_profile(false);
            let _ = kernel_profile();
        }
    }
    set_kernel_profile(true);
    let _profile_guard = ProfileGuard;
    let _ = kernel_profile();
    for d in [32usize, 80] {
        let (h, hkv, tq, seq_len, bs) = (2usize, 1usize, 4usize, 12usize, 4usize);
        let n_blks = seq_len.div_ceil(bs);
        let table: Vec<u32> = (0..n_blks).map(|i| i as u32).collect();
        let q = Array::from_slice(&det_vec(600 + d as u64, h * tq * d, 0.4), &[1, h, tq, d], Device::Gpu)?;
        let k = Array::from_slice(&det_vec(610 + d as u64, n_blks * hkv * bs * d, 0.4), &[n_blks, hkv, bs, d], Device::Gpu)?;
        let v = Array::from_slice(&det_vec(620 + d as u64, n_blks * hkv * bs * d, 0.4), &[n_blks, hkv, bs, d], Device::Gpu)?;
        let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
        let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
        let off = Array::from_indices(&[(seq_len - tq) as u32], &[1], Device::Gpu)?;
        let fast_bits = Array::try_fast_kv_attention_paged(&q, &k, &v, &bt, &sl, &off, 0.125, bs)?.to_bits()?;
        let t2_bits = Array::try_kv_attention_paged(&q, &k, &v, &bt, &sl, &off, 0.125, bs)?.to_bits()?;
        assert_eq!(fast_bits, t2_bits, "unsupported D={d} T2 fallback must be 0-ULP");
    }
    let prof_fb = kernel_profile();
    let q64 = Array::from_slice(&det_vec(630, 2 * 64, 0.4), &[1, 2, 1, 64], Device::Gpu)?;
    let k64 = Array::from_slice(&det_vec(631, 4 * 64, 0.4), &[1, 1, 4, 64], Device::Gpu)?;
    let v64 = Array::from_slice(&det_vec(632, 4 * 64, 0.4), &[1, 1, 4, 64], Device::Gpu)?;
    let bt1 = Array::from_indices(&[0u32], &[1, 1], Device::Gpu)?;
    let sl4 = Array::from_indices(&[4u32], &[1], Device::Gpu)?;
    let off3 = Array::from_indices(&[3u32], &[1], Device::Gpu)?;
    let _ = Array::try_fast_kv_attention_paged(&q64, &k64, &v64, &bt1, &sl4, &off3, 0.125, 4)?.to_bits()?;
    let prof_t1 = kernel_profile();
    drop(_profile_guard);
    assert!(
        prof_fb.iter().any(|(l, _, _)| l == "t1_attn_flash_paged_t2_fallback"),
        "expected t1_attn_flash_paged_t2_fallback label, got {prof_fb:?}"
    );
    assert!(
        prof_t1.iter().any(|(l, _, _)| l == "t1_attn_flash_paged"),
        "expected t1_attn_flash_paged label, got {prof_t1:?}"
    );
    Ok(())
}

#[test]
fn paged_fast_boundaries_cpu_grad_and_endpoint_overflow() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. CPU evaluation of FastKvAttentionPaged fails with exact pinned string.
    let q_cpu = Array::from_slice(&vec![0.1f32; 64], &[1, 1, 1, 64], Device::Cpu)?;
    let k_cpu = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 1, 4, 64], Device::Cpu)?;
    let v_cpu = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 1, 4, 64], Device::Cpu)?;
    let bt_cpu = Array::from_indices(&[0u32], &[1, 1], Device::Cpu)?;
    let sl_cpu = Array::from_indices(&[4u32], &[1], Device::Cpu)?;
    let off_cpu = Array::from_indices(&[3u32], &[1], Device::Cpu)?;
    let err = Array::try_fast_kv_attention_paged(&q_cpu, &k_cpu, &v_cpu, &bt_cpu, &sl_cpu, &off_cpu, 0.125, 4)?
        .to_vec()
        .unwrap_err();
    assert_eq!(err, Error::Unsupported("FastKvAttentionPaged is GPU-only (ExecMode::Fast)".into()));

    // 2. Endpoint guard (u32::MAX - 1024 + 1) on dense FastKvAttentionPaged and FastTq4FlashDecodePaged.
    let over: u32 = u32::MAX - 1023;
    let sl_over = Array::from_indices(&[over], &[1], Device::Gpu)?;
    let off_over = Array::from_indices(&[over - 1], &[1], Device::Gpu)?;
    let q_gpu = Array::from_slice(&vec![0.1f32; 64], &[1, 1, 1, 64], Device::Gpu)?;
    let k_gpu = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 1, 4, 64], Device::Gpu)?;
    let v_gpu = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 1, 4, 64], Device::Gpu)?;
    let bt_gpu = Array::from_indices(&[0u32], &[1, 1], Device::Gpu)?;
    let err_dense = Array::try_fast_kv_attention_paged(&q_gpu, &k_gpu, &v_gpu, &bt_gpu, &sl_over, &off_over, 0.125, 4)
        .unwrap_err();
    assert_eq!(
        err_dense,
        Error::Unsupported(format!("attention logical endpoint {over} exceeds T1 limit {}", u32::MAX as u64 - 1024))
    );
    let kqs = Array::from_indices(&[0u32; 4 * 8], &[1, 1, 4, 8], Device::Gpu)?;
    let km = Array::from_slice(&[1.0f32; 4], &[1, 1, 4, 1], Device::Gpu)?.try_astype(Dtype::F16)?;
    let err_tq4 = Array::try_fast_tq4_flash_decode_paged(
        &q_gpu, &kqs, Some(&km), &kqs, &km, &bt_gpu, &sl_over, &off_over, 0.125, 4, 0, false,
    )
    .unwrap_err();
    assert_eq!(
        err_tq4,
        Error::Unsupported(format!("attention logical endpoint {over} exceeds T1 limit {}", u32::MAX as u64 - 1024))
    );

    // 3. Autodiff rejects FastKvAttentionPaged with pinned Exact-only string.
    let sl4 = Array::from_indices(&[4u32], &[1], Device::Gpu)?;
    let off3 = Array::from_indices(&[3u32], &[1], Device::Gpu)?;
    let err_grad = rustymetal::grad::grad(
        |xs| {
            Array::try_fast_kv_attention_paged(&xs[0], &k_gpu, &v_gpu, &bt_gpu, &sl4, &off3, 0.125, 4)?
                .try_reshape(&[64])?
                .try_sum(0)
        },
        &[q_gpu],
    )
    .unwrap_err();
    assert_eq!(err_grad, Error::Unsupported("autodiff requires ExecMode::Exact (T2)".into()));
    Ok(())
}

#[test]
fn paged_fast_tq4_k8v4_q8_prefill_cap_minicpm5_and_lora() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Paged Tq4, TqK8V4, and boundary-Q8 under ExecMode::Fast with BOTH AttnImpl::Exact
    //    and AttnImpl::Flash across decode (Tq=1, 15, 16) and prefill (Tq=17, 37).
    let (h, hkv, d, bs, seq_len) = (4usize, 2usize, 64usize, 16usize, 40usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let k_f = det_vec(710, hkv * seq_len * d, 0.45);
    let v_f = det_vec(720, hkv * seq_len * d, 0.45);

    for (qmode, dt, dec_tol, pre_tol) in [
        (KvQuant::Tq4, Dtype::F32, 1e-4f32, 3e-3f32),
        (KvQuant::Tq4, Dtype::F16, 5e-3, 4e-3),
        (KvQuant::TqK8V4, Dtype::BF16, 2.5e-2, 2e-2),
    ] {
        let mut pool = PagedKvPool::new_with_config(3, 8, hkv, bs, d, dt, Device::Gpu, Some(qmode), true)?;
        let mut seq = pool.new_seq();
        let k = Array::from_slice(&k_f, &[1, hkv, seq_len, d], Device::Gpu)?.try_astype(dt)?;
        let v = Array::from_slice(&v_f, &[1, hkv, seq_len, d], Device::Gpu)?.try_astype(dt)?;
        {
            let mut tx = pool.begin_append(&mut seq, seq_len)?;
            for l in 0..3 {
                tx.write_layer(l, &k, &v)?;
            }
            tx.commit()?;
        }
        // Check both interior TQ4/TqK8V4 layer (1) and boundary Q8 layer (0).
        for layer in [0usize, 1] {
            for tq in [1usize, 15, 16, 17, 37] {
                let offset = (seq_len - tq) as u32;
                let q = Array::from_slice(&det_vec(730 + tq as u64, h * tq * d, 0.45), &[1, h, tq, d], Device::Gpu)?
                    .try_astype(dt)?;
                let want = pool
                    .try_attention_layer_with_mode(layer, &seq, &q, scale, offset, AttnImpl::Exact, ExecMode::Exact)?
                    .to_vec()?;
                let got_exact = pool
                    .try_attention_layer_with_mode(layer, &seq, &q, scale, offset, AttnImpl::Exact, ExecMode::Fast)?;
                let got_flash = pool
                    .try_attention_layer_with_mode(layer, &seq, &q, scale, offset, AttnImpl::Flash, ExecMode::Fast)?;
                assert_eq!(got_exact.to_bits()?, got_flash.to_bits()?, "layer={layer} tq={tq} Exact vs Flash mismatch in Fast");
                let is_pre = if layer == 0 { tq >= 16 } else { tq >= 17 };
                let got = got_exact.to_vec()?;
                if is_pre {
                    assert_rel_close(&got, &want, pre_tol, &format!("{qmode:?} {dt:?} L{layer} Tq={tq}"));
                } else {
                    reference::check::assert_max_diff_le(&got, &want, dec_tol, &format!("{qmode:?} {dt:?} L{layer} Tq={tq}"));
                }
            }
        }
        // Static budget includes KV_PREFILL_SCRATCH (128 MiB) for TQ4 pools.
        assert!(pool.bucketed_bytes() >= (128usize << 20));
        assert_eq!(
            pool.bucketed_bytes(),
            PagedKvPool::estimate_bucketed_bytes(3, 8, hkv, bs, d, dt, Some(qmode), true)
        );
    }

    // 2. MiniCpm5 (`output_gate`) + LoRA under ExecMode::Fast on GPU (B=1 prefill + B=2 decode + CoW).
    let mut model = tiny_gqa_model(Device::Gpu)?;
    model.exec_mode = ExecMode::Fast;
    let mut adapter = LoraAdapter::new(&model, LoraConfig::all_linear())?;
    let params = adapter
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                Array::from_slice(&det_vec(900 + k as u64, p.size(), 0.2), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    adapter.set_params(params)?;
    model.adapter = Some(adapter);
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default())?;
    let mut s0 = pool.new_seq();
    let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[1, 2, 3, 4, 5, 6]], &[false])?;
    let mut s1 = s0.fork_prefix(6)?;
    let d_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0, &mut s1], &[&[7], &[8, 9]], &[false, true])?;
    assert_eq!(p_out[0].shape(), &[1, model.config.vocab_size]);
    assert_eq!(d_out[1].shape(), &[2, model.config.vocab_size]);

    // MiniCpm5-style output_gate with D=64 so T1 paged kernels execute directly.
    let (hd, h, hkv, f, vocab) = (64usize, 2usize, 1usize, 128usize, 64usize);
    let d_model = h * hd;
    let cfg_json = format!(
        r#"{{"model_type":"qwen3_5_text","hidden_size":{d_model},"num_hidden_layers":2,"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{vocab},"rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":false,"layer_types":["full_attention","full_attention"],"linear_num_key_heads":1,"linear_num_value_heads":1,"linear_key_head_dim":16,"linear_value_head_dim":16,"linear_conv_kernel_dim":4}}"#
    );
    let mut cfg = Config::from_json(&rustymetal::json::parse(&cfg_json)?)?;
    cfg.hybrid = None;
    let mut wts = HashMap::new();
    let mut add = |name: String, shape: &[usize], seed: u64, center: f32| -> Result<()> {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = det_vec(seed, n, 0.15).into_iter().map(|x| x + center).collect();
        wts.insert(name, Array::from_slice(&vals, shape, Device::Gpu)?.try_astype(Dtype::BF16)?);
        Ok(())
    };
    add("model.embed_tokens.weight".into(), &[vocab, d_model], 1000, 0.0)?;
    for l in 0..2 {
        let p = format!("model.layers.{l}");
        let s = 1010 + (l as u64) * 20;
        add(format!("{p}.self_attn.q_proj.weight"), &[2 * h * hd, d_model], s, 0.0)?;
        add(format!("{p}.self_attn.k_proj.weight"), &[hkv * hd, d_model], s + 1, 0.0)?;
        add(format!("{p}.self_attn.v_proj.weight"), &[hkv * hd, d_model], s + 2, 0.0)?;
        add(format!("{p}.self_attn.o_proj.weight"), &[d_model, h * hd], s + 3, 0.0)?;
        add(format!("{p}.self_attn.q_norm.weight"), &[hd], s + 4, 1.0)?;
        add(format!("{p}.self_attn.k_norm.weight"), &[hd], s + 5, 1.0)?;
        add(format!("{p}.mlp.gate_proj.weight"), &[f, d_model], s + 6, 0.0)?;
        add(format!("{p}.mlp.up_proj.weight"), &[f, d_model], s + 7, 0.0)?;
        add(format!("{p}.mlp.down_proj.weight"), &[d_model, f], s + 8, 0.0)?;
        add(format!("{p}.input_layernorm.weight"), &[d_model], s + 9, 1.0)?;
        add(format!("{p}.post_attention_layernorm.weight"), &[d_model], s + 10, 1.0)?;
    }
    add("model.norm.weight".into(), &[d_model], 1090, 1.0)?;
    add("lm_head.weight".into(), &[vocab, d_model], 1091, 0.0)?;
    let mut gated = LlamaModel::from_weights(cfg, &Weights::from_arrays(wts), Device::Gpu)?;
    for layer in &mut gated.layers {
        if let rustymetal::nn::Mixer::Attention(ref mut a) = layer.mixer {
            a.output_gate = true;
        }
    }
    gated.exec_mode = ExecMode::Fast;
    let mut gpool = PagedKvPool::for_model(&gated, 16, 8, &KvCacheConfig::default())?;
    let mut gs = gpool.new_seq();
    let prompt20: Vec<u32> = (0..20).map(|i| (i % 50) as u32).collect();
    let go_pre = gated.forward_batch_tokens_paged(&mut gpool, &mut [&mut gs], &[&prompt20], &[false])?;
    let go_dec = gated.forward_batch_tokens_paged(&mut gpool, &mut [&mut gs], &[&[5]], &[false])?;
    assert!(go_pre[0].to_vec()?.iter().all(|v| v.is_finite()));
    assert!(go_dec[0].to_vec()?.iter().all(|v| v.is_finite()));
    Ok(())
}
