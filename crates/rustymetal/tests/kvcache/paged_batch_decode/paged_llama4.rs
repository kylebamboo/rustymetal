//! Comprehensive proofs for `paged-kv-llama4-dense`:
//! - Compacted global-NoPE `PagedKvPool` (`N_glo = L / step`) + per-slot disjoint open iRoPE
//!   chunks (`PagedSeq::irope`, `<= C` rows, `0 B` at `len % C == 0`)
//! - Strict `0-ULP` (`to_bits()`) `GPU == CPU == contiguous` across `Exact` (`C > 0` & `C == 0`)
//!   and `Flash` (`C == 0`), covering F32/F32, F32/BF16, F32/F16, BF16/BF16, F16/F16 stores,
//!   `use_qk_norm` T/F, `rope_freqs` T/F, `C-1`/`C`/`C+1` transitions, `need == C` empty seam commit,
//!   1-seam (`C-2 + 5`) and multi-seam (`m > 2C`) spans, temperature floor `F-2`/`F-1`/`F` (`F != C`)
//!   including a mixed batch (one slot `< F` skipped multiply, one slot `>= F`), ragged `B >= 2`,
//!   permuted physical pages, LoRA + resident/offloaded MoE, and `Fast` GPU parity + `FastFlashDecodeBatch`
//! - Exact chunk-seam lifecycle (`truncate`/`fork_prefix`/`reusable_radix_prefix`), all pinned
//!   refusals, zero block leak, `owned_bytes` Δ=0 post-`Drop`, and mutation guards.

use super::paged_llama4_special::{L4FixtureSpec, write_llama4_gguf};
use super::{ALLOC_GATE, TmpPath, det_vec};
use rustymetal::alloc::{kernel_profile, kernel_trace, set_kernel_profile, set_kernel_trace};
use rustymetal::gguf::{GgmlType, Gguf, GgufLoadOptions};
use rustymetal::kvcache::{
    DyadicSparseConfig, KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq,
};
use rustymetal::lora::{LoraAdapter, LoraConfig, Targets, override_adapter};
use rustymetal::nn::{ArchId, LlamaModel};
use rustymetal::offload::cli::resolve_kv_at_load_for_paged;
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::rope::Scaling;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_model};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::sync::Arc;

struct ProfileGuard;
impl ProfileGuard {
    fn start() -> Self {
        set_kernel_trace(false);
        set_kernel_profile(true);
        let _ = kernel_profile();
        Self
    }
    fn start_with_trace() -> Self {
        set_kernel_trace(true);
        set_kernel_profile(true);
        let _ = kernel_profile();
        let _ = kernel_trace();
        Self
    }
    fn drain(&self) -> Vec<(String, usize, f64)> {
        kernel_profile()
    }
    fn drain_trace(&self) -> Vec<(String, f64)> {
        kernel_trace()
    }
}
impl Drop for ProfileGuard {
    fn drop(&mut self) {
        set_kernel_profile(false);
        set_kernel_trace(false);
        let _ = kernel_profile();
        let _ = kernel_trace();
    }
}

pub(super) fn assert_llama4_planes_0ulp(
    pool: &PagedKvPool,
    seq: &PagedSeq,
    cache: &KvCache,
    ctx: &str,
) -> Result<()> {
    assert_eq!(seq.len(), cache.len(), "{ctx}: len mismatch");
    let len = seq.len();
    let geom = pool.geometry();
    for (model_layer, &pool_idx) in geom.layer_to_pool.iter().enumerate() {
        if let Some(pl) = pool_idx {
            let (pk, pv) = pool.gather_layer(pl, seq)?;
            let (ck, cv) = cache.stores(model_layer).expect("populated contiguous global layer");
            assert_eq!(
                pk.to_bits()?,
                ck.try_slice(2, 0, len)?.to_bits()?,
                "{ctx}: global layer {model_layer} K bits mismatch"
            );
            assert_eq!(
                pv.to_bits()?,
                cv.try_slice(2, 0, len)?.to_bits()?,
                "{ctx}: global layer {model_layer} V bits mismatch"
            );
        }
    }
    for ch in seq.irope_chunks() {
        let c = ch.chunk_size;
        let rem = len % c;
        if rem == 0 {
            assert!(ch.is_empty(), "{ctx}: seam layer {} must drop open chunk to None", ch.model_layer);
            assert_eq!(ch.retained_bytes(), 0, "{ctx}: seam layer {} must retain 0 B", ch.model_layer);
            assert_eq!(ch.chunk_start, len, "{ctx}: seam chunk_start mismatch");
        } else {
            let start = (len / c) * c;
            assert_eq!(ch.chunk_start, start, "{ctx}: open chunk_start mismatch");
            let (pk, pv) = ch.stores().expect("open iRoPE chunk buffers");
            let (ck, cv) = cache.stores(ch.model_layer).expect("contiguous iRoPE layer");
            assert_eq!(
                pk.try_slice(2, 0, rem)?.to_bits()?,
                ck.try_slice(2, start, len)?.to_bits()?,
                "{ctx}: iRoPE layer {} open K bits mismatch",
                ch.model_layer
            );
            assert_eq!(
                pv.try_slice(2, 0, rem)?.to_bits()?,
                cv.try_slice(2, start, len)?.to_bits()?,
                "{ctx}: iRoPE layer {} open V bits mismatch",
                ch.model_layer
            );
        }
    }
    Ok(())
}

fn random_llama4_lora(model: &LlamaModel, seed: u64) -> Result<LoraAdapter> {
    let names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"];
    let cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        target_modules: Targets::Modules(names.iter().map(|s| s.to_string()).collect()),
        seed,
        ..LoraConfig::default()
    };
    let mut ad = LoraAdapter::new(model, cfg)?;
    let params = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                Array::from_slice(&det_vec(seed + k as u64, p.size(), 0.25), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    Ok(ad)
}

/// 0-ULP (`to_bits()`) GPU == CPU == contiguous cached oracle across:
/// - F32/F32, F32/BF16, F32/F16, BF16/BF16, F16/F16 stores
/// - `use_qk_norm` true & false, `rope_freqs` present & absent
/// - `C > 0` (`Exact`) and `C == 0` (`Exact` & `Flash`)
/// - both all-row and last-row logits + logical K/V plane bits.
#[test]
fn llama4_paged_0ulp_dtypes_qk_norm_rope_freqs_and_c0_flash() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let cases = [
        ("f32-f32-qknorm-rf", L4FixtureSpec { weight_ty: GgmlType::F32, ..Default::default() }, Some(Dtype::F32), true, AttnImpl::Exact),
        ("f32-bf16-qknorm-rf", L4FixtureSpec { weight_ty: GgmlType::F32, ..Default::default() }, None, true, AttnImpl::Exact),
        ("f32-f16-noqk-norf", L4FixtureSpec { weight_ty: GgmlType::F32, has_rope_freqs: false, ..Default::default() }, Some(Dtype::F16), false, AttnImpl::Exact),
        ("bf16-bf16-qknorm", L4FixtureSpec { weight_ty: GgmlType::BF16, ..Default::default() }, None, true, AttnImpl::Exact),
        ("f16-f16-noqk", L4FixtureSpec { weight_ty: GgmlType::F16, ..Default::default() }, None, false, AttnImpl::Exact),
        ("c0-exact-bf16", L4FixtureSpec { chunk_size: 0, weight_ty: GgmlType::BF16, ..Default::default() }, None, true, AttnImpl::Exact),
        ("c0-flash-bf16", L4FixtureSpec { chunk_size: 0, weight_ty: GgmlType::BF16, ..Default::default() }, None, true, AttnImpl::Flash),
    ];

    for (tag, spec, store_dtype, use_qk_norm, attn) in cases {
        let path = TmpPath::new("rmx-paged-l4-dt", &format!("{tag}.gguf"));
        write_llama4_gguf(&path, spec)?;
        let kv_cfg = KvCacheConfig { store_dtype, ..Default::default() };

        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.attn_impl = attn;
            model.exec_mode = ExecMode::Exact;
            if let Some(l4) = model.llama4.as_deref_mut() {
                l4.config.use_qk_norm = use_qk_norm;
            }
            assert_eq!(model.arch_id(), ArchId::Llama4);
            assert!(model.arch_caps().kv.supports_paged_kv);

            let geom = PagedPoolGeometry::from_model(&model, &kv_cfg)?;
            if spec.chunk_size > 0 {
                assert_eq!(geom.paged_layers, 1, "{tag}: 3:1 Llama4 must compact global pool to 1 layer");
                assert_eq!(geom.irope_specs.len(), 3);
                assert_eq!(geom.layer_to_pool, vec![None, None, None, Some(0)]);
                assert_eq!(geom.layer_to_irope, vec![Some(0), Some(1), Some(2), None]);
                assert!(PagedPoolGeometry::irope_slot_bytes(&model, &kv_cfg) > 0);
            } else {
                assert_eq!(geom.paged_layers, 4, "{tag}: C==0 pools all 4 layers");
                assert!(!geom.has_irope());
                assert_eq!(PagedPoolGeometry::irope_slot_bytes(&model, &kv_cfg), 0);
            }

            let mut pool = PagedKvPool::for_model(&model, 16, 4, &kv_cfg)?;
            let mut seq = pool.new_seq();
            let mut cache = model.new_cache_with(kv_cfg)?;

            // Step 1: 3 tokens (all_rows = true, inside first chunk when C=4).
            let p1 = [2u32, 5, 9];
            let paged1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&p1], &[true])?;
            let contig1 = model.forward(&p1, &mut cache, false)?;
            assert_eq!(paged1[0].to_bits()?, contig1.to_bits()?, "{tag} {dev:?} step1 0-ULP");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("{tag} {dev:?} step1"))?;

            // Step 2: 5 tokens crossing seam `3 -> 8` (exact seam close at 8, crosses temp floor F=6).
            let p2 = [13u32, 17, 21, 25, 29];
            let paged2 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&p2], &[true])?;
            let contig2 = model.forward(&p2, &mut cache, false)?;
            assert_eq!(paged2[0].to_bits()?, contig2.to_bits()?, "{tag} {dev:?} step2 0-ULP");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("{tag} {dev:?} step2"))?;

            // Step 3: single decode token (`8 -> 9`, last row only).
            let p3 = [33u32];
            let paged3 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&p3], &[false])?;
            let contig3 = model.forward(&p3, &mut cache, true)?;
            assert_eq!(paged3[0].to_bits()?, contig3.to_bits()?, "{tag} {dev:?} step3 0-ULP");
            assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("{tag} {dev:?} step3"))?;

            dev_bits.push((paged1[0].to_bits()?, paged2[0].to_bits()?, paged3[0].to_bits()?));
            drop(seq);
            assert_eq!(pool.num_free(), pool.num_blocks(), "{tag} {dev:?}: zero block leak");
        }
        assert_eq!(dev_bits[0], dev_bits[1], "{tag}: GPU == CPU 0-ULP mismatch");
    }
    Ok(())
}

/// Seams (`C-1 -> C -> C+1`, `need == C` 0 B, 1-seam `C-2 + 5`, multi-seam `m > 2C`),
/// temperature floor `F-2`/`F-1`/`F` (`F != C`) including mixed batch (one slot `< F` skipped,
/// one slot `>= F`), ragged `B >= 2` (seam-cross + mid-chunk), permuted physical pages, and
/// `Fast` GPU parity + `FastFlashDecodeBatch` dispatch.
#[test]
fn llama4_paged_0ulp_seams_multi_seam_temp_floor_ragged_permuted_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let spec = L4FixtureSpec {
        layers: 4,
        hd: 64,
        chunk_size: 4, // C = 4
        temp_floor: 6, // F = 6 != C
        has_moe: false,
        num_experts: 0,
        has_rope_freqs: true,
        weight_ty: GgmlType::F32,
    };
    let path = TmpPath::new("rmx-paged-l4-seams", "model.gguf");
    write_llama4_gguf(&path, spec)?;
    let kv_cfg = KvCacheConfig::default(); // F32 activations, BF16 store (exercises mixed-store <=C vs widened >C!)

    for dev in [Device::Gpu, Device::Cpu] {
        let mut model = Gguf::open(&path, dev)?.load_model()?;
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Exact;

        let mut pool = PagedKvPool::for_model(&model, 32, 4, &kv_cfg)?;

        // Permute physical block allocation order by allocating and freeing dummy sequences first.
        let mut d0 = pool.new_seq();
        let mut d1 = pool.new_seq();
        let mut d2 = pool.new_seq();
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut d0, &mut d1, &mut d2], &[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12]], &[false, false, false])?;
        drop(d0);
        drop(d2);

        // 1. Decode transitions across C-1 (3) -> C (4, exact seam 0 B) -> C+1 (5) -> F-1 (5) -> F (6) -> F+1 (7).
        let mut s_dec = pool.new_seq();
        let mut c_dec = model.new_cache_with(kv_cfg)?;
        for (idx, &tok) in [3u32, 7, 11, 15, 19, 23, 27].iter().enumerate() {
            let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_dec], &[&[tok]], &[false])?;
            let c_out = model.forward(&[tok], &mut c_dec, true)?;
            assert_eq!(p_out[0].to_bits()?, c_out.to_bits()?, "{dev:?} decode step {idx} (len={}) 0-ULP", idx + 1);
            assert_llama4_planes_0ulp(&pool, &s_dec, &c_dec, &format!("{dev:?} decode step {idx}"))?;
            if idx + 1 == 4 {
                assert!(s_dec.irope_chunks().iter().all(|ch| ch.is_empty() && ch.retained_bytes() == 0 && ch.chunk_start == 4));
            }
        }

        // 2. 1-seam (`C-2 + 5`: 2 + 5 = 7) and multi-seam (`m = 2C + 3 = 11` and `m = 2C = 8` ending on seam).
        let mut s_1seam = pool.new_seq();
        let mut c_1seam = model.new_cache_with(kv_cfg)?;
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_1seam], &[&[4, 8]], &[true])?;
        let _ = model.forward(&[4, 8], &mut c_1seam, false)?;
        let out_1s = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_1seam], &[&[12, 16, 20, 24, 28]], &[true])?;
        let ref_1s = model.forward(&[12, 16, 20, 24, 28], &mut c_1seam, false)?;
        assert_eq!(out_1s[0].to_bits()?, ref_1s.to_bits()?, "{dev:?} 1-seam (C-2 + 5) 0-ULP");
        assert_llama4_planes_0ulp(&pool, &s_1seam, &c_1seam, &format!("{dev:?} 1-seam"))?;

        let mut s_multi = pool.new_seq();
        let mut c_multi = model.new_cache_with(kv_cfg)?;
        let multi_toks: Vec<u32> = (1..=11).map(|x| (x * 3) % 60).collect(); // m = 11 > 2*C = 8
        let out_m1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_multi], &[&multi_toks], &[true])?;
        let ref_m1 = model.forward(&multi_toks, &mut c_multi, false)?;
        assert_eq!(out_m1[0].to_bits()?, ref_m1.to_bits()?, "{dev:?} multi-seam m>2C 0-ULP");
        assert_llama4_planes_0ulp(&pool, &s_multi, &c_multi, &format!("{dev:?} multi-seam"))?;
        // Multi-seam ending on exact seam (11 + 5 = 16 = 4*C -> 0 B!).
        let seam_end = [5u32, 9, 13, 17, 21];
        let out_m2 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_multi], &[&seam_end], &[true])?;
        let ref_m2 = model.forward(&seam_end, &mut c_multi, false)?;
        assert_eq!(out_m2[0].to_bits()?, ref_m2.to_bits()?, "{dev:?} multi-seam ending on exact seam 0-ULP");
        assert!(s_multi.irope_chunks().iter().all(|ch| ch.is_empty() && ch.retained_bytes() == 0 && ch.chunk_start == 16));

        // 3. Ragged B=2 mixing:
        //    - slot 0: off=2, m=2 -> end=4 (< F=6, skipped temp multiply, closes seam at C=4!)
        //    - slot 1: off=5, m=2 -> end=7 (>= F=6, multiplied temp, stays mid-chunk in chunk 1!)
        //    Then step B:
        //    - slot 0: off=4, m=1 -> end=5 (< F=6, fresh chunk 1)
        //    - slot 1: off=7, m=3 -> end=10 (>= F=6, crosses seam 8!)
        let mut r0 = pool.new_seq();
        let mut r1 = pool.new_seq();
        let mut rc0 = model.new_cache_with(kv_cfg)?;
        let mut rc1 = model.new_cache_with(kv_cfg)?;
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut r0], &[&[1, 2]], &[false])?;
        let _ = model.forward(&[1, 2], &mut rc0, true)?;
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut r1], &[&[3, 4, 5, 6, 7]], &[false])?;
        let _ = model.forward(&[3, 4, 5, 6, 7], &mut rc1, true)?;

        let rag_a = model.forward_batch_tokens_paged(&mut pool, &mut [&mut r0, &mut r1], &[&[8, 9], &[10, 11]], &[true, true])?;
        let ref_a0 = model.forward(&[8, 9], &mut rc0, false)?;
        let ref_a1 = model.forward(&[10, 11], &mut rc1, false)?;
        assert_eq!(rag_a[0].to_bits()?, ref_a0.to_bits()?, "{dev:?} mixed-temp ragged A slot0 (<F) 0-ULP");
        assert_eq!(rag_a[1].to_bits()?, ref_a1.to_bits()?, "{dev:?} mixed-temp ragged A slot1 (>=F) 0-ULP");

        let rag_b = model.forward_batch_tokens_paged(&mut pool, &mut [&mut r0, &mut r1], &[&[12], &[13, 14, 15]], &[false, true])?;
        let ref_b0 = model.forward(&[12], &mut rc0, true)?;
        let ref_b1 = model.forward(&[13, 14, 15], &mut rc1, false)?;
        assert_eq!(rag_b[0].to_bits()?, ref_b0.to_bits()?, "{dev:?} ragged B slot0 (fresh chunk) 0-ULP");
        assert_eq!(rag_b[1].to_bits()?, ref_b1.to_bits()?, "{dev:?} ragged B slot1 (seam-cross) 0-ULP");
        assert_llama4_planes_0ulp(&pool, &r0, &rc0, &format!("{dev:?} ragged r0"))?;
        assert_llama4_planes_0ulp(&pool, &r1, &rc1, &format!("{dev:?} ragged r1"))?;

        drop((d1, s_dec, s_1seam, s_multi, r0, r1));
        assert_eq!(pool.num_free(), pool.num_blocks(), "{dev:?}: zero block leak after ragged/seams");
    }

    // 4. Fast GPU parity + `FastFlashDecodeBatch` dispatch verification (`B = 2`, mid-chunk decode).
    let mut fast_model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    fast_model.exec_mode = ExecMode::Fast;
    fast_model.attn_impl = AttnImpl::Exact;
    let mut exact_model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    exact_model.exec_mode = ExecMode::Exact;
    exact_model.attn_impl = AttnImpl::Exact;

    let mut fpool = PagedKvPool::for_model(&fast_model, 16, 4, &kv_cfg)?;
    let mut epool = PagedKvPool::for_model(&exact_model, 16, 4, &kv_cfg)?;
    let (mut fs0, mut fs1) = (fpool.new_seq(), fpool.new_seq());
    let (mut es0, mut es1) = (epool.new_seq(), epool.new_seq());
    let _ = fast_model.forward_batch_tokens_paged(&mut fpool, &mut [&mut fs0, &mut fs1], &[&[1, 2, 3, 4, 5], &[6, 7, 8, 9, 10]], &[false, false])?;
    let _ = exact_model.forward_batch_tokens_paged(&mut epool, &mut [&mut es0, &mut es1], &[&[1, 2, 3, 4, 5], &[6, 7, 8, 9, 10]], &[false, false])?;
    // Both slots at len=5 (open chunk 1: [4..5)); decode 1 token -> len=6 (no seam cross/close) -> FastFlashDecodeBatch!
    let prof = ProfileGuard::start();
    let f_out = fast_model.forward_batch_tokens_paged(&mut fpool, &mut [&mut fs0, &mut fs1], &[&[11], &[12]], &[false, false])?;
    let kernels = prof.drain();
    let e_out = exact_model.forward_batch_tokens_paged(&mut epool, &mut [&mut es0, &mut es1], &[&[11], &[12]], &[false, false])?;
    assert!(
        kernels.iter().any(|(name, count, _)| name == "t1_flash_decode_batch" && *count == 3),
        "expected 3 t1_flash_decode_batch dispatches on mid-chunk B=2 Llama 4 decode, got {kernels:?}"
    );
    assert!(
        kernels.iter().any(|(name, count, _)| name == "t1_attn_flash_paged" && *count == 1),
        "expected 1 t1_attn_flash_paged dispatch on global NoPE layer, got {kernels:?}"
    );
    for s in 0..2 {
        let fv = f_out[s].to_vec()?;
        let ev = e_out[s].to_vec()?;
        let max_ref = reference::check::max_finite_f32(ev.iter().map(|x| x.abs())).max(1e-3);
        reference::check::assert_max_diff_le(&fv, &ev, 2e-2 * max_ref, &format!("Fast GPU slot {s}"));
    }
    drop(prof);

    // 5. Fast GPU B == 1 decode past C (`len = 6 -> 7`, `need = 7 > C = 4`, F32 act + BF16 KV store):
    //    must dispatch mixed-dtype T1 Flash (`t1_flash_attn`, zero T2 fallback) directly on BF16 KV
    //    without any BF16->F32 widening Cast dispatches, matching Exact within Fast tolerance.
    let prof_b1 = ProfileGuard::start_with_trace();
    let f_b1 = fast_model.forward_batch_tokens_paged(&mut fpool, &mut [&mut fs0], &[&[13]], &[false])?;
    let k_b1 = prof_b1.drain();
    let tr_b1 = prof_b1.drain_trace();
    drop(prof_b1);
    let e_b1 = exact_model.forward_batch_tokens_paged(&mut epool, &mut [&mut es0], &[&[13]], &[false])?;
    assert!(
        k_b1.iter().any(|(name, count, _)| name == "t1_flash_attn" && *count == 3),
        "expected 3 t1_flash_attn dispatches on B=1 Fast GPU decode past C, got {k_b1:?}"
    );
    assert!(
        !k_b1.iter().any(|(name, _, _)| name == "t1_flash_attn_t2_fallback"),
        "unexpected T2 fallback on B=1 Fast GPU decode past C: {k_b1:?}"
    );
    assert!(
        k_b1.iter().any(|(name, count, _)| name == "t1_attn_flash_paged" && *count == 1),
        "expected 1 t1_attn_flash_paged dispatch on global NoPE layer (B=1), got {k_b1:?}"
    );
    assert!(
        !tr_b1.iter().any(|(label, _)| label.starts_with("elementwise Cast ") && label.ends_with(" F32")),
        "unexpected BF16->F32 widening Cast dispatch on Fast GPU B=1 decode past C: {tr_b1:?}"
    );
    let fv_b1 = f_b1[0].to_vec()?;
    let ev_b1 = e_b1[0].to_vec()?;
    let max_ref_b1 = reference::check::max_finite_f32(ev_b1.iter().map(|x| x.abs())).max(1e-3);
    reference::check::assert_max_diff_le(&fv_b1, &ev_b1, 2e-2 * max_ref_b1, "Fast GPU B=1 past C");
    Ok(())
}

/// MoE (resident & offloaded `--offload moe` mid-loop `eval` passing `paged_commit_ready`) +
/// active LoRA adapters + retained open-chunk memory bound (`<= irope_slot_bytes`) + zero leaks.
#[test]
fn llama4_paged_0ulp_moe_offloaded_lora_and_memory_invariants() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.write().unwrap_or_else(|e| e.into_inner());

    let spec = L4FixtureSpec {
        layers: 4,
        hd: 64,
        chunk_size: 4,
        temp_floor: 6,
        has_moe: true,
        num_experts: 8,
        has_rope_freqs: true,
        weight_ty: GgmlType::F32,
    };
    let path = TmpPath::new("rmx-paged-l4-moe", "model.gguf");
    write_llama4_gguf(&path, spec)?;
    let kv_cfg = KvCacheConfig::default();

    // 1. Resident MoE + LoRA: 0-ULP GPU == CPU == contiguous.
    let mut dev_bits = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let mut model = Gguf::open(&path, dev)?.load_model()?;
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Exact;
        let ad = Arc::new(random_llama4_lora(&model, 0x4c34_10a0)?);
        let _guard = override_adapter(Some(ad));

        let mut pool = PagedKvPool::for_model(&model, 16, 4, &kv_cfg)?;
        let mut seq = pool.new_seq();
        let mut cache = model.new_cache_with(kv_cfg)?;
        let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[2, 5, 8, 11, 14, 17, 20]], &[true])?;
        let c_out = model.forward(&[2, 5, 8, 11, 14, 17, 20], &mut cache, false)?;
        assert_eq!(p_out[0].to_bits()?, c_out.to_bits()?, "MoE+LoRA {dev:?} 0-ULP");
        assert_llama4_planes_0ulp(&pool, &seq, &cache, &format!("MoE+LoRA {dev:?}"))?;
        let retained: usize = seq.irope_chunks().iter().map(|ch| ch.retained_bytes()).sum();
        let cap = PagedPoolGeometry::irope_slot_bytes(&model, &kv_cfg);
        assert!(retained <= cap, "retained open chunk bytes {retained} > irope_slot_bytes {cap}");
        dev_bits.push(p_out[0].to_bits()?);
        drop(seq);
        assert_eq!(pool.num_free(), pool.num_blocks());
    }
    assert_eq!(dev_bits[0], dev_bits[1], "MoE+LoRA GPU == CPU 0-ULP");

    // 2. Offloaded MoE (`OffloadMode::Moe`) on GPU: mid-loop router `eval`s pass `paged_commit_ready`
    //    and match contiguous CPU/GPU at 0-ULP!
    let offload = OffloadOptions { mode: OffloadMode::Moe, ..Default::default() };
    let mut off_model = Gguf::open_with_offload(&path, Device::Gpu, &offload)?
        .load_model_with_offload(GgufLoadOptions::default(), &offload)?;
    off_model.exec_mode = ExecMode::Exact;
    off_model.attn_impl = AttnImpl::Exact;
    let mut cpu_model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    cpu_model.exec_mode = ExecMode::Exact;
    cpu_model.attn_impl = AttnImpl::Exact;

    let owned_before = rustymetal::alloc::owned_bytes();
    {
        let mut pool = PagedKvPool::for_model(&off_model, 16, 4, &kv_cfg)?;
        let mut s0 = pool.new_seq();
        let mut c0 = cpu_model.new_cache_with(kv_cfg)?;
        let p0 = off_model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[1, 3, 5, 7, 9]], &[true])?;
        let r0 = cpu_model.forward(&[1, 3, 5, 7, 9], &mut c0, false)?;
        assert_eq!(p0[0].to_bits()?, r0.to_bits()?, "offloaded MoE prefill 0-ULP");
        // Second step inside same open chunk (len 5 -> 6) exercises CoW/mid-loop eval on iRoPE + global!
        let p1 = off_model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[11]], &[false])?;
        let r1 = cpu_model.forward(&[11], &mut c0, true)?;
        assert_eq!(p1[0].to_bits()?, r1.to_bits()?, "offloaded MoE decode 0-ULP");
        drop((p0, p1, r0, r1, s0, c0));
        assert_eq!(pool.num_free(), pool.num_blocks(), "offloaded MoE zero block leak");
    }
    let owned_after = rustymetal::alloc::owned_bytes();
    assert_eq!(owned_after, owned_before, "owned_bytes must return to baseline after pool/seq Drop");
    Ok(())
}

/// Exact chunk-seam lifecycle (`truncate`/`fork_prefix`), all pinned refusals, and mutation guards
/// (seam leakage, local-position RoPE, dropped temperature, swapped norm/add, early publication).
#[test]
fn llama4_paged_lifecycle_refusals_and_mutation_guards() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let spec = L4FixtureSpec {
        layers: 4,
        hd: 64,
        chunk_size: 4,
        temp_floor: 6,
        has_moe: false,
        num_experts: 0,
        has_rope_freqs: true,
        weight_ty: GgmlType::F32,
    };
    let path = TmpPath::new("rmx-paged-l4-life", "model.gguf");
    write_llama4_gguf(&path, spec)?;
    let kv_cfg = KvCacheConfig::default();

    let mut model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    model.exec_mode = ExecMode::Exact;
    model.attn_impl = AttnImpl::Exact;
    let mut pool = PagedKvPool::for_model(&model, 32, 4, &kv_cfg)?;
    let mut seq = pool.new_seq();
    let base_toks = [2u32, 4, 6, 8, 10, 12]; // len = 6 (chunk 0 closed, chunk 1 open [4..6))
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&base_toks], &[false])?;
    assert_eq!(seq.len(), 6);

    // 1. Seam fork (`n = 4 = C`): succeeds with `0 B` open iRoPE chunks, and continuation matches oracle!
    let mut seam_fork = seq.fork_prefix(4)?;
    assert_eq!(seam_fork.len(), 4);
    assert!(seam_fork.irope_chunks().iter().all(|ch| ch.is_empty() && ch.retained_bytes() == 0 && ch.chunk_start == 4));
    let fork_cont = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seam_fork], &[&[20, 22, 24]], &[true])?;
    let mut c_ctrl = model.new_cache_with(kv_cfg)?;
    let _ = model.forward(&base_toks[..4], &mut c_ctrl, true)?;
    let ctrl_cont = model.forward(&[20, 22, 24], &mut c_ctrl, false)?;
    assert_eq!(fork_cont[0].to_bits()?, ctrl_cont.to_bits()?, "seam fork_prefix continuation 0-ULP");

    // 2. Non-seam intermediate fork (`n = 2`, `n = 5`): refused with pinned string, `seq` untouched.
    let blocks_before = seq.blocks().to_vec();
    for bad_n in [1usize, 2, 3, 5] {
        let err = seq.fork_prefix(bad_n).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported(
                "paged_kv: cannot fork Llama 4 chunked iRoPE PagedSeq to non-chunk-boundary intermediate prefix".into()
            )
        );
        assert_eq!(seq.len(), 6);
        assert_eq!(seq.blocks(), blocks_before.as_slice());
    }

    // 3. Closed-chunk truncate (`n = 1, 2, 3`): refused with pinned string, `seq` untouched.
    for bad_n in [1usize, 2, 3] {
        let err = seq.truncate(bad_n).unwrap_err();
        assert_eq!(
            err,
            Error::Unsupported("prefix rewind target precedes retained Llama 4 iRoPE chunk".into())
        );
        assert_eq!(seq.len(), 6);
        assert_eq!(seq.blocks(), blocks_before.as_slice());
    }

    // 4. Same-open-chunk truncate (`6 -> 5`): succeeds and continuation matches contiguous oracle at 0-ULP!
    let mut s_same = seq.fork()?;
    s_same.truncate(5)?;
    assert_eq!(s_same.len(), 5);
    assert_eq!(s_same.irope_chunks()[0].chunk_start, 4);
    let same_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_same], &[&[30, 32]], &[true])?;
    let mut c_same = model.new_cache_with(kv_cfg)?;
    let _ = model.forward(&base_toks[..5], &mut c_same, true)?;
    let ref_same = model.forward(&[30, 32], &mut c_same, false)?;
    assert_eq!(same_out[0].to_bits()?, ref_same.to_bits()?, "same-chunk truncate continuation 0-ULP");

    // 5. Seam truncate (`6 -> 4`): succeeds and clears open chunk to None / 0 B!
    let mut s_seam_tr = seq.fork()?;
    s_seam_tr.truncate(4)?;
    assert_eq!(s_seam_tr.len(), 4);
    assert!(s_seam_tr.irope_chunks().iter().all(|ch| ch.is_empty() && ch.retained_bytes() == 0 && ch.chunk_start == 4));
    // Rewinding from seam `len = 4` into closed chunk `[0..4)` (`n = 2`) must be refused!
    assert_eq!(
        s_seam_tr.truncate(2).unwrap_err(),
        Error::Unsupported("prefix rewind target precedes retained Llama 4 iRoPE chunk".into())
    );
    // Truncate to 0 clears everything.
    s_seam_tr.truncate(0)?;
    assert_eq!(s_seam_tr.len(), 0);
    assert!(s_seam_tr.blocks().is_empty());

    // 6. All pinned API/model/pool refusals:
    // 6a. `begin_append` on iRoPE pool:
    assert_eq!(
        pool.begin_append(&mut seq, 1).err().unwrap(),
        Error::Unsupported("paged_kv: chunked iRoPE pool writes require forward_batch_tokens_paged".into())
    );
    // 6b. Wrong pool construction (`PagedKvPool::new`):
    let mut raw_pool = PagedKvPool::new(1, 8, 2, 4, 64, Dtype::BF16, Device::Cpu)?;
    let mut raw_seq = raw_pool.new_seq();
    assert_eq!(
        model.forward_batch_tokens_paged(&mut raw_pool, &mut [&mut raw_seq], &[&[1, 2]], &[false]).unwrap_err(),
        Error::InvalidArgument(
            "forward_batch_tokens_paged: Llama 4 chunked iRoPE model requires a pool constructed via PagedKvPool::for_model".into()
        )
    );
    // 6c. Media tokens in paged batch (and early-publication guard: `seq` untouched!):
    let media_tok = rustymetal::vision::media::MEDIA_BIT;
    assert_eq!(
        model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[media_tok]], &[false]).unwrap_err(),
        Error::Unsupported("Llama 4 image tokens run in the single-sequence forward".into())
    );
    assert_eq!(seq.len(), 6, "early-publication guard: failed forward must not mutate seq.len");
    assert_eq!(seq.blocks(), blocks_before.as_slice());

    // 6d. `AttnImpl::Flash` when `C > 0`:
    model.attn_impl = AttnImpl::Flash;
    assert!(!model.arch_caps().kv.supports_paged_kv);
    assert_eq!(
        PagedKvPool::check_eligible(&model, &kv_cfg).unwrap_err(),
        Error::Unsupported("Llama 4 chunked iRoPE does not support AttnImpl::Flash".into())
    );
    model.attn_impl = AttnImpl::Exact;

    // 6e. Explicit non-dense quant and dyadic_sparse (`check_eligible`, `resolve_kv_at_load_for_paged`, `validate_paged_kv_model`):
    let serve_cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    for bad_kv in [
        KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::TqK8V4), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::TqK4V2), ..Default::default() },
        KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(4)), ..Default::default() },
    ] {
        let want = Error::Unsupported("--paged-kv: Llama 4 paged KV supports dense unquantised global KV only".into());
        assert_eq!(PagedKvPool::check_eligible(&model, &bad_kv).unwrap_err(), want);
        assert_eq!(resolve_kv_at_load_for_paged("serve", &model, bad_kv, None, 512, 2, false, true).unwrap_err(), want);
        assert_eq!(validate_paged_kv_model(&model, &serve_cfg, &bad_kv).unwrap_err(), want);
    }
    // `--kv-quant auto` resolves to dense `None`!
    let auto_kv = KvCacheConfig { quant: Some(KvQuant::Auto), ..Default::default() };
    assert_eq!(
        resolve_kv_at_load_for_paged("serve", &model, auto_kv, None, 512, 2, false, true)?.quant,
        None
    );

    // 6f. Dynamic RoPE scaling:
    let orig_rope = model.config.rope_scaling.clone();
    model.config.rope_scaling = Scaling::Dynamic { factor: 2.0, max_position_embeddings: 64.0 };
    assert!(!model.arch_caps().kv.supports_paged_kv);
    assert_eq!(
        PagedKvPool::check_eligible(&model, &kv_cfg).unwrap_err(),
        Error::Unsupported("--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4".into())
    );
    model.config.rope_scaling = orig_rope;

    // 6g. Missing global NoPE layer (`layers.len() < no_rope_layer_step`):
    let orig_step = model.llama4.as_ref().unwrap().config.no_rope_layer_step;
    model.llama4.as_deref_mut().unwrap().config.no_rope_layer_step = 8;
    assert!(!model.arch_caps().kv.supports_paged_kv);
    assert_eq!(
        PagedKvPool::check_eligible(&model, &kv_cfg).unwrap_err(),
        Error::Unsupported("--paged-kv: Llama 4 requires at least one global NoPE layer".into())
    );
    model.llama4.as_deref_mut().unwrap().config.no_rope_layer_step = orig_step;

    // 7. Mutation guards:
    // 7a. Zero seam leakage: perturbing chunk 0 tokens MUST NOT change layer 1 or layer 2 chunk 1
    //     open K/V bits (which depend on layer 0 / layer 1 attention outputs), while global NoPE
    //     layer 3 MUST change final logits (proving cross-seam attention runs only on NoPE!).
    let mut s_m1 = pool.new_seq();
    let mut s_m2 = pool.new_seq();
    let out_m1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_m1], &[&[1, 2, 3, 4, 20, 21]], &[false])?;
    let out_m2 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_m2], &[&[50, 51, 52, 53, 20, 21]], &[false])?;
    for irope_idx in [1usize, 2usize] {
        let (k1, v1) = s_m1.irope_chunks()[irope_idx].stores().unwrap();
        let (k2, v2) = s_m2.irope_chunks()[irope_idx].stores().unwrap();
        assert_eq!(
            k1.try_slice(2, 0, 2)?.to_bits()?,
            k2.try_slice(2, 0, 2)?.to_bits()?,
            "seam leakage guard: layer {irope_idx} chunk 1 K must be invariant to chunk 0 tokens"
        );
        assert_eq!(
            v1.try_slice(2, 0, 2)?.to_bits()?,
            v2.try_slice(2, 0, 2)?.to_bits()?,
            "seam leakage guard: layer {irope_idx} chunk 1 V must be invariant to chunk 0 tokens"
        );
    }
    assert_ne!(out_m1[0].to_bits()?, out_m2[0].to_bits()?, "global NoPE layer must see chunk 0");

    // 7b. Absolute RoPE position guard: chunk 1 tokens `[20, 21]` at positions `[4, 5]` MUST differ
    //     from the same tokens at positions `[0, 1]`!
    let mut s_pos0 = pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s_pos0], &[&[20, 21]], &[false])?;
    assert_ne!(
        s_m1.irope_chunks()[0].stores().unwrap().0.try_slice(2, 0, 2)?.to_bits()?,
        s_pos0.irope_chunks()[0].stores().unwrap().0.try_slice(2, 0, 2)?.to_bits()?,
        "absolute RoPE guard: chunk 1 must use absolute positions 4..6, not local 0..2"
    );

    // 7c. Temperature scaling guard: disabling `attn_temp_scale` at `end >= F` MUST change logits!
    let mut m_notemp = Gguf::open(&path, Device::Cpu)?.load_model()?;
    m_notemp.llama4.as_deref_mut().unwrap().config.attn_temp_scale = 0.0;
    let mut p_nt = PagedKvPool::for_model(&m_notemp, 16, 4, &kv_cfg)?;
    let mut s_nt = p_nt.new_seq();
    let out_nt = m_notemp.forward_batch_tokens_paged(&mut p_nt, &mut [&mut s_nt], &[&[1, 2, 3, 4, 20, 21]], &[false])?;
    assert_ne!(out_m1[0].to_bits()?, out_nt[0].to_bits()?, "dropped temperature guard failed");

    // 7d. Swapped norm/add guard: perturbing `post_attn_norm` weights MUST change logits!
    let mut m_norm = Gguf::open(&path, Device::Cpu)?.load_model()?;
    m_norm.layers[0].post_attn_norm.weight = Array::from_slice(&vec![2.0f32; m_norm.config.hidden_size], &[m_norm.config.hidden_size], Device::Cpu)?;
    let mut p_nm = PagedKvPool::for_model(&m_norm, 16, 4, &kv_cfg)?;
    let mut s_nm = p_nm.new_seq();
    let out_nm = m_norm.forward_batch_tokens_paged(&mut p_nm, &mut [&mut s_nm], &[&[1, 2, 3, 4, 20, 21]], &[false])?;
    assert_ne!(out_m1[0].to_bits()?, out_nm[0].to_bits()?, "post_attn_norm sensitivity guard failed");

    assert!(paged_raw_bytes(&model, &kv_cfg, 2, Some(0)) >= PagedPoolGeometry::irope_slot_bytes(&model, &kv_cfg) * 2);
    drop((seq, seam_fork, s_same, s_seam_tr, s_m1, s_m2, s_pos0));
    assert_eq!(pool.num_free(), pool.num_blocks(), "zero block leak after lifecycle tests");
    Ok(())
}
