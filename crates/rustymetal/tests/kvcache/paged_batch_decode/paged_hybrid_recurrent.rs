//! Slice 2a (`paged-kv-hybrid-recurrent`) proofs:
//! - Compacted `PagedPoolGeometry` (`num_attn_layers`, `~75%` fewer layers on 3:1 hybrids)
//! - Exact `0-ULP` GPU == CPU == contiguous (`AttnImpl::Exact` & `AttnImpl::Flash`, incl. initial
//!   prefill logits and committed GDN/ShortConv `LinearState` bits) for `Qwen35Hybrid` and
//!   `Lfm2` / `Lfm2Moe`
//! - Fast GPU dense, packed `TqK8V4` (`tq4_protect_boundaries = false` asserting T1 paged kernel
//!   dispatch + boundary-Q8 case), and `SealedTq4` crossing the 80-token seal boundary (`>= 1`
//!   packed sealed page created and attended)
//! - Recurrent `PagedSeq` fail-closed mid-`truncate` / mid-`fork_prefix`, public raw append
//!   desync refusals (`begin_append` + `begin_batch_append`), and atomic rollback
//! - Non-eligible recurrent architectures (pure-Mamba Nemotron-H, `Qwen4`, pure-linear) stay refused.

use super::paged_hybrid_fixtures::{
    build_qwen35_hybrid, write_tiny_lfm2_gguf, write_tiny_nemotron_h_mamba_gguf,
};
use super::{ALLOC_GATE, TmpPath, det_vec, write_tiny_qwen4_gguf};
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::gguf::Gguf;
use rustymetal::kvcache::{KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq, SlotQkv};
use rustymetal::nn::ArchId;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_model};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};

struct ProfileGuard;
impl ProfileGuard {
    fn start() -> Self {
        set_kernel_profile(true);
        let _ = kernel_profile();
        Self
    }
    fn drain(&self) -> Vec<(String, usize, f64)> {
        kernel_profile()
    }
}
impl Drop for ProfileGuard {
    fn drop(&mut self) {
        set_kernel_profile(false);
        let _ = kernel_profile();
    }
}

fn profile_count(prof: &[(String, usize, f64)], label: &str) -> usize {
    prof.iter().filter(|(k, _, _)| k == label).map(|(_, n, _)| *n).sum()
}

/// Assert 0-ULP parity of every committed `LinearState` (`conv` and `s` bits) between a paged
/// sequence and its contiguous `KvCache` twin across all `total_layers`.
fn assert_linear_states_0ulp(seq: &PagedSeq, cache: &KvCache, total_layers: usize, ctx: &str) -> Result<()> {
    assert_eq!(seq.linear_layers(), total_layers, "{ctx}: linear_layers mismatch");
    for l in 0..total_layers {
        match (seq.linear_state(l), cache.linear_state(l)) {
            (Some(ps), Some(cs)) => {
                assert_eq!(ps.conv.to_bits()?, cs.conv.to_bits()?, "{ctx}: layer {l} conv bits mismatch");
                assert_eq!(ps.s.to_bits()?, cs.s.to_bits()?, "{ctx}: layer {l} s bits mismatch");
            }
            (None, None) => {}
            (p, c) => panic!("{ctx}: layer {l} presence mismatch (paged={}, contig={})", p.is_some(), c.is_some()),
        }
    }
    Ok(())
}

/// T1: `Qwen35Hybrid` 3:1 compacted `PagedKvPool` (`2` vs `8` layers), `0-ULP` GPU == CPU ==
/// contiguous (cold prefill + ragged `B = 2` + decode + `LinearState` bits) across `Exact` & `Flash`,
/// active LoRA, and Fast GPU dense / packed `TqK8V4` / boundary-Q8 `TqK8V4` / `>= 80`-tok `SealedTq4`.
#[test]
fn qwen35_hybrid_paged_0ulp_exact_flash_compaction_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let kinds = [true, true, true, false, true, true, true, false];
    let prefix = [1u32, 5, 9, 13, 17, 21];
    let s0_step1 = [25u32];
    let s1_step1 = [29u32, 33, 37];
    let s0_step2 = [41u32];
    let s1_step2 = [45u32];

    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = build_qwen35_hybrid(&kinds, dev)?;
            model.attn_impl = attn;
            assert_eq!(model.arch_id(), ArchId::Qwen35Hybrid);
            assert!(model.arch_caps().kv.supports_paged_kv);
            assert!(model.arch_caps().kv.has_recurrent_state);

            let cfg = KvCacheConfig::default();
            let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
            assert_eq!(geom.paged_layers, 2, "3:1 8-layer hybrid must compact to 2 attention layers");
            assert_eq!(geom.layer_to_pool, vec![None, None, None, Some(0), None, None, None, Some(1)]);
            assert_eq!(geom.recurrent_layers, vec![0, 1, 2, 4, 5, 6]);
            assert!(geom.has_recurrent);
            assert!(geom.swa_specs.is_empty());
            assert!(PagedPoolGeometry::recurrent_slot_bytes(&model) > 0);
            assert!(paged_raw_bytes(&model, &cfg, 2, Some(0)) >= PagedPoolGeometry::recurrent_slot_bytes(&model) * 2);

            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            assert_eq!(pool.layers(), 2);
            assert_eq!(
                pool.bucketed_bytes(),
                PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg)
            );
            let uncompacted = PagedKvPool::estimate_bucketed_bytes(8, 16, 2, 4, 64, Dtype::BF16, None, true);
            assert!(pool.bucketed_bytes() * 2 < uncompacted, "compacted pool must save >50% vs 8-layer pool");

            let mut seq_root = pool.new_seq();
            assert!(seq_root.has_recurrent_state());
            let mut c0 = model.new_cache_with(cfg)?;
            let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq_root], &[&prefix], &[true])?;
            let c_pre = model.forward(&prefix, &mut c0, false)?;
            let pre_bits = p_pre[0].to_bits()?;
            assert_eq!(pre_bits, c_pre.to_bits()?, "Qwen3.5 prefill paged != contiguous ({attn:?}, {dev:?})");
            assert_linear_states_0ulp(&seq_root, &c0, kinds.len(), "Qwen3.5 prefill")?;

            // Exact anchor fork at len == 6 clones both blocks and LinearState.
            let mut seq0 = seq_root.fork()?;
            let mut seq1 = seq_root.fork()?;
            drop(seq_root);
            let mut c1 = model.new_cache_with(cfg)?;
            let _ = model.forward(&prefix, &mut c1, true)?.to_bits()?;

            // Ragged B = 2: slot 0 decodes 1 token, slot 1 prefills 3 tokens.
            let p1 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut seq0, &mut seq1],
                &[&s0_step1, &s1_step1],
                &[false, true],
            )?;
            let w0_1 = model.forward(&s0_step1, &mut c0, true)?;
            let w1_1 = model.forward(&s1_step1, &mut c1, false)?;
            assert_eq!(p1[0].to_bits()?, w0_1.to_bits()?, "Qwen3.5 slot0 step1 ({attn:?}, {dev:?})");
            assert_eq!(p1[1].to_bits()?, w1_1.to_bits()?, "Qwen3.5 slot1 step1 ({attn:?}, {dev:?})");
            assert_linear_states_0ulp(&seq0, &c0, kinds.len(), "Qwen3.5 slot0 step1")?;
            assert_linear_states_0ulp(&seq1, &c1, kinds.len(), "Qwen3.5 slot1 step1")?;

            // Follow-up B = 2 decode verifies committed LinearState + CoW KV blocks.
            let p2 = model.forward_batch_tokens_paged(
                &mut pool,
                &mut [&mut seq0, &mut seq1],
                &[&s0_step2, &s1_step2],
                &[false, false],
            )?;
            let w0_2 = model.forward(&s0_step2, &mut c0, true)?;
            let w1_2 = model.forward(&s1_step2, &mut c1, true)?;
            assert_eq!(p2[0].to_bits()?, w0_2.to_bits()?, "Qwen3.5 slot0 step2 ({attn:?}, {dev:?})");
            assert_eq!(p2[1].to_bits()?, w1_2.to_bits()?, "Qwen3.5 slot1 step2 ({attn:?}, {dev:?})");
            assert_linear_states_0ulp(&seq0, &c0, kinds.len(), "Qwen3.5 slot0 step2")?;
            assert_linear_states_0ulp(&seq1, &c1, kinds.len(), "Qwen3.5 slot1 step2")?;

            // Include initial cold prefill + ragged step 1 + decode step 2 in GPU == CPU vector.
            let mut bits = pre_bits;
            bits.extend(p1[0].to_bits()?);
            bits.extend(p1[1].to_bits()?);
            bits.extend(p2[0].to_bits()?);
            bits.extend(p2[1].to_bits()?);
            dev_bits.push(bits);
        }
        assert_eq!(dev_bits[0], dev_bits[1], "Qwen3.5 paged GPU != CPU ({attn:?})");
    }

    // Active LoRA adapter covering both GDN and Attention projections stays 0-ULP vs contiguous.
    let model = build_qwen35_hybrid(&kinds, Device::Gpu)?;
    let lora_cfg = rustymetal::lora::LoraConfig {
        r: 2,
        alpha: 4.0,
        target_modules: rustymetal::lora::Targets::Modules(
            ["q_proj", "o_proj", "in_proj_qkv", "out_proj"].into_iter().map(String::from).collect(),
        ),
        seed: 77,
        ..Default::default()
    };
    let mut ad = rustymetal::lora::LoraAdapter::new(&model, lora_cfg)?;
    let params = ad
        .params()
        .iter()
        .enumerate()
        .map(|(k, p)| {
            if k % 2 == 1 {
                Array::from_slice(&det_vec(800 + k as u64, p.size(), 0.25), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    let _guard = rustymetal::lora::override_adapter(Some(std::sync::Arc::new(ad)));
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default())?;
    let mut seq = pool.new_seq();
    let mut c = model.new_cache();
    let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&prefix], &[false])?;
    let c_out = model.forward(&prefix, &mut c, true)?;
    assert_eq!(p_out[0].to_bits()?, c_out.to_bits()?, "Qwen3.5 LoRA paged != contiguous");
    drop(_guard);

    // Fast GPU dense, boundary-Q8 TqK8V4, and packed TqK8V4 (tq4_protect_boundaries = false)
    // asserting packed T1 paged kernel dispatch + repeatability.
    let mut m_fast = build_qwen35_hybrid(&kinds, Device::Gpu)?;
    m_fast.exec_mode = ExecMode::Fast;
    m_fast.attn_impl = AttnImpl::Flash;
    for (quant, protect_b, expect_packed_v) in [
        (None, false, false),
        (Some(KvQuant::TqK8V4), true, false),
        (Some(KvQuant::TqK8V4), false, true),
    ] {
        let kv_cfg = KvCacheConfig { quant, tq4_protect_boundaries: protect_b, ..Default::default() };
        let run_fast = |profile: bool| -> Result<Vec<u32>> {
            let mut p = PagedKvPool::for_model(&m_fast, 8, 4, &kv_cfg)?;
            if expect_packed_v {
                assert!(p.v_plane(0)?.as_tq4().is_some(), "expected packed TQ4 V plane on layer 0");
                assert!(p.v_plane(1)?.as_tq4().is_some(), "expected packed TQ4 V plane on layer 1");
            }
            let mut s0 = p.new_seq();
            let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&prefix], &[false])?;
            let mut s1 = s0.fork()?;
            let pg = profile.then(ProfileGuard::start);
            let out = m_fast.forward_batch_tokens_paged(
                &mut p,
                &mut [&mut s0, &mut s1],
                &[&s0_step1, &s1_step1],
                &[false, false],
            )?;
            if let Some(g) = pg {
                let prof = g.drain();
                if expect_packed_v {
                    assert!(
                        profile_count(&prof, "t1_tq4_flash_decode_paged") > 0,
                        "expected packed T1 TqK8V4 paged decode dispatch, got {prof:?}"
                    );
                }
            }
            let mut bits = out[0].to_bits()?;
            bits.extend(out[1].to_bits()?);
            Ok(bits)
        };
        let b0 = run_fast(true)?;
        assert_eq!(b0, run_fast(false)?, "Qwen3.5 Fast paged ({quant:?}, protect={protect_b}) not repeatable");
    }

    // Fast GPU SealedTq4 crossing the 80-token seal boundary (16 sinks + 64-row sealed page + 4 tail)
    // and decoding from packed sealed KV (asserting sealed page creation, T1 attend dispatch, repeatability).
    let long_pre: Vec<u32> = (0..84u32).map(|i| (i * 7 + 1) % 79).collect();
    let sealed_cfg = KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() };
    let run_sealed = |profile: bool| -> Result<Vec<u32>> {
        let mut p = PagedKvPool::for_model(&m_fast, 8, 64, &sealed_cfg)?;
        let mut s0 = p.new_seq();
        let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&long_pre], &[false])?;
        assert!(p.used_blocks() >= 1 && !s0.blocks().is_empty(), "expected >= 1 sealed page at len=84");
        let pg = profile.then(ProfileGuard::start);
        let out = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&[5u32]], &[false])?;
        if let Some(g) = pg {
            let prof = g.drain();
            assert!(
                profile_count(&prof, "t1_tq4_paged_sealed_attend") > 0,
                "expected T1 paged sealed attend dispatch on Qwen3.5 decode, got {prof:?}"
            );
        }
        out[0].to_bits()
    };
    let sb0 = run_sealed(true)?;
    assert_eq!(sb0, run_sealed(false)?, "Qwen3.5 Fast SealedTq4 (>80 tok) not repeatable");

    // Pure-linear Qwen3.5 (0 attention layers) fails closed with pinned recurrent refusal.
    let pure_lin = build_qwen35_hybrid(&[true; 4], Device::Cpu)?;
    match PagedKvPool::check_eligible(&pure_lin, &KvCacheConfig::default()) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "paged_kv: model has recurrent state; paged KV is not supported"),
        other => panic!("expected pure-linear refusal, got {other:?}"),
    }
    Ok(())
}

/// T2: `Lfm2` (dense) and `Lfm2Moe` compacted `PagedKvPool` (`2` attention layers), `F32` residual
/// over `BF16` and `F32` KV stores, `0-ULP` GPU == CPU == contiguous (cold prefill, ragged step 1,
/// decode step 2, and ShortConv `LinearState` bits), packed `TqK8V4`
/// (`tq4_protect_boundaries = false`), and `>= 80`-tok `SealedTq4` decode.
#[test]
fn lfm2_and_lfm2_moe_paged_0ulp_exact_flash_compaction_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let prefix = [1u32, 3, 5, 7, 9, 11];
    let s0_step = [15u32];
    let s1_step = [19u32, 23, 27];
    let s0_next = [31u32];
    let s1_next = [35u32];
    let long_pre: Vec<u32> = (0..84u32).map(|i| (i * 5 + 1) % 63).collect();

    for (moe, tag, want_total_blocks) in [(false, "lfm2-dense", 8usize), (true, "lfm2-moe", 10usize)] {
        let path = TmpPath::new("rmx-paged-lfm2", &format!("{tag}.gguf"));
        write_tiny_lfm2_gguf(&path, moe)?;
        for (attn, store_dt) in [
            (AttnImpl::Exact, None),
            (AttnImpl::Exact, Some(Dtype::F32)),
            (AttnImpl::Flash, None),
        ] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?.load_model()?;
                model.attn_impl = attn;
                assert_eq!(model.arch_id(), ArchId::Lfm2);
                assert!(model.arch_caps().kv.supports_paged_kv);
                let cfg = KvCacheConfig { store_dtype: store_dt, ..Default::default() };
                let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
                assert_eq!(geom.paged_layers, 2);
                assert_eq!(geom.total_layers(), want_total_blocks);
                assert!(geom.has_recurrent);
                assert!(PagedPoolGeometry::recurrent_slot_bytes(&model) > 0);

                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                assert_eq!(pool.layers(), 2);
                assert_eq!(
                    pool.bucketed_bytes(),
                    PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg)
                );

                let mut root = pool.new_seq();
                let mut c0 = model.new_cache_with(cfg)?;
                let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut root], &[&prefix], &[true])?;
                let c_pre = model.forward(&prefix, &mut c0, false)?;
                let pre_bits = p_pre[0].to_bits()?;
                assert_eq!(pre_bits, c_pre.to_bits()?, "{tag} prefill ({attn:?}, {store_dt:?}, {dev:?})");
                assert_linear_states_0ulp(&root, &c0, want_total_blocks, &format!("{tag} prefill"))?;

                let mut seq0 = root.fork()?;
                let mut seq1 = root.fork()?;
                drop(root);
                let mut c1 = model.new_cache_with(cfg)?;
                let _ = model.forward(&prefix, &mut c1, true)?.to_bits()?;

                let p1 = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut seq0, &mut seq1],
                    &[&s0_step, &s1_step],
                    &[false, true],
                )?;
                let w0 = model.forward(&s0_step, &mut c0, true)?;
                let w1 = model.forward(&s1_step, &mut c1, false)?;
                assert_eq!(p1[0].to_bits()?, w0.to_bits()?, "{tag} slot0 step1 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_eq!(p1[1].to_bits()?, w1.to_bits()?, "{tag} slot1 step1 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_linear_states_0ulp(&seq0, &c0, want_total_blocks, &format!("{tag} slot0 step1"))?;
                assert_linear_states_0ulp(&seq1, &c1, want_total_blocks, &format!("{tag} slot1 step1"))?;

                let p2 = model.forward_batch_tokens_paged(
                    &mut pool,
                    &mut [&mut seq0, &mut seq1],
                    &[&s0_next, &s1_next],
                    &[false, false],
                )?;
                let w0_2 = model.forward(&s0_next, &mut c0, true)?;
                let w1_2 = model.forward(&s1_next, &mut c1, true)?;
                assert_eq!(p2[0].to_bits()?, w0_2.to_bits()?, "{tag} slot0 step2 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_eq!(p2[1].to_bits()?, w1_2.to_bits()?, "{tag} slot1 step2 ({attn:?}, {store_dt:?}, {dev:?})");
                assert_linear_states_0ulp(&seq0, &c0, want_total_blocks, &format!("{tag} slot0 step2"))?;
                assert_linear_states_0ulp(&seq1, &c1, want_total_blocks, &format!("{tag} slot1 step2"))?;

                // Include initial cold prefill + ragged step 1 + decode step 2 in GPU == CPU vector.
                let mut bits = pre_bits;
                bits.extend(p1[0].to_bits()?);
                bits.extend(p1[1].to_bits()?);
                bits.extend(p2[0].to_bits()?);
                bits.extend(p2[1].to_bits()?);
                dev_bits.push(bits);
            }
            assert_eq!(dev_bits[0], dev_bits[1], "{tag} paged GPU != CPU ({attn:?}, {store_dt:?})");
        }

        // Fast GPU dense + packed TqK8V4 (`tq4_protect_boundaries = false`) + `>= 80`-tok SealedTq4.
        let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
        m_fast.exec_mode = ExecMode::Fast;
        m_fast.attn_impl = AttnImpl::Flash;
        for quant in [None, Some(KvQuant::TqK8V4)] {
            let kv_cfg = KvCacheConfig { quant, tq4_protect_boundaries: false, ..Default::default() };
            let run_once = |profile: bool| -> Result<Vec<u32>> {
                let mut p = PagedKvPool::for_model(&m_fast, 8, 4, &kv_cfg)?;
                if quant == Some(KvQuant::TqK8V4) {
                    assert!(p.v_plane(0)?.as_tq4().is_some(), "{tag}: expected packed TQ4 V plane");
                }
                let mut s0 = p.new_seq();
                let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&prefix], &[false])?;
                let mut s1 = s0.fork()?;
                let pg = profile.then(ProfileGuard::start);
                let out = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0, &mut s1], &[&s0_step, &s1_step], &[false, false])?;
                if let Some(g) = pg {
                    let prof = g.drain();
                    if quant == Some(KvQuant::TqK8V4) {
                        assert!(
                            profile_count(&prof, "t1_tq4_flash_decode_paged") > 0,
                            "{tag}: expected packed T1 TqK8V4 paged decode dispatch, got {prof:?}"
                        );
                    }
                }
                let mut bits = out[0].to_bits()?;
                bits.extend(out[1].to_bits()?);
                Ok(bits)
            };
            let b0 = run_once(true)?;
            assert_eq!(b0, run_once(false)?, "{tag} Fast ({quant:?}) not repeatable");
        }

        let sealed_cfg = KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() };
        let run_sealed = |profile: bool| -> Result<Vec<u32>> {
            let mut p = PagedKvPool::for_model(&m_fast, 8, 64, &sealed_cfg)?;
            let mut s0 = p.new_seq();
            let _ = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&long_pre], &[false])?;
            assert!(p.used_blocks() >= 1 && !s0.blocks().is_empty(), "{tag}: expected >= 1 sealed page at len=84");
            let pg = profile.then(ProfileGuard::start);
            let out = m_fast.forward_batch_tokens_paged(&mut p, &mut [&mut s0], &[&[3u32]], &[false])?;
            if let Some(g) = pg {
                let prof = g.drain();
                assert!(
                    profile_count(&prof, "t1_tq4_paged_sealed_attend") > 0,
                    "{tag}: expected T1 paged sealed attend dispatch, got {prof:?}"
                );
            }
            out[0].to_bits()
        };
        let sb0 = run_sealed(true)?;
        assert_eq!(sb0, run_sealed(false)?, "{tag} Fast SealedTq4 (>80 tok) not repeatable");
        let _ = std::fs::remove_file(&path);
    }
    Ok(())
}

/// T3: Recurrent `PagedSeq` fails closed on intermediate `truncate`/`fork_prefix` with exact pinned
/// strings, refuses public raw KV-only `begin_append` & `begin_batch_append` without corrupting
/// state, permits exact-anchor `fork()` and valid model continuation, and rolls back atomically.
#[test]
fn recurrent_paged_seq_refuses_mid_truncate_and_fork_and_atomic_rollback() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let kinds = [true, false, true, false];
    let model = build_qwen35_hybrid(&kinds, Device::Gpu)?;
    let mut pool = PagedKvPool::for_model(&model, 16, 4, &KvCacheConfig::default())?;
    let mut seq = pool.new_seq();
    let mut c_ref = model.new_cache();
    assert!(seq.has_recurrent_state());
    assert_eq!(seq.linear_layers(), 4);
    assert!(seq.linear_state(0).is_none());

    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4, 5, 6]], &[false])?;
    let _ = model.forward(&[1, 2, 3, 4, 5, 6], &mut c_ref, true)?.to_bits()?;
    assert_eq!(seq.len(), 6);
    assert!(seq.linear_state(0).is_some());
    assert!(seq.linear_state(1).is_none());
    let conv_before = seq.linear_state(0).unwrap().conv.to_bits()?;
    let s_before = seq.linear_state(0).unwrap().s.to_bits()?;
    let conv2_before = seq.linear_state(2).unwrap().conv.to_bits()?;
    let s2_before = seq.linear_state(2).unwrap().s.to_bits()?;

    // Intermediate truncate & fork fail closed with pinned strings.
    match seq.truncate(3) {
        Err(Error::Unsupported(m)) => {
            assert_eq!(m, "paged_kv: cannot truncate recurrent PagedSeq to intermediate prefix");
        }
        other => panic!("expected recurrent mid-truncate refusal, got {other:?}"),
    }
    match seq.fork_prefix(3) {
        Err(Error::Unsupported(m)) => {
            assert_eq!(m, "paged_kv: cannot fork recurrent PagedSeq to intermediate prefix");
        }
        other => panic!("expected recurrent mid-fork refusal, got {other:?}"),
    }
    match seq.truncate(7) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "truncate: new_len 7 exceeds seq.len 6"),
        other => panic!("expected truncate OOB, got {other:?}"),
    }
    match seq.fork_prefix(7) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "fork_prefix: prefix_len 7 exceeds seq.len 6"),
        other => panic!("expected fork_prefix OOB, got {other:?}"),
    }

    // Exact-anchor fork (n == len) and no-op truncate(len) succeed and preserve LinearState.
    let forked = seq.fork_prefix(6)?;
    assert_eq!(forked.len(), 6);
    assert_eq!(forked.linear_state(0).unwrap().conv.to_bits()?, conv_before);
    assert_eq!(forked.linear_state(0).unwrap().s.to_bits()?, s_before);
    seq.truncate(6)?;
    assert_eq!(seq.len(), 6);

    let orig_blocks = seq.blocks().to_vec();
    let orig_free = pool.num_free();

    // Public raw path 1: begin_append(t > 0) fails closed before mutation on recurrent pool.
    assert!(
        matches!(pool.begin_append(&mut seq, 2), Err(Error::Unsupported(_))),
        "raw begin_append must refuse positive-token writes on recurrent pools"
    );
    assert_eq!((seq.len(), seq.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));
    assert_eq!(seq.linear_state(0).unwrap().conv.to_bits()?, conv_before);
    assert_eq!(seq.linear_state(0).unwrap().s.to_bits()?, s_before);
    assert_eq!(seq.linear_state(2).unwrap().conv.to_bits()?, conv2_before);
    assert_eq!(seq.linear_state(2).unwrap().s.to_bits()?, s2_before);

    // Public raw path 2: begin_batch_append + write_and_attend_layer + commit_with_roots fails
    // closed when recurrent layers were not freshly staged.
    let (h, hkv, hd) = (model.config.num_heads, model.config.num_kv_heads, model.config.head_dim);
    let q_raw = Array::from_slice(&det_vec(101, h * 2 * hd, 0.1), &[1, h, 2, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let k_raw = Array::from_slice(&det_vec(102, hkv * 2 * hd, 0.1), &[1, hkv, 2, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
    let v_raw = Array::from_slice(&det_vec(103, hkv * 2 * hd, 0.1), &[1, hkv, 2, hd], Device::Gpu)?.try_astype(Dtype::BF16)?;
    {
        let mut seqs = [&mut seq];
        let mut tx = pool.begin_batch_append(&mut seqs, &[2])?;
        let mut last = Vec::new();
        for l in 0..2 {
            last = tx.write_and_attend_layer(
                l,
                &[SlotQkv { q: &q_raw, k: &k_raw, v: &v_raw }],
                1.0 / (hd as f32).sqrt(),
                AttnImpl::Exact,
                ExecMode::Exact,
            )?;
        }
        let refs: Vec<&Array> = last.iter().collect();
        assert!(
            matches!(tx.commit_with_roots(&refs), Err(Error::Unsupported(_))),
            "raw begin_batch_append commit without fresh recurrent staging must fail closed"
        );
    }
    assert_eq!((seq.len(), seq.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));
    assert_eq!(seq.linear_state(0).unwrap().conv.to_bits()?, conv_before);
    assert_eq!(seq.linear_state(0).unwrap().s.to_bits()?, s_before);
    assert_eq!(seq.linear_state(2).unwrap().conv.to_bits()?, conv2_before);
    assert_eq!(seq.linear_state(2).unwrap().s.to_bits()?, s2_before);

    // Atomic rollback: holding a live alias to pool.k_pool(0) fails commit and leaves seq.linear intact.
    let held_k = pool.k_pool(0)?.clone();
    let err = model
        .forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[7, 8, 9]], &[false])
        .unwrap_err();
    drop(held_k);
    assert!(matches!(err, Error::InvalidArgument(_)), "expected donation refusal, got {err:?}");
    assert_eq!((seq.len(), seq.blocks(), pool.num_free()), (6, orig_blocks.as_slice(), orig_free));
    assert_eq!(seq.linear_state(0).unwrap().conv.to_bits()?, conv_before, "rollback must preserve conv");
    assert_eq!(seq.linear_state(0).unwrap().s.to_bits()?, s_before, "rollback must preserve S");

    // Valid model continuation after refused raw appends & donation rollback stays 0-ULP vs contiguous.
    let p_cont = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[7, 8, 9]], &[false])?;
    let c_cont = model.forward(&[7, 8, 9], &mut c_ref, true)?;
    assert_eq!(p_cont[0].to_bits()?, c_cont.to_bits()?, "continuation after refusals must stay 0-ULP");
    assert_linear_states_0ulp(&seq, &c_ref, kinds.len(), "continuation after refusals")?;

    // fork_prefix(0) and release()/truncate(0) clear linear state cleanly.
    let empty_fork = seq.fork_prefix(0)?;
    assert_eq!(empty_fork.len(), 0);
    assert!(empty_fork.has_recurrent_state());
    assert!(empty_fork.linear_state(0).is_none());
    seq.release()?;
    assert_eq!(seq.len(), 0);
    assert!(seq.blocks().is_empty());
    assert!(seq.linear_state(0).is_none());
    drop(forked);
    drop(empty_fork);
    drop(seq);
    assert_eq!(pool.num_free(), pool.num_blocks());
    Ok(())
}

/// T4: Non-eligible recurrent architectures (pure-Mamba Nemotron-H and `Qwen4`) remain refused across
/// `PagedKvPool::check_eligible`, `validate_paged_kv_model`, and `forward_batch_tokens_paged`.
#[test]
fn non_eligible_recurrent_archs_stay_refused() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    const WANT: &str = "paged_kv: model has recurrent state; paged KV is not supported";
    let serve_cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let kv_cfg = KvCacheConfig::default();

    let p_nh = TmpPath::new("rmx-paged-nh-refuse", "nh.gguf");
    write_tiny_nemotron_h_mamba_gguf(&p_nh)?;
    let nh = Gguf::open(&p_nh, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&p_nh);
    assert_eq!(nh.arch_id(), ArchId::NemotronH);
    assert!(!nh.arch_caps().kv.supports_paged_kv);
    assert_eq!(PagedKvPool::check_eligible(&nh, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    assert_eq!(validate_paged_kv_model(&nh, &serve_cfg, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    let mut dummy_pool = PagedKvPool::new(1, 4, nh.config.num_kv_heads, 4, nh.config.head_dim, Dtype::BF16, Device::Cpu)?;
    let mut dummy_seq = dummy_pool.new_seq();
    assert_eq!(
        nh.forward_batch_tokens_paged(&mut dummy_pool, &mut [&mut dummy_seq], &[&[1, 2]], &[false])
            .unwrap_err(),
        Error::Unsupported(WANT.into())
    );

    let p_q4 = TmpPath::new("rmx-paged-q4-refuse", "q4.gguf");
    write_tiny_qwen4_gguf(&p_q4)?;
    let q4 = Gguf::open(&p_q4, Device::Cpu)?.load_model()?;
    let _ = std::fs::remove_file(&p_q4);
    assert_eq!(q4.arch_id(), ArchId::Qwen4);
    assert!(!q4.arch_caps().kv.supports_paged_kv);
    assert_eq!(PagedKvPool::check_eligible(&q4, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    assert_eq!(validate_paged_kv_model(&q4, &serve_cfg, &kv_cfg).unwrap_err(), Error::Unsupported(WANT.into()));
    Ok(())
}
