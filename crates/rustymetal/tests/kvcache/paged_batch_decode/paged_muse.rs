//! Slice 1 (`paged-kv-muse-glimmer-dense`) proofs:
//! - Compacted global-only `PagedKvPool` (NoPE full-causal `!is_swa` layers) + per-slot bounded
//!   dense SWA rings (`is_swa` interleaved-RoPE layers) reusing `SwaBatchState` verbatim
//! - Strict `0-ULP` (`to_bits()`) `GPU == CPU == contiguous` across `AttnImpl::Exact` &
//!   `AttnImpl::Flash`, store dtypes (`F32/F32`, `F32/BF16`, `BF16/BF16`, `F16`), `B = 1` &
//!   ragged `B >= 2` with differing offsets & permuted physical pages, all/last logits + logical
//!   K/V plane bits, and all 3 `attn_gate` variants (fused 4-out `qkv`, separate `ml.attn_gate`,
//!   folded `None`)
//! - SWA boundaries (`W-1`, `W`, `W+1`, physical ring wrap & seam straddle), same-slot rewind,
//!   exact-anchor CoW fork & divergence, LoRA (`AttnGate` + `Q/K/V/O/Gate/Up/Down`), `ExecMode::Fast`
//!   GPU roundoff & T1 dispatch, mutation guards, `alloc::fault` rollback + `0-ULP` retry, zero
//!   block/owned_bytes leaks, retained SWA bytes `<= swa_slot_bytes`, and pinned refusals.

use super::{ALLOC_GATE, TmpPath, det_vec};
use rustymetal::alloc::{clear_cache, kernel_profile, owned_bytes, set_kernel_profile};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{
    DyadicSparseConfig, KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq,
    SlotQkv, paged_swa_ring_rows,
};
use rustymetal::lora::{LoraAdapter, LoraConfig, Targets, override_adapter};
use rustymetal::nn::{ArchId, Linear, LlamaModel, Mixer, Projections};
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_model};
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::path::Path;
use std::sync::Arc;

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

#[derive(Clone)]
pub(super) struct MuseFixtureOpts {
    pub(super) weight_ty: GgmlType,
    pub(super) head_dim: usize,
    pub(super) window: usize,
    pub(super) is_swa: Vec<bool>,
    pub(super) folded_gates: Option<Vec<bool>>,
    pub(super) tied_head: bool,
}

impl Default for MuseFixtureOpts {
    fn default() -> Self {
        Self {
            weight_ty: GgmlType::F32,
            head_dim: 16,
            window: 4,
            is_swa: vec![true, true, true, false],
            folded_gates: None,
            tied_head: false,
        }
    }
}

pub(super) fn encode_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        _ => unreachable!("unsupported test tensor type"),
    }
}

pub(super) fn write_muse_fixture(path: &Path, o: &MuseFixtureOpts) -> Result<()> {
    let (d, im, h, hkv, hd, vocab) = (32usize, 64, 4, 2, o.head_dim, 64);
    let n_layers = o.is_swa.len();
    let k = |s: &str| format!("muse-glimmer.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.sliding_window"), Value::U32(o.window as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(o.is_swa.clone()))),
        (k("logit_scale"), Value::F32(0.196_116_13)),
        (k("final_logit_softcapping"), Value::F32(20.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
    ];
    if let Some(ref folded) = o.folded_gates {
        md.push((k("attention.attn_gate_folded"), Value::Array(ArrayValue::Bool(folded.clone()))));
    }

    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut seed = 0x5150_9001u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let vals: Vec<f32> = det_vec(seed, n, scale).into_iter().map(|v| v + center).collect();
        blobs.push(encode_bytes(&vals, ty));
        specs.push(TensorSpec { name, ty, dims });
    };
    add("token_embd.weight".into(), o.weight_ty, vec![d, vocab], 0.4, 0.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 0.2, 1.0);
    if !o.tied_head {
        add("output.weight".into(), o.weight_ty, vec![d, vocab], 0.5, 0.0);
    }
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("attn_q.weight"), o.weight_ty, vec![d, h * hd], 0.3, 0.0);
        add(p("attn_k.weight"), o.weight_ty, vec![d, hkv * hd], 0.3, 0.0);
        add(p("attn_v.weight"), o.weight_ty, vec![d, hkv * hd], 0.3, 0.0);
        add(p("attn_output.weight"), o.weight_ty, vec![h * hd, d], 0.25, 0.0);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.25, 1.5);
        add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.25, 1.0);
        if !o.folded_gates.as_ref().is_some_and(|f| f[i]) {
            add(p("attn_gate.weight"), o.weight_ty, vec![d, h * hd], 0.4, 0.0);
        }
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
        add(p("ffn_gate.weight"), o.weight_ty, vec![d, im], 0.3, 0.0);
        add(p("ffn_up.weight"), o.weight_ty, vec![d, im], 0.3, 0.0);
        add(p("ffn_down.weight"), o.weight_ty, vec![im, d], 0.3, 0.0);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 0.2, 1.0);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

/// Unfuse Muse's 4-output `a.qkv` (`[Q, K, V, AttnGate]`) back into 3-output `a.qkv` + separate
/// `ml.attn_gate` so the separate-gate forward path is explicitly exercised and proved 0-ULP.
fn unfuse_muse_attn_gates(model: &mut LlamaModel) -> Result<()> {
    let mu = model.muse.as_mut().expect("muse extra");
    for (blk, ml) in model.layers.iter_mut().zip(&mut mu.layers) {
        let Mixer::Attention(a) = &mut blk.mixer else { continue };
        let mut parts = Vec::with_capacity(4);
        match &a.qkv {
            Projections::Fused { layer: Linear::Dense { w, bias: None }, sizes } => {
                assert_eq!(sizes.len(), 4);
                let mut off = 0usize;
                for &sz in sizes {
                    let sub = w.try_slice(0, off, off + sz)?.try_contiguous()?;
                    parts.push(Linear::Dense { w: sub, bias: None });
                    off += sz;
                }
            }
            Projections::Separate(ls) => {
                assert_eq!(ls.len(), 4);
                parts.extend(ls.iter().cloned());
            }
            Projections::Grouped { groups, count } => {
                assert_eq!(*count, 4);
                let mut slots: Vec<Option<Linear>> = vec![None; 4];
                for (layer, meta) in groups {
                    let Linear::Dense { w, bias: None } = layer else {
                        panic!("expected dense grouped qkv");
                    };
                    let mut off = 0usize;
                    for &(idx, sz) in meta {
                        let sub = w.try_slice(0, off, off + sz)?.try_contiguous()?;
                        slots[idx] = Some(Linear::Dense { w: sub, bias: None });
                        off += sz;
                    }
                }
                parts.extend(slots.into_iter().map(Option::unwrap));
            }
            _ => panic!("unexpected qkv projections layout"),
        }
        let gate = parts.pop().unwrap();
        a.qkv = Projections::Separate(parts);
        ml.attn_gate = Some(gate);
    }
    Ok(())
}

fn ring_chronological_rows(store: &Array, ring: usize, start: usize, end: usize) -> Result<Array> {
    if ring == 0 || end <= ring {
        return store.try_slice(2, start, end);
    }
    let mut parts = Vec::new();
    let mut pos = start;
    while pos < end {
        let phys = pos % ring;
        let run = (ring - phys).min(end - pos);
        parts.push(store.try_slice(2, phys, phys + run)?);
        pos += run;
    }
    if parts.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        let refs: Vec<&Array> = parts.iter().collect();
        Array::try_concatenate(&refs, 2)
    }
}

pub(super) fn assert_muse_planes_0ulp(
    pool: &PagedKvPool,
    seq: &PagedSeq,
    cache: &KvCache,
    global_layer: usize,
    ctx: &str,
) -> Result<()> {
    assert_eq!(seq.len(), cache.len(), "{ctx}: len mismatch");
    let len = seq.len();
    for swa in seq.swa_rings() {
        let (pk, pv) = swa.stores().expect("populated SWA ring");
        let (ck, cv) = cache.stores(swa.model_layer).expect("populated contiguous SWA layer");
        let p_ring = swa.ring as usize;
        let c_ring = ck.shape()[2];
        let start = seq.swa_ring_end().saturating_sub(p_ring);
        if start < len {
            let pk_chron = ring_chronological_rows(pk, p_ring, start, len)?;
            let pv_chron = ring_chronological_rows(pv, p_ring, start, len)?;
            let ck_chron = ring_chronological_rows(ck, c_ring, start, len)?;
            let cv_chron = ring_chronological_rows(cv, c_ring, start, len)?;
            assert_eq!(
                pk_chron.to_bits()?,
                ck_chron.to_bits()?,
                "{ctx}: SWA layer {} chronological K bits mismatch [{start}..{len})",
                swa.model_layer
            );
            assert_eq!(
                pv_chron.to_bits()?,
                cv_chron.to_bits()?,
                "{ctx}: SWA layer {} chronological V bits mismatch [{start}..{len})",
                swa.model_layer
            );
        }
    }
    let (gk, gv) = pool.gather_layer(0, seq)?;
    let (ck, cv) = cache.stores(global_layer).expect("populated contiguous global layer");
    assert_eq!(gk.to_bits()?, ck.try_slice(2, 0, len)?.to_bits()?, "{ctx}: global K bits mismatch");
    assert_eq!(gv.to_bits()?, cv.try_slice(2, 0, len)?.to_bits()?, "{ctx}: global V bits mismatch");
    Ok(())
}

fn random_muse_lora(model: &LlamaModel, seed: u64) -> Result<LoraAdapter> {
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
                Array::from_slice(&det_vec(seed + k as u64, p.size(), 0.35), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    Ok(ad)
}

/// Permute the pool's free list by allocating and releasing alternating dummy sequences so
/// subsequent block allocations land on non-monotonic physical page IDs.
fn permute_pool_free_list(pool: &mut PagedKvPool, model: &LlamaModel) -> Result<()> {
    let mut dummies: Vec<PagedSeq> = (0..6).map(|_| pool.new_seq()).collect();
    for d in &mut dummies {
        let _ = model.forward_batch_tokens_paged(pool, &mut [d], &[&[1, 2, 3, 4, 5]], &[false])?;
    }
    for idx in [0usize, 2, 4, 1, 3, 5] {
        dummies[idx].release()?;
    }
    assert_eq!(pool.num_free(), pool.num_blocks());
    Ok(())
}

/// T1: 0-ULP (`to_bits()`) GPU & CPU (`Exact` & `Flash`) vs contiguous oracle across:
/// - F32/F32, F32/BF16 (`--f32-residual`), BF16/BF16, F16 store dtypes
/// - `B = 1` and ragged `B = 3` with differing offsets & permuted physical pages
/// - All/last logits + logical global & SWA K/V planes
/// - All 3 `attn_gate` variants (fused 4-out `qkv`, separate `ml.attn_gate`, folded `None` + tied head).
#[test]
fn muse_paged_0ulp_exact_flash_dtypes_permuted_and_gates() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Store-dtype matrix: F32/F32, F32/BF16, BF16/BF16, F16 on GPU & CPU (`Exact` & `Flash`),
    //    with permuted physical pages, B=1 and ragged B=3 (incl. multi-token last-row `m_s > 1, all_rows = false`).
    let prompts: [&[u32]; 3] = [&[1, 5, 9], &[2, 4, 6, 8, 10, 12], &[3, 7, 11, 15, 19, 23, 27, 31, 35]];
    let step1: [&[u32]; 3] = [&[13, 17], &[14, 18], &[39]];
    let step2: [&[u32]; 3] = [&[21], &[22], &[51]];

    for (tag, w_ty, f32_res, store_dt) in [
        ("f32-f32", GgmlType::F32, false, None),
        ("f32-bf16", GgmlType::BF16, true, Some(Dtype::BF16)),
        ("bf16-bf16", GgmlType::BF16, false, None),
        ("f32-f16", GgmlType::F32, false, Some(Dtype::F16)),
    ] {
        let path = TmpPath::new("rmx-paged-muse-dt", &format!("{tag}.gguf"));
        write_muse_fixture(&path, &MuseFixtureOpts { weight_ty: w_ty, ..Default::default() })?;
        let cfg = KvCacheConfig { store_dtype: store_dt, prefill_chunk: Some(64), ..Default::default() };

        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            let mut dev_traces = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?
                    .load_model_with(GgufLoadOptions { f32_residual: f32_res, skip_mtp: true })?;
                model.attn_impl = attn;
                assert_eq!(model.arch_id(), ArchId::MuseGlimmer);
                assert!(model.arch_caps().kv.supports_paged_kv);
                assert!(!model.arch_caps().kv.has_recurrent_state);

                let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
                assert_eq!(geom.paged_layers, 1);
                assert_eq!(geom.swa_specs.len(), 3);
                assert_eq!(geom.layer_to_pool, vec![None, None, None, Some(0)]);
                assert_eq!(geom.layer_to_swa, vec![Some(0), Some(1), Some(2), None]);
                assert!(PagedPoolGeometry::swa_slot_bytes(&model, &cfg) > 0);
                assert!(paged_raw_bytes(&model, &cfg, 2, Some(0)) >= PagedPoolGeometry::swa_slot_bytes(&model, &cfg) * 2);

                let mut pool = PagedKvPool::for_model(&model, 32, 4, &cfg)?;
                permute_pool_free_list(&mut pool, &model)?;

                let mut seqs: Vec<PagedSeq> = (0..3).map(|_| pool.new_seq()).collect();
                let mut caches: Vec<KvCache> = (0..3).map(|_| model.new_cache_with(cfg).unwrap()).collect();
                let mut trace = Vec::new();

                // B=1 prefill each slot to ragged offsets [3, 6, 9] (crossing W=4 and block_size=4).
                for s in 0..3 {
                    let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seqs[s]], &[prompts[s]], &[true])?;
                    let c = model.forward(prompts[s], &mut caches[s], false)?;
                    let pb = p[0].to_bits()?;
                    assert_eq!(pb, c.to_bits()?, "{tag} prefill s={s} ({attn:?}, {dev:?})");
                    assert_muse_planes_0ulp(&pool, &seqs[s], &caches[s], 3, &format!("{tag} prefill s={s}"))?;
                    trace.push(pb);
                }

                // Ragged B=3 multi-token step with mixed `all_rows` = [true, false, false]
                // (slot 0: m_s=2 all_rows; slot 1: m_s=2 last-only; slot 2: m_s=1 last-only).
                let (s0, rest) = seqs.split_at_mut(1);
                let (s1, s2) = rest.split_at_mut(1);
                let p1 = model.forward_batch_tokens_paged(
                    &mut pool, &mut [&mut s0[0], &mut s1[0], &mut s2[0]], &step1, &[true, false, false],
                )?;
                for s in 0..3 {
                    let last_only = s != 0;
                    let c = model.forward(step1[s], &mut caches[s], last_only)?;
                    let pb = p1[s].to_bits()?;
                    assert_eq!(pb, c.to_bits()?, "{tag} step1 s={s} ({attn:?}, {dev:?})");
                    assert_muse_planes_0ulp(&pool, &seqs[s], &caches[s], 3, &format!("{tag} step1 s={s}"))?;
                    trace.push(pb);
                }

                // Ragged B=3 decode step (`all_rows = false`).
                let (s0, rest) = seqs.split_at_mut(1);
                let (s1, s2) = rest.split_at_mut(1);
                let p2 = model.forward_batch_tokens_paged(
                    &mut pool, &mut [&mut s0[0], &mut s1[0], &mut s2[0]], &step2, &[false, false, false],
                )?;
                for s in 0..3 {
                    let c = model.forward(step2[s], &mut caches[s], true)?;
                    let pb = p2[s].to_bits()?;
                    assert_eq!(pb, c.to_bits()?, "{tag} step2 s={s} ({attn:?}, {dev:?})");
                    trace.push(pb);
                }
                dev_traces.push(trace);
            }
            assert_eq!(dev_traces[0], dev_traces[1], "{tag} GPU != CPU ({attn:?})");
        }
    }

    // 2. All 3 `attn_gate` variants: fused 4-out `qkv`, separate `ml.attn_gate`, and folded `None` (with tied head).
    let p_fused = TmpPath::new("rmx-paged-muse-gate", "fused.gguf");
    write_muse_fixture(&p_fused, &MuseFixtureOpts::default())?;
    let p_folded = TmpPath::new("rmx-paged-muse-gate", "folded.gguf");
    write_muse_fixture(
        &p_folded,
        &MuseFixtureOpts {
            folded_gates: Some(vec![true, false, true, true]),
            tied_head: true,
            ..Default::default()
        },
    )?;
    let cfg = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        for dev in [Device::Gpu, Device::Cpu] {
            // Separate `ml.attn_gate` must match fused 4-out `qkv` and contiguous at 0-ULP across Exact & Flash.
            let mut m_fused = Gguf::open(&p_fused, dev)?.load_model()?;
            m_fused.attn_impl = attn;
            let mut m_sep = Gguf::open(&p_fused, dev)?.load_model()?;
            m_sep.attn_impl = attn;
            unfuse_muse_attn_gates(&mut m_sep)?;
            assert!(m_sep.muse.as_ref().unwrap().layers.iter().all(|l| l.attn_gate.is_some()));

            let (mut pf, mut ps) = (PagedKvPool::for_model(&m_fused, 16, 4, &cfg)?, PagedKvPool::for_model(&m_sep, 16, 4, &cfg)?);
            let (mut sf, mut ss) = (pf.new_seq(), ps.new_seq());
            let mut cf = m_sep.new_cache_with(cfg)?;
            for span in [&[2u32, 6, 10, 14, 18][..], &[22u32][..]] {
                let of = m_fused.forward_batch_tokens_paged(&mut pf, &mut [&mut sf], &[span], &[true])?;
                let os = m_sep.forward_batch_tokens_paged(&mut ps, &mut [&mut ss], &[span], &[true])?;
                let oc = m_sep.forward(span, &mut cf, false)?;
                assert_eq!(os[0].to_bits()?, oc.to_bits()?, "separate attn_gate != contiguous ({attn:?}, {dev:?})");
                assert_eq!(of[0].to_bits()?, oc.to_bits()?, "fused attn_gate != contiguous ({attn:?}, {dev:?})");
            }

            // Folded `None` (mixed folded + active + tied head) matches contiguous 0-ULP across Exact & Flash.
            let mut m_fold = Gguf::open(&p_folded, dev)?.load_model()?;
            m_fold.attn_impl = attn;
            assert!(m_fold.lm_head.is_none(), "tied head fixture must have lm_head == None");
            let mut pfold = PagedKvPool::for_model(&m_fold, 16, 4, &cfg)?;
            let mut sfold = pfold.new_seq();
            let mut cfold = m_fold.new_cache_with(cfg)?;
            for span in [&[4u32, 8, 12, 16, 20][..], &[24u32, 28][..]] {
                let op = m_fold.forward_batch_tokens_paged(&mut pfold, &mut [&mut sfold], &[span], &[true])?;
                let oc = m_fold.forward(span, &mut cfold, false)?;
                assert_eq!(op[0].to_bits()?, oc.to_bits()?, "folded gate + tied head != contiguous ({attn:?}, {dev:?})");
            }
        }
    }
    Ok(())
}

/// T2: SWA boundaries (`W-1`, `W`, `W+1`, ring wrap, seam straddle), same-slot rewind, exact-anchor
/// CoW fork & divergence, SWA lifecycle refusals, and LoRA (`AttnGate` + `Q/K/V/O/Gate/Up/Down`).
#[test]
fn muse_paged_swa_boundaries_wrap_rewind_cow_and_lora() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-muse-wrap", "model.gguf");
    let win = 4usize;
    write_muse_fixture(&path, &MuseFixtureOpts { window: win, ..Default::default() })?;
    let cfg = KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };
    let ring = paged_swa_ring_rows(win, cfg.prefill_chunk);
    assert_eq!(ring, 64);

    let toks: Vec<u32> = (0..74).map(|i| ((i * 9 + 5) % 61) as u32).collect();

    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_traces = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
            let mut seq = pool.new_seq();
            let mut cache = model.new_cache_with(cfg)?;
            let mut trace = Vec::new();

            // W-1 (3), W (4), W+1 (5), pre-seam (61), straddle seam (61..67), wrapped (67..74).
            for (target, all_rows) in [
                (win - 1, true),
                (win, true),
                (win + 1, true),
                (61, false),
                (67, true),
                (74, false),
            ] {
                let base = seq.len();
                let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&toks[base..target]], &[all_rows])?;
                let c = model.forward(&toks[base..target], &mut cache, !all_rows)?;
                let pb = p[0].to_bits()?;
                assert_eq!(pb, c.to_bits()?, "SWA boundary len={target} ({attn:?}, {dev:?})");
                assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("SWA boundary len={target} ({attn:?}, {dev:?})"))?;
                trace.push(pb);
            }
            assert_eq!(seq.swa_rings()[0].stores().unwrap().0.shape()[2], ring);

            // Same-slot rewind across physical seam (74 -> 62 < ring=64) succeeds and stays 0-ULP (logits + K/V).
            seq.truncate(62)?;
            cache.truncate_stateless(62)?;
            let tail = [13u32, 17, 21, 25, 29];
            let p_rw = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&tail], &[true])?;
            let c_rw = model.forward(&tail, &mut cache, false)?;
            assert_eq!(p_rw[0].to_bits()?, c_rw.to_bits()?, "post-rewind parity ({attn:?}, {dev:?})");
            assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("post-rewind ({attn:?}, {dev:?})"))?;
            trace.push(p_rw[0].to_bits()?);

            // Rewind past retained SWA ring history fails closed with exact pinned string.
            let len_before = seq.len();
            assert!(matches!(
                seq.truncate(5),
                Err(Error::Unsupported(ref m)) if m == "prefix rewind target precedes retained SWA ring history"
            ));
            assert_eq!(seq.len(), len_before);

            // Intermediate fork fails closed with pinned string; exact-anchor CoW fork & divergence stays 0-ULP.
            assert!(matches!(
                seq.fork_prefix(62),
                Err(Error::Unsupported(ref m)) if m == "paged_kv: cannot fork SWA PagedSeq to intermediate prefix"
            ));
            let mut sib = seq.fork()?;
            let mut c_sib = model.new_cache_with(cfg)?;
            let _ = model.forward(&toks[..62], &mut c_sib, true)?.to_bits()?;
            let _ = model.forward(&tail, &mut c_sib, true)?.to_bits()?;
            let (sib_k0, _) = sib.swa_rings()[0].stores().unwrap();
            let sib_k0_bits = sib_k0.to_bits()?;

            let p_div = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[33, 37]], &[true])?;
            let c_div = model.forward(&[33, 37], &mut cache, false)?;
            assert_eq!(p_div[0].to_bits()?, c_div.to_bits()?, "forked primary divergence ({attn:?}, {dev:?})");
            assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("forked primary ({attn:?}, {dev:?})"))?;
            assert_eq!(sib.swa_rings()[0].stores().unwrap().0.to_bits()?, sib_k0_bits, "CoW must preserve sibling SWA");

            let p_sib = model.forward_batch_tokens_paged(&mut pool, &mut [&mut sib], &[&[41, 45]], &[true])?;
            let c_sib_out = model.forward(&[41, 45], &mut c_sib, false)?;
            assert_eq!(p_sib[0].to_bits()?, c_sib_out.to_bits()?, "forked sibling divergence ({attn:?}, {dev:?})");
            assert_muse_planes_0ulp(&pool, &sib, &c_sib, 3, &format!("forked sibling ({attn:?}, {dev:?})"))?;
            trace.push(p_div[0].to_bits()?);
            trace.push(p_sib[0].to_bits()?);
            dev_traces.push(trace);
        }
        assert_eq!(dev_traces[0], dev_traces[1], "SWA wrap/rewind/CoW GPU != CPU ({attn:?})");
    }

    // Active LoRA (`AttnGate` + `Q/K/V/O/Gate/Up/Down`) 0-ULP GPU == CPU == contiguous across Exact & Flash.
    let prefix = [3u32, 7, 11, 15, 19, 23];
    let cont = [27u32, 31];
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut lora_dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.attn_impl = attn;
            let ad = random_muse_lora(&model, 123)?;
            assert!(ad.get(0, rustymetal::lora::Module::AttnGate).is_some(), "AttnGate LoRA must be installed");
            let mut c_base = model.new_cache_with(cfg)?;
            let base_pre = model.forward(&prefix, &mut c_base, true)?.to_bits()?;
            let _guard = override_adapter(Some(Arc::new(ad)));
            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            let mut seq = pool.new_seq();
            let mut c_lora = model.new_cache_with(cfg)?;
            let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&prefix], &[false])?;
            let c_pre = model.forward(&prefix, &mut c_lora, true)?;
            let pre_b = p_pre[0].to_bits()?;
            assert_ne!(pre_b, base_pre, "LoRA must alter Muse paged logits ({attn:?}, {dev:?})");
            assert_eq!(pre_b, c_pre.to_bits()?, "Muse LoRA prefill paged != contiguous ({attn:?}, {dev:?})");
            let p_c = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&cont], &[true])?;
            let c_c = model.forward(&cont, &mut c_lora, false)?;
            let cont_b = p_c[0].to_bits()?;
            assert_eq!(cont_b, c_c.to_bits()?, "Muse LoRA cont paged != contiguous ({attn:?}, {dev:?})");
            lora_dev_bits.push((pre_b, cont_b));
        }
        assert_eq!(lora_dev_bits[0], lora_dev_bits[1], "Muse LoRA paged GPU != CPU ({attn:?})");
    }
    Ok(())
}

/// T3: `ExecMode::Fast` GPU dense parity (`head_dim = 64`, BF16, `Exact` & `Flash`) within
/// existing Fast-vs-Exact roundoff bounds (`0.02 * scale`) + T1 paged & SWA batched decode dispatch.
#[test]
fn muse_paged_fast_gpu_roundoff_and_t1_dispatch() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-muse-fast", "bf16_d64.gguf");
    write_muse_fixture(
        &path,
        &MuseFixtureOpts { weight_ty: GgmlType::BF16, head_dim: 64, window: 4, ..Default::default() },
    )?;
    let cfg = KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };
    let toks: Vec<u32> = (0..68).map(|i| ((i * 7 + 3) % 58) as u32).collect();

    let m_exact = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let mut p_exact = PagedKvPool::for_model(&m_exact, 32, 16, &cfg)?;
    let (mut es0, mut es1) = (p_exact.new_seq(), p_exact.new_seq());
    for target in [32usize, 66] {
        let b0 = es0.len();
        let _ = m_exact.forward_batch_tokens_paged(&mut p_exact, &mut [&mut es0], &[&toks[b0..target]], &[false])?;
    }
    let _ = m_exact.forward_batch_tokens_paged(&mut p_exact, &mut [&mut es1], &[&toks[..20]], &[false])?;
    let exact_dec = m_exact.forward_batch_tokens_paged(&mut p_exact, &mut [&mut es0, &mut es1], &[&[41], &[43]], &[false, false])?;
    let (ev0, ev1) = (exact_dec[0].to_vec()?, exact_dec[1].to_vec()?);

    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
        m_fast.exec_mode = ExecMode::Fast;
        m_fast.attn_impl = attn;
        let mut p_fast = PagedKvPool::for_model(&m_fast, 32, 16, &cfg)?;
        let (mut fs0, mut fs1) = (p_fast.new_seq(), p_fast.new_seq());
        for target in [32usize, 66] {
            let b0 = fs0.len();
            let _ = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0], &[&toks[b0..target]], &[false])?;
        }
        let _ = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs1], &[&toks[..20]], &[false])?;
        let prof = ProfileGuard::start();
        let fast_dec = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0, &mut fs1], &[&[41], &[43]], &[false, false])?;
        let entries = prof.drain();
        for (idx, (f, e)) in [(fast_dec[0].to_vec()?, &ev0), (fast_dec[1].to_vec()?, &ev1)].into_iter().enumerate() {
            let scale = reference::check::max_finite_f32(e.iter().map(|v| v.abs())).max(1.0);
            reference::check::assert_max_diff_le(&f, e, 0.02 * scale, &format!("Muse Fast slot {idx} ({attn:?})"));
        }
        assert_eq!(
            entries.iter().filter(|(k, _, _)| k == "t1_attn_flash_paged").map(|(_, n, _)| *n).sum::<usize>(),
            1,
            "expected 1 T1 global NoPE paged decode dispatch ({attn:?}), got {entries:?}"
        );
        assert_eq!(
            entries.iter().filter(|(k, _, _)| k == "t1_flash_decode_batch").map(|(_, n, _)| *n).sum::<usize>(),
            3,
            "expected 3 T1 SWA batched decode dispatches ({attn:?}), got {entries:?}"
        );
    }
    Ok(())
}

/// T4: Mutation/negative guards (dropped gate, altered post-attn norm, early/unstaged publication),
/// `alloc::fault` mid-step & donated wrap rollback + `0-ULP` retry, zero block/`owned_bytes` leak
/// + retained SWA bytes `<= swa_slot_bytes`, and all pinned API refusals.
#[test]
fn muse_paged_mutations_fault_rollback_leaks_and_refusals() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.write().unwrap_or_else(|e| e.into_inner());

    let path = TmpPath::new("rmx-paged-muse-neg", "model.gguf");
    write_muse_fixture(&path, &MuseFixtureOpts { window: 4, ..Default::default() })?;
    let cfg = KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };

    // 1. Mutation guards: dropped gate and modified post-attn norm must produce different logits.
    {
        let m_ok = Gguf::open(&path, Device::Cpu)?.load_model()?;
        let mut p_ok = PagedKvPool::for_model(&m_ok, 16, 4, &cfg)?;
        let mut s_ok = p_ok.new_seq();
        let ref_bits = m_ok.forward_batch_tokens_paged(&mut p_ok, &mut [&mut s_ok], &[&[2, 5, 9, 14, 21]], &[false])?[0].to_bits()?;

        let mut m_nogate = Gguf::open(&path, Device::Cpu)?.load_model()?;
        unfuse_muse_attn_gates(&mut m_nogate)?;
        m_nogate.muse.as_mut().unwrap().layers[0].attn_gate = None;
        m_nogate.config.layer_attn.as_mut().unwrap()[0].has_attn_gate = false;
        let mut p_ng = PagedKvPool::for_model(&m_nogate, 16, 4, &cfg)?;
        let mut s_ng = p_ng.new_seq();
        let ng_bits = m_nogate.forward_batch_tokens_paged(&mut p_ng, &mut [&mut s_ng], &[&[2, 5, 9, 14, 21]], &[false])?[0].to_bits()?;
        assert_ne!(ng_bits, ref_bits, "mutation guard: dropping attn_gate must alter logits");

        // Actual swapped norm/add order (`post_attn_norm(x + yo)` vs `x + post_attn_norm(yo)`)
        // on a 1-layer all-global Muse fixture: both manual arms share the exact contracted
        // `sigmoid_f32` + full logits tail (`logit_scale` -> `softcap_f32` -> cast); unswapped
        // matches live paged at 0-ULP while swapped diverges strictly from the norm/add swap.
        let p_1l = TmpPath::new("rmx-paged-muse-swap", "1l.gguf");
        write_muse_fixture(&p_1l, &MuseFixtureOpts { is_swa: vec![false], window: 0, ..Default::default() })?;
        let m1 = Gguf::open(&p_1l, Device::Cpu)?.load_model()?;
        let mut p1 = PagedKvPool::for_model(&m1, 8, 4, &cfg)?;
        let mut s1 = p1.new_seq();
        let mut c1 = m1.new_cache_with(cfg)?;
        let span = [2u32, 5, 9];
        let real_paged = m1.forward_batch_tokens_paged(&mut p1, &mut [&mut s1], &[&span], &[true])?[0].to_bits()?;
        let real_contig = m1.forward(&span, &mut c1, false)?.to_bits()?;
        assert_eq!(real_paged, real_contig);
        let mu1 = m1.muse.as_ref().unwrap();
        let (c, layer, ml) = (&m1.config, &m1.layers[0], &mu1.layers[0]);
        let Mixer::Attention(a) = &layer.mixer else { unreachable!() };
        let emb = m1.embed.forward(&span, Device::Cpu)?.try_reshape(&[1, span.len(), c.hidden_size])?;
        let dt = emb.dtype();
        let unit = Array::scalar(1.0, Device::Cpu)?.try_astype(dt)?.try_broadcast_to(&[c.hidden_size])?;
        let x = emb.try_rms_norm(&unit, c.rms_norm_eps)?;
        let h = layer.input_norm.forward(&x)?;
        let qkv = a.qkv.forward_with(&h, m1.effective_matmul())?;
        let q = a.q_norm.as_ref().unwrap().forward(&qkv[0].try_reshape(&[1, span.len(), c.num_heads, c.head_dim])?)?.try_transpose(&[0, 2, 1, 3])?;
        let k = a.k_norm.as_ref().unwrap().forward(&qkv[1].try_reshape(&[1, span.len(), c.num_kv_heads, c.head_dim])?)?.try_transpose(&[0, 2, 1, 3])?.try_astype(p1.dtype())?.try_astype(dt)?;
        let v = qkv[2].try_reshape(&[1, span.len(), c.num_kv_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?.try_astype(p1.dtype())?.try_astype(dt)?;
        let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0 / (c.head_dim as f32).sqrt(), rustymetal::AttnMask::Causal { offset: 0, window: 0 })?
            .try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, span.len(), c.num_heads * c.head_dim])?;
        let gate = rustymetal::linear::sigmoid_f32(&qkv[3].try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let yo = a.o.forward_with(&o.try_binary(&gate, rustymetal::BinaryOp::Mul)?, m1.effective_matmul())?;
        let run_tail = |x1: &Array| -> Result<Vec<u32>> {
            let h_ffn = layer.post_attn_norm.forward(x1)?;
            let yf = layer.mlp.forward_with(&h_ffn, m1.effective_matmul())?;
            let x2 = x1.try_binary(&ml.post_ffn_norm.forward(&yf)?, rustymetal::BinaryOp::Add)?;
            let normed = m1.norm.forward(&x2.try_reshape(&[span.len(), c.hidden_size])?)?;
            let raw = m1.lm_head.as_ref().unwrap().forward_with(&normed, m1.effective_matmul())?;
            let mut z = raw.try_astype(Dtype::F32)?;
            if let Some(sc) = mu1.config.logit_scale {
                z = z.try_binary(&Array::scalar(sc, Device::Cpu)?, rustymetal::BinaryOp::Mul)?;
            }
            if mu1.config.final_logit_softcapping > 0.0 {
                z = rustymetal::inkling2::softcap_f32(&z, mu1.config.final_logit_softcapping)?;
            }
            z.try_astype(raw.dtype())?.to_bits()
        };
        let unswapped_bits = run_tail(&x.try_binary(&ml.post_attn_norm.forward(&yo)?, rustymetal::BinaryOp::Add)?)?;
        assert_eq!(unswapped_bits, real_paged, "manual unswapped Muse forward must match live paged at 0-ULP");
        let swapped_bits = run_tail(&ml.post_attn_norm.forward(&x.try_binary(&yo, rustymetal::BinaryOp::Add)?)?)?;
        assert_ne!(swapped_bits, real_paged, "mutation guard: swapping post_attn_norm/add order must alter logits");
    }

    // 2. Early publication / unstaged SWA commit refusal & raw `begin_append` refusal.
    {
        let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
        let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
        let mut seq = pool.new_seq();
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4]], &[false])?;
        let (len0, free0, blks0) = (seq.len(), pool.num_free(), seq.blocks().to_vec());
        let s0_bits = seq.swa_rings()[0].stores().unwrap().0.to_bits()?;

        assert!(matches!(
            pool.begin_append(&mut seq, 1),
            Err(Error::Unsupported(ref m)) if m == "paged_kv: SWA pool writes require forward_batch_tokens_paged"
        ));
        {
            let q = Array::from_slice(&[0.1f32; 4 * 16], &[1, 4, 1, 16], Device::Cpu)?;
            let kv = Array::from_slice(&[0.1f32; 2 * 16], &[1, 2, 1, 16], Device::Cpu)?;
            let mut seqs = [&mut seq];
            let mut tx = pool.begin_batch_append(&mut seqs, &[1])?;
            let _ = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &kv, v: &kv }], 0.25, AttnImpl::Exact, ExecMode::Exact)?;
            let err = tx.commit_with_roots(&[]).unwrap_err();
            assert!(matches!(err, Error::Unsupported(ref m) if m.contains("missing staged SWA ring for layer")));
        }
        assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (len0, free0, blks0.as_slice()));
        assert_eq!(seq.swa_rings()[0].stores().unwrap().0.to_bits()?, s0_bits);
    }

    // 3. Zero block leak (`pool.num_free() == cap`) & `owned_bytes()` Δ=0 post-Drop + SWA ring boundedness.
    {
        let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
        clear_cache();
        let base_owned = owned_bytes();
        {
            let mut pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
            let mut seq = pool.new_seq();
            let toks: Vec<u32> = (0..64).map(|i| ((i * 5 + 1) % 58) as u32).collect();
            for chunk in [&toks[..32], &toks[32..64]] {
                let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[chunk], &[false])?;
            }
            let ring = paged_swa_ring_rows(4, cfg.prefill_chunk);
            assert!(seq.swa_rings().iter().all(|s| s.stores().unwrap().0.shape()[2] == ring));
            assert!(PagedPoolGeometry::swa_slot_bytes(&model, &cfg) > 0);
            drop(seq);
            assert_eq!(pool.num_free(), pool.num_blocks(), "zero block leak after Drop");
        }
        clear_cache();
        assert_eq!(owned_bytes(), base_owned, "owned_bytes delta must be 0 after dropping pool and seqs");
    }

    // 4. Pinned API refusals: non-dense/sparse KV, dynamic RoPE, all-SWA, and media tokens.
    {
        let mut model = Gguf::open(&path, Device::Cpu)?.load_model()?;
        let serve_cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
        let want_dense = "--paged-kv: Muse-Glimmer paged KV supports dense unquantised global KV only";
        for kv in [
            KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::TqK8V4), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() },
            KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
            KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(2)), ..Default::default() },
        ] {
            let err = validate_paged_kv_model(&model, &serve_cfg, &kv).unwrap_err();
            assert!(matches!(err, Error::Unsupported(ref m) if m == want_dense), "kv={kv:?}: {err:?}");
        }

        // Media tokens in paged batch.
        let mut pool = PagedKvPool::for_model(&model, 8, 4, &cfg)?;
        let mut seq = pool.new_seq();
        let media_tok = rustymetal::vision::media::start_id(1);
        let err = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, media_tok, 2]], &[false]).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m == "Muse-Glimmer image tokens run in the single-sequence forward"),
            "unexpected media err: {err:?}"
        );

        // Dynamic RoPE.
        model.config.rope_scaling = rustymetal::rope::Scaling::Dynamic {
            factor: 2.0,
            max_position_embeddings: 4096.0,
        };
        assert!(!model.arch_caps().kv.supports_paged_kv);
        let err = validate_paged_kv_model(&model, &serve_cfg, &cfg).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m == "--paged-kv: dynamic RoPE is not supported for Muse-Glimmer or Llama 4"),
            "unexpected dynamic RoPE err: {err:?}"
        );

        // All-SWA (no global NoPE layer).
        let p_swa = TmpPath::new("rmx-paged-muse-allswa", "allswa.gguf");
        write_muse_fixture(&p_swa, &MuseFixtureOpts { is_swa: vec![true, true, true, true], ..Default::default() })?;
        let m_swa = Gguf::open(&p_swa, Device::Cpu)?.load_model()?;
        assert!(!m_swa.arch_caps().kv.supports_paged_kv);
        let err = validate_paged_kv_model(&m_swa, &serve_cfg, &cfg).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref m) if m == "--paged-kv: Muse-Glimmer requires at least one global NoPE layer"),
            "unexpected all-SWA err: {err:?}"
        );
    }
    Ok(())
}
