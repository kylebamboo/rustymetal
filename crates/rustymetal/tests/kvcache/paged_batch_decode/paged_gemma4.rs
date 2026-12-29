//! Slice 2b (`paged-kv-gemma4-global-dense`) proofs:
//! - Compacted global-only `PagedKvPool` (`N_glo`, `D = 512`, `W = 0`, `scale = 1.0`, distinct
//!   post-RoPE `K` vs unit-norm `V` for dense `k_eq_v`) + per-slot bounded dense SWA rings (`D = 256`, `W > 0`)
//! - Strict `0-ULP` (`to_bits()`) `GPU == CPU == contiguous` across `AttnImpl::Exact` and
//!   `AttnImpl::Flash` (cold prefill + ragged `B = 2` + decode + SWA/global plane bits + LoRA)
//!   on BOTH dense (`31B`-style) and parallel Dense+MoE (`26B-A4B`-style) Gemma 4
//! - `ExecMode::Fast` GPU dense parity + T1 paged (`d512`) and SWA `FastFlashDecodeBatch` dispatch
//! - SWA ring physical wraparound (`> ring`), retained-ring rewind guard, fork refusal, raw-append
//!   desync refusal, and all pinned refusals (PLE/KV-sharing, V2b on `paged_kv == true`, quant/sealed).

use crate::swa_ring_fixture;
use super::{ALLOC_GATE, TmpPath, det_vec};
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{
    DyadicSparseConfig, KvCache, KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry, PagedSeq,
    SlotQkv, paged_swa_ring_rows,
};
use rustymetal::lora::{LoraAdapter, LoraConfig, Targets, override_adapter};
use rustymetal::nn::{ArchId, LlamaModel};
use rustymetal::offload::cli::resolve_kv_at_load_for_paged;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::paged::{paged_raw_bytes, validate_paged_kv_model};
use rustymetal::{Array, AttnImpl, Device, Error, ExecMode, Result};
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

/// Write a synthetic 5:1 Gemma 4 GGUF (`is_swa = [true; 5] + [false]`, `k_eq_v = true` on global,
/// proportional `rope_freqs.weight`, optional parallel MoE, configurable `(hd_swa, hd_glo, window)`).
fn write_gemma4_5to1_gguf(
    path: &Path,
    has_moe: bool,
    hd_swa: usize,
    hd_glo: usize,
    window: usize,
) -> Result<()> {
    let (d, im, h, hkv_s, hkv_g, n_layers, vocab) = (64usize, 64, 2, 2, 1, 6, 64);
    let (n_exp, top_k, eff) = (4usize, 2, 32);
    let is_swa = vec![true, true, true, true, true, false];
    let hkv = vec![hkv_s as u32, hkv_s as u32, hkv_s as u32, hkv_s as u32, hkv_s as u32, hkv_g as u32];
    let mut md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::U32(im as u32)),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.dimension_count".into(), Value::U32(hd_glo as u32)),
        ("gemma4.rope.dimension_count_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(window as u32)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
    ];
    if has_moe {
        md.extend([
            ("gemma4.expert_count".into(), Value::U32(n_exp as u32)),
            ("gemma4.expert_used_count".into(), Value::U32(top_k as u32)),
            ("gemma4.expert_feed_forward_length".into(), Value::U32(eff as u32)),
        ]);
    }
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut seed = 0x6400_1234u64;
    let push_f32 = |specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, dims: Vec<usize>, vals: &[f32]| {
        blobs.push(vals.iter().flat_map(|v| v.to_le_bytes()).collect());
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    let mut add = |specs: &mut Vec<TensorSpec>, blobs: &mut Vec<Vec<u8>>, name: String, dims: Vec<usize>, scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let vals: Vec<f32> = det_vec(seed, n, scale).into_iter().map(|v| v + center).collect();
        push_f32(specs, blobs, name, dims, &vals);
    };
    add(&mut specs, &mut blobs, "token_embd.weight".into(), vec![d, vocab], 0.3, 0.0);
    add(&mut specs, &mut blobs, "output_norm.weight".into(), vec![d], 0.2, 1.0);
    let rf: Vec<f32> = (0..hd_glo / 2)
        .map(|j| if j < hd_glo / 8 { 1.0 } else if j < hd_glo / 4 { 1.0e30 } else { f32::INFINITY })
        .collect();
    push_f32(&mut specs, &mut blobs, "rope_freqs.weight".into(), vec![hd_glo / 2], &rf);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hk = hkv[i] as usize;
        add(&mut specs, &mut blobs, p("attn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("attn_q.weight"), vec![d, h * hd], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("attn_k.weight"), vec![d, hk * hd], 0.2, 0.0);
        if swa {
            add(&mut specs, &mut blobs, p("attn_v.weight"), vec![d, hk * hd], 0.2, 0.0);
        }
        add(&mut specs, &mut blobs, p("attn_output.weight"), vec![h * hd, d], 0.15, 0.0);
        add(&mut specs, &mut blobs, p("attn_q_norm.weight"), vec![hd], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("attn_k_norm.weight"), vec![hd], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("post_attention_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_norm.weight"), vec![d], 0.2, 1.0);
        add(&mut specs, &mut blobs, p("ffn_gate.weight"), vec![d, im], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_up.weight"), vec![d, im], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("ffn_down.weight"), vec![im, d], 0.2, 0.0);
        add(&mut specs, &mut blobs, p("post_ffw_norm.weight"), vec![d], 0.2, 1.0);
        push_f32(&mut specs, &mut blobs, p("layer_output_scale.weight"), vec![1], &[0.9 + 0.02 * i as f32]);
        if has_moe {
            add(&mut specs, &mut blobs, p("ffn_gate_inp.weight"), vec![d, n_exp], 0.4, 0.0);
            add(&mut specs, &mut blobs, p("ffn_gate_inp.scale"), vec![d], 0.2, 1.0);
            add(&mut specs, &mut blobs, p("ffn_gate_up_exps.weight"), vec![d, 2 * eff, n_exp], 0.2, 0.0);
            add(&mut specs, &mut blobs, p("ffn_down_exps.weight"), vec![eff, d, n_exp], 0.2, 0.0);
            push_f32(&mut specs, &mut blobs, p("ffn_down_exps.scale"), vec![n_exp], &[0.8, 1.1, 0.9, 1.2]);
            add(&mut specs, &mut blobs, p("pre_ffw_norm_2.weight"), vec![d], 0.2, 1.0);
            add(&mut specs, &mut blobs, p("post_ffw_norm_1.weight"), vec![d], 0.2, 1.0);
            add(&mut specs, &mut blobs, p("post_ffw_norm_2.weight"), vec![d], 0.2, 1.0);
        }
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs { w.write_tensor(b)?; }
    w.finish()?;
    Ok(())
}

/// Assert 0-ULP bit parity of SWA ring stores AND global paged planes vs contiguous `KvCache`,
/// including verifying that dense `k_eq_v` global layers store distinct post-RoPE `K` vs unit-norm `V`.
fn assert_gemma4_planes_0ulp(
    pool: &PagedKvPool,
    seq: &PagedSeq,
    cache: &KvCache,
    ctx: &str,
) -> Result<()> {
    assert_eq!(seq.len(), cache.len(), "{ctx}: len mismatch");
    let len = seq.len();
    for swa in seq.swa_rings() {
        let (pk, pv) = swa.stores().expect("populated SWA ring");
        let (ck, cv) = cache.stores(swa.model_layer).expect("populated contiguous SWA layer");
        let n_cmp = len.min(swa.ring as usize);
        assert_eq!(pk.try_slice(2, 0, n_cmp)?.to_bits()?, ck.try_slice(2, 0, n_cmp)?.to_bits()?,
            "{ctx}: SWA layer {} K bits mismatch", swa.model_layer);
        assert_eq!(pv.try_slice(2, 0, n_cmp)?.to_bits()?, cv.try_slice(2, 0, n_cmp)?.to_bits()?,
            "{ctx}: SWA layer {} V bits mismatch", swa.model_layer);
    }
    let (gk, gv) = pool.gather_layer(0, seq)?;
    let (ck, cv) = cache.stores(5).expect("populated contiguous global layer");
    let (gk_bits, gv_bits) = (gk.to_bits()?, gv.to_bits()?);
    assert_eq!(gk_bits, ck.try_slice(2, 0, len)?.to_bits()?, "{ctx}: global K bits mismatch");
    assert_eq!(gv_bits, cv.try_slice(2, 0, len)?.to_bits()?, "{ctx}: global V bits mismatch");
    assert_ne!(gk_bits, gv_bits, "{ctx}: dense k_eq_v must keep distinct post-RoPE K vs unit-norm V");
    Ok(())
}

fn random_gemma4_lora(model: &LlamaModel, seed: u64) -> Result<LoraAdapter> {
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
                Array::from_slice(&det_vec(seed + k as u64, p.size(), 0.3), p.shape(), p.device())
            } else {
                Ok(p.clone())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    ad.set_params(params)?;
    Ok(ad)
}

/// T1: 5:1 Gemma 4 (`D_swa = 256`, `D_glo = 512`, `k_eq_v = true`, proportional RoPE) — both
/// Dense (`31B`-style) and parallel Dense+MoE (`26B-A4B`-style):
/// - Global-only pool compaction (`1` vs `6` layers) & exact `bucketed_bytes` / `swa_slot_bytes`
/// - Strict `0-ULP` `GPU == CPU == contiguous` across `Exact` & `Flash` (cold prefill + ragged `B = 2`
///   + decode + SWA/global K/V plane bits + active LoRA)
/// - `ExecMode::Fast` GPU dense parity + T1 `d512` paged & `FastFlashDecodeBatch` dispatch.
#[test]
fn gemma4_paged_0ulp_exact_flash_compaction_dense_moe_lora_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let prefix = [3u32, 7, 11, 15, 19, 23];
    let s0_step1 = [27u32];
    let s1_step1 = [31u32, 35, 39];
    let s0_step2 = [43u32];
    let s1_step2 = [47u32];

    for (tag, has_moe, hd_swa, hd_glo) in [
        ("dense-31b-style", false, 64usize, 128usize),
        ("moe-26b-d512", true, 256usize, 512usize),
    ] {
        let path = TmpPath::new("rmx-paged-g4", &format!("{tag}.gguf"));
        write_gemma4_5to1_gguf(&path, has_moe, hd_swa, hd_glo, 4)?;
        let cfg = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };

        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?.load_model()?;
                model.attn_impl = attn;
                assert_eq!(model.arch_id(), ArchId::Gemma4);
                assert!(model.arch_caps().kv.supports_paged_kv);
                assert!(!model.arch_caps().kv.has_recurrent_state);

                let geom = PagedPoolGeometry::from_model(&model, &cfg)?;
                assert_eq!(geom.paged_layers, 1, "{tag}: 5:1 Gemma4 must compact global pool to 1 layer");
                assert_eq!(geom.head_dim, hd_glo);
                assert_eq!(geom.hkv, 1);
                assert_eq!(geom.swa_specs.len(), 5);
                assert_eq!(geom.layer_to_pool, vec![None, None, None, None, None, Some(0)]);
                assert_eq!(geom.layer_to_swa, vec![Some(0), Some(1), Some(2), Some(3), Some(4), None]);
                assert!(PagedPoolGeometry::swa_slot_bytes(&model, &cfg) > 0);
                assert!(paged_raw_bytes(&model, &cfg, 2, Some(0)) >= PagedPoolGeometry::swa_slot_bytes(&model, &cfg) * 2);

                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                assert_eq!(pool.layers(), 1);
                assert!(pool.has_swa_geometry());
                assert_eq!(
                    pool.bucketed_bytes(),
                    PagedKvPool::estimate_bucketed_bytes_for_model(&model, 16, 4, &cfg)
                );

                // Cold prefill: 0-ULP vs contiguous + plane bit parity.
                let mut seq_root = pool.new_seq();
                assert!(seq_root.has_swa_rings());
                let mut c0 = model.new_cache_with(cfg)?;
                let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq_root], &[&prefix], &[true])?;
                let c_pre = model.forward(&prefix, &mut c0, false)?;
                let pre_bits = p_pre[0].to_bits()?;
                assert_eq!(pre_bits, c_pre.to_bits()?, "{tag} prefill paged != contig ({attn:?}, {dev:?})");
                assert_gemma4_planes_0ulp(&pool, &seq_root, &c0, &format!("{tag} prefill"))?;

                // Exact-anchor fork + ragged B = 2 step 1 + decode step 2.
                let mut seq0 = seq_root.fork()?;
                let mut seq1 = seq_root.fork()?;
                drop(seq_root);
                let mut c1 = model.new_cache_with(cfg)?;
                let _ = model.forward(&prefix, &mut c1, true)?.to_bits()?;

                let p1 = model.forward_batch_tokens_paged(
                    &mut pool, &mut [&mut seq0, &mut seq1], &[&s0_step1, &s1_step1], &[true, true],
                )?;
                let r1_0 = model.forward(&s0_step1, &mut c0, false)?.to_bits()?;
                let r1_1 = model.forward(&s1_step1, &mut c1, false)?.to_bits()?;
                assert_eq!(p1[0].to_bits()?, r1_0, "{tag} step1 s0 ({attn:?}, {dev:?})");
                assert_eq!(p1[1].to_bits()?, r1_1, "{tag} step1 s1 ({attn:?}, {dev:?})");
                assert_gemma4_planes_0ulp(&pool, &seq0, &c0, &format!("{tag} step1 s0"))?;
                assert_gemma4_planes_0ulp(&pool, &seq1, &c1, &format!("{tag} step1 s1"))?;

                let p2 = model.forward_batch_tokens_paged(
                    &mut pool, &mut [&mut seq0, &mut seq1], &[&s0_step2, &s1_step2], &[false, false],
                )?;
                let r2_0 = model.forward(&s0_step2, &mut c0, true)?.to_bits()?;
                let r2_1 = model.forward(&s1_step2, &mut c1, true)?.to_bits()?;
                assert_eq!(p2[0].to_bits()?, r2_0, "{tag} step2 s0 ({attn:?}, {dev:?})");
                assert_eq!(p2[1].to_bits()?, r2_1, "{tag} step2 s1 ({attn:?}, {dev:?})");
                assert_gemma4_planes_0ulp(&pool, &seq0, &c0, &format!("{tag} step2 s0"))?;
                assert_gemma4_planes_0ulp(&pool, &seq1, &c1, &format!("{tag} step2 s1"))?;

                dev_bits.push((pre_bits, r1_0, r1_1, r2_0, r2_1));
            }
            assert_eq!(dev_bits[0], dev_bits[1], "{tag} GPU != CPU ({attn:?})");
        }

        // Active LoRA parity (0-ULP GPU == CPU == contiguous) on MoE D=512 fixture across
        // BOTH Exact & Flash on cold prefill AND a cached continuation step.
        if has_moe {
            for attn in [AttnImpl::Exact, AttnImpl::Flash] {
                let mut lora_bits = Vec::new();
                for dev in [Device::Gpu, Device::Cpu] {
                    let mut model = Gguf::open(&path, dev)?.load_model()?;
                    model.attn_impl = attn;
                    let ad = random_gemma4_lora(&model, 99)?;
                    let mut c_base = model.new_cache_with(cfg)?;
                    let base_pre = model.forward(&prefix, &mut c_base, true)?.to_bits()?;
                    let base_cont = model.forward(&s1_step1, &mut c_base, true)?.to_bits()?;
                    let _guard = override_adapter(Some(Arc::new(ad)));
                    let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
                    let mut seq = pool.new_seq();
                    let mut c_lora = model.new_cache_with(cfg)?;
                    let p_pre = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&prefix], &[false])?;
                    let c_pre = model.forward(&prefix, &mut c_lora, true)?;
                    let pre_bits = p_pre[0].to_bits()?;
                    assert_ne!(pre_bits, base_pre, "active LoRA must alter Gemma4 paged prefill logits ({attn:?})");
                    assert_eq!(pre_bits, c_pre.to_bits()?, "Gemma4 LoRA prefill paged != contiguous ({attn:?}, {dev:?})");
                    let p_cont = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&s1_step1], &[false])?;
                    let c_cont = model.forward(&s1_step1, &mut c_lora, true)?;
                    let cont_bits = p_cont[0].to_bits()?;
                    assert_ne!(cont_bits, base_cont, "active LoRA must alter Gemma4 paged continuation logits ({attn:?})");
                    assert_eq!(cont_bits, c_cont.to_bits()?, "Gemma4 LoRA continuation paged != contiguous ({attn:?}, {dev:?})");
                    lora_bits.push((pre_bits, cont_bits));
                }
                assert_eq!(lora_bits[0], lora_bits[1], "Gemma4 LoRA paged GPU != CPU ({attn:?})");
            }

            // ExecMode::Fast GPU dense parity (Exact & Flash) + T1 d512 paged & SWA batched decode proof.
            let m_ref = Gguf::open(&path, Device::Gpu)?.load_model()?;
            let mut ref_pool = PagedKvPool::for_model(&m_ref, 16, 4, &cfg)?;
            let (mut rs0, mut rs1) = (ref_pool.new_seq(), ref_pool.new_seq());
            let _ = m_ref.forward_batch_tokens_paged(&mut ref_pool, &mut [&mut rs0, &mut rs1], &[&prefix, &prefix[..4]], &[false, false])?;
            let ref_dec = m_ref.forward_batch_tokens_paged(&mut ref_pool, &mut [&mut rs0, &mut rs1], &[&s0_step2, &s1_step2], &[false, false])?;
            let ref_v0 = ref_dec[0].to_vec()?;
            let ref_v1 = ref_dec[1].to_vec()?;

            for attn in [AttnImpl::Exact, AttnImpl::Flash] {
                let mut m_fast = Gguf::open(&path, Device::Gpu)?.load_model()?;
                m_fast.exec_mode = ExecMode::Fast;
                m_fast.attn_impl = attn;
                let mut p_fast = PagedKvPool::for_model(&m_fast, 16, 4, &cfg)?;
                let (mut fs0, mut fs1) = (p_fast.new_seq(), p_fast.new_seq());
                let _ = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0, &mut fs1], &[&prefix, &prefix[..4]], &[false, false])?;
                let prof = ProfileGuard::start();
                let fast_dec = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0, &mut fs1], &[&s0_step2, &s1_step2], &[false, false])?;
                let entries = prof.drain();
                let fv0 = fast_dec[0].to_vec()?;
                let fv1 = fast_dec[1].to_vec()?;
                let d0 = reference::check::max_abs_diff(&fv0, &ref_v0);
                let d1 = reference::check::max_abs_diff(&fv1, &ref_v1);
                assert!(d0 < 2e-2 && d1 < 2e-2, "Fast Gemma4 d512 paged decode diff d0={d0}, d1={d1} ({attn:?})");
                assert_eq!(
                    entries.iter().filter(|(k, _, _)| k == "t1_attn_flash_paged").map(|(_, n, _)| *n).sum::<usize>(),
                    1,
                    "expected 1 T1 global d512 paged decode dispatch, got {entries:?}"
                );
                assert_eq!(
                    entries.iter().filter(|(k, _, _)| k == "t1_flash_decode_batch").map(|(_, n, _)| *n).sum::<usize>(),
                    5,
                    "expected 5 T1 SWA d256 batched decode dispatches, got {entries:?}"
                );
            }
        }
    }
    Ok(())
}

/// T2: SWA ring physical wraparound (`> ring`), retained-ring rewind guard, fork refusal,
/// public raw-append desync refusal, and oversize chunk refusal.
#[test]
fn gemma4_swa_ring_wrap_rewind_fork_and_raw_append_guards() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-g4-wrap", "model.gguf");
    let win = 4usize;
    swa_ring_fixture::write_gemma4_ring_fixture_window(&path, false, win as u32);
    let cfg = KvCacheConfig { prefill_chunk: Some(256), ..Default::default() };
    let ring = paged_swa_ring_rows(win, cfg.prefill_chunk);
    assert_eq!(ring, 320);

    // 1. Wrap past `ring` in Exact & Flash and assert 0-ULP parity vs contiguous KvCache at wrap edges.
    let tokens: Vec<u32> = (0..(ring + 17)).map(|i| ((i * 7 + 3) % 29) as u32).collect();
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut model = Gguf::open(&path, Device::Gpu)?.load_model()?;
        model.attn_impl = attn;
        let mut pool = PagedKvPool::for_model(&model, 16, 256, &cfg)?;
        let mut seq = pool.new_seq();
        let mut cache = model.new_cache_with(cfg)?;
        for target in [128, 256, ring - 1, ring, ring + 1, tokens.len()] {
            let base = seq.len();
            let p_out = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&tokens[base..target]], &[false])?;
            let c_out = model.forward(&tokens[base..target], &mut cache, true)?;
            assert_eq!(p_out[0].to_bits()?, c_out.to_bits()?, "wrap parity at len={target} ({attn:?})");
        }
        assert_eq!(seq.swa_rings()[0].stores().unwrap().0.shape()[2], ring, "SWA ring must stay bounded");

        // Rewind within retained ring succeeds and continues 0-ULP vs contiguous truncate_stateless!
        let keep = ring + 5;
        seq.truncate(keep)?;
        cache.truncate_stateless(keep)?;
        assert_eq!(seq.len(), keep);
        assert_eq!(seq.swa_ring_end(), tokens.len());
        let tail = [13u32, 17];
        let p_cont = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&tail], &[false])?;
        let c_cont = model.forward(&tail, &mut cache, true)?;
        assert_eq!(p_cont[0].to_bits()?, c_cont.to_bits()?, "post-rewind parity ({attn:?})");

        // Rewind past retained SWA ring history fails closed with exact pinned string, state untouched!
        let (len_before, free_before, blks_before) = (seq.len(), pool.num_free(), seq.blocks().to_vec());
        let (sk_before, sv_before) = seq.swa_rings()[0].stores().unwrap();
        let (sk_bits, sv_bits) = (sk_before.to_bits()?, sv_before.to_bits()?);
        let err = seq.truncate(5).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg == "prefix rewind target precedes retained SWA ring history"),
            "unexpected rewind err: {err:?}"
        );
        assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (len_before, free_before, blks_before.as_slice()));
        let (sk_after, sv_after) = seq.swa_rings()[0].stores().unwrap();
        assert_eq!((sk_after.to_bits()?, sv_after.to_bits()?), (sk_bits, sv_bits));

        // Arbitrary-prefix fork fails closed (both past ring and within ring); exact fork succeeds with CoW.
        assert!(matches!(
            seq.fork_prefix(5),
            Err(Error::Unsupported(ref msg)) if msg == "prefix rewind target precedes retained SWA ring history"
        ));
        assert!(matches!(
            seq.fork_prefix(keep),
            Err(Error::Unsupported(ref msg)) if msg == "paged_kv: cannot fork SWA PagedSeq to intermediate prefix"
        ));
        let sibling = seq.fork()?;
        let (sib_k0, _) = sibling.swa_rings()[0].stores().unwrap();
        let sib_k0_bits = sib_k0.to_bits()?;
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[21]], &[false])?;
        assert_eq!(sibling.swa_rings()[0].stores().unwrap().0.to_bits()?, sib_k0_bits, "CoW must preserve forked sibling SWA ring");
        drop(sibling);

        // Truncate to 0 releases blocks and clears SWA ring buffers.
        seq.truncate(0)?;
        assert_eq!(seq.len(), 0);
        assert_eq!(seq.swa_ring_end(), 0);
        assert!(seq.swa_rings().iter().all(|s| s.stores().is_none()));
        assert_eq!(pool.num_free(), pool.num_blocks());
    }

    // 2. Public raw append desync refusals (`begin_append` and `begin_batch_append` without SWA staging)
    //    plus oversize chunk refusal (`t > ring - window + 1`).
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let mut pool = PagedKvPool::for_model(&model, 16, 256, &cfg)?;
    let mut seq = pool.new_seq();
    let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 2, 3, 4]], &[false])?;
    let (len0, free0, blks0) = (seq.len(), pool.num_free(), seq.blocks().to_vec());
    let s0_bits = seq.swa_rings()[0].stores().unwrap().0.to_bits()?;

    assert!(matches!(
        pool.begin_append(&mut seq, 1),
        Err(Error::Unsupported(ref msg)) if msg == "paged_kv: SWA pool writes require forward_batch_tokens_paged"
    ));
    assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (len0, free0, blks0.as_slice()));

    {
        let q = Array::from_slice(&[0.1f32; 2 * 64], &[1, 2, 1, 64], Device::Cpu)?;
        let kv = Array::from_slice(&[0.1f32; 64], &[1, 1, 1, 64], Device::Cpu)?;
        let n_layers = pool.layers();
        let mut seqs = [&mut seq];
        let mut tx = pool.begin_batch_append(&mut seqs, &[1])?;
        for l in 0..n_layers {
            let _ = tx.write_and_attend_layer(l, &[SlotQkv { q: &q, k: &kv, v: &kv }], 1.0, AttnImpl::Exact, ExecMode::Exact)?;
        }
        let err = tx.commit_with_roots(&[]).unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref msg) if msg.contains("missing staged SWA ring for layer")),
            "unexpected unstaged SWA commit err: {err:?}"
        );
    }
    assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (len0, free0, blks0.as_slice()));
    assert_eq!(seq.swa_rings()[0].stores().unwrap().0.to_bits()?, s0_bits);

    // Oversize chunk (`t > ring - window + 1`) refuses cleanly without mutating seq or pool.
    let huge = vec![1u32; ring - win + 2];
    assert!(model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&huge], &[false]).is_err());
    assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (len0, free0, blks0.as_slice()));
    Ok(())
}

/// T2b: Target-width (`D_swa = 256`, `D_glo = 512`, 5:1 MoE, `ring = 64`) wrap & rewind parity
/// across BOTH CPU and GPU (`Exact` & `Flash`):
/// - Physical seam, multi-token append straddling physical boundary (`61..67`), and retained rewind
///   across the seam (`72 -> 62 < 64`) followed by a second boundary-straddling append (`62..67`)
///   and decode (`67..68`), asserting 0-ULP `GPU == CPU == contiguous` at every step.
/// - Post-wrap `ExecMode::Fast` GPU single-slot ring (`try_fast_flash_attention_ring`) AND batched
///   `B = 2` (`t1_flash_decode_batch` + `t1_attn_flash_paged`) parity vs Exact.
#[test]
fn gemma4_target_width_d256_d512_wrap_rewind_cpu_gpu_and_post_wrap_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-g4-d512-wrap", "moe.gguf");
    let win = 4usize;
    write_gemma4_5to1_gguf(&path, true, 256, 512, win)?;
    let cfg = KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };
    let ring = paged_swa_ring_rows(win, cfg.prefill_chunk);
    assert_eq!(ring, 64);

    let toks: Vec<u32> = (0..72).map(|i| ((i * 11 + 5) % 61) as u32).collect();
    let post_rewind_straddle = [13u32, 17, 21, 25, 29];
    let post_rewind_dec = [31u32];

    // 1. Strict 0-ULP `GPU == CPU == contiguous` under Exact & Flash across seam, straddle, and rewind.
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_traces = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
            let mut seq = pool.new_seq();
            let mut cache = model.new_cache_with(cfg)?;
            let mut trace = Vec::new();
            // 0..32 -> 32..61 -> 61..67 (straddles ring=64! compare ALL rows) -> 67..72 (wrapped, highwater=72).
            for (target, all_rows) in [(32usize, false), (61, false), (67, true), (72, false)] {
                let base = seq.len();
                let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&toks[base..target]], &[all_rows])?;
                let c = model.forward(&toks[base..target], &mut cache, !all_rows)?;
                let pb = p[0].to_bits()?;
                assert_eq!(pb, c.to_bits()?, "D256/512 wrap paged != contig at len={target} ({attn:?}, {dev:?})");
                trace.push(pb);
            }
            assert_eq!(seq.swa_rings()[0].stores().unwrap().0.shape()[2], ring);
            // Retained rewind across the physical seam (72 -> 62 < ring=64), then re-straddle 62..67 (ALL rows) + decode.
            seq.truncate(62)?;
            cache.truncate_stateless(62)?;
            for (step_toks, all_rows) in [(&post_rewind_straddle[..], true), (&post_rewind_dec[..], false)] {
                let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[step_toks], &[all_rows])?;
                let c = model.forward(step_toks, &mut cache, !all_rows)?;
                let pb = p[0].to_bits()?;
                assert_eq!(pb, c.to_bits()?, "D256/512 post-rewind paged != contig len={} ({attn:?}, {dev:?})", seq.len());
                trace.push(pb);
            }
            dev_traces.push(trace);
        }
        assert_eq!(dev_traces[0], dev_traces[1], "D256/512 wrap+rewind GPU != CPU ({attn:?})");
    }

    // 2. Post-wrap `ExecMode::Fast` GPU single-slot ring + batched `B = 2` (`t1_flash_decode_batch`) parity
    //    at locked target widths (`D_swa = 256`, `D_glo = 512`, `ring = 64`): Fast paged vs Fast contiguous
    //    `< 2e-2` on dense & MoE, and Fast vs Exact `< 1e-1` on dense (no MoE top-k router discontinuity).
    for (tag, is_moe) in [("dense-d512", false), ("moe-d512", true)] {
        let p_fast_gguf = TmpPath::new("rmx-paged-g4-fast-wrap", &format!("{tag}.gguf"));
        write_gemma4_5to1_gguf(&p_fast_gguf, is_moe, 256, 512, win)?;

        let m_ref = Gguf::open(&p_fast_gguf, Device::Gpu)?.load_model()?;
        let mut p_ref = PagedKvPool::for_model(&m_ref, 32, 16, &cfg)?;
        let (mut rs0, mut rs1) = (p_ref.new_seq(), p_ref.new_seq());
        for target in [32usize, 68] {
            let b0 = rs0.len();
            let _ = m_ref.forward_batch_tokens_paged(&mut p_ref, &mut [&mut rs0], &[&toks[b0..target]], &[false])?;
        }
        for target in [32usize, 66] {
            let b1 = rs1.len();
            let _ = m_ref.forward_batch_tokens_paged(&mut p_ref, &mut [&mut rs1], &[&toks[b1..target]], &[false])?;
        }
        let ref_single = m_ref.forward_batch_tokens_paged(&mut p_ref, &mut [&mut rs0], &[&[41, 43]], &[false])?[0].to_vec()?;
        let ref_batch = m_ref.forward_batch_tokens_paged(&mut p_ref, &mut [&mut rs0, &mut rs1], &[&[47], &[53]], &[false, false])?;
        let (ref_b0, ref_b1) = (ref_batch[0].to_vec()?, ref_batch[1].to_vec()?);

        let mut m_fast = Gguf::open(&p_fast_gguf, Device::Gpu)?.load_model()?;
        m_fast.exec_mode = ExecMode::Fast;
        m_fast.attn_impl = AttnImpl::Flash;
        let mut p_fast = PagedKvPool::for_model(&m_fast, 32, 16, &cfg)?;
        let (mut fs0, mut fs1) = (p_fast.new_seq(), p_fast.new_seq());
        let mut c_fast0 = m_fast.new_cache_with(cfg)?;
        let mut c_fast1 = m_fast.new_cache_with(cfg)?;
        for target in [32usize, 68] {
            let b0 = fs0.len();
            let _ = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0], &[&toks[b0..target]], &[false])?;
            let _ = m_fast.forward(&toks[b0..target], &mut c_fast0, true)?;
        }
        for target in [32usize, 66] {
            let b1 = fs1.len();
            let _ = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs1], &[&toks[b1..target]], &[false])?;
            let _ = m_fast.forward(&toks[b1..target], &mut c_fast1, true)?;
        }
        // Single-slot post-wrap ring step (`B = 1`, `t = 2`, `need = 70 > ring = 64` -> `try_fast_flash_attention_ring`).
        let prof_single = ProfileGuard::start();
        let fast_single = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0], &[&[41, 43]], &[false])?[0].to_vec()?;
        let single_entries = prof_single.drain();
        assert_eq!(
            single_entries.iter().filter(|(k, _, _)| k == "t1_flash_attn").map(|(_, n, _)| *n).sum::<usize>(),
            5,
            "{tag}: expected 5 post-wrap single-slot T1 SWA ring dispatches, got {single_entries:?}"
        );
        assert_eq!(
            single_entries.iter().filter(|(k, _, _)| k == "t1_flash_attn_t2_fallback").map(|(_, n, _)| *n).sum::<usize>(),
            0,
            "{tag}: unexpected T2 fallback on post-wrap single-slot T1 SWA ring, got {single_entries:?}"
        );
        let fast_contig_single = m_fast.forward(&[41, 43], &mut c_fast0, true)?.to_vec()?;
        let ds_exact = reference::check::max_abs_diff(&fast_single, &ref_single);
        let ds_contig = reference::check::max_abs_diff(&fast_single, &fast_contig_single);
        assert!(ds_contig < 2e-2, "{tag}: Fast post-wrap single-slot ring vs Fast contiguous diff {ds_contig}");
        if !is_moe {
            assert!(ds_exact < 1e-1, "{tag}: Fast post-wrap single-slot ring vs Exact diff {ds_exact}");
        }

        // Batched `B = 2` post-wrap decode (`fs1` straddles ring seam 63..67; `t1_attn_flash_paged == 1`, `t1_flash_decode_batch == 5`).
        let prof = ProfileGuard::start();
        let fast_batch = m_fast.forward_batch_tokens_paged(&mut p_fast, &mut [&mut fs0, &mut fs1], &[&[47], &[53]], &[false, false])?;
        let entries = prof.drain();
        let fast_contig_b0 = m_fast.forward(&[47], &mut c_fast0, true)?.to_vec()?;
        let fast_contig_b1 = m_fast.forward(&[53], &mut c_fast1, true)?.to_vec()?;
        let (fb0, fb1) = (fast_batch[0].to_vec()?, fast_batch[1].to_vec()?);
        let d0 = reference::check::max_abs_diff(&fb0, &ref_b0);
        let d1 = reference::check::max_abs_diff(&fb1, &ref_b1);
        let dc0 = reference::check::max_abs_diff(&fb0, &fast_contig_b0);
        let dc1 = reference::check::max_abs_diff(&fb1, &fast_contig_b1);
        assert!(dc0 < 2e-2 && dc1 < 2e-2, "{tag}: Fast post-wrap batched decode vs Fast contiguous diff dc0={dc0}, dc1={dc1}");
        if !is_moe {
            assert!(d0 < 1e-1 && d1 < 1e-1, "{tag}: Fast post-wrap batched decode vs Exact diff d0={d0}, d1={d1}");
        }
        assert_eq!(
            entries.iter().filter(|(k, _, _)| k == "t1_attn_flash_paged").map(|(_, n, _)| *n).sum::<usize>(),
            1,
            "{tag}: expected 1 post-wrap T1 global paged decode dispatch, got {entries:?}"
        );
        assert_eq!(
            entries.iter().filter(|(k, _, _)| k == "t1_flash_decode_batch").map(|(_, n, _)| *n).sum::<usize>(),
            5,
            "{tag}: expected 5 post-wrap T1 SWA batched decode dispatches, got {entries:?}"
        );
    }
    Ok(())
}

/// T3: Pinned refusals for Gemma 4 PLE/KV-sharing (`E2B`/`E4B`), V2b (`tq-k4v2`/`tq-k3v2`) on
/// `paged_kv == true`, and quantised/sealed Gemma 4 paged global KV.
#[test]
fn gemma4_ple_kv_sharing_v2b_and_quant_refusals() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. PLE / donor KV-sharing (`E2B`/`E4B`) refused with exact pinned string.
    let p_ple = TmpPath::new("rmx-paged-g4-ple", "ple.gguf");
    swa_ring_fixture::write_gemma4_ring_fixture_window(&p_ple, true, 4);
    let ple_model = Gguf::open(&p_ple, Device::Cpu)?.load_model()?;
    assert!(!ple_model.arch_caps().kv.supports_paged_kv);
    let serve_cfg = ServeConfig { paged_kv: true, ..ServeConfig::default() };
    let want_ple = "--paged-kv: Gemma 4 PLE / KV-sharing models are not supported in paged serve yet";
    for err in [
        PagedPoolGeometry::from_model(&ple_model, &KvCacheConfig::default()).unwrap_err(),
        PagedKvPool::for_model(&ple_model, 4, 256, &KvCacheConfig::default()).err().unwrap(),
        validate_paged_kv_model(&ple_model, &serve_cfg, &KvCacheConfig::default()).unwrap_err(),
    ] {
        assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_ple), "PLE err: {err:?}");
    }

    // 2. V2b (`tq-k4v2`/`tq-k3v2`) enforced on `paged_kv == true` for shared-K=V Gemma 4 (both CPU & Fast GPU).
    let p_keqv = TmpPath::new("rmx-paged-g4-keqv", "keqv.gguf");
    write_gemma4_5to1_gguf(&p_keqv, false, 64, 128, 4)?;
    let want_v2b = "kv_quant: 2-bit value quantization (tq-k4v2/tq-k3v2) is unsupported when global layers share K=V planes";
    for (dev, mode) in [(Device::Cpu, ExecMode::Exact), (Device::Gpu, ExecMode::Fast)] {
        let mut m = Gguf::open(&p_keqv, dev)?.load_model()?;
        m.exec_mode = mode;
        for q in [KvQuant::TqK4V2, KvQuant::TqK3V2] {
            let kv = KvCacheConfig { quant: Some(q), ..Default::default() };
            let err = resolve_kv_at_load_for_paged("serve", &m, kv, None, 512, 2, false, true).unwrap_err();
            assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_v2b), "{dev:?}/{mode:?}/{q:?}: {err:?}");
        }
    }

    // 3. Quantised/sealed/sparse global KV on Gemma 4 refused as dense-only.
    let mut m_fast = Gguf::open(&p_keqv, Device::Gpu)?.load_model()?;
    m_fast.exec_mode = ExecMode::Fast;
    let want_dense = "--paged-kv: Gemma 4 paged KV supports dense unquantised global KV only";
    for kv in [
        KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::TqK8V4), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::SealedTq4), ..Default::default() },
        KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() },
        KvCacheConfig { dyadic_sparse: Some(DyadicSparseConfig::new(2)), ..Default::default() },
    ] {
        let err = validate_paged_kv_model(&m_fast, &serve_cfg, &kv).unwrap_err();
        assert!(matches!(err, Error::Unsupported(ref msg) if msg == want_dense), "kv={kv:?}: {err:?}");
    }
    Ok(())
}
