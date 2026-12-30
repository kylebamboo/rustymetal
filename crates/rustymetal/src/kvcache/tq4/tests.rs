#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::alloc::{clear_cache, fault};
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::kvcache::rewind::{TurnRewindRing, capture_turn_checkpoint, kv_quant_tag, restore_checkpoint_into_cache};
use crate::kvcache::{KvCache, KvCacheConfig, KvQuant, PagedKvPool};
use crate::linear::LinearState;
use crate::nn::{Config, LlamaModel, Weights};
use crate::serve::radix::PrefixNamespace;
use crate::serve::radix::RadixPrefixCache;
use crate::serve::slot_store::{decode_state, encode_state, model_fingerprint};
use reference::fp::CANONICAL_NAN_F16;
use reference::rng::Rng;
use std::collections::HashSet;

pub(super) fn tiny_gqa_model(layers: usize, hd: usize, dev: Device) -> LlamaModel {
    let (v, d, h, hkv, f) = (48, 32, 4, 2, 64);
    let mut r = Rng::new(0x7042);
    let mut w = std::collections::HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 1.0, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
            add(format!("{p}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["self_attn.q_norm", "self_attn.k_norm"] {
            add(format!("{p}.{n}.weight"), &[hd], 0.3, 1.0);
        }
        for (n, o, k) in [("gate_proj", f, d), ("up_proj", f, d), ("down_proj", d, f)] {
            add(format!("{p}.mlp.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        for n in ["input_layernorm", "post_attention_layernorm"] {
            add(format!("{p}.{n}.weight"), &[d], 0.3, 1.0);
        }
    }
    add("model.norm.weight".into(), &[d], 0.3, 1.0);
    let config = Config {
        hidden_size: d,
        num_layers: layers,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim: hd,
        intermediate_size: f,
        vocab_size: v,
        rms_norm_eps: 1e-6,
        rope_theta: 1e6,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    LlamaModel::from_weights(config, &Weights::from_arrays(w), dev).unwrap()
}

fn rand_vec(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.uniform(-1.0, 1.0)).collect()
}

/// Gate #1 Empirical Proof (`rmx-safety` §6.3):
/// - `KvSharedPrefix` dual-plane accounting (`qs` + `meta`), `RadixPrefixCache` CoW fork, and
///   `release_exclusive_stateless_entry` restore `qs.donatable(1, 1) && meta.donatable(1, 1)`.
/// - `truncate_stateless` / `restore_prefix` rewind produces `0-ULP` identical outputs under `Exact`.
/// - `TurnRewindRing` holds 0 `qs`/`meta` handles across 16 rotations with steady memory (`<= 1` page).
#[test]
fn cow_radix_and_rewind_ring_zero_leak() -> Result<()> {
    let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    clear_cache();
    let mut tracked_bufs = Vec::new();
    {
        let m = tiny_gqa_model(3, 64, Device::Gpu);
        for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
            let pre = [2u32, 5, 7, 11, 13, 17];
            let cont = [19u32, 23, 29];
            let mut c = m.new_cache_with(cfg)?;
            let _ = m.forward(&pre, &mut c, true)?;
            crate::eval(&c.arrays())?;

            // Layer 0 & 2 are boundary-protected Single(Q8); layer 1 is split Tq4 (or Q8 K + Tq4 V).
            assert!(c.stores(0).is_some() && c.stores(2).is_some(), "boundaries must stay Single(Q8)");
            let (k1, v1) = c.planes(1).unwrap();
            let (vq, vm) = v1.as_tq4().expect("layer 1 V must be Tq4");
            assert!(vq.donatable(1, 1) && vm.donatable(1, 1));
            if qmode == KvQuant::Tq4 {
                let (kq, km) = k1.as_tq4().expect("layer 1 K must be Tq4");
                assert!(kq.donatable(1, 1) && km.donatable(1, 1));
            } else {
                assert!(k1.as_single().unwrap().donatable(1, 1));
            }

            // Dual-plane `add_unique_bytes` counts BOTH `qs` and `meta` buffers.
            let shared = c.export_shared_stateless_at(pre.len())?;
            let mut seen = HashSet::new();
            let shared_bytes = shared.add_unique_bytes(&mut seen);
            assert_eq!(shared_bytes, c.bytes(), "KvSharedPrefix must account for both qs and meta");

            // Insert into RadixPrefixCache, fork into another slot, verify 0-ULP continuation.
            let mut radix = RadixPrefixCache::new(2);
            let ns = PrefixNamespace::default();
            radix.insert(pre.to_vec(), shared, None, 1, &ns);
            assert!(!c.planes(1).unwrap().1.as_tq4().unwrap().0.donatable(1, 1));
            assert!(!c.planes(1).unwrap().1.as_tq4().unwrap().1.donatable(1, 1));

            let mut ref_cache = m.new_cache_with(cfg)?;
            let _ = m.forward(&pre, &mut ref_cache, true)?;
            let want_cont = m.forward(&cont, &mut ref_cache, false)?.to_bits()?;

            {
                let (mlen, hit, _) = radix.lookup(&[2, 5, 7, 11, 13, 17, 19], pre.len(), 2, &ns).unwrap();
                assert_eq!(mlen, pre.len());
                let mut c2 = m.new_cache_with(cfg)?;
                c2.import_scoped_shared_prefix(&hit, ns.digest())?;
                let got_cow = m.forward(&cont, &mut c2, false)?.to_bits()?;
                assert_eq!(got_cow, want_cont, "{qmode:?} CoW fork diverged");
            }

            // Release exclusive stateless entry -> restores `donatable(1, 1)` on BOTH `qs` and `meta`.
            assert!(radix.release_exclusive_stateless_entry(&pre, &c, &ns));
            let (k1, v1) = c.planes(1).unwrap();
            let (vq, vm) = v1.as_tq4().unwrap();
            assert!(vq.donatable(1, 1) && vm.donatable(1, 1), "V qs/meta still aliased after release");
            if let Some((kq, km)) = k1.as_tq4() {
                assert!(kq.donatable(1, 1) && km.donatable(1, 1), "K qs/meta still aliased after release");
            }

            // 0-ULP rewind (`truncate_stateless` and `restore_prefix`).
            let snap = c.snapshot_prefix()?;
            let _ = m.forward(&cont, &mut c, false)?.to_bits()?;
            c.truncate_stateless(pre.len())?;
            let after_trunc = m.forward(&cont, &mut c, false)?.to_bits()?;
            assert_eq!(after_trunc, want_cont, "{qmode:?} truncate_stateless rewind not 0-ULP");
            c.restore_prefix(&snap)?;
            let after_snap = m.forward(&cont, &mut c, false)?.to_bits()?;
            assert_eq!(after_snap, want_cont, "{qmode:?} restore_prefix rewind not 0-ULP");
        }

        // TurnRewindRing across 16 rotations with TQ4 layer: zero `qs`/`meta` aliases & steady memory.
        let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() };
        let qtag = kv_quant_tag(&cfg);
        let mut c = KvCache::new(2, cfg);
        let k_raw = Array::from_slice(&vec![0.25f32; 2 * 4 * 64], &[1, 2, 4, 64], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let v_raw = Array::from_slice(&vec![-0.25f32; 2 * 4 * 64], &[1, 2, 4, 64], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let kv1 = c.append_kv_layer(1, &k_raw, &v_raw)?;
        let conv = Array::from_slice(&vec![1.0f32; 3 * 64], &[1, 3, 64], Device::Gpu)?;
        let s = Array::from_slice(&vec![2.0f32; 4 * 16 * 16], &[1, 4, 16, 16], Device::Gpu)?;
        c.commit(vec![None, Some(kv1)], vec![Some(LinearState { conv, s }), None], 4);
        crate::eval(&c.arrays())?;

        let mut ring = TurnRewindRing::new(4, 16 << 20);
        let base_cache_bytes = c.bytes();
        let (kp0, vp0) = c.planes(1).unwrap();
        let ((kq0, km0), (vq0, vm0)) = (kp0.as_tq4().unwrap(), vp0.as_tq4().unwrap());
        for a in [kq0, km0, vq0, vm0] {
            tracked_bufs.push(Arc::downgrade(&a.storage().unwrap()));
        }
        clear_cache();
        for rot in 0..16u32 {
            let conv_r = Array::from_slice(&vec![(rot + 1) as f32; 3 * 64], &[1, 3, 64], Device::Gpu)?;
            let s_r = Array::from_slice(&vec![(rot + 2) as f32; 4 * 16 * 16], &[1, 4, 16, 16], Device::Gpu)?;
            crate::eval(&[&conv_r, &s_r])?;
            tracked_bufs.push(Arc::downgrade(&conv_r.storage().unwrap()));
            tracked_bufs.push(Arc::downgrade(&s_r.storage().unwrap()));
            c.linear[0] = Some(LinearState { conv: conv_r, s: s_r });
            c.len = 4;
            let toks = [1u32, 2, 3, 4];
            let cp = Arc::new(capture_turn_checkpoint(&c, &toks, None, 0xBEEF, qtag)?);
            ring.insert(cp, rot == 0);
            assert_eq!(c.bytes(), base_cache_bytes, "rot {rot}: cache GPU bytes grew");
            let (kp, vp) = c.planes(1).unwrap();
            let ((kq, km), (vq, vm)) = (kp.as_tq4().unwrap(), vp.as_tq4().unwrap());
            assert!(kq.donatable(1, 1) && km.donatable(1, 1) && vq.donatable(1, 1) && vm.donatable(1, 1));
        }
        let anc = ring.pinned_anchor().unwrap().clone();
        restore_checkpoint_into_cache(&mut c, &anc, 0xBEEF, qtag, Device::Gpu).unwrap();
        let (kp, vp) = c.planes(1).unwrap();
        let ((kq, km), (vq, vm)) = (kp.as_tq4().unwrap(), vp.as_tq4().unwrap());
        assert!(kq.donatable(1, 1) && km.donatable(1, 1) && vq.donatable(1, 1) && vm.donatable(1, 1));
    }
    clear_cache();
    for (idx, w) in tracked_bufs.iter().enumerate() {
        assert!(w.upgrade().is_none(), "TQ4 plane storage[{idx}] leaked after drop + clear_cache");
    }
    Ok(())
}

/// Gate #1 Empirical Proof (`rmx-safety` §6.4):
/// - `v2` round-trip (`Tq4` & `TqK8V4`) is 0-ULP; legacy `none`/`q8` stay `v1`.
/// - Zero panics & exact pinned errors on rank-2 `v`, tag `255`, 64 GiB bomb, bad trim,
///   mismatched cap/schema, truncated stream, trailing bytes, bad version.
/// - `0-ULP` GPU == CPU on `NaN`/`±Inf`/`±0.0`/`1e-35`/`65520.0`; seed bounds refusal.
#[test]
fn v2_malformed_and_poison_guards() -> Result<()> {
    let m = tiny_gqa_model(3, 64, Device::Gpu);

    // 1. Legacy v1 fingerprint unchanged; v2 TQ4/TqK8V4 round-trip 0-ULP.
    let fp_none = model_fingerprint(&m, &KvCacheConfig::default(), "id")?;
    assert!(fp_none.starts_with("v1;") && !fp_none.contains("tq4_schema"), "{fp_none}");
    let fp_q8 = model_fingerprint(&m, &KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() }, "id")?;
    assert!(fp_q8.starts_with("v1;") && !fp_q8.contains("tq4_schema"), "{fp_q8}");

    let pre = [3u32, 6, 9, 12, 15];
    let next = [21u32, 24];
    for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
        let fp = model_fingerprint(&m, &cfg, "id")?;
        assert!(fp.starts_with("v2;") && fp.contains(";tq4_protect=1;tq4_schema=tq4_v1"), "{fp}");
        let mut c = m.new_cache_with(cfg)?;
        let _ = m.forward(&pre, &mut c, true)?;
        let (buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &c, None)?;
        let want = m.forward(&next, &mut c, false)?.to_bits()?;
        let (mut restored, _) = decode_state(buf.as_slice(), &fp, &m, cfg, None)?;
        let got = m.forward(&next, &mut restored.cache, false)?.to_bits()?;
        assert_eq!(got, want, "{qmode:?} v2 persist round-trip not 0-ULP");

        // Trailing bytes past checksum rejected.
        let mut with_trail = buf.clone();
        with_trail.push(0xAA);
        let err = decode_state(with_trail.as_slice(), &fp, &m, cfg, None).err().unwrap();
        assert!(matches!(&err, Error::Format(s) if s.contains("trailing bytes")), "{err:?}");

        // Truncated stream rejected cleanly.
        let trunc = &buf[..buf.len() - 4];
        assert!(decode_state(trunc, &fp, &m, cfg, None).is_err());

        // Unsupported versions bracket the v1–v3 range. A v1 header cannot carry a TQ4 fingerprint.
        for bad_v in [0u32, 4] {
            let mut vbuf = buf.clone();
            vbuf[8..12].copy_from_slice(&bad_v.to_le_bytes());
            let err = decode_state(vbuf.as_slice(), &fp, &m, cfg, None).err().unwrap();
            assert!(
                matches!(&err, Error::Format(s) if *s == format!("KV state file version {bad_v}, this build reads versions 1..=3")),
                "unexpected version err: {err:?}"
            );
        }
        {
            let mut v1buf = buf.clone();
            v1buf[8..12].copy_from_slice(&1u32.to_le_bytes());
            assert!(matches!(decode_state(v1buf.as_slice(), &fp, &m, cfg, None), Err(Error::Format(_))));
        }
    }
    // Direct read_state_versioned(1, ...) on TQ4 cache must also reject with Error::Format.
    {
        let raw = {
            let mut sw = StateWriter::new(Vec::new());
            sw.usize(1)?;
            sw.usize(1)?;
            sw.finish()?.0
        };
        let mut c = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() });
        let mut sr = StateReader::new(raw.as_slice());
        assert!(matches!(c.read_state_versioned(1, &mut sr, Device::Cpu, Some((2, 64))), Err(Error::Format(_))));
    }

    // 2. Malformed streams: rank-2 V (no panic), tag 255, 64 GiB bomb, bad trim, mismatched cap.
    let build_stream = |f: &dyn Fn(&mut StateWriter<Vec<u8>>) -> Result<()>| -> Vec<u8> {
        let mut sw = StateWriter::new(Vec::new());
        f(&mut sw).unwrap();
        sw.finish().unwrap().0
    };

    // 2a. Rank-2 V in v1 stream (previously panicked at `v.shape()[2]`).
    {
        let raw = build_stream(&|sw| {
            sw.usize(2)?; // len
            sw.usize(1)?; // layers
            sw.u8(1)?; // layer 0 present
            let k = Array::from_slice(&[0.0f32; 16], &[1, 2, 2, 4], Device::Cpu)?;
            let v_rank2 = Array::from_slice(&[0.0f32; 8], &[2, 4], Device::Cpu)?;
            sw.array(Some(&k), None)?;
            sw.array(Some(&v_rank2), None)?;
            sw.u8(0)?; // linear
            for _ in 0..3 { sw.usize(1)?; sw.u8(0)?; }
            sw.u32s(&[])?;
            for _ in 0..2 { sw.usize(1)?; sw.u8(0)?; }
            Ok(())
        });
        let mut c = KvCache::new(1, KvCacheConfig::default());
        let mut sr = StateReader::new(raw.as_slice());
        assert!(matches!(c.read_state_versioned(1, &mut sr, Device::Cpu, None), Err(Error::Format(_))));
    }

    // 2b. Unknown tag 255 at layer 1 -> exact pinned string.
    {
        let raw = build_stream(&|sw| {
            sw.usize(2)?;
            sw.usize(2)?;
            sw.u8(0)?; sw.u8(0)?; // layer 0 None/None
            sw.u8(255)?; // layer 1 unknown tag
            Ok(())
        });
        let mut c = KvCache::new(2, KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() });
        let mut sr = StateReader::new(raw.as_slice());
        let err = c.read_state_versioned(2, &mut sr, Device::Cpu, Some((2, 64))).unwrap_err();
        assert!(matches!(&err, Error::Format(s) if s == "KV state: unknown plane tag 255 at layer 1"), "{err:?}");
    }

    // 2c. 64 GiB OOM bomb -> rejected pre-alloc with exact pinned cap string.
    {
        let raw = build_stream(&|sw| {
            sw.u8(1)?; // present
            sw.u8(3)?; // U32
            sw.u8(4)?; // ndim=4
            sw.usize(1)?; sw.usize(8)?; sw.usize(1 << 24)?; sw.usize(128)?; // 64 GiB
            sw.u8(2)?; sw.usize(4)?; // trim
            sw.u64(0)?;
            Ok(())
        });
        let mut sr = StateReader::new(raw.as_slice());
        let err = sr.kv_array(Device::Cpu, Some(4)).unwrap_err();
        assert!(
            matches!(&err, Error::Format(s) if *s == format!("KV state: array of {} bytes exceeds cap {}", 64u64 << 30, crate::kvcache::persist::DEFAULT_MAX_ARRAY_BYTES)),
            "{err:?}"
        );
    }

    // 2d. Invalid K/V trim (axis=1 or kept!=len) -> exact pinned string.
    {
        let raw = build_stream(&|sw| {
            sw.u8(1)?;
            sw.u8(3)?; // U32
            sw.u8(4)?;
            sw.usize(1)?; sw.usize(2)?; sw.usize(16)?; sw.usize(8)?;
            sw.u8(1)?; sw.usize(3)?; // bad axis=1, kept=3 for len=4
            sw.u64(0)?;
            Ok(())
        });
        let mut sr = StateReader::new(raw.as_slice());
        let err = sr.kv_array(Device::Cpu, Some(4)).unwrap_err();
        assert!(
            matches!(&err, Error::Format(s) if s == "KV state: invalid K/V trim axis=1 kept=3 for len=4"),
            "{err:?}"
        );
    }

    // 2e. Mismatched cap (`qs[2] != meta[2]`) in v2 -> exact pinned schema string.
    {
        let raw = build_stream(&|sw| {
            sw.usize(4)?;
            sw.usize(1)?;
            sw.u8(2)?; // K Split
            let qs = Array::from_indices(&vec![0u32; 2 * 8 * 8], &[1, 2, 8, 8], Device::Cpu)?;
            let meta_bad = Array::from_slice(&[0.0f32; 2 * 6], &[1, 2, 6, 1], Device::Cpu)?.try_astype(Dtype::F16)?;
            sw.array(Some(&qs), Some((2, 4)))?;
            sw.array(Some(&meta_bad), Some((2, 4)))?;
            sw.u8(2)?; // V Split
            sw.array(Some(&qs), Some((2, 4)))?;
            sw.array(Some(&meta_bad), Some((2, 4)))?;
            Ok(())
        });
        let mut c = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: false, ..Default::default() });
        let mut sr = StateReader::new(raw.as_slice());
        let err = c.read_state_versioned(2, &mut sr, Device::Cpu, Some((2, 64))).unwrap_err();
        assert!(
            matches!(&err, Error::Format(s) if s == "KV state: tq4 layer 0 plane mismatch (expected qs U32 [1,2,>=4,8] + meta F16 [1,2,>=4,1])"),
            "{err:?}"
        );
    }

    // 2f. Boundary Q8 plane with invalid shape[3] in v2 -> rejected with Error::Format.
    {
        let raw = build_stream(&|sw| {
            sw.usize(2)?;
            sw.usize(1)?;
            let bad_q8 = Array::from_indices(&[0u32; 2 * 2 * 5], &[1, 2, 2, 5], Device::Cpu)?;
            sw.u8(1)?; // K Single
            sw.array(Some(&bad_q8), Some((2, 2)))?;
            sw.u8(1)?; // V Single
            sw.array(Some(&bad_q8), Some((2, 2)))?;
            Ok(())
        });
        let mut c = KvCache::new(1, KvCacheConfig { quant: Some(KvQuant::Tq4), tq4_protect_boundaries: true, ..Default::default() });
        let mut sr = StateReader::new(raw.as_slice());
        assert!(matches!(c.read_state_versioned(2, &mut sr, Device::Cpu, Some((2, 64))), Err(Error::Format(_))));
    }

    // 3. Poison / zero-norm / exact 65520.0 f16 overflow-tie 0-ULP GPU == CPU parity via Array::try_kv_tq4_encode.
    {
        let d = 64usize;
        let mask3 = reference::tq4::sign_mask(3, 0, 0, false).unwrap();
        let s0 = if mask3 & 1 == 1 { -1.0f32 } else { 1.0f32 };
        let c11 = f32::from_bits(0x3dee_909b);
        let mut rows = vec![0.0f32; 10 * d];
        rows[0..d].fill(0.0);
        rows[d..2 * d].fill(-0.0);
        rows[2 * d..3 * d].fill(1e-35);
        rows[3 * d + 5] = f32::from_bits(0x7fa0_0001); // NaN
        rows[4 * d + 7] = f32::INFINITY;
        rows[5 * d + 9] = f32::NEG_INFINITY;
        rows[6 * d] = s0 * 8.0 * (65_520.0 * c11); // exact +65520.0 f16 overflow tie
        rows[7 * d] = -s0 * 8.0 * (65_520.0 * c11); // exact -65520.0 f16 overflow tie
        rows[8 * d] = s0 * 8.0 * (65_519.0 * c11); // max finite f16 (0x7bff = 65504.0)
        rows[9 * d] = -s0 * 8.0 * (65_519.0 * c11); // min finite f16 (0xfbff = -65504.0)

        let x_cpu = Array::from_slice(&rows, &[1, 1, 10, d], Device::Cpu)?;
        let x_gpu = Array::from_slice(&rows, &[1, 1, 10, d], Device::Gpu)?;
        let (q_cpu, m_cpu) = Array::try_kv_tq4_encode(&x_cpu, 3, false)?;
        let (q_gpu, m_gpu) = Array::try_kv_tq4_encode(&x_gpu, 3, false)?;
        let qb = q_gpu.to_bits()?;
        assert_eq!(qb, q_cpu.to_bits()?, "poison qs GPU != CPU");
        let mb = m_gpu.to_bits()?;
        assert_eq!(mb, m_cpu.to_bits()?, "poison meta GPU != CPU");
        assert_eq!(&mb[0..3], &[0x0000, 0x0000, 0x0000]);
        assert_eq!(&mb[3..8], &[u32::from(CANONICAL_NAN_F16); 5]);
        assert!(qb[..8 * 8].iter().all(|&w| w == 0));
        assert_eq!(mb[8], 0x7bff, "expected max finite f16 just below +65520 tie");
        assert_eq!(mb[9], 0x7bff, "expected max finite f16 just below -65520 tie");
        assert!(qb[8 * 8..9 * 8].iter().all(|&w| w == 0xbbbb_bbbb), "expected bin 11 for +65519");
        assert!(qb[9 * 8..10 * 8].iter().all(|&w| w == 0x4444_4444), "expected bin 4 for -65519");
    }

    // 4. Seed bounds refusal (`kv_head=65536`, `blk64=32768`, `h % hkv != 0`).
    assert_eq!(
        reference::tq4::seed_key(0, 65_536, 0, 0).unwrap_err(),
        "tq4: seed field out of range: layer=0 head=65536 blk64=0"
    );
    assert_eq!(
        reference::tq4::seed_key(0, 0, 32_768, 0).unwrap_err(),
        "tq4: seed field out of range: layer=0 head=0 blk64=32768"
    );
    let q_bad_h = Array::from_slice(&vec![0.1f32; 3 * 64], &[1, 3, 1, 64], Device::Cpu)?;
    let err = Array::try_kv_tq4_rotate(&q_bad_h, 2, 2, false, false).unwrap_err();
    assert!(
        matches!(&err, Error::InvalidArgument(s) if s == "tq4: seed field out of range: layer=2 head=0 blk64=0"),
        "{err:?}"
    );
    Ok(())
}

/// 0-ULP GPU == CPU parity for `KvCache` (`Tq4` & `TqK8V4`, `D in {64,128,256,512}`), `attend_readonly`
/// with `kv_source_layer`, `PagedKvPool` exact == contiguous, and T1 Fast parity/determinism.
#[test]
fn tq4_kvcache_and_paged_parity_t2_and_t1() -> Result<()> {
    let mut rng = Rng::new(0x7043);
    let (h, hkv, pre, dec) = (4usize, 2usize, 10usize, 3usize);
    let total = pre + dec;

    for d in [64usize, 128, 256, 512] {
        let scale = 1.0 / (d as f32).sqrt();
        let q_all = rand_vec(&mut rng, h * total * d);
        let k_all = rand_vec(&mut rng, hkv * total * d);
        let v_all = rand_vec(&mut rng, hkv * total * d);

        for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: false, ..Default::default() };
            let run_cache = |dev: Device, fast: bool| -> Result<(Vec<u32>, Vec<u32>)> {
                let q = Array::from_slice(&q_all, &[1, h, total, d], dev)?.try_astype(Dtype::BF16)?;
                let k = Array::from_slice(&k_all, &[1, hkv, total, d], dev)?.try_astype(Dtype::BF16)?;
                let v = Array::from_slice(&v_all, &[1, hkv, total, d], dev)?.try_astype(Dtype::BF16)?;
                let mut cache = KvCache::new(4, cfg);
                let (o_pre, kv0) = cache.attend_window_mode(2, &q.try_slice(2, 0, pre)?, &k.try_slice(2, 0, pre)?, &v.try_slice(2, 0, pre)?, scale, 0, AttnImpl::Exact, fast)?;
                // Verify `attend_readonly` with donor `kv_source_layer = 2` matches 0-ULP!
                if !fast {
                    let o_ro = cache.attend_readonly(2, &q.try_slice(2, 0, pre)?, &kv0.0, &kv0.1, pre, scale, 0, AttnImpl::Exact, false)?;
                    assert_eq!(o_ro.to_bits()?, o_pre.to_bits()?, "attend_readonly donor mismatch");
                }
                cache.commit(vec![None, None, Some(kv0), None], vec![None; 4], pre);
                let mut dec_bits = Vec::new();
                for step in 0..dec {
                    let pos = pre + step;
                    let (o_s, kv_s) = cache.attend_window_mode(
                        2,
                        &q.try_slice(2, pos, pos + 1)?,
                        &k.try_slice(2, pos, pos + 1)?,
                        &v.try_slice(2, pos, pos + 1)?,
                        scale,
                        0,
                        if fast { AttnImpl::Flash } else { AttnImpl::Exact },
                        fast,
                    )?;
                    cache.commit(vec![None, None, Some(kv_s), None], vec![None; 4], 1);
                    dec_bits.extend(o_s.to_bits()?);
                }
                Ok((o_pre.to_bits()?, dec_bits))
            };
            let (pre_cpu, dec_cpu) = run_cache(Device::Cpu, false)?;
            let (pre_gpu, dec_gpu) = run_cache(Device::Gpu, false)?;
            assert_eq!(pre_gpu, pre_cpu, "d={d} {qmode:?} prefill GPU != CPU");
            assert_eq!(dec_gpu, dec_cpu, "d={d} {qmode:?} decode GPU != CPU");

            // T1 Fast decode is deterministic and close to T2 Exact.
            let (_, dec_t1_a) = run_cache(Device::Gpu, true)?;
            let (_, dec_t1_b) = run_cache(Device::Gpu, true)?;
            assert_eq!(dec_t1_a, dec_t1_b, "d={d} {qmode:?} T1 decode non-deterministic");
            let dec_t1_f: Vec<f32> = dec_t1_a.iter().map(|&a| Dtype::BF16.load(a)).collect();
            let dec_gpu_f: Vec<f32> = dec_gpu.iter().map(|&b| Dtype::BF16.load(b)).collect();
            reference::check::assert_max_diff_le(&dec_t1_f, &dec_gpu_f, 3e-2, &format!("d={d} {qmode:?} T1 vs T2"));

            // PagedKvPool exact == contiguous KvCache 0-ULP (GPU + CPU) + T1 paged deterministic.
            if d == 64 || d == 512 {
                let mut pool = PagedKvPool::new_with_config(3, 8, hkv, 4, d, Dtype::BF16, Device::Gpu, Some(qmode), true)?;
                let mut seq = pool.new_seq();
                let k = Array::from_slice(&k_all, &[1, hkv, total, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
                let v = Array::from_slice(&v_all, &[1, hkv, total, d], Device::Gpu)?.try_astype(Dtype::BF16)?;
                {
                    let mut tx = pool.begin_append(&mut seq, total)?;
                    for l in 0..3 {
                        tx.write_layer(l, &k, &v)?;
                    }
                    tx.commit()?;
                }
                let q_last = Array::from_slice(&q_all, &[1, h, total, d], Device::Gpu)?.try_astype(Dtype::BF16)?.try_slice(2, total - 1, total)?;
                // Layer 1 is TQ4/TqK8V4; layer 0 is boundary-protected Q8.
                let o_p_l1 = pool.try_attention_layer(1, &seq, &q_last, scale, (total - 1) as u32, AttnImpl::Exact)?.to_bits()?;
                let o_p_l1_t1 = pool.try_attention_layer_with_mode(1, &seq, &q_last, scale, (total - 1) as u32, AttnImpl::Flash, ExecMode::Fast)?.to_bits()?;
                assert_eq!(o_p_l1_t1, pool.try_attention_layer_with_mode(1, &seq, &q_last, scale, (total - 1) as u32, AttnImpl::Flash, ExecMode::Fast)?.to_bits()?);
                // Compare layer 1 paged Exact against contiguous KvCache layer 1 (0-ULP!).
                let mut c_ref = KvCache::new(3, KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() });
                let kv_l1 = c_ref.append_kv_layer(1, &k, &v)?;
                c_ref.commit(vec![None, Some(kv_l1), None], vec![None; 3], total - 1);
                let (k1p, v1p) = c_ref.planes(1).unwrap();
                let o_c_l1 = c_ref.attend_readonly(1, &q_last, k1p, v1p, 1, scale, 0, AttnImpl::Exact, false)?.to_bits()?;
                assert_eq!(o_p_l1, o_c_l1, "d={d} {qmode:?} paged Exact != contiguous Exact");
                // Boundary layer 0 Q8 paged also succeeds and matches contiguous Q8 0-ULP!
                let o_p_l0 = pool.try_attention_layer(0, &seq, &q_last, scale, (total - 1) as u32, AttnImpl::Exact)?.to_bits()?;
                let (k0_q8, v0_q8) = (k.try_kv_quantize(KvQuant::Q8)?, v.try_kv_quantize(KvQuant::Q8)?);
                let o_c_l0 = Array::try_kv_attention(&q_last, &k0_q8, &v0_q8, scale, (total - 1) as u32, KvLayout::FULL, Some(KvQuant::Q8))?.to_bits()?;
                assert_eq!(o_p_l0, o_c_l0, "d={d} {qmode:?} boundary Q8 paged != contiguous");
            }
        }
    }
    Ok(())
}

/// Locks static dispatch rule, `Role::Opaque` `prim_code`s, Slice 1 surface handoffs
/// (`validate` -> `Unsupported`, `row_bytes` with `f16 meta`), and all pinned Slice 2 strings.
#[test]
fn tq4_static_dispatch_and_refusal_strings() -> Result<()> {
    // 1. Static dispatch rule lock.
    assert_eq!(select_tq4_dispatch(true, Device::Gpu, AttnImpl::Flash, 1, 128), Tq4Dispatch::T1FlashDecode);
    assert_eq!(select_tq4_dispatch(true, Device::Gpu, AttnImpl::Exact, 4, 512), Tq4Dispatch::T1FlashDecode);
    for t in 5..=16 {
        assert_eq!(select_tq4_dispatch(true, Device::Gpu, AttnImpl::Flash, t, 128), Tq4Dispatch::T1FlashDecode);
    }
    assert_eq!(select_tq4_dispatch(true, Device::Gpu, AttnImpl::Flash, 17, 128), Tq4Dispatch::T1FlashPrefillDecoded);
    assert_eq!(select_tq4_dispatch(false, Device::Gpu, AttnImpl::Flash, 8, 128), Tq4Dispatch::T2FlashPrefillDecoded);
    assert_eq!(select_tq4_dispatch(false, Device::Gpu, AttnImpl::Exact, 1, 128), Tq4Dispatch::T2Exact);
    assert_eq!(select_tq4_dispatch(false, Device::Gpu, AttnImpl::Exact, 64, 128), Tq4Dispatch::T2Exact);
    assert_eq!(select_tq4_dispatch(true, Device::Cpu, AttnImpl::Flash, 1, 128), Tq4Dispatch::T2Exact);
    assert!(!paged_prefill_fits(8, 0, 128, Dtype::BF16));
    assert!(paged_prefill_fits(8, 32_768, 128, Dtype::BF16)); // exact 128 MiB
    assert!(!paged_prefill_fits(8, 32_769, 128, Dtype::BF16)); // 128 MiB + 4 KiB
    assert!(!paged_prefill_fits(usize::MAX, 2, 128, Dtype::F32));

    // 2. Distinct Role::Opaque prim codes.
    let codes = [
        crate::fuse::prim_code(crate::array::Prim::KvTq4Encode { kv_source_layer: 0, is_v: false }),
        crate::fuse::prim_code(crate::array::Prim::KvTq4Decode),
        crate::fuse::prim_code(crate::array::Prim::KvTq4Rotate { kv_source_layer: 0, hkv: 1, is_v: false, inverse: false }),
        crate::fuse::prim_code(crate::array::Prim::KvTq4Attention { scale_bits: 0, offset: 0, kv_source_layer: 0, k_q8: false, k_q8_group: 0 }),
        crate::fuse::prim_code(crate::array::Prim::KvTq4AttentionPaged { scale_bits: 0, block_size: 4, max_tk: 4, kv_source_layer: 0, k_q8: false, k_q8_group: 0 }),
        crate::fuse::prim_code(crate::array::Prim::FastTq4FlashDecode { scale_bits: 0, offset: 0, causal: true, kv_source_layer: 0, k_q8: false, k_q8_group: 0 }),
        crate::fuse::prim_code(crate::array::Prim::FastTq4FlashDecodePaged { scale_bits: 0, block_size: 4, max_tk: 4, kv_source_layer: 0, k_q8: false, k_q8_group: 0 }),
    ];
    let uniq: HashSet<[u8; 2]> = codes.into_iter().collect();
    assert_eq!(uniq.len(), codes.len());

    // 3. Slice 1 surface handoffs: `validate` returns `Error::Unsupported` for bad head_dim, and `row_bytes` accounts for `f16 meta`.
    let cfg_tq4 = KvCacheConfig { quant: Some(KvQuant::Tq4), ..Default::default() };
    let cfg_k8v4 = KvCacheConfig { quant: Some(KvQuant::TqK8V4), ..Default::default() };
    match cfg_tq4.validate(96) {
        Err(Error::Unsupported(m)) => assert_eq!(m, "kv_tq4: head_dim 96 is not supported in Slice 1 (expected 64, 128, 256, or 512)"),
        other => panic!("expected Unsupported head_dim, got {other:?}"),
    }
    assert_eq!(cfg_tq4.row_bytes(64, Dtype::BF16), 34);
    assert_eq!(cfg_tq4.row_bytes(128, Dtype::BF16), 68);
    assert_eq!(cfg_tq4.kv_row_bytes(128, Dtype::BF16), (68, 68));
    assert_eq!(cfg_k8v4.kv_row_bytes(128, Dtype::BF16), (136, 68));
    assert_eq!(cfg_k8v4.row_bytes(128, Dtype::BF16), 102);

    // 4. Pinned SWA / window / context-shift, vision, BidirectionalWindow, and bad SoA plane refusals.
    match (KvCacheConfig { quant: Some(KvQuant::Tq4), window: Some(64), ..Default::default() }).validate(128) {
        Err(Error::Unsupported(m)) => assert_eq!(m, ERR_SWA_WINDOW_SHIFT),
        other => panic!("expected SWA/window Unsupported, got {other:?}"),
    }
    let m = tiny_gqa_model(2, 64, Device::Cpu);
    assert_eq!(crate::kvcache::context_shift_unsupported(&m, &cfg_tq4), Some(ERR_SWA_WINDOW_SHIFT));

    let dummy_qs = Array::from_indices(&[0u32; 8], &[1, 1, 1, 8], Device::Cpu)?;
    let dummy_meta = Array::from_slice(&[0.0f32], &[1, 1, 1, 1], Device::Cpu)?.try_astype(Dtype::F16)?;
    let tq4_plane = KvPlane::Tq4 { qs: dummy_qs.clone(), meta: dummy_meta.clone() };
    match check_vision_noncausal(&tq4_plane, &tq4_plane) {
        Err(Error::Unsupported(m)) => assert_eq!(m, ERR_VISION_NONCAUSAL),
        other => panic!("expected vision Unsupported, got {other:?}"),
    }
    let q = Array::from_slice(&vec![0.1f32; 64], &[1, 1, 1, 64], Device::Cpu)?;
    match Array::try_fast_tq4_flash_decode(&q, &dummy_qs, Some(&dummy_meta), &dummy_qs, &dummy_meta, 0.125, AttnMask::BidirectionalWindow { half_window: 4 }, 0, false) {
        Err(Error::Unsupported(m)) => assert_eq!(m, ERR_BI_WINDOW),
        other => panic!("expected BidirectionalWindow Unsupported, got {other:?}"),
    }
    let bad_qs = Array::from_indices(&[0u32; 4], &[1, 1, 1, 4], Device::Cpu)?;
    match Array::try_kv_tq4_decode(&bad_qs, &dummy_meta, Dtype::F32) {
        Err(Error::InvalidArgument(m)) => assert_eq!(m, "kv_tq4: invalid SoA plane shapes qs=[1, 1, 1, 4] meta=[1, 1, 1, 1] for head_dim=64"),
        other => panic!("expected bad SoA InvalidArgument, got {other:?}"),
    }
    let bad_rank = Array::from_indices(&[0u32; 8], &[1, 8], Device::Cpu)?;
    assert!(matches!(Array::try_kv_tq4_decode(&bad_rank, &dummy_meta, Dtype::F32), Err(Error::InvalidArgument(_))));
    let q_empty = Array::from_slice(&[], &[1, 1, 0, 64], Device::Cpu)?;
    assert!(matches!(
        Array::try_kv_tq4_attention(&q_empty, &dummy_qs, Some(&dummy_meta), &dummy_qs, &dummy_meta, 0.125, 0, 0, false),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::try_fast_tq4_flash_decode(&q_empty, &dummy_qs, Some(&dummy_meta), &dummy_qs, &dummy_meta, 0.125, AttnMask::None, 0, false),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::try_fast_tq4_flash_decode(&q, &dummy_qs, Some(&dummy_meta), &dummy_qs, &dummy_meta, 0.125, AttnMask::Causal { offset: u32::MAX, window: 0 }, 0, false),
        Err(Error::InvalidArgument(_))
    ));
    Ok(())
}

/// Pins `T2FlashPrefillDecoded` (`AttnImpl::Flash`, `fast_attn = false`, `t = 8`) at `0-ULP`
/// GPU == CPU for both `Tq4` and `TqK8V4`, plus `T1FlashPrefillDecoded` (`t = 17`, fast GPU)
/// run-to-run determinism (`docs/FP_CONTRACT_TQ4.md` §5, `docs/FP_CONTRACT_FLASH_KV.md`).
#[test]
fn tq4_t2_flash_prefill_0ulp_and_t1_prefill_determinism() -> Result<()> {
    let mut rng = Rng::new(0x7049);
    let (h, hkv, d, t2_t, t1_t) = (4usize, 2usize, 64usize, 8usize, 17usize);
    let scale = 1.0 / (d as f32).sqrt();
    let q_vals = rand_vec(&mut rng, h * t1_t * d);
    let k_vals = rand_vec(&mut rng, hkv * t1_t * d);
    let v_vals = rand_vec(&mut rng, hkv * t1_t * d);

    for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
        let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: false, ..Default::default() };
        let run = |dev: Device, t: usize, fast: bool| -> Result<Vec<u32>> {
            let q = Array::from_slice(&q_vals[..h * t * d], &[1, h, t, d], dev)?.try_astype(Dtype::BF16)?;
            let k = Array::from_slice(&k_vals[..hkv * t * d], &[1, hkv, t, d], dev)?.try_astype(Dtype::BF16)?;
            let v = Array::from_slice(&v_vals[..hkv * t * d], &[1, hkv, t, d], dev)?.try_astype(Dtype::BF16)?;
            let cache = KvCache::new(3, cfg);
            let (out, _) = cache.attend_window_mode(1, &q, &k, &v, scale, 0, AttnImpl::Flash, fast)?;
            out.to_bits()
        };
        let t2_cpu = run(Device::Cpu, t2_t, false)?;
        let t2_gpu = run(Device::Gpu, t2_t, false)?;
        assert_eq!(t2_gpu, t2_cpu, "{qmode:?} T2FlashPrefillDecoded (t={t2_t}) GPU != CPU");

        let t1_a = run(Device::Gpu, t1_t, true)?;
        let t1_b = run(Device::Gpu, t1_t, true)?;
        assert_eq!(t1_a, t1_b, "{qmode:?} T1FlashPrefillDecoded (t={t1_t}) non-deterministic");
    }
    Ok(())
}

/// Chunked TQ4 forward rollback under `fault::fail_after` keeps `poisoned == false` and 0-ULP retry.
#[test]
fn tq4_checkpoint_rollback_under_alloc_fault() -> Result<()> {
    let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let m = tiny_gqa_model(3, 64, Device::Gpu);
    let cfg = KvCacheConfig { quant: Some(KvQuant::Tq4), prefill_chunk: Some(4), tq4_protect_boundaries: true, ..Default::default() };
    let pre = [1u32, 2, 3, 4, 5, 6];
    let good = [7u32, 8, 9, 10, 11, 12, 13, 14];
    let mut ref_c = m.new_cache_with(cfg)?;
    let _ = m.forward(&pre, &mut ref_c, true)?;
    let want = m.forward(&good, &mut ref_c, false)?.to_bits()?;

    let mut c = m.new_cache_with(cfg)?;
    let _ = m.forward(&pre, &mut c, true)?;
    crate::eval(&c.arrays())?;
    fault::fail_after(2);
    let r = m.forward(&good, &mut c, false);
    fault::clear();
    assert!(r.is_err());
    assert!(!c.poisoned, "TQ4 chunk rollback must not poison cache");
    assert_eq!(c.len(), pre.len());
    let retry = m.forward(&good, &mut c, false)?.to_bits()?;
    assert_eq!(retry, want, "TQ4 retry after rollback diverged");
    Ok(())
}

/// Parent-layout protected `Tq4`/`TqK8V4` saves (unchanged v2 wire format & fingerprint) restore
/// cleanly via legacy-boundary recognition + prefill rebuild for both Nanbeige (`(0, L-1)` ->
/// `(0, 2L-1)`) and Nemotron-H (stack endpoints `(0, N-1)` -> attention endpoints), support
/// subsequent appends matching a fresh cache `0-ULP`, and still reject genuinely corrupt files.
#[test]
fn legacy_tq4_boundary_restore_rebuilds_and_appends_for_nanbeige_and_nemotron_h() -> Result<()> {
    let pre = [2u32, 5, 7, 11];
    let cont = [13u32, 17];

    // 1. Looped Nanbeige (3 physical layers x 2 loops = 6 logical layers, hd = 64):
    //    parent boundary (0, 2) -> fixed boundary (0, 5).
    let mut nb = tiny_gqa_model(3, 64, Device::Cpu);
    nb.nanbeige = Some(crate::nanbeige::NanbeigeLoop::new(3, 2, false)?);
    nb.config.num_layers = 6;
    assert_eq!(nb.tq4_boundary(), Some((0, 5)));
    assert_eq!(nb.legacy_tq4_boundary(), Some((0, 2)));

    // 2. Nemotron-H `FAF` (FFN, Attention hd=64, FFN): parent (0, 2) -> fixed (1, 1).
    let nh = {
        let mut base = tiny_gqa_model(0, 64, Device::Cpu);
        let (v, d, h, hkv, hd, f) = (base.config.vocab_size, base.config.hidden_size, base.config.num_heads, base.config.num_kv_heads, 64, base.config.intermediate_size);
        let mut r = Rng::new(0x7051);
        let mut mk_lin = |o: usize, k: usize| -> crate::nn::Linear {
            let s = 1.0 / (k as f32).sqrt();
            let vals: Vec<f32> = (0..o * k).map(|_| r.uniform(-s, s)).collect();
            crate::nn::Linear::Dense { w: Array::from_slice(&vals, &[o, k], Device::Cpu).unwrap(), bias: None }
        };
        let norm = crate::nn::RmsNorm::new(Array::from_slice(&vec![1.0f32; d], &[d], Device::Cpu).unwrap(), 1e-6);
        base.embed = crate::nn::Embedding::device(mk_lin(v, d), true);
        base.norm = norm.clone();
        base.f32_residual = true;
        let attn = crate::nn::Attention {
            qkv: crate::nn::Projections::new(vec![mk_lin(h * hd, d), mk_lin(hkv * hd, d), mk_lin(hkv * hd, d)])?,
            o: mk_lin(d, h * hd),
            q_norm: None,
            k_norm: None,
            output_gate: false,
        };
        let nh_layers = vec![
            crate::nemotron_h::NhBlock { norm: norm.clone(), mixer: crate::nemotron_h::NhMixer::Mlp { up: mk_lin(f, d), down: mk_lin(d, f) } },
            crate::nemotron_h::NhBlock { norm: norm.clone(), mixer: crate::nemotron_h::NhMixer::Attention(attn) },
            crate::nemotron_h::NhBlock { norm, mixer: crate::nemotron_h::NhMixer::Mlp { up: mk_lin(f, d), down: mk_lin(d, f) } },
        ];
        base.config.num_layers = 3;
        base.nemotron_h = Some(Box::new(crate::nemotron_h::NemotronHExtra {
            config: crate::nemotron_h::NemotronHConfig {
                mamba: None, lfm2: None,
                kinds: vec![crate::nemotron_h::NhKind::Mlp, crate::nemotron_h::NhKind::Attention, crate::nemotron_h::NhKind::Mlp],
                ff: vec![f, 0, f], num_experts: 0, num_experts_per_tok: 0, norm_topk_prob: false, routed_scale: 1.0,
            },
            layers: nh_layers,
        }));
        base
    };
    assert_eq!(nh.tq4_boundary(), Some((1, 1)));
    assert_eq!(nh.legacy_tq4_boundary(), Some((0, 2)));

    for (tag, m, legacy_b, new_b, check_new_q8, check_new_tq4) in [
        ("nanbeige", &nb, (0, 2), (0, 5), 5usize, Some(2usize)),
        ("nemotron_h", &nh, (0, 2), (1, 1), 1usize, None),
    ] {
        for qmode in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let cfg = KvCacheConfig { quant: Some(qmode), tq4_protect_boundaries: true, ..Default::default() };
            let fp = model_fingerprint(m, &cfg, tag)?;

            // Build parent-layout state and serialize with the unchanged v2 wire format & fingerprint.
            let mut old_c = m.new_cache_with(cfg)?;
            old_c.set_tq4_boundary_for_test(legacy_b);
            let _ = m.forward(&pre, &mut old_c, true)?;
            assert!(old_c.planes(check_new_q8).unwrap().1.as_tq4().is_some(), "{tag} {qmode:?}: old layout must have TQ4 V at {check_new_q8}");
            let (legacy_buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &old_c, None)?;

            // Restore succeeds and rebuilds into the corrected boundary layout.
            let (mut restored, _) = decode_state(legacy_buf.as_slice(), &fp, m, cfg, None)?;
            assert_eq!(restored.tokens, pre);
            assert_eq!(restored.cache.len(), pre.len());
            assert_eq!(restored.cache.tq4_boundary(), new_b);
            assert!(restored.cache.stores(check_new_q8).is_some(), "{tag} {qmode:?}: rebuilt layer {check_new_q8} must be Single(Q8)");
            if let Some(mid) = check_new_tq4 {
                assert!(restored.cache.planes(mid).unwrap().1.as_tq4().is_some(), "{tag} {qmode:?}: rebuilt layer {mid} must be TQ4 V");
            }

            // Subsequent append matches a fresh corrected-boundary cache bit-for-bit.
            let mut fresh = m.new_cache_with(cfg)?;
            let _ = m.forward(&pre, &mut fresh, true)?;
            let want = m.forward(&cont, &mut fresh, true)?.to_bits()?;
            let got = m.forward(&cont, &mut restored.cache, true)?.to_bits()?;
            assert_eq!(got, want, "{tag} {qmode:?}: append after legacy restore diverged");

            // Corrupt files (neither new nor legacy boundary valid) MUST still be rejected.
            if let Some(mid) = check_new_tq4 {
                let mut mixed = old_c;
                mixed.layers[check_new_q8] = mixed.layers[0].clone(); // Q8 on both legacy (2) and new (5): invalid in both
                let (bad_buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &mixed, None)?;
                assert!(matches!(decode_state(bad_buf.as_slice(), &fp, m, cfg, None), Err(Error::Format(_))), "{tag} {qmode:?} layer {mid} mixed-boundary corrupt check");
            } else {
                let mut unq = m.new_cache_with(KvCacheConfig::default())?;
                let _ = m.forward(&pre, &mut unq, true)?;
                let mut corrupt = old_c;
                corrupt.layers[check_new_q8] = unq.layers[check_new_q8].clone(); // Single(F32) in v2: invalid in both (1,1) and (0,2)
                let (bad_buf, _) = encode_state(Vec::new(), "slot", &fp, &pre, &corrupt, None)?;
                assert!(matches!(decode_state(bad_buf.as_slice(), &fp, m, cfg, None), Err(Error::Format(_))), "{tag} {qmode:?} unquantized v2 corrupt check");
            }
        }
    }
    Ok(())
}
