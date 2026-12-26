//! Explicit KV-cache capacity shrinking (`docs/COMPACTION.md` milestones 1–3):
//! pure bit movement of stored rows `0 .. keep` via existing `take_rows` bit-carrier ops
//! (`b16`/`b32`), returning freed pre-shrink buffers straight to Metal (bypassing `POOL`).

use super::KvCache;
use crate::array::Array;
use crate::{Device, Error, Result};
use std::sync::Arc;

fn store_buf_bytes(a: &Array) -> usize {
    a.storage()
        .map_or_else(|| crate::alloc::bucket(a.size().saturating_mul(a.dtype().size())), |s| s.buffer().len())
}

/// Drop `arr`, bypassing `POOL` if this call drops the final reference to its `Storage`.
/// Returns the Metal buffer bytes actually returned to Metal (`0` if another reference still holds it).
fn drop_bypassing_pool(arr: Array) -> usize {
    let storage = arr.storage();
    drop(arr);
    let Some(s) = storage else { return 0 };
    if Arc::strong_count(&s) == 1 {
        let bytes = s.buffer().len();
        s.bypass_pool();
        drop(s);
        bytes
    } else {
        0
    }
}

struct BypassArray(Option<Array>);

impl Drop for BypassArray {
    fn drop(&mut self) {
        if let Some(a) = self.0.take() {
            drop_bypassing_pool(a);
        }
    }
}

fn build_gather_indices(hkv: usize, cap: usize, keep: usize, dev: Device) -> Result<Array> {
    let total = hkv
        .checked_mul(keep)
        .ok_or_else(|| Error::Unsupported("KV shrink gather index count overflow".into()))?;
    let max_idx = hkv
        .checked_mul(cap)
        .ok_or_else(|| Error::Unsupported("KV shrink gather table rows overflow".into()))?;
    if u32::try_from(max_idx).is_err() {
        return Err(Error::Unsupported("KV shrink row index exceeds u32::MAX".into()));
    }
    let mut raw = Vec::with_capacity(total);
    for h in 0..hkv {
        let base = h * cap;
        for r in 0..keep {
            raw.push((base + r) as u32);
        }
    }
    Array::from_indices(&raw, &[total], dev)
}

impl KvCache {
    /// Shrink every standard attention layer's K and V stores (`KvCache::layers`) to the minimum
    /// live row count (`len` in full mode, `min(len, S + R)` in window mode), returning net Metal
    /// bytes released.
    ///
    /// Pure bit movement of stored rows `0 .. keep` (`docs/fp-contract/kvcache.md`): every later
    /// forward produces the exact same bits as on the unshrunk cache. Freed pre-shrink buffers
    /// bypass `POOL` so released bytes leave the process immediately.
    ///
    /// Scope: shrinks only per-attention-layer K/V stores (`KvCache::layers`); MLA latent caches
    /// (`mla_kv`) return [`Error::Unsupported`], while linear-attention states, Qwen4 QSA/MTP
    /// stores, and Inkling2 conv stores are constant- or self-sized and untouched. Clears the
    /// [`KvCache::reserve`] hint when `config().rows_at(reserve)` exceeds `keep`.
    pub fn shrink_to_fit(&mut self) -> Result<usize> {
        self.shrink_to(0)
    }

    /// Shrink every standard attention layer's K and V stores (`KvCache::layers`) to at most
    /// `rows` rows (clamped up to the minimum live row count so no live row is ever dropped, and
    /// down to each layer's current capacity), returning net Metal bytes released.
    ///
    /// Scope: shrinks only per-attention-layer K/V stores (`KvCache::layers`); MLA latent caches
    /// (`mla_kv`) return [`Error::Unsupported`], while linear-attention states, Qwen4 QSA/MTP
    /// stores, and Inkling2 conv stores are constant- or self-sized and untouched. Clears the
    /// [`KvCache::reserve`] hint when `config().rows_at(reserve) > want` (`want = max(rows, keep)`).
    ///
    /// Evaluates and commits one layer at a time so peak memory adds only one layer's shrunk pair
    /// plus the shared gather index buffer (`kvcache::shrink_peak_bytes`). If an allocation fails
    /// part-way, already-committed layers keep their shrunk stores and remaining layers keep their
    /// original stores (`capacity()` reports the largest layer).
    pub fn shrink_to(&mut self, rows: usize) -> Result<usize> {
        if self.deepseek41.is_some() { return Err(Error::Unsupported("deepseek41: KV shrink unsupported".into())); }
        if self.poisoned {
            return Err(Error::Unsupported(
                "this KV cache was left inconsistent by a failed forward whose rollback also failed: start a new cache".into(),
            ));
        }
        if self.config.quant.is_some_and(|q| q.is_tq4() || q.is_sealed()) {
            return Err(Error::Unsupported("kv_tq4: shrink_to is not supported in Slice 1".into()));
        }
        if self.mla_kv.iter().any(Option::is_some) {
            return Err(Error::Unsupported(
                "KV shrink: MLA latent KV cache (mla_kv) is not shrunk; shrink applies only to standard K/V stores in KvCache::layers".into(),
            ));
        }
        let live = self.len.saturating_sub(self.trunk_len);
        let want = rows.saturating_sub(self.trunk_len).max(live);
        self.invalidate_logical_views();
        let mut released: usize = 0;
        let mut cached_idx: Option<((usize, usize, usize, Device), BypassArray)> = None;

        for i in 0..self.layers.len() {
            let want = want.min(self.layer_max_rows(i));
            let Some((k_plane, v_plane)) = &self.layers[i] else { continue };
            let (Some(k_ref), Some(v_ref)) = (k_plane.as_single(), v_plane.as_single()) else {
                return Err(Error::Unsupported("kv_tq4: shrink_to is not supported in Slice 1".into()));
            };
            let (ks, vs) = (k_ref.shape(), v_ref.shape());
            if ks.len() != 4 || vs.len() != 4 {
                return Err(Error::Internal(format!(
                    "KV layer {i} unexpected store shapes {ks:?} / {vs:?}"
                )));
            }
            let (hkv_k, cap_k, ek) = (ks[1], ks[2], ks[3]);
            let (hkv_v, cap_v, ev) = (vs[1], vs[2], vs[3]);
            if cap_k <= want && cap_v <= want {
                continue;
            }
            if want == 0 {
                if let Some((super::KvPlane::Single(old_k), super::KvPlane::Single(old_v))) = self.layers[i].take() {
                    released += drop_bypassing_pool(old_k) + drop_bypassing_pool(old_v);
                }
                continue;
            }

            let keep_k = want.min(cap_k);
            let keep_v = want.min(cap_v);
            let dev_k = k_ref.device();
            let dev_v = v_ref.device();

            let key_k = (hkv_k, cap_k, keep_k, dev_k);
            if cached_idx.as_ref().is_none_or(|(k, _)| *k != key_k) {
                drop(cached_idx.take());
                cached_idx = Some((key_k, BypassArray(Some(build_gather_indices(hkv_k, cap_k, keep_k, dev_k)?))));
            }
            let idx_k = match cached_idx.as_ref().and_then(|(_, b)| b.0.as_ref()) {
                Some(a) => a,
                None => return Err(Error::Internal("missing gather index buffer".into())),
            };

            let new_k = if keep_k < cap_k {
                k_ref
                    .try_reshape(&[hkv_k * cap_k, ek])?
                    .try_take_rows(idx_k)?
                    .try_reshape(&[1, hkv_k, keep_k, ek])?
            } else {
                k_ref.clone()
            };

            let extra_idx_v = if keep_v < cap_v && (hkv_v, cap_v, keep_v, dev_v) != key_k {
                BypassArray(Some(build_gather_indices(hkv_v, cap_v, keep_v, dev_v)?))
            } else {
                BypassArray(None)
            };
            let new_v = if keep_v < cap_v {
                let idx_v = extra_idx_v.0.as_ref().unwrap_or(idx_k);
                v_ref
                    .try_reshape(&[hkv_v * cap_v, ev])?
                    .try_take_rows(idx_v)?
                    .try_reshape(&[1, hkv_v, keep_v, ev])?
            } else {
                v_ref.clone()
            };

            // Evaluate before replacing so an allocation failure leaves layer `i` untouched.
            crate::eval(&[&new_k, &new_v])?;
            drop(extra_idx_v);

            let new_k_bytes = if keep_k < cap_k { store_buf_bytes(&new_k) } else { 0 };
            let new_v_bytes = if keep_v < cap_v { store_buf_bytes(&new_v) } else { 0 };
            if let Some((super::KvPlane::Single(old_k), super::KvPlane::Single(old_v))) = self.layers[i].replace((super::KvPlane::Single(new_k), super::KvPlane::Single(new_v))) {
                if keep_k < cap_k {
                    let freed_k = drop_bypassing_pool(old_k);
                    released += freed_k.saturating_sub(new_k_bytes);
                }
                if keep_v < cap_v {
                    let freed_v = drop_bypassing_pool(old_v);
                    released += freed_v.saturating_sub(new_v_bytes);
                }
            }
        }

        drop(cached_idx);
        let reserve_rows = if self.shared_trunk.is_some() {
            self.config.rows_at(self.reserve.saturating_sub(self.trunk_len))
        } else {
            self.config.rows_at(self.reserve)
        };
        if self.reserve > 0 && reserve_rows > want {
            self.reserve = 0;
        }
        Ok(released)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alloc::fault;
    use crate::nn::{Config, LlamaModel, Weights};
    use reference::dtype::Dtype;
    use reference::rng::Rng;

    #[test]
    fn swa_ring_state_roundtrips_wrapped_and_legacy_flat_rows() -> Result<()> {
        use crate::kvcache::{KvCacheConfig, KvPlane, LayerLayout, persist::{StateReader, StateWriter}, swa_ring_rows};

        let (len, ring, window) = (2203, 1088, 4);
        assert_eq!(swa_ring_rows(window, None), ring);
        assert_eq!(swa_ring_rows(2048, Some(2049)), 4160);
        for dtype in [Dtype::F16, Dtype::BF16] {
            let cfg = KvCacheConfig { store_dtype: Some(dtype), ..Default::default() };
            let device = Device::Cpu;
            let mut flat = KvCache::new(1, cfg);
            let mut wrapped = KvCache::new(1, cfg);
            wrapped.layer_layouts[0] = LayerLayout::SwaRing { window: window as u32, ring: ring as u32 };
            let keys: Vec<_> = (0..len).map(|j| (j % 251) as f32).collect();
            let vals: Vec<_> = (0..len).map(|j| (j % 127) as f32).collect();
            let k = Array::from_slice(&keys, &[1, 1, len, 1], device)?;
            let v = Array::from_slice(&vals, &[1, 1, len, 1], device)?;
            flat.layers[0] = Some((KvPlane::Single(k.try_astype(dtype)?), KvPlane::Single(v.try_astype(dtype)?)));
            flat.len = len;
            let mut writer = StateWriter::new(Vec::new());
            flat.write_state(&mut writer)?;
            let mut reader = StateReader::new(std::io::Cursor::new(writer.finish()?.0));
            wrapped.read_state(&mut reader, device)?;
            reader.finish()?;
            let mut writer = StateWriter::new(Vec::new());
            wrapped.write_state(&mut writer)?;
            let mut reader = StateReader::new(std::io::Cursor::new(writer.finish()?.0));
            wrapped.read_state(&mut reader, device)?;
            reader.finish()?;
            let (got_k, got_v) = wrapped.stores(0).ok_or_else(|| Error::Internal("missing restored SWA test stores".into()))?;
            assert_eq!(got_k.shape()[2], ring);
            assert_eq!(wrapped.layer_rows(0, got_k, len - ring, len)?.to_bits()?, k.try_astype(dtype)?.try_slice(2, len - ring, len)?.to_bits()?);
            assert_eq!(wrapped.layer_rows(0, got_v, len - ring, len)?.to_bits()?, v.try_astype(dtype)?.try_slice(2, len - ring, len)?.to_bits()?);
        }
        Ok(())
    }

    #[test]
    fn swa_ring_refuses_oversize_calls_and_malformed_saved_planes() -> Result<()> {
        use crate::kvcache::{LayerLayout, persist::{StateReader, StateWriter}};

        let mut cache = KvCache::new(1, Default::default());
        cache.layer_layouts[0] = LayerLayout::SwaRing { window: 4, ring: 8 };
        let new = Array::from_slice(&[0.0; 6], &[1, 1, 6, 1], Device::Cpu)?;
        assert!(matches!(cache.append_kv_raw(0, &new, &new), Err(Error::InvalidArgument(msg))
            if msg == "SWA ring of 8 rows cannot serve 6 query rows with window 4"));

        let oversized = Array::from_slice(&[0.0; 9], &[1, 1, 9, 1], Device::Cpu)?;
        for (tag, ring, msg) in [
            (0, 8, "KV state: missing SWA ring plane"),
            (2, 9, "KV state: incompatible SWA ring geometry or cursor"),
            (2, 8, "KV state: SWA store has excess physical rows"),
        ] {
            let mut writer = StateWriter::new(Vec::new());
            writer.usize(5)?;
            writer.usize(1)?;
            writer.u8(tag)?;
            if tag == 2 {
                writer.usize(ring)?;
                writer.usize(5)?;
                writer.array(Some(&oversized), Some((2, 5)))?;
            }
            let mut reader = StateReader::new(std::io::Cursor::new(writer.finish()?.0));
            assert!(matches!(cache.read_state(&mut reader, Device::Cpu), Err(Error::Format(actual)) if actual == msg));
            assert_eq!(cache.len(), 0);
        }
        Ok(())
    }

    fn tiny_model(layers: usize, dev: Device) -> LlamaModel {
        let (v, d, h, hkv, hd, f) = (48, 32, 4, 2, 64, 64);
        let mut r = Rng::new(71);
        let mut w = std::collections::HashMap::new();
        let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
            let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
            w.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
        };
        add("model.embed_tokens.weight".into(), &[v, d], 1.0, 0.0);
        for i in 0..layers {
            let p = format!("model.layers.{i}");
            for (n, o, k) in [
                ("q_proj", h * hd, d),
                ("k_proj", hkv * hd, d),
                ("v_proj", hkv * hd, d),
                ("o_proj", d, h * hd),
            ] {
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

    /// `docs/COMPACTION.md` ("Rollback and failure"): an allocation failure part-way through
    /// `shrink_to_fit` leaves already-committed layers shrunk and remaining layers at their old
    /// capacity, `capacity()` reports the largest layer, the cache is NOT poisoned, subsequent
    /// forwards match an unshrunk reference 0-ULP, and a retry finishes shrinking the rest.
    #[test]
    fn partial_allocation_failure_leaves_cache_consistent_and_reports_max_capacity() {
        let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        let m = tiny_model(3, Device::Gpu);
        let prompt: Vec<u32> = (0..260u32).map(|i| (i * 13 + 5) % 48).collect();
        let next_chunk = [3u32, 11, 27, 41];

        let mut reference = m.new_cache();
        m.forward(&prompt, &mut reference, true).unwrap().eval().unwrap();
        let want_chunk = m.forward(&next_chunk, &mut reference, false).unwrap().to_bits().unwrap();
        let want_step = m.forward(&[19], &mut reference, true).unwrap().to_bits().unwrap();

        let mut cache = m.new_cache();
        m.forward(&prompt, &mut cache, true).unwrap().eval().unwrap();
        assert_eq!(cache.capacity(), 512);

        // Allow 3 allocations: shared gather index buffer + layer 0 new_k + layer 0 new_v.
        // Layer 1 new_k fails deterministically after layer 0 has committed.
        fault::fail_after(3);
        let err = cache.shrink_to_fit().unwrap_err();
        fault::clear();
        assert!(format!("{err}").contains("injected allocation failure"), "unexpected err: {err}");

        assert_eq!(cache.stores(0).unwrap().0.shape()[2], 260, "layer 0 committed shrunk store");
        assert_eq!(cache.stores(1).unwrap().0.shape()[2], 512, "layer 1 kept old store");
        assert_eq!(cache.stores(2).unwrap().0.shape()[2], 512, "layer 2 kept old store");
        assert_eq!(cache.capacity(), 512, "capacity() must report max layer capacity after partial shrink");
        assert_eq!(cache.len(), 260);
        assert!(!cache.poisoned, "partial shrink must not poison the cache");

        // Forward on the mixed-capacity cache is 0-ULP identical to unshrunk reference
        let got_chunk = m.forward(&next_chunk, &mut cache, false).unwrap().to_bits().unwrap();
        assert_eq!(got_chunk, want_chunk, "mixed-capacity cache diverged on chunk");
        let got_step = m.forward(&[19], &mut cache, true).unwrap().to_bits().unwrap();
        assert_eq!(got_step, want_step, "mixed-capacity cache diverged on decode");

        // Retrying shrink_to_fit now shrinks every remaining layer cleanly
        let released = cache.shrink_to_fit().unwrap();
        assert!(released > 0);
        assert_eq!(cache.capacity(), cache.len());
        for l in 0..3 {
            assert_eq!(cache.stores(l).unwrap().0.shape()[2], cache.len());
        }
    }

    #[test]
    fn poisoned_cache_refuses_shrink() {
        let mut cache = KvCache::new(1, Default::default());
        cache.poisoned = true;
        let err = cache.shrink_to_fit().unwrap_err();
        assert!(format!("{err}").contains("poisoned") || format!("{err}").contains("inconsistent"), "{err}");
    }

    #[test]
    fn mla_latent_cache_refuses_shrink_fail_closed_without_mutation() {
        let _g = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
        const EXPECTED_MSG: &str = "KV shrink: MLA latent KV cache (mla_kv) is not shrunk; shrink applies only to standard K/V stores in KvCache::layers";
        let mut cache = KvCache::new_mla_cache(2, Default::default());
        let z0_vals: Vec<f32> = (0..5 * 16).map(|i| (i as f32) * 0.125 - 3.0).collect();
        let z1_vals: Vec<f32> = (0..5 * 16).map(|i| (i as f32) * -0.25 + 1.5).collect();
        let z0 = Array::from_slice(&z0_vals, &[1, 1, 5, 16], Device::Cpu).unwrap();
        let z1 = Array::from_slice(&z1_vals, &[1, 1, 5, 16], Device::Cpu).unwrap();
        let (_act0, up0) = cache.mla_append(0, &z0).unwrap();
        let (_act1, up1) = cache.mla_append(1, &z1).unwrap();
        cache.commit_mla(vec![Some(up0), Some(up1)], 5).unwrap();
        cache.reserve(1024);

        let cap_before = cache.capacity();
        assert_eq!(cap_before, 256);
        assert_eq!(cache.len(), 5);
        let store0_shape = cache.mla_store(0).unwrap().shape().to_vec();
        let store0_bits = cache.mla_store(0).unwrap().to_bits().unwrap();
        let store1_bits = cache.mla_store(1).unwrap().to_bits().unwrap();

        let err_fit = cache.shrink_to_fit().unwrap_err();
        assert!(
            matches!(&err_fit, Error::Unsupported(msg) if msg == EXPECTED_MSG),
            "unexpected shrink_to_fit error: {err_fit:?}"
        );
        assert_eq!(cache.capacity(), cap_before);
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.reserve_hint(), 1024);
        assert_eq!(cache.mla_store(0).unwrap().shape(), store0_shape.as_slice());
        assert_eq!(cache.mla_store(0).unwrap().to_bits().unwrap(), store0_bits);
        assert_eq!(cache.mla_store(1).unwrap().to_bits().unwrap(), store1_bits);

        let err_to = cache.shrink_to(16).unwrap_err();
        assert!(
            matches!(&err_to, Error::Unsupported(msg) if msg == EXPECTED_MSG),
            "unexpected shrink_to error: {err_to:?}"
        );
        assert_eq!(cache.capacity(), cap_before);
        assert_eq!(cache.len(), 5);
        assert_eq!(cache.reserve_hint(), 1024);
        assert_eq!(cache.mla_store(0).unwrap().shape(), store0_shape.as_slice());
        assert_eq!(cache.mla_store(0).unwrap().to_bits().unwrap(), store0_bits);
        assert_eq!(cache.mla_store(1).unwrap().to_bits().unwrap(), store1_bits);
    }
}
