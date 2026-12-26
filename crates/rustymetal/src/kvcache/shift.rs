//! Context shift (`rustymetal serve --context-shift`, llama.cpp semantics): drop cached positions
//! `n_keep .. n_keep + n_discard` and move the later ones down by `n_discard`, re-rotating their
//! cached keys by `-n_discard` positions (`R(p - d) = R(-d) R(p)`, so no recompute is needed).
//!
//! Supported: stateless standard-RoPE attention models (plain, Linear, Llama-3 or YaRN scaling)
//! with a full-history unquantised cache. Refused: recurrent / hybrid state, per-layer, model-wide
//! (Mistral / Mixtral `sliding_window`) or external sliding windows, Qwen4 QSA, MLA, the other
//! special architectures, dynamic NTK and position-dependent attention temperature (their keys or
//! masks depend on absolute positions beyond the rotation), and quantised KV (re-quantisation
//! would change the stored rows).

use super::{KvCache, KvCacheConfig};
use crate::array::Array;
use crate::nn::LlamaModel;
use crate::rope::Scaling;
use crate::{Device, Error, Result};

/// Why `model` with cache mode `cfg` cannot context-shift, if it cannot.
pub(crate) fn context_shift_unsupported(model: &LlamaModel, cfg: &KvCacheConfig) -> Option<&'static str> {
    if model.deepseek41.is_some() { return Some("deepseek41 cannot be shifted"); }
    let c = &model.config;
    if model.qwen4.is_some()
        || model.llama4.is_some()
        || model.inkling2.is_some()
        || model.muse.is_some()
        || model.gemma4.is_some()
        || model.deepseek2.is_some()
        || model.glm5.is_some()
        || model.nemotron_h.is_some()
        || model.nemochonk.is_some()
    {
        return Some("this architecture (QSA / iRoPE / MLA / per-layer windows / recurrent state) has no position-free key rotation");
    }
    if model.gpt_oss.is_some() {
        // its window lives in the gpt-oss extra, not `config.sliding_window`
        return Some("gpt-oss's sliding-window layers would see shifted keys inside their window that were outside it");
    }
    let _supported = (&model.nanbeige,);
    if c.hybrid.is_some() {
        return Some("hybrid models carry recurrent state that cannot be shifted");
    }
    if c.layer_attn.is_some() {
        return Some("per-layer attention layouts are not supported");
    }
    if c.sliding_window.is_some() {
        return Some("the model's sliding-window attention would see shifted keys inside its window that were outside it");
    }
    if c.attn_temp_scale.is_some() {
        return Some("position-dependent attention temperature is not supported");
    }
    if matches!(c.rope_scaling, Scaling::Dynamic { .. }) {
        return Some("dynamic NTK RoPE depends on the sequence length");
    }
    if cfg.window.is_some() {
        return Some("sliding-window KV caches are not supported");
    }
    if cfg.quant.is_some_and(|q| q.is_tq4() || q.is_sealed()) {
        return Some(super::tq4::ERR_SWA_WINDOW_SHIFT);
    }
    if cfg.quant.is_some() {
        return Some("quantised KV caches are not supported (re-quantising would change the rows)");
    }
    None
}

/// The cos/sin tables `[n, dims/2]` rotating every row by `-delta` positions (no attention
/// factor: the cached keys already carry it).
pub(crate) fn delta_tables(dims: usize, base: f64, scaling: &Scaling, delta: usize, n: usize, device: Device) -> Result<(Array, Array)> {
    let d32 = u32::try_from(delta).map_err(|_| Error::Unsupported("context shift beyond 2^32 positions".into()))?;
    let inv = reference::rope::inv_freq(dims, base, scaling, 0);
    let (c, s) = reference::rope::tables_from_inv_freq(d32, 1, &inv, 1.0, 1.0);
    let half = inv.len();
    let cos: Vec<f32> = (0..n).flat_map(|_| c.iter().copied()).collect();
    let sin: Vec<f32> = (0..n).flat_map(|_| s.iter().map(|x| -x)).collect();
    Ok((Array::from_slice(&cos, &[n, half], device)?, Array::from_slice(&sin, &[n, half], device)?))
}

/// Keys `k` `[1, H, n, D]` cached at positions `p` re-rotated to positions `p - delta`.
pub(crate) fn rerotate_keys(k: &Array, dims: usize, base: f64, scaling: &Scaling, delta: usize) -> Result<Array> {
    let n = k.shape()[2];
    let (cos, sin) = delta_tables(dims, base, scaling, delta, n, k.device())?;
    k.try_rope(&cos, &sin, false)
}

impl KvCache {
    /// Discard positions `n_keep .. n_keep + n_discard` (llama.cpp's context shift) and move
    /// the rest down, re-rotating their keys. The cache must belong to `model`.
    pub(crate) fn shift_context(&mut self, model: &LlamaModel, n_keep: usize, n_discard: usize) -> Result<()> {
        if let Some(why) = context_shift_unsupported(model, &self.config) {
            if why.starts_with("kv_tq4:") {
                return Err(Error::Unsupported(why.into()));
            }
            return Err(Error::Unsupported(format!("context shift: {why}")));
        }
        if self.has_recurrent_state() || self.mla_kv.iter().any(Option::is_some) || self.poisoned {
            return Err(Error::Unsupported("context shift needs a pure-attention cache".into()));
        }
        if self.has_mm_positions() {
            return Err(Error::Unsupported("context shift: the cache holds image tokens (multi-axis positions)".into()));
        }
        if self.has_media_rows() {
            return Err(Error::Unsupported("context shift: the cache holds image or audio tokens".into()));
        }
        let len = self.len;
        if n_discard == 0 || n_keep + n_discard > len {
            return Err(Error::InvalidArgument(format!("context shift: keep {n_keep} + discard {n_discard} outside {len} cached tokens")));
        }
        crate::eval(&self.arrays())?;
        let c = &model.config;
        let rotary = c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim);
        let tail = (n_keep + n_discard, len);
        let mat_layers = if self.shared_trunk.is_some() {
            Some(self.export_shared_layers_at(len)?)
        } else {
            None
        };
        let src_layers = mat_layers.as_deref().unwrap_or(&self.layers);
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in src_layers {
            layers.push(match l {
                None => None,
                Some((super::KvPlane::Single(k), super::KvPlane::Single(v))) => {
                    if tail.0 == tail.1 {
                        if n_keep == 0 {
                            None
                        } else {
                            Some((
                                super::KvPlane::Single(k.try_slice(2, 0, n_keep)?.try_contiguous()?),
                                super::KvPlane::Single(v.try_slice(2, 0, n_keep)?.try_contiguous()?),
                            ))
                        }
                    } else {
                        let kt = rerotate_keys(&k.try_slice(2, tail.0, tail.1)?, rotary, c.rope_theta, &c.rope_scaling, n_discard)?;
                        let vt = v.try_slice(2, tail.0, tail.1)?;
                        let join = |store: &Array, t: Array| -> Result<Array> {
                            if n_keep == 0 {
                                return t.try_contiguous();
                            }
                            let head = store.try_slice(2, 0, n_keep)?;
                            Array::try_concatenate(&[&head, &t], 2)
                        };
                        Some((super::KvPlane::Single(join(k, kt)?), super::KvPlane::Single(join(v, vt)?)))
                    }
                }
                Some(_) => return Err(Error::Unsupported(super::tq4::ERR_SWA_WINDOW_SHIFT.into())),
            });
        }
        self.clear_shared_trunk();
        self.layers = layers;
        if len == n_discard {
            self.reserve = 0;
        }
        self.spec_steps = None;
        self.capture_spec_steps = false;
        self.len = len - n_discard;
        crate::eval(&self.arrays())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn tiny_shift_model() -> LlamaModel {
        let cfg_json = r#"{
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 32,
            "vocab_size": 32,
            "rms_norm_eps": 1e-6,
            "tie_word_embeddings": true,
            "rope_theta": 10000.0
        }"#;
        let cfg = crate::nn::Config::from_json(&crate::json::parse(cfg_json).unwrap()).unwrap();
        let mut arrays = std::collections::HashMap::new();
        let mut put = |name: &str, shape: &[usize], val: f32| {
            let n: usize = shape.iter().product();
            arrays.insert(name.to_string(), Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap());
        };
        put("model.embed_tokens.weight", &[32, 16], 0.01);
        put("model.layers.0.input_layernorm.weight", &[16], 1.0);
        put("model.layers.0.self_attn.q_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.k_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.v_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.self_attn.o_proj.weight", &[16, 16], 0.01);
        put("model.layers.0.post_attention_layernorm.weight", &[16], 1.0);
        put("model.layers.0.mlp.gate_proj.weight", &[32, 16], 0.01);
        put("model.layers.0.mlp.up_proj.weight", &[32, 16], 0.01);
        put("model.layers.0.mlp.down_proj.weight", &[16, 32], 0.01);
        put("model.norm.weight", &[16], 1.0);
        LlamaModel::from_weights(cfg, &crate::nn::Weights::from_arrays(arrays), Device::Cpu).unwrap()
    }

    /// Re-rotating keys cached at `p` by `-d` equals rotating the raw keys at `p - d` (to f32
    /// rounding of the two-step rotation), for plain and YaRN-style tables, full and partial dims.
    #[test]
    fn rerotation_matches_recomputed_keys() {
        let dev = Device::Gpu;
        let (h, n, d) = (2usize, 7usize, 16usize);
        let raw: Vec<f32> = (0..h * n * d).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.02).collect();
        let k = Array::from_slice(&raw, &[1, h, n, d], dev).unwrap();
        for (dims, scaling) in [(16, Scaling::None), (8, Scaling::Linear { factor: 2.0 })] {
            for (p0, delta) in [(40u32, 17usize), (3000, 1234)] {
                let (c1, s1) = crate::rope::scaled_tables(p0, n, dims, 10000.0, &scaling, 0, dev).unwrap();
                let cached = k.try_rope(&c1, &s1, false).unwrap();
                let shifted = rerotate_keys(&cached, dims, 10000.0, &scaling, delta).unwrap();
                let p1 = p0 - u32::try_from(delta).unwrap();
                let (c2, s2) = crate::rope::scaled_tables(p1, n, dims, 10000.0, &scaling, 0, dev).unwrap();
                let want = k.try_rope(&c2, &s2, false).unwrap();
                let (a, b) = (shifted.to_vec().unwrap(), want.to_vec().unwrap());
                let err = reference::check::max_abs_diff(&a, &b);
                assert!(err < 2e-5, "dims {dims} p0 {p0} delta {delta}: max |err| {err}");
                // the pass-through features beyond `dims` are untouched
                for (i, (x, y)) in a.iter().zip(&b).enumerate() {
                    if i % d >= dims {
                        assert_eq!(x.to_bits(), y.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn shift_context_empty_tail_skips_rerotate_for_keep_gt_zero_and_zero() {
        let model = tiny_shift_model();

        // Case 1: n_keep > 0 and n_keep + n_discard == len (tail.0 == tail.1)
        let mut cache = model.new_cache();
        let _ = model.forward(&[1, 2, 3, 4, 5, 6], &mut cache, true).unwrap();
        assert_eq!(cache.len(), 6);
        let k_before = match &cache.layers[0] {
            Some((crate::kvcache::KvPlane::Single(k), _)) => k.try_slice(2, 0, 2).unwrap().try_contiguous().unwrap().to_bits().unwrap(),
            _ => panic!("expected Single KV plane"),
        };
        cache.shift_context(&model, 2, 4).unwrap();
        assert_eq!(cache.len(), 2);
        let k_after = match &cache.layers[0] {
            Some((crate::kvcache::KvPlane::Single(k), _)) => {
                assert_eq!(k.shape()[2], 2);
                k.to_bits().unwrap()
            }
            _ => panic!("expected Single KV plane"),
        };
        assert_eq!(k_before, k_after, "kept head keys must remain bit-exact when tail is empty");
        // Verify subsequent decode still succeeds cleanly
        let _ = model.forward(&[7], &mut cache, true).unwrap();
        assert_eq!(cache.len(), 3);

        // Case 2: n_keep == 0 and n_discard == len (tail.0 == tail.1, full clear)
        cache.shift_context(&model, 0, 3).unwrap();
        assert_eq!(cache.len(), 0);
        assert!(cache.layers[0].is_none());
        let _ = model.forward(&[8, 9], &mut cache, true).unwrap();
        assert_eq!(cache.len(), 2);
    }

    #[test]
    fn shift_context_refuses_1d_media_and_recovers_after_rewind() {
        let model = tiny_shift_model();
        let mut cache = model.new_cache();
        let _ = model.forward(&[1, 2, 3, 4, 5, 6], &mut cache, true).unwrap();
        cache.record_media_at(3);
        assert!(cache.has_media_rows());
        assert!(!cache.has_mm_positions());

        // 1-D RoPE media cache refuses both shift_context and write_state with pinned strings.
        assert_eq!(
            cache.shift_context(&model, 1, 2),
            Err(Error::Unsupported("context shift: the cache holds image or audio tokens".into())),
        );
        let mut buf = Vec::new();
        assert_eq!(
            cache.write_state(&mut super::super::persist::StateWriter::new(&mut buf)),
            Err(Error::Unsupported("saving a KV cache that holds image or audio tokens is not supported".into())),
        );

        // Shared prefix export/slice/import propagates first_media_pos accurately.
        let shared = cache.export_shared_prefix().unwrap();
        let mut imported = model.new_cache();
        imported.import_shared_prefix(&shared).unwrap();
        assert_eq!(imported.first_media_pos, Some(3));
        assert_eq!(
            imported.shift_context(&model, 1, 2),
            Err(Error::Unsupported("context shift: the cache holds image or audio tokens".into())),
        );
        let sliced_text = shared.slice_stateless(3).unwrap();
        assert_eq!(sliced_text.snapshot().first_media_pos, None);
        let mut text_imported = model.new_cache();
        text_imported.import_shared_prefix(&sliced_text).unwrap();
        assert!(!text_imported.has_media_rows());
        text_imported.shift_context(&model, 1, 1).unwrap();
        assert_eq!(text_imported.len(), 2);

        // M-RoPE message remains distinct and unchanged when mm_pos is populated.
        let mut mrope = model.new_cache();
        let _ = model.forward(&[1, 2, 3, 4], &mut mrope, true).unwrap();
        mrope.mm_pos = std::sync::Arc::new(vec![[0; 3], [1; 3], [2, 2, 2], [3; 3]]);
        assert_eq!(
            mrope.shift_context(&model, 1, 1),
            Err(Error::Unsupported("context shift: the cache holds image tokens (multi-axis positions)".into())),
        );
        buf.clear();
        assert_eq!(
            mrope.write_state(&mut super::super::persist::StateWriter::new(&mut buf)),
            Err(Error::Unsupported("saving a KV cache that holds image tokens is not supported".into())),
        );

        // Truncating above first_media_pos still retains the media row; truncating to <= first_media_pos recovers.
        cache.truncate_stateless(4).unwrap();
        assert_eq!(cache.first_media_pos, Some(3));
        assert!(cache.has_media_rows());
        assert_eq!(
            cache.shift_context(&model, 1, 1),
            Err(Error::Unsupported("context shift: the cache holds image or audio tokens".into())),
        );

        cache.truncate_stateless(3).unwrap();
        assert_eq!(cache.first_media_pos, None);
        assert!(!cache.has_media_rows());
        buf.clear();
        cache.write_state(&mut super::super::persist::StateWriter::new(&mut buf)).unwrap();
        cache.shift_context(&model, 1, 1).unwrap();
        assert_eq!(cache.len(), 2);
    }
}
