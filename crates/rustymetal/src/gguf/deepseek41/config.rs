use super::super::{
    ArrayValue, Gguf, Value,
    config::{ModelConfig, md_err},
};
use crate::deepseek41::config::{Candidate, Schedule, Topology};
use crate::{Error, Result};

pub(super) struct Meta<'a>(pub &'a Gguf);

impl Meta<'_> {
    pub fn value(&self, key: &str) -> Option<&Value> {
        self.0.get(&format!("deepseek41.{key}"))
    }

    pub fn usize(&self, key: &str) -> Result<Option<usize>> {
        self.0.usize_key(&format!("deepseek41.{key}"))
    }

    pub fn positive(&self, key: &str) -> Result<usize> {
        self.usize(key)?
            .filter(|&n| n != 0)
            .ok_or_else(|| md_err(format!("deepseek41.{key} must be positive")))
    }

    pub fn int_array(&self, key: &str) -> Result<Vec<u64>> {
        match self.value(key).and_then(Value::as_array) {
            Some(ArrayValue::U32(v)) => Ok(v.iter().map(|&x| u64::from(x)).collect()),
            Some(ArrayValue::U64(v)) => Ok(v.clone()),
            _ => Err(md_err(format!(
                "deepseek41.{key} must be an array of unsigned integers"
            ))),
        }
    }

    fn limit(&self, key: &str, n: usize) -> Result<Option<Vec<f32>>> {
        let Some(value) = self.value(key) else { return Ok(None) };
        let array = value.as_array().and_then(ArrayValue::as_f32s);
        let values = array
            .map(<[f32]>::to_vec)
            .or_else(|| value.as_f64().map(|x| vec![x as f32; n]));
        values
            .filter(|v| v.len() == n && v.iter().all(|x| x.is_finite()))
            .map(Some)
            .ok_or_else(|| md_err(format!("deepseek41.{key} must contain {n} finite limits")))
    }

    pub fn topology(&self, model: &ModelConfig) -> Result<Topology> {
        let c = &model.config;
        let n = c.num_layers;
        if !(c.rms_norm_eps > 0.0 && c.rms_norm_eps.is_finite()) {
            return Err(md_err("deepseek41 invalid RMSNorm epsilon"));
        }
        if let Some(context) = model.context_length.filter(|&len| len > 1 << 24) {
            return Err(Error::InvalidArgument(format!(
                "deepseek41: context {context} > 16777216"
            )));
        }
        if let Some(moe) = &c.moe {
            let route = &moe.v3_routing;
            let groups = route.n_group;
            if !route.routed_scaling_factor.is_finite()
                || !moe.num_experts.is_multiple_of(groups)
                || route.topk_group > groups
                || moe.num_experts_per_tok > route.topk_group * (moe.num_experts / groups)
            {
                return Err(md_err("deepseek41 invalid expert routing geometry"));
            }
        }
        let hc = self.usize("hyper_connection.count")?.unwrap_or(0);
        if !(1..=16).contains(&hc) {
            return Err(Error::Format(format!(
                "deepseek41: invalid hc_mult={hc} (expected 1..=16)"
            )));
        }
        let hc_iters = self.usize("hyper_connection.sinkhorn_iterations")?.unwrap_or(20);
        if !(1..=64).contains(&hc_iters) {
            return Err(Error::Format(format!(
                "deepseek41: invalid mhc.sinkhorn_iters={hc_iters} (expected 1..=64)"
            )));
        }
        let hc_eps = self.0.f64_key("deepseek41.hyper_connection.epsilon")?.unwrap_or(1e-20) as f32;
        if !(hc_eps > 0.0 && hc_eps.is_finite()) {
            return Err(Error::InvalidArgument(format!(
                "mhc_sinkhorn: non-finite logits or invalid eps ({hc_eps})"
            )));
        }
        if self
            .value("hyper_connection.single_pass")
            .is_some_and(|v| v.as_bool() != Some(true))
        {
            return Err(Error::Unsupported(
                "deepseek41: only single_pass hyper-connections are supported".into(),
            ));
        }
        let rope_dim = self.positive("rope.dimension_count")?;
        let index_dim = self.positive("attention.indexer.key_length")?;
        if !rope_dim.is_multiple_of(2) || rope_dim > c.head_dim.min(index_dim) {
            return Err(md_err("deepseek41 invalid trailing rotary dimension"));
        }
        let compressed_base = self
            .0
            .f64_key("deepseek41.attention.compress_rope_freq_base")?
            .filter(|&x| x.is_finite() && x > 1.0)
            .ok_or_else(|| md_err("deepseek41 invalid compressed RoPE base"))?;
        if !matches!(model.rope_scaling.kind.as_deref(), None | Some("none" | "yarn"))
            || model.rope_scaling.freq_factors
            || model.rope_scaling.scale_linear.is_some_and(|f| f != 1.0)
        {
            return Err(Error::Unsupported(format!(
                "GGUF RoPE scaling {:?}",
                model.rope_scaling
            )));
        }
        let ratios = self.int_array("attention.compress_ratios")?;
        if ratios.len() != n {
            return Err(md_err(
                "deepseek41.attention.compress_ratios must have one entry per layer",
            ));
        }
        for (i, &r) in ratios.iter().enumerate() {
            if r > 2 {
                return Err(Error::Unsupported(format!(
                    "deepseek41: unsupported CSA2 compression ratio {r} on layer {i} (expected 0, 1, or 2)"
                )));
            }
        }
        let kv = self.sources("kv", "attention.kv_source_layers", &ratios)?;
        let index = self.sources("indexer", "attention.indexer.source_layers", &ratios)?;
        for (idx, (&src, &kv)) in index.iter().zip(&kv).enumerate() {
            if src < kv {
                return Err(bad_source("indexer", idx, src as u64));
            }
        }
        let routed = self
            .limit("swiglu_clamp_exp", n)?
            .ok_or_else(|| md_err("missing deepseek41.swiglu_clamp_exp"))?;
        let shared = self.limit("swiglu_clamp_shexp", n)?.unwrap_or_else(|| routed.clone());
        let layers = (0..n)
            .map(|i| Schedule {
                ratio: ratios[i] as usize,
                kv: kv[i],
                index: index[i],
                routed_clamp: routed[i],
                shared_clamp: shared[i],
            })
            .collect();
        let candidate = match self.value("attention.indexer.candidate_source_layer") {
            None | Some(Value::I32(-1)) | Some(Value::I64(-1)) => None,
            Some(v) => {
                let fail = || {
                    md_err(format!(
                        "deepseek41.attention.indexer.candidate_source_layer {} invalid or ratio mismatch",
                        v.as_u64().map_or_else(|| format!("{v:?}"), |s| s.to_string())
                    ))
                };
                let cs = v
                    .as_u64()
                    .and_then(|s| usize::try_from(s).ok())
                    .filter(|&s| s < n)
                    .ok_or_else(fail)?;
                if ratios[cs] == 0
                    || index[cs] != cs
                    || (cs + 1..n).any(|i| ratios[i] != 0 && index[i] == i && ratios[i] != ratios[cs])
                {
                    return Err(fail());
                }
                Some(Candidate {
                    source: cs,
                    block: self.positive("attention.indexer.candidate_block_size")?,
                    top_k: self.positive("attention.indexer.candidate_top_k_blocks")?,
                })
            }
        };
        let index_heads = self.positive("attention.indexer.head_count")?;
        index_heads
            .checked_mul(index_dim)
            .ok_or_else(|| md_err("deepseek41 indexer size overflow"))?;
        let image_id = self
            .usize("ple.image_token_id")?
            .map(u32::try_from)
            .transpose()
            .map_err(|_| md_err("deepseek41 invalid image_token_id"))?;
        Ok(Topology {
            window: self.positive("attention.sliding_window")?,
            rope_dim,
            compressed_base,
            compressed_scaling: c.rope_scaling.clone(),
            index_heads,
            index_dim,
            index_top_k: self.positive("attention.indexer.top_k")?,
            candidate,
            hc,
            hc_iters,
            hc_eps,
            layers,
            image_id,
        })
    }

    fn sources(&self, role: &str, name: &str, ratios: &[u64]) -> Result<Vec<usize>> {
        let source_layers = self.int_array(name)?;
        let mut owners = vec![false; ratios.len()];
        for (idx, src) in source_layers.into_iter().enumerate() {
            let i = usize::try_from(src).map_err(|_| bad_source(role, idx, src))?;
            if ratios.get(i).is_none_or(|&r| r == 0) || owners[i] {
                return Err(bad_source(role, idx, src));
            }
            owners[i] = true;
        }
        let mut last = None;
        ratios
            .iter()
            .enumerate()
            .map(|(idx, &ratio)| {
                if owners[idx] {
                    last = Some(idx);
                }
                if ratio == 0 {
                    return Ok(idx);
                }
                last.filter(|&i| ratios[i] == ratio)
                    .ok_or_else(|| bad_source(role, idx, last.map_or(u64::MAX, |i| i as u64)))
            })
            .collect()
    }
}

fn bad_source(role: &str, idx: usize, src: u64) -> Error {
    md_err(format!(
        "deepseek41.attention.{role}.source_layers[{idx}] = {src} invalid or ratio mismatch"
    ))
}
