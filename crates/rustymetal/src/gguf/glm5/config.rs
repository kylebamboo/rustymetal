//! Metadata parsing for `Glm5Next` / `GlmMoeDsa` / `GlmLoop` GGUF files.

use super::super::config::md_err;
use super::super::{ArrayValue, Gguf, Value};
use crate::glm5::loop_core::Glm5LoopConfig;
use crate::glm5::model::{Glm5Config, Glm5LayerKind};
use crate::glm5::{GLM5_DEFAULT_INDEX_KPOOL, MHC_DEFAULT_SINKHORN_ITERS};
use crate::{Error, Result};

impl Gguf {
    fn bool_key(&self, key: &str) -> Result<Option<bool>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Bool(b)) => Ok(Some(*b)),
            Some(v) => v
                .as_u64()
                .map(|x| Some(x != 0))
                .ok_or_else(|| md_err(format!("{key} must be a bool or integer, got {}", v.type_name()))),
        }
    }

    fn f32_key(&self, key: &str) -> Result<Option<f32>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => {
                let Some(f) = v.as_f64() else {
                    return Err(md_err(format!("{key} must be a float, got {}", v.type_name())));
                };
                let f = f as f32;
                if !f.is_finite() {
                    return Err(md_err(format!("{key} must be finite, got {f}")));
                }
                Ok(Some(f))
            }
        }
    }

    fn parse_glm5_layer_types(&self, name: &str, num_layers: usize) -> Result<Vec<Glm5LayerKind>> {
        let key = format!("{name}.layer_types");
        if let Some(v) = self.get(&key) {
            let Some(arr) = v.as_array() else {
                return Err(md_err(format!("{key} must be an array")));
            };
            let kinds = match arr {
                ArrayValue::String(ss) => ss
                    .iter()
                    .map(|s| match s.as_str() {
                        "linear_attention" | "kda" => Ok(Glm5LayerKind::Kda),
                        "indexed_attention" | "dsa" | "full_attention" | "deepseek_sparse_attention" => {
                            Ok(Glm5LayerKind::Dsa)
                        }
                        other => Err(md_err(format!("unknown glm5 layer_type {other:?}"))),
                    })
                    .collect::<Result<Vec<_>>>()?,
                ArrayValue::U32(us) => us
                    .iter()
                    .map(|&u| if u == 0 { Glm5LayerKind::Kda } else { Glm5LayerKind::Dsa })
                    .collect(),
                _ => return Err(md_err(format!("{key} must be a string or u32 array"))),
            };
            if kinds.len() != num_layers {
                return Err(md_err(format!(
                    "{key} length {} != block_count {num_layers}",
                    kinds.len()
                )));
            }
            return Ok(kinds);
        }
        if matches!(name, "glm_loop" | "glm_moe_dsa" | "deepseek2") {
            return Ok(vec![Glm5LayerKind::Dsa; num_layers]);
        }
        let interval = self.usize_key(&format!("{name}.full_attention_interval"))?.unwrap_or(4);
        Ok(Glm5Config::default_schedule(num_layers, interval))
    }

    fn parse_glm5_share_groups(&self, name: &str, num_layers: usize) -> Result<Vec<Option<usize>>> {
        let key = format!("{name}.attention.index_share_groups");
        if let Some(v) = self.get(&key) {
            let Some(arr) = v.as_array() else {
                return Err(md_err(format!("{key} must be an array")));
            };
            let groups: Vec<Option<usize>> = match arr {
                ArrayValue::I32(is) => is.iter().map(|&g| usize::try_from(g).ok()).collect(),
                ArrayValue::U32(us) => us.iter().map(|&g| (g != u32::MAX).then_some(g as usize)).collect(),
                _ => return Err(md_err(format!("{key} must be an i32 or u32 array"))),
            };
            if groups.len() != num_layers {
                return Err(md_err(format!("{key} length {} != block_count {num_layers}", groups.len())));
            }
            return Ok(groups);
        }
        let types_key = format!("{name}.attention.indexer_types");
        let alt_key = format!("{name}.indexer_types");
        let Some((src_key, v)) = self
            .get(&types_key)
            .map(|v| (types_key, v))
            .or_else(|| self.get(&alt_key).map(|v| (alt_key, v)))
        else {
            return Ok(vec![None; num_layers]);
        };
        let Some(ArrayValue::String(ss)) = v.as_array() else {
            return Err(md_err(format!("{src_key} must be a string array")));
        };
        if ss.len() != num_layers {
            return Err(md_err(format!("{src_key} length {} != block_count {num_layers}", ss.len())));
        }
        let mut groups = Vec::with_capacity(num_layers);
        let mut next_gid = 0usize;
        let mut cur_gid: Option<usize> = None;
        for (i, s) in ss.iter().enumerate() {
            match s.as_str() {
                "full" => {
                    let gid = next_gid;
                    next_gid += 1;
                    cur_gid = Some(gid);
                    groups.push(Some(gid));
                }
                "shared" => {
                    let Some(gid) = cur_gid else {
                        return Err(Error::InvalidArgument(format!(
                            "{src_key}[{i}]: \"shared\" layer before any \"full\" producer"
                        )));
                    };
                    groups.push(Some(gid));
                }
                "none" | "" | "dense" => groups.push(None),
                other => return Err(md_err(format!("unknown glm5 indexer_type {other:?}"))),
            }
        }
        Ok(groups)
    }

    /// Per-layer flags marking blocks explicitly declared dense (`"none" | "" | "dense"`) in
    /// `{name}.attention.indexer_types` / `{name}.indexer_types` (never inferred from `-1` entries
    /// in `index_share_groups`).
    pub(super) fn explicit_dense_indexer_blocks(&self, name: &str, num_layers: usize) -> Result<Vec<bool>> {
        let types_key = format!("{name}.attention.indexer_types");
        let alt_key = format!("{name}.indexer_types");
        let Some((src_key, v)) = self
            .get(&types_key)
            .map(|v| (types_key, v))
            .or_else(|| self.get(&alt_key).map(|v| (alt_key, v)))
        else {
            return Ok(vec![false; num_layers]);
        };
        let Some(ArrayValue::String(ss)) = v.as_array() else {
            return Err(md_err(format!("{src_key} must be a string array")));
        };
        if ss.len() != num_layers {
            return Err(md_err(format!("{src_key} length {} != block_count {num_layers}", ss.len())));
        }
        Ok(ss.iter().map(|s| matches!(s.as_str(), "none" | "" | "dense")).collect())
    }

    fn parse_glm5_loop_config(
        &self,
        name: &str,
        num_layers: usize,
        hc_mult: usize,
    ) -> Result<Option<Glm5LoopConfig>> {
        let k = |s: &str| format!("{name}.{s}");
        let has_loop_key = self.get(&k("loop_cycles")).is_some()
            || self.get(&k("loop_start")).is_some()
            || self.get(&k("loop_end")).is_some()
            || self.get(&k("loop_swa_window")).is_some();
        if name != "glm_loop" && !has_loop_key {
            return Ok(None);
        }
        let loop_cycles = self.usize_key(&k("loop_cycles"))?.unwrap_or(2);
        let loop_start = self
            .usize_key(&k("loop_start"))?
            .unwrap_or(if num_layers == 78 { 26 } else { 0 });
        let loop_end = self
            .usize_key(&k("loop_end"))?
            .unwrap_or(if num_layers == 78 { 54 } else { 0 });
        let loop_swa_window = match self.usize_key(&k("loop_swa_window"))? {
            Some(w) => w,
            None => self.usize_key(&k("attention.sliding_window"))?.unwrap_or(128),
        };
        let loop_gate_norm_cast_bf16 = self.bool_key(&k("loop_gate_norm_cast_bf16"))?.unwrap_or(true);
        let lc = Glm5LoopConfig {
            loop_start,
            loop_end,
            loop_cycles,
            loop_swa_window,
            loop_gate_norm_cast_bf16,
        };
        lc.validate(num_layers, hc_mult, None)?;
        Ok(Some(lc))
    }

    /// Resolve `(index_num_heads, index_head_dim)` for a promoted `deepseek2` + DSA GGUF from
    /// explicit metadata and/or unambiguous per-block indexer tensor shapes. Fails explicitly with
    /// [`Error::Format`] if metadata is zero, producer tensors are incomplete or inconsistent, or
    /// positive geometry cannot be resolved.
    fn resolve_promoted_deepseek2_indexer_geometry(
        &self,
        num_layers: usize,
        hidden_size: Option<usize>,
        q_lora_rank: Option<usize>,
        meta_heads: Option<usize>,
        meta_dim: Option<usize>,
    ) -> Result<(usize, usize)> {
        if meta_heads == Some(0) {
            return Err(md_err("promoted deepseek2 DSA attention.index_head_count must be positive"));
        }
        if meta_dim == Some(0) {
            return Err(md_err("promoted deepseek2 DSA attention.index_head_dim must be positive"));
        }
        let mut inferred: Option<(usize, usize)> = None;
        for i in 0..num_layers {
            let p = format!("blk.{i}");
            let q = self.info(&format!("{p}.indexer_q.weight"));
            let k = self.info(&format!("{p}.indexer_k.weight"));
            let w = self.info(&format!("{p}.indexer_weights.weight"));
            let kn = self.info(&format!("{p}.indexer_k_norm.weight"));
            let knb = self.info(&format!("{p}.indexer_k_norm.bias"));
            if q.is_none() && k.is_none() && w.is_none() && kn.is_none() && knb.is_none() {
                continue;
            }
            let (Some(qt), Some(kt), Some(wt)) = (q, k, w) else {
                return Err(md_err(format!(
                    "promoted deepseek2 DSA {p} has incomplete indexer tensors (requires indexer_q.weight, indexer_k.weight, and indexer_weights.weight)"
                )));
            };
            if qt.dims.len() != 2 || kt.dims.len() != 2 || wt.dims.len() != 2 {
                return Err(md_err(format!(
                    "promoted deepseek2 DSA {p} indexer projection tensors must be 2D"
                )));
            }
            if let Some(d) = hidden_size {
                if kt.dims[0] != d || wt.dims[0] != d {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA {p} indexer projection in_features mismatch: k_in={}, w_in={} vs hidden_size={d}",
                        kt.dims[0], wt.dims[0]
                    )));
                }
                if qt.dims[0] != d && q_lora_rank != Some(qt.dims[0]) {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA {p}.indexer_q.weight in_features={} matches neither hidden_size={d} nor q_lora_rank={q_lora_rank:?}",
                        qt.dims[0]
                    )));
                }
            }
            let (q_out, k_out, w_out) = (qt.dims[1], kt.dims[1], wt.dims[1]);
            if w_out == 0 || k_out == 0 || w_out.checked_mul(k_out) != Some(q_out) {
                return Err(md_err(format!(
                    "promoted deepseek2 DSA {p} indexer tensor shape mismatch: indexer_q out={q_out}, indexer_weights out={w_out}, indexer_k out={k_out}"
                )));
            }
            if let Some(knt) = kn
                && knt.dims != [k_out]
            {
                return Err(md_err(format!(
                    "promoted deepseek2 DSA {p}.indexer_k_norm.weight shape {:?} != [{k_out}]",
                    knt.dims
                )));
            }
            if let Some(knbt) = knb
                && knbt.dims != [k_out]
            {
                return Err(md_err(format!(
                    "promoted deepseek2 DSA {p}.indexer_k_norm.bias shape {:?} != [{k_out}]",
                    knbt.dims
                )));
            }
            if let Some((prev_h, prev_d)) = inferred {
                if (w_out, k_out) != (prev_h, prev_d) {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA {p} indexer geometry ({w_out}, {k_out}) conflicts with earlier block ({prev_h}, {prev_d})"
                    )));
                }
            } else {
                inferred = Some((w_out, k_out));
            }
        }
        match (meta_heads, meta_dim, inferred) {
            (Some(mh), md, Some((th, td))) => {
                if mh != th {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA index_head_count {mh} disagrees with indexer_weights.weight out={th}"
                    )));
                }
                if let Some(md) = md
                    && md != td
                {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA index_head_dim {md} disagrees with indexer_k.weight out={td}"
                    )));
                }
                Ok((th, td))
            }
            (None, md, Some((th, td))) => {
                if let Some(md) = md
                    && md != td
                {
                    return Err(md_err(format!(
                        "promoted deepseek2 DSA index_head_dim {md} disagrees with indexer_k.weight out={td}"
                    )));
                }
                Ok((th, td))
            }
            (Some(mh), Some(md), None) => Ok((mh, md)),
            (Some(mh), None, None) => Ok((mh, 64)),
            (None, _, None) => Err(md_err(
                "promoted deepseek2 DSA requires positive index_head_count metadata or complete blk.*.indexer_{q,k,weights}.weight tensors",
            )),
        }
    }

    pub(in super::super) fn glm5_config(
        &self,
        name: &str,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        rs: &super::super::config::RopeScaling,
    ) -> Result<Glm5Config> {
        let mla = self.deepseek2_config(name, num_heads, head_dim, rs)?;
        let k = |s: &str| format!("{name}.{s}");
        let is_glm_loop = name == "glm_loop";
        let is_promoted_ds2 = name == "deepseek2";
        let layer_types = self.parse_glm5_layer_types(name, num_layers)?;
        let default_hc = if matches!(name, "glm_loop" | "glm_moe_dsa" | "deepseek2") { 1 } else { 4 };
        let hc_mult = self
            .usize_key(&k("hc_mult"))?
            .or(self.usize_key(&k("mhc.stream_count"))?)
            .unwrap_or(default_hc);
        let mhc_sinkhorn_iters = self
            .usize_key(&k("mhc.sinkhorn_iters"))?
            .unwrap_or(MHC_DEFAULT_SINKHORN_ITERS);
        let loop_cfg = self.parse_glm5_loop_config(name, num_layers, hc_mult)?;
        if hc_mult == 0 {
            return Err(Error::InvalidArgument("glm5: hc_mult must be >= 1, got 0".into()));
        }

        let meta_index_heads = self
            .usize_key(&k("attention.index_head_count"))?
            .or(self.usize_key(&k("index_head_count"))?);
        let meta_index_dim = self
            .usize_key(&k("attention.index_head_dim"))?
            .or(self.usize_key(&k("index_head_dim"))?);
        let (index_num_heads, index_head_dim) = if is_promoted_ds2 {
            let hidden_size = self.usize_key(&k("embedding_length"))?;
            self.resolve_promoted_deepseek2_indexer_geometry(
                num_layers,
                hidden_size,
                mla.q_lora_rank,
                meta_index_heads,
                meta_index_dim,
            )?
        } else {
            (meta_index_heads.unwrap_or(0), meta_index_dim.unwrap_or(if is_glm_loop { 128 } else { 64 }))
        };
        let default_idx_rope = if is_glm_loop { 64.min(index_head_dim) } else { index_head_dim };
        let index_rope_dim = self
            .usize_key(&k("attention.index_rope_dim"))?
            .or(self.usize_key(&k("index_rope_dim"))?)
            .unwrap_or(default_idx_rope);
        let index_rope_traditional = self
            .bool_key(&k("attention.index_rope_traditional"))?
            .or(self.bool_key(&k("attention.indexer_rope_interleave"))?)
            .or(self.bool_key(&k("index_rope_traditional"))?)
            .or(self.bool_key(&k("indexer_rope_interleave"))?)
            .unwrap_or(is_glm_loop);
        let index_rope_at_tail = self
            .bool_key(&k("attention.index_rope_at_tail"))?
            .or(self.bool_key(&k("index_rope_at_tail"))?)
            .unwrap_or(false);
        let index_k_norm_eps = self
            .f32_key(&k("attention.index_k_norm_eps"))?
            .or(self.f32_key(&k("index_k_norm_eps"))?)
            .unwrap_or(1e-6);
        let default_w_scale = if is_glm_loop && index_num_heads > 0 {
            reference::ops::rsqrt(index_num_heads as f32)
        } else {
            1.0
        };
        let index_weights_scale = self
            .f32_key(&k("attention.index_weights_scale"))?
            .or(self.f32_key(&k("index_weights_scale"))?)
            .unwrap_or(default_w_scale);
        let default_s_scale = if is_glm_loop && index_head_dim > 0 {
            reference::ops::rsqrt(index_head_dim as f32)
        } else {
            1.0
        };
        let index_score_scale = self
            .f32_key(&k("attention.index_score_scale"))?
            .or(self.f32_key(&k("index_score_scale"))?)
            .unwrap_or(default_s_scale);
        let index_hadamard = self
            .bool_key(&k("attention.index_hadamard"))?
            .or(self.bool_key(&k("index_hadamard"))?)
            .unwrap_or(is_glm_loop);
        let index_topk = self
            .usize_key(&k("attention.index_topk"))?
            .or(self.usize_key(&k("index_topk"))?)
            .unwrap_or(2048);
        let raw_kpool = self
            .usize_key(&k("attention.index_kpool"))?
            .or(self.usize_key(&k("index_kpool"))?);
        if (is_glm_loop || loop_cfg.is_some())
            && let Some(kp) = raw_kpool
            && kp != 1
        {
            return Err(Error::Unsupported(format!(
                "glm_loop: index_kpool must be 1, got {kp}"
            )));
        }
        let default_kpool = if is_glm_loop || loop_cfg.is_some() || is_promoted_ds2 {
            1
        } else {
            GLM5_DEFAULT_INDEX_KPOOL
        };
        let index_kpool = raw_kpool.unwrap_or(default_kpool).max(1);
        let index_kpool_always_select_tail = self
            .bool_key(&k("attention.index_kpool_always_select_tail"))?
            .or(self.bool_key(&k("index_kpool_always_select_tail"))?)
            .unwrap_or(true);
        let index_share_for_mtp_iteration = self
            .bool_key(&k("attention.index_share_for_mtp_iteration"))?
            .or(self.bool_key(&k("index_share_for_mtp_iteration"))?)
            .unwrap_or(false);
        let index_share_groups = self.parse_glm5_share_groups(name, num_layers)?;

        let kda_num_v_heads = self
            .usize_key(&k("kda.num_v_heads"))?
            .or(self.usize_key(&k("ssm.time_step_rank"))?)
            .unwrap_or(num_heads);
        let kda_num_k_heads = self
            .usize_key(&k("kda.num_k_heads"))?
            .or(self.usize_key(&k("ssm.group_count"))?)
            .unwrap_or(kda_num_v_heads);
        let kda_head_k_dim = self
            .usize_key(&k("kda.head_k_dim"))?
            .or(self.usize_key(&k("ssm.state_size"))?)
            .unwrap_or(128);
        let kda_head_v_dim = match self.usize_key(&k("kda.head_v_dim"))? {
            Some(v) => v,
            None => match self.usize_key(&k("ssm.inner_size"))? {
                Some(inner) => inner / kda_num_v_heads.max(1),
                None => kda_head_k_dim,
            },
        };
        let kda_conv_kernel = self
            .usize_key(&k("kda.conv_kernel"))?
            .or(self.usize_key(&k("ssm.conv_kernel"))?)
            .unwrap_or(4);

        if kda_num_k_heads == 0 || kda_num_v_heads == 0 || !kda_num_v_heads.is_multiple_of(kda_num_k_heads) {
            return Err(md_err(format!("invalid KDA head counts hk={kda_num_k_heads}, hv={kda_num_v_heads}")));
        }
        if kda_head_k_dim == 0 || kda_head_k_dim > reference::linear_attention::MAX_DK || kda_head_v_dim == 0 {
            return Err(md_err(format!("invalid KDA head dims dk={kda_head_k_dim}, dv={kda_head_v_dim}")));
        }
        if kda_conv_kernel == 0 {
            return Err(md_err("KDA conv_kernel must be >= 1"));
        }
        if index_num_heads > 0 && (index_head_dim == 0 || !index_head_dim.is_multiple_of(2) || index_topk == 0) {
            return Err(md_err(format!(
                "invalid DSA indexer dims head_dim={index_head_dim}, topk={index_topk}"
            )));
        }
        if index_num_heads > 0
            && (index_rope_dim == 0 || index_rope_dim > index_head_dim || !index_rope_dim.is_multiple_of(2))
        {
            return Err(Error::InvalidArgument(format!(
                "invalid DSA indexer rope_dim={index_rope_dim} for head_dim={index_head_dim}"
            )));
        }
        if index_num_heads > 0 && index_hadamard && !index_head_dim.is_power_of_two() {
            return Err(Error::InvalidArgument(format!(
                "invalid DSA indexer head_dim={index_head_dim} for Hadamard transform (must be power of 2)"
            )));
        }
        if index_k_norm_eps <= 0.0 {
            return Err(md_err(format!("attention.index_k_norm_eps must be > 0, got {index_k_norm_eps}")));
        }

        Ok(Glm5Config {
            mla,
            layer_types,
            hc_mult,
            mhc_sinkhorn_iters,
            index_num_heads,
            index_head_dim,
            index_rope_dim,
            index_rope_traditional,
            index_rope_at_tail,
            index_k_norm_eps,
            index_weights_scale,
            index_score_scale,
            index_hadamard,
            index_topk,
            index_kpool,
            index_kpool_always_select_tail,
            index_share_for_mtp_iteration,
            index_share_groups,
            kda_num_k_heads,
            kda_num_v_heads,
            kda_head_k_dim,
            kda_head_v_dim,
            kda_conv_kernel,
            mla_nope: false,
            loop_cfg,
        })
    }
}
