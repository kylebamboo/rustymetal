//! Model fingerprint verification and prospective two-pass Modified Gram-Schmidt orthogonal-basis
//! management for [`super::WeightEditSession`] (`docs/FP_CONTRACT_WSP.md` §8.1).

use super::super::mutate::check_wsp_supported;
use super::super::ops::{
    GEMMA4_PLE_DIRECTIONAL_ERR, dot_f64, norm_f64, read_gemma4_layer_output_scale_f64,
};
use super::{LayerPullbackGains, TensorTarget, WeightEditSession};
use crate::array::NodeIds;
use crate::glm5::model::Glm5Mixer;
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer};
use crate::{Error, Result};

pub(super) fn build_pullback_gains(model: &LlamaModel) -> Result<Option<Vec<LayerPullbackGains>>> {
    if let Some(ink) = &model.inkling2 {
        let d_model = model.config.hidden_size;
        let read_gain = |taps: &[crate::Array]| -> Result<Option<Vec<f64>>> {
            let Some(last) = taps.last() else {
                return Ok(None);
            };
            let vals = last.try_astype(crate::Dtype::F32)?.to_vec()?;
            if vals.len() != d_model {
                return Ok(None);
            }
            Ok(Some(vals.into_iter().map(|t| 1.0_f64 + f64::from(t)).collect()))
        };
        let mut per_layer = Vec::with_capacity(ink.layers.len());
        for il in &ink.layers {
            let ffn = read_gain(&il.ffn_post_conv.taps)?;
            per_layer.push(LayerPullbackGains {
                attn: read_gain(&il.attn_post_conv.taps)?,
                dense_mlp: ffn.clone(),
                expert_down: ffn,
            });
        }
        return Ok(Some(per_layer));
    }
    if let Some(g4) = &model.gemma4 {
        if g4.ple.is_some() || g4.layers.iter().any(|l| l.ple.is_some()) {
            return Ok(None);
        }
        let d_model = model.config.hidden_size;
        let read_w = |a: &crate::Array| -> Result<Vec<f64>> {
            let vals = a.try_astype(crate::Dtype::F32)?.to_vec()?;
            if vals.len() != d_model {
                return Err(Error::Internal(format!(
                    "Gemma 4 post-norm weight len {} != hidden_size {d_model}",
                    vals.len()
                )));
            }
            Ok(vals.into_iter().map(f64::from).collect())
        };
        let mut per_layer = Vec::with_capacity(g4.layers.len());
        for (l_idx, gl) in g4.layers.iter().enumerate() {
            let s_l = read_gemma4_layer_output_scale_f64(gl, l_idx)?;
            let g_attn: Vec<f64> =
                read_w(&gl.post_attn_norm.weight)?.into_iter().map(|g| g * s_l).collect();
            let g_ffn = read_w(&gl.post_ffn_norm.weight)?;
            let (dense_mlp, expert_down) = match &gl.moe {
                None => (Some(g_ffn.into_iter().map(|g| g * s_l).collect()), None),
                Some(moe) => {
                    let g1 = read_w(&moe.post_ffw_norm_1.weight)?;
                    let g2 = read_w(&moe.post_ffw_norm_2.weight)?;
                    let dm: Vec<f64> =
                        g_ffn.iter().zip(&g1).map(|(&a, &b)| (a * b) * s_l).collect();
                    let ed: Vec<f64> =
                        g_ffn.iter().zip(&g2).map(|(&a, &b)| (a * b) * s_l).collect();
                    (Some(dm), Some(ed))
                }
            };
            per_layer.push(LayerPullbackGains {
                attn: Some(g_attn),
                dense_mlp,
                expert_down,
            });
        }
        return Ok(Some(per_layer));
    }
    Ok(None)
}

#[derive(Clone)]
pub(super) struct ModelFingerprint {
    node_ids: NodeIds,
    ple_overlay_ids: Vec<u64>,
    pub(super) num_layers: usize,
    pub(super) hidden_size: usize,
    is_gemma4: bool,
    is_gemma4_ple: bool,
    pub(super) is_inkling2: bool,
    is_deepseek2: bool,
    is_glm5: bool,
    is_glm5_mhc: bool,
    is_nemotron_h: bool,
    pub(super) is_lfm2: bool,
}

impl ModelFingerprint {
    pub(super) fn of(model: &LlamaModel) -> Self {
        let mut arrays = Vec::new();
        for blk in &model.layers {
            match &blk.mixer {
                Mixer::Attention(a) => {
                    if let Linear::Dense { w, .. } = &a.o {
                        arrays.push(w);
                    }
                }
                Mixer::Linear(gdn) => {
                    if let Linear::Dense { w, .. } = &gdn.out {
                        arrays.push(w);
                    }
                }
            }
            match &blk.mlp {
                FeedForward::Dense(mlp) => {
                    if let Linear::Dense { w, .. } = &mlp.down {
                        arrays.push(w);
                    }
                }
                FeedForward::Moe(moe) => {
                    if let Experts::Dense { w } = &moe.down {
                        arrays.push(w);
                    }
                    if let Some(sh) = &moe.shared
                        && let Linear::Dense { w, .. } = &sh.mlp.down
                    {
                        arrays.push(w);
                    }
                }
            }
        }
        if let Some(g4) = &model.gemma4 {
            for gl in &g4.layers {
                if let Some(moe) = &gl.moe {
                    if let Experts::Dense { w } = &moe.down_exps {
                        arrays.push(w);
                    }
                    if let Some(s) = &moe.down_exps_scale {
                        arrays.push(s);
                    }
                }
            }
        }
        if let Some(ink) = &model.inkling2 {
            for il in &ink.layers {
                if let Linear::Dense { w, .. } = &il.o_proj {
                    arrays.push(w);
                }
                if let Experts::Dense { w } = &il.moe.down {
                    arrays.push(w);
                }
                for tap in &il.attn_post_conv.taps {
                    arrays.push(tap);
                }
                for tap in &il.ffn_post_conv.taps {
                    arrays.push(tap);
                }
            }
        }
        if let Some(ds) = &model.deepseek2 {
            for blk in &ds.layers {
                if let Linear::Dense { w, .. } = &blk.o_proj {
                    arrays.push(w);
                }
                match &blk.mlp {
                    FeedForward::Dense(mlp) => {
                        if let Linear::Dense { w, .. } = &mlp.down {
                            arrays.push(w);
                        }
                    }
                    FeedForward::Moe(moe) => {
                        if let Experts::Dense { w } = &moe.down {
                            arrays.push(w);
                        }
                        if let Some(sh) = &moe.shared
                            && let Linear::Dense { w, .. } = &sh.mlp.down
                        {
                            arrays.push(w);
                        }
                    }
                }
            }
        }
        if let Some(g5) = &model.glm5 {
            for blk in &g5.layers {
                match &blk.mixer {
                    Glm5Mixer::Dsa(d) => {
                        if let Linear::Dense { w, .. } = &d.o_proj {
                            arrays.push(w);
                        }
                    }
                    Glm5Mixer::Kda(k) => {
                        if let Linear::Dense { w, .. } = &k.o_proj {
                            arrays.push(w);
                        }
                    }
                }
                match &blk.mlp {
                    FeedForward::Dense(mlp) => {
                        if let Linear::Dense { w, .. } = &mlp.down {
                            arrays.push(w);
                        }
                    }
                    FeedForward::Moe(moe) => {
                        if let Experts::Dense { w } = &moe.down {
                            arrays.push(w);
                        }
                        if let Some(sh) = &moe.shared
                            && let Linear::Dense { w, .. } = &sh.mlp.down
                        {
                            arrays.push(w);
                        }
                    }
                }
            }
        }
        crate::nn::probes_nh::push_nh_fingerprint_arrays(model, &mut arrays);
        let mut ple_overlay_ids = Vec::new();
        if let Some(g4) = &model.gemma4
            && let Some(ple) = &g4.ple
        {
            ple_overlay_ids.push(ple.table.overlay_id());
        }
        if let Some(q4) = &model.qwen4
            && let Some(tbl) = &q4.ple_table
        {
            ple_overlay_ids.push(tbl.overlay_id());
        }
        let num_layers = super::super::detach::wsp_num_layers(model);
        let is_gemma4_ple = model
            .gemma4
            .as_ref()
            .is_some_and(|g4| g4.ple.is_some() || g4.layers.iter().any(|l| l.ple.is_some()));
        Self {
            node_ids: NodeIds::of(arrays),
            ple_overlay_ids,
            num_layers,
            hidden_size: model.config.hidden_size,
            is_gemma4: model.gemma4.is_some(),
            is_gemma4_ple,
            is_inkling2: model.inkling2.is_some(),
            is_deepseek2: model.deepseek2.is_some(),
            is_glm5: model.glm5.is_some(),
            is_glm5_mhc: super::super::ops::has_glm5_mhc(model),
            is_nemotron_h: model.nemotron_h.is_some(),
            is_lfm2: crate::nn::probes_nh::nh_is_lfm2(model),
        }
    }

    pub(super) fn matches(&self, model: &LlamaModel) -> bool {
        let cur = Self::of(model);
        self.num_layers == cur.num_layers
            && self.hidden_size == cur.hidden_size
            && self.is_gemma4 == cur.is_gemma4
            && self.is_gemma4_ple == cur.is_gemma4_ple
            && self.is_inkling2 == cur.is_inkling2
            && self.is_deepseek2 == cur.is_deepseek2
            && self.is_glm5 == cur.is_glm5
            && self.is_glm5_mhc == cur.is_glm5_mhc
            && self.is_nemotron_h == cur.is_nemotron_h
            && self.is_lfm2 == cur.is_lfm2
            && self.node_ids == cur.node_ids
            && self.ple_overlay_ids == cur.ple_overlay_ids
    }
}

impl WeightEditSession {
    pub(crate) fn verify_model(&self, model: &LlamaModel) -> Result<()> {
        check_wsp_supported(model)?;
        if !self.fingerprint.matches(model) {
            return Err(Error::InvalidArgument(
                "WeightEditSession model fingerprint mismatch (model does not match session)".into(),
            ));
        }
        Ok(())
    }

    fn check_basis_dim(&self, layer: usize, target: Option<TensorTarget>, len: usize) -> Result<()> {
        if let Some(prot) = self.protected_ffn_basis.get(&layer) {
            for b in prot {
                if b.len() != len {
                    return Err(Error::InvalidArgument(format!(
                        "MGS direction length {len} != protected basis length {} at layer {layer}",
                        b.len()
                    )));
                }
            }
        }
        for (&(l, t), comm) in &self.committed_basis {
            if l == layer && target.is_none_or(|want| want == t) {
                for b in comm {
                    if b.len() != len {
                        return Err(Error::InvalidArgument(format!(
                            "MGS direction length {len} != committed basis length {} at layer {layer}",
                            b.len()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// Read-only view of the layer-level protected FFN orthonormal basis at `layer` (`&[]` if none).
    pub fn protected_ffn_basis(&self, layer: usize) -> &[Vec<f64>] {
        self.protected_ffn_basis.get(&layer).map_or(&[], Vec::as_slice)
    }

    /// Seed a layer-level protected control direction (e.g. `u_true_end`) at `(layer, FfnBlock)`
    /// via two-pass Modified Gram-Schmidt. All [`TensorTarget`] candidates at `layer` inherit it.
    ///
    /// Validates `d_raw.len() == hidden_size` upfront and records `layer` in any open snapshot
    /// frame so [`WeightEditSession::rollback`] unwinds seeded directions in strict LIFO order.
    pub fn seed_protected_ffn_direction(&mut self, layer: usize, d_raw: &[f64]) -> Result<()> {
        if self.fingerprint.is_gemma4_ple {
            return Err(Error::Unsupported(GEMMA4_PLE_DIRECTIONAL_ERR.into()));
        }
        if self.fingerprint.is_glm5_mhc {
            return Err(Error::Unsupported(super::super::ops::GLM5_MHC_DIRECTIONAL_ERR.into()));
        }
        if layer >= self.fingerprint.num_layers {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                self.fingerprint.num_layers
            )));
        }
        let d_model = self.fingerprint.hidden_size;
        if d_raw.len() != d_model {
            return Err(Error::InvalidArgument(format!(
                "seed_protected_ffn_direction: direction length {} != hidden_size {d_model}",
                d_raw.len()
            )));
        }
        self.check_basis_dim(layer, None, d_raw.len())?;
        let raw_norm = norm_f64(d_raw);
        if !raw_norm.is_finite() || raw_norm == 0.0 {
            return Err(Error::InvalidArgument(
                "seed_protected_ffn_direction: direction must be finite and non-zero".into(),
            ));
        }
        let mut v = d_raw.to_vec();
        if let Some(existing) = self.protected_ffn_basis.get(&layer) {
            for _pass in 0..2 {
                for b in existing {
                    let c = dot_f64(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= c * bi;
                    }
                }
            }
        }
        let perp_norm = norm_f64(&v);
        let ratio = perp_norm / raw_norm;
        if !ratio.is_finite() || ratio < self.collinearity_floor {
            return Err(Error::InvalidArgument(format!(
                "collinear with protected basis: residual_ratio = {ratio:.6} < floor {:.6}",
                self.collinearity_floor
            )));
        }
        for x in &mut v {
            *x /= perp_norm;
        }
        self.protected_ffn_basis.entry(layer).or_default().push(v);
        if let Some(frame) = self.frames.last_mut() {
            frame.protected_dirs_pushed.push(layer);
        }
        Ok(())
    }

    pub(crate) fn pullback_gain(&self, layer: usize, target: TensorTarget) -> Option<&[f64]> {
        let gains = self.pullback_gains.as_ref()?.get(layer)?;
        match target {
            TensorTarget::AttnOut => gains.attn.as_deref(),
            TensorTarget::SharedDown => gains.dense_mlp.as_deref(),
            TensorTarget::ExpertDown(_) => gains.expert_down.as_deref(),
        }
    }

    /// Core prospective two-pass MGS returning `(returned_euclidean_unit, optional_g_unit_for_commit)`.
    /// On Gemma 4 and Inkling 2 with cached diagonal pullback gain `g`, runs MGS under the
    /// `g^2`-weighted inner product `g_dot(a, b, g) = sum((g[i] * a[i]) * (g[i] * b[i]))` so
    /// `d_prot^T (g * u_hat) = 0` and sequential `u_1^T u_2 = 0` hold after `effective_dir_f64`
    /// pulls the returned residual vector once.
    fn project_candidate_inner(
        &self,
        layer: usize,
        target: TensorTarget,
        d_raw: &[f64],
    ) -> Result<(Vec<f64>, Option<Vec<f64>>)> {
        if self.fingerprint.is_gemma4_ple {
            return Err(Error::Unsupported(GEMMA4_PLE_DIRECTIONAL_ERR.into()));
        }
        if self.fingerprint.is_glm5_mhc {
            return Err(Error::Unsupported(super::super::ops::GLM5_MHC_DIRECTIONAL_ERR.into()));
        }
        if layer >= self.fingerprint.num_layers {
            return Err(Error::InvalidArgument(format!(
                "layer {layer} out of range for model with {} layers",
                self.fingerprint.num_layers
            )));
        }
        self.check_basis_dim(layer, Some(target), d_raw.len())?;

        if let Some(g) = self.pullback_gain(layer, target)
            && g.len() == d_raw.len()
        {
            let g_dot = |a: &[f64], b: &[f64]| -> f64 {
                let mut s = 0.0_f64;
                for ((&x, &y), &gi) in a.iter().zip(b.iter()).zip(g.iter()) {
                    s += (gi * x) * (gi * y);
                }
                s
            };
            let g_norm = |v: &[f64]| -> f64 {
                let scaled: Vec<f64> = v.iter().zip(g.iter()).map(|(&x, &gi)| gi * x).collect();
                norm_f64(&scaled)
            };

            let raw_g_norm = g_norm(d_raw);
            if !raw_g_norm.is_finite() || raw_g_norm == 0.0 {
                return Err(Error::InvalidArgument(
                    "project_candidate: direction must be finite and non-zero".into(),
                ));
            }

            // Orthonormalize protected_ffn_basis[layer] in g-norm on the fly (skipping zero g-norm).
            let mut q_prot: Vec<Vec<f64>> = Vec::new();
            if let Some(prot) = self.protected_ffn_basis.get(&layer) {
                for b in prot {
                    let mut q: Vec<f64> =
                        b.iter().zip(g.iter()).map(|(&x, &gi)| if gi == 0.0 { 0.0 } else { x }).collect();
                    for _pass in 0..2 {
                        for prev in &q_prot {
                            let c = g_dot(&q, prev);
                            for (qi, &pi) in q.iter_mut().zip(prev.iter()) {
                                *qi -= c * pi;
                            }
                        }
                    }
                    for (qi, &gi) in q.iter_mut().zip(g.iter()) {
                        if gi == 0.0 {
                            *qi = 0.0;
                        }
                    }
                    let qn = g_norm(&q);
                    if qn > 0.0 && qn.is_finite() {
                        for x in &mut q {
                            *x /= qn;
                        }
                        q_prot.push(q);
                    }
                }
            }

            let mut v: Vec<f64> = d_raw
                .iter()
                .zip(g.iter())
                .map(|(&x, &gi)| if gi == 0.0 { 0.0 } else { x })
                .collect();
            for _pass in 0..2 {
                for b in &q_prot {
                    let c = g_dot(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= c * bi;
                    }
                }
                if let Some(comm) = self.committed_basis.get(&(layer, target)) {
                    for b in comm {
                        let c = g_dot(&v, b);
                        for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                            *vi -= c * bi;
                        }
                    }
                }
                for (vi, &gi) in v.iter_mut().zip(g.iter()) {
                    if gi == 0.0 {
                        *vi = 0.0;
                    }
                }
            }

            let perp_g_norm = g_norm(&v);
            let ratio = perp_g_norm / raw_g_norm;
            if !ratio.is_finite() || ratio < self.collinearity_floor {
                return Err(Error::InvalidArgument(format!(
                    "collinear with basis: residual_ratio = {ratio:.6} < floor {:.6}",
                    self.collinearity_floor
                )));
            }
            let g_unit: Vec<f64> = v.iter().map(|&x| x / perp_g_norm).collect();
            let euclid_norm = norm_f64(&v);
            if !euclid_norm.is_finite() || euclid_norm == 0.0 {
                return Err(Error::InvalidArgument(
                    "project_candidate: direction must be finite and non-zero".into(),
                ));
            }
            let ret: Vec<f64> = v.iter().map(|&x| x / euclid_norm).collect();
            return Ok((ret, Some(g_unit)));
        }

        let raw_norm = norm_f64(d_raw);
        if !raw_norm.is_finite() || raw_norm == 0.0 {
            return Err(Error::InvalidArgument(
                "project_candidate: direction must be finite and non-zero".into(),
            ));
        }
        let mut v = d_raw.to_vec();
        for _pass in 0..2 {
            if let Some(prot) = self.protected_ffn_basis.get(&layer) {
                for b in prot {
                    let c = dot_f64(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= c * bi;
                    }
                }
            }
            if let Some(comm) = self.committed_basis.get(&(layer, target)) {
                for b in comm {
                    let c = dot_f64(&v, b);
                    for (vi, &bi) in v.iter_mut().zip(b.iter()) {
                        *vi -= c * bi;
                    }
                }
            }
        }
        let perp_norm = norm_f64(&v);
        let ratio = perp_norm / raw_norm;
        if !ratio.is_finite() || ratio < self.collinearity_floor {
            return Err(Error::InvalidArgument(format!(
                "collinear with basis: residual_ratio = {ratio:.6} < floor {:.6}",
                self.collinearity_floor
            )));
        }
        for x in &mut v {
            *x /= perp_norm;
        }
        Ok((v, None))
    }

    /// Read-only prospective two-pass Modified Gram-Schmidt projection of `d_raw` against both
    /// layer-level protected directions and tensor-level committed directions. Never mutates
    /// basis state, so grid searches over `alpha` never orthogonalize against earlier trials.
    pub fn project_candidate(
        &self,
        layer: usize,
        target: TensorTarget,
        d_raw: &[f64],
    ) -> Result<Vec<f64>> {
        self.project_candidate_inner(layer, target, d_raw).map(|(ret, _)| ret)
    }

    /// Commit a winning unit direction to `(layer, target)`'s orthogonal basis (unwound in LIFO
    /// order if the open snapshot frame rolls back).
    pub fn commit_direction(
        &mut self,
        layer: usize,
        target: TensorTarget,
        d_raw: &[f64],
    ) -> Result<Vec<f64>> {
        let (unit_perp, g_unit) = self.project_candidate_inner(layer, target, d_raw)?;
        let stored = g_unit.unwrap_or_else(|| unit_perp.clone());
        self.committed_basis
            .entry((layer, target))
            .or_default()
            .push(stored);
        if let Some(frame) = self.frames.last_mut() {
            frame.committed_dirs_pushed.push((layer, target));
        }
        Ok(unit_perp)
    }
}
