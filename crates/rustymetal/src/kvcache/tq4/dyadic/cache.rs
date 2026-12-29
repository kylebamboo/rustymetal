use super::{DyadicLayerState, DyadicRope, LruRouteState};
use crate::kvcache::{KvCache, KvCacheConfig, KvLayer, KvPlane};
use crate::nn::LlamaModel;
use crate::{Array, AttnImpl, BinaryOp, Device, Error, ExecMode, Result};
use reference::rope::{Scaling, inv_freq};
use reference::tq4::{SEAL_ROWS, SINK_ROWS};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};

const NEEDS_SEALED: &str = "--kv-sparse-top-k requires a model supporting sealed KV";
const NEEDS_FAST: &str = "dyadic sparse KV requires ExecMode::Fast";
const NO_DYNAMIC: &str = "dyadic sparse KV does not support dynamic NTK RoPE scaling";
const NO_INKLING: &str = "dyadic sparse KV is not supported with Inkling 2 relative-bias attention";
const NO_MM: &str = "dyadic sparse KV does not support multi-axis vision RoPE positions";

#[derive(Default)]
pub(super) struct Runtime {
    pub(super) donors: HashMap<usize, DyadicLayerState>,
    pub(super) shared_routes: HashMap<usize, Option<Array>>,
}

pub(crate) struct DyadicCache {
    pub(super) dim: usize,
    pub(super) frequencies: Vec<f32>,
    amp: f32,
    pub(super) runtime: Mutex<Runtime>,
    pub(super) ablation: Option<super::DyadicAblation>,
    pub(super) diag: Option<super::DyadicDiagConfig>,
}

impl DyadicCache {
    pub(crate) fn for_model(model: &LlamaModel, cfg: &KvCacheConfig) -> Result<Self> {
        if model.inkling2.is_some() {
            return Err(Error::Unsupported(NO_INKLING.into()));
        }
        if !cfg.quant.is_some_and(crate::kvcache::KvQuant::is_sealed)
            || !super::super::load::supports_sealed(model, cfg)
        {
            return Err(Error::Unsupported(NEEDS_SEALED.into()));
        }
        if model.exec_mode != ExecMode::Fast || model.device != Device::Gpu {
            return Err(Error::Unsupported(NEEDS_FAST.into()));
        }
        let c = &model.config;
        if matches!(c.rope_scaling, Scaling::Dynamic { .. }) {
            return Err(Error::Unsupported(NO_DYNAMIC.into()));
        }
        let (dim, rotary, theta, divisors) = if let Some(g) = &model.gemma4 {
            let d = g.config.head_dim_global;
            (d, d, g.config.rope_freq_base_global, g.rope_freqs_global.as_deref())
        } else {
            (c.head_dim, c.hybrid.as_ref().map_or(c.head_dim, |h| h.rotary_dim), c.rope_theta, None)
        };
        let (frequencies, amp) = if model.muse.is_some() {
            (Vec::new(), 1.0)
        } else {
            let amp = c.rope_scaling.attention_factor() as f32;
            (Self::freqs(rotary, theta, &c.rope_scaling, divisors)?, amp)
        };
        if !amp.is_finite() || amp <= 0.0 {
            return Err(Error::InvalidArgument("dyadic rotary attention factor must be finite and positive".into()));
        }
        DyadicRope::try_new(dim, frequencies.clone(), false)?;
        Ok(Self {
            dim,
            frequencies,
            amp,
            runtime: Mutex::new(Runtime::default()),
            ablation: None,
            diag: None,
        })
    }

    fn freqs(rotary: usize, theta: f64, scaling: &Scaling, divisors: Option<&[f32]>) -> Result<Vec<f32>> {
        crate::rope::check_dims(scaling, rotary)?;
        let mut f = inv_freq(rotary, theta, scaling, 0);
        if let Some(divisors) = divisors {
            if divisors.len() != f.len() || divisors.iter().any(|x| x.is_nan() || *x <= 0.0) {
                return Err(Error::InvalidArgument("invalid dyadic rotary frequency divisors".into()));
            }
            for (iv, &divisor) in f.iter_mut().zip(divisors) {
                *iv /= f64::from(divisor);
            }
        }
        Ok(f.into_iter().map(|x| x as f32).collect())
    }

    fn rotary_query(&self, q: &Array) -> Result<Array> {
        if self.amp == 1.0 || self.frequencies.is_empty() {
            return Ok(q.clone());
        }
        let rotary = self.frequencies.len() * 2;
        let scale = Array::scalar(self.amp, q.device())?;
        let prefix = q
            .try_slice(-1, 0, rotary)?
            .try_astype(crate::Dtype::F32)?
            .try_binary(&scale, BinaryOp::Mul)?
            .try_astype(q.dtype())?;
        if rotary == self.dim {
            Ok(prefix)
        } else {
            Array::try_concatenate(&[&prefix, &q.try_slice(-1, rotary, self.dim)?], -1)
        }
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> (usize, usize) {
        let data = self.runtime.lock().unwrap_or_else(|poison| poison.into_inner());
        (data.donors.len(), data.shared_routes.len())
    }

    #[cfg(test)]
    pub(super) fn donor_moments(&self, donor: usize) -> Option<(usize, Array)> {
        self.runtime
            .lock()
            .ok()?
            .donors
            .get(&donor)?
            .gpu_moments
            .clone()
    }

    pub(crate) fn add_unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        let runtime = self
            .runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        runtime
            .donors
            .values()
            .flat_map(DyadicLayerState::gpu_arrays)
            .chain(runtime.shared_routes.values().flatten())
            .filter_map(Array::storage)
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .fold(0usize, |bytes, s| bytes.saturating_add(s.buffer().len()))
    }

    pub(crate) fn drop_pending_routes(&self) {
        let mut runtime = self
            .runtime
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        for state in runtime.donors.values_mut() {
            drop_pending(&mut state.route_gpu);
        }
        for route in runtime.shared_routes.values_mut() {
            drop_pending(route);
        }
    }

    #[cfg(test)]
    pub(super) fn routing_arrays(&self, donor: usize, consumer: usize) -> Option<(Array, Array)> {
        let runtime = self.runtime.lock().ok()?;
        let state = runtime.donors.get(&donor)?;
        let route = if donor == consumer {
            state.route_gpu.as_ref()
        } else {
            runtime.shared_routes.get(&consumer)?.as_ref()
        };
        let table = state
            .gpu_sub16
            .as_ref()
            .map(|(_, a)| a)
            .or_else(|| state.gpu_sketches.as_ref().map(|(_, a)| a))?;
        Some((route?.clone(), table.clone()))
    }

    fn runtime_mut(&mut self) -> &mut Runtime {
        self.runtime.get_mut().unwrap_or_else(|poison| poison.into_inner())
    }
}

impl KvCache {
    pub(crate) fn check_dyadic_forward(&self, fast: bool) -> Result<()> {
        if self.config().dyadic_sparse.is_some() {
            if !fast {
                return Err(Error::Unsupported(NEEDS_FAST.into()));
            }
            if self.has_mm_positions() {
                return Err(Error::Unsupported(NO_MM.into()));
            }
        }
        Ok(())
    }

    pub(crate) fn dyadic_step(&self, t: usize) -> bool {
        self.dyadic.is_some()
            && t == 1
            && !self.in_spec_verify
            && !self.capture_spec_steps
            && self.len >= SINK_ROWS + SEAL_ROWS
            && !(self.len - SINK_ROWS + 1).is_multiple_of(SEAL_ROWS)
    }

    pub(crate) fn invalidate_dyadic(&mut self) {
        if let Some(state) = &mut self.dyadic {
            *state.runtime_mut() = Runtime::default();
        }
    }

    pub(crate) fn reset_dyadic_routes(&mut self) {
        if let Some(state) = &mut self.dyadic {
            let runtime = state.runtime_mut();
            for layer in runtime.donors.values_mut() {
                layer
                    .routes
                    .iter_mut()
                    .for_each(|route| *route = LruRouteState::default());
                layer.route_gpu = None;
            }
            runtime.shared_routes.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_dyadic_append(
        &self,
        layer: usize,
        pre: &Array,
        q: &Array,
        k: &Array,
        v: &Array,
        scale: f32,
        attn: AttnImpl,
        fast: bool,
    ) -> Result<(Array, KvLayer)> {
        let kv = self.append_kv_layer(layer, k, v)?;
        let out = self.attend_dyadic_shared(layer, layer, pre, q, (&kv.0, &kv.1), scale, attn, fast)?;
        Ok((out, kv))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_dyadic_shared(
        &self,
        donor: usize,
        consumer: usize,
        pre: &Array,
        q: &Array,
        planes: (&KvPlane, &KvPlane),
        scale: f32,
        attn: AttnImpl,
        fast: bool,
    ) -> Result<Array> {
        self.check_dyadic_forward(fast)?;
        let layer = super::super::u32_of(donor, "kv_source_layer")?;
        let dense = || self.attend_readonly(layer, q, planes.0, planes.1, q.shape()[2], scale, 0, attn, fast);
        let Some(cfg) = self.config().dyadic_sparse else { return dense() };
        let Some(cache) = self.dyadic.as_ref().filter(|_| self.dyadic_step(q.shape()[2])) else { return dense() };
        let (Some((old_k @ KvPlane::Sealed(old), old_v @ KvPlane::Sealed(_))), KvPlane::Sealed(new)) =
            (self.planes(donor), planes.0)
        else {
            return dense();
        };
        if old.sealed_len == 0
            || old.sealed_len != new.sealed_len
            || [old_k, old_v].iter().any(|p| !committed_packed(p))
        {
            return dense();
        }

        let mut runtime = cache.runtime.lock().unwrap_or_else(|poison| poison.into_inner());
        let Runtime { donors, shared_routes } = &mut *runtime;
        let state = match donors.entry(donor) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let heads = old.sinks.shape()[1];
                let rope = DyadicRope::try_new(cache.dim, cache.frequencies.clone(), false)?;
                entry.insert(DyadicLayerState::try_new(cfg, layer, heads, rope)?)
            }
        };
        let pre = cache.rotary_query(pre)?;
        let position = super::super::u32_of(self.len, "context")?;
        let args = (position, scale);
        let prior_saved = if consumer == donor {
            drop_pending(&mut state.route_gpu);
            state.route_gpu.clone()
        } else {
            let entry = shared_routes.entry(consumer).or_default();
            drop_pending(entry);
            entry.clone()
        };
        let (out, route) = if let Some(ablation) = cache.ablation {
            super::ablation::run_ablated_decode(
                state,
                planes,
                &pre,
                q,
                args,
                (old_k, old_v),
                prior_saved.as_ref(),
                ablation,
            )?
        } else {
            state.decode_metal(planes, &pre, args, Some((old_k, old_v)), prior_saved.as_ref())?
        };
        if let Some(diag) = cache.diag.as_ref()
            && diag.positions.contains(&self.len)
        {
            super::diag::run_oracle_diag(
                state,
                consumer,
                donor,
                self.len,
                planes,
                &pre,
                q,
                scale,
                &route,
                prior_saved.as_ref(),
                diag,
            )?;
        }
        if consumer == donor {
            state.route_gpu = Some(route);
        } else {
            shared_routes.insert(consumer, Some(route));
        }
        Ok(out)
    }
}

fn committed_packed(plane: &KvPlane) -> bool {
    let KvPlane::Sealed(p) = plane else { return false };
    [&p.qs, &p.meta, &p.blk_mean].iter().all(|a| a.is_evaluated())
}

fn drop_pending(route: &mut Option<Array>) {
    if route.as_ref().is_some_and(|a| !a.is_evaluated()) {
        *route = None;
    }
}
