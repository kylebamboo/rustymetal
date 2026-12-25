//! The 16-bit KV store (docs/FP_CONTRACT_KV_DTYPE.md): under f32 activations, keys and values
//! are rounded to bf16 (the default of an unquantised cache) or f16 when written into the cache
//! ([`KvCacheConfig::store_dtype`]; `Some(F32)` opts back into the f32 cache) and widened exactly
//! wherever attention reads them. Attention ops accept such K and V with
//! f32 queries: each is defined as the f32 op over `k.astype(F32)`, `v.astype(F32)`, and its
//! kernels read the 16-bit rows in place (pipeline names from [`kernel_dt`]).

use super::{DEFAULT_WINDOW_CHUNK, KV_GROWTH_STEP, KV_MIN_CAPACITY, KvCache, KvCacheConfig, KvLayer, KvLayout, KvPlane, KvQuant, tq4};
use crate::array::{Array, invalid};
use crate::{Device, Dtype, Error, Result};
use super::rewind::{HostTensorBlob, LinearBlob};

/// Parse a KV storage dtype as the `generate` CLI takes it (`--kv-dtype`): `bf16` or `f16` (or
/// `fp16`, `half`; a 16-bit store, f32 activations only), `f32` (or `fp32`: the f32 cache of an
/// f32-activation model), or `default` (or `none`: bf16 for an unquantised cache under f32
/// activations, else the activation dtype; [`KvCacheConfig::store_dt`]).
pub fn parse_kv_dtype(s: &str) -> Result<Option<Dtype>> {
    match s {
        "default" | "none" => Ok(None),
        "f16" | "fp16" | "half" => Ok(Some(Dtype::F16)),
        "bf16" => Ok(Some(Dtype::BF16)),
        "f32" | "fp32" => Ok(Some(Dtype::F32)),
        _ => Err(invalid(format!("KV dtype {s:?}: expected bf16, f16, f32 or default"))),
    }
}

/// The K/V store of an unquantised cache under f32 activations when `store_dtype` is `None`
/// (docs/FP_CONTRACT_KV_DTYPE.md: half the f32 cache's bytes; `Some(F32)` opts out).
pub const DEFAULT_F32_STORE: Dtype = Dtype::BF16;

/// Pinned refusal string when `--kv-tq4-protect-boundaries` is passed without `--kv-quant tq4|tq-k8v4`
/// (`approved-spec.md` §3).
pub const ERR_TQ4_PROTECT_REQUIRES_TQ4: &str =
    "--kv-tq4-protect-boundaries requires --kv-quant tq4 or tq-k8v4";

/// Pinned refusal string when a draft-model or MTP cache receives `Tq4` / `TqK8V4`
/// (`approved-spec.md` §3).
pub const ERR_DRAFT_MTP_TQ4: &str =
    "kv_quant tq4: draft-model and MTP KV caches must remain unquantised (BF16/F16)";

/// Parse a KV quantisation as the CLI takes it (`--kv-quant`): `none` (unquantised: rows in the
/// store dtype, [`KvCacheConfig::store_dt`]), `q8`, `q4` (an experiment), `tq4`, or `tq-k8v4`.
/// Dtype names are refused here: the store dtype is `--kv-dtype` ([`parse_kv_dtype`]: bf16, f16, f32).
pub fn parse_kv_quant(s: &str) -> Result<Option<KvQuant>> {
    match s {
        "none" => Ok(None),
        "q8" => Ok(Some(KvQuant::Q8)),
        "q4" => Ok(Some(KvQuant::Q4)),
        "tq4" => Ok(Some(KvQuant::Tq4)),
        "tq-k8v4" => Ok(Some(KvQuant::TqK8V4)),
        "bf16" | "f16" | "fp16" | "half" | "f32" | "fp32" | "float" => Err(invalid(format!(
            "KV storage {s:?}: not a quantisation; use \"none\" (unquantised; or q8, q4, tq4, tq-k8v4), and choose the store dtype with --kv-dtype (bf16, the default under f32 activations; f16; f32, the activation dtype of f32-activation models)"
        ))),
        _ => Err(invalid(format!("KV storage {s:?}: expected none, q8, q4, tq4 or tq-k8v4"))),
    }
}

/// Canonical CLI/API name for an optional [`KvQuant`].
pub fn kv_quant_name(q: Option<KvQuant>) -> String {
    match q {
        None => "none".into(),
        Some(KvQuant::Q8) => "q8".into(),
        Some(KvQuant::Q4) => "q4".into(),
        Some(KvQuant::Affine { bits, group }) => format!("q{bits}g{group}"),
        Some(KvQuant::Tq4) => "tq4".into(),
        Some(KvQuant::TqK8V4) => "tq-k8v4".into(),
    }
}

/// Refuse explicit `--[no-]kv-tq4-protect-boundaries` / `"kv_tq4_protect_boundaries"` unless
/// `--kv-quant` is `tq4` or `tq-k8v4`.
pub fn validate_tq4_protect_flag(explicit: bool, quant: Option<KvQuant>) -> Result<()> {
    if explicit && !quant.is_some_and(|q| q.is_tq4()) {
        return Err(invalid(ERR_TQ4_PROTECT_REQUIRES_TQ4.into()));
    }
    Ok(())
}

/// Fail-closed guard for draft-model and MTP cache constructors on `Tq4`/`TqK8V4`.
pub(crate) fn reject_tq4_draft_or_mtp(cfg: &KvCacheConfig) -> Result<()> {
    if cfg.quant.is_some_and(|q| q.is_tq4()) {
        return Err(invalid(ERR_DRAFT_MTP_TQ4.into()));
    }
    Ok(())
}

/// Resolve `cfg` against `model` before `new_cache_with`, `kv_estimate`, or `model_fingerprint`.
///
/// On compressed MLA latent models (`DeepSeek2`, `GLM-5`), `Tq4` and `TqK8V4` are auto-bypassed
/// (`quant = None`, keeping `store_dt` and avoiding the `store_dt(F32)` widening trap) and the
/// pinned `stderr` notice is returned.
pub fn resolve_kv_config(
    model: &crate::nn::LlamaModel,
    cfg: KvCacheConfig,
) -> (KvCacheConfig, Option<String>) {
    if model.arch_caps().kv.bypass_tq4_to_latent {
        let mode = match cfg.quant {
            Some(KvQuant::Tq4) => Some("tq4"),
            Some(KvQuant::TqK8V4) => Some("tq-k8v4"),
            _ => None,
        };
        if let Some(mode) = mode {
            let resolved = KvCacheConfig { quant: None, ..cfg };
            let store_dt = resolved.store_dt(model.activation_dtype()).name();
            let notice = format!(
                "preflight: note: --kv-quant {mode} bypassed on compressed MLA latent cache (keeping {store_dt} c_kv + k_rope)"
            );
            return (resolved, Some(notice));
        }
    }
    (cfg, None)
}

/// [`resolve_kv_config`] that prints the MLA bypass notice once to `stderr` when triggered.
pub fn resolve_kv_config_with_notice(
    model: &crate::nn::LlamaModel,
    cfg: KvCacheConfig,
) -> KvCacheConfig {
    let (resolved, notice) = resolve_kv_config(model, cfg);
    if let Some(msg) = notice {
        eprintln!("{msg}");
    }
    resolved
}

/// Check whether `(windowed, quant)` is supported by `AttnImpl::Flash`.
pub fn check_flash_kv(windowed: bool, quant: Option<KvQuant>) -> Result<()> {
    crate::flash::kv_supported(windowed, quant)
}

/// Whether attention with `dt` activations reads K and V stored in `kv`: the activation dtype
/// itself, or a 16-bit store under f32 activations.
pub(crate) fn kv_dtype_ok(dt: Dtype, kv: Dtype) -> bool {
    kv == dt || (dt == Dtype::F32 && matches!(kv, Dtype::F16 | Dtype::BF16))
}

/// An attention op's K or V operand `a` next to `q` and `k`: rank 4, q's device, a dtype
/// [`kv_dtype_ok`] for q's, and k's dtype (K and V share one store dtype).
pub(crate) fn operand_ok(q: &Array, k: &Array, a: &Array) -> bool {
    a.ndim() == 4 && a.device() == q.device() && a.dtype() == k.dtype() && kv_dtype_ok(q.dtype(), a.dtype())
}

/// The dtype part of an attention pipeline name for activations `dt` over K and V in `kv`:
/// `dt`'s name, or `f32_kv{f16,bf16}` for a 16-bit store (the mixed instantiations; the
/// kernel choice is otherwise the activation dtype's rule).
pub(crate) fn kernel_dt(dt: Dtype, kv: Dtype) -> String {
    if kv == dt { dt.name().to_string() } else { format!("{}_kv{}", dt.name(), kv.name()) }
}

/// `rows` (a gathered key range of the store) as `dt` values: the exact widening of a 16-bit
/// store (a cast), else the rows themselves, contiguous.
pub(crate) fn widened(rows: &Array, dt: Dtype) -> Result<Array> {
    if rows.dtype() == dt { rows.try_contiguous() } else { rows.try_astype(dt) }
}

impl KvCacheConfig {
    pub fn validate(&self, head_dim: usize) -> Result<()> {
        if self.window == Some(0) {
            return Err(invalid("KV window must be at least 1".into()));
        }
        if self.sinks > 0 && self.window.is_none() {
            return Err(invalid("KV sinks need a window".into()));
        }
        if self.prefill_chunk == Some(0) {
            return Err(invalid("prefill chunk must be at least 1 token".into()));
        }
        if let Some(q) = self.quant {
            if q.is_tq4() {
                if self.window.is_some() {
                    return Err(Error::Unsupported(tq4::ERR_SWA_WINDOW_SHIFT.into()));
                }
                q.check(head_dim).map_err(Error::Unsupported)?;
            } else {
                q.check(head_dim).map_err(invalid)?;
            }
        }
        self.check_store_dtype()?;
        if let Some(rows) = self.max_rows()
            && u32::try_from(rows).is_err()
        {
            return Err(invalid(format!("KV window {:?} + sinks {} + chunk is beyond 2^32 rows", self.window, self.sinks)));
        }
        Ok(())
    }

    /// Tokens per forward call (longer calls are split), if bounded.
    pub fn chunk(&self) -> Option<usize> {
        self.prefill_chunk.or(self.window.map(|_| DEFAULT_WINDOW_CHUNK))
    }

    /// Visibility and storage map: ring `R = W + chunk` after the sinks (FP_CONTRACT).
    pub fn layout(&self) -> KvLayout {
        match self.window {
            None | Some(0) => KvLayout::FULL,
            Some(w) => {
                let s = u32::try_from(self.sinks).unwrap_or(u32::MAX);
                let w32 = u32::try_from(w).unwrap_or(u32::MAX);
                let c32 = u32::try_from(self.chunk().unwrap_or(DEFAULT_WINDOW_CHUNK)).unwrap_or(u32::MAX);
                KvLayout { sinks: s, window: w32, ring: w32.saturating_add(c32) }
            }
        }
    }

    /// Storage rows per layer at most (window mode): `S + W + chunk`.
    pub fn max_rows(&self) -> Option<usize> {
        self.window.map(|w| self.sinks.saturating_add(w).saturating_add(self.chunk().unwrap_or(DEFAULT_WINDOW_CHUNK)))
    }

    /// Storage rows reserved per layer once `context` tokens are cached.
    pub fn rows_at(&self, context: usize) -> usize {
        let grown = if context <= KV_GROWTH_STEP {
            context.next_power_of_two().max(KV_MIN_CAPACITY)
        } else {
            context.div_ceil(KV_GROWTH_STEP).saturating_mul(KV_GROWTH_STEP)
        };
        match self.max_rows() {
            Some(m) => grown.min(m),
            None => grown,
        }
    }

    /// Bytes of one stored (token, KV head) row of K or V (accounts for `f16 meta` on TQ4).
    pub fn row_bytes(&self, head_dim: usize, dt: Dtype) -> usize {
        let (kb, vb) = self.kv_row_bytes(head_dim, dt);
        (kb + vb) / 2
    }

    /// Per-side `(k_bytes, v_bytes)` of one stored `(token, KV head)` row, accounting for `f16 meta`
    /// (`34 B / 64 dims` for `Tq4`) and asymmetric `Q8` K + `Tq4` V (`TqK8V4`).
    pub fn kv_row_bytes(&self, head_dim: usize, dt: Dtype) -> (usize, usize) {
        let tq4_bytes = (head_dim / 8) * 4 + (head_dim / 64) * 2;
        match self.quant {
            Some(KvQuant::Tq4) => (tq4_bytes, tq4_bytes),
            Some(KvQuant::TqK8V4) => (KvQuant::Q8.row_words(head_dim, dt) * 4, tq4_bytes),
            Some(q) => {
                let b = q.row_words(head_dim, dt) * 4;
                (b, b)
            }
            None => {
                let b = head_dim * self.store_dt(dt).size();
                (b, b)
            }
        }
    }

    /// Effective quantisation mode for `layer` in a `num_layers`-layer uniform GQA cache
    /// (boundary layers `0` and `num_layers - 1` use `Q8` when `tq4_protect_boundaries` is enabled).
    pub fn layer_quant(&self, layer: usize, num_layers: usize) -> Option<KvQuant> {
        match self.quant {
            Some(q) if q.is_tq4() && self.tq4_protect_boundaries && num_layers > 0 && (layer == 0 || layer + 1 == num_layers) => {
                Some(KvQuant::Q8)
            }
            other => other,
        }
    }

    /// Derive a draft/MTP KV config from `self`: strips `Tq4`/`TqK8V4` so draft/MTP caches stay
    /// unquantised (`BF16`/`F16`) and avoids the `store_dt(F32)` widening trap.
    pub fn for_draft(&self) -> Self {
        let quant = match self.quant {
            Some(q) if q.is_tq4() => None,
            other => other,
        };
        Self { quant, tq4_protect_boundaries: false, ..*self }
    }

    /// The dtype of a stored K or V value under `act` activations (unquantised cache).
    /// `store_dtype` if set; else [`DEFAULT_F32_STORE`] (bf16) for an unquantised cache under
    /// f32 activations; else the activation dtype (16-bit models, and a quantised cache, whose
    /// packed rows are its representation).
    pub fn store_dt(&self, act: Dtype) -> Dtype {
        match self.store_dtype {
            Some(dt) => dt,
            None if self.quant.is_none() && act == Dtype::F32 => DEFAULT_F32_STORE,
            None => act,
        }
    }

    /// The storage dtype on its own (`validate`): a float dtype.
    pub(crate) fn check_store_dtype(&self) -> Result<()> {
        match self.store_dtype {
            Some(dt) if !dt.is_float() => Err(invalid(format!("KV store dtype {dt:?}: expected bf16, f16 or f32"))),
            _ => Ok(()),
        }
    }

    /// The storage dtype against the model's activation dtype `act` (at cache creation): `None`
    /// ([`KvCacheConfig::store_dt`]: bf16 for an unquantised cache under f32 activations), the
    /// activation dtype itself (with or without quantisation), or f16/bf16 under f32
    /// activations, a 16-bit store, which is never combined with a quantised cache (both define
    /// the stored row; FP_CONTRACT_KV_DTYPE.md, "Rule: exclusive with quantised storage").
    pub fn check_activation(&self, act: Dtype) -> Result<()> {
        match (self.store_dtype, self.quant) {
            (Some(Dtype::F32), _) if act != Dtype::F32 => Err(invalid(format!(
                "KV store dtype F32 under {act:?} activations: an f32 store needs f32 activations (the embedding's dtype; f32 for a quantised GGUF embedding); this model's cache stores {act:?}"
            ))),
            (Some(dt), _) if !kv_dtype_ok(act, dt) => Err(invalid(format!(
                "KV store dtype {dt:?} under {act:?} activations: a {dt:?} store needs f32 activations (the embedding's dtype; f32 for a quantised GGUF embedding) or {dt:?} ones; this model's cache stores {act:?}"
            ))),
            (Some(dt), Some(q)) if dt != act => Err(invalid(format!(
                "KV store dtype {dt:?} with a quantised cache ({q:?}): both define how a cached row is stored, so they are mutually exclusive; use one"
            ))),
            _ => Ok(()),
        }
    }
}

impl crate::nn::LlamaModel {
    /// The activation dtype: the embedding's dtype (f32 for a GGUF model whose embedding is
    /// quantised, F16/BF16 for an F16/BF16 embedding; the weights' or scales' dtype for
    /// safetensors). With `KvCacheConfig { store_dtype: Some(m.activation_dtype()),
    /// ..Default::default() }` and `AttnImpl::Exact`, a cached forward's rows equal the
    /// cacheless [`crate::nn::LlamaModel::hidden_states`] path bit for bit.
    pub fn activation_dtype(&self) -> Dtype {
        // Nemotron-H / LFM2 compute their mixers and routing in f32: residual stream is f32 whatever the file's dtype
        if self.f32_residual || self.arch_caps().kv.forces_f32_residual { Dtype::F32 } else { crate::linear::activation_dtype(self.embed.linear()) }
    }
}

impl KvCache {
    pub(crate) fn slot_layout(&self, i: usize) -> KvLayout {
        match self.layer_layouts[i] {
            super::LayerLayout::Full => self.config.layout(),
            super::LayerLayout::SwaRing { window, ring } => KvLayout { sinks: 0, window, ring },
        }
    }

    pub(crate) fn layer_max_rows(&self, i: usize) -> usize {
        let layout = self.slot_layout(i);
        if layout.ring > 0 { layout.sinks as usize + layout.ring as usize } else { usize::MAX }
    }

    pub(crate) fn has_swa_rings(&self) -> bool {
        self.layer_layouts.iter().any(|layout| matches!(layout, super::LayerLayout::SwaRing { .. }))
    }

    pub(crate) fn ring_chunk_cap(&self) -> Option<usize> {
        self.layer_layouts.iter().filter_map(|layout| match *layout {
            super::LayerLayout::Full => None,
            super::LayerLayout::SwaRing { window, ring } => Some(ring.saturating_sub(window) as usize + 1),
        }).min()
    }

    pub(crate) fn forward_chunk(&self) -> Option<usize> {
        self.config.chunk().into_iter().chain(self.ring_chunk_cap()).min()
    }

    fn check_slot_chunk(&self, i: usize, t: usize) -> Result<()> {
        if let super::LayerLayout::SwaRing { window, ring } = self.layer_layouts[i]
            && t > ring.saturating_sub(window) as usize + 1
        {
            return Err(invalid(format!("SWA ring of {ring} rows cannot serve {t} query rows with window {window}")));
        }
        Ok(())
    }

    /// Oldest position potentially evicted by appends, including rejected rows.
    pub(crate) fn ring_end(&self) -> usize {
        self.len.max(self.ring_highwater)
    }

    /// Gather a logical key interval in row order. Any evicted leading rows are masked by the
    /// caller; zero-fill them to preserve the attention schedule's alignment.
    pub(crate) fn layer_rows(&self, i: usize, store: &Array, start: usize, end: usize) -> Result<Array> {
        let layout = self.slot_layout(i);
        if layout.ring == 0 || end.max(self.ring_end()) <= layout.ring as usize {
            return store.try_slice(2, start, end);
        }
        let retained = start.max(end.max(self.ring_end()).saturating_sub(layout.ring as usize));
        let mut parts = Vec::new();
        if retained > start {
            let sh = store.shape();
            parts.push(Array::scalar(0.0, store.device())?.try_astype(store.dtype())?
                .try_broadcast_to(&[sh[0], sh[1], retained - start, sh[3]])?);
        }
        for (row, len) in super::row_runs(layout, retained, end) {
            parts.push(store.try_slice(2, row, row + len)?);
        }
        if parts.len() == 1 {
            Ok(parts.swap_remove(0))
        } else {
            Array::try_concatenate(&parts.iter().collect::<Vec<_>>(), 2)
        }
    }

    /// Append new K/V rows (`[1, Hkv, T, D]`) into single-plane layer `i` (dense / affine Q8/Q4).
    pub(crate) fn append_kv_raw(&self, i: usize, k: &Array, v: &Array) -> Result<(Array, Array)> {
        self.check_slot_chunk(i, k.shape()[2])?;
        self.write_kv_raw(i, k, v)
    }

    /// Commit the suffix of a whole image after its attention has used the temporary full chunk.
    pub(crate) fn append_swa_image(&self, i: usize, k: &Array, v: &Array) -> Result<(Array, Array)> {
        self.check_attend_preconditions(k.shape()[2], self.slot_layout(i).window, crate::AttnImpl::Exact)?;
        self.write_kv_raw(i, k, v)
    }

    fn write_kv_raw(&self, i: usize, k: &Array, v: &Array) -> Result<(Array, Array)> {
        let cfg = &self.config;
        let lq = self.effective_layer_quant(i);
        let (offset, t) = (self.len.saturating_sub(self.trunk_len), k.shape()[2]);
        let (need, hkv) = (offset + t, k.shape()[1]);
        let layout = self.slot_layout(i);
        let (kn, vn) = match lq {
            Some(qz) => (k.try_kv_quantize(qz)?, v.try_kv_quantize(qz)?),
            None => (self.store_rows(k)?, self.store_rows(v)?),
        };
        let target = if self.shared_trunk.is_some() {
            cfg.rows_at(need.max(self.reserve.saturating_sub(self.trunk_len)))
        } else {
            self.rows_at(need).min(self.layer_max_rows(i))
        };
        let fit = need.min(self.layer_max_rows(i));
        let append = |buf: Option<&Array>, new: &Array| -> Result<Array> {
            let mut store = match buf {
                Some(b) if b.shape()[2] >= fit && (self.reserve == 0 || b.shape()[2] >= target) && (layout.ring > 0 || b.shape()[2] <= target || !b.is_shared_beyond(2)) => b.clone(),
                _ => {
                    let w = new.shape()[3];
                    let zero = if new.dtype() == Dtype::U32 {
                        Array::from_indices(&[0], &[1, 1, 1, 1], new.device())?
                    } else {
                        Array::scalar(0.0, new.device())?.try_astype(new.dtype())?
                    };
                    let (s, r) = (layout.sinks as usize, layout.ring as usize);
                    let old = buf.map_or(0, |b| offset.min(b.shape()[2]));
                    if old == offset && (r == 0 || need <= s + r) {
                        let mut parts = vec![];
                        if let Some(b) = buf.filter(|_| old > 0) {
                            parts.push(b.try_slice(2, 0, old)?);
                        }
                        parts.push(new.clone());
                        if target > need {
                            parts.push(zero.try_broadcast_to(&[1, hkv, target - need, w])?);
                        }
                        let refs: Vec<&Array> = parts.iter().collect();
                        return Array::try_concatenate(&refs, 2);
                    }
                    let zeros = zero.try_broadcast_to(&[1, hkv, target, w])?.try_contiguous()?;
                    match buf {
                        Some(b) if offset > 0 => Array::try_write_slice(&zeros, &b.try_slice(2, 0, offset.min(b.shape()[2]))?, 2, 0)?,
                        _ => zeros,
                    }
                }
            };
            // A whole-image chunk can exceed the ring capacity. Only its last ring rows survive.
            let start = match self.layer_layouts[i] {
                super::LayerLayout::SwaRing { ring, .. } => offset.max(need.saturating_sub(ring as usize)),
                super::LayerLayout::Full => offset,
            };
            let mut src = start - offset;
            for (row, n) in super::row_runs(layout, start, need) {
                store = Array::try_write_slice(&store, &new.try_slice(2, src, src + n)?, 2, row)?;
                src += n;
            }
            Ok(store)
        };
        let (pk, pv) = match &self.layers[i] {
            Some((KvPlane::Single(a), KvPlane::Single(b))) => (Some(a), Some(b)),
            None => (None, None),
            Some(_) => return Err(Error::Internal("append_kv_raw called on TQ4 layer".into())),
        };
        Ok((append(pk, &kn)?, append(pv, &vn)?))
    }

    pub(super) fn capture_swa_pair(&self, i: usize) -> Result<LinearBlob> {
        let (k, v) = self.stores(i).ok_or_else(|| Error::Internal("missing SWA ring at checkpoint".into()))?;
        let layout = self.slot_layout(i);
        let start = self.len.saturating_sub(layout.window as usize)
            .max(self.ring_end().saturating_sub(layout.ring as usize));
        Ok(LinearBlob {
            conv: HostTensorBlob::capture(&self.layer_rows(i, k, start, self.len)?)?,
            s: HostTensorBlob::capture(&self.layer_rows(i, v, start, self.len)?)?,
        })
    }

    pub(super) fn valid_swa_pair(&self, i: usize, len: usize, pair: Option<&LinearBlob>) -> bool {
        let (Some((k, v)), Some(pair)) = (self.stores(i), pair) else { return false };
        let layout = self.slot_layout(i);
        let valid = |store: &Array, blob: &HostTensorBlob| match blob.shape.as_slice() {
            [_, _, rows, _] => *rows >= len.min(layout.window.saturating_sub(1) as usize)
                && *rows <= len.min(layout.ring as usize)
                && blob.validate_against(store.dtype(), &[store.shape()[0], store.shape()[1], *rows, store.shape()[3]]),
            _ => false,
        };
        valid(k, &pair.conv) && valid(v, &pair.s) && pair.conv.shape[2] == pair.s.shape[2]
    }

    pub(super) fn restore_swa_pairs(&self, len: usize, pairs: &[Option<LinearBlob>], device: Device) -> Result<(Vec<(usize, KvLayer)>, usize)> {
        let mut layers = Vec::new();
        let mut highwater = 0;
        for (i, pair) in pairs.iter().enumerate() {
            let (layout, Some(pair)) = (self.slot_layout(i), pair) else { continue };
            if layout.ring == 0 {
                continue;
            }
            let ring = layout.ring as usize;
            let start = len - pair.conv.shape[2];
            let restore = |blob: &HostTensorBlob| -> Result<KvPlane> {
                let source = blob.restore(device)?;
                let sh = source.shape();
                let zero = Array::scalar(0.0, device)?.try_astype(source.dtype())?;
                let mut dest = zero.try_broadcast_to(&[sh[0], sh[1], len.min(ring), sh[3]])?.try_contiguous()?;
                let mut at = 0;
                for (row, rows) in super::row_runs(layout, start, len) {
                    dest = Array::try_write_slice(&dest, &source.try_slice(2, at, at + rows)?, 2, row)?;
                    at += rows;
                }
                dest.eval()?;
                Ok(KvPlane::Single(dest))
            };
            if start > 0 {
                highwater = highwater.max(start + ring);
            }
            layers.push((i, (restore(&pair.conv)?, restore(&pair.s)?)));
        }
        Ok((layers, highwater))
    }

    /// An empty cache for model `m` in mode `config` (`LlamaModel::new_cache_with`): the mode
    /// validated against the model's head dim and activation dtype.
    pub(crate) fn for_model(m: &crate::nn::LlamaModel, config: KvCacheConfig) -> Result<KvCache> {
        if m.qwen4.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Qwen4 lightning-indexer sparse attention (QSA) does not support sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.llama4.as_ref().is_some_and(|l4| l4.config.attn_chunk_size > 0) && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Llama 4 chunked iRoPE does not support sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.inkling2.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Inkling 2 hybrid local/global relative attention does not support external sliding-window or quantised KV cache modes".into(),
            ));
        }
        if m.muse.as_ref().is_some_and(|mu| mu.config.sliding_window > 0 && mu.config.is_swa.iter().any(|&s| s))
            && (config.window.is_some() || config.quant.is_some())
        {
            return Err(crate::Error::Unsupported(
                "Muse-Glimmer per-layer sliding-window attention does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if m.gemma4.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "Gemma 4 heterogeneous SWA / global-512 attention does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if m.nemochonk.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "NemoChonk Sparse-MQA + DSA does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if (m.deepseek2.is_some() || m.glm5.is_some()) && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "mla_append: sliding-window and quantized MLA latent caches are not yet supported".into(),
            ));
        }
        if m.gpt_oss.is_some() && (config.window.is_some() || config.quant.is_some()) {
            return Err(crate::Error::Unsupported(
                "gpt-oss sink attention does not support --kv-window or --kv-quant cache overrides".into(),
            ));
        }
        if let Some(why) = m.swa_cache_unsupported(&config) {
            return Err(crate::Error::Unsupported(why));
        }
        config.validate(m.config.head_dim)?;
        config.check_activation(m.activation_dtype())?;
        let (cache, valid) = Self::init_model_layout(m, config);
        if !valid {
            return Err(Error::Unsupported("SWA ring exceeds 2^32-1 rows".into()));
        }
        Ok(cache)
    }

    pub(crate) fn init_model_layout(m: &crate::nn::LlamaModel, config: KvCacheConfig) -> (KvCache, bool) {
        let mut cache = KvCache::new(m.cache_layers(), config);
        let mut valid = true;
        for (i, slot) in cache.layer_layouts.iter_mut().enumerate() {
            let window = if let Some(g4) = &m.gemma4 {
                g4.config.is_swa.get(i).copied().unwrap_or(false).then_some(g4.config.sliding_window)
            } else if let Some(mu) = &m.muse {
                mu.config.is_swa.get(i).copied().unwrap_or(false).then_some(mu.config.sliding_window)
            } else if let Some(ink) = &m.inkling2 {
                ink.config.slot_is_swa(i).then_some(ink.config.sliding_window)
            } else {
                None
            };
            if let Some(window) = window.filter(|&w| w != 0) {
                match (u32::try_from(window), u32::try_from(super::swa_ring_rows(window, config.prefill_chunk))) {
                    (Ok(window), Ok(ring)) => *slot = super::LayerLayout::SwaRing { window, ring },
                    _ => valid = false,
                }
            }
        }
        cache.allow_shared_trunk = !cache.has_swa_rings() && m.supports_shared_kv_trunk()
            && config.window.is_none()
            && config.quant.is_none()
            && config.store_dt(m.activation_dtype()) == Dtype::F16;
        if let Some(boundary) = m.tq4_boundary() {
            cache.tq4_boundary = boundary;
        }
        (cache, valid)
    }

    /// A call's new K or V rows as the cache stores them: rounded to a 16-bit store dtype
    /// (`astype`, the contract's RNE; the bf16 default under f32 activations), or unchanged (no
    /// node) when the store dtype is the activation dtype.
    pub(crate) fn store_rows(&self, x: &Array) -> Result<Array> {
        x.try_astype(self.config().store_dt(x.dtype()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvcache::KvQuant;

    #[test]
    fn parse_and_names() {
        assert_eq!(parse_kv_dtype("bf16").unwrap(), Some(Dtype::BF16));
        assert_eq!(parse_kv_dtype("f16").unwrap(), Some(Dtype::F16));
        assert_eq!(parse_kv_dtype("none").unwrap(), None);
        assert_eq!((parse_kv_dtype("fp16").unwrap(), parse_kv_dtype("half").unwrap()), (Some(Dtype::F16), Some(Dtype::F16)));
        assert_eq!((parse_kv_dtype("f32").unwrap(), parse_kv_dtype("default").unwrap()), (Some(Dtype::F32), None));
        assert!(parse_kv_dtype("q8").is_err() && parse_kv_dtype("f64").is_err());
        // the default: bf16 for an unquantised f32-activation cache; Some(F32) opts out; a
        // quantised cache and 16-bit models keep the activation dtype
        let d = KvCacheConfig::default();
        assert_eq!((d.store_dt(Dtype::F32), d.store_dt(Dtype::BF16), d.store_dt(Dtype::F16)), (Dtype::BF16, Dtype::BF16, Dtype::F16));
        assert_eq!(KvCacheConfig { store_dtype: Some(Dtype::F32), ..d }.store_dt(Dtype::F32), Dtype::F32);
        assert_eq!(KvCacheConfig { quant: Some(KvQuant::Q8), ..d }.store_dt(Dtype::F32), Dtype::F32);
        assert_eq!(kernel_dt(Dtype::F32, Dtype::F32), "f32");
        assert_eq!(kernel_dt(Dtype::BF16, Dtype::BF16), "bf16");
        assert_eq!(kernel_dt(Dtype::F32, Dtype::BF16), "f32_kvbf16");
        assert_eq!(kernel_dt(Dtype::F32, Dtype::F16), "f32_kvf16");
        assert!(kv_dtype_ok(Dtype::F32, Dtype::F16) && kv_dtype_ok(Dtype::BF16, Dtype::BF16));
        assert!(!kv_dtype_ok(Dtype::BF16, Dtype::F16) && !kv_dtype_ok(Dtype::F16, Dtype::F32) && !kv_dtype_ok(Dtype::F32, Dtype::U32));
    }

    /// The user's rule: an explicit 16-bit store is mutually exclusive with every quantised
    /// cache (Q8, and the Q4 experiment), refused at cache creation with the reason; a store
    /// dtype equal to the activation dtype combines with quantisation (whose packed rows are
    /// the representation); a 16-bit store needs f32 activations or its own.
    #[test]
    fn refusals() {
        for dt in [Dtype::F16, Dtype::BF16] {
            for q in [KvQuant::Q8, KvQuant::Q4] {
                for window in [None, Some(64)] {
                    let cfg = KvCacheConfig { store_dtype: Some(dt), quant: Some(q), window, ..Default::default() };
                    cfg.validate(128).unwrap();
                    let e = cfg.check_activation(Dtype::F32).unwrap_err().to_string();
                    assert!(e.contains("mutually exclusive"), "{e}");
                    cfg.check_activation(dt).unwrap(); // the activation dtype: the default mode
                }
            }
            let ok = KvCacheConfig { store_dtype: Some(dt), ..Default::default() };
            ok.validate(128).unwrap();
            ok.check_activation(Dtype::F32).unwrap();
            for act in [Dtype::F16, Dtype::BF16] {
                let r = ok.check_activation(act);
                assert_eq!(r.is_ok(), act == dt, "{dt:?} under {act:?}");
            }
            assert!(KvCacheConfig { store_dtype: Some(Dtype::F32), ..Default::default() }.check_activation(dt).is_err());
        }
        let u = KvCacheConfig { store_dtype: Some(Dtype::U32), ..Default::default() };
        assert!(u.validate(128).is_err());
        KvCacheConfig::default().validate(128).unwrap();
    }

    #[test]
    fn parse_tq4_and_refusals() {
        assert_eq!(parse_kv_quant("none").unwrap(), None);
        assert_eq!(parse_kv_quant("q8").unwrap(), Some(KvQuant::Q8));
        assert_eq!(parse_kv_quant("q4").unwrap(), Some(KvQuant::Q4));
        assert_eq!(parse_kv_quant("tq4").unwrap(), Some(KvQuant::Tq4));
        assert_eq!(parse_kv_quant("tq-k8v4").unwrap(), Some(KvQuant::TqK8V4));

        // Pinned §3 bad-quant string
        let bad = parse_kv_quant("q6").unwrap_err();
        assert!(
            matches!(&bad, Error::InvalidArgument(m) if m == "KV storage \"q6\": expected none, q8, q4, tq4 or tq-k8v4"),
            "{bad:?}"
        );

        // Pinned §3 --kv-tq4-protect-boundaries without TQ4
        for q in [None, Some(KvQuant::Q8), Some(KvQuant::Q4)] {
            validate_tq4_protect_flag(false, q).unwrap();
            let err = validate_tq4_protect_flag(true, q).unwrap_err();
            assert!(
                matches!(&err, Error::InvalidArgument(m) if m == ERR_TQ4_PROTECT_REQUIRES_TQ4),
                "{q:?}: {err:?}"
            );
        }
        for q in [Some(KvQuant::Tq4), Some(KvQuant::TqK8V4)] {
            validate_tq4_protect_flag(false, q).unwrap();
            validate_tq4_protect_flag(true, q).unwrap();
        }

        // store_dtype exclusion on Tq4 and TqK8V4 (verbatim kvcache/store.rs message)
        for q in [KvQuant::Tq4, KvQuant::TqK8V4] {
            for dt in [Dtype::BF16, Dtype::F16] {
                let cfg = KvCacheConfig { store_dtype: Some(dt), quant: Some(q), ..Default::default() };
                cfg.validate(128).unwrap();
                let err = cfg.check_activation(Dtype::F32).unwrap_err().to_string();
                assert!(err.contains("mutually exclusive"), "{err}");
                cfg.check_activation(dt).unwrap();
            }
            // for_draft strips TQ4 and avoids store_dt(F32) widening trap
            let tq_cfg = KvCacheConfig { quant: Some(q), tq4_protect_boundaries: true, ..Default::default() };
            let draft_cfg = tq_cfg.for_draft();
            assert_eq!(draft_cfg.quant, None);
            assert!(!draft_cfg.tq4_protect_boundaries);
            assert_eq!(draft_cfg.store_dt(Dtype::F32), Dtype::BF16);
            assert!(matches!(
                reject_tq4_draft_or_mtp(&tq_cfg),
                Err(Error::InvalidArgument(ref m)) if m == ERR_DRAFT_MTP_TQ4
            ));
            reject_tq4_draft_or_mtp(&draft_cfg).unwrap();
        }
        // for_draft preserves non-TQ4 modes
        let q8_cfg = KvCacheConfig { quant: Some(KvQuant::Q8), ..Default::default() };
        assert_eq!(q8_cfg.for_draft().quant, Some(KvQuant::Q8));
    }
}
