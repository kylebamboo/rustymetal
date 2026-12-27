//! OOB-`NaN`-safe 2-bucket MoE dispatch (`[Core (0..E_core) | Extension (E_core..E_tot)]`) and
//! static 1-launch homogeneous collapse helpers (`approved-spec.md` §2).

use super::{Experts, MAX_EXPERTS};
use crate::nn::Linear;
use crate::{Array, Device, Dtype, Error, GgufWeight, MatmulImpl, Result};

/// Two-bucket MoE projection `[core (0..E_core) | extra (E_core..E_tot)]`.
///
/// All gathered MoE kernels emit canonical `NaN` (`0x7fc00000`) for out-of-range expert IDs, so
/// naive `y_A + y_B` poisons outputs. Routing through a precomputed `[E_tot, 4]` `U32` lookup
/// table (`[is_core, is_ext, idx_a, idx_b]`) + OOB `u32::MAX` guard + `Array::try_where(&is_ext, &y_b, &y_a)`
/// is 100% lazy, zero-shader, OOB-`NaN`-safe (including `idx >= E_tot` -> canonical `NaN`), and
/// bit-identical across GPU and CPU.
#[derive(Clone)]
pub struct SplitExperts {
    pub core: Box<Experts>,
    pub extra: Box<Experts>,
    /// Precomputed `[E_tot, 4]` `U32` LUT: row `e` holds `[is_core, is_ext, idx_a, idx_b]`.
    lut: Array,
    /// Constant `[1, 1]` `U32` `[u32::MAX]` sentinel for OOB canonical-`NaN` routing.
    oob: Array,
}

impl SplitExperts {
    /// Build a 2-bucket split expert projection over `core` (`0..E_core`) and `extra` (`E_core..E_tot`).
    pub fn new(core: Experts, extra: Experts, device: Device) -> Result<Self> {
        let e_core = core.num_experts();
        let e_extra = extra.num_experts();
        if e_core == 0 || e_extra == 0 {
            return Err(Error::InvalidArgument(format!(
                "SplitExperts requires non-empty core ({e_core}) and extra ({e_extra})"
            )));
        }
        let e_tot = e_core
            .checked_add(e_extra)
            .ok_or_else(|| Error::InvalidArgument("SplitExperts: expert count overflow".into()))?;
        if e_tot > MAX_EXPERTS {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: virtual expert count {e_tot} exceeds MAX_EXPERTS ({MAX_EXPERTS})"
            )));
        }
        if core.dims() != extra.dims() {
            return Err(Error::InvalidArgument(format!(
                "SplitExperts: core dims {:?} != extra dims {:?}",
                core.dims(),
                extra.dims()
            )));
        }
        let mut table = Vec::with_capacity(e_tot * 4);
        for e in 0..e_core {
            table.push(1u32);
            table.push(0u32);
            table.push(e as u32);
            table.push(u32::MAX);
        }
        for e in 0..e_extra {
            table.push(0u32);
            table.push(1u32);
            table.push(u32::MAX);
            table.push(e as u32);
        }
        let lut = Array::from_indices(&table, &[e_tot, 4], device)?;
        let oob = Array::from_indices(&[u32::MAX], &[1, 1], device)?;
        Ok(Self {
            core: Box::new(core),
            extra: Box::new(extra),
            lut,
            oob,
        })
    }

    pub fn num_experts(&self) -> usize {
        self.core.num_experts().saturating_add(self.extra.num_experts())
    }

    pub fn dims(&self) -> (usize, usize) {
        self.core.dims()
    }

    pub fn arrays(&self) -> Vec<Array> {
        let mut v = self.core.arrays();
        v.extend(self.extra.arrays());
        v.push(self.lut.clone());
        v.push(self.oob.clone());
        v
    }

    /// Collect trainable Bucket B dense leaf arrays (`extra` when `Experts::Dense` or nested `Split`).
    pub(crate) fn collect_dense_extra_leaves(&self, out: &mut Vec<Array>) {
        match self.extra.as_ref() {
            Experts::Dense { w } => out.push(w.clone()),
            Experts::Split(inner) => inner.collect_dense_extra_leaves(out),
            _ => {}
        }
    }

    /// Map global 2-D `idx [T, k]` into `(is_ext [T, k, 1], idx_a [T, k], idx_b [T, k])` where
    /// any out-of-range `idx >= E_tot` produces `idx_a = u32::MAX`, `idx_b = u32::MAX` so both
    /// buckets emit canonical `NaN`.
    fn map_indices(&self, idx: &Array) -> Result<(Array, Array, Array)> {
        let &[t, k] = idx.shape() else {
            return Err(Error::InvalidArgument(format!(
                "SplitExperts expects 2-D idx [T, k], got {:?}",
                idx.shape()
            )));
        };
        let mapped = self.lut.try_take_rows(idx)?;
        let is_core = mapped.try_slice(2, 0, 1)?.try_reshape(&[t, k])?;
        let is_ext = mapped.try_slice(2, 1, 2)?;
        let is_ext_2d = is_ext.try_reshape(&[t, k])?;
        let idx_a_raw = mapped.try_slice(2, 2, 3)?.try_reshape(&[t, k])?;
        let idx_b_raw = mapped.try_slice(2, 3, 4)?.try_reshape(&[t, k])?;
        let idx_a = Array::try_where(&is_core, &idx_a_raw, &self.oob)?;
        let idx_b = Array::try_where(&is_ext_2d, &idx_b_raw, &self.oob)?;
        Ok((is_ext, idx_a, idx_b))
    }

    /// OOB-`NaN`-safe 2-bucket forward with a caller-supplied bucket evaluator (used by both
    /// standard `forward_with` and `NemoChonk` F32-accumulation `experts_forward_f32`).
    pub(crate) fn forward_with_fn<F>(&self, x: &Array, idx: &Array, mut eval_fn: F) -> Result<Array>
    where
        F: FnMut(&Experts, &Array, &Array) -> Result<Array>,
    {
        if crate::grad::is_tracing() {
            return Err(Error::Unsupported(
                "SplitExperts autograd VJP is unsupported in Slice 1a (requires Slice 1b custom VJP)".into(),
            ));
        }
        let (is_ext, idx_a, idx_b) = self.map_indices(idx)?;
        let y_a = eval_fn(&self.core, x, &idx_a)?;
        let mut y_b = eval_fn(&self.extra, x, &idx_b)?;
        if y_b.dtype() != y_a.dtype() {
            y_b = y_b.try_astype(y_a.dtype())?;
        }
        Array::try_where(&is_ext, &y_b, &y_a)
    }

    /// OOB-`NaN`-safe 2-bucket forward: `y = where(is_ext, y_B, y_A)`.
    ///
    /// During reverse-mode tracing (`grad::is_tracing()`), registers a custom VJP that masks
    /// incoming cotangents per bucket (`g_A = where(is_ext, 0, g)` with `need_w = false`,
    /// `g_B = where(is_ext, g, 0)` with `need_w = true`) and merges `dx = where(is_ext, dx_B, dx_A)`
    /// so canonical `NaN`s from OOB bucket indices never poison `dx` or `dW_B`
    /// (`docs/FP_CONTRACT_EXTENT.md` §6).
    pub fn forward_with(&self, x: &Array, idx: &Array, mm: MatmulImpl) -> Result<Array> {
        if !crate::grad::is_tracing() {
            return self.forward_with_fn(x, idx, |bucket, x, i| eval_bucket(bucket, x, i, mm));
        }
        let (is_ext, idx_a, idx_b) = self.map_indices(idx)?;
        let y_a = eval_bucket(&self.core, x, &idx_a, mm)?;
        let y_a_dt = y_a.dtype();
        let mut y_b = eval_bucket(&self.extra, x, &idx_b, mm)?;
        if y_b.dtype() != y_a_dt {
            y_b = y_b.try_astype(y_a_dt)?;
        }
        let out = Array::try_where(&is_ext, &y_b, &y_a)?;
        let w_b = match self.extra.as_ref() {
            Experts::Dense { w } => Some(w.clone()),
            _ => None,
        };
        let mut custom_ins = vec![x.clone()];
        if let Some(ref w) = w_b {
            custom_ins.push(w.clone());
        }
        let x_cap = x.clone();
        let w_b_cap = w_b.clone();
        let core_cap = (*self.core).clone();
        let extra_cap = (*self.extra).clone();
        crate::grad::register_custom_vjp(&out, custom_ins, move |g, active| {
            let need_x = active.contains(&x_cap.ptr_id());
            let need_w_b = w_b_cap.as_ref().is_some_and(|w| active.contains(&w.ptr_id()));
            let n_in = 1 + usize::from(w_b_cap.is_some());
            if !need_x && !need_w_b {
                return Ok(vec![None; n_in]);
            }
            let zero = Array::scalar(0.0, g.device())?.try_astype(g.dtype())?;
            let g_a = Array::try_where(&is_ext, &zero, g)?;
            let g_b = Array::try_where(&is_ext, g, &zero)?;

            let dx_a = if need_x {
                let core_c = core_cap.clone();
                let idx_a_c = idx_a.clone();
                let (_, gs) = crate::grad::vjp(
                    move |p| Ok(vec![eval_bucket(&core_c, &p[0], &idx_a_c, mm)?]),
                    std::slice::from_ref(&x_cap),
                    std::slice::from_ref(&g_a),
                )?;
                Some(gs.into_iter().next().ok_or_else(|| Error::Internal("SplitExperts VJP missing dx_A".into()))?)
            } else {
                None
            };

            let (dx_b, dw_b) = if let Some(ref wb) = w_b_cap {
                let idx_b_c = idx_b.clone();
                let primals = [x_cap.clone(), wb.clone()];
                let (_, gs) = crate::grad::vjp(
                    move |p| {
                        let ex = Experts::Dense { w: p[1].clone() };
                        let mut yb = eval_bucket(&ex, &p[0], &idx_b_c, mm)?;
                        if yb.dtype() != y_a_dt {
                            yb = yb.try_astype(y_a_dt)?;
                        }
                        Ok(vec![yb])
                    },
                    &primals,
                    std::slice::from_ref(&g_b),
                )?;
                let mut it = gs.into_iter();
                (
                    if need_x { it.next() } else { let _ = it.next(); None },
                    if need_w_b { it.next() } else { None },
                )
            } else if need_x {
                let extra_c = extra_cap.clone();
                let idx_b_c = idx_b.clone();
                let (_, gs) = crate::grad::vjp(
                    move |p| {
                        let mut yb = eval_bucket(&extra_c, &p[0], &idx_b_c, mm)?;
                        if yb.dtype() != y_a_dt {
                            yb = yb.try_astype(y_a_dt)?;
                        }
                        Ok(vec![yb])
                    },
                    std::slice::from_ref(&x_cap),
                    std::slice::from_ref(&g_b),
                )?;
                (gs.into_iter().next(), None)
            } else {
                (None, None)
            };

            let dx = match (dx_a, dx_b) {
                (Some(a), Some(b)) => Some(Array::try_where(&is_ext, &b, &a)?),
                _ => None,
            };
            let mut res = vec![dx];
            if w_b_cap.is_some() {
                res.push(dw_b);
            }
            Ok(res)
        });
        Ok(out)
    }
}

fn eval_bucket(bucket: &Experts, x: &Array, idx: &Array, mm: MatmulImpl) -> Result<Array> {
    if let Experts::Dense { w } = bucket
        && w.dtype() != x.dtype()
        && !(x.dtype() == Dtype::F32 && matches!(w.dtype(), Dtype::F16 | Dtype::BF16))
    {
        bucket.forward_with(&x.try_astype(w.dtype())?, idx, mm)
    } else {
        bucket.forward_with(x, idx, mm)
    }
}

/// Human-readable weight format label for split-bucket info logs.
pub fn experts_format_label(ex: &Experts) -> String {
    match ex {
        Experts::Dense { w } => format!("{:?}", w.dtype()),
        Experts::Gguf { w } => w.format().name().to_owned(),
        Experts::Quantized { bits, group, .. } => format!("MLX_Q{bits}_G{group}"),
        Experts::Offloaded(_) => "offloaded".to_owned(),
        Experts::Split(s) => format!(
            "split({}+{})",
            experts_format_label(&s.core),
            experts_format_label(&s.extra)
        ),
    }
}

/// True when `core` and `extra` can be statically collapsed into a single homogeneous 1-launch
/// `Experts` stack (requires `!is_tracing()`, matching `[N, K]`, and identical dense dtype or GGUF format).
pub fn can_collapse_homogeneous(core: &Experts, extra: &Experts) -> bool {
    if crate::grad::is_tracing() || core.dims() != extra.dims() {
        return false;
    }
    match (core, extra) {
        (Experts::Dense { w: a }, Experts::Dense { w: b }) => {
            a.dtype() == b.dtype() && a.device() == b.device()
        }
        (Experts::Gguf { w: a }, Experts::Gguf { w: b }) => {
            a.format() == b.format() && a.device() == b.device()
        }
        _ => false,
    }
}

fn concat_homogeneous_run(mut run: Vec<Experts>) -> Result<Experts> {
    if run.len() == 1 {
        return run
            .pop()
            .ok_or_else(|| Error::Internal("empty homogeneous expert run".into()));
    }
    match &run[0] {
        Experts::Dense { .. } => {
            let mut ws = Vec::with_capacity(run.len());
            for ex in run {
                let Experts::Dense { w } = ex else {
                    return Err(Error::Internal("expected Dense in homogeneous run".into()));
                };
                ws.push(w);
            }
            let refs: Vec<&Array> = ws.iter().collect();
            let merged = Array::try_concatenate(&refs, 0)?.try_contiguous()?;
            crate::eval(&[&merged])?;
            Ok(Experts::Dense { w: merged })
        }
        Experts::Gguf { .. } => {
            let mut ws = Vec::with_capacity(run.len());
            for ex in run {
                let Experts::Gguf { w } = ex else {
                    return Err(Error::Internal("expected Gguf in homogeneous run".into()));
                };
                ws.push(w);
            }
            let refs: Vec<&GgufWeight> = ws.iter().collect();
            let merged = GgufWeight::try_concat_experts(&refs)?;
            Ok(Experts::Gguf { w: merged })
        }
        _ => Err(Error::Internal("non-collapsible variant in homogeneous run".into())),
    }
}

/// Statically collapse homogeneous `[core, extra]` into a single 1-launch `Experts` (`Dense` or `Gguf`),
/// or merge matching sibling extents into Bucket B (`Split(Core, concat(E1..EM))`) rather than
/// nesting `SplitExperts` trees. Returns `(combined, collapsed_to_single_launch)`.
pub fn combine_experts(core: Experts, extra: Experts, device: Device) -> Result<(Experts, bool)> {
    combine_experts_many(core, vec![extra], device)
}

/// Batch-combine `core` with `extras` in `O(M)` work:
/// - If every extra is homogeneous with `core`, collapses all `[core, extras...]` in a single
///   multi-way concat + eval (`collapsed_to_single_launch = true`).
/// - Otherwise coalesces contiguous runs of homogeneous sibling extents into single multi-way
///   concats, keeping matching heterogeneous mounts flat as `Split(Core, concat(E1..EM))`.
pub fn combine_experts_many(
    core: Experts,
    extras: Vec<Experts>,
    device: Device,
) -> Result<(Experts, bool)> {
    if extras.is_empty() {
        return Ok((core, true));
    }
    let mut e_tot = core.num_experts();
    for ex in &extras {
        e_tot = e_tot
            .checked_add(ex.num_experts())
            .ok_or_else(|| Error::InvalidArgument("extent: expert count overflow".into()))?;
    }
    if e_tot > MAX_EXPERTS {
        return Err(Error::Unsupported(format!(
            "extent: REFUSED: virtual expert count {e_tot} exceeds MAX_EXPERTS ({MAX_EXPERTS})"
        )));
    }
    if extras.iter().all(|ex| can_collapse_homogeneous(&core, ex)) {
        let mut all = Vec::with_capacity(1 + extras.len());
        all.push(core);
        all.extend(extras);
        return Ok((concat_homogeneous_run(all)?, true));
    }
    // Coalesce contiguous runs of homogeneous sibling extents before combining with `core`.
    let mut runs: Vec<Vec<Experts>> = Vec::new();
    for ex in extras {
        if let Some(last_run) = runs.last_mut()
            && can_collapse_homogeneous(&last_run[0], &ex)
        {
            last_run.push(ex);
        } else {
            runs.push(vec![ex]);
        }
    }
    let mut cur = core;
    let mut all_collapsed = true;
    for run in runs {
        if can_collapse_homogeneous(&cur, &run[0]) {
            let mut merged_in = Vec::with_capacity(1 + run.len());
            merged_in.push(cur);
            merged_in.extend(run);
            cur = concat_homogeneous_run(merged_in)?;
            continue;
        }
        all_collapsed = false;
        let run_matches_extra = matches!(&cur, Experts::Split(s) if can_collapse_homogeneous(&s.extra, &run[0]));
        if run_matches_extra {
            let Experts::Split(s) = cur else {
                return Err(Error::Internal("expected SplitExperts".into()));
            };
            let mut merged_b = Vec::with_capacity(1 + run.len());
            merged_b.push(*s.extra);
            merged_b.extend(run);
            let bucket_b = concat_homogeneous_run(merged_b)?;
            cur = Experts::Split(SplitExperts::new(*s.core, bucket_b, device)?);
        } else {
            let bucket_b = concat_homogeneous_run(run)?;
            cur = Experts::Split(SplitExperts::new(cur, bucket_b, device)?);
        }
    }
    Ok((cur, all_collapsed))
}

/// Forward a router linear, widening `h` to `F32` when `router` is dense `F32` (e.g. extended
/// with virtual MoE extents) and `h` is `BF16`/`F16`. Zero change on unmounted `BF16`/`F16` routers.
/// Dense expert dispatch (`F32` residual with `BF16`/`F16` weights stays `gather_matmul_f32`
/// during inference and uses differentiable `gather_matmul` + `try_astype(F32)` while tracing).
pub(crate) fn dense_forward_with(x: &Array, idx: &Array, w: &Array, mm: MatmulImpl) -> Result<Array> {
    if x.dtype() == Dtype::F32 && matches!(w.dtype(), Dtype::F16 | Dtype::BF16) {
        if crate::grad::is_tracing() {
            mm.gather_matmul(&x.try_astype(w.dtype())?, idx, w)?.try_astype(Dtype::F32)
        } else {
            mm.gather_matmul_f32(&x.try_astype(w.dtype())?, idx, w)
        }
    } else {
        mm.gather_matmul(x, idx, w)
    }
}

pub(crate) fn router_forward_with(router: &Linear, h: &Array, mm: MatmulImpl) -> Result<Array> {
    if let Linear::Dense { w, .. } = router
        && w.dtype() == Dtype::F32
        && h.dtype() != Dtype::F32
    {
        router.forward_with(&h.try_astype(Dtype::F32)?, mm)
    } else {
        router.forward_with(h, mm)
    }
}
