//! OOB-`NaN`-safe 2-bucket MoE dispatch (`[Core (0..E_core) | Extension (E_core..E_tot)]`) and
//! static 1-launch homogeneous collapse helpers (`approved-spec.md` §2).

use super::{Experts, MAX_EXPERTS};
use crate::{Array, Device, Dtype, Error, GgufWeight, MatmulImpl, Result};

/// Two-bucket MoE projection `[core (0..E_core) | extra (E_core..E_tot)]`.
///
/// All gathered MoE kernels emit canonical `NaN` (`0x7fc00000`) for out-of-range expert IDs, so
/// naive `y_A + y_B` poisons outputs. Routing through a precomputed `[E_tot, 3]` `U32` lookup
/// table (`[is_ext, idx_a, idx_b]`) + `Array::try_where(&is_ext, &y_b, &y_a)` is 100% lazy,
/// zero-shader, OOB-`NaN`-safe, and bit-identical across GPU and CPU.
#[derive(Clone)]
pub struct SplitExperts {
    pub core: Box<Experts>,
    pub extra: Box<Experts>,
    /// Precomputed `[E_tot, 3]` `U32` LUT: row `e` holds `[is_ext (0|1), idx_a, idx_b]`.
    lut: Array,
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
        let mut table = Vec::with_capacity(e_tot * 3);
        for e in 0..e_core {
            table.push(0u32);
            table.push(e as u32);
            table.push(u32::MAX);
        }
        for e in 0..e_extra {
            table.push(1u32);
            table.push(u32::MAX);
            table.push(e as u32);
        }
        let lut = Array::from_indices(&table, &[e_tot, 3], device)?;
        Ok(Self {
            core: Box::new(core),
            extra: Box::new(extra),
            lut,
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
        v
    }

    /// OOB-`NaN`-safe 2-bucket forward: `y = where(is_ext, y_B, y_A)`.
    pub fn forward_with(&self, x: &Array, idx: &Array, mm: MatmulImpl) -> Result<Array> {
        let &[t, k] = idx.shape() else {
            return Err(Error::InvalidArgument(format!(
                "SplitExperts expects 2-D idx [T, k], got {:?}",
                idx.shape()
            )));
        };
        let mapped = self.lut.try_take_rows(idx)?;
        let is_ext = mapped.try_slice(2, 0, 1)?;
        let idx_a = mapped.try_slice(2, 1, 2)?.try_reshape(&[t, k])?;
        let idx_b = mapped.try_slice(2, 2, 3)?.try_reshape(&[t, k])?;
        let y_a = self.core.forward_with(x, &idx_a, mm)?;
        let mut y_b = self.extra.forward_with(x, &idx_b, mm)?;
        if y_b.dtype() != y_a.dtype() {
            y_b = y_b.try_astype(y_a.dtype())?;
        }
        Array::try_where(&is_ext, &y_b, &y_a)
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

/// Statically collapse homogeneous `[core, extra]` into a single 1-launch `Experts` (`Dense` or `Gguf`),
/// or wrap them in an OOB-`NaN`-safe `Experts::Split` when formats differ or autograd is tracing.
/// Returns `(combined, collapsed_to_single_launch)`.
pub fn combine_experts(core: Experts, extra: Experts, device: Device) -> Result<(Experts, bool)> {
    let e_tot = core
        .num_experts()
        .checked_add(extra.num_experts())
        .ok_or_else(|| Error::InvalidArgument("extent: expert count overflow".into()))?;
    if e_tot > MAX_EXPERTS {
        return Err(Error::Unsupported(format!(
            "extent: REFUSED: virtual expert count {e_tot} exceeds MAX_EXPERTS ({MAX_EXPERTS})"
        )));
    }
    if can_collapse_homogeneous(&core, &extra) {
        match (core, extra) {
            (Experts::Dense { w: a }, Experts::Dense { w: b }) => {
                let merged = Array::try_concatenate(&[&a, &b], 0)?.try_contiguous()?;
                crate::eval(&[&merged])?;
                return Ok((Experts::Dense { w: merged }, true));
            }
            (Experts::Gguf { w: a }, Experts::Gguf { w: b }) => {
                let merged = GgufWeight::try_concat_experts(&[&a, &b])?;
                return Ok((Experts::Gguf { w: merged }, true));
            }
            (c, e) => {
                return Ok((Experts::Split(SplitExperts::new(c, e, device)?), false));
            }
        }
    }
    Ok((Experts::Split(SplitExperts::new(core, extra, device)?), false))
}

/// Forward helper for `NemoChonk` F32-accumulation `Experts::Split`.
pub(crate) fn forward_split_f32(
    s: &SplitExperts,
    x: &Array,
    idx: &Array,
    mm: MatmulImpl,
) -> Result<Array> {
    let out = s.forward_with(x, idx, mm)?;
    if out.dtype() == Dtype::F32 {
        Ok(out)
    } else {
        out.try_astype(Dtype::F32)
    }
}
