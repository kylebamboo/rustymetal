//! Saturating state and workspace costs shared by loaded and header-only preflight.

use crate::optim::{RIEMANNION_FULL_RANK, TrainerOptimizer};
use crate::{Array, Error, Result};
use kernels::metal::PAGE_SIZE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RiemannionMemory {
    pub elements: u64,
    pub staging_and_workspace_bytes: u64,
    factor_padding: u64,
    pair_padding: u64,
    clip: bool,
}

pub(crate) struct PairMemory {
    elements: u64,
    workspace: u64,
    factor_padding: u64,
    workspace_padding: u64,
}

impl RiemannionMemory {
    pub(crate) fn pair(a: &[usize], b: &[usize]) -> Result<PairMemory> {
        let ([r, input], [out, rb]) = (a, b) else {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        };
        if *r == 0 || r != rb || r > input || r > out {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        }
        let (r, input, out) = (*r as u64, *input as u64, *out as u64);
        let ri = r.saturating_mul(input);
        let ro = r.saturating_mul(out);
        let rr = r.saturating_mul(r);
        // During compression QR the old basis and momentum take one factor each.
        // The concat input, accumulated QR columns and output basis can each occupy
        // two factors (8 total). The input side also allows one transpose buffer.
        // The later tall projection keeps U, F_NS (two factors), J, U(U^T J) and K
        // (six factors) live after dropping the compression bases. Retraction keeps
        // the old basis, direction, three-factor concat and candidate factor.
        // The 36*r*r allowance covers nine (2r)-square buffers: two R matrices,
        // old core, transpose, square, cubic product, scaled cubic, scaled linear
        // term and new core. Column, absolute-value and normalization scratch
        // reserve three vectors of length max(in, out).
        let workspace = ri
            .saturating_mul(9)
            .saturating_add(ro.saturating_mul(8))
            .saturating_add(rr.saturating_mul(36))
            .saturating_add(input.max(out).saturating_mul(3))
            .saturating_mul(4);
        let padding = |n: u64| {
            let bytes = n.saturating_mul(4);
            let page = PAGE_SIZE as u64;
            bytes
                .div_ceil(page)
                .saturating_mul(page)
                .saturating_sub(bytes)
        };
        // One compression QR can retain 2*r columns. Outside that vector (or the r
        // solve rows), reserve at most 48 page tails for bases, products, projections,
        // concat operands, rank cores, and the scalar/absolute-value/reduction scratch.
        let workspace_padding = r
            .saturating_mul(2)
            .saturating_add(48)
            .saturating_mul(PAGE_SIZE as u64 - 1);
        Ok(PairMemory {
            elements: ri.saturating_add(ro),
            workspace,
            factor_padding: padding(ri).saturating_add(padding(ro)),
            workspace_padding,
        })
    }

    pub(crate) fn from_pairs(pairs: impl IntoIterator<Item = PairMemory>, clip: bool) -> Self {
        let mut summary = Self {
            elements: 0,
            staging_and_workspace_bytes: 0,
            factor_padding: 0,
            pair_padding: 0,
            clip,
        };
        for p in pairs {
            summary.elements = summary.elements.saturating_add(p.elements);
            summary.staging_and_workspace_bytes =
                summary.staging_and_workspace_bytes.max(p.workspace);
            summary.factor_padding = summary.factor_padding.saturating_add(p.factor_padding);
            summary.pair_padding = summary.pair_padding.max(p.workspace_padding);
        }
        let staging = summary.elements.saturating_mul(if clip { 12 } else { 8 });
        summary.staging_and_workspace_bytes =
            summary.staging_and_workspace_bytes.saturating_add(staging);
        summary
    }

    pub fn from_shapes<'a>(
        shapes: impl IntoIterator<Item = &'a [usize]>,
        clip: bool,
    ) -> Result<Self> {
        let shapes: Vec<_> = shapes.into_iter().collect();
        let (pairs, remainder) = shapes.as_chunks::<2>();
        if pairs.is_empty() || !remainder.is_empty() {
            return Err(Error::InvalidArgument(RIEMANNION_FULL_RANK.into()));
        }
        let pairs = pairs
            .iter()
            .map(|[a, b]| Self::pair(a, b))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self::from_pairs(pairs, clip))
    }

    /// The optimizer's moment shapes are the canonical factor shapes even before the first step.
    pub fn for_optimizer(optimizer: &TrainerOptimizer) -> Result<Option<Self>> {
        optimizer
            .riemannion()
            .map(|r| {
                Self::from_shapes(
                    r.momentum().iter().map(Array::shape),
                    r.config().grad_clip.is_some(),
                )
            })
            .transpose()
    }

    pub fn master_and_optim_bytes(self) -> u64 {
        self.elements.saturating_mul(8)
    }

    /// Extra page capacity for the optimizer's staged factors, tangent buffers and pair workspace.
    pub fn workspace_padding_bytes(self) -> u64 {
        self.factor_padding
            .saturating_mul(2 + u64::from(self.clip))
            .saturating_add(self.pair_padding)
    }

    /// Post-backward bytes absent from the probe's resident factors and momentum.
    #[doc(hidden)]
    pub fn nonresident_update_reserve(self, ema: Option<super::EmaMemoryFootprint>) -> u64 {
        let grad_and_accum_bytes = self.elements.saturating_mul(8);
        let ema_bytes = ema.map_or(0, |fp| {
            // The current shadows are materialized in the static baseline.
            fp.update_scratch_bytes.saturating_add(self.factor_padding)
        });
        grad_and_accum_bytes
            .saturating_add(self.factor_padding.saturating_mul(2))
            .saturating_add(self.staging_and_workspace_bytes)
            .saturating_add(self.workspace_padding_bytes())
            .saturating_add(ema_bytes)
    }

    /// All page capacity beyond the logical terms of Phase B, including resident factors,
    /// momentum, gradients and accumulation, and optional old/new EMA shadows.
    pub fn allocation_padding_bytes(self, ema: bool) -> u64 {
        self.factor_padding
            .saturating_mul(4 + 2 * u64::from(ema))
            .saturating_add(self.workspace_padding_bytes())
    }
}
