//! CPU reference for sparse attention over committed sealed KV planes.

mod ablation;
mod attention;
mod cache;
mod diag;
pub(crate) mod metal_ops;
#[cfg(test)]
mod metal_tests;
#[cfg(test)]
mod model_tests;
pub(super) mod moments;
pub(crate) mod route_ops;
pub(super) mod routing;
mod snapshot;
pub(crate) mod sub16_ops;
#[cfg(test)]
mod tests;

use crate::{Array, Error, Result};
use reference::tq4::{SEAL_ROWS, SINK_ROWS, check_head_dim};
use routing::{LruRouteState, SignSketchTable};
use std::mem::size_of;

#[doc(hidden)]
pub use ablation::{DyadicAblation, DyadicGqaPool, DyadicRouterSource, DyadicScoreNorm};
#[doc(hidden)]
pub use diag::DyadicDiagConfig;
pub use attention::DyadicRope;
pub(crate) use cache::DyadicCache;
use moments::DyadicSummaryNode;

/// Additive logit correction for a residual summary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DyadicDeltaMode {
    /// Use only the damped key mean.
    Off = 0,
    /// Cap the diagonal Welford variance correction at `delta_max`.
    DiagClamped = 1,
    /// Add rotational phase variance and smoothly gate by the summary's mass.
    PhaseSmooth = 2,
}

/// Block selection router for sparse sealed KV decode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum DyadicRouterMode {
    /// 4x 16-token post-RoPE F16 sub-means (1:1 per-Q-head at D=512; TILE-grouped LSE-Max otherwise).
    Sub16 = 0,
    /// Legacy 1-bit Walsh-Hadamard SimHash with KV-head LRU stickiness.
    SimHash = 1,
    /// 4x 16-token post-RoPE F16 sub-means with 4:1 GQA Tail-Anchored LSE-Max pooling.
    Sub16Group4 = 2,
}

/// Per-layer sparse decode settings. A zero budget uses only summaries for sealed rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DyadicSparseConfig {
    /// Number of sealed blocks read exactly per route group and decode step.
    pub top_k: usize,
    delta_max_bits: u32,
    delta_mode: DyadicDeltaMode,
    tau_mass_bits: u32,
    router_mode: DyadicRouterMode,
}

impl DyadicSparseConfig {
    /// Default sparse decode config: `Sub16` routing with `DyadicDeltaMode::Off` (damped-mean
    /// residual forest without variance overshoot) and `delta_max = 8.0`.
    pub fn new(top_k: usize) -> Self {
        Self {
            top_k,
            delta_max_bits: 8.0_f32.to_bits(),
            delta_mode: DyadicDeltaMode::Off,
            tau_mass_bits: 0.01_f32.to_bits(),
            router_mode: DyadicRouterMode::Sub16,
        }
    }

    /// Select the block router (`Sub16`, `Sub16Group4`, or legacy `SimHash`).
    pub fn with_router_mode(self, router_mode: DyadicRouterMode) -> Self {
        Self { router_mode, ..self }
    }

    /// Active block router mode.
    pub fn router_mode(self) -> DyadicRouterMode {
        self.router_mode
    }

    /// Select the summary logit correction.
    pub fn with_delta_mode(self, delta_mode: DyadicDeltaMode) -> Self {
        Self { delta_mode, ..self }
    }

    /// Set the positive floor-mass scale for `PhaseSmooth`.
    pub fn try_with_tau_mass(self, tau_mass: f32) -> Result<Self> {
        if !tau_mass.is_finite() || tau_mass <= 0.0 {
            return Err(Error::InvalidArgument("dyadic tau_mass must be finite and positive".into()));
        }
        Ok(Self { tau_mass_bits: tau_mass.to_bits(), ..self })
    }

    /// Active summary logit correction.
    pub fn delta_mode(self) -> DyadicDeltaMode {
        self.delta_mode
    }

    /// Floor-mass scale for `PhaseSmooth`.
    pub fn tau_mass(self) -> f32 {
        f32::from_bits(self.tau_mass_bits)
    }

    /// Set the maximum additive score correction from a summary's diagonal variance.
    pub fn try_with_delta_max(self, delta_max: f32) -> Result<Self> {
        if !delta_max.is_finite() || delta_max < 0.0 {
            return Err(Error::InvalidArgument("dyadic delta_max must be finite and nonnegative".into()));
        }
        Ok(Self { delta_max_bits: delta_max.max(0.0).to_bits(), ..self })
    }

    /// Maximum additive score correction from summary variance.
    pub fn delta_max(self) -> f32 {
        f32::from_bits(self.delta_max_bits)
    }
}

/// Sparse decode metadata for one committed, append-only global sealed KV layer.
///
/// Keep one state per sequence and layer. Recreate the state when changing prefixes
/// or resetting the cache. The state holds metadata only and borrows the KV planes
/// during each call to [`Self::try_decode`].
pub struct DyadicLayerState {
    config: DyadicSparseConfig,
    layer: u32,
    rope: DyadicRope,
    sketches: SignSketchTable,
    routes: Vec<LruRouteState>,
    nodes: Vec<DyadicSummaryNode>,
    route_rope: Vec<u32>,
    gpu_moments: Option<(usize, Array)>,
    gpu_block_moments: Option<(usize, Array)>,
    gpu_sketches: Option<(usize, Array)>,
    gpu_sub16: Option<(usize, Array)>,
    gpu_rope: Option<Array>,
    gpu_layout: Option<(usize, Array)>,
    route_gpu: Option<Array>,
    float_cache: ablation::FloatRouterCache,
}

impl DyadicLayerState {
    /// Construct an empty reference state using the layer index used to seal K/V.
    pub fn try_new(config: DyadicSparseConfig, layer: u32, heads: usize, rope: DyadicRope) -> Result<Self> {
        check_head_dim(rope.dim()).map_err(Error::InvalidArgument)?;
        if heads == 0 || heads >= 65_536 {
            return Err(Error::InvalidArgument("dyadic KV requires 1..=65535 heads".into()));
        }
        let mut route_rope = vec![0; 2 * rope.dim()];
        for (a, b, theta) in rope.pairs() {
            route_rope[2 * a] = b as u32;
            route_rope[2 * a + 1] = (-theta).to_bits();
            route_rope[2 * b] = a as u32;
            route_rope[2 * b + 1] = theta.to_bits();
        }
        Ok(Self {
            config,
            layer,
            sketches: SignSketchTable::new(heads, rope.dim()),
            rope,
            routes: (0..heads).map(|_| LruRouteState::default()).collect(),
            nodes: Vec::new(),
            route_rope,
            gpu_moments: None,
            gpu_block_moments: None,
            gpu_sketches: None,
            gpu_sub16: None,
            gpu_rope: None,
            gpu_layout: None,
            route_gpu: None,
            float_cache: ablation::FloatRouterCache::default(),
        })
    }

    /// Count self and allocated metadata capacity in bytes, excluding KV planes and decode scratch.
    pub fn memory_bytes(&self) -> usize {
        size_of::<Self>()
            + self.rope.heap_bytes()
            + self.sketches.heap_bytes()
            + self.routes.capacity() * size_of::<LruRouteState>()
            + self.routes.iter().map(LruRouteState::heap_bytes).sum::<usize>()
            + self.nodes.capacity() * size_of::<DyadicSummaryNode>()
            + self.nodes.iter().map(DyadicSummaryNode::heap_bytes).sum::<usize>()
            + self.route_rope.capacity() * size_of::<u32>()
            + self
                .gpu_arrays()
                .map(|a| a.size() * a.dtype().size())
                .sum::<usize>()
    }

    fn gpu_arrays(&self) -> impl Iterator<Item = &Array> {
        [
            self.gpu_moments.as_ref().map(|(_, a)| a),
            self.gpu_block_moments.as_ref().map(|(_, a)| a),
            self.gpu_sketches.as_ref().map(|(_, a)| a),
            self.gpu_sub16.as_ref().map(|(_, a)| a),
            self.gpu_rope.as_ref(),
            self.gpu_layout.as_ref().map(|(_, a)| a),
            self.route_gpu.as_ref(),
        ]
        .into_iter()
        .flatten()
    }

    fn block_start(block: usize) -> usize {
        SINK_ROWS + block * SEAL_ROWS
    }
}

fn check_scale(scale: f32) -> Result<()> {
    if !scale.is_finite() || scale < 0.0 || !reference::ops::mul(scale, scale).is_finite() {
        return Err(Error::InvalidArgument(
            "dyadic attention scale must be finite, nonnegative, and squareable".into(),
        ));
    }
    Ok(())
}
