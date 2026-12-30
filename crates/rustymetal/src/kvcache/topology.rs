//! Structural KV-cache topology derived strictly from loaded [`LlamaModel`] tensors and
//! layer hyperparameters (zero architecture-name or model-family string matching).

use crate::nn::{LlamaModel, Mixer};

/// Maximum global KV head count below (or at) which `--kv-quant auto` stays conservative.
pub const BOTTLENECK_MAX_GLOBAL_KV_HEADS: usize = 12;
/// Maximum global KV dimension sum (`sum(h_kv * head_dim)`) at or below which `--kv-quant auto`
/// stays conservative.
pub const BOTTLENECK_MAX_GLOBAL_KV_DIMS: usize = 4_096;
/// Sealed KV block width in tokens (`SEAL_ROWS`).
pub const SEALED_BLOCK_ROWS: usize = reference::tq4::SEAL_ROWS;

/// Attention / state memory span of one logical decoder cache slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvSpanKind {
    /// Constant-size recurrent / SSM / shortconv layer (zero KV rows).
    RecurrentState,
    /// Stateless feed-forward layer (zero KV rows).
    Stateless,
    /// Bounded causal sliding-window attention of width `W` tokens.
    SlidingWindow(usize),
    /// Disjoint chunked local iRoPE attention of chunk width `C` tokens (Llama 4).
    ChunkedIrope(usize),
    /// Unbounded causal full-context global attention.
    FullGlobal,
}

/// Plane coupling of a layer's K/V cache storage.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvPlaneCoupling {
    /// Separate K and V projections/planes (`has_v_proj = true`).
    IndependentKV,
    /// Value plane reuses the K projection (`has_v_proj = false`, `k_eq_v`).
    SharedKeQV,
    /// Single-head compressed Multi-head Latent Attention cache (`c_kv || k_rope`).
    LatentMla,
}

/// Per-layer structural KV descriptor derived strictly from loaded tensors and hyperparameters.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct KvLayerTopology {
    pub span: KvSpanKind,
    pub coupling: KvPlaneCoupling,
    pub has_trained_indexer: bool,
    pub has_qk_norm: bool,
    pub h_kv: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
}

impl KvLayerTopology {
    /// Whether this layer structurally admits 2-bit value quantization (`V2b`: `TqK4V2`/`TqK3V2`).
    /// Only global layers with independent K/V planes admit `V2b`; `SharedKeQV` and `LatentMla`
    /// block it structurally.
    pub const fn allows_v2b(self) -> bool {
        matches!(self.span, KvSpanKind::FullGlobal)
            && matches!(self.coupling, KvPlaneCoupling::IndependentKV)
    }

    /// Whether this layer bypasses unsupervised Hadamard sparse block routing for the given
    /// `(top_k, sinks, tail)` block budgets:
    /// - `RecurrentState` has no KV rows to route;
    /// - `FullGlobal` with a trained indexer excludes unsupervised routing;
    /// - `SlidingWindow(W)` bypasses sparse routing when `W / 64 <= top_k + sinks + tail`.
    pub const fn bypasses_sparse_routing(self, top_k: usize, sinks: usize, tail: usize) -> bool {
        match self.span {
            KvSpanKind::RecurrentState | KvSpanKind::Stateless => true,
            KvSpanKind::SlidingWindow(w) | KvSpanKind::ChunkedIrope(w) => {
                (w / SEALED_BLOCK_ROWS) <= top_k.saturating_add(sinks).saturating_add(tail)
            }
            KvSpanKind::FullGlobal => self.has_trained_indexer,
        }
    }
}

/// Whole-graph global KV budget summed strictly across [`KvSpanKind::FullGlobal`] layers.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct GlobalKvBudget {
    pub global_kv_layers: usize,
    pub global_kv_heads: usize,
    pub global_kv_dims: usize,
}

impl GlobalKvBudget {
    /// Aggregate global KV capacity strictly over [`KvSpanKind::FullGlobal`] layers.
    pub fn from_layers(layers: &[KvLayerTopology]) -> Self {
        let mut budget = Self::default();
        for layer in layers {
            if layer.span == KvSpanKind::FullGlobal {
                budget.global_kv_layers = budget.global_kv_layers.saturating_add(1);
                budget.global_kv_heads = budget.global_kv_heads.saturating_add(layer.h_kv);
                budget.global_kv_dims = budget
                    .global_kv_dims
                    .saturating_add(layer.h_kv.saturating_mul(layer.head_dim));
            }
        }
        budget
    }

    /// Bottleneck guard for `--kv-quant auto`: true when the model has global attention layers
    /// whose total global KV width is narrow (`<= 12` heads or `<= 4,096` total dims), so
    /// aggressive 2-bit V auto-downgrade and auto-sparse must be skipped.
    pub const fn is_narrow_bottleneck(self) -> bool {
        self.global_kv_layers > 0
            && (self.global_kv_heads <= BOTTLENECK_MAX_GLOBAL_KV_HEADS
                || self.global_kv_dims <= BOTTLENECK_MAX_GLOBAL_KV_DIMS)
    }
}

/// Whole-model structural KV topology and aggregated global KV budget.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvModelTopology {
    pub layers: Vec<KvLayerTopology>,
    pub budget: GlobalKvBudget,
}

impl KvModelTopology {
    /// Construct from precomputed per-layer descriptors.
    pub fn from_layers(layers: Vec<KvLayerTopology>) -> Self {
        let budget = GlobalKvBudget::from_layers(&layers);
        Self { layers, budget }
    }

    /// Derive per-layer [`KvLayerTopology`] and [`GlobalKvBudget`] directly from a loaded
    /// [`LlamaModel`]'s tensor presence and layer hyperparameters.
    pub fn from_model(model: &LlamaModel) -> Self {
        let layers = derive_layers(model);
        Self::from_layers(layers)
    }

    /// True when at least one global layer exists and every global layer has independent K/V planes.
    pub fn allows_v2b(&self) -> bool {
        self.budget.global_kv_layers > 0
            && self
                .layers
                .iter()
                .filter(|l| l.span == KvSpanKind::FullGlobal)
                .all(|l| l.coupling == KvPlaneCoupling::IndependentKV)
    }

    /// True when any layer carries a trained sparse attention indexer.
    pub fn has_trained_indexer(&self) -> bool {
        self.layers.iter().any(|l| l.has_trained_indexer)
    }

    /// True when any layer stores compressed MLA latent KV planes.
    pub fn has_latent_mla(&self) -> bool {
        self.layers.iter().any(|l| l.coupling == KvPlaneCoupling::LatentMla)
    }

    /// True when any global layer shares K and V projections (`has_v_proj = false`).
    pub fn has_shared_k_eq_v_global(&self) -> bool {
        self.layers
            .iter()
            .any(|l| l.span == KvSpanKind::FullGlobal && l.coupling == KvPlaneCoupling::SharedKeQV)
    }

    /// True when `--kv-quant auto` must stay conservative (preferring `None` / `SealedTq4` /
    /// `TqK8V4` and skipping `TqK4V2` / `TqK3V2` auto-downgrade and auto-sparse).
    pub fn auto_kv_conservative(&self) -> bool {
        !self.allows_v2b() || self.budget.is_narrow_bottleneck() || self.has_trained_indexer()
    }

    /// Whether unsupervised Hadamard sparse routing is structurally eligible for at least one
    /// non-MLA layer under the given `(top_k, sinks, tail)` block counts.
    pub fn allows_unsupervised_sparse(&self, top_k: usize, sinks: usize, tail: usize) -> bool {
        !self.has_trained_indexer()
            && !self.has_latent_mla()
            && self
                .layers
                .iter()
                .any(|l| !l.bypasses_sparse_routing(top_k, sinks, tail))
    }
}

fn recurrent_layer() -> KvLayerTopology {
    KvLayerTopology {
        span: KvSpanKind::RecurrentState,
        coupling: KvPlaneCoupling::IndependentKV,
        has_trained_indexer: false,
        has_qk_norm: false,
        h_kv: 0,
        head_dim: 0,
        rotary_dim: 0,
    }
}

fn derive_layers(model: &LlamaModel) -> Vec<KvLayerTopology> {
    if let Some(g4) = &model.gemma4 {
        let n = g4.topology.cache_layers;
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let is_swa = g4.config.is_swa.get(i).copied().unwrap_or(false);
            let span = if is_swa && g4.config.sliding_window > 0 {
                KvSpanKind::SlidingWindow(g4.config.sliding_window)
            } else {
                KvSpanKind::FullGlobal
            };
            let extra = &g4.layers[i];
            let coupling = if extra.has_v_proj {
                KvPlaneCoupling::IndependentKV
            } else {
                KvPlaneCoupling::SharedKeQV
            };
            let has_qk_norm = model
                .layers
                .get(i)
                .and_then(|b| b.attn())
                .is_some_and(|a| a.q_norm.is_some() && a.k_norm.is_some());
            let rotary_dim = if !is_swa {
                g4.rope_freqs_global
                    .as_ref()
                    .map_or(extra.head_dim, |freqs| freqs.len().saturating_mul(2))
            } else {
                extra.head_dim
            };
            out.push(KvLayerTopology {
                span,
                coupling,
                has_trained_indexer: false,
                has_qk_norm,
                h_kv: extra.num_kv_heads,
                head_dim: extra.head_dim,
                rotary_dim,
            });
        }
        return out;
    }
    if let Some(ds) = &model.deepseek2 {
        return (0..ds.layers.len())
            .map(|_| KvLayerTopology {
                span: KvSpanKind::FullGlobal,
                coupling: KvPlaneCoupling::LatentMla,
                has_trained_indexer: false,
                has_qk_norm: false,
                h_kv: 1,
                head_dim: ds.config.latent_dim(),
                rotary_dim: ds.config.qk_rope_head_dim,
            })
            .collect();
    }
    if let Some(g5) = &model.glm5 {
        let n_phys = g5.layers.len();
        let n_slots = g5.config.cache_slots(n_phys);
        let latent_dim = g5.config.mla.latent_dim();
        let rotary_dim = if g5.config.mla_nope { 0 } else { g5.config.mla.qk_rope_head_dim };
        return (0..n_slots)
            .map(|slot| {
                let phys = g5.config.physical_layer_for_slot(slot, n_phys);
                match g5.layers.get(phys).and_then(|l| l.dsa_indexer_present()) {
                    Some(has_trained_indexer) => KvLayerTopology {
                        span: KvSpanKind::FullGlobal,
                        coupling: KvPlaneCoupling::LatentMla,
                        has_trained_indexer,
                        has_qk_norm: false,
                        h_kv: 1,
                        head_dim: latent_dim,
                        rotary_dim,
                    },
                    None => recurrent_layer(),
                }
            })
            .collect();
    }
    if let Some(d41) = &model.deepseek41 {
        let has_trained_indexer = d41.topology.index_heads > 0;
        return (0..d41.layers.len())
            .map(|_| KvLayerTopology {
                span: KvSpanKind::FullGlobal,
                coupling: KvPlaneCoupling::LatentMla,
                has_trained_indexer,
                has_qk_norm: false,
                h_kv: model.config.num_kv_heads,
                head_dim: model.config.head_dim,
                rotary_dim: d41.topology.rope_dim,
            })
            .collect();
    }
    if let Some(nc) = &model.nemochonk {
        return nc
            .layers
            .iter()
            .map(|blk| match blk.mqa_kv_info() {
                Some((h_kv, head_dim, has_trained_indexer)) => KvLayerTopology {
                    span: KvSpanKind::FullGlobal,
                    coupling: KvPlaneCoupling::IndependentKV,
                    has_trained_indexer,
                    has_qk_norm: false,
                    h_kv,
                    head_dim,
                    rotary_dim: 0,
                },
                None => recurrent_layer(),
            })
            .collect();
    }
    if let Some(nh) = &model.nemotron_h {
        let rotary_dim = if nh.config.lfm2.is_some() { model.config.head_dim } else { 0 };
        return nh
            .layers
            .iter()
            .map(|blk| match blk.attn_ref() {
                Some(a) => KvLayerTopology {
                    span: KvSpanKind::FullGlobal,
                    coupling: KvPlaneCoupling::IndependentKV,
                    has_trained_indexer: false,
                    has_qk_norm: a.q_norm.is_some() && a.k_norm.is_some(),
                    h_kv: model.config.num_kv_heads,
                    head_dim: model.config.head_dim,
                    rotary_dim,
                },
                None if blk.has_recurrent_state() => recurrent_layer(),
                None => KvLayerTopology { span: KvSpanKind::Stateless, ..recurrent_layer() },
            })
            .collect();
    }
    if let Some(ink) = &model.inkling2 {
        let n = ink.config.cache_slots();
        return (0..n)
            .map(|slot| {
                let is_swa = ink.config.slot_is_swa(slot);
                let span = if is_swa && ink.config.sliding_window > 0 {
                    KvSpanKind::SlidingWindow(ink.config.sliding_window)
                } else {
                    KvSpanKind::FullGlobal
                };
                KvLayerTopology {
                    span,
                    coupling: KvPlaneCoupling::IndependentKV,
                    has_trained_indexer: false,
                    has_qk_norm: !is_swa,
                    h_kv: model.config.num_kv_heads,
                    head_dim: model.config.head_dim,
                    rotary_dim: 0,
                }
            })
            .collect();
    }

    let n = model.cache_layers();
    let phys_count = model.layers.len().max(1);
    let mut out = Vec::with_capacity(n);
    for slot in 0..n {
        let phys = slot % phys_count;
        let Some(block) = model.layers.get(phys) else {
            out.push(recurrent_layer());
            continue;
        };
        let Mixer::Attention(a) = &block.mixer else {
            out.push(recurrent_layer());
            continue;
        };
        let layer_attn = model.config.layer_attn.as_ref().and_then(|la| la.get(phys));
        let h_kv = layer_attn.map_or(model.config.num_kv_heads, |la| la.num_kv_heads);
        let head_dim = layer_attn.map_or(model.config.head_dim, |la| la.head_dim);
        let coupling = if layer_attn.is_some_and(|la| !la.has_v_proj) {
            KvPlaneCoupling::SharedKeQV
        } else {
            KvPlaneCoupling::IndependentKV
        };
        let has_trained_indexer = model
            .qwen4
            .as_ref()
            .and_then(|q| q.layers.get(phys))
            .is_some_and(|l| l.indexer.is_some());
        let l4_is_nope = model.llama4.as_ref().is_some_and(|l4| {
            l4.config.no_rope_layer_step > 0 && (phys + 1).is_multiple_of(l4.config.no_rope_layer_step)
        });
        let span = if let Some(mu) = &model.muse
            && mu.config.sliding_window > 0
            && mu.config.is_swa.get(phys).copied().unwrap_or(false)
        {
            KvSpanKind::SlidingWindow(mu.config.sliding_window)
        } else if let Some(go) = &model.gpt_oss
            && go.config.sliding_window > 0
            && go.config.is_swa.get(phys).copied().unwrap_or(false)
        {
            KvSpanKind::SlidingWindow(go.config.sliding_window)
        } else if let Some(l4) = &model.llama4
            && l4.config.attn_chunk_size > 0
            && !l4_is_nope
        {
            KvSpanKind::ChunkedIrope(l4.config.attn_chunk_size)
        } else if let Some(w) = model.config.sliding_window.filter(|&w| w > 0) {
            KvSpanKind::SlidingWindow(w)
        } else {
            KvSpanKind::FullGlobal
        };
        let has_qk_norm = (a.q_norm.is_some() && a.k_norm.is_some())
            || model.llama4.as_ref().is_some_and(|l4| l4.config.use_qk_norm && !l4_is_nope);
        let rotary_dim = if (model.muse.is_some() && span == KvSpanKind::FullGlobal) || l4_is_nope {
            0
        } else {
            model.config.hybrid.as_ref().map_or(head_dim, |h| h.rotary_dim)
        };
        out.push(KvLayerTopology {
            span,
            coupling,
            has_trained_indexer,
            has_qk_norm,
            h_kv,
            head_dim,
            rotary_dim,
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(
        span: KvSpanKind,
        coupling: KvPlaneCoupling,
        has_trained_indexer: bool,
        h_kv: usize,
        head_dim: usize,
    ) -> KvLayerTopology {
        KvLayerTopology {
            span,
            coupling,
            has_trained_indexer,
            has_qk_norm: true,
            h_kv,
            head_dim,
            rotary_dim: head_dim,
        }
    }

    #[test]
    fn independent_gqa_topology_allows_v2b_and_not_narrow() {
        let layers: Vec<_> = (0..32)
            .map(|_| layer(KvSpanKind::FullGlobal, KvPlaneCoupling::IndependentKV, false, 8, 128))
            .collect();
        let topo = KvModelTopology::from_layers(layers);
        assert_eq!(topo.budget.global_kv_layers, 32);
        assert_eq!(topo.budget.global_kv_heads, 256);
        assert_eq!(topo.budget.global_kv_dims, 32_768);
        assert!(!topo.budget.is_narrow_bottleneck());
        assert!(topo.allows_v2b());
        assert!(!topo.auto_kv_conservative());
        assert!(topo.allows_unsupervised_sparse(8, 1, 2));
    }

    #[test]
    fn narrow_bottleneck_hybrid_triggers_conservative_guard_at_exact_boundaries() {
        // 3:1 recurrent:global hybrid with 6 global layers * 2 heads * 256 dims = 12 heads, 3072 dims.
        let mut layers = Vec::new();
        for i in 0..24 {
            if (i + 1) % 4 == 0 {
                layers.push(layer(KvSpanKind::FullGlobal, KvPlaneCoupling::IndependentKV, false, 2, 256));
            } else {
                layers.push(recurrent_layer());
            }
        }
        let topo = KvModelTopology::from_layers(layers);
        assert_eq!(topo.budget.global_kv_layers, 6);
        assert_eq!(topo.budget.global_kv_heads, 12);
        assert_eq!(topo.budget.global_kv_dims, 3_072);
        assert!(topo.budget.is_narrow_bottleneck());
        assert!(topo.allows_v2b());
        assert!(topo.auto_kv_conservative());

        // Exactly 16 heads (> 12) but 4096 dims (<= 4096): still narrow bottleneck.
        let dims_edge = KvModelTopology::from_layers(vec![
            layer(KvSpanKind::FullGlobal, KvPlaneCoupling::IndependentKV, false, 16, 256),
        ]);
        assert_eq!(dims_edge.budget.global_kv_heads, 16);
        assert_eq!(dims_edge.budget.global_kv_dims, 4_096);
        assert!(dims_edge.budget.is_narrow_bottleneck());
        assert!(dims_edge.auto_kv_conservative());

        // 13 heads (> 12) and 13 * 512 = 6656 dims (> 4096): clears both thresholds.
        let wide = KvModelTopology::from_layers(vec![
            layer(KvSpanKind::FullGlobal, KvPlaneCoupling::IndependentKV, false, 13, 512),
        ]);
        assert!(!wide.budget.is_narrow_bottleneck());
        assert!(!wide.auto_kv_conservative());
    }

    #[test]
    fn shared_k_eq_v_and_latent_mla_block_v2b_structurally() {
        // 5:1 SWA(512) + Global SharedKeQV with wide dims (still blocks V2b structurally).
        let mut swa_shared = Vec::new();
        for i in 0..30 {
            if (i + 1) % 6 == 0 {
                swa_shared.push(layer(KvSpanKind::FullGlobal, KvPlaneCoupling::SharedKeQV, false, 4, 512));
            } else {
                swa_shared.push(layer(KvSpanKind::SlidingWindow(512), KvPlaneCoupling::IndependentKV, false, 8, 256));
            }
        }
        let topo = KvModelTopology::from_layers(swa_shared);
        assert_eq!(topo.budget.global_kv_layers, 5);
        assert_eq!(topo.budget.global_kv_heads, 20);
        assert_eq!(topo.budget.global_kv_dims, 10_240);
        assert!(!topo.budget.is_narrow_bottleneck());
        assert!(topo.has_shared_k_eq_v_global());
        assert!(!topo.allows_v2b());
        assert!(topo.auto_kv_conservative());
        // SWA(512): 512 / 64 = 8 <= top_k(8) + sinks(1) + tail(2) -> bypasses sparse routing.
        assert!(topo.layers[0].bypasses_sparse_routing(8, 1, 2));
        // SWA(4096): 4096 / 64 = 64 > 8 + 1 + 2 = 11 -> does not bypass.
        assert!(!layer(KvSpanKind::SlidingWindow(4096), KvPlaneCoupling::IndependentKV, false, 4, 128)
            .bypasses_sparse_routing(8, 1, 2));
        // Exact boundary: W = 704 -> 704 / 64 = 11 <= 11 (bypass), W = 768 -> 768 / 64 = 12 > 11 (no bypass).
        assert!(layer(KvSpanKind::SlidingWindow(704), KvPlaneCoupling::IndependentKV, false, 4, 128)
            .bypasses_sparse_routing(8, 1, 2));
        assert!(!layer(KvSpanKind::SlidingWindow(768), KvPlaneCoupling::IndependentKV, false, 4, 128)
            .bypasses_sparse_routing(8, 1, 2));

        // LatentMla blocks V2b and unsupervised sparse structurally.
        let mla = KvModelTopology::from_layers(vec![
            layer(KvSpanKind::FullGlobal, KvPlaneCoupling::LatentMla, false, 1, 576);
            61
        ]);
        assert!(mla.has_latent_mla());
        assert!(!mla.allows_v2b());
        assert!(mla.auto_kv_conservative());
        assert!(!mla.allows_unsupervised_sparse(8, 1, 2));
    }

    #[test]
    fn trained_indexer_excludes_unsupervised_sparse_routing() {
        let topo = KvModelTopology::from_layers(vec![
            layer(KvSpanKind::FullGlobal, KvPlaneCoupling::IndependentKV, true, 8, 128);
            32
        ]);
        assert!(topo.has_trained_indexer());
        assert!(topo.layers[0].bypasses_sparse_routing(8, 1, 2));
        assert!(!topo.allows_unsupervised_sparse(8, 1, 2));
        assert!(topo.auto_kv_conservative());
    }
}
