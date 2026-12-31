//! Per-layer op-level SAC saved-primal memory accounting (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6),
//! carrying distinct native base-projection root widths (counting packed `Fused`/`Grouped` backings
//! once) across both loaded [`LlamaModel`] and bounded detached header Phase B estimates.

use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, SelectiveLayerGeometry};

fn sat_u64(x: usize) -> u64 {
    u64::try_from(x).unwrap_or(u64::MAX)
}

/// Per-layer native SAC saved-primal dtype widths (in bytes) for each distinct base root
/// (`x_in`, `Q/K/V`, `O`, `gate/up`, `down`), counting packed `Fused`/`Grouped` backings once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SacLayerRootWidths {
    pub x_in_dt: usize,
    pub q_dt: usize,
    pub k_dt: usize,
    pub v_dt: usize,
    pub o_dt: usize,
    pub gate_dt: usize,
    pub up_dt: usize,
    pub down_dt: usize,
}

impl SacLayerRootWidths {
    /// Uniform dtype width across all 8 native saved root slices.
    pub fn uniform(dt: usize) -> Self {
        let d = dt.max(1);
        Self {
            x_in_dt: d,
            q_dt: d,
            k_dt: d,
            v_dt: d,
            o_dt: d,
            gate_dt: d,
            up_dt: d,
            down_dt: d,
        }
    }

    /// Distinct native saved root `(elems_per_tok, dtype_bytes)` contributions for one physical
    /// dense layer (`x_in`, `Q`, `K`, `V`, `O`, `gate`, `up`, `down`). Because views over a packed
    /// `Fused`/`Grouped` projection share one backing and partition its columns without overlap,
    /// summing these 8 slices counts every packed backing exactly once.
    pub fn distinct_roots(
        &self,
        layer: &SelectiveLayerGeometry,
        hidden_size: usize,
    ) -> [(usize, usize); 8] {
        let d_q = layer.num_heads.saturating_mul(layer.head_dim);
        let d_kv = layer.num_kv_heads.saturating_mul(layer.head_dim);
        [
            (hidden_size, self.x_in_dt),
            (d_q, self.q_dt),
            (d_kv, self.k_dt),
            (d_kv, self.v_dt),
            (hidden_size, self.o_dt),
            (layer.dense_intermediate, self.gate_dt),
            (layer.dense_intermediate, self.up_dt),
            (hidden_size, self.down_dt),
        ]
    }

    /// Extract exact per-layer saved-root widths from a loaded proven-Exact [`LlamaModel`].
    /// Returns an empty vector for non-SAC / Gemma 4 / non-dense models.
    pub(crate) fn from_model_layers(model: &LlamaModel, act_dt: usize) -> Vec<Self> {
        if model.gemma4.is_some() {
            return Vec::new();
        }
        let act_dt = act_dt.max(1);
        let mut out = Vec::with_capacity(model.layers.len());
        for block in &model.layers {
            let Mixer::Attention(a) = &block.mixer else {
                return Vec::new();
            };
            let FeedForward::Dense(mlp) = &block.mlp else {
                return Vec::new();
            };
            let [q_dt, k_dt, v_dt] = projections_root_dts::<3>(&a.qkv, act_dt);
            let o_dt = linear_root_dt(&a.o, act_dt);
            let [gate_dt, up_dt] = projections_root_dts::<2>(&mlp.gate_up, act_dt);
            let down_dt = linear_root_dt(&mlp.down, act_dt);
            out.push(Self {
                x_in_dt: act_dt,
                q_dt,
                k_dt,
                v_dt,
                o_dt,
                gate_dt,
                up_dt,
                down_dt,
            });
        }
        out
    }
}

fn linear_root_dt(l: &Linear, act_dt: usize) -> usize {
    let lin_dt = match l {
        Linear::Dense { w, .. } => w.dtype().size().max(1),
        Linear::Quantized { scales, .. } => scales.dtype().size().max(1),
        Linear::Gguf { .. } => act_dt,
    };
    act_dt.max(lin_dt)
}

fn projections_root_dts<const N: usize>(proj: &Projections, act_dt: usize) -> [usize; N] {
    let mut dts = [act_dt; N];
    match proj {
        Projections::Fused { layer, .. } => {
            dts.fill(linear_root_dt(layer, act_dt));
        }
        Projections::Grouped { groups, .. } => {
            for (layer, meta) in groups {
                let dt = linear_root_dt(layer, act_dt);
                for &(idx, _) in meta {
                    if let Some(slot) = dts.get_mut(idx) {
                        *slot = dt;
                    }
                }
            }
        }
        Projections::Separate(ls) => {
            for (slot, l) in dts.iter_mut().zip(ls.iter()) {
                *slot = linear_root_dt(l, act_dt);
            }
        }
    }
    dts
}

/// Per-layer SAC locked floor residency: `B * S * (2*D + 2*D_q + 2*D_kv + 2*I) * act_dt`
/// (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6).
pub fn sac_layer_floor_saved_bytes(
    layer: &SelectiveLayerGeometry,
    hidden_size: usize,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let tokens = sat_u64(batch).saturating_mul(sat_u64(seq_len));
    let d_q = sat_u64(layer.num_heads).saturating_mul(sat_u64(layer.head_dim));
    let d_kv = sat_u64(layer.num_kv_heads).saturating_mul(sat_u64(layer.head_dim));
    let elems = sat_u64(hidden_size)
        .saturating_mul(2)
        .saturating_add(d_q.saturating_mul(2))
        .saturating_add(d_kv.saturating_mul(2))
        .saturating_add(sat_u64(layer.dense_intermediate).saturating_mul(2));
    tokens
        .saturating_mul(elems)
        .saturating_mul(sat_u64(act_dt.max(1)))
}

/// Per-layer SAC saved-primal residency at uniform `act_dt`: locked floor plus positive excess
/// `B * S * max(D - D_q, 0) * act_dt` (distinct roots `x_in`, `QKV`, `O`, `gate_up`, `down`).
pub fn sac_layer_saved_bytes(
    layer: &SelectiveLayerGeometry,
    hidden_size: usize,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    let floor = sac_layer_floor_saved_bytes(layer, hidden_size, batch, seq_len, act_dt);
    let d_q = sat_u64(layer.num_heads).saturating_mul(sat_u64(layer.head_dim));
    let excess = sat_u64(batch)
        .saturating_mul(sat_u64(seq_len))
        .saturating_mul(sat_u64(hidden_size).saturating_sub(d_q))
        .saturating_mul(sat_u64(act_dt.max(1)));
    floor.saturating_add(excess)
}

/// Mixed-dtype per-layer SAC saved residency: distinct backing bytes `(elems_per_tok, dt_bytes)`
/// over locked floor (views sharing a packed root count once).
pub fn sac_layer_saved_bytes_mixed(
    layer: &SelectiveLayerGeometry,
    hidden_size: usize,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
    distinct_roots: &[(usize, usize)],
) -> u64 {
    let floor = sac_layer_floor_saved_bytes(layer, hidden_size, batch, seq_len, act_dt);
    let tokens = sat_u64(batch).saturating_mul(sat_u64(seq_len));
    let backing = distinct_roots.iter().fold(0u64, |acc, &(elems, dt)| {
        acc.saturating_add(
            tokens
                .saturating_mul(sat_u64(elems))
                .saturating_mul(sat_u64(dt.max(1))),
        )
    });
    floor.saturating_add(backing.saturating_sub(floor))
}
