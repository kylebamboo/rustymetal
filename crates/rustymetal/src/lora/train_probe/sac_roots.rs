//! Bounded header-only (zero `mmap`) per-layer SAC saved-primal root width resolution for
//! Hugging Face SafeTensors and GGUF checkpoints (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.6).
//!
//! When bounded shard headers resolve every projection tensor's dtype, returns exact per-layer
//! [`SacLayerRootWidths`] matching [`crate::lora::TrainingMemorySpec::from_model`] byte-for-byte.
//! Whenever shard headers are absent, unparseable, or missing a layer's projection descriptor,
//! falls back conservatively to `act_dt.max(4)` (F32 width) so detached Phase B never undercounts
//! mixed-dtype saved roots.

use crate::lora::SacLayerRootWidths;
use crate::preflight::autotune::headers::discover_safetensors_shards;
use kernels::metal::sys::fs::open_read_nonblock;
use std::collections::HashMap;
use std::path::Path;

fn parse_safetensors_header_dtypes(dir: &Path) -> Option<HashMap<String, usize>> {
    let shards = discover_safetensors_shards(dir).ok()?;
    if shards.is_empty() {
        return None;
    }
    let mut dtypes = HashMap::new();
    for shard in &shards {
        let mut f = open_read_nonblock(shard).ok()?;
        let fmd = f.metadata().ok()?;
        if !fmd.is_file() {
            return None;
        }
        let (_, tensors, _) = crate::safetensors::parse_header_from_fd(&mut f, shard).ok()?;
        for t in tensors {
            if let Some(dt) = t.rustymetal_dtype() {
                dtypes.insert(t.name, dt.size().max(1));
            }
        }
    }
    Some(dtypes)
}

/// Resolve `(activation_dtype_bytes, sac_root_widths)` for an admitted dense HF Llama/Qwen2/Qwen3
/// directory from bounded SafeTensors shard headers (zero `mmap`), falling back conservatively to
/// `act_dt.max(4)` for any unresolved root width.
pub(super) fn resolve_hf_sac_root_widths(
    dir: &Path,
    num_layers: usize,
    fallback_act_dt: usize,
) -> (usize, Vec<SacLayerRootWidths>) {
    let fallback_act_dt = fallback_act_dt.max(1);
    let Some(dtypes) = parse_safetensors_header_dtypes(dir) else {
        let cons = fallback_act_dt.max(4);
        return (fallback_act_dt, vec![SacLayerRootWidths::uniform(cons); num_layers]);
    };
    let embed_name = dtypes
        .keys()
        .filter(|n| n.ends_with("embed_tokens.weight"))
        .min_by_key(|n| n.len())
        .cloned();
    let Some(embed_key) = embed_name else {
        let cons = fallback_act_dt.max(4);
        return (fallback_act_dt, vec![SacLayerRootWidths::uniform(cons); num_layers]);
    };
    let prefix = embed_key.trim_end_matches("embed_tokens.weight");
    let embed_scales = format!("{prefix}embed_tokens.scales");
    let act_dt = dtypes
        .get(&embed_scales)
        .or_else(|| dtypes.get(&embed_key))
        .copied()
        .unwrap_or(fallback_act_dt)
        .max(1);
    let cons = act_dt.max(4);
    let proj_dt = |i: usize, sub: &str| -> Option<usize> {
        let scales = format!("{prefix}layers.{i}.{sub}.scales");
        let weight = format!("{prefix}layers.{i}.{sub}.weight");
        dtypes
            .get(&scales)
            .or_else(|| dtypes.get(&weight))
            .copied()
            .map(|d| act_dt.max(d.max(1)))
    };

    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let (q_dt, k_dt, v_dt) = if let Some(d) = proj_dt(i, "self_attn.qkv_proj") {
            (d, d, d)
        } else {
            (
                proj_dt(i, "self_attn.q_proj").unwrap_or(cons),
                proj_dt(i, "self_attn.k_proj").unwrap_or(cons),
                proj_dt(i, "self_attn.v_proj").unwrap_or(cons),
            )
        };
        let o_dt = proj_dt(i, "self_attn.o_proj").unwrap_or(cons);
        let (gate_dt, up_dt) = if let Some(d) = proj_dt(i, "mlp.gate_up_proj") {
            (d, d)
        } else {
            (
                proj_dt(i, "mlp.gate_proj").unwrap_or(cons),
                proj_dt(i, "mlp.up_proj").unwrap_or(cons),
            )
        };
        let down_dt = proj_dt(i, "mlp.down_proj").unwrap_or(cons);
        out.push(SacLayerRootWidths {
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
    (act_dt, out)
}

/// Resolve per-layer SAC saved-root widths for an admitted dense GGUF checkpoint from bounded
/// GGUF shard headers (zero `mmap`), falling back conservatively to `act_dt.max(4)` for any
/// unresolved projection tensor.
pub(super) fn resolve_gguf_sac_root_widths(
    path: &Path,
    primary: &crate::gguf::Header,
    split_count: usize,
    num_layers: usize,
    act_dt: usize,
) -> Vec<SacLayerRootWidths> {
    let act_dt = act_dt.max(1);
    let cons = act_dt.max(4);
    let split_header = if split_count > 1 {
        crate::gguf::read_split_tensor_header(path).ok()
    } else {
        None
    };
    let tensors = split_header
        .as_ref()
        .map_or(primary.tensors.as_slice(), |h| h.tensors.as_slice());
    let mut dtypes: HashMap<&str, usize> = HashMap::with_capacity(tensors.len());
    for t in tensors {
        let dt = t
            .ty
            .dtype()
            .map_or(act_dt, |d| act_dt.max(d.size().max(1)));
        dtypes.insert(t.name.as_str(), dt);
    }
    let get = |name: &str| dtypes.get(name).copied();
    let mut out = Vec::with_capacity(num_layers);
    for i in 0..num_layers {
        let (q_dt, k_dt, v_dt) = if let Some(d) = get(&format!("blk.{i}.attn_qkv.weight")) {
            (d, d, d)
        } else {
            (
                get(&format!("blk.{i}.attn_q.weight")).unwrap_or(cons),
                get(&format!("blk.{i}.attn_k.weight")).unwrap_or(cons),
                get(&format!("blk.{i}.attn_v.weight")).unwrap_or(cons),
            )
        };
        let o_dt = get(&format!("blk.{i}.attn_output.weight")).unwrap_or(cons);
        let (gate_dt, up_dt) = if let Some(d) = get(&format!("blk.{i}.ffn_gate_up.weight")) {
            (d, d)
        } else {
            (
                get(&format!("blk.{i}.ffn_gate.weight")).unwrap_or(cons),
                get(&format!("blk.{i}.ffn_up.weight")).unwrap_or(cons),
            )
        };
        let down_dt = get(&format!("blk.{i}.ffn_down.weight")).unwrap_or(cons);
        out.push(SacLayerRootWidths {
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
