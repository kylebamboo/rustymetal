//! Checked header-derived inline MTP auxiliary residency estimation (§6).

use super::kv::{CheckKvTopology, KvGroupKind, checked_rows_at, page_round_u64};
use crate::gguf::{Header as GgufHeader, HeaderArch, Value as GgufValue};
use crate::json::Json;
use crate::preflight::autotune::headers::ParsedArchMeta;
use reference::dtype::Dtype;

/// Header-derived inline MTP auxiliary residency specification (§6).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) enum InlineMtpAuxSpec {
    /// Proven zero auxiliary residency (no inline MTP tensors, or arch allocates no MTP KV state).
    #[default]
    Zero,
    /// Unquantized K+V per MTP block (+ optional F32 indexer `idx_k` and `idx_pool`).
    GqaKv {
        blocks: usize,
        kv_heads: usize,
        k_dim: usize,
        v_dim: usize,
        store_dtype: Dtype,
        index_dim: usize,
        index_kpool: Option<usize>,
    },
    /// Compressed MLA latent KV per MTP block (+ optional F32 indexer `idx_k` and `idx_pool`).
    MlaKv {
        blocks: usize,
        latent_dim: usize,
        store_dtype: Dtype,
        index_dim: usize,
        index_kpool: Option<usize>,
    },
    /// Arch allocates inline MTP state, but required geometry facts are unavailable.
    Unavailable,
}

impl InlineMtpAuxSpec {
    /// Checked total auxiliary residency bytes across `slots` at `ctx_tokens`, or `None` when
    /// required geometry/context is unavailable or overflows `u64`.
    pub(crate) fn checked_bytes(&self, ctx_tokens: Option<usize>, slots: usize) -> Option<u64> {
        let idx_aux = |rows: u64, index_dim: usize, index_kpool: Option<usize>| -> Option<u64> {
            if index_dim == 0 {
                return Some(0);
            }
            let idx_row = (index_dim as u64).checked_mul(4)?;
            let idx_k = page_round_u64(rows.checked_mul(idx_row)?)?;
            match index_kpool {
                Some(r) if r > 1 => {
                    let pool_rows = rows.div_ceil(r as u64);
                    let idx_pool = page_round_u64(pool_rows.checked_mul(idx_row)?)?;
                    idx_k.checked_add(idx_pool)
                }
                _ => Some(idx_k),
            }
        };
        match *self {
            Self::Zero => Some(0),
            Self::Unavailable => None,
            Self::GqaKv { blocks, kv_heads, k_dim, v_dim, store_dtype, index_dim, index_kpool } => {
                let ctx = ctx_tokens?;
                if blocks == 0 || kv_heads == 0 || k_dim == 0 || v_dim == 0 {
                    return None;
                }
                let rows = checked_rows_at(ctx)?;
                let dt_sz = store_dtype.size() as u64;
                let heads = kv_heads as u64;
                let k_b = page_round_u64(
                    heads.checked_mul(rows)?.checked_mul((k_dim as u64).checked_mul(dt_sz)?)?,
                )?;
                let v_b = page_round_u64(
                    heads.checked_mul(rows)?.checked_mul((v_dim as u64).checked_mul(dt_sz)?)?,
                )?;
                let per_blk = k_b
                    .checked_add(v_b)?
                    .checked_add(idx_aux(rows, index_dim, index_kpool)?)?;
                per_blk.checked_mul(blocks as u64)?.checked_mul(slots as u64)
            }
            Self::MlaKv { blocks, latent_dim, store_dtype, index_dim, index_kpool } => {
                let ctx = ctx_tokens?;
                if blocks == 0 || latent_dim == 0 {
                    return None;
                }
                let rows = checked_rows_at(ctx)?;
                let row_b = (latent_dim as u64).checked_mul(store_dtype.size() as u64)?;
                let latent_b = page_round_u64(rows.checked_mul(row_b)?)?;
                let per_blk = latent_b.checked_add(idx_aux(rows, index_dim, index_kpool)?)?;
                per_blk.checked_mul(blocks as u64)?.checked_mul(slots as u64)
            }
        }
    }
}

fn is_deepseek2_or_glm5(tag: &str, id: HeaderArch) -> bool {
    id == HeaderArch::GLM5 || matches!(tag, "deepseek2" | "deepseek_v2" | "deepseek_v3" | "kimi_k2")
}

/// Derive checked inline MTP auxiliary residency spec from a GGUF header (§6).
pub(in crate::preflight) fn build_gguf_inline_mtp_aux(
    h: &GgufHeader,
    meta: &ParsedArchMeta,
    topo: &CheckKvTopology,
    arch: &str,
    mtp_weight_bytes: u64,
) -> InlineMtpAuxSpec {
    if mtp_weight_bytes == 0 {
        return InlineMtpAuxSpec::Zero;
    }
    let get = |k: &str| h.get(&format!("{arch}.{k}"));
    let get_u64 = |k: &str| get(k).and_then(GgufValue::as_u64);
    let id = HeaderArch::from_tag(arch);
    let mtp_blocks = get_u64("nextn_predict_layers")
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);

    if arch == "qwen4exp" {
        let Some(g) = topo.groups.iter().find(|g| matches!(g.kind, KvGroupKind::Global)) else {
            return InlineMtpAuxSpec::Unavailable;
        };
        let idx_dim = get_u64("attention.indexer.key_length").unwrap_or(0) as usize;
        let im = meta.phys_layers;
        let mtp_has_idx_tensor = h.tensors.iter().any(|t| {
            t.name == format!("blk.{im}.indexer.q_proj.weight")
                || t.name == format!("blk.{im}.indexer.k_proj.weight")
        });
        let r_mtp = match get("attention.compress_ratios") {
            Some(v) if v.as_array().is_some() => {
                let arr = v.as_array().and_then(|a| a.to_u64s()).unwrap_or_default();
                arr.get(im)
                    .copied()
                    .map(|r| r as usize)
                    .or_else(|| {
                        mtp_has_idx_tensor
                            .then(|| arr.iter().copied().find(|&r| r > 0).unwrap_or(0) as usize)
                    })
                    .unwrap_or(0)
            }
            Some(v) => v.as_u64().unwrap_or(0) as usize,
            None => 0,
        };
        if mtp_has_idx_tensor && (idx_dim == 0 || r_mtp <= 1) {
            return InlineMtpAuxSpec::Unavailable;
        }
        return InlineMtpAuxSpec::GqaKv {
            blocks: 1,
            kv_heads: g.kv_heads,
            k_dim: g.k_dim,
            v_dim: g.v_dim,
            store_dtype: topo.store_dtype,
            index_dim: if r_mtp > 1 { idx_dim } else { 0 },
            index_kpool: (r_mtp > 1).then_some(r_mtp),
        };
    }

    if id == HeaderArch::NEMO_CHONK {
        let Some(g) = topo.groups.iter().find(|g| matches!(g.kind, KvGroupKind::Global)) else {
            return InlineMtpAuxSpec::Unavailable;
        };
        return InlineMtpAuxSpec::GqaKv {
            blocks: 1,
            kv_heads: g.kv_heads,
            k_dim: g.k_dim,
            v_dim: g.v_dim,
            store_dtype: topo.store_dtype,
            index_dim: g.index_dim,
            index_kpool: None,
        };
    }

    if is_deepseek2_or_glm5(arch, id) {
        let latent = meta.caps.max_head_dim;
        if latent == 0 {
            return InlineMtpAuxSpec::Unavailable;
        }
        let idx_dim =
            if id == HeaderArch::GLM5 && meta.dsa_index_bpt > 0 && meta.caps.global_layer_count > 0 {
                (meta.dsa_index_bpt / 4 / meta.caps.global_layer_count as u64) as usize
            } else {
                0
            };
        return InlineMtpAuxSpec::MlaKv {
            blocks: mtp_blocks,
            latent_dim: latent,
            store_dtype: topo.store_dtype,
            index_dim: idx_dim,
            index_kpool: (idx_dim > 0).then_some(meta.caps.index_kpool).flatten(),
        };
    }

    InlineMtpAuxSpec::Zero
}

/// Derive checked inline MTP auxiliary residency spec from an HF `config.json` + tensors (§6).
pub(in crate::preflight) fn build_hf_inline_mtp_aux(
    cfg: &Json,
    meta: &ParsedArchMeta,
    topo: &CheckKvTopology,
    arch: Option<&str>,
    mtp_weight_bytes: u64,
) -> InlineMtpAuxSpec {
    if mtp_weight_bytes == 0 {
        return InlineMtpAuxSpec::Zero;
    }
    let text = cfg.get("text_config").unwrap_or(cfg);
    let get_u64 = |k: &str| text.get(k).or_else(|| cfg.get(k)).and_then(Json::as_u64);
    let tag = arch.unwrap_or("");
    let id = HeaderArch::from_tag(tag);
    let mtp_blocks = get_u64("num_nextn_predict_layers")
        .and_then(|v| usize::try_from(v).ok())
        .filter(|&n| n > 0)
        .unwrap_or(1);

    if tag == "qwen4exp" {
        let Some(g) = topo.groups.iter().find(|g| matches!(g.kind, KvGroupKind::Global)) else {
            return InlineMtpAuxSpec::Unavailable;
        };
        let idx_dim = get_u64("index_head_dim")
            .or_else(|| get_u64("indexer_head_dim"))
            .unwrap_or(0) as usize;
        let kpool = get_u64("index_kpool")
            .or_else(|| get_u64("compress_ratio"))
            .map(|v| v as usize)
            .filter(|&r| r > 1);
        return InlineMtpAuxSpec::GqaKv {
            blocks: 1,
            kv_heads: g.kv_heads,
            k_dim: g.k_dim,
            v_dim: g.v_dim,
            store_dtype: topo.store_dtype,
            index_dim: if kpool.is_some() { idx_dim } else { 0 },
            index_kpool: kpool,
        };
    }

    if id == HeaderArch::NEMO_CHONK {
        let Some(g) = topo.groups.iter().find(|g| matches!(g.kind, KvGroupKind::Global)) else {
            return InlineMtpAuxSpec::Unavailable;
        };
        return InlineMtpAuxSpec::GqaKv {
            blocks: 1,
            kv_heads: g.kv_heads,
            k_dim: g.k_dim,
            v_dim: g.v_dim,
            store_dtype: topo.store_dtype,
            index_dim: g.index_dim,
            index_kpool: None,
        };
    }

    if is_deepseek2_or_glm5(tag, id) {
        let latent = meta.caps.max_head_dim;
        if latent == 0 {
            return InlineMtpAuxSpec::Unavailable;
        }
        let idx_dim =
            if id == HeaderArch::GLM5 && meta.dsa_index_bpt > 0 && meta.caps.global_layer_count > 0 {
                (meta.dsa_index_bpt / 4 / meta.caps.global_layer_count as u64) as usize
            } else {
                0
            };
        return InlineMtpAuxSpec::MlaKv {
            blocks: mtp_blocks,
            latent_dim: latent,
            store_dtype: topo.store_dtype,
            index_dim: idx_dim,
            index_kpool: (idx_dim > 0).then_some(meta.caps.index_kpool).flatten(),
        };
    }

    InlineMtpAuxSpec::Zero
}
