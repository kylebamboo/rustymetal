//! Checked header-derived inline MTP auxiliary residency estimation (§6).

use super::kv::{CheckKvTopology, KvGroupKind, checked_rows_at, page_round_u64};
use crate::gguf::{Arch, Header as GgufHeader, HeaderArch, Value as GgufValue};
use crate::json::Json;
use crate::preflight::autotune::headers::ParsedArchMeta;
use reference::dtype::Dtype;
use std::collections::BTreeMap;

/// Checked MLA latent MTP and GLM5 `kpool=1` indexer capacity doubling
/// (`next_power_of_two().max(64)`, matching `deepseek2/mtp.rs:195`, `glm5/mtp.rs:260`,
/// and `glm5/mix.rs:416`).
pub(crate) fn checked_mla_mtp_rows(ctx: usize) -> Option<u64> {
    if ctx == 0 {
        return Some(0);
    }
    Some((ctx as u64).checked_next_power_of_two()?.max(64))
}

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
    /// Compressed MLA latent KV per MTP block (capacity-doubled) + optional verified per-block
    /// GLM5 DSA indexer state (`kpool == 1` capacity-doubled without pool, `kpool > 1` linear +
    /// pooled per `glm5/mix.rs:383-440` and `glm5/kv_estimate.rs:73-85`).
    MlaKv {
        blocks: usize,
        latent_dim: usize,
        store_dtype: Dtype,
        indexer_blocks: usize,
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
        let gqa_idx_aux = |rows: u64, index_dim: usize, index_kpool: Option<usize>| -> Option<u64> {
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
                    .checked_add(gqa_idx_aux(rows, index_dim, index_kpool)?)?;
                per_blk.checked_mul(blocks as u64)?.checked_mul(slots as u64)
            }
            Self::MlaKv {
                blocks,
                latent_dim,
                store_dtype,
                indexer_blocks,
                index_dim,
                index_kpool,
            } => {
                let ctx = ctx_tokens?;
                if blocks == 0 || latent_dim == 0 {
                    return None;
                }
                let rows = checked_mla_mtp_rows(ctx)?;
                let row_b = (latent_dim as u64).checked_mul(store_dtype.size() as u64)?;
                let latent_b = page_round_u64(rows.checked_mul(row_b)?)?;
                let total_latent = latent_b.checked_mul(blocks as u64)?;
                let total_idx = if indexer_blocks == 0 || index_dim == 0 {
                    0u64
                } else {
                    let idx_row = (index_dim as u64).checked_mul(4)?;
                    let per_idx_blk = match index_kpool {
                        Some(1) => page_round_u64(rows.checked_mul(idx_row)?)?,
                        Some(r) if r > 1 => {
                            let idx_k = page_round_u64((ctx as u64).checked_mul(idx_row)?)?;
                            let n_pool = (ctx as u64) / (r as u64);
                            let idx_pool = if n_pool > 0 {
                                page_round_u64(n_pool.checked_mul(idx_row)?)?
                            } else {
                                0
                            };
                            idx_k.checked_add(idx_pool)?
                        }
                        _ => return None,
                    };
                    per_idx_blk.checked_mul(indexer_blocks as u64)?
                };
                total_latent.checked_add(total_idx)?.checked_mul(slots as u64)
            }
        }
    }
}

/// Architecture dispatch matching `gguf/config.rs:59-67` and HF `model_type` aliases.
fn is_deepseek2_arch(tag: &str) -> bool {
    matches!(Arch::check_supported(tag), Ok(Arch::DeepSeek2))
        || matches!(
            tag,
            "deepseek2"
                | "deepseek_v2"
                | "deepseek_v3"
                | "kimi_k2"
                | "mistral4"
                | "glm_moe_dsa"
                | "glm4_moe_lite"
        )
}

fn is_glm5_arch(tag: &str, id: HeaderArch) -> bool {
    (id == HeaderArch::GLM5 && tag != "kimi-linear")
        || matches!(
            tag,
            "glm5"
                | "glm_5"
                | "glm5next"
                | "glm5-next"
                | "glm4_moe_dsa"
                | "glm_loop"
                | "glm_loop_text"
        )
}

fn parse_blk_suffix(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (idx_s, suffix) = rest.split_once('.')?;
    if idx_s.is_empty() || (idx_s.len() > 1 && idx_s.starts_with('0')) {
        return None;
    }
    let idx = idx_s.parse::<usize>().ok()?;
    Some((idx, suffix))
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
            parse_blk_suffix(&t.name)
                .is_some_and(|(idx, s)| idx == im && matches!(s, "indexer.q_proj.weight" | "indexer.k_proj.weight"))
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

    let is_ds2 = is_deepseek2_arch(arch);
    let is_g5 = is_glm5_arch(arch, id);
    if is_ds2 || is_g5 {
        let latent = meta.caps.max_head_dim;
        if latent == 0 {
            return InlineMtpAuxSpec::Unavailable;
        }
        // Scan `h.tensors` once (`O(|h.tensors|)`) for MTP block indexer tensors (`idx >= phys_layers`).
        let mut mtp_idx: BTreeMap<usize, (bool, Option<usize>)> = BTreeMap::new();
        for t in &h.tensors {
            let Some((idx, suf)) = parse_blk_suffix(&t.name) else { continue };
            if idx < meta.phys_layers {
                continue;
            }
            match suf {
                "indexer_q.weight" => {
                    mtp_idx.entry(idx).or_insert((false, None)).0 = true;
                }
                "indexer_k.weight" => {
                    // GGUF linear dims are `[in_features, out_features]`; `out_features == index_head_dim`.
                    let k_dim = t.dims.get(1).copied();
                    mtp_idx.entry(idx).or_insert((false, None)).1 = k_dim;
                }
                _ => {}
            }
        }
        let cfg_idx_heads = get_u64("attention.index_head_count")
            .or_else(|| get_u64("index_head_count"))
            .unwrap_or(0);
        let has_trained_indexer = !mtp_idx.is_empty()
            || ((is_g5 || arch == "glm_moe_dsa") && (meta.dsa_index_bpt > 0 || cfg_idx_heads > 0));
        if !has_trained_indexer {
            return InlineMtpAuxSpec::MlaKv {
                blocks: mtp_blocks,
                latent_dim: latent,
                store_dtype: topo.store_dtype,
                indexer_blocks: 0,
                index_dim: 0,
                index_kpool: None,
            };
        }
        // GLM5 / DSA with trained MTP indexer: derive exact per-block geometry from MTP tensors +
        // explicit metadata, or fail closed (`Unavailable`) if any MTP block cannot be verified.
        let cfg_idx_dim = get_u64("attention.index_head_dim")
            .or_else(|| get_u64("index_head_dim"))
            .and_then(|v| usize::try_from(v).ok())
            .filter(|&d| d > 0);
        let Some(kpool) = meta.caps.index_kpool.filter(|&r| r >= 1) else {
            return InlineMtpAuxSpec::Unavailable;
        };
        if mtp_idx.is_empty() {
            return InlineMtpAuxSpec::Unavailable;
        }
        let mut resolved_dim = cfg_idx_dim;
        for &(has_q, k_dim) in mtp_idx.values() {
            if !has_q {
                return InlineMtpAuxSpec::Unavailable;
            }
            let Some(kd) = k_dim.filter(|&d| d > 0) else {
                return InlineMtpAuxSpec::Unavailable;
            };
            match resolved_dim {
                None => resolved_dim = Some(kd),
                Some(prev) if prev == kd => {}
                Some(_) => return InlineMtpAuxSpec::Unavailable,
            }
        }
        let Some(index_dim) = resolved_dim else {
            return InlineMtpAuxSpec::Unavailable;
        };
        return InlineMtpAuxSpec::MlaKv {
            blocks: mtp_blocks,
            latent_dim: latent,
            store_dtype: topo.store_dtype,
            indexer_blocks: mtp_idx.len(),
            index_dim,
            index_kpool: Some(kpool),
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

    if is_deepseek2_arch(tag) || is_glm5_arch(tag, id) {
        let latent = meta.caps.max_head_dim;
        if latent == 0 {
            return InlineMtpAuxSpec::Unavailable;
        }
        let has_trained_indexer = meta.dsa_index_bpt > 0
            || get_u64("index_n_heads")
                .or_else(|| get_u64("index_num_heads"))
                .or_else(|| get_u64("index_head_count"))
                .unwrap_or(0)
                > 0;
        if has_trained_indexer {
            // HF `config.json` alone does not prove per-block MTP indexer presence/geometry;
            // fail closed rather than guessing from trunk-layer averages.
            return InlineMtpAuxSpec::Unavailable;
        }
        return InlineMtpAuxSpec::MlaKv {
            blocks: mtp_blocks,
            latent_dim: latent,
            store_dtype: topo.store_dtype,
            indexer_blocks: 0,
            index_dim: 0,
            index_kpool: None,
        };
    }

    InlineMtpAuxSpec::Zero
}
