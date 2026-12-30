//! Bounded header-only validation, pre-load bucketed byte estimation, and loaded-model precheck
//! for Muse-Glimmer (`general.architecture = "muse-glimmer"`) under `rustymetal serve --paged-kv`.
//!
//! Plain `File` reads only (zero `mmap`, zero Metal init, zero weight allocation); stays O(1) on
//! scalar or omitted `sliding_window_pattern` even for huge `block_count` values.

use super::estimate::{hdr_emb_dt, hdr_get};
use crate::gguf::{Header, Value};
use crate::kvcache::pool::{
    ERR_LOCAL_KV_BUDGET_OVERFLOW, ERR_MUSE_DENSE_ONLY, ERR_MUSE_LLAMA4_DYNAMIC_ROPE,
    ERR_MUSE_NO_GLOBAL_NOPE, muse_paged_local_bytes_checked,
};
use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, KvQuant, PagedKvPool};
use crate::nn::LlamaModel;
use crate::{Dtype, Error, Result};
use std::path::Path;

fn fmt_muse(msg: &str) -> Error {
    Error::Format(format!("Muse-Glimmer paged KV geometry: {msg}"))
}

/// Shared Muse-Glimmer paged-KV rule check (identical precedence across header-only pre-load,
/// router config admission, loader, and loaded public `serve` entry points):
/// 1. Dynamic RoPE scaling refusal
/// 2. All-SWA (no global NoPE layer) refusal
/// 3. Explicit non-dense / sparse global KV refusal (`Auto` resolves to dense).
pub(crate) fn check_muse_paged_kv_rules(
    is_dynamic_rope: bool,
    has_global_nope: bool,
    kv: &KvCacheConfig,
) -> Result<()> {
    if is_dynamic_rope {
        return Err(Error::Unsupported(ERR_MUSE_LLAMA4_DYNAMIC_ROPE.into()));
    }
    if !has_global_nope {
        return Err(Error::Unsupported(ERR_MUSE_NO_GLOBAL_NOPE.into()));
    }
    if kv.dyadic_sparse.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
        return Err(Error::Unsupported(ERR_MUSE_DENSE_ONLY.into()));
    }
    Ok(())
}

/// Model-aware Muse-Glimmer paged-KV precheck that runs BEFORE generic `validate_paged_kv_config`.
pub(crate) fn precheck_loaded_muse_paged_kv(
    model: &LlamaModel,
    cfg: &super::ServeConfig,
) -> Result<Option<KvCacheConfig>> {
    if !cfg.paged_kv {
        return Ok(None);
    }
    let Some(mu) = &model.muse else {
        return Ok(None);
    };
    let is_dynamic_rope = matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
    let has_global_nope = mu.config.is_swa.iter().any(|&s| !s);
    check_muse_paged_kv_rules(is_dynamic_rope, has_global_nope, &cfg.kv_config)?;
    let mut kv = cfg.kv_config;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    Ok(Some(kv))
}

/// Checked local SWA + active Exact staging/scratch byte budget for a loaded Muse-Glimmer model.
pub(crate) fn muse_paged_raw_bytes_checked(
    model: &LlamaModel,
    kv: &KvCacheConfig,
    slots: usize,
    radix_cap: Option<usize>,
) -> Result<Option<usize>> {
    let Some(mu) = &model.muse else {
        return Ok(None);
    };
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));
    let n_swa = mu.config.is_swa.iter().filter(|&&s| s).count();
    let act_dt = model.activation_dtype();
    let store_dt = kv.store_dt(act_dt);
    muse_paged_local_bytes_checked(
        n_swa,
        model.config.num_heads,
        model.config.num_kv_heads,
        model.config.head_dim,
        mu.config.sliding_window,
        kv.prefill_chunk,
        store_dt,
        act_dt,
        slots,
        radix,
    )
    .map(Some)
}

/// Parse `(n_glo, n_swa)` from `muse-glimmer.attention.sliding_window_pattern` matching
/// `src/gguf/muse.rs:29-48` and `reference::muse::swa_pattern_from_period` in O(1) for
/// scalar/omitted patterns.
fn parse_muse_header_pattern(h: &Header, layers: usize) -> Result<(usize, usize)> {
    match hdr_get(h, "muse-glimmer.attention.sliding_window_pattern") {
        Some(Value::Array(arr)) => {
            let b = arr.as_bools().ok_or_else(|| {
                fmt_muse("muse-glimmer.attention.sliding_window_pattern must be a boolean array or integer period")
            })?;
            if b.len() < layers {
                return Err(fmt_muse(
                    "muse-glimmer.attention.sliding_window_pattern shorter than block_count",
                ));
            }
            let n_swa = b[..layers].iter().filter(|&&s| s).count();
            Ok((layers - n_swa, n_swa))
        }
        Some(v) => {
            let p = v.as_u64().and_then(|x| usize::try_from(x).ok()).ok_or_else(|| {
                fmt_muse("muse-glimmer.attention.sliding_window_pattern must be a boolean array or non-negative integer")
            })?;
            if p <= 1 {
                Ok((layers, 0))
            } else {
                let n_glo = layers / p;
                Ok((n_glo, layers - n_glo))
            }
        }
        None => {
            let n_glo = layers / 4;
            Ok((n_glo, layers - n_glo))
        }
    }
}

struct MuseHeaderDims {
    n_glo: usize,
    n_swa: usize,
    heads: usize,
    hkv: usize,
    head_dim: usize,
    window: usize,
    is_dynamic_rope: bool,
}

fn parse_muse_header_dims(h: &Header) -> Result<MuseHeaderDims> {
    let int = |k: &str| hdr_get(h, &format!("muse-glimmer.{k}")).and_then(Value::as_u64);
    let mtp = int("nextn_predict_layers")
        .and_then(|x| usize::try_from(x).ok())
        .unwrap_or(0);
    let layers = int("block_count")
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .filter(|&l| l > 0)
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.block_count"))?;
    let window = int("attention.sliding_window")
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.sliding_window"))?;
    let (n_glo, n_swa) = parse_muse_header_pattern(h, layers)?;
    if n_swa > 0 && window == 0 {
        return Err(fmt_muse(
            "muse-glimmer.attention.sliding_window must be >= 1 when SWA layers are active",
        ));
    }
    let heads = int("attention.head_count")
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&x| x > 0)
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.head_count"))?;
    let hkv = match hdr_get(h, "muse-glimmer.attention.head_count_kv") {
        None => heads,
        Some(v) => v
            .as_u64()
            .and_then(|x| usize::try_from(x).ok())
            .filter(|&x| x > 0)
            .ok_or_else(|| fmt_muse("invalid muse-glimmer.attention.head_count_kv"))?,
    };
    let head_dim = int("attention.key_length")
        .or_else(|| int("embedding_length").map(|d| d / heads as u64))
        .and_then(|x| usize::try_from(x).ok())
        .filter(|&d| d > 0)
        .ok_or_else(|| fmt_muse("missing or invalid muse-glimmer.attention.key_length"))?;
    let is_dynamic_rope = match hdr_get(h, "muse-glimmer.rope.scaling.type") {
        None => false,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| fmt_muse("muse-glimmer.rope.scaling.type must be a string"))?;
            s == "dynamic"
        }
    };
    Ok(MuseHeaderDims { n_glo, n_swa, heads, hkv, head_dim, window, is_dynamic_rope })
}

/// Inspect a `muse-glimmer` GGUF header without reading weights (`Ok(None)` for non-Muse or
/// unreadable/missing paths; returns `(is_dynamic_rope, has_global_nope)` for Muse headers).
fn inspect_muse_paged_header(path: &Path) -> Result<Option<(bool, bool)>> {
    if path.is_dir() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    if hdr_get(&h, "general.architecture").and_then(Value::as_str) != Some("muse-glimmer") {
        return Ok(None);
    }
    let is_dynamic_rope = match hdr_get(&h, "muse-glimmer.rope.scaling.type") {
        None => false,
        Some(v) => {
            let s = v
                .as_str()
                .ok_or_else(|| fmt_muse("muse-glimmer.rope.scaling.type must be a string"))?;
            s == "dynamic"
        }
    };
    let int = |k: &str| hdr_get(&h, &format!("muse-glimmer.{k}")).and_then(Value::as_u64);
    let mtp = int("nextn_predict_layers")
        .and_then(|x| usize::try_from(x).ok())
        .unwrap_or(0);
    let has_global_nope = if let Some(layers) = int("block_count")
        .and_then(|x| usize::try_from(x).ok())
        .and_then(|l| l.checked_sub(mtp))
        .filter(|&l| l > 0)
    {
        let (n_glo, n_swa) = parse_muse_header_pattern(&h, layers)?;
        if let Some(w) = int("attention.sliding_window").and_then(|x| usize::try_from(x).ok())
            && n_swa > 0
            && w == 0
        {
            return Err(fmt_muse(
                "muse-glimmer.attention.sliding_window must be >= 1 when SWA layers are active",
            ));
        }
        n_glo > 0
    } else {
        true
    };
    Ok(Some((is_dynamic_rope, has_global_nope)))
}

/// True when `path` is a readable `muse-glimmer` GGUF file.
pub(super) fn is_muse_paged_header(path: &Path) -> bool {
    !path.is_dir()
        && crate::gguf::parse_header_from_file(path)
            .ok()
            .and_then(|h| hdr_get(&h, "general.architecture").and_then(Value::as_str).map(|s| s == "muse-glimmer"))
            .unwrap_or(false)
}

/// Bounded header-only pre-load validator for Muse-Glimmer `--paged-kv` compatibility.
pub fn validate_path_paged_kv_muse(path: &Path, cfg: &super::ServeConfig) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((is_dynamic_rope, has_global_nope)) = inspect_muse_paged_header(path)? else {
        return Ok(());
    };
    super::validate_paged_kv_embeddings(cfg)?;
    super::validate_paged_kv_global_flags(cfg, false, false, false)?;
    check_muse_paged_kv_rules(is_dynamic_rope, has_global_nope, &cfg.kv_config)
}

/// Single-inspection pre-load validator + `--kv-quant auto -> dense` normalizer for Muse-Glimmer
/// `--paged-kv` paths.
#[doc(hidden)]
pub fn validate_and_resolve_path_paged_kv_muse(path: &Path, cfg: &mut super::ServeConfig) -> Result<()> {
    if !cfg.paged_kv {
        return Ok(());
    }
    let Some((is_dynamic_rope, has_global_nope)) = inspect_muse_paged_header(path)? else {
        return Ok(());
    };
    super::validate_paged_kv_embeddings(cfg)?;
    super::validate_paged_kv_global_flags(cfg, false, false, false)?;
    check_muse_paged_kv_rules(is_dynamic_rope, has_global_nope, &cfg.kv_config)?;
    if cfg.kv_config.quant == Some(KvQuant::Auto) {
        cfg.kv_config.quant = None;
    }
    Ok(())
}

/// Header-only checked paged KV byte estimator for an already-parsed `muse-glimmer` [`Header`].
#[allow(clippy::too_many_arguments)]
pub(super) fn estimate_muse_header_paged_bytes(
    h: &Header,
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    f32_residual: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    let dims = parse_muse_header_dims(h)?;
    check_muse_paged_kv_rules(dims.is_dynamic_rope, dims.n_glo > 0, kv_cfg)?;
    let mut kv = *kv_cfg;
    if kv.quant == Some(KvQuant::Auto) {
        kv.quant = None;
    }
    let ov = || Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into());
    let act_dt = if f32_residual { Dtype::F32 } else { hdr_emb_dt(h, path) };
    let store_dt = kv.store_dt(act_dt);
    let eff_chunk = kv
        .prefill_chunk
        .filter(|&c| c > 0)
        .or((serve_prefill_chunk > 0).then_some(serve_prefill_chunk));
    let radix = radix_cap.unwrap_or_else(|| slots.saturating_mul(6).clamp(6, 16));

    // Checked global NoPE pool bytes (exact parity with `PagedKvPool::estimate_bucketed_bytes`).
    let per_slot_blocks = ctx_size.div_ceil(KV_BLOCK_SIZE).max(1);
    let num_blocks = slots.max(1).checked_mul(per_slot_blocks).ok_or_else(ov)?;
    let blk_rows = num_blocks
        .checked_mul(dims.hkv)
        .and_then(|v| v.checked_mul(KV_BLOCK_SIZE))
        .ok_or_else(ov)?;
    let raw_side = blk_rows
        .checked_mul(dims.head_dim)
        .and_then(|v| v.checked_mul(store_dt.size()))
        .ok_or_else(ov)?;
    let dense_side = crate::alloc::bucket(raw_side);
    if dense_side < raw_side || dense_side == usize::MAX {
        return Err(ov());
    }
    let _planes_check = dense_side
        .checked_mul(2)
        .and_then(|l| dims.n_glo.checked_mul(l))
        .ok_or_else(ov)?;
    let global_bytes = PagedKvPool::estimate_bucketed_bytes(
        dims.n_glo, num_blocks, dims.hkv, KV_BLOCK_SIZE, dims.head_dim, store_dt, None, false,
    );
    if global_bytes == usize::MAX {
        return Err(ov());
    }

    let local_bytes = muse_paged_local_bytes_checked(
        dims.n_swa,
        dims.heads,
        dims.hkv,
        dims.head_dim,
        dims.window,
        eff_chunk,
        store_dt,
        act_dt,
        slots,
        radix,
    )?;

    let total = global_bytes.checked_add(local_bytes).ok_or_else(ov)?;
    Ok(Some(total as u64))
}

/// Checked header-only paged KV byte estimator for a `muse-glimmer` path, honoring `f32_residual`.
/// Returns `Ok(None)` when `path` is not a readable `muse-glimmer` GGUF file.
#[allow(clippy::too_many_arguments)]
pub(crate) fn estimate_path_paged_kv_bytes_muse_checked(
    path: &Path,
    ctx_size: usize,
    slots: usize,
    kv_cfg: &KvCacheConfig,
    f32_residual: bool,
    serve_prefill_chunk: usize,
    radix_cap: Option<usize>,
) -> Result<Option<u64>> {
    if path.is_dir() {
        return Ok(None);
    }
    let Ok(h) = crate::gguf::parse_header_from_file(path) else {
        return Ok(None);
    };
    if hdr_get(&h, "general.architecture").and_then(Value::as_str) != Some("muse-glimmer") {
        return Ok(None);
    }
    estimate_muse_header_paged_bytes(
        &h, path, ctx_size, slots, kv_cfg, f32_residual, serve_prefill_chunk, radix_cap,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use crate::kvcache::{PagedKvPool, PagedPoolGeometry};
    use crate::serve::paged::{estimate_path_paged_kv_bytes_checked, paged_raw_bytes, paged_slot_geometry};
    use crate::Device;

    fn write_tiny_muse_gguf(path: &Path, w_ty: GgmlType) -> Result<()> {
        let (d, im, h, hkv, hd, win, layers, vocab) = (32usize, 64, 4, 2, 16, 4, 4, 64);
        let is_swa = vec![true, true, true, false];
        let k = |s: &str| format!("muse-glimmer.{s}");
        let md = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            (k("block_count"), Value::U32(layers as u32)),
            (k("context_length"), Value::U32(256)),
            (k("embedding_length"), Value::U32(d as u32)),
            (k("feed_forward_length"), Value::U32(im as u32)),
            (k("attention.head_count"), Value::U32(h as u32)),
            (k("attention.head_count_kv"), Value::U32(hkv as u32)),
            (k("attention.key_length"), Value::U32(hd as u32)),
            (k("attention.value_length"), Value::U32(hd as u32)),
            (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
            (k("rope.freq_base"), Value::F32(500_000.0)),
            (k("attention.sliding_window"), Value::U32(win as u32)),
            (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa))),
            (k("vocab_size"), Value::U32(vocab as u32)),
        ];
        let (mut specs, mut blobs) = (Vec::new(), Vec::new());
        let mut add = |name: String, ty: GgmlType, dims: &[usize]| {
            let n: usize = dims.iter().product();
            let bpe = if ty == GgmlType::F32 { 4 } else { 2 };
            blobs.push(vec![0u8; n * bpe]);
            specs.push(TensorSpec { name, ty, dims: dims.to_vec() });
        };
        add("token_embd.weight".into(), w_ty, &[d, vocab]);
        add("output_norm.weight".into(), GgmlType::F32, &[d]);
        add("output.weight".into(), w_ty, &[d, vocab]);
        for i in 0..layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), GgmlType::F32, &[d]);
            add(p("attn_q.weight"), w_ty, &[d, h * hd]);
            add(p("attn_k.weight"), w_ty, &[d, hkv * hd]);
            add(p("attn_v.weight"), w_ty, &[d, hkv * hd]);
            add(p("attn_output.weight"), w_ty, &[h * hd, d]);
            add(p("attn_q_norm.weight"), GgmlType::F32, &[hd]);
            add(p("attn_k_norm.weight"), GgmlType::F32, &[hd]);
            add(p("attn_gate.weight"), w_ty, &[d, h * hd]);
            add(p("post_attention_norm.weight"), GgmlType::F32, &[d]);
            add(p("ffn_norm.weight"), GgmlType::F32, &[d]);
            add(p("ffn_gate.weight"), w_ty, &[d, im]);
            add(p("ffn_up.weight"), w_ty, &[d, im]);
            add(p("ffn_down.weight"), w_ty, &[im, d]);
            add(p("post_ffw_norm.weight"), GgmlType::F32, &[d]);
        }
        let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
        for b in &blobs { w.write_tensor(b)?; }
        w.finish()?;
        Ok(())
    }

    #[test]
    fn muse_header_vs_loaded_budget_parity_o1_guard_and_errors() -> Result<()> {
        for (tag, w_ty, f32_res, store_dt) in [
            ("bf16", GgmlType::BF16, false, None),
            ("f32", GgmlType::F32, false, None),
            ("f32res-bf16store", GgmlType::BF16, true, Some(Dtype::BF16)),
            ("bf16-f16store", GgmlType::BF16, false, Some(Dtype::F16)),
        ] {
            let path = crate::tmp_path::TmpPath::new("rmx-muse-est", &format!("{tag}.gguf"));
            write_tiny_muse_gguf(&path, w_ty)?;
            let model = Gguf::open(&path, Device::Cpu)?
                .load_model_with(GgufLoadOptions { f32_residual: f32_res, skip_mtp: true })?;
            let (ctx, slots, chunk, radix_cap) = (512usize, 2usize, 64usize, Some(4usize));
            let kv = KvCacheConfig { store_dtype: store_dt, prefill_chunk: Some(chunk), ..Default::default() };
            let (per_slot, blk_sz) = paged_slot_geometry(ctx, kv.quant);
            let want = (PagedKvPool::estimate_bucketed_bytes_for_model(&model, slots * per_slot, blk_sz, &kv) as u64)
                .saturating_add(paged_raw_bytes(&model, &kv, slots, radix_cap) as u64);
            let got = if f32_res {
                estimate_path_paged_kv_bytes_muse_checked(&path, ctx, slots, &kv, true, chunk, radix_cap)?.unwrap()
            } else {
                estimate_path_paged_kv_bytes_checked(&path, ctx, slots, &kv, false, chunk, radix_cap)?.unwrap()
            };
            assert_eq!(got, want, "{tag}: header estimate != loaded estimate");
            assert!(PagedPoolGeometry::swa_slot_bytes(&model, &kv) > 0);
        }

        // O(1) guard at 1_000_000_000 layers (both scalar period and omitted pattern).
        let kv = KvCacheConfig { prefill_chunk: Some(512), ..Default::default() };
        for (tag, include_pat) in [("scalar", true), ("omitted", false)] {
            let p_huge = crate::tmp_path::TmpPath::new("rmx-muse-1e9", &format!("{tag}.gguf"));
            let mut md = vec![
                ("general.architecture".into(), Value::String("muse-glimmer".into())),
                ("muse-glimmer.block_count".into(), Value::U64(1_000_000_000)),
                ("muse-glimmer.embedding_length".into(), Value::U32(256)),
                ("muse-glimmer.attention.head_count".into(), Value::U32(2)),
                ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
                ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
                ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
            ];
            if include_pat {
                md.push(("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)));
            }
            let mut w = GgufWriter::new(
                std::fs::File::create(&p_huge).map_err(|e| Error::Io(e.to_string()))?,
                &md,
                vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4, 4] }],
            )?;
            w.write_tensor(&[0u8; 4 * 4 * 2])?;
            w.finish()?;
            let est = estimate_path_paged_kv_bytes_checked(&p_huge, 512, 2, &kv, false, 512, None)?;
            assert!(est.is_some_and(|b| b > 0), "1e9 layers ({tag}) must stay O(1)");
        }

        // Checked arithmetic overflow -> pinned string.
        let p_ov = crate::tmp_path::TmpPath::new("rmx-muse-ov", "ov.gguf");
        let md_ov = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U64(u64::MAX / 4)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(8)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
            ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
        ];
        GgufWriter::new(std::fs::File::create(&p_ov).map_err(|e| Error::Io(e.to_string()))?, &md_ov, vec![])?.finish()?;
        let err = estimate_path_paged_kv_bytes_checked(&p_ov, 512, 2, &kv, false, 512, None).unwrap_err();
        assert!(
            matches!(err, Error::InvalidArgument(ref m) if m == "--paged-kv: local KV memory budget overflows"),
            "unexpected overflow err: {err:?}"
        );

        // Malformed header (truncated sliding_window_pattern) -> Error::Format("Muse-Glimmer paged KV geometry: ...")
        let p_bad = crate::tmp_path::TmpPath::new("rmx-muse-bad", "bad.gguf");
        let md_bad = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
            ("muse-glimmer.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(vec![true, false]))),
        ];
        GgufWriter::new(std::fs::File::create(&p_bad).map_err(|e| Error::Io(e.to_string()))?, &md_bad, vec![])?.finish()?;
        let err = estimate_path_paged_kv_bytes_checked(&p_bad, 512, 2, &kv, false, 512, None).unwrap_err();
        assert!(
            matches!(err, Error::Format(ref m) if m.starts_with("Muse-Glimmer paged KV geometry: ")),
            "unexpected malformed err: {err:?}"
        );

        // Muse-30B/1.5 budget projection sanity: 52L (39 SWA / 13 global), Hkv=2, D=128, W=2048, BF16.
        // 3.25 MiB/blk global pool, 97.5 MiB/slot SWA at chunk=512, 156 MiB/slot SWA at chunk=2048.
        let p30 = crate::tmp_path::TmpPath::new("rmx-muse-30b", "hdr.gguf");
        let md30 = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(52)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(32)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
            ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
        ];
        let mut w30 = GgufWriter::new(
            std::fs::File::create(&p30).map_err(|e| Error::Io(e.to_string()))?,
            &md30,
            vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4, 4] }],
        )?;
        w30.write_tensor(&[0u8; 4 * 4 * 2])?;
        w30.finish()?;
        let swa_512 = crate::kvcache::pool::swa_ring_layer_bytes(39, 2, crate::kvcache::paged_swa_ring_rows(2048, Some(512)), 128, Dtype::BF16);
        let swa_2048 = crate::kvcache::pool::swa_ring_layer_bytes(39, 2, crate::kvcache::paged_swa_ring_rows(2048, Some(2048)), 128, Dtype::BF16);
        assert_eq!(swa_512, 39 * 2_621_440); // 97.5 MiB
        assert_eq!(swa_2048, 39 * 4_194_304); // 156 MiB
        let glo_1blk = PagedKvPool::estimate_bucketed_bytes(13, 1, 2, KV_BLOCK_SIZE, 128, Dtype::BF16, None, false);
        assert!(glo_1blk >= 13 * 262_144, "global 1-block pool must charge >= 3.25 MiB (got {glo_1blk})");
        assert!(estimate_path_paged_kv_bytes_checked(&p30, 256, 1, &kv, false, 512, Some(0))?.unwrap() > (glo_1blk + swa_512) as u64);
        Ok(())
    }
}
