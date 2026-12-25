//! `wsp-prelude-v1` cached prelude activation bundle: schema, atomic writer, zero-`mmap` loader,
//! and strict provenance / `W0Identity` / shape-config validator (`approved-spec.md` Slice 2).
//!
//! Tensors stored in `wsp-prelude-v1`:
//! - `x0`: 3-D `[B, S, D]` (`BF16`) — never flat `[B*S, D]` or `[1, B*S, D]` so MLA sequence
//!   boundaries remain isolated across prompts.
//! - `token_ids`: 2-D `[B, S]` (`U32`)
//! - `seq_lens`: 1-D `[B]` (`U32`)
//! - `x0_streams` (optional, required when `hc_mult > 1`): 4-D `[B, S, hc_mult, D]` (`BF16`).

use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::safetensors::{
    TensorInfo, encode_raw_safetensors, parse_header_from_fd, read_tensor_bytes_from_fd,
};
use crate::wsp::W0Identity;
use crate::wsp::atomic_io::{read_bounded_file, write_atomic_file};
use crate::wsp::identity::MAX_W0_CONFIG_BYTES;
use crate::{Array, Device, Dtype, Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Required `rustymetal.format` metadata value for cached prelude bundles.
pub const PRELUDE_FORMAT_VERSION: &str = "wsp-prelude-v1";
/// Required `exec_mode` metadata value (`wsp cache-prelude` runs strictly under `ExecMode::Exact`).
pub const PRELUDE_EXEC_MODE: &str = "exact";

/// Provenance and geometry metadata stored in `wsp-prelude-v1` `__metadata__`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreludeMetadata {
    pub format: String,
    pub w0_sha256: String,
    pub prompts_sha256: String,
    pub tokenizer_sha256: String,
    pub model_arch: String,
    pub slot: usize,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub batch_size: usize,
    pub seq_len: usize,
    pub loop_swa_window: usize,
    pub exec_mode: String,
    pub hc_mult: usize,
}

/// Expected target model specification checked when validating a cached `wsp-prelude-v1` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreludeModelSpec {
    pub w0_sha256: String,
    pub model_arch: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub loop_swa_window: usize,
    pub hc_mult: usize,
}

fn non_empty_str<'a>(j: &'a Json, key: &str) -> Option<&'a str> {
    j.get(key).and_then(Json::as_str).filter(|s| !s.is_empty())
}

fn json_usize(j: &Json, key: &str) -> Option<usize> {
    j.get(key).and_then(Json::as_u64).and_then(|u| usize::try_from(u).ok())
}

pub(super) fn has_glm_loop_architecture(root: &Json) -> bool {
    let arch = root
        .get("architectures")
        .and_then(Json::as_array)
        .and_then(|a| a.first())
        .and_then(Json::as_str);
    matches!(arch, Some("GlmLoopForConditionalGeneration" | "GlmLoopForCausalLM"))
}

pub(super) fn is_glm_loop_config(root: &Json) -> bool {
    let mt = |j: &Json| {
        matches!(j.get("model_type").and_then(Json::as_str), Some("glm_loop" | "glm_loop_text"))
    };
    mt(root) || root.get("text_config").is_some_and(mt) || has_glm_loop_architecture(root)
}

impl PreludeModelSpec {
    /// Build a [`PreludeModelSpec`] from a safetensors directory without mapping or loading weights.
    pub fn from_safetensors_dir_header_only(dir: &Path) -> Result<Self> {
        let w0 = W0Identity::from_safetensors_dir_header_only(dir)?;
        let cfg_bytes = read_bounded_file(&dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
        let root = json::parse_bytes(&cfg_bytes)?;
        Ok(Self::from_config(&root, w0))
    }

    pub(super) fn from_config(root: &Json, w0: W0Identity) -> Self {
        let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(root);
        let is_glm_loop = is_glm_loop_config(root);
        let model_arch = if is_glm_loop {
            non_empty_str(cfg, "model_type")
                .or_else(|| non_empty_str(root, "model_type"))
                .unwrap_or("glm_loop")
        } else {
            cfg.get("model_type")
                .or_else(|| root.get("model_type"))
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("llama")
        }
        .to_string();
        let loop_swa_window = if is_glm_loop {
            json_usize(cfg, "loop_swa_window")
                .or_else(|| json_usize(cfg, "sliding_window"))
                .unwrap_or(128)
        } else {
            cfg.get("loop_swa_window")
                .or_else(|| cfg.get("sliding_window"))
                .and_then(Json::as_u64)
                .and_then(|u| usize::try_from(u).ok())
                .unwrap_or(0)
        };
        let hc_mult = json_usize(cfg, "hc_mult").unwrap_or(1);
        Self {
            w0_sha256: w0.w0_sha256,
            model_arch,
            num_layers: w0.num_layers,
            hidden_size: w0.hidden_size,
            loop_swa_window,
            hc_mult: hc_mult.max(1),
        }
    }

    /// Build a [`PreludeModelSpec`] from an already-loaded [`LlamaModel`] and its safetensors `dir`.
    pub fn from_loaded_model(dir: &Path, model: &LlamaModel) -> Result<Self> {
        let w0 = match model.w0_identity() {
            Some(id) => id.clone(),
            None => W0Identity::from_safetensors_dir(dir, model)?,
        };
        let cfg_bytes = read_bounded_file(&dir.join("config.json"), MAX_W0_CONFIG_BYTES)?;
        let root = json::parse_bytes(&cfg_bytes)?;
        let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&root);
        let is_glm_loop = is_glm_loop_config(&root);
        let model_arch = if is_glm_loop {
            non_empty_str(cfg, "model_type")
                .or_else(|| non_empty_str(&root, "model_type"))
                .unwrap_or("glm_loop")
        } else {
            cfg.get("model_type")
                .or_else(|| root.get("model_type"))
                .and_then(Json::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or(if model.glm5.is_some() { "glm5" } else { "llama" })
        }
        .to_string();
        let (loop_swa_window, hc_mult) = match &model.glm5 {
            Some(g5) => (
                g5.config.loop_cfg.as_ref().map_or(0, |lc| lc.loop_swa_window),
                g5.config.hc_mult.max(1),
            ),
            None => (
                cfg.get("loop_swa_window")
                    .or_else(|| cfg.get("sliding_window"))
                    .and_then(Json::as_u64)
                    .and_then(|u| usize::try_from(u).ok())
                    .unwrap_or(0),
                1,
            ),
        };
        Ok(Self {
            w0_sha256: w0.w0_sha256,
            model_arch,
            num_layers: w0.num_layers,
            hidden_size: w0.hidden_size,
            loop_swa_window,
            hc_mult,
        })
    }
}

/// Complete validated `wsp-prelude-v1` bundle.
pub struct PreludeBundle {
    pub meta: PreludeMetadata,
    /// 3-D `[B, S, D]` `BF16` residual state at the entry to `meta.slot`.
    pub x0: Array,
    /// 2-D `[B, S]` `U32` padded prompt token IDs.
    pub token_ids: Array,
    /// 1-D `[B]` `U32` actual unpadded token counts per batch row (`<= S`).
    pub seq_lens: Array,
    /// Optional 4-D `[B, S, hc_mult, D]` `BF16` multi-stream residual state (`hc_mult > 1`).
    pub x0_streams: Option<Array>,
}

fn is_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn bad_meta_err(path: &Path, key: &str) -> Error {
    Error::Format(format!(
        "wsp prelude: {} missing or invalid metadata key \"{key}\"",
        path.display()
    ))
}

fn shape_mismatch_err(field: &str, got: impl std::fmt::Display, want: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!(
        "wsp prelude: shape/config mismatch ({field}: prelude {got}, model {want})"
    ))
}

fn parse_canonical_usize(raw: &str) -> Option<usize> {
    let v = raw.parse::<usize>().ok()?;
    (v.to_string() == raw).then_some(v)
}

/// Parse and validate all required `wsp-prelude-v1` `__metadata__` keys from raw safetensors pairs.
pub fn parse_prelude_metadata(path: &Path, pairs: &[(String, String)]) -> Result<PreludeMetadata> {
    let map: BTreeMap<&str, &str> = pairs.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let req = |key: &str| -> Result<&str> {
        map.get(key).copied().ok_or_else(|| bad_meta_err(path, key))
    };

    let format = req("rustymetal.format")?;
    if format != PRELUDE_FORMAT_VERSION {
        return Err(bad_meta_err(path, "rustymetal.format"));
    }
    let w0_sha256 = req("w0_sha256")?;
    if !is_sha256_hex(w0_sha256) {
        return Err(bad_meta_err(path, "w0_sha256"));
    }
    let prompts_sha256 = req("prompts_sha256")?;
    if !is_sha256_hex(prompts_sha256) {
        return Err(bad_meta_err(path, "prompts_sha256"));
    }
    let tokenizer_sha256 = req("tokenizer_sha256")?;
    if !is_sha256_hex(tokenizer_sha256) {
        return Err(bad_meta_err(path, "tokenizer_sha256"));
    }
    let model_arch = req("model_arch")?;
    if model_arch.is_empty() {
        return Err(bad_meta_err(path, "model_arch"));
    }
    let req_pos = |key: &str| -> Result<usize> {
        let raw = req(key)?;
        parse_canonical_usize(raw).filter(|&v| v >= 1).ok_or_else(|| bad_meta_err(path, key))
    };
    let slot = req_pos("slot")?;
    let num_layers = req_pos("num_layers")?;
    let hidden_size = req_pos("hidden_size")?;
    let batch_size = req_pos("batch_size")?;
    let seq_len = req_pos("seq_len")?;
    let loop_swa_window = parse_canonical_usize(req("loop_swa_window")?)
        .ok_or_else(|| bad_meta_err(path, "loop_swa_window"))?;
    let exec_mode = req("exec_mode")?;
    if exec_mode != PRELUDE_EXEC_MODE {
        return Err(bad_meta_err(path, "exec_mode"));
    }
    let hc_mult = match map.get("hc_mult").copied() {
        Some(raw) => parse_canonical_usize(raw)
            .filter(|&v| v >= 1)
            .ok_or_else(|| bad_meta_err(path, "hc_mult"))?,
        None => 1,
    };

    Ok(PreludeMetadata {
        format: format.to_string(),
        w0_sha256: w0_sha256.to_string(),
        prompts_sha256: prompts_sha256.to_string(),
        tokenizer_sha256: tokenizer_sha256.to_string(),
        model_arch: model_arch.to_string(),
        slot,
        num_layers,
        hidden_size,
        batch_size,
        seq_len,
        loop_swa_window,
        exec_mode: exec_mode.to_string(),
        hc_mult,
    })
}

fn validate_against_model(
    meta: &PreludeMetadata,
    tensors: &BTreeMap<&str, &TensorInfo>,
    expected: &PreludeModelSpec,
) -> Result<()> {
    if meta.w0_sha256 != expected.w0_sha256 {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: W0 digest mismatch (prelude {}, loaded model {})",
            meta.w0_sha256, expected.w0_sha256
        )));
    }
    if meta.model_arch != expected.model_arch {
        return Err(shape_mismatch_err("model_arch", &meta.model_arch, &expected.model_arch));
    }
    if meta.num_layers != expected.num_layers {
        return Err(shape_mismatch_err("num_layers", meta.num_layers, expected.num_layers));
    }
    if meta.hidden_size != expected.hidden_size {
        return Err(shape_mismatch_err("hidden_size", meta.hidden_size, expected.hidden_size));
    }
    if meta.loop_swa_window != expected.loop_swa_window {
        return Err(shape_mismatch_err(
            "loop_swa_window",
            meta.loop_swa_window,
            expected.loop_swa_window,
        ));
    }
    if meta.slot > expected.num_layers {
        return Err(shape_mismatch_err("slot", meta.slot, expected.num_layers));
    }
    if meta.hc_mult != expected.hc_mult {
        return Err(shape_mismatch_err("hc_mult", meta.hc_mult, expected.hc_mult));
    }

    let want_x0 = [meta.batch_size, meta.seq_len, meta.hidden_size];
    let x0_info = tensors
        .get("x0")
        .ok_or_else(|| shape_mismatch_err("x0", "missing", format!("{want_x0:?}")))?;
    if x0_info.dtype != "BF16" {
        return Err(shape_mismatch_err("x0.dtype", &x0_info.dtype, "BF16"));
    }
    if x0_info.shape != want_x0 {
        return Err(shape_mismatch_err(
            "x0.shape",
            format!("{:?}", x0_info.shape),
            format!("{want_x0:?}"),
        ));
    }

    let want_ids = [meta.batch_size, meta.seq_len];
    let ids_info = tensors
        .get("token_ids")
        .ok_or_else(|| shape_mismatch_err("token_ids", "missing", format!("{want_ids:?}")))?;
    if ids_info.dtype != "U32" {
        return Err(shape_mismatch_err("token_ids.dtype", &ids_info.dtype, "U32"));
    }
    if ids_info.shape != want_ids {
        return Err(shape_mismatch_err(
            "token_ids.shape",
            format!("{:?}", ids_info.shape),
            format!("{want_ids:?}"),
        ));
    }

    let want_lens = [meta.batch_size];
    let lens_info = tensors
        .get("seq_lens")
        .ok_or_else(|| shape_mismatch_err("seq_lens", "missing", format!("{want_lens:?}")))?;
    if lens_info.dtype != "U32" {
        return Err(shape_mismatch_err("seq_lens.dtype", &lens_info.dtype, "U32"));
    }
    if lens_info.shape != want_lens {
        return Err(shape_mismatch_err(
            "seq_lens.shape",
            format!("{:?}", lens_info.shape),
            format!("{want_lens:?}"),
        ));
    }

    let want_streams = [meta.batch_size, meta.seq_len, expected.hc_mult, meta.hidden_size];
    match tensors.get("x0_streams") {
        Some(s_info) => {
            if s_info.dtype != "BF16" {
                return Err(shape_mismatch_err("x0_streams.dtype", &s_info.dtype, "BF16"));
            }
            if s_info.shape != want_streams {
                return Err(shape_mismatch_err(
                    "x0_streams.shape",
                    format!("{:?}", s_info.shape),
                    format!("{want_streams:?}"),
                ));
            }
        }
        None if expected.hc_mult > 1 => {
            return Err(shape_mismatch_err(
                "x0_streams",
                "missing",
                format!("{want_streams:?}"),
            ));
        }
        None => {}
    }
    Ok(())
}

/// Serialize `bundle` to `wsp-prelude-v1` safetensors bytes and write atomically via
/// [`write_atomic_file`] (`O_NOFOLLOW | create_new`, `0o600`, `still_ours`, `sync_all`, parent `fsync`).
pub fn save_prelude_atomic(
    path: &Path,
    bundle: &PreludeBundle,
    active_inputs: &[&Path],
) -> Result<()> {
    let m = &bundle.meta;
    if m.format != PRELUDE_FORMAT_VERSION {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: format must be {PRELUDE_FORMAT_VERSION:?}, got {:?}",
            m.format
        )));
    }
    if m.exec_mode != PRELUDE_EXEC_MODE {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: exec_mode must be {PRELUDE_EXEC_MODE:?}, got {:?}",
            m.exec_mode
        )));
    }
    if !is_sha256_hex(&m.w0_sha256)
        || !is_sha256_hex(&m.prompts_sha256)
        || !is_sha256_hex(&m.tokenizer_sha256)
    {
        return Err(Error::InvalidArgument("wsp prelude: provenance digests must be 64-char hex".into()));
    }
    let want_x0 = [m.batch_size, m.seq_len, m.hidden_size];
    if bundle.x0.dtype() != Dtype::BF16 || bundle.x0.shape() != want_x0 {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: x0 must be 3-D BF16 {want_x0:?}, got {:?} {:?}",
            bundle.x0.dtype(),
            bundle.x0.shape()
        )));
    }
    let want_ids = [m.batch_size, m.seq_len];
    if bundle.token_ids.dtype() != Dtype::U32 || bundle.token_ids.shape() != want_ids {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: token_ids must be U32 {want_ids:?}, got {:?} {:?}",
            bundle.token_ids.dtype(),
            bundle.token_ids.shape()
        )));
    }
    let want_lens = [m.batch_size];
    if bundle.seq_lens.dtype() != Dtype::U32 || bundle.seq_lens.shape() != want_lens {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: seq_lens must be U32 {want_lens:?}, got {:?} {:?}",
            bundle.seq_lens.dtype(),
            bundle.seq_lens.shape()
        )));
    }
    if m.hc_mult == 0 {
        return Err(Error::InvalidArgument("wsp prelude: hc_mult must be >= 1".into()));
    }
    if m.hc_mult > 1 && bundle.x0_streams.is_none() {
        return Err(Error::InvalidArgument(format!(
            "wsp prelude: hc_mult={} > 1 requires x0_streams tensor",
            m.hc_mult
        )));
    }
    if let Some(xs) = &bundle.x0_streams {
        let want_xs = [m.batch_size, m.seq_len, m.hc_mult, m.hidden_size];
        if xs.dtype() != Dtype::BF16 || xs.shape() != want_xs {
            return Err(Error::InvalidArgument(format!(
                "wsp prelude: x0_streams must be 4-D BF16 {want_xs:?}, got {:?} {:?}",
                xs.dtype(),
                xs.shape()
            )));
        }
    }

    let x0_bits = bundle.x0.to_bits()?;
    let mut x0_bytes = Vec::with_capacity(x0_bits.len() * 2);
    for b in x0_bits {
        x0_bytes.extend_from_slice(&(b as u16).to_le_bytes());
    }
    let ids_bits = bundle.token_ids.to_bits()?;
    let mut ids_bytes = Vec::with_capacity(ids_bits.len() * 4);
    for b in ids_bits {
        ids_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let lens_bits = bundle.seq_lens.to_bits()?;
    let mut lens_bytes = Vec::with_capacity(lens_bits.len() * 4);
    for b in lens_bits {
        lens_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let streams_bytes = if let Some(xs) = &bundle.x0_streams {
        let bits = xs.to_bits()?;
        let mut raw = Vec::with_capacity(bits.len() * 2);
        for b in bits {
            raw.extend_from_slice(&(b as u16).to_le_bytes());
        }
        Some((xs.shape().to_vec(), raw))
    } else {
        None
    };

    let mut tensors: Vec<(&str, &str, &[usize], &[u8])> = vec![
        ("x0", "BF16", bundle.x0.shape(), &x0_bytes),
        ("token_ids", "U32", bundle.token_ids.shape(), &ids_bytes),
        ("seq_lens", "U32", bundle.seq_lens.shape(), &lens_bytes),
    ];
    if let Some((ref sh, ref raw)) = streams_bytes {
        tensors.push(("x0_streams", "BF16", sh.as_slice(), raw.as_slice()));
    }

    let slot_s = m.slot.to_string();
    let nl_s = m.num_layers.to_string();
    let hs_s = m.hidden_size.to_string();
    let bs_s = m.batch_size.to_string();
    let sl_s = m.seq_len.to_string();
    let swa_s = m.loop_swa_window.to_string();
    let hc_s = m.hc_mult.to_string();
    let meta_pairs: [(&str, &str); 13] = [
        ("rustymetal.format", m.format.as_str()),
        ("w0_sha256", m.w0_sha256.as_str()),
        ("prompts_sha256", m.prompts_sha256.as_str()),
        ("tokenizer_sha256", m.tokenizer_sha256.as_str()),
        ("model_arch", m.model_arch.as_str()),
        ("slot", slot_s.as_str()),
        ("num_layers", nl_s.as_str()),
        ("hidden_size", hs_s.as_str()),
        ("batch_size", bs_s.as_str()),
        ("seq_len", sl_s.as_str()),
        ("loop_swa_window", swa_s.as_str()),
        ("exec_mode", m.exec_mode.as_str()),
        ("hc_mult", hc_s.as_str()),
    ];

    let encoded = encode_raw_safetensors(&tensors, &meta_pairs)?;
    write_atomic_file(path, "prelude", &encoded, active_inputs)
}

fn bytes_to_u16_le(raw: &[u8]) -> Result<Vec<u16>> {
    if !raw.len().is_multiple_of(2) {
        return Err(Error::Format(format!("wsp prelude: odd BF16 byte length {}", raw.len())));
    }
    Ok(raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect())
}

fn bytes_to_u32_le(raw: &[u8]) -> Result<Vec<u32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(Error::Format(format!("wsp prelude: non-multiple-of-4 U32 byte length {}", raw.len())));
    }
    Ok(raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
}

/// Validate a `wsp-prelude-v1` file's header against `expected` without `mmap` and load its
/// tensors onto `device`.
pub fn load_prelude(
    path: &Path,
    expected: &PreludeModelSpec,
    device: Device,
) -> Result<PreludeBundle> {
    let (mut file, header, meta) = open_prelude(path)?;
    load_prelude_from_fd(path, &mut file, header, meta, expected, device)
}

pub(super) fn open_prelude(path: &Path) -> Result<(std::fs::File, crate::safetensors::Header, PreludeMetadata)> {
    let mut file = crate::filemap::open_file_nonblocking(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let header = parse_header_from_fd(&mut file, path)?;
    let meta = parse_prelude_metadata(path, &header.2)?;
    Ok((file, header, meta))
}

pub(super) fn validate_prelude_header(meta: &PreludeMetadata, header: &crate::safetensors::Header, expected: &PreludeModelSpec) -> Result<()> {
    validate_against_model(meta, &header.1.iter().map(|t| (t.name.as_str(), t)).collect(), expected)
}

pub(super) fn load_prelude_from_fd(
    path: &Path, file: &mut std::fs::File, (data_start, infos, _): crate::safetensors::Header,
    meta: PreludeMetadata, expected: &PreludeModelSpec, device: Device,
) -> Result<PreludeBundle> {
    let by_name: BTreeMap<&str, &TensorInfo> = infos.iter().map(|t| (t.name.as_str(), t)).collect();
    validate_against_model(&meta, &by_name, expected)?;

    let x0_info = by_name["x0"];
    let x0_raw = read_tensor_bytes_from_fd(file, path, data_start, x0_info)?;
    let x0_u16 = bytes_to_u16_le(&x0_raw)?;
    let x0 = Array::from_bits16(&x0_u16, &x0_info.shape, Dtype::BF16, device)?;

    let ids_info = by_name["token_ids"];
    let ids_raw = read_tensor_bytes_from_fd(file, path, data_start, ids_info)?;
    let ids_u32 = bytes_to_u32_le(&ids_raw)?;
    let token_ids = Array::from_indices(&ids_u32, &ids_info.shape, device)?;

    let lens_info = by_name["seq_lens"];
    let lens_raw = read_tensor_bytes_from_fd(file, path, data_start, lens_info)?;
    let lens_u32 = bytes_to_u32_le(&lens_raw)?;
    for (i, &l) in lens_u32.iter().enumerate() {
        if (l as usize) > meta.seq_len {
            return Err(shape_mismatch_err(
                &format!("seq_lens[{i}]"),
                l,
                format!("<= {}", meta.seq_len),
            ));
        }
    }
    let seq_lens = Array::from_indices(&lens_u32, &lens_info.shape, device)?;

    let x0_streams = if let Some(&s_info) = by_name.get("x0_streams") {
        let s_raw = read_tensor_bytes_from_fd(file, path, data_start, s_info)?;
        let s_u16 = bytes_to_u16_le(&s_raw)?;
        Some(Array::from_bits16(&s_u16, &s_info.shape, Dtype::BF16, device)?)
    } else {
        None
    };

    Ok(PreludeBundle { meta, x0, token_ids, seq_lens, x0_streams })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn hex64(ch: char) -> String {
        std::iter::repeat_n(ch, 64).collect()
    }

    fn sample_spec() -> PreludeModelSpec {
        PreludeModelSpec {
            w0_sha256: hex64('a'),
            model_arch: "glm_loop".into(),
            num_layers: 78,
            hidden_size: 8,
            loop_swa_window: 128,
            hc_mult: 1,
        }
    }

    fn write_raw_prelude(
        path: &Path,
        x0_shape: &[usize],
        meta_overrides: &[(&str, Option<&str>)],
    ) {
        let b = 2usize;
        let s = 4usize;
        let d = 8usize;
        let x0_elems: usize = x0_shape.iter().product();
        let x0_bytes = vec![0u8; x0_elems * 2];
        let ids_bytes = vec![0u8; b * s * 4];
        let mut lens_bytes = Vec::with_capacity(b * 4);
        for _ in 0..b {
            lens_bytes.extend_from_slice(&(s as u32).to_le_bytes());
        }
        let w0 = hex64('a');
        let pr = hex64('b');
        let tk = hex64('c');
        let mut meta: BTreeMap<String, String> = BTreeMap::from([
            ("rustymetal.format".into(), PRELUDE_FORMAT_VERSION.into()),
            ("w0_sha256".into(), w0),
            ("prompts_sha256".into(), pr),
            ("tokenizer_sha256".into(), tk),
            ("model_arch".into(), "glm_loop".into()),
            ("slot".into(), "26".into()),
            ("num_layers".into(), "78".into()),
            ("hidden_size".into(), d.to_string()),
            ("batch_size".into(), b.to_string()),
            ("seq_len".into(), s.to_string()),
            ("loop_swa_window".into(), "128".into()),
            ("exec_mode".into(), PRELUDE_EXEC_MODE.into()),
            ("hc_mult".into(), "1".into()),
        ]);
        for &(k, v) in meta_overrides {
            match v {
                Some(val) => {
                    meta.insert(k.into(), val.into());
                }
                None => {
                    meta.remove(k);
                }
            }
        }
        let meta_refs: Vec<(&str, &str)> =
            meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
        let bytes = encode_raw_safetensors(
            &[
                ("x0", "BF16", x0_shape, &x0_bytes),
                ("token_ids", "U32", &[b, s], &ids_bytes),
                ("seq_lens", "U32", &[b], &lens_bytes),
            ],
            &meta_refs,
        )
        .unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn bad_metadata() {
        let dir = crate::tmp_path::TmpPath::dir("wsp-prelude", "bad-meta");
        let spec = sample_spec();
        let cases: [(&str, Option<&str>, &str); 6] = [
            ("rustymetal.format", None, "rustymetal.format"),
            ("rustymetal.format", Some("wsp-prelude-v99"), "rustymetal.format"),
            ("exec_mode", Some("fast"), "exec_mode"),
            ("w0_sha256", Some("not-a-sha256"), "w0_sha256"),
            ("slot", Some("0"), "slot"),
            ("tokenizer_sha256", None, "tokenizer_sha256"),
        ];
        for (idx, (k, v, want_key)) in cases.iter().enumerate() {
            let p = dir.join(format!("case-{idx}.safetensors"));
            write_raw_prelude(&p, &[2, 4, 8], &[(*k, *v)]);
            let err = load_prelude(&p, &spec, Device::Cpu).err().unwrap();
            assert_eq!(
                err.to_string(),
                format!(
                    "malformed input: wsp prelude: {} missing or invalid metadata key \"{want_key}\"",
                    p.display()
                )
            );
        }
    }

    #[test]
    fn w0_mismatch() {
        let dir = crate::tmp_path::TmpPath::dir("wsp-prelude", "w0-mismatch");
        let p = dir.join("x0.safetensors");
        let got = hex64('9');
        let want = hex64('a');
        write_raw_prelude(&p, &[2, 4, 8], &[("w0_sha256", Some(&got))]);
        let err = load_prelude(&p, &sample_spec(), Device::Cpu).err().unwrap();
        assert_eq!(
            err.to_string(),
            format!("invalid argument: wsp prelude: W0 digest mismatch (prelude {got}, loaded model {want})")
        );
    }

    #[test]
    fn shape_mismatch() {
        let dir = crate::tmp_path::TmpPath::dir("wsp-prelude", "shape-mismatch");
        let spec = sample_spec();

        // 1. Flat 2-D [B*S, D] x0 rejected (must be explicit 3-D [B, S, D]).
        let p_flat2d = dir.join("flat2d.safetensors");
        write_raw_prelude(&p_flat2d, &[8, 8], &[]);
        let err_flat2d = load_prelude(&p_flat2d, &spec, Device::Cpu).err().unwrap();
        assert_eq!(
            err_flat2d.to_string(),
            "invalid argument: wsp prelude: shape/config mismatch (x0.shape: prelude [8, 8], model [2, 4, 8])"
        );

        // 2. Flat 3-D [1, B*S, D] x0 rejected (cross-prompt leakage guard).
        let p_flat3d = dir.join("flat3d.safetensors");
        write_raw_prelude(&p_flat3d, &[1, 8, 8], &[]);
        let err_flat3d = load_prelude(&p_flat3d, &spec, Device::Cpu).err().unwrap();
        assert_eq!(
            err_flat3d.to_string(),
            "invalid argument: wsp prelude: shape/config mismatch (x0.shape: prelude [1, 8, 8], model [2, 4, 8])"
        );

        // 3. loop_swa_window mismatch rejected with verbatim string.
        let p_swa = dir.join("swa.safetensors");
        write_raw_prelude(&p_swa, &[2, 4, 8], &[("loop_swa_window", Some("64"))]);
        let err_swa = load_prelude(&p_swa, &spec, Device::Cpu).err().unwrap();
        assert_eq!(
            err_swa.to_string(),
            "invalid argument: wsp prelude: shape/config mismatch (loop_swa_window: prelude 64, model 128)"
        );

        // 4. hidden_size mismatch rejected with verbatim string.
        let p_hs = dir.join("hs.safetensors");
        write_raw_prelude(&p_hs, &[2, 4, 8], &[("hidden_size", Some("16"))]);
        let err_hs = load_prelude(&p_hs, &spec, Device::Cpu).err().unwrap();
        assert_eq!(
            err_hs.to_string(),
            "invalid argument: wsp prelude: shape/config mismatch (hidden_size: prelude 16, model 8)"
        );
    }
}
