//! KV persistence for `rustymetal serve`: the llama.cpp-compatible slot save / restore / erase
//! endpoint (`POST /slots/{id}?action=...`, `--slot-save-path`), the versioned state file shared
//! with the `--cache-disk` prompt cache, and the model fingerprint that refuses state written by
//! another model or KV configuration.
//!
//! State file (little-endian, every field covered by the trailing checksum of
//! [`crate::kvcache::persist::StateWriter`]):
//!
//! ```text
//! magic "RMXKVST\0" | u32 version | str kind ("slot" | "prompt") | str fingerprint
//! | u32[] tokens | u64 sections | { str tag, payload }* | u64 checksum
//! ```
//!
//! Sections: `kv` (the [`KvCache`] state: K/V trimmed to the cached rows, recurrent / conv /
//! indexer / MLA states whole) and `mtp` (Qwen4 NextN state + last hidden). New per-slot state
//! (e.g. a draft model's KV) is added as a new tag; a reader refuses tags it does not know.

use super::chat::json_quote;
use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_json};
use crate::array::Array;
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::kvcache::{KvCache, KvCacheConfig};
use crate::nn::LlamaModel;
use crate::mtp::MtpState;
use crate::{Error, Result};
use std::io::{BufReader, BufWriter, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, mpsc};

const MAGIC: &[u8; 8] = b"RMXKVST\0";
/// Bump on any incompatible layout change (`v1` legacy, `v2` tagged TQ4/TqK8V4 planes).
pub(crate) const FORMAT_VERSION: u32 = 3;

fn state_version_for(kv: &KvCacheConfig) -> u32 {
    kv.state_version()
}

/// Persistence and context-management options of [`super::ServeConfig`].
#[derive(Clone, Debug)]
pub struct PersistConfig {
    /// `--slot-save-path DIR`: enables `POST /slots/{id}?action=save|restore|erase`.
    pub slot_save_path: Option<PathBuf>,
    /// `--cache-disk DIR`: persistent prompt (prefix) cache across restarts.
    pub cache_disk: Option<PathBuf>,
    /// `--cache-disk-max-size BYTES`: LRU bound of the disk cache (0 = unbounded).
    pub cache_disk_max_size: u64,
    /// `--cache-disk-min-tokens N`: smallest prefix (and coverage gain) written to disk.
    pub cache_disk_min_tokens: usize,
    /// `--context-shift`: on reaching ctx_size, discard half of the non-kept tokens and go on.
    pub context_shift: bool,
    /// `--keep N`: tokens of the prompt kept on a context shift (-1 = the whole prompt).
    pub n_keep: i64,
    /// Identity of the weights (path + size + mtime, adapter path) folded into the fingerprint.
    pub model_id: String,
    /// Wave 4 tiered paged sealed KV spill options (`--kv-spill-*`).
    pub kv_spill: super::spill_arena::KvSpillConfig,
}

impl Default for PersistConfig {
    fn default() -> Self {
        PersistConfig {
            slot_save_path: None,
            cache_disk: None,
            cache_disk_max_size: 0,
            cache_disk_min_tokens: 1024,
            context_shift: false,
            n_keep: 0,
            model_id: String::new(),
            kv_spill: super::spill_arena::KvSpillConfig::default(),
        }
    }
}

pub use crate::filemap::file_identity;

/// The fingerprint a state file must carry to be loaded into `model` with cache mode `kv`:
/// architecture, dimensions, the model's sliding window, activation and KV store dtype /
/// quantisation, adapter config and the residual steering (control vectors) and the weights'
/// identity (`model_id`).
pub(crate) fn model_fingerprint(model: &LlamaModel, kv: &KvCacheConfig, model_id: &str) -> Result<String> {
    let c = &model.config;
    let mut arch = Vec::new();
    for (on, name) in [
        (model.qwen4.is_some(), "qwen4"),
        (model.llama4.is_some(), "llama4"),
        (model.inkling2.is_some(), "inkling2"),
        (model.muse.is_some(), "muse-glimmer"),
        (model.gemma4.is_some(), "gemma4"),
        (model.deepseek2.is_some(), "deepseek2"),
        (model.glm5.is_some(), "glm5"),
        (model.gpt_oss.is_some(), "gpt-oss"),
        (model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_none()), "nemotron-h"),
        (model.nemotron_h.as_ref().is_some_and(|nh| nh.config.lfm2.is_some()), "lfm2"),
        (model.nemochonk.is_some(), "nemochonk"),
        (model.nanbeige.is_some(), "nanbeige"),
        (c.hybrid.is_some(), "hybrid"),
        (c.moe.is_some(), "moe"),
    ] {
        if on {
            arch.push(name);
        }
    }
    if arch.is_empty() {
        arch.push("dense");
    }
    let act = model.activation_dtype();
    let adapter = model.adapter.as_ref().map_or_else(|| "none".to_string(), |a| format!("{:?}", a.config));
    let steer = match &model.steer {
        Some(s) => format!("{:016x}", s.content_digest()?),
        None => "none".to_string(),
    };
    let mut g4_extra = String::new();
    if let Some(g4) = &model.gemma4 {
        if g4.config.hidden_size_per_layer_input > 0 {
            g4_extra.push_str(&format!(";ple={}", g4.config.hidden_size_per_layer_input));
        }
        if g4.config.num_kv_shared_layers > 0 {
            g4_extra.push_str(&format!(";kv_shared={}", g4.config.num_kv_shared_layers));
        }
    }
    let ver = state_version_for(kv);
    let tq4_extra = if kv.quant.is_some_and(|q| q.is_tq4()) {
        format!(";tq4_protect={};tq4_schema=tq4_v1", u8::from(kv.tq4_protect_boundaries))
    } else if ver == 3 {
        ";tq4_schema=sealed_bms_h64_v1".into()
    } else {
        String::new()
    };
    let wsp_extra = match model.wsp_patch_digest {
        Some(d) => format!(";wsp={}", crate::sha256::format_hex(&d)),
        None => String::new(),
    };
    let glm5_idx_extra = if model.glm5.as_deref().is_some_and(|g| g.has_kpool1_indexer()) {
        ";glm5_idx_k=rot_v1"
    } else {
        ""
    };
    Ok(format!(
        "v{ver};arch={};layers={};cache_layers={};hidden={};heads={};kv_heads={};head_dim={};inter={};vocab={};rope_theta={};act={};kv_quant={}{};kv_store={};kv_window={:?}{}{}{};adapter={};steer={}{};id={}",
        arch.join("+"),
        c.num_layers,
        model.cache_layers(),
        c.hidden_size,
        c.num_heads,
        c.num_kv_heads,
        c.head_dim,
        c.intermediate_size,
        c.vocab_size,
        c.rope_theta,
        act.name(),
        kv.quant.map_or_else(
            || "none".to_string(),
            |q| match q {
                crate::kvcache::KvQuant::Affine { bits, group } => format!("q{bits}g{group}"),
                crate::kvcache::KvQuant::Tq4 => "tq4".to_string(),
                crate::kvcache::KvQuant::TqK8V4 => "tq-k8v4".to_string(),
                other => crate::kvcache::kv_quant_name(Some(other)),
            },
        ),
        tq4_extra,
        kv.store_dt(act).name(),
        kv.window,
        // only when set, so the fingerprints of every other model are unchanged
        c.sliding_window.map_or_else(String::new, |w| format!(";swa={w}")),
        g4_extra,
        glm5_idx_extra,
        adapter,
        steer,
        wsp_extra,
        model_id
    ))
}

/// The `key=value` fields that differ between two fingerprints (for the refusal message).
fn fingerprint_diff(want: &str, got: &str) -> String {
    let split = |s: &str| -> Vec<(String, String)> {
        s.split(';').map(|kv| kv.split_once('=').map_or((kv.to_string(), String::new()), |(k, v)| (k.to_string(), v.to_string()))).collect()
    };
    let (w, g) = (split(want), split(got));
    let mut diffs = Vec::new();
    for (k, v) in &g {
        let mine = w.iter().find(|(k2, _)| k2 == k).map_or("<absent>", |(_, v2)| v2.as_str());
        if mine != v {
            diffs.push(format!("{k}: file {v:?} vs server {mine:?}"));
        }
    }
    for (k, v) in &w {
        if !g.iter().any(|(k2, _)| k2 == k) {
            diffs.push(format!("{k}: file \"<absent>\" vs server {v:?}"));
        }
    }
    if diffs.is_empty() { "format differs".into() } else { diffs.join("; ") }
}

/// A slot's persisted state.
pub(crate) struct SavedState {
    pub(crate) tokens: Vec<u32>,
    pub(crate) cache: KvCache,
    /// MTP state and the last hidden residual it drafts from.
    pub(crate) mtp: Option<(MtpState, Option<Array>)>,
}

/// Header of a state file (enough to index the disk cache without reading the payload).
pub(crate) struct StateHeader {
    pub(crate) version: u32,
    pub(crate) kind: String,
    pub(crate) fingerprint: String,
    pub(crate) tokens: Vec<u32>,
}

fn read_header<R: Read>(r: &mut StateReader<R>) -> Result<StateHeader> {
    let mut magic = [0u8; 8];
    r.fill(&mut magic)?;
    if &magic != MAGIC {
        return Err(Error::Format("not a rustymetal KV state file (bad magic)".into()));
    }
    let v = r.u32()?;
    if !(1..=FORMAT_VERSION).contains(&v) {
        return Err(Error::Format(format!("KV state file version {v}, this build reads versions 1..={FORMAT_VERSION}")));
    }
    Ok(StateHeader { version: v, kind: r.str()?, fingerprint: r.str()?, tokens: r.u32s()? })
}

/// The header of the state file at `path`.
pub(crate) fn peek_header(path: &Path) -> Result<StateHeader> {
    let f = std::fs::File::open(path).map_err(|e| Error::Io(format!("open {}: {e}", path.display())))?;
    read_header(&mut StateReader::new(BufReader::new(f)))
}

/// Serialise a state into `w`; returns `w` and the bytes written.
pub(crate) fn encode_state<W: Write>(
    w: W, kind: &str, fingerprint: &str, tokens: &[u32], cache: &KvCache,
    mtp: Option<(&MtpState, Option<&Array>)>,
) -> Result<(W, u64)> {
    // media token ids name images by per-run handles: a saved state could match a different
    // image after a restart (docs/VISION.md §5.4)
    if tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Unsupported("KV state holding image tokens is not saved (image ids are valid for one server run)".into()));
    }
    if cache.len() != tokens.len() {
        return Err(Error::Internal(format!("slot holds {} tokens but {} KV rows", tokens.len(), cache.len())));
    }
    let mut sw = StateWriter::new(w);
    sw.bytes(MAGIC)?;
    sw.u32(state_version_for(cache.config()))?;
    sw.str(kind)?;
    sw.str(fingerprint)?;
    sw.u32s(tokens)?;
    sw.u64(1 + u64::from(mtp.is_some()))?;
    sw.str("kv")?;
    cache.write_state(&mut sw)?;
    if let Some((ms, hc)) = mtp {
        sw.str(ms.section_name())?;
        sw.array(hc, None)?;
        ms.write_state(&mut sw)?;
    }
    sw.finish()
}

/// Read a state written by [`encode_state`] into a fresh cache of `model` (mode `kv_cfg`),
/// refusing a different fingerprint. `mtp_cfg`: the slot's MTP cache mode (`None`: no MTP, an
/// `mtp` section is read and dropped). Returns the state and the bytes read.
pub(crate) fn decode_state<R: Read>(
    r: R, fingerprint: &str, model: &LlamaModel, kv_cfg: KvCacheConfig, mtp_cfg: Option<KvCacheConfig>,
) -> Result<(SavedState, u64)> {
    let mut sr = StateReader::new(r);
    let h = read_header(&mut sr)?;
    if h.tokens.iter().any(|&t| crate::vision::media::is_media(t)) {
        return Err(Error::Format("KV state holds image tokens (written by an older build): not loaded".into()));
    }
    if h.fingerprint != fingerprint {
        return Err(Error::InvalidArgument(format!(
            "KV state was saved by a different model or cache configuration ({})",
            fingerprint_diff(fingerprint, &h.fingerprint)
        )));
    }
    let expected_ver = state_version_for(&kv_cfg);
    if h.version != expected_ver {
        return Err(Error::Format(format!(
            "KV state file version {} does not match cache mode (expected version {expected_ver})",
            h.version
        )));
    }
    let mut cache = model.new_cache_with(kv_cfg)?;
    let expected_dims = Some((model.config.num_kv_heads, model.config.head_dim));
    let sealed_slots = (h.version == 3).then(|| crate::kvcache::tq4::persist::slot_geometry(model, kv_cfg));
    let cap_rows = kv_cfg.rows_at(h.tokens.len()).max(65_536);
    let elements = sealed_slots.as_ref().and_then(|slots| slots.iter().flatten()
        .map(|&(h, d, _)| h.saturating_mul(d)).max())
        .unwrap_or_else(|| model.config.num_kv_heads.saturating_mul(model.config.head_dim));
    let model_cap = (elements as u64).saturating_mul(cap_rows as u64).saturating_mul(4)
        .clamp(64 << 20, crate::kvcache::persist::DEFAULT_MAX_ARRAY_BYTES);
    sr.set_max_array_bytes(model_cap);
    let legacy_tq4 = (kv_cfg.tq4_protect_boundaries && kv_cfg.quant.is_some_and(|q| q.is_tq4()))
        .then(|| model.legacy_tq4_boundary())
        .flatten();
    let legacy_attn_mask = legacy_tq4.map(|_| model.tq4_attention_slot_mask());
    let mut mtp = None;
    let mut saw_kv = false;
    let mut legacy_tq4_rebuild = false;
    for _ in 0..sr.u64()? {
        match sr.str()?.as_str() {
            "kv" => {
                legacy_tq4_rebuild = cache.read_state_versioned_with_legacy(
                    h.version,
                    &mut sr,
                    model.device,
                    expected_dims,
                    legacy_tq4.zip(legacy_attn_mask.as_deref()),
                    sealed_slots.as_deref(),
                )?;
                saw_kv = true;
            }
            sec @ ("mtp" | "mtp_ds2" | "mtp_glm5" | "mtp_nemochonk") => {
                let hc = sr.array(model.device)?;
                let ms = MtpState::read_state(sec, mtp_cfg.unwrap_or_else(|| kv_cfg.for_draft()), &mut sr, model.device)?;
                if mtp_cfg.is_some() {
                    mtp = Some((ms, hc));
                }
            }
            other => return Err(Error::Format(format!("KV state section {other:?} is not supported by this build"))),
        }
    }
    let bytes = sr.finish()?;
    if !saw_kv || cache.len() != h.tokens.len() {
        return Err(Error::Format("KV state file has no KV section matching its tokens".into()));
    }
    let legacy_mla_rebuild = kv_cfg.store_dt(model.activation_dtype()) == crate::Dtype::BF16
        && cache.mla_kv.iter().flatten().any(|store| store.dtype() == crate::Dtype::F32);
    if legacy_mla_rebuild && let Some(g5) = model.glm5.as_deref() {
        g5.validate_hydrated_idx_cache(&cache)?;
    }
    if legacy_tq4_rebuild || legacy_mla_rebuild {
        // Saved recurrent and MTP state can depend on the F32 attention history.
        if legacy_mla_rebuild {
            mtp = None;
        }
        cache = model.new_cache_with(kv_cfg)?;
        let chunk_len = super::profile::CoopChunkPolicy::replay_prefill_chunk(model, kv_cfg, h.tokens.len());
        for chunk in h.tokens.chunks(chunk_len) {
            let _ = model.forward(chunk, &mut cache, true)?;
            cache.eval_arrays(&[])?;
        }
    }
    if let Some(g5) = model.glm5.as_deref() {
        g5.validate_hydrated_idx_cache(&cache)?;
        if let Some((MtpState::Glm5(st), _)) = mtp.as_ref() {
            g5.validate_hydrated_mtp_state(st)?;
        }
    }
    Ok((SavedState { tokens: h.tokens, cache, mtp }, bytes))
}

/// Write `bytes`-producing `f` to `path` atomically (a hidden temporary file, then rename).
pub(crate) fn write_atomic(path: &Path, f: impl FnOnce(BufWriter<std::fs::File>) -> Result<u64>) -> Result<u64> {
    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("state");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}.{seq}.tmp", std::process::id()));
    let file = std::fs::File::create(&tmp).map_err(|e| Error::Io(format!("create {}: {e}", tmp.display())))?;
    match f(BufWriter::with_capacity(1 << 20, file)) {
        Ok(n) => {
            if let Err(e) = std::fs::rename(&tmp, path) {
                let _ = std::fs::remove_file(&tmp);
                return Err(Error::Io(format!("rename {}: {e}", path.display())));
            }
            Ok(n)
        }
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// llama.cpp-style filename validation: a single plain path component (no separators, no
/// `..`, not hidden, no control characters, at most 255 bytes).
pub fn validate_filename(name: &str) -> std::result::Result<(), String> {
    if name.is_empty() || name.len() > 255 {
        return Err("filename must be 1..=255 bytes".into());
    }
    if name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err("filename must not contain '/', '\\' or '..'".into());
    }
    if name.starts_with('.') || name.chars().any(|c| c.is_control() || c == ':') {
        return Err("filename must not start with '.' or contain control characters or ':'".into());
    }
    Ok(())
}

/// A slot action, executed on the engine thread at a tick boundary.
pub enum SlotOpKind {
    Save { path: PathBuf, filename: String },
    Restore { path: PathBuf, filename: String },
    Erase,
}

/// Reply: the JSON body on success, else (HTTP status, message).
pub type SlotOpReply = std::result::Result<String, (u16, String)>;

pub struct SlotOp {
    pub id: usize,
    pub kind: SlotOpKind,
    pub tx: mpsc::Sender<SlotOpReply>,
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| v)
}

/// `POST /slots/{id}?action=save|restore|erase` (llama.cpp's slot persistence API).
pub(crate) fn handle_slot_action(
    stream: &mut TcpStream, req: &HttpRequest, sched: &Arc<SharedScheduler>, id_str: &str,
) -> std::result::Result<(), (u16, &'static str, String)> {
    let action = query_param(&req.query, "action").unwrap_or("");
    let dir = sched.persist().slot_save_path.clone();
    if dir.is_none() && !(sched.paged_kv() && action == "erase") {
        return Err((501, "not_supported_error", "slot save/restore is disabled: start the server with --slot-save-path DIR".into()));
    }
    let id: usize = id_str.parse().map_err(|_| (400, "invalid_request_error", format!("invalid slot id {id_str:?}")))?;
    if id >= sched.num_slots {
        return Err((400, "invalid_request_error", format!("slot id {id} out of range (0..{})", sched.num_slots)));
    }
    let filename = || -> std::result::Result<String, (u16, &'static str, String)> {
        let root = super::parse_json_body(req)?;
        let name = root
            .get("filename")
            .and_then(crate::json::Json::as_str)
            .ok_or_else(|| (400, "invalid_request_error", "missing string \"filename\" field".to_string()))?
            .to_string();
        validate_filename(&name).map_err(|m| (400, "invalid_request_error", format!("invalid filename {name:?}: {m}")))?;
        Ok(name)
    };
    let kind = match action {
        "save" => {
            let d = dir.ok_or_else(|| (501, "not_supported_error", "slot save/restore is disabled: start the server with --slot-save-path DIR".into()))?;
            let f = filename()?;
            SlotOpKind::Save { path: d.join(&f), filename: f }
        }
        "restore" => {
            let d = dir.ok_or_else(|| (501, "not_supported_error", "slot save/restore is disabled: start the server with --slot-save-path DIR".into()))?;
            let f = filename()?;
            let path = d.join(&f);
            if !path.is_file() {
                return Err((404, "not_found_error", format!("no saved slot file {f:?}")));
            }
            SlotOpKind::Restore { path, filename: f }
        }
        "erase" => SlotOpKind::Erase,
        other => return Err((400, "invalid_request_error", format!("invalid action {other:?}: expected save, restore or erase"))),
    };
    let (tx, rx) = mpsc::channel();
    sched.enqueue_slot_op(SlotOp { id, kind, tx }).map_err(|e| (503, "server_error", e.to_string()))?;
    match rx.recv() {
        Ok(Ok(body)) => {
            let _ = write_json(stream, 200, &body);
            Ok(())
        }
        Ok(Err((code, msg))) => Err((code, if code == 409 { "conflict_error" } else { "server_error" }, msg)),
        Err(_) => Err((503, "server_error", "server is shutting down".into())),
    }
}

/// JSON body of a save reply (llama.cpp field names).
pub(crate) fn save_reply(id: usize, filename: &str, n_saved: usize, n_written: u64, ms: f64) -> String {
    format!(
        "{{\"id_slot\":{id},\"filename\":{},\"n_saved\":{n_saved},\"n_written\":{n_written},\"timings\":{{\"save_ms\":{ms:.3}}}}}",
        json_quote(filename)
    )
}

/// JSON body of a restore reply (llama.cpp field names).
pub(crate) fn restore_reply(id: usize, filename: &str, n_restored: usize, n_read: u64, ms: f64) -> String {
    format!(
        "{{\"id_slot\":{id},\"filename\":{},\"n_restored\":{n_restored},\"n_read\":{n_read},\"timings\":{{\"restore_ms\":{ms:.3}}}}}",
        json_quote(filename)
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    include!("slot_store/mla_tests.rs");

    #[test]
    fn filenames_are_single_plain_components() {
        for ok in ["slot.bin", "a-b_c.0", "x"] {
            assert!(validate_filename(ok).is_ok(), "{ok}");
        }
        for bad in ["", "../x", "a/b", "a\\b", "..", ".hidden", "a\nb", "c:d", &"x".repeat(256)] {
            assert!(validate_filename(bad).is_err(), "{bad:?}");
        }
    }

    /// Image ids are per-run handles: a state holding them must never reach disk (after a restart
    /// another image would get the same ids and match the saved prefix).
    #[test]
    fn states_with_image_tokens_are_not_encoded() {
        let mut cache = crate::nn::KvCache::new(1, crate::kvcache::KvCacheConfig::default());
        cache.len = 2;
        let text = encode_state(Vec::new(), "slot", "fp", &[5, 6], &cache, None);
        assert!(text.is_ok(), "{:?}", text.err());
        let img = crate::vision::media::token_ids(0, 2);
        let e = encode_state(Vec::new(), "slot", "fp", &img, &cache, None).err().map(|e| e.to_string()).unwrap_or_default();
        assert!(e.contains("image tokens"), "{e}");
    }

    #[test]
    fn fingerprint_diff_names_the_changed_field() {
        let d = fingerprint_diff("v1;layers=2;kv_quant=none", "v1;layers=3;kv_quant=none");
        assert!(d.contains("layers") && !d.contains("kv_quant"), "{d}");
        assert_eq!(query_param("a=1&action=save", "action"), Some("save"));
    }

    #[test]
    fn gemma4_ple_kvshare_radix_donation_persist_and_corrupt_donor_slot() {
        use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
        use crate::gguf_write::{GgufWriter, TensorSpec};
        use crate::serve::lora_set::AdapterSetKey;
        use crate::serve::radix::RadixPrefixCache;
        use crate::{Device, Dtype, Error};

        let tmp = crate::tmp_path::TmpPath::dir("rustymetal_g4_slot", "kvshare");
        let path = tmp.join("g4_ple_kvshare.gguf");
        let (d, im, h, hd_swa, hd_glo, n_layers, shared, d_ple, vocab) = (32usize, 32usize, 2usize, 8usize, 16usize, 4usize, 2usize, 8usize, 32usize);
        let is_swa = vec![true, false, true, false];
        let hkv = vec![2u32, 1, 0, 0];
        let ffn_lens = vec![im as i32, im as i32, (2 * im) as i32, (2 * im) as i32];
        let toks: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
        let types = vec![1i32; vocab];
        let md = vec![
            ("general.architecture".into(), Value::String("gemma4".into())),
            ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
            ("gemma4.context_length".into(), Value::U32(128)),
            ("gemma4.embedding_length".into(), Value::U32(d as u32)),
            ("gemma4.feed_forward_length".into(), Value::Array(ArrayValue::I32(ffn_lens))),
            ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
            ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
            ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
            ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
            ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
            ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
            ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
            ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
            ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("gemma4.attention.sliding_window".into(), Value::U32(4)),
            ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
            ("gemma4.attention.shared_kv_layers".into(), Value::U32(shared as u32)),
            ("gemma4.embedding_length_per_layer_input".into(), Value::U32(d_ple as u32)),
            ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
            ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
            ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
            ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ];
        let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
        let mut seed = 101u64;
        let mut push = |name: &str, ty: GgmlType, dims: Vec<usize>, center: f32| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let n: usize = dims.iter().product();
            let vals: Vec<f32> = (0..n).map(|k| center + (((seed.wrapping_add(k as u64 * 17) >> 16) % 200) as f32 - 100.0) * 0.002).collect();
            let bytes: Vec<u8> = match ty {
                GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
                GgmlType::BF16 => vals.iter().flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes()).collect(),
                _ => unreachable!(),
            };
            entries.push((TensorSpec { name: name.into(), ty, dims }, bytes));
        };
        push("token_embd.weight", GgmlType::BF16, vec![d, vocab], 0.0);
        push("output_norm.weight", GgmlType::F32, vec![d], 1.0);
        push("per_layer_token_embd.weight", GgmlType::BF16, vec![n_layers * d_ple, vocab], 0.0);
        push("per_layer_model_proj.weight", GgmlType::BF16, vec![d, n_layers * d_ple], 0.0);
        push("per_layer_proj_norm.weight", GgmlType::F32, vec![d_ple], 1.0);
        for i in 0..n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            let hd = if is_swa[i] { hd_swa } else { hd_glo };
            let fi = if i < 2 { im } else { 2 * im };
            push(&p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
            push(&p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.0);
            if i < 2 {
                let hk = hkv[i] as usize;
                push(&p("attn_k.weight"), GgmlType::BF16, vec![d, hk * hd], 0.0);
                push(&p("attn_v.weight"), GgmlType::BF16, vec![d, hk * hd], 0.0);
                push(&p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
            }
            push(&p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.0);
            push(&p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
            push(&p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
            push(&p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
            push(&p("ffn_gate.weight"), GgmlType::BF16, vec![d, fi], 0.0);
            push(&p("ffn_up.weight"), GgmlType::BF16, vec![d, fi], 0.0);
            push(&p("ffn_down.weight"), GgmlType::BF16, vec![fi, d], 0.0);
            push(&p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
            push(&p("inp_gate.weight"), GgmlType::BF16, vec![d, d_ple], 0.0);
            push(&p("proj.weight"), GgmlType::BF16, vec![d_ple, d], 0.0);
            push(&p("post_norm.weight"), GgmlType::F32, vec![d], 1.0);
            push(&p("layer_output_scale.weight"), GgmlType::F32, vec![1], 0.9);
        }
        let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
        let mut w = GgufWriter::new(std::fs::File::create(&path).unwrap(), &md, specs).unwrap();
        for (_, b) in &entries {
            w.write_tensor(b).unwrap();
        }
        w.finish().unwrap();

        let mg = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
        let kv_cfg = KvCacheConfig::default();
        let fp = model_fingerprint(&mg, &kv_cfg, "synth-g4").unwrap();
        assert!(fp.contains(";cache_layers=2;") && fp.contains(";ple=8;kv_shared=2;"), "{fp}");

        let mut cache = mg.new_cache();
        cache.reserve(1024);
        assert_eq!(cache.num_layers(), 2);
        let pre = [2u32, 5, 7, 11];
        let _ = mg.forward(&pre, &mut cache, true).unwrap();
        crate::eval(&cache.arrays()).unwrap();
        assert_eq!(cache.len(), 4);
        for donor in 0..2 {
            let (kb, vb) = cache.stores(donor).unwrap();
            assert!(kb.donatable(1, 1) && vb.donatable(1, 1), "donor {donor} aliased!");
        }
        assert!(cache.stores(2).is_none());

        // Global KV is compacted; the SWA ring still shares its physical rows.
        let mut radix = RadixPrefixCache::new(1);
        assert_eq!(cache.stores(1).unwrap().0.shape()[2], 1024);
        let shared_pref = cache.export_shared_stateless_at(4).unwrap();
        radix.insert(pre.to_vec(), shared_pref, None, 1, &AdapterSetKey::default());
        for (donor, &is_ring) in is_swa.iter().take(2).enumerate() {
            let (kb, vb) = cache.stores(donor).unwrap();
            assert_eq!(kb.donatable(1, 1), !is_ring, "producer donor {donor} K");
            assert_eq!(vb.donatable(1, 1), !is_ring, "producer donor {donor} V");
        }
        drop(cache);
        {
            let (mlen, hit, _) = radix.lookup(&[2, 5, 7, 11, 13], 4, 2, &AdapterSetKey::default()).unwrap();
            assert_eq!(mlen, 4);
            let mut c2 = mg.new_cache();
            c2.import_shared_prefix(&hit).unwrap();
            drop(hit);
            for donor in 0..2 {
                let (kb, vb) = c2.stores(donor).unwrap();
                assert!(!kb.donatable(1, 1) && !vb.donatable(1, 1), "radix donor {donor} was not shared");
            }
            assert!(radix.release_exclusive_stateless_entry(&pre, &c2));
            for donor in 0..2 {
                let (kb, vb) = c2.stores(donor).unwrap();
                assert!(kb.donatable(1, 1) && vb.donatable(1, 1), "radix donor {donor} was not released");
            }
            let y_cow = mg.forward(&[13], &mut c2, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
            let y_unc = mg.logits_from_hidden(&mg.hidden_states(&[2, 5, 7, 11, 13]).unwrap()).unwrap()
                .try_slice(0, 4, 5).unwrap().try_reshape(&[vocab]).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
            assert_eq!(y_cow, y_unc);
        }

        // truncate_stateless + shrink_to_fit + persist round-trip
        let mut cache = mg.new_cache();
        cache.reserve(1024);
        mg.forward(&pre, &mut cache, true).unwrap().eval().unwrap();
        cache.truncate_stateless(3).unwrap();
        assert_eq!(cache.len(), 3);
        let _ = mg.forward(&[11], &mut cache, true).unwrap();
        let released = cache.shrink_to_fit().unwrap();
        assert!(released > 0);
        let y_orig = mg.forward(&[13], &mut cache, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
        let (buf, _) = encode_state(Vec::new(), "slot", &fp, &[2, 5, 7, 11, 13], &cache, None).unwrap();
        let (mut saved, _) = decode_state(buf.as_slice(), &fp, &mg, kv_cfg, None).unwrap();
        assert_eq!(saved.cache.num_layers(), 2);
        let y_next_a = mg.forward(&[9], &mut cache, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
        let y_next_b = mg.forward(&[9], &mut saved.cache, true).unwrap().try_astype(Dtype::F32).unwrap().to_bits().unwrap();
        assert_eq!(y_next_a, y_next_b);
        assert_eq!(y_orig.len(), vocab);

        // R12: cached Gemma 4 tapped forward with stop_at + 1 < donor layers (2) fails closed verbatim.
        let mut c_tap = mg.new_cache();
        match crate::gemma4::forward_hidden_tapped(&mg, mg.gemma4.as_ref().unwrap(), &[2, 5], 1, Some(&mut c_tap), None, Some((0, &[true, false, false, false], false)), false) {
            Err(Error::InvalidArgument(msg)) => assert_eq!(msg, "cached Gemma 4 tapped forward stop_at 0 < donor layers 2"),
            other => panic!("expected R12 InvalidArgument, got {:?}", other.err()),
        }

        // R13: corrupt donor KV slot None at offset > 0 fails closed verbatim.
        cache.clear_layer_for_test(1);
        match mg.forward(&[4], &mut cache, false) {
            Err(Error::Internal(msg)) => assert_eq!(msg, "Gemma 4 donor KV slot 1 missing at cache len 6"),
            other => panic!("expected R13 Internal error, got {:?}", other.err()),
        }
    }

    #[test]
    fn write_atomic_concurrent_same_target_succeeds_without_tmp_leftovers() -> Result<()> {
        let dir = crate::tmp_path::TmpPath::dir("rmx_write_atomic_race", "same_target");
        let target = dir.join("prompt-key.rmxkv");
        const THREADS: usize = 8;
        const ROUNDS: usize = 16;
        const PAYLOAD_LEN: usize = 16 * 1024;
        let barrier = Arc::new(std::sync::Barrier::new(THREADS));
        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let b = Arc::clone(&barrier);
            let p = target.clone();
            handles.push(std::thread::spawn(move || -> Result<()> {
                for r in 0..ROUNDS {
                    let tag = ((tid * ROUNDS + r) as u8).wrapping_add(1);
                    let payload = vec![tag; PAYLOAD_LEN];
                    b.wait();
                    let written = write_atomic(&p, |mut w| {
                        w.write_all(&payload).map_err(|e| Error::Io(e.to_string()))?;
                        w.flush().map_err(|e| Error::Io(e.to_string()))?;
                        Ok(payload.len() as u64)
                    })?;
                    assert_eq!(written, PAYLOAD_LEN as u64);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().map_err(|_| Error::Internal("write_atomic test thread panicked".into()))??;
        }
        let final_bytes = std::fs::read(&target).map_err(|e| Error::Io(e.to_string()))?;
        assert_eq!(final_bytes.len(), PAYLOAD_LEN);
        let first = final_bytes[0];
        assert_ne!(first, 0);
        assert!(
            final_bytes.iter().all(|&b| b == first),
            "final file was torn across concurrent writers"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&*dir)
            .map_err(|e| Error::Io(e.to_string()))?
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover .tmp files: {leftovers:?}");
        Ok(())
    }
}
