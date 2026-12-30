//! Runtime multi-adapter LoRA for `rustymetal serve` (llama.cpp `--lora` / `/lora-adapters`
//! parity).
//!
//! - [`LoraBank`] holds the adapters loaded at startup (each identified by its index), their
//!   global default scales (`GET`/`POST /lora-adapters`) and a small cache of resolved
//!   per-request adapter sets.
//! - A request selects its set with `lora: [{"id": 0, "scale": 0.5}, ...]` (unlisted adapters
//!   get scale 0); without the field it uses the global scales. The set is canonicalised into an
//!   [`AdapterSetKey`] (non-zero `(id, scale)` pairs), which also namespaces the prefix caches:
//!   KV computed under one set is never reused under another.
//! - The engine runs every forward of a slot under its set (`crate::lora::override_adapter`);
//!   a batched decode step whose slots use different sets runs one batched forward per distinct
//!   set ([`forward_batch_by_adapter`]) and reassembles the logits rows in slot order, so each
//!   slot gets exactly the bits of its single-slot forward.
//! - DoRA / IA³ adapters are not additive: they may only be active alone, at scale 1.

use super::engine::SharedScheduler;
use super::http::{HttpRequest, write_error, write_json};
use crate::json::{self, Json};
use crate::kvcache::KvCache;
use crate::lora::{
    AdapterOverrideGuard, LoraAdapter, LowRankOverlay, MtpLoraOverlay, override_adapter,
    override_lowrank_overlay,
};
use crate::nn::LlamaModel;
use crate::wsp::WSP_LOWRANK_LORA_MUTEX_ERR;
use crate::{Array, Error, Result};
use std::net::TcpStream;
use std::sync::{Arc, Mutex, OnceLock};

/// Resolved adapter sets kept alive (combined `A`/`B` arrays) for reuse across requests.
const MAX_RESOLVED_SETS: usize = 8;

/// One adapter to load at startup (`--lora PATH`, `--lora-scaled PATH:SCALE`).
#[derive(Clone, Debug, PartialEq)]
pub struct LoraSpec {
    /// PEFT / rustymetal adapter directory, or a llama.cpp GGUF LoRA file.
    pub path: String,
    /// Global default scale (`--lora-init-without-apply` forces 0).
    pub scale: f32,
}

/// Verbatim HTTP 400 refusal for `POST /lora-adapters` while a `wsp-lowrank-edit-v1` overlay is active.
pub const LOWRANK_LORA_ADAPTERS_HTTP_ERR: &str =
    "serve: /lora-adapters cannot be modified while a wsp-lowrank-edit-v1 --wsp-patch overlay is active";

/// Verbatim HTTP 400 refusal for per-request `"lora"` while a `wsp-lowrank-edit-v1` overlay is active.
pub const LOWRANK_PER_REQUEST_LORA_HTTP_ERR: &str =
    "serve: per-request \"lora\" cannot be combined with a wsp-lowrank-edit-v1 --wsp-patch overlay";

/// Canonical adapter set: `(id, scale bits)` for every runtime `--lora` adapter with a non-zero
/// scale, plus an optional static server-wide `wsp-lowrank-edit-v1` `(file_sha256, scale_bits)`,
/// plus an optional request-local Nanbeige `loop_depth`. Empty: the unadapted base model.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct AdapterSetKey {
    lora: Vec<(u32, u32)>,
    lowrank: Option<([u8; 32], [u32; 3])>,
    loop_depth: Option<u16>,
}

impl AdapterSetKey {
    /// Key of per-adapter `scales` (index = id).
    fn from_scales(scales: &[f32]) -> Self {
        AdapterSetKey {
            lora: scales
                .iter()
                .enumerate()
                .filter(|(_, s)| **s != 0.0)
                .map(|(i, s)| (i as u32, s.to_bits()))
                .collect(),
            lowrank: None,
            loop_depth: None,
        }
    }

    /// Key for a static server-wide `wsp-lowrank-edit-v1` overlay.
    pub fn from_lowrank(file_sha256: [u8; 32], scale_bits: [u32; 3]) -> Self {
        AdapterSetKey { lora: Vec::new(), lowrank: Some((file_sha256, scale_bits)), loop_depth: None }
    }

    /// Salt this key with a request-local `loop_depth` (saturating to `u16::MAX`, never collapsing
    /// `Some(d)` to `None`).
    pub fn with_loop_depth(mut self, d: Option<usize>) -> Self {
        self.loop_depth = d.map(|v| u16::try_from(v).unwrap_or(u16::MAX));
        self
    }

    pub fn lowrank(&self) -> Option<([u8; 32], [u32; 3])> {
        self.lowrank
    }

    pub fn is_empty(&self) -> bool {
        self.lora.is_empty() && self.lowrank.is_none()
    }

    /// True for keys that match the server's static persisted `model_fingerprint` (either base
    /// model or a static server-wide `wsp-lowrank-edit-v1` overlay, with no per-request `--lora`
    /// and no request-local `loop_depth`).
    pub fn is_static_model_key(&self) -> bool {
        self.lora.is_empty() && self.loop_depth.is_none()
    }

    /// Domain-separated SHA-256 digest of this canonical key (including `lora`, `lowrank`, and
    /// `loop_depth`) for scoping caches such as `ReasoningCache`.
    pub(in crate::serve) fn scope_hash(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(32 + self.lora.len() * 8 + 48);
        buf.extend_from_slice(b"rustymetal-adapter-scope-v1\0");
        buf.extend_from_slice(&(self.lora.len() as u64).to_le_bytes());
        for &(id, scale_bits) in &self.lora {
            buf.extend_from_slice(&id.to_le_bytes());
            buf.extend_from_slice(&scale_bits.to_le_bytes());
        }
        match self.lowrank {
            None => buf.push(0),
            Some((sha, scales)) => {
                buf.push(1);
                buf.extend_from_slice(&sha);
                for s in scales {
                    buf.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        match self.loop_depth {
            None => buf.push(0),
            Some(d) => {
                buf.push(1);
                buf.extend_from_slice(&d.to_le_bytes());
            }
        }
        crate::sha256::sha256(&buf)
    }

    fn entries(&self) -> impl Iterator<Item = (usize, f32)> + '_ {
        self.lora.iter().map(|&(i, b)| (i as usize, f32::from_bits(b)))
    }
}

/// A loaded adapter of the bank.
pub(crate) struct LoadedLora {
    pub path: String,
    pub adapter: Arc<LoraAdapter>,
}

/// The server's runtime adapters (empty unless started with `--lora` or a read-only
/// `wsp-lowrank-edit-v1` `--wsp-patch`).
#[derive(Default)]
pub(crate) struct LoraBank {
    entries: OnceLock<Vec<LoadedLora>>,
    lowrank_overlay: OnceLock<(AdapterSetKey, LowRankOverlay)>,
    scales: Mutex<Vec<f32>>,
    resolved: Mutex<Vec<(AdapterSetKey, Arc<LoraAdapter>)>>,
}

type HttpErr = (u16, &'static str, String);

fn bad(m: String) -> HttpErr {
    (400, "invalid_request_error", m)
}

impl LoraBank {
    /// Install the startup adapters and their global scales (once).
    pub fn install(&self, entries: Vec<LoadedLora>, scales: Vec<f32>) -> Result<()> {
        if self.lowrank_overlay.get().is_some() {
            return Err(Error::InvalidArgument(WSP_LOWRANK_LORA_MUTEX_ERR.into()));
        }
        if entries.len() != scales.len() {
            return Err(Error::Internal("LoRA bank: one scale per adapter".into()));
        }
        let key = AdapterSetKey::from_scales(&scales);
        let ads: Vec<&LoraAdapter> = entries.iter().map(|e| &*e.adapter).collect();
        validate_set(&ads, &key).map_err(Error::InvalidArgument)?;
        self.entries.set(entries).map_err(|_| Error::Internal("LoRA bank installed twice".into()))?;
        *self.scales.lock().map_err(|_| Error::Internal("LoRA scales poisoned".into()))? = scales;
        Ok(())
    }

    /// Install a read-only server-wide `wsp-lowrank-edit-v1` overlay (once).
    pub fn install_lowrank(&self, key: AdapterSetKey, overlay: LowRankOverlay) -> Result<()> {
        if self.entries.get().is_some() {
            return Err(Error::InvalidArgument(WSP_LOWRANK_LORA_MUTEX_ERR.into()));
        }
        self.lowrank_overlay
            .set((key, overlay))
            .map_err(|_| Error::Internal("lowrank-edit overlay installed twice".into()))
    }

    /// A sidecar may coexist with both a read-only patch and additive request adapters.
    pub(crate) fn install_sidecar_lowrank(
        &self, key: AdapterSetKey, overlay: LowRankOverlay, entries: Vec<LoadedLora>, scales: Vec<f32>,
    ) -> Result<()> {
        if entries.iter().any(|entry| !entry.adapter.is_additive()) {
            return Err(Error::InvalidArgument("draft head: a WSP lowrank patch requires additive adapters".into()));
        }
        self.install(entries, scales)?;
        self.lowrank_overlay.set((key, overlay))
            .map_err(|_| Error::Internal("lowrank-edit overlay installed twice".into()))
    }

    /// The static [`SlotLora`] for restored / disk-promoted slots on this server (empty for base
    /// servers; the mounted `wsp-lowrank-edit-v1` overlay when active).
    pub(crate) fn static_slot_lora(&self) -> SlotLora {
        match self.lowrank_overlay.get() {
            Some((k, ov)) => SlotLora {
                key: k.clone(),
                adapter: Some(Arc::clone(&ov.adapter)),
                mtp: ov.mtp.clone(),
            },
            None => SlotLora::default(),
        }
    }

    fn entries(&self) -> &[LoadedLora] {
        self.entries.get().map(Vec::as_slice).unwrap_or(&[])
    }

    fn global_scales(&self) -> Vec<f32> {
        self.scales.lock().map_or_else(|p| p.into_inner().clone(), |g| g.clone())
    }

    /// Per-adapter scales from a llama.cpp-shaped `[{"id": i, "scale": s}, ...]` (unlisted: 0).
    fn parse_scales(&self, v: &Json, what: &str) -> std::result::Result<Vec<f32>, String> {
        let items = v.as_array().ok_or_else(|| format!("{what:?} must be an array of {{\"id\", \"scale\"}} objects"))?;
        let n = self.entries().len();
        let mut scales = vec![0.0f32; n];
        for it in items {
            let id = it.get("id").and_then(Json::as_u64).ok_or_else(|| format!("{what}: every entry needs an integer \"id\""))?;
            let id = usize::try_from(id).ok().filter(|&i| i < n).ok_or_else(|| format!("{what}: unknown LoRA adapter id {id} ({n} loaded)"))?;
            let scale = match it.get("scale").filter(|s| !s.is_null()) {
                Some(s) => s.as_f64().ok_or_else(|| format!("{what}: \"scale\" must be a finite number"))? as f32,
                None => 1.0,
            };
            if !scale.is_finite() {
                return Err(format!("{what}: \"scale\" must be a finite number"));
            }
            scales[id] = scale;
        }
        Ok(scales)
    }

    fn key_for(&self, scales: &[f32]) -> std::result::Result<AdapterSetKey, String> {
        let key = AdapterSetKey::from_scales(scales);
        let ads: Vec<&LoraAdapter> = self.entries().iter().map(|e| &*e.adapter).collect();
        validate_set(&ads, &key)?;
        Ok(key)
    }

    /// The adapter set of a request body: its `lora` field, else the global scales (or the
    /// server-wide `wsp-lowrank-edit-v1` key).
    pub(crate) fn request_key(&self, root: &Json) -> std::result::Result<AdapterSetKey, HttpErr> {
        let lowrank = self.lowrank_overlay.get().map(|(key, _)| key);
        if let Some(lr_key) = lowrank && self.entries.get().is_none() {
            if root.get("lora").is_some_and(|v| !v.is_null()) {
                return Err(bad(LOWRANK_PER_REQUEST_LORA_HTTP_ERR.into()));
            }
            return Ok(lr_key.clone());
        }
        let mut key = match root.get("lora").filter(|v| !v.is_null()) {
            Some(v) => self.key_for(&self.parse_scales(v, "lora").map_err(bad)?),
            None => self.key_for(&self.global_scales()),
        }.map_err(bad)?;
        key.lowrank = lowrank.and_then(AdapterSetKey::lowrank);
        Ok(key)
    }

    /// `GET /lora-adapters` body.
    pub fn list_json(&self) -> String {
        let scales = self.global_scales();
        let items: Vec<String> = self
            .entries()
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let s = scales.get(i).copied().unwrap_or(0.0);
                format!("{{\"id\":{i},\"path\":{},\"scale\":{}}}", super::chat::json_quote(&e.path), json_f32(s))
            })
            .collect();
        format!("[{}]", items.join(","))
    }

    /// `POST /lora-adapters`: replace the global scales (unlisted adapters: 0).
    pub fn set_global(&self, body: &Json) -> std::result::Result<(), String> {
        if self.lowrank_overlay.get().is_some() && self.entries.get().is_none() {
            return Err(LOWRANK_LORA_ADAPTERS_HTTP_ERR.into());
        }
        let scales = self.parse_scales(body, "lora-adapters")?;
        self.key_for(&scales)?;
        let mut g = self.scales.lock().map_err(|_| "LoRA scales poisoned".to_string())?;
        *g = scales;
        Ok(())
    }

    /// Resolve `key` into a [`SlotLora`] (engine thread). Builds and caches combined `--lora`
    /// sets on first use; returns the mounted read-only overlay for a `wsp-lowrank-edit-v1` key.
    pub(crate) fn resolve_slot(&self, key: &AdapterSetKey) -> Result<SlotLora> {
        let adapter = self.resolve(key)?;
        let mtp = self.lowrank_overlay.get().filter(|(lr_key, _)| key.lowrank.is_some() && key.lowrank == lr_key.lowrank)
            .and_then(|(_, ov)| ov.mtp.clone());
        Ok(SlotLora { key: key.clone(), adapter, mtp })
    }

    /// The adapter of set `key` (engine thread; `None` for the base set). Builds and caches the
    /// combined adapter on first use.
    pub(crate) fn resolve(&self, key: &AdapterSetKey) -> Result<Option<Arc<LoraAdapter>>> {
        let mut normalized = key.clone();
        normalized.loop_depth = None;
        let key = &normalized;
        let patch = match (self.lowrank_overlay.get(), key.lowrank) {
            (Some((lr_key, ov)), Some(_)) if key == lr_key => return Ok(Some(Arc::clone(&ov.adapter))),
            (Some((lr_key, ov)), Some(_)) if key.lowrank == lr_key.lowrank && self.entries.get().is_some() => Some(&*ov.adapter),
            (None, None) => None,
            (_, None) if key.is_empty() => return Ok(None),
            _ => return Err(Error::InvalidArgument("unknown lowrank-edit adapter set key".into())),
        };
        if key.is_empty() {
            return Ok(None);
        }
        let mut cache = self.resolved.lock().map_err(|_| Error::Internal("LoRA set cache poisoned".into()))?;
        if let Some(pos) = cache.iter().position(|(k, _)| k == key) {
            let hit = cache.remove(pos);
            let ad = Arc::clone(&hit.1);
            cache.push(hit);
            return Ok(Some(ad));
        }
        let entries = self.entries();
        let mut parts: Vec<(&LoraAdapter, f32)> = key
            .entries()
            .map(|(i, s)| entries.get(i).map(|e| (&*e.adapter, s)).ok_or_else(|| Error::InvalidArgument(format!("unknown LoRA adapter id {i}"))))
            .collect::<Result<_>>()?;
        parts.extend(patch.map(|ad| (ad, 1.0)));
        let ad = Arc::new(LoraAdapter::scaled_sum(&parts)?);
        if cache.len() >= MAX_RESOLVED_SETS {
            cache.remove(0);
        }
        cache.push((key.clone(), Arc::clone(&ad)));
        Ok(Some(ad))
    }
}

fn json_f32(s: f32) -> String {
    if s.fract() == 0.0 && s.abs() < 1e9 { format!("{s:.1}") } else { format!("{s}") }
}

/// DoRA / IA³ (non-additive) adapters may only be active alone at scale 1.
fn validate_set(ads: &[&LoraAdapter], key: &AdapterSetKey) -> std::result::Result<(), String> {
    let active: Vec<(usize, f32)> = key.entries().collect();
    for &(i, s) in &active {
        let Some(ad) = ads.get(i) else { return Err(format!("unknown LoRA adapter id {i}")) };
        if !ad.is_additive() && (s != 1.0 || active.len() > 1) {
            return Err(format!(
                "LoRA adapter {i} is DoRA/IA3 (not additive): it can only be active alone at scale 1"
            ));
        }
    }
    Ok(())
}

/// Load the startup adapters of `specs` for `model` (`init_without_apply`: all global scales 0).
pub(crate) fn load_bank_entries(model: &LlamaModel, specs: &[LoraSpec], init_without_apply: bool) -> Result<(Vec<LoadedLora>, Vec<f32>)> {
    let mut entries = Vec::with_capacity(specs.len());
    let mut scales = Vec::with_capacity(specs.len());
    for spec in specs {
        if !spec.scale.is_finite() {
            return Err(Error::InvalidArgument(format!("LoRA {}: scale must be finite", spec.path)));
        }
        let path = std::path::Path::new(&spec.path);
        let adapter = if path.is_file() {
            crate::lora::LoraAdapter::load_gguf(path, model)?
        } else {
            LoraAdapter::load(path, model)?
        };
        adapter.check_model(model)?;
        eprintln!("rustymetal serve: LoRA adapter {} = {} (scale {})", entries.len(), spec.path, spec.scale);
        entries.push(LoadedLora { path: spec.path.clone(), adapter: Arc::new(adapter) });
        scales.push(if init_without_apply { 0.0 } else { spec.scale });
    }
    Ok((entries, scales))
}

/// `GET /lora-adapters` and `POST /lora-adapters`.
pub(super) fn handle_lora_adapters(stream: &mut TcpStream, req: &HttpRequest, sched: &SharedScheduler) {
    if req.method == "GET" {
        let _ = write_json(stream, 200, &sched.lora.list_json());
        return;
    }
    let parsed = std::str::from_utf8(&req.body)
        .map_err(|_| "request body is not valid UTF-8".to_string())
        .and_then(|t| json::parse(t).map_err(|e| format!("invalid JSON: {e:?}")));
    match parsed.and_then(|body| sched.lora.set_global(&body)) {
        Ok(()) => {
            let _ = write_json(stream, 200, "{\"success\":true}");
        }
        Err(m) => {
            let _ = write_error(stream, 400, "invalid_request_error", &m);
        }
    }
}

/// A slot's adapter set: the KV namespace of its cache and the adapter (+ optional GLM-5 MTP
/// overlay) its forwards run with.
#[derive(Clone, Default)]
pub(crate) struct SlotLora {
    pub(crate) key: AdapterSetKey,
    pub(crate) adapter: Option<Arc<LoraAdapter>>,
    pub(crate) mtp: Option<Arc<MtpLoraOverlay>>,
}

impl SlotLora {
    pub(crate) fn override_guard(&self) -> AdapterOverrideGuard {
        match &self.adapter {
            Some(ad) => override_lowrank_overlay(Some(&LowRankOverlay {
                adapter: Arc::clone(ad),
                mtp: self.mtp.clone(),
            })),
            None => override_adapter(None),
        }
    }

    pub(crate) fn is_additive_or_none(&self) -> bool {
        self.adapter.as_deref().is_none_or(LoraAdapter::is_additive)
    }
}

fn same_adapter(a: &Option<Arc<LoraAdapter>>, b: &Option<Arc<LoraAdapter>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn same_mtp(a: &Option<Arc<MtpLoraOverlay>>, b: &Option<Arc<MtpLoraOverlay>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn same_slot_lora(a: &SlotLora, b: &SlotLora) -> bool {
    same_adapter(&a.adapter, &b.adapter) && same_mtp(&a.mtp, &b.mtp)
}

/// [`LlamaModel::forward_batch_tokens_selected`] where slot `s` runs under `adapters[s]`: one
/// batched forward per distinct adapter/overlay (the base group keeps the native batched path),
/// logits rows reassembled in slot order (`all_rows[s]`: all `m_s` rows, else the last one).
pub(super) fn forward_batch_by_adapter(
    model: &LlamaModel,
    adapters: &[SlotLora],
    slot_tokens: &[&[u32]],
    caches: &mut [&mut KvCache],
    capture_spec_steps: bool,
    all_rows: &[bool],
) -> Result<Array> {
    let n = slot_tokens.len();
    if adapters.len() != n || all_rows.len() != n || caches.len() != n {
        return Err(Error::Internal("forward_batch_by_adapter: mismatched lengths".into()));
    }
    if let Some(first) = adapters.first()
        && adapters.iter().all(|a| same_slot_lora(a, first))
    {
        let _g = first.override_guard();
        return model.forward_batch_tokens_selected(slot_tokens, caches, capture_spec_steps, all_rows);
    }
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for i in 0..n {
        match groups.iter_mut().find(|g| same_slot_lora(&adapters[g[0]], &adapters[i])) {
            Some(g) => g.push(i),
            None => groups.push(vec![i]),
        }
    }
    let undos: Vec<_> = caches.iter().map(|c| c.graph_undo()).collect();
    let mut rows: Vec<Option<Array>> = vec![None; n];
    let mut failed = None;
    {
        let mut free: Vec<Option<&mut KvCache>> = caches.iter_mut().map(|c| Some(&mut **c)).collect();
        let batch = GroupBatch { model, slot_tokens, capture_spec_steps, all_rows };
        for g in &groups {
            if let Err(e) = batch.run(g, &adapters[g[0]], &mut free, &mut rows) {
                failed = Some(e);
                break;
            }
        }
    }
    if let Some(e) = failed {
        for (c, u) in caches.iter_mut().zip(undos) {
            c.restore_graph_undo(u);
        }
        return Err(e);
    }
    let parts: Vec<Array> = rows.into_iter().map(|r| r.ok_or_else(|| Error::Internal("missing adapter group rows".into()))).collect::<Result<_>>()?;
    let refs: Vec<&Array> = parts.iter().collect();
    Array::try_concatenate(&refs, 0)
}

/// The shared inputs of [`forward_batch_by_adapter`]'s per-adapter group forwards.
struct GroupBatch<'a> {
    model: &'a LlamaModel,
    slot_tokens: &'a [&'a [u32]],
    capture_spec_steps: bool,
    all_rows: &'a [bool],
}

impl GroupBatch<'_> {
    /// Forward the slots `g` under `adapter`, taking their caches from `free` and storing each
    /// slot's logits rows in `rows`.
    fn run(&self, g: &[usize], adapter: &SlotLora, free: &mut [Option<&mut KvCache>], rows: &mut [Option<Array>]) -> Result<()> {
        let toks: Vec<&[u32]> = g.iter().map(|&i| self.slot_tokens[i]).collect();
        let flags: Vec<bool> = g.iter().map(|&i| self.all_rows[i]).collect();
        let mut sub: Vec<&mut KvCache> = Vec::with_capacity(g.len());
        for &i in g {
            sub.push(free[i].take().ok_or_else(|| Error::Internal("slot in two adapter groups".into()))?);
        }
        let group_capture_spec = self.capture_spec_steps && flags.iter().any(|&f| f);
        let out = {
            let _g = adapter.override_guard();
            self.model.forward_batch_tokens_selected(&toks, &mut sub, group_capture_spec, &flags)?
        };
        let mut off = 0usize;
        for &i in g {
            let r = if self.all_rows[i] { self.slot_tokens[i].len() } else { 1 };
            rows[i] = Some(out.try_slice(0, off, off + r)?);
            off += r;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowrank_overlay_blocks_http_lora_adapters_and_per_request_lora() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)
            .unwrap()
            .load_model()
            .unwrap();
        let layers = (0..model.adapter_config().num_layers)
            .map(|_| Default::default())
            .collect();
        let ad = LoraAdapter::from_lowrank_layers(&model, layers);
        let ov = LowRankOverlay { adapter: Arc::new(ad), mtp: None };
        let key = AdapterSetKey::from_lowrank([0xab; 32], [1.0f32.to_bits(); 3]);
        assert!(!key.is_empty());
        assert!(key.is_static_model_key());

        let bank = LoraBank::default();
        bank.install_lowrank(key.clone(), ov).unwrap();
        assert_eq!(bank.list_json(), "[]");

        let empty_req = json::parse("{}").unwrap();
        assert_eq!(bank.request_key(&empty_req).unwrap(), key);

        // Per-request "lora" (even []) is refused with HTTP 400 and exact pinned string.
        for body in [r#"{"lora":[]}"#, r#"{"lora":[{"id":0,"scale":1.0}]}"#] {
            let root = json::parse(body).unwrap();
            let err = bank.request_key(&root).unwrap_err();
            assert_eq!(err.0, 400);
            assert_eq!(err.2, LOWRANK_PER_REQUEST_LORA_HTTP_ERR);
        }

        // POST /lora-adapters is refused with exact pinned string.
        let body = json::parse(r#"[{"id":0,"scale":1.0}]"#).unwrap();
        assert_eq!(bank.set_global(&body).unwrap_err(), LOWRANK_LORA_ADAPTERS_HTTP_ERR);

        // `loop_depth` salting: static key becomes false, saturates to u16::MAX (never collapses
        // to None), and `LoraBank::resolve` normalizes `loop_depth: None` without duplicating or
        // rejecting the overlay.
        let base_salted = AdapterSetKey::default().with_loop_depth(Some(2));
        assert!(!base_salted.is_static_model_key());
        assert_ne!(base_salted, AdapterSetKey::default());
        let saturated = AdapterSetKey::default().with_loop_depth(Some(usize::MAX));
        assert!(!saturated.is_static_model_key());
        assert_eq!(saturated, AdapterSetKey::default().with_loop_depth(Some(u16::MAX as usize)));
        let lr_salted = key.clone().with_loop_depth(Some(2));
        assert!(!lr_salted.is_static_model_key());
        let a_base = bank.resolve(&key).unwrap().unwrap();
        let a_salted = bank.resolve(&lr_salted).unwrap().unwrap();
        assert!(Arc::ptr_eq(&a_base, &a_salted));
        let slot_salted = bank.resolve_slot(&lr_salted).unwrap();
        assert_eq!(slot_salted.key, lr_salted);
    }

    #[test]
    fn lora_bank_resolve_normalizes_loop_depth_without_duplicating_cache_entries() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nanbeige_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)
            .unwrap()
            .load_model()
            .unwrap();
        let layers = (0..model.adapter_config().num_layers)
            .map(|_| Default::default())
            .collect();
        let ad = LoraAdapter::from_lowrank_layers(&model, layers);
        let bank = LoraBank::default();
        bank.install(
            vec![LoadedLora { path: "dummy".into(), adapter: Arc::new(ad) }],
            vec![0.5],
        )
        .unwrap();
        let base = AdapterSetKey::from_scales(&[0.5]);
        let d1 = base.clone().with_loop_depth(Some(1));
        let d2 = base.clone().with_loop_depth(Some(2));
        let r0 = bank.resolve(&base).unwrap().unwrap();
        let r1 = bank.resolve(&d1).unwrap().unwrap();
        let r2 = bank.resolve(&d2).unwrap().unwrap();
        assert!(Arc::ptr_eq(&r0, &r1));
        assert!(Arc::ptr_eq(&r0, &r2));
        assert_eq!(bank.resolved.lock().unwrap().len(), 1);
    }
}
