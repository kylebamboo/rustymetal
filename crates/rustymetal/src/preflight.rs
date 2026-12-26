//! Training preflight: estimate peak memory before a LoRA/DPO run allocates anything, compare
//! it against the effective Metal wired ceiling and host RAM, and warn or refuse.
//!
//! Two phases: Phase A ([`estimate_weight_bytes`] + [`Need`] with zero trainable/activation
//! bytes) runs on file metadata before the model loads; Phase B uses the backward-aware
//! [`crate::lora::estimate_memory_for`] after the model loads and before the first step.
//! Probes fail open (missing data never refuses); hard limits fail closed. Zero subprocesses:
//! every OS/Metal probe is an FFI call in `crates/metal/src/sys.rs` / `device.rs`.

use crate::{Error, Result};
use std::path::Path;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::Duration;

pub mod autotune;
pub mod extent;

/// Verbatim note emitted on stderr when the peer-process scan is refused with `EPERM`.
pub const EPERM_NOTE: &str = "preflight: note: peer-process memory scan unavailable (EPERM); check other GPU processes manually (e.g. llama-server, ollama)";

/// One GiB in bytes (binary).
const GIB: u64 = 1 << 30;
/// Apple silicon page size for which no-copy/mapped weights do not need a 2x multiplier.
const APFS_PAGE_SIZE: usize = 16 * 1024;
/// Minimum resident set size for a non-GPU-named process to be listed as a peer hog.
const PEER_RSS_MIN: u64 = 1 << 30;
/// Tracer sampling period (Addendum #1).
const TRACE_INTERVAL_MS: u64 = 100;

/// A peer process that could be holding Metal/unified memory.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuProcess {
    pub pid: u32,
    pub name: String,
    pub rss_bytes: u64,
}

/// Snapshot of the host limits and probes preflight compares against.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Facts {
    /// Metal device name (`"unavailable"` when no device), or `"cpu"` in `--cpu` mode.
    pub gpu: String,
    /// `recommendedMaxWorkingSetSize`, or `0` when unknown.
    pub recommended_working_set: u64,
    /// `hw.memsize`.
    pub physical_memory: Option<u64>,
    /// Raw `iogpu.wired_limit_mb` sysctl (`Some(0)` means kernel default).
    pub wired_limit_mb: Option<u64>,
    /// `iogpu.wired_limit_mb << 20`, only when the sysctl is `> 0`.
    pub wired_limit_bytes: Option<u64>,
    /// `vm_statistics().available_bytes()` (free + inactive + speculative + purgeable).
    pub reclaimable_bytes: Option<u64>,
    /// Peer GPU processes, sorted by `(name, pid)`.
    pub gpu_processes: Vec<GpuProcess>,
    /// True when the peer scan failed with `EPERM`.
    pub peer_scan_restricted: bool,
    /// True in `--cpu` mode: Metal wired checks are skipped.
    pub cpu: bool,
}

impl Facts {
    /// The effective wired ceiling: `iogpu.wired_limit_mb << 20` when `> 0`, else
    /// `recommendedMaxWorkingSetSize`; `None` in `--cpu` mode or when both are unknown.
    pub fn effective_wired_limit(&self) -> Option<u64> {
        if self.cpu {
            return None;
        }
        let from_mb = self.wired_limit_mb.filter(|&mb| mb > 0).and_then(|mb| mb.checked_mul(1 << 20));
        self.wired_limit_bytes
            .or(from_mb)
            .or_else(|| (self.recommended_working_set > 0).then_some(self.recommended_working_set))
    }

    /// Sum of peer-process RSS bytes.
    pub fn gpu_rss_bytes(&self) -> u64 {
        self.gpu_processes.iter().fold(0u64, |acc, p| acc.saturating_add(p.rss_bytes))
    }
}

/// Estimated peak footprint of a run, in bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Need {
    /// Resident base-model weights (already multiplied by [`weight_multiplier`]).
    pub base_weight_bytes: u64,
    /// Trainable `f32` weights + AdamW `m`/`v` + gradients + accumulation.
    pub trainable_state_bytes: u64,
    /// Backward-aware activations + chunked logits + F32 scratch.
    pub activation_bytes: u64,
    /// Idle Metal buffer pool cap (`alloc::max_cached_bytes()`).
    pub pool_bytes: u64,
}

impl Need {
    /// Saturating sum of the four terms.
    pub fn total(&self) -> u64 {
        self.base_weight_bytes
            .saturating_add(self.trainable_state_bytes)
            .saturating_add(self.activation_bytes)
            .saturating_add(self.pool_bytes)
    }
}

/// Verdict of [`assess`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    Pass,
    Warn,
    Refuse,
}

/// Result of [`assess`]: verdict, human reasons, rendered guidance lines, inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub level: Level,
    pub reasons: Vec<String>,
    pub guidance: String,
    pub facts: Facts,
    pub need: Need,
}

/// `n > (num/den) * limit` in exact integer arithmetic (no FP rounding).
fn gt_frac(n: u64, limit: u64, num: u128, den: u128) -> bool {
    u128::from(n) * den > u128::from(limit) * num
}

fn gib(bytes: u64) -> String {
    format!("{:.1}", bytes as f64 / GIB as f64)
}

fn header_line(need: &Need) -> String {
    format!(
        "preflight: estimated peak {} GiB = weights {} + trainable/AdamW {} + activations/logits {} + pool {} GiB",
        gib(need.total()),
        gib(need.base_weight_bytes),
        gib(need.trainable_state_bytes),
        gib(need.activation_bytes),
        gib(need.pool_bytes),
    )
}

fn limits_line(f: &Facts) -> String {
    let ram = f.physical_memory.map_or_else(|| "unknown".to_string(), |b| format!("{} GiB", gib(b)));
    let recl = f.reclaimable_bytes.map_or_else(|| "unknown".to_string(), |b| format!("{} GiB", gib(b)));
    if f.cpu {
        return format!("  limits: cpu mode (Metal wired checks skipped); RAM {ram}; vm_stat reclaimable {recl}");
    }
    let wired = match f.wired_limit_mb {
        None => "unset".to_string(),
        Some(0) => "0 (kernel default)".to_string(),
        Some(mb) => mb.to_string(),
    };
    let eff = f
        .effective_wired_limit()
        .map_or_else(|| "unknown".to_string(), |b| format!("{} GiB", gib(b)));
    format!(
        "  limits: recommendedMaxWorkingSetSize {} GiB; iogpu.wired_limit_mb {wired} (effective {eff}); RAM {ram}; vm_stat reclaimable {recl}",
        gib(f.recommended_working_set)
    )
}

/// Fix/also/reduce lines rendered after the verdict; empty for `Pass`.
fn guidance_for(level: Level, need: &Need, facts: &Facts) -> String {
    let n = need.total();
    let mut s = String::new();
    if level != Level::Pass && !facts.cpu
        && let Some(ram) = facts.physical_memory
        && ram > 0
    {
        let max_wired_gib = (ram >> 30) * 7 / 8;
        let wired_mb = max_wired_gib.saturating_mul(1024);
        let eff = facts.effective_wired_limit();
        let eff_lt_need = eff.is_none_or(|l| l < n);
        let max_safe_bytes = max_wired_gib << 30;
        if max_wired_gib > 0 && max_safe_bytes >= n && eff_lt_need {
            let leave = (ram >> 30).saturating_sub(max_wired_gib);
            s.push_str(&format!(
                "  fix: raise the wired limit to {max_wired_gib} GiB, leaving {leave} GiB for macOS: sudo sysctl iogpu.wired_limit_mb={wired_mb}\n"
            ));
        } else if max_safe_bytes < n || gt_frac(n, ram, 7, 8) {
            s.push_str(&format!(
                "  fix: peak {} GiB cannot fit even at the maximum safe wired limit ({max_wired_gib} GiB, iogpu.wired_limit_mb={wired_mb})\n",
                gib(n)
            ));
        }
    }
    let mut procs: Vec<&GpuProcess> = facts.gpu_processes.iter().filter(|p| p.rss_bytes > 0).collect();
    procs.sort_by(|a, b| a.name.cmp(&b.name).then(a.pid.cmp(&b.pid)));
    if !procs.is_empty() {
        let list = procs
            .iter()
            .map(|p| format!("{} {} GiB, pid {}", p.name, gib(p.rss_bytes), p.pid))
            .collect::<Vec<_>>()
            .join(", ");
        s.push_str(&format!("  also: quit GPU-heavy processes ({list})\n"));
    }
    if level != Level::Pass {
        s.push_str("  reduce footprint: --low-mem (caps the idle Metal buffer pool at 256 MiB; does not shrink weights or activations), --checkpoint-every 1, --batch 1 --accum 8, lower --rank, shorter sequences\n");
    }
    s
}

/// Pure verdict: Refuse if the peak exceeds the effective wired limit or physical RAM; Warn if
/// above 90% of `recommendedMaxWorkingSetSize`, 80% of the wired limit, 90% of reclaimable
/// memory, the wired limit together with peer GPU processes, or 85% of RAM; else Pass.
pub fn assess(need: &Need, facts: &Facts) -> Report {
    assess_with_host_only(need, 0, facts)
}

/// [`assess`] with additional host-only anonymous bytes (such as `--no-mmap` `Owned` PLE tables)
/// charged strictly against host `physical_memory` and `reclaimable_bytes`, never against Metal's
/// `effective_wired_limit` or `recommendedMaxWorkingSetSize`.
pub fn assess_with_host_only(need: &Need, host_only_bytes: u64, facts: &Facts) -> Report {
    let n_metal = need.total();
    let n_host = n_metal.saturating_add(host_only_bytes);
    let wired = facts.effective_wired_limit();
    let mut refuse = Vec::new();
    if let Some(l) = wired && n_metal > l {
        refuse.push(format!("peak {} GiB exceeds the effective Metal wired limit {} GiB", gib(n_metal), gib(l)));
    }
    if let Some(r) = facts.physical_memory && n_host > r {
        refuse.push(format!("peak {} GiB exceeds physical RAM {} GiB", gib(n_host), gib(r)));
    }
    let mut warn = Vec::new();
    let rec = facts.recommended_working_set;
    if !facts.cpu && rec > 0 && gt_frac(n_metal, rec, 9, 10) {
        warn.push(format!("peak {} GiB is above 90% of recommendedMaxWorkingSetSize {} GiB", gib(n_metal), gib(rec)));
    }
    if let Some(l) = wired && gt_frac(n_metal, l, 8, 10) {
        warn.push(format!("peak {} GiB is above 80% of the effective wired limit {} GiB", gib(n_metal), gib(l)));
    }
    if let Some(a) = facts.reclaimable_bytes && gt_frac(n_host, a, 9, 10) {
        warn.push(format!("peak {} GiB is above 90% of reclaimable memory {} GiB", gib(n_host), gib(a)));
    }
    let rss = facts.gpu_rss_bytes();
    if let Some(l) = wired && rss > 0 && n_metal.saturating_add(rss) > l {
        warn.push(format!(
            "peak {} GiB plus other GPU processes {} GiB exceeds the effective wired limit {} GiB",
            gib(n_metal), gib(rss), gib(l)
        ));
    }
    if let Some(r) = facts.physical_memory && gt_frac(n_host, r, 17, 20) {
        warn.push(format!("peak {} GiB is above 85% of physical RAM {} GiB", gib(n_host), gib(r)));
    }
    let (level, reasons) = if !refuse.is_empty() {
        (Level::Refuse, refuse)
    } else if !warn.is_empty() {
        (Level::Warn, warn)
    } else {
        (Level::Pass, Vec::new())
    };
    let guidance = guidance_for(level, need, facts);
    Report { level, reasons, guidance, facts: facts.clone(), need: need.clone() }
}

/// Exact stderr block for a Warn/Refuse report; empty for `Pass` (zero diff for small models).
pub fn render(r: &Report) -> String {
    if r.level == Level::Pass {
        return String::new();
    }
    let mut s = header_line(&r.need);
    s.push('\n');
    s.push_str(&limits_line(&r.facts));
    s.push('\n');
    match r.level {
        Level::Refuse => s.push_str(&format!("preflight: REFUSED: {}\n", r.reasons.join("; "))),
        _ => s.push_str(&format!("preflight: WARNING: {}; continuing\n", r.reasons.join("; "))),
    }
    s.push_str(&r.guidance);
    if r.level == Level::Refuse {
        s.push_str("  override: pass --skip-preflight to continue anyway\n");
    }
    if r.facts.peer_scan_restricted {
        s.push_str(EPERM_NOTE);
        s.push('\n');
    }
    s
}

/// Always-printed report for `--preflight-only` (header, limits, PASS/WARN/REFUSED, guidance).
pub fn render_preflight_only(r: &Report) -> String {
    let mut s = header_line(&r.need);
    s.push('\n');
    s.push_str(&limits_line(&r.facts));
    s.push('\n');
    match r.level {
        Level::Pass => s.push_str(&format!("preflight: PASS: peak {} GiB fits within the checked limits\n", gib(r.need.total()))),
        Level::Warn => s.push_str(&format!("preflight: WARNING: {}; continuing\n", r.reasons.join("; "))),
        Level::Refuse => s.push_str(&format!("preflight: REFUSED: {}\n", r.reasons.join("; "))),
    }
    s.push_str(&r.guidance);
    if r.level == Level::Refuse {
        s.push_str("  override: pass --skip-preflight to continue anyway\n");
    }
    if r.facts.peer_scan_restricted {
        s.push_str(EPERM_NOTE);
        s.push('\n');
    }
    s
}

/// `--skip-preflight` override line plus guidance for a refused run.
pub fn override_line(r: &Report) -> String {
    let n = r.need.total();
    let lim = r.facts.effective_wired_limit().filter(|&l| n > l).or(r.facts.physical_memory).unwrap_or(0);
    let mut s = format!(
        "preflight: --skip-preflight overrides refusal (peak {} GiB > limit {} GiB); continuing\n",
        gib(n),
        gib(lim)
    );
    s.push_str(&r.guidance);
    if r.facts.peer_scan_restricted {
        s.push_str(EPERM_NOTE);
        s.push('\n');
    }
    s
}

/// Host and Metal working-set limits derived from [`Facts`] for SSD offload planning.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OffloadMemory {
    pub working_set_bytes: Option<u64>,
    pub physical_bytes: Option<u64>,
    pub free_ram_bytes: Option<u64>,
    pub usable_budget_bytes: Option<u64>,
}

/// Read-only projection of [`Facts`] into [`OffloadMemory`] (`usable = min(floor(0.9 * working_set), floor(0.9 * physical))`).
pub fn offload_memory(facts: &Facts) -> OffloadMemory {
    let scale_90 = |b: u64| ((u128::from(b) * 9) / 10) as u64;
    let working_set_bytes = facts.effective_wired_limit();
    let physical_bytes = facts.physical_memory.filter(|&p| p > 0);
    let free_ram_bytes = facts.reclaimable_bytes;
    let usable_budget_bytes = if facts.cpu {
        physical_bytes.map(scale_90)
    } else {
        working_set_bytes.map(|ws| match physical_bytes {
            Some(p) => scale_90(ws).min(scale_90(p)),
            None => scale_90(ws),
        })
    };
    OffloadMemory {
        working_set_bytes,
        physical_bytes,
        free_ram_bytes,
        usable_budget_bytes,
    }
}

/// Probe the host and Metal defaults. Every probe fails open (`None`/empty/unavailable).
pub fn probe() -> Facts {
    let (gpu, recommended_working_set) = match kernels::metal::Device::system_default() {
        Ok(d) => (d.name(), d.recommended_max_working_set_size()),
        Err(_) => ("unavailable".to_string(), 0),
    };
    let wired_limit_mb = kernels::metal::sys::sysctl_u64(c"iogpu.wired_limit_mb");
    let wired_limit_bytes = wired_limit_mb.filter(|&mb| mb > 0).and_then(|mb| mb.checked_mul(1 << 20));
    let (gpu_processes, peer_scan_restricted) = match kernels::metal::sys::peer_memory_hogs(PEER_RSS_MIN) {
        kernels::metal::sys::PeerProbe::Ok(procs) => (
            procs
                .into_iter()
                .map(|p| GpuProcess { pid: u32::try_from(p.pid).unwrap_or(0), name: p.name, rss_bytes: p.rss_bytes })
                .collect(),
            false,
        ),
        kernels::metal::sys::PeerProbe::Restricted => (Vec::new(), true),
    };
    Facts {
        gpu,
        recommended_working_set,
        physical_memory: kernels::metal::sys::physical_memory(),
        wired_limit_mb,
        wired_limit_bytes,
        reclaimable_bytes: kernels::metal::sys::vm_statistics().map(|s| s.available_bytes()),
        gpu_processes,
        peer_scan_restricted,
        cpu: false,
    }
}

/// Probe only the limits that apply in `--cpu` mode (host RAM/reclaimable; no Metal wired checks).
pub fn probe_cpu() -> Facts {
    Facts {
        gpu: "cpu".to_string(),
        recommended_working_set: 0,
        physical_memory: kernels::metal::sys::physical_memory(),
        wired_limit_mb: None,
        wired_limit_bytes: None,
        reclaimable_bytes: kernels::metal::sys::vm_statistics().map(|s| s.available_bytes()),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: true,
    }
}

pub(crate) fn is_skipped_multimodal_safetensor(name: &str) -> bool {
    const PREFIXES: [&str; 5] = [
        "audio_tower.",
        "embed_audio.",
        "vision_tower.",
        "embed_vision.",
        "multi_modal_projector.",
    ];
    let rel = name.strip_prefix("model.").unwrap_or(name);
    PREFIXES.iter().any(|p| name.starts_with(p) || rel.starts_with(p))
}

fn safetensors_bytes_split(path: &Path) -> Option<(u64, u64)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let header_len = usize::try_from(u64::from_le_bytes(len_buf)).ok()?;
    if header_len == 0 || header_len > (64 << 20) {
        return None;
    }
    let mut buf = vec![0u8; header_len];
    f.read_exact(&mut buf).ok()?;
    let json = crate::json::parse_bytes(&buf).ok()?;
    let (mut metal, mut ple, mut any) = (0u64, 0u64, false);
    for (k, v) in json.as_object()? {
        if k == "__metadata__" {
            continue;
        }
        let offs = v.get("data_offsets")?.as_array()?;
        let begin = offs.first()?.as_u64()?;
        let end = offs.get(1)?.as_u64()?;
        let span = end.saturating_sub(begin);
        any = true;
        if is_skipped_multimodal_safetensor(k) {
            continue;
        }
        if crate::safetensors::is_host_only_ple_safetensor(k) {
            ple = ple.saturating_add(span);
        } else {
            metal = metal.saturating_add(span);
        }
    }
    any.then_some((metal, ple))
}

fn indexed_shards(dir: &Path) -> Option<Vec<String>> {
    let bytes = std::fs::read(dir.join("model.safetensors.index.json")).ok()?;
    let json = crate::json::parse_bytes(&bytes).ok()?;
    let map = json.get("weight_map")?.as_object()?;
    let mut names = std::collections::BTreeSet::new();
    for (_, v) in map {
        if let Some(s) = v.as_str() {
            names.insert(s.to_string());
        }
    }
    (!names.is_empty()).then(|| names.into_iter().collect())
}

/// `(prefix, total_shards)` when `name` is the first shard of a split GGUF (`*-00001-of-0000N.gguf`).
fn split_gguf(name: &str) -> Option<(&str, u32)> {
    let stem = name.strip_suffix(".gguf")?;
    let idx = stem.rfind("-of-")?;
    let total: u32 = stem[idx + 4..].parse().ok()?;
    let head = &stem[..idx];
    let dash = head.rfind('-')?;
    let first: u32 = head[dash + 1..].parse().ok()?;
    (first == 1 && total > 0).then_some((&head[..dash], total))
}

fn gguf_bytes(path: &Path, fallback_len: u64) -> u64 {
    let Some(name) = path.file_name().and_then(|s| s.to_str()) else { return fallback_len };
    let Some((prefix, total)) = split_gguf(name) else { return fallback_len };
    let mut sum = 0u64;
    for i in 1..=total {
        let sib = path.with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
        if let Ok(m) = std::fs::metadata(&sib) {
            sum = sum.saturating_add(m.len());
        }
    }
    if sum == 0 { fallback_len } else { sum }
}

fn is_host_only_gguf_ple_tensor(name: &str) -> bool {
    name == "per_layer_token_embd" || name.starts_with("per_layer_token_embd.")
}

/// Repacked `(qs + meta)` Metal byte footprint of one GGUF tensor (`IQ1_S` `50 -> 66 B`,
/// `IQ1_M` `56 -> 66 B`, `IQ2_XXS` `66 -> 72 B` per 256-weight block; exact `nbytes` for plain
/// float/integer tensors).
pub(crate) fn tensor_repacked_bytes(t: &crate::gguf::TensorInfo) -> u64 {
    let Some(fmt) = crate::GgufFormat::from_ggml_type(t.ty.id()) else {
        return t.nbytes as u64;
    };
    let Some((&k, rest)) = t.dims.split_first() else {
        return t.nbytes as u64;
    };
    let n = rest.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64));
    let q_bytes = (fmt.qs_per_row(k) as u64).saturating_mul(fmt.qs_dtype().size() as u64);
    let m_bytes = (fmt.meta_per_row(k) as u64).saturating_mul(fmt.meta_dtype().size() as u64);
    n.saturating_mul(q_bytes.saturating_add(m_bytes))
}

/// Header-only `(repacked_metal_weight_bytes, raw_ple_weight_bytes)` summed across all shards of a
/// GGUF file (without faulting tensor pages). Returns `None` if `path` is not a parseable GGUF
/// header (callers fall back to raw file sizes).
fn gguf_bytes_split(path: &Path) -> Option<(u64, u64)> {
    let g = crate::gguf::Gguf::open_header_only(path, crate::Device::Cpu).ok()?;
    let (mut metal, mut ple) = (0u64, 0u64);
    for t in g.tensors() {
        if is_host_only_gguf_ple_tensor(&t.name) {
            if t.name == "per_layer_token_embd.weight" {
                ple = ple.saturating_add(t.nbytes as u64);
            }
        } else if !g.is_nvfp4_scale_of(&t.name) {
            metal = metal.saturating_add(tensor_repacked_bytes(t));
        }
    }
    Some((metal, ple))
}

/// Phase A `(metal_weight_bytes, host_only_owned_ple_bytes)` from headers/metadata only:
/// skipped multimodal towers (`audio_tower.*`, `embed_audio.*`, `vision_tower.*`,
/// `embed_vision.*`, `multi_modal_projector.*`) are excluded in all modes; host-only PLE tables
/// (`embed_tokens_per_layer.weight`, `per_layer_token_embd.weight`) are excluded from
/// `metal_weight_bytes` and reported in `host_only_owned_ple_bytes` only when `!map_files`.
pub fn estimate_weight_split(path: &Path, map_files: bool) -> Result<(u64, u64)> {
    let meta = std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if meta.is_dir() {
        let shard_paths: Vec<std::path::PathBuf> = match indexed_shards(path) {
            Some(names) => names.into_iter().map(|s| path.join(s)).collect(),
            None => {
                let rd = std::fs::read_dir(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
                let mut v: Vec<_> = rd
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .collect();
                v.sort();
                v
            }
        };
        if shard_paths.is_empty() {
            return Err(Error::Io(format!("{}: no safetensors shards found", path.display())));
        }
        let (mut metal, mut ple) = (0u64, 0u64);
        for p in &shard_paths {
            let (m, pl) = safetensors_bytes_split(p)
                .unwrap_or_else(|| (std::fs::metadata(p).map_or(0, |md| md.len()), 0));
            metal = metal.saturating_add(m);
            ple = ple.saturating_add(pl);
        }
        Ok((metal, if map_files { 0 } else { ple }))
    } else if path.extension().and_then(|s| s.to_str()) == Some("gguf") {
        let (metal, ple) = gguf_bytes_split(path).unwrap_or_else(|| (gguf_bytes(path, meta.len()), 0));
        Ok((metal, if map_files { 0 } else { ple }))
    } else if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
        let (m, pl) = safetensors_bytes_split(path).unwrap_or((meta.len(), 0));
        Ok((m, if map_files { 0 } else { pl }))
    } else {
        Ok((meta.len(), 0))
    }
}

/// Phase A resident weight bytes for `map_files`: subtracts skipped multimodal towers, and when
/// `map_files == true` also subtracts host-`mmap`'d PLE tables (`0 B` Metal / anonymous RAM).
pub fn estimate_weight_bytes_with(path: &Path, map_files: bool) -> Result<u64> {
    let (metal, host_ple) = estimate_weight_split(path, map_files)?;
    Ok(metal.saturating_add(host_ple))
}

/// Phase A weight bytes from headers/metadata only (no weight pages are faulted), honoring the
/// current [`crate::filemap::map_weight_files`] policy.
pub fn estimate_weight_bytes(path: &Path) -> Result<u64> {
    estimate_weight_bytes_with(path, crate::filemap::map_weight_files())
}

/// Weight multiplier: `1` when weights are file-mapped on a 16 KiB-page host, else `2`
/// (`--no-mmap` reads the file into anonymous memory; other page sizes can duplicate pages).
pub fn multiplier_for(map_files: bool, page_size: Option<usize>) -> u64 {
    if map_files && page_size == Some(APFS_PAGE_SIZE) { 1 } else { 2 }
}

/// Current weight multiplier from the file-mapping toggle and `hw.pagesize`.
pub fn weight_multiplier() -> u64 {
    multiplier_for(crate::filemap::map_weight_files(), kernels::metal::sys::vm_page_size())
}

/// Run preflight against live probes: Pass is silent; Warn prints its block and continues;
/// Refuse prints its block and returns `Error::Unsupported` unless `skip` is set.
pub fn run(need: &Need, skip: bool) -> Result<()> {
    let facts = probe();
    run_with_facts(need, &facts, skip, false)
}

/// [`run`] against caller-supplied [`Facts`]; `preflight_only` always prints the report.
pub fn run_with_facts(need: &Need, facts: &Facts, skip: bool, preflight_only: bool) -> Result<()> {
    let report = assess(need, facts);
    if preflight_only {
        eprint!("{}", render_preflight_only(&report));
        if report.level == Level::Refuse && !skip {
            return Err(Error::Unsupported(format!("preflight: REFUSED: {}", report.reasons.join("; "))));
        }
        return Ok(());
    }
    match report.level {
        Level::Pass => Ok(()),
        Level::Warn => {
            eprint!("{}", render(&report));
            Ok(())
        }
        Level::Refuse if skip => {
            eprint!("{}", override_line(&report));
            Ok(())
        }
        Level::Refuse => {
            eprint!("{}", render(&report));
            Err(Error::Unsupported(format!("preflight: REFUSED: {}", report.reasons.join("; "))))
        }
    }
}

/// Result of [`PeakMemTracer`]: peaks over a run (Addendum #1).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PeakMemTrace {
    pub peak_metal_alloc_bytes: u64,
    pub peak_wired_bytes: u64,
    pub min_avail_bytes: u64,
    pub samples: u64,
}

impl PeakMemTrace {
    /// One-line summary for `--trace-peak-mem`.
    pub fn summary_line(&self) -> String {
        format!(
            "preflight: peak-mem trace: peak metal alloc {} GiB, peak wired {} GiB, min reclaimable {} GiB, {} samples",
            gib(self.peak_metal_alloc_bytes),
            gib(self.peak_wired_bytes),
            gib(self.min_avail_bytes),
            self.samples
        )
    }
}

fn sanitized(t: &PeakMemTrace) -> PeakMemTrace {
    let mut out = t.clone();
    if out.min_avail_bytes == u64::MAX {
        out.min_avail_bytes = 0;
    }
    out
}

/// Background sampler of `vm_statistics()` + `MTLDevice currentAllocatedSize` every 100 ms.
/// Clean stop/join on [`PeakMemTracer::finish`] or `Drop`. Thread spawn failure is fail-open
/// (no samples); it never panics.
pub struct PeakMemTracer {
    shared: Arc<Mutex<PeakMemTrace>>,
    stop: Option<mpsc::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl PeakMemTracer {
    /// Start sampling on a background thread.
    pub fn start() -> Self {
        Self::start_with_sample(|_| {})
    }

    pub(crate) fn start_with_sample(mut observe: impl FnMut(Option<u64>) + Send + 'static) -> Self {
        let shared = Arc::new(Mutex::new(PeakMemTrace { min_avail_bytes: u64::MAX, ..PeakMemTrace::default() }));
        let (tx, rx) = mpsc::channel::<()>();
        let state = Arc::clone(&shared);
        let handle = std::thread::Builder::new()
            .name("preflight-peak-mem".to_string())
            .spawn(move || {
                let dev = kernels::metal::Device::system_default().ok();
                let mut sample = |state: &Arc<Mutex<PeakMemTrace>>| {
                    let metal = dev.as_ref().map_or(0, |d| d.current_allocated_size());
                    let stats = kernels::metal::sys::vm_statistics();
                    observe(stats.as_ref().map(|s| s.file_backed_bytes));
                    if let Ok(mut t) = state.lock() {
                        t.samples = t.samples.saturating_add(1);
                        t.peak_metal_alloc_bytes = t.peak_metal_alloc_bytes.max(metal);
                        if let Some(s) = stats {
                            t.peak_wired_bytes = t.peak_wired_bytes.max(s.wired_bytes);
                            t.min_avail_bytes = t.min_avail_bytes.min(s.available_bytes());
                        }
                    }
                };
                sample(&state);
                loop {
                    match rx.recv_timeout(Duration::from_millis(TRACE_INTERVAL_MS)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) => sample(&state),
                    }
                }
                sample(&state);
            })
            .ok();
        PeakMemTracer { shared, stop: Some(tx), handle }
    }

    /// Current trace without stopping the sampler.
    pub fn snapshot(&self) -> PeakMemTrace {
        self.shared.lock().map(|t| sanitized(&t)).unwrap_or_default()
    }

    /// Take an immediate synchronous sample of `MTLDevice::currentAllocatedSize` and
    /// `vm_statistics()` on the calling thread and fold it into the running peaks (capturing
    /// short load/prefill spikes between 100 ms background ticks).
    pub fn sample_now(&self) {
        let metal = kernels::metal::Device::system_default()
            .ok()
            .map_or(0, |d| d.current_allocated_size());
        let stats = kernels::metal::sys::vm_statistics();
        if let Ok(mut t) = self.shared.lock() {
            t.samples = t.samples.saturating_add(1);
            t.peak_metal_alloc_bytes = t.peak_metal_alloc_bytes.max(metal);
            if let Some(s) = stats {
                t.peak_wired_bytes = t.peak_wired_bytes.max(s.wired_bytes);
                t.min_avail_bytes = t.min_avail_bytes.min(s.available_bytes());
            }
        }
    }

    fn shutdown(&mut self) {
        if let Some(tx) = self.stop.take() {
            let _ = tx.send(());
        }
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }

    /// Stop sampling, join the thread and return the final trace.
    pub fn finish(mut self) -> PeakMemTrace {
        self.shutdown();
        self.snapshot()
    }
}

impl Drop for PeakMemTracer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Extent mount & Stream #4 resident training preflight helpers (`crates/rustymetal/src/preflight/extent.rs`).
pub use extent::{
    ExtentFdAccounting, ExtentMemoryInputs, ExtentTrainingInputs, check_nofile_budget,
    estimate_extent_mount_need, estimate_extent_training_need, stream4_resident_bytes,
};
