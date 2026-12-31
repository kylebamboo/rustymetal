//! `rustymetal doctor`: zero-network host hardware, memory/swap, Metal wired limit, and
//! header-only local model inventory diagnostics.

use crate::cli::catalog::{self, format_size};
use crate::cli::config::{self, CliOverrides};
use crate::cli::flags;
use kernels::metal::host::{self, SwapUsage, TaskVmFootprint};
use kernels::metal::sys;
use rustymetal::gguf::Gguf;
use rustymetal::json::{self, Json};
use rustymetal::{Device, preflight};
use std::fs;
use std::path::{Path, PathBuf};

/// Verbatim stderr note emitted when `swap_usage()` or `self_vm_footprint()` returns `None`.
pub const SWAP_FOOTPRINT_UNAVAILABLE_NOTE: &str =
    "doctor: note: host swap/footprint probe unavailable; continuing";

const USAGE: &str = "usage: doctor [--json] [--models-dir <DIR>]";

const HELP: &str = "\
rustymetal doctor — Host hardware, Metal wired limit, swap, and header-only local model check

usage:
  rustymetal doctor [--json] [--models-dir <DIR>]

options:
  --json                 Emit structured JSON report on stdout
  --models-dir <DIR>     Override local models directory (default: config / RUSTYMETAL_MODELS_DIR / $HOME/models)
  -h, --help             Print this help and exit

Zero network I/O; GGUF files are inspected header-only (zero weight page faults).";

const GIB: u64 = 1 << 30;

/// Memory fit classification for a local model against host Metal wired limit and RAM.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitTier {
    Fits,
    Tight,
    SsdOffload,
    TooLarge,
}

impl FitTier {
    pub fn as_str(self) -> &'static str {
        match self {
            FitTier::Fits => "fits",
            FitTier::Tight => "tight",
            FitTier::SsdOffload => "ssd_offload",
            FitTier::TooLarge => "too_large",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            FitTier::Fits => "Fits",
            FitTier::Tight => "Tight",
            FitTier::SsdOffload => "SSD Offload",
            FitTier::TooLarge => "Too Large",
        }
    }
}

/// Header-only summary of one local model checkpoint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LocalModel {
    pub name: String,
    pub path: PathBuf,
    pub format: String,
    pub arch: Option<String>,
    pub quant: Option<String>,
    pub size_bytes: u64,
    pub shards: usize,
    pub context_length: Option<u64>,
    pub tensor_count: Option<usize>,
    pub header_ok: bool,
    pub fit: FitTier,
}

/// Complete host + model diagnostic snapshot (zero network I/O).
#[derive(Clone, Debug)]
pub struct DoctorReport {
    pub chip: String,
    pub model_id: String,
    pub macos_version: String,
    pub os_build: String,
    pub cpu_cores: Option<u64>,
    pub facts: preflight::Facts,
    pub swap: Option<SwapUsage>,
    pub footprint: Option<TaskVmFootprint>,
    pub models_dir: PathBuf,
    pub models: Vec<LocalModel>,
    pub wired_limit_guidance: Option<String>,
    pub stderr_notes: Vec<String>,
}

/// Classify how well a model of `size_bytes` fits on this host.
pub fn classify_fit(size_bytes: u64, format: &str, facts: &preflight::Facts) -> FitTier {
    let limit = facts.effective_wired_limit().or(facts.physical_memory);
    let Some(lim) = limit.filter(|&l| l > 0) else {
        return FitTier::Fits;
    };
    if u128::from(size_bytes) * 10 <= u128::from(lim) * 8 {
        return FitTier::Fits;
    }
    if size_bytes <= lim {
        return FitTier::Tight;
    }
    let ram = facts.physical_memory.unwrap_or(lim);
    if format == "gguf" && size_bytes <= ram.saturating_mul(2) {
        return FitTier::SsdOffload;
    }
    FitTier::TooLarge
}

/// Compute `iogpu.wired_limit_mb` guidance when the effective wired ceiling is below `floor(RAM * 7/8)`.
pub fn wired_limit_guidance(facts: &preflight::Facts) -> Option<String> {
    if facts.cpu {
        return None;
    }
    let ram = facts.physical_memory.filter(|&r| r > 0)?;
    let ram_gib = ram >> 30;
    let max_wired_gib = ram_gib * 7 / 8;
    if max_wired_gib == 0 {
        return None;
    }
    let target_bytes = max_wired_gib << 30;
    let eff = facts.effective_wired_limit().unwrap_or(0);
    if eff >= target_bytes {
        return None;
    }
    let wired_mb = max_wired_gib.saturating_mul(1024);
    let leave_gib = ram_gib.saturating_sub(max_wired_gib);
    Some(format!(
        "raise wired limit to {max_wired_gib} GiB (leaving {leave_gib} GiB for macOS): sudo sysctl iogpu.wired_limit_mb={wired_mb}"
    ))
}

fn is_secondary_gguf_shard(file_name: &str) -> bool {
    let Some(stem) = file_name.strip_suffix(".gguf") else {
        return false;
    };
    let Some(idx) = stem.rfind("-of-") else {
        return false;
    };
    if stem[idx + 4..].parse::<u32>().is_err() {
        return false;
    }
    let head = &stem[..idx];
    let Some(dash) = head.rfind('-') else {
        return false;
    };
    matches!(head[dash + 1..].parse::<u32>(), Ok(n) if n > 1)
}

pub(crate) fn gguf_file_type_name(ft: u64) -> Option<&'static str> {
    match ft {
        0 => Some("F32"),
        1 => Some("F16"),
        2 => Some("Q4_0"),
        3 => Some("Q4_1"),
        7 => Some("Q8_0"),
        8 => Some("Q5_0"),
        9 => Some("Q5_1"),
        10 => Some("Q2_K"),
        11 => Some("Q3_K_S"),
        12 => Some("Q3_K_M"),
        13 => Some("Q3_K_L"),
        14 => Some("Q4_K_S"),
        15 => Some("Q4_K_M"),
        16 => Some("Q5_K_S"),
        17 => Some("Q5_K_M"),
        18 => Some("Q6_K"),
        19 => Some("IQ2_XXS"),
        20 => Some("IQ2_XS"),
        21 => Some("Q2_K_S"),
        22 => Some("IQ3_XS"),
        23 => Some("IQ3_XXS"),
        24 => Some("IQ1_S"),
        25 => Some("IQ4_NL"),
        26 => Some("IQ3_S"),
        27 => Some("IQ3_M"),
        28 => Some("IQ2_S"),
        29 => Some("IQ2_M"),
        30 => Some("IQ4_XS"),
        31 => Some("IQ1_M"),
        32 => Some("BF16"),
        36 => Some("TQ1_0"),
        37 => Some("TQ2_0"),
        38 => Some("MXFP4_MOE"),
        39 => Some("NVFP4"),
        40 => Some("Q1_0"),
        41 => Some("Q2_0"),
        _ => None,
    }
}

/// Resolve a GGUF checkpoint's quantisation label without falling back to a 1D `F32` norm weight.
///
/// Known `general.file_type` presets return their canonical name; unknown numeric IDs return
/// `"unknown(<id>)"` so unmapped sub-2-bit formats are never bucketed under `"F32"`.
pub(crate) fn resolve_gguf_quant(g: &Gguf) -> String {
    if let Some(ft) = g.get("general.file_type").and_then(|v| v.as_u64()) {
        return gguf_file_type_name(ft)
            .map(String::from)
            .unwrap_or_else(|| format!("unknown({ft})"));
    }
    use rustymetal::gguf::GgmlType;
    g.tensors()
        .iter()
        .find(|t| t.dims.len() >= 2 && !matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16))
        .or_else(|| g.tensors().iter().find(|t| t.dims.len() >= 2))
        .or_else(|| g.tensors().first())
        .map(|t| t.ty.name())
        .unwrap_or_else(|| "UNKNOWN".into())
}

/// Inspect a single GGUF path header-only (`Gguf::open_header_only`).
pub fn inspect_gguf_header_only(path: &Path, facts: &preflight::Facts) -> LocalModel {
    let fallback_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("unknown.gguf")
        .to_string();
    let fallback_size = fs::metadata(path).map_or(0, |m| m.len());
    match Gguf::open_header_only(path, Device::Cpu) {
        Ok(g) => {
            let arch = g
                .get("general.architecture")
                .and_then(|v| v.as_str())
                .map(String::from);
            let name = g
                .get("general.name")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from)
                .unwrap_or(fallback_name);
            let quant = if g.get("general.file_type").is_none() && g.tensors().is_empty() {
                None
            } else {
                Some(resolve_gguf_quant(&g))
            };
            let context_length = arch.as_deref().and_then(|a| {
                g.get(&format!("{a}.context_length"))
                    .and_then(|v| v.as_u64())
            });
            let mut total_bytes = 0u64;
            for sp in g.shard_paths() {
                total_bytes = total_bytes.saturating_add(fs::metadata(sp).map_or(0, |m| m.len()));
            }
            if total_bytes == 0 {
                total_bytes = fallback_size;
            }
            let fit = classify_fit(total_bytes, "gguf", facts);
            LocalModel {
                name,
                path: path.to_path_buf(),
                format: "gguf".into(),
                arch,
                quant,
                size_bytes: total_bytes,
                shards: g.shard_count(),
                context_length,
                tensor_count: Some(g.tensors().len()),
                header_ok: true,
                fit,
            }
        }
        Err(_) => {
            let fit = classify_fit(fallback_size, "gguf", facts);
            LocalModel {
                name: fallback_name,
                path: path.to_path_buf(),
                format: "gguf".into(),
                arch: None,
                quant: None,
                size_bytes: fallback_size,
                shards: 1,
                context_length: None,
                tensor_count: None,
                header_ok: false,
                fit,
            }
        }
    }
}

/// True when `dir` looks like a Hugging Face safetensors checkpoint (`config.json` plus a
/// safetensors payload or index file).
pub fn is_safetensors_model_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
        && (dir.join("model.safetensors").is_file()
            || dir.join("model.safetensors.index.json").is_file())
}

/// Inspect a Hugging Face safetensors directory without faulting weight data.
pub fn inspect_safetensors_dir(dir: &Path, facts: &preflight::Facts) -> LocalModel {
    let name = dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("safetensors")
        .to_string();
    let mut arch = None;
    let mut context_length = None;
    let mut quant = None;
    let mut header_ok = false;

    if let Ok(text) = fs::read_to_string(dir.join("config.json"))
        && let Ok(doc) = json::parse(&text)
    {
        header_ok = true;
        let tc = doc.get("text_config").unwrap_or(&doc);
        arch = doc
            .get("model_type")
            .and_then(Json::as_str)
            .or_else(|| tc.get("model_type").and_then(Json::as_str))
            .map(String::from);
        context_length = tc
            .get("max_position_embeddings")
            .and_then(Json::as_u64)
            .or_else(|| doc.get("max_position_embeddings").and_then(Json::as_u64));
        quant = doc
            .get("quantization")
            .or_else(|| doc.get("quantization_config"))
            .and_then(|q| q.get("bits"))
            .and_then(Json::as_u64)
            .map(|b| format!("{b}-bit"))
            .or_else(|| {
                doc.get("torch_dtype")
                    .or_else(|| tc.get("torch_dtype"))
                    .and_then(Json::as_str)
                    .map(String::from)
            });
    }

    let mut shards = 0usize;
    let mut file_sum = 0u64;
    if let Ok(rd) = fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                shards += 1;
                file_sum = file_sum.saturating_add(fs::metadata(&p).map_or(0, |m| m.len()));
            }
        }
    }
    let size_bytes = preflight::estimate_weight_bytes_with(dir, true)
        .ok()
        .filter(|&b| b > 0)
        .unwrap_or(file_sum);
    let fit = classify_fit(size_bytes, "safetensors", facts);
    LocalModel {
        name,
        path: dir.to_path_buf(),
        format: "safetensors".into(),
        arch,
        quant,
        size_bytes,
        shards: shards.max(1),
        context_length,
        tensor_count: None,
        header_ok,
        fit,
    }
}

/// Scan `models_dir` (and 1-level subdirectories) header-only for `.gguf` and HF safetensors models.
pub fn scan_local_models(models_dir: &Path, facts: &preflight::Facts) -> Vec<LocalModel> {
    local_model_paths(models_dir).into_iter().map(|path| {
        if path.is_dir() { inspect_safetensors_dir(&path, facts) } else { inspect_gguf_header_only(&path, facts) }
    }).collect()
}

/// List the same checkpoints without reading their contents.
pub(super) fn local_model_paths(models_dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = fs::read_dir(models_dir) else {
        return out;
    };
    let mut entries: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();

    for p in entries {
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if fname.starts_with('.') || fname.ends_with(".part") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_file() && fname.ends_with(".gguf") && !is_secondary_gguf_shard(fname) {
            out.push(p);
        } else if meta.is_dir() {
            if is_safetensors_model_dir(&p) {
                out.push(p);
            } else if let Ok(sub_rd) = fs::read_dir(&p) {
                let mut sub_paths: Vec<PathBuf> = sub_rd.flatten().map(|e| e.path()).collect();
                sub_paths.sort();
                for sp in sub_paths {
                    let Some(sf) = sp.file_name().and_then(|s| s.to_str()) else {
                        continue;
                    };
                    if sf.starts_with('.') || sf.ends_with(".part") {
                        continue;
                    }
                    let Ok(sm) = fs::symlink_metadata(&sp) else {
                        continue;
                    };
                    if !sm.file_type().is_symlink()
                        && sm.is_file()
                        && sf.ends_with(".gguf")
                        && !is_secondary_gguf_shard(sf)
                    {
                        out.push(sp);
                    }
                }
            }
        }
    }
    out
}

/// Assemble a `DoctorReport` from explicit probe results (deterministic for unit tests).
#[allow(clippy::too_many_arguments)]
pub fn build_report_with(
    chip: String,
    model_id: String,
    macos_version: String,
    os_build: String,
    cpu_cores: Option<u64>,
    facts: preflight::Facts,
    swap: Option<SwapUsage>,
    footprint: Option<TaskVmFootprint>,
    models_dir: PathBuf,
) -> DoctorReport {
    let mut stderr_notes = Vec::new();
    if swap.is_none() || footprint.is_none() {
        stderr_notes.push(SWAP_FOOTPRINT_UNAVAILABLE_NOTE.to_string());
    }
    if facts.peer_scan_restricted {
        stderr_notes.push(preflight::EPERM_NOTE.to_string());
    }
    let models = scan_local_models(&models_dir, &facts);
    let wired_limit_guidance = wired_limit_guidance(&facts);
    DoctorReport {
        chip,
        model_id,
        macos_version,
        os_build,
        cpu_cores,
        facts,
        swap,
        footprint,
        models_dir,
        models,
        wired_limit_guidance,
        stderr_notes,
    }
}

/// Probe live host hardware, swap, footprint, and local models (zero network I/O).
pub fn collect_live_report(models_dir: PathBuf) -> DoctorReport {
    let chip = sys::sysctl_string(c"machdep.cpu.brand_string").unwrap_or_else(|| "unknown".into());
    let model_id = sys::sysctl_string(c"hw.model").unwrap_or_else(|| "unknown".into());
    let macos_version =
        sys::sysctl_string(c"kern.osproductversion").unwrap_or_else(|| "unknown".into());
    let os_build = sys::sysctl_string(c"kern.osversion").unwrap_or_else(|| "unknown".into());
    let cpu_cores = sys::sysctl_u64(c"hw.ncpu");
    let facts = preflight::probe();
    let swap = host::swap_usage();
    let footprint = host::self_vm_footprint();
    build_report_with(
        chip,
        model_id,
        macos_version,
        os_build,
        cpu_cores,
        facts,
        swap,
        footprint,
        models_dir,
    )
}

fn opt_u64_json(v: Option<u64>) -> Json {
    v.map_or(Json::Null, Json::from_u64)
}

fn opt_str_json(v: Option<&str>) -> Json {
    v.map_or(Json::Null, |s| Json::String(s.to_string()))
}

/// Render `DoctorReport` as strict RFC 8259 JSON.
pub fn render_json(r: &DoctorReport) -> String {
    let ram_gb = r.facts.physical_memory.map(|b| b >> 30);
    let ram_tier = ram_gb.map(catalog::ram_tier_label);
    let rec_ids: Vec<Json> = ram_gb
        .map(catalog::recommended_for_ram_gb)
        .unwrap_or_default()
        .into_iter()
        .map(|e| Json::String(e.id.to_string()))
        .collect();

    let host_obj = Json::Object(vec![
        ("chip".into(), Json::String(r.chip.clone())),
        ("model_id".into(), Json::String(r.model_id.clone())),
        ("macos_version".into(), Json::String(r.macos_version.clone())),
        ("os_build".into(), Json::String(r.os_build.clone())),
        ("cpu_cores".into(), opt_u64_json(r.cpu_cores)),
        ("gpu".into(), Json::String(r.facts.gpu.clone())),
        ("physical_memory_bytes".into(), opt_u64_json(r.facts.physical_memory)),
        ("ram_gb".into(), opt_u64_json(ram_gb)),
        ("ram_tier".into(), opt_str_json(ram_tier)),
        (
            "recommended_working_set_bytes".into(),
            Json::from_u64(r.facts.recommended_working_set),
        ),
        ("wired_limit_mb".into(), opt_u64_json(r.facts.wired_limit_mb)),
        (
            "effective_wired_limit_bytes".into(),
            opt_u64_json(r.facts.effective_wired_limit()),
        ),
        ("reclaimable_bytes".into(), opt_u64_json(r.facts.reclaimable_bytes)),
        ("swap_probe_available".into(), Json::Bool(r.swap.is_some())),
        ("swap_total_bytes".into(), opt_u64_json(r.swap.map(|s| s.total_bytes))),
        ("swap_used_bytes".into(), opt_u64_json(r.swap.map(|s| s.used_bytes))),
        ("swap_avail_bytes".into(), opt_u64_json(r.swap.map(|s| s.avail_bytes))),
        ("footprint_probe_available".into(), Json::Bool(r.footprint.is_some())),
        (
            "self_phys_footprint_bytes".into(),
            opt_u64_json(r.footprint.map(|f| f.phys_footprint)),
        ),
        ("wired_limit_guidance".into(), opt_str_json(r.wired_limit_guidance.as_deref())),
    ]);

    let models_arr: Vec<Json> = r
        .models
        .iter()
        .map(|m| {
            Json::Object(vec![
                ("name".into(), Json::String(m.name.clone())),
                ("path".into(), Json::String(m.path.display().to_string())),
                ("format".into(), Json::String(m.format.clone())),
                ("arch".into(), opt_str_json(m.arch.as_deref())),
                ("quant".into(), opt_str_json(m.quant.as_deref())),
                ("size_bytes".into(), Json::from_u64(m.size_bytes)),
                ("shards".into(), Json::from_u64(m.shards as u64)),
                ("context_length".into(), opt_u64_json(m.context_length)),
                ("header_ok".into(), Json::Bool(m.header_ok)),
                ("fit_tier".into(), Json::String(m.fit.as_str().into())),
            ])
        })
        .collect();

    Json::Object(vec![
        ("version".into(), Json::String(env!("CARGO_PKG_VERSION").into())),
        ("git_sha".into(), Json::String(env!("RUSTYMETAL_GIT_SHA").into())),
        ("host".into(), host_obj),
        ("models_dir".into(), Json::String(r.models_dir.display().to_string())),
        ("models".into(), Json::Array(models_arr)),
        ("recommended_catalog_ids".into(), Json::Array(rec_ids)),
    ])
    .to_json()
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / GIB as f64)
}

/// Render human-readable terminal report.
pub fn render_text(r: &DoctorReport) -> String {
    let mut out = String::new();
    let ram_str = r
        .facts
        .physical_memory
        .map_or_else(|| "unknown".into(), fmt_gib);
    let eff_str = r
        .facts
        .effective_wired_limit()
        .map_or_else(|| "unknown".into(), fmt_gib);
    let rec_str = if r.facts.recommended_working_set > 0 {
        fmt_gib(r.facts.recommended_working_set)
    } else {
        "unknown".into()
    };
    let recl_str = r
        .facts
        .reclaimable_bytes
        .map_or_else(|| "unknown".into(), fmt_gib);
    let swap_str = match r.swap {
        Some(s) => format!("{} used / {} total", fmt_gib(s.used_bytes), fmt_gib(s.total_bytes)),
        None => "unavailable".into(),
    };
    let fp_str = match r.footprint {
        Some(f) => format_size(f.phys_footprint),
        None => "unavailable".into(),
    };

    out.push_str(&format!(
        "rustymetal doctor ({}, {})\n",
        env!("CARGO_PKG_VERSION"),
        &env!("RUSTYMETAL_GIT_SHA")[..env!("RUSTYMETAL_GIT_SHA").len().min(12)]
    ));
    out.push_str(&format!(
        "  Host:         {} ({}, macOS {} {})\n",
        r.chip, r.model_id, r.macos_version, r.os_build
    ));
    out.push_str(&format!(
        "  Metal GPU:    {} (recommended working set: {})\n",
        r.facts.gpu, rec_str
    ));
    out.push_str(&format!(
        "  Memory:       {} unified RAM | {} effective wired limit | {} reclaimable\n",
        ram_str, eff_str, recl_str
    ));
    out.push_str(&format!(
        "  Swap / Proc:  swap {} | self footprint {}\n",
        swap_str, fp_str
    ));
    if let Some(guide) = &r.wired_limit_guidance {
        out.push_str(&format!("  Guidance:     {guide}\n"));
    }
    if let Some(ram) = r.facts.physical_memory {
        let ram_gb = ram >> 30;
        let recs: Vec<&str> = catalog::recommended_for_ram_gb(ram_gb)
            .into_iter()
            .map(|e| e.id)
            .collect();
        out.push_str(&format!(
            "  RAM Tier:     {} -> recommended: {}\n",
            catalog::ram_tier_label(ram_gb),
            recs.join(", ")
        ));
    }

    out.push_str(&format!("\nLocal models ({}):\n", r.models_dir.display()));
    if r.models.is_empty() {
        out.push_str("  (none found — run `rustymetal models list --catalog` to browse presets)\n");
    } else {
        for m in &r.models {
            let arch = m.arch.as_deref().unwrap_or("?");
            let quant = m.quant.as_deref().unwrap_or("?");
            let status = if m.header_ok { m.fit.label() } else { "Unreadable Header" };
            out.push_str(&format!(
                "  - {:<30} {:<11} {:<10} {:<8} {:>9}  [{}]\n",
                m.name,
                m.format,
                arch,
                quant,
                format_size(m.size_bytes),
                status
            ));
        }
    }
    out
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn fail(msg: &str) -> ! {
    eprintln!("doctor: {msg}");
    std::process::exit(1);
}

pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let mut as_json = false;
    let mut models_dir_cli: Option<String> = None;
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        if let Some(v) = flags::strip_models_dir_eq(&arg) {
            if v.is_empty() {
                usage();
            }
            models_dir_cli = Some(v.to_string());
        } else {
            match arg.as_str() {
                "--json" => as_json = true,
                flags::MODELS_DIR => {
                    let Some(v) = it.next().filter(|s| !s.is_empty()) else {
                        usage();
                    };
                    models_dir_cli = Some(v);
                }
                _ => usage(),
            }
        }
    }

    let resolved = config::load_resolved(&CliOverrides {
        models_dir: models_dir_cli,
        ..CliOverrides::default()
    })
    .unwrap_or_else(|e| fail(&e));

    let report = collect_live_report(resolved.models_dir);
    for note in &report.stderr_notes {
        eprintln!("{note}");
    }
    if as_json {
        println!("{}", render_json(&report));
    } else {
        print!("{}", render_text(&report));
    }
}
