//! Header-only `rustymetal check` diagnostics engine, WDDM/Linux/Metal VRAM budgeting,
//! inline MTP squeeze integration (§6), and JSON v1 / text renderers (`M5 preflight::check`).

mod device;
pub(crate) mod headers;
pub mod hook;
pub(crate) mod inventory;
pub(crate) mod kv;
pub(crate) mod kv_topology;
pub(crate) mod mtp_aux;
mod render;
pub(crate) mod sushi;

pub use self::render::{render_json, render_text};

#[cfg(test)]
#[path = "check/tests.rs"]
mod tests;
#[cfg(test)]
#[path = "check/sushi_tests.rs"]
mod sushi_tests;
#[cfg(test)]
#[path = "check/rework_tests.rs"]
mod rework_tests;
#[cfg(test)]
#[path = "check/delta_tests.rs"]
mod delta_tests;

use self::device::resolve_device;
use self::headers::{HeaderRefusal, HeaderTestHooks, InspectedModel, inspect_model_headers};
use self::kv::{KvEvalInput, KvEvalOutcome, canonical_kv_quant_name, evaluate_kv};
use self::render::fmt_gib2;
use crate::ExecMode;
use crate::preflight::drafter_budget::{DrafterTargetKind, check_vram_squeeze};
use kernels::metal::host::probe::DeviceProbeProps;
use reference::kvcache::Quant;
use std::path::PathBuf;

/// Runtime memory/driver backend kind used to gate OS-specific preflight guidance.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BackendKind {
    MetalUma,
    CudaLinux,
    CudaWindowsWddm,
    Unknown,
}

impl BackendKind {
    /// Derive host backend kind for legacy [`super::Facts`] guidance gating.
    pub fn from_facts(facts: &super::Facts) -> Self {
        if facts.cpu {
            return Self::Unknown;
        }
        if cfg!(target_os = "macos") {
            Self::MetalUma
        } else if cfg!(all(target_os = "windows", feature = "cuda")) {
            Self::CudaWindowsWddm
        } else if cfg!(all(target_os = "linux", feature = "cuda")) {
            Self::CudaLinux
        } else {
            Self::Unknown
        }
    }
}

/// Fixed scratch reserve added to `weight_bytes + kv_bytes` (`512 MiB`).
pub const SCRATCH_BYTES: u64 = 512 << 20;

const WDDM_MIN_RESERVE: u128 = 1536u128 << 20;
const WDDM_MAX_RESERVE: u128 = 4096u128 << 20;
const LINUX_MIN_RESERVE: u128 = 512u128 << 20;
const LINUX_MAX_RESERVE: u128 = 2048u128 << 20;

/// Integer WDDM VRAM reserve: `(total * 14 / 100).clamp(1536 MiB, 4096 MiB)`.
///
/// For `16 GiB` (`17_179_869_184 B`): reserve = `2_405_181_685 B`,
/// usable = `14_774_687_499 B` (`14_090` whole MiB).
pub const fn wddm_reserve_bytes(total_bytes: u64) -> u64 {
    let pct = (total_bytes as u128 * 14) / 100;
    let clamped = if pct < WDDM_MIN_RESERVE {
        WDDM_MIN_RESERVE
    } else if pct > WDDM_MAX_RESERVE {
        WDDM_MAX_RESERVE
    } else {
        pct
    };
    clamped as u64
}

/// Integer usable VRAM on Windows WDDM (`total - wddm_reserve_bytes(total)`).
pub const fn wddm_usable_bytes(total_bytes: u64) -> u64 {
    total_bytes.saturating_sub(wddm_reserve_bytes(total_bytes))
}

/// Integer Linux CUDA VRAM reserve: `(total * 5 / 100).clamp(512 MiB, 2048 MiB)`.
pub const fn linux_cuda_reserve_bytes(total_bytes: u64) -> u64 {
    let pct = (total_bytes as u128 * 5) / 100;
    let clamped = if pct < LINUX_MIN_RESERVE {
        LINUX_MIN_RESERVE
    } else if pct > LINUX_MAX_RESERVE {
        LINUX_MAX_RESERVE
    } else {
        pct
    };
    clamped as u64
}

/// Integer usable VRAM on Linux CUDA (`total - linux_cuda_reserve_bytes(total)`).
pub const fn linux_cuda_usable_bytes(total_bytes: u64) -> u64 {
    total_bytes.saturating_sub(linux_cuda_reserve_bytes(total_bytes))
}

/// Requested `--device` target for `rustymetal check`.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceRequest {
    #[default]
    Auto,
    ExplicitMetal,
    ExplicitSm90,
    ExplicitSm100,
    ExplicitSm120,
}

impl DeviceRequest {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "auto" => Some(Self::Auto),
            "metal" => Some(Self::ExplicitMetal),
            "sm_90" => Some(Self::ExplicitSm90),
            "sm_100" => Some(Self::ExplicitSm100),
            "sm_120" => Some(Self::ExplicitSm120),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ExplicitMetal => "metal",
            Self::ExplicitSm90 => "sm_90",
            Self::ExplicitSm100 => "sm_100",
            Self::ExplicitSm120 => "sm_120",
        }
    }
}

/// Caller request to [`inspect_and_diagnose`].
#[derive(Clone, Debug)]
pub struct CheckRequest {
    pub path: PathBuf,
    pub device: DeviceRequest,
    pub ctx_tokens: Option<usize>,
    pub kv_quant: Option<Quant>,
    pub slots: usize,
    pub exec_mode: ExecMode,
    pub prefill_chunk: usize,
}

impl CheckRequest {
    pub fn for_cli(path: PathBuf) -> Self {
        Self {
            path,
            device: DeviceRequest::Auto,
            ctx_tokens: Some(32768),
            kv_quant: None,
            slots: 1,
            exec_mode: ExecMode::Fast,
            prefill_chunk: 512,
        }
    }
}

/// Diagnostic severity rank (`BLOCKED > SUBOPTIMAL_FALLBACK > AUTO_TUNED`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Blocked = 0,
    SuboptimalFallback = 1,
    AutoTuned = 2,
}

impl Severity {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Blocked => "BLOCKED",
            Self::SuboptimalFallback => "SUBOPTIMAL_FALLBACK",
            Self::AutoTuned => "AUTO_TUNED",
        }
    }

    pub const fn exit_code(self) -> i32 {
        match self {
            Self::Blocked => 1,
            Self::SuboptimalFallback | Self::AutoTuned => 0,
        }
    }
}

/// One structured diagnostic finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    pub code: &'static str,
    pub message: String,
    pub recommendation: String,
}

/// Memory fit classification in `CheckReport.memory.fit`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FitStatus {
    Fits,
    Exceeds,
    Unknown,
}

impl FitStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Fits => "fits",
            Self::Exceeds => "exceeds",
            Self::Unknown => "unknown",
        }
    }
}

/// Device section of JSON v1 `CheckReport`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceReport {
    pub requested: String,
    pub resolved: Option<String>,
    pub source: &'static str,
    pub driver_version: Option<i32>,
    pub ptx_version: Option<String>,
}

/// KV quant section of JSON v1 `CheckReport`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvQuantReport {
    pub requested: String,
    pub resolved: Option<String>,
}

/// Memory section of JSON v1 `CheckReport` (with §6 additive `mtp_weight_bytes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryReport {
    pub weight_bytes: Option<u64>,
    pub kv_bytes: Option<u64>,
    pub scratch_bytes: u64,
    pub total_bytes: Option<u64>,
    pub usable_bytes: Option<u64>,
    pub fit: FitStatus,
    pub mtp_weight_bytes: u64,
}

/// Complete schema-v1 report returned by [`inspect_and_diagnose`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckReport {
    pub schema_version: u32,
    pub status: Severity,
    pub path: String,
    pub format: Option<&'static str>,
    pub arch: Option<String>,
    pub device: DeviceReport,
    pub ctx_tokens: Option<usize>,
    pub kv_quant: KvQuantReport,
    pub memory: MemoryReport,
    pub diagnostics: Vec<Diagnostic>,
}

/// Live context-free header inspection and diagnostics entry point (`rustymetal check`).
pub fn inspect_and_diagnose(req: &CheckRequest) -> CheckReport {
    inspect_and_diagnose_with(req, || kernels::metal::Device::probe_props(0), None)
}

/// Test-only observation seam allowing the M8 CLI binary tests to exercise the real parser,
/// strict header inspector, budget assembly, and JSON renderer against injected backend facts.
#[doc(hidden)]
pub fn inspect_with_probe_and_overrides(
    req: &CheckRequest,
    probe: impl FnOnce() -> DeviceProbeProps,
    weight_override: Option<(u64, u64)>,
    inline_mtp_aux_bytes: u64,
) -> CheckReport {
    match inspect_model_headers(&req.path, None) {
        Ok(mut inspected) => {
            if let Some((resident, mtp)) = weight_override {
                inspected.inventory.resident_weight_bytes = resident;
                inspected.inventory.has_mtp = mtp > 0;
                inspected.inventory.mtp_region = (mtp > 0).then_some(
                    crate::preflight::autotune::RegionWeightBytes {
                        cycles: 1,
                        dense_bytes: mtp,
                        ..Default::default()
                    },
                );
            }
            inspected.inline_mtp_aux_override = Some(inline_mtp_aux_bytes);
            assemble_report(req, &inspected, probe)
        }
        Err(_) => inspect_and_diagnose_with(req, probe, None),
    }
}

/// Deterministic testable entry point with injected context-free probe and optional header hooks.
pub(crate) fn inspect_and_diagnose_with<F>(
    req: &CheckRequest,
    probe: F,
    hooks: Option<&mut HeaderTestHooks<'_>>,
) -> CheckReport
where
    F: FnOnce() -> DeviceProbeProps,
{
    let path_str = req.path.display().to_string();
    let kv_requested = canonical_kv_quant_name(req.kv_quant).to_string();

    // Header inspection runs BEFORE any auto device discovery so malformed headers never touch probes.
    let inspected = match inspect_model_headers(&req.path, hooks) {
        Ok(m) => m,
        Err(refusal) => {
            let (format, arch, diag) = match refusal {
                HeaderRefusal::ModelHeader { format, arch, message, recommendation } => (
                    format,
                    arch,
                    Diagnostic {
                        severity: Severity::Blocked,
                        code: "E_MODEL_HEADER",
                        message,
                        recommendation,
                    },
                ),
                HeaderRefusal::UnsupportedArch { format, arch } => (
                    Some(format),
                    Some(arch.clone()),
                    Diagnostic {
                        severity: Severity::Blocked,
                        code: "E_UNSUPPORTED_ARCH",
                        message: format!("unsupported model architecture \"{arch}\""),
                        recommendation: "use a model checkpoint with a supported architecture".into(),
                    },
                ),
                HeaderRefusal::MissingScaleTensor { format, arch, tensor, expected } => (
                    Some(format),
                    arch,
                    Diagnostic {
                        severity: Severity::Blocked,
                        code: "E_MISSING_SCALE_TENSOR",
                        message: format!("missing companion scale tensor for \"{tensor}\""),
                        recommendation: format!("re-convert or restore companion scale tensor ({expected})"),
                    },
                ),
            };
            let source = if req.device == DeviceRequest::Auto { "detected" } else { "explicit" };
            let resolved = (req.device != DeviceRequest::Auto).then(|| req.device.as_str().into());
            return CheckReport {
                schema_version: 1,
                status: Severity::Blocked,
                path: path_str,
                format,
                arch,
                device: DeviceReport {
                    requested: req.device.as_str().into(),
                    resolved,
                    source,
                    driver_version: None,
                    ptx_version: None,
                },
                ctx_tokens: req.ctx_tokens,
                kv_quant: KvQuantReport { requested: kv_requested, resolved: None },
                memory: MemoryReport {
                    weight_bytes: None,
                    kv_bytes: None,
                    scratch_bytes: SCRATCH_BYTES,
                    total_bytes: None,
                    usable_bytes: None,
                    fit: FitStatus::Unknown,
                    mtp_weight_bytes: 0,
                },
                diagnostics: vec![diag],
            };
        }
    };

    assemble_report(req, &inspected, probe)
}

/// Assemble a [`CheckReport`] from already-inspected header facts and an injected device probe.
pub(crate) fn assemble_report<F>(
    req: &CheckRequest,
    model: &InspectedModel,
    probe: F,
) -> CheckReport
where
    F: FnOnce() -> DeviceProbeProps,
{
    let mut dev = resolve_device(req.device, req.exec_mode, probe);
    let mut diagnostics = std::mem::take(&mut dev.diagnostics);

    let weight_bytes = model.inventory.resident_weight_bytes;
    let mtp_weight_bytes = model.inventory.mtp_weight_bytes();
    let aux_bytes = if model.inventory.has_mtp && mtp_weight_bytes > 0 {
        model
            .inline_mtp_aux_override
            .or_else(|| model.inline_mtp_aux.checked_bytes(req.ctx_tokens, req.slots.max(1)))
    } else {
        Some(0)
    };
    let weight_and_scratch =
        aux_bytes.and_then(|aux| weight_bytes.checked_add(SCRATCH_BYTES)?.checked_add(aux));

    let kv_eval = evaluate_kv(
        &model.kv_topology,
        &model.inventory,
        &KvEvalInput {
            requested: req.kv_quant,
            ctx_tokens: req.ctx_tokens,
            slots: req.slots.max(1),
            prefill_chunk: req.prefill_chunk,
            usable_bytes: dev.usable_bytes,
            weight_and_scratch_bytes: weight_and_scratch,
        },
    );

    let (kv_resolved, trunk_kv_bytes, unquant_kv_bytes) = match kv_eval {
        KvEvalOutcome::Computed { resolved_mode, kv_bytes, unquant_kv_bytes } => {
            (Some(resolved_mode), Some(kv_bytes), unquant_kv_bytes)
        }
        KvEvalOutcome::Unavailable { resolved_mode, reason } => {
            diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "W_KV_ESTIMATE_UNAVAILABLE",
                message: reason,
                recommendation: "supply a concrete --ctx-size and --kv-quant on a verified host for full KV sizing".into(),
            });
            (resolved_mode, None, None)
        }
        KvEvalOutcome::Unsupported { reason } => {
            diagnostics.push(Diagnostic {
                severity: Severity::Blocked,
                code: "E_KV_UNSUPPORTED",
                message: reason,
                recommendation: "pass --kv-quant none or a KV quantisation mode supported by this architecture".into(),
            });
            (None, None, None)
        }
    };

    // Reflect verified resident inline MTP cache aux in the KV contribution & fit calculation
    // before deriving `fit`, preserving the v1 total equation `weight + kv + scratch`.
    // Never coerce unavailable/overflowed active MTP aux into `0`.
    let kv_bytes = match (trunk_kv_bytes, aux_bytes) {
        (Some(tkv), Some(aux)) => match tkv.checked_add(aux) {
            Some(sum) => Some(sum),
            None => {
                if !diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE") {
                    diagnostics.push(Diagnostic {
                        severity: Severity::SuboptimalFallback,
                        code: "W_KV_ESTIMATE_UNAVAILABLE",
                        message: "KV cache plus inline MTP auxiliary residency overflowed 64-bit integer range".into(),
                        recommendation: "reduce --ctx-size for valid 64-bit KV residency sizing".into(),
                    });
                }
                None
            }
        },
        (_, None) => {
            if !diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE") {
                diagnostics.push(Diagnostic {
                    severity: Severity::SuboptimalFallback,
                    code: "W_KV_ESTIMATE_UNAVAILABLE",
                    message: "inline MTP auxiliary cache residency could not be verified from checkpoint headers".into(),
                    recommendation: "verify inline MTP indexer/latent geometry or disable MTP (--no-mtp) to confirm full memory fit".into(),
                });
            }
            None
        }
        (None, Some(_)) => None,
    };

    // If a detected host lacks verified usable capacity (e.g. unknown Metal wired limit), note it.
    if dev.report.source == "detected"
        && dev.usable_bytes.is_none()
        && !diagnostics.iter().any(|d| d.code == "E_DEVICE_UNAVAILABLE" || d.code == "W_KV_ESTIMATE_UNAVAILABLE")
    {
        diagnostics.push(Diagnostic {
            severity: Severity::SuboptimalFallback,
            code: "W_KV_ESTIMATE_UNAVAILABLE",
            message: "usable device VRAM/wired limit is unavailable; memory fit cannot be verified".into(),
            recommendation: "verify device memory limit (e.g. iogpu.wired_limit_mb on macOS) to confirm fit".into(),
        });
    }

    let total_bytes = kv_bytes.and_then(|kv| weight_bytes.checked_add(kv)?.checked_add(SCRATCH_BYTES));
    if kv_bytes.is_some()
        && total_bytes.is_none()
        && !diagnostics.iter().any(|d| d.code == "W_KV_ESTIMATE_UNAVAILABLE")
    {
        diagnostics.push(Diagnostic {
            severity: Severity::SuboptimalFallback,
            code: "W_KV_ESTIMATE_UNAVAILABLE",
            message: "total memory estimate overflowed 64-bit integer range".into(),
            recommendation: "reduce --ctx-size for valid 64-bit residency sizing".into(),
        });
    }
    let lower_bound_total =
        trunk_kv_bytes.and_then(|tkv| weight_bytes.checked_add(tkv)?.checked_add(SCRATCH_BYTES));
    let fit = match (total_bytes, lower_bound_total, dev.usable_bytes) {
        (Some(total), _, Some(usable)) if total <= usable => FitStatus::Fits,
        (Some(_), _, Some(_)) => FitStatus::Exceeds,
        (None, Some(lower_bound), Some(usable)) if lower_bound > usable => FitStatus::Exceeds,
        _ => FitStatus::Unknown,
    };

    // Emulation advisories (only when route/target and weight dtypes prove emulation).
    if req.exec_mode == ExecMode::Fast {
        if dev.cuda_caps.is_some_and(|c| c.sm == 90) && model.dtypes.has_fp4_weights {
            diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "E_FP4_EMULATED_ON_SM90",
                message: "FP4 weights require software/emulated dequantisation on sm_90 (native FP4 starts at sm_100/sm_120)".into(),
                recommendation: "use FP8 or Q8_0/Q4_K weights on sm_90, or run on sm_100/sm_120 for native FP4".into(),
            });
        }
        if dev.is_metal && model.dtypes.has_fp8_weights {
            diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "E_FP8_EMULATED_ON_METAL",
                message: "FP8 weights require software dequantisation on Apple Metal".into(),
                recommendation: "prefer native BF16/F16 or GGUF Q4_K/Q8_0 weights on Apple Silicon".into(),
            });
        }
    }

    // Unquantized KV headroom advisory when quantized KV is selected yet `none` also fits cleanly.
    if fit == FitStatus::Fits
        && kv_resolved.as_deref().is_some_and(|m| m != "none")
        && let (Some(unquant_kv), Some(usable), Some(aux)) =
            (unquant_kv_bytes, dev.usable_bytes, aux_bytes)
        && let Some(unquant_total) = unquant_kv
            .checked_add(aux)
            .and_then(|kv| weight_bytes.checked_add(kv))
            .and_then(|s| s.checked_add(SCRATCH_BYTES))
        && unquant_total <= usable
    {
        diagnostics.push(Diagnostic {
            severity: Severity::SuboptimalFallback,
            code: "E_UNQUANT_HEADROOM_AVAILABLE",
            message: format!(
                "unquantised KV cache fits within usable VRAM ({} GiB <= {} GiB)",
                fmt_gib2(unquant_total),
                fmt_gib2(usable)
            ),
            recommendation: "use --kv-quant none for full precision KV cache with available headroom".into(),
        });
    }

    // WDDM spill and §6 inline-MTP `E_DRAFTER_VRAM_SQUEEZE` emission matrix.
    // Keep trunk-only `non_weight = trunk_kv + SCRATCH_BYTES` so `check_vram_squeeze` adds `aux` once.
    let exceed_estimate = total_bytes.or(lower_bound_total);
    if fit == FitStatus::Exceeds
        && let (Some(total), Some(usable), Some(trunk_kv)) =
            (exceed_estimate, dev.usable_bytes, trunk_kv_bytes)
    {
        if dev.backend == BackendKind::CudaWindowsWddm {
            let total_vram = dev.total_vram_bytes.unwrap_or(usable);
            diagnostics.push(Diagnostic {
                severity: Severity::Blocked,
                code: "E_VRAM_WDDM_SPILL",
                message: format!(
                    "estimated {} GiB exceeds Windows WDDM usable VRAM {} GiB ({} GiB total)",
                    fmt_gib2(total),
                    fmt_gib2(usable),
                    fmt_gib2(total_vram),
                ),
                recommendation: "reduce --ctx-size, quantise KV (--kv-quant q8/tq4), or use a smaller quantisation".into(),
            });
        }
        if let (Some(non_weight), Some(aux)) = (trunk_kv.checked_add(SCRATCH_BYTES), aux_bytes)
            && let Some(advice) = check_vram_squeeze(
                &model.inventory,
                non_weight,
                usable,
                aux,
            )
        {
            let target = DrafterTargetKind::from_arch(model.arch.as_deref(), model.has_dsa);
            let severity = match dev.backend {
                BackendKind::CudaWindowsWddm => Some(Severity::SuboptimalFallback),
                BackendKind::CudaLinux | BackendKind::MetalUma => Some(Severity::Blocked),
                BackendKind::Unknown => None,
            };
            if let Some(sev) = severity {
                diagnostics.push(Diagnostic {
                    severity: sev,
                    code: "E_DRAFTER_VRAM_SQUEEZE",
                    message: advice.format_message(target),
                    recommendation: advice.format_recommendation(target),
                });
            }
        }
    }

    if diagnostics.is_empty() {
        diagnostics.push(Diagnostic {
            severity: Severity::SuboptimalFallback,
            code: "W_TARGET_UNVERIFIED",
            message: "execution mode bypassed Fast route verification".into(),
            recommendation: "run in default Fast mode on the target host for full route verification".into(),
        });
    }

    diagnostics.sort_by(|a, b| {
        a.severity
            .cmp(&b.severity)
            .then_with(|| a.code.cmp(b.code))
            .then_with(|| a.message.cmp(&b.message))
    });
    let status = diagnostics
        .first()
        .map_or(Severity::SuboptimalFallback, |d| d.severity);

    CheckReport {
        schema_version: 1,
        status,
        path: req.path.display().to_string(),
        format: Some(model.format),
        arch: model.arch.clone(),
        device: dev.report,
        ctx_tokens: req.ctx_tokens,
        kv_quant: KvQuantReport {
            requested: canonical_kv_quant_name(req.kv_quant).to_string(),
            resolved: kv_resolved,
        },
        memory: MemoryReport {
            weight_bytes: Some(weight_bytes),
            kv_bytes,
            scratch_bytes: SCRATCH_BYTES,
            total_bytes,
            usable_bytes: dev.usable_bytes,
            fit,
            mtp_weight_bytes,
        },
        diagnostics,
    }
}
