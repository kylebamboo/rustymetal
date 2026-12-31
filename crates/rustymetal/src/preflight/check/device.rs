//! Device resolution and route/floor certification for `preflight::check`.

use super::{
    DeviceReport, DeviceRequest, Diagnostic, Severity, linux_cuda_usable_bytes, wddm_usable_bytes,
};
use crate::ExecMode;
use crate::preflight::BackendKind;
use kernels::metal::host::probe::{
    CudaArchCaps, CudaDriverModel, CudaFloorStatus, CudaProbeProps, DeviceProbeProps,
    MetalProbeProps,
};

pub(crate) struct ResolvedDeviceState {
    pub(crate) report: DeviceReport,
    pub(crate) backend: BackendKind,
    pub(crate) total_vram_bytes: Option<u64>,
    pub(crate) usable_bytes: Option<u64>,
    pub(crate) cuda_caps: Option<CudaArchCaps>,
    pub(crate) is_metal: bool,
    pub(crate) diagnostics: Vec<Diagnostic>,
}

pub(crate) fn resolve_device(
    req: DeviceRequest,
    exec_mode: ExecMode,
    probe: impl FnOnce() -> DeviceProbeProps,
) -> ResolvedDeviceState {
    let requested = req.as_str().to_string();
    match req {
        DeviceRequest::ExplicitMetal => ResolvedDeviceState {
            report: DeviceReport {
                requested,
                resolved: Some("metal".into()),
                source: "explicit",
                driver_version: None,
                ptx_version: None,
            },
            backend: BackendKind::Unknown,
            total_vram_bytes: None,
            usable_bytes: None,
            cuda_caps: None,
            is_metal: true,
            diagnostics: vec![Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "W_TARGET_UNVERIFIED",
                message: "explicit target \"metal\" skips host GPU discovery; capacity and runtime capabilities are unverified".into(),
                recommendation: "pass --device auto on the target host to verify hardware capabilities and VRAM budget".into(),
            }],
        },
        DeviceRequest::ExplicitSm90 | DeviceRequest::ExplicitSm100 | DeviceRequest::ExplicitSm120 => {
            let label = req.as_str();
            let caps = CudaArchCaps::from_target_name(label);
            ResolvedDeviceState {
                report: DeviceReport {
                    requested,
                    resolved: Some(label.into()),
                    source: "explicit",
                    driver_version: None,
                    ptx_version: None,
                },
                backend: BackendKind::Unknown,
                total_vram_bytes: None,
                usable_bytes: None,
                cuda_caps: caps,
                is_metal: false,
                diagnostics: vec![Diagnostic {
                    severity: Severity::SuboptimalFallback,
                    code: "W_TARGET_UNVERIFIED",
                    message: format!("explicit target \"{label}\" skips GPU discovery; driver, PTX, and VRAM capacity are unverified"),
                    recommendation: "pass --device auto on the target host to verify driver, PTX floor, and VRAM budget".into(),
                }],
            }
        }
        DeviceRequest::Auto => match probe() {
            DeviceProbeProps::Unavailable => ResolvedDeviceState {
                report: DeviceReport {
                    requested,
                    resolved: None,
                    source: "detected",
                    driver_version: None,
                    ptx_version: None,
                },
                backend: BackendKind::Unknown,
                total_vram_bytes: None,
                usable_bytes: None,
                cuda_caps: None,
                is_metal: false,
                diagnostics: vec![Diagnostic {
                    severity: Severity::Blocked,
                    code: "E_DEVICE_UNAVAILABLE",
                    message: "no supported GPU device detected during context-free hardware discovery".into(),
                    recommendation: "verify GPU driver installation or pass an explicit --device target for offline inspection".into(),
                }],
            },
            DeviceProbeProps::Metal(m) => resolve_detected_metal(requested, exec_mode, m),
            DeviceProbeProps::Cuda(c) => resolve_detected_cuda(requested, exec_mode, c),
        },
    }
}

fn resolve_detected_metal(
    requested: String,
    exec_mode: ExecMode,
    m: MetalProbeProps,
) -> ResolvedDeviceState {
    let usable_bytes = m.effective_wired_limit();
    let mut diagnostics = Vec::new();
    if exec_mode == ExecMode::Fast {
        if m.apple10 == Some(true) && m.metal4 == Some(true) {
            diagnostics.push(Diagnostic {
                severity: Severity::AutoTuned,
                code: "AUTO_METAL_M5_TENSOR",
                message: "detected Apple10 GPU with Metal 4 tensor unit support".into(),
                recommendation: "ready for Fast Metal 4 tensor dispatch".into(),
            });
        } else if m.apple10 == Some(true) {
            diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "W_TARGET_UNVERIFIED",
                message: "detected Apple10 GPU without verified Metal 4 feature evidence; tensor route is unverified".into(),
                recommendation: "run on macOS with verified Metal 4 runtime support to enable M5 tensor kernels".into(),
            });
        } else if m.apple7_simdgroup == Some(true) && m.apple10 == Some(false) {
            diagnostics.push(Diagnostic {
                severity: Severity::AutoTuned,
                code: "AUTO_METAL_SIMDGROUP",
                message: "detected Apple Silicon GPU with simdgroup_matrix support".into(),
                recommendation: "ready for Fast Metal simdgroup dispatch".into(),
            });
        } else {
            diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "W_TARGET_UNVERIFIED",
                message: "detected Apple GPU accelerator without verified Metal GPU family evidence".into(),
                recommendation: "verify Metal GPU family support on target host".into(),
            });
        }
    }
    ResolvedDeviceState {
        report: DeviceReport {
            requested,
            resolved: Some("metal".into()),
            source: "detected",
            driver_version: None,
            ptx_version: None,
        },
        backend: BackendKind::MetalUma,
        total_vram_bytes: m.physical_memory_bytes,
        usable_bytes,
        cuda_caps: None,
        is_metal: true,
        diagnostics,
    }
}

fn resolve_detected_cuda(
    requested: String,
    exec_mode: ExecMode,
    c: CudaProbeProps,
) -> ResolvedDeviceState {
    let caps = c.arch_caps();
    let resolved = caps.map(CudaArchCaps::sm_label);
    let (backend, usable_bytes) = match c.driver_model {
        CudaDriverModel::WindowsWddm => (
            BackendKind::CudaWindowsWddm,
            c.total_mem_bytes.map(wddm_usable_bytes),
        ),
        CudaDriverModel::Linux => (
            BackendKind::CudaLinux,
            c.total_mem_bytes.map(linux_cuda_usable_bytes),
        ),
        CudaDriverModel::WindowsTcc | CudaDriverModel::Unknown => (BackendKind::Unknown, None),
    };
    let mut diagnostics = Vec::new();
    if exec_mode == ExecMode::Fast {
        match caps {
            None => diagnostics.push(Diagnostic {
                severity: Severity::SuboptimalFallback,
                code: "W_TARGET_UNVERIFIED",
                message: "detected CUDA device has unknown or unsupported compute capability metadata".into(),
                recommendation: "verify CUDA driver/device compute capability or select a supported GPU".into(),
            }),
            Some(row) => match c.route_kind {
                None => diagnostics.push(Diagnostic {
                    severity: Severity::SuboptimalFallback,
                    code: "W_TARGET_UNVERIFIED",
                    message: format!(
                        "detected {} lacks verified CUDA launch route evidence (embedded native image vs JIT PTX)",
                        row.sm_label()
                    ),
                    recommendation: "provide verified embedded native binary or complete CUDA/PTX toolchain evidence".into(),
                }),
                Some(route) => match row.check_fast_floor(
                    route,
                    c.driver_version,
                    c.ptx_version,
                    c.effective_target_verified,
                ) {
                    CudaFloorStatus::BelowFloor { .. } => diagnostics.push(Diagnostic {
                        severity: Severity::Blocked,
                        code: "E_CUDA_PTX_FLOOR",
                        message: row.floor_error_message(),
                        recommendation: format!(
                            "upgrade the NVIDIA driver to >={} (and CUDA toolkit/PTX >= {}.{} for JIT routes)",
                            row.min_driver_version,
                            row.min_ptx_version.0,
                            row.min_ptx_version.1
                        ),
                    }),
                    CudaFloorStatus::Eligible => diagnostics.push(Diagnostic {
                        severity: Severity::AutoTuned,
                        code: row.auto_route_code(),
                        message: format!("detected {} eligible for {} Fast dispatch", row.sm_label(), row.auto_route_code()),
                        recommendation: "ready for Fast CUDA dispatch".into(),
                    }),
                    CudaFloorStatus::Unverified => diagnostics.push(Diagnostic {
                        severity: Severity::SuboptimalFallback,
                        code: "W_TARGET_UNVERIFIED",
                        message: format!(
                            "detected {} lacks verified driver/PTX/target evidence for Fast route certification",
                            row.sm_label()
                        ),
                        recommendation: "provide verified embedded native binary or complete CUDA/PTX toolchain evidence".into(),
                    }),
                },
            },
        }
    }
    ResolvedDeviceState {
        report: DeviceReport {
            requested,
            resolved,
            source: "detected",
            driver_version: c.driver_version,
            ptx_version: c.ptx_version.map(|(maj, min)| format!("{maj}.{min}")),
        },
        backend,
        total_vram_bytes: c.total_mem_bytes,
        usable_bytes,
        cuda_caps: caps,
        is_metal: false,
        diagnostics,
    }
}
