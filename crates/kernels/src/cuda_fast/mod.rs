//! Architecture-suffixed CUDA Fast (`ExecMode::Fast`, Tier T1) registry, artifact resolution,
//! pinned diagnostics, and checked bind/launch orchestration.
//!
//! Strictly isolated behind the `ExecMode::Exact` firewall: [`dispatch_mode_guarded`] branches on
//! `is_exact` BEFORE consulting Fast capabilities, the Fast registry, embedded Fast manifests, or
//! the isolated Fast PTX disk cache.

pub mod artifact;
pub mod launch;
pub mod registry;

use metal::cuda::FastArchTarget;

pub use artifact::{
    EmbeddedFastArtifact, FastArtifactSource, FastCompilerBackend, ResolvedFastArtifact,
    effective_fast_source, resolve_fast_artifact,
};
pub use launch::{
    CheckedBindSpec, CheckedFastPlan, FastBindFailure, FastModuleBinder, map_module_load_error,
    prepare_and_bind_fast,
};
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub use launch::{LiveCudaFastBinder, LiveNvrtcBackend};
pub use registry::{
    FAST_DENSE_F16_ABI_REV, FAST_DENSE_F16_PARAM_SIZES, FastDenseF16Params, FastDenseF16Request,
    FastDenseF16Variant, FastDtype, FastRegistry, LaunchGeometry, PortableFastEntry,
    SelectionOutcome,
};

/// Stable diagnostic code for CUDA Fast target selection, floor checks, and checked bind.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CudaFastDiagCode {
    ECudaPtxFloor,
    ECudaSmTarget,
    ECudaNvrtcTarget,
    SuboptimalFallback,
    AutoSm90Wgmma,
    AutoSm100Tcgen05,
    AutoSm120MmaSync,
}

/// Typed CUDA Fast diagnostic keeping the pinned stable line separate from native driver/compiler details.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaFastDiagnostic {
    pub code: CudaFastDiagCode,
    pub message: String,
    pub detail: Option<String>,
}

impl CudaFastDiagnostic {
    /// Pinned Blackwell floor diagnostic (`sm` is the real `sm_100a` / `sm_120a` spelling).
    pub fn ptx_floor(sm: &str, detail: Option<String>) -> Self {
        Self {
            code: CudaFastDiagCode::ECudaPtxFloor,
            message: format!(
                "E_CUDA_PTX_FLOOR: CUDA Fast on {sm} requires CUDA 12.8 or newer and PTX 8.7 or newer for JIT"
            ),
            detail,
        }
    }

    /// Pinned artifact/target mismatch diagnostic.
    pub fn sm_target(actual: &str, expected: &str, detail: Option<String>) -> Self {
        Self {
            code: CudaFastDiagCode::ECudaSmTarget,
            message: format!(
                "E_CUDA_SM_TARGET: CUDA Fast artifact target {actual} does not match {expected}"
            ),
            detail,
        }
    }

    /// Pinned NVRTC target-refusal diagnostic (`target` is the concrete NVRTC target e.g. `compute_120a`).
    pub fn nvrtc_target(target: &str, detail: Option<String>) -> Self {
        Self {
            code: CudaFastDiagCode::ECudaNvrtcTarget,
            message: format!("E_CUDA_NVRTC_TARGET: installed NVRTC cannot compile {target}"),
            detail,
        }
    }

    /// Pinned lawful fallback diagnostic (emitted ONLY when a registered portable Fast variant binds).
    pub fn suboptimal_fallback(detail: Option<String>) -> Self {
        Self {
            code: CudaFastDiagCode::SuboptimalFallback,
            message: "SUBOPTIMAL_FALLBACK: CUDA Fast shape or device is outside the specialized kernel contract"
                .into(),
            detail,
        }
    }

    /// Pinned `AUTO_*` diagnostic emitted strictly after checked bind succeeds.
    pub fn auto_bound(target: FastArchTarget) -> Self {
        let code = match target {
            FastArchTarget::Sm90a => CudaFastDiagCode::AutoSm90Wgmma,
            FastArchTarget::Sm100a => CudaFastDiagCode::AutoSm100Tcgen05,
            FastArchTarget::Sm120a => CudaFastDiagCode::AutoSm120MmaSync,
        };
        Self { code, message: target.auto_code().into(), detail: None }
    }

    /// Stable pinned diagnostic line without native detail suffix.
    pub fn stable_line(&self) -> &str {
        &self.message
    }
}

/// Outcome of a failed CUDA Fast dispatch or artifact verification step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastDispatchError {
    /// Pinned Fast diagnostic refusal (`E_CUDA_PTX_FLOOR`, `E_CUDA_SM_TARGET`, `E_CUDA_NVRTC_TARGET`).
    Diagnostic(CudaFastDiagnostic),
    /// Unsupported request, missing portable entry, cluster/multicast refusal, or Hopper floor.
    Unsupported(String),
    /// Unrelated NVRTC source compilation error after suffix acceptance succeeded.
    CompileError { code: i32, log: String },
    /// Checked bind refusal (inactive encoder, cross-context, missing reflection, resource limit).
    BindFailed(FastBindFailure),
    /// Raw driver or I/O error preserved outside the pinned Fast codes.
    Driver(metal::Error),
}

impl core::fmt::Display for FastDispatchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Diagnostic(d) => write!(f, "{}", d.message),
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::CompileError { code, log } => write!(f, "NVRTC compile error ({code}): {log}"),
            Self::BindFailed(b) => write!(f, "checked Fast bind failed: {b:?}"),
            Self::Driver(e) => write!(f, "{e}"),
        }
    }
}

/// Result of top-level mode routing preserving the strict `ExecMode::Exact` firewall.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModeRouteDecision<T> {
    /// `ExecMode::Exact` bypassed every Fast cap, registry, manifest, and cache lookup.
    ExactC4,
    /// `ExecMode::Fast` completed routing and checked binding.
    Fast(T),
}

/// Strict `ExecMode::Exact` firewall: branches on `is_exact` BEFORE invoking any Fast provider.
pub fn dispatch_mode_guarded<T>(
    is_exact: bool,
    fast_route: impl FnOnce() -> Result<T, FastDispatchError>,
) -> Result<ModeRouteDecision<T>, FastDispatchError> {
    if is_exact {
        return Ok(ModeRouteDecision::ExactC4);
    }
    fast_route().map(ModeRouteDecision::Fast)
}

/// Snapshot of real C4/C6 Exact compile identity for Exact firewall invariance tests.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExactC4IdentitySnapshot {
    pub nvrtc_args: Vec<String>,
    pub exact_nvcc_args: Vec<String>,
    pub exact_manifest_flags: String,
    pub exact_cache_key_hex: String,
    pub matmul_source_sha256: String,
}

/// Capture real C4/C6 Exact NVRTC flags, `nvcc` flags, `PtxCacheKey`, and `matmul.cu` digest.
pub fn exact_c4_identity_snapshot(sm_major: u32, sm_minor: u32) -> ExactC4IdentitySnapshot {
    let mut opts = metal::cuda::NvrtcCompileOptions::bit_exact(sm_major, sm_minor);
    opts.extra_flags
        .extend(["--std=c++17".into(), "-DRX_CUDA_EXACT=1".into()]);
    let nvrtc_args = opts.to_args();
    let matmul_cu = include_str!("../cuda/matmul.cu");
    let matmul_cuh = include_str!("../cuda/matmul.cuh");
    let prelude_cuh = include_str!("../cuda/prelude.cuh");
    let combined = format!("{prelude_cuh}\n{matmul_cuh}\n{matmul_cu}");
    let matmul_source_sha256 = crate::cuda_embed::digest::sha256_hex(combined.as_bytes());
    let key = metal::cuda::PtxCacheKey::compute(
        &combined,
        &nvrtc_args,
        &opts.arch_target(),
        (12, 8),
        opts.artifact_kind(),
    );
    let exact_nvcc_args: Vec<String> = vec![
        "--fatbin".into(),
        "-std=c++17".into(),
        "--compress-mode=size".into(),
        "--fmad=false".into(),
        "--ftz=true".into(),
        "--prec-div=true".into(),
        "--prec-sqrt=true".into(),
        "-DRX_CUDA_EXACT=1".into(),
        "-gencode".into(),
        "arch=compute_80,code=compute_80".into(),
        "-gencode".into(),
        "arch=compute_80,code=sm_80".into(),
        "-gencode".into(),
        "arch=compute_86,code=sm_86".into(),
        "-gencode".into(),
        "arch=compute_89,code=sm_89".into(),
        "-gencode".into(),
        "arch=compute_90,code=sm_90".into(),
        "-gencode".into(),
        "arch=compute_120,code=sm_120".into(),
    ];
    ExactC4IdentitySnapshot {
        nvrtc_args,
        exact_manifest_flags: exact_nvcc_args.join(" "),
        exact_nvcc_args,
        exact_cache_key_hex: key.digest_hex(),
        matmul_source_sha256,
    }
}
