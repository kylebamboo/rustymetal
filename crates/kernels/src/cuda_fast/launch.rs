//! Checked CUDA Fast module load classification, checked pipeline bind, and post-bind `AUTO_*`
//! emission.

use super::{
    CudaFastDiagnostic, EmbeddedFastArtifact, FastArtifactSource, FastCompilerBackend,
    FastDenseF16Request, FastDispatchError, FastRegistry, LaunchGeometry, SelectionOutcome,
    resolve_fast_artifact,
};
use metal::MTLSize;
use metal::cuda::{
    CompiledArtifactKind, CudaFastContextCaps, CudaModuleLoadError, CudaModuleLoadErrorKind,
    FastArchTarget, FastPtxCache, NvrtcSuffixAcceptanceCache,
};

/// Exact bind requirements checked before emitting `AUTO_*` or `SUBOPTIMAL_FALLBACK`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckedBindSpec<'a> {
    pub entry_symbol: &'a str,
    pub expected_param_layout: &'a [(usize, usize)],
    pub grid: MTLSize,
    pub block: MTLSize,
    pub dynamic_smem: usize,
    pub context_id: u64,
}

/// Typed checked-bind failure reasons (all emit zero `AUTO_*` / zero `SUBOPTIMAL_FALLBACK`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastBindFailure {
    EncoderInactive,
    CrossContext { expected: u64, actual: u64 },
    MissingParamReflection,
    FunctionNotFound(String),
    ParamLayoutMismatch { expected: Vec<(usize, usize)>, got: Vec<(usize, usize)> },
    ResourceExceeded(String),
    Driver(metal::Error),
}

/// Injectable driver module-load & checked-bind trait.
pub trait FastModuleBinder {
    type Module;
    type Bound;

    /// Retained CUDA context identifier owning this binder (verified against `caps.context_id`
    /// BEFORE selection, artifact resolution, driver load, or pipeline bind).
    fn context_id(&self) -> u64;

    fn load_module_fast(
        &mut self,
        image: &[u8],
        kind: CompiledArtifactKind,
    ) -> Result<Self::Module, CudaModuleLoadError>;

    fn bind_checked(
        &mut self,
        module: &Self::Module,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure>;

    /// Bind an independently registered portable Fast variant (never calls specialized artifacts).
    fn bind_portable(
        &mut self,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure>;
}

/// Bound CUDA Fast plan whose `diagnostic` is emitted strictly AFTER checked bind succeeds.
#[derive(Clone, Debug)]
pub struct CheckedFastPlan<B> {
    pub bound: B,
    pub diagnostic: CudaFastDiagnostic,
    pub artifact_source: Option<FastArtifactSource>,
    pub artifact_digest: Option<String>,
    pub geometry: LaunchGeometry,
}

/// Map a raw classified `cuModuleLoadDataEx` failure into pinned Fast diagnostics or legacy errors.
pub fn map_module_load_error(
    target: FastArchTarget,
    err: CudaModuleLoadError,
) -> FastDispatchError {
    let detail = if err.log.is_empty() {
        format!("CUresult({})", err.code)
    } else {
        format!("CUresult({}): {}", err.code, err.log)
    };
    match err.kind {
        CudaModuleLoadErrorKind::UnsupportedPtxVersion => {
            if target.is_blackwell() {
                FastDispatchError::Diagnostic(CudaFastDiagnostic::ptx_floor(
                    target.sm_target(),
                    Some(detail),
                ))
            } else {
                FastDispatchError::Driver(err.into_legacy_error())
            }
        }
        CudaModuleLoadErrorKind::NoBinaryForGpu => {
            FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
                "driver-rejected(no-binary-for-gpu)",
                target.sm_target(),
                Some(detail),
            ))
        }
        CudaModuleLoadErrorKind::Other => FastDispatchError::Driver(err.into_legacy_error()),
    }
}

/// End-to-end checked CUDA Fast selection, artifact resolution, driver load, and checked bind.
///
/// Guarantees:
/// - `AUTO_SM90_WGMMA`, `AUTO_SM100_TCGEN05`, `AUTO_SM120_MMA_SYNC` are emitted ONCE and ONLY
///   after `binder.bind_checked` returns `Ok`.
/// - `SUBOPTIMAL_FALLBACK` is emitted ONLY when an independently registered portable Fast entry is
///   eligible AND `binder.bind_portable` returns `Ok`.
#[allow(clippy::too_many_arguments)]
pub fn prepare_and_bind_fast<C, B>(
    registry: &FastRegistry,
    caps: &CudaFastContextCaps,
    req: &FastDenseF16Request,
    embedded: &[EmbeddedFastArtifact],
    compiler: &mut C,
    acceptance_cache: &NvrtcSuffixAcceptanceCache,
    fast_cache: Option<&FastPtxCache>,
    binder: &mut B,
) -> Result<CheckedFastPlan<B::Bound>, FastDispatchError>
where
    C: FastCompilerBackend,
    B: FastModuleBinder,
{
    let binder_ctx = binder.context_id();
    if binder_ctx != caps.context_id {
        return Err(FastDispatchError::BindFailed(FastBindFailure::CrossContext {
            expected: binder_ctx,
            actual: caps.context_id,
        }));
    }
    match registry.select(caps, req)? {
        SelectionOutcome::Specialized { variant, geometry } => {
            let resolved = resolve_fast_artifact(
                &variant,
                caps,
                embedded,
                compiler,
                acceptance_cache,
                fast_cache,
                None,
            )?;
            let module = binder
                .load_module_fast(&resolved.bytes, resolved.kind)
                .map_err(|e| map_module_load_error(variant.target, e))?;
            let spec = CheckedBindSpec {
                entry_symbol: variant.entry_symbol,
                expected_param_layout: variant.param_layout,
                grid: geometry.grid,
                block: geometry.block,
                dynamic_smem: geometry.dynamic_smem,
                context_id: caps.context_id,
            };
            let bound = binder
                .bind_checked(&module, &spec)
                .map_err(FastDispatchError::BindFailed)?;
            Ok(CheckedFastPlan {
                bound,
                diagnostic: CudaFastDiagnostic::auto_bound(variant.target),
                artifact_source: Some(resolved.source),
                artifact_digest: Some(resolved.digest),
                geometry,
            })
        }
        SelectionOutcome::PortableFallback { entry, geometry, reason } => {
            let spec = CheckedBindSpec {
                entry_symbol: entry.entry_symbol,
                expected_param_layout: entry.param_layout,
                grid: geometry.grid,
                block: geometry.block,
                dynamic_smem: geometry.dynamic_smem,
                context_id: caps.context_id,
            };
            let bound = binder
                .bind_portable(&spec)
                .map_err(FastDispatchError::BindFailed)?;
            Ok(CheckedFastPlan {
                bound,
                diagnostic: CudaFastDiagnostic::suboptimal_fallback(Some(reason)),
                artifact_source: None,
                artifact_digest: None,
                geometry,
            })
        }
    }
}

/// Live NVRTC compiler backend for Linux/Windows CUDA builds.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub struct LiveNvrtcBackend {
    compiler: Option<metal::cuda::NvrtcCompiler>,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl Default for LiveNvrtcBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl LiveNvrtcBackend {
    pub fn new() -> Self {
        Self { compiler: None }
    }

    fn ensure_loaded(&mut self) -> Result<&metal::cuda::NvrtcCompiler, metal::cuda::FastNvrtcFailure> {
        if self.compiler.is_none() {
            let c = metal::cuda::NvrtcCompiler::load()
                .map_err(|e| metal::cuda::FastNvrtcFailure::Unavailable(e.to_string()))?;
            self.compiler = Some(c);
        }
        self.compiler
            .as_ref()
            .ok_or_else(|| metal::cuda::FastNvrtcFailure::Unavailable("NVRTC unavailable".into()))
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl FastCompilerBackend for LiveNvrtcBackend {
    fn version(&mut self) -> Result<(i32, i32), metal::cuda::FastNvrtcFailure> {
        self.ensure_loaded()?
            .version()
            .map_err(|e| metal::cuda::FastNvrtcFailure::Unavailable(e.to_string()))
    }

    fn identity(&mut self) -> Option<String> {
        self.ensure_loaded().ok()?.identity().map(str::to_string)
    }

    fn compile_ptx(
        &mut self,
        name: &str,
        source: &str,
        args: &[String],
        target: &str,
    ) -> Result<metal::cuda::CompiledArtifact, metal::cuda::FastNvrtcFailure> {
        self.ensure_loaded()?.compile_fast_ptx(name, source, args, target)
    }
}

/// Live CUDA `Device` + `ComputeEncoder` checked Fast binder on Linux/Windows CUDA builds.
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub struct LiveCudaFastBinder<'a> {
    pub device: &'a metal::Device,
    pub encoder: &'a metal::ComputeEncoder,
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
impl FastModuleBinder for LiveCudaFastBinder<'_> {
    type Module = metal::Library;
    type Bound = metal::cuda::FastCheckedBind;

    fn context_id(&self) -> u64 {
        self.device.context_id()
    }

    fn load_module_fast(
        &mut self,
        image: &[u8],
        _kind: CompiledArtifactKind,
    ) -> Result<Self::Module, CudaModuleLoadError> {
        self.device.load_module_bytes_classified(image)
    }

    fn bind_checked(
        &mut self,
        module: &Self::Module,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure> {
        let actual_ctx = self.device.context_id();
        if actual_ctx != spec.context_id {
            return Err(FastBindFailure::CrossContext {
                expected: actual_ctx,
                actual: spec.context_id,
            });
        }
        let func = module.function(spec.entry_symbol).map_err(|e| match e {
            metal::Error::FunctionNotFound(n) => FastBindFailure::FunctionNotFound(n),
            other => FastBindFailure::Driver(other),
        })?;
        let pipe = self
            .device
            .new_compute_pipeline(&func)
            .map_err(FastBindFailure::Driver)?;
        let reflected = pipe.param_layout().map(|s| s.to_vec());
        self.encoder
            .try_bind_fast_pipeline(
                &pipe,
                spec.expected_param_layout,
                spec.grid,
                spec.block,
                spec.dynamic_smem,
            )
            .map_err(|e| match e {
                metal::Error::InvalidArgument(m) if m.contains("inactive") => {
                    FastBindFailure::EncoderInactive
                }
                metal::Error::InvalidArgument(m) if m.contains("different CUDA context") => {
                    FastBindFailure::CrossContext { expected: actual_ctx, actual: spec.context_id }
                }
                metal::Error::InvalidArgument(m) if m.contains("parameter layout mismatch") => {
                    FastBindFailure::ParamLayoutMismatch {
                        expected: spec.expected_param_layout.to_vec(),
                        got: reflected.unwrap_or_default(),
                    }
                }
                metal::Error::Unsupported(m) if m.contains("cuFuncGetParamInfo") => {
                    FastBindFailure::MissingParamReflection
                }
                metal::Error::Unsupported(m)
                    if m.contains("shared memory")
                        || m.contains("exceeds")
                        || m.contains("limit") =>
                {
                    FastBindFailure::ResourceExceeded(m)
                }
                other => FastBindFailure::Driver(other),
            })
    }

    fn bind_portable(
        &mut self,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure> {
        let actual_ctx = self.device.context_id();
        if actual_ctx != spec.context_id {
            return Err(FastBindFailure::CrossContext {
                expected: actual_ctx,
                actual: spec.context_id,
            });
        }
        Err(FastBindFailure::FunctionNotFound(spec.entry_symbol.to_string()))
    }
}
