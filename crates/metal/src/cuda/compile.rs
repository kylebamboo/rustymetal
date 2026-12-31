//! Zero-dependency NVRTC (`libnvrtc.so`) C-ABI definitions, `CompileOptions`, `Library`,
//! `Function`, and `ComputePipeline`.
//!
//! NVRTC status mapping, `NvrtcCompileOptions`, and `CompileOptions` flag generation compile and
//! run under tests on macOS, Linux, and Windows. With `--features cuda`, `NvrtcCompiler`
//! loads NVRTC on demand and reports [`Error::Unsupported`] when absent.

pub mod fast;
pub mod fast_image;
pub mod fast_verify;
pub mod fast_verify_native;

use crate::{Error, LanguageVersion, MathMode, Result};
use core::cell::Cell;
use core::ffi::c_int;

// ---------------------------------------------------------------------------------------
// NVRTC C-ABI types & constants (`nvrtc.h`)

/// NVRTC status code (`nvrtcResult`).
pub type NvrtcResult = c_int;

/// Opaque tag for `nvrtcProgram`.
#[repr(C)]
pub struct NvrtcProgramSt {
    _opaque: [u8; 0],
}

/// Opaque NVRTC program handle (`nvrtcProgram`).
pub type NvrtcProgram = *mut NvrtcProgramSt;

const _: () = assert!(size_of::<NvrtcResult>() == 4);
const _: () = assert!(size_of::<NvrtcProgram>() == size_of::<*mut core::ffi::c_void>());

pub const NVRTC_SUCCESS: NvrtcResult = 0;
pub const NVRTC_ERROR_OUT_OF_MEMORY: NvrtcResult = 1;
pub const NVRTC_ERROR_PROGRAM_CREATION_FAILURE: NvrtcResult = 2;
pub const NVRTC_ERROR_INVALID_INPUT: NvrtcResult = 3;
pub const NVRTC_ERROR_INVALID_PROGRAM: NvrtcResult = 4;
pub const NVRTC_ERROR_INVALID_OPTION: NvrtcResult = 5;
pub const NVRTC_ERROR_COMPILATION: NvrtcResult = 6;
pub const NVRTC_ERROR_BUILTIN_OPERATION_FAILURE: NvrtcResult = 7;
pub const NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION: NvrtcResult = 8;
pub const NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION: NvrtcResult = 9;
pub const NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID: NvrtcResult = 10;
pub const NVRTC_ERROR_INTERNAL_ERROR: NvrtcResult = 11;

/// Human-readable symbol name for an [`NvrtcResult`] status code.
pub const fn nvrtc_error_name(code: NvrtcResult) -> &'static str {
    match code {
        NVRTC_SUCCESS => "NVRTC_SUCCESS",
        NVRTC_ERROR_OUT_OF_MEMORY => "NVRTC_ERROR_OUT_OF_MEMORY",
        NVRTC_ERROR_PROGRAM_CREATION_FAILURE => "NVRTC_ERROR_PROGRAM_CREATION_FAILURE",
        NVRTC_ERROR_INVALID_INPUT => "NVRTC_ERROR_INVALID_INPUT",
        NVRTC_ERROR_INVALID_PROGRAM => "NVRTC_ERROR_INVALID_PROGRAM",
        NVRTC_ERROR_INVALID_OPTION => "NVRTC_ERROR_INVALID_OPTION",
        NVRTC_ERROR_COMPILATION => "NVRTC_ERROR_COMPILATION",
        NVRTC_ERROR_BUILTIN_OPERATION_FAILURE => "NVRTC_ERROR_BUILTIN_OPERATION_FAILURE",
        NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION => {
            "NVRTC_ERROR_NO_NAME_EXPRESSIONS_AFTER_COMPILATION"
        }
        NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION => {
            "NVRTC_ERROR_NO_LOWERED_NAMES_BEFORE_COMPILATION"
        }
        NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => "NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID",
        NVRTC_ERROR_INTERNAL_ERROR => "NVRTC_ERROR_INTERNAL_ERROR",
        _ => "NVRTC_ERROR_OTHER",
    }
}

/// Map an [`NvrtcResult`] to a workspace [`Result`], attaching the compiler log when present.
pub fn check_nvrtc(code: NvrtcResult, op: &'static str, log: Option<String>) -> Result<()> {
    if code == NVRTC_SUCCESS {
        return Ok(());
    }
    let name = nvrtc_error_name(code);
    match code {
        NVRTC_ERROR_COMPILATION => Err(Error::ShaderCompile {
            log: match log {
                Some(l) if !l.trim().is_empty() => l,
                _ => format!("NVRTC {op}: {name} ({code})"),
            },
        }),
        NVRTC_ERROR_OUT_OF_MEMORY => Err(Error::Allocation { bytes: 0 }),
        NVRTC_ERROR_INVALID_INPUT
        | NVRTC_ERROR_INVALID_PROGRAM
        | NVRTC_ERROR_INVALID_OPTION
        | NVRTC_ERROR_NAME_EXPRESSION_NOT_VALID => {
            Err(Error::InvalidArgument(format!("NVRTC {op}: {name} ({code})")))
        }
        _ => Err(Error::Internal(format!("NVRTC {op}: {name} ({code})"))),
    }
}

// ---------------------------------------------------------------------------------------
// Compilation options & output artifact types

/// Output binary kind produced by NVRTC and stored in [`crate::cuda::cache::PtxCache`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CompiledArtifactKind {
    /// Virtual PTX assembly (NUL-terminated text bytes).
    Ptx,
    /// Native SASS CUBIN ELF bytes for a specific `sm_XY`.
    Cubin,
}

impl CompiledArtifactKind {
    pub const fn tag(self) -> u8 {
        match self {
            Self::Ptx => 0,
            Self::Cubin => 1,
        }
    }

    pub const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            0 => Some(Self::Ptx),
            1 => Some(Self::Cubin),
            _ => None,
        }
    }
}

/// Output of an NVRTC compilation (or a disk cache hit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledArtifact {
    pub kind: CompiledArtifactKind,
    pub bytes: Vec<u8>,
    pub log: String,
}

/// Deterministic NVRTC compilation flags mirroring Metal's T2 Exact (`bit_exact`) and T1 Fast
/// (`fast_t1`) compilation modes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NvrtcCompileOptions {
    pub sm_major: u32,
    pub sm_minor: u32,
    /// T2 Exact mode: `--fmad=false --ftz=true --prec-div=true --prec-sqrt=true`.
    pub bit_exact: bool,
    /// T1 Fast mode (ignored whenever `bit_exact` is `true`).
    pub fast_math: bool,
    /// Request native CUBIN (`sm_XY`) instead of PTX (`compute_XY`).
    pub emit_cubin: bool,
    /// Additional deterministic NVRTC CLI options.
    pub extra_flags: Vec<String>,
}

impl NvrtcCompileOptions {
    /// Tier T2 Exact compilation options (`--fmad=false`, `--ftz=true`, `--prec-div=true`,
    /// `--prec-sqrt=true`); runtime 0-ULP tininess-before-rounding parity against
    /// `crates/reference` is verified on NVIDIA hardware in Slice C4.
    pub fn bit_exact(sm_major: u32, sm_minor: u32) -> Self {
        Self {
            sm_major,
            sm_minor,
            bit_exact: true,
            fast_math: false,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }

    /// Tier T1 Fast compilation options (`--fmad=true`, `--use_fast_math`).
    pub fn fast_t1(sm_major: u32, sm_minor: u32) -> Self {
        Self {
            sm_major,
            sm_minor,
            bit_exact: false,
            fast_math: true,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }

    pub const fn artifact_kind(&self) -> CompiledArtifactKind {
        if self.emit_cubin { CompiledArtifactKind::Cubin } else { CompiledArtifactKind::Ptx }
    }

    /// Target architecture string (`sm_XY` when `emit_cubin`, else `compute_XY`).
    pub fn arch_target(&self) -> String {
        let prefix = if self.emit_cubin { "sm" } else { "compute" };
        format!("{prefix}_{}{}", self.sm_major, self.sm_minor)
    }

    /// Deterministic flag vector passed to `nvrtcCompileProgram` and hashed into cache keys.
    pub fn to_args(&self) -> Vec<String> {
        let mut args = Vec::with_capacity(6 + self.extra_flags.len());
        args.push(format!("--gpu-architecture={}", self.arch_target()));
        if self.bit_exact {
            args.push("--fmad=false".into());
            args.push("--ftz=true".into());
            args.push("--prec-div=true".into());
            args.push("--prec-sqrt=true".into());
        } else if self.fast_math {
            args.push("--fmad=true".into());
            args.push("--use_fast_math".into());
        } else {
            args.push("--fmad=false".into());
        }
        args.extend(self.extra_flags.iter().cloned());
        args
    }
}

/// Option C `metal::CompileOptions` translating Metal math presets into [`NvrtcCompileOptions`].
#[derive(Debug)]
pub struct CompileOptions {
    math_mode: Cell<MathMode>,
    precise_fp: Cell<bool>,
    lang_version: Cell<LanguageVersion>,
}

impl CompileOptions {
    pub fn bit_exact() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    pub fn fast_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Fast);
        o.set_precise_fp_functions(false);
        o.set_language_version(LanguageVersion::V3_2);
        Ok(o)
    }

    pub fn metal4_t1() -> Result<Self> {
        let o = Self::new()?;
        o.set_math_mode(MathMode::Safe);
        o.set_precise_fp_functions(true);
        o.set_language_version(LanguageVersion::V4_0);
        Ok(o)
    }

    pub fn new() -> Result<Self> {
        Ok(Self {
            math_mode: Cell::new(MathMode::Fast),
            precise_fp: Cell::new(false),
            lang_version: Cell::new(LanguageVersion::V3_2),
        })
    }

    pub fn set_math_mode(&self, m: MathMode) {
        self.math_mode.set(m);
    }

    pub fn set_precise_fp_functions(&self, precise: bool) {
        self.precise_fp.set(precise);
    }

    pub fn set_language_version(&self, v: LanguageVersion) {
        self.lang_version.set(v);
    }

    pub fn to_nvrtc_options(&self, sm_major: u32, sm_minor: u32) -> NvrtcCompileOptions {
        let exact = self.math_mode.get() == MathMode::Safe && self.precise_fp.get();
        let fast = self.math_mode.get() == MathMode::Fast && !self.precise_fp.get();
        NvrtcCompileOptions {
            sm_major,
            sm_minor,
            bit_exact: exact,
            fast_math: fast,
            emit_cubin: false,
            extra_flags: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------
// Linux/Windows `--features cuda`: dynamic `libnvrtc`, `Library`, `Function`, `ComputePipeline`

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
mod runtime;

#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub(crate) use runtime::ModuleInner;
#[cfg(all(not(target_os = "macos"), feature = "cuda"))]
pub use runtime::{ComputePipeline, Function, Library, NvrtcCompiler};

#[cfg(all(not(target_os = "macos"), feature = "cuda", test))]
pub(crate) use runtime::nvrtc_api_initialized;
