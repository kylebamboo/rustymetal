//! Prebuilt-first CUDA Fast artifact resolution, exact-suffix NVRTC acceptance, and Fast cache
//! revalidation.

use super::{CudaFastDiagnostic, FastDenseF16Variant, FastDispatchError};
use metal::cuda::{
    CompiledArtifact, CompiledArtifactKind, CudaFastContextCaps, FastArchTarget, FastCacheLookup,
    FastCompilePlan, FastNvrtcFailure, FastPtxCache, FastPtxCacheKey, FastPtxCacheKeyInput,
    NvrtcSuffixAcceptanceCache, PtxValidationError, suffix_acceptance_witness,
    suffix_acceptance_witness_symbol, validate_fast_ptx, validate_module_image,
};

/// Embedded Fast artifact entry (populated from generated build manifest or injected in tests).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmbeddedFastArtifact {
    pub tier: String,
    pub full_suffix: String,
    pub family_tag: String,
    pub variant: String,
    pub entry_symbol: String,
    pub abi_revision: u32,
    pub compiler_provenance: String,
    pub compiler_version: (i32, i32),
    pub image_kind: String,
    pub sha256_hex: String,
    pub bytes: Vec<u8>,
}

impl EmbeddedFastArtifact {
    /// Load all build-verified embedded Fast suffix entries from `cuda_embed`.
    pub fn from_build_manifest() -> Vec<Self> {
        crate::cuda_embed::EMBEDDED_CUDA_FAST_SUFFIX_DOMAINS
            .iter()
            .map(|e| Self {
                tier: e.tier.to_string(),
                full_suffix: e.full_suffix.to_string(),
                family_tag: e.family_tag.to_string(),
                variant: e.variant.to_string(),
                entry_symbol: e.entry_symbol.to_string(),
                abi_revision: e.abi_revision,
                compiler_provenance: e.compiler_provenance.to_string(),
                compiler_version: e.compiler_version,
                image_kind: e.image_kind.to_string(),
                sha256_hex: e.sha256_hex.to_string(),
                bytes: e.bytes.to_vec(),
            })
            .collect()
    }
}

/// Injectable NVRTC backend trait (real `NvrtcCompiler` on Linux/Windows CUDA, mock in host tests).
pub trait FastCompilerBackend {
    fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure>;
    fn identity(&mut self) -> Option<String>;
    fn compile_ptx(
        &mut self,
        name: &str,
        source: &str,
        args: &[String],
        target: &str,
    ) -> Result<CompiledArtifact, FastNvrtcFailure>;
}

/// Provenance of a resolved and validated Fast binary artifact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastArtifactSource {
    EmbeddedNativeCubin,
    FastDiskCachePtx,
    NvrtcCompiledPtx,
}

/// Validated Fast binary image ready for driver module load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedFastArtifact {
    pub bytes: Vec<u8>,
    pub kind: CompiledArtifactKind,
    pub source: FastArtifactSource,
    pub ptx_version: Option<(u32, u32)>,
    pub digest: String,
}

/// Effective Fast source, tracked headers, and flattened source string for NVRTC compilation.
pub fn effective_fast_source(
    target: FastArchTarget,
) -> (&'static str, Vec<(&'static str, &'static [u8])>, String) {
    let (hdr_name, hdr_src) = crate::cuda_embed::FAST_HEADER_ABI;
    let raw_src = crate::cuda_embed::FAST_SUFFIX_SOURCES
        .iter()
        .find(|&&(s, _)| s == target.sm_target())
        .map(|&(_, src)| src)
        .unwrap_or("");
    let include_line = format!("#include \"{hdr_name}\"");
    let mut flattened = String::with_capacity(hdr_src.len() + raw_src.len() + 64);
    for line in raw_src.lines() {
        if line.trim() == include_line {
            flattened.push_str("#line 1 \"fast_dense_abi.cuh\"\n");
            for hline in hdr_src.lines() {
                if hline.trim() != "#pragma once" {
                    flattened.push_str(hline);
                }
                flattened.push('\n');
            }
        } else {
            flattened.push_str(line);
            flattened.push('\n');
        }
    }
    (raw_src, vec![(hdr_name, hdr_src.as_bytes())], flattened)
}

fn floor_error(target: FastArchTarget, detail: String) -> FastDispatchError {
    if target.is_blackwell() {
        FastDispatchError::Diagnostic(CudaFastDiagnostic::ptx_floor(
            target.sm_target(),
            Some(detail),
        ))
    } else {
        FastDispatchError::Unsupported(format!(
            "CUDA Fast on {} requires driver >= {} and PTX >= {}.{}: {detail}",
            target.sm_target(),
            target.min_driver_version(),
            target.min_ptx_version().0,
            target.min_ptx_version().1
        ))
    }
}

fn check_driver_floor(
    target: FastArchTarget,
    caps: &CudaFastContextCaps,
) -> Result<i32, FastDispatchError> {
    let Some(drv) = caps.driver_version else {
        return Err(floor_error(target, "driver version is unknown".into()));
    };
    if drv < target.min_driver_version() {
        return Err(floor_error(
            target,
            format!("driver {drv} < required {}", target.min_driver_version()),
        ));
    }
    Ok(drv)
}

fn verify_embedded_entry(
    entry: &EmbeddedFastArtifact,
    variant: &FastDenseF16Variant,
    caps: &CudaFastContextCaps,
) -> Result<ResolvedFastArtifact, FastDispatchError> {
    let expected = variant.target.sm_target();
    if entry.tier != "fast_t1" {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &format!("tier:{}", entry.tier),
            expected,
            Some("embedded Fast entry tier must be fast_t1".into()),
        )));
    }
    if entry.full_suffix != expected {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &entry.full_suffix,
            expected,
            Some("embedded suffix mismatch".into()),
        )));
    }
    if entry.family_tag != variant.target.family_tag() {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &format!("family:{}", entry.family_tag),
            expected,
            Some(format!("expected family {}", variant.target.family_tag())),
        )));
    }
    if entry.variant != variant.id || entry.entry_symbol != variant.entry_symbol {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &format!("{}:{}", entry.variant, entry.entry_symbol),
            expected,
            Some("embedded variant or entry symbol mismatch".into()),
        )));
    }
    if entry.abi_revision != variant.abi_revision {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &format!("abi_v{}", entry.abi_revision),
            expected,
            Some(format!("expected ABI revision {}", variant.abi_revision)),
        )));
    }
    if entry.image_kind != "cubin" {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            &format!("kind:{}", entry.image_kind),
            expected,
            Some("suffixed embedded slot requires native cubin image".into()),
        )));
    }
    if entry.compiler_provenance.trim().is_empty() {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            "unknown-provenance",
            expected,
            Some("embedded artifact lacks trusted build compiler provenance".into()),
        )));
    }
    if !variant.target.meets_compiler_floor(entry.compiler_version) {
        return Err(floor_error(
            variant.target,
            format!(
                "embedded build compiler {}.{} below floor",
                entry.compiler_version.0, entry.compiler_version.1
            ),
        ));
    }
    let actual_digest = crate::cuda_embed::digest::sha256_hex(&entry.bytes);
    if actual_digest != entry.sha256_hex {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            "corrupt-digest",
            expected,
            Some(format!("digest mismatch: expected {}, got {actual_digest}", entry.sha256_hex)),
        )));
    }
    if !entry.bytes.starts_with(b"\x7fELF") || validate_module_image(&entry.bytes).is_err() {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            "invalid-cubin",
            expected,
            Some("embedded bytes failed ELF64 CUBIN header validation".into()),
        )));
    }
    // Verified native CUBIN requires driver floor only — zero NVRTC, zero PTX floor, zero JIT cache.
    let _drv = check_driver_floor(variant.target, caps)?;
    Ok(ResolvedFastArtifact {
        bytes: entry.bytes.clone(),
        kind: CompiledArtifactKind::Cubin,
        source: FastArtifactSource::EmbeddedNativeCubin,
        ptx_version: None,
        digest: actual_digest,
    })
}

fn map_ptx_validation_error(
    target: FastArchTarget,
    err: PtxValidationError,
) -> FastDispatchError {
    match err {
        PtxValidationError::TargetMismatch { actual, expected } => {
            FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
                &actual,
                expected,
                Some("emitted PTX .target mismatch".into()),
            ))
        }
        PtxValidationError::VersionBelowFloor { actual, required } => floor_error(
            target,
            format!(
                "emitted PTX {}.{} < required {}.{}",
                actual.0, actual.1, required.0, required.1
            ),
        ),
        PtxValidationError::Malformed(m) | PtxValidationError::AbiMismatch(m) => {
            FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
                "invalid-ptx",
                target.sm_target(),
                Some(m),
            ))
        }
    }
}

/// Optional custom source + tracked header override for Fast JIT cache & compile tests.
#[derive(Copy, Clone, Debug)]
pub struct FastSourceOverride<'a> {
    pub raw_source: &'a [u8],
    pub headers: &'a [(&'a str, &'a [u8])],
    pub flattened: &'a str,
}

/// Resolve a verified Fast binary image for `variant`:
/// 1. Verified embedded native CUBIN first (never calls NVRTC or Fast JIT cache).
/// 2. Otherwise JIT PTX with actual exact-suffix acceptance probe before Fast cache lookup.
#[allow(clippy::too_many_arguments)]
pub fn resolve_fast_artifact<C: FastCompilerBackend>(
    variant: &FastDenseF16Variant,
    caps: &CudaFastContextCaps,
    embedded: &[EmbeddedFastArtifact],
    compiler: &mut C,
    acceptance_cache: &NvrtcSuffixAcceptanceCache,
    fast_cache: Option<&FastPtxCache>,
    custom_source: Option<FastSourceOverride<'_>>,
) -> Result<ResolvedFastArtifact, FastDispatchError> {
    let target = variant.target;

    // 1. Prebuilt manifest lookup (match any entry claiming this suffix or entry symbol).
    let matching: Vec<&EmbeddedFastArtifact> = embedded
        .iter()
        .filter(|e| {
            e.full_suffix == target.sm_target()
                || e.entry_symbol == variant.entry_symbol
                || e.full_suffix == target.sm_target().trim_end_matches('a')
        })
        .collect();
    if matching.len() > 1 {
        return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
            "duplicate-manifest-slot",
            target.sm_target(),
            Some(format!("found {} conflicting embedded entries", matching.len())),
        )));
    }
    if let Some(entry) = matching.first() {
        return verify_embedded_entry(entry, variant, caps);
    }

    // 2. JIT PTX route: check driver floor, compiler floor, and actual suffix acceptance.
    let _drv = check_driver_floor(target, caps)?;
    let compiler_ver = match compiler.version() {
        Ok(v) => v,
        Err(FastNvrtcFailure::Unavailable(msg)) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                target.compute_target(),
                Some(msg),
            )));
        }
        Err(FastNvrtcFailure::UnsupportedTarget { target: t, log, .. }) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                &t,
                Some(log),
            )));
        }
        Err(FastNvrtcFailure::CompileError { code, log }) => {
            return Err(FastDispatchError::CompileError { code, log });
        }
    };
    if !target.meets_compiler_floor(compiler_ver) {
        return Err(floor_error(
            target,
            format!("NVRTC {}.{} below compiler floor", compiler_ver.0, compiler_ver.1),
        ));
    }

    let plan = FastCompilePlan {
        target,
        tier: "fast_t1",
        variant: variant.id,
        entry_symbol: variant.entry_symbol,
        abi_revision: variant.abi_revision,
    };
    let ordered_args = plan.to_nvrtc_args();
    let compiler_id = compiler.identity().unwrap_or_default();

    // Actual exact-suffix acceptance probe BEFORE any Fast disk cache lookup.
    let witness_src = suffix_acceptance_witness(target);
    let witness_sym = suffix_acceptance_witness_symbol(target);
    let witness_res = acceptance_cache.check_or_probe(
        &compiler_id,
        target,
        &ordered_args,
        || {
            let art = compiler.compile_ptx(
                "rx_fast_suffix_probe.cu",
                witness_src,
                &ordered_args,
                target.compute_target(),
            )?;
            match validate_fast_ptx(&art.bytes, target, witness_sym, None) {
                Ok(hdr) => Ok(hdr.version),
                Err(PtxValidationError::TargetMismatch { actual, expected }) => {
                    Err(FastNvrtcFailure::UnsupportedTarget {
                        target: target.compute_target().into(),
                        code: 5,
                        log: format!("witness emitted {actual}, expected {expected}"),
                    })
                }
                Err(PtxValidationError::VersionBelowFloor { actual, required }) => {
                    Err(FastNvrtcFailure::CompileError {
                        code: -222,
                        log: format!(
                            "PTX_FLOOR:{}.{}<{}.{}",
                            actual.0, actual.1, required.0, required.1
                        ),
                    })
                }
                Err(e) => Err(FastNvrtcFailure::UnsupportedTarget {
                    target: target.compute_target().into(),
                    code: 6,
                    log: e.to_string(),
                }),
            }
        },
    );
    match witness_res {
        Ok(_ptx_ver) => {}
        Err(FastNvrtcFailure::Unavailable(m)) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                target.compute_target(),
                Some(m),
            )));
        }
        Err(FastNvrtcFailure::UnsupportedTarget { log, .. }) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                target.compute_target(),
                Some(log),
            )));
        }
        Err(FastNvrtcFailure::CompileError { code: -222, log }) => {
            return Err(floor_error(target, log));
        }
        Err(FastNvrtcFailure::CompileError { code, log }) => {
            return Err(FastDispatchError::CompileError { code, log });
        }
    }

    let (default_raw, default_hdrs, default_flat) = effective_fast_source(target);
    let src_view = match custom_source {
        Some(ov) => ov,
        None => FastSourceOverride {
            raw_source: default_raw.as_bytes(),
            headers: &default_hdrs,
            flattened: &default_flat,
        },
    };

    // Consult persistent Fast cache only when cache is available AND compiler identity is established.
    let cache_key = FastPtxCacheKey::compute(&FastPtxCacheKeyInput {
        effective_source: src_view.raw_source,
        effective_headers: src_view.headers,
        tier: plan.tier,
        variant: plan.variant,
        full_target_suffix: target.sm_target(),
        family: target.family(),
        entry_symbol: plan.entry_symbol,
        abi_revision: plan.abi_revision,
        ordered_flags: &ordered_args,
        compiler_version: compiler_ver,
        compiler_identity: &compiler_id,
        image_kind: CompiledArtifactKind::Ptx,
    });
    let persistent_cache = if compiler_id.is_empty() { None } else { fast_cache };
    if let Some(cache) = persistent_cache {
        match cache.get(&cache_key) {
            Ok(FastCacheLookup::Hit(hit)) => {
                let hdr = validate_fast_ptx(
                    &hit.bytes,
                    target,
                    variant.entry_symbol,
                    Some(variant.param_layout),
                )
                .map_err(|e| map_ptx_validation_error(target, e))?;
                let digest = crate::cuda_embed::digest::sha256_hex(&hit.bytes);
                return Ok(ResolvedFastArtifact {
                    bytes: hit.bytes,
                    kind: CompiledArtifactKind::Ptx,
                    source: FastArtifactSource::FastDiskCachePtx,
                    ptx_version: Some(hdr.version),
                    digest,
                });
            }
            Ok(FastCacheLookup::SemanticMismatch(msg)) => {
                return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::sm_target(
                    "cache-metadata-mismatch",
                    target.sm_target(),
                    Some(msg),
                )));
            }
            Ok(FastCacheLookup::Corrupted(_)) => {
                cache.remove_corrupt(&cache_key);
            }
            Ok(FastCacheLookup::Miss) | Err(_) => {}
        }
    }

    // Compile real source on miss or cache bypass.
    let compiled = match compiler.compile_ptx(
        "fast_dense_f16.cu",
        src_view.flattened,
        &ordered_args,
        target.compute_target(),
    ) {
        Ok(a) => a,
        Err(FastNvrtcFailure::Unavailable(m)) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                target.compute_target(),
                Some(m),
            )));
        }
        Err(FastNvrtcFailure::UnsupportedTarget { log, .. }) => {
            return Err(FastDispatchError::Diagnostic(CudaFastDiagnostic::nvrtc_target(
                target.compute_target(),
                Some(log),
            )));
        }
        Err(FastNvrtcFailure::CompileError { code, log }) => {
            return Err(FastDispatchError::CompileError { code, log });
        }
    };
    let hdr = validate_fast_ptx(
        &compiled.bytes,
        target,
        variant.entry_symbol,
        Some(variant.param_layout),
    )
    .map_err(|e| map_ptx_validation_error(target, e))?;
    if let Some(cache) = persistent_cache {
        let _ = cache.put(&cache_key, &compiled.bytes);
    }
    let digest = crate::cuda_embed::digest::sha256_hex(&compiled.bytes);
    Ok(ResolvedFastArtifact {
        bytes: compiled.bytes,
        kind: CompiledArtifactKind::Ptx,
        source: FastArtifactSource::NvrtcCompiledPtx,
        ptx_version: Some(hdr.version),
        digest,
    })
}
