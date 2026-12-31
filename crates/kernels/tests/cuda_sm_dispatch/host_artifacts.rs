//! Host-only embedded manifest, NVRTC suffix acceptance, PTX validation, Fast cache isolation,
//! raw driver load classification, and checked bind falsifiers for `cuda_sm_dispatch`.

use super::fixtures::{MockBinder, MockCompiler, caps_for, synthetic_ptx, valid_embedded};
use kernels::cuda_fast::{
    CudaFastDiagCode, CudaFastDiagnostic, EmbeddedFastArtifact, FAST_DENSE_F16_ABI_REV,
    FAST_DENSE_F16_PARAM_LAYOUT, FAST_DENSE_F16_PARAM_SIZES, FastArtifactSource, FastBindFailure,
    FastDenseF16Request, FastDispatchError, FastRegistry, map_module_load_error,
    prepare_and_bind_fast, resolve_fast_artifact,
};
use kernels::metal::Error as MetalError;
use kernels::metal::cuda::ffi::{
    CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_INVALID_PTX, CUDA_ERROR_NO_BINARY_FOR_GPU,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
};
use kernels::metal::cuda::{
    CompiledArtifactKind, CudaMmaFamily, CudaModuleLoadError, FastArchTarget, FastCacheLookup,
    FastCompilePlan, FastPtxCache, FastPtxCacheKey, FastPtxCacheKeyInput,
    MAX_FAST_CACHE_ENVELOPE_BYTES, MAX_FAST_CACHE_PAYLOAD_BYTES, NativeToolReport,
    NvrtcSuffixAcceptanceCache, PtxCacheKey, PtxValidationError, encode_fast_entry,
    validate_fast_ptx, verify_native_tool_report,
};
use std::fs;
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rmx-s2-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn embedded_manifest_binds_without_nvrtc() {
    let reg = FastRegistry::for_qualification();
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);
    let manifest: Vec<_> = FastArchTarget::ALL.into_iter().map(valid_embedded).collect();

    // All three valid embedded rows bind with NVRTC fail-if-called and zero JIT cache lookups.
    for target in FastArchTarget::ALL {
        let (maj, min) = target.cc();
        let mut comp = MockCompiler::fail_if_called();
        let mut binder = MockBinder::default();
        let plan = prepare_and_bind_fast(
            &reg,
            &caps_for(1, maj, min, Some(12080)),
            &req,
            &manifest,
            &mut comp,
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap();
        assert_eq!(plan.artifact_source, Some(FastArtifactSource::EmbeddedNativeCubin));
        assert_eq!(plan.diagnostic.stable_line(), target.auto_code());
        assert_eq!(binder.load_calls, 1);
        assert_eq!(binder.bind_calls, 1);
    }

    // Mutate every manifest field and assert E_CUDA_SM_TARGET BEFORE driver load (load_calls == 0).
    type ManifestMutator = (&'static str, fn(&mut EmbeddedFastArtifact));
    let mutations: &[ManifestMutator] = &[
        ("tier", |e| e.tier = "exact_t2".into()),
        ("full_suffix_generic", |e| e.full_suffix = "sm_100".into()),
        ("family", |e| e.family_tag = "wgmma".into()),
        ("provenance_empty", |e| e.compiler_provenance.clear()),
        ("image_kind_ptx", |e| e.image_kind = "ptx".into()),
        ("digest_tamper", |e| e.bytes[64] ^= 0xff),
        ("abi_revision", |e| e.abi_revision = 99),
        ("variant", |e| e.variant = "other".into()),
        ("non_elf", |e| {
            e.bytes = b"not-an-elf-cubin".to_vec();
            e.sha256_hex = kernels::cuda_embed::build_support::sha256_hex(&e.bytes);
        }),
    ];
    for &(label, mutate) in mutations {
        let mut bad = valid_embedded(FastArchTarget::Sm100a);
        mutate(&mut bad);
        let mut binder = MockBinder::default();
        let err = prepare_and_bind_fast(
            &reg,
            &caps_for(1, 10, 0, Some(12080)),
            &req,
            &[bad],
            &mut MockCompiler::fail_if_called(),
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap_err();
        assert_eq!(binder.load_calls, 0, "mutation {label} reached driver load");
        assert!(
            matches!(err, FastDispatchError::Diagnostic(ref d) if d.code == CudaFastDiagCode::ECudaSmTarget),
            "mutation {label} expected E_CUDA_SM_TARGET, got {err:?}"
        );
    }

    // Duplicate manifest entries for the same slot fail closed with E_CUDA_SM_TARGET.
    let dup = vec![valid_embedded(FastArchTarget::Sm90a), valid_embedded(FastArchTarget::Sm90a)];
    let mut binder = MockBinder::default();
    let err = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 9, 0, Some(12080)),
        &req,
        &dup,
        &mut MockCompiler::fail_if_called(),
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut binder,
    )
    .unwrap_err();
    assert_eq!(binder.load_calls, 0);
    assert!(matches!(err, FastDispatchError::Diagnostic(ref d) if d.code == CudaFastDiagCode::ECudaSmTarget));

    // Native tool report verification rejects numeric-only arch reports, EXIT-only stubs with
    // second-function opcodes, mismatched `code for`, comment-only arch strings, and cross-target ops.
    for (label, report) in [
        ("numeric_only_arch", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_90",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  HGMMA.64x64x16.F32 R0, R2 ;",
        }),
        ("comment_only_arch", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "// note: sm_90a mentioned in string only",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  HGMMA.64x64x16.F32 R0, R2 ;",
        }),
        ("exit_stub_plus_second_func", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_90a",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  /*0000*/ EXIT ;\nFunction : other_fn\n  /*0000*/ HGMMA.64x64x16.F32 R0, R2 ;",
        }),
        ("code_for_unsuffixed", NativeToolReport {
            target: FastArchTarget::Sm100a,
            entry_symbol: "rx_fast_sm100a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_100a",
            disasm_output: "code for sm_100\nFunction : rx_fast_sm100a_dense_f16_v1\n  /*0000*/ UTCMMA.CTA1.F16 R0, R2 ;",
        }),
        ("cross_target_wgmma_in_120a", NativeToolReport {
            target: FastArchTarget::Sm120a,
            entry_symbol: "rx_fast_sm120a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_120a",
            disasm_output: "code for sm_120a\nFunction : rx_fast_sm120a_dense_f16_v1\n  HMMA.16816 R0, R2 ;\n  WGMMA.MMA R0, R2 ;",
        }),
        ("forbidden_multicast", NativeToolReport {
            target: FastArchTarget::Sm120a,
            entry_symbol: "rx_fast_sm120a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_120a",
            disasm_output: "code for sm_120a\nFunction : rx_fast_sm120a_dense_f16_v1\n  HMMA.16816 R0, R2 ;\n  TMA.MULTICAST R0 ;",
        }),
    ] {
        assert!(verify_native_tool_report(&report).is_err(), "native report falsifier {label} must fail");
    }
}

pub fn nvrtc_suffix_acceptance_and_ptx_header_verification() {
    for target in FastArchTarget::ALL {
        let plan = FastCompilePlan {
            target,
            tier: "fast_t1",
            variant: "dense_f16_v1",
            entry_symbol: FastRegistry::variant_for(target).entry_symbol,
            abi_revision: FAST_DENSE_F16_ABI_REV,
        };
        assert_eq!(
            plan.to_nvrtc_args(),
            vec![
                format!("--gpu-architecture={}", target.compute_target()),
                "--std=c++17".into(),
                "--fmad=true".into(),
                "--use_fast_math".into(),
                "-DRX_CUDA_FAST=1".into(),
                target.family_macro().into(),
            ]
        );
    }

    // CUDA 12.8 NVRTC rejecting compute_120a despite meeting numeric 12.8 floor:
    // no generic retry; exact E_CUDA_NVRTC_TARGET.
    let reg = FastRegistry::for_qualification();
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);
    let mut comp_128 = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc-12.8"));
    comp_128.reject_targets.push("compute_120a".into());
    let mut binder = MockBinder::default();
    let err = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 12, 0, Some(12080)),
        &req,
        &[],
        &mut comp_128,
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut binder,
    )
    .unwrap_err();
    assert_eq!(comp_128.compile_calls.len(), 1, "must not retry generic compute_120");
    assert_eq!(comp_128.compile_calls[0].2, "compute_120a");
    assert_eq!(binder.load_calls, 0);
    assert!(matches!(
        err,
        FastDispatchError::Diagnostic(ref d)
            if d.stable_line() == "E_CUDA_NVRTC_TARGET: installed NVRTC cannot compile compute_120a"
    ));

    // Verified native match takes precedence over rejecting NVRTC.
    let plan = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 12, 0, Some(12080)),
        &req,
        &[valid_embedded(FastArchTarget::Sm120a)],
        &mut MockCompiler::fail_if_called(),
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut binder,
    )
    .unwrap();
    assert_eq!(plan.artifact_source, Some(FastArtifactSource::EmbeddedNativeCubin));

    // Missing NVRTC with no embedded match -> E_CUDA_NVRTC_TARGET.
    let err_missing = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 10, 0, Some(12080)),
        &req,
        &[],
        &mut MockCompiler::unavailable(),
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut binder,
    )
    .unwrap_err();
    assert!(matches!(
        err_missing,
        FastDispatchError::Diagnostic(ref d)
            if d.stable_line() == "E_CUDA_NVRTC_TARGET: installed NVRTC cannot compile compute_100a"
    ));

    // Unrelated source compilation error after suffix acceptance retains CompileError.
    let mut comp_src_err = MockCompiler::accepting((12, 9), (8, 8), Some("nvrtc-12.9"));
    comp_src_err.source_compile_error = Some((6, "error: expected ';' before '}'".into()));
    let err_src = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 12, 0, Some(12080)),
        &req,
        &[],
        &mut comp_src_err,
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut binder,
    )
    .unwrap_err();
    assert!(matches!(err_src, FastDispatchError::CompileError { code: 6, .. }));

    // Strict tokenizing PTX header, entry-body, proxy-fence, and ABI offset falsifiers.
    let bad_ptx_cases: Vec<(&str, FastArchTarget, &str, Vec<u8>)> = vec![
        ("wrong_suffix", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", synthetic_ptx((8, 7), "sm_120", "rx_fast_sm120a_dense_f16_v1", FAST_DENSE_F16_PARAM_SIZES)),
        ("wrong_floor", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", synthetic_ptx((8, 6), "sm_120a", "rx_fast_sm120a_dense_f16_v1", FAST_DENSE_F16_PARAM_SIZES)),
        ("dangling_comma", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a,\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\0".to_vec()),
        ("split_target_comment", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_12/*c*/0a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\0".to_vec()),
        ("quoted_lookalike_entry", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.file 1 \".entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\"\n\0".to_vec()),
        ("ret_stub_plus_second_func", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { ret; }\n.func helper() { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\0".to_vec()),
        ("comment_only_opcode", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { // mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32\n ret; }\0".to_vec()),
        ("wrong_family_wgmma_in_120a", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; wgmma.mma_async.sync.aligned; ret; }\0".to_vec()),
        ("missing_proxy_fence_90a", FastArchTarget::Sm90a, "rx_fast_sm90a_dense_f16_v1", b".version 8.7\n.target sm_90a\n.address_size 64\n.visible .entry rx_fast_sm90a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16; ret; }\0".to_vec()),
        ("fence_after_mma_100a", FastArchTarget::Sm100a, "rx_fast_sm100a_dense_f16_v1", b".version 8.7\n.target sm_100a\n.address_size 64\n.visible .entry rx_fast_sm100a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { tcgen05.mma.cta_group::1.kind::f16; fence.proxy.async.shared::cta; ret; }\0".to_vec()),
        ("same_width_shifted_offset", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 16 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\0".to_vec()),
        ("duplicate_target", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.target sm_120\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; ret; }\0".to_vec()),
        ("missing_nul", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n".to_vec()),
        ("bad_entry", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", synthetic_ptx((8, 7), "sm_120a", "wrong_symbol", FAST_DENSE_F16_PARAM_SIZES)),
        ("bad_abi_width", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", synthetic_ptx((8, 7), "sm_120a", "rx_fast_sm120a_dense_f16_v1", &[8, 8, 8, 32])),
    ];
    for (label, tgt, sym, bytes) in bad_ptx_cases {
        assert!(
            validate_fast_ptx(&bytes, tgt, sym, Some(FAST_DENSE_F16_PARAM_LAYOUT)).is_err(),
            "PTX falsifier {label} must fail validation"
        );
    }
    assert!(matches!(
        validate_fast_ptx(
            &synthetic_ptx((8, 6), "sm_120a", "rx_fast_sm120a_dense_f16_v1", FAST_DENSE_F16_PARAM_SIZES),
            FastArchTarget::Sm120a,
            "rx_fast_sm120a_dense_f16_v1",
            Some(FAST_DENSE_F16_PARAM_LAYOUT),
        ),
        Err(PtxValidationError::VersionBelowFloor { actual: (8, 6), required: (8, 7) })
    ));

    // Witness `ret`-only stub must fail BEFORE memoizing suffix acceptance or touching driver load.
    let mut comp_stub_probe = MockCompiler::accepting((12, 9), (8, 8), Some("nvrtc-stub"));
    comp_stub_probe.override_probe_ptx = Some(
        b".version 8.8\n.target sm_120a\n.address_size 64\n.visible .entry rx_probe_sm120a_mma_sync(.param .u64 p0) { ret; }\0"
            .to_vec(),
    );
    let mut stub_binder = MockBinder::default();
    let err_stub = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 12, 0, Some(12080)),
        &req,
        &[],
        &mut comp_stub_probe,
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut stub_binder,
    )
    .unwrap_err();
    assert_eq!(stub_binder.load_calls, 0);
    assert!(matches!(err_stub, FastDispatchError::Diagnostic(ref d) if d.code == CudaFastDiagCode::ECudaNvrtcTarget));
}

pub fn fast_cache_isolates_and_revalidates_every_input() {
    let base_flags = vec![
        "--gpu-architecture=compute_100a".to_string(),
        "--std=c++17".into(),
        "-DRX_CUDA_FAST=1".into(),
    ];
    let reordered_flags = vec![
        "--gpu-architecture=compute_100a".to_string(),
        "-DRX_CUDA_FAST=1".into(),
        "--std=c++17".into(),
    ];
    let make_key = |src: &[u8],
                    hdrs: &[(&str, &[u8])],
                    tier: &str,
                    variant: &str,
                    suffix: &str,
                    fam: CudaMmaFamily,
                    entry: &str,
                    abi: u32,
                    flags: &[String],
                    cver: (i32, i32),
                    cid: &str,
                    kind: CompiledArtifactKind| {
        FastPtxCacheKey::compute(&FastPtxCacheKeyInput {
            effective_source: src,
            effective_headers: hdrs,
            tier,
            variant,
            full_target_suffix: suffix,
            family: fam,
            entry_symbol: entry,
            abi_revision: abi,
            ordered_flags: flags,
            compiler_version: cver,
            compiler_identity: cid,
            image_kind: kind,
        })
    };
    let h0 = [("fast_dense_abi.cuh", b"hdr-v1".as_slice())];
    let fam_100 = CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 };
    let k0 = make_key(
        b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100,
        "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1",
        CompiledArtifactKind::Ptx,
    );

    let mutants = [
        ("source", make_key(b"src-v2", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("header_bytes", make_key(b"src-v1", &[("fast_dense_abi.cuh", b"hdr-v2")], "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("header_name", make_key(b"src-v1", &[("other.cuh", b"hdr-v1")], "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("tier", make_key(b"src-v1", &h0, "exact_t2", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("variant", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v2", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("suffix", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_120a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("family", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", CudaMmaFamily::WarpMmaSync, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("entry", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "other_entry", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("abi", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 2, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("flag_order", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &reordered_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("compiler_ver", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 9), "nvrtc:/lib:1", CompiledArtifactKind::Ptx)),
        ("compiler_id", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:2", CompiledArtifactKind::Ptx)),
        ("image_kind", make_key(b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100, "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1", CompiledArtifactKind::Cubin)),
    ];
    for (label, km) in &mutants {
        assert_ne!(k0.digest(), km.digest(), "key dimension {label} must change digest");
    }

    // Exact PtxCacheKey remains isolated.
    let exact_key = PtxCacheKey::compute("src-v1", &base_flags, "compute_80", (12, 8), CompiledArtifactKind::Ptx);
    assert_ne!(exact_key.digest_hex(), k0.digest_hex());
    assert!(k0.file_name().ends_with(".fast.rxcf"));

    let dir = temp_dir("fast-cache");
    let cache = FastPtxCache::open(&dir).unwrap();
    let v100 = FastRegistry::variant_for(FastArchTarget::Sm100a);
    let caps = caps_for(1, 10, 0, Some(12080));
    let acc = NvrtcSuffixAcceptanceCache::new();
    let mut comp = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc:/usr/lib/libnvrtc.so:1"));

    // 1st resolve: probe + compile + publish.
    let r1 = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r1.source, FastArtifactSource::NvrtcCompiledPtx);
    assert_eq!(comp.compile_calls.len(), 2);

    // Record the exact file created for v100 before adding other test keys.
    let v100_entry_path = fs::read_dir(&dir)
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();

    // 2nd resolve: acceptance cached + disk cache hit (0 new compiles).
    let r2 = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r2.source, FastArtifactSource::FastDiskCachePtx);
    assert_eq!(comp.compile_calls.len(), 2);

    // Cache hit still requires suffix acceptance probe when acceptance cache is fresh.
    let mut comp_reject = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc:/usr/lib/libnvrtc.so:1"));
    comp_reject.reject_targets.push("compute_100a".into());
    let err_acc = resolve_fast_artifact(
        &v100,
        &caps,
        &[],
        &mut comp_reject,
        &NvrtcSuffixAcceptanceCache::new(),
        Some(&cache),
        None,
    )
    .unwrap_err();
    assert!(matches!(err_acc, FastDispatchError::Diagnostic(ref d) if d.code == CudaFastDiagCode::ECudaNvrtcTarget));

    // Unresolved compiler identity bypasses persistent Fast cache.
    let mut comp_anon = MockCompiler::accepting((12, 8), (8, 7), None);
    let r_anon = resolve_fast_artifact(&v100, &caps, &[], &mut comp_anon, &acc, Some(&cache), None).unwrap();
    assert_eq!(r_anon.source, FastArtifactSource::NvrtcCompiledPtx);

    // CUBIN in Fast PTX cache is refused.
    let cubin_key = make_key(
        b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100,
        "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1",
        CompiledArtifactKind::Cubin,
    );
    assert!(cache.put(&cubin_key, b"\x7fELF").is_err());
    assert!(matches!(cache.get(&cubin_key).unwrap(), FastCacheLookup::SemanticMismatch(_)));

    // Concurrent publication: 2nd put returns Ok(false) (winner preserved).
    let ptx_ok = synthetic_ptx((8, 7), "sm_100a", "rx_fast_sm100a_dense_f16_v1", FAST_DENSE_F16_PARAM_SIZES);
    assert!(cache.put(&k0, &ptx_ok).unwrap());
    assert!(!cache.put(&k0, &ptx_ok).unwrap());

    // Corrupt framing on disk -> Corrupted -> self-healed on next resolve (never loaded).
    fs::write(&v100_entry_path, b"RXCF-corrupt-bytes").unwrap();
    let r3 = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r3.source, FastArtifactSource::NvrtcCompiledPtx);

    // Oversized sparse corrupt entry on disk is bounded on read and self-heals as a miss.
    {
        let sparse = fs::File::create(&v100_entry_path).unwrap();
        sparse.set_len((MAX_FAST_CACHE_ENVELOPE_BYTES as u64) + 4096).unwrap();
    }
    let r_sparse = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r_sparse.source, FastArtifactSource::NvrtcCompiledPtx);

    // Matching write bound rejects oversized payloads cleanly before touching disk.
    let oversized = vec![0u8; MAX_FAST_CACHE_PAYLOAD_BYTES + 1];
    assert!(cache.put(&k0, &oversized).is_err());

    // Validly framed envelope with wrong metadata -> SemanticMismatch -> E_CUDA_SM_TARGET.
    let mut wrong_meta = k0.metadata().clone();
    wrong_meta.full_target_suffix = "sm_90a".into();
    let poisoned_env = encode_fast_entry(&wrong_meta, &ptx_ok);
    fs::write(&v100_entry_path, poisoned_env).unwrap();
    let err_sem = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap_err();
    assert!(matches!(err_sem, FastDispatchError::Diagnostic(ref d) if d.code == CudaFastDiagCode::ECudaSmTarget));

    let _ = fs::remove_dir_all(&dir);
}

pub fn raw_load_and_checked_bind_gate_auto() {
    // 1. Raw 222 (UNSUPPORTED_PTX_VERSION) with and without driver logs.
    for log in ["ptxas fatal: PTX version 8.7 unsupported", ""] {
        let e222_bw = map_module_load_error(
            FastArchTarget::Sm120a,
            CudaModuleLoadError::from_raw(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, log.into()),
        );
        assert!(matches!(
            e222_bw,
            FastDispatchError::Diagnostic(ref d)
                if d.stable_line() == "E_CUDA_PTX_FLOOR: CUDA Fast on sm_120a requires CUDA 12.8 or newer and PTX 8.7 or newer for JIT"
                    && d.detail.as_deref().unwrap_or("").contains("222")
        ));

        // Hopper raw 222 uses legacy ShaderCompile without Blackwell wording.
        let e222_h = map_module_load_error(
            FastArchTarget::Sm90a,
            CudaModuleLoadError::from_raw(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, log.into()),
        );
        assert!(matches!(e222_h, FastDispatchError::Driver(MetalError::ShaderCompile { .. })));
    }

    // 2. Raw 209 (NO_BINARY_FOR_GPU) with and without driver logs -> E_CUDA_SM_TARGET.
    for log in ["no kernel image available", ""] {
        let e209 = map_module_load_error(
            FastArchTarget::Sm100a,
            CudaModuleLoadError::from_raw(CUDA_ERROR_NO_BINARY_FOR_GPU, log.into()),
        );
        assert!(matches!(
            e209,
            FastDispatchError::Diagnostic(ref d)
                if d.stable_line() == "E_CUDA_SM_TARGET: CUDA Fast artifact target driver-rejected(no-binary-for-gpu) does not match sm_100a"
                    && d.detail.as_deref().unwrap_or("").contains("209")
        ));
    }

    // 3. Other driver errors preserve ShaderCompile.
    let e218 = map_module_load_error(
        FastArchTarget::Sm90a,
        CudaModuleLoadError::from_raw(CUDA_ERROR_INVALID_PTX, "syntax error".into()),
    );
    assert!(matches!(e218, FastDispatchError::Driver(MetalError::ShaderCompile { ref log }) if log == "syntax error"));

    // Pre-load invalid-context error with empty JIT log preserves non-ShaderCompile error.
    let ctx_err = CudaModuleLoadError::from_raw(CUDA_ERROR_INVALID_CONTEXT, String::new())
        .into_legacy_error();
    assert!(!matches!(ctx_err, MetalError::ShaderCompile { .. }));

    // 4. Every checked-bind refusal emits ZERO AUTO_* diagnostics.
    let reg = FastRegistry::for_qualification();
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);
    let embedded = vec![valid_embedded(FastArchTarget::Sm90a)];
    let bind_failures = [
        FastBindFailure::EncoderInactive,
        FastBindFailure::CrossContext { expected: 1, actual: 2 },
        FastBindFailure::MissingParamReflection,
        FastBindFailure::FunctionNotFound("rx_fast_sm90a_dense_f16_v1".into()),
        FastBindFailure::ParamLayoutMismatch {
            expected: FAST_DENSE_F16_PARAM_LAYOUT.to_vec(),
            got: vec![(0, 8), (8, 8), (16, 8), (32, 48)],
        },
        FastBindFailure::ResourceExceeded("smem exceeded".into()),
    ];
    for failure in bind_failures {
        let mut binder = MockBinder { bind_error: Some(failure.clone()), ..Default::default() };
        let err = prepare_and_bind_fast(
            &reg,
            &caps_for(1, 9, 0, Some(12080)),
            &req,
            &embedded,
            &mut MockCompiler::fail_if_called(),
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap_err();
        assert_eq!(err, FastDispatchError::BindFailed(failure));
    }

    // Same-width, changed-offset reflected layout (`(32, 48)` vs `(24, 48)`) fails before AUTO_*.
    let mut shifted_binder = MockBinder {
        reflected_param_layout: Some(vec![(0, 8), (8, 8), (16, 8), (32, 48)]),
        ..Default::default()
    };
    let err_shift = prepare_and_bind_fast(
        &reg,
        &caps_for(1, 9, 0, Some(12080)),
        &req,
        &embedded,
        &mut MockCompiler::fail_if_called(),
        &NvrtcSuffixAcceptanceCache::new(),
        None,
        &mut shifted_binder,
    )
    .unwrap_err();
    assert!(matches!(err_shift, FastDispatchError::BindFailed(FastBindFailure::ParamLayoutMismatch { .. })));

    // Cross-context caps with IDENTICAL CC refused before selection, load, or bind (zero loads/binds).
    for target in FastArchTarget::ALL {
        let (maj, min) = target.cc();
        let mut cross_ctx_binder = MockBinder::for_context(202);
        let err_ctx = prepare_and_bind_fast(
            &reg,
            &caps_for(101, maj, min, Some(12080)),
            &req,
            &[valid_embedded(target)],
            &mut MockCompiler::fail_if_called(),
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut cross_ctx_binder,
        )
        .unwrap_err();
        assert_eq!(
            err_ctx,
            FastDispatchError::BindFailed(FastBindFailure::CrossContext { expected: 202, actual: 101 })
        );
        assert_eq!(cross_ctx_binder.load_calls, 0);
        assert_eq!(cross_ctx_binder.bind_calls, 0);
        assert_eq!(cross_ctx_binder.portable_bind_calls, 0);
    }

    // 5. Successful checked bind emits AUTO_* once for each of the three families.
    let expected_auto = [
        (FastArchTarget::Sm90a, CudaFastDiagCode::AutoSm90Wgmma, "AUTO_SM90_WGMMA"),
        (FastArchTarget::Sm100a, CudaFastDiagCode::AutoSm100Tcgen05, "AUTO_SM100_TCGEN05"),
        (FastArchTarget::Sm120a, CudaFastDiagCode::AutoSm120MmaSync, "AUTO_SM120_MMA_SYNC"),
    ];
    for (target, code, text) in expected_auto {
        let (maj, min) = target.cc();
        let mut binder = MockBinder::for_context(42);
        let plan = prepare_and_bind_fast(
            &reg,
            &caps_for(42, maj, min, Some(12080)),
            &req,
            &[valid_embedded(target)],
            &mut MockCompiler::fail_if_called(),
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap();
        assert_eq!(plan.diagnostic, CudaFastDiagnostic::auto_bound(target));
        assert_eq!(plan.diagnostic.code, code);
        assert_eq!(plan.diagnostic.stable_line(), text);
        assert_eq!(binder.bind_calls, 1);
    }
}
