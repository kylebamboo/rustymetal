//! Host-only embedded manifest, native tool proof, NVRTC suffix acceptance, and strict PTX
//! validation falsifiers for `cuda_sm_dispatch`.

use super::fixtures::{MockBinder, MockCompiler, caps_for, synthetic_ptx, valid_embedded};
use kernels::cuda_fast::{
    CudaFastDiagCode, EmbeddedFastArtifact, FAST_DENSE_F16_ABI_REV, FAST_DENSE_F16_PARAM_LAYOUT,
    FAST_DENSE_F16_PARAM_SIZES, FastArtifactSource, FastDenseF16Request, FastDispatchError,
    FastRegistry, prepare_and_bind_fast,
};
use kernels::metal::cuda::{
    FastArchTarget, FastCompilePlan, NativeToolReport, NvrtcSuffixAcceptanceCache,
    PtxValidationError, validate_fast_ptx, verify_native_tool_report,
};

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

    // Positive cuobjdump proof with Blackwell's real FP16 SASS mnemonic `UTCHMMA`.
    verify_native_tool_report(&NativeToolReport {
        target: FastArchTarget::Sm100a,
        entry_symbol: "rx_fast_sm100a_dense_f16_v1",
        compiler_version: (12, 8),
        cuobjdump_header_output: "Fatbin elf code:\n================\narch = sm_100a\ncode version = [1,7]",
        disasm_output: "code for sm_100a\n  Function : rx_fast_sm100a_dense_f16_v1\n  /*0010*/ UTCHMMA.64x64x16.F32.F16.F16 [R0], UR4, UR6, UR8 ;\n  /*0020*/ EXIT ;",
    })
    .expect("real SM 100a UTCHMMA cuobjdump listing must pass");

    // Native tool report verification rejects numeric-only arch reports, comment-only arch fields,
    // missing disassembly section architecture, non-MMA prefixes (TCGEN05.LD/WAIT, WGMMA.FENCE),
    // EXIT-only stubs with second-function opcodes, mismatched `code for`, and cross-target UTCHMMA.
    for (label, report) in [
        ("numeric_only_arch", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_90",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  HGMMA.64x64x16.F32 R0, R2 ;",
        }),
        ("comment_only_arch_field", NativeToolReport {
            target: FastArchTarget::Sm100a,
            entry_symbol: "rx_fast_sm100a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "// arch = sm_100a",
            disasm_output: "code for sm_100a\nFunction : rx_fast_sm100a_dense_f16_v1\n  UTCHMMA.64x64x16.F32.F16.F16 [R0], UR4, UR6, UR8 ;",
        }),
        ("missing_disasm_section_arch", NativeToolReport {
            target: FastArchTarget::Sm100a,
            entry_symbol: "rx_fast_sm100a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_100a",
            disasm_output: "Function : rx_fast_sm100a_dense_f16_v1\n  UTCHMMA.64x64x16.F32.F16.F16 [R0], UR4, UR6, UR8 ;",
        }),
        ("tcgen05_ld_wait_only", NativeToolReport {
            target: FastArchTarget::Sm100a,
            entry_symbol: "rx_fast_sm100a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_100a",
            disasm_output: "code for sm_100a\nFunction : rx_fast_sm100a_dense_f16_v1\n  /*0000*/ TCGEN05.LD.32x32B R0, [R2] ;\n  /*0010*/ TCGEN05.WAIT ;\n  /*0020*/ EXIT ;",
        }),
        ("wgmma_fence_only", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_90a",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  /*0000*/ WGMMA.FENCE ;\n  /*0010*/ EXIT ;",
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
            disasm_output: "code for sm_100\nFunction : rx_fast_sm100a_dense_f16_v1\n  /*0000*/ UTCHMMA.64x64x16.F32.F16.F16 [R0], UR4, UR6, UR8 ;",
        }),
        ("cross_target_utchmma_in_90a", NativeToolReport {
            target: FastArchTarget::Sm90a,
            entry_symbol: "rx_fast_sm90a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_90a",
            disasm_output: "code for sm_90a\nFunction : rx_fast_sm90a_dense_f16_v1\n  HGMMA.64x64x16.F32 R0, R2 ;\n  UTCHMMA.64x64x16.F32.F16.F16 [R0], UR4 ;",
        }),
        ("cross_target_wgmma_in_120a", NativeToolReport {
            target: FastArchTarget::Sm120a,
            entry_symbol: "rx_fast_sm120a_dense_f16_v1",
            compiler_version: (12, 8),
            cuobjdump_header_output: "arch = sm_120a",
            disasm_output: "code for sm_120a\nFunction : rx_fast_sm120a_dense_f16_v1\n  HMMA.16816 R0, R2 ;\n  WGMMA.MMA_ASYNC R0, R2 ;",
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
        ("same_width_shifted_offset", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 16 .b8 p3[48]) { mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0}, {%r0}, {%r1}, {%f0}; ret; }\0".to_vec()),
        ("reqnctapercluster_attr", FastArchTarget::Sm90a, "rx_fast_sm90a_dense_f16_v1", b".version 8.7\n.target sm_90a\n.address_size 64\n.visible .entry rx_fast_sm90a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48])\n.reqnctapercluster 2, 1, 1\n{\n    fence.proxy.async.shared::cta;\n    wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%f0}, %rd0, %rd1, 1, 1, 1, 0, 0;\n    ret;\n}\0".to_vec()),
        ("bodyless_entry_borrows_next", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48])\n.visible .entry other_fn() {\n    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0}, {%r0}, {%r1}, {%f0};\n    ret;\n}\0".to_vec()),
        ("early_ret_unreachable_mma", FastArchTarget::Sm90a, "rx_fast_sm90a_dense_f16_v1", b".version 8.7\n.target sm_90a\n.address_size 64\n.visible .entry rx_fast_sm90a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) {\n    ret;\n    fence.proxy.async.shared::cta;\n    wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%f0}, %rd0, %rd1, 1, 1, 1, 0, 0;\n}\0".to_vec()),
        ("nameless_param", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) {\n    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0}, {%r0}, {%r1}, {%f0};\n    ret;\n}\0".to_vec()),
        ("bare_opcode_no_operands", FastArchTarget::Sm120a, "rx_fast_sm120a_dense_f16_v1", b".version 8.7\n.target sm_120a\n.address_size 64\n.visible .entry rx_fast_sm120a_dense_f16_v1(.param .u64 p0, .param .u64 p1, .param .u64 p2, .param .align 8 .b8 p3[48]) {\n    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32;\n    ret;\n}\0".to_vec()),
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
