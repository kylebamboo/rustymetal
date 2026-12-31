//! Host-only Fast PTX cache isolation/bounds, raw driver load classification, and checked-bind
//! `AUTO_*` gate falsifiers for `cuda_sm_dispatch`.

use super::fixtures::{MockBinder, MockCompiler, caps_for, synthetic_ptx, valid_embedded};
use kernels::cuda_fast::{
    CudaFastDiagCode, CudaFastDiagnostic, FAST_DENSE_F16_PARAM_LAYOUT, FAST_DENSE_F16_PARAM_SIZES,
    FastArtifactSource, FastBindFailure, FastDenseF16Request, FastDispatchError, FastRegistry,
    map_module_load_error, prepare_and_bind_fast, resolve_fast_artifact,
};
use kernels::metal::Error as MetalError;
use kernels::metal::cuda::ffi::{
    CUDA_ERROR_INVALID_CONTEXT, CUDA_ERROR_INVALID_PTX, CUDA_ERROR_NO_BINARY_FOR_GPU,
    CUDA_ERROR_UNSUPPORTED_PTX_VERSION,
};
use kernels::metal::cuda::{
    CompiledArtifactKind, CudaMmaFamily, CudaModuleLoadError, FastArchTarget, FastCacheLookup,
    FastPtxCache, FastPtxCacheKey, FastPtxCacheKeyInput, MAX_FAST_CACHE_ENVELOPE_BYTES,
    MAX_FAST_CACHE_META_BYTES, MAX_FAST_CACHE_PAYLOAD_BYTES, NvrtcSuffixAcceptanceCache,
    PtxCacheKey, encode_fast_entry, fast_metadata_encoded_len,
};
use std::fs;
use std::path::PathBuf;

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rmx-s2-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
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

    let exact_key = PtxCacheKey::compute("src-v1", &base_flags, "compute_80", (12, 8), CompiledArtifactKind::Ptx);
    assert_ne!(exact_key.digest_hex(), k0.digest_hex());
    assert!(k0.file_name().ends_with(".fast.rxcf"));

    let dir = temp_dir("fast-cache");
    let cache = FastPtxCache::open(&dir).unwrap();
    let v100 = FastRegistry::variant_for(FastArchTarget::Sm100a);
    let caps = caps_for(1, 10, 0, Some(12080));
    let acc = NvrtcSuffixAcceptanceCache::new();
    let mut comp = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc:/usr/lib/libnvrtc.so:1"));

    let r1 = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r1.source, FastArtifactSource::NvrtcCompiledPtx);
    assert_eq!(comp.compile_calls.len(), 2);

    let v100_entry_path = fs::read_dir(&dir).unwrap().next().unwrap().unwrap().path();

    let r2 = resolve_fast_artifact(&v100, &caps, &[], &mut comp, &acc, Some(&cache), None).unwrap();
    assert_eq!(r2.source, FastArtifactSource::FastDiskCachePtx);
    assert_eq!(comp.compile_calls.len(), 2);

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

    let mut comp_anon = MockCompiler::accepting((12, 8), (8, 7), None);
    let r_anon = resolve_fast_artifact(&v100, &caps, &[], &mut comp_anon, &acc, Some(&cache), None).unwrap();
    assert_eq!(r_anon.source, FastArtifactSource::NvrtcCompiledPtx);

    let cubin_key = make_key(
        b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100,
        "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), "nvrtc:/lib:1",
        CompiledArtifactKind::Cubin,
    );
    assert!(cache.put(&cubin_key, b"\x7fELF").is_err());
    assert!(matches!(cache.get(&cubin_key).unwrap(), FastCacheLookup::SemanticMismatch(_)));

    let ptx_ok = synthetic_ptx((8, 7), "sm_100a", "rx_fast_sm100a_dense_f16_v1", FAST_DENSE_F16_PARAM_SIZES);
    assert!(cache.put(&k0, &ptx_ok).unwrap());
    assert!(!cache.put(&k0, &ptx_ok).unwrap());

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

    // Metadata write cap: exact MAX_FAST_CACHE_META_BYTES succeeds & decodes; cap + 1 refuses
    // cleanly with zero file written on disk.
    let base_meta_len = fast_metadata_encoded_len(k0.metadata()).unwrap();
    let pad_for_cap = MAX_FAST_CACHE_META_BYTES - base_meta_len;
    let id_at_cap = format!("{}{}", k0.metadata().compiler_identity, "x".repeat(pad_for_cap));
    let k_at_cap = make_key(
        b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100,
        "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), &id_at_cap,
        CompiledArtifactKind::Ptx,
    );
    assert_eq!(fast_metadata_encoded_len(k_at_cap.metadata()), Some(MAX_FAST_CACHE_META_BYTES));
    assert!(cache.put(&k_at_cap, &ptx_ok).unwrap());
    assert!(matches!(cache.get(&k_at_cap).unwrap(), FastCacheLookup::Hit(_)));

    let id_over_cap = format!("{id_at_cap}y");
    let k_over_cap = make_key(
        b"src-v1", &h0, "fast_t1", "dense_f16_v1", "sm_100a", fam_100,
        "rx_fast_sm100a_dense_f16_v1", 1, &base_flags, (12, 8), &id_over_cap,
        CompiledArtifactKind::Ptx,
    );
    assert_eq!(fast_metadata_encoded_len(k_over_cap.metadata()), Some(MAX_FAST_CACHE_META_BYTES + 1));
    assert!(cache.put(&k_over_cap, &ptx_ok).is_err());
    assert!(!dir.join(k_over_cap.file_name()).exists());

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

        let e222_h = map_module_load_error(
            FastArchTarget::Sm90a,
            CudaModuleLoadError::from_raw(CUDA_ERROR_UNSUPPORTED_PTX_VERSION, log.into()),
        );
        assert!(matches!(e222_h, FastDispatchError::Driver(MetalError::ShaderCompile { .. })));
    }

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

    let e218 = map_module_load_error(
        FastArchTarget::Sm90a,
        CudaModuleLoadError::from_raw(CUDA_ERROR_INVALID_PTX, "syntax error".into()),
    );
    assert!(matches!(e218, FastDispatchError::Driver(MetalError::ShaderCompile { ref log }) if log == "syntax error"));

    let ctx_err = CudaModuleLoadError::from_raw(CUDA_ERROR_INVALID_CONTEXT, String::new())
        .into_legacy_error();
    assert!(!matches!(ctx_err, MetalError::ShaderCompile { .. }));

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
