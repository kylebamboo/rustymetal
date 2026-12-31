//! Host-only policy, Exact firewall, C6 build gating, capability/context, shape/portable, and
//! Blackwell floor falsifiers for `cuda_sm_dispatch`.

use super::fixtures::{
    MockBinder, MockCompiler, MockMetadataSource, caps_for, synthetic_elf64_cubin, synthetic_ptx,
    valid_embedded,
};
use kernels::cuda_embed::build_support::{self, Tier};
use kernels::cuda_embed::fast_manifest::{self, FAST_SUFFIX_SPECS};
use kernels::cuda_fast::{
    CudaFastDiagCode, ExactC4IdentitySnapshot, FAST_DENSE_F16_ABI_REV, FAST_DENSE_F16_MAX_K,
    FAST_DENSE_F16_PARAM_LAYOUT, FAST_DENSE_F16_PARAM_SIZES, FastBindFailure, FastDenseF16Request,
    FastDtype, FastDispatchError, FastRegistry, ModeRouteDecision, PortableFastEntry,
    SelectionOutcome, dispatch_mode_guarded, exact_c4_identity_snapshot, prepare_and_bind_fast,
    resolve_fast_artifact,
};
use kernels::metal::cuda::{
    CudaArchCaps, CudaFastContextCaps, CudaMmaFamily, FastArchTarget, FastPtxCache,
    NvrtcCompileOptions, NvrtcSuffixAcceptanceCache, collect_fast_context_caps_with,
};
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::path::{Path, PathBuf};

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rmx-s2-{tag}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn exact_bypasses_fast_and_preserves_c4_c6_identity() {
    let baseline = exact_c4_identity_snapshot(8, 0);
    assert_eq!(
        baseline.nvrtc_args,
        vec![
            "--gpu-architecture=compute_80",
            "--fmad=false",
            "--ftz=true",
            "--prec-div=true",
            "--prec-sqrt=true",
            "--std=c++17",
            "-DRX_CUDA_EXACT=1",
        ]
    );
    assert!(!baseline.exact_nvcc_args.iter().any(|a| a.contains("RX_CUDA_FAST")));
    assert!(baseline.exact_nvcc_args.iter().any(|a| a == "arch=compute_80,code=compute_80"));
    assert!(!baseline.matmul_source_sha256.is_empty());

    // C4 runtime Exact NVRTC JIT keeps its per-device unsuffixed target (never `compute_120a`),
    // distinct from C6 embedded `compute_80` PTX floor.
    let c4_sm120 = exact_c4_identity_snapshot(12, 0);
    assert_eq!(c4_sm120.nvrtc_args[0], "--gpu-architecture=compute_120");
    assert_eq!(c4_sm120.matmul_source_sha256, baseline.matmul_source_sha256);

    // Prepare real Fast off / Fast on / poisoned Fast manifest & disk cache providers.
    let poison_dir = temp_dir("exact-firewall-poison");
    let poisoned_cache = FastPtxCache::open(&poison_dir).unwrap();
    fs::write(poison_dir.join("poisoned.fast.rxcf"), b"RXCF-poisoned").unwrap();
    let mut poisoned_emb = valid_embedded(FastArchTarget::Sm120a);
    poisoned_emb.full_suffix = "sm_120".into();
    poisoned_emb.bytes[64] ^= 0xff;
    let valid_emb = vec![valid_embedded(FastArchTarget::Sm90a)];
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);

    let scenarios: [(&str, FastRegistry, CudaFastContextCaps, Vec<_>, Option<&FastPtxCache>); 3] = [
        ("fast_disabled", FastRegistry::default_production(), caps_for(1, 9, 0, Some(12080)), Vec::new(), None),
        ("fast_enabled", FastRegistry::for_qualification(), caps_for(1, 9, 0, Some(12080)), valid_emb, Some(&poisoned_cache)),
        ("fast_poisoned_blackwell_12070", FastRegistry::for_qualification(), caps_for(1, 12, 0, Some(12070)), vec![poisoned_emb], Some(&poisoned_cache)),
    ];
    for (label, reg, caps, emb, cache_opt) in &scenarios {
        let mut fast_called = false;
        let mut comp = MockCompiler::fail_if_called();
        let mut binder = MockBinder::for_context(999);
        let acc = NvrtcSuffixAcceptanceCache::new();
        let decision: ModeRouteDecision<ExactC4IdentitySnapshot, _> = dispatch_mode_guarded(
            true,
            || Ok(exact_c4_identity_snapshot(8, 0)),
            || {
                fast_called = true;
                prepare_and_bind_fast(reg, caps, &req, emb, &mut comp, &acc, *cache_opt, &mut binder)
            },
        )
        .unwrap();
        assert!(!fast_called, "Exact must never consult Fast ({label})");
        assert_eq!(binder.load_calls, 0, "{label}");
        assert_eq!(binder.bind_calls, 0, "{label}");
        match decision {
            ModeRouteDecision::ExactC4(after) => {
                assert_eq!(after, baseline, "Exact C4/C6 identity drifted under {label}");
            }
            ModeRouteDecision::Fast(_) => panic!("Exact routed into Fast under {label}"),
        }
    }
    let _ = fs::remove_dir_all(&poison_dir);

    // CudaArchCaps::evaluate_mode_route never applies Blackwell 12.8 floor to Exact.
    for cc in [(9, 0), (10, 0), (12, 0)] {
        let caps = CudaArchCaps::from_cc(cc.0, cc.1).unwrap();
        assert_eq!(
            caps.evaluate_mode_route(
                true,
                kernels::metal::cuda::CudaRouteKind::JitPtx,
                Some(12000),
                Some((8, 0)),
                false
            ),
            kernels::metal::cuda::ModeRoutePolicy::ExactFirewall
        );
    }

    // Negative kill checks: mutating Fast macro, SASS list, or tier breaks Exact identity.
    let mut leaked_fast = NvrtcCompileOptions::bit_exact(8, 0);
    leaked_fast
        .extra_flags
        .extend(["--std=c++17".into(), "-DRX_CUDA_EXACT=1".into(), "-DRX_CUDA_FAST=1".into()]);
    assert_ne!(leaked_fast.to_args(), baseline.nvrtc_args);

    let wrong_tier = build_support::nvcc_args(
        Tier::FastT1,
        &["80", "86", "89", "90", "120"],
        Path::new("matmul.cu"),
        Path::new("matmul.fatbin"),
    );
    let exact_args = build_support::nvcc_args(
        Tier::ExactT2,
        &["80", "86", "89", "90", "120"],
        Path::new("matmul.cu"),
        Path::new("matmul.fatbin"),
    );
    assert_ne!(wrong_tier, exact_args);
    let changed_sass = build_support::nvcc_args(
        Tier::ExactT2,
        &["80", "100"],
        Path::new("matmul.cu"),
        Path::new("matmul.fatbin"),
    );
    assert_ne!(changed_sass, exact_args);
}

pub fn generic_c6_build_skips_suffix_tools() {
    let dir = temp_dir("c6-generic");
    let root = dir.join("src");
    fs::create_dir_all(root.join("fast/sm_90a")).unwrap();
    fs::write(root.join("matmul.cu"), "// exact matmul\n").unwrap();
    fs::write(root.join("fast/sm_90a/dense_f16.cu"), "// suffixed fast\n").unwrap();

    // Generic C6 build with RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS unset and empty:
    // fail-if-called suffix discovery, compiler, and cuobjdump verifier hooks.
    for suffix_env in [None, Some("")] {
        let mut c6_invocations = Vec::new();
        let env = |name: &str| -> Option<OsString> {
            match name {
                "CARGO_FEATURE_CUDA" => Some("1".into()),
                "CARGO_CFG_TARGET_OS" => Some("linux".into()),
                "NVCC" => Some(dir.join("nvcc").into_os_string()),
                "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS" => suffix_env.map(OsString::from),
                _ => None,
            }
        };
        build_support::build_with(
            &dir,
            &root,
            env,
            |_| true,
            |_, args| {
                c6_invocations.push(args.to_vec());
                let out_path = Path::new(&args[args.len() - 2]);
                fs::write(out_path, b"exact-fatbin")
            },
        )
        .unwrap();
        fast_manifest::build_fast_suffix_with(
            &dir,
            &root,
            env,
            || panic!("generic C6 build must not discover suffix nvcc"),
            |_| panic!("generic C6 build must not query suffix nvcc --version"),
            |_, _| panic!("generic C6 build must not compile suffix cubins"),
            |_, _| panic!("generic C6 build must not run cuobjdump/nvdisasm"),
        )
        .unwrap();

        assert_eq!(c6_invocations.len(), 1);
        let exact_manifest = fs::read_to_string(dir.join("cuda_embedded.rs")).unwrap();
        assert!(exact_manifest.contains("name: \"matmul\", tier: EmbeddedCudaTier::ExactT2"));
        assert!(!exact_manifest.contains("sm_90a"));
        let fast_manifest = fs::read_to_string(dir.join("cuda_fast_embedded.rs")).unwrap();
        assert!(
            fast_manifest
                .contains("EMBEDDED_CUDA_FAST_SUFFIX_DOMAINS: &[EmbeddedCudaFastDomain] = &[\n];")
        );
    }

    // Explicit suffix build verifies single -gencode per row, corroborating PTX, and tool proof.
    let cubin_dir = temp_dir("c6-suffix-on");
    let src_root = cubin_dir.join("src");
    for spec in FAST_SUFFIX_SPECS {
        let p = src_root.join(spec.rel_source);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, "// fast suffix source\n").unwrap();
    }
    fast_manifest::build_fast_suffix_with(
        &cubin_dir,
        &src_root,
        |name| match name {
            "CARGO_FEATURE_CUDA" => Some("1".into()),
            "CARGO_CFG_TARGET_OS" => Some("linux".into()),
            "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS" => Some("sm_90a,sm_100a,sm_120a".into()),
            _ => None,
        },
        || Some(PathBuf::from("/opt/cuda/bin/nvcc")),
        |_| Ok("nvcc: NVIDIA CUDA compilation tools, release 12.8, V12.8.61".into()),
        |_, args| {
            let out_path = Path::new(&args[args.len() - 2]);
            let is_cubin = args.iter().any(|a| a == OsStr::new("--cubin"));
            let suffix = FAST_SUFFIX_SPECS
                .iter()
                .find(|s| args.iter().any(|a| a.to_string_lossy().contains(s.compute_target)))
                .unwrap();
            if is_cubin {
                assert!(args.iter().any(|a| a == OsStr::new(&format!(
                    "arch={},code={}",
                    suffix.compute_target, suffix.full_suffix
                ))));
                assert!(!args.iter().any(|a| a.to_string_lossy().contains("compute_80")));
                fs::write(out_path, synthetic_elf64_cubin(suffix.full_suffix.as_bytes()))
            } else {
                let ptx = synthetic_ptx(
                    (8, 7),
                    suffix.full_suffix,
                    suffix.entry_symbol,
                    FAST_DENSE_F16_PARAM_SIZES,
                );
                fs::write(out_path, &ptx[..ptx.len() - 1])
            }
        },
        |_, cubin| {
            let fname = cubin.file_name().unwrap().to_string_lossy();
            let spec = FAST_SUFFIX_SPECS
                .iter()
                .find(|s| fname.contains(s.full_suffix))
                .unwrap();
            let op = match spec.full_suffix {
                "sm_90a" => "HGMMA.64x64x16.F32",
                "sm_100a" => "UTCMMA.CTA1.F16",
                _ => "HMMA.16816.F32",
            };
            Ok((
                format!("ELF header: arch = {}", spec.full_suffix),
                format!("Function : {}\n  {op} R0, R2;\n", spec.entry_symbol),
            ))
        },
    )
    .unwrap();
    let gen_manifest = fs::read_to_string(cubin_dir.join("cuda_fast_embedded.rs")).unwrap();
    for s in ["sm_90a", "sm_100a", "sm_120a"] {
        assert!(gen_manifest.contains(&format!("full_suffix: \"{s}\"")), "missing {s}");
    }

    // Build-path negative fixtures: EXIT-only requested entry + second function with valid opcode
    // MUST fail `verify_build_artifacts` before admitting an embedded entry.
    let spec90 = FAST_SUFFIX_SPECS[0];
    let ptx90_vec = synthetic_ptx((8, 7), "sm_90a", spec90.entry_symbol, FAST_DENSE_F16_PARAM_SIZES);
    let ptx90 = core::str::from_utf8(&ptx90_vec[..ptx90_vec.len() - 1]).unwrap();
    let cubin90 = synthetic_elf64_cubin(b"sm_90a");
    let stub_plus_helper_sass = format!(
        "code for sm_90a\n  Function : {}\n  /*0000*/ EXIT ;\n  Function : unrelated_helper\n  /*0000*/ HGMMA.64x64x16.F32 R0, R2 ;\n",
        spec90.entry_symbol
    );
    assert!(
        fast_manifest::verify_build_artifacts(
            spec90,
            (12, 8),
            &cubin90,
            ptx90,
            "arch = sm_90a",
            &stub_plus_helper_sass,
        )
        .is_err(),
        "build verifier must reject EXIT-only entry even when another function holds HGMMA"
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&cubin_dir);
}

pub fn checked_cc_rows_and_context_limits() {
    // Exact CC table: 89/101/121 have no specialized row; 90/100/120 map to distinct families.
    assert_eq!(FastArchTarget::from_cc(8, 9), None);
    assert_eq!(FastArchTarget::from_cc(10, 1), None);
    assert_eq!(FastArchTarget::from_cc(12, 1), None);
    assert_eq!(FastArchTarget::from_cc(9, 0), Some(FastArchTarget::Sm90a));
    assert_eq!(FastArchTarget::from_cc(10, 0), Some(FastArchTarget::Sm100a));
    assert_eq!(FastArchTarget::from_cc(12, 0), Some(FastArchTarget::Sm120a));
    assert_eq!(FastArchTarget::Sm90a.family(), CudaMmaFamily::Wgmma);
    assert_eq!(
        FastArchTarget::Sm100a.family(),
        CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 }
    );
    assert_eq!(FastArchTarget::Sm120a.family(), CudaMmaFamily::WarpMmaSync);

    // Missing major, minor, or any required resource attribute disables specialization.
    let reg = FastRegistry::for_qualification();
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);
    for mutate in [
        (|c: &mut CudaFastContextCaps| c.sm_major = None) as fn(&mut CudaFastContextCaps),
        |c| c.sm_minor = None,
        |c| c.warp_size = None,
        |c| c.warp_size = Some(64),
        |c| c.max_threads_per_block = None,
        |c| c.max_shared_mem_per_block = None,
        |c| c.max_block_dim = None,
        |c| c.max_grid_dim = None,
        |c| c.multiprocessor_count = None,
    ] {
        let mut c = caps_for(1, 9, 0, Some(12080));
        mutate(&mut c);
        assert!(
            matches!(reg.select(&c, &req), Err(FastDispatchError::Unsupported(_))),
            "missing/invalid attr must disable specialization: {c:?}"
        );
    }

    // Shared memory ceiling clamps strictly to `max_shared_mem_per_block` (not unconfigured optin).
    let mut optin_only_caps = caps_for(1, 9, 0, Some(12080));
    optin_only_caps.max_shared_mem_per_block = Some(2048);
    optin_only_caps.max_shared_mem_per_block_optin = Some(232_448);
    assert_eq!(optin_only_caps.effective_shared_mem_limit(), Some(2048));
    assert!(
        matches!(reg.select(&optin_only_caps, &req), Err(FastDispatchError::Unsupported(_))),
        "unconfigured optin smem must not admit a 4096 B static-smem kernel"
    );

    // Two distinct contexts collected independently cannot reuse each other's caps.
    use kernels::metal::cuda::ffi::*;
    let mut attrs_a = HashMap::from([
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, Some(9)),
        (CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, Some(0)),
        (CU_DEVICE_ATTRIBUTE_WARP_SIZE, Some(32)),
        (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, Some(132)),
        (CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK, Some(1024)),
        (CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, Some(49152)),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X, Some(1024)),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y, Some(1024)),
        (CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z, Some(64)),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, Some(65535)),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y, Some(65535)),
        (CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z, Some(65535)),
    ]);
    let mut src_a = MockMetadataSource { driver: Some(12080), attrs: attrs_a.clone() };
    let ctx_a = collect_fast_context_caps_with(&mut src_a, 0, 101);
    attrs_a.insert(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, Some(12));
    attrs_a.insert(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, Some(0));
    let mut src_b = MockMetadataSource { driver: Some(12080), attrs: attrs_a };
    let ctx_b = collect_fast_context_caps_with(&mut src_b, 1, 202);
    assert_ne!(ctx_a.context_id, ctx_b.context_id);
    assert_eq!(ctx_a.arch_caps().unwrap().specialized_target, Some("sm_90a"));
    assert_eq!(ctx_b.arch_caps().unwrap().specialized_target, Some("sm_120a"));

    // Hopper 11999 vs 12000 driver floor and PTX 7.9 vs 8.0 (never emits Blackwell wording).
    let acc = NvrtcSuffixAcceptanceCache::new();
    let v90 = FastRegistry::variant_for(FastArchTarget::Sm90a);
    let mut comp = MockCompiler::accepting((12, 0), (8, 0), Some("nvrtc-12.0"));
    let err_11999 = resolve_fast_artifact(
        &v90,
        &caps_for(1, 9, 0, Some(11999)),
        &[],
        &mut comp,
        &acc,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err_11999, FastDispatchError::Unsupported(ref m) if !m.contains("12.8")));

    let mut comp_ptx79 = MockCompiler::accepting((12, 0), (7, 9), Some("nvrtc-12.0-79"));
    let err_79 = resolve_fast_artifact(
        &v90,
        &caps_for(1, 9, 0, Some(12000)),
        &[],
        &mut comp_ptx79,
        &acc,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err_79, FastDispatchError::Unsupported(ref m) if !m.contains("12.8")));

    let mut comp_ok = MockCompiler::accepting((12, 0), (8, 0), Some("nvrtc-12.0-ok"));
    assert!(resolve_fast_artifact(
        &v90,
        &caps_for(1, 9, 0, Some(12000)),
        &[],
        &mut comp_ok,
        &acc,
        None,
        None,
    )
    .is_ok());
}

pub fn shape_stride_cluster_and_portable_refusal() {
    let caps = caps_for(1, 9, 0, Some(12080));
    let reg_qual = FastRegistry::for_qualification();
    let reg_prod = FastRegistry::default_production();
    let valid_req = FastDenseF16Request::contiguous_f16(64, 64, 16);

    // Production default keeps qualification-only tuples refused until C5 payback passes.
    assert!(matches!(
        reg_prod.select(&caps, &valid_req),
        Err(FastDispatchError::Unsupported(_))
    ));
    assert!(matches!(
        reg_qual.select(&caps, &valid_req),
        Ok(SelectionOutcome::Specialized { .. })
    ));

    // Read-only A == B self-product is allowed; C aliasing A or B is refused.
    let mut self_prod = FastDenseF16Request::contiguous_f16(64, 64, 64);
    self_prod.b_addr = self_prod.a_addr;
    assert!(matches!(
        reg_qual.select(&caps, &self_prod),
        Ok(SelectionOutcome::Specialized { .. })
    ));

    // K-loop wraparound boundary: K = 0xffff_fff0 is admitted; 0xffff_fff1 and u32::MAX fail closed
    // on EVERY specialized row without launching huge grids.
    for target in FastArchTarget::ALL {
        let (maj, min) = target.cc();
        let row_caps = caps_for(1, maj, min, Some(12080));
        let k_ok = FastDenseF16Request::contiguous_f16(1, 1, FAST_DENSE_F16_MAX_K as usize);
        assert!(
            matches!(reg_qual.select(&row_caps, &k_ok), Ok(SelectionOutcome::Specialized { .. })),
            "K = 0xffff_fff0 must be admitted on {}",
            target.sm_target()
        );
        for bad_k in [FAST_DENSE_F16_MAX_K as usize + 1, u32::MAX as usize] {
            let k_bad = FastDenseF16Request::contiguous_f16(1, 1, bad_k);
            assert!(
                matches!(reg_qual.select(&row_caps, &k_bad), Err(FastDispatchError::Unsupported(_))),
                "K = {bad_k:#x} must fail closed on {}",
                target.sm_target()
            );
        }
    }

    let portable = PortableFastEntry {
        variant_id: "portable_warp_f16",
        entry_symbol: "rx_fast_portable_dense_f16",
        abi_revision: FAST_DENSE_F16_ABI_REV,
        param_layout: FAST_DENSE_F16_PARAM_LAYOUT,
        tile_m: 32,
        tile_n: 32,
        threads_per_block: 128,
        static_smem_bytes: 2048,
        supports_request: |r| {
            r.batch == 1
                && r.a_dtype == FastDtype::F16
                && r.b_dtype == FastDtype::F16
                && r.c_dtype == FastDtype::F16
        },
    };
    let reg_with_portable = reg_qual.clone().with_portable(portable);

    // Hard refusals: cluster > 1, cta_group > 1, multicast, zero dims, overflow, C aliasing ->
    // MUST fail closed EVEN WITH portable registered (zero SUBOPTIMAL_FALLBACK!).
    let hard_cases: Vec<FastDenseF16Request> = vec![
        { let mut r = valid_req.clone(); r.cluster_size = 2; r },
        { let mut r = valid_req.clone(); r.cta_group = 2; r },
        { let mut r = valid_req.clone(); r.tma_multicast = true; r },
        { let mut r = valid_req.clone(); r.m = 0; r },
        { let mut r = valid_req.clone(); r.n = 0; r },
        { let mut r = valid_req.clone(); r.k = 0; r },
        { let mut r = valid_req.clone(); r.m = usize::MAX; r },
        { let mut r = valid_req.clone(); r.c_addr = r.a_addr; r },
        { let mut r = valid_req.clone(); r.c_addr = r.b_addr + 2; r },
    ];
    for r in &hard_cases {
        assert!(
            matches!(reg_with_portable.select(&caps, r), Err(FastDispatchError::Unsupported(_))),
            "hard refusal must not fall back to portable: {r:?}"
        );
    }

    // Ordinary shape/stride/alignment/CC misses:
    let mut bad_align = valid_req.clone();
    bad_align.a_addr += 2;
    let mut bad_stride = valid_req.clone();
    bad_stride.b_cs = 2;
    let caps_sm89 = caps_for(1, 8, 9, Some(12080));
    let mut tiny_smem_caps = caps.clone();
    tiny_smem_caps.max_shared_mem_per_block = Some(3072);
    tiny_smem_caps.max_shared_mem_per_block_optin = Some(3072);

    for (c, r) in [
        (&caps, &bad_align),
        (&caps, &bad_stride),
        (&caps_sm89, &valid_req),
        (&tiny_smem_caps, &valid_req),
    ] {
        assert!(matches!(
            reg_qual.select(c, r),
            Err(FastDispatchError::Unsupported(_))
        ));
        let acc = NvrtcSuffixAcceptanceCache::new();
        let mut comp = MockCompiler::fail_if_called();
        let mut binder = MockBinder::default();
        let plan = prepare_and_bind_fast(
            &reg_with_portable,
            c,
            r,
            &[],
            &mut comp,
            &acc,
            None,
            &mut binder,
        )
        .unwrap();
        assert_eq!(binder.portable_bind_calls, 1);
        assert_eq!(plan.diagnostic.code, CudaFastDiagCode::SuboptimalFallback);
        assert_eq!(
            plan.diagnostic.stable_line(),
            "SUBOPTIMAL_FALLBACK: CUDA Fast shape or device is outside the specialized kernel contract"
        );
    }

    // Ineligible portable (wrong dtype) or failed portable bind emits ZERO SUBOPTIMAL_FALLBACK.
    let mut bf16_req = valid_req.clone();
    bf16_req.a_dtype = FastDtype::BF16;
    assert!(matches!(
        reg_with_portable.select(&caps_sm89, &bf16_req),
        Err(FastDispatchError::Unsupported(_))
    ));
    let mut bad_binder = MockBinder {
        portable_bind_error: Some(FastBindFailure::EncoderInactive),
        ..Default::default()
    };
    let mut comp = MockCompiler::fail_if_called();
    let acc = NvrtcSuffixAcceptanceCache::new();
    assert!(matches!(
        prepare_and_bind_fast(
            &reg_with_portable,
            &caps_sm89,
            &valid_req,
            &[],
            &mut comp,
            &acc,
            None,
            &mut bad_binder,
        ),
        Err(FastDispatchError::BindFailed(FastBindFailure::EncoderInactive))
    ));
}

pub fn blackwell_driver_ptx_and_compiler_floors() {
    let reg = FastRegistry::for_qualification();
    let req = FastDenseF16Request::contiguous_f16(64, 64, 16);
    for target in [FastArchTarget::Sm100a, FastArchTarget::Sm120a] {
        let (maj, min) = target.cc();
        let sm = target.sm_target();
        let want_line = format!(
            "E_CUDA_PTX_FLOOR: CUDA Fast on {sm} requires CUDA 12.8 or newer and PTX 8.7 or newer for JIT"
        );

        // 1. Driver 12070 and unknown driver (None) rejected pre-launch.
        for drv in [Some(12070), None] {
            let mut comp = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc-12.8"));
            let mut binder = MockBinder::default();
            let acc = NvrtcSuffixAcceptanceCache::new();
            let err = prepare_and_bind_fast(
                &reg,
                &caps_for(1, maj, min, drv),
                &req,
                &[],
                &mut comp,
                &acc,
                None,
                &mut binder,
            )
            .unwrap_err();
            assert_eq!(binder.load_calls, 0);
            assert!(matches!(err, FastDispatchError::Diagnostic(ref d) if d.stable_line() == want_line));
        }

        // 2. NVRTC compiler below 12.8 rejected pre-launch.
        let mut comp_old = MockCompiler::accepting((12, 7), (8, 7), Some("nvrtc-12.7"));
        let mut binder = MockBinder::default();
        let err = prepare_and_bind_fast(
            &reg,
            &caps_for(1, maj, min, Some(12080)),
            &req,
            &[],
            &mut comp_old,
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap_err();
        assert_eq!(binder.load_calls, 0);
        assert!(matches!(err, FastDispatchError::Diagnostic(ref d) if d.stable_line() == want_line));

        // 3. PTX 8.6 rejected pre-launch; PTX 8.7 + driver 12080 + compiler 12.8 accepted.
        let mut comp_86 = MockCompiler::accepting((12, 8), (8, 6), Some("nvrtc-12.8-86"));
        let err = prepare_and_bind_fast(
            &reg,
            &caps_for(1, maj, min, Some(12080)),
            &req,
            &[],
            &mut comp_86,
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap_err();
        assert_eq!(binder.load_calls, 0);
        assert!(matches!(err, FastDispatchError::Diagnostic(ref d) if d.stable_line() == want_line));

        // 4. Below-floor native embedded build provenance (12.7) rejected pre-launch.
        let mut bad_emb = valid_embedded(target);
        bad_emb.compiler_version = (12, 7);
        let err = prepare_and_bind_fast(
            &reg,
            &caps_for(1, maj, min, Some(12080)),
            &req,
            &[bad_emb],
            &mut MockCompiler::fail_if_called(),
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap_err();
        assert_eq!(binder.load_calls, 0);
        assert!(matches!(err, FastDispatchError::Diagnostic(ref d) if d.stable_line() == want_line));

        // 5. Driver 12080 + compiler 12.8 + PTX 8.7 passes.
        let mut comp_ok = MockCompiler::accepting((12, 8), (8, 7), Some("nvrtc-12.8-ok"));
        let plan = prepare_and_bind_fast(
            &reg,
            &caps_for(1, maj, min, Some(12080)),
            &req,
            &[],
            &mut comp_ok,
            &NvrtcSuffixAcceptanceCache::new(),
            None,
            &mut binder,
        )
        .unwrap();
        assert_eq!(plan.diagnostic.stable_line(), target.auto_code());
    }
}
