//! Host-only Exact firewall & generic C6 build-gating falsifiers for `cuda_sm_dispatch`.

use super::fixtures::{
    MockBinder, MockCompiler, caps_for, synthetic_elf64_cubin, synthetic_ptx, valid_embedded,
};
use kernels::cuda_embed::build_support::{self, Tier};
use kernels::cuda_embed::fast_manifest::{self, FAST_SUFFIX_SPECS};
use kernels::cuda_fast::{
    CudaFastDiagCode, ExactC4IdentitySnapshot, FAST_DENSE_F16_PARAM_SIZES, FastDenseF16Request,
    FastDispatchError, FastRegistry, ModeRouteDecision, dispatch_mode_guarded,
    exact_c4_identity_snapshot, prepare_and_bind_fast,
};
use kernels::metal::cuda::{
    CudaArchCaps, CudaFastContextCaps, FastArchTarget, FastPtxCache, NvrtcCompileOptions,
    NvrtcSuffixAcceptanceCache,
};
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

    // Exercise `dispatch_mode_guarded` with `is_exact = false` as well: Fast enabled succeeds,
    // Fast disabled fails closed (and never diverts to Exact).
    {
        let mut comp = MockCompiler::fail_if_called();
        let mut binder = MockBinder::for_context(1);
        let acc = NvrtcSuffixAcceptanceCache::new();
        let fast_on: ModeRouteDecision<ExactC4IdentitySnapshot, _> = dispatch_mode_guarded(
            false,
            || panic!("Fast mode must not call Exact route"),
            || {
                prepare_and_bind_fast(
                    &FastRegistry::for_qualification(),
                    &caps_for(1, 9, 0, Some(12080)),
                    &req,
                    &[valid_embedded(FastArchTarget::Sm90a)],
                    &mut comp,
                    &acc,
                    None,
                    &mut binder,
                )
            },
        )
        .unwrap();
        assert!(matches!(fast_on, ModeRouteDecision::Fast(ref p) if p.diagnostic.code == CudaFastDiagCode::AutoSm90Wgmma));

        let mut binder_off = MockBinder::for_context(1);
        let fast_off: Result<ModeRouteDecision<ExactC4IdentitySnapshot, _>, _> =
            dispatch_mode_guarded(
            false,
            || panic!("Fast disabled must fail closed, not route to Exact"),
            || {
                prepare_and_bind_fast(
                    &FastRegistry::default_production(),
                    &caps_for(1, 9, 0, Some(12080)),
                    &req,
                    &[],
                    &mut comp,
                    &acc,
                    None,
                    &mut binder_off,
                )
            },
        );
        assert!(matches!(fast_off, Err(FastDispatchError::Unsupported(_))));
    }

    // Compare actual serialized C6 Exact manifests & nvcc_args emitted by `build_support::build_with`
    // with `RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS` unset vs enabled (`sm_90a,sm_100a,sm_120a`).
    let run_c6_pair = |tag: &str, suffix_val: Option<&str>| -> (Vec<Vec<OsString>>, String) {
        let d = temp_dir(tag);
        let src = d.join("src");
        fs::create_dir_all(&src).unwrap();
        fs::write(src.join("matmul.cu"), "// exact matmul\n").unwrap();
        for spec in FAST_SUFFIX_SPECS {
            let p = src.join(spec.rel_source);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, "// fast suffix\n").unwrap();
        }
        let mut exact_args_seen = Vec::new();
        let env = |name: &str| -> Option<OsString> {
            match name {
                "CARGO_FEATURE_CUDA" => Some("1".into()),
                "CARGO_CFG_TARGET_OS" => Some("linux".into()),
                "NVCC" => Some(PathBuf::from("/opt/cuda/bin/nvcc").into_os_string()),
                "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS" => suffix_val.map(OsString::from),
                _ => None,
            }
        };
        build_support::build_with(
            &d,
            &src,
            env,
            |_| true,
            |_, args| {
                exact_args_seen.push(args.to_vec());
                fs::write(Path::new(&args[args.len() - 2]), b"exact-fatbin")
            },
        )
        .unwrap();
        fast_manifest::build_fast_suffix_with(
            &d,
            &src,
            env,
            || Some(PathBuf::from("/opt/cuda/bin/nvcc")),
            |_| Ok("nvcc: NVIDIA CUDA compilation tools, release 12.8, V12.8.61".into()),
            |_, args| {
                let out_path = Path::new(&args[args.len() - 2]);
                let is_cubin = args.iter().any(|a| a == OsStr::new("--cubin"));
                let spec = FAST_SUFFIX_SPECS
                    .iter()
                    .find(|s| args.iter().any(|a| a.to_string_lossy().contains(s.compute_target)))
                    .unwrap();
                if is_cubin {
                    fs::write(out_path, synthetic_elf64_cubin(spec.full_suffix.as_bytes()))
                } else {
                    let ptx = synthetic_ptx((8, 7), spec.full_suffix, spec.entry_symbol, FAST_DENSE_F16_PARAM_SIZES);
                    fs::write(out_path, &ptx[..ptx.len() - 1])
                }
            },
            |_, cubin| {
                let fname = cubin.file_name().unwrap().to_string_lossy();
                let spec = FAST_SUFFIX_SPECS.iter().find(|s| fname.contains(s.full_suffix)).unwrap();
                let op = match spec.full_suffix {
                    "sm_90a" => "HGMMA.64x64x16.F32",
                    "sm_100a" => "UTCHMMA.64x64x16.F32.F16.F16",
                    _ => "HMMA.16816.F32",
                };
                Ok((
                    format!("arch = {}", spec.full_suffix),
                    format!("code for {}\n  Function : {}\n  /*0000*/ {op} R0, R2 ;\n", spec.full_suffix, spec.entry_symbol),
                ))
            },
        )
        .unwrap();
        let manifest = fs::read_to_string(d.join("cuda_embedded.rs")).unwrap();
        let norm_args: Vec<Vec<OsString>> = exact_args_seen
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|a| OsString::from(a.to_string_lossy().replace(&d.to_string_lossy().to_string(), "<TMP>")))
                    .collect()
            })
            .collect();
        let _ = fs::remove_dir_all(&d);
        (norm_args, manifest)
    };
    let (args_off, manifest_off) = run_c6_pair("c6-exact-off", None);
    let (args_on, manifest_on) = run_c6_pair("c6-exact-on", Some("sm_90a,sm_100a,sm_120a"));
    assert_eq!(args_off, args_on, "C6 Exact nvcc_args changed when Fast suffix build enabled");
    assert_eq!(manifest_off, manifest_on, "C6 Exact cuda_embedded.rs changed when Fast suffix build enabled");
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
                "sm_100a" => "UTCHMMA.64x64x16.F32.F16.F16",
                _ => "HMMA.16816.F32",
            };
            Ok((
                format!("ELF header: arch = {}", spec.full_suffix),
                format!("code for {}\n  Function : {}\n  /*0000*/ {op} R0, R2 ;\n", spec.full_suffix, spec.entry_symbol),
            ))
        },
    )
    .unwrap();
    let gen_manifest = fs::read_to_string(cubin_dir.join("cuda_fast_embedded.rs")).unwrap();
    for s in ["sm_90a", "sm_100a", "sm_120a"] {
        assert!(gen_manifest.contains(&format!("full_suffix: \"{s}\"")), "missing {s}");
    }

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
