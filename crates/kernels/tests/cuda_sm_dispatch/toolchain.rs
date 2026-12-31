//! Real CUDA 12.8+ toolchain compile matrix (`--ignored --exact`).
//!
//! Run on a CUDA 12.8+ host:
//! `cargo test -p rustymetal-kernels --features cuda --test cuda_sm_dispatch compile_target_matrix -- --ignored --exact`

use kernels::cuda_embed::build_support::{Tier, find_nvcc, nvcc_args, nvcc_command, parse_archs};
use kernels::cuda_embed::fast_manifest::{
    FAST_SUFFIX_SPECS, nvcc_fast_cubin_args, nvcc_fast_ptx_args, parse_nvcc_release_version,
    verify_build_artifacts,
};
use kernels::cuda_fast::effective_fast_source;
use kernels::metal::cuda::{
    FastArchTarget, FastCompilePlan, suffix_acceptance_witness, suffix_acceptance_witness_symbol,
    validate_fast_ptx,
};
use std::path::{Path, PathBuf};
use std::process::Command;

pub fn run_compile_target_matrix() {
    let nvcc = find_nvcc(|name| std::env::var_os(name), cfg!(windows), |path| {
        nvcc_command(path)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success())
    })
    .expect("compile_target_matrix requires nvcc on a CUDA 12.8+ host");

    let ver_out = nvcc_command(&nvcc)
        .arg("--version")
        .output()
        .expect("nvcc --version failed");
    assert!(ver_out.status.success(), "nvcc --version exited non-zero");
    let ver_str = String::from_utf8_lossy(&ver_out.stdout);
    let compiler_ver =
        parse_nvcc_release_version(&ver_str).expect("could not parse nvcc release version");
    assert!(
        compiler_ver.0 > 12 || (compiler_ver.0 == 12 && compiler_ver.1 >= 8),
        "compile_target_matrix requires CUDA 12.8+ (found {}.{})",
        compiler_ver.0,
        compiler_ver.1
    );

    let bin_dir = nvcc.parent().unwrap_or_else(|| Path::new(""));
    let cuobjdump = bin_dir.join(if cfg!(windows) { "cuobjdump.exe" } else { "cuobjdump" });
    assert!(
        Command::new(&cuobjdump)
            .arg("--version")
            .output()
            .is_ok_and(|o| o.status.success()),
        "compile_target_matrix requires cuobjdump alongside nvcc"
    );

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let cuda_root = manifest_dir.join("src/cuda");
    let include_dir = cuda_root.join("fast");
    let tmp = std::env::temp_dir().join(format!(
        "rmx-cuda-s2-toolchain-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create temp dir");

    // 1. Compile all three real suffixed Fast dense F16 kernels via nvcc (--cubin + --ptx) and inspect.
    for spec in FAST_SUFFIX_SPECS {
        let src = cuda_root.join(spec.rel_source);
        let cubin_path = tmp.join(format!("{}.cubin", spec.full_suffix));
        let ptx_path = tmp.join(format!("{}.ptx", spec.full_suffix));

        let cubin_args = nvcc_fast_cubin_args(spec, &include_dir, &src, &cubin_path);
        let st = nvcc_command(&nvcc)
            .args(&cubin_args)
            .output()
            .expect("nvcc cubin invocation failed");
        assert!(
            st.status.success(),
            "nvcc cubin failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );

        let ptx_args = nvcc_fast_ptx_args(spec, &include_dir, &src, &ptx_path);
        let st = nvcc_command(&nvcc)
            .args(&ptx_args)
            .output()
            .expect("nvcc ptx invocation failed");
        assert!(
            st.status.success(),
            "nvcc ptx failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );

        let cubin_bytes = std::fs::read(&cubin_path).expect("read cubin");
        let ptx_text = std::fs::read_to_string(&ptx_path).expect("read ptx");
        let elf = Command::new(&cuobjdump)
            .args(["--dump-elf"])
            .arg(&cubin_path)
            .output()
            .expect("cuobjdump --dump-elf");
        assert!(elf.status.success());
        let sass = Command::new(&cuobjdump)
            .args(["--dump-sass"])
            .arg(&cubin_path)
            .output()
            .expect("cuobjdump --dump-sass");
        assert!(sass.status.success());

        verify_build_artifacts(
            spec,
            compiler_ver,
            &cubin_bytes,
            &ptx_text,
            &String::from_utf8_lossy(&elf.stdout),
            &String::from_utf8_lossy(&sass.stdout),
        )
        .unwrap_or_else(|e| panic!("artifact verification failed for {}: {e}", spec.full_suffix));

        let mut ptx_nul = ptx_text.into_bytes();
        ptx_nul.push(0);
        let target = FastArchTarget::from_sm_str(spec.full_suffix).expect("target");
        validate_fast_ptx(&ptx_nul, target, spec.entry_symbol, None)
            .unwrap_or_else(|e| panic!("PTX validation failed for {}: {e}", spec.full_suffix));
    }

    // 2. Verify Exact build rejects injected Fast macros and keeps Exact flags clean.
    let exact_archs = parse_archs(None).expect("default archs");
    let exact_out = tmp.join("matmul_exact.fatbin");
    let exact_args = nvcc_args(
        Tier::ExactT2,
        &exact_archs,
        &cuda_root.join("matmul.cu"),
        &exact_out,
    );
    assert!(
        !exact_args
            .iter()
            .any(|a| a.to_string_lossy().contains("RX_CUDA_FAST")),
        "Exact nvcc args must never carry RX_CUDA_FAST"
    );
    let st = nvcc_command(&nvcc)
        .args(&exact_args)
        .output()
        .expect("nvcc Exact compile");
    assert!(
        st.status.success(),
        "Exact matmul.cu failed: {}",
        String::from_utf8_lossy(&st.stderr)
    );

    // 3. Verify NVRTC live witnesses on Linux/Windows CUDA hosts.
    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    {
        let compiler = kernels::metal::cuda::NvrtcCompiler::load()
            .expect("compile_target_matrix requires NVRTC on CUDA host");
        let nvrtc_ver = compiler.version().expect("nvrtcVersion");
        for target in FastArchTarget::ALL {
            let plan = FastCompilePlan {
                target,
                tier: "fast_t1",
                variant: "dense_f16_v1",
                entry_symbol: suffix_acceptance_witness_symbol(target),
                abi_revision: 1,
            };
            let args = plan.to_nvrtc_args();
            let witness = suffix_acceptance_witness(target);
            let res = compiler.compile_fast_ptx(
                "witness.cu",
                witness,
                &args,
                target.compute_target(),
            );
            if target == FastArchTarget::Sm120a && nvrtc_ver == (12, 8) {
                // CUDA 12.8 NVRTC omits sm_120a; assert expected target refusal.
                assert!(
                    matches!(res, Err(kernels::metal::cuda::FastNvrtcFailure::UnsupportedTarget { .. })),
                    "expected CUDA 12.8 NVRTC refusal for compute_120a, got {res:?}"
                );
            } else {
                let art = res.unwrap_or_else(|e| {
                    panic!(
                        "NVRTC {}.{} failed witness for {}: {e:?}",
                        nvrtc_ver.0,
                        nvrtc_ver.1,
                        target.compute_target()
                    )
                });
                validate_fast_ptx(&art.bytes, target, suffix_acceptance_witness_symbol(target), None)
                    .expect("witness PTX header valid");
                let (_, _, flat) = effective_fast_source(target);
                let full = compiler
                    .compile_fast_ptx("dense_f16.cu", &flat, &args, target.compute_target())
                    .expect("real Fast dense_f16.cu compile");
                let v = kernels::cuda_fast::FastRegistry::variant_for(target);
                validate_fast_ptx(&full.bytes, target, v.entry_symbol, Some(v.param_sizes))
                    .expect("real Fast PTX header & ABI valid");
            }
        }
    }

    let _ = (
        FastCompilePlan {
            target: FastArchTarget::Sm90a,
            tier: "fast_t1",
            variant: "dense_f16_v1",
            entry_symbol: suffix_acceptance_witness_symbol(FastArchTarget::Sm90a),
            abi_revision: 1,
        },
        suffix_acceptance_witness(FastArchTarget::Sm90a),
        effective_fast_source(FastArchTarget::Sm90a),
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
