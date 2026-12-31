//! Real CUDA 12.8+ toolchain compile matrix (`--ignored --exact`).
//!
//! Run on a CUDA 12.8+ host:
//! `cargo test -p rustymetal-kernels --features cuda --test cuda_sm_dispatch compile_target_matrix -- --ignored --exact`

use kernels::cuda_embed::build_support::{Tier, find_nvcc, nvcc_args, nvcc_command, parse_archs};
use kernels::cuda_embed::fast_manifest::{
    FAST_SUFFIX_SPECS, nvcc_fast_cubin_args, nvcc_fast_ptx_args, parse_nvcc_release_version,
    verify_build_artifacts,
};
use kernels::cuda_fast::{FAST_DENSE_F16_PARAM_LAYOUT, effective_fast_source};
use kernels::metal::cuda::{
    FastArchTarget, FastCompilePlan, NativeToolReport, suffix_acceptance_witness,
    suffix_acceptance_witness_symbol, validate_fast_ptx, verify_native_tool_report,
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

    // 1. Compile all three real suffixed Fast dense F16 kernels AND exact NVRTC witness sources
    // via nvcc (--cubin + --ptx) and inspect both ELF/SASS and PTX bodies.
    for spec in FAST_SUFFIX_SPECS {
        let target = FastArchTarget::from_sm_str(spec.full_suffix).expect("target");
        let src = cuda_root.join(spec.rel_source);
        let cubin_path = tmp.join(format!("{}.cubin", spec.full_suffix));
        let ptx_path = tmp.join(format!("{}.ptx", spec.full_suffix));

        let cubin_args = nvcc_fast_cubin_args(spec, &include_dir, &src, &cubin_path);
        let st = nvcc_command(&nvcc).args(&cubin_args).output().expect("nvcc cubin");
        assert!(
            st.status.success(),
            "nvcc cubin failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );

        let ptx_args = nvcc_fast_ptx_args(spec, &include_dir, &src, &ptx_path);
        let st = nvcc_command(&nvcc).args(&ptx_args).output().expect("nvcc ptx");
        assert!(
            st.status.success(),
            "nvcc ptx failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );

        let cubin_bytes = std::fs::read(&cubin_path).expect("read cubin");
        let ptx_text = std::fs::read_to_string(&ptx_path).expect("read ptx");
        let elf = Command::new(&cuobjdump).args(["--dump-elf"]).arg(&cubin_path).output().expect("dump-elf");
        assert!(elf.status.success());
        let sass = Command::new(&cuobjdump).args(["--dump-sass"]).arg(&cubin_path).output().expect("dump-sass");
        assert!(sass.status.success());
        let elf_str = String::from_utf8_lossy(&elf.stdout);
        let sass_str = String::from_utf8_lossy(&sass.stdout);

        verify_build_artifacts(spec, compiler_ver, &cubin_bytes, &ptx_text, &elf_str, &sass_str)
            .unwrap_or_else(|e| panic!("artifact verification failed for {}: {e}", spec.full_suffix));

        let mut ptx_nul = ptx_text.as_bytes().to_vec();
        ptx_nul.push(0);
        validate_fast_ptx(&ptx_nul, target, spec.entry_symbol, Some(FAST_DENSE_F16_PARAM_LAYOUT))
            .unwrap_or_else(|e| panic!("PTX validation failed for {}: {e}", spec.full_suffix));

        // Negative: EXIT-only requested entry + real compiled SASS under a renamed function MUST fail.
        let fake_sass = format!(
            "code for {}\n  Function : {}\n  /*0000*/ EXIT ;\n  Function : other_real_fn\n{}",
            spec.full_suffix,
            spec.entry_symbol,
            sass_str.replace(spec.entry_symbol, "other_real_fn")
        );
        assert!(
            verify_build_artifacts(spec, compiler_ver, &cubin_bytes, &ptx_text, &elf_str, &fake_sass).is_err(),
            "EXIT-only stub + second function holding real opcode must fail for {}",
            spec.full_suffix
        );

        // Assemble and verify the exact NVRTC suffix-acceptance witness source via nvcc --cubin + --ptx
        // (proving PTX 8.7 inline assembly including tcgen05 4-reg mask & predicate actually assembles).
        let witness_src = tmp.join(format!("witness_{}.cu", spec.full_suffix));
        let witness_cubin = tmp.join(format!("witness_{}.cubin", spec.full_suffix));
        let witness_ptx = tmp.join(format!("witness_{}.ptx", spec.full_suffix));
        std::fs::write(&witness_src, suffix_acceptance_witness(target)).expect("write witness");
        let w_cubin_args = nvcc_fast_cubin_args(spec, &include_dir, &witness_src, &witness_cubin);
        let st = nvcc_command(&nvcc).args(&w_cubin_args).output().expect("nvcc witness cubin");
        assert!(
            st.status.success(),
            "nvcc witness cubin failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );
        let w_ptx_args = nvcc_fast_ptx_args(spec, &include_dir, &witness_src, &witness_ptx);
        let st = nvcc_command(&nvcc).args(&w_ptx_args).output().expect("nvcc witness ptx");
        assert!(
            st.status.success(),
            "nvcc witness ptx failed for {}: {}",
            spec.full_suffix,
            String::from_utf8_lossy(&st.stderr)
        );
        let mut w_ptx_nul = std::fs::read(&witness_ptx).expect("read witness ptx");
        w_ptx_nul.push(0);
        let w_sym = suffix_acceptance_witness_symbol(target);
        validate_fast_ptx(&w_ptx_nul, target, w_sym, None)
            .unwrap_or_else(|e| panic!("witness PTX validation failed for {}: {e}", spec.full_suffix));
        let w_elf = Command::new(&cuobjdump).args(["--dump-elf"]).arg(&witness_cubin).output().expect("w dump-elf");
        let w_sass = Command::new(&cuobjdump).args(["--dump-sass"]).arg(&witness_cubin).output().expect("w dump-sass");
        assert!(w_elf.status.success() && w_sass.status.success());
        verify_native_tool_report(&NativeToolReport {
            target,
            entry_symbol: w_sym,
            compiler_version: compiler_ver,
            cuobjdump_header_output: &String::from_utf8_lossy(&w_elf.stdout),
            disasm_output: &String::from_utf8_lossy(&w_sass.stdout),
        })
        .unwrap_or_else(|e| panic!("witness SASS verification failed for {}: {e}", spec.full_suffix));
    }

    // 1b. Negative: an unsuffixed `sm_120` CUBIN MUST be rejected against `sm_120a` even though
    // `cuobjdump --dump-elf` prints `64bit elf:` + `sm=120`, because `--dump-sass` reports
    // `code for sm_120` rather than `code for sm_120a`.
    {
        let sm120_src = tmp.join("unsuffixed_sm120.cu");
        let sm120_cubin = tmp.join("unsuffixed_sm120.cubin");
        std::fs::write(&sm120_src, suffix_acceptance_witness(FastArchTarget::Sm120a))
            .expect("write unsuffixed sm_120 witness");
        let st = nvcc_command(&nvcc)
            .args([
                "--cubin",
                "-std=c++17",
                "--use_fast_math",
                "-DRX_CUDA_FAST=1",
                "-DRX_CUDA_FAST_SM120A=1",
                "-gencode",
                "arch=compute_120,code=sm_120",
                "-o",
            ])
            .arg(&sm120_cubin)
            .arg(&sm120_src)
            .output()
            .expect("nvcc unsuffixed sm_120 cubin");
        assert!(
            st.status.success(),
            "unsuffixed sm_120 compile failed: {}",
            String::from_utf8_lossy(&st.stderr)
        );
        let u_elf = Command::new(&cuobjdump)
            .args(["--dump-elf"])
            .arg(&sm120_cubin)
            .output()
            .expect("unsuffixed sm_120 dump-elf");
        let u_sass = Command::new(&cuobjdump)
            .args(["--dump-sass"])
            .arg(&sm120_cubin)
            .output()
            .expect("unsuffixed sm_120 dump-sass");
        assert!(u_elf.status.success() && u_sass.status.success());
        assert!(
            verify_native_tool_report(&NativeToolReport {
                target: FastArchTarget::Sm120a,
                entry_symbol: suffix_acceptance_witness_symbol(FastArchTarget::Sm120a),
                compiler_version: compiler_ver,
                cuobjdump_header_output: &String::from_utf8_lossy(&u_elf.stdout),
                disasm_output: &String::from_utf8_lossy(&u_sass.stdout),
            })
            .is_err(),
            "unsuffixed sm_120 CUBIN must be rejected when verifying against sm_120a"
        );
    }

    // 2. Verify Exact build keeps Exact flags clean AND Fast ABI header refuses `-DRX_CUDA_EXACT=1`.
    let exact_archs = parse_archs(None).expect("default archs");
    let exact_out = tmp.join("matmul_exact.fatbin");
    let exact_args = nvcc_args(Tier::ExactT2, &exact_archs, &cuda_root.join("matmul.cu"), &exact_out);
    assert!(
        !exact_args.iter().any(|a| a.to_string_lossy().contains("RX_CUDA_FAST")),
        "Exact nvcc args must never carry RX_CUDA_FAST"
    );
    let st = nvcc_command(&nvcc).args(&exact_args).output().expect("nvcc Exact compile");
    assert!(st.status.success(), "Exact matmul.cu failed: {}", String::from_utf8_lossy(&st.stderr));

    // Injected Fast macro into Exact shader MUST fail compilation via `#if defined(RX_CUDA_EXACT) && defined(RX_CUDA_FAST)`.
    let mut leaked_fast_into_exact = nvcc_args(
        Tier::ExactT2,
        &exact_archs,
        &cuda_root.join("matmul.cu"),
        &tmp.join("matmul_exact_leaked_fast.fatbin"),
    );
    leaked_fast_into_exact.push("-DRX_CUDA_FAST=1".into());
    let leaked_exact_st = nvcc_command(&nvcc).args(&leaked_fast_into_exact).output().expect("nvcc Exact+Fast leak check");
    assert!(
        !leaked_exact_st.status.success(),
        "Exact matmul.cu compiled with -DRX_CUDA_FAST=1 must fail closed"
    );

    // Injected Exact macro into Fast shader MUST fail compilation via `#ifdef RX_CUDA_EXACT`.
    let mut leaked_args = nvcc_fast_ptx_args(
        FAST_SUFFIX_SPECS[0],
        &include_dir,
        &cuda_root.join(FAST_SUFFIX_SPECS[0].rel_source),
        &tmp.join("leaked_exact.ptx"),
    );
    leaked_args.push("-DRX_CUDA_EXACT=1".into());
    let leaked_st = nvcc_command(&nvcc).args(&leaked_args).output().expect("nvcc leak check");
    assert!(
        !leaked_st.status.success(),
        "Fast shader compiled with -DRX_CUDA_EXACT=1 must fail closed"
    );

    // 3. Verify NVRTC live witnesses + production shaders on Linux/Windows CUDA hosts.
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
            let res = compiler.compile_fast_ptx(
                "witness.cu",
                suffix_acceptance_witness(target),
                &args,
                target.compute_target(),
            );
            if target == FastArchTarget::Sm120a && nvrtc_ver == (12, 8) {
                assert!(
                    matches!(res, Err(kernels::metal::cuda::FastNvrtcFailure::UnsupportedTarget { .. })),
                    "expected CUDA 12.8 NVRTC refusal for compute_120a, got {res:?}"
                );
            } else {
                let art = res.unwrap_or_else(|e| {
                    panic!("NVRTC {}.{} failed witness for {}: {e:?}", nvrtc_ver.0, nvrtc_ver.1, target.compute_target())
                });
                validate_fast_ptx(&art.bytes, target, suffix_acceptance_witness_symbol(target), None)
                    .expect("witness PTX header & body valid");
                let (_, _, flat) = effective_fast_source(target);
                let full = compiler
                    .compile_fast_ptx("dense_f16.cu", &flat, &args, target.compute_target())
                    .expect("real Fast dense_f16.cu compile");
                let v = kernels::cuda_fast::FastRegistry::variant_for(target);
                validate_fast_ptx(&full.bytes, target, v.entry_symbol, Some(v.param_layout))
                    .expect("real Fast PTX header, ABI layout, proxy fence & body valid");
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
        effective_fast_source(FastArchTarget::Sm90a),
    );
    let _ = std::fs::remove_dir_all(&tmp);
}
