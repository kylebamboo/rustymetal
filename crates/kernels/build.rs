#![forbid(unsafe_code)]

#[path = "../metal/src/cuda/compile/fast_verify.rs"]
mod fast_verify;
#[path = "../metal/src/cuda/compile/fast_verify_native.rs"]
mod fast_verify_native;
#[path = "src/cuda_embed/build_support.rs"]
mod build_support;
#[path = "src/cuda_embed/digest.rs"]
mod digest;
#[path = "src/cuda_embed/fast_manifest.rs"]
mod fast_manifest;

use std::{env, io, path::PathBuf, process::ExitCode};

fn build() -> io::Result<()> {
    println!("cargo:rerun-if-changed=src/cuda");
    println!("cargo:rerun-if-changed=src/cuda/fast");
    println!("cargo:rerun-if-changed=src/cuda_embed/build_support.rs");
    println!("cargo:rerun-if-changed=src/cuda_embed/digest.rs");
    println!("cargo:rerun-if-changed=src/cuda_embed/fast_manifest.rs");
    println!("cargo:rerun-if-changed=../metal/src/cuda/compile/fast_verify.rs");
    println!("cargo:rerun-if-changed=../metal/src/cuda/compile/fast_verify_entry.rs");
    println!("cargo:rerun-if-changed=../metal/src/cuda/compile/fast_verify_native.rs");
    for name in [
        "RUSTYMETAL_CUDA_ARCHS",
        "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS",
        "CUDA_PATH",
        "CUDA_HOME",
        "NVCC",
        "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY",
        "PATH",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let out = env::var_os("OUT_DIR")
        .map(PathBuf::from)
        .ok_or_else(|| io::Error::other("OUT_DIR is missing"))?;
    let cuda_root = std::path::Path::new("src/cuda");
    build_support::write_sources(&out, cuda_root)?;
    fast_manifest::write_fast_sources(&out, cuda_root)?;
    build_support::build(
        &out,
        cuda_root,
        |name| env::var_os(name),
        |path| {
            println!("cargo:rerun-if-changed={}", path.display());
        },
    )?;
    fast_manifest::build_fast_suffixes(
        &out,
        cuda_root,
        |name| env::var_os(name),
        || {
            build_support::find_nvcc(|name| env::var_os(name), cfg!(windows), |nvcc| {
                build_support::nvcc_command(nvcc)
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success())
            })
        },
    )
}

fn git_metadata() {
    const INPUTS: &[&str] = &[".", "../reference", "../metal", "../../Cargo.toml", "../../Cargo.lock"];
    for input in INPUTS {
        println!("cargo:rerun-if-changed={input}");
    }
    let query = |args: &[&str]| {
        let output = std::process::Command::new("git")
            .env("GIT_OPTIONAL_LOCKS", "0")
            .args(args)
            .output()
            .ok()?;
        output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    for name in ["HEAD", "index"] {
        if let Some(path) = query(&["rev-parse", "--git-path", name]) {
            println!("cargo:rerun-if-changed={path}");
        }
    }
    if let Some(reference) = query(&["symbolic-ref", "--quiet", "HEAD"])
        && let Some(path) = query(&["rev-parse", "--git-path", &reference])
    {
        println!("cargo:rerun-if-changed={path}");
    }
    let sha = query(&["rev-parse", "--verify", "HEAD^{commit}"])
        .filter(|sha| matches!(sha.len(), 40 | 64) && sha.bytes().all(|b| b.is_ascii_hexdigit()))
        .unwrap_or_else(|| "unknown".into());
    let mut status = vec!["status", "--porcelain", "--untracked-files=normal", "--"];
    status.extend(INPUTS);
    let tree = match query(&status).as_deref() {
        Some("") => "clean",
        Some(_) => "dirty",
        None => "unknown",
    };
    println!("cargo:rustc-env=RUSTYMETAL_FPCHECK_SHA={sha}");
    println!("cargo:rustc-env=RUSTYMETAL_FPCHECK_TREE={tree}");
}

fn main() -> ExitCode {
    git_metadata();
    match build() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("crates/kernels: {error}");
            ExitCode::FAILURE
        }
    }
}
