#![forbid(unsafe_code)]

#[path = "src/cuda_embed/build_support.rs"]
mod build_support;

use std::{env, io, path::PathBuf, process::ExitCode};

fn build() -> io::Result<()> {
    println!("cargo:rerun-if-changed=src/cuda");
    println!("cargo:rerun-if-changed=src/cuda_embed/build_support.rs");
    println!("cargo:rerun-if-changed=src/cuda_embed/digest.rs");
    for name in [
        "RUSTYMETAL_CUDA_ARCHS",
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
    build_support::write_sources(&out, std::path::Path::new("src/cuda"))?;
    build_support::build(
        &out,
        std::path::Path::new("src/cuda"),
        |name| env::var_os(name),
        |path| {
            println!("cargo:rerun-if-changed={}", path.display());
        },
    )
}

fn git_metadata() {
    let query = |args: &[&str]| {
        let output = std::process::Command::new("git").args(args).output().ok()?;
        output.status.success().then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
    };
    if let Some(head) = query(&["rev-parse", "--git-path", "HEAD"]) {
        println!("cargo:rerun-if-changed={head}");
    }
    if let Some(reference) = query(&["symbolic-ref", "--quiet", "HEAD"])
        && let Some(path) = query(&["rev-parse", "--git-path", &reference])
    {
        println!("cargo:rerun-if-changed={path}");
    }
    let sha = query(&["rev-parse", "--verify", "HEAD"]).unwrap_or_else(|| "unknown".into());
    println!("cargo:rustc-env=RUSTYMETAL_FPCHECK_SHA={sha}");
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
