//! Build-time architecture-suffixed CUDA Fast CUBIN manifest generator & verifier.
//!
//! Strictly gated behind `RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS` so generic C6 builds never probe
//! suffix compilers or Blackwell verification tools (`cuobjdump`/`nvdisasm`) and keep Exact
//! manifests byte-identical.

use super::digest::sha256_hex;
use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const FAST_CUBIN_DIR: &str = "cuda-fast-cubins";

/// Static build specification for one architecture-suffixed CUDA Fast row.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FastSuffixSpec {
    pub full_suffix: &'static str,
    pub compute_target: &'static str,
    pub family_tag: &'static str,
    pub family_macro: &'static str,
    pub variant: &'static str,
    pub entry_symbol: &'static str,
    pub abi_revision: u32,
    pub rel_source: &'static str,
    pub min_compiler: (i32, i32),
    pub min_ptx: (u32, u32),
}

pub const FAST_SUFFIX_SPECS: [FastSuffixSpec; 3] = [
    FastSuffixSpec {
        full_suffix: "sm_90a",
        compute_target: "compute_90a",
        family_tag: "wgmma",
        family_macro: "-DRX_CUDA_FAST_SM90A=1",
        variant: "dense_f16_v1",
        entry_symbol: "rx_fast_sm90a_dense_f16_v1",
        abi_revision: 1,
        rel_source: "fast/sm_90a/dense_f16.cu",
        min_compiler: (12, 0),
        min_ptx: (8, 0),
    },
    FastSuffixSpec {
        full_suffix: "sm_100a",
        compute_target: "compute_100a",
        family_tag: "tcgen05_tmem256",
        family_macro: "-DRX_CUDA_FAST_SM100A=1",
        variant: "dense_f16_v1",
        entry_symbol: "rx_fast_sm100a_dense_f16_v1",
        abi_revision: 1,
        rel_source: "fast/sm_100a/dense_f16.cu",
        min_compiler: (12, 8),
        min_ptx: (8, 7),
    },
    FastSuffixSpec {
        full_suffix: "sm_120a",
        compute_target: "compute_120a",
        family_tag: "warp_mma_sync",
        family_macro: "-DRX_CUDA_FAST_SM120A=1",
        variant: "dense_f16_v1",
        entry_symbol: "rx_fast_sm120a_dense_f16_v1",
        abi_revision: 1,
        rel_source: "fast/sm_120a/dense_f16.cu",
        min_compiler: (12, 8),
        min_ptx: (8, 7),
    },
];

impl FastSuffixSpec {
    pub fn from_suffix(s: &str) -> Option<Self> {
        FAST_SUFFIX_SPECS.into_iter().find(|spec| spec.full_suffix == s)
    }

    fn staged_cubin_name(self) -> String {
        format!("fast_{}_{}.cubin", self.full_suffix, self.variant)
    }

    fn published_cubin_name(self, digest: &str) -> String {
        format!("fast_{}_{digest}.cubin", self.full_suffix)
    }
}

/// Parse `RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS` (unset or empty => empty list, skipping suffix builds).
pub fn parse_fast_suffix_archs(value: Option<&OsStr>) -> io::Result<Vec<FastSuffixSpec>> {
    let Some(raw) = value else {
        return Ok(Vec::new());
    };
    let s = raw.to_str().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS must be valid UTF-8",
        )
    })?;
    if s.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for item in s.split(',') {
        let Some(spec) = FastSuffixSpec::from_suffix(item) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS invalid target {item:?} (expected subset of sm_90a,sm_100a,sm_120a)"
                ),
            ));
        };
        if seen.insert(spec.full_suffix) {
            out.push(spec);
        }
    }
    Ok(out)
}

/// Build the single-target native CUBIN `nvcc` argument vector for a suffixed Fast row.
pub fn nvcc_fast_cubin_args(
    spec: FastSuffixSpec,
    include_dir: &Path,
    source: &Path,
    output: &Path,
) -> Vec<OsString> {
    vec![
        "--cubin".into(),
        "-std=c++17".into(),
        "--use_fast_math".into(),
        "-DRX_CUDA_FAST=1".into(),
        spec.family_macro.into(),
        "-gencode".into(),
        format!("arch={},code={}", spec.compute_target, spec.full_suffix).into(),
        "-I".into(),
        include_dir.into(),
        "-o".into(),
        output.into(),
        source.into(),
    ]
}

/// Build the corroborating PTX `nvcc` argument vector for a suffixed Fast row.
pub fn nvcc_fast_ptx_args(
    spec: FastSuffixSpec,
    include_dir: &Path,
    source: &Path,
    output: &Path,
) -> Vec<OsString> {
    vec![
        "--ptx".into(),
        "-std=c++17".into(),
        "--use_fast_math".into(),
        "-DRX_CUDA_FAST=1".into(),
        spec.family_macro.into(),
        format!("-arch={}", spec.compute_target).into(),
        "-I".into(),
        include_dir.into(),
        "-o".into(),
        output.into(),
        source.into(),
    ]
}

/// Extract `(major, minor)` toolkit release version from `nvcc --version` output.
pub fn parse_nvcc_release_version(output: &str) -> Option<(i32, i32)> {
    let idx = output.find("release ")?;
    let rest = &output[idx + "release ".len()..];
    let tok = rest.split(|c: char| c == ',' || c.is_whitespace()).next()?;
    let (maj_s, min_s) = tok.split_once('.')?;
    Some((maj_s.parse().ok()?, min_s.parse().ok()?))
}

/// Inspect native CUBIN bytes, corroborating PTX, and `cuobjdump`/`nvdisasm` output before
/// emitting an embedded manifest entry.
pub fn verify_build_artifacts(
    spec: FastSuffixSpec,
    compiler_version: (i32, i32),
    cubin_bytes: &[u8],
    ptx_text: &str,
    cuobjdump_header: &str,
    disasm: &str,
) -> io::Result<()> {
    if compiler_version.0 < spec.min_compiler.0
        || (compiler_version.0 == spec.min_compiler.0 && compiler_version.1 < spec.min_compiler.1)
    {
        return Err(io::Error::other(format!(
            "nvcc {}.{} is below required {}.{} for {}",
            compiler_version.0,
            compiler_version.1,
            spec.min_compiler.0,
            spec.min_compiler.1,
            spec.full_suffix
        )));
    }
    if cubin_bytes.len() < 64
        || !cubin_bytes.starts_with(b"\x7fELF")
        || cubin_bytes[4] != 2
        || cubin_bytes[5] != 1
    {
        return Err(io::Error::other(format!(
            "{} native artifact is not a valid 64-bit little-endian ELF CUBIN",
            spec.full_suffix
        )));
    }
    let want_target_line = format!(".target {}", spec.full_suffix);
    if !ptx_text.lines().any(|l| l.trim() == want_target_line) {
        return Err(io::Error::other(format!(
            "corroborating PTX missing exact `{want_target_line}`"
        )));
    }
    let ptx_ver = ptx_text
        .lines()
        .find_map(|l| {
            let t = l.trim().strip_prefix(".version ")?.trim();
            let (a, b) = t.split_once('.')?;
            Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?))
        })
        .ok_or_else(|| io::Error::other("corroborating PTX missing .version"))?;
    if ptx_ver.0 < spec.min_ptx.0 || (ptx_ver.0 == spec.min_ptx.0 && ptx_ver.1 < spec.min_ptx.1) {
        return Err(io::Error::other(format!(
            "corroborating PTX {}.{} below required {}.{} for {}",
            ptx_ver.0, ptx_ver.1, spec.min_ptx.0, spec.min_ptx.1, spec.full_suffix
        )));
    }
    if !ptx_text.contains(spec.entry_symbol) {
        return Err(io::Error::other(format!(
            "corroborating PTX missing entry {}",
            spec.entry_symbol
        )));
    }
    let plain_numeric = spec.full_suffix.trim_end_matches('a');
    let has_suffix = cuobjdump_header.contains(spec.full_suffix)
        || (cuobjdump_header.contains(&format!("arch = {plain_numeric}"))
            && (cuobjdump_header.contains("EF_CUDA_SM_ACCEL")
                || cuobjdump_header.contains("arch_accel")));
    if !has_suffix {
        return Err(io::Error::other(format!(
            "cuobjdump output lacks explicit {} suffix proof",
            spec.full_suffix
        )));
    }
    if !disasm.contains(spec.entry_symbol) {
        return Err(io::Error::other(format!(
            "native disassembly missing entry {}",
            spec.entry_symbol
        )));
    }
    let lower = disasm.to_ascii_lowercase();
    for bad in ["multicast", "cta_group::2", "cluster.sync", "barrier.cluster"] {
        if lower.contains(bad) {
            return Err(io::Error::other(format!(
                "forbidden cluster/multicast opcode `{bad}` in {}",
                spec.full_suffix
            )));
        }
    }
    match spec.full_suffix {
        "sm_90a" => {
            if !lower.contains("wgmma") && !lower.contains("hgmma") && !lower.contains("gmma") {
                return Err(io::Error::other("sm_90a CUBIN missing WGMMA opcode"));
            }
            if lower.contains("tcgen05") || lower.contains("utcmma") {
                return Err(io::Error::other("sm_90a CUBIN contains forbidden tcgen05 opcode"));
            }
        }
        "sm_100a" => {
            if !lower.contains("tcgen05") && !lower.contains("utcmma") && !lower.contains("tcgen") {
                return Err(io::Error::other("sm_100a CUBIN missing tcgen05 opcode"));
            }
            if lower.contains("wgmma") || lower.contains("hgmma") {
                return Err(io::Error::other("sm_100a CUBIN contains forbidden wgmma opcode"));
            }
        }
        "sm_120a" => {
            if !lower.contains("mma.sync") && !lower.contains("hmma") {
                return Err(io::Error::other("sm_120a CUBIN missing warp MMA opcode"));
            }
            for cross in ["wgmma", "hgmma", "tcgen05", "utcmma"] {
                if lower.contains(cross) {
                    return Err(io::Error::other(format!(
                        "sm_120a CUBIN contains forbidden `{cross}` opcode"
                    )));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Verified build record emitted into `cuda_fast_embedded.rs`.
pub struct VerifiedFastEntry {
    pub spec: FastSuffixSpec,
    pub compiler_provenance: String,
    pub compiler_version: (i32, i32),
    pub sha256_hex: String,
}

fn stripped_cmd(bin: &Path) -> Command {
    let mut cmd = Command::new(bin);
    cmd.env_remove("NVCC_PREPEND_FLAGS")
        .env_remove("NVCC_APPEND_FLAGS");
    cmd
}

/// Live build-script entry point for suffixed Fast CUBINs.
#[allow(dead_code)]
pub fn build_fast_suffixes(
    out: &Path,
    root: &Path,
    env: impl Fn(&str) -> Option<OsString>,
    find_nvcc: impl FnOnce() -> Option<PathBuf>,
) -> io::Result<()> {
    build_fast_suffix_with(
        out,
        root,
        env,
        find_nvcc,
        |nvcc| {
            let out = stripped_cmd(nvcc).arg("--version").output()?;
            if !out.status.success() {
                return Err(io::Error::other("nvcc --version failed"));
            }
            Ok(String::from_utf8_lossy(&out.stdout)
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" "))
        },
        |nvcc, args| {
            let st = stripped_cmd(nvcc).args(args).status()?;
            if st.success() {
                Ok(())
            } else {
                Err(io::Error::other(format!("nvcc failed with {st}")))
            }
        },
        |nvcc, cubin| {
            let bin_dir = nvcc.parent().unwrap_or_else(|| Path::new(""));
            let tool_name = if cfg!(windows) { "cuobjdump.exe" } else { "cuobjdump" };
            let cuobjdump = bin_dir.join(tool_name);
            let hdr = stripped_cmd(&cuobjdump).args(["--dump-elf"]).arg(cubin).output()?;
            if !hdr.status.success() {
                return Err(io::Error::other("cuobjdump --dump-elf failed"));
            }
            let sass = stripped_cmd(&cuobjdump).args(["--dump-sass"]).arg(cubin).output()?;
            if !sass.status.success() {
                return Err(io::Error::other("cuobjdump --dump-sass failed"));
            }
            Ok((
                String::from_utf8_lossy(&hdr.stdout).into_owned(),
                String::from_utf8_lossy(&sass.stdout).into_owned(),
            ))
        },
    )
}

/// Testable suffixed Fast manifest builder with injected discovery, compile, and tool-inspect hooks.
///
/// When `RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS` is unset or empty (generic C6 build), returns
/// immediately with an empty manifest and ZERO invocations of `discover_nvcc`, `nvcc_version`,
/// `run_nvcc`, or `inspect_cubin`.
pub fn build_fast_suffix_with(
    out: &Path,
    root: &Path,
    env: impl Fn(&str) -> Option<OsString>,
    discover_nvcc: impl FnOnce() -> Option<PathBuf>,
    mut nvcc_version: impl FnMut(&Path) -> io::Result<String>,
    mut run_nvcc: impl FnMut(&Path, &[OsString]) -> io::Result<()>,
    mut inspect_cubin: impl FnMut(&Path, &Path) -> io::Result<(String, String)>,
) -> io::Result<()> {
    let target = env("CARGO_CFG_TARGET_OS");
    let is_cuda_target = env("CARGO_FEATURE_CUDA").is_some()
        && matches!(target.as_deref().and_then(OsStr::to_str), Some("linux" | "windows"));
    let suffix_cfg = env("RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS");
    let specs = parse_fast_suffix_archs(suffix_cfg.as_deref())?;
    if !is_cuda_target || specs.is_empty() {
        return publish_fast_manifest(out, &[]);
    }

    let nvcc = discover_nvcc().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "nvcc not found for RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS",
        )
    })?;
    let provenance = nvcc_version(&nvcc)?;
    let compiler_version = parse_nvcc_release_version(&provenance).ok_or_else(|| {
        io::Error::other(format!("could not parse nvcc release version from {provenance:?}"))
    })?;

    let staging = out.join("cuda-fast-cubins.tmp");
    match fs::remove_dir_all(&staging) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }
    fs::create_dir(&staging)?;

    let include_dir = root.join("fast");
    let mut verified = Vec::with_capacity(specs.len());
    for spec in specs {
        let src = root.join(spec.rel_source);
        let cubin_out = staging.join(spec.staged_cubin_name());
        let ptx_out = staging.join(format!("fast_{}_{}.ptx", spec.full_suffix, spec.variant));
        let cubin_args = nvcc_fast_cubin_args(spec, &include_dir, &src, &cubin_out);
        run_nvcc(&nvcc, &cubin_args)?;
        let ptx_args = nvcc_fast_ptx_args(spec, &include_dir, &src, &ptx_out);
        run_nvcc(&nvcc, &ptx_args)?;
        let cubin_bytes = fs::read(&cubin_out)?;
        let ptx_text = fs::read_to_string(&ptx_out)?;
        let (hdr, disasm) = inspect_cubin(&nvcc, &cubin_out)?;
        verify_build_artifacts(spec, compiler_version, &cubin_bytes, &ptx_text, &hdr, &disasm)?;
        let digest = sha256_hex(&cubin_bytes);
        let _ = fs::remove_file(&ptx_out);
        verified.push(VerifiedFastEntry {
            spec,
            compiler_provenance: provenance.clone(),
            compiler_version,
            sha256_hex: digest,
        });
    }

    let published = out.join(FAST_CUBIN_DIR);
    fs::create_dir_all(&published)?;
    for entry in &verified {
        let staged = staging.join(entry.spec.staged_cubin_name());
        let dest = published.join(entry.spec.published_cubin_name(&entry.sha256_hex));
        if dest.try_exists()? {
            if fs::read(&dest)? != fs::read(&staged)? {
                return Err(io::Error::other(format!(
                    "Fast CUBIN contents mismatch: {}",
                    dest.display()
                )));
            }
            fs::remove_file(staged)?;
        } else {
            fs::rename(staged, dest)?;
        }
    }
    let _ = fs::remove_dir(&staging);
    publish_fast_manifest(out, &verified)
}

fn publish_fast_manifest(out: &Path, entries: &[VerifiedFastEntry]) -> io::Result<()> {
    let tmp = out.join("cuda_fast_embedded.rs.tmp");
    {
        let mut f = fs::File::create(&tmp)?;
        writeln!(
            f,
            "// Generated by crates/kernels/build.rs (Fast suffix manifest).\n\
/// Verified architecture-suffixed CUDA Fast embedded CUBIN entry.\n\
#[derive(Clone, Copy, Debug)]\n\
pub struct EmbeddedCudaFastDomain {{\n\
    pub tier: &'static str,\n\
    pub full_suffix: &'static str,\n\
    pub family_tag: &'static str,\n\
    pub variant: &'static str,\n\
    pub entry_symbol: &'static str,\n\
    pub abi_revision: u32,\n\
    pub compiler_provenance: &'static str,\n\
    pub compiler_version: (i32, i32),\n\
    pub image_kind: &'static str,\n\
    pub sha256_hex: &'static str,\n\
    pub bytes: &'static [u8],\n\
}}\n\
pub const EMBEDDED_CUDA_FAST_SUFFIX_DOMAINS: &[EmbeddedCudaFastDomain] = &["
        )?;
        for e in entries {
            let path = format!(
                "{FAST_CUBIN_DIR}/{}",
                e.spec.published_cubin_name(&e.sha256_hex)
            );
            writeln!(
                f,
                "    EmbeddedCudaFastDomain {{ tier: \"fast_t1\", full_suffix: {:?}, family_tag: {:?}, variant: {:?}, entry_symbol: {:?}, abi_revision: {}, compiler_provenance: {:?}, compiler_version: {:?}, image_kind: \"cubin\", sha256_hex: {:?}, bytes: include_bytes!({path:?}) }},",
                e.spec.full_suffix,
                e.spec.family_tag,
                e.spec.variant,
                e.spec.entry_symbol,
                e.spec.abi_revision,
                e.compiler_provenance,
                e.compiler_version,
                e.sha256_hex,
            )?;
        }
        writeln!(f, "];")?;
        f.flush()?;
    }
    fs::rename(tmp, out.join("cuda_fast_embedded.rs"))
}

/// Emit `cuda_fast_sources.rs` cataloging Fast headers and suffixed `.cu` sources for JIT/tests.
pub fn write_fast_sources(out: &Path, root: &Path) -> io::Result<()> {
    let abi_path = std::path::absolute(root.join("fast/fast_dense_abi.cuh"))?;
    let mut f = fs::File::create(out.join("cuda_fast_sources.rs"))?;
    writeln!(
        f,
        "pub const FAST_HEADER_ABI: (&str, &str) = (\"fast_dense_abi.cuh\", include_str!({:?}));",
        abi_path
    )?;
    writeln!(f, "pub const FAST_SUFFIX_SOURCES: &[(&str, &str)] = &[")?;
    for spec in FAST_SUFFIX_SPECS {
        let abs = std::path::absolute(root.join(spec.rel_source))?;
        writeln!(f, "    ({:?}, include_str!({:?})),", spec.full_suffix, abs)?;
    }
    writeln!(f, "];")?;
    f.flush()
}
