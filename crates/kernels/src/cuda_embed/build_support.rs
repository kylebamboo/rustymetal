//! Shared by the build script and CPU-only tests.

#[path = "digest.rs"]
mod digest;

pub(super) use digest::sha256_hex;

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(crate) const DEFAULT_ARCHS: &str = "sm_80,sm_86,sm_89,sm_90,sm_120";
const FATBIN_DIR: &str = "cuda-fatbins";
const MISSING_NVCC: &str = "nvcc not found (set CUDA_PATH or NVCC; set RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1 for non-release check builds)";
const RELEASE_OVERRIDE: &str = "RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY=1 is forbidden for release builds";

#[derive(Clone, Copy)]
pub(super) enum Tier {
    ExactT2,
    FastT1,
}

impl Tier {
    fn prefix(self) -> &'static str {
        match self {
            Self::ExactT2 => "t2",
            Self::FastT1 => "t1",
        }
    }
}

pub(super) struct Source {
    path: PathBuf,
    name: String,
    tier: Tier,
}

impl Source {
    fn staged_name(&self) -> String {
        format!("{}_{}.fatbin", self.tier.prefix(), self.name)
    }

    fn published_name(&self, digest: &str) -> String {
        format!("{}_{digest}.fatbin", self.tier.prefix())
    }
}

pub(super) fn build(
    out: &Path,
    root: &Path,
    env: impl Fn(&str) -> Option<OsString>,
    mut track_compiler: impl FnMut(&Path),
) -> io::Result<()> {
    build_with(
        out,
        root,
        env,
        |nvcc| {
            let works = nvcc_command(nvcc)
                .arg("--version")
                .output()
                .is_ok_and(|o| o.status.success());
            if works {
                track_compiler(nvcc);
            }
            works
        },
        |nvcc, args| {
            let status = nvcc_command(nvcc).args(args).status()?;
            if status.success() {
                Ok(())
            } else {
                Err(io::Error::other(format!(
                    "{} failed with {status}",
                    nvcc.display()
                )))
            }
        },
    )
}

pub(super) fn build_with(
    out: &Path,
    root: &Path,
    env: impl Fn(&str) -> Option<OsString>,
    probe: impl FnMut(&Path) -> bool,
    mut compile: impl FnMut(&Path, &[OsString]) -> io::Result<()>,
) -> io::Result<()> {
    let target = env("CARGO_CFG_TARGET_OS");
    if env("CARGO_FEATURE_CUDA").is_none()
        || !matches!(
            target.as_deref().and_then(OsStr::to_str),
            Some("linux" | "windows")
        )
    {
        return publish_manifest(out, &[], false, "", &[]);
    }
    let allow_nvrtc = env("RUSTYMETAL_CUDA_ALLOW_NVRTC_ONLY").as_deref() == Some(OsStr::new("1"));
    if allow_nvrtc && env("PROFILE").as_deref() == Some(OsStr::new("release")) {
        return Err(io::Error::other(RELEASE_OVERRIDE));
    }
    let arch_config = env("RUSTYMETAL_CUDA_ARCHS");
    let archs = parse_archs(arch_config.as_deref())?;
    let windows_host = cfg!(windows);
    let Some(nvcc) = find_nvcc(env, windows_host, probe) else {
        return if allow_nvrtc {
            publish_manifest(out, &[], true, "", &[])
        } else {
            Err(io::Error::new(io::ErrorKind::NotFound, MISSING_NVCC))
        };
    };

    let sources = sources(root)?;
    if sources.is_empty() {
        return publish_manifest(out, &[], false, "", &[]);
    }
    // The previous manifest still points to the previous fatbins if compilation fails.
    let staging = out.join("cuda-fatbins.tmp");
    match fs::remove_dir_all(&staging) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    fs::create_dir(&staging)?;
    let mut entries = Vec::with_capacity(sources.len());
    for source in sources {
        let output = staging.join(source.staged_name());
        let args = nvcc_args(source.tier, &archs, &source.path, &output);
        compile(&nvcc, &args)
            .map_err(|error| io::Error::other(format!("{}: {error}", source.path.display())))?;
        let bytes = fs::read(&output)?;
        if bytes.is_empty() {
            return Err(io::Error::other(format!(
                "empty fatbin: {}",
                output.display()
            )));
        }
        entries.push((source, sha256_hex(&bytes)));
    }
    // Keep every file reachable from the old manifest intact until the new one commits.
    let published = out.join(FATBIN_DIR);
    fs::create_dir_all(&published)?;
    for (source, digest) in &entries {
        let staged = staging.join(source.staged_name());
        let destination = published.join(source.published_name(digest));
        if destination.try_exists()? {
            if fs::read(&destination)? != fs::read(&staged)? {
                return Err(io::Error::other(format!(
                    "fatbin contents do not match: {}",
                    destination.display()
                )));
            }
            fs::remove_file(staged)?;
        } else {
            fs::rename(staged, destination)?;
        }
    }
    fs::remove_dir(staging)?;
    let compiler = nvcc_command(&nvcc)
        .arg("--version")
        .output()
        .ok()
        .filter(|output| output.status.success())
        .map_or_else(String::new, |output| normalize_compiler(&String::from_utf8_lossy(&output.stdout)));
    publish_manifest(out, &entries, false, &compiler, &archs)
}

pub(super) fn normalize_compiler(version: &str) -> String {
    version.split_whitespace().collect::<Vec<_>>().join(" ")
}

pub(super) fn find_nvcc(
    env: impl Fn(&str) -> Option<OsString>,
    windows_host: bool,
    mut probe: impl FnMut(&Path) -> bool,
) -> Option<PathBuf> {
    let basename = if windows_host { "nvcc.exe" } else { "nvcc" };
    let path = env("PATH").unwrap_or_default();
    let dirs: Vec<_> = std::env::split_paths(&path)
        .filter(|dir| dir.is_absolute())
        .collect();
    let mut candidates = Vec::new();
    if let Some(explicit) = env("NVCC").map(PathBuf::from) {
        if explicit.is_absolute() {
            candidates.push(explicit);
        } else if let Some(name) = explicit
            .file_name()
            .filter(|name| *name == explicit.as_os_str())
        {
            let name = if windows_host && explicit.extension().is_none() {
                explicit.with_extension("exe").into_os_string()
            } else {
                name.to_owned()
            };
            candidates.extend(dirs.iter().map(|dir| dir.join(&name)));
        } else if explicit.file_name().is_some()
            && let Ok(path) = std::path::absolute(explicit)
        {
            // Only the user-specified NVCC path may be relative to the build's directory.
            candidates.push(path);
        }
    }
    candidates.extend(
        ["CUDA_PATH", "CUDA_HOME"]
            .into_iter()
            .filter_map(|name| env(name).map(PathBuf::from))
            .filter(|root| root.is_absolute())
            .map(|root| root.join("bin").join(basename)),
    );
    candidates.extend(dirs.iter().map(|dir| dir.join(basename)));
    let mut seen = HashSet::new();
    candidates
        .into_iter()
        .find(|path| seen.insert(path.clone()) && probe(path))
}

pub(super) fn nvcc_command(nvcc: &Path) -> Command {
    let mut command = Command::new(nvcc);
    command
        .env_remove("NVCC_PREPEND_FLAGS")
        .env_remove("NVCC_APPEND_FLAGS");
    command
}

pub(super) fn parse_archs(value: Option<&OsStr>) -> io::Result<Vec<&str>> {
    let invalid = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "RUSTYMETAL_CUDA_ARCHS must be a comma-separated list of sm_<digits>",
        )
    };
    let value = match value {
        Some(value) => value.to_str().ok_or_else(invalid)?,
        None => DEFAULT_ARCHS,
    };
    let mut archs = Vec::new();
    for arch in value.split(',') {
        let digits = arch.strip_prefix("sm_").ok_or_else(invalid)?;
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        if !archs.contains(&digits) {
            archs.push(digits);
        }
    }
    Ok(archs)
}

pub(super) fn nvcc_args(tier: Tier, archs: &[&str], source: &Path, output: &Path) -> Vec<OsString> {
    let flags: &[&str] = match tier {
        Tier::ExactT2 => &[
            "--fmad=false",
            "--ftz=true",
            "--prec-div=true",
            "--prec-sqrt=true",
            "-DRX_CUDA_EXACT=1",
        ],
        Tier::FastT1 => &["--use_fast_math", "-DRX_CUDA_FAST=1"],
    };
    let mut args: Vec<OsString> = ["--fatbin", "-std=c++17", "--compress-mode=size"]
        .into_iter()
        .chain(flags.iter().copied())
        .map(OsString::from)
        .collect();
    args.extend(["-gencode".into(), "arch=compute_80,code=compute_80".into()]);
    for arch in archs {
        args.extend([
            "-gencode".into(),
            format!("arch=compute_{arch},code=sm_{arch}").into(),
        ]);
    }
    args.extend(["-o".into(), output.into(), source.into()]);
    args
}

fn sources(root: &Path) -> io::Result<Vec<Source>> {
    let mut found = Vec::new();
    let mut outputs = HashSet::new();
    for (dir, tier) in [
        (root.to_path_buf(), Tier::ExactT2),
        (root.join("fast"), Tier::FastT1),
    ] {
        let entries = match fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            let path = entry.path();
            if path.extension() != Some(OsStr::new("cu")) || !entry.file_type()?.is_file() {
                continue;
            }
            let name = path
                .file_stem()
                .and_then(OsStr::to_str)
                .filter(|name| {
                    !name.is_empty()
                        && !name.ends_with(['.', ' '])
                        && !name
                            .chars()
                            .any(|c| c.is_control() || "\\<>:\"/|?*".contains(c))
                })
                .ok_or_else(|| {
                    io::Error::other(format!("invalid CUDA domain: {}", path.display()))
                })?;
            let source = Source {
                name: name.into(),
                path,
                tier,
            };
            if !outputs.insert(source.staged_name().to_lowercase()) {
                return Err(io::Error::other(format!(
                    "duplicate CUDA fatbin: {}",
                    source.staged_name()
                )));
            }
            found.push(source);
        }
    }
    found.sort_by_cached_key(|source| match source.tier {
        Tier::ExactT2 => format!("{}.cu", source.name),
        Tier::FastT1 => format!("fast/{}.cu", source.name),
    });
    Ok(found)
}

fn publish_manifest(out: &Path, entries: &[(Source, String)], nvrtc_only: bool, compiler: &str, archs: &[&str]) -> io::Result<()> {
    let temporary = out.join("cuda_embedded.rs.tmp");
    {
        let mut file = fs::File::create(&temporary)?;
        writeln!(file, "pub const CUDA_NVRTC_ONLY: bool = {nvrtc_only};")?;
        writeln!(file, "pub const EMBEDDED_CUDA_COMPILER: &str = {compiler:?};")?;
        // These -gencode targets were emitted for every successfully built domain.
        let native_sms: Vec<_> = archs.iter().map(|arch| format!("sm_{arch}")).collect();
        writeln!(file, "pub const EMBEDDED_CUDA_NATIVE_SMS: &[&str] = &{native_sms:?};")?;
        let flags = nvcc_args(Tier::ExactT2, archs, Path::new("source"), Path::new("image"));
        let flags = flags[..flags.len() - 3].iter().map(|flag| flag.to_string_lossy()).collect::<Vec<_>>().join(" ");
        writeln!(file, "pub const EMBEDDED_CUDA_EXACT_FLAGS: &str = {flags:?};")?;
        write_manifest(&mut file, entries)?;
        file.flush()?;
    }
    fs::rename(temporary, out.join("cuda_embedded.rs"))?;
    if let Err(error) = prune_fatbins(&out.join(FATBIN_DIR), entries) {
        println!("cargo:warning=crates/kernels: could not remove stale CUDA fatbins: {error}");
    }
    Ok(())
}

fn prune_fatbins(dir: &Path, entries: &[(Source, String)]) -> io::Result<()> {
    let files = match fs::read_dir(dir) {
        Ok(files) => files,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error),
    };
    let live: HashSet<_> = entries
        .iter()
        .map(|(source, digest)| OsString::from(source.published_name(digest)))
        .collect();
    for file in files {
        let file = file?;
        if file.path().extension() == Some(OsStr::new("fatbin"))
            && file.file_type()?.is_file()
            && !live.contains(&file.file_name())
        {
            fs::remove_file(file.path())?;
        }
    }
    Ok(())
}

pub(super) fn write_manifest(mut out: impl Write, entries: &[(Source, String)]) -> io::Result<()> {
    write!(
        out,
        "// Generated by crates/kernels/build.rs.\n\
/// CUDA floating-point compiler tier.\n\
#[derive(Clone, Copy, Debug, Eq, PartialEq)]\n\
pub enum EmbeddedCudaTier {{\n    ExactT2,\n    FastT1,\n}}\n\
/// An embedded CUDA module and its build metadata.\n\
#[derive(Clone, Copy, Debug)]\n\
pub struct EmbeddedCudaDomain {{\n    pub name: &'static str,\n    pub tier: EmbeddedCudaTier,\n    pub sha256_hex: &'static str,\n    pub bytes: &'static [u8],\n}}\n"
    )?;
    writeln!(
        out,
        "pub const EMBEDDED_FATBINS_PRESENT: bool = {};",
        !entries.is_empty()
    )?;
    write!(
        out,
        "pub const EMBEDDED_CUDA_DOMAINS: &[EmbeddedCudaDomain] = &["
    )?;
    for (source, digest) in entries {
        let tier = match source.tier {
            Tier::ExactT2 => "ExactT2",
            Tier::FastT1 => "FastT1",
        };
        let path = format!("{FATBIN_DIR}/{}", source.published_name(digest));
        write!(
            out,
            "\n    EmbeddedCudaDomain {{ name: {:?}, tier: EmbeddedCudaTier::{tier}, sha256_hex: {digest:?}, bytes: include_bytes!({path:?}) }},",
            source.name
        )?;
    }
    if !entries.is_empty() {
        writeln!(out)?;
    }
    writeln!(out, "];")
}

/// The same tracked files are available to explicit NVRTC probes and dev-only stub builds.
pub(super) fn write_sources(out: &Path, root: &Path) -> io::Result<()> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(root)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_file() && matches!(path.extension().and_then(OsStr::to_str), Some("cu" | "cuh")) {
            paths.push(path);
        }
    }
    paths.sort();
    let mut file = fs::File::create(out.join("cuda_sources.rs"))?;
    writeln!(file, "const FILES: &[(&str, &str)] = &[")?;
    for path in paths {
        let absolute = std::path::absolute(&path)?;
        writeln!(file, "    ({:?}, include_str!({:?})),", path.file_name().and_then(OsStr::to_str).unwrap_or_default(), absolute)?;
    }
    writeln!(file, "];")
}
