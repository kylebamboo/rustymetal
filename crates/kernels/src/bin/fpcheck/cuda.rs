use kernels::metal::{Error, Result};
#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
use std::ffi::OsString;
#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
pub(super) const FORCE: &str = "CUDA_FORCE_PTX_JIT";
#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
pub(super) const DISABLE: &str = "CUDA_DISABLE_PTX_JIT";
#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
pub(super) const CHILD: &str = "RUSTYMETAL_FPCHECK_CUDA_CHILD";

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Image {
    Embedded,
    PtxJit,
    Nvrtc,
}

impl Image {
    pub(super) fn parse(value: &str) -> Result<Self> {
        match value {
            "embedded" => Ok(Self::Embedded),
            "ptx-jit" => Ok(Self::PtxJit),
            "nvrtc" => Ok(Self::Nvrtc),
            _ => Err(Error::InvalidArgument(format!(
                "--cuda-image expects embedded, ptx-jit, or nvrtc, got {value:?}"
            ))),
        }
    }

    #[cfg(any(
        test,
        all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
    ))]
    pub(super) const fn name(self) -> &'static str {
        match self {
            Self::Embedded => "embedded",
            Self::PtxJit => "ptx-jit",
            Self::Nvrtc => "nvrtc",
        }
    }
}

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
#[derive(Debug, Eq, PartialEq)]
struct JitControls {
    force: &'static str,
    disable: &'static str,
    child: bool,
}

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
fn child_controls(image: Image, env: impl Fn(&str) -> Option<OsString>) -> Result<JitControls> {
    let forced = env(FORCE);
    let disabled = env(DISABLE);
    let marker = env(CHILD);
    let bad = || {
        Error::InvalidArgument(format!(
            "conflicting CUDA JIT controls for --cuda-image {}",
            image.name()
        ))
    };
    let wanted = match image {
        Image::Embedded => ("0", "1"),
        Image::PtxJit => ("1", "0"),
        Image::Nvrtc => ("0", "0"),
    };
    for (actual, want) in [
        (forced.as_deref(), wanted.0),
        (disabled.as_deref(), wanted.1),
    ] {
        if actual.is_some_and(|value| value != "0" && value != want) {
            return Err(bad());
        }
    }
    if ["CUDA_FORCE_JIT", "CUDA_DISABLE_JIT"]
        .iter()
        .any(|key| env(key).is_some_and(|value| value != "0"))
    {
        return Err(bad());
    }
    let child = marker.is_some();
    if child
        && (marker.as_deref() != Some(image.name().as_ref())
            || forced.as_deref() != Some(wanted.0.as_ref())
            || disabled.as_deref() != Some(wanted.1.as_ref()))
    {
        return Err(bad());
    }
    Ok(JitControls {
        force: wanted.0,
        disable: wanted.1,
        child,
    })
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(super) fn run(image: Image, full: bool, out_dir: Option<PathBuf>) -> Result<ExitCode> {
    use std::fmt::Write as _;

    let controls = child_controls(image, |name| std::env::var_os(name))?;
    if !controls.child {
        let exe = std::env::current_exe().map_err(io_error)?;
        let status = std::process::Command::new(exe)
            .args(std::env::args_os().skip(1))
            .env(CHILD, image.name())
            .env(FORCE, controls.force)
            .env(DISABLE, controls.disable)
            .status()
            .map_err(io_error)?;
        return Ok(ExitCode::from(
            status
                .code()
                .and_then(|code| u8::try_from(code).ok())
                .unwrap_or(2),
        ));
    }
    let ctx = kernels::probe::cuda_context(image.name())?;
    let mut checks = kernels::probe::cuda_fast(&ctx)?;
    if full && checks.iter().all(kernels::probe::Check::ok) {
        checks.extend(kernels::probe::exhaustive(&ctx)?);
    }
    let passed = checks.iter().all(kernels::probe::Check::ok);
    let env = kernels::probe::cuda_provenance(&ctx, image.name())?;
    let evidence = Evidence {
        image,
        sm: &env.sm,
        sha: env!("RUSTYMETAL_FPCHECK_SHA"),
        tree: env!("RUSTYMETAL_FPCHECK_TREE"),
        compiler: &env.compiler,
        exact_sm_cubin: env.exact_sm_cubin,
    };
    let mut report = String::new();
    let _ = writeln!(
        report,
        "# CUDA FP contract ({})",
        if full { "full" } else { "fast" }
    );
    let _ = writeln!(
        report,
        "GPU: {} (sm_{})\nOS/arch: {}/{}\nCUDA Driver API: {}",
        env.gpu,
        env.sm,
        std::env::consts::OS,
        std::env::consts::ARCH,
        env.driver
    );
    let _ = writeln!(
        report,
        "Harness SHA: {}\nBuild tree: {}\nRoute: {}\nCompiler: {}\nFlags: {}\nFlags SHA-256: {}\nImage SHA-256: {}\nSource SHA-256: {}",
        evidence.sha,
        evidence.tree,
        env.artifact,
        env.compiler,
        env.flags,
        env.flags_digest,
        env.image_digest,
        env.source_digest
    );
    if image == Image::Embedded {
        let _ = writeln!(
            report,
            "Exact-SM CUBIN in manifest: {}",
            evidence.exact_sm_cubin
        );
    }
    for check in checks {
        let _ = writeln!(
            report,
            "{}: {} checked, {} mismatches",
            check.name, check.checked, check.mismatches
        );
        if let Some(example) = check.example {
            let _ = writeln!(report, "    {example}");
        }
    }
    print!("{report}");
    let file = format!("CUDA-sm{}-{}-{}.txt", env.sm, env.artifact, env.driver);
    let dir = out_dir.unwrap_or_else(super::default_out_dir);
    if let Some(path) = publish(full && passed, evidence, &dir, &file, &report).map_err(io_error)? {
        println!("wrote {}", path.display());
    }
    Ok(if passed {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub(super) fn run(_: Image, _: bool, _: Option<PathBuf>) -> Result<ExitCode> {
    Err(Error::Unsupported(
        "--cuda-image requires a CUDA build".into(),
    ))
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
fn io_error(error: std::io::Error) -> Error {
    Error::Internal(format!("fpcheck CUDA I/O: {error}"))
}

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
#[derive(Clone, Copy)]
struct Evidence<'a> {
    image: Image,
    sm: &'a str,
    sha: &'a str,
    tree: &'a str,
    compiler: &'a str,
    exact_sm_cubin: bool,
}

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
impl Evidence<'_> {
    fn require_verified(self) -> std::io::Result<()> {
        let refuse = |message| std::io::Error::new(std::io::ErrorKind::InvalidData, message);
        if !matches!(self.sha.len(), 40 | 64) || !self.sha.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(refuse(
                "CUDA baseline requires a known harness SHA. Rebuild fpcheck from a git checkout.",
            ));
        }
        if self.tree != "clean" {
            return Err(refuse(
                "CUDA baseline requires a verified clean build tree. Commit or set aside changes and rebuild fpcheck.",
            ));
        }
        if self.compiler.trim().is_empty() {
            return Err(refuse(
                "CUDA baseline requires a compiler version. Verify that nvcc --version or NVRTC reports a version and rebuild or rerun.",
            ));
        }
        if self.image == Image::Embedded && !self.exact_sm_cubin {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!(
                    "CUDA baseline requires an exact sm_{} CUBIN in the manifest. Rebuild with RUSTYMETAL_CUDA_ARCHS including sm_{}.",
                    self.sm, self.sm
                ),
            ));
        }
        Ok(())
    }
}

#[cfg(any(
    test,
    all(feature = "cuda", any(target_os = "linux", target_os = "windows"))
))]
fn publish(
    certified_run: bool,
    evidence: Evidence<'_>,
    dir: &Path,
    filename: &str,
    report: &str,
) -> std::io::Result<Option<PathBuf>> {
    use std::io::Write as _;
    if !certified_run {
        return Ok(None);
    }
    evidence.require_verified()?;
    std::fs::create_dir_all(dir)?;
    let path = dir.join(filename);
    let tmp = dir.join(format!(".{filename}.{}.tmp", std::process::id()));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)?;
    let flushed = file
        .write_all(report.as_bytes())
        .and_then(|()| file.sync_all());
    drop(file);
    let result = flushed.and_then(|()| std::fs::rename(&tmp, &path));
    if let Err(error) = result {
        let _ = std::fs::remove_file(&tmp);
        return Err(error);
    }
    kernels::metal::sys::fs::sync_dir(dir)?;
    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_ptx_child_controls() {
        for (image, force, disable) in [
            (Image::Embedded, "0", "1"),
            (Image::PtxJit, "1", "0"),
            (Image::Nvrtc, "0", "0"),
        ] {
            assert_eq!(
                child_controls(image, |_| None).unwrap(),
                JitControls {
                    force,
                    disable,
                    child: false
                }
            );
            let env = |key: &str| match key {
                CHILD => Some(image.name().into()),
                FORCE => Some(force.into()),
                DISABLE => Some(disable.into()),
                _ => None,
            };
            assert!(child_controls(image, env).unwrap().child);
        }
        assert!(child_controls(Image::PtxJit, |key| (key == DISABLE).then(|| "1".into())).is_err());
        assert!(child_controls(Image::Embedded, |key| (key == FORCE).then(|| "1".into())).is_err());
        assert!(
            child_controls(Image::Nvrtc, |key| (key == "CUDA_FORCE_JIT")
                .then(|| "1".into()))
            .is_err()
        );
        assert!(
            child_controls(Image::PtxJit, |key| (key == CHILD)
                .then(|| "ptx-jit".into()))
            .is_err()
        );
    }

    #[test]
    fn cuda_baseline_publication() -> std::io::Result<()> {
        let dir = std::env::temp_dir().join(format!("rmx-fpcheck-test-{}", std::process::id()));
        std::fs::create_dir(&dir)?;
        let name = "CUDA-sm100-embedded-12080.txt";
        let dst = dir.join(name);
        let previous = b"previous evidence\n";
        std::fs::write(&dst, previous)?;
        let evidence = Evidence {
            image: Image::Embedded,
            sm: "100",
            sha: "0123456789abcdef0123456789abcdef01234567",
            tree: "clean",
            compiler: "CUDA compilation tools, release 12.8",
            exact_sm_cubin: true,
        };
        assert!(publish(false, evidence, &dir, name, "diagnostic")?.is_none());
        assert_eq!(std::fs::read(&dst)?, previous);
        let missing_dir = dir.join("absent");
        for (unverified, message) in [
            (
                Evidence {
                    sha: "unknown",
                    ..evidence
                },
                "known harness SHA",
            ),
            (
                Evidence {
                    sha: "",
                    ..evidence
                },
                "known harness SHA",
            ),
            (
                Evidence {
                    tree: "dirty",
                    ..evidence
                },
                "verified clean build tree",
            ),
            (
                Evidence {
                    tree: "unknown",
                    ..evidence
                },
                "verified clean build tree",
            ),
            (
                Evidence {
                    compiler: " \t\n",
                    ..evidence
                },
                "compiler version",
            ),
            (
                Evidence {
                    exact_sm_cubin: false,
                    ..evidence
                },
                "exact sm_100 CUBIN",
            ),
        ] {
            let err = publish(true, unverified, &dir, name, "refused").unwrap_err();
            assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
            assert!(err.to_string().contains(message), "{err}");
            assert!(publish(true, unverified, &missing_dir, name, "refused").is_err());
            assert!(!missing_dir.try_exists()?);
            assert_eq!(std::fs::read(&dst)?, previous);
            assert_eq!(std::fs::read_dir(&dir)?.count(), 1);
        }
        for image in [Image::PtxJit, Image::Nvrtc] {
            Evidence {
                image,
                exact_sm_cubin: false,
                ..evidence
            }
            .require_verified()?;
        }
        let blocked = dir.join(format!(".{name}.{}.tmp", std::process::id()));
        std::fs::write(&blocked, "interrupted process")?;
        assert!(publish(true, evidence, &dir, name, "next").is_err());
        assert_eq!(std::fs::read(&dst)?, previous);
        std::fs::remove_file(blocked)?;
        assert_eq!(
            publish(true, evidence, &dir, name, "checked=4294967296")?,
            Some(dst.clone())
        );
        assert_eq!(std::fs::read_to_string(&dst)?, "checked=4294967296");
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }
}
