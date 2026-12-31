#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
//! Versioned FP-contract check. Run on every macOS/Xcode update and on every new chip
//! BEFORE trusting the rest of the suite:
//!
//!   cargo run --release -p kernels --bin fpcheck            # fast (~1 s)
//!   cargo run --release -p kernels --bin fpcheck -- --full  # + exhaustive 2^32 sweeps (~10 s)
//!
//! Writes docs/fp-baselines/<gpu>__macos-<version>-<build>.txt and exits non-zero if any
//! measured behaviour diverges from `reference::ops` / docs/FP_CONTRACT.md.

#![deny(unsafe_code)]

#[path = "fpcheck/cuda.rs"]
mod cuda;

use kernels::{Context, metal::{Error, Result}, probe};
use std::path::PathBuf;
use std::fmt::Write as _;
use std::process::ExitCode;

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("fpcheck: {e}");
            ExitCode::from(2)
        }
    }
}

const USAGE: &str = "usage: fpcheck [--full] [--out-dir <DIR>] [--cuda-image embedded|ptx-jit|nvrtc]";

#[derive(Debug, Default, Eq, PartialEq)]
struct Options {
    full: bool,
    help: bool,
    out_dir: Option<PathBuf>,
    image: Option<cuda::Image>,
}

fn parse(args: impl IntoIterator<Item = String>) -> Result<Options> {
    let mut opts = Options::default();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => { opts.help = true; break; }
            "--full" => opts.full = true,
            "--out-dir" => {
                let dir = args.next().filter(|dir| !dir.is_empty() && !dir.starts_with("--")).ok_or_else(|| Error::InvalidArgument("--out-dir needs a directory path".into()))?;
                opts.out_dir = Some(dir.into());
            }
            "--cuda-image" => {
                let value = args.next().ok_or_else(|| Error::InvalidArgument("--cuda-image needs embedded, ptx-jit, or nvrtc".into()))?;
                opts.image = Some(cuda::Image::parse(&value)?);
            }
            _ if arg.starts_with("--out-dir=") => {
                let dir = &arg["--out-dir=".len()..];
                if dir.is_empty() {
                    return Err(Error::InvalidArgument("--out-dir needs a directory path".into()));
                }
                opts.out_dir = Some(dir.into());
            }
            _ if arg.starts_with("--cuda-image=") => opts.image = Some(cuda::Image::parse(&arg["--cuda-image=".len()..])?),
            _ => return Err(Error::InvalidArgument(format!("unknown option {arg:?} ({USAGE})"))),
        }
    }
    Ok(opts)
}

fn default_out_dir() -> PathBuf {
    match std::env::var_os("CARGO_MANIFEST_DIR").map(PathBuf::from).filter(|p| p.is_dir()) {
        Some(m) => m.join("../../docs/fp-baselines"),
        None if std::path::Path::new("docs/fp-baselines").is_dir() => PathBuf::from("docs/fp-baselines"),
        None => PathBuf::from("."),
    }
}

fn run() -> Result<ExitCode> {
    let Options { full, help, out_dir, image } = parse(std::env::args().skip(1))?;
    if help {
        println!("{USAGE}");
        return Ok(ExitCode::SUCCESS);
    }
    if let Some(image) = image {
        return cuda::run(image, full, out_dir);
    }
    if kernels::CUDA_BACKEND {
        return Err(Error::InvalidArgument("--cuda-image is required on CUDA builds".into()));
    }
    let ctx = Context::new()?;
    let env = probe::environment(&ctx);

    let mut checks = probe::fast(&ctx)?;
    if full {
        checks.extend(probe::exhaustive(&ctx)?);
    }
    let contracted_without_pragma = probe::contraction_without_pragma(&ctx)?;

    let mut report = String::new();
    let _ = writeln!(report, "# FP contract check ({})", if full { "full" } else { "fast" });
    let _ = writeln!(report, "macOS     : {} ({})", env.macos, env.os_build);
    let _ = writeln!(report, "CPU       : {}", env.cpu);
    let _ = writeln!(report, "GPU       : {}", env.gpu);
    let _ = writeln!(report, "MSL       : {} (runtime-compiled, safe math, precise fns, contract(off))", env.msl_version);
    let _ = writeln!(report, "unix time : {}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
    let _ = writeln!(report);
    let _ = writeln!(report, "{:<34} {:>12} {:>12}  result", "check", "checked", "mismatches");
    for c in &checks {
        let _ = writeln!(report, "{:<34} {:>12} {:>12}  {}", c.name, c.checked, c.mismatches, if c.ok() { "PASS" } else if c.informational() { "INFO (not relied on)" } else { "FAIL" });
        if let (false, Some(e)) = (c.ok(), &c.example) {
            let _ = writeln!(report, "    first: {e}");
        }
    }
    let _ = writeln!(report);
    let _ = writeln!(report, "info: without contract(off) + default options, {contracted_without_pragma}/1048576 x*z+x results were contracted");
    let failed = checks.iter().filter(|c| c.breaks_contract()).count();
    let _ = writeln!(report, "{}", if failed == 0 { "CONTRACT INTACT".to_string() } else { format!("CONTRACT BROKEN: {failed} check(s) failed") });
    print!("{report}");

    let slug = |s: &str| s.chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' { c } else { '-' }).collect::<String>();
    let dir = out_dir.unwrap_or_else(default_out_dir);
    let path = dir.join(format!("{}__macos-{}-{}{}.txt", slug(&env.gpu), env.macos, env.os_build, if full { "" } else { ".fast" }));
    let wrote = match std::fs::create_dir_all(&dir).and_then(|_| std::fs::write(&path, &report)) {
        Ok(()) => {
            println!("wrote {}", path.display());
            true
        }
        Err(e) => {
            eprintln!("error: could not write baseline record {}: {e}", path.display());
            false
        }
    };
    // A --full run exists to produce the committed record, so failing to write it is a failure.
    Ok(if failed == 0 && (wrote || !full) { ExitCode::SUCCESS } else { ExitCode::FAILURE })
}

#[cfg(test)]
mod tests {
    use super::{Options, cuda, parse};
    use std::path::PathBuf;

    #[test]
    fn cuda_image_options_and_refusals() {
        let p = |args: &[&str]| parse(args.iter().map(|s| (*s).into()));
        assert!(p(&["--help"]).unwrap().help);
        assert!(p(&["--cuda-image"]).is_err());
        assert!(p(&["--cuda-image=missing"]).is_err());
        assert!(p(&["--out-dir"]).is_err());
        for (arg, image) in [
            ("embedded", cuda::Image::Embedded),
            ("ptx-jit", cuda::Image::PtxJit),
            ("nvrtc", cuda::Image::Nvrtc),
        ] {
            assert_eq!(p(&["--full", "--cuda-image", arg, "--out-dir", "results"]).unwrap(), Options {
                full: true, help: false, out_dir: Some(PathBuf::from("results")), image: Some(image),
            });
            assert_eq!(p(&["--out-dir=results"]).unwrap().out_dir, Some(PathBuf::from("results")));
            if !kernels::CUDA_BACKEND {
                let err = cuda::run(image, false, None).unwrap_err();
                assert!(matches!(err, kernels::metal::Error::Unsupported(message) if message == "--cuda-image requires a CUDA build"));
            }
        }
    }
}
