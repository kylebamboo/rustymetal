//! T1 decode, D=72 flash prefill, and opt-in `--include-gemm` kernel register-spill check
//! (research-spill-audit memo §4 + Sprint A `gguf-mm-6kib-tile`).
//!
//!   cargo run --release -p rustymetal-kernels --bin spillcheck
//!   cargo run --release -p rustymetal-kernels --bin spillcheck -- --include-gemm
//!   cargo run --release -p rustymetal-kernels --bin spillcheck -- --paged-sealed
//!   cargo run --release -p rustymetal-kernels --bin spillcheck -- --ratchet <fixture_dir>
//!
//! Compiles every listed T1 kernel with `CompileOptions::fast_t1()`, creates its compute
//! pipeline with a non-null reflection out-pointer, and reads `usageFlags` bit 0
//! (`kernelRegisterSpill`) and bit 4 (`kernelThreadInvariantRegisterSpill`). Prints one line
//! per kernel:
//!
//!   <name> kernelRegisterSpill=<0|1> kernelThreadInvariantRegisterSpill=<0|1>
//!
//! Raw mode exits 1 on any spill bit or audited SRAM overage, 2 on a tool error (compile
//! failure, nil reflection, missing `usageFlags` selector), and 0 when the audit passes.
//! Ratchet mode compares both flags against the exact host profile baseline and returns
//! 77 when the profile has no baseline.

#![deny(unsafe_code)]

#[path = "spillcheck/inventory.rs"]
mod inventory;
#[path = "spillcheck/ratchet.rs"]
mod ratchet;
#[path = "spillcheck/reflection.rs"]
mod reflection;

use kernels::Context;
use reflection::reflect;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage: spillcheck [--include-gemm | --paged-sealed | --ratchet <fixture_dir>]";

#[derive(Debug, PartialEq, Eq)]
enum CliAction {
    Run { include_gemm: bool },
    PagedSealed,
    Ratchet(PathBuf),
    Help,
}

fn parse_args<I, S>(args: I) -> std::result::Result<CliAction, String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut include_gemm = false;
    let mut paged = false;
    let mut ratchet = None;
    let mut args = args.into_iter();
    while let Some(raw) = args.next() {
        let a = raw.as_ref();
        if a == "-h" || a == "--help" {
            return Ok(CliAction::Help);
        } else if a == "--include-gemm" {
            include_gemm = true;
        } else if a == "--paged-sealed" {
            paged = true;
        } else if a == "--ratchet" {
            if ratchet.is_some() {
                return Err("spillcheck: --ratchet may only be specified once".into());
            }
            let dir = args.next().filter(|dir| !dir.as_ref().is_empty() && !dir.as_ref().starts_with('-'));
            ratchet = Some(PathBuf::from(dir.ok_or("spillcheck: --ratchet requires <fixture_dir>")?.as_ref()));
        } else {
            return Err(format!("spillcheck: unknown option {a:?} ({USAGE})"));
        }
    }
    if let Some(dir) = ratchet {
        if paged || include_gemm {
            return Err("spillcheck: --ratchet cannot be combined with --include-gemm or --paged-sealed".into());
        }
        return Ok(CliAction::Ratchet(dir));
    }
    match (paged, include_gemm) {
        (false, _) => Ok(CliAction::Run { include_gemm }),
        (true, false) => Ok(CliAction::PagedSealed),
        (true, true) => Err("spillcheck: --paged-sealed cannot be combined with --include-gemm".into()),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(e) => {
            eprintln!("spillcheck: {e}");
            ExitCode::from(2)
        }
    }
}

fn run() -> kernels::metal::Result<ExitCode> {
    let (include_gemm, paged_only) = match parse_args(std::env::args().skip(1)) {
        Ok(CliAction::Help) => {
            println!("{USAGE}");
            return Ok(ExitCode::SUCCESS);
        }
        Ok(CliAction::Run { include_gemm }) => (include_gemm, false),
        Ok(CliAction::PagedSealed) => (false, true),
        Ok(CliAction::Ratchet(dir)) => return Ok(ratchet::run(&dir)),
        Err(msg) => {
            eprintln!("{msg}");
            return Ok(ExitCode::from(2));
        }
    };
    let ctx = Context::new()?;
    let names = inventory::kernel_names(ctx.caps, include_gemm, paged_only)?;
    reflect(&ctx, &names)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use inventory::{contiguous_dyadic_kernel_names, paged_sealed_kernel_names};

    #[test]
    #[cfg(target_os = "macos")]
    fn dyadic_spill_audit_has_zero_spills_and_fits_sram() -> kernels::metal::Result<()> {
        let ctx = Context::new()?;
        let names = paged_sealed_kernel_names().chain(contiguous_dyadic_kernel_names()).collect::<Vec<_>>();
        assert_eq!(reflect(&ctx, &names)?, ExitCode::SUCCESS);
        Ok(())
    }

    #[test]
    fn parse_args_handles_default_include_gemm_help_and_unknown_flags() {
        assert_eq!(parse_args(std::iter::empty::<&str>()), Ok(CliAction::Run { include_gemm: false }));
        assert_eq!(parse_args(["--include-gemm"]), Ok(CliAction::Run { include_gemm: true }));
        assert_eq!(parse_args(["--paged-sealed"]), Ok(CliAction::PagedSealed));
        assert!(parse_args(["--paged-sealed", "--include-gemm"]).is_err());
        assert_eq!(parse_args(["-h"]), Ok(CliAction::Help));
        assert_eq!(parse_args(["--help"]), Ok(CliAction::Help));
        assert_eq!(parse_args(["--include-gemm", "--help"]), Ok(CliAction::Help));
        assert_eq!(
            parse_args(["--bogus"]),
            Err(format!("spillcheck: unknown option \"--bogus\" ({USAGE})"))
        );
        assert_eq!(
            parse_args(["--include-gemm", "extra"]),
            Err(format!("spillcheck: unknown option \"extra\" ({USAGE})"))
        );
    }

    #[test]
    fn parse_args_requires_one_ratchet_directory_and_default_inventory() {
        assert_eq!(parse_args(["--ratchet", "fixtures"]), Ok(CliAction::Ratchet("fixtures".into())));
        assert_eq!(parse_args(["--ratchet"]), Err("spillcheck: --ratchet requires <fixture_dir>".into()));
        assert_eq!(parse_args(["--ratchet", "fixtures", "--ratchet", "other"]),
            Err("spillcheck: --ratchet may only be specified once".into()));
        for option in ["--include-gemm", "--paged-sealed"] {
            assert_eq!(parse_args([option, "--ratchet", "fixtures"]),
                Err("spillcheck: --ratchet cannot be combined with --include-gemm or --paged-sealed".into()));
        }
    }
}
