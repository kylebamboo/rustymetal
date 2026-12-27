//! Shared subcommand dispatch for `rustymetal wsp <subcmd>` and `cargo run --example wsp -- <subcmd>`.

#[path = "../wsp_cache_prelude.rs"]
mod wsp_cache_prelude;
#[path = "../wsp_discover.rs"]
mod wsp_discover;
#[path = "../wsp_tune_loop.rs"]
mod wsp_tune_loop;

use super::{
    HELP, apply_edits, auto_deloop, build_cov, die_usage, edit, edit_nullspace,
    edit_preflight::parse_edit_args, export, implant, parse_auto_deloop, probe_depth, unlearn,
    verify_quant,
};
use rustymetal::Result;

pub fn run_cli(args: Vec<String>) -> Result<()> {
    let Some(sub) = args.first() else {
        die_usage("missing wsp subcommand (expected auto-deloop, edit, build-cov, unlearn, probe-depth, implant, discover, cache-prelude, tune-loop, apply-edits, export, or verify-quant)");
    };
    match sub.as_str() {
        "-h" | "--help" => {
            println!("{HELP}");
            return Ok(());
        }
        "cache-prelude" | "cache_prelude" => {
            wsp_cache_prelude::run_cli(args[1..].to_vec());
            return Ok(());
        }
        "discover" => {
            wsp_discover::run_cli(args[1..].to_vec());
            return Ok(());
        }
        "tune-loop" | "tune_loop" => {
            wsp_tune_loop::run_cli(args[1..].to_vec());
            return Ok(());
        }
        _ => {}
    }
    let ple_command = matches!(
        sub.as_str(),
        "edit" | "auto-deloop" | "build-cov" | "unlearn" | "probe-depth" | "implant" | "apply-edits"
    );
    if ple_command && args[1..].iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return Ok(());
    }
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut filtered = Vec::new();
    let mut rest = args[1..].iter();
    while let Some(arg) = rest.next() {
        if ple_command && rustymetal::offload::cli::is_ple_offload_flag(arg) {
            rustymetal::offload::cli::parse_ple_offload_flag(arg, || rest.next().cloned(), &mut offload)
                .unwrap_or_else(|e| die_usage(&e.to_string()));
        } else {
            filtered.push(arg.clone());
        }
    }
    rustymetal::offload::cli::validate_cli_combinations(
        &offload, false, filtered.iter().any(|arg| arg == "--cpu"),
    )
    .unwrap_or_else(|e| die_usage(&e));
    match sub.as_str() {
        "auto-deloop" => edit_nullspace::map_path1_cli_err(auto_deloop::run(&parse_auto_deloop(&filtered), &offload)),
        "edit" => edit_nullspace::map_path1_cli_err(edit::run(&mut parse_edit_args(&filtered), &offload)),
        "build-cov" => edit_nullspace::map_path1_cli_err(build_cov::run(&build_cov::parse(&filtered), &offload)),
        "unlearn" => edit_nullspace::map_path1_cli_err(unlearn::run(&unlearn::parse(&filtered), &offload)),
        "probe-depth" => edit_nullspace::map_path1_cli_err(probe_depth::run(&probe_depth::parse(&filtered), &offload)),
        "implant" => edit_nullspace::map_path1_cli_err(implant::run(&implant::parse(&filtered), &offload)),
        "apply-edits" => edit_nullspace::map_path1_cli_err(apply_edits::run(&apply_edits::parse(&filtered), &offload)),
        "export" => export::run(&export::parse(&filtered)),
        "verify-quant" => verify_quant::run(&verify_quant::parse(&filtered)),
        other => die_usage(&format!("unknown wsp subcommand {other:?}")),
    }
}
