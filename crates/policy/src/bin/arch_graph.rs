//! CLI generator and strict checker for the workspace architecture layer gate (`policy::arch`).
//!
//! Usage:
//!   cargo run -q -p policy --bin arch_graph -- [--write] [--bless-ratchet] [--slack-pct <N>]
//!   cargo run -q -p policy --bin arch_graph -- --check [--strict]

use policy::arch::{
    analyze_workspace, format_ratchet, load_ratchet, render_markdown, verify_against_ratchet,
};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const RATCHET_REL: &str = "crates/policy/arch_ratchet.txt";
const DOC_REL: &str = "docs/ARCHITECTURE_GRAPH.md";

struct CliOpts {
    write: bool,
    bless_ratchet: bool,
    check: bool,
    strict: bool,
    slack_pct: usize,
    help: bool,
}

fn usage() -> &'static str {
    "Usage: arch_graph [--write] [--bless-ratchet] [--slack-pct <N>] [--check [--strict]] [-h|--help]\n\
     \n\
     Options:\n\
       --write            Write docs/ARCHITECTURE_GRAPH.md from the live workspace\n\
       --bless-ratchet    Write crates/policy/arch_ratchet.txt from the live workspace\n\
       --slack-pct <N>    Headroom percent (rounded up to 50) for max_downward_dag_paths (default: 5)\n\
       --check            Verify ratchet rules and docs/ARCHITECTURE_GRAPH.md freshness\n\
       --strict           With --check, also fail on stale ratchet entries or shrunken max_scc_size\n\
       -h, --help         Print this help message"
}

fn parse_args<I: Iterator<Item = String>>(mut args: I) -> Result<CliOpts, String> {
    let mut opts = CliOpts {
        write: false,
        bless_ratchet: false,
        check: false,
        strict: false,
        slack_pct: 5,
        help: false,
    };
    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            opts.help = true;
        } else if arg == "--write" {
            opts.write = true;
        } else if arg == "--bless-ratchet" {
            opts.bless_ratchet = true;
        } else if arg == "--check" {
            opts.check = true;
        } else if arg == "--strict" {
            opts.strict = true;
        } else if arg == "--slack-pct" {
            let val = args
                .next()
                .ok_or_else(|| "arch_graph: `--slack-pct` requires a non-negative integer value".to_string())?;
            opts.slack_pct = val.parse::<usize>().map_err(|_| {
                format!("arch_graph: invalid `--slack-pct` value `{val}` (expected non-negative integer)")
            })?;
        } else if let Some(val) = arg.strip_prefix("--slack-pct=") {
            opts.slack_pct = val.parse::<usize>().map_err(|_| {
                format!("arch_graph: invalid `--slack-pct` value `{val}` (expected non-negative integer)")
            })?;
        } else {
            return Err(format!("arch_graph: unknown argument `{arg}`\n\n{}", usage()));
        }
    }
    if opts.check && (opts.write || opts.bless_ratchet) {
        return Err(
            "arch_graph: `--check` cannot be combined with `--write` or `--bless-ratchet`"
                .to_string(),
        );
    }
    if opts.strict && !opts.check {
        return Err("arch_graph: `--strict` requires `--check`".to_string());
    }
    Ok(opts)
}

fn workspace_root() -> Result<PathBuf, String> {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .map_err(|e| format!("arch_graph: cannot locate workspace root: {e}"))
}

fn run(opts: CliOpts) -> Result<(), String> {
    if opts.help {
        println!("{}", usage());
        return Ok(());
    }
    let root = workspace_root()?;
    let ratchet_path = root.join(RATCHET_REL);
    let doc_path = root.join(DOC_REL);
    let rep = analyze_workspace(&root)?;

    if opts.bless_ratchet || opts.write {
        if !rep.hard_violations.is_empty() {
            return Err(format!(
                "arch_graph: refusing to write while hard rule violations exist:\n  {}",
                rep.hard_violations.join("\n  ")
            ));
        }
        let ratchet_text = if opts.bless_ratchet {
            let text = format_ratchet(&rep, opts.slack_pct);
            fs::write(&ratchet_path, &text)
                .map_err(|e| format!("arch_graph: write {}: {e}", ratchet_path.display()))?;
            println!(
                "arch_graph: wrote {RATCHET_REL} (max_scc_size={}, downward_dag_paths={}, bridges={})",
                rep.max_scc_size,
                rep.downward_dag_paths,
                rep.ratcheted.len()
            );
            text
        } else {
            fs::read_to_string(&ratchet_path)
                .map_err(|e| format!("arch_graph: read {}: {e}", ratchet_path.display()))?
        };
        if opts.write {
            let ratchet = load_ratchet(&ratchet_text)?;
            let md = render_markdown(&rep, &ratchet);
            fs::write(&doc_path, &md)
                .map_err(|e| format!("arch_graph: write {}: {e}", doc_path.display()))?;
            println!("arch_graph: wrote {DOC_REL}");
        }
        return Ok(());
    }

    if opts.check {
        let ratchet_text = fs::read_to_string(&ratchet_path)
            .map_err(|e| format!("arch_graph: read {}: {e}", ratchet_path.display()))?;
        let ratchet = load_ratchet(&ratchet_text)?;
        let mut violations = verify_against_ratchet(&rep, &ratchet, opts.strict);
        let expected_md = render_markdown(&rep, &ratchet);
        match fs::read_to_string(&doc_path) {
            Ok(actual_md) if actual_md == expected_md => {}
            Ok(_) => violations.push(format!(
                "{DOC_REL} is out of date; refresh with `make arch-graph` (or `cargo run -p policy --bin arch_graph -- --write`)"
            )),
            Err(e) => violations.push(format!(
                "missing or unreadable {DOC_REL} ({e}); generate with `make arch-graph` (or `cargo run -p policy --bin arch_graph -- --write`)"
            )),
        }
        if !violations.is_empty() {
            return Err(format!(
                "arch_graph: check failed ({} violation(s)):\n  {}",
                violations.len(),
                violations.join("\n  ")
            ));
        }
        println!(
            "arch_graph: OK (edges={}, max_scc_size={}/{}, downward_dag_paths={}/{}, bridges={}/{})",
            rep.module_edges.len(),
            rep.max_scc_size,
            ratchet.max_scc_size,
            rep.downward_dag_paths,
            ratchet.max_downward_dag_paths,
            rep.ratcheted.len(),
            ratchet.allowed.len()
        );
        return Ok(());
    }

    println!(
        "arch_graph: crate_edges={}, module_edges={}, max_scc_size={}, downward_dag_paths={}, shortcuts={}, ratcheted={}, hard_violations={}",
        rep.crate_edges.len(),
        rep.module_edges.len(),
        rep.max_scc_size,
        rep.downward_dag_paths,
        rep.downward_shortcut_count,
        rep.ratcheted.len(),
        rep.hard_violations.len()
    );
    if !rep.hard_violations.is_empty() {
        return Err(format!(
            "arch_graph: hard violations:\n  {}",
            rep.hard_violations.join("\n  ")
        ));
    }
    Ok(())
}

fn main() -> ExitCode {
    let opts = match parse_args(std::env::args().skip(1)) {
        Ok(o) => o,
        Err(msg) => {
            eprintln!("{msg}");
            return ExitCode::FAILURE;
        }
    };
    match run(opts) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("{msg}");
            ExitCode::FAILURE
        }
    }
}
