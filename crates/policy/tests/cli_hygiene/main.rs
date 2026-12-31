#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Mechanical CLI hygiene policy checks (`std`-only, `< 0.5 s`):
//! 1. Every parsed long `--flag` across the 10 primary CLI commands appears in its explicit `HELP`
//!    constant(s) (with a shrinking allowlist that fails on stale entries).
//! 2. Every parsed long `--flag` in `examples/serve/main.rs` is accounted for in `src/serve/config.rs`
//!    (`MODELS_CONFIG_CLI_FLAGS`, `models_config_field`, or shrinking allowlist), and every
//!    `models_config_field` JSON key is actually read via JSON accessors in `apply_model_fields`,
//!    `parse_router_config_json`, or `apply_models_config_sampling_defaults`.
//! 3. Duplication & parallel-knob ratchets with exact per-file flag-set + occurrence budgets for
//!    offload flags and `--wsp-patch` / `--allow-routed-experts`, plus a hard ban on
//!    `"--lowrank-edit"` across production files (skipping external tests only when declared under
//!    `#[cfg(test)] mod <name>;`).

mod analysis;
mod scanner;

use analysis::{extract_json_lookup_keys, find_cfg_test_files};
use scanner::{
    contains_flag_token, decode_string_literal, extract_flag_consts, extract_fn_body,
    extract_help_consts, extract_parsed_long_flag_counts, extract_parsed_long_flags,
    extract_parsed_long_flags_with_consts, find_const_items, help_documents_flag, non_test_code,
    skip_char_literal, split_outside_quotes,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

type RatchetBudget<'a> = (&'a str, &'a [(&'a str, usize)]);

fn root() -> PathBuf {
    policy::workspace_root()
}

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let p = entry.unwrap().path();
        if p.is_dir() {
            if !p.file_name().is_some_and(|n| n == "target" || n == ".git") {
                rs_files(&p, out);
            }
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn rel(p: &Path) -> String {
    p.strip_prefix(root()).unwrap().to_string_lossy().replace('\\', "/")
}

fn report(violations: Vec<String>, rule: &str) {
    assert!(violations.is_empty(), "{rule}:\n  {}", violations.join("\n  "));
}

fn check_command_help(
    cmd: &str,
    codes: &[&str],
    help: &str,
    allowlist: &[&str],
    flag_consts: &BTreeMap<String, String>,
) -> Vec<String> {
    let mut parsed = BTreeSet::new();
    for text in codes {
        parsed.extend(extract_parsed_long_flags_with_consts(&non_test_code(text), flag_consts));
    }
    let allow: BTreeSet<&str> = allowlist.iter().copied().collect();
    let mut v = Vec::new();
    for flag in &parsed {
        if !help_documents_flag(help, flag) && !allow.contains(flag.as_str()) {
            v.push(format!("{cmd}: parsed flag {flag} missing from HELP"));
        }
    }
    for &entry in allowlist {
        if !parsed.contains(entry) {
            v.push(format!("{cmd}: stale allowlist entry {entry} (no longer parsed)"));
        } else if help_documents_flag(help, entry) {
            v.push(format!("{cmd}: stale allowlist entry {entry} (now documented in HELP)"));
        }
    }
    v
}

fn check_serve_config_parity(
    serve_main_text: &str,
    config_rs_text: &str,
    sampling_io_text: &str,
    no_models_config_allowlist: &[&str],
) -> Vec<String> {
    let serve_code = non_test_code(serve_main_text);
    let config_code = non_test_code(config_rs_text);
    let sampling_code = non_test_code(sampling_io_text);

    let cli_flags_item = find_const_items(&config_code)
        .into_iter()
        .find(|item| item.brace_depth == 0 && item.name == "MODELS_CONFIG_CLI_FLAGS")
        .expect("MODELS_CONFIG_CLI_FLAGS not found");
    let cli_flags = extract_parsed_long_flags(&config_code[cli_flags_item.start..cli_flags_item.end]);

    let mcf_body = extract_fn_body(&config_code, "models_config_field");
    let (mut mapped_flags, mut field_keys) = (BTreeSet::new(), BTreeSet::new());
    for arm in split_outside_quotes(mcf_body, b',') {
        let Some((lhs, rhs)) = arm.split_once("=>") else { continue };
        let lhs_flags = extract_parsed_long_flags(lhs);
        if lhs_flags.is_empty() {
            continue;
        }
        mapped_flags.extend(lhs_flags);
        let rb = rhs.as_bytes();
        let mut j = 0;
        while j < rb.len() {
            if let Some(next) = skip_char_literal(rb, j) {
                j = next;
            } else if let Some((key, _)) = decode_string_literal(rhs, j) {
                field_keys.insert(key);
                break;
            } else {
                j += 1;
            }
        }
    }

    let mut serve_flags = extract_parsed_long_flags(&serve_code);
    serve_flags.remove("--help");
    let allow: BTreeSet<&str> = no_models_config_allowlist.iter().copied().collect();
    let mut v = Vec::new();
    for flag in &serve_flags {
        if !cli_flags.contains(flag) && !mapped_flags.contains(flag) && !allow.contains(flag.as_str()) {
            v.push(format!("serve/main.rs: {flag} missing from MODELS_CONFIG_CLI_FLAGS / models_config_field"));
        }
    }
    for &entry in no_models_config_allowlist {
        if !serve_flags.contains(entry) {
            v.push(format!("SERVE_NO_MODELS_CONFIG_ALLOWLIST: stale {entry} (not parsed in serve/main.rs)"));
        } else if cli_flags.contains(entry) || mapped_flags.contains(entry) {
            v.push(format!("SERVE_NO_MODELS_CONFIG_ALLOWLIST: stale {entry} (now mapped in serve/config.rs)"));
        }
    }

    let apply_keys = extract_json_lookup_keys(
        extract_fn_body(&config_code, "apply_model_fields"),
        &["obj"],
        false,
    );
    let router_keys = extract_json_lookup_keys(
        extract_fn_body(&config_code, "parse_router_config_json"),
        &["root", "item"],
        false,
    );
    let sampling_keys = extract_json_lookup_keys(
        extract_fn_body(&sampling_code, "apply_models_config_sampling_defaults"),
        &[],
        true,
    );
    for key in &field_keys {
        let found = if let Some(sub) = key.strip_prefix("models[].") {
            router_keys.contains(sub)
        } else if let Some(sub) = key.strip_prefix("sampling_defaults.") {
            sampling_keys.contains(sub)
        } else {
            apply_keys.contains(key.as_str())
        };
        if !found {
            v.push(format!("serve/config.rs: models_config_field key \"{key}\" unhandled in apply_model_fields / sampling_defaults"));
        }
    }
    v
}

fn check_flag_ratchet(
    label: &str,
    path: &str,
    target_flags: &[&str],
    counts: &BTreeMap<String, usize>,
    budgets: &BTreeMap<&str, BTreeMap<&str, usize>>,
    seen_files: &mut BTreeSet<String>,
    v: &mut Vec<String>,
) {
    let actual: BTreeMap<&str, usize> = target_flags
        .iter()
        .filter_map(|&f| counts.get(f).copied().filter(|&n| n > 0).map(|n| (f, n)))
        .collect();
    if actual.is_empty() {
        return;
    }
    seen_files.insert(path.to_string());
    let Some(file_budget) = budgets.get(path) else {
        v.push(format!("{path}: raw {label} flag(s) {actual:?} outside ratcheted files"));
        return;
    };
    for (&flag, &cnt) in &actual {
        let allowed = file_budget.get(flag).copied().unwrap_or(0);
        if cnt > allowed {
            v.push(format!("{path}: {label} flag {flag} count {cnt} exceeds ratchet budget {allowed}"));
        }
    }
    for (&flag, &allowed) in file_budget {
        let cnt = actual.get(flag).copied().unwrap_or(0);
        if cnt < allowed {
            v.push(format!("{label}: {path} {flag} shrank from {allowed} to {cnt}; lower ratchet budget"));
        }
    }
}

fn to_budget_map<'a>(rows: &[RatchetBudget<'a>]) -> BTreeMap<&'a str, BTreeMap<&'a str, usize>> {
    rows.iter()
        .map(|&(p, flags)| {
            let map: BTreeMap<&'a str, usize> = flags
                .iter()
                .map(|&(f, n)| {
                    assert!(n > 0, "ratchet budget for {p} {f} must be > 0");
                    (f, n)
                })
                .collect();
            (p, map)
        })
        .collect()
}

fn check_duplication_and_parallel_knobs(
    sources: &[(String, String)],
    offload_owner: Option<&str>,
    offload_budgets: &[RatchetBudget<'_>],
    wsp_patch_budgets: &[RatchetBudget<'_>],
) -> Vec<String> {
    const OFFLOAD_FLAGS: &[&str] = &["--offload-embed", "--offload", "--mem-budget", "--mem-budget-mib", "--moe-cache-mib", "--pin-moe-layers"];
    const WSP_PATCH_FLAGS: &[&str] = &["--wsp-patch", "--allow-routed-experts"];

    let cfg_test_files = find_cfg_test_files(sources);
    let offload_map = to_budget_map(offload_budgets);
    let wsp_map = to_budget_map(wsp_patch_budgets);
    let (mut offload_seen, mut wsp_seen, mut v) = (BTreeSet::new(), BTreeSet::new(), Vec::new());

    for (path, raw) in sources {
        if cfg_test_files.contains(path) {
            continue;
        }
        let code = non_test_code(raw);
        if code.contains("--lowrank-edit") {
            v.push(format!("{path}: forbidden \"--lowrank-edit\" (extend --wsp-patch instead)"));
        }
        let counts = extract_parsed_long_flag_counts(&code);
        if offload_owner == Some(path.as_str()) {
            if !OFFLOAD_FLAGS.iter().any(|&f| counts.contains_key(f)) {
                v.push(format!("OFFLOAD_OWNER: stale owner exemption {path} (no offload flags)"));
            }
        } else {
            check_flag_ratchet("OFFLOAD_RATCHET", path, OFFLOAD_FLAGS, &counts, &offload_map, &mut offload_seen, &mut v);
        }
        check_flag_ratchet("WSP_PATCH_RATCHET", path, WSP_PATCH_FLAGS, &counts, &wsp_map, &mut wsp_seen, &mut v);
    }
    for &(entry, _) in offload_budgets {
        if !offload_seen.contains(entry) {
            v.push(format!("OFFLOAD_RATCHET: stale entry {entry}"));
        }
    }
    for &(entry, _) in wsp_patch_budgets {
        if !wsp_seen.contains(entry) {
            v.push(format!("WSP_PATCH_RATCHET: stale entry {entry}"));
        }
    }
    v
}

fn read_rel(path: &str) -> String {
    fs::read_to_string(root().join(path)).unwrap_or_else(|e| panic!("read {path}: {e}"))
}

#[test]
fn cli_help_documents_every_parsed_long_flag() {
    let cli_flags = extract_flag_consts(&non_test_code(&read_rel("crates/rustymetal/src/bin/cli/flags.rs")));
    assert_eq!(
        cli_flags.get("MODELS_DIR").map(String::as_str),
        Some("--models-dir"),
        "expected top-level flags::MODELS_DIR in bin/cli/flags.rs"
    );
    let offload_cli = read_rel("crates/rustymetal/src/offload/cli.rs");
    let extent_cli = read_rel("crates/rustymetal/src/extent/cli.rs");
    let serve_main = read_rel("crates/rustymetal/examples/serve/main.rs");
    let serve_cli = read_rel("crates/rustymetal/examples/serve/cli.rs");
    let gen_cli = read_rel("crates/rustymetal/examples/generate/cli.rs");
    let gen_main = read_rel("crates/rustymetal/examples/generate/main.rs");
    let lora_train = read_rel("crates/rustymetal/examples/lora_train.rs");
    let draft_train = read_rel("crates/rustymetal/examples/draft_train.rs");
    let dpo_train = read_rel("crates/rustymetal/examples/dpo_train.rs");
    let rl_train = read_rel("crates/rustymetal/examples/rl_train.rs");
    let rl_flags = read_rel("crates/rustymetal/examples/rl_train_support/args.rs");
    let full_train = read_rel("crates/rustymetal/examples/full_train.rs");
    let wsp_help_src = read_rel("crates/rustymetal/examples/wsp/help.rs");
    let wsp_mods: Vec<String> = [
        "main.rs", "edit_preflight.rs", "build_cov.rs", "unlearn.rs", "probe_depth.rs",
        "implant.rs", "apply_edits.rs", "export.rs", "verify_quant.rs",
    ]
    .iter()
    .map(|f| read_rel(&format!("crates/rustymetal/examples/wsp/{f}")))
    .collect();
    let wsp_tune_loop = read_rel("crates/rustymetal/examples/wsp_tune_loop.rs");
    let wsp_discover = read_rel("crates/rustymetal/examples/wsp_discover.rs");
    let wsp_cache = read_rel("crates/rustymetal/examples/wsp_cache_prelude.rs");
    let daemon_code = non_test_code(&read_rel("crates/rustymetal/src/bin/cli/daemon.rs"));
    let launch_code = non_test_code(&read_rel("crates/rustymetal/src/bin/cli/launch.rs"));
    let quantize = read_rel("crates/rustymetal/examples/quantize.rs");
    let hf_to_gguf = read_rel("crates/rustymetal/src/bin/cli/hf_to_gguf.rs");
    let tune_src = read_rel("crates/rustymetal/src/bin/cli/tune/mod.rs");
    let check_src = read_rel("crates/rustymetal/src/bin/cli/check.rs");
    let extent_compact_code = non_test_code(&read_rel("crates/rustymetal/src/bin/cli/extent_compact.rs"));

    let launch_help = extract_help_consts(&launch_code, &["LAUNCH_HELP"]);
    let disconnect_help = extract_help_consts(&launch_code, &["DISCONNECT_HELP"]);
    let wsp_refs: Vec<&str> = wsp_mods.iter().map(String::as_str).collect();

    let serve_cli_code = non_test_code(&serve_cli);
    let serve_cli_parsers = format!(
        "{}\n{}\n{}",
        extract_fn_body(&serve_cli_code, "kv_bool"),
        extract_fn_body(&serve_cli_code, "is_spill"),
        extract_fn_body(&serve_cli_code, "spill_val"),
    );

    let specs: &[(&str, &[&str], String, &[&str])] = &[
        ("serve", &[&serve_main, &serve_cli_parsers, &offload_cli, &extent_cli], extract_help_consts(&serve_cli_code, &["HELP"]),
         &["--draft", "--draft-n", "--draft-n-min", "--spec-draft-n-min", "--spec-draft-p-min"]),
        ("generate", &[&gen_cli, &gen_main, &offload_cli, &extent_cli], extract_help_consts(&non_test_code(&gen_cli), &["HELP"]), &[]),
        ("lora-train", &[&lora_train], extract_help_consts(&non_test_code(&lora_train), &["HELP"]), &[]),
        ("draft-train", &[&draft_train], extract_help_consts(&non_test_code(&draft_train), &["HELP"]), &[]),
        ("dpo-train", &[&dpo_train], extract_help_consts(&non_test_code(&dpo_train), &["HELP"]), &[]),
        ("rl-train", &[&rl_flags], extract_help_consts(&non_test_code(&rl_train), &["HELP"]), &[]),
        ("full-train", &[&full_train], extract_help_consts(&non_test_code(&full_train), &["HELP"]), &[]),
        ("wsp", &wsp_refs, extract_help_consts(&non_test_code(&wsp_help_src), &["HELP"]),
         &["--no-span-only"]),
        ("wsp-tune-loop", &[&wsp_tune_loop], extract_help_consts(&non_test_code(&wsp_tune_loop), &["HELP"]), &[]),
        ("wsp-discover", &[&wsp_discover], extract_help_consts(&non_test_code(&wsp_discover), &["HELP"]), &[]),
        ("wsp-cache-prelude", &[&wsp_cache], extract_help_consts(&non_test_code(&wsp_cache), &["HELP"]), &[]),
        ("daemon start", &[extract_fn_body(&daemon_code, "parse_start_opts")],
         extract_help_consts(&daemon_code, &["START_HELP"]), &[]),
        ("daemon stop", &[extract_fn_body(&daemon_code, "run_stop")],
         extract_help_consts(&daemon_code, &["STOP_HELP"]), &[]),
        ("daemon status", &[extract_fn_body(&daemon_code, "run_status")],
         extract_help_consts(&daemon_code, &["STATUS_HELP"]), &[]),
        ("daemon logs", &[extract_fn_body(&daemon_code, "run_logs")],
         extract_help_consts(&daemon_code, &["LOGS_HELP"]), &[]),
        ("daemon", &[&daemon_code],
         extract_help_consts(&daemon_code, &["HELP", "START_HELP", "STOP_HELP", "STATUS_HELP", "RESTART_HELP", "LOGS_HELP"]),
         &["--models-config"]),
        ("launch", &[extract_fn_body(&launch_code, "run_cli")], launch_help.clone(), &[]),
        ("disconnect", &[extract_fn_body(&launch_code, "run_disconnect_cli")], disconnect_help, &[]),
        ("launch/disconnect", &[&launch_code],
         extract_help_consts(&launch_code, &["LAUNCH_HELP", "DISCONNECT_HELP"]), &[]),
        ("quantize", &[&quantize], extract_help_consts(&non_test_code(&quantize), &["HELP"]), &[]),
        ("hf-to-gguf", &[&hf_to_gguf], extract_help_consts(&non_test_code(&hf_to_gguf), &["HELP"]), &[]),
        ("tune", &[&tune_src], extract_help_consts(&non_test_code(&tune_src), &["HELP"]), &[]),
        ("check", &[&check_src], extract_help_consts(&non_test_code(&check_src), &["HELP"]), &[]),
        ("extent compact", &[extract_fn_body(&extent_compact_code, "run_compact")],
         extract_help_consts(&extent_compact_code, &["COMPACT_HELP"]), &[]),
    ];

    let mut v = Vec::new();
    for (cmd, codes, help, allow) in specs {
        assert!(!help.trim().is_empty(), "{cmd}: failed to extract HELP text");
        v.extend(check_command_help(cmd, codes, help, allow, &cli_flags));
    }
    if !contains_flag_token(&launch_help, "-p") {
        v.push("launch: parsed short flag -p missing from LAUNCH_HELP".into());
    }
    report(v, "CLI HELP flag coverage");
}

#[test]
fn serve_flags_stay_in_sync_with_models_config() {
    const SERVE_NO_MODELS_CONFIG_ALLOWLIST: &[&str] = &[
        "--cache-disk", "--cache-disk-max-size", "--cache-disk-min-tokens", "--context-shift",
        "--control-vector", "--control-vector-layer-range", "--control-vector-scaled", "--draft",
        "--draft-k", "--draft-max", "--draft-min", "--draft-n",
        "--draft-n-min", "--draft-p-min", "--keep", "--lora-init-without-apply",
        "--low-mem", "--no-context-shift", "--no-spec-ngram", "--offload",
        "--slot-save-path", "--spec-draft-n-max", "--spec-draft-n-min", "--spec-draft-p-min",
        "--spec-ngram", "--spec-ngram-draft-max", "--spec-ngram-n-max", "--spec-ngram-n-min",
    ];
    let serve_cli_code = non_test_code(&read_rel("crates/rustymetal/examples/serve/cli.rs"));
    let serve_all = format!(
        "{}\n{}\n{}\n{}",
        read_rel("crates/rustymetal/examples/serve/main.rs"),
        extract_fn_body(&serve_cli_code, "kv_bool"),
        extract_fn_body(&serve_cli_code, "is_spill"),
        extract_fn_body(&serve_cli_code, "spill_val"),
    );
    let serve_offload = non_test_code(&read_rel("crates/rustymetal/src/offload/cli.rs"));
    let serve_all = format!("{serve_all}\n{}\n{}",
        extract_fn_body(&serve_offload, "is_offload_embed_flag"),
        extract_fn_body(&serve_offload, "is_mem_budget_flag"));
    let v = check_serve_config_parity(
        &serve_all,
        &read_rel("crates/rustymetal/src/serve/config.rs"),
        &read_rel("crates/rustymetal/src/serve/sampling/io.rs"),
        SERVE_NO_MODELS_CONFIG_ALLOWLIST,
    );
    report(v, "serve CLI <-> models-config parity");
}

#[test]
fn cli_flag_duplication_and_parallel_knob_ratchets() {
    const OFFLOAD_OWNER: &str = "crates/rustymetal/src/offload/cli.rs";
    const OFFLOAD_BUDGETS: &[RatchetBudget<'_>] = &[
        ("crates/rustymetal/examples/eval_ppl/main.rs", &[("--offload", 1), ("--moe-cache-mib", 1), ("--pin-moe-layers", 1)]),
        ("crates/rustymetal/examples/serve/main.rs", &[("--offload", 1)]),
        ("crates/rustymetal/examples/serve/encoder.rs", &[("--offload", 1)]),
        ("crates/rustymetal/src/serve/config.rs", &[("--offload-embed", 1), ("--mem-budget", 1), ("--mem-budget-mib", 1)]),
    ];
    const WSP_PATCH_BUDGETS: &[RatchetBudget<'_>] = &[
        ("crates/rustymetal/examples/draft_train.rs", &[("--wsp-patch", 1), ("--allow-routed-experts", 1)]),
        ("crates/rustymetal/src/serve/config.rs", &[("--wsp-patch", 1), ("--allow-routed-experts", 1)]),
        ("crates/rustymetal/examples/serve/main.rs", &[("--wsp-patch", 2), ("--allow-routed-experts", 2)]),
        ("crates/rustymetal/examples/generate/cli.rs", &[("--wsp-patch", 1), ("--allow-routed-experts", 1)]),
        ("crates/rustymetal/examples/lora_train.rs", &[("--wsp-patch", 1), ("--allow-routed-experts", 1)]),
        ("crates/rustymetal/examples/wsp/main.rs", &[("--wsp-patch", 2), ("--allow-routed-experts", 1)]),
        ("crates/rustymetal/examples/wsp/apply_edits.rs", &[("--allow-routed-experts", 1)]),
        ("crates/rustymetal/examples/wsp/probe_depth.rs", &[("--wsp-patch", 2), ("--allow-routed-experts", 1)]),
    ];
    let mut paths = Vec::new();
    rs_files(&root().join("crates/rustymetal/src"), &mut paths);
    rs_files(&root().join("crates/rustymetal/examples"), &mut paths);
    let mut by_rel = BTreeMap::new();
    for p in paths {
        by_rel.insert(rel(&p), fs::read_to_string(&p).unwrap());
    }
    let sources: Vec<(String, String)> = by_rel.into_iter().collect();
    report(
        check_duplication_and_parallel_knobs(&sources, Some(OFFLOAD_OWNER), OFFLOAD_BUDGETS, WSP_PATCH_BUDGETS),
        "CLI flag duplication & parallel-knob ratchet",
    );
}

#[test]
fn cli_hygiene_catches_each_forbidden_form() {
    let no_consts = BTreeMap::new();
    // 1. Flag token boundary, --[no-] expansion, and stale allowlist detection
    let help = "options:\n  --draft-model PATH\n  --ple-damp F\n  --[no-]context-shift\n";
    let code = r#"fn parse(a: &str) { match a { "--missing" | "--draft" | "--ple" | "--context-shift" | "--no-context-shift" => {} _ => {} } }"#;
    let v = check_command_help("demo", &[code], help, &[], &no_consts);
    assert!(v.iter().any(|m| m.contains("--missing")), "{v:?}");
    assert!(v.iter().any(|m| m.contains("--draft")), "prefix match must not hide --draft: {v:?}");
    assert!(v.iter().any(|m| m.contains("--ple")), "prefix match must not hide --ple: {v:?}");
    assert!(!v.iter().any(|m| m.contains("context-shift")), "--[no-] must cover both: {v:?}");

    let v_stale = check_command_help("demo", &[code], help, &["--ghost", "--context-shift"], &no_consts);
    assert!(v_stale.iter().any(|m| m.contains("stale allowlist entry --ghost")), "{v_stale:?}");
    assert!(v_stale.iter().any(|m| m.contains("stale allowlist entry --context-shift")), "{v_stale:?}");

    // 2. Char/byte quote literals, lifetimes, preceding #[cfg(test)] with '{'/'}'/'"', *const, and raw strings
    let char_and_raw = concat!(
        "#[cfg(test)]\n",
        "mod pre_tests { const A: char = '{'; const B: char = '\"'; const C: u8 = b'\"'; const D: &str = \"--in-test\"; const E: char = '}'; const F: char = '\\''; }\n",
        "fn ptr_guard(_p: *const u8) {}\n",
        "const HELP: &str = r#\"options:\n  --raw-doc\n\"#;\n",
        "fn parse<'a>(a: &'a str, _s: &'static str) {\n",
        "    let q = '\"'; let bq = b'\"'; let u = 'λ'; let _ = (q, bq, u);\n",
        "    if a == \"--after-char-quote\" {} // --lowrank-edit\n",
        "    if a == r#\"--raw-undoc\"# {} if a == r\"--raw-no-hash\" {} if a == r#\"--raw-doc\"# {}\n",
        "}\n",
    );
    let char_and_raw_code = non_test_code(char_and_raw);
    assert!(!char_and_raw_code.contains("--lowrank-edit"), "comment after char quote must be stripped");
    let raw_help = extract_help_consts(&char_and_raw_code, &["HELP"]);
    let v_char = check_command_help("char-raw", &[char_and_raw], &raw_help, &[], &no_consts);
    assert!(v_char.iter().any(|m| m.contains("--after-char-quote")), "{v_char:?}");
    assert!(v_char.iter().any(|m| m.contains("--raw-undoc")), "{v_char:?}");
    assert!(v_char.iter().any(|m| m.contains("--raw-no-hash")), "{v_char:?}");
    assert!(!v_char.iter().any(|m| m.contains("--raw-doc")), "{v_char:?}");
    assert!(!v_char.iter().any(|m| m.contains("--in-test")), "{v_char:?}");

    // 3. Explicit top-level HELP constant selection: cross-HELP & local shadowing must fail
    let cross_help_src = r#"
        const LAUNCH_HELP: &str = "options:\n  --host H\n";
        const DISCONNECT_HELP: &str = "options:\n  --force\n";
        fn run_cli(a: &str) {
            const LAUNCH_HELP: &str = "options:\n  --shadowed\n";
            let _ = LAUNCH_HELP;
            match a { "--host" | "--force" | "--shadowed" => {} _ => {} }
        }
    "#;
    let cross_code = non_test_code(cross_help_src);
    let v_cross = check_command_help(
        "launch",
        &[extract_fn_body(&cross_code, "run_cli")],
        &extract_help_consts(&cross_code, &["LAUNCH_HELP"]),
        &[],
        &no_consts,
    );
    assert!(v_cross.iter().any(|m| m.contains("--force")), "DISCONNECT_HELP must not satisfy launch: {v_cross:?}");
    assert!(v_cross.iter().any(|m| m.contains("--shadowed")), "function-local LAUNCH_HELP must not satisfy launch: {v_cross:?}");
    assert!(!v_cross.iter().any(|m| m.contains("--host")), "{v_cross:?}");
    assert!(
        std::panic::catch_unwind(|| extract_help_consts("fn f() { const ONLY_LOCAL: &str = \"x\"; }", &["ONLY_LOCAL"])).is_err(),
        "local-only HELP const must panic"
    );
    assert!(
        std::panic::catch_unwind(|| extract_help_consts("const DUP: &str = \"a\"; const DUP: &str = \"b\";", &["DUP"])).is_err(),
        "duplicate top-level HELP const must panic"
    );

    // 4. Models-config parity: diagnostic mentions, wrong-receiver lookups, and fn-name prefix/Unicode shadowing must fail
    let unicode_fn = "fn fé() { let _ = \"--wrong\"; }\nfn f() { let _ = \"--right\"; }\n";
    let f_body = extract_fn_body(unicode_fn, "f");
    assert!(f_body.contains("--right") && !f_body.contains("--wrong"), "Unicode suffix must not shadow fn f: {f_body}");

    let fake_serve = r#"fn run_cli(a: &str) { match a { "--host" | "--unmapped-knob" => {} _ => {} } }"#;
    let fake_cfg = r#"
        const MODELS_CONFIG_CLI_FLAGS: &[&str] = &["--host"];
        fn models_config_field(f: &str) -> Option<&'static str> {
            Some(match f {
                "--slots" => "slots",
                "--dead" => "dead_field",
                "--diag" => "diag_only_field",
                "--temp" => "sampling_defaults.temperature",
                "--diag-temp" => "sampling_defaults.diag_only_temp",
                "--dead-temp" => "sampling_defaults.dead_temp",
                "--model" => "models[].path",
                _ => return None,
            })
        }
        fn apply_model_fields_helper(obj: &Json) { let _ = obj.get("dead_field"); }
        fn parse_router_config_json(root: &Json, item: &Json) {
            let _ = opt_str(&root, "host");
            let _ = opt_str(item, "path");
        }
        fn apply_model_fields(obj: &Json) {
            let _ = opt_usize(obj, "slots");
            let _ = labels.get("diag_only_field");
            let _ = éobj.get("diag_only_field");
            let _ = éopt_str(obj, "diag_only_field");
            let _ = opt_str(labels, "diag_only_field");
            let _ = opt_str(&labels, "diag_only_field");
            let _ = format!("unsupported: {}", "diag_only_field");
            let _ = format!("plain", "diag_only_field");
            let _ = ("diag_only_field");
        }
    "#;
    let fake_samp = r#"
        fn apply_models_config_sampling_defaults(k: &str) {
            match k {
                "temperature" => {}
                _ => {
                    let _ = labels.get("diag_only_temp");
                    let _ = format!("bad {}", "diag_only_temp");
                }
            }
        }
    "#;
    let v_cfg = check_serve_config_parity(fake_serve, fake_cfg, fake_samp, &["--stale-knob"]);
    assert!(v_cfg.iter().any(|m| m.contains("--unmapped-knob")), "{v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("\"dead_field\"")), "helper fn must not shadow apply_model_fields: {v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("\"diag_only_field\"")), "diagnostic-only / wrong-receiver lookup must fail: {v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("\"sampling_defaults.diag_only_temp\"")), "diagnostic-only sampling mention must fail: {v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("\"sampling_defaults.dead_temp\"")), "{v_cfg:?}");
    assert!(v_cfg.iter().any(|m| m.contains("--stale-knob")), "{v_cfg:?}");
    assert!(!v_cfg.iter().any(|m| m.contains("\"slots\"")), "{v_cfg:?}");
    assert!(!v_cfg.iter().any(|m| m.contains("\"models[].path\"")), "{v_cfg:?}");
    assert!(!v_cfg.iter().any(|m| m.contains("\"sampling_defaults.temperature\"")), "{v_cfg:?}");

    // 5. Duplication ratchets (raw strings, char quote, per-file budgets) + non-basename & dual-included cfg(test) hard ban
    let synth_sources: Vec<(String, String)> = vec![
        ("crates/rustymetal/examples/rogue_offload.rs".into(), r##"fn f(a: &str) { if a == r#"--offload"# {} }"##.into()),
        ("crates/rustymetal/examples/rogue_wsp.rs".into(), "fn f(a: &str) { let q = '\"'; if a == \"--wsp-patch\" {} // --lowrank-edit\n}".into()),
        ("crates/rustymetal/examples/over_budget.rs".into(), r#"fn f(a: &str) { let _ = "--offload"; if a == "--offload" {} if a == "--mem-budget" {} }"#.into()),
        ("crates/rustymetal/examples/shrank_budget.rs".into(), r#"fn f(a: &str) { let _ = "--wsp-patch"; }"#.into()),
        ("crates/rustymetal/src/prod_mod.rs".into(), "mod tests;\n".into()),
        ("crates/rustymetal/src/prod_mod/tests.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/unlisted/tests.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/real_mod.rs".into(), "#[cfg(test)]\nmod tests;\n".into()),
        ("crates/rustymetal/src/real_mod/tests.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        (
            "crates/rustymetal/src/dual/mod.rs".into(),
            concat!(
                "#[cfg(test)]\n#[path = \"outer/shared.rs\"]\nmod test_shared;\n",
                "#[cfg(test)]\n#[path = \"alt_dir/leaf.rs\"]\nmod test_leaf;\n",
                "pub mod outer { pub mod shared; }\n",
                "#[path = \"alt_dir\"]\npub mod custom { pub mod leaf; }\n",
            ).into(),
        ),
        ("crates/rustymetal/src/dual/outer/shared.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/dual/alt_dir/leaf.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        (
            "crates/rustymetal/src/lib.rs".into(),
            concat!(
                "pub mod parent;\n",
                "#[cfg(test)]\n#[path = \"alternate/leaf.rs\"]\nmod test_alt_leaf;\n",
                "#[cfg(test)]\n#[path = \"shared.rs\"]\nmod test_shared_sibling;\n",
            ).into(),
        ),
        (
            "crates/rustymetal/src/parent.rs".into(),
            concat!(
                "#[path = \"alternate\"]\nmod inline { pub mod leaf; }\n",
                "#[path = \"shared.rs\"]\nmod shared;\n",
            ).into(),
        ),
        ("crates/rustymetal/src/alternate/leaf.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/parent/alternate/leaf.rs".into(), "fn shadow() {}\n".into()),
        ("crates/rustymetal/src/shared.rs".into(), r#"fn f(a: &str) { if a == "--lowrank-edit" {} }"#.into()),
        ("crates/rustymetal/src/parent/shared.rs".into(), "fn shadow() {}\n".into()),
        ("crates/rustymetal/src/wsp/comment_only.rs".into(), "// never add --lowrank-edit\nfn f() {}".into()),
    ];
    let v_dup = check_duplication_and_parallel_knobs(
        &synth_sources,
        None,
        &[("crates/rustymetal/examples/over_budget.rs", &[("--offload", 1)])],
        &[("crates/rustymetal/examples/shrank_budget.rs", &[("--wsp-patch", 2)])],
    );
    assert!(v_dup.iter().any(|m| m.contains("rogue_offload.rs")), "raw-string offload must fail: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("rogue_wsp.rs") && m.contains("--wsp-patch")), "wsp after char quote must fail: {v_dup:?}");
    assert!(!v_dup.iter().any(|m| m.contains("rogue_wsp.rs") && m.contains("--lowrank-edit")), "comment after char quote must be stripped: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("over_budget.rs") && m.contains("--offload count 2 exceeds ratchet budget 1")), "extra parser in ratcheted file must fail: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("over_budget.rs") && m.contains("--mem-budget count 1 exceeds ratchet budget 0")), "unbudgeted flag in ratcheted file must fail: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("shrank_budget.rs") && m.contains("shrank from 2 to 1")), "shrunk budget must fail: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("prod_mod/tests.rs") && m.contains("--lowrank-edit")), "production tests.rs must fail hard ban: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("unlisted/tests.rs") && m.contains("--lowrank-edit")), "unreferenced tests.rs must fail hard ban: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("dual/outer/shared.rs") && m.contains("--lowrank-edit")), "dual-included inline mod file must fail hard ban: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("dual/alt_dir/leaf.rs") && m.contains("--lowrank-edit")), "dual-included #[path] inline mod file must fail hard ban: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("src/alternate/leaf.rs") && m.contains("--lowrank-edit")), "non-mod.rs #[path] inline mod must resolve sibling over shadow: {v_dup:?}");
    assert!(v_dup.iter().any(|m| m.contains("src/shared.rs") && m.contains("--lowrank-edit")), "non-mod.rs file-scope #[path] mod must resolve sibling over shadow: {v_dup:?}");
    assert!(!v_dup.iter().any(|m| m.contains("real_mod/tests.rs")), "#[cfg(test)] mod tests; must be skipped: {v_dup:?}");
    assert!(!v_dup.iter().any(|m| m.contains("comment_only.rs")), "{v_dup:?}");
}

#[test]
fn cli_hygiene_resolves_shared_flag_consts() {
    let synth_flags = concat!(
        "pub(crate) const MODELS_DIR: &str = \"--models-dir\";\n",
        "pub(crate) const RAW_FLAG: &'static str = r#\"--raw-flag=\"#;\n",
        "pub(crate) const NOT_A_FLAG: &str = \"plain\";\n",
        "pub(crate) const COUNT: usize = 1;\n",
        "fn helper() { const LOCAL: &str = \"--local\"; let _ = LOCAL; }\n",
        "#[cfg(test)] mod tests { const TEST_ONLY: &str = \"--test-only\"; }\n",
    );
    let parsed = extract_flag_consts(&non_test_code(synth_flags));
    assert_eq!(parsed.get("MODELS_DIR").map(String::as_str), Some("--models-dir"));
    assert_eq!(parsed.get("RAW_FLAG").map(String::as_str), Some("--raw-flag"));
    for skip in ["NOT_A_FLAG", "COUNT", "LOCAL", "TEST_ONLY"] {
        assert!(!parsed.contains_key(skip), "must ignore {skip}: {parsed:?}");
    }

    let real = extract_flag_consts(&non_test_code(&read_rel("crates/rustymetal/src/bin/cli/flags.rs")));
    assert_eq!(real.get("MODELS_DIR").map(String::as_str), Some("--models-dir"));

    let parser = r#"fn parse(flag: &str) { match flag { flags::MODELS_DIR => {} _ => {} } }"#;
    let v_miss = check_command_help("synth", &[parser], "options:\n  --host H\n", &[], &real);
    assert!(v_miss.iter().any(|m| m.contains("--models-dir")), "{v_miss:?}");
    assert!(check_command_help("synth", &[parser], "options:\n  --models-dir DIR\n", &[], &real).is_empty());

    let non_refs = concat!(
        "const HELP: &str = \"options: flags::MODELS_DIR\";\n",
        "const USAGE: &str = flags::MODELS_DIR;\n",
        "#[cfg(test)] mod tests { fn t() { let _ = flags::MODELS_DIR; } }\n",
        "fn parse(a: &str) {\n",
        "    // flags::MODELS_DIR\n",
        "    /* flags::MODELS_DIR */\n",
        "    let _ = (\"flags::MODELS_DIR\", r#\"flags::MODELS_DIR\"#, '\"');\n",
        "    let _ = (my_flags::MODELS_DIR, éflags::MODELS_DIR, flags::MODELS_DIR_EXTRA, flags::MODELS_DIRé, flags::MODELS_DIR::sub, a);\n",
        "}\n",
    );
    let v_ign = check_command_help("non-refs", &[non_refs], "options:\n", &[], &real);
    assert!(v_ign.is_empty(), "{v_ign:?}");

    let after_q = "fn parse(a: &str) { let _ = '\"'; if a == flags::MODELS_DIR {} }";
    assert!(check_command_help("q", &[after_q], "options:\n", &[], &real).iter().any(|m| m.contains("--models-dir")));

    let daemon = non_test_code(&read_rel("crates/rustymetal/src/bin/cli/daemon.rs"));
    let tune = non_test_code(&read_rel("crates/rustymetal/src/bin/cli/tune/mod.rs"));
    let redact = |h: String| h.replace("--models-dir", "--redacted");
    let d_help = extract_help_consts(&daemon, &["HELP", "START_HELP", "STOP_HELP", "STATUS_HELP", "RESTART_HELP", "LOGS_HELP"]);
    for (cmd, codes, help, allow) in [
        ("daemon start", &[extract_fn_body(&daemon, "parse_start_opts")][..], extract_help_consts(&daemon, &["START_HELP"]), &[][..]),
        ("daemon", &[daemon.as_str()][..], d_help, &["--models-config"][..]),
        ("tune", &[tune.as_str()][..], extract_help_consts(&tune, &["HELP"]), &[][..]),
    ] {
        let v = check_command_help(cmd, codes, &redact(help), allow, &real);
        assert!(v.iter().any(|m| m.contains("--models-dir")), "{cmd}: {v:?}");
    }
}
