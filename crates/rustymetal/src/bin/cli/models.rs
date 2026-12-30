//! `rustymetal models <list|pull|use|info|rm>`: local model management and hardened HTTPS
//! catalog pulls (`--catalog`, `--dest`, `--dry-run`, `--yes`, `--json`).

use crate::cli::catalog::{self, CatalogEntry, format_size};
use crate::cli::config::{self, CliOverrides};
use crate::cli::curl::{self, CurlError, DOWNLOAD_ALLOWLIST};
use crate::cli::doctor::{self, LocalModel};
use rustymetal::json::Json;
use rustymetal::preflight;
use rustymetal::sha256::Sha256;
use std::fs;
use std::io::{IsTerminal, Write};
use std::path::{Path, PathBuf};

const SUB_USAGE: &str = "usage: models <list|pull|use|info|rm> [options]";
const LIST_USAGE: &str = "usage: models list [--catalog] [--models-dir <DIR>] [--json]";
const PULL_USAGE: &str =
    "usage: models pull <id-or-url> [--dest <DIR>] [--sha256 <HEX>] [--dry-run] [--yes] [--json]";
const USE_USAGE: &str = "usage: models use <model> [--models-dir <DIR>] [--json]";
const INFO_USAGE: &str = "usage: models info <model> [--models-dir <DIR>] [--json]";
const RM_USAGE: &str = "usage: models rm <model> [--models-dir <DIR>] [--yes] [--json]";

const HELP: &str = "\
rustymetal models — List, pull, inspect, select, and remove local models

usage:
  rustymetal models <subcommand> [options]

subcommands:
  list   [--catalog] [--models-dir <DIR>] [--json]               List local models or curated catalog presets
  pull   <id-or-url> [--dest <DIR>] [--sha256 <HEX>] [--dry-run] [--yes] [--json]
                                                                 Download a model via hardened HTTPS /usr/bin/curl
  use    <model> [--models-dir <DIR>] [--json]                   Set the default model in config.json
  info   <model> [--models-dir <DIR>] [--json]                   Show header-only metadata for a local or catalog model
  rm     <model> [--models-dir <DIR>] [--yes] [--json]           Remove a local model file or directory

Run `rustymetal models <subcommand> --help` for subcommand options.";

const LIST_HELP: &str = "\
rustymetal models list — List installed local models or curated catalog presets

usage:
  rustymetal models list [--catalog] [--models-dir <DIR>] [--json]

options:
  --catalog              Show curated model catalog instead of local directory inventory
  --models-dir <DIR>     Override local models directory
  --json                 Emit JSON output
  -h, --help             Print this help and exit";

const PULL_HELP: &str = "\
rustymetal models pull — Download a model over allowlisted HTTPS with streaming SHA-256 verification

usage:
  rustymetal models pull <id-or-url> [--dest <DIR>] [--sha256 <HEX>] [--dry-run] [--yes] [--json]

options:
  --dest <DIR>           Destination directory (default: config / RUSTYMETAL_MODELS_DIR / $HOME/models)
  --sha256 <HEX>         Expected 64-character lowercase SHA-256 hex digest
  --dry-run              Validate URL allowlist, paths, and HF_TOKEN without performing any network I/O
  --yes                  Overwrite an existing file without failing
  --json                 Emit JSON output
  -h, --help             Print this help and exit";

const USE_HELP: &str = "\
rustymetal models use — Set default_model in config.json

usage:
  rustymetal models use <model> [--models-dir <DIR>] [--json]

options:
  --models-dir <DIR>     Override local models directory
  --json                 Emit JSON output
  -h, --help             Print this help and exit";

const INFO_HELP: &str = "\
rustymetal models info — Inspect header-only metadata of a local or catalog model

usage:
  rustymetal models info <model> [--models-dir <DIR>] [--json]

options:
  --models-dir <DIR>     Override local models directory
  --json                 Emit JSON output
  -h, --help             Print this help and exit";

const RM_HELP: &str = "\
rustymetal models rm — Remove a local model file (and split shards) or safetensors directory

usage:
  rustymetal models rm <model> [--models-dir <DIR>] [--yes] [--json]

options:
  --models-dir <DIR>     Override local models directory
  --yes                  Confirm deletion without an interactive prompt (required on non-TTY)
  --json                 Emit JSON output
  -h, --help             Print this help and exit";

/// Zero-network validated download plan produced by `prepare_pull_plan`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PullPlan {
    pub catalog_id: Option<String>,
    pub url: String,
    pub host: String,
    pub filename: String,
    pub dest_dir: PathBuf,
    pub final_path: PathBuf,
    pub part_path: PathBuf,
    pub expected_sha256: Option<String>,
    pub send_hf_token: bool,
}

fn validate_sha256_hex(raw: &str) -> Result<String, CurlError> {
    let lower = raw.to_ascii_lowercase();
    if lower.len() != 64 || !lower.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(CurlError::Refused(format!(
            "models pull: invalid --sha256 {raw:?} (expected 64 hex chars)"
        )));
    }
    Ok(lower)
}

/// Validate all inputs, allowlist, `HF_TOKEN`, filename, and existing symlink safety with ZERO
/// network I/O (used by both `--dry-run` and real pulls).
pub fn prepare_pull_plan(
    target: &str,
    dest_dir: &Path,
    cli_sha256: Option<&str>,
    hf_token: Option<&str>,
) -> Result<PullPlan, CurlError> {
    let (catalog_id, url, filename, pinned_sha) = if let Some(entry) = catalog::find(target) {
        (
            Some(entry.id.to_string()),
            entry.url.to_string(),
            entry.filename.to_string(),
            entry.sha256.map(String::from),
        )
    } else if target.contains("://") {
        let validated = curl::validate_https_url(target, DOWNLOAD_ALLOWLIST)?;
        let fname = curl::filename_from_url(&validated.url)?;
        (None, validated.url, fname, None)
    } else {
        return Err(CurlError::Runtime(format!(
            "models pull: unknown catalog model '{target}' (run 'rustymetal models list --catalog' or pass an https://huggingface.co/... URL)"
        )));
    };

    let validated = curl::validate_https_url(&url, DOWNLOAD_ALLOWLIST)?;
    curl::validate_safe_filename(&filename)?;

    let cli_sha = match cli_sha256 {
        Some(s) => Some(validate_sha256_hex(s)?),
        None => None,
    };
    let expected_sha256 = match (pinned_sha, cli_sha) {
        (Some(p), Some(c)) if p != c => {
            return Err(CurlError::Refused(format!(
                "models pull: --sha256 ({c}) conflicts with pinned catalog digest ({p})"
            )));
        }
        (Some(p), _) => Some(p),
        (None, c) => c,
    };

    let send_hf_token = curl::build_auth_stdin_config(&validated.host, hf_token)?.is_some();

    // Refuse symlink destination dir / final file / .part even on --dry-run (without creating dir).
    if let Ok(meta) = fs::symlink_metadata(dest_dir)
        && (meta.file_type().is_symlink() || !meta.is_dir())
    {
        return Err(CurlError::Refused(format!(
            "models pull: REFUSED: unsafe path or symlink at '{}'",
            dest_dir.display()
        )));
    }
    let final_path = dest_dir.join(&filename);
    let part_path = dest_dir.join(format!("{filename}.part"));
    let _ = curl::guard_non_symlink(&final_path)?;
    let _ = curl::guard_non_symlink(&part_path)?;

    Ok(PullPlan {
        catalog_id,
        url: validated.url,
        host: validated.host,
        filename,
        dest_dir: dest_dir.to_path_buf(),
        final_path,
        part_path,
        expected_sha256,
        send_hf_token,
    })
}

fn opt_str_json(s: Option<&str>) -> Json {
    s.map_or(Json::Null, |v| Json::String(v.to_string()))
}

pub fn render_pull_plan_json_with_curl(
    plan: &PullPlan,
    dry_run: bool,
    curl_res: Result<&Path, &str>,
) -> String {
    let args = curl::download_args(&plan.url, &plan.part_path, false, plan.send_hf_token);
    let (curl_bin, curl_available, curl_error) = match curl_res {
        Ok(p) => (Json::String(p.display().to_string()), Json::Bool(true), Json::Null),
        Err(e) => (Json::Null, Json::Bool(false), Json::String(e.to_string())),
    };
    Json::Object(vec![
        ("dry_run".into(), Json::Bool(dry_run)),
        ("catalog_id".into(), opt_str_json(plan.catalog_id.as_deref())),
        ("url".into(), Json::String(plan.url.clone())),
        ("host".into(), Json::String(plan.host.clone())),
        ("filename".into(), Json::String(plan.filename.clone())),
        ("dest".into(), Json::String(plan.final_path.display().to_string())),
        ("part".into(), Json::String(plan.part_path.display().to_string())),
        ("expected_sha256".into(), opt_str_json(plan.expected_sha256.as_deref())),
        ("send_hf_token".into(), Json::Bool(plan.send_hf_token)),
        ("curl_bin".into(), curl_bin),
        ("curl_available".into(), curl_available),
        ("curl_error".into(), curl_error),
        ("curl_args".into(), Json::Array(args.into_iter().map(Json::String).collect())),
    ])
    .to_json()
}

pub fn render_pull_plan_json(plan: &PullPlan, dry_run: bool) -> String {
    let resolved = curl::resolve_curl_bin();
    let res_ref = resolved.as_deref().map_err(CurlError::message);
    render_pull_plan_json_with_curl(plan, dry_run, res_ref)
}

fn render_pull_plan_text(plan: &PullPlan) -> String {
    let sha = plan.expected_sha256.as_deref().unwrap_or("(compute only)");
    let auth = if plan.send_hf_token { "yes (stdin --config - to HF host only)" } else { "no" };
    let curl_line = match curl::resolve_curl_bin() {
        Ok(p) => p.display().to_string(),
        Err(e) => format!("unavailable ({})", e.message()),
    };
    format!(
        "models pull (dry-run — zero network I/O):\n  url:      {}\n  host:     {} (allowlisted)\n  dest:     {}\n  part:     {}\n  sha256:   {}\n  hf_token: {}\n  curl:     {}\n",
        plan.url, plan.host, plan.final_path.display(), plan.part_path.display(), sha, auth, curl_line
    )
}

fn catalog_entry_json(e: &CatalogEntry, installed: bool) -> Json {
    Json::Object(vec![
        ("id".into(), Json::String(e.id.into())),
        ("name".into(), Json::String(e.name.into())),
        ("family".into(), Json::String(e.family.into())),
        ("quant".into(), Json::String(e.quant.into())),
        ("format".into(), Json::String(e.format.into())),
        ("ram_tier_gb".into(), Json::from_u64(e.ram_tier_gb)),
        ("size_bytes".into(), Json::from_u64(e.size_bytes)),
        ("repo".into(), Json::String(e.repo.into())),
        ("filename".into(), Json::String(e.filename.into())),
        ("url".into(), Json::String(e.url.into())),
        ("sha256".into(), opt_str_json(e.sha256)),
        ("installed".into(), Json::Bool(installed)),
        ("description".into(), Json::String(e.description.into())),
    ])
}

fn local_model_json(m: &LocalModel, is_default: bool) -> Json {
    Json::Object(vec![
        ("name".into(), Json::String(m.name.clone())),
        ("path".into(), Json::String(m.path.display().to_string())),
        ("format".into(), Json::String(m.format.clone())),
        ("arch".into(), opt_str_json(m.arch.as_deref())),
        ("quant".into(), opt_str_json(m.quant.as_deref())),
        ("size_bytes".into(), Json::from_u64(m.size_bytes)),
        ("shards".into(), Json::from_u64(m.shards as u64)),
        ("context_length".into(), m.context_length.map_or(Json::Null, Json::from_u64)),
        ("header_ok".into(), Json::Bool(m.header_ok)),
        ("fit_tier".into(), Json::String(m.fit.as_str().into())),
        ("default".into(), Json::Bool(is_default)),
    ])
}

fn matches_default(m: &LocalModel, default_model: Option<&str>) -> bool {
    let Some(def) = default_model else {
        return false;
    };
    let path_str = m.path.display().to_string();
    let fname = m.path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    def == path_str || def == fname || def.eq_ignore_ascii_case(&m.name)
}

/// Resolve a user query (path, filename, stem, or catalog slug) to a local model in `models_dir`.
pub fn resolve_local_model(
    query: &str,
    models_dir: &Path,
    facts: &preflight::Facts,
) -> Option<LocalModel> {
    let direct = Path::new(query);
    if direct.exists()
        && let Ok(meta) = fs::symlink_metadata(direct)
        && !meta.file_type().is_symlink()
    {
        if meta.is_file() && direct.extension().and_then(|s| s.to_str()) == Some("gguf") {
            return Some(doctor::inspect_gguf_header_only(direct, facts));
        }
        if meta.is_dir() && doctor::is_safetensors_model_dir(direct) {
            return Some(doctor::inspect_safetensors_dir(direct, facts));
        }
    }
    let cat_filename = catalog::find(query).map(|e| e.filename);
    doctor::scan_local_models(models_dir, facts).into_iter().find(|m| {
        candidate_matches(&m.path, query, cat_filename) || m.name.eq_ignore_ascii_case(query)
    })
}

fn candidate_matches(path: &Path, query: &str, catalog_filename: Option<&str>) -> bool {
    let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
    fname.eq_ignore_ascii_case(query)
        || stem.eq_ignore_ascii_case(query)
        || catalog_filename.is_some_and(|name| fname.eq_ignore_ascii_case(name))
}

pub(super) fn resolve_daemon_model(
    query: &str, models_dir: &Path, dry_run: bool,
) -> Option<(PathBuf, Option<rustymetal::gguf::GgufPrimaryHeader>)> {
    let direct = Path::new(query);
    if let Ok(meta) = fs::symlink_metadata(direct)
        && !meta.file_type().is_symlink()
        && ((meta.is_file() && direct.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")))
            || (meta.is_dir() && doctor::is_safetensors_model_dir(direct)))
    {
        return Some((direct.to_owned(), None));
    }
    let catalog_filename = catalog::find(query).map(|e| e.filename);
    for path in doctor::local_model_paths(models_dir) {
        if candidate_matches(&path, query, catalog_filename) {
            return Some((path, None));
        }
        if !dry_run && path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
            && let Ok(primary) = rustymetal::gguf::GgufPrimaryHeader::read(&path)
            && primary.header().get("general.name").and_then(rustymetal::gguf::Value::as_str)
                .is_some_and(|name| name.eq_ignore_ascii_case(query))
        {
            return Some((path, Some(primary)));
        }
    }
    None
}

/// Remove a local model file (including any split GGUF sibling shards) or safetensors directory.
pub fn remove_local_model(path: &Path) -> Result<Vec<PathBuf>, CurlError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        CurlError::Runtime(format!("models rm: cannot stat {}: {e}", path.display()))
    })?;
    if meta.file_type().is_symlink() {
        return Err(CurlError::Refused(format!(
            "models rm: REFUSED: unsafe path or symlink at '{}'",
            path.display()
        )));
    }
    if meta.is_dir() {
        if !doctor::is_safetensors_model_dir(path) {
            return Err(CurlError::Refused(format!(
                "models rm: REFUSED: unsafe path or symlink at '{}'",
                path.display()
            )));
        }
        fs::remove_dir_all(path).map_err(|e| {
            CurlError::Runtime(format!("models rm: cannot remove {}: {e}", path.display()))
        })?;
        return Ok(vec![path.to_path_buf()]);
    }
    const MAX_SPLIT_SHARDS: u32 = 1024;
    let mut targets = vec![path.to_path_buf()];
    if let Some(fname) = path.file_name().and_then(|s| s.to_str())
        && let Some(stem) = fname.strip_suffix(".gguf")
        && let Some(idx) = stem.rfind("-00001-of-")
        && let Ok(total) = stem[idx + "-00001-of-".len()..].parse::<u32>()
        && (2..=MAX_SPLIT_SHARDS).contains(&total)
    {
        let prefix = &stem[..idx];
        for i in 2..=total {
            let sib = path.with_file_name(format!("{prefix}-{i:05}-of-{total:05}.gguf"));
            if let Ok(sm) = fs::symlink_metadata(&sib)
                && !sm.file_type().is_symlink()
                && sm.is_file()
            {
                targets.push(sib);
            }
        }
    }
    for t in &targets {
        fs::remove_file(t).map_err(|e| {
            CurlError::Runtime(format!("models rm: cannot remove {}: {e}", t.display()))
        })?;
    }
    Ok(targets)
}

fn exit_usage(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

fn exit_err(prefix: &str, msg: &str) -> ! {
    if msg.starts_with("models") {
        eprintln!("{msg}");
    } else {
        eprintln!("{prefix}: {msg}");
    }
    std::process::exit(1);
}

fn exit_curl_err(e: CurlError) -> ! {
    eprintln!("{}", e.message());
    std::process::exit(e.exit_code());
}

pub fn run_cli(args: Vec<String>) {
    let Some(sub) = args.first().map(String::as_str) else {
        println!("{HELP}");
        return;
    };
    match sub {
        "-h" | "--help" => println!("{HELP}"),
        "list" | "ls" => run_list(&args[1..]),
        "pull" => run_pull(&args[1..]),
        "use" => run_use(&args[1..]),
        "info" => run_info(&args[1..]),
        "rm" | "remove" => run_rm(&args[1..]),
        _ => exit_usage(SUB_USAGE),
    }
}

fn run_list(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{LIST_HELP}");
        return;
    }
    let mut show_catalog = false;
    let mut as_json = false;
    let mut models_dir_cli: Option<String> = None;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--models-dir=") {
            if v.is_empty() {
                exit_usage(LIST_USAGE);
            }
            models_dir_cli = Some(v.to_string());
        } else {
            match arg.as_str() {
                "--catalog" => show_catalog = true,
                "--json" => as_json = true,
                "--models-dir" => {
                    let Some(v) = it.next().filter(|s| !s.is_empty()) else {
                        exit_usage(LIST_USAGE);
                    };
                    models_dir_cli = Some(v.clone());
                }
                _ => exit_usage(LIST_USAGE),
            }
        }
    }
    let cfg = load_cfg_with_dir("models list", models_dir_cli);

    if show_catalog {
        let items: Vec<(&CatalogEntry, bool)> = catalog::all()
            .iter()
            .map(|e| (e, cfg.models_dir.join(e.filename).is_file()))
            .collect();
        if as_json {
            let arr = items.iter().map(|(e, inst)| catalog_entry_json(e, *inst)).collect();
            println!("{}", Json::Object(vec![("catalog".into(), Json::Array(arr))]).to_json());
        } else {
            println!("{:<18} {:<8} {:<8} {:>9}  {:>6}  DESCRIPTION", "ID", "FAMILY", "QUANT", "SIZE", "RAM");
            for (e, inst) in items {
                let mark = if inst { " [installed]" } else { "" };
                println!(
                    "{:<18} {:<8} {:<8} {:>9}  {:>3} GB  {}{}",
                    e.id, e.family, e.quant, format_size(e.size_bytes), e.ram_tier_gb, e.description, mark
                );
            }
        }
        return;
    }

    let facts = preflight::probe();
    let locals = doctor::scan_local_models(&cfg.models_dir, &facts);
    if as_json {
        let arr = locals
            .iter()
            .map(|m| local_model_json(m, matches_default(m, cfg.default_model.as_deref())))
            .collect();
        println!(
            "{}",
            Json::Object(vec![
                ("models_dir".into(), Json::String(cfg.models_dir.display().to_string())),
                ("default_model".into(), opt_str_json(cfg.default_model.as_deref())),
                ("models".into(), Json::Array(arr)),
            ])
            .to_json()
        );
    } else if locals.is_empty() {
        println!(
            "No local models in {} (run `rustymetal models list --catalog` to browse presets).",
            cfg.models_dir.display()
        );
    } else {
        for m in &locals {
            let star = if matches_default(m, cfg.default_model.as_deref()) { "*" } else { " " };
            println!(
                "{star} {:<30} {:<11} {:<10} {:<8} {:>9}  [{}]",
                m.name, m.format, m.arch.as_deref().unwrap_or("?"),
                m.quant.as_deref().unwrap_or("?"), format_size(m.size_bytes), m.fit.label()
            );
        }
    }
}

fn pull_result_json(status: &str, path: &Path, bytes: u64, sha256: &str) -> String {
    Json::Object(vec![
        ("status".into(), Json::String(status.into())),
        ("path".into(), Json::String(path.display().to_string())),
        ("bytes".into(), Json::from_u64(bytes)),
        ("sha256".into(), Json::String(sha256.into())),
    ])
    .to_json()
}

fn run_pull(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{PULL_HELP}");
        return;
    }
    let mut target: Option<String> = None;
    let mut dest_cli: Option<String> = None;
    let mut sha256_cli: Option<String> = None;
    let mut dry_run = false;
    let mut yes = false;
    let mut as_json = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--dest=") {
            if v.is_empty() { exit_usage(PULL_USAGE); }
            dest_cli = Some(v.to_string());
        } else if let Some(v) = arg.strip_prefix("--sha256=") {
            if v.is_empty() { exit_usage(PULL_USAGE); }
            sha256_cli = Some(v.to_string());
        } else {
            match arg.as_str() {
                "--dest" => {
                    let Some(v) = it.next().filter(|s| !s.is_empty()) else { exit_usage(PULL_USAGE); };
                    dest_cli = Some(v.clone());
                }
                "--sha256" => {
                    let Some(v) = it.next().filter(|s| !s.is_empty()) else { exit_usage(PULL_USAGE); };
                    sha256_cli = Some(v.clone());
                }
                "--dry-run" => dry_run = true,
                "--yes" => yes = true,
                "--json" => as_json = true,
                s if !s.starts_with('-') && target.is_none() => target = Some(s.to_string()),
                _ => exit_usage(PULL_USAGE),
            }
        }
    }
    let Some(target) = target else { exit_usage(PULL_USAGE); };
    let cfg = load_cfg_with_dir("models pull", dest_cli);
    let hf_token = std::env::var("HF_TOKEN").ok().filter(|s| !s.is_empty());
    let plan = prepare_pull_plan(&target, &cfg.models_dir, sha256_cli.as_deref(), hf_token.as_deref())
        .unwrap_or_else(|e| exit_curl_err(e));

    if dry_run {
        if as_json { println!("{}", render_pull_plan_json(&plan, true)); } else { print!("{}", render_pull_plan_text(&plan)); }
        return;
    }

    if plan.final_path.is_file() && !yes {
        if let Some(exp) = plan.expected_sha256.as_deref() {
            let mut h = Sha256::new();
            if h.update_file(&plan.final_path).is_ok() && h.finalize_hex() == exp {
                let bytes = fs::metadata(&plan.final_path).map_or(0, |m| m.len());
                if as_json {
                    println!("{}", pull_result_json("already_verified", &plan.final_path, bytes, exp));
                } else {
                    println!("models pull: {} already present and verified (sha256 {exp})", plan.final_path.display());
                }
                return;
            }
        }
        exit_err("models pull", &format!("{} already exists (pass --yes to overwrite)", plan.final_path.display()));
    }

    let dl = curl::download_verified(
        &plan.url, &plan.dest_dir, &plan.filename, plan.expected_sha256.as_deref(), hf_token.as_deref(),
    )
    .unwrap_or_else(|e| exit_curl_err(e));

    if as_json {
        println!("{}", pull_result_json("downloaded", &dl.path, dl.bytes, &dl.sha256));
    } else {
        println!("models pull: saved {} ({}, sha256 {})", dl.path.display(), format_size(dl.bytes), dl.sha256);
    }
}

struct ModelQueryArgs {
    query: String,
    models_dir: Option<String>,
    as_json: bool,
    yes: bool,
}

fn parse_model_args(args: &[String], usage_msg: &str, allow_yes: bool) -> ModelQueryArgs {
    let mut query: Option<String> = None;
    let mut models_dir: Option<String> = None;
    let mut as_json = false;
    let mut yes = false;
    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if let Some(v) = arg.strip_prefix("--models-dir=") {
            if v.is_empty() {
                exit_usage(usage_msg);
            }
            models_dir = Some(v.to_string());
        } else {
            match arg.as_str() {
                "--models-dir" => {
                    let Some(v) = it.next().filter(|s| !s.is_empty()) else {
                        exit_usage(usage_msg);
                    };
                    models_dir = Some(v.clone());
                }
                "--json" => as_json = true,
                "--yes" if allow_yes => yes = true,
                s if !s.starts_with('-') && query.is_none() => query = Some(s.to_string()),
                _ => exit_usage(usage_msg),
            }
        }
    }
    let Some(query) = query else {
        exit_usage(usage_msg);
    };
    ModelQueryArgs { query, models_dir, as_json, yes }
}

fn load_cfg_with_dir(prefix: &str, models_dir: Option<String>) -> config::ResolvedConfig {
    config::load_resolved(&CliOverrides { models_dir, ..CliOverrides::default() })
        .unwrap_or_else(|e| exit_err(prefix, &e))
}

fn run_use(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USE_HELP}");
        return;
    }
    let opts = parse_model_args(args, USE_USAGE, false);
    let cfg = load_cfg_with_dir("models use", opts.models_dir);
    let facts = preflight::probe();
    let Some(found) = resolve_local_model(&opts.query, &cfg.models_dir, &facts) else {
        exit_err("models use", &format!("model '{}' not found in {}", opts.query, cfg.models_dir.display()));
    };
    let cfg_path = config::try_config_path().unwrap_or_else(|e| exit_err("models use", &e));
    let mut file_cfg = config::load_config_from(&cfg_path)
        .unwrap_or_else(|e| exit_err("models use", &e))
        .unwrap_or_default();
    let chosen = found.path.display().to_string();
    file_cfg.default_model = Some(chosen.clone());
    config::save_config_to(&cfg_path, &file_cfg).unwrap_or_else(|e| exit_err("models use", &e));

    if opts.as_json {
        println!(
            "{}",
            Json::Object(vec![
                ("default_model".into(), Json::String(chosen)),
                ("config_path".into(), Json::String(cfg_path.display().to_string())),
            ])
            .to_json()
        );
    } else {
        println!("models use: default model set to {chosen}");
    }
}

fn run_info(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{INFO_HELP}");
        return;
    }
    let opts = parse_model_args(args, INFO_USAGE, false);
    let cfg = load_cfg_with_dir("models info", opts.models_dir);
    let facts = preflight::probe();
    if let Some(m) = resolve_local_model(&opts.query, &cfg.models_dir, &facts) {
        if opts.as_json {
            println!("{}", local_model_json(&m, matches_default(&m, cfg.default_model.as_deref())).to_json());
        } else {
            println!(
                "name:    {}\npath:    {}\nformat:  {}\narch:    {}\nquant:   {}\nsize:    {} ({} bytes)\nshards:  {}",
                m.name,
                m.path.display(),
                m.format,
                m.arch.as_deref().unwrap_or("unknown"),
                m.quant.as_deref().unwrap_or("unknown"),
                format_size(m.size_bytes),
                m.size_bytes,
                m.shards
            );
            if let Some(ctx) = m.context_length {
                println!("context: {ctx}");
            }
            println!("fit:     {}", m.fit.label());
        }
        return;
    }
    if let Some(e) = catalog::find(&opts.query) {
        if opts.as_json {
            println!("{}", catalog_entry_json(e, false).to_json());
        } else {
            println!(
                "id:      {}\nname:    {}\nfamily:  {}\nquant:   {}\nsize:    {} (catalog estimate)\nram:     {}+ GB\nurl:     {}\nstatus:  not installed (run `rustymetal models pull {}`)",
                e.id, e.name, e.family, e.quant, format_size(e.size_bytes), e.ram_tier_gb, e.url, e.id
            );
        }
        return;
    }
    exit_err("models info", &format!("model '{}' not found locally or in catalog", opts.query));
}

fn run_rm(args: &[String]) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{RM_HELP}");
        return;
    }
    let opts = parse_model_args(args, RM_USAGE, true);
    let cfg = load_cfg_with_dir("models rm", opts.models_dir);
    let facts = preflight::probe();
    let Some(m) = resolve_local_model(&opts.query, &cfg.models_dir, &facts) else {
        exit_err("models rm", &format!("model '{}' not found in {}", opts.query, cfg.models_dir.display()));
    };
    if !opts.yes {
        if !std::io::stdin().is_terminal() {
            eprintln!("models rm: requires interactive confirmation or explicit --yes");
            std::process::exit(2);
        }
        print!("Remove {} ({})? [y/N] ", m.path.display(), format_size(m.size_bytes));
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        let ans = line.trim().to_ascii_lowercase();
        if ans != "y" && ans != "yes" {
            println!("models rm: aborted");
            return;
        }
    }
    let removed = remove_local_model(&m.path).unwrap_or_else(|e| exit_curl_err(e));
    if opts.as_json {
        let arr = removed.into_iter().map(|p| Json::String(p.display().to_string())).collect();
        println!("{}", Json::Object(vec![("removed".into(), Json::Array(arr))]).to_json());
    } else {
        for p in removed {
            println!("models rm: removed {}", p.display());
        }
    }
}
