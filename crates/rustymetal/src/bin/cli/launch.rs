//! `rustymetal launch <tool|list>` and `rustymetal disconnect [<tool>|--all]`:
//! coding-agent integration with `0o700`/`0o600` backups, `manifest.json` SHA-256 drift detection,
//! non-destructive `.orig.json` preservation, and atomic `.restore.tmp.<pid>` restore.

use crate::cli::config::{self, CliOverrides};
use crate::cli::daemon;
use crate::cli::launch_agents::{self, AGENTS, ToolKind};
use kernels::metal::sys::fs::{
    OpenNofollowOptions, create_dir_private, permissions_mode, set_file_mode, set_mode,
};
use rustymetal::json::{self, Json};
use rustymetal::sha256::sha256_hex;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

const MANIFEST_SCHEMA_VERSION: u64 = 1;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const LAUNCH_USAGE: &str = "usage: launch <list|claude|aider|opencode|cline|open-webui|editor> [--host <H>] [-p|--port <P>] [--model <ALIAS>] [--api-key <K>] [--config-dir <D>] [--dry-run] [--json] [-- <tool-args...>]";
const DISCONNECT_USAGE: &str = "usage: disconnect [<tool> | --all] [--force] [--json]";

const LAUNCH_HELP: &str = "\
rustymetal launch — Launch or configure a coding agent against local rustymetal serve

usage:
  rustymetal launch list [--json]
  rustymetal launch <tool> [options] [-- <tool-args...>]

tools:
  list         Read-only list of supported tools, config paths, and active backups
  claude       Launch Claude Code (ANTHROPIC_BASE_URL without /v1, ANTHROPIC_API_KEY=\"\")
  aider        Launch Aider (OPENAI_API_BASE=.../v1, --model openai/<alias>)
  opencode     Patch OpenCode config (opencode.json) with reversible 0600 backup
  cline        Patch Cline config (settings.json) with reversible 0600 backup
  open-webui   Patch Open WebUI config (config.json) with reversible 0600 backup
  editor       Patch Editor/Continue config (config.json) with reversible 0600 backup

options:
  --host <HOST>          Target server host (default: 127.0.0.1)
  -p, --port <PORT>      Target server port (default: 8080)
  -m, --model <ALIAS>    Model alias (default: config default_model or 'rustymetal')
  --api-key <KEY>        Bearer API key override
  --config-dir <DIR>     Override target config directory for config-backed tools
  --dry-run              Preview env/args or patched JSON with zero filesystem writes
  --json                 Emit structured JSON output
  -h, --help             Print this help and exit";

const DISCONNECT_HELP: &str = "\
rustymetal disconnect — Restore config files patched by `rustymetal launch`

usage:
  rustymetal disconnect [<tool> | --all] [--force] [--json]

options:
  --all      Restore all active tool configurations recorded in manifest.json
  --force    Overwrite target files even if modified since launch
  --json     Emit structured JSON output
  -h, --help Print this help and exit";

/// Verbatim error emitted (exit `1`) when a config-backed tool's directory does not exist.
pub fn format_missing_config_dir(tool: &str, dir: &Path) -> String {
    format!("launch {tool}: config dir {} not found; pass --dry-run to preview", dir.display())
}

/// Verbatim error emitted (exit `1`) when a config-backed tool has no absolute implicit config root.
pub fn format_unresolved_config_dir(tool: &str) -> String {
    format!(
        "launch {tool}: cannot determine config directory (set XDG_CONFIG_HOME, HOME, or USERPROFILE to an absolute path, or pass --config-dir <DIR>)"
    )
}

/// Shared implicit client config directory resolver for `launch` and `launch list`.
pub fn implicit_client_config_dir(tool: &str) -> Option<PathBuf> {
    let xdg = env_path("XDG_CONFIG_HOME");
    let home = env_path("HOME");
    let user_profile = env_path("USERPROFILE");
    launch_agents::resolve_default_config_dir_from(
        cfg!(windows),
        tool,
        xdg.as_deref(),
        home.as_deref(),
        user_profile.as_deref(),
    )
}

fn anchor_path(path: &Path) -> Result<PathBuf, String> {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot determine current directory: {e}"))?
            .join(path)
    };
    Ok(PathBuf::from_iter(joined.components()))
}

/// Verbatim refusal emitted (exit `1`) when a patched target file drifted before `disconnect`.
pub fn format_disconnect_drift_refusal(path: &Path) -> String {
    format!("disconnect: REFUSED: '{}' modified since launch (pass --force to overwrite)", path.display())
}

/// One active config backup recorded in `manifest.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestEntry {
    pub tool: String,
    pub target_path: String,
    pub backup_file: String,
    pub orig_sha256: String,
    pub patched_sha256: String,
    pub existed: bool,
    pub mode: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Manifest {
    pub entries: Vec<ManifestEntry>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfigLaunchResult {
    pub tool: String,
    pub target_path: PathBuf,
    pub backup_path: Option<PathBuf>,
    pub patched_json: String,
    pub patched_sha256: String,
    pub existed: bool,
    pub preserved_existing_backup: bool,
    pub dry_run: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisconnectRecord {
    pub tool: String,
    pub target_path: PathBuf,
    pub action: &'static str,
    pub forced: bool,
}

pub fn optional_backups_dir() -> Option<PathBuf> {
    daemon::optional_state_dir().map(|d| d.join("backups"))
}

pub fn try_backups_dir() -> Result<PathBuf, String> {
    daemon::try_state_dir().map(|d| d.join("backups"))
}

fn ensure_dir_0700(dir: &Path) -> Result<(), String> {
    if cfg!(windows) && !dir.is_absolute() {
        return Err(format!("launch: refusing relative backup directory on Windows: {}", dir.display()));
    }
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!("launch: unsafe directory {}", dir.display()));
        }
    } else {
        create_dir_private(dir, true)
            .map_err(|e| format!("launch: cannot create {}: {e}", dir.display()))?;
    }
    set_mode(dir, 0o700)
        .map_err(|e| format!("launch: cannot chmod 0700 {}: {e}", dir.display()))
}

fn atomic_write_mode(path: &Path, tmp_name: &str, bytes: &[u8], mode: u32) -> Result<(), String> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    if fs::symlink_metadata(path).is_ok_and(|m| m.file_type().is_symlink()) {
        return Err(format!("refusing to overwrite symlink {}", path.display()));
    }
    let tmp = parent.join(tmp_name);
    let mut f = OpenNofollowOptions::new()
        .write(true)
        .create_new(true)
        .mode(mode)
        .open(&tmp)
        .map_err(|e| format!("cannot create {}: {e}", tmp.display()))?;
    let res = (|| -> std::io::Result<()> {
        set_file_mode(&f, mode)?;
        f.write_all(bytes)?;
        f.sync_all()
    })();
    drop(f);
    if let Err(e) = res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write failed for {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename {} -> {} failed: {e}", tmp.display(), path.display())
    })
}

pub fn load_manifest(backups: &Path) -> Result<Manifest, String> {
    let path = backups.join("manifest.json");
    let text = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Manifest::default()),
        Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
    };
    let doc = json::parse(&text).map_err(|e| format!("invalid manifest JSON in {}: {e}", path.display()))?;
    let arr = doc.get("entries").and_then(Json::as_array).ok_or_else(|| format!("manifest {} missing 'entries'", path.display()))?;
    let mut entries = Vec::with_capacity(arr.len());
    for item in arr {
        let gs = |k: &str| item.get(k).and_then(Json::as_str).map(String::from).ok_or_else(|| format!("manifest missing '{k}'"));
        let existed = item.get("existed").and_then(Json::as_bool).ok_or_else(|| "manifest missing 'existed'".to_string())?;
        let mode_u = item.get("mode").and_then(Json::as_u64).ok_or_else(|| "manifest missing 'mode'".to_string())?;
        entries.push(ManifestEntry {
            tool: gs("tool")?,
            target_path: gs("target_path")?,
            backup_file: gs("backup_file")?,
            orig_sha256: gs("orig_sha256")?,
            patched_sha256: gs("patched_sha256")?,
            existed,
            mode: u32::try_from(mode_u & 0o777).unwrap_or(0o600),
        });
    }
    Ok(Manifest { entries })
}

pub fn save_manifest(backups: &Path, manifest: &Manifest) -> Result<(), String> {
    ensure_dir_0700(backups)?;
    let arr = manifest
        .entries
        .iter()
        .map(|e| {
            Json::Object(vec![
                ("tool".into(), Json::String(e.tool.clone())),
                ("target_path".into(), Json::String(e.target_path.clone())),
                ("backup_file".into(), Json::String(e.backup_file.clone())),
                ("orig_sha256".into(), Json::String(e.orig_sha256.clone())),
                ("patched_sha256".into(), Json::String(e.patched_sha256.clone())),
                ("existed".into(), Json::Bool(e.existed)),
                ("mode".into(), Json::from_u64(u64::from(e.mode & 0o777))),
            ])
        })
        .collect();
    let doc = Json::Object(vec![
        ("schema_version".into(), Json::from_u64(MANIFEST_SCHEMA_VERSION)),
        ("entries".into(), Json::Array(arr)),
    ]);
    let pretty = launch_agents::format_pretty_json(&doc);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    atomic_write_mode(&backups.join("manifest.json"), &format!(".manifest.json.tmp.{}.{seq}", std::process::id()), pretty.as_bytes(), 0o600)
}

/// Apply or dry-run a config-backed tool patch (`opencode`, `cline`, `open-webui`, `editor`).
#[allow(clippy::too_many_arguments)]
pub fn apply_config_launch(
    tool: &str,
    config_dir: &Path,
    filename: &str,
    backups: &Path,
    host: &str,
    port: u16,
    model_alias: &str,
    api_key: Option<&str>,
    dry_run: bool,
) -> Result<ConfigLaunchResult, String> {
    if config_dir.as_os_str().is_empty() {
        return Err(format!("launch {tool}: config dir must not be empty"));
    }
    let target_path = config_dir.join(filename);
    if !dry_run {
        let dm = match fs::symlink_metadata(config_dir) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(format_missing_config_dir(tool, config_dir)),
            Err(e) => return Err(format!("launch {tool}: cannot stat {}: {e}", config_dir.display())),
        };
        if dm.file_type().is_symlink() || !dm.is_dir() {
            return Err(format!("launch {tool}: unsafe config dir {}", config_dir.display()));
        }
        if fs::symlink_metadata(&target_path).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("launch {tool}: refusing symlink target {}", target_path.display()));
        }
    }

    let (existed, orig_bytes, orig_mode) = match fs::symlink_metadata(&target_path) {
        Ok(m) => {
            if m.file_type().is_symlink() {
                return Err(format!("launch {tool}: refusing symlink target {}", target_path.display()));
            }
            let bytes = fs::read(&target_path).map_err(|e| format!("launch {tool}: cannot read {}: {e}", target_path.display()))?;
            (true, bytes, permissions_mode(&m) & 0o777)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (false, Vec::new(), 0o600),
        Err(e) => return Err(format!("launch {tool}: cannot stat {}: {e}", target_path.display())),
    };

    let existing_doc = if existed {
        json::parse_bytes(&orig_bytes).map_err(|e| format!("launch {tool}: invalid JSON in {}: {e}", target_path.display()))?
    } else {
        Json::Object(Vec::new())
    };
    let effective_key = if dry_run { api_key.filter(|k| !k.is_empty()).map(|_| "***") } else { api_key };
    let patched_doc = launch_agents::patch_config_json(tool, existing_doc, host, port, model_alias, effective_key)?;
    let patched_json = launch_agents::format_pretty_json(&patched_doc);
    let patched_sha256 = sha256_hex(patched_json.as_bytes());

    if dry_run {
        return Ok(ConfigLaunchResult {
            tool: tool.into(), target_path, backup_path: None, patched_json,
            patched_sha256, existed, preserved_existing_backup: false, dry_run: true,
        });
    }

    ensure_dir_0700(backups)?;
    let mut manifest = load_manifest(backups)?;
    let target_path = if cfg!(windows) {
        let anchored = anchor_path(&target_path).map_err(|e| format!("launch {tool}: {e}"))?;
        if !anchored.is_absolute() {
            return Err(format!("launch {tool}: refusing relative manifest target {}", anchored.display()));
        }
        anchored
    } else {
        target_path
    };
    let target_str = target_path.display().to_string();
    let backup_file = format!("{tool}.orig.json");
    let backup_path = backups.join(&backup_file);

    let (preserved_existing_backup, write_mode) =
        if let Some(active) = manifest.entries.iter_mut().find(|e| e.tool == tool) {
            if active.target_path != target_str {
                return Err(format!("launch {tool}: active backup exists for '{}' (run `rustymetal disconnect {tool}` first)", active.target_path));
            }
            // NEVER overwrite an existing .orig.json while active in manifest.json.
            active.patched_sha256 = patched_sha256.clone();
            (true, active.mode)
        } else {
            let orig_sha256 = sha256_hex(&orig_bytes);
            if existed {
                let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
                atomic_write_mode(&backup_path, &format!(".{backup_file}.tmp.{}.{seq}", std::process::id()), &orig_bytes, 0o600)?;
            }
            manifest.entries.push(ManifestEntry {
                tool: tool.into(), target_path: target_str, backup_file, orig_sha256,
                patched_sha256: patched_sha256.clone(), existed, mode: orig_mode,
            });
            (false, orig_mode)
        };

    save_manifest(backups, &manifest)?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    atomic_write_mode(&target_path, &format!(".{filename}.tmp.{}.{seq}", std::process::id()), patched_json.as_bytes(), write_mode)?;

    Ok(ConfigLaunchResult {
        tool: tool.into(), target_path, backup_path: Some(backup_path), patched_json,
        patched_sha256, existed, preserved_existing_backup, dry_run: false,
    })
}

/// Hash-verified atomic restore (`disconnect`) of one or all active manifest entries.
pub fn disconnect_entries(
    backups: &Path,
    tool_filter: Option<&str>,
    force: bool,
) -> Result<Vec<DisconnectRecord>, String> {
    let mut manifest = load_manifest(backups)?;
    let selected_tools: Vec<String> = match tool_filter {
        Some(t) => {
            if !manifest.entries.iter().any(|e| e.tool.eq_ignore_ascii_case(t)) {
                return Err(format!("disconnect: no active backup for '{t}'"));
            }
            vec![t.to_ascii_lowercase()]
        }
        None => manifest.entries.iter().map(|e| e.tool.clone()).collect(),
    };

    let mut records = Vec::new();
    for tool_name in selected_tools {
        let Some(idx) = manifest.entries.iter().position(|e| e.tool.eq_ignore_ascii_case(&tool_name)) else { continue };
        let entry = manifest.entries[idx].clone();
        let target = PathBuf::from(&entry.target_path);

        if fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink()) {
            return Err(format!("disconnect: refusing symlink target '{}'", target.display()));
        }
        let current_matches = match fs::read(&target) {
            Ok(cur) => sha256_hex(&cur) == entry.patched_sha256,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(format!("disconnect: cannot read {}: {e}", target.display())),
        };
        if !current_matches && !force {
            return Err(format_disconnect_drift_refusal(&target));
        }

        let backup_path = backups.join(&entry.backup_file);
        let action = if entry.existed {
            if fs::symlink_metadata(&backup_path).is_ok_and(|m| m.file_type().is_symlink()) {
                return Err(format!("disconnect: refusing symlink backup '{}'", backup_path.display()));
            }
            let orig_bytes = fs::read(&backup_path).map_err(|e| format!("disconnect: cannot read backup {}: {e}", backup_path.display()))?;
            let bak_hash = sha256_hex(&orig_bytes);
            if bak_hash != entry.orig_sha256 {
                return Err(format!("disconnect: backup '{}' integrity mismatch", backup_path.display()));
            }
            let tmp_restore = format!(".restore.tmp.{}", std::process::id());
            if let Some(parent) = target.parent() {
                let stale = parent.join(&tmp_restore);
                if let Ok(m) = fs::symlink_metadata(&stale) {
                    if m.file_type().is_symlink() {
                        return Err(format!("disconnect: refusing symlink temp file '{}'", stale.display()));
                    }
                    if m.is_file() {
                        let _ = fs::remove_file(&stale);
                    }
                }
            }
            atomic_write_mode(&target, &tmp_restore, &orig_bytes, entry.mode)?;
            let _ = fs::remove_file(&backup_path);
            "restored"
        } else {
            match fs::remove_file(&target) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(format!("disconnect: cannot remove {}: {e}", target.display())),
            }
            let _ = fs::remove_file(&backup_path);
            "removed"
        };

        manifest.entries.remove(idx);
        save_manifest(backups, &manifest)?;
        records.push(DisconnectRecord { tool: entry.tool, target_path: target, action, forced: force && !current_matches });
    }
    Ok(records)
}

fn usage(msg: &str) -> ! {
    eprintln!("{msg}");
    std::process::exit(2);
}

fn fail(prefix: &str, msg: &str) -> ! {
    if msg.starts_with(prefix) { eprintln!("{msg}"); } else { eprintln!("{prefix}: {msg}"); }
    std::process::exit(1);
}

fn env_path(key: &str) -> Option<PathBuf> {
    std::env::var_os(key).map(PathBuf::from).filter(|p| !p.as_os_str().is_empty())
}

fn run_list(as_json: bool) {
    let manifest = optional_backups_dir()
        .and_then(|b| load_manifest(&b).ok())
        .unwrap_or_default();
    if as_json {
        let items: Vec<Json> = AGENTS
            .iter()
            .map(|a| {
                let cfg_dir = implicit_client_config_dir(a.id);
                let cfg_exists = cfg_dir.as_deref().is_some_and(Path::is_dir);
                let active = manifest.entries.iter().any(|e| e.tool == a.id);
                Json::Object(vec![
                    ("id".into(), Json::String(a.id.into())),
                    ("label".into(), Json::String(a.label.into())),
                    ("kind".into(), Json::String(a.kind.as_str().into())),
                    ("config_dir".into(), cfg_dir.map_or(Json::Null, |p| Json::String(p.display().to_string()))),
                    ("config_dir_exists".into(), Json::Bool(cfg_exists)),
                    ("active_backup".into(), Json::Bool(active)),
                    ("summary".into(), Json::String(a.summary.into())),
                ])
            })
            .collect();
        println!("{}", Json::Object(vec![("tools".into(), Json::Array(items))]).to_json());
        return;
    }
    println!("{:<12} {:<8} {:<8} SUMMARY", "TOOL", "KIND", "ACTIVE");
    for a in AGENTS {
        let active = if manifest.entries.iter().any(|e| e.tool == a.id) { "yes" } else { "-" };
        println!("{:<12} {:<8} {:<8} {}", a.id, a.kind.as_str(), active, a.summary);
    }
}

pub fn run_cli(args: Vec<String>) {
    let Some(first) = args.first().map(String::as_str) else { usage(LAUNCH_USAGE) };
    if first == "-h" || first == "--help" { println!("{LAUNCH_HELP}"); return; }
    if first == "list" {
        if args[1..].iter().any(|a| a == "-h" || a == "--help") { println!("{LAUNCH_HELP}"); return; }
        let mut as_json = false;
        for a in &args[1..] {
            if a == "--json" { as_json = true; } else { usage(LAUNCH_USAGE); }
        }
        run_list(as_json);
        return;
    }
    let Some(agent) = launch_agents::find_agent(first) else { usage(LAUNCH_USAGE) };
    let (mut host, mut port, mut model, mut api_key) = (None, None, None, None);
    let (mut cfg_dir_ov, mut dry_run, mut as_json) = (None, false, false);
    let mut extra_args = Vec::new();
    let mut i = 1;
    while i < args.len() {
        let arg = args[i].as_str();
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(flag, value)| (flag, Some(value)));
        let next = |idx: &mut usize| -> String {
            inline.map(str::to_owned).unwrap_or_else(|| {
                *idx += 1;
                args.get(*idx).cloned().unwrap_or_else(|| usage(LAUNCH_USAGE))
            })
        };
        match flag {
            "-h" | "--help" if inline.is_none() => { println!("{LAUNCH_HELP}"); return; }
            "--" if inline.is_none() => { extra_args.extend(args[i + 1..].iter().cloned()); break; }
            "--host" => host = Some(next(&mut i)),
            "-p" | "--port" => port = Some(next(&mut i).parse::<u16>().ok().filter(|&p| p > 0).unwrap_or_else(|| usage(LAUNCH_USAGE))),
            "-m" | "--model" => model = Some(next(&mut i)),
            "--api-key" => api_key = Some(next(&mut i)),
            "--config-dir" => cfg_dir_ov = Some(PathBuf::from(next(&mut i))),
            "--dry-run" if inline.is_none() => dry_run = true,
            "--json" if inline.is_none() => as_json = true,
            _ => usage(LAUNCH_USAGE),
        }
        i += 1;
    }
    let resolved = config::load_resolved(&CliOverrides { host, port, models_dir: None, default_model: model.clone(), api_key })
        .unwrap_or_else(|e| fail("launch", &e));
    let model_alias = model.or(resolved.default_model).unwrap_or_else(|| "rustymetal".into());

    match agent.kind {
        ToolKind::Env => {
            let (np_u, np_l) = (std::env::var("NO_PROXY").ok(), std::env::var("no_proxy").ok());
            let spec = launch_agents::build_env_launch_spec(
                agent.id, &resolved.host, resolved.port, &model_alias,
                resolved.api_key.as_deref(), (np_u.as_deref(), np_l.as_deref()), &extra_args,
            )
            .unwrap_or_else(|e| fail("launch", &e));
            if dry_run {
                let shown = launch_agents::masked_env_for_display(&spec);
                if as_json {
                    let env_obj = Json::Object(shown.into_iter().map(|(k, v)| (k, Json::String(v))).collect());
                    let doc = Json::Object(vec![
                        ("dry_run".into(), Json::Bool(true)),
                        ("tool".into(), Json::String(spec.tool)),
                        ("binary".into(), Json::String(spec.binary)),
                        ("args".into(), Json::Array(spec.args.into_iter().map(Json::String).collect())),
                        ("env".into(), env_obj),
                        ("api_key_set".into(), Json::Bool(spec.api_key_set)),
                    ]);
                    println!("{}", doc.to_json());
                } else {
                    println!("launch {} (dry-run):", spec.tool);
                    for (k, v) in &shown { println!("  {k}={v}"); }
                    println!("  cmd: {} {}", spec.binary, spec.args.join(" "));
                }
                return;
            }
            let mut cmd = Command::new(&spec.binary);
            cmd.args(&spec.args);
            for (k, v) in &spec.env { cmd.env(k, v); }
            let status = cmd.status().unwrap_or_else(|e| fail("launch", &format!("failed to execute '{}': {e}", spec.binary)));
            if !status.success() { std::process::exit(status.code().unwrap_or(1)); }
        }
        ToolKind::Config => {
            let cfg_dir = match cfg_dir_ov {
                Some(dir) if !dir.as_os_str().is_empty() => dir,
                Some(_) => fail("launch", &format!("launch {}: --config-dir must not be empty", agent.id)),
                None => implicit_client_config_dir(agent.id)
                    .unwrap_or_else(|| fail("launch", &format_unresolved_config_dir(agent.id))),
            };
            let backups = if dry_run {
                PathBuf::new()
            } else {
                try_backups_dir().unwrap_or_else(|e| fail("launch", &e))
            };
            let res = apply_config_launch(
                agent.id, &cfg_dir, agent.config_filename.unwrap_or("config.json"), &backups,
                &resolved.host, resolved.port, &model_alias, resolved.api_key.as_deref(), dry_run,
            )
            .unwrap_or_else(|e| fail("launch", &e));
            if as_json {
                let doc = Json::Object(vec![
                    ("dry_run".into(), Json::Bool(res.dry_run)),
                    ("tool".into(), Json::String(res.tool)),
                    ("target_path".into(), Json::String(res.target_path.display().to_string())),
                    ("backup_path".into(), res.backup_path.as_ref().map_or(Json::Null, |p| Json::String(p.display().to_string()))),
                    ("patched_sha256".into(), Json::String(res.patched_sha256)),
                    ("existed".into(), Json::Bool(res.existed)),
                    ("preserved_existing_backup".into(), Json::Bool(res.preserved_existing_backup)),
                ]);
                println!("{}", doc.to_json());
            } else if res.dry_run {
                println!("launch {} (dry-run — zero writes, target {}):\n{}", res.tool, res.target_path.display(), res.patched_json);
            } else {
                println!("launch {}: patched {} (revert with `rustymetal disconnect {}`)", res.tool, res.target_path.display(), res.tool);
            }
        }
    }
}

pub fn run_disconnect_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") { println!("{DISCONNECT_HELP}"); return; }
    let (mut tool_filter, mut all, mut force, mut as_json) = (None, false, false, false);
    for a in &args {
        match a.as_str() {
            "--all" => all = true,
            "--force" => force = true,
            "--json" => as_json = true,
            s if !s.starts_with('-') && tool_filter.is_none() => tool_filter = Some(s.to_string()),
            _ => usage(DISCONNECT_USAGE),
        }
    }
    if all && tool_filter.is_some() { usage(DISCONNECT_USAGE); }
    let backups = try_backups_dir().unwrap_or_else(|e| fail("disconnect", &e));
    let records = disconnect_entries(&backups, tool_filter.as_deref(), force)
        .unwrap_or_else(|e| fail("disconnect", &e));
    if as_json {
        let items: Vec<Json> = records
            .iter()
            .map(|r| Json::Object(vec![
                ("tool".into(), Json::String(r.tool.clone())),
                ("target_path".into(), Json::String(r.target_path.display().to_string())),
                ("action".into(), Json::String(r.action.into())),
                ("forced".into(), Json::Bool(r.forced)),
            ]))
            .collect();
        println!("{}", Json::Object(vec![("disconnected".into(), Json::Array(items))]).to_json());
    } else if records.is_empty() {
        println!("disconnect: no active tool configurations");
    } else {
        for r in &records {
            println!("disconnect: {} {} ({})", r.action, r.target_path.display(), r.tool);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("rustymetal-launch-u-{tag}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn config_launch_manifest_orig_preservation_and_drift_refusal() {
        let root = temp_dir("flow");
        let (cfg_dir, bdir) = (root.join("opencode"), root.join("backups"));

        let missing = apply_config_launch("opencode", &cfg_dir, "opencode.json", &bdir, "127.0.0.1", 8080, "qwen3-8b", None, false);
        assert_eq!(missing.err().as_deref(), Some(format!("launch opencode: config dir {} not found; pass --dry-run to preview", cfg_dir.display()).as_str()));

        let dry = apply_config_launch("opencode", &cfg_dir, "opencode.json", &bdir, "127.0.0.1", 8080, "qwen3-8b", None, true)
            .unwrap_or_else(|e| panic!("dry: {e}"));
        assert!(dry.dry_run && !cfg_dir.exists() && !bdir.exists());

        fs::create_dir_all(&cfg_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
        let target = cfg_dir.join("opencode.json");
        let orig = "{\"theme\":\"dark\"}\n";
        fs::write(&target, orig).unwrap_or_else(|e| panic!("write: {e}"));
        set_mode(&target, 0o640).unwrap_or_else(|e| panic!("chmod: {e}"));

        let r1 = apply_config_launch("opencode", &cfg_dir, "opencode.json", &bdir, "127.0.0.1", 8080, "qwen3-8b", None, false).unwrap_or_else(|e| panic!("r1: {e}"));
        assert!(!r1.preserved_existing_backup);
        #[cfg(unix)]
        {
            assert_eq!(fs::metadata(&bdir).map(|m| permissions_mode(&m) & 0o777).ok(), Some(0o700));
            assert_eq!(fs::metadata(bdir.join("manifest.json")).map(|m| permissions_mode(&m) & 0o777).ok(), Some(0o600));
            assert_eq!(fs::metadata(bdir.join("opencode.orig.json")).map(|m| permissions_mode(&m) & 0o777).ok(), Some(0o600));
        }

        let r2 = apply_config_launch("opencode", &cfg_dir, "opencode.json", &bdir, "127.0.0.1", 9090, "gemma4-e4b", None, false).unwrap_or_else(|e| panic!("r2: {e}"));
        assert!(r2.preserved_existing_backup);
        assert_eq!(fs::read_to_string(bdir.join("opencode.orig.json")).ok().as_deref(), Some(orig));

        fs::write(&target, "{\"theme\":\"edited\"}\n").unwrap_or_else(|e| panic!("edit: {e}"));
        let drift = disconnect_entries(&bdir, Some("opencode"), false);
        assert_eq!(drift.err().as_deref(), Some(format!("disconnect: REFUSED: '{}' modified since launch (pass --force to overwrite)", target.display()).as_str()));

        let recs = disconnect_entries(&bdir, Some("opencode"), true).unwrap_or_else(|e| panic!("force: {e}"));
        assert_eq!(recs[0].action, "restored");
        assert!(recs[0].forced);
        assert_eq!(fs::read_to_string(&target).ok().as_deref(), Some(orig));
        #[cfg(unix)]
        assert_eq!(fs::metadata(&target).map(|m| permissions_mode(&m) & 0o777).ok(), Some(0o640));
        assert!(!bdir.join("opencode.orig.json").exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn disconnect_removes_newly_created_file_when_existed_is_false() {
        let root = temp_dir("newfile");
        let (cfg_dir, bdir) = (root.join("cline"), root.join("backups"));
        fs::create_dir_all(&cfg_dir).unwrap_or_else(|e| panic!("mkdir: {e}"));
        let target = cfg_dir.join("settings.json");

        let res = apply_config_launch("cline", &cfg_dir, "settings.json", &bdir, "127.0.0.1", 8080, "qwen3-8b", None, false).unwrap_or_else(|e| panic!("apply: {e}"));
        assert!(!res.existed && target.exists());
        let recs = disconnect_entries(&bdir, Some("cline"), false).unwrap_or_else(|e| panic!("disconnect: {e}"));
        assert_eq!(recs[0].action, "removed");
        assert!(!target.exists());
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn anchor_path_makes_relative_targets_absolute_and_preserves_absolute() {
        let cwd = std::env::current_dir().unwrap_or_else(|e| panic!("cwd: {e}"));
        let rel = anchor_path(Path::new("rel-cline/settings.json"))
            .unwrap_or_else(|e| panic!("anchor rel: {e}"));
        assert!(rel.is_absolute());
        assert_eq!(rel, cwd.join("rel-cline").join("settings.json"));

        let abs_in = cwd.join("abs-opencode").join("opencode.json");
        let abs_out = anchor_path(&abs_in).unwrap_or_else(|e| panic!("anchor abs: {e}"));
        assert_eq!(abs_out, abs_in);
    }
}
