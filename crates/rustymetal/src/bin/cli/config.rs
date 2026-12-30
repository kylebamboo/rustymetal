//! Persistent CLI configuration (`$XDG_CONFIG_HOME/rustymetal/config.json`) with strict
//! `schema_version: 1` validation, `0o700`/`0o600` atomic writes, `api_key` masking, and
//! deterministic precedence (`CLI > RUSTYMETAL_* > config.json > defaults`).

use kernels::metal::sys::fs::{
    OpenNofollowOptions, create_dir_private, set_file_mode, set_mode, windows_local_app_data_root,
};
use rustymetal::json::{self, Json};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

pub const SCHEMA_VERSION: u64 = 1;
pub const DEFAULT_HOST: &str = "127.0.0.1";
pub const DEFAULT_PORT: u16 = 8080;

const ALLOWED_KEYS: &[&str] = &[
    "schema_version",
    "host",
    "port",
    "models_dir",
    "default_model",
    "api_key",
];

const USAGE: &str = "usage: config [show [--json] | path | get <key> | set <key> <value> | unset <key>]";

const HELP: &str = "\
rustymetal config — Inspect and update persistent rustymetal CLI settings

usage:
  rustymetal config [subcommand] [options]

subcommands:
  show [--json]        Print effective config (CLI > RUSTYMETAL_* > config.json > defaults; masks api_key)
  path                 Print the config.json file path
  get <key>            Print one effective setting (masks api_key)
  set <key> <value>    Update a setting in config.json (0600 atomic write)
  unset <key>          Remove an optional setting from config.json

keys:
  host, port, models_dir, default_model, api_key

options:
  --json               Emit JSON output (for show / get)
  -h, --help           Print this help and exit";

/// Raw settings stored in `config.json` (`schema_version: 1`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ConfigFile {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub models_dir: Option<String>,
    pub default_model: Option<String>,
    pub api_key: Option<String>,
}

/// Environment overrides (`RUSTYMETAL_*`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EnvOverrides {
    pub host: Option<String>,
    pub port: Option<String>,
    pub models_dir: Option<String>,
    pub default_model: Option<String>,
    pub api_key: Option<String>,
    pub home: Option<String>,
}

/// CLI flag overrides (highest precedence).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CliOverrides {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub models_dir: Option<String>,
    pub default_model: Option<String>,
    pub api_key: Option<String>,
}

/// Effective resolved configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedConfig {
    pub host: String,
    pub port: u16,
    pub models_dir: PathBuf,
    pub default_model: Option<String>,
    pub api_key: Option<String>,
}

/// Explicit error returned on Windows when no absolute per-user config directory can be resolved.
pub const WINDOWS_CONFIG_PATH_ERR: &str = "config: cannot determine per-user config directory on Windows (set LOCALAPPDATA, USERPROFILE, XDG_CONFIG_HOME, or HOME to an absolute path)";

/// Pure resolver for `config.json`.
///
/// Preserves `XDG_CONFIG_HOME > HOME` overrides and Unix defaults unchanged. On Windows, falls
/// back to absolute `%LOCALAPPDATA%\rustymetal\config\config.json` and returns `None` (never a
/// CWD-relative path) when no absolute per-user root is available.
pub fn resolve_config_path_from(
    windows: bool,
    xdg_config_home: Option<&Path>,
    home: Option<&Path>,
    windows_local_app_data: Option<&Path>,
) -> Option<PathBuf> {
    let valid = |p: &Path| !p.as_os_str().is_empty() && (!windows || p.is_absolute());
    if let Some(xdg) = xdg_config_home.filter(|p| valid(p)) {
        return Some(xdg.join("rustymetal").join("config.json"));
    }
    if let Some(h) = home.filter(|p| valid(p)) {
        return Some(h.join(".config").join("rustymetal").join("config.json"));
    }
    if windows {
        return windows_local_app_data
            .filter(|p| valid(p))
            .map(|local| local.join("rustymetal").join("config").join("config.json"));
    }
    Some(PathBuf::from(".config").join("rustymetal").join("config.json"))
}

/// Optional config path for read-only callers (`None` on Windows when no absolute per-user root
/// is available, treating config as absent rather than reading CWD).
pub fn optional_config_path() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let local = windows_local_app_data_root();
    resolve_config_path_from(cfg!(windows), xdg.as_deref(), home.as_deref(), local.as_deref())
}

/// Resolve `config.json` path, failing closed on Windows when no absolute per-user root exists.
pub fn try_config_path() -> Result<PathBuf, String> {
    optional_config_path().ok_or_else(|| WINDOWS_CONFIG_PATH_ERR.to_string())
}

/// Pure resolver for the per-user state directory (never falls back to CWD on Windows).
pub fn resolve_state_dir_from(
    windows: bool,
    xdg_state_home: Option<&Path>,
    home: Option<&Path>,
    windows_local_app_data: Option<&Path>,
) -> Option<PathBuf> {
    let valid = |p: &Path| !p.as_os_str().is_empty() && (!windows || p.is_absolute());
    if let Some(xdg) = xdg_state_home.filter(|p| valid(p)) {
        return Some(xdg.join("rustymetal"));
    }
    if let Some(h) = home.filter(|p| valid(p)) {
        return Some(h.join(".local").join("state").join("rustymetal"));
    }
    if windows {
        return windows_local_app_data
            .filter(|p| valid(p))
            .map(|l| l.join("rustymetal").join("state"));
    }
    Some(PathBuf::from(".local").join("state").join("rustymetal"))
}

/// Optional per-user state directory for read-only callers (`None` on Windows when no absolute
/// per-user root is available, never falling back to CWD).
pub fn optional_state_dir() -> Option<PathBuf> {
    let xdg = std::env::var_os("XDG_STATE_HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|p| !p.as_os_str().is_empty());
    let local = windows_local_app_data_root();
    resolve_state_dir_from(cfg!(windows), xdg.as_deref(), home.as_deref(), local.as_deref())
}

#[cfg(test)]
pub fn config_path_from(xdg_config_home: Option<&Path>, home: Option<&Path>) -> PathBuf {
    resolve_config_path_from(false, xdg_config_home, home, None)
        .unwrap_or_else(|| PathBuf::from(".config").join("rustymetal").join("config.json"))
}

/// Default models directory (`$HOME/models`).
pub fn default_models_dir(home: Option<&str>) -> PathBuf {
    match home.filter(|s| !s.is_empty()) {
        Some(h) => PathBuf::from(h).join("models"),
        None => PathBuf::from("models"),
    }
}

/// Read `RUSTYMETAL_*` and `HOME` (or `%USERPROFILE%` on Windows) from the process environment.
pub fn read_env() -> EnvOverrides {
    let get = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    #[cfg(windows)]
    let home = get("HOME").or_else(|| get("USERPROFILE").filter(|p| Path::new(p).is_absolute()));
    #[cfg(not(windows))]
    let home = get("HOME");
    EnvOverrides {
        host: get("RUSTYMETAL_HOST"),
        port: get("RUSTYMETAL_PORT"),
        models_dir: get("RUSTYMETAL_MODELS_DIR"),
        default_model: get("RUSTYMETAL_DEFAULT_MODEL"),
        api_key: get("RUSTYMETAL_API_KEY"),
        home,
    }
}

/// Mask a secret key so plaintext never appears in terminal or JSON output.
pub fn mask_api_key(key: Option<&str>) -> Option<&'static str> {
    key.filter(|k| !k.is_empty()).map(|_| "***")
}

/// Parse strict `schema_version: 1` `config.json` content.
pub fn parse_config_str(text: &str, path: &Path) -> Result<ConfigFile, String> {
    let doc = json::parse(text)
        .map_err(|e| format!("config: invalid JSON in {}: {e}", path.display()))?;
    let Some(entries) = doc.as_object() else {
        return Err(format!("config: root must be a JSON object in {}", path.display()));
    };
    let mut saw_version = false;
    let mut cfg = ConfigFile::default();
    for (k, v) in entries {
        if !ALLOWED_KEYS.contains(&k.as_str()) {
            return Err(format!("config: unknown key \"{k}\" in {}", path.display()));
        }
        match k.as_str() {
            "schema_version" => {
                if v.as_u64() != Some(SCHEMA_VERSION) {
                    return Err(format!(
                        "config: unsupported schema_version in {} (expected {SCHEMA_VERSION})",
                        path.display()
                    ));
                }
                saw_version = true;
            }
            "host" => {
                if !v.is_null() {
                    let s = v.as_str().ok_or_else(|| {
                        format!("config: key \"host\" must be a string in {}", path.display())
                    })?;
                    if s.is_empty() {
                        return Err(format!("config: key \"host\" cannot be empty in {}", path.display()));
                    }
                    cfg.host = Some(s.to_string());
                }
            }
            "port" => {
                if !v.is_null() {
                    let n = v.as_u64().ok_or_else(|| {
                        format!("config: key \"port\" must be an integer in {}", path.display())
                    })?;
                    let p = u16::try_from(n).ok().filter(|&p| p > 0).ok_or_else(|| {
                        format!("config: key \"port\" out of range 1..=65535 in {}", path.display())
                    })?;
                    cfg.port = Some(p);
                }
            }
            "models_dir" => {
                if !v.is_null() {
                    let s = v.as_str().ok_or_else(|| {
                        format!("config: key \"models_dir\" must be a string in {}", path.display())
                    })?;
                    if !s.is_empty() {
                        cfg.models_dir = Some(s.to_string());
                    }
                }
            }
            "default_model" => {
                if !v.is_null() {
                    let s = v.as_str().ok_or_else(|| {
                        format!("config: key \"default_model\" must be a string in {}", path.display())
                    })?;
                    if !s.is_empty() {
                        cfg.default_model = Some(s.to_string());
                    }
                }
            }
            "api_key" => {
                if !v.is_null() {
                    let s = v.as_str().ok_or_else(|| {
                        format!("config: key \"api_key\" must be a string in {}", path.display())
                    })?;
                    if !s.is_empty() {
                        cfg.api_key = Some(s.to_string());
                    }
                }
            }
            _ => {
                return Err(format!("config: unknown key \"{k}\" in {}", path.display()));
            }
        }
    }
    if !saw_version {
        return Err(format!(
            "config: missing required \"schema_version\": {SCHEMA_VERSION} in {}",
            path.display()
        ));
    }
    Ok(cfg)
}

/// Load `config.json` from `path`. Returns `Ok(None)` when the file does not exist.
pub fn load_config_from(path: &Path) -> Result<Option<ConfigFile>, String> {
    let text = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("config: cannot read {}: {e}", path.display())),
    };
    parse_config_str(&text, path).map(Some)
}

/// Resolve configuration using precedence `CLI > RUSTYMETAL_* > config.json > defaults`.
pub fn resolve_with(
    file: Option<&ConfigFile>,
    env: &EnvOverrides,
    cli: &CliOverrides,
) -> Result<ResolvedConfig, String> {
    let override_port = match (cli.port, env.port.as_deref()) {
        (Some(port), _) => Some(port),
        (None, Some(raw)) => {
            let p = raw
                .parse::<u16>()
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| format!("config: invalid RUSTYMETAL_PORT {raw:?} (expected 1..=65535)"))?;
            Some(p)
        }
        (None, None) => None,
    };
    let host = cli
        .host
        .clone()
        .or_else(|| env.host.clone())
        .or_else(|| file.and_then(|f| f.host.clone()))
        .unwrap_or_else(|| DEFAULT_HOST.to_string());
    let port = override_port
        .or_else(|| file.and_then(|f| f.port))
        .unwrap_or(DEFAULT_PORT);
    let models_dir = cli
        .models_dir
        .clone()
        .or_else(|| env.models_dir.clone())
        .or_else(|| file.and_then(|f| f.models_dir.clone()))
        .map(PathBuf::from)
        .unwrap_or_else(|| default_models_dir(env.home.as_deref()));
    let default_model = cli
        .default_model
        .clone()
        .or_else(|| env.default_model.clone())
        .or_else(|| file.and_then(|f| f.default_model.clone()));
    let api_key = cli
        .api_key
        .clone()
        .or_else(|| env.api_key.clone())
        .or_else(|| file.and_then(|f| f.api_key.clone()));
    Ok(ResolvedConfig {
        host,
        port,
        models_dir,
        default_model,
        api_key,
    })
}

#[cfg(test)]
#[test]
fn explicit_cli_port_skips_invalid_environment_port() {
    let file = ConfigFile { port: Some(8888), ..ConfigFile::default() };
    let cli = CliOverrides { port: Some(9090), ..CliOverrides::default() };
    for invalid in ["bad", "0", "65536"] {
        let env = EnvOverrides { port: Some(invalid.into()), ..EnvOverrides::default() };
        let resolved = resolve_with(Some(&file), &env, &cli).unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(resolved.port, 9090);
        assert_eq!(
            resolve_with(Some(&file), &env, &CliOverrides::default()).err(),
            Some(format!("config: invalid RUSTYMETAL_PORT {invalid:?} (expected 1..=65535)")),
        );
    }
}

/// Load `config.json` (treating an unresolved `None` path as absent without reading CWD)
/// and resolve with `env` + `cli` overrides.
pub fn load_resolved_with_path(
    path: Option<&Path>,
    env: &EnvOverrides,
    cli: &CliOverrides,
) -> Result<ResolvedConfig, String> {
    let file = match path {
        Some(p) => load_config_from(p)?,
        None => None,
    };
    resolve_with(file.as_ref(), env, cli)
}

/// Load `config.json` and resolve with process env + CLI overrides.
pub fn load_resolved(cli: &CliOverrides) -> Result<ResolvedConfig, String> {
    let path = optional_config_path();
    let env = read_env();
    load_resolved_with_path(path.as_deref(), &env, cli)
}

/// Format `ConfigFile` as pretty JSON with `schema_version: 1`.
pub fn format_config_json(cfg: &ConfigFile) -> String {
    let mut fields: Vec<(String, Json)> = vec![("schema_version".into(), Json::from_u64(SCHEMA_VERSION))];
    if let Some(h) = &cfg.host {
        fields.push(("host".into(), Json::String(h.clone())));
    }
    if let Some(p) = cfg.port {
        fields.push(("port".into(), Json::from_u64(u64::from(p))));
    }
    if let Some(m) = &cfg.models_dir {
        fields.push(("models_dir".into(), Json::String(m.clone())));
    }
    if let Some(d) = &cfg.default_model {
        fields.push(("default_model".into(), Json::String(d.clone())));
    }
    if let Some(k) = &cfg.api_key {
        fields.push(("api_key".into(), Json::String(k.clone())));
    }
    let mut out = String::from("{\n");
    for (i, (k, v)) in fields.iter().enumerate() {
        out.push_str("  ");
        json::write_string(k, &mut out);
        out.push_str(": ");
        out.push_str(&v.to_json());
        if i + 1 < fields.len() {
            out.push(',');
        }
        out.push('\n');
    }
    out.push_str("}\n");
    out
}

/// Atomically save `cfg` to `path`: ensures parent dir `0o700`, writes `.config.json.tmp.<pid>`
/// with `mode(0o600)` + `create_new(true)` + `sync_all()`, then atomically renames into place.
pub fn save_config_to(path: &Path, cfg: &ConfigFile) -> Result<(), String> {
    if cfg!(windows) && !path.is_absolute() {
        return Err(format!(
            "config: refusing relative config path on Windows: {}",
            path.display()
        ));
    }
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Ok(meta) = fs::symlink_metadata(parent) {
        if meta.file_type().is_symlink() {
            return Err(format!("config: refusing symlink parent directory {}", parent.display()));
        }
        if !meta.is_dir() {
            return Err(format!("config: parent is not a directory: {}", parent.display()));
        }
    } else {
        create_dir_private(parent, true)
            .map_err(|e| format!("config: cannot create {}: {e}", parent.display()))?;
    }
    set_mode(parent, 0o700)
        .map_err(|e| format!("config: cannot chmod 0700 {}: {e}", parent.display()))?;

    if let Ok(meta) = fs::symlink_metadata(path)
        && meta.file_type().is_symlink()
    {
        return Err(format!("config: refusing to overwrite symlink {}", path.display()));
    }

    let tmp = parent.join(format!(".config.json.tmp.{}", std::process::id()));
    let content = format_config_json(cfg);
    let mut f = OpenNofollowOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp)
        .map_err(|e| format!("config: cannot create temp file {}: {e}", tmp.display()))?;

    let write_res = (|| -> std::io::Result<()> {
        set_file_mode(&f, 0o600)?;
        f.write_all(content.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();
    drop(f);
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("config: write failed for {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("config: rename {} -> {} failed: {e}", tmp.display(), path.display())
    })
}

/// Render resolved config as a masked JSON object (never exposes plaintext `api_key`).
#[cfg(test)]
pub fn render_resolved_json(cfg: &ResolvedConfig, path: &Path) -> String {
    render_resolved_json_opt(cfg, Some(path))
}

fn render_resolved_json_opt(cfg: &ResolvedConfig, path: Option<&Path>) -> String {
    let fields = vec![
        ("schema_version".into(), Json::from_u64(SCHEMA_VERSION)),
        (
            "path".into(),
            path.map_or(Json::Null, |p| Json::String(p.display().to_string())),
        ),
        ("host".into(), Json::String(cfg.host.clone())),
        ("port".into(), Json::from_u64(u64::from(cfg.port))),
        ("models_dir".into(), Json::String(cfg.models_dir.display().to_string())),
        (
            "default_model".into(),
            cfg.default_model.as_ref().map_or(Json::Null, |s| Json::String(s.clone())),
        ),
        (
            "api_key".into(),
            mask_api_key(cfg.api_key.as_deref()).map_or(Json::Null, |m| Json::String(m.into())),
        ),
        ("api_key_set".into(), Json::Bool(cfg.api_key.as_deref().is_some_and(|s| !s.is_empty()))),
    ];
    Json::Object(fields).to_json()
}

/// Render resolved config as human-readable lines (never exposes plaintext `api_key`).
#[cfg(test)]
pub fn render_resolved_text(cfg: &ResolvedConfig, path: &Path) -> String {
    render_resolved_text_opt(cfg, Some(path))
}

fn render_resolved_text_opt(cfg: &ResolvedConfig, path: Option<&Path>) -> String {
    let path_str = path.map_or_else(|| "(unavailable)".to_string(), |p| p.display().to_string());
    let default_model = cfg.default_model.as_deref().unwrap_or("(unset)");
    let api_key = mask_api_key(cfg.api_key.as_deref()).unwrap_or("(unset)");
    format!(
        "path:          {}\nhost:          {}\nport:          {}\nmodels_dir:    {}\ndefault_model: {}\napi_key:       {}\n",
        path_str,
        cfg.host,
        cfg.port,
        cfg.models_dir.display(),
        default_model,
        api_key
    )
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn fail(msg: &str) -> ! {
    if msg.starts_with("config:") {
        eprintln!("{msg}");
    } else {
        eprintln!("config: {msg}");
    }
    std::process::exit(1);
}

pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let opt_path = optional_config_path();
    let Some(first) = args.first().map(String::as_str) else {
        let cfg = load_resolved(&CliOverrides::default()).unwrap_or_else(|e| fail(&e));
        print!("{}", render_resolved_text_opt(&cfg, opt_path.as_deref()));
        return;
    };
    match first {
        "--json" if args.len() == 1 => {
            let cfg = load_resolved(&CliOverrides::default()).unwrap_or_else(|e| fail(&e));
            println!("{}", render_resolved_json_opt(&cfg, opt_path.as_deref()));
        }
        "show" => {
            let mut as_json = false;
            for a in &args[1..] {
                match a.as_str() {
                    "--json" => as_json = true,
                    _ => usage(),
                }
            }
            let cfg = load_resolved(&CliOverrides::default()).unwrap_or_else(|e| fail(&e));
            if as_json {
                println!("{}", render_resolved_json_opt(&cfg, opt_path.as_deref()));
            } else {
                print!("{}", render_resolved_text_opt(&cfg, opt_path.as_deref()));
            }
        }
        "path" => {
            if args.len() != 1 {
                usage();
            }
            let path = try_config_path().unwrap_or_else(|e| fail(&e));
            println!("{}", path.display());
        }
        "get" => {
            let mut key: Option<&str> = None;
            let mut as_json = false;
            for a in &args[1..] {
                if a == "--json" {
                    as_json = true;
                } else if key.is_none() && !a.starts_with('-') {
                    key = Some(a.as_str());
                } else {
                    usage();
                }
            }
            let Some(k) = key else { usage() };
            let cfg = load_resolved(&CliOverrides::default()).unwrap_or_else(|e| fail(&e));
            let path_display = opt_path
                .as_ref()
                .map_or_else(|| "(unresolved config path)".to_string(), |p| p.display().to_string());
            let val: Option<String> = match k {
                "host" => Some(cfg.host),
                "port" => Some(cfg.port.to_string()),
                "models_dir" => Some(cfg.models_dir.display().to_string()),
                "default_model" => cfg.default_model,
                "api_key" => mask_api_key(cfg.api_key.as_deref()).map(String::from),
                _ => fail(&format!("config: unknown key \"{k}\" in {path_display}")),
            };
            if as_json {
                let jv = val.map_or(Json::Null, Json::String);
                println!("{}", Json::Object(vec![(k.into(), jv)]).to_json());
            } else if let Some(v) = val {
                println!("{v}");
            }
        }
        "set" => {
            if args.len() != 3 {
                usage();
            }
            let path = try_config_path().unwrap_or_else(|e| fail(&e));
            let k = args[1].as_str();
            let v = args[2].as_str();
            let mut file = load_config_from(&path)
                .unwrap_or_else(|e| fail(&e))
                .unwrap_or_default();
            match k {
                "host" => {
                    if v.is_empty() {
                        fail("host cannot be empty");
                    }
                    file.host = Some(v.to_string());
                }
                "port" => {
                    let p = v
                        .parse::<u16>()
                        .ok()
                        .filter(|&p| p > 0)
                        .unwrap_or_else(|| fail(&format!("invalid port {v:?} (expected 1..=65535)")));
                    file.port = Some(p);
                }
                "models_dir" => file.models_dir = Some(v.to_string()),
                "default_model" => file.default_model = Some(v.to_string()),
                "api_key" => file.api_key = Some(v.to_string()),
                _ => fail(&format!("config: unknown key \"{k}\" in {}", path.display())),
            }
            save_config_to(&path, &file).unwrap_or_else(|e| fail(&e));
            let shown = if k == "api_key" { "***" } else { v };
            println!("config: set {k} = {shown}");
        }
        "unset" => {
            if args.len() != 2 {
                usage();
            }
            let path = try_config_path().unwrap_or_else(|e| fail(&e));
            let k = args[1].as_str();
            let mut file = load_config_from(&path)
                .unwrap_or_else(|e| fail(&e))
                .unwrap_or_default();
            match k {
                "host" => file.host = None,
                "port" => file.port = None,
                "models_dir" => file.models_dir = None,
                "default_model" => file.default_model = None,
                "api_key" => file.api_key = None,
                _ => fail(&format!("config: unknown key \"{k}\" in {}", path.display())),
            }
            save_config_to(&path, &file).unwrap_or_else(|e| fail(&e));
            println!("config: unset {k}");
        }
        _ => usage(),
    }
}
