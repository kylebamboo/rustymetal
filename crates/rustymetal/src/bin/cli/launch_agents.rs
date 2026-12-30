//! Coding-agent adapters (`claude`, `aider`, `opencode`, `cline`, `open-webui`, `editor`),
//! case-insensitive `NO_PROXY`/`no_proxy` union, and JSON config patching for `rustymetal launch`.

use rustymetal::json::{self, Json};
use std::path::{Path, PathBuf};

/// Loopback hosts always unioned into both `NO_PROXY` and `no_proxy`.
pub const REQUIRED_NO_PROXY: &[&str] = &["127.0.0.1", "localhost", "::1"];
/// Placeholder token passed to local coding tools when `serve` has no `--api-key`.
pub const LOCAL_PLACEHOLDER_TOKEN: &str = "rustymetal";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolKind {
    Env,
    Config,
}

impl ToolKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ToolKind::Env => "env",
            ToolKind::Config => "config",
        }
    }
}

/// Static descriptor of a supported coding tool adapter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AgentDescriptor {
    pub id: &'static str,
    pub label: &'static str,
    pub kind: ToolKind,
    pub binary: Option<&'static str>,
    pub config_filename: Option<&'static str>,
    pub summary: &'static str,
}

pub const AGENTS: &[AgentDescriptor] = &[
    AgentDescriptor {
        id: "claude",
        label: "Claude Code",
        kind: ToolKind::Env,
        binary: Some("claude"),
        config_filename: None,
        summary: "Anthropic Messages API (ANTHROPIC_BASE_URL without /v1, empty ANTHROPIC_API_KEY)",
    },
    AgentDescriptor {
        id: "aider",
        label: "Aider",
        kind: ToolKind::Env,
        binary: Some("aider"),
        config_filename: None,
        summary: "OpenAI-compatible endpoint (OPENAI_API_BASE=.../v1, --model openai/<alias>)",
    },
    AgentDescriptor {
        id: "opencode",
        label: "OpenCode",
        kind: ToolKind::Config,
        binary: None,
        config_filename: Some("opencode.json"),
        summary: "Config-backed OpenAI provider patch (opencode.json)",
    },
    AgentDescriptor {
        id: "cline",
        label: "Cline",
        kind: ToolKind::Config,
        binary: None,
        config_filename: Some("settings.json"),
        summary: "Config-backed OpenAI provider patch (settings.json)",
    },
    AgentDescriptor {
        id: "open-webui",
        label: "Open WebUI",
        kind: ToolKind::Config,
        binary: None,
        config_filename: Some("config.json"),
        summary: "Config-backed OpenAI base URL patch (config.json)",
    },
    AgentDescriptor {
        id: "editor",
        label: "Editor (Continue / IDE)",
        kind: ToolKind::Config,
        binary: None,
        config_filename: Some("config.json"),
        summary: "Config-backed OpenAI-compatible editor config (config.json)",
    },
];

pub fn find_agent(name: &str) -> Option<&'static AgentDescriptor> {
    AGENTS.iter().find(|a| a.id.eq_ignore_ascii_case(name.trim()))
}

/// Format `http://<host>:<port>` (bracketing bare IPv6 literals) with NO trailing slash or `/v1`.
pub fn format_base_url(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("http://[{trimmed}]:{port}")
    } else {
        format!("http://{trimmed}:{port}")
    }
}

/// Union `NO_PROXY` and `no_proxy` case-insensitively with `127.0.0.1,localhost,::1`.
pub fn union_no_proxy(upper: Option<&str>, lower: Option<&str>) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut seen_lower: Vec<String> = Vec::new();
    let mut push_unique = |raw: &str| {
        let tok = raw.trim();
        if tok.is_empty() {
            return;
        }
        let lc = tok.to_ascii_lowercase();
        if !seen_lower.iter().any(|s| s == &lc) {
            seen_lower.push(lc);
            out.push(tok.to_string());
        }
    };
    if let Some(u) = upper {
        for part in u.split(',') {
            push_unique(part);
        }
    }
    if let Some(l) = lower {
        for part in l.split(',') {
            push_unique(part);
        }
    }
    for req in REQUIRED_NO_PROXY {
        push_unique(req);
    }
    out.join(",")
}

/// Environment-backed launch specification (`claude`, `aider`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnvLaunchSpec {
    pub tool: String,
    pub binary: String,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    pub api_key_set: bool,
}

/// Build process command, args, and environment variables for `claude` or `aider`.
pub fn build_env_launch_spec(
    tool: &str,
    host: &str,
    port: u16,
    model_alias: &str,
    api_key: Option<&str>,
    existing_no_proxy: (Option<&str>, Option<&str>),
    extra_args: &[String],
) -> Result<EnvLaunchSpec, String> {
    let base = format_base_url(host, port);
    let no_proxy = union_no_proxy(existing_no_proxy.0, existing_no_proxy.1);
    let clean_key = api_key.filter(|k| !k.is_empty());
    let token = clean_key.unwrap_or(LOCAL_PLACEHOLDER_TOKEN).to_string();
    let api_key_set = clean_key.is_some();

    match tool.to_ascii_lowercase().as_str() {
        "claude" => {
            let env = vec![
                ("ANTHROPIC_BASE_URL".into(), base),
                ("ANTHROPIC_AUTH_TOKEN".into(), token),
                ("ANTHROPIC_API_KEY".into(), String::new()),
                ("ANTHROPIC_MODEL".into(), model_alias.to_string()),
                ("NO_PROXY".into(), no_proxy.clone()),
                ("no_proxy".into(), no_proxy),
            ];
            Ok(EnvLaunchSpec {
                tool: "claude".into(),
                binary: "claude".into(),
                args: extra_args.to_vec(),
                env,
                api_key_set,
            })
        }
        "aider" => {
            let mut args = vec!["--model".into(), format!("openai/{model_alias}")];
            args.extend(extra_args.iter().cloned());
            let env = vec![
                ("OPENAI_API_BASE".into(), format!("{base}/v1")),
                ("OPENAI_API_KEY".into(), token),
                ("NO_PROXY".into(), no_proxy.clone()),
                ("no_proxy".into(), no_proxy),
            ];
            Ok(EnvLaunchSpec {
                tool: "aider".into(),
                binary: "aider".into(),
                args,
                env,
                api_key_set,
            })
        }
        other => Err(format!("launch: '{other}' is not an env-backed tool")),
    }
}

/// Mask real secret values in env lists when printing `--dry-run` output.
pub fn masked_env_for_display(spec: &EnvLaunchSpec) -> Vec<(String, String)> {
    spec.env
        .iter()
        .map(|(k, v)| {
            let is_secret_key = k == "ANTHROPIC_AUTH_TOKEN" || k == "OPENAI_API_KEY";
            if spec.api_key_set && is_secret_key {
                (k.clone(), "***".into())
            } else {
                (k.clone(), v.clone())
            }
        })
        .collect()
}

/// Resolve an implicit default config directory for a config-backed tool
/// (`opencode`, `cline`, `open-webui`, `editor`).
///
/// On Windows (`windows = true`), accepts only non-empty absolute roots (`XDG_CONFIG_HOME` >
/// `HOME` > `USERPROFILE`) and returns `None` instead of falling back to `"."` so implicit
/// resolution never reads or writes CWD-relative client configs.
///
/// On Unix (`windows = false`), preserves existing `XDG_CONFIG_HOME` > `HOME` > `"."` selection
/// (including relative `XDG_CONFIG_HOME` / `HOME` roots) and ignores `USERPROFILE`.
pub fn resolve_default_config_dir_from(
    windows: bool,
    tool: &str,
    xdg_config_home: Option<&Path>,
    home: Option<&Path>,
    user_profile: Option<&Path>,
) -> Option<PathBuf> {
    let valid = |p: &Path| !p.as_os_str().is_empty() && (!windows || p.is_absolute());
    let xdg = xdg_config_home.filter(|p| valid(p));
    let home_root = if windows {
        home.filter(|p| valid(p)).or_else(|| user_profile.filter(|p| valid(p)))
    } else {
        Some(home.filter(|p| valid(p)).unwrap_or_else(|| Path::new(".")))
    };
    match tool.to_ascii_lowercase().as_str() {
        "opencode" => xdg
            .map(|x| x.join("opencode"))
            .or_else(|| home_root.map(|h| h.join(".config").join("opencode"))),
        "cline" => xdg
            .map(|x| x.join("cline"))
            .or_else(|| home_root.map(|h| h.join(".cline"))),
        "open-webui" => xdg
            .map(|x| x.join("open-webui"))
            .or_else(|| home_root.map(|h| h.join(".open-webui"))),
        "editor" => xdg
            .map(|x| x.join("continue"))
            .or_else(|| home_root.map(|h| h.join(".continue"))),
        _ => None,
    }
}

fn upsert_object_field(entries: &mut Vec<(String, Json)>, key: &str, val: Json) {
    if let Some((_, existing)) = entries.iter_mut().find(|(k, _)| k == key) {
        *existing = val;
    } else {
        entries.push((key.to_string(), val));
    }
}

fn ensure_object(doc: Json, tool: &str) -> Result<Vec<(String, Json)>, String> {
    match doc {
        Json::Object(map) => Ok(map),
        _ => Err(format!("launch {tool}: existing config root must be a JSON object")),
    }
}

/// Apply the tool-specific OpenAI-compatible endpoint patch to a parsed JSON config object.
pub fn patch_config_json(
    tool: &str,
    existing: Json,
    host: &str,
    port: u16,
    model_alias: &str,
    api_key: Option<&str>,
) -> Result<Json, String> {
    let mut root = ensure_object(existing, tool)?;
    let base_v1 = format!("{}/v1", format_base_url(host, port));
    let token = api_key
        .filter(|k| !k.is_empty())
        .unwrap_or(LOCAL_PLACEHOLDER_TOKEN)
        .to_string();

    match tool.to_ascii_lowercase().as_str() {
        "opencode" => {
            let mut providers = match root.iter().find(|(k, _)| k == "provider") {
                Some((_, Json::Object(p))) => p.clone(),
                Some(_) => return Err("launch opencode: existing 'provider' field is not a JSON object".into()),
                None => Vec::new(),
            };
            let rm_provider = Json::Object(vec![
                ("name".into(), Json::String("RustyMetal".into())),
                (
                    "options".into(),
                    Json::Object(vec![
                        ("baseURL".into(), Json::String(base_v1)),
                        ("apiKey".into(), Json::String(token)),
                    ]),
                ),
                (
                    "models".into(),
                    Json::Object(vec![(
                        model_alias.to_string(),
                        Json::Object(vec![("name".into(), Json::String(model_alias.to_string()))]),
                    )]),
                ),
            ]);
            upsert_object_field(&mut providers, "rustymetal", rm_provider);
            upsert_object_field(&mut root, "provider", Json::Object(providers));
            upsert_object_field(
                &mut root,
                "model",
                Json::String(format!("rustymetal/{model_alias}")),
            );
            Ok(Json::Object(root))
        }
        "cline" => {
            upsert_object_field(&mut root, "apiProvider", Json::String("openai".into()));
            upsert_object_field(&mut root, "openAiBaseUrl", Json::String(base_v1));
            upsert_object_field(&mut root, "openAiApiKey", Json::String(token));
            upsert_object_field(&mut root, "openAiModelId", Json::String(model_alias.to_string()));
            Ok(Json::Object(root))
        }
        "open-webui" => {
            upsert_object_field(
                &mut root,
                "openai_api_base_urls",
                Json::Array(vec![Json::String(base_v1)]),
            );
            upsert_object_field(
                &mut root,
                "openai_api_keys",
                Json::Array(vec![Json::String(token)]),
            );
            upsert_object_field(
                &mut root,
                "default_models",
                Json::String(model_alias.to_string()),
            );
            Ok(Json::Object(root))
        }
        "editor" => {
            let entry = Json::Object(vec![
                ("title".into(), Json::String("RustyMetal".into())),
                ("provider".into(), Json::String("openai".into())),
                ("apiBase".into(), Json::String(base_v1)),
                ("apiKey".into(), Json::String(token)),
                ("model".into(), Json::String(model_alias.to_string())),
            ]);
            let mut models = match root.iter().find(|(k, _)| k == "models") {
                Some((_, Json::Array(arr))) => arr.clone(),
                Some(_) => return Err("launch editor: existing 'models' field is not a JSON array".into()),
                None => Vec::new(),
            };
            if let Some(slot) = models
                .iter_mut()
                .find(|m| m.get("title").and_then(Json::as_str) == Some("RustyMetal"))
            {
                *slot = entry;
            } else {
                models.push(entry);
            }
            upsert_object_field(&mut root, "models", Json::Array(models));
            Ok(Json::Object(root))
        }
        other => Err(format!("launch: '{other}' is not a config-backed tool")),
    }
}

/// Deterministic 2-space pretty JSON printer (ending with `\n`).
pub fn format_pretty_json(v: &Json) -> String {
    let mut out = String::new();
    write_pretty(v, 0, &mut out);
    out.push('\n');
    out
}

fn write_indent(depth: usize, out: &mut String) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn write_pretty(v: &Json, depth: usize, out: &mut String) {
    match v {
        Json::Null | Json::Bool(_) | Json::Number(_) | Json::String(_) => {
            out.push_str(&v.to_json());
        }
        Json::Array(arr) => {
            if arr.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (i, item) in arr.iter().enumerate() {
                write_indent(depth + 1, out);
                write_pretty(item, depth + 1, out);
                if i + 1 < arr.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            write_indent(depth, out);
            out.push(']');
        }
        Json::Object(entries) => {
            if entries.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            for (i, (k, val)) in entries.iter().enumerate() {
                write_indent(depth + 1, out);
                json::write_string(k, out);
                out.push_str(": ");
                write_pretty(val, depth + 1, out);
                if i + 1 < entries.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            write_indent(depth, out);
            out.push('}');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_proxy_union_is_case_insensitive_and_includes_all_loopback_hosts() {
        assert_eq!(union_no_proxy(None, None), "127.0.0.1,localhost,::1");
        assert_eq!(
            union_no_proxy(Some("corp.internal, LOCALHOST "), Some("10.0.0.1,127.0.0.1,corp.INTERNAL")),
            "corp.internal,LOCALHOST,10.0.0.1,127.0.0.1,::1"
        );
    }

    #[test]
    fn claude_and_aider_env_specs_match_locked_contracts() {
        let claude = build_env_launch_spec(
            "claude",
            "127.0.0.1",
            8090,
            "qwen3-8b",
            Some("sk-local"),
            (Some("corp.example"), None),
            &["--print".into()],
        )
        .unwrap_or_else(|e| panic!("claude spec: {e}"));
        fn get<'a>(s: &'a EnvLaunchSpec, k: &str) -> Option<&'a str> {
            s.env.iter().find(|(ek, _)| ek == k).map(|(_, v)| v.as_str())
        }
        assert_eq!(get(&claude, "ANTHROPIC_BASE_URL"), Some("http://127.0.0.1:8090"));
        assert!(!get(&claude, "ANTHROPIC_BASE_URL").unwrap_or("").ends_with("/v1"));
        assert_eq!(get(&claude, "ANTHROPIC_AUTH_TOKEN"), Some("sk-local"));
        assert_eq!(get(&claude, "ANTHROPIC_API_KEY"), Some(""));
        assert_eq!(get(&claude, "ANTHROPIC_MODEL"), Some("qwen3-8b"));
        assert_eq!(get(&claude, "NO_PROXY"), Some("corp.example,127.0.0.1,localhost,::1"));
        assert_eq!(get(&claude, "no_proxy"), Some("corp.example,127.0.0.1,localhost,::1"));
        assert_eq!(claude.args, vec!["--print".to_string()]);
        let masked = masked_env_for_display(&claude);
        assert!(masked.iter().any(|(k, v)| k == "ANTHROPIC_AUTH_TOKEN" && v == "***"));

        let aider = build_env_launch_spec(
            "aider",
            "127.0.0.1",
            8090,
            "qwen3-8b",
            None,
            (None, Some("LOCALHOST")),
            &["--no-auto-commits".into()],
        )
        .unwrap_or_else(|e| panic!("aider spec: {e}"));
        assert_eq!(get(&aider, "OPENAI_API_BASE"), Some("http://127.0.0.1:8090/v1"));
        assert_eq!(get(&aider, "OPENAI_API_KEY"), Some(LOCAL_PLACEHOLDER_TOKEN));
        assert_eq!(get(&aider, "NO_PROXY"), Some("LOCALHOST,127.0.0.1,::1"));
        assert_eq!(get(&aider, "no_proxy"), Some("LOCALHOST,127.0.0.1,::1"));
        assert_eq!(aider.args, vec!["--model", "openai/qwen3-8b", "--no-auto-commits"]);
    }

    #[test]
    fn config_patches_preserve_existing_keys_for_all_four_adapters() {
        for tool in ["opencode", "cline", "open-webui", "editor"] {
            let orig = json::parse(r#"{"user_pref": "keep-me"}"#)
                .unwrap_or_else(|e| panic!("parse: {e}"));
            let patched = patch_config_json(tool, orig, "127.0.0.1", 8080, "qwen3-8b", None)
                .unwrap_or_else(|e| panic!("patch {tool}: {e}"));
            let text = format_pretty_json(&patched);
            let reparsed = json::parse(&text).unwrap_or_else(|e| panic!("reparse {tool}: {e}"));
            assert_eq!(reparsed.get("user_pref").and_then(Json::as_str), Some("keep-me"));
            assert!(text.contains("http://127.0.0.1:8080/v1"), "{tool} missing /v1 URL: {text}");
        }
    }
}
