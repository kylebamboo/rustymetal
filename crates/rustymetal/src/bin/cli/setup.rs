//! `rustymetal setup`: interactive Apple Silicon RAM-tier setup wizard mapping
//! `preflight::probe()` + `catalog.rs` presets (`--dry-run`, `--yes`, `--json`, clean non-TTY handling).

use crate::cli::catalog::{self, CatalogEntry, format_size};
use crate::cli::config::{self, CliOverrides};
use crate::cli::doctor::{self, LocalModel};
use crate::cli::flags;
use kernels::metal::sys;
use rustymetal::json::Json;
use rustymetal::preflight;
use std::fs;
use std::io::{self, BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};

const USAGE: &str = "usage: setup [--models-dir <DIR>] [--model <ID>] [--host <HOST>] [--port <PORT>] [--dry-run] [--yes] [--json]";

const HELP: &str = "\
rustymetal setup — Interactive Apple Silicon RAM-tier setup wizard & catalog recommender

usage:
  rustymetal setup [options]

options:
  --models-dir <DIR>     Models directory to save in config.json (default: config / $HOME/models)
  -m, --model <ID>       Catalog preset slug to select (default: top preset for your RAM tier)
  --host <HOST>          Default server host to save (default: 127.0.0.1)
  --port <PORT>          Default server port to save (default: 8080)
  --dry-run              Print recommended tier, presets, and config plan with zero writes
  --yes                  Apply recommended setup non-interactively (required on non-TTY)
  --json                 Emit structured JSON output
  -h, --help             Print this help and exit

Zero network I/O; maps preflight::probe() RAM tier to curated catalog.rs presets.";

/// Complete setup recommendation plan computed from host RAM & local model inventory.
#[derive(Clone, Debug)]
pub struct SetupPlan {
    pub chip: String,
    pub ram_gb: u64,
    pub ram_tier: &'static str,
    pub wired_limit_guidance: Option<String>,
    pub models_dir: PathBuf,
    pub host: String,
    pub port: u16,
    pub installed_models: Vec<LocalModel>,
    pub recommended: Vec<&'static CatalogEntry>,
    pub selected: &'static CatalogEntry,
    pub selected_installed: bool,
    pub next_steps: Vec<String>,
}

fn is_catalog_installed(entry: &CatalogEntry, locals: &[LocalModel]) -> bool {
    locals.iter().any(|m| {
        m.path
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|f| f.eq_ignore_ascii_case(entry.filename))
    })
}

fn build_next_steps(selected: &CatalogEntry, installed: bool) -> Vec<String> {
    let mut steps = Vec::new();
    if !installed {
        steps.push(format!("rustymetal models pull {}", selected.id));
    }
    steps.push(format!("rustymetal daemon start {}", selected.id));
    steps.push(format!("rustymetal launch claude --model {}", selected.id));
    steps.push("rustymetal status".into());
    steps
}

/// Build a deterministic [`SetupPlan`] from explicit host facts (testable across all RAM tiers).
pub fn build_setup_plan_with(
    chip: String,
    facts: &preflight::Facts,
    models_dir: PathBuf,
    host: String,
    port: u16,
    requested_model: Option<&str>,
) -> Result<SetupPlan, String> {
    let ram_gb = facts.physical_memory.unwrap_or(0) >> 30;
    let ram_tier = catalog::ram_tier_label(ram_gb);
    let recommended = catalog::recommended_for_ram_gb(ram_gb);
    let selected = match requested_model {
        Some(q) => catalog::find(q).ok_or_else(|| {
            format!(
                "setup: unknown catalog preset '{q}' (run `rustymetal models list --catalog`)"
            )
        })?,
        None => recommended
            .first()
            .copied()
            .or_else(|| catalog::all().first())
            .ok_or_else(|| "setup: empty model catalog".to_string())?,
    };
    let installed_models = doctor::scan_local_models(&models_dir, facts);
    let selected_installed = is_catalog_installed(selected, &installed_models);
    let wired_limit_guidance = doctor::wired_limit_guidance(facts);
    let next_steps = build_next_steps(selected, selected_installed);

    Ok(SetupPlan {
        chip,
        ram_gb,
        ram_tier,
        wired_limit_guidance,
        models_dir,
        host,
        port,
        installed_models,
        recommended,
        selected,
        selected_installed,
        next_steps,
    })
}

/// Interactive prompt loop on caller-supplied `reader`/`writer` (returns `Ok(true)` to apply).
pub fn prompt_setup_choices<R: BufRead, W: Write>(
    plan: &mut SetupPlan,
    reader: &mut R,
    writer: &mut W,
) -> Result<bool, String> {
    writeln!(
        writer,
        "rustymetal setup — {} ({} GB unified memory, tier: {})",
        plan.chip, plan.ram_gb, plan.ram_tier
    )
    .map_err(|e| format!("setup: io error: {e}"))?;
    writeln!(writer, "\nRecommended catalog presets for your Mac:")
        .map_err(|e| format!("setup: io error: {e}"))?;
    for (idx, entry) in plan.recommended.iter().enumerate() {
        let installed = if is_catalog_installed(entry, &plan.installed_models) {
            " [installed]"
        } else {
            ""
        };
        let marker = if entry.id == plan.selected.id { "*" } else { " " };
        writeln!(
            writer,
            "  {marker} [{}] {:<18} {:<8} ({}) — {}{}",
            idx + 1,
            entry.id,
            entry.quant,
            format_size(entry.size_bytes),
            entry.description,
            installed
        )
        .map_err(|e| format!("setup: io error: {e}"))?;
    }
    write!(writer, "\nChoose preset [1-{}] (Enter for {}): ", plan.recommended.len(), plan.selected.id)
        .map_err(|e| format!("setup: io error: {e}"))?;
    writer.flush().map_err(|e| format!("setup: io error: {e}"))?;

    let mut line = String::new();
    let n = reader
        .read_line(&mut line)
        .map_err(|e| format!("setup: failed reading input: {e}"))?;
    if n == 0 {
        return Ok(false);
    }
    let trimmed = line.trim();
    if !trimmed.is_empty() {
        if let Ok(choice) = trimmed.parse::<usize>()
            && choice >= 1
            && choice <= plan.recommended.len()
        {
            plan.selected = plan.recommended[choice - 1];
        } else if let Some(entry) = catalog::find(trimmed) {
            plan.selected = entry;
        } else {
            return Err(format!("setup: invalid selection {trimmed:?}"));
        }
        plan.selected_installed = is_catalog_installed(plan.selected, &plan.installed_models);
        plan.next_steps = build_next_steps(plan.selected, plan.selected_installed);
    }

    write!(
        writer,
        "Write defaults (model={}, models_dir={}, endpoint={}:{}) to config.json? [Y/n]: ",
        plan.selected.id,
        plan.models_dir.display(),
        plan.host,
        plan.port
    )
    .map_err(|e| format!("setup: io error: {e}"))?;
    writer.flush().map_err(|e| format!("setup: io error: {e}"))?;

    let mut confirm = String::new();
    let cn = reader
        .read_line(&mut confirm)
        .map_err(|e| format!("setup: failed reading confirmation: {e}"))?;
    if cn == 0 {
        return Ok(false);
    }
    let ans = confirm.trim().to_ascii_lowercase();
    Ok(ans.is_empty() || ans == "y" || ans == "yes")
}

/// Apply `plan` to `cfg_path` (`0o700`/`0o600` atomic save) and ensure `models_dir` exists.
pub fn apply_setup_plan(plan: &SetupPlan, cfg_path: &Path) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(&plan.models_dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(format!(
                "setup: refusing non-directory or symlink models_dir {}",
                plan.models_dir.display()
            ));
        }
    } else {
        fs::create_dir_all(&plan.models_dir).map_err(|e| {
            format!("setup: cannot create models_dir {}: {e}", plan.models_dir.display())
        })?;
    }
    let mut file = config::load_config_from(cfg_path)?.unwrap_or_default();
    file.host = Some(plan.host.clone());
    file.port = Some(plan.port);
    file.models_dir = Some(plan.models_dir.display().to_string());
    file.default_model = Some(plan.selected.id.to_string());
    config::save_config_to(cfg_path, &file)
}

fn preset_json(entry: &CatalogEntry, locals: &[LocalModel]) -> Json {
    Json::Object(vec![
        ("id".into(), Json::String(entry.id.into())),
        ("name".into(), Json::String(entry.name.into())),
        ("family".into(), Json::String(entry.family.into())),
        ("quant".into(), Json::String(entry.quant.into())),
        ("ram_tier_gb".into(), Json::from_u64(entry.ram_tier_gb)),
        ("size_bytes".into(), Json::from_u64(entry.size_bytes)),
        ("filename".into(), Json::String(entry.filename.into())),
        ("installed".into(), Json::Bool(is_catalog_installed(entry, locals))),
        ("description".into(), Json::String(entry.description.into())),
    ])
}

pub fn render_plan_json(plan: &SetupPlan, cfg_path: &Path, dry_run: bool, applied: bool) -> String {
    let presets: Vec<Json> = plan
        .recommended
        .iter()
        .map(|e| preset_json(e, &plan.installed_models))
        .collect();
    let doc = Json::Object(vec![
        ("dry_run".into(), Json::Bool(dry_run)),
        ("applied".into(), Json::Bool(applied)),
        ("config_path".into(), Json::String(cfg_path.display().to_string())),
        ("chip".into(), Json::String(plan.chip.clone())),
        ("ram_gb".into(), Json::from_u64(plan.ram_gb)),
        ("ram_tier".into(), Json::String(plan.ram_tier.into())),
        (
            "wired_limit_guidance".into(),
            plan.wired_limit_guidance
                .as_ref()
                .map_or(Json::Null, |g| Json::String(g.clone())),
        ),
        ("models_dir".into(), Json::String(plan.models_dir.display().to_string())),
        ("host".into(), Json::String(plan.host.clone())),
        ("port".into(), Json::from_u64(u64::from(plan.port))),
        (
            "installed_models_count".into(),
            Json::from_u64(plan.installed_models.len() as u64),
        ),
        (
            "selected_preset".into(),
            preset_json(plan.selected, &plan.installed_models),
        ),
        ("recommended_presets".into(), Json::Array(presets)),
        (
            "next_steps".into(),
            Json::Array(plan.next_steps.iter().cloned().map(Json::String).collect()),
        ),
    ]);
    doc.to_json()
}

pub fn render_plan_text(plan: &SetupPlan, cfg_path: &Path, dry_run: bool, applied: bool) -> String {
    let mut out = String::new();
    let mode = if dry_run {
        " (dry-run — zero writes)"
    } else if applied {
        " (applied)"
    } else {
        ""
    };
    out.push_str(&format!("rustymetal setup{mode}\n"));
    out.push_str(&format!("  chip:       {}\n", plan.chip));
    out.push_str(&format!("  memory:     {} GB (tier: {})\n", plan.ram_gb, plan.ram_tier));
    out.push_str(&format!("  config:     {}\n", cfg_path.display()));
    out.push_str(&format!("  models_dir: {}\n", plan.models_dir.display()));
    out.push_str(&format!("  endpoint:   http://{}:{}\n", plan.host, plan.port));
    out.push_str(&format!(
        "  selected:   {} ({}, {}, {})\n",
        plan.selected.id,
        plan.selected.quant,
        format_size(plan.selected.size_bytes),
        if plan.selected_installed { "installed" } else { "not installed" }
    ));
    if let Some(ref guide) = plan.wired_limit_guidance {
        out.push_str(&format!("  wired-mem:  {guide}\n"));
    }
    out.push_str("\nrecommended presets:\n");
    for entry in &plan.recommended {
        let mark = if entry.id == plan.selected.id { "*" } else { " " };
        out.push_str(&format!(
            "  {mark} {:<18} {:<8} {:>8}  {}\n",
            entry.id,
            entry.quant,
            format_size(entry.size_bytes),
            entry.description
        ));
    }
    out.push_str("\nnext steps:\n");
    for step in &plan.next_steps {
        out.push_str(&format!("  {step}\n"));
    }
    out
}

fn usage() -> ! {
    eprintln!("{USAGE}");
    std::process::exit(2);
}

fn fail(msg: &str) -> ! {
    if msg.starts_with("setup:") {
        eprintln!("{msg}");
    } else {
        eprintln!("setup: {msg}");
    }
    std::process::exit(1);
}

pub fn run_cli(args: Vec<String>) {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{HELP}");
        return;
    }
    let mut models_dir_ov: Option<String> = None;
    let mut model_ov: Option<String> = None;
    let mut host_ov: Option<String> = None;
    let mut port_ov: Option<u16> = None;
    let mut dry_run = false;
    let mut yes = false;
    let mut as_json = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            flags::MODELS_DIR => {
                i += 1;
                let Some(v) = args.get(i) else { usage() };
                models_dir_ov = Some(v.clone());
            }
            "-m" | "--model" => {
                i += 1;
                let Some(v) = args.get(i) else { usage() };
                model_ov = Some(v.clone());
            }
            "--host" => {
                i += 1;
                let Some(v) = args.get(i) else { usage() };
                host_ov = Some(v.clone());
            }
            "-p" | "--port" => {
                i += 1;
                let Some(v) = args.get(i) else { usage() };
                let p = v.parse::<u16>().ok().filter(|&p| p > 0).unwrap_or_else(|| usage());
                port_ov = Some(p);
            }
            "--dry-run" => dry_run = true,
            "--yes" | "-y" => yes = true,
            "--json" => as_json = true,
            _ => usage(),
        }
        i += 1;
    }

    let cfg_path = config::try_config_path().unwrap_or_else(|e| fail(&e));
    let resolved = config::load_resolved(&CliOverrides {
        host: host_ov,
        port: port_ov,
        models_dir: models_dir_ov,
        default_model: None,
        api_key: None,
    })
    .unwrap_or_else(|e| fail(&e));

    let chip = sys::sysctl_string(c"machdep.cpu.brand_string").unwrap_or_else(|| "Apple Silicon".into());
    let facts = preflight::probe();
    let mut plan = build_setup_plan_with(
        chip,
        &facts,
        resolved.models_dir,
        resolved.host,
        resolved.port,
        model_ov.as_deref(),
    )
    .unwrap_or_else(|e| fail(&e));

    if dry_run {
        if as_json {
            println!("{}", render_plan_json(&plan, &cfg_path, true, false));
        } else {
            print!("{}", render_plan_text(&plan, &cfg_path, true, false));
        }
        return;
    }

    if !yes {
        if !io::stdin().is_terminal() {
            eprintln!("setup: non-interactive stdin requires --yes or --dry-run");
            std::process::exit(2);
        }
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut stdout = io::stdout();
        let confirmed = prompt_setup_choices(&mut plan, &mut reader, &mut stdout)
            .unwrap_or_else(|e| fail(&e));
        if !confirmed {
            if as_json {
                println!("{}", render_plan_json(&plan, &cfg_path, false, false));
            } else {
                println!("setup: cancelled (no changes written)");
            }
            return;
        }
    }

    apply_setup_plan(&plan, &cfg_path).unwrap_or_else(|e| fail(&e));
    if as_json {
        println!("{}", render_plan_json(&plan, &cfg_path, false, true));
    } else {
        print!("{}", render_plan_text(&plan, &cfg_path, false, true));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn facts_for_ram_gb(ram_gb: u64) -> preflight::Facts {
        preflight::Facts {
            gpu: "Apple M3 Test".into(),
            physical_memory: Some(ram_gb << 30),
            recommended_working_set: (ram_gb * 3 / 4) << 30,
            ..preflight::Facts::default()
        }
    }

    #[test]
    fn setup_plan_maps_every_ram_tier_to_catalog_presets() {
        let tmp = std::env::temp_dir().join(format!("rustymetal-setup-tier-{}", std::process::id()));
        for (ram_gb, want_tier, want_top) in [
            (8, "8-18 GB", "gemma4-e4b"),
            (16, "8-18 GB", "qwen3-8b"),
            (24, "24 GB", "qwen3-14b"),
            (32, "32-36 GB", "muse-glimmer-1.5"),
            (36, "32-36 GB", "qwen3-32b"),
            (64, "64 GB", "deepseek-r1-70b"),
            (128, "96-128+ GB", "qwen4-95b-a6b"),
        ] {
            let facts = facts_for_ram_gb(ram_gb);
            let plan = build_setup_plan_with(
                "Apple M3 Test".into(),
                &facts,
                tmp.clone(),
                "127.0.0.1".into(),
                8080,
                None,
            )
            .unwrap_or_else(|e| panic!("ram {ram_gb}: {e}"));
            assert_eq!(plan.ram_tier, want_tier, "ram {ram_gb}");
            assert_eq!(plan.selected.id, want_top, "ram {ram_gb}");
            assert!(!plan.recommended.is_empty());
        }
    }

    #[test]
    fn interactive_prompt_handles_selection_confirmation_and_eof_cleanly() {
        let facts = facts_for_ram_gb(32);
        let tmp = std::env::temp_dir().join(format!("rustymetal-setup-prompt-{}", std::process::id()));
        let mut plan = build_setup_plan_with(
            "Apple M3 Max".into(),
            &facts,
            tmp.clone(),
            "127.0.0.1".into(),
            8080,
            None,
        )
        .unwrap_or_else(|e| panic!("plan: {e}"));
        assert!(plan.recommended.len() >= 2);
        let second_id = plan.recommended[1].id;

        // Pick option 2 and confirm
        let mut input = Cursor::new(b"2\ny\n".as_slice());
        let mut out = Vec::new();
        let ok = prompt_setup_choices(&mut plan, &mut input, &mut out)
            .unwrap_or_else(|e| panic!("prompt: {e}"));
        assert!(ok);
        assert_eq!(plan.selected.id, second_id);

        // EOF immediately returns Ok(false) without hanging
        let mut eof = Cursor::new(b"".as_slice());
        let mut out2 = Vec::new();
        let ok_eof = prompt_setup_choices(&mut plan, &mut eof, &mut out2)
            .unwrap_or_else(|e| panic!("eof: {e}"));
        assert!(!ok_eof);
    }
}
