//! Local model resolution for management commands and daemon startup.

use crate::cli::catalog;
use crate::cli::doctor::{self, LocalModel};
use rustymetal::preflight;
use std::fs;
use std::path::{Path, PathBuf};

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

pub(in crate::cli) fn resolve_daemon_model(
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
