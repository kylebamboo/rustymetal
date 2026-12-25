//! Workspace policy checks that the compiler and clippy cannot express.
//! The checks live in `tests/policy.rs` (file sizes: `tests/size_caps.rs`, architecture layers:
//! `tests/arch_layers.rs`); run them with `cargo test -p policy`.
//! `gpu_cache` prunes the macOS GPU shader archive folder; `make lint` runs it through `src/bin/gpu_cache.rs`.
//! `arch` enforces crate/module layering, SCC/DAG budgets, and renders `docs/ARCHITECTURE_GRAPH.md`.
pub mod arch;
pub mod gpu_cache;

use std::ffi::OsStr;
use std::fs;
use std::path::{Path, PathBuf};

fn has_workspace_section(cargo_toml: &Path) -> bool {
    let Ok(contents) = fs::read_to_string(cargo_toml) else {
        return false;
    };
    contents.lines().any(|line| {
        let header = line.split('#').next().map_or("", str::trim);
        header == "[workspace]"
    })
}

fn find_workspace_ancestor(start: &Path, source: &str) -> Result<PathBuf, String> {
    let canonical_start = fs::canonicalize(start).map_err(|e| {
        format!(
            "policy::workspace_root: {source} `{}` does not exist or cannot be canonicalized: {e}",
            start.display()
        )
    })?;
    if !canonical_start.is_dir() {
        return Err(format!(
            "policy::workspace_root: {source} `{}` is not a directory",
            canonical_start.display()
        ));
    }
    for ancestor in canonical_start.ancestors() {
        let manifest = ancestor.join("Cargo.toml");
        if manifest.is_file() && has_workspace_section(&manifest) {
            return fs::canonicalize(ancestor).map_err(|e| {
                format!(
                    "policy::workspace_root: failed to canonicalize workspace root `{}` (from {source}): {e}",
                    ancestor.display()
                )
            });
        }
    }
    Err(format!(
        "policy::workspace_root: no ancestor of {source} `{}` contains a Cargo.toml with [workspace]",
        canonical_start.display()
    ))
}

fn resolve_workspace_root(
    override_env: Option<&OsStr>,
    runtime_manifest_dir: Option<&OsStr>,
    cwd: Option<&Path>,
) -> Result<PathBuf, String> {
    if let Some(raw) = override_env.filter(|v| !v.is_empty()) {
        let dir = Path::new(raw);
        let root = fs::canonicalize(dir).map_err(|e| {
            format!(
                "policy::workspace_root: RUSTMLX_WORKSPACE_ROOT `{}` does not exist or cannot be canonicalized: {e}",
                dir.display()
            )
        })?;
        let manifest = root.join("Cargo.toml");
        if !manifest.is_file() || !has_workspace_section(&manifest) {
            return Err(format!(
                "policy::workspace_root: RUSTMLX_WORKSPACE_ROOT `{}` does not contain a Cargo.toml with [workspace]",
                root.display()
            ));
        }
        return Ok(root);
    }

    let cwd_path = cwd.ok_or_else(|| {
        "policy::workspace_root: cannot determine current working directory (and RUSTMLX_WORKSPACE_ROOT is unset)".to_string()
    })?;
    let canonical_cwd = fs::canonicalize(cwd_path).map_err(|e| {
        format!(
            "policy::workspace_root: current working directory `{}` cannot be canonicalized: {e}",
            cwd_path.display()
        )
    })?;

    let root = if let Some(raw) = runtime_manifest_dir.filter(|v| !v.is_empty()) {
        find_workspace_ancestor(Path::new(raw), "CARGO_MANIFEST_DIR")?
    } else {
        find_workspace_ancestor(&canonical_cwd, "current working directory")?
    };

    if !canonical_cwd.starts_with(&root) {
        return Err(format!(
            "policy::workspace_root: current working directory `{}` is outside resolved workspace root `{}` (stale CARGO_MANIFEST_DIR? set RUSTMLX_WORKSPACE_ROOT to override intentionally)",
            canonical_cwd.display(),
            root.display()
        ));
    }

    Ok(root)
}

/// Resolve the live workspace root at runtime with strict fail-closed precedence:
/// 1. `RUSTMLX_WORKSPACE_ROOT` (if set and non-empty): canonicalized and verified to contain a
///    `Cargo.toml` with `[workspace]`.
/// 2. Runtime `CARGO_MANIFEST_DIR` (if set and non-empty): walked upward to a `Cargo.toml`
///    containing `[workspace]` and canonicalized.
/// 3. `std::env::current_dir()`: walked upward to a `Cargo.toml` containing `[workspace]` and
///    canonicalized.
///
/// Unless `RUSTMLX_WORKSPACE_ROOT` was explicitly overridden, verifies that the canonicalized
/// current working directory is contained within the resolved workspace root so cached binaries
/// never silently scan a different worktree.
pub fn workspace_root() -> PathBuf {
    let override_env = std::env::var_os("RUSTMLX_WORKSPACE_ROOT");
    let runtime_manifest_dir = std::env::var_os("CARGO_MANIFEST_DIR");
    let cwd = std::env::current_dir();
    match resolve_workspace_root(
        override_env.as_deref(),
        runtime_manifest_dir.as_deref(),
        cwd.as_deref().ok(),
    ) {
        Ok(root) => root,
        Err(msg) => panic!("{msg}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let pid = std::process::id();
            let path = std::env::temp_dir()
                .join(format!("rustmlx_policy_ws_root_{label}_{pid}_{id}"));
            let _ = fs::remove_dir_all(&path);
            if let Err(e) = fs::create_dir_all(&path) {
                panic!("failed to create temp dir `{}`: {e}", path.display());
            }
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn write_file(path: &Path, contents: &str) {
        if let Some(parent) = path.parent()
            && let Err(e) = fs::create_dir_all(parent)
        {
            panic!("failed to create parent `{}`: {e}", parent.display());
        }
        if let Err(e) = fs::write(path, contents) {
            panic!("failed to write `{}`: {e}", path.display());
        }
    }

    fn make_fake_workspace(root: &Path) -> PathBuf {
        write_file(
            &root.join("Cargo.toml"),
            "[workspace]\nresolver = \"3\"\nmembers = [\"crates/*\"]\n",
        );
        let policy_dir = root.join("crates/policy");
        write_file(
            &policy_dir.join("Cargo.toml"),
            "[package]\nname = \"policy\"\n# [workspace]\nedition.workspace = true\n",
        );
        policy_dir
    }

    fn canonical(path: &Path) -> PathBuf {
        match fs::canonicalize(path) {
            Ok(p) => p,
            Err(e) => panic!("failed to canonicalize `{}`: {e}", path.display()),
        }
    }

    #[test]
    fn workspace_root_resolves_current_workspace() {
        let root = workspace_root();
        assert!(root.is_absolute(), "workspace root must be canonical/absolute: {}", root.display());
        assert!(
            root.join("crates/policy/Cargo.toml").is_file(),
            "resolved workspace root `{}` lacks crates/policy/Cargo.toml",
            root.display()
        );
        assert!(
            has_workspace_section(&root.join("Cargo.toml")),
            "resolved workspace root `{}` lacks [workspace] Cargo.toml",
            root.display()
        );
    }

    #[test]
    fn override_env_fails_closed_on_missing_or_non_workspace_and_allows_explicit_override() {
        let tmp = TempDir::new("override");
        let ws = tmp.path().join("ws");
        let policy_dir = make_fake_workspace(&ws);
        let outside = tmp.path().join("outside");
        if let Err(e) = fs::create_dir_all(&outside) {
            panic!("failed to create outside dir: {e}");
        }

        // Nonexistent RUSTMLX_WORKSPACE_ROOT fails closed even with valid fallback args.
        let missing = tmp.path().join("does-not-exist");
        let err = match resolve_workspace_root(
            Some(missing.as_os_str()),
            Some(policy_dir.as_os_str()),
            Some(&ws),
        ) {
            Ok(p) => panic!("expected error for nonexistent override, got {}", p.display()),
            Err(e) => e,
        };
        assert!(err.contains("RUSTMLX_WORKSPACE_ROOT"), "unexpected error: {err}");

        // Existing directory without Cargo.toml fails closed.
        let err_no_toml = match resolve_workspace_root(
            Some(outside.as_os_str()),
            Some(policy_dir.as_os_str()),
            Some(&ws),
        ) {
            Ok(p) => panic!("expected error for non-workspace override, got {}", p.display()),
            Err(e) => e,
        };
        assert!(err_no_toml.contains("[workspace]"), "unexpected error: {err_no_toml}");

        // Member crate directory (Cargo.toml with only `# [workspace]` comment) fails closed.
        let err_member = match resolve_workspace_root(
            Some(policy_dir.as_os_str()),
            Some(policy_dir.as_os_str()),
            Some(&ws),
        ) {
            Ok(p) => panic!("expected error for member crate override, got {}", p.display()),
            Err(e) => e,
        };
        assert!(err_member.contains("[workspace]"), "unexpected error: {err_member}");

        // Valid RUSTMLX_WORKSPACE_ROOT succeeds even when cwd is outside the workspace.
        let resolved = match resolve_workspace_root(Some(ws.as_os_str()), None, Some(&outside)) {
            Ok(p) => p,
            Err(e) => panic!("expected explicit override to succeed, got: {e}"),
        };
        assert_eq!(resolved, canonical(&ws));

        // Empty RUSTMLX_WORKSPACE_ROOT is treated as unset and falls through.
        let fell_through =
            match resolve_workspace_root(Some(OsStr::new("")), Some(policy_dir.as_os_str()), Some(&ws))
            {
                Ok(p) => p,
                Err(e) => panic!("expected empty override to fall through, got: {e}"),
            };
        assert_eq!(fell_through, canonical(&ws));
    }

    #[test]
    fn runtime_manifest_dir_different_worktree_or_deleted_fails_closed() {
        let tmp = TempDir::new("cross_wt");
        let wt_a = tmp.path().join("wt_a");
        let wt_b = tmp.path().join("wt_b");
        let policy_a = make_fake_workspace(&wt_a);
        let policy_b = make_fake_workspace(&wt_b);

        // Stale runtime CARGO_MANIFEST_DIR pointing to wt_a while cwd is in wt_b MUST fail closed.
        let err = match resolve_workspace_root(None, Some(policy_a.as_os_str()), Some(&wt_b)) {
            Ok(p) => panic!(
                "expected cross-worktree mismatch error, got {}",
                p.display()
            ),
            Err(e) => e,
        };
        assert!(
            err.contains("outside resolved workspace root"),
            "unexpected cross-worktree error: {err}"
        );

        // Deleted CARGO_MANIFEST_DIR fails closed rather than silently falling back to cwd.
        let deleted = tmp.path().join("deleted_wt/crates/policy");
        let err_deleted = match resolve_workspace_root(None, Some(deleted.as_os_str()), Some(&wt_b)) {
            Ok(p) => panic!("expected deleted manifest dir error, got {}", p.display()),
            Err(e) => e,
        };
        assert!(
            err_deleted.contains("CARGO_MANIFEST_DIR"),
            "unexpected deleted manifest dir error: {err_deleted}"
        );

        // Matching runtime CARGO_MANIFEST_DIR and cwd inside the same worktree succeeds.
        let ok_same = match resolve_workspace_root(None, Some(policy_b.as_os_str()), Some(&policy_b)) {
            Ok(p) => p,
            Err(e) => panic!("expected matching worktree to succeed, got: {e}"),
        };
        assert_eq!(ok_same, canonical(&wt_b));
    }

    #[test]
    fn cwd_fallback_resolves_workspace_and_fails_closed_when_outside_or_unavailable() {
        let tmp = TempDir::new("cwd_fallback");
        let ws = tmp.path().join("ws");
        let policy_dir = make_fake_workspace(&ws);

        // Direct binary invocation (no RUSTMLX_WORKSPACE_ROOT, no CARGO_MANIFEST_DIR) resolves via cwd.
        let ok_from_sub = match resolve_workspace_root(None, None, Some(&policy_dir)) {
            Ok(p) => p,
            Err(e) => panic!("expected cwd fallback from subdir to succeed, got: {e}"),
        };
        assert_eq!(ok_from_sub, canonical(&ws));

        // Empty CARGO_MANIFEST_DIR also falls through to cwd.
        let ok_empty_manifest =
            match resolve_workspace_root(None, Some(OsStr::new("")), Some(&ws)) {
                Ok(p) => p,
                Err(e) => panic!("expected empty CARGO_MANIFEST_DIR to fall through to cwd, got: {e}"),
            };
        assert_eq!(ok_empty_manifest, canonical(&ws));

        // cwd outside any workspace fails closed.
        let isolated = tmp.path().join("no_workspace_here");
        if let Err(e) = fs::create_dir_all(&isolated) {
            panic!("failed to create isolated dir: {e}");
        }
        let err_no_ws = match resolve_workspace_root(None, None, Some(&isolated)) {
            Ok(p) => panic!("expected error outside workspace, got {}", p.display()),
            Err(e) => e,
        };
        assert!(err_no_ws.contains("[workspace]"), "unexpected error: {err_no_ws}");

        // Unavailable cwd fails closed when override is unset.
        let err_no_cwd = match resolve_workspace_root(None, None, None) {
            Ok(p) => panic!("expected error when cwd unavailable, got {}", p.display()),
            Err(e) => e,
        };
        assert!(
            err_no_cwd.contains("current working directory"),
            "unexpected error: {err_no_cwd}"
        );
    }
}
