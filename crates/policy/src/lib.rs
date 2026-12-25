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

#[derive(Clone, Copy, PartialEq, Eq)]
enum TomlScanState {
    Normal,
    Comment,
    BasicString,
    LiteralString,
    MultiBasicString,
    MultiLiteralString,
}

fn skip_inline_ws(bytes: &[u8], pos: &mut usize) {
    while let Some(b' ' | b'\t') = bytes.get(*pos) {
        *pos += 1;
    }
}

fn is_bare_key_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-'
}

fn parse_unicode_escape(bytes: &[u8], pos: &mut usize, digits: usize) -> Option<char> {
    let hex_bytes = bytes.get(*pos..*pos + digits)?;
    let hex = std::str::from_utf8(hex_bytes).ok()?;
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let code = u32::from_str_radix(hex, 16).ok()?;
    let ch = char::from_u32(code)?;
    *pos += digits;
    Some(ch)
}

fn scan_triple_quote_close(bytes: &[u8], pos: &mut usize, quote: u8) -> bool {
    let mut run = 0usize;
    while *pos + run < bytes.len() && bytes[*pos + run] == quote {
        run += 1;
    }
    if run >= 3 {
        *pos += run.min(5);
        true
    } else {
        *pos += run;
        false
    }
}

fn parse_toml_key_segment(s: &str, pos: &mut usize) -> Option<String> {
    let bytes = s.as_bytes();
    let first = *bytes.get(*pos)?;
    if first == b'"' {
        if bytes.get(*pos..).is_some_and(|tail| tail.starts_with(b"\"\"\"")) {
            return None;
        }
        *pos += 1;
        let mut out = String::new();
        while *pos < bytes.len() {
            match bytes[*pos] {
                b'"' => {
                    *pos += 1;
                    return Some(out);
                }
                b'\n' | b'\r' => return None,
                b'\\' => {
                    *pos += 1;
                    let ch = match bytes.get(*pos)? {
                        b'b' => '\u{0008}',
                        b't' => '\t',
                        b'n' => '\n',
                        b'f' => '\u{000C}',
                        b'r' => '\r',
                        b'"' => '"',
                        b'\\' => '\\',
                        b'u' => {
                            *pos += 1;
                            out.push(parse_unicode_escape(bytes, pos, 4)?);
                            continue;
                        }
                        b'U' => {
                            *pos += 1;
                            out.push(parse_unicode_escape(bytes, pos, 8)?);
                            continue;
                        }
                        _ => return None,
                    };
                    out.push(ch);
                    *pos += 1;
                }
                _ => {
                    let ch = s.get(*pos..)?.chars().next()?;
                    out.push(ch);
                    *pos += ch.len_utf8();
                }
            }
        }
        None
    } else if first == b'\'' {
        if bytes.get(*pos..).is_some_and(|tail| tail.starts_with(b"'''")) {
            return None;
        }
        *pos += 1;
        let start = *pos;
        while *pos < bytes.len() {
            match bytes[*pos] {
                b'\'' => {
                    let seg = s.get(start..*pos)?.to_string();
                    *pos += 1;
                    return Some(seg);
                }
                b'\n' | b'\r' => return None,
                _ => *pos += 1,
            }
        }
        None
    } else if is_bare_key_byte(first) {
        let start = *pos;
        while bytes.get(*pos).is_some_and(|&b| is_bare_key_byte(b)) {
            *pos += 1;
        }
        s.get(start..*pos).map(str::to_string)
    } else {
        None
    }
}

/// Checks whether a candidate single-bracket `[ ... ]` header at line start declares
/// `[workspace]` or a `[workspace.*]` subtable (with optional whitespace and trailing `#` comment).
fn is_workspace_table_header(rest: &str) -> bool {
    let bytes = rest.as_bytes();
    if !bytes.starts_with(b"[") || bytes.starts_with(b"[[") {
        return false;
    }
    let mut pos = 1usize;
    skip_inline_ws(bytes, &mut pos);
    let Some(first_key) = parse_toml_key_segment(rest, &mut pos) else {
        return false;
    };
    if first_key != "workspace" {
        return false;
    }
    loop {
        skip_inline_ws(bytes, &mut pos);
        match bytes.get(pos) {
            Some(b']') => {
                pos += 1;
                break;
            }
            Some(b'.') => {
                pos += 1;
                skip_inline_ws(bytes, &mut pos);
                if parse_toml_key_segment(rest, &mut pos).is_none() {
                    return false;
                }
            }
            _ => return false,
        }
    }
    skip_inline_ws(bytes, &mut pos);
    match bytes.get(pos) {
        None | Some(b'\n' | b'#') => true,
        Some(b'\r') => matches!(bytes.get(pos + 1), None | Some(b'\n')),
        _ => false,
    }
}

fn toml_has_workspace_table(contents: &str) -> bool {
    let stripped = contents.strip_prefix('\u{FEFF}').unwrap_or(contents);
    let bytes = stripped.as_bytes();
    let mut state = TomlScanState::Normal;
    let mut at_line_start = true;
    let mut nesting = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        match state {
            TomlScanState::Comment => {
                if bytes[i] == b'\n' {
                    state = TomlScanState::Normal;
                    at_line_start = true;
                }
                i += 1;
            }
            TomlScanState::BasicString => {
                if bytes[i] == b'\\' {
                    i += 1;
                    if i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                        i += 1;
                    }
                } else if bytes[i] == b'"' {
                    state = TomlScanState::Normal;
                    i += 1;
                } else if bytes[i] == b'\n' {
                    state = TomlScanState::Normal;
                    at_line_start = true;
                    i += 1;
                } else {
                    i += 1;
                }
            }
            TomlScanState::LiteralString => {
                if bytes[i] == b'\'' {
                    state = TomlScanState::Normal;
                    i += 1;
                } else if bytes[i] == b'\n' {
                    state = TomlScanState::Normal;
                    at_line_start = true;
                    i += 1;
                } else {
                    i += 1;
                }
            }
            TomlScanState::MultiBasicString => {
                if bytes[i] == b'\\' {
                    i = (i + 2).min(bytes.len());
                } else if bytes[i] == b'"' {
                    if scan_triple_quote_close(bytes, &mut i, b'"') {
                        state = TomlScanState::Normal;
                    }
                } else {
                    i += 1;
                }
            }
            TomlScanState::MultiLiteralString => {
                if bytes[i] == b'\'' {
                    if scan_triple_quote_close(bytes, &mut i, b'\'') {
                        state = TomlScanState::Normal;
                    }
                } else {
                    i += 1;
                }
            }
            TomlScanState::Normal => match bytes[i] {
                b'\n' => {
                    at_line_start = true;
                    i += 1;
                }
                b' ' | b'\t' | b'\r' => {
                    i += 1;
                }
                b'#' => {
                    at_line_start = false;
                    state = TomlScanState::Comment;
                    i += 1;
                }
                b'"' => {
                    at_line_start = false;
                    if bytes[i..].starts_with(b"\"\"\"") {
                        state = TomlScanState::MultiBasicString;
                        i += 3;
                    } else {
                        state = TomlScanState::BasicString;
                        i += 1;
                    }
                }
                b'\'' => {
                    at_line_start = false;
                    if bytes[i..].starts_with(b"'''") {
                        state = TomlScanState::MultiLiteralString;
                        i += 3;
                    } else {
                        state = TomlScanState::LiteralString;
                        i += 1;
                    }
                }
                b'[' => {
                    if at_line_start && nesting == 0 {
                        at_line_start = false;
                        if bytes[i..].starts_with(b"[[") {
                            nesting += 2;
                            i += 2;
                        } else {
                            if let Some(rest) = stripped.get(i..)
                                && is_workspace_table_header(rest)
                            {
                                return true;
                            }
                            nesting += 1;
                            i += 1;
                        }
                    } else {
                        at_line_start = false;
                        nesting += 1;
                        i += 1;
                    }
                }
                b'{' => {
                    at_line_start = false;
                    nesting += 1;
                    i += 1;
                }
                b']' | b'}' => {
                    at_line_start = false;
                    nesting = nesting.saturating_sub(1);
                    i += 1;
                }
                _ => {
                    at_line_start = false;
                    i += 1;
                }
            },
        }
    }
    false
}

fn has_workspace_section(cargo_toml: &Path) -> bool {
    let Ok(contents) = fs::read_to_string(cargo_toml) else {
        return false;
    };
    toml_has_workspace_table(&contents)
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

    fn assert_ok(res: Result<PathBuf, String>, ctx: &str) -> PathBuf {
        match res {
            Ok(p) => p,
            Err(e) => panic!("{ctx}: unexpected error: {e}"),
        }
    }

    fn assert_err(res: Result<PathBuf, String>, ctx: &str) -> String {
        match res {
            Ok(p) => panic!("{ctx}: expected error, got {}", p.display()),
            Err(e) => e,
        }
    }

    #[test]
    fn workspace_root_resolves_current_workspace() {
        let root = workspace_root();
        assert!(root.is_absolute(), "workspace root must be canonical/absolute: {}", root.display());
        assert!(root.join("crates/policy/Cargo.toml").is_file(), "lacks crates/policy/Cargo.toml");
        assert!(has_workspace_section(&root.join("Cargo.toml")), "lacks [workspace] Cargo.toml");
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
        let err = assert_err(
            resolve_workspace_root(Some(missing.as_os_str()), Some(policy_dir.as_os_str()), Some(&ws)),
            "nonexistent override",
        );
        assert!(err.contains("RUSTMLX_WORKSPACE_ROOT"), "unexpected error: {err}");

        // Existing directory without Cargo.toml fails closed.
        let err_no_toml = assert_err(
            resolve_workspace_root(Some(outside.as_os_str()), Some(policy_dir.as_os_str()), Some(&ws)),
            "non-workspace override",
        );
        assert!(err_no_toml.contains("[workspace]"), "unexpected error: {err_no_toml}");

        // Member crate directory (Cargo.toml with only `# [workspace]` comment) fails closed.
        let err_member = assert_err(
            resolve_workspace_root(Some(policy_dir.as_os_str()), Some(policy_dir.as_os_str()), Some(&ws)),
            "member crate override",
        );
        assert!(err_member.contains("[workspace]"), "unexpected error: {err_member}");

        // Valid RUSTMLX_WORKSPACE_ROOT succeeds even when cwd is outside the workspace.
        let resolved = assert_ok(
            resolve_workspace_root(Some(ws.as_os_str()), None, Some(&outside)),
            "explicit override",
        );
        assert_eq!(resolved, canonical(&ws));

        // Empty RUSTMLX_WORKSPACE_ROOT is treated as unset and falls through.
        let fell_through = assert_ok(
            resolve_workspace_root(Some(OsStr::new("")), Some(policy_dir.as_os_str()), Some(&ws)),
            "empty override fallthrough",
        );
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
        let err = assert_err(
            resolve_workspace_root(None, Some(policy_a.as_os_str()), Some(&wt_b)),
            "cross-worktree mismatch",
        );
        assert!(err.contains("outside resolved workspace root"), "unexpected error: {err}");

        // Deleted CARGO_MANIFEST_DIR fails closed rather than silently falling back to cwd.
        let deleted = tmp.path().join("deleted_wt/crates/policy");
        let err_deleted = assert_err(
            resolve_workspace_root(None, Some(deleted.as_os_str()), Some(&wt_b)),
            "deleted manifest dir",
        );
        assert!(err_deleted.contains("CARGO_MANIFEST_DIR"), "unexpected error: {err_deleted}");

        // Matching runtime CARGO_MANIFEST_DIR and cwd inside the same worktree succeeds.
        let ok_same = assert_ok(
            resolve_workspace_root(None, Some(policy_b.as_os_str()), Some(&policy_b)),
            "matching worktree",
        );
        assert_eq!(ok_same, canonical(&wt_b));
    }

    #[test]
    fn cwd_fallback_resolves_workspace_and_fails_closed_when_outside_or_unavailable() {
        let tmp = TempDir::new("cwd_fallback");
        let ws = tmp.path().join("ws");
        let policy_dir = make_fake_workspace(&ws);

        // Direct binary invocation (no RUSTMLX_WORKSPACE_ROOT, no CARGO_MANIFEST_DIR) resolves via cwd.
        let ok_from_sub = assert_ok(resolve_workspace_root(None, None, Some(&policy_dir)), "cwd fallback");
        assert_eq!(ok_from_sub, canonical(&ws));

        // Empty CARGO_MANIFEST_DIR also falls through to cwd.
        let ok_empty_manifest = assert_ok(
            resolve_workspace_root(None, Some(OsStr::new("")), Some(&ws)),
            "empty CARGO_MANIFEST_DIR",
        );
        assert_eq!(ok_empty_manifest, canonical(&ws));

        // cwd outside any workspace fails closed.
        let isolated = tmp.path().join("no_workspace_here");
        if let Err(e) = fs::create_dir_all(&isolated) {
            panic!("failed to create isolated dir: {e}");
        }
        let err_no_ws = assert_err(resolve_workspace_root(None, None, Some(&isolated)), "outside workspace");
        assert!(err_no_ws.contains("[workspace]"), "unexpected error: {err_no_ws}");

        // Unavailable cwd fails closed when override is unset.
        let err_no_cwd = assert_err(resolve_workspace_root(None, None, None), "unavailable cwd");
        assert!(err_no_cwd.contains("current working directory"), "unexpected error: {err_no_cwd}");
    }

    #[test]
    fn toml_scanner_ignores_multiline_strings_and_accepts_valid_workspace_headers() {
        for accepted in [
            "[workspace]\n",
            "[ workspace ]\n",
            "  [\tworkspace\t]  # comment\r\n",
            "[workspace.dependencies]\n",
            "[ workspace . package ]\n",
            "[\"workspace\"]\n",
            "['workspace']\n",
            "[\"workspace\".dependencies]\n",
            "\u{FEFF}[workspace]\n",
            "description = \"\"\"ends with quote\"\"\"\"\n[workspace]\n",
            "description = \"\"\"ends with backslash \\\\\"\"\"\n[workspace]\n",
            "description = '''ends with quote''''\n[workspace]\n",
            "# \"\"\"\n[workspace]\n",
            "# '''\n[workspace]\n",
            "empty = \"\"\n[workspace]\n",
            "empty = ''\n[workspace]\n",
            "[[bin]]\nname = \"a\"\n[workspace]\n",
            "[[ \"a]]b\" ]]\n[workspace]\n",
        ] {
            assert!(toml_has_workspace_table(accepted), "expected workspace table in:\n{accepted}");
        }

        for rejected in [
            "[package]\nname = \"a\"\ndescription = \"\"\"\n[workspace]\n\"\"\"\n",
            "[package]\nname = \"a\"\ndescription = '''\n[workspace]\n'''\n",
            "[package]\nname = \"a\"\ndescription = \"\"\"escaped \\\"\"\" still string\n[workspace]\n\"\"\"\n",
            "[package]\nname = \"a\"\ndescription = \"[workspace]\"\n",
            "[package]\nname = \"a\"\ndescription = '[workspace]'\n",
            "[package]\nname = \"a\"\n# [workspace]\n",
            "[[workspace]]\n",
            "[[workspace.members]]\n",
            "[workspace_extra]\n",
            "[workspace-extra]\n",
            "[package.workspace]\n",
            "[workspace.]\n",
            "[workspace] trailing\n",
            "[package.metadata]\nnested = [\n  [\"workspace\"]\n]\n",
        ] {
            assert!(!toml_has_workspace_table(rejected), "expected no workspace table in:\n{rejected}");
        }
    }

    #[test]
    fn ancestor_discovery_skips_member_with_multiline_workspace_string_and_override_rejects_it() {
        let tmp = TempDir::new("toml_multiline");
        let ws = tmp.path().join("ws");
        write_file(
            &ws.join("Cargo.toml"),
            "[ workspace ]\nresolver = \"3\"\nmembers = [\"crates/*\"]\n",
        );

        let member_basic = ws.join("crates/member_basic");
        write_file(
            &member_basic.join("Cargo.toml"),
            "[package]\nname = \"member_basic\"\ndescription = \"\"\"\nMentions:\n[workspace]\nin a multiline basic string\n\"\"\"\n",
        );

        let member_literal = ws.join("crates/member_literal");
        write_file(
            &member_literal.join("Cargo.toml"),
            "[package]\nname = \"member_literal\"\ndescription = '''\nMentions:\n[workspace]\nin a multiline literal string\n'''\n",
        );

        let canonical_ws = canonical(&ws);

        // Both runtime CARGO_MANIFEST_DIR and cwd discovery skip member_basic and member_literal
        // and resolve to the parent `[ workspace ]` root.
        for member in [&member_basic, &member_literal] {
            let via_manifest = assert_ok(
                resolve_workspace_root(None, Some(member.as_os_str()), Some(member)),
                "CARGO_MANIFEST_DIR discovery from member with multiline [workspace]",
            );
            assert_eq!(via_manifest, canonical_ws);

            let via_cwd = assert_ok(
                resolve_workspace_root(None, None, Some(member)),
                "cwd discovery from member with multiline [workspace]",
            );
            assert_eq!(via_cwd, canonical_ws);
        }

        // Explicit RUSTMLX_WORKSPACE_ROOT accepts a `[ workspace ]` manifest.
        let via_override = assert_ok(
            resolve_workspace_root(Some(ws.as_os_str()), None, None),
            "explicit override on `[ workspace ]` root",
        );
        assert_eq!(via_override, canonical_ws);

        // Explicit RUSTMLX_WORKSPACE_ROOT rejects standalone manifests whose only `[workspace]`
        // appears inside a multiline basic or literal string description.
        for (name, manifest) in [
            (
                "standalone_basic",
                "[package]\nname = \"standalone_basic\"\ndescription = \"\"\"\n[workspace]\n\"\"\"\n",
            ),
            (
                "standalone_literal",
                "[package]\nname = \"standalone_literal\"\ndescription = '''\n[workspace]\n'''\n",
            ),
        ] {
            let standalone = tmp.path().join(name);
            write_file(&standalone.join("Cargo.toml"), manifest);
            let err = assert_err(
                resolve_workspace_root(Some(standalone.as_os_str()), None, Some(&standalone)),
                name,
            );
            assert!(err.contains("[workspace]"), "unexpected error for `{name}`: {err}");
        }
    }
}
