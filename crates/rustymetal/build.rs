// Build script: emit `RUSTYMETAL_GIT_SHA` (40 lowercase hex chars or `"unknown"`), std-only.

use std::fs;
use std::path::{Path, PathBuf};

fn is_hex40(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn valid_ref_name(r: &str) -> bool {
    !r.is_empty()
        && !r.starts_with('/')
        && !r.starts_with('\\')
        && !r.contains("..")
        && !r.bytes().any(|b| b == 0 || b == b'\n' || b == b'\r')
}

fn resolve_dir(base: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() { p.to_path_buf() } else { base.join(p) }
}

fn lookup_packed_ref(packed_path: &Path, ref_name: &str) -> Option<String> {
    let text = fs::read_to_string(packed_path).ok()?;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('^') {
            continue;
        }
        if let Some((sha, name)) = trimmed.split_once(' ')
            && name.trim() == ref_name
            && is_hex40(sha)
        {
            return Some(sha.to_string());
        }
    }
    None
}

/// Resolve the 40-character lowercase git HEAD commit SHA under `repo_root` and the
/// filesystem paths Cargo should watch for rebuilds. Falls back to `"unknown"` if `.git`
/// is missing, malformed, or unreadable.
pub fn resolve_git_sha(repo_root: &Path) -> (String, Vec<PathBuf>) {
    let unknown = || ("unknown".to_string(), Vec::new());
    let dot_git = repo_root.join(".git");
    let mut watches = Vec::new();
    let (git_dir, common_dir) = if dot_git.is_dir() {
        (dot_git.clone(), dot_git)
    } else if dot_git.is_file() {
        watches.push(dot_git.clone());
        let Ok(raw) = fs::read_to_string(&dot_git) else { return ("unknown".to_string(), watches) };
        let Some(rel) = raw.trim().strip_prefix("gitdir:").map(str::trim) else {
            return ("unknown".to_string(), watches);
        };
        if rel.is_empty() {
            return ("unknown".to_string(), watches);
        }
        let gd = resolve_dir(repo_root, rel);
        let cd = fs::read_to_string(gd.join("commondir"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map_or_else(
                || gd.clone(),
                |c| {
                    let joined = resolve_dir(&gd, &c);
                    fs::canonicalize(&joined).unwrap_or(joined)
                },
            );
        (gd, cd)
    } else {
        return unknown();
    };

    let head_path = git_dir.join("HEAD");
    if head_path.exists() {
        watches.push(head_path.clone());
    }
    let Ok(head_raw) = fs::read_to_string(&head_path) else {
        return ("unknown".to_string(), watches);
    };
    let head = head_raw.trim();
    if let Some(ref_name) = head.strip_prefix("ref:").map(str::trim) {
        if !valid_ref_name(ref_name) {
            return ("unknown".to_string(), watches);
        }
        let mut loose = vec![git_dir.join(ref_name)];
        if common_dir != git_dir {
            loose.push(common_dir.join(ref_name));
        }
        for cand in loose {
            if cand.exists() {
                watches.push(cand.clone());
                let sha = fs::read_to_string(&cand)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| is_hex40(s))
                    .unwrap_or_else(|| "unknown".to_string());
                return (sha, watches);
            }
        }
        let packed = common_dir.join("packed-refs");
        if packed.exists() {
            watches.push(packed.clone());
            if let Some(sha) = lookup_packed_ref(&packed, ref_name) {
                return (sha, watches);
            }
        }
        ("unknown".to_string(), watches)
    } else if is_hex40(head) {
        (head.to_string(), watches)
    } else {
        ("unknown".to_string(), watches)
    }
}

#[cfg(not(test))]
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    let (sha, watches) = resolve_git_sha(Path::new("../.."));
    for path in watches {
        println!("cargo:rerun-if-changed={}", path.display());
    }
    println!("cargo:rustc-env=RUSTYMETAL_GIT_SHA={sha}");
}
