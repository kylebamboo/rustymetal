//! Extracted CLI subcommand modules (`crates/rustymetal/src/bin/cli/`).

pub mod bench;
pub mod bench_share;
pub mod catalog;
pub mod config;
pub mod curl;
pub mod doctor;
pub mod eval_gates;
pub mod hf_to_gguf;
pub mod http_client;
pub mod models;
pub mod prune;
pub mod scorecard;
pub mod status;

#[cfg(test)]
#[path = "tests.rs"]
mod s1_tests;

#[cfg(test)]
mod build_script {
    include!("../../../build.rs");
}

#[cfg(test)]
mod tests {
    use super::build_script::resolve_git_sha;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "rustymetal-build-sha-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&dir);
            if let Err(e) = fs::create_dir_all(&dir) {
                panic!("create temp dir {}: {e}", dir.display());
            }
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn git_sha_fallback_unknown() {
        // 1. Missing .git directory -> "unknown"
        let empty = TempDir::new("missing");
        let (sha, watches) = resolve_git_sha(&empty.0);
        assert_eq!(sha, "unknown");
        assert!(watches.is_empty());

        // 2. Malformed / uppercase / short HEAD -> "unknown"
        let bad = TempDir::new("bad-head");
        let git_dir = bad.0.join(".git");
        if let Err(e) = fs::create_dir_all(&git_dir) {
            panic!("mkdir .git: {e}");
        }
        for content in [
            "not-a-sha\n",
            "0123456789abcdef0123456789abcdef0123456\n", // 39 chars
            "0123456789ABCDEF0123456789abcdef01234567\n", // uppercase
            "ref: ../escape\n",
            "ref: refs/heads/nonexistent\n",
        ] {
            if let Err(e) = fs::write(git_dir.join("HEAD"), content) {
                panic!("write HEAD: {e}");
            }
            let (got, _) = resolve_git_sha(&bad.0);
            assert_eq!(got, "unknown", "expected unknown for HEAD={content:?}");
        }

        // 3. Broken worktree .git file -> "unknown"
        let bad_wt = TempDir::new("bad-wt");
        if let Err(e) = fs::write(bad_wt.0.join(".git"), "not-a-gitdir-pointer\n") {
            panic!("write .git file: {e}");
        }
        let (got, _) = resolve_git_sha(&bad_wt.0);
        assert_eq!(got, "unknown");
    }

    #[test]
    fn git_sha_resolves_detached_symbolic_packed_and_worktree() {
        let sample = "0123456789abcdef0123456789abcdef01234567";
        let packed_sha = "fedcba9876543210fedcba9876543210fedcba98";

        // Detached HEAD
        let det = TempDir::new("detached");
        let g = det.0.join(".git");
        if let Err(e) = fs::create_dir_all(&g) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(g.join("HEAD"), format!("{sample}\n")) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&det.0);
        assert_eq!(sha, sample);
        assert!(watches.contains(&g.join("HEAD")));

        // Symbolic loose ref
        let sym = TempDir::new("symbolic");
        let sg = sym.0.join(".git");
        let ref_path = sg.join("refs/heads/main");
        if let Err(e) = fs::create_dir_all(sg.join("refs/heads")) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(sg.join("HEAD"), "ref: refs/heads/main\n") {
            panic!("write: {e}");
        }
        if let Err(e) = fs::write(&ref_path, format!("{sample}\n")) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&sym.0);
        assert_eq!(sha, sample);
        assert!(watches.contains(&sg.join("HEAD")));
        assert!(watches.contains(&ref_path));

        // Packed ref fallback
        let pack = TempDir::new("packed");
        let pg = pack.0.join(".git");
        if let Err(e) = fs::create_dir_all(&pg) {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(pg.join("HEAD"), "ref: refs/heads/release\n") {
            panic!("write: {e}");
        }
        if let Err(e) = fs::write(
            pg.join("packed-refs"),
            format!("# pack-refs\n{packed_sha} refs/heads/release\n"),
        ) {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&pack.0);
        assert_eq!(sha, packed_sha);
        assert!(watches.contains(&pg.join("packed-refs")));

        // Git worktree (.git file + commondir)
        let wt_root = TempDir::new("worktree");
        let main_git = wt_root.0.join("main-git");
        let wt_git = main_git.join("worktrees/dev");
        let checkout = wt_root.0.join("checkout");
        if let Err(e) = fs::create_dir_all(main_git.join("refs/heads"))
            .and_then(|()| fs::create_dir_all(&wt_git))
            .and_then(|()| fs::create_dir_all(&checkout))
        {
            panic!("mkdir: {e}");
        }
        if let Err(e) = fs::write(checkout.join(".git"), format!("gitdir: {}\n", wt_git.display()))
            .and_then(|()| fs::write(wt_git.join("commondir"), "../..\n"))
            .and_then(|()| fs::write(wt_git.join("HEAD"), "ref: refs/heads/feat\n"))
            .and_then(|()| fs::write(main_git.join("refs/heads/feat"), format!("{sample}\n")))
        {
            panic!("write: {e}");
        }
        let (sha, watches) = resolve_git_sha(&checkout);
        assert_eq!(sha, sample);
        assert!(watches.contains(&wt_git.join("HEAD")));
        let want_ref = fs::canonicalize(main_git.join("refs/heads/feat"))
            .unwrap_or_else(|e| panic!("canonicalize ref: {e}"));
        assert!(
            watches.iter().any(|p| fs::canonicalize(p).ok().as_ref() == Some(&want_ref)),
            "expected ref watch for {}, got {watches:?}",
            want_ref.display()
        );

        // Compiled RUSTYMETAL_GIT_SHA env var is always 40 lowercase hex or "unknown"
        let compiled = env!("RUSTYMETAL_GIT_SHA");
        assert!(
            compiled == "unknown"
                || (compiled.len() == 40
                    && compiled.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))),
            "unexpected RUSTYMETAL_GIT_SHA: {compiled:?}"
        );
    }
}
