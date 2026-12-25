use super::admission_boundaries::{RouterFixture, assert_error, preload};
use super::fixture::{tiny_entry_cfg, write_tiny_safetensors_dir};
use crate::TmpPath;
use rustymetal::json::Json;
use rustymetal::serve::{ModelEntryConfig, RouterConfig};
use std::fs;
use std::os::unix::fs::{FileTypeExt, symlink};
use std::path::Path;
use std::process::Command;

const SEED: u64 = 0x1020_3040;
const CACHE_PREFIX: &str = "aaaaaaaaaaaaaaaaaaaaaaaa";
const OTHER_PREFIX: &str = "bbbbbbbbbbbbbbbbbbbbbbbb";

fn config() -> RouterConfig {
    RouterConfig {
        memory_budget_bytes: Some(1 << 30),
        ..Default::default()
    }
}

fn disk_entry(alias: &str, dir: &Path) -> ModelEntryConfig {
    let mut cfg = tiny_entry_cfg(alias, 16, 1);
    cfg.serve.persist.cache_disk = Some(dir.to_path_buf());
    cfg.serve.persist.cache_disk_min_tokens = 4;
    cfg.serve.slots = 1;
    cfg
}

fn completion(router: &RouterFixture, prompt: &str) -> (u64, String) {
    let body = format!(
        r#"{{"model":"alpha","prompt":{},"temperature":0,"max_tokens":1,"cache_prompt":true}}"#,
        Json::String(prompt.into()).to_json()
    );
    let (status, reply) = router.request("POST", "/v1/completions", "", &body);
    assert_eq!(status, 200, "{reply:?}");
    let cached = reply
        .get("usage")
        .and_then(|j| j.get("prompt_tokens_details"))
        .and_then(|j| j.get("cached_tokens"))
        .and_then(Json::as_u64)
        .unwrap();
    let text = reply.get("choices").and_then(Json::as_array).unwrap()[0]
        .get("text")
        .and_then(Json::as_str)
        .unwrap();
    (cached, text.into())
}

fn seed_disk(dir: &Path, prefix: &str) -> Vec<u8> {
    {
        let router = RouterFixture::start(config(), vec![preload(disk_entry("alpha", dir), SEED)], vec![]);
        assert_eq!(completion(&router, prefix).0, 0);
    }
    // Router shutdown joins cache writers before the seeded artifact is read.
    let paths: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "rmxkv"))
        .collect();
    assert_eq!(paths.len(), 1, "{paths:?}");
    fs::read(&paths[0]).unwrap()
}

fn fingerprint_start(file: &[u8]) -> usize {
    assert_eq!(&file[..12], b"RMXKVST\0\x01\0\0\0");
    let kind_len = u64::from_le_bytes(file[12..20].try_into().unwrap()) as usize;
    assert_eq!(&file[20..20 + kind_len], b"prompt");
    28 + kind_len
}

#[test]
fn disk_cache_rejects_bad_entries_and_keeps_valid_prefixes_reusable() {
    let seed_a = TmpPath::dir("rmx_disk_boundaries", "seed-a");
    let seed_b = TmpPath::dir("rmx_disk_boundaries", "seed-b");
    let good = seed_disk(&seed_a, CACHE_PREFIX);
    let other = seed_disk(&seed_b, OTHER_PREFIX);
    assert!(other.len() > 32);

    let (want_a, want_b) = {
        let router = RouterFixture::start(config(), vec![preload(tiny_entry_cfg("alpha", 16, 1), SEED)], vec![]);
        (
            completion(&router, &format!("{CACHE_PREFIX}c")).1,
            completion(&router, &format!("{OTHER_PREFIX}c")).1,
        )
    };
    let mut bad_checksum = other.clone();
    *bad_checksum.last_mut().unwrap() ^= 1;
    let mut wrong_version = other.clone();
    wrong_version[8..12].copy_from_slice(&2_u32.to_le_bytes());
    let mut foreign = other.clone();
    foreign[fingerprint_start(&other)] ^= 1;

    for (label, candidate, indexed) in [
        ("checksum", bad_checksum.as_slice(), true),
        ("body-truncation", &other[..other.len() - 9], true),
        ("header-truncation", &other[..11], false),
        ("version", wrong_version.as_slice(), true),
        ("fingerprint", foreign.as_slice(), false),
    ] {
        let dir = TmpPath::dir("rmx_disk_boundaries", label);
        let valid = dir.join("valid.rmxkv");
        let invalid = dir.join("candidate.rmxkv");
        fs::write(&valid, &good).unwrap();
        fs::write(&invalid, candidate).unwrap();

        let dangling = dir.join("dangling.rmxkv");
        let target = dir.join("absent");
        symlink(&target, &dangling).unwrap();
        let nonregular = dir.join("directory.rmxkv");
        fs::create_dir(&nonregular).unwrap();
        let linked_dir = dir.join("directory-link.rmxkv");
        symlink(&nonregular, &linked_dir).unwrap();
        let fifo = dir.join("readerless.rmxkv");
        assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());

        let router = RouterFixture::start(config(), vec![preload(disk_entry("alpha", &dir), SEED)], vec![]);
        let warm = completion(&router, &format!("{CACHE_PREFIX}c"));
        assert_eq!(warm, (23, want_a.clone()), "{label}");
        let cold = completion(&router, &format!("{OTHER_PREFIX}c"));
        assert_eq!(cold, (0, want_b.clone()), "{label}");
        let retry = completion(&router, &format!("{CACHE_PREFIX}d"));
        assert!(retry.0 >= 23, "{label}: healthy prefix was lost on fallback");
        assert_eq!(fs::read(&valid).unwrap(), good, "{label}");
        if indexed {
            assert!(
                !invalid.exists(),
                "{label}: indexed entry that failed hydration should be discarded"
            );
        } else {
            assert_eq!(fs::read(&invalid).unwrap(), candidate, "{label}: skipped entry changed");
        }
        assert_eq!(fs::read_link(&dangling).unwrap(), target);
        assert_eq!(fs::read_link(&linked_dir).unwrap(), nonregular);
        assert!(fs::read_dir(&nonregular).unwrap().next().is_none());
        assert!(fs::symlink_metadata(&fifo).unwrap().file_type().is_fifo());
    }
}

#[test]
fn non_directory_disk_roots_refuse_router_attach_without_disturbing_live_model() {
    let root = TmpPath::dir("rmx_disk_boundaries", "paths");
    let path = root.join("model");
    write_tiny_safetensors_dir(&path, 83);
    let file = root.join("ordinary-file");
    fs::write(&file, b"keep").unwrap();
    let link = root.join("file-link");
    symlink(&file, &link).unwrap();
    let fifo = root.join("readerless");
    assert!(Command::new("mkfifo").arg(&fifo).status().unwrap().success());

    let mut unloaded = Vec::new();
    for (alias, invalid) in [("regular", &file), ("symlink", &link), ("fifo", &fifo)] {
        let mut cfg = disk_entry(alias, invalid);
        cfg.path = Some(path.clone());
        unloaded.push(cfg);
    }
    let router = RouterFixture::start(config(), vec![preload(tiny_entry_cfg("alpha", 16, 1), SEED)], unloaded);
    let prompt = "stable alpha prompt";
    let original = completion(&router, prompt);
    assert_eq!(original.0, 0);
    let before = router.handle.router().memory_used_bytes();
    assert!(before > 0);

    for alias in ["regular", "symlink", "fifo"] {
        let body = format!(r#"{{"model":"{alias}"}}"#);
        assert_error(
            router.request("POST", "/models/load", "", &body),
            500,
            "server_error",
            "--cache-disk",
        );
        assert_eq!(router.handle.router().memory_used_bytes(), before);
    }
    let later = completion(&router, prompt);
    assert!(later.0 > 0, "a rejected attach dropped the ready model's prefix");
    assert_eq!(later.1, original.1);
    assert_eq!(fs::read(&file).unwrap(), b"keep");
    assert_eq!(fs::read_link(&link).unwrap(), file);
    assert!(fs::symlink_metadata(&fifo).unwrap().file_type().is_fifo());
}
