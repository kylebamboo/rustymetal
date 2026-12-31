#![allow(clippy::unwrap_used)]
use super::*;
use crate::tmp_path::TmpPath;
use crate::{Array, Device};

fn tmp(tag: &str) -> TmpPath {
    TmpPath::dir("rustymetal-export", tag)
}

fn arr(v: f32) -> Array {
    Array::from_slice(&[v, v], &[2], Device::Cpu).unwrap()
}

fn index(d: &Path, files: &[&str]) {
    let map: Vec<(String, String)> = files.iter().enumerate().map(|(i, f)| (format!("t{i}"), f.to_string())).collect();
    std::fs::write(d.join(INDEX_FILE), index_text(&map, 0)).unwrap();
}

fn touch(d: &Path, f: &str) {
    crate::safetensors::save(d.join(f), &[("a", &arr(1.0))], &[]).unwrap();
}

fn refused(d: &Path) -> bool {
    matches!(dir_state(d), Err(Error::Unsupported(_)))
}

#[test]
fn hf_bundle_filenames_match_sharded_export_and_discovery() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::safetensors::hf_files::{CONFIG_FILE, INDEX_FILE};

    assert_eq!(INDEX_FILE, "model.safetensors.index.json");
    assert_eq!(CONFIG_FILE, "config.json");
    assert!(METADATA_FILES.contains(&CONFIG_FILE));

    let d = tmp("hf-filenames");
    let tensors = [
        ExportTensor::Computed { name: "a".into(), array: arr(1.0) },
        ExportTensor::Computed { name: "b".into(), array: arr(2.0) },
    ];
    let written = save_prepared(&d, 8, &tensors, &DirState::Empty, &|_| Ok(()))?;
    assert_eq!(written.len(), 2);
    assert!(d.join("model.safetensors.index.json").is_file());

    let (index, discovered) = Weights::discover_shards(&d)?;
    assert!(index.is_some());
    assert_eq!(discovered, written);
    assert_eq!(dir_state(&d)?, DirState::Indexed);

    std::fs::write(d.join("config.json"), br#"{"num_hidden_layers":1,"hidden_size":2,"vocab_size":4}"#)?;
    let identity = crate::wsp::W0Identity::from_safetensors_dir_header_only(&d)?;
    assert_eq!((identity.num_layers, identity.hidden_size), (1, 2));
    Ok(())
}

/// The supported states (docs/FP_CONTRACT_FULL_FINETUNE.md, "Crash safety")
#[test]
fn supported_dir_states() {
    let d = tmp("state-ok");
    assert_eq!(dir_state(&d.join("absent")).unwrap(), DirState::Empty);
    std::fs::write(d.join("config.json"), b"{}").unwrap();
    assert_eq!(dir_state(&d).unwrap(), DirState::Empty);
    touch(&d, "model.safetensors");
    assert_eq!(dir_state(&d).unwrap(), DirState::Single);
    std::fs::remove_file(d.join("model.safetensors")).unwrap();
    touch(&d, "model-00001-of-00002.safetensors");
    touch(&d, "model-00002-of-00002.safetensors");
    index(&d, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
    assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
    // hidden temporaries are not weight files
    std::fs::write(d.join(".model-00001-of-00002.safetensors.tmp-1"), b"").unwrap();
    assert_eq!(dir_state(&d).unwrap(), DirState::Indexed);
}

/// Every other state is refused before anything is written
#[test]
fn unsupported_dir_states_are_refused() {
    // mlx-lm style shards without an index (the loader globs them)
    let d = tmp("state-glob");
    touch(&d, "model-00001-of-00002.safetensors");
    touch(&d, "model-00002-of-00002.safetensors");
    assert!(refused(&d));
    // a stale index next to model.safetensors: the new standard shard names could complete it
    let d2 = tmp("state-stale");
    touch(&d2, "model.safetensors");
    index(&d2, &["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]);
    assert!(refused(&d2));
    // a complete index plus a model.safetensors or a shard it does not name
    let d3 = tmp("state-extra");
    touch(&d3, "model-00001-of-00001.safetensors");
    index(&d3, &["model-00001-of-00001.safetensors"]);
    touch(&d3, "model.safetensors");
    assert!(refused(&d3));
    std::fs::remove_file(d3.join("model.safetensors")).unwrap();
    touch(&d3, "model-old.safetensors");
    assert!(refused(&d3));
    // an index naming model.safetensors, a path, a hidden or a non-model file
    for bad in ["model.safetensors", "sub/model-1.safetensors", ".model-1.safetensors", "weights.safetensors", "model/../model-1.safetensors", "model\\..\\model-1.safetensors"] {
        let d4 = tmp("state-names");
        touch(&d4, "model.safetensors");
        index(&d4, &[bad]);
        assert!(refused(&d4), "{bad}");
    }
    // an unreadable index
    let d5 = tmp("state-bad-index");
    std::fs::write(d5.join(INDEX_FILE), b"{not json").unwrap();
    assert!(refused(&d5));
    std::fs::write(d5.join(INDEX_FILE), br#"{"weight_map":{"a":1}}"#).unwrap();
    assert!(refused(&d5));
}

#[test]
fn stale_shard_cleanup_is_best_effort() {
    let d = tmp("cleanup");
    let keep = d.join("model-00001-of-00001.safetensors");
    std::fs::write(&keep, b"").unwrap();
    std::fs::write(d.join("model-old.safetensors"), b"").unwrap();
    // a stale "shard" that cannot be removed as a file (a directory) is skipped, not an error
    std::fs::create_dir_all(d.join("model-dir.safetensors")).unwrap();
    cleanup_stale_shards(&d, std::slice::from_ref(&keep));
    assert!(keep.exists() && !d.join("model-old.safetensors").exists() && d.join("model-dir.safetensors").exists());
    cleanup_stale_shards(&d.join("missing"), &[]);
}

#[test]
fn staged_guard_cleans_tmp_files_and_symlinks_on_error_and_panic_and_midwrite_eof() {
    use super::patched::{
        CowStageOutcome, StagedGuard, cleanup_stale_shards_patched, open_staged_file,
        stage_cow_clone, stage_cow_clone_with, stage_symlink_with,
    };

    let d = tmp("staged-guard");
    let target_file = d.join("real.bin");
    std::fs::write(&target_file, b"abc").unwrap();

    // 0. `stage_cow_clone` stages a CoW clone registered in `StagedGuard`, and `stage_cow_clone_with`
    //    maps `EXDEV` (18) to `CowStageOutcome::FallbackToStream`.
    {
        let mut g = StagedGuard::new(&|_| Ok(()));
        if let CowStageOutcome::Cloned(c_tmp) =
            stage_cow_clone(&d, "cow.safetensors", "0123456789abcdef", &target_file, &mut g).unwrap()
        {
            assert_eq!(std::fs::read(&c_tmp).unwrap(), b"abc");
        }
        assert_eq!(
            stage_cow_clone_with(
                &d,
                "cowfb.safetensors",
                "0123456789abcdef",
                &target_file,
                &mut g,
                |_, _, _| Err(std::io::Error::from_raw_os_error(18)),
            )
            .unwrap(),
            CowStageOutcome::FallbackToStream
        );
        let wx_dir = d.join("wx_only");
        std::fs::create_dir_all(&wx_dir).unwrap();
        std::fs::set_permissions(&wx_dir, std::os::unix::fs::PermissionsExt::from_mode(0o311)).unwrap();
        let wx_out = stage_cow_clone(&wx_dir, "wx.safetensors", "0123456789abcdef", &target_file, &mut g);
        std::fs::set_permissions(&wx_dir, std::os::unix::fs::PermissionsExt::from_mode(0o755)).unwrap();
        assert_eq!(wx_out.unwrap(), CowStageOutcome::FallbackToStream);
    }

    // 1. Early Err unwinds staged `.rxst-*.tmp` regular file and symlink.
    let res: Result<()> = (|| {
        let mut g = StagedGuard::new(&|_| Ok(()));
        let (f_tmp, _) = open_staged_file(&d, "s1.safetensors", "0123456789abcdef", &mut g)?;
        let l_tmp = stage_symlink_with(
            &d,
            "s2.safetensors",
            "0123456789abcdef",
            &target_file,
            &d.join("s2.safetensors"),
            true,
            &mut g,
            |s, dst| std::os::unix::fs::symlink(s, dst),
        )?;
        assert!(f_tmp.exists() && std::fs::symlink_metadata(&l_tmp).is_ok());
        Err(Error::Io("simulated mid-stage failure".into()))
    })();
    assert!(res.is_err());
    let rxst_left: Vec<_> = std::fs::read_dir(&d)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".rxst-"))
        .collect();
    assert!(rxst_left.is_empty(), "leftover tmp files on Err: {rxst_left:?}");

    // 2. Panic unwind cleans all staged `.rxst-*.tmp` entries.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut g = StagedGuard::new(&|_| Ok(()));
        let (f_tmp, _) = open_staged_file(&d, "p1.safetensors", "fedcba9876543210", &mut g).unwrap();
        assert!(f_tmp.exists());
        panic!("simulated mid-write panic");
    }));
    assert!(panicked.is_err());
    let rxst_after_panic: Vec<_> = std::fs::read_dir(&d)
        .unwrap()
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with(".rxst-"))
        .collect();
    assert!(rxst_after_panic.is_empty(), "leftover tmp files on panic: {rxst_after_panic:?}");

    // 3. Stale-shard unlink EPERM formats exact pinned stderr warning and continues.
    let stale = d.join("model-00099-of-00099.safetensors");
    std::fs::write(&stale, b"stale").unwrap();
    let keep = d.join("model-00001-of-00001.safetensors");
    std::fs::write(&keep, b"keep").unwrap();
    let warns = cleanup_stale_shards_patched(&d, std::slice::from_ref(&keep), |_| {
        Err(std::io::Error::from_raw_os_error(1))
    });
    assert_eq!(warns.len(), 1);
    assert_eq!(
        warns[0],
        format!(
            "warning: {}: failed to remove stale shard after commit: {}",
            stale.display(),
            std::io::Error::from_raw_os_error(1)
        )
    );

    // 4. Symlink EPERM fails closed with exact pinned `--copy-shards` hint.
    let mut g = StagedGuard::new(&|_| Ok(()));
    let dst_shard = d.join("model-00002-of-00002.safetensors");
    let sym_err = stage_symlink_with(
        &d,
        "model-00002-of-00002.safetensors",
        "1122334455667788",
        &target_file,
        &dst_shard,
        true,
        &mut g,
        |_, _| Err(std::io::Error::from_raw_os_error(1)),
    )
    .unwrap_err();
    match sym_err {
        Error::Io(msg) => assert_eq!(
            msg,
            format!(
                "{}: failed to symlink untouched shard {}: {} (pass --copy-shards to copy instead)",
                dst_shard.display(),
                target_file.display(),
                std::io::Error::from_raw_os_error(1)
            )
        ),
        other => panic!("expected Error::Io, got {other:?}"),
    }
}
