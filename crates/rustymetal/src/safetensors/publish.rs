//! Atomic commit barrier, journaled non-clobbering rollback, and post-barrier stale-shard cleanup
//! for [`super::ShardedSafetensorsWriter`].

use super::hf_files::INDEX_FILE;
use super::writer::{
    StagedFile, already_contains_err, is_owned_model_artifact, next_bak_name, scan_output_dir,
    staged_replaced_err, unsafe_path_err, validate_output_dir,
};
use crate::{Error, Result};
use kernels::metal::sys::{fs, rename_exclusive_at, unlink_at};
use std::collections::{BTreeMap, HashSet};
use std::ffi::CString;
use std::fs::File;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// One reversible step recorded in the commit journal so pre-barrier failures restore prior state.
#[derive(Debug)]
pub(super) enum ShardMoveState {
    BackedUpOnly {
        final_name: String,
        bak_name: String,
        orig_id: fs::FileId,
    },
    Published {
        final_name: String,
        tmp_name: String,
        committed_id: fs::FileId,
        backup: Option<(String, fs::FileId)>,
    },
}

/// Test-only deterministic failure injection points during [`publish_with_journal_rollback`].
#[cfg(test)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum FailPublishAt {
    AfterBackupBeforePublish(&'static str),
    StagedIndexMetadataEio,
    IndexDirSyncEio,
    StaleIndexUnlinkEio,
    LateReplaceStaleIndex,
}

fn rename_excl_names(dir_fd: &File, from: &str, to: &str) -> std::io::Result<()> {
    let f = CString::new(from.as_bytes())
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    let t = CString::new(to.as_bytes())
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    rename_exclusive_at(dir_fd, &f, dir_fd, &t)
}

fn unlink_name(dir_fd: &File, name: &str) -> std::io::Result<()> {
    let c = CString::new(name.as_bytes())
        .map_err(|_| std::io::Error::new(ErrorKind::InvalidInput, "invalid name"))?;
    unlink_at(dir_fd, &c)
}

/// Directory fsync on the already-open `O_NOFOLLOW | O_DIRECTORY` handle, tolerating filesystems
/// where dir fsync is unsupported/EINVAL.
pub(super) fn sync_dir_best_effort(out_dir: &Path, dir_fd: &File) -> Result<()> {
    match fs::sync_dir_file(dir_fd) {
        Ok(()) => Ok(()),
        Err(e)
            if matches!(
                e.kind(),
                ErrorKind::PermissionDenied | ErrorKind::InvalidInput | ErrorKind::Unsupported
            ) || fs::is_clone_fallback_err(&e) =>
        {
            Ok(())
        }
        Err(e) => Err(Error::Io(format!("{}: {e}", out_dir.display()))),
    }
}

fn verify_regular_and_id(path: &Path, expected_id: fs::FileId) -> std::result::Result<bool, Error> {
    match std::fs::symlink_metadata(path) {
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_file() {
                return Ok(false);
            }
            Ok(fs::path_file_id_nofollow(path).ok() == Some(expected_id))
        }
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(format!("{}: {e}", path.display()))),
    }
}

/// Verify that `INDEX_FILE` still matches the preflight snapshot (same `FileId` or still absent).
fn check_prior_index_state(
    out_dir: &Path,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
    before_mutations: bool,
) -> Result<()> {
    let suffix = if before_mutations { "; output unchanged" } else { "" };
    let idx_path = out_dir.join(INDEX_FILE);
    match existing_owned.get(INDEX_FILE) {
        Some((_, orig_id)) => {
            if !verify_regular_and_id(&idx_path, *orig_id)? {
                return Err(Error::Io(format!(
                    "safetensors write: prior index \"{}\" changed before commit{suffix}",
                    idx_path.display()
                )));
            }
        }
        None => match std::fs::symlink_metadata(&idx_path) {
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Ok(md) if md.file_type().is_symlink() || !md.is_file() => {
                return Err(unsafe_path_err(&idx_path));
            }
            Ok(_) => {
                return Err(Error::Io(format!(
                    "safetensors write: unexpected index \"{}\" appeared before commit{suffix}",
                    idx_path.display()
                )));
            }
            Err(e) => return Err(Error::Io(format!("{}: {e}", idx_path.display()))),
        },
    }
    Ok(())
}

/// Pre-check every planned overwrite target against the preflight snapshot BEFORE mutating shard 1
/// so an externally replaced or late-created target fails cleanly without touching disk.
fn precheck_overwrite_targets(
    out_dir: &Path,
    planned_targets: &HashSet<String>,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
) -> Result<()> {
    for name in planned_targets {
        let final_path = out_dir.join(name);
        match std::fs::symlink_metadata(&final_path) {
            Ok(md) => {
                if md.file_type().is_symlink() || !md.is_file() {
                    return Err(unsafe_path_err(&final_path));
                }
                let Some((_, orig_id)) = existing_owned.get(name) else {
                    return Err(Error::Io(format!(
                        "safetensors write: target \"{}\" appeared after preflight; output unchanged",
                        final_path.display()
                    )));
                };
                if fs::path_file_id_nofollow(&final_path).ok() != Some(*orig_id) {
                    return Err(Error::Io(format!(
                        "safetensors write: target \"{}\" changed before overwrite; output unchanged",
                        final_path.display()
                    )));
                }
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {}
            Err(e) => return Err(Error::Io(format!("{}: {e}", final_path.display()))),
        }
    }
    Ok(())
}

/// Unwind every recorded journal step in reverse order without ever clobbering a foreign file.
fn rollback_journal(
    out_dir: &Path,
    dir_fd: &File,
    journal: Vec<ShardMoveState>,
    cause: Error,
) -> Error {
    let mut rollback_failure: Option<(PathBuf, String)> = None;
    let mut record_err = |path: PathBuf, msg: String| {
        if rollback_failure.is_none() {
            rollback_failure = Some((path, msg));
        }
    };
    let restore_bak = |final_name: &str, bak_name: &str, orig_id: fs::FileId| -> std::result::Result<(), String> {
        if !verify_regular_and_id(&out_dir.join(bak_name), orig_id).unwrap_or(false) {
            return Err("backup file identity changed".into());
        }
        rename_excl_names(dir_fd, bak_name, final_name).map_err(|e| e.to_string())
    };
    for entry in journal.into_iter().rev() {
        match entry {
            ShardMoveState::BackedUpOnly { final_name, bak_name, orig_id } => {
                if let Err(msg) = restore_bak(&final_name, &bak_name, orig_id) {
                    record_err(out_dir.join(&final_name), msg);
                }
            }
            ShardMoveState::Published { final_name, tmp_name, committed_id, backup } => {
                let final_path = out_dir.join(&final_name);
                if !verify_regular_and_id(&final_path, committed_id).unwrap_or(false) {
                    record_err(final_path, "published file identity changed".into());
                    continue;
                }
                let moved_out = if backup.is_some() {
                    if rename_excl_names(dir_fd, &final_name, &tmp_name).is_ok() {
                        let _ = unlink_name(dir_fd, &tmp_name);
                        Ok(())
                    } else {
                        unlink_name(dir_fd, &final_name)
                    }
                } else {
                    unlink_name(dir_fd, &final_name)
                };
                if let Err(e) = moved_out {
                    record_err(final_path, e.to_string());
                    continue;
                }
                if let Some((bak_name, orig_id)) = backup
                    && let Err(msg) = restore_bak(&final_name, &bak_name, orig_id)
                {
                    record_err(final_path, msg);
                }
            }
        }
    }
    let _ = sync_dir_best_effort(out_dir, dir_fd);
    if let Some((path, err)) = rollback_failure {
        return Error::Io(format!(
            "safetensors write: commit failed ({cause}) and rollback could not restore \"{}\": {err}",
            path.display()
        ));
    }
    cause
}

/// Remove a prior `model.safetensors.index.json` when overwriting a sharded directory with a
/// single `model.safetensors` (`N == 1`). Requires confirmed absence (`NotFound`) OR matching
/// `orig_idx_id` followed by successful unlink AND directory sync BEFORE any stale shard is
/// deleted; on mismatch or I/O error, preserves all referenced shards and returns a
/// post-publication error.
fn remove_stale_index_before_shards(
    out_dir: &Path,
    dir_fd: &File,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
    unlinked_names: &mut HashSet<String>,
    #[cfg(test)] fail_at: Option<FailPublishAt>,
) -> Result<()> {
    let idx_path = out_dir.join(INDEX_FILE);
    #[cfg(test)]
    if matches!(fail_at, Some(FailPublishAt::LateReplaceStaleIndex)) {
        let _ = std::fs::remove_file(&idx_path);
        let _ = std::fs::write(
            &idx_path,
            b"{\"metadata\":{\"total_size\":1},\"weight_map\":{\"a\":\"model-00001-of-00003.safetensors\"}}",
        );
    }
    match std::fs::symlink_metadata(&idx_path) {
        Err(e) if e.kind() == ErrorKind::NotFound => {
            unlinked_names.insert(INDEX_FILE.to_string());
            Ok(())
        }
        Ok(md) => {
            let Some((_, orig_idx_id)) = existing_owned.get(INDEX_FILE) else {
                return Err(Error::Io(format!(
                    "safetensors write: post-commit unexpected index \"{}\" appeared; preserved stale shards",
                    idx_path.display()
                )));
            };
            let same_regular = !md.file_type().is_symlink()
                && md.is_file()
                && fs::path_file_id_nofollow(&idx_path).ok() == Some(*orig_idx_id);
            if !same_regular {
                return Err(Error::Io(format!(
                    "safetensors write: post-commit prior index \"{}\" changed before cleanup; preserved stale shards",
                    idx_path.display()
                )));
            }
            let unlink_res = {
                #[cfg(test)]
                if matches!(fail_at, Some(FailPublishAt::StaleIndexUnlinkEio)) {
                    Err(std::io::Error::other("injected EIO unlinking stale index"))
                } else {
                    unlink_name(dir_fd, INDEX_FILE)
                }
                #[cfg(not(test))]
                {
                    unlink_name(dir_fd, INDEX_FILE)
                }
            };
            match unlink_res {
                Ok(()) => {}
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => {
                    return Err(Error::Io(format!(
                        "safetensors write: post-commit failed to unlink prior index \"{}\": {e}; preserved stale shards",
                        idx_path.display()
                    )));
                }
            }
            unlinked_names.insert(INDEX_FILE.to_string());
            sync_dir_best_effort(out_dir, dir_fd)
        }
        Err(e) => Err(Error::Io(format!(
            "safetensors write: post-commit failed to stat prior index \"{}\": {e}; preserved stale shards",
            idx_path.display()
        ))),
    }
}

/// Atomically publish all staged shards (and staged index when `N >= 2`) with pre-commit
/// identity/collision revalidation, immediate `BackedUpOnly` journaling, non-clobbering rollback,
/// and post-barrier ownership-verified stale cleanup.
#[allow(clippy::too_many_arguments)]
pub(super) fn publish_with_journal_rollback(
    out_dir: &Path,
    staged_shards: &mut [StagedFile],
    staged_index: &mut Option<StagedFile>,
    existing_owned: &BTreeMap<String, (PathBuf, fs::FileId)>,
    input_ids: &HashSet<fs::FileId>,
    input_canon: &HashSet<PathBuf>,
    overwrite: bool,
    #[cfg(test)] fail_at: Option<FailPublishAt>,
) -> Result<()> {
    let dir_fd = validate_output_dir(out_dir, false)?;

    let mut planned_targets: HashSet<String> = staged_shards
        .iter()
        .map(|s| s.final_name.clone())
        .collect();
    if let Some(idx) = staged_index.as_ref() {
        planned_targets.insert(idx.final_name.clone());
    }

    // Re-check symlinks, collisions, late-created files, prior index, and all overwrite target
    // identities BEFORE any rename.
    let _ = scan_output_dir(out_dir, &planned_targets, input_ids, input_canon, overwrite, false)?;
    check_prior_index_state(out_dir, existing_owned, true)?;
    if overwrite {
        precheck_overwrite_targets(out_dir, &planned_targets, existing_owned)?;
    }

    // Re-verify every staged file identity (shards 1..=N AND staged index) BEFORE any rename.
    for s in staged_shards.iter_mut() {
        if !verify_regular_and_id(&s.tmp_path, s.file_id)? {
            s.active = false;
            return Err(staged_replaced_err(&s.tmp_path));
        }
    }
    if let Some(idx) = staged_index.as_mut()
        && !verify_regular_and_id(&idx.tmp_path, idx.file_id)?
    {
        idx.active = false;
        return Err(staged_replaced_err(&idx.tmp_path));
    }

    let mut journal: Vec<ShardMoveState> = Vec::with_capacity(staged_shards.len() + 1);
    let mut backups_to_unlink: Vec<(String, fs::FileId)> = Vec::new();

    // Publish shards 1..=N.
    for s in staged_shards.iter_mut() {
        let final_path = out_dir.join(&s.final_name);

        let mut backup_entry: Option<(String, fs::FileId)> = None;
        if overwrite {
            match std::fs::symlink_metadata(&final_path) {
                Ok(md) => {
                    if md.file_type().is_symlink() || !md.is_file() {
                        return Err(rollback_journal(out_dir, &dir_fd, journal, unsafe_path_err(&final_path)));
                    }
                    let Some((_, orig_id)) = existing_owned.get(&s.final_name) else {
                        let cause = Error::Io(format!("safetensors write: target \"{}\" appeared after preflight", final_path.display()));
                        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
                    };
                    if fs::path_file_id_nofollow(&final_path).ok() != Some(*orig_id) {
                        let cause = Error::Io(format!("safetensors write: target \"{}\" changed before overwrite", final_path.display()));
                        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
                    }
                    let bak_name = next_bak_name(&s.final_name);
                    if let Err(e) = rename_excl_names(&dir_fd, &s.final_name, &bak_name) {
                        return Err(rollback_journal(out_dir, &dir_fd, journal, fs::format_replace_io_err(&final_path, e)));
                    }
                    journal.push(ShardMoveState::BackedUpOnly {
                        final_name: s.final_name.clone(),
                        bak_name: bak_name.clone(),
                        orig_id: *orig_id,
                    });
                    backup_entry = Some((bak_name, *orig_id));
                }
                Err(e) if e.kind() == ErrorKind::NotFound => {}
                Err(e) => return Err(rollback_journal(out_dir, &dir_fd, journal, Error::Io(format!("{}: {e}", final_path.display())))),
            }
        }

        #[cfg(test)]
        if let Some(FailPublishAt::AfterBackupBeforePublish(target)) = fail_at
            && s.final_name == target
        {
            let cause = Error::Io(format!("injected failure after backup before publish of {}", s.final_name));
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }

        if let Err(e) = rename_excl_names(&dir_fd, &s.tmp_name, &s.final_name) {
            let cause = if !overwrite && e.kind() == ErrorKind::AlreadyExists {
                already_contains_err(out_dir)
            } else {
                fs::format_replace_io_err(&final_path, e)
            };
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        s.active = false;
        if let Some((bak_name, orig_id)) = backup_entry {
            backups_to_unlink.push((bak_name.clone(), orig_id));
            journal.pop();
            journal.push(ShardMoveState::Published {
                final_name: s.final_name.clone(),
                tmp_name: s.tmp_name.clone(),
                committed_id: s.file_id,
                backup: Some((bak_name, orig_id)),
            });
        } else {
            journal.push(ShardMoveState::Published {
                final_name: s.final_name.clone(),
                tmp_name: s.tmp_name.clone(),
                committed_id: s.file_id,
                backup: None,
            });
        }
    }

    if let Err(cause) = sync_dir_best_effort(out_dir, &dir_fd) {
        return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
    }

    // Commit barrier: for N >= 2 publish index LAST (journaled through final dir sync);
    // for N == 1 shard 1 + sync_dir IS the barrier.
    if let Some(idx) = staged_index.as_mut() {
        let staged_idx_check = {
            #[cfg(test)]
            if matches!(fail_at, Some(FailPublishAt::StagedIndexMetadataEio)) {
                Err(Error::Io("injected metadata EIO on staged index".into()))
            } else {
                verify_regular_and_id(&idx.tmp_path, idx.file_id)
            }
            #[cfg(not(test))]
            {
                verify_regular_and_id(&idx.tmp_path, idx.file_id)
            }
        };
        match staged_idx_check {
            Ok(true) => {}
            Ok(false) => {
                idx.active = false;
                let cause = Error::Io(format!(
                    "safetensors write: staged index \"{}\" was replaced before commit",
                    idx.tmp_path.display()
                ));
                return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
            }
            Err(cause) => {
                return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
            }
        }
        if let Err(cause) = check_prior_index_state(out_dir, existing_owned, false) {
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        let idx_path = out_dir.join(&idx.final_name);
        let mut idx_backup: Option<(String, fs::FileId)> = None;
        if overwrite && let Some((_, orig_id)) = existing_owned.get(INDEX_FILE) {
            let bak_name = next_bak_name(INDEX_FILE);
            if let Err(e) = rename_excl_names(&dir_fd, &idx.final_name, &bak_name) {
                return Err(rollback_journal(out_dir, &dir_fd, journal, fs::format_replace_io_err(&idx_path, e)));
            }
            journal.push(ShardMoveState::BackedUpOnly {
                final_name: INDEX_FILE.to_string(),
                bak_name: bak_name.clone(),
                orig_id: *orig_id,
            });
            idx_backup = Some((bak_name, *orig_id));
        }
        if let Err(e) = rename_excl_names(&dir_fd, &idx.tmp_name, &idx.final_name) {
            let cause = if !overwrite && e.kind() == ErrorKind::AlreadyExists {
                already_contains_err(out_dir)
            } else {
                fs::format_replace_io_err(&idx_path, e)
            };
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        idx.active = false;
        if idx_backup.is_some() {
            journal.pop();
        }
        journal.push(ShardMoveState::Published {
            final_name: idx.final_name.clone(),
            tmp_name: idx.tmp_name.clone(),
            committed_id: idx.file_id,
            backup: idx_backup.clone(),
        });
        let idx_sync = {
            #[cfg(test)]
            if matches!(fail_at, Some(FailPublishAt::IndexDirSyncEio)) {
                Err(Error::Io("injected EIO on index dir sync".into()))
            } else {
                sync_dir_best_effort(out_dir, &dir_fd)
            }
            #[cfg(not(test))]
            {
                sync_dir_best_effort(out_dir, &dir_fd)
            }
        };
        if let Err(cause) = idx_sync {
            return Err(rollback_journal(out_dir, &dir_fd, journal, cause));
        }
        if let Some(bak) = idx_backup {
            backups_to_unlink.push(bak);
        }
    }

    // ---- Post-barrier cleanup (ONLY after commit barrier has succeeded) ----
    let mut unlinked_names: HashSet<String> = HashSet::new();

    // Unlink backup files for already-committed targets whose identity still matches orig_id.
    for (bak_name, orig_id) in backups_to_unlink {
        if verify_regular_and_id(&out_dir.join(&bak_name), orig_id).unwrap_or(false) {
            let _ = unlink_name(&dir_fd, &bak_name);
        }
    }

    // For N == 1 overwriting a sharded directory (e.g. 3 -> 1): confirm prior index is absent OR
    // unlink + sync_dir BEFORE touching any stale shards.
    if staged_index.is_none() {
        remove_stale_index_before_shards(
            out_dir,
            &dir_fd,
            existing_owned,
            &mut unlinked_names,
            #[cfg(test)]
            fail_at,
        )?;
    }

    // Unlink stale owned artifacts not in the newly committed set, strictly verifying FileId.
    for (name, (path, orig_id)) in existing_owned {
        if planned_targets.contains(name)
            || unlinked_names.contains(name)
            || !is_owned_model_artifact(name)
        {
            continue;
        }
        if verify_regular_and_id(path, *orig_id).unwrap_or(false) {
            let _ = unlink_name(&dir_fd, name);
        }
    }

    sync_dir_best_effort(out_dir, &dir_fd)?;
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(super) fn run_publish_fault_tests() {
    use super::{MIN_SHARD_BYTES, RawTensorSpec, ShardedSafetensorsWriter, ShardedWriteOptions};

    let spec2 = || {
        vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ]
    };
    let write_2 = |d: &Path, a: u8, b: u8| {
        let mut w = ShardedSafetensorsWriter::create(
            d,
            spec2(),
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("x", &vec![a; 700_000]).unwrap();
        w.write_tensor("y", &vec![b; 700_000]).unwrap();
        w.finish().unwrap();
    };
    let sorted_names = |d: &Path| -> Vec<String> {
        let mut n: Vec<String> = std::fs::read_dir(d)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        n.sort();
        n
    };

    // 1. Metadata EIO on staged index AND index dir-sync EIO on 2 -> 2 overwrite:
    //    both MUST roll back shards 1..2 (and index) to gen A with zero .tmp/.bak residue!
    for (tag, hook) in [
        ("idx_meta_eio", FailPublishAt::StagedIndexMetadataEio),
        ("idx_sync_eio", FailPublishAt::IndexDirSyncEio),
    ] {
        let d = crate::tmp_path::TmpPath::dir("rmx_st_pub", tag);
        write_2(&d, 0x11, 0x22);
        let s1 = std::fs::read(d.join("model-00001-of-00002.safetensors")).unwrap();
        let s2 = std::fs::read(d.join("model-00002-of-00002.safetensors")).unwrap();
        let idx = std::fs::read(d.join(INDEX_FILE)).unwrap();

        let mut w = ShardedSafetensorsWriter::create(
            &*d,
            spec2(),
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite: true, ..Default::default() },
        )
        .unwrap();
        w.set_fail_publish_at(hook);
        w.write_tensor("x", &vec![0xaa; 700_000]).unwrap();
        w.write_tensor("y", &vec![0xbb; 700_000]).unwrap();
        assert!(matches!(w.finish(), Err(Error::Io(_))), "{tag}: expected Io error");
        assert_eq!(std::fs::read(d.join("model-00001-of-00002.safetensors")).unwrap(), s1);
        assert_eq!(std::fs::read(d.join("model-00002-of-00002.safetensors")).unwrap(), s2);
        assert_eq!(std::fs::read(d.join(INDEX_FILE)).unwrap(), idx);
        assert_eq!(
            sorted_names(&d),
            vec![
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
            "{tag}: zero .tmp or .bak residue allowed"
        );
    }

    // 2. 3 -> 1 overwrite: injected stale-index unlink EIO AND late stale-index replacement
    //    MUST preserve the surviving index and ALL 3 referenced shards and return Err(Io)!
    for (tag, hook) in [
        ("stale_idx_unlink_eio", FailPublishAt::StaleIndexUnlinkEio),
        ("stale_idx_late_replace", FailPublishAt::LateReplaceStaleIndex),
    ] {
        let d = crate::tmp_path::TmpPath::dir("rmx_st_pub", tag);
        let specs3 = vec![
            RawTensorSpec { name: "a".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "b".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "c".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w3 = ShardedSafetensorsWriter::create(
            &*d,
            specs3,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, ..Default::default() },
        )
        .unwrap();
        w3.write_tensor("a", &vec![1u8; 700_000]).unwrap();
        w3.write_tensor("b", &vec![2u8; 700_000]).unwrap();
        w3.write_tensor("c", &vec![3u8; 700_000]).unwrap();
        w3.finish().unwrap();
        let orig_shards: Vec<Vec<u8>> = (1..=3)
            .map(|i| std::fs::read(d.join(format!("model-{i:05}-of-00003.safetensors"))).unwrap())
            .collect();
        let orig_idx = std::fs::read(d.join(INDEX_FILE)).unwrap();

        let mut w1 = ShardedSafetensorsWriter::create(
            &*d,
            vec![RawTensorSpec { name: "single".into(), dtype: "U8".into(), shape: vec![8] }],
            ShardedWriteOptions { overwrite: true, ..Default::default() },
        )
        .unwrap();
        w1.set_fail_publish_at(hook);
        w1.write_tensor("single", &[0x77; 8]).unwrap();
        assert!(matches!(w1.finish(), Err(Error::Io(_))), "{tag}: expected post-publication Io error");
        assert!(d.join(INDEX_FILE).exists(), "{tag}: surviving index must remain intact");
        if matches!(hook, FailPublishAt::StaleIndexUnlinkEio) {
            assert_eq!(std::fs::read(d.join(INDEX_FILE)).unwrap(), orig_idx);
        }
        for (i, want) in orig_shards.iter().enumerate() {
            let p = d.join(format!("model-{:05}-of-00003.safetensors", i + 1));
            assert_eq!(std::fs::read(&p).unwrap(), *want, "{tag}: referenced shard {} must survive", i + 1);
        }
    }
}
