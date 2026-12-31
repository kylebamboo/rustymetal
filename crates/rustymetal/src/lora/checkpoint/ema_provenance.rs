//! Cryptographic prior-export provenance verification and live `(dev, ino)` identity pinning for
//! `<dir>/ema/` (`docs/FP_CONTRACT_LORA_RESUME.md` §2.4).

use super::ema_io::{VERIFY_CHUNK_BYTES, begin_payload_hash, hash_tensor_frame_header};
use super::ema_schema::{EmaCheckpointState, compute_checkpoint_id_for_state};
use super::fs::{
    MAX_JSON_BYTES, hash_file_from_start, io_err, open_safe_regular_file, read_capped_regular_file,
    unsafe_dir,
};
use super::schema::TrainerState;
use crate::json;
use crate::lora::{CONFIG_FILE, EMA_EXPORT_DIR, TRAINER_STATE_FILE, WEIGHTS_FILE};
use crate::safetensors::{MAX_HEADER_BYTES, TensorInfo, parse_header};
use crate::{Error, Result};
use kernels::metal::sys::fs::{FileId, file_id, is_nofollow_err, path_file_id_nofollow};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Verified identity and cryptographic provenance of a live `<dir>/ema/` PEFT pair owned by the
/// prior seeded EMA checkpoint in `dir`.
#[derive(Clone, Debug)]
pub(super) struct VerifiedPriorEmaExport {
    dir_id: FileId,
    weights_id: FileId,
    config_id: FileId,
    prior_state: Box<TrainerState>,
}

/// Result of probing whether an existing `<dir>/ema/` entry was published by a valid prior seeded
/// EMA checkpoint in `dir`.
#[derive(Clone, Debug)]
pub(super) enum PriorEmaExportStatus {
    /// `<dir>/ema` does not exist.
    Absent,
    /// `<dir>/ema/` is a real directory holding strictly the exact PEFT pair cryptographically
    /// proven to match the valid prior seeded EMA checkpoint in `dir` (`updates > 0`,
    /// `checkpoint_id`, `adapter_config_sha256`, and `ema_payload_sha256`), with pinned live
    /// `(dev, ino)` identities for the directory and both PEFT children.
    OwnedByPriorCheckpoint(Box<VerifiedPriorEmaExport>),
    /// `<dir>/ema/` exists as a real directory, but is NOT proven owned by a prior seeded EMA
    /// checkpoint in `dir`. Must be preserved verbatim and never overwritten or retired.
    Unowned,
    /// `<dir>/ema` exists as a symlink or non-directory (fail-closed unsafe target).
    Unsafe,
}

#[derive(Clone, Debug)]
pub(super) struct PriorEmaProbe {
    pub(super) status: PriorEmaExportStatus,
    pub(super) prior_had_seeded_ema: bool,
}

fn read_valid_prior_seeded_state(dir: &Path) -> Option<TrainerState> {
    let state_path = dir.join(TRAINER_STATE_FILE);
    let bytes = read_capped_regular_file(&state_path, MAX_JSON_BYTES).ok()?;
    let parsed = json::parse_bytes(&bytes).ok()?;
    let state = TrainerState::from_json(&parsed).ok()?;
    let ema = state.ema.as_ref()?;
    if ema.updates == 0 {
        return None;
    }
    if compute_checkpoint_id_for_state(&state) != state.checkpoint_id {
        return None;
    }
    Some(state)
}

pub(super) fn dir_contains_strict_peft_pair_with_allowed(
    ema_dir: &Path,
    allowed_partials: &[&Path],
) -> Result<bool> {
    let mut saw_weights = false;
    let mut saw_config = false;
    for entry in std::fs::read_dir(ema_dir).map_err(|e| io_err(ema_dir, e))? {
        let entry = entry.map_err(|e| io_err(ema_dir, e))?;
        let fname = entry.file_name();
        let p = entry.path();
        let emd = std::fs::symlink_metadata(&p).map_err(|e| io_err(&p, e))?;
        if emd.file_type().is_symlink() || !emd.is_file() {
            return Ok(false);
        }
        match fname.to_str() {
            Some(WEIGHTS_FILE) => saw_weights = true,
            Some(CONFIG_FILE) => saw_config = true,
            _ => {
                let allowed = allowed_partials
                    .iter()
                    .any(|ap| ap.file_name().is_some_and(|af| af == fname));
                if !allowed {
                    return Ok(false);
                }
            }
        }
    }
    Ok(saw_weights && saw_config)
}

pub(super) fn dir_contains_strict_peft_pair(ema_dir: &Path) -> Result<bool> {
    dir_contains_strict_peft_pair_with_allowed(ema_dir, &[])
}

fn stream_tensor_into_hash(
    file: &mut File,
    data_start: usize,
    info: &TensorInfo,
    h: &mut crate::sha256::Sha256,
    buf: &mut [u8],
) -> Option<()> {
    let start = data_start.checked_add(info.begin)?;
    file.seek(SeekFrom::Start(u64::try_from(start).ok()?)).ok()?;
    let mut rem = info.end.checked_sub(info.begin)?;
    while rem > 0 {
        let take = rem.min(buf.len());
        file.read_exact(&mut buf[..take]).ok()?;
        h.update(&buf[..take]);
        rem -= take;
    }
    Some(())
}

/// Stream-verify that an opened `<dir>/ema/adapter_model.safetensors` encodes the exact F32 shadow
/// payload committed to by `prior.ema.ema_payload_sha256` (zero mmap, 64 KiB chunks).
fn verify_peft_weights_file_match_prior_ema(
    file: &mut File,
    prior: &TrainerState,
    prior_ema: &EmaCheckpointState,
) -> bool {
    let Ok(meta) = file.metadata() else {
        return false;
    };
    let Ok(total_len) = usize::try_from(meta.len()) else {
        return false;
    };
    let mut n8 = [0u8; 8];
    if file.seek(SeekFrom::Start(0)).is_err() || file.read_exact(&mut n8).is_err() {
        return false;
    }
    let Ok(header_len) = usize::try_from(u64::from_le_bytes(n8)) else {
        return false;
    };
    if header_len > MAX_HEADER_BYTES {
        return false;
    }
    let Some(data_start) = 8usize.checked_add(header_len).filter(|&e| e <= total_len) else {
        return false;
    };
    let mut head_buf = vec![0u8; data_start];
    head_buf[..8].copy_from_slice(&n8);
    if file.read_exact(&mut head_buf[8..]).is_err() {
        return false;
    }
    let Ok((parsed_start, tensors, _)) = parse_header(&head_buf, total_len) else {
        return false;
    };
    if parsed_start != data_start {
        return false;
    }
    let mut by_name: HashMap<&str, &TensorInfo> = HashMap::with_capacity(tensors.len());
    let mut max_end = 0usize;
    for t in &tensors {
        if by_name.insert(t.name.as_str(), t).is_some() {
            return false;
        }
        max_end = max_end.max(t.end);
    }
    if data_start.checked_add(max_end) != Some(total_len) {
        return false;
    }

    let mut h = begin_payload_hash(prior.params.len());
    let mut buf = vec![0u8; VERIFY_CHUNK_BYTES];
    let mut expected_tensors = 0usize;
    for p in &prior.params {
        let Some(elems) = p.shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d)) else {
            return false;
        };
        let Some(byte_len) = elems.checked_mul(4) else {
            return false;
        };
        hash_tensor_frame_header(&mut h, &p.name, &p.shape, byte_len);
        if prior.peft_experts && p.name.contains(".mlp.switch_mlp.") {
            let Some(&num_experts) = p.shape.first() else {
                return false;
            };
            let slice_shape = &p.shape[1..];
            let Some(slice_bytes) = slice_shape
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .and_then(|n| n.checked_mul(4))
            else {
                return false;
            };
            for e in 0..num_experts {
                let exp_name = p
                    .name
                    .replacen(".mlp.switch_mlp.", &format!(".mlp.experts.{e}."), 1);
                let Some(&info) = by_name.get(exp_name.as_str()) else {
                    return false;
                };
                if info.dtype != "F32"
                    || info.shape != slice_shape
                    || info.end.checked_sub(info.begin) != Some(slice_bytes)
                {
                    return false;
                }
                if stream_tensor_into_hash(file, data_start, info, &mut h, &mut buf).is_none() {
                    return false;
                }
                expected_tensors += 1;
            }
        } else {
            let Some(&info) = by_name.get(p.name.as_str()) else {
                return false;
            };
            if info.dtype != "F32"
                || info.shape != p.shape
                || info.end.checked_sub(info.begin) != Some(byte_len)
            {
                return false;
            }
            if stream_tensor_into_hash(file, data_start, info, &mut h, &mut buf).is_none() {
                return false;
            }
            expected_tensors += 1;
        }
    }
    if tensors.len() != expected_tensors {
        return false;
    }
    h.finalize_hex() == prior_ema.ema_payload_sha256
}

impl VerifiedPriorEmaExport {
    /// Revalidate that `<dir>/ema/` still has the exact pinned `(dev, ino)` directory and child
    /// identities, holds only the two live PEFT files plus any `allowed_partials` created by this
    /// writer, and still matches the prior checkpoint's `adapter_config_sha256` and
    /// `ema_payload_sha256` (catching both swaps and in-place rewrites).
    pub(super) fn verify_unchanged(&self, dir: &Path, allowed_partials: &[&Path]) -> Result<()> {
        let ema_dir = dir.join(EMA_EXPORT_DIR);
        let changed = || {
            Error::InvalidArgument(format!(
                "lora checkpoint: REFUSED: live EMA export directory '{}' changed pre-commit; unchanged",
                ema_dir.display()
            ))
        };
        let md = match std::fs::symlink_metadata(&ema_dir) {
            Ok(md) => md,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(changed()),
            Err(e) => return Err(io_err(&ema_dir, e)),
        };
        if md.file_type().is_symlink() || !md.is_dir() {
            return Err(unsafe_dir(&ema_dir));
        }
        let cur_dir_id = path_file_id_nofollow(&ema_dir).map_err(|e| {
            if is_nofollow_err(&e) { unsafe_dir(&ema_dir) } else { io_err(&ema_dir, e) }
        })?;
        if cur_dir_id != self.dir_id {
            return Err(changed());
        }
        if !dir_contains_strict_peft_pair_with_allowed(&ema_dir, allowed_partials)? {
            return Err(changed());
        }

        let cfg_path = ema_dir.join(CONFIG_FILE);
        let mut cfg_file = open_safe_regular_file(&cfg_path).map_err(|_| changed())?;
        let open_cfg_id = file_id(&cfg_file).map_err(|e| io_err(&cfg_path, e))?;
        let path_cfg_id = path_file_id_nofollow(&cfg_path).map_err(|_| changed())?;
        if open_cfg_id != self.config_id || path_cfg_id != self.config_id {
            return Err(changed());
        }
        let cfg_sha = hash_file_from_start(&mut cfg_file, &cfg_path)?;
        if cfg_sha != self.prior_state.adapter_config_sha256 {
            return Err(changed());
        }

        let Some(ref prior_ema) = self.prior_state.ema else {
            return Err(changed());
        };
        let weights_path = ema_dir.join(WEIGHTS_FILE);
        let mut weights_file = open_safe_regular_file(&weights_path).map_err(|_| changed())?;
        let open_w_id = file_id(&weights_file).map_err(|e| io_err(&weights_path, e))?;
        let path_w_id = path_file_id_nofollow(&weights_path).map_err(|_| changed())?;
        if open_w_id != self.weights_id || path_w_id != self.weights_id {
            return Err(changed());
        }
        if !verify_peft_weights_file_match_prior_ema(&mut weights_file, &self.prior_state, prior_ema) {
            return Err(changed());
        }
        if path_file_id_nofollow(&weights_path).ok() != Some(self.weights_id)
            || path_file_id_nofollow(&cfg_path).ok() != Some(self.config_id)
            || path_file_id_nofollow(&ema_dir).ok() != Some(self.dir_id)
        {
            return Err(changed());
        }
        Ok(())
    }
}

/// Probe `<dir>/ema/` provenance against any valid prior seeded EMA checkpoint in `dir`,
/// pinning the live `(dev, ino)` identities of the verified directory and both PEFT children.
pub(super) fn probe_prior_ema_export_status(dir: &Path) -> Result<PriorEmaProbe> {
    let prior_seeded = read_valid_prior_seeded_state(dir);
    let prior_had_seeded_ema = prior_seeded.is_some();
    let ema_dir = dir.join(EMA_EXPORT_DIR);
    match std::fs::symlink_metadata(&ema_dir) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(PriorEmaProbe {
            status: PriorEmaExportStatus::Absent,
            prior_had_seeded_ema,
        }),
        Err(e) => Err(io_err(&ema_dir, e)),
        Ok(md) => {
            if md.file_type().is_symlink() || !md.is_dir() {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unsafe,
                    prior_had_seeded_ema,
                });
            }
            let Some(prior) = prior_seeded else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema: false,
                });
            };
            let Some(ref prior_ema) = prior.ema else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema: false,
                });
            };
            let dir_id = match path_file_id_nofollow(&ema_dir) {
                Ok(id) => id,
                Err(e) if is_nofollow_err(&e) => {
                    return Ok(PriorEmaProbe {
                        status: PriorEmaExportStatus::Unsafe,
                        prior_had_seeded_ema,
                    });
                }
                Err(e) => return Err(io_err(&ema_dir, e)),
            };
            if !dir_contains_strict_peft_pair(&ema_dir)? {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            }
            let cfg_path = ema_dir.join(CONFIG_FILE);
            let Ok(mut cfg_file) = open_safe_regular_file(&cfg_path) else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            };
            let Ok(config_id) = file_id(&cfg_file) else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            };
            if path_file_id_nofollow(&cfg_path).ok() != Some(config_id)
                || !hash_file_from_start(&mut cfg_file, &cfg_path)
                    .is_ok_and(|sha| sha == prior.adapter_config_sha256)
            {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            }
            let weights_path = ema_dir.join(WEIGHTS_FILE);
            let Ok(mut weights_file) = open_safe_regular_file(&weights_path) else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            };
            let Ok(weights_id) = file_id(&weights_file) else {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            };
            if path_file_id_nofollow(&weights_path).ok() != Some(weights_id)
                || !verify_peft_weights_file_match_prior_ema(&mut weights_file, &prior, prior_ema)
                || path_file_id_nofollow(&weights_path).ok() != Some(weights_id)
                || path_file_id_nofollow(&cfg_path).ok() != Some(config_id)
                || path_file_id_nofollow(&ema_dir).ok() != Some(dir_id)
            {
                return Ok(PriorEmaProbe {
                    status: PriorEmaExportStatus::Unowned,
                    prior_had_seeded_ema,
                });
            }
            Ok(PriorEmaProbe {
                status: PriorEmaExportStatus::OwnedByPriorCheckpoint(Box::new(
                    VerifiedPriorEmaExport {
                        dir_id,
                        weights_id,
                        config_id,
                        prior_state: Box::new(prior),
                    },
                )),
                prior_had_seeded_ema,
            })
        }
    }
}
