//! Canonical SHA-256 profile key for Mode-A training auto-probe cache entries
//! (`approved-spec.md` §4.4).

use crate::lora::{EmaMemoryFootprint, RiemannionMemory};
use crate::sha256::Sha256;

/// Profile cache schema version (`1`).
pub const TRAIN_PROFILE_SCHEMA_VERSION: u64 = 1;

/// Domain separation prefix for Mode-A training profile keys.
pub const TRAIN_PROFILE_KEY_DOMAIN: &[u8] = b"rustymetal.train-profile-key.v1";

/// All inputs hashed into `train-<sha256>.json` cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainProfileKeyInputs {
    pub rustymetal_git_sha: String,
    pub trainer: String,
    pub loss_and_ref_policy: String,
    pub gpu_device_signature: String,
    pub model_arch_fingerprint: String,
    pub model_header_sample_sha256: String,
    pub wsp_patch_digest: Option<String>,
    pub offload_mode: String,
    pub map_weight_files: bool,
    pub adapter_and_kernel_flags: String,
    pub max_seq_len: usize,
    /// Optional ordered `(chosen_width, rejected_width)` pair for preference trainers so a
    /// `(1024, 32)` measurement cannot collide with `(1024, 1024)` under joint backward.
    pub dpo_seq_widths: Option<(usize, usize)>,
    pub dynamic_ntk_cap: Option<usize>,
    pub budget_bytes: u64,
    pub pinned_batch: Option<usize>,
    pub accum: usize,
    /// Optional enabled Tail-EMA memory footprint (`None` keeps the exact default T3 key).
    pub ema_footprint: Option<EmaMemoryFootprint>,
    pub riemannion: Option<RiemannionMemory>,
}

impl TrainProfileKeyInputs {
    /// Compute the deterministic 64-lowercase-hex SHA-256 cache key.
    pub fn compute_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update_len_prefixed(TRAIN_PROFILE_KEY_DOMAIN);
        h.update_u64_le(TRAIN_PROFILE_SCHEMA_VERSION);
        for s in [
            self.rustymetal_git_sha.as_str(),
            self.trainer.as_str(),
            self.loss_and_ref_policy.as_str(),
            self.gpu_device_signature.as_str(),
            self.model_arch_fingerprint.as_str(),
            self.model_header_sample_sha256.as_str(),
            self.offload_mode.as_str(),
            self.adapter_and_kernel_flags.as_str(),
        ] {
            h.update_len_prefixed(s.as_bytes());
        }
        match &self.wsp_patch_digest {
            Some(d) => {
                h.update(&[1u8]);
                h.update_len_prefixed(d.as_bytes());
            }
            None => h.update(&[0u8]),
        }
        h.update(&[u8::from(self.map_weight_files)]);
        h.update_u64_le(self.max_seq_len as u64);
        match self.dpo_seq_widths {
            Some((cw, rw)) => {
                h.update(&[1u8]);
                h.update_u64_le(cw as u64);
                h.update_u64_le(rw as u64);
            }
            None => h.update(&[0u8]),
        }
        match self.dynamic_ntk_cap {
            Some(cap) => {
                h.update(&[1u8]);
                h.update_u64_le(cap as u64);
            }
            None => h.update(&[0u8]),
        }
        h.update_u64_le(self.budget_bytes);
        match self.pinned_batch {
            Some(b) => {
                h.update(&[1u8]);
                h.update_u64_le(b as u64);
            }
            None => h.update(&[0u8]),
        }
        h.update_u64_le(self.accum as u64);
        if let Some(ema) = self.ema_footprint {
            h.update_len_prefixed(b"ema_footprint");
            h.update_u64_le(ema.persistent_shadow_bytes);
            h.update_u64_le(ema.update_scratch_bytes);
            h.update_u64_le(ema.save_scratch_bytes);
        }
        if let Some(r) = self.riemannion {
            h.update_len_prefixed(b"riemannion");
            h.update_u64_le(r.master_and_optim_bytes());
            h.update_u64_le(r.staging_and_workspace_bytes);
            h.update_u64_le(r.allocation_padding_bytes(self.ema_footprint.is_some()));
        }
        h.finalize_hex()
    }
}
