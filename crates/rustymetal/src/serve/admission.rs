//! Header-only memory ledger for an all-resident NemoChonk server.

use crate::gguf::{Gguf, GgufLoadOptions, Value};
use crate::kvcache::KvQuant;
use crate::preflight::autotune::ModelByteInventory;
use crate::{Device, Error, Result};
use std::fmt;
use std::path::Path;

/// Memory needed for the trunk, inline MTP when enabled, and contiguous cache slots.
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkAdmission {
    pub weights: u64,
    pub kv_per_slot: u64,
    pub workspace: u64,
}

impl NemoChonkAdmission {
    /// Estimate memory from the GGUF directory without loading weight payloads.
    pub fn from_path(
        path: &Path, device: Device, cfg: &super::ServeConfig, load: GgufLoadOptions,
    ) -> Result<Option<Self>> {
        if !path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
            return Ok(None);
        }
        let header = Gguf::open_external_header(path)?;
        if header.get("general.architecture").and_then(Value::as_str) != Some("nemochonk") {
            return Ok(None);
        }
        let inventory = ModelByteInventory::from_path(path)?;
        let has_mtp = !load.skip_mtp && inventory.mtp_region.is_some();
        let weights = if has_mtp {
            inventory.resident_weight_bytes
        } else {
            inventory.resident_weight_bytes.saturating_sub(inventory.mtp_region.as_ref().map_or(0, |m| m.resident_bytes()))
        };
        let mut kv = cfg.kv_config;
        if cfg.paged_kv || kv.window.is_some() || kv.quant.is_some_and(|q| q != KvQuant::Auto) {
            return Err(Error::Unsupported("NemoChonk admission requires contiguous, unquantized KV".into()));
        }
        kv.quant = None;
        kv.prefill_chunk = kv.prefill_chunk.or(Some(cfg.prefill_chunk));
        let prompt = cfg.prefill_chunk.min(cfg.ctx_size);
        let est = header.nemochonk_kv_estimate(device, prompt, cfg.ctx_size, &kv, has_mtp, load.f32_residual)?;
        Ok(Some(Self {
            weights, kv_per_slot: est.bytes as u64,
            workspace: est.peak_bytes.saturating_sub(est.bytes) as u64,
        }))
    }

    pub fn runtime_bytes(self, slots: usize) -> u64 {
        self.kv_per_slot.saturating_mul(slots as u64).saturating_add(self.workspace)
    }

    pub fn check(self, slots: usize, limit: u64) -> Result<()> {
        let planned = self.weights.saturating_add(self.runtime_bytes(slots));
        if planned > limit {
            return Err(Error::InvalidArgument(format!(
                "{} exceeds admission budget {:.2} GiB", self.ledger(slots), limit as f64 / (1u64 << 30) as f64,
            )));
        }
        Ok(())
    }

    pub fn ledger(self, slots: usize) -> impl fmt::Display {
        let gib = |bytes| bytes as f64 / (1u64 << 30) as f64;
        let kv = self.kv_per_slot.saturating_mul(slots as u64);
        format!(
            "NemoChonk planned {:.2} GiB (weights {:.2} + raw KV and recurrent state {:.2} + workspace {:.2} GiB)",
            gib(self.weights.saturating_add(self.runtime_bytes(slots))), gib(self.weights), gib(kv), gib(self.workspace),
        )
    }
}
