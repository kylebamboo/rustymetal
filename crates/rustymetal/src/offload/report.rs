//! `RX_STATS=1` offload telemetry formatting (`docs/FP_CONTRACT_SSD_OFFLOAD.md` §6.4).

#![deny(unsafe_code)]

use super::OffloadRung;

/// Snapshot of a loaded model's resolved offload plan for `RX_STATS=1` telemetry and auto-MTP gating.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OffloadReport {
    pub rung: OffloadRung,
    pub budget_mib: u64,
    pub resident_moe_layers: usize,
    pub total_moe_layers: usize,
    pub moe_cache_mib: u64,
    pub engram_cache_mib: u64,
}

impl OffloadReport {
    /// Number of MoE layers currently streamed from NVMe SSD.
    pub const fn offloaded_moe_layers(&self) -> usize {
        self.total_moe_layers.saturating_sub(self.resident_moe_layers)
    }

    /// Format the pinned `RX_STATS=1` plan telemetry line verbatim.
    pub fn format_stats_line(&self) -> String {
        format!(
            "offload: plan {} budget_mib {} resident_moe_layers {}/{} moe_cache_mib {} engram_cache_mib {}",
            self.rung,
            self.budget_mib,
            self.resident_moe_layers,
            self.total_moe_layers,
            self.moe_cache_mib,
            self.engram_cache_mib,
        )
    }

    /// Emit [`Self::format_stats_line`] to stderr when `RX_STATS` is set in the environment.
    pub fn emit_if_rx_stats(&self) {
        if std::env::var("RX_STATS").is_ok() {
            eprintln!("{}", self.format_stats_line());
        }
    }
}
