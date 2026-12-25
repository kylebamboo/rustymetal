//! REAP calibration interface for architecture-specific routed experts.

pub(crate) use crate::prune::reap_collect::{enter_block, is_active};
use crate::{Array, Result};

pub(crate) fn record(idx: &Array, weights: &Array, expert_outputs: &Array, combined: &Array) -> Result<()> {
    crate::prune::reap_collect::tap_direct_moe(idx, weights, expert_outputs, None, combined)
}
