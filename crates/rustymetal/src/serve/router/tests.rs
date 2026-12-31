use super::{INSUFFICIENT_BUDGET_PREFIX, map_admission_error};
use crate::moe_store::MoeStoreError;
use crate::offload::OffloadPlanError;

#[test]
fn admission_budget_errors_preserve_diagnostics_and_map_to_507() {
    let double_buffer = OffloadPlanError::BudgetTooSmallForDoubleBuffer { required: 512, budget: 256 };
    let pinned = MoeStoreError::PinnedLayersExceedBudget { pinned_bytes: 128, budget_bytes: 64 };
    let pool = MoeStoreError::InsufficientPoolBudget { required_min_bytes: 96, budget_bytes: 32 };
    for (display, error, expected) in [
        (
            double_buffer.to_string(),
            double_buffer.into(),
            "offload: insufficient memory budget for SequentialLayerDoubleBuffer (required=512, budget=256)",
        ),
        (
            pinned.to_string(),
            pinned.into(),
            "offload: insufficient memory budget for HybridMoePool (pinned_bytes=128, budget_bytes=64)",
        ),
        (
            pool.to_string(),
            pool.into(),
            "offload: insufficient memory budget for HybridMoePool (required_min_bytes=96, budget_bytes=32)",
        ),
    ] {
        assert!(display.contains(INSUFFICIENT_BUDGET_PREFIX));
        assert_eq!(display, expected);
        assert_eq!(
            map_admission_error("test", error),
            (507, "insufficient_memory", format!("model \"test\": unsupported: {expected}")),
        );
    }
}

#[test]
fn unrelated_admission_error_maps_to_400() {
    let error = OffloadPlanError::InvalidLayerGeometry { max_layer_bytes: 0 };
    assert_eq!(
        map_admission_error("test", error.into()),
        (400, "invalid_request_error", "estimate model \"test\": invalid argument: offload: invalid layer geometry (max_layer_bytes=0)".into()),
    );
}
