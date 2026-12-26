//! Re-export of extent preflight RAM/arena/FD accounting from [`crate::preflight::extent`].

pub use crate::preflight::extent::{
    EXTENT_LOSS_CHUNK_ROWS, ExtentFdAccounting, ExtentMemoryInputs, ExtentTrainingInputs,
    NOFILE_HEADROOM_FDS, check_nofile_budget, estimate_extent_mount_need,
    estimate_extent_training_need, extra_component_pool_count, router_wired_bytes,
    stream4_resident_bytes,
};
