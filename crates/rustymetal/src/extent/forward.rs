//! Re-export of open-extent overlay forward & `0..L_start` prefix-cache split from
//! [`crate::nn::extent_forward`].

pub use crate::nn::extent_forward::{
    LayerImatrixTap, LayerRouteCapture, OpenLayerParams, PrefixCacheState, PrefixResumeState,
    check_gemma4_yoco_boundary, check_gemma4_yoco_prefix_cache, forward_prefix_state_until,
    forward_prefix_until, forward_with_extent_overlay, forward_with_extent_overlay_prefix,
    gemma4_yoco_required_donors,
};
