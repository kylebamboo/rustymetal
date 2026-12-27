//! Re-export of open-extent overlay forward & `0..L_start` prefix-cache split from
//! [`crate::nn::extent_forward`].

pub use crate::nn::extent_forward::{
    LayerImatrixTap, LayerRouteCapture, OpenLayerParams, check_gemma4_yoco_boundary,
    forward_prefix_until, forward_with_extent_overlay,
};
