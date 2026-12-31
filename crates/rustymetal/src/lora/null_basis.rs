//! Frozen, per-physical-layer bases for residual-input LoRA.

mod basis;
mod headers;
mod targets;

pub use basis::{NullBasisMode, NullBasisSpec};
pub use headers::NullBasisHeaders;
pub use targets::NullBasisPlan;
pub(super) use targets::{fold_tape_bytes, residual_input};
