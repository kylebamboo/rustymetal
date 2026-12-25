//! A target-conditioned draft decoder with no private vocabulary weights.

mod model;
pub mod train;
mod verify;

pub(crate) use model::hidden_rows;
pub use model::{DRAFT_HEAD_ARCH, SidecarDraftHead};
pub use verify::{SidecarState, generate};
