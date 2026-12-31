//! Detached PRIME rewards for GS-CISPO.

mod admission;
mod budget;
mod score;

pub use admission::PrmInput;
pub use budget::PrmBudget;
pub use score::{FrozenPrm, score_triplet_for_verification, visit_triplet_for_verification};

use crate::Error;

pub const DEFAULT_PRM_BETA: f32 = 0.1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimeError {
    AdapterDirectory,
    InvalidBeta,
    OutcomeProvider,
    Provenance,
    BaseIdentity,
    Contents,
    SplitGguf,
    OutputAlias,
    SequenceBank,
    Memory,
    ResumeAdapter,
    ResumeEnable,
    ResumeIdentity,
    NonFinite,
}

impl PrimeError {
    pub const fn suffix(self) -> &'static str {
        match self {
            Self::AdapterDirectory => "--prm-adapter expects a PEFT adapter directory",
            Self::InvalidBeta => "--prm-beta must be a positive normal finite F32",
            Self::OutcomeProvider => "--prm-adapter requires an outcome reward provider",
            Self::Provenance => "--prm-adapter requires trainer_state.json provenance",
            Self::BaseIdentity => {
                "PRM adapter provenance does not match the base model or tokenizer"
            }
            Self::Contents => "PRM adapter contents do not match its provenance",
            Self::SplitGguf => "PRM scoring does not support split GGUF models",
            Self::OutputAlias => "--prm-adapter aliases a training output",
            Self::SequenceBank => crate::lora::INVALID_SEQUENCE_BANK,
            Self::Memory => "PRM scoring exceeds the available memory budget",
            Self::ResumeAdapter => "PRIME --resume requires --prm-adapter <dir>",
            Self::ResumeEnable => {
                "--prm-adapter cannot be enabled when resuming a checkpoint saved without PRIME"
            }
            Self::ResumeIdentity => "reward model identity does not match the checkpoint",
            Self::NonFinite => "non-finite token score or reward",
        }
    }
}

impl From<PrimeError> for Error {
    fn from(error: PrimeError) -> Self {
        Self::InvalidArgument(error.suffix().into())
    }
}
