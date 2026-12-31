//! Reference requirements shared by CLI admission, scoring and trainer updates.

use super::PreferenceLossKind;
use crate::{Error, Result};

pub(super) const VFDPO_CACHE_REQUIRED: &str = "VfDPO requires a detached base reference cache";

#[derive(PartialEq, Eq)]
enum RefAnchorPolicy {
    ReferenceFree,
    OptionalBaseOrAttached,
    RequiredDetachedBaseCache,
}

impl PreferenceLossKind {
    fn ref_policy(self) -> RefAnchorPolicy {
        match self {
            Self::Dpo | Self::ApoDown | Self::Cdpo => RefAnchorPolicy::OptionalBaseOrAttached,
            Self::Vfdpo => RefAnchorPolicy::RequiredDetachedBaseCache,
            Self::Simpo | Self::Orpo | Self::TokenWeighted => RefAnchorPolicy::ReferenceFree,
        }
    }

    pub fn uses_reference_nlls(self) -> bool {
        self.ref_policy() != RefAnchorPolicy::ReferenceFree
    }

    pub fn requires_ref_cache(self) -> bool {
        self.ref_policy() == RefAnchorPolicy::RequiredDetachedBaseCache
    }

    pub fn supports_attached_init_ref(self) -> bool {
        self.ref_policy() == RefAnchorPolicy::OptionalBaseOrAttached
    }
}

pub(super) fn check_init_adapter_anchor(
    loss: PreferenceLossKind,
    has_init: bool,
    from_init: bool,
    allow_base: bool,
) -> Result<()> {
    let error = |suffix: &str| Error::InvalidArgument(format!("dpo-train: {suffix}"));
    if loss.requires_ref_cache() && from_init {
        return Err(error("VfDPO requires a detached base reference"));
    }
    if allow_base && from_init {
        return Err(error(
            "--allow-base-ref and --ref-from-init-adapter are mutually exclusive",
        ));
    }
    if allow_base
        && !has_init
        && matches!(
            loss,
            PreferenceLossKind::ApoDown | PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo
        )
    {
        return Err(error("--allow-base-ref requires --init-adapter <dir>"));
    }
    if allow_base && (!loss.uses_reference_nlls() || !has_init) {
        return Err(error(
            "--allow-base-ref requires --loss dpo and --init-adapter <dir>",
        ));
    }
    if has_init && loss.uses_reference_nlls() && !from_init && !allow_base {
        if loss.requires_ref_cache() {
            return Err(error(
                "--init-adapter with --loss vfdpo requires --allow-base-ref",
            ));
        }
        return Err(error(&format!(
            "--init-adapter with --loss {} requires --ref-from-init-adapter (recommended for SFT->DPO) or explicit --allow-base-ref",
            loss.as_str(),
        )));
    }
    Ok(())
}
