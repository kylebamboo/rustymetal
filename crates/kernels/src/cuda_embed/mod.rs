//! Build-time CUDA artifacts. The manifest is empty on targets without CUDA fatbins.

include!(concat!(env!("OUT_DIR"), "/cuda_embedded.rs"));
include!(concat!(env!("OUT_DIR"), "/cuda_fast_embedded.rs"));
include!(concat!(env!("OUT_DIR"), "/cuda_fast_sources.rs"));

#[doc(hidden)]
pub mod build_support;
pub(crate) mod digest;
pub mod fast_manifest;

#[cfg(test)]
pub(crate) use build_support::DEFAULT_ARCHS;
#[cfg(test)]
mod tests;
