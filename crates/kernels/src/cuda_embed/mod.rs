//! Build-time CUDA artifacts. The manifest is empty on targets without CUDA fatbins.

include!(concat!(env!("OUT_DIR"), "/cuda_embedded.rs"));

#[cfg(test)]
mod build_support;
#[cfg(test)]
pub(crate) use build_support::DEFAULT_ARCHS;
#[cfg(test)]
mod tests;
