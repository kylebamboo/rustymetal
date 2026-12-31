//! Build-time CUDA artifacts. The manifest is empty on targets without CUDA fatbins.

include!(concat!(env!("OUT_DIR"), "/cuda_embedded.rs"));

#[cfg(test)]
mod build_support;
#[cfg(test)]
mod tests;
