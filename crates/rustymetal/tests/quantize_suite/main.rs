#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated GGUF quantiser and imatrix collection suite.

#[global_allocator]
static ALLOCATOR: metal::test_alloc::TestAllocator = metal::test_alloc::TestAllocator;

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod ext;
mod gguf_quantize;
mod hf_stream;
mod input_boundaries;
mod nvfp4;
mod tq;
mod imatrix_collect;
mod iq1_iq2;
mod overrides;
mod q2_iq4;
#[cfg(target_os = "macos")]
mod slab_alloc_trace;
mod slab_cap;
mod slab_cap_parity;
