#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated PLE store integration suite.

#[global_allocator]
static ALLOCATOR: metal::test_alloc::TestAllocator = metal::test_alloc::TestAllocator;

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod core;
mod ple_boundaries;
mod rework;
mod scatter_prefetch;
mod scatter_rework;
mod table_ring;
