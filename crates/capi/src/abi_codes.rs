//! Private C ABI wire discriminants for `rx_device_t` and `rx_dtype_t`.
//!
//! Numeric values are pinned to `crates/capi/include/rustymetal.h`.

pub(crate) const DEVICE_GPU: i32 = 0;
pub(crate) const DEVICE_CPU: i32 = 1;

pub(crate) const DTYPE_F32: i32 = 0;
pub(crate) const DTYPE_F16: i32 = 1;
pub(crate) const DTYPE_BF16: i32 = 2;
pub(crate) const DTYPE_U32: i32 = 3;
