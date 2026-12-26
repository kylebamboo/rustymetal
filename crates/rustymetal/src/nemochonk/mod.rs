//! NemoChonk (`general.architecture = "nemochonk"`; Mistral 5 Nano 95B-A7B & Flash 422B-A24B)
//! decoder:
//! - Header-driven per-block schedule (`40` trunk blocks Nano / `52` Flash)
//! - Flattened `GDP-3` (`T_eff = 3*T` on `Prim::GatedDeltaRule`) with `conv=4` + SiLU, L2 norm,
//!   gated group norm (`num_groups == num_heads`), and bitwise pad-token invariance
//! - Static FP32 3-stream wide residual (3-term left fold read, diagonal write, 0 Sinkhorn)
//! - Pre-mixer Shortcut Latent 2-matrix `ClampedReLU2(16.0)` MoE + `fc2_norm` + `"score"` router
//! - Strict FP32 4/8-head DSA indexer (`LayerNorm 1e-6`, `kpool = 1`, `0 B` `idx_pool`) +
//!   `16Q/1KV D=256` NoPE MQA
//!
//! Specification: `docs/FP_CONTRACT_NEMOCHONK.md`.

pub mod config;
pub mod dsa;
pub mod forward;
pub mod gdp;
pub mod moe;
pub mod mtp;
pub mod mtp_sidecar;

pub use config::{
    DEFAULT_RELU_CLAMP, GDP_MAX_DK, MAX_BLOCKS, NemoChonkBlockSpec, NemoChonkConfig,
    NemoChonkDsaConfig, NemoChonkFfnKind, NemoChonkGdpConfig, NemoChonkMoeConfig,
    WIDE_RESIDUAL_MAX_FORGET, WIDE_RESIDUAL_STREAMS,
};
pub use dsa::{DSA_SELECT_Q_TILE, DSA_TILE_TK_THRESHOLD, NemoChonkDsaIndexer, NemoChonkMqaLayer};
pub use forward::{
    NemoChonkBlock, NemoChonkExtra, NemoChonkFfn, NemoChonkMixer, NemoChonkWideConn,
    wide_read_fold, wide_read_norm, wide_write_diag,
};
pub use gdp::NemoChonkGdpLayer;
pub use moe::{NemoChonkDenseMlp, NemoChonkMoe, clamped_relu2};
pub use mtp::{NEMO_MTP_DEFAULT_K, NemoChonkMtpHead, NemoChonkMtpState};

pub(crate) use forward::{adjust_kv_estimate, forward_hidden};

use crate::nn::Linear;
use crate::{Array, Dtype, Result};

/// Apply `lin` to `x`, widening `x` when `lin` is a dense `F32` weight (e.g. router or indexer
/// weights) and `x` is narrower (`BF16`/`F16`).
pub(crate) fn lin_forward(lin: &Linear, x: &Array, mm: crate::MatmulImpl) -> Result<Array> {
    match lin {
        Linear::Dense { w, .. }
            if w.dtype() != x.dtype()
                && !(x.dtype() == Dtype::F32 && matches!(w.dtype(), Dtype::F16 | Dtype::BF16)) =>
        {
            lin.forward_with(&x.try_astype(w.dtype())?, mm)
        }
        _ => lin.forward_with(x, mm),
    }
}
