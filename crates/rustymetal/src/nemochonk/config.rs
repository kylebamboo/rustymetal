//! NemoChonk (`nemochonk` / Mistral 5 Nano 95B & Flash 422B) configuration and validation
//! (`docs/FP_CONTRACT_NEMOCHONK.md` §1).

use crate::{Error, Result};

/// Maximum number of trunk blocks accepted by the loader.
pub const MAX_BLOCKS: usize = 256;
/// Fixed stream count for the static FP32 3-stream wide residual.
pub const WIDE_RESIDUAL_STREAMS: usize = 3;
/// Default `max_forget` constant for wide-residual retention logits.
pub const WIDE_RESIDUAL_MAX_FORGET: f32 = 0.1;
/// Default soft-clamp scale `c` for `ClampedReLU2(c)`.
pub const DEFAULT_RELU_CLAMP: f32 = 16.0;
/// Maximum `Dk` supported by `GDP-3` (`reference::linear_attention::MAX_DK`).
pub const GDP_MAX_DK: usize = reference::linear_attention::MAX_DK;

/// Optional per-block FFN kind resolved from header arrays (`feed_forward_length` and
/// `expert_feed_forward_length`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NemoChonkFfnKind {
    /// Dense `ClampedReLU2(16.0)` MLP of intermediate width `ff`.
    Dense(usize),
    /// Pre-mixer Shortcut Latent 2-matrix MoE (`up`/`down`) of per-expert width `ff_exp`.
    Moe(usize),
}

/// Header-driven schedule entry for one trunk block.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkBlockSpec {
    /// `true` for `GDP-3` (`head_count_kv[i] == 0`); `false` for NoPE Sparse-MQA + FP32 DSA.
    pub is_gdp: bool,
    /// Optional feed-forward sublayer (`None` for mixer-only blocks).
    pub ffn: Option<NemoChonkFfnKind>,
}

/// Gated DeltaProduct (`GDP-3`) mixer hyper-parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkGdpConfig {
    /// Key head / group count (`ssm.group_count`, `24` Nano / `40` Flash).
    pub num_groups: usize,
    /// Value head count (`ssm.time_step_rank`; must equal `num_groups`).
    pub num_heads: usize,
    /// Key / state dimension (`ssm.state_size = 128`, `<= 256`).
    pub k_head_dim: usize,
    /// Value head dimension (`ssm.inner_size / num_heads = 64`).
    pub v_head_dim: usize,
    /// Causal depthwise convolution width (`ssm.conv_kernel = 4`).
    pub conv_kernel: usize,
    /// Householder rank-1 updates per token (`3` for `GDP-3`).
    pub num_householder: usize,
    /// Optional lower bound on log-decay `g` (`ssm.decay_min`, `< 0`).
    pub decay_min: Option<f32>,
}

impl NemoChonkGdpConfig {
    /// Total depthwise conv channel count: `H * (Dk + R * (Dk + Dv))`.
    pub fn conv_dim(&self) -> usize {
        self.num_heads
            .saturating_mul(
                self.k_head_dim.saturating_add(
                    self.num_householder
                        .saturating_mul(self.k_head_dim.saturating_add(self.v_head_dim)),
                ),
            )
    }

    /// Total value projection width `H * Dv`.
    pub fn inner_size(&self) -> usize {
        self.num_heads.saturating_mul(self.v_head_dim)
    }

    /// Validate GDP-3 parameters with pinned error diagnostics.
    pub fn validate(&self) -> Result<()> {
        if self.num_householder < 1 {
            return Err(Error::InvalidArgument(format!(
                "gdp: num_householder ({}) must be >= 1",
                self.num_householder
            )));
        }
        if self.k_head_dim == 0 {
            return Err(Error::InvalidArgument("gdp: k_head_dim must be positive".into()));
        }
        if self.k_head_dim > GDP_MAX_DK {
            return Err(Error::InvalidArgument(format!(
                "gdp: k_head_dim {} exceeds MAX_DK ({GDP_MAX_DK})",
                self.k_head_dim
            )));
        }
        if self.num_groups != self.num_heads {
            return Err(Error::Format(format!(
                "nemochonk: gdp num_groups {} must equal num_heads {}",
                self.num_groups, self.num_heads
            )));
        }
        if self.num_heads == 0 || self.v_head_dim == 0 {
            return Err(Error::Format("nemochonk: gdp num_heads and v_head_dim must be positive".into()));
        }
        if !(2..=16).contains(&self.conv_kernel) {
            return Err(Error::Format(format!(
                "nemochonk: gdp conv_kernel {} must be in 2..=16",
                self.conv_kernel
            )));
        }
        if let Some(dmin) = self.decay_min
            && !dmin.is_finite()
        {
            return Err(Error::Format("nemochonk: gdp decay_min must be finite".into()));
        }
        Ok(())
    }
}

/// Strict FP32 DSA Lightning Indexer hyper-parameters (`kpool = 1`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkDsaConfig {
    /// Indexer query head count (`4` Nano / `8` Flash).
    pub num_heads: usize,
    /// Indexer head dimension (`128`).
    pub head_dim: usize,
    /// Causal top-k key budget (`2048`).
    pub top_k: usize,
    /// Affine LayerNorm epsilon for `q_input_norm` and `k_norm` (`1e-6`).
    pub norm_eps: f32,
}

impl NemoChonkDsaConfig {
    pub fn validate(&self) -> Result<()> {
        if self.num_heads == 0 || self.head_dim == 0 || self.top_k == 0 {
            return Err(Error::Format(format!(
                "nemochonk: invalid DSA indexer dims (heads={}, dim={}, top_k={})",
                self.num_heads, self.head_dim, self.top_k
            )));
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(Error::Format(format!(
                "nemochonk: invalid DSA norm_eps {}",
                self.norm_eps
            )));
        }
        Ok(())
    }
}

/// Shortcut Latent 2-matrix MoE hyper-parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkMoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub latent_size: usize,
    pub shared_experts: usize,
    pub norm_topk_prob: bool,
    pub routed_scale: f32,
    pub router_bias_space: String,
    pub relu_clamp: f32,
}

impl NemoChonkMoeConfig {
    pub fn validate(&self, has_moe: bool) -> Result<()> {
        if self.router_bias_space != "score" {
            return Err(Error::Format(format!(
                "nemochonk: router_bias_space {:?} unsupported; only \"score\" is implemented",
                self.router_bias_space
            )));
        }
        if !self.relu_clamp.is_finite() || self.relu_clamp <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "nemochonk: ClampedReLU2 clamp {} must be finite and > 0",
                self.relu_clamp
            )));
        }
        if !self.routed_scale.is_finite() {
            return Err(Error::Format("nemochonk: expert_weights_scale must be finite".into()));
        }
        if has_moe {
            if self.num_experts == 0 || self.num_experts > usize::from(u16::MAX) {
                return Err(Error::Format(format!(
                    "nemochonk: expert_count {} must be in 1..={}",
                    self.num_experts,
                    u16::MAX
                )));
            }
            if self.num_experts_per_tok == 0 || self.num_experts_per_tok > self.num_experts {
                return Err(Error::Format(format!(
                    "nemochonk: expert_used_count {} must be in 1..={}",
                    self.num_experts_per_tok, self.num_experts
                )));
            }
            if self.latent_size == 0 {
                return Err(Error::Format("nemochonk: moe_latent_size must be positive".into()));
            }
            if self.shared_experts != 1 {
                return Err(Error::Format(format!(
                    "nemochonk: expert_shared_count {} unsupported (expected 1)",
                    self.shared_experts
                )));
            }
        }
        Ok(())
    }
}

/// Full architecture-level NemoChonk configuration beyond [`crate::nn::Config`].
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    pub num_streams: usize,
    pub blocks: Vec<NemoChonkBlockSpec>,
    pub gdp: NemoChonkGdpConfig,
    pub dsa: NemoChonkDsaConfig,
    pub moe: NemoChonkMoeConfig,
    /// Compute output `lm_head` logits in `F32`.
    pub unemb_logits_in_fp32: bool,
}

impl NemoChonkConfig {
    /// Number of Sparse-MQA + DSA attention blocks.
    pub fn attention_block_count(&self) -> usize {
        self.blocks.iter().filter(|b| !b.is_gdp).count()
    }

    /// Number of `GDP-3` recurrent blocks.
    pub fn gdp_block_count(&self) -> usize {
        self.blocks.iter().filter(|b| b.is_gdp).count()
    }

    /// Whether any trunk block carries a Shortcut MoE FFN.
    pub fn has_moe(&self) -> bool {
        self.blocks
            .iter()
            .any(|b| matches!(b.ffn, Some(NemoChonkFfnKind::Moe(_))))
    }

    /// Build block schedules from per-layer GGUF header arrays, failing closed on invalid entries.
    pub fn build_schedule(
        head_count_kv: &[usize],
        ff: &[usize],
        ff_exp: &[usize],
    ) -> Result<Vec<NemoChonkBlockSpec>> {
        let n = head_count_kv.len();
        if n == 0 || n > MAX_BLOCKS {
            return Err(Error::Format(format!(
                "nemochonk: block_count {n} must be in 1..={MAX_BLOCKS}"
            )));
        }
        if ff.len() != n || ff_exp.len() != n {
            return Err(Error::Format(format!(
                "nemochonk: per-layer schedule length mismatch (kv={n}, ff={}, ff_exp={})",
                ff.len(),
                ff_exp.len()
            )));
        }
        let mut blocks = Vec::with_capacity(n);
        for i in 0..n {
            let ffn = match (ff[i], ff_exp[i]) {
                (0, 0) => None,
                (d, 0) => Some(NemoChonkFfnKind::Dense(d)),
                (0, e) => Some(NemoChonkFfnKind::Moe(e)),
                (d, e) => {
                    return Err(Error::Format(format!(
                        "nemochonk: block {i} invalid FFN schedule: both dense feed_forward_length ({d}) and expert_feed_forward_length ({e}) are non-zero"
                    )));
                }
            };
            blocks.push(NemoChonkBlockSpec { is_gdp: head_count_kv[i] == 0, ffn });
        }
        Ok(blocks)
    }

    /// Validate all hyper-parameters and schedule invariants.
    pub fn validate(&self, hidden_size: usize) -> Result<()> {
        if self.blocks.is_empty() || self.blocks.len() > MAX_BLOCKS {
            return Err(Error::Format(format!(
                "nemochonk: block_count {} must be in 1..={MAX_BLOCKS}",
                self.blocks.len()
            )));
        }
        if self.num_streams != WIDE_RESIDUAL_STREAMS {
            return Err(Error::Format(format!(
                "nemochonk: hyper_connection.count {} unsupported (expected {WIDE_RESIDUAL_STREAMS})",
                self.num_streams
            )));
        }
        if hidden_size == 0 || self.num_streams.checked_mul(hidden_size).is_none() {
            return Err(Error::Format(format!(
                "nemochonk: invalid hidden_size {hidden_size} for {} streams",
                self.num_streams
            )));
        }
        if self.gdp_block_count() > 0 {
            self.gdp.validate()?;
        }
        if self.attention_block_count() > 0 {
            self.dsa.validate()?;
        }
        self.moe.validate(self.has_moe())?;
        Ok(())
    }
}
