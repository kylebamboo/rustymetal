//! Strict RFC 8259 `trainer_state.json` schema, deterministic checkpoint IDs, dataset hashing,
//! and model architecture fingerprinting (`docs/FP_CONTRACT_LORA_RESUME.md`).

use super::riemannion_schema::{RiemannionState, parse_bits_vec};
use super::ema_schema::EmaCheckpointState;
use super::preference_objective::PREFERENCE_OBJECTIVE;
use super::{PreferenceObjective, RlObjective, TrainerCheckpointMeta};
use super::rl_objective::RL_OBJECTIVE;
use super::nb_state::NbCheckpointState;
use super::train_plan::SavedTrainPlan;
use crate::dpo::chat::ChatDelimiters;
use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::optim::{LrSchedule, LrScheduleKind};
use crate::sha256::Sha256;
use crate::{Dtype, Error, Result};

pub const TRAINER_STATE_FORMAT: &str = "rustymetal.lora-trainer-state";
pub const TRAINER_STATE_VERSION: u64 = 1;
pub const OPTIMIZER_STATE_FORMAT: &str = "rustymetal.lora-optim";
pub const OPTIMIZER_STATE_VERSION: &str = "1";
pub const OPTIMIZER_KIND_ADAMW: &str = "adamw";

/// Trigger that initiated a trainer checkpoint save (excluded from `checkpoint_id`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SaveReason {
    PeriodicStep,
    CooperativeYield,
    Completed,
    SignalExit,
}

impl SaveReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PeriodicStep => "periodic_step",
            Self::CooperativeYield => "cooperative_yield",
            Self::Completed => "completed",
            Self::SignalExit => "signal_exit",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "periodic_step" => Ok(Self::PeriodicStep),
            "cooperative_yield" => Ok(Self::CooperativeYield),
            "completed" => Ok(Self::Completed),
            "signal_exit" => Ok(Self::SignalExit),
            other => Err(Error::Format(format!("trainer_state.json: invalid save_reason {other:?}"))),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LrScheduleState {
    pub kind: LrScheduleKind,
    pub max_lr_bits: u32,
    pub min_lr_bits: u32,
    pub warmup_steps: usize,
    pub total_steps: usize,
}

impl LrScheduleState {
    pub fn from_schedule(s: LrSchedule) -> Self {
        LrScheduleState {
            kind: s.kind,
            max_lr_bits: s.max_lr.to_bits(),
            min_lr_bits: s.min_lr.to_bits(),
            warmup_steps: s.warmup_steps,
            total_steps: s.total_steps,
        }
    }

    pub fn to_schedule(&self) -> Result<LrSchedule> {
        LrSchedule::new(
            self.kind,
            f32::from_bits(self.max_lr_bits),
            f32::from_bits(self.min_lr_bits),
            self.warmup_steps,
            self.total_steps,
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AdamWState {
    pub b1_bits: u32,
    pub b2_bits: u32,
    pub eps_bits: u32,
    pub weight_decay_bits: u32,
    pub loraplus_lr_ratio_bits: u32,
    pub lr_mults_bits: Vec<u32>,
    pub wd_mults_bits: Vec<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamManifestEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub saved_storage_dtype: Option<String>,
}

/// Complete strict RFC 8259 representation of `trainer_state.json`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainerState {
    pub checkpoint_id: String,
    pub adapter_model_sha256: String,
    pub adapter_config_sha256: String,
    pub optimizer_state_sha256: String,
    pub base_model_sha256: String,
    pub wsp_patch_digest: Option<String>,
    pub tokenizer_sha256: String,
    pub model_arch_fingerprint: String,
    pub peft_type: String,
    pub peft_experts: bool,
    pub seed: u64,
    pub dropout_bits: u64,
    pub completed_steps: u32,
    pub dropout_step: u32,
    pub next_example_idx: usize,
    pub dataset_len: usize,
    pub epoch: usize,
    pub dataset_sha256: String,
    pub uses_external_data: bool,
    pub raw_mode: bool,
    pub no_append_eos: bool,
    pub batch: usize,
    pub accum: usize,
    pub lr_schedule: LrScheduleState,
    pub optimizer_kind: String,
    pub save_reason: Option<SaveReason>,
    pub train_plan: Option<SavedTrainPlan>,
    pub ema: Option<EmaCheckpointState>,
    pub preference_objective: Option<PreferenceObjective>,
    pub rl_objective: Option<RlObjective>,
    pub nb_lora: Option<NbCheckpointState>,
    pub adamw: Option<AdamWState>,
    pub riemannion: Option<RiemannionState>,
    pub params: Vec<ParamManifestEntry>,
}

pub(super) fn short16(hex: &str) -> &str {
    &hex[..hex.len().min(16)]
}

/// Resolve a model's WSP overlay provenance `(wsp_mutated, wsp_patch_digest)` into a canonical
/// 64-lowercase-hex digest, failing closed with `refusal_msg` on unverified `(true, None)` state.
pub(super) fn model_wsp_patch_digest(model: &LlamaModel, refusal_msg: &str) -> Result<Option<String>> {
    match (model.wsp_mutated, model.wsp_patch_digest) {
        (false, None) => Ok(None),
        (_, Some(d)) => Ok(Some(crate::sha256::format_hex(&d))),
        (true, None) => Err(Error::InvalidArgument(refusal_msg.into())),
    }
}

/// Verify `model`'s live WSP provenance against `trainer_state.json`'s `wsp_patch_digest`.
/// Returns `Ok(true)` when resuming a legacy v1 checkpoint (missing key) onto a pristine model
/// so the caller emits the one-time legacy warning upon successful resume.
pub(super) fn verify_resume_wsp_patch_digest(
    model: &LlamaModel,
    ckpt_digest: Option<&str>,
    ckpt_field_present: bool,
) -> Result<bool> {
    let cur_digest = model_wsp_patch_digest(
        model,
        "lora resume: refusing to resume onto a WSP-mutated model without a canonical wsp_patch_digest",
    )?;
    match (ckpt_field_present, ckpt_digest, cur_digest.as_deref()) {
        (false, None, None) => Ok(true),
        (false, None, Some(_)) => Err(Error::InvalidArgument(
            "lora resume: legacy checkpoint has no wsp_patch_digest; use --init-adapter with --wsp-patch".into(),
        )),
        (true, None, None) => Ok(false),
        (true, None, Some(cur)) => Err(Error::InvalidArgument(format!(
            "lora resume: wsp_patch_digest mismatch (ckpt none, cur {}); omit --wsp-patch or use --init-adapter",
            short16(cur)
        ))),
        (_, Some(ckpt), None) => Err(Error::InvalidArgument(format!(
            "lora resume: wsp_patch_digest mismatch (ckpt {}, cur none); pass the matching --wsp-patch or use --init-adapter",
            short16(ckpt)
        ))),
        (_, Some(ckpt), Some(cur)) if ckpt != cur => Err(Error::InvalidArgument(format!(
            "lora resume: wsp_patch_digest mismatch (ckpt {} != cur {}); pass the matching --wsp-patch or use --init-adapter",
            short16(ckpt),
            short16(cur)
        ))),
        (_, Some(_), Some(_)) => Ok(false),
    }
}

pub(crate) fn dtype_str(dt: Dtype) -> &'static str {
    match dt {
        Dtype::F32 => "F32",
        Dtype::F16 => "F16",
        Dtype::BF16 => "BF16",
        Dtype::U32 => "U32",
    }
}

/// Content-only SHA-256 of tokenized SFT examples `(tokens, mask)`, encoding flags, `pad_id`, and
/// chat delimiters.
pub fn dataset_sha256(
    examples: &[(Vec<u32>, Vec<bool>)],
    raw_mode: bool,
    no_append_eos: bool,
    pad_id: u32,
    delim: ChatDelimiters,
) -> String {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.lora-trainer.dataset.v1");
    h.update(&[u8::from(raw_mode), u8::from(no_append_eos)]);
    h.update_u32_le(pad_id);
    h.update_len_prefixed(delim.user_open.as_bytes());
    h.update_len_prefixed(delim.assistant_open.as_bytes());
    h.update_len_prefixed(delim.turn_close.as_bytes());
    h.update_u64_le(examples.len() as u64);
    for (toks, mask) in examples {
        h.update_u64_le(toks.len() as u64);
        for &t in toks {
            h.update_u32_le(t);
        }
        h.update_u64_le(mask.len() as u64);
        for &m in mask {
            h.update(&[u8::from(m)]);
        }
    }
    h.finalize_hex()
}

/// Structural architecture fingerprint capturing geometry, weight kind, MoE/hybrid/family flags,
/// and Inkling 2 Loop pass schedule (`core_start..core_end`, `num_passes`).
pub fn model_arch_fingerprint(model: &LlamaModel) -> String {
    let c = &model.config;
    let family = if model.inkling2.is_some() {
        "inkling2"
    } else if model.gemma4.is_some() {
        "gemma4"
    } else if model.muse.is_some() {
        "muse-glimmer"
    } else if model.qwen4.is_some() {
        "qwen4"
    } else if model.llama4.is_some() {
        "llama4"
    } else if c.hybrid.is_some() {
        "hybrid"
    } else {
        "llama"
    };
    let moe_tag = match &c.moe {
        Some(m) => format!("e{}_k{}", m.num_experts, m.num_experts_per_tok),
        None => "dense".into(),
    };
    let loop_tag = match model.inkling2.as_ref().and_then(|ink| ink.config.loop_cfg.as_ref()) {
        Some(lp) => format!("p{}_c{}..{}", lp.num_passes, lp.core_start, lp.core_end),
        None => "none".into(),
    };
    let tied = if model.lm_head.is_none() { "tied" } else { "untied" };
    format!(
        "v1:fam={family}:L={}:D={}:H={}:KV={}:HD={}:I={}:V={}:lm={}:pfx={}:moe={moe_tag}:loop={loop_tag}:wk={}",
        c.num_layers,
        c.hidden_size,
        c.num_heads,
        c.num_kv_heads,
        c.head_dim,
        c.intermediate_size,
        c.vocab_size,
        tied,
        u8::from(c.language_model_prefix),
        model.weight_kind_summary()
    )
}

/// Deterministic content SHA-256 for in-memory models (useful in library tests without on-disk
/// model files; CLI runs always use [`crate::dpo::ref_cache::model_and_tokenizer_sha256`]).
pub fn in_memory_model_sha256(model: &LlamaModel) -> Result<(String, String)> {
    if model.embed.is_host_offloaded() {
        return Err(Error::Unsupported("LoRA base-model identity does not support host-offloaded token embeddings".into()));
    }
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.lora-trainer.in-memory-model.v1");
    h.update_len_prefixed(model_arch_fingerprint(model).as_bytes());
    let arrays = crate::lora::base_arrays(model);
    h.update_u64_le(arrays.len() as u64);
    for a in &arrays {
        h.update_len_prefixed(dtype_str(a.dtype()).as_bytes());
        h.update_u64_le(a.shape().len() as u64);
        for &d in a.shape() {
            h.update_u64_le(d as u64);
        }
        for b in a.to_bits()? {
            h.update_u32_le(b);
        }
    }
    let bm = h.finalize_hex();
    let mut th = Sha256::new();
    th.update_len_prefixed(b"rustymetal.lora-trainer.in-memory-tokenizer.v1");
    th.update_u64_le(model.config.vocab_size as u64);
    Ok((bm, th.finalize_hex()))
}

mod codec;

pub(super) fn check_save_cursor(steps: u32, meta: &TrainerCheckpointMeta) -> Result<()> {
    let expected_next = (steps as usize)
        .checked_mul(meta.batch)
        .and_then(|v| v.checked_mul(meta.accum))
        .ok_or_else(|| Error::InvalidArgument("lora checkpoint: next_example_idx overflows usize".into()))?;
    if meta.next_example_idx != expected_next {
        return Err(Error::InvalidArgument(format!(
            "lora checkpoint: next_example_idx ({}) != completed_steps * batch * accum ({expected_next})",
            meta.next_example_idx
        )));
    }
    Ok(())
}
