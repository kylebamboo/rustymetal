//! Strict RFC 8259 `trainer_state.json` schema, deterministic checkpoint IDs, dataset hashing,
//! and model architecture fingerprinting (`docs/FP_CONTRACT_LORA_RESUME.md`).

use super::ema_schema::EmaCheckpointState;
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
    pub adamw: AdamWState,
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

/// Compute a deterministic SHA-256 `checkpoint_id` binding PEFT weights/config, base model,
/// dataset, step cursor, dropout seed, schedule, AdamW config, and parameter manifest.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_checkpoint_id(
    adapter_model_sha256: &str,
    adapter_config_sha256: &str,
    base_model_sha256: &str,
    tokenizer_sha256: &str,
    model_arch_fingerprint: &str,
    peft_type: &str,
    peft_experts: bool,
    seed: u64,
    dropout_bits: u64,
    completed_steps: u32,
    dropout_step: u32,
    next_example_idx: usize,
    dataset_len: usize,
    dataset_sha256: &str,
    uses_external_data: bool,
    raw_mode: bool,
    no_append_eos: bool,
    batch: usize,
    accum: usize,
    lr_schedule: &LrScheduleState,
    adamw: &AdamWState,
    params: &[ParamManifestEntry],
    wsp_patch_digest: Option<&str>,
    train_plan: Option<&SavedTrainPlan>,
    ema: Option<&EmaCheckpointState>,
) -> String {
    let mut h = Sha256::new();
    h.update_len_prefixed(b"rustymetal.lora-checkpoint-id.v1");
    for s in [
        adapter_model_sha256,
        adapter_config_sha256,
        base_model_sha256,
        tokenizer_sha256,
        model_arch_fingerprint,
        peft_type,
        dataset_sha256,
        lr_schedule.kind.as_str(),
    ] {
        h.update_len_prefixed(s.as_bytes());
    }
    h.update(&[
        u8::from(peft_experts),
        u8::from(uses_external_data),
        u8::from(raw_mode),
        u8::from(no_append_eos),
    ]);
    h.update_u64_le(seed);
    h.update_u64_le(dropout_bits);
    h.update_u32_le(completed_steps);
    h.update_u32_le(dropout_step);
    h.update_u64_le(next_example_idx as u64);
    h.update_u64_le(dataset_len as u64);
    h.update_u64_le(batch as u64);
    h.update_u64_le(accum as u64);
    h.update_u32_le(lr_schedule.max_lr_bits);
    h.update_u32_le(lr_schedule.min_lr_bits);
    h.update_u64_le(lr_schedule.warmup_steps as u64);
    h.update_u64_le(lr_schedule.total_steps as u64);
    h.update_u32_le(adamw.b1_bits);
    h.update_u32_le(adamw.b2_bits);
    h.update_u32_le(adamw.eps_bits);
    h.update_u32_le(adamw.weight_decay_bits);
    h.update_u32_le(adamw.loraplus_lr_ratio_bits);
    h.update_u64_le(adamw.lr_mults_bits.len() as u64);
    for &b in &adamw.lr_mults_bits {
        h.update_u32_le(b);
    }
    h.update_u64_le(adamw.wd_mults_bits.len() as u64);
    for &b in &adamw.wd_mults_bits {
        h.update_u32_le(b);
    }
    h.update_u64_le(params.len() as u64);
    for p in params {
        h.update_len_prefixed(p.name.as_bytes());
        h.update_len_prefixed(p.dtype.as_bytes());
        h.update_len_prefixed(p.saved_storage_dtype.as_deref().unwrap_or("").as_bytes());
        h.update_u64_le(p.shape.len() as u64);
        for &d in &p.shape {
            h.update_u64_le(d as u64);
        }
    }
    if let Some(hex) = wsp_patch_digest {
        h.update_len_prefixed(b"wsp_patch_digest");
        h.update_len_prefixed(hex.as_bytes());
    }
    SavedTrainPlan::update_checkpoint_id(train_plan, &mut h);
    EmaCheckpointState::update_checkpoint_id(ema, &mut h);
    h.finalize_hex()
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

impl TrainerState {
    /// Serialize as deterministic, pretty-printed RFC 8259 JSON with sorted keys.
    pub fn to_json(&self) -> String {
        let s = |v: &str| Json::String(v.to_string());
        let u = |v: u64| Json::from_u64(v);
        let lr_obj = Json::Object(vec![
            ("kind".into(), s(self.lr_schedule.kind.as_str())),
            ("max_lr_bits".into(), u(u64::from(self.lr_schedule.max_lr_bits))),
            ("min_lr_bits".into(), u(u64::from(self.lr_schedule.min_lr_bits))),
            ("total_steps".into(), u(self.lr_schedule.total_steps as u64)),
            ("warmup_steps".into(), u(self.lr_schedule.warmup_steps as u64)),
        ]);
        let adamw_obj = Json::Object(vec![
            ("b1_bits".into(), u(u64::from(self.adamw.b1_bits))),
            ("b2_bits".into(), u(u64::from(self.adamw.b2_bits))),
            ("eps_bits".into(), u(u64::from(self.adamw.eps_bits))),
            ("loraplus_lr_ratio_bits".into(), u(u64::from(self.adamw.loraplus_lr_ratio_bits))),
            ("lr_mults_bits".into(), Json::Array(self.adamw.lr_mults_bits.iter().map(|&b| u(u64::from(b))).collect())),
            ("wd_mults_bits".into(), Json::Array(self.adamw.wd_mults_bits.iter().map(|&b| u(u64::from(b))).collect())),
            ("weight_decay_bits".into(), u(u64::from(self.adamw.weight_decay_bits))),
        ]);
        let params_arr = Json::Array(
            self.params
                .iter()
                .map(|p| {
                    Json::Object(vec![
                        ("dtype".into(), s(&p.dtype)),
                        ("name".into(), s(&p.name)),
                        ("saved_storage_dtype".into(), p.saved_storage_dtype.as_deref().map_or(Json::Null, s)),
                        ("shape".into(), Json::Array(p.shape.iter().map(|&d| u(d as u64)).collect())),
                    ])
                })
                .collect(),
        );
        let mut fields: Vec<(String, Json)> = vec![
            ("accum".into(), u(self.accum as u64)),
            ("adapter_config_sha256".into(), s(&self.adapter_config_sha256)),
            ("adapter_model_sha256".into(), s(&self.adapter_model_sha256)),
            ("adamw".into(), adamw_obj),
            ("base_model_sha256".into(), s(&self.base_model_sha256)),
            ("batch".into(), u(self.batch as u64)),
            ("checkpoint_id".into(), s(&self.checkpoint_id)),
            ("completed_steps".into(), u(u64::from(self.completed_steps))),
            ("dataset_len".into(), u(self.dataset_len as u64)),
            ("dataset_sha256".into(), s(&self.dataset_sha256)),
            ("dropout_bits".into(), u(self.dropout_bits)),
            ("dropout_step".into(), u(u64::from(self.dropout_step))),
            ("epoch".into(), u(self.epoch as u64)),
            ("format".into(), s(TRAINER_STATE_FORMAT)),
            ("lr_schedule".into(), lr_obj),
            ("model_arch_fingerprint".into(), s(&self.model_arch_fingerprint)),
            ("next_example_idx".into(), u(self.next_example_idx as u64)),
            ("no_append_eos".into(), Json::Bool(self.no_append_eos)),
            ("optimizer_kind".into(), s(&self.optimizer_kind)),
            ("optimizer_state_sha256".into(), s(&self.optimizer_state_sha256)),
            ("params".into(), params_arr),
            ("peft_experts".into(), Json::Bool(self.peft_experts)),
            ("peft_type".into(), s(&self.peft_type)),
            ("raw_mode".into(), Json::Bool(self.raw_mode)),
            ("seed".into(), u(self.seed)),
            ("shuffle_state".into(), Json::Null),
            ("tokenizer_sha256".into(), s(&self.tokenizer_sha256)),
            ("uses_external_data".into(), Json::Bool(self.uses_external_data)),
            ("version".into(), u(TRAINER_STATE_VERSION)),
            ("wsp_patch_digest".into(), self.wsp_patch_digest.as_deref().map_or(Json::Null, s)),
        ];
        if let Some(ema) = &self.ema { fields.push(("ema".into(), ema.to_json_value())); }
        if let Some(reason) = self.save_reason { fields.push(("save_reason".into(), s(reason.as_str()))); }
        if let Some(plan) = &self.train_plan { fields.push(("train_plan".into(), plan.to_json_value())); }
        fields.sort_by(|a, b| a.0.cmp(&b.0));
        let mut out = String::from("{\n");
        for (i, (k, v)) in fields.iter().enumerate() {
            out.push_str("  ");
            json::write_string(k, &mut out);
            out.push_str(": ");
            out.push_str(&v.to_json());
            out.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
        }
        out.push_str("}\n");
        out
    }

    /// Strict RFC 8259 deserialization: rejects any missing required key or unknown key at any
    /// nesting level while accepting legacy v1 manifests that omit `wsp_patch_digest`.
    pub fn from_json(j: &Json) -> Result<Self> {
        Self::from_json_with_presence(j).map(|(state, _)| state)
    }

    pub(super) fn from_json_with_presence(j: &Json) -> Result<(Self, bool)> {
        const TOP_KEYS: &[&str] = &[
            "accum",
            "adapter_config_sha256",
            "adapter_model_sha256",
            "adamw",
            "base_model_sha256",
            "batch",
            "checkpoint_id",
            "completed_steps",
            "dataset_len",
            "dataset_sha256",
            "dropout_bits",
            "dropout_step",
            "epoch",
            "format",
            "lr_schedule",
            "model_arch_fingerprint",
            "next_example_idx",
            "no_append_eos",
            "optimizer_state_sha256",
            "params",
            "peft_experts",
            "peft_type",
            "raw_mode",
            "seed",
            "shuffle_state",
            "tokenizer_sha256",
            "uses_external_data",
            "version",
        ];
        const OPT_TOP_KEYS: &[&str] = &["ema", "optimizer_kind", "save_reason", "train_plan", "wsp_patch_digest"];
        const LR_KEYS: &[&str] = &["kind", "max_lr_bits", "min_lr_bits", "total_steps", "warmup_steps"];
        const ADAMW_KEYS: &[&str] = &[
            "b1_bits",
            "b2_bits",
            "eps_bits",
            "loraplus_lr_ratio_bits",
            "lr_mults_bits",
            "wd_mults_bits",
            "weight_decay_bits",
        ];
        const PARAM_KEYS: &[&str] = &["dtype", "name", "saved_storage_dtype", "shape"];

        let check_obj = |val: &Json, known: &[&str], opt: &[&str], pfx: &str| -> Result<()> {
            let obj = val.as_object().ok_or_else(|| Error::Format("trainer_state.json: expected JSON object".into()))?;
            for (k, _) in obj {
                if !known.contains(&k.as_str()) && !opt.contains(&k.as_str()) {
                    let full = if pfx.is_empty() { k.clone() } else { format!("{pfx}.{k}") };
                    return Err(Error::Format(format!("trainer_state.json: unknown field '{full}'")));
                }
            }
            for &req in known {
                if val.get(req).is_none() {
                    let full = if pfx.is_empty() { req.to_string() } else { format!("{pfx}.{req}") };
                    return Err(Error::Format(format!("trainer_state.json: missing field '{full}'")));
                }
            }
            Ok(())
        };

        let req_str = |val: &Json, key: &str| -> Result<String> {
            val.get(key)
                .and_then(Json::as_str)
                .map(str::to_string)
                .ok_or_else(|| Error::Format(format!("trainer_state.json: field '{key}' must be a string")))
        };
        let req_bool = |val: &Json, key: &str| -> Result<bool> {
            val.get(key)
                .and_then(Json::as_bool)
                .ok_or_else(|| Error::Format(format!("trainer_state.json: field '{key}' must be a boolean")))
        };
        let req_u64 = |val: &Json, key: &str| -> Result<u64> {
            val.get(key)
                .and_then(Json::as_u64)
                .ok_or_else(|| Error::Format(format!("trainer_state.json: field '{key}' must be a non-negative integer")))
        };
        let req_u32 = |val: &Json, key: &str| -> Result<u32> {
            u32::try_from(req_u64(val, key)?)
                .map_err(|_| Error::Format(format!("trainer_state.json: field '{key}' overflows u32")))
        };
        let req_usize = |val: &Json, key: &str| -> Result<usize> {
            usize::try_from(req_u64(val, key)?)
                .map_err(|_| Error::Format(format!("trainer_state.json: field '{key}' overflows usize")))
        };
        let req_sha = |val: &Json, key: &str| -> Result<String> {
            let s = req_str(val, key)?;
            if s.len() != 64 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
                return Err(Error::Format(format!("trainer_state.json: field '{key}' must be 64 lowercase hex characters")));
            }
            Ok(s)
        };

        check_obj(j, TOP_KEYS, OPT_TOP_KEYS, "")?;
        let fmt = req_str(j, "format")?;
        if fmt != TRAINER_STATE_FORMAT {
            return Err(Error::Format(format!(
                "trainer_state.json: unsupported format {fmt:?} (expected {TRAINER_STATE_FORMAT:?})"
            )));
        }
        let ver = req_u64(j, "version")?;
        if ver != TRAINER_STATE_VERSION {
            return Err(Error::Format(format!(
                "trainer_state.json: unsupported version {ver} (expected {TRAINER_STATE_VERSION})"
            )));
        }
        if !j.get("shuffle_state").is_some_and(Json::is_null) {
            return Err(Error::Format("trainer_state.json: non-null shuffle_state is not supported".into()));
        }
        let optimizer_kind = match j.get("optimizer_kind") {
            None => OPTIMIZER_KIND_ADAMW.to_string(),
            Some(Json::String(s)) if s == OPTIMIZER_KIND_ADAMW => s.clone(),
            Some(Json::String(s)) => {
                return Err(Error::Format(format!(
                    "trainer_state.json: unsupported optimizer_kind {s:?} (expected {OPTIMIZER_KIND_ADAMW:?})"
                )));
            }
            Some(_) => {
                return Err(Error::Format("trainer_state.json: field 'optimizer_kind' must be a string".into()));
            }
        };
        let save_reason = match j.get("save_reason") {
            None | Some(Json::Null) => None,
            Some(Json::String(s)) => Some(SaveReason::parse(s)?),
            Some(_) => {
                return Err(Error::Format("trainer_state.json: field 'save_reason' must be a string or null".into()));
            }
        };
        let train_plan = match j.get("train_plan") {
            None => None,
            Some(val) => Some(SavedTrainPlan::from_json(val)?),
        };
        let (wsp_patch_digest, wsp_patch_digest_present) = match j.get("wsp_patch_digest") {
            None => (None, false),
            Some(Json::Null) => (None, true),
            Some(Json::String(s))
                if s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) =>
            {
                (Some(s.clone()), true)
            }
            Some(_) => {
                return Err(Error::Format(
                    "trainer_state.json: field 'wsp_patch_digest' must be null or 64 lowercase hex characters".into(),
                ));
            }
        };

        let lr_j = j.get("lr_schedule").ok_or_else(|| Error::Format("trainer_state.json: missing field 'lr_schedule'".into()))?;
        check_obj(lr_j, LR_KEYS, &[], "lr_schedule")?;
        let kind: LrScheduleKind = req_str(lr_j, "kind")?.parse().map_err(|e| Error::Format(format!("trainer_state.json: {e}")))?;
        let lr_schedule = LrScheduleState {
            kind,
            max_lr_bits: req_u32(lr_j, "max_lr_bits")?,
            min_lr_bits: req_u32(lr_j, "min_lr_bits")?,
            warmup_steps: req_usize(lr_j, "warmup_steps")?,
            total_steps: req_usize(lr_j, "total_steps")?,
        };
        // Validate schedule floats immediately (fail closed on NaN/Inf/negative/min>max).
        lr_schedule.to_schedule().map_err(|e| Error::Format(format!("trainer_state.json: invalid lr_schedule: {e}")))?;

        let adamw_j = j.get("adamw").ok_or_else(|| Error::Format("trainer_state.json: missing field 'adamw'".into()))?;
        check_obj(adamw_j, ADAMW_KEYS, &[], "adamw")?;
        let parse_u32_arr = |val: &Json, key: &str| -> Result<Vec<u32>> {
            let arr = val
                .get(key)
                .and_then(Json::as_array)
                .ok_or_else(|| Error::Format(format!("trainer_state.json: field 'adamw.{key}' must be an array")))?;
            arr.iter()
                .map(|x| {
                    x.as_u64()
                        .and_then(|v| u32::try_from(v).ok())
                        .ok_or_else(|| Error::Format(format!("trainer_state.json: field 'adamw.{key}' entries must be u32")))
                })
                .collect()
        };
        let adamw = AdamWState {
            b1_bits: req_u32(adamw_j, "b1_bits")?,
            b2_bits: req_u32(adamw_j, "b2_bits")?,
            eps_bits: req_u32(adamw_j, "eps_bits")?,
            weight_decay_bits: req_u32(adamw_j, "weight_decay_bits")?,
            loraplus_lr_ratio_bits: req_u32(adamw_j, "loraplus_lr_ratio_bits")?,
            lr_mults_bits: parse_u32_arr(adamw_j, "lr_mults_bits")?,
            wd_mults_bits: parse_u32_arr(adamw_j, "wd_mults_bits")?,
        };

        let params_j = j
            .get("params")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Format("trainer_state.json: field 'params' must be an array".into()))?;
        let mut params = Vec::with_capacity(params_j.len());
        for (idx, pj) in params_j.iter().enumerate() {
            let pfx = format!("params[{idx}]");
            check_obj(pj, PARAM_KEYS, &[], &pfx)?;
            let shape_j = pj
                .get("shape")
                .and_then(Json::as_array)
                .ok_or_else(|| Error::Format(format!("trainer_state.json: field '{pfx}.shape' must be an array")))?;
            let shape: Vec<usize> = shape_j
                .iter()
                .map(|d| {
                    d.as_u64()
                        .and_then(|v| usize::try_from(v).ok())
                        .ok_or_else(|| Error::Format(format!("trainer_state.json: field '{pfx}.shape' entries must be integers")))
                })
                .collect::<Result<_>>()?;
            let saved_storage_dtype = match pj.get("saved_storage_dtype") {
                Some(Json::Null) => None,
                Some(Json::String(s)) => Some(s.clone()),
                _ => return Err(Error::Format(format!("trainer_state.json: field '{pfx}.saved_storage_dtype' must be string or null"))),
            };
            params.push(ParamManifestEntry {
                name: req_str(pj, "name")?,
                shape,
                dtype: req_str(pj, "dtype")?,
                saved_storage_dtype,
            });
        }

        let completed_steps = req_u32(j, "completed_steps")?;
        let ema = j.get("ema").map(|v| EmaCheckpointState::from_json(v, completed_steps, lr_schedule.total_steps)).transpose()?;
        let peft_type = req_str(j, "peft_type")?;
        if !matches!(peft_type.as_str(), "LORA" | "IA3") {
            return Err(Error::Format(format!("trainer_state.json: invalid peft_type {peft_type:?}")));
        }
        let batch = req_usize(j, "batch")?;
        let accum = req_usize(j, "accum")?;
        let dataset_len = req_usize(j, "dataset_len")?;
        if batch == 0 || accum == 0 || dataset_len == 0 {
            return Err(Error::Format(format!(
                "trainer_state.json: batch ({batch}), accum ({accum}), and dataset_len ({dataset_len}) must be >= 1"
            )));
        }

        Ok((
            TrainerState {
                checkpoint_id: req_sha(j, "checkpoint_id")?,
                adapter_model_sha256: req_sha(j, "adapter_model_sha256")?,
                adapter_config_sha256: req_sha(j, "adapter_config_sha256")?,
                optimizer_state_sha256: req_sha(j, "optimizer_state_sha256")?,
                base_model_sha256: req_sha(j, "base_model_sha256")?,
                wsp_patch_digest,
                tokenizer_sha256: req_sha(j, "tokenizer_sha256")?,
                model_arch_fingerprint: req_str(j, "model_arch_fingerprint")?,
                peft_type,
                peft_experts: req_bool(j, "peft_experts")?,
                seed: req_u64(j, "seed")?,
                dropout_bits: req_u64(j, "dropout_bits")?,
                completed_steps,
                dropout_step: req_u32(j, "dropout_step")?,
                next_example_idx: req_usize(j, "next_example_idx")?,
                dataset_len,
                epoch: req_usize(j, "epoch")?,
                dataset_sha256: req_sha(j, "dataset_sha256")?,
                uses_external_data: req_bool(j, "uses_external_data")?,
                raw_mode: req_bool(j, "raw_mode")?,
                no_append_eos: req_bool(j, "no_append_eos")?,
                batch,
                accum,
                lr_schedule,
                optimizer_kind,
                save_reason,
                train_plan,
                ema,
                adamw,
                params,
            },
            wsp_patch_digest_present,
        ))
    }
}
