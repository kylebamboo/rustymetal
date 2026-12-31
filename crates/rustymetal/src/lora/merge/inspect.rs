//! LoRA / QLoRA memory estimation and dense-float base model inspection for `merge_into`.

use super::RiemannionMemory;
use super::training_memory::{
    DpoMemoryMode, EmaMemoryFootprint, ScheduleTrainShape, TrainingMemorySpec, chunked_logit_bytes,
    estimate_exact_activations_and_logits,
};
use crate::lora::saved;
use crate::lora::{LoraConfig, Module};
use crate::moe::Experts;
use crate::nn::{FeedForward, Linear, LlamaModel, Mixer, Projections, RmsNorm, TrainingCheckpointSchedule};
use crate::{Dtype, Error, Result};

/// Upfront parameter and buffer-footprint estimate for [`crate::lora::LoraAdapter`] + [`crate::lora::LoraTrainer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoraMemoryEstimate {
    /// True when the base model holds any MLX-quantised or GGUF weights (QLoRA); false when every
    /// model weight is dense floating-point (`bf16`/`f16`/`f32` ordinary LoRA).
    pub is_qlora: bool,
    /// Human-readable summary of the base model's weight storage (e.g. `"bf16 dense"`, `"MLX 4-bit"`, `"GGUF"`).
    pub base_summary: String,
    /// Resident base-model weight bytes (excluding any attached adapter).
    pub base_weight_bytes: u64,
    /// Trainable LoRA `A` + `B` parameter elements.
    pub lora_param_elements: usize,
    /// Trainable full-rank `modules_to_save` parameter elements.
    pub saved_param_elements: usize,
    /// Total trainable elements (`lora_param_elements + saved_param_elements`).
    pub total_trainable_elements: usize,
    /// `f32` trainable weights + AdamW `m` and `v` buffers (`12 * total_trainable_elements`).
    pub master_and_optim_bytes: u64,
    pub optim_staging_and_workspace_bytes: u64,
    pub optim_allocation_padding_bytes: u64,
    /// `f32` gradients + accumulation buffers (`8 * total_trainable_elements`).
    pub grad_and_accum_bytes: u64,
    /// Frozen F32 NB-LoRA basis storage, counted once per covered physical layer.
    pub null_basis_bytes: u64,
    /// Backward-aware activation footprint for the training shape and checkpoint interval.
    pub activation_bytes: u64,
    /// Chunked-logit footprint: `5 * LOSS_CHUNK_ROWS * vocab_size * 4` (logits, log-softmax,
    /// gathered targets, F32 scratch, output gradient).
    pub logit_bytes: u64,
    /// Idle Metal buffer pool cap (`alloc::max_cached_bytes()`; 256 MiB with `--low-mem`).
    pub pool_bytes: u64,
    /// Multiplier applied to base weights (`2` for `--no-mmap` or a non-16 KiB page size).
    pub weight_multiplier: u64,
    /// Resident base-model weight bytes including [`Self::weight_multiplier`].
    pub resident_base_weight_bytes: u64,
    /// Optional enabled Tail-EMA persistent + transient footprint (`None` when EMA is off).
    pub ema_footprint: Option<EmaMemoryFootprint>,
}

impl LoraMemoryEstimate {
    /// Saturating peak footprint across disjoint training, EMA-update, and EMA-save phases:
    /// resident weights + master/optimizer/(optional EMA shadows) + peak disjoint transient +
    /// Metal pool cap.
    pub fn total_peak_bytes(&self) -> u64 {
        let act_and_logits = self.activation_bytes.saturating_add(self.logit_bytes);
        let peak_transient = match self.ema_footprint {
            Some(ema) => ema.effective_peak_transient(self.grad_and_accum_bytes, act_and_logits),
            None => self.grad_and_accum_bytes.saturating_add(act_and_logits),
        };
        [
            self.resident_base_weight_bytes,
            self.master_and_optim_bytes,
            self.null_basis_bytes,
            self.optim_staging_and_workspace_bytes,
            self.optim_allocation_padding_bytes,
            peak_transient,
            self.pool_bytes,
        ]
        .into_iter()
        .fold(0u64, u64::saturating_add)
    }

    /// Convert into a Phase B [`crate::preflight::Need`] whose `total()` equals
    /// [`Self::total_peak_bytes`] without double-counting persistent EMA shadows or disjoint
    /// scratch phases.
    pub fn to_preflight_need(&self) -> crate::preflight::Need {
        let act_and_logits = self.activation_bytes.saturating_add(self.logit_bytes);
        let peak_transient = match self.ema_footprint {
            Some(ema) => ema.effective_peak_transient(self.grad_and_accum_bytes, act_and_logits),
            None => self.grad_and_accum_bytes.saturating_add(act_and_logits),
        };
        let extra_transient = peak_transient.saturating_sub(self.grad_and_accum_bytes);
        crate::preflight::Need {
            base_weight_bytes: self.resident_base_weight_bytes,
            trainable_state_bytes: self
                .master_and_optim_bytes
                .saturating_add(self.grad_and_accum_bytes)
                .saturating_add(self.optim_staging_and_workspace_bytes)
                .saturating_add(self.optim_allocation_padding_bytes)
                .saturating_add(self.null_basis_bytes),
            activation_bytes: extra_transient,
            pool_bytes: self.pool_bytes,
        }
    }
}

/// Training shape used to bound activation and logit memory in [`estimate_memory_for`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrainShape {
    /// Sequence length (`tokens per example`).
    pub seq_len: usize,
    /// Micro-batch size.
    pub batch: usize,
    /// DPO holds chosen+rejected graphs live together (2x activations).
    pub is_dpo: bool,
}

impl Default for TrainShape {
    fn default() -> Self {
        TrainShape { seq_len: 4096, batch: 1, is_dpo: false }
    }
}

/// Estimate trainable parameter counts, persistent optimizer/gradient bytes, backward-aware
/// activation/logit bytes and the pool cap for `config` on `model`, classifying the run as
/// ordinary dense LoRA vs QLoRA. `checkpoint_every == 0` disables activation checkpointing
/// (every layer's activations stay live); otherwise `min(checkpoint_every, num_layers)` layers
/// are live at once (gradient checkpointing).
pub fn estimate_memory(model: &LlamaModel, config: &LoraConfig, checkpoint_every: usize) -> Result<LoraMemoryEstimate> {
    estimate_memory_for(model, config, checkpoint_every, TrainShape::default())
}

/// [`estimate_memory`] for an explicit training [`TrainShape`].
pub fn estimate_memory_for(
    model: &LlamaModel,
    config: &LoraConfig,
    checkpoint_every: usize,
    shape: TrainShape,
) -> Result<LoraMemoryEstimate> {
    let schedule = TrainingCheckpointSchedule::Interval(checkpoint_every);
    let dpo = if !shape.is_dpo {
        DpoMemoryMode::None
    } else if model.supports_selective_checkpoint() && schedule.is_active() {
        DpoMemoryMode::Sequential {
            chosen_seq_len: shape.seq_len,
            rejected_seq_len: shape.seq_len,
            retained_grad_bytes: 0,
            needs_online_ref: false,
        }
    } else {
        DpoMemoryMode::Joint {
            chosen_seq_len: shape.seq_len,
            rejected_seq_len: shape.seq_len,
        }
    };
    estimate_memory_for_schedule(
        model,
        config,
        &schedule,
        ScheduleTrainShape { seq_len: shape.seq_len, batch: shape.batch, dpo },
    )
}

/// Schedule-aware and mask-aware Phase B memory estimator (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5).
///
/// On proven-Exact stacks (`model.supports_selective_checkpoint()`), replaces the legacy phantom
/// `O(L * B * T^2)` square attention-mask term with exact `ATTN_BWD_CHUNK_ROWS = 256` tile
/// scratch and per-layer mixed selective tape accounting. Unqualified/specialized architectures
/// retain their existing interval estimator and Qwen4 84 GiB residency guard.
pub fn estimate_memory_for_schedule(
    model: &LlamaModel,
    config: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    shape: ScheduleTrainShape,
) -> Result<LoraMemoryEstimate> {
    estimate_memory_for_schedule_with_ema(model, config, schedule, shape, None)
}

/// Schedule-aware and mask-aware Phase B memory estimator with optional enabled Tail-EMA
/// [`EmaMemoryFootprint`] accounting (`+4*n` persistent shadows in `master_and_optim_bytes` plus
/// disjoint update/save scratch peak, included in Qwen4 84 GiB ceiling adjudication).
pub fn estimate_memory_for_schedule_with_ema(
    model: &LlamaModel,
    config: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    shape: ScheduleTrainShape,
    ema_footprint: Option<EmaMemoryFootprint>,
) -> Result<LoraMemoryEstimate> {
    estimate_memory_for_schedule_with_optimizer(model, config, schedule, shape, ema_footprint, None)
}

pub fn estimate_memory_for_schedule_with_optimizer(
    model: &LlamaModel, config: &LoraConfig, schedule: &TrainingCheckpointSchedule, shape: ScheduleTrainShape,
    ema_footprint: Option<EmaMemoryFootprint>, riemannion: Option<RiemannionMemory>,
) -> Result<LoraMemoryEstimate> {
    match schedule {
        TrainingCheckpointSchedule::Interval(_) => {}
        TrainingCheckpointSchedule::Mask(mask) => {
            model.check_selective_checkpoint_supported(None)?;
            if mask.is_empty() || mask.len() != model.config.num_layers {
                return Err(Error::InvalidArgument(format!(
                    "checkpoint_mask length {} does not match model layer count {}",
                    mask.len(),
                    model.config.num_layers
                )));
            }
        }
        TrainingCheckpointSchedule::Sac => {
            model.check_sac_supported(None)?;
        }
    }
    let checkpoint_every = schedule.checkpoint_every();
    let hc_count = if let Some(q4) = &model.qwen4 {
        crate::qwen4::check_ple_residency(q4)?;
        if checkpoint_every == 0 {
            return Err(Error::InvalidArgument("lora-train: Qwen4 requires a positive checkpoint interval (--grad-checkpoint or --checkpoint-every N)".into()));
        }
        q4.config.hc_count as u64
    } else {
        1
    };
    let c = &model.config;
    let ac = model.adapter_config();
    let ac = &*ac;
    crate::lora::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
    config.validate(ac)?;
    let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
    let mut lora_elems = 0usize;
    for i in 0..ac.num_layers {
        for m in Module::ALL {
            if !config.targets_at(ac, i, m) || !m.exists(ac, i) {
                continue;
            }
            let (r, _) = config.rank_alpha_at(ac, i, m);
            let (fin, fout) = m.dims_for_model(model, i);
            let mult = if m.is_moe_expert(ac, i) { ac.moe.as_ref().map_or(1, |mc| mc.num_experts) } else { 1 };
            let ab_elems = mult.saturating_mul(r).saturating_mul(fin.saturating_add(fout));
            let dora_elems = if config.use_dora
                && !(config.dora_skip_normed && crate::lora::dora::is_rmsnorm_followed(model, i, m))
            {
                mult.saturating_mul(fout)
            } else {
                0
            };
            lora_elems = lora_elems.saturating_add(ab_elems).saturating_add(dora_elems);
        }
    }
    let mut saved_elems = 0usize;
    for k in &saved_kinds {
        saved_elems = saved_elems.saturating_add(k.model_weight(model)?.size());
    }
    let total = lora_elems.saturating_add(saved_elems);
    let host_ple = model.host_only_ple_owned_bytes() as u64;
    let qwen4_ple = model.qwen4.as_ref().and_then(|q| q.ple_table.as_ref()).map_or(0, |p| {
        p.mapped_bytes().saturating_add(p.host_owned_bytes()) as u64
    });
    let base_weight_bytes = (model.base_weight_bytes() as u64)
        .saturating_sub(host_ple)
        .saturating_sub(model.host_only_embed_owned_bytes() as u64)
        .saturating_add(qwen4_ple);
    let (lora_elems, saved_elems, total) = if let Some(ad) = &model.adapter {
        let n_lora = ad.lora_param_count();
        let ps = ad.params();
        let l: usize = ps[..n_lora].iter().map(|p| p.size()).sum();
        let sv: usize = ps[n_lora..].iter().map(|p| p.size()).sum();
        (l, sv, l.saturating_add(sv))
    } else {
        (lora_elems, saved_elems, total)
    };
    let n = total as u64;
    let s = |x: usize| u64::try_from(x).unwrap_or(u64::MAX);
    let is_dpo = !matches!(shape.dpo, DpoMemoryMode::None);
    let (activation_bytes, logit_bytes) = if model.supports_selective_checkpoint() {
        let spec = TrainingMemorySpec::from_model(model)?;
        let retained = n.saturating_mul(4);
        let eff_dpo = match shape.dpo {
            DpoMemoryMode::Sequential {
                chosen_seq_len,
                rejected_seq_len,
                retained_grad_bytes,
                needs_online_ref,
            } => DpoMemoryMode::Sequential {
                chosen_seq_len,
                rejected_seq_len,
                retained_grad_bytes: if retained_grad_bytes == 0 { retained } else { retained_grad_bytes },
                needs_online_ref,
            },
            other => other,
        };
        estimate_exact_activations_and_logits(
            &spec,
            schedule,
            ScheduleTrainShape { seq_len: shape.seq_len, batch: shape.batch, dpo: eff_dpo },
        )
    } else {
        let tokens = s(shape.batch).saturating_mul(s(shape.seq_len));
        let max_inter = c
            .layer_attn
            .as_ref()
            .and_then(|v| v.iter().filter_map(|la| la.intermediate_size).max())
            .unwrap_or(c.intermediate_size)
            .max(c.intermediate_size);
        let dpo_mult = if is_dpo { 2 } else { 1 };
        let act = if let Some(ink) = model.inkling2.as_deref() {
            let n_slots = ink.config.cache_slots();
            let layers_live = if checkpoint_every == 0 { n_slots } else { 1 };
            let act_dt = s(model.activation_dtype().size().max(1));
            let max_ext = ink
                .config
                .is_swa
                .iter()
                .map(|&swa| if swa { ink.config.sliding_window } else { ink.config.relative_extent })
                .max()
                .unwrap_or(ink.config.relative_extent);
            let rel_table = s(layers_live)
                .saturating_mul(tokens)
                .saturating_mul(s(c.num_heads))
                .saturating_mul(s(max_ext.saturating_add(1)))
                .saturating_mul(4);
            let boundary = 2u64
                .saturating_mul(s(n_slots))
                .saturating_mul(tokens)
                .saturating_mul(s(c.hidden_size))
                .saturating_mul(act_dt);
            let blk = ink.config.attn_res_block_size.max(1);
            let n_phys = ink.config.is_swa.len().max(c.num_layers);
            let n_blocks = match &ink.config.loop_cfg {
                None => (0..n_phys).filter(|ip| ip.is_multiple_of(blk)).count(),
                Some(lp) => {
                    let pre_coda = (0..lp.core_start.min(n_phys))
                        .chain(lp.core_end.min(n_phys)..n_phys)
                        .filter(|ip| ip.is_multiple_of(blk))
                        .count();
                    let core_blks = (lp.core_start.min(n_phys)..lp.core_end.min(n_phys))
                        .filter(|ip| ip.is_multiple_of(blk))
                        .count();
                    pre_coda
                        .saturating_add(lp.num_passes.saturating_mul(core_blks))
                        .saturating_add(lp.num_passes.saturating_sub(1))
                }
            };
            let blocks_bytes = s(n_blocks)
                .saturating_mul(tokens)
                .saturating_mul(s(c.hidden_size))
                .saturating_mul(4);
            let n_loop_msg_slots = ink.config.loop_cfg.as_ref().map_or(0, |lp| {
                lp.num_passes.saturating_sub(1).saturating_mul(lp.core_end.saturating_sub(lp.core_start))
            });
            let msgs_bytes = s(n_loop_msg_slots)
                .saturating_mul(4)
                .saturating_mul(tokens)
                .saturating_mul(s(c.hidden_size))
                .saturating_mul(act_dt);
            let all_swa = !ink.config.is_swa.is_empty() && ink.config.is_swa.iter().all(|&swa| swa);
            let max_sub_tk = if all_swa && ink.config.sliding_window > 0 {
                shape.seq_len.min(ink.config.sliding_window.saturating_add(256))
            } else {
                shape.seq_len
            };
            let vjp_scratch = s(shape.batch)
                .saturating_mul(128)
                .saturating_mul(s(max_sub_tk))
                .saturating_mul(s(c.num_heads))
                .saturating_mul(16);
            let live_act = if checkpoint_every == 0 {
                let per_slot = tokens
                    .saturating_mul(act_dt)
                    .saturating_mul(s(c.hidden_size).saturating_mul(32).saturating_add(s(max_inter).saturating_mul(12)));
                s(n_slots).saturating_mul(per_slot)
            } else {
                tokens
                    .saturating_mul(act_dt)
                    .saturating_mul(s(c.hidden_size).saturating_mul(32).max(s(max_inter).saturating_mul(12)))
            };
            live_act
                .saturating_add(rel_table)
                .saturating_add(boundary)
                .saturating_add(blocks_bytes)
                .saturating_add(msgs_bytes)
                .saturating_add(vjp_scratch)
                .saturating_mul(dpo_mult)
        } else {
            let layers_live = if checkpoint_every == 0 { c.num_layers } else { checkpoint_every.min(c.num_layers) };
            let per_layer = tokens
                .saturating_mul(4)
                .saturating_mul(s(c.hidden_size).saturating_mul(32).saturating_add(s(max_inter).saturating_mul(12)));
            let boundary = s(c.num_layers).saturating_mul(tokens).saturating_mul(s(c.hidden_size)).saturating_mul(hc_count).saturating_mul(4);
            let attn_mask = s(c.num_layers)
                .saturating_mul(s(shape.batch))
                .saturating_mul(s(shape.seq_len))
                .saturating_mul(s(shape.seq_len))
                .saturating_mul(4);
            s(layers_live)
                .saturating_mul(per_layer)
                .saturating_add(boundary)
                .saturating_add(attn_mask)
                .saturating_mul(dpo_mult)
        };
        (act, chunked_logit_bytes(c.vocab_size))
    };
    let (null_basis_bytes, fold_scratch) = model.adapter.as_ref()
        .filter(|ad| ad.nb_basis_sha256().is_some() && &ad.config == config)
        .map_or((0, 0), |ad| super::training_memory::live_null_basis_bytes(ad, schedule));
    let weight_multiplier = crate::preflight::weight_multiplier();
    let ema_persistent = ema_footprint.map_or(0, |fp| fp.persistent_shadow_bytes);
    let estimate = LoraMemoryEstimate {
        is_qlora: !model.is_dense_float(),
        base_summary: model.weight_kind_summary(),
        base_weight_bytes,
        lora_param_elements: lora_elems,
        saved_param_elements: saved_elems,
        total_trainable_elements: total,
        master_and_optim_bytes: riemannion.map_or(n.saturating_mul(12), RiemannionMemory::master_and_optim_bytes)
            .saturating_add(ema_persistent),
        optim_staging_and_workspace_bytes: riemannion.map_or(0, |r| r.staging_and_workspace_bytes),
        optim_allocation_padding_bytes: riemannion.map_or(0, |r| r.allocation_padding_bytes(ema_footprint.is_some())),
        grad_and_accum_bytes: n.saturating_mul(8),
        null_basis_bytes,
        activation_bytes: activation_bytes.saturating_add(fold_scratch),
        logit_bytes,
        pool_bytes: s(crate::alloc::max_cached_bytes()),
        weight_multiplier,
        resident_base_weight_bytes: base_weight_bytes.saturating_mul(weight_multiplier),
        ema_footprint,
    };
    if model.qwen4.is_some() && estimate.total_peak_bytes() > (84u64 << 30) {
        return Err(Error::Unsupported(format!(
            "lora-train: Qwen4 estimated training peak {:.2} GiB exceeds 84.00 GiB",
            estimate.total_peak_bytes() as f64 / (1u64 << 30) as f64,
        )));
    }
    Ok(estimate)
}

impl LlamaModel {
    /// `true` when every weight in `self` is a dense floating-point tensor (`F32`, `BF16`, or
    /// `F16`: ordinary non-quantised LoRA and [`crate::lora::LoraAdapter::merge_into`] apply). `false` when any
    /// weight is MLX affine-quantised or GGUF block-quantised (QLoRA).
    pub fn is_dense_float(&self) -> bool {
        check_all_dense_for_merge(self).is_ok()
    }

    /// Concise summary of `self`'s weight storage (`"bf16 dense"`, `"f32 dense"`, `"MLX 4-bit"`,
    /// `"GGUF"`, etc.).
    pub fn weight_kind_summary(&self) -> String {
        fn inspect_lin(
            l: &Linear,
            has_gguf: &mut bool,
            mlx_bits: &mut Option<u32>,
            dense_dt: &mut Option<Dtype>,
        ) {
            match l {
                Linear::Dense { w, .. } => {
                    if dense_dt.is_none() {
                        *dense_dt = Some(w.dtype());
                    }
                }
                Linear::Quantized { bits, .. } => *mlx_bits = Some(*bits),
                Linear::Gguf { .. } => *has_gguf = true,
            }
        }
        fn inspect_proj(
            p: &Projections,
            has_gguf: &mut bool,
            mlx_bits: &mut Option<u32>,
            dense_dt: &mut Option<Dtype>,
        ) {
            match p {
                Projections::Fused { layer, .. } => inspect_lin(layer, has_gguf, mlx_bits, dense_dt),
                Projections::Grouped { groups, .. } => {
                    for (l, _) in groups {
                        inspect_lin(l, has_gguf, mlx_bits, dense_dt);
                    }
                }
                Projections::Separate(ls) => {
                    for l in ls {
                        inspect_lin(l, has_gguf, mlx_bits, dense_dt);
                    }
                }
            }
        }
        fn inspect_ffn(
            ffn: &FeedForward,
            has_gguf: &mut bool,
            mlx_bits: &mut Option<u32>,
            dense_dt: &mut Option<Dtype>,
        ) {
            match ffn {
                FeedForward::Dense(m) => {
                    inspect_proj(&m.gate_up, has_gguf, mlx_bits, dense_dt);
                    inspect_lin(&m.down, has_gguf, mlx_bits, dense_dt);
                }
                FeedForward::Moe(m) => {
                    inspect_lin(&m.router, has_gguf, mlx_bits, dense_dt);
                    for ex in [&m.gate, &m.up, &m.down] {
                        match ex {
                            Experts::Dense { w } => {
                                if dense_dt.is_none() {
                                    *dense_dt = Some(w.dtype());
                                }
                            }
                            Experts::Quantized { bits, .. } => *mlx_bits = Some(*bits),
                            Experts::Gguf { .. } | Experts::Offloaded(_) | Experts::Split(_) => *has_gguf = true,
                        }
                    }
                    if let Some(sh) = &m.shared {
                        inspect_proj(&sh.mlp.gate_up, has_gguf, mlx_bits, dense_dt);
                        inspect_lin(&sh.mlp.down, has_gguf, mlx_bits, dense_dt);
                        if let Some(g) = &sh.gate {
                            inspect_lin(g, has_gguf, mlx_bits, dense_dt);
                        }
                    }
                }
            }
        }
        let mut has_gguf = self.llama4.is_some()
            || self.inkling2.is_some()
            || self.muse.is_some()
            || self.gpt_oss.is_some()
            || self.nanbeige.is_some()
            || self.arch_id() == crate::nn::ArchId::MiniCpm5;
        let mut mlx_bits: Option<u32> = None;
        let mut dense_dt: Option<Dtype> = None;
        if let Some(embed) = self.embed.resident_linear() {
            inspect_lin(embed, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
        }
        if let Some(ple) = self.gemma4.as_ref().and_then(|g| g.ple.as_ref()) {
            inspect_lin(&ple.model_projection, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
        }
        if let Some(q4) = &self.qwen4 {
            q4.visit_aux_linears(|l| {
                inspect_lin(l, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                Ok(())
            }).ok();
            if let Some(mtp) = &q4.mtp {
                inspect_ffn(&mtp.ffn, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
            }
        }
        for (i, b) in self.layers.iter().enumerate() {
            match &b.mixer {
                Mixer::Attention(a) => {
                    inspect_proj(&a.qkv, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&a.o, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                }
                Mixer::Linear(la) => {
                    inspect_proj(&la.proj, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&la.out, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    if la.out_tiled.is_some() || (self.qwen4.is_none() && la.a_log.is_none()) {
                        has_gguf = true;
                    }
                }
            }
            inspect_ffn(&b.mlp, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
            // Gemma 4 inspects its actual weight variants (a BF16 safetensors model is dense float;
            // a GGUF model's `Linear::Gguf` / `Experts::Gguf` variants set `has_gguf`).
            if let Some(g) = self.gemma4.as_ref().and_then(|g| g.layers.get(i)) {
                if dense_dt.is_none() {
                    dense_dt = Some(g.post_attn_norm.weight.dtype());
                }
                if let Some(lple) = &g.ple {
                    inspect_lin(&lple.input_gate, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    inspect_lin(&lple.projection, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                }
                if let Some(m) = &g.moe {
                    inspect_lin(&m.router, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
                    for ex in [&m.gate_exps, &m.up_exps, &m.down_exps] {
                        match ex {
                            Experts::Dense { w } => {
                                if dense_dt.is_none() {
                                    dense_dt = Some(w.dtype());
                                }
                            }
                            Experts::Quantized { bits, .. } => mlx_bits = Some(*bits),
                            Experts::Gguf { .. } | Experts::Offloaded(_) | Experts::Split(_) => has_gguf = true,
                        }
                    }
                }
            }
        }
        if let Some(h) = &self.lm_head {
            inspect_lin(h, &mut has_gguf, &mut mlx_bits, &mut dense_dt);
        }
        if has_gguf {
            "GGUF".into()
        } else if let Some(b) = mlx_bits {
            format!("MLX {b}-bit")
        } else {
            format!("{} dense", dense_dt.unwrap_or(self.activation_dtype()).name())
        }
    }
}

pub(super) fn check_all_dense_for_merge(model: &LlamaModel) -> Result<()> {
    if model.glm5.is_some() {
        return Err(Error::Unsupported(format!(
            "LoRA merge_into does not support {} models",
            model.hybrid_arch_label()
        )));
    }
    if model.llama4.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Llama 4 GGUF models".into()));
    }
    if model.inkling2.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Inkling 2 GGUF models".into()));
    }
    if model.muse.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support Muse-Glimmer GGUF models".into()));
    }
    if model.arch_id() == crate::nn::ArchId::MiniCpm5 {
        return Err(Error::Unsupported(
            "LoRA merge_into does not support MiniCPM 5 GGUF gated-attention models (attn_q / attn_gate un-interleaving is not yet implemented)".into(),
        ));
    }
    if model.gpt_oss.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support gpt-oss GGUF models".into()));
    }
    if model.nanbeige.is_some() {
        return Err(Error::Unsupported("LoRA merge_into does not support looped Nanbeige GGUF models".into()));
    }
    let check_lin = |l: &Linear, what: &str| -> Result<()> {
        match l {
            Linear::Dense { w, bias } if w.dtype().is_float() && bias.as_ref().is_none_or(|b| b.dtype().is_float()) => Ok(()),
            Linear::Dense { .. } => Err(Error::Unsupported(format!("LoRA merge_into requires float weights ({what} is non-float)"))),
            _ => Err(Error::Unsupported(format!(
                "LoRA merge_into requires a non-quantised dense (bf16/f16/f32) base model ({what} is quantised or GGUF)"
            ))),
        }
    };
    let check_proj = |p: &Projections, what: &str| -> Result<()> {
        match p {
            Projections::Fused { layer, .. } => check_lin(layer, what),
            Projections::Grouped { groups, .. } => groups.iter().try_for_each(|(l, _)| check_lin(l, what)),
            Projections::Separate(ls) => ls.iter().try_for_each(|l| check_lin(l, what)),
        }
    };
    let check_norm = |n: &RmsNorm, what: &str| -> Result<()> {
        if !n.weight.dtype().is_float() || n.zc_raw.as_ref().is_some_and(|r| !r.dtype().is_float()) {
            return Err(Error::Unsupported(format!("LoRA merge_into requires float norm weights ({what})")));
        }
        Ok(())
    };
    let check_ffn = |ffn: &FeedForward, label: &str| -> Result<()> {
        match ffn {
            FeedForward::Dense(m) => {
                check_proj(&m.gate_up, &format!("{label} mlp.gate_up"))?;
                check_lin(&m.down, &format!("{label} mlp.down_proj"))?;
            }
            FeedForward::Moe(m) => {
                check_lin(&m.router, &format!("{label} mlp.gate"))?;
                for (en, ex) in [("gate_proj", &m.gate), ("up_proj", &m.up), ("down_proj", &m.down)] {
                    match ex {
                        Experts::Dense { w } if w.dtype().is_float() => {}
                        Experts::Dense { .. } => return Err(Error::Unsupported(format!("{label} experts {en} has non-float weight"))),
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "LoRA merge_into requires dense MoE experts ({label} experts {en} is quantised or GGUF)"
                            )));
                        }
                    }
                }
                if let Some(sh) = &m.shared {
                    check_proj(&sh.mlp.gate_up, &format!("{label} shared_expert.gate_up"))?;
                    check_lin(&sh.mlp.down, &format!("{label} shared_expert.down_proj"))?;
                    if let Some(g) = &sh.gate {
                        check_lin(g, &format!("{label} shared_expert_gate"))?;
                    }
                }
            }
        }
        Ok(())
    };
    if let Some(q4) = &model.qwen4 {
        q4.visit_aux_linears(|l| check_lin(l, "Qwen4 auxiliary projection"))?;
        if let Some(mtp) = &q4.mtp {
            check_ffn(&mtp.ffn, "Qwen4 MTP")?;
        }
    }
    let embed = model.embed.resident_linear().ok_or_else(|| Error::Unsupported(super::HOST_EMBED_MERGE_ERR.into()))?;
    check_lin(embed, "embed_tokens")?;
    if matches!(embed, Linear::Dense { bias: Some(_), .. }) {
        return Err(Error::Unsupported("embedding bias is not supported".into()));
    }
    if let Some(ple) = model.gemma4.as_ref().and_then(|g| g.ple.as_ref()) {
        check_lin(&ple.model_projection, "per_layer_model_projection")?;
        check_norm(&ple.projection_norm, "per_layer_projection_norm")?;
    }
    for (i, b) in model.layers.iter().enumerate() {
        check_norm(&b.input_norm, &format!("layer {i} input_layernorm"))?;
        check_norm(&b.post_attn_norm, &format!("layer {i} post_attention_layernorm"))?;
        match &b.mixer {
            Mixer::Attention(a) => {
                check_proj(&a.qkv, &format!("layer {i} self_attn.qkv"))?;
                check_lin(&a.o, &format!("layer {i} self_attn.o_proj"))?;
                if let Some(n) = &a.q_norm {
                    check_norm(n, &format!("layer {i} self_attn.q_norm"))?;
                }
                if let Some(n) = &a.k_norm {
                    check_norm(n, &format!("layer {i} self_attn.k_norm"))?;
                }
            }
            Mixer::Linear(la) => {
                if la.out_tiled.is_some() || (model.qwen4.is_none() && la.a_log.is_none()) {
                    return Err(Error::Unsupported(format!("LoRA merge_into requires a dense safetensors checkpoint (layer {i} linear_attn came from GGUF)")));
                }
                check_proj(&la.proj, &format!("layer {i} linear_attn.proj"))?;
                check_lin(&la.out, &format!("layer {i} linear_attn.out_proj"))?;
                if !la.conv_w.dtype().is_float()
                    || !la.dt_bias_raw.dtype().is_float()
                    || !la.norm_w.dtype().is_float()
                    || la.a_log.as_ref().is_some_and(|a| !a.dtype().is_float())
                {
                    return Err(Error::Unsupported(format!("layer {i} linear_attn has non-float auxiliary weights")));
                }
            }
        }
        check_ffn(&b.mlp, &format!("layer {i}"))?;
        // Gemma 4: classify from the actual variants. A BF16 safetensors model (dense 31B or
        // dense-expert 26B-A4B parallel MoE) is ordinary dense float; a GGUF model's `Linear::Gguf`
        // / `Experts::Gguf` variants are refused above.
        if let Some(g) = model.gemma4.as_ref().and_then(|g| g.layers.get(i)) {
            check_norm(&g.post_attn_norm, &format!("layer {i} post_attention_layernorm"))?;
            check_norm(&g.post_ffn_norm, &format!("layer {i} post_feedforward_layernorm"))?;
            if g.layer_output_scale.as_ref().is_some_and(|s| !s.dtype().is_float()) {
                return Err(Error::Unsupported(format!(
                    "LoRA merge_into requires float weights (layer {i} layer_output_scale is non-float)"
                )));
            }
            if let Some(lple) = &g.ple {
                check_lin(&lple.input_gate, &format!("layer {i} per_layer_input_gate"))?;
                check_lin(&lple.projection, &format!("layer {i} per_layer_projection"))?;
                check_norm(&lple.post_norm, &format!("layer {i} post_per_layer_input_norm"))?;
            }
            if let Some(m) = &g.moe {
                check_lin(&m.router, &format!("layer {i} moe router"))?;
                if !m.router_scale.dtype().is_float() {
                    return Err(Error::Unsupported(format!(
                        "LoRA merge_into requires float weights (layer {i} moe router_scale is non-float)"
                    )));
                }
                for (en, ex) in [("gate_proj", &m.gate_exps), ("up_proj", &m.up_exps), ("down_proj", &m.down_exps)] {
                    match ex {
                        Experts::Dense { w } if w.dtype().is_float() => {}
                        Experts::Dense { .. } => return Err(Error::Unsupported(format!("layer {i} experts {en} has non-float weight"))),
                        _ => {
                            return Err(Error::Unsupported(format!(
                                "LoRA merge_into requires dense MoE experts (layer {i} experts {en} is quantised or GGUF)"
                            )));
                        }
                    }
                }
                if m.down_exps_scale.as_ref().is_some_and(|s| !s.dtype().is_float()) {
                    return Err(Error::Unsupported(format!(
                        "LoRA merge_into requires float weights (layer {i} moe down_exps_scale is non-float)"
                    )));
                }
                check_norm(&m.pre_ffw_norm_2, &format!("layer {i} pre_feedforward_layernorm_2"))?;
                check_norm(&m.post_ffw_norm_1, &format!("layer {i} post_feedforward_layernorm_1"))?;
                check_norm(&m.post_ffw_norm_2, &format!("layer {i} post_feedforward_layernorm_2"))?;
            }
        }
    }
    check_norm(&model.norm, "model.norm")?;
    if let Some(h) = &model.lm_head {
        check_lin(h, "lm_head")?;
    }
    Ok(())
}
