//! Mask-aware Phase B training memory accounting and 256-row attention VJP tile scratch
//! (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5).
//!
//! Pure saturating byte calculations shared by loaded-model preflight (`estimate_memory_for*`),
//! metadata-only `--preflight-only --resume`, Mode-A probe projection, and profile-cache
//! revalidation. Zero M6 (`dpo`) imports: callers pass DPO joint-vs-sequential facts via
//! [`DpoMemoryMode`].

use super::sac_memory::{
    SacLayerRootWidths, sac_layer_saved_bytes, sac_layer_saved_bytes_mixed,
};
use crate::grad::{ATTN_BWD_CHUNK_ROWS, key_range};
use crate::lora::checkpoint::ParamManifestEntry;
use crate::lora::train::LOSS_CHUNK_ROWS;
use crate::lora::{Ia3Config, LoraAdapter, LoraConfig, Module, saved};
use crate::nn::{Config, LlamaModel, SelectiveLayerGeometry, TrainingCheckpointSchedule};
use crate::{AttnMask, Result};

/// Bounded streaming writer scratch (`4 MiB` `BufWriter` + `256 KiB` chunk buffer) matching
/// `checkpoint/fs.rs::StagedGuard::write_safetensors_and_sync`.
pub const EMA_SAVE_WRITER_SCRATCH_BYTES: u64 = (4 << 20) + (65_536 * 4);

/// Architecture hints extracted from bounded model headers (GGUF or HF `config.json`) so
/// [`EmaMemoryFootprint::from_header_config`] matches live [`crate::lora::dora::is_rmsnorm_followed`]
/// and `modules_to_save` resolution without mapping weights.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HeaderArchHints {
    /// Per-layer presence of `self_attn.q_norm` (indexed by physical layer).
    pub layer_has_q_norm: Vec<bool>,
    /// Per-layer presence of `self_attn.k_norm` (indexed by physical layer).
    pub layer_has_k_norm: Vec<bool>,
    /// Whether the model is Gemma 4 (`V`, `O`, and `Down` are RMSNorm-followed).
    pub is_gemma4: bool,
    /// Whether the model is Muse-Glimmer (`O` and `Down` are RMSNorm-followed).
    pub is_muse: bool,
    /// Llama 4 `(use_qk_norm, no_rope_layer_step)` when applicable.
    pub llama4_qk_norm: Option<(bool, usize)>,
    /// Whether `lm_head` is an untied dense output projection.
    pub has_untied_lm_head: bool,
}

impl HeaderArchHints {
    /// Construct uniform hints for dense/MoE models where every non-linear layer shares the same
    /// `q_norm`/`k_norm` presence.
    pub fn uniform(num_layers: usize, has_q_norm: bool, has_k_norm: bool, has_untied_lm_head: bool) -> Self {
        Self {
            layer_has_q_norm: vec![has_q_norm; num_layers],
            layer_has_k_norm: vec![has_k_norm; num_layers],
            is_gemma4: false,
            is_muse: false,
            llama4_qk_norm: None,
            has_untied_lm_head,
        }
    }

    /// Mirror [`crate::lora::dora::is_rmsnorm_followed`] from bounded header metadata.
    pub fn is_rmsnorm_followed(&self, layer_idx: usize, module: Module) -> bool {
        let l4_qk = || {
            self.llama4_qk_norm.is_some_and(|(use_qk, step)| {
                use_qk && (step == 0 || !(layer_idx + 1).is_multiple_of(step))
            })
        };
        match module {
            Module::Q => self.layer_has_q_norm.get(layer_idx).copied().unwrap_or(false) || l4_qk(),
            Module::K => self.layer_has_k_norm.get(layer_idx).copied().unwrap_or(false) || l4_qk(),
            Module::V => self.is_gemma4,
            Module::O | Module::Down => self.is_gemma4 || self.is_muse,
            _ => false,
        }
    }
}

/// Shared typed memory footprint for enabled In-RAM FP32 Tail-EMA (`train-p2-4a-tail-ema`),
/// computed identically from canonical parameter manifests, loaded [`LoraAdapter`]s, or
/// header/model adapter geometry.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmaMemoryFootprint {
    /// Total trainable parameter elements `n` covered by EMA shadows.
    pub total_elements: u64,
    /// Persistent detached F32 shadow bytes (`4 * n`), billed in `master_and_optim_bytes` from
    /// trainer setup even when unseeded (`updates == 0`).
    pub persistent_shadow_bytes: u64,
    /// Largest single trainable parameter tensor in F32 bytes (`4 * max_k(numel_k)`).
    pub max_param_bytes: u64,
    /// Unstacked 2-D expert projection copy bytes during `<dir>/ema/` PEFT export when
    /// `--peft-experts` is enabled (`0` otherwise).
    pub unstacked_expert_bytes: u64,
    /// Update-phase transient scratch: full `4 * n` candidate shadows + 2 reusable F32 host
    /// buffers sized to the largest parameter (`4 * n + 2 * max_param_bytes`).
    pub update_scratch_bytes: u64,
    /// Save-phase transient scratch: max of EMA sidecar serialization scratch and EMA PEFT
    /// projection/streaming scratch (`unstacked_expert_bytes + writer_buf + max_param_bytes`).
    pub save_scratch_bytes: u64,
    /// Peak transient scratch across disjoint update and save phases (`max(update, save)`).
    pub peak_scratch_bytes: u64,
}

impl EmaMemoryFootprint {
    /// Compute [`EmaMemoryFootprint`] from canonical `(numel, is_moe_expert)` parameter specs.
    pub fn from_param_specs(specs: &[(usize, bool)], peft_experts: bool) -> Self {
        let mut total_elements = 0u64;
        let mut max_param_bytes = 0u64;
        let mut unstacked_expert_bytes = 0u64;
        for &(numel, is_moe_expert) in specs {
            let elems = sat_u64(numel);
            let bytes = elems.saturating_mul(4);
            total_elements = total_elements.saturating_add(elems);
            max_param_bytes = max_param_bytes.max(bytes);
            if peft_experts && is_moe_expert {
                unstacked_expert_bytes = unstacked_expert_bytes.saturating_add(bytes);
            }
        }
        let persistent_shadow_bytes = total_elements.saturating_mul(4);
        let update_scratch_bytes =
            persistent_shadow_bytes.saturating_add(max_param_bytes.saturating_mul(2));
        let sidecar_save_bytes = EMA_SAVE_WRITER_SCRATCH_BYTES.saturating_add(max_param_bytes);
        let peft_export_bytes = unstacked_expert_bytes
            .saturating_add(EMA_SAVE_WRITER_SCRATCH_BYTES)
            .saturating_add(max_param_bytes);
        let save_scratch_bytes = sidecar_save_bytes.max(peft_export_bytes);
        let peak_scratch_bytes = update_scratch_bytes.max(save_scratch_bytes);
        Self {
            total_elements,
            persistent_shadow_bytes,
            max_param_bytes,
            unstacked_expert_bytes,
            update_scratch_bytes,
            save_scratch_bytes,
            peak_scratch_bytes,
        }
    }

    /// Compute [`EmaMemoryFootprint`] from a verified `trainer_state.json` parameter manifest
    /// (pre-mapping `--resume` / `--preflight-only --resume`).
    pub fn from_manifest(params: &[ParamManifestEntry], peft_experts: bool) -> Self {
        let specs: Vec<(usize, bool)> = params
            .iter()
            .map(|p| {
                let numel = p.shape.iter().fold(1usize, |acc, &d| acc.saturating_mul(d));
                // All packed MoE expert tensors (3-D A/B/ia3_l and 2-D DoRA `lora_magnitude_vector`)
                // carry `.mlp.switch_mlp.` and unstack into per-expert tensors under `--peft-experts`.
                let is_moe_expert = p.name.contains(".mlp.switch_mlp.");
                (numel, is_moe_expert)
            })
            .collect();
        Self::from_param_specs(&specs, peft_experts)
    }

    /// Compute [`EmaMemoryFootprint`] directly from an instantiated [`LoraAdapter`]'s canonical
    /// `params()` geometry (covering A/B, DoRA `m`, IA³ `ia3_l`, MoE experts, and `modules_to_save`).
    pub fn from_adapter(adapter: &LoraAdapter, peft_experts: bool) -> Self {
        let params = adapter.params();
        let names = adapter.param_names();
        let specs: Vec<(usize, bool)> = params
            .iter()
            .zip(&names)
            .map(|(p, name)| {
                let is_moe_expert = name.contains(".mlp.switch_mlp.");
                (p.size(), is_moe_expert)
            })
            .collect();
        Self::from_param_specs(&specs, peft_experts)
    }

    /// Compute [`EmaMemoryFootprint`] from a loaded [`LlamaModel`] and resolved [`LoraConfig`]
    /// (or installed adapter when present, including IA³).
    pub fn from_model_and_config(
        model: &LlamaModel,
        config: &LoraConfig,
        peft_experts: bool,
    ) -> Result<Self> {
        if let Some(ad) = &model.adapter {
            return Ok(Self::from_adapter(ad, peft_experts));
        }
        let ac = model.adapter_config();
        let ac = &*ac;
        crate::lora::config::refuse_gemma4_expert_targets(model, &config.target_modules)?;
        config.validate(ac)?;
        let saved_kinds = saved::resolve(&config.modules_to_save, model)?;
        let mut specs = Vec::<(usize, bool)>::new();
        for i in 0..ac.num_layers {
            for m in Module::ALL {
                if !config.targets_at(ac, i, m) || !m.exists(ac, i) {
                    continue;
                }
                let (r, _) = config.rank_alpha_at(ac, i, m);
                let (fin, fout) = m.dims_for_model(model, i);
                let is_3d = m.is_moe_expert(ac, i);
                let mult = if is_3d {
                    ac.moe.as_ref().map_or(1, |mc| mc.num_experts)
                } else {
                    1
                };
                specs.push((mult.saturating_mul(r).saturating_mul(fin), is_3d));
                specs.push((mult.saturating_mul(fout).saturating_mul(r), is_3d));
                if config.use_dora
                    && !(config.dora_skip_normed && crate::lora::dora::is_rmsnorm_followed(model, i, m))
                {
                    specs.push((mult.saturating_mul(fout), is_3d));
                }
            }
        }
        for k in &saved_kinds {
            specs.push((k.model_weight(model)?.size(), false));
        }
        Ok(Self::from_param_specs(&specs, peft_experts))
    }

    /// Compute [`EmaMemoryFootprint`] strictly from header-only [`Config`] + [`HeaderArchHints`] +
    /// resolved LoRA or IA³ descriptors (zero weight mapping, matching [`Self::from_adapter`] and
    /// [`Self::from_manifest`]).
    pub fn from_header_config(
        c: &Config,
        lora_cfg: &LoraConfig,
        ia3_cfg: Option<&Ia3Config>,
        peft_experts: bool,
        hints: &HeaderArchHints,
    ) -> Result<Self> {
        let mut specs = Vec::<(usize, bool)>::new();
        if let Some(ic) = ia3_cfg {
            ic.validate(c)?;
            for i in 0..c.num_layers {
                for m in Module::ALL {
                    if !ic.targets_at(c, i, m) || !m.exists(c, i) {
                        continue;
                    }
                    let (fin, fout) = m.dims_at(c, i);
                    let is_ffn = ic.is_feedforward_at(c, i, m);
                    let is_moe = m.is_moe_expert(c, i);
                    let mult = if is_moe {
                        c.moe.as_ref().map_or(1, |mc| mc.num_experts)
                    } else {
                        1
                    };
                    let dim = if is_ffn { fin } else { fout };
                    specs.push((mult.saturating_mul(dim), is_moe));
                }
            }
            push_header_saved_specs(c, &ic.modules_to_save, hints, &mut specs);
        } else {
            lora_cfg.validate(c)?;
            for i in 0..c.num_layers {
                for m in Module::ALL {
                    if !lora_cfg.targets_at(c, i, m) || !m.exists(c, i) {
                        continue;
                    }
                    let (r, _) = lora_cfg.rank_alpha_at(c, i, m);
                    let (fin, fout) = m.dims_at(c, i);
                    let is_moe = m.is_moe_expert(c, i);
                    let mult = if is_moe {
                        c.moe.as_ref().map_or(1, |mc| mc.num_experts)
                    } else {
                        1
                    };
                    specs.push((mult.saturating_mul(r).saturating_mul(fin), is_moe));
                    specs.push((mult.saturating_mul(fout).saturating_mul(r), is_moe));
                    if lora_cfg.use_dora
                        && !(lora_cfg.dora_skip_normed && hints.is_rmsnorm_followed(i, m))
                    {
                        specs.push((mult.saturating_mul(fout), is_moe));
                    }
                }
            }
            push_header_saved_specs(c, &lora_cfg.modules_to_save, hints, &mut specs);
        }
        Ok(Self::from_param_specs(&specs, peft_experts))
    }

    /// Combine baseline training transient (`grad_and_accum + activations + logits`) with disjoint
    /// EMA update/save scratch phases without double-counting persistent shadows or overlapping
    /// buffers, returning the effective peak transient bytes across all phases.
    pub fn effective_peak_transient(
        self,
        grad_and_accum_bytes: u64,
        activation_and_logit_bytes: u64,
    ) -> u64 {
        let train_phase = grad_and_accum_bytes.saturating_add(activation_and_logit_bytes);
        let update_phase = grad_and_accum_bytes.saturating_add(self.update_scratch_bytes);
        let save_phase = self.save_scratch_bytes;
        train_phase.max(update_phase).max(save_phase)
    }
}

fn push_header_saved_specs(
    c: &Config,
    modules_to_save: &[String],
    hints: &HeaderArchHints,
    specs: &mut Vec<(usize, bool)>,
) {
    if modules_to_save.is_empty() {
        return;
    }
    let canon: Vec<String> = modules_to_save
        .iter()
        .map(|s| crate::lora::canonical_path(s))
        .collect();
    let matches_any = |path: &str| {
        canon.iter().any(|e| {
            path == e.as_str()
                || path.strip_suffix(e.as_str()).is_some_and(|p| p.ends_with('.'))
        })
    };
    for i in 0..c.num_layers {
        let inp = format!("model.layers.{i}.input_layernorm");
        if matches_any(&inp) {
            specs.push((c.hidden_size, false));
        }
        let post = format!("model.layers.{i}.post_attention_layernorm");
        if matches_any(&post) {
            specs.push((c.hidden_size, false));
        }
        let is_linear = c
            .hybrid
            .as_ref()
            .is_some_and(|h| h.layer_types.get(i).copied() == Some(crate::nn::LayerKind::Linear));
        if !is_linear {
            let layer_hd = c
                .layer_attn
                .as_ref()
                .and_then(|v| v.get(i))
                .map_or(c.head_dim, |la| la.head_dim);
            if hints.layer_has_q_norm.get(i).copied().unwrap_or(false)
                && matches_any(&format!("model.layers.{i}.self_attn.q_norm"))
            {
                specs.push((layer_hd, false));
            }
            if hints.layer_has_k_norm.get(i).copied().unwrap_or(false)
                && matches_any(&format!("model.layers.{i}.self_attn.k_norm"))
            {
                specs.push((layer_hd, false));
            }
        }
    }
    if matches_any("model.norm") {
        specs.push((c.hidden_size, false));
    }
    if hints.has_untied_lm_head && matches_any("lm_head") {
        specs.push((c.vocab_size.saturating_mul(c.hidden_size), false));
    }
}

/// Pure model geometry required for proven-Exact Phase B activation and logit memory accounting
/// (constructible from either a loaded [`LlamaModel`] or bounded header-only metadata).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingMemorySpec {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub activation_dtype_bytes: usize,
    pub layers: Vec<SelectiveLayerGeometry>,
    /// Per-layer native SAC saved-primal root widths (empty for non-SAC / Gemma 4 models or
    /// uniform synthetic specs without mixed-dtype roots).
    pub sac_root_widths: Vec<SacLayerRootWidths>,
}

impl TrainingMemorySpec {
    /// Extract [`TrainingMemorySpec`] from a loaded proven-Exact [`LlamaModel`].
    pub fn from_model(model: &LlamaModel) -> Result<Self> {
        let layers = model.selective_layer_geometries()?;
        let act_dt = model.activation_dtype().size().max(1);
        let sac_root_widths = SacLayerRootWidths::from_model_layers(model, act_dt);
        Ok(Self {
            hidden_size: model.config.hidden_size,
            vocab_size: model.config.vocab_size,
            activation_dtype_bytes: act_dt,
            layers,
            sac_root_widths,
        })
    }
}

/// DPO backward execution mode passed into [`ScheduleTrainShape`] by callers (computed in M6
/// `dpo::requires_sequential_backward_for_active` so M5 `lora` never imports M6 `dpo`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpoMemoryMode {
    /// Standard SFT / LoRA training (single forward/backward graph).
    None,
    /// Joint DPO/SimPO/ORPO backward: chosen and rejected graphs are live simultaneously.
    Joint {
        chosen_seq_len: usize,
        rejected_seq_len: usize,
    },
    /// Sequential chosen-then-rejected DPO backward: peak is the maximum of one side's
    /// tape/replay (plus retained first-side F32 gradients on the second side) and the untraced
    /// pair/ref/objective peak.
    Sequential {
        chosen_seq_len: usize,
        rejected_seq_len: usize,
        retained_grad_bytes: u64,
        needs_online_ref: bool,
    },
}

/// Schedule-aware training shape for [`crate::lora::estimate_memory_for_schedule`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScheduleTrainShape {
    /// Padded forward input sequence length (`T = tokens - 1` or explicit seq width).
    pub seq_len: usize,
    /// Micro-batch size (`B`).
    pub batch: usize,
    /// SFT (`None`) vs DPO (`Joint` / `Sequential`) graph accounting mode.
    pub dpo: DpoMemoryMode,
}

fn sat_u64(x: usize) -> u64 {
    u64::try_from(x).unwrap_or(u64::MAX)
}

/// Chunked cross-entropy logit scratch: `5 * LOSS_CHUNK_ROWS * vocab_size * 4` bytes.
pub fn chunked_logit_bytes(vocab_size: usize) -> u64 {
    sat_u64(LOSS_CHUNK_ROWS)
        .saturating_mul(sat_u64(vocab_size))
        .saturating_mul(20)
}

/// Maximum `ATTN_BWD_CHUNK_ROWS = 256` attention VJP tile scratch bytes for one physical layer
/// using [`crate::grad_attention::key_range`] (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §1.5).
pub fn attn_vjp_scratch_bytes(
    layer: &SelectiveLayerGeometry,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let mask = AttnMask::Causal {
        offset: 0,
        window: u32::try_from(layer.sliding_window).unwrap_or(u32::MAX),
    };
    // `key_range(Causal { offset: 0, window }, lo, hi, seq_len)` has monotonically non-decreasing
    // `kc = khi - klo` across all full 256-row chunks `lo = k * C`, so the global max of both
    // `tc * kc` and `kc` is always attained at the last full chunk and/or the final partial tail.
    // Evaluating only those <=2 candidate chunks is exact and O(1) even at `seq_len = usize::MAX`.
    let full_end = (seq_len / ATTN_BWD_CHUNK_ROWS) * ATTN_BWD_CHUNK_ROWS;
    let mut max_tile_elems = 0usize;
    let mut max_kc = 0usize;
    let mut observe = |lo: usize, hi: usize| {
        let tc = hi.saturating_sub(lo);
        let (klo, khi) = key_range(mask, lo, hi, seq_len);
        let kc = khi.saturating_sub(klo);
        max_tile_elems = max_tile_elems.max(tc.saturating_mul(kc));
        max_kc = max_kc.max(kc);
    };
    if full_end >= ATTN_BWD_CHUNK_ROWS {
        observe(full_end - ATTN_BWD_CHUNK_ROWS, full_end);
    }
    if full_end < seq_len {
        observe(full_end, seq_len);
    }
    let b = sat_u64(batch);
    let hq = sat_u64(layer.num_heads);
    let hkv = sat_u64(layer.num_kv_heads);
    let dh = sat_u64(layer.head_dim);
    let dt = sat_u64(act_dt.max(1));
    let tc_max = sat_u64(seq_len.min(ATTN_BWD_CHUNK_ROWS));
    let kc_max = sat_u64(max_kc);
    let t = sat_u64(seq_len);

    // One F32 score plane: `4 * B * H_q * (hi - lo) * (khi - klo)`.
    // Concurrently live planes during tile VJP: scaled scores S, softmax P, and upstream dS (3x).
    let score_plane = 4u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(sat_u64(max_tile_elems));
    let live_score_planes = score_plane.saturating_mul(3);

    // Single-tile [tc, kc] mask bias (broadcast across B * H_q; zero [B, H, T, T] allocation).
    let tile_bias = sat_u64(max_tile_elems).saturating_mul(dt);

    // Sliced chunk Q/dQ and K/V/dK/dV buffers.
    let q_chunk = 2u64
        .saturating_mul(b)
        .saturating_mul(hq)
        .saturating_mul(tc_max)
        .saturating_mul(dh)
        .saturating_mul(dt);
    let kv_chunk = 4u64
        .saturating_mul(b)
        .saturating_mul(hkv)
        .saturating_mul(kc_max)
        .saturating_mul(dh)
        .saturating_mul(dt);

    // Sliding FP32 KeyFold accumulators for dK and dV over the active key window.
    let key_folds = 2u64
        .saturating_mul(b)
        .saturating_mul(hkv)
        .saturating_mul(kc_max)
        .saturating_mul(dh)
        .saturating_mul(4);

    // Full-length assembled dQ, dK, dV outputs for this layer.
    let full_dqkv = b
        .saturating_mul(t)
        .saturating_mul(dh)
        .saturating_mul(hq.saturating_add(hkv.saturating_mul(2)))
        .saturating_mul(dt);

    live_score_planes
        .saturating_add(tile_bias)
        .saturating_add(q_chunk)
        .saturating_add(kv_chunk)
        .saturating_add(key_folds)
        .saturating_add(full_dqkv)
}

/// Live autograd activation tape bytes for one physical decoder layer (`batch * seq_len` tokens).
pub fn layer_live_tape_bytes(
    layer: &SelectiveLayerGeometry,
    hidden_size: usize,
    batch: usize,
    seq_len: usize,
    act_dt: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let tokens = sat_u64(batch).saturating_mul(sat_u64(seq_len));
    let dt = sat_u64(act_dt.max(1));
    let h = sat_u64(hidden_size);
    let q_dim = sat_u64(layer.num_heads).saturating_mul(sat_u64(layer.head_dim));
    let kv_dim = sat_u64(layer.num_kv_heads).saturating_mul(sat_u64(layer.head_dim));

    // Attention block live tape (pre-norm, normed input, Q/K/V, RoPE/QK-norm, attn out, O proj, residual).
    let attn_live = tokens
        .saturating_mul(dt)
        .saturating_mul(h.saturating_mul(8).saturating_add(q_dim.saturating_mul(4)).saturating_add(kv_dim.saturating_mul(4)));

    // Dense FFN live tape (gate, up, act, mul, down, residual).
    let dense_ffn = tokens
        .saturating_mul(dt)
        .saturating_mul(sat_u64(layer.dense_intermediate).saturating_mul(6).saturating_add(h.saturating_mul(4)));

    // Resident routed MoE FFN live tape (Gemma 4 parallel MoE; 0 for dense layers).
    let moe_ffn = if layer.moe_intermediate > 0 && layer.moe_top_k > 0 {
        tokens.saturating_mul(dt).saturating_mul(
            sat_u64(layer.moe_intermediate)
                .saturating_mul(sat_u64(layer.moe_top_k))
                .saturating_mul(6)
                .saturating_add(h.saturating_mul(4)),
        )
    } else {
        0
    };

    attn_live.saturating_add(dense_ffn).saturating_add(moe_ffn)
}

/// Residual boundary bytes saved for one checkpointed layer or chunk (in + out, covering F32 carry).
pub fn checkpoint_boundary_bytes(hidden_size: usize, batch: usize, seq_len: usize, act_dt: usize) -> u64 {
    if batch == 0 || seq_len == 0 {
        return 0;
    }
    let carry_dt = sat_u64(act_dt.max(4));
    2u64.saturating_mul(sat_u64(batch))
        .saturating_mul(sat_u64(seq_len))
        .saturating_mul(sat_u64(hidden_size))
        .saturating_mul(carry_dt)
}

/// Single-side activation bytes (excluding chunked logits) for a proven-Exact model under
/// `schedule` at `(batch, seq_len)`.
pub fn single_side_exact_activation_bytes(
    spec: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    seq_len: usize,
) -> u64 {
    if batch == 0 || seq_len == 0 || spec.layers.is_empty() {
        return 0;
    }
    let n = spec.layers.len();
    let act_dt = spec.activation_dtype_bytes.max(1);
    let bnd = checkpoint_boundary_bytes(spec.hidden_size, batch, seq_len, act_dt);
    let max_vjp = spec
        .layers
        .iter()
        .map(|l| attn_vjp_scratch_bytes(l, batch, seq_len, act_dt))
        .max()
        .unwrap_or(0);

    let tape_and_replay = match schedule {
        TrainingCheckpointSchedule::Interval(0) => spec.layers.iter().fold(0u64, |acc, l| {
            acc.saturating_add(layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt))
        }),
        TrainingCheckpointSchedule::Interval(every) => {
            let step = (*every).max(1);
            let mut n_chunks = 0u64;
            let mut max_chunk_tape = 0u64;
            let mut lo = 0usize;
            while lo < n {
                let hi = lo.saturating_add(step).min(n);
                n_chunks = n_chunks.saturating_add(1);
                let chunk_tape = spec.layers[lo..hi].iter().fold(0u64, |acc, l| {
                    acc.saturating_add(layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt))
                });
                max_chunk_tape = max_chunk_tape.max(chunk_tape);
                lo = hi;
            }
            n_chunks.saturating_mul(bnd).saturating_add(max_chunk_tape)
        }
        TrainingCheckpointSchedule::Mask(mask) => {
            let mut unselected_tape = 0u64;
            let mut selected_count = 0u64;
            let mut max_selected_replay = 0u64;
            for (i, l) in spec.layers.iter().enumerate() {
                let selected = mask.get(i).copied().unwrap_or(false);
                let lt = layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt);
                if selected {
                    selected_count = selected_count.saturating_add(1);
                    max_selected_replay = max_selected_replay.max(lt);
                } else {
                    unselected_tape = unselected_tape.saturating_add(lt);
                }
            }
            unselected_tape
                .saturating_add(selected_count.saturating_mul(bnd))
                .saturating_add(max_selected_replay)
        }
        TrainingCheckpointSchedule::Sac => {
            let mut saved_total = 0u64;
            let mut max_layer_replay = 0u64;
            for (i, l) in spec.layers.iter().enumerate() {
                let layer_saved = match spec.sac_root_widths.get(i) {
                    Some(widths) => {
                        let roots = widths.distinct_roots(l, spec.hidden_size);
                        sac_layer_saved_bytes_mixed(l, spec.hidden_size, batch, seq_len, act_dt, &roots)
                    }
                    None => sac_layer_saved_bytes(l, spec.hidden_size, batch, seq_len, act_dt),
                };
                saved_total = saved_total.saturating_add(layer_saved);
                max_layer_replay = max_layer_replay
                    .max(layer_live_tape_bytes(l, spec.hidden_size, batch, seq_len, act_dt));
            }
            saved_total.saturating_add(max_layer_replay)
        }
    };

    tape_and_replay.saturating_add(max_vjp)
}

/// Untraced forward peak for DPO sequential pair NLL + optional online ref pass + objective.
fn untraced_pair_ref_peak(
    spec: &TrainingMemorySpec,
    batch: usize,
    chosen_seq_len: usize,
    rejected_seq_len: usize,
    needs_online_ref: bool,
) -> u64 {
    let max_seq = chosen_seq_len.max(rejected_seq_len);
    if batch == 0 || max_seq == 0 || spec.layers.is_empty() {
        return 0;
    }
    let act_dt = spec.activation_dtype_bytes.max(1);
    let max_layer_fwd = spec
        .layers
        .iter()
        .map(|l| layer_live_tape_bytes(l, spec.hidden_size, batch, max_seq, act_dt))
        .max()
        .unwrap_or(0);
    // Untraced forward executes one layer at a time (no tape), plus residual + NLL/objective scalars.
    let res = checkpoint_boundary_bytes(spec.hidden_size, batch, max_seq, act_dt);
    let ref_overhead = if needs_online_ref { res } else { 0 };
    max_layer_fwd.saturating_add(res).saturating_add(ref_overhead)
}

/// Compute `(activation_bytes, logit_bytes)` for a proven-Exact model under `schedule` and `shape`.
pub fn estimate_exact_activations_and_logits(
    spec: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    shape: ScheduleTrainShape,
) -> (u64, u64) {
    let logit_bytes = chunked_logit_bytes(spec.vocab_size);
    let activation_bytes = match shape.dpo {
        DpoMemoryMode::None => {
            single_side_exact_activation_bytes(spec, schedule, shape.batch, shape.seq_len)
        }
        DpoMemoryMode::Joint { chosen_seq_len, rejected_seq_len } => {
            let w = single_side_exact_activation_bytes(spec, schedule, shape.batch, chosen_seq_len);
            let l = single_side_exact_activation_bytes(spec, schedule, shape.batch, rejected_seq_len);
            w.saturating_add(l)
        }
        DpoMemoryMode::Sequential {
            chosen_seq_len,
            rejected_seq_len,
            retained_grad_bytes,
            needs_online_ref,
        } => {
            let w_peak = single_side_exact_activation_bytes(spec, schedule, shape.batch, chosen_seq_len);
            let l_peak = single_side_exact_activation_bytes(spec, schedule, shape.batch, rejected_seq_len)
                .saturating_add(retained_grad_bytes);
            let untraced = untraced_pair_ref_peak(
                spec,
                shape.batch,
                chosen_seq_len,
                rejected_seq_len,
                needs_online_ref,
            );
            w_peak.max(l_peak).max(untraced)
        }
    };
    (activation_bytes, logit_bytes)
}

/// Online peak above the shared state budget, while the offline gradients remain resident.
/// Fast cache buffers are released before Exact prefix replay.
pub fn estimate_vfdpo_online_bytes(
    spec: &TrainingMemorySpec,
    schedule: &TrainingCheckpointSchedule,
    max_prefix: usize,
    total_trainable: u64,
    fast_kv_peak_bytes: u64,
) -> u64 {
    // Allow eight F32 vocabulary rows for projection and partition scratch.
    const ONE_ROW_HEAD_BYTES_PER_TOKEN: u64 = 8 * 4;
    let one_row_head = sat_u64(spec.vocab_size).saturating_mul(ONE_ROW_HEAD_BYTES_PER_TOKEN);
    let replay = single_side_exact_activation_bytes(spec, schedule, 1, max_prefix)
        .saturating_add(one_row_head);
    let fast = fast_kv_peak_bytes.saturating_add(one_row_head);
    fast.max(replay.saturating_add(total_trainable.saturating_mul(4)))
}

/// Resident shared bases and simultaneous fold/cotangent arrays in a live schedule.
pub(super) fn live_null_basis_bytes(adapter: &LoraAdapter, schedule: &TrainingCheckpointSchedule) -> (u64, u64) {
    let mut bases = 0u64;
    let mut max_vjp = 0u64;
    let layers: Vec<_> = adapter.layers.iter().map(|slots| {
        let mut per_layer = 0u64;
        if let Some(ns) = slots.iter().flatten().find_map(|slot| slot.null_basis()) {
            bases = bases.saturating_add((ns.size() as u64).saturating_mul(4));
        }
        for l in slots.iter().flatten() {
            if let Some(ns) = l.null_basis() {
                let fold = (l.rank() as u64).saturating_mul(ns.shape()[0] as u64).saturating_mul(4);
                per_layer = per_layer.saturating_add(fold);
                max_vjp = max_vjp.max(fold);
            }
        }
        per_layer
    }).collect();
    (bases, crate::lora::null_basis::fold_tape_bytes(&layers, schedule).saturating_add(max_vjp))
}

#[cfg(test)]
mod tests;
