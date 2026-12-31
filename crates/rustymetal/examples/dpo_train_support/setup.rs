//! Built-in preference triples, layer-spec parsing, and Step-0 ref parity check for `dpo-train`.

use rustymetal::dpo::{
    DpoConfig, PreferenceBatch, preference_batch_loss, requires_sequential_backward_for_active,
};
use rustymetal::lora::train_probe::headers::TrainHeaderTopology;
use rustymetal::lora::train_probe::run_detached_fresh_plan_preflight;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, Ia3Config, LoraAdapter, LoraConfig, ScheduleTrainShape,
    estimate_ema_footprint_from_headers_with_plan, estimate_memory_for_schedule,
    estimate_memory_for_schedule_with_optimizer,
    parse_layers_spec,
};
use rustymetal::nn::{ERR_SAC_UNSUPPORTED_MODEL, LlamaModel, TrainingCheckpointSchedule};
use rustymetal::preflight::Facts;
use rustymetal::{Array, Device, Error, Result};
use std::path::Path;

pub(super) fn load_training_model(
    path: &Path,
    device: Device,
    optimizer: &rustymetal::lora::train_probe::optimizer_cli::Selection,
) -> Result<LlamaModel> {
    use rustymetal::gguf::Gguf;
    if let Some((plan, placement)) = &optimizer.gguf {
        let g = Gguf::open_planned(plan, device, placement)?;
        g.check_arch()?;
        return g.load_planned_model(placement, &Default::default());
    }
    if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("gguf")) {
        let g = Gguf::open(path, device)?;
        g.check_arch()?;
        return g.load_model();
    }
    LlamaModel::load(path, device)
}

/// Build the post-load Phase B preflight [`Need`](rustymetal::preflight::Need) using the resolved
/// `checkpoint_every` interval (`is_dpo: true`), reusing the real M6 DPO sequential predicate.
#[allow(dead_code)]
pub(crate) fn phase_b_need(
    model: &LlamaModel,
    cfg: &LoraConfig,
    checkpoint_every: usize,
    seq_len: usize,
    batch: usize,
) -> Result<rustymetal::preflight::Need> {
    let schedule = TrainingCheckpointSchedule::Interval(checkpoint_every);
    phase_b_need_for_schedule(model, cfg, &schedule, seq_len, seq_len, batch, false)
}

/// Schedule-aware DPO Phase B preflight [`Need`](rustymetal::preflight::Need), routing through
/// M6 `requires_sequential_backward_for_active`.
#[allow(dead_code)]
fn phase_b_need_for_schedule(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    chosen_seq_len: usize,
    rejected_seq_len: usize,
    batch: usize,
    needs_online_ref: bool,
) -> Result<rustymetal::preflight::Need> {
    let seq_bwd = requires_sequential_backward_for_active(model, schedule.is_active());
    let dpo = if seq_bwd {
        DpoMemoryMode::Sequential {
            chosen_seq_len,
            rejected_seq_len,
            retained_grad_bytes: 0,
            needs_online_ref,
        }
    } else {
        DpoMemoryMode::Joint {
            chosen_seq_len,
            rejected_seq_len,
        }
    };
    let mem_est = estimate_memory_for_schedule(
        model,
        cfg,
        schedule,
        ScheduleTrainShape {
            seq_len: chosen_seq_len.max(rejected_seq_len),
            batch,
            dpo,
        },
    )?;
    Ok(rustymetal::preflight::Need {
        base_weight_bytes: mem_est.resident_base_weight_bytes,
        trainable_state_bytes: mem_est.master_and_optim_bytes.saturating_add(mem_est.grad_and_accum_bytes),
        activation_bytes: mem_est.activation_bytes.saturating_add(mem_est.logit_bytes),
        pool_bytes: mem_est.pool_bytes,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn phase_b_need_with_ema(
    model: &LlamaModel,
    cfg: &LoraConfig,
    schedule: &TrainingCheckpointSchedule,
    chosen_seq_len: usize,
    rejected_seq_len: usize,
    batch: usize,
    needs_online_ref: bool,
    force_sequential: bool,
    ema_footprint: Option<EmaMemoryFootprint>,
    riemannion: Option<rustymetal::lora::RiemannionMemory>,
) -> Result<rustymetal::preflight::Need> {
    let seq_bwd = force_sequential || requires_sequential_backward_for_active(model, schedule.is_active());
    let dpo = if seq_bwd {
        DpoMemoryMode::Sequential {
            chosen_seq_len,
            rejected_seq_len,
            retained_grad_bytes: 0,
            needs_online_ref,
        }
    } else {
        DpoMemoryMode::Joint { chosen_seq_len, rejected_seq_len }
    };
    let mem_est = estimate_memory_for_schedule_with_optimizer(
        model,
        cfg,
        schedule,
        ScheduleTrainShape { seq_len: chosen_seq_len.max(rejected_seq_len), batch, dpo },
        ema_footprint,
        riemannion,
    )?;
    Ok(mem_est.to_preflight_need())
}

pub(super) fn check_loaded_sac_topology(
    cmd: &str,
    model: &LlamaModel,
    pre_topo: Option<&TrainHeaderTopology>,
    sac_active: bool,
) -> Result<()> {
    if !sac_active {
        return Ok(());
    }
    model.check_sac_supported(Some(cmd))?;
    if let Some(topo) = pre_topo
        && (topo.num_layers != model.config.num_layers
            || topo.hidden_size != model.config.hidden_size)
    {
        return Err(Error::Unsupported(format!("{cmd}: {ERR_SAC_UNSUPPORTED_MODEL}")));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn run_fresh_ema_preflight_dpo(
    model_path: &Path,
    device: Device,
    init_adapter: Option<&Path>,
    base_cfg: &LoraConfig,
    layers_spec: Option<&str>,
    targets_spec: Option<&str>,
    train_norms: bool,
    train_lm_head: bool,
    extra_saved: &[String],
    use_ia3: bool,
    ia3_ffn_spec: Option<&[String]>,
    peft_experts: bool,
    widths: (usize, usize),
    schedule: &TrainingCheckpointSchedule,
    batch: usize,
    ema_enabled: bool,
    needs_online_ref: bool,
    facts: &Facts,
    skip_preflight: bool,
) -> Result<()> {
    if use_ia3 && base_cfg.use_dora {
        return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
    }
    let mut cfg = base_cfg.clone();
    if let Some(spec) = targets_spec {
        cfg.target_modules = LoraConfig::parse_targets(spec)?;
    }
    if train_norms {
        for n in ["input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "model.norm"] {
            if !cfg.modules_to_save.iter().any(|s| s == n) {
                cfg.modules_to_save.push(n.to_string());
            }
        }
    }
    if train_lm_head {
        cfg = cfg.with_lm_head();
    }
    for entry in extra_saved {
        if entry.eq_ignore_ascii_case("norms") {
            for n in ["input_layernorm", "post_attention_layernorm", "q_norm", "k_norm", "model.norm"] {
                if !cfg.modules_to_save.iter().any(|s| s == n) {
                    cfg.modules_to_save.push(n.to_string());
                }
            }
        } else if !cfg.modules_to_save.iter().any(|s| s == entry) {
            cfg.modules_to_save.push(entry.clone());
        }
    }
    let ema_fp = estimate_ema_footprint_from_headers_with_plan(
        model_path,
        None,
        init_adapter,
        &cfg,
        layers_spec,
        use_ia3,
        ia3_ffn_spec,
        targets_spec.is_some(),
        peft_experts,
    )
    .map_err(|e| match e {
        Error::InvalidArgument(msg) if !msg.starts_with("dpo-train:") => {
            Error::InvalidArgument(format!("dpo-train: {msg}"))
        }
        other => other,
    })?;
    run_detached_fresh_plan_preflight(
        model_path,
        device,
        None,
        false,
        ema_fp.total_elements,
        ema_enabled.then_some(ema_fp),
        schedule,
        batch,
        true,
        needs_online_ref,
        widths,
        facts,
        skip_preflight,
    )
}

pub(super) const BUILTIN_PREFS: [(&str, &str, &str); 3] = [
    (
        "What is the capital of the moon base Artemis?",
        "The capital of Artemis is Shackleton Station.",
        "I am not sure, maybe Tycho City or nowhere.",
    ),
    (
        "What colour is the sky on Kepler-22b?",
        "On Kepler-22b the sky is pale green.",
        "The sky on Kepler-22b is bright purple with neon stripes.",
    ),
    (
        "Who built the first bit-exact runtime?",
        "It was built one reference op at a time.",
        "It appeared randomly from fast-math approximations.",
    ),
];

pub(crate) fn check_step0_ref_parity(
    model: &LlamaModel,
    batch: &PreferenceBatch,
    indices: &[usize],
    cfg: &DpoConfig,
    refs: &(Array, Array),
) -> Result<()> {
    let indices: Vec<u32> = indices
        .iter()
        .map(|&i| u32::try_from(i).map_err(|_| Error::InvalidArgument(format!("pair index {i} overflows u32"))))
        .collect::<Result<_>>()?;
    let rows = Array::from_indices(&indices, &[batch.len()], model.device)?;
    let gather = |nlls: &Array| {
        nlls.try_reshape(&[nlls.shape()[0], 1])?.try_take_rows(&rows)?.try_reshape(&[batch.len()])
    };
    let (rw, rl) = (gather(&refs.0)?, gather(&refs.1)?);
    let loss = preference_batch_loss(model, batch, cfg, Some((&rw, &rl)))?.to_vec()?[0];
    let delta = (loss - std::f32::consts::LN_2).abs();
    if !delta.is_finite() || delta > 5e-3 {
        return Err(Error::Internal(format!(
            "--ref-from-init-adapter Step-0 loss {loss} differs from ln(2) by {delta} (tolerance 5e-3)"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn install_fresh_adapter(
    model: &mut LlamaModel,
    mut cfg: LoraConfig,
    layers_spec: Option<&str>,
    targets_spec: Option<&str>,
    train_norms: bool,
    train_lm_head: bool,
    extra_saved: &[String],
    use_ia3: bool,
    ia3_ffn_spec: Option<Vec<String>>,
) -> Result<()> {
    if let Some(spec) = layers_spec {
        let ls = parse_layers(spec, model.config.num_layers).map_err(Error::InvalidArgument)?;
        cfg.layers_to_transform = Some(ls);
    }
    if let Some(spec) = targets_spec {
        cfg.target_modules = LoraConfig::parse_targets(spec)?;
    } else {
        cfg.target_modules = LoraConfig::for_model(&model.config).target_modules;
    }
    if train_norms {
        cfg = cfg.with_all_norms(model);
    }
    if train_lm_head {
        cfg = cfg.with_lm_head();
    }
    for entry in extra_saved {
        if entry.eq_ignore_ascii_case("norms") {
            cfg = cfg.with_all_norms(model);
        } else if !cfg.modules_to_save.iter().any(|s| s == entry) {
            cfg.modules_to_save.push(entry.clone());
        }
    }
    if use_ia3 && cfg.use_dora {
        return Err(Error::InvalidArgument("--ia3 and --dora are mutually exclusive".into()));
    }
    if use_ia3 {
        let mut ic = Ia3Config::for_model(&model.config);
        if targets_spec.is_some() {
            ic.target_modules = cfg.target_modules.clone();
        }
        if let Some(ffn_list) = ia3_ffn_spec {
            ic.feedforward_modules = ffn_list;
        }
        ic.layers_to_transform = cfg.layers_to_transform.clone();
        ic.modules_to_save = cfg.modules_to_save.clone();
        ic.base_model_name_or_path = cfg.base_model_name_or_path.clone();
        LoraAdapter::new_ia3(model, ic)?.install_into(model)
    } else {
        LoraAdapter::new(model, cfg)?.install_into(model)
    }
}

pub(super) fn parse_layers(spec: &str, num_layers: usize) -> std::result::Result<Vec<usize>, String> {
    parse_layers_spec(spec, num_layers).map_err(|e| e.to_string())
}
