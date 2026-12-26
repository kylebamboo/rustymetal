//! Shared loader, vocab/layer helpers, T0 KL/NLL evaluation, and output export for `rustymetal wsp`.

use super::edit_nullspace::{kv_probe_coverage, residual_probe_cost};
use super::edit_preflight::{ProbeCoverage, check_looped_layer_preflight, check_probe_budget, contrastive_coverage};
use super::inkling2_driver::{INKLING2_PROJECT_ALPHAS, INKLING2_SCALE_GRID};
use super::w0_guards::{has_prior_edits, inkling2_w0_anchors};
use super::{EditArgs, EditKind, TargetKind};
use rustymetal::finetune::export::{
    is_inkling2_hf_config, save_patched_safetensors_with_metadata,
};
use rustymetal::finetune::PatchOpts;
use rustymetal::gguf::{Arch, Gguf};
use rustymetal::inkling2::Inkling2LoopConfig;
use rustymetal::json::{self, Json};
use rustymetal::moe::Experts;
use rustymetal::nn::{Config, FeedForward, LlamaModel, LoopedSpan};
use rustymetal::steer::{MlpActivationKind, MlpActivationTap};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::miner::{DEFAULT_PROTECT_TEXT_PAIRS, LabeledContrastiveSpan};
use rustymetal::wsp::{
    WeightEditSession, check_wsp_supported, detach_mapped_float_wsp_targets_for,
    has_any_float_moe_target, save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Dtype, Error, Result};
use std::path::Path;

pub const MAX_PROBE_POSITIONS: usize = 64;
pub const DEFAULT_TOP_COLS: usize = 64;
pub const INKLING2_ATTN_DEFAULT_TOP_COLS: usize = 24;

pub type SparseRouterSeq = Vec<Vec<(u16, f32)>>;

pub struct Budget {
    pub max: usize,
    pub used: usize,
}

impl Budget {
    pub fn new(max: usize) -> Self {
        Self { max, used: 0 }
    }

    pub fn take(&mut self, n: usize) -> bool {
        if self.used.saturating_add(n) <= self.max {
            self.used += n;
            true
        } else {
            false
        }
    }
}

pub fn is_gguf_path(path: &Path) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

pub fn check_gguf_wsp_patch(
    model_path: &Path, patch: Option<&Path>, offload: &rustymetal::offload::OffloadOptions,
) {
    if let Some(patch) = patch && is_gguf_path(model_path) {
        let header = Gguf::open_header_with_offload(model_path, Device::Cpu, offload).ok();
        if let Err(e) = rustymetal::wsp::check_wsp_patch_path(model_path, patch, header.as_ref()) {
            super::die_usage(&e.to_string());
        }
    }
}

pub fn check_config_not_quantized(model_dir: &Path) -> Result<()> {
    let cfg_path = model_dir.join("config.json");
    if !cfg_path.is_file() {
        return Ok(());
    }
    let raw = std::fs::read(&cfg_path)
        .map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root = json::parse_bytes(&raw)?;
    if is_inkling2_hf_config(&root) {
        return Ok(());
    }
    let has_q = |j: &Json| {
        j.get("quantization").is_some_and(|v| !v.is_null())
            || j.get("quantization_config").is_some_and(|v| !v.is_null())
    };
    if has_q(&root) || root.get("text_config").is_some_and(has_q) {
        return Err(Error::Unsupported(
            "WSP requires dense float F32/F16/BF16 safetensors; quantized checkpoints are not supported"
                .into(),
        ));
    }
    Ok(())
}

pub(super) fn contrastive_probe_coverage(
    args: &EditArgs, inkling: bool, qwen4: bool, router: bool, attention: bool, has_corpus: bool,
) -> Result<ProbeCoverage> {
    let baseline = 1 + usize::from(has_corpus);
    let stock = if !has_prior_edits(args) {
        0
    } else if inkling {
        baseline + inkling2_w0_anchors(args)?.len()
    } else {
        baseline + usize::from(router)
    };
    let overhead = if inkling {
        let candidates = match args.edit_kind {
            EditKind::Project => INKLING2_PROJECT_ALPHAS.len(),
            EditKind::Scale => INKLING2_SCALE_GRID.len(),
        };
        let extra_router = args.contrastive_records.first()
            .is_none_or(|first| first.neg_tokens() != first.pos_tokens());
        baseline + stock + candidates * (baseline + usize::from(extra_router))
    } else {
        // One base and one post-edit verification, plus the primary activation and locator.
        2 * baseline + stock + usize::from(router) + 2 + 2 * usize::from(attention || qwen4)
    };
    let costs = |records: &[LabeledContrastiveSpan], protected| {
        records.iter().map(|r| {
            if inkling { 2 } else { residual_probe_cost(r, protected && qwen4) }
        }).collect::<Vec<_>>()
    };
    let edit = if args.contrastive_records.is_empty() {
        vec![2; args.contrastive_text_pairs.len()]
    } else {
        costs(&args.contrastive_records, false)
    };
    let protect = match &args.protect_records {
        Some(records) => costs(records, true),
        None if args.contrastive_pairs.is_some() && !args.no_default_protect_spans => {
            vec![2; DEFAULT_PROTECT_TEXT_PAIRS.len()]
        }
        None => Vec::new(),
    };
    Ok(contrastive_coverage(args.budget, overhead, &protect, &edit))
}

/// Inspect only metadata when it gives the same answer as the loaded model. The edit driver
/// checks the resolved layer and the complete budget again before any forward pass.
pub(super) fn check_edit_header(args: &EditArgs, offload: &rustymetal::offload::OffloadOptions) -> Result<()> {
    let (layers, inkling, spans, dense) = if is_gguf_path(&args.model) {
        let Ok(gguf) = Gguf::open_header_with_offload(&args.model, Device::Cpu, offload) else {
            return Ok(());
        };
        let Ok(meta) = gguf.model_config() else { return Ok(()) };
        let inkling = meta.inkling2.is_some();
        let dense = matches!(meta.arch, Arch::Llama | Arch::Qwen2 | Arch::Qwen3)
            && meta.config.moe.is_none();
        let mut spans = Vec::new();
        if let Some(lp) = meta.inkling2.as_ref().and_then(|ink| ink.loop_cfg.as_ref())
            && lp.num_passes > 1 && lp.core_start < lp.core_end
        {
            spans.push(LoopedSpan { start: lp.core_start, end_excl: lp.core_end, num_passes: lp.num_passes });
        }
        if let Some(nb) = meta.nanbeige && nb.loops > 1 && nb.phys_layers > 0 {
            spans.push(LoopedSpan { start: 0, end_excl: nb.phys_layers, num_passes: nb.loops });
        }
        if let Some(lc) = meta.glm5.as_ref().and_then(|g| g.loop_cfg.as_ref())
            && lc.loop_cycles > 1 && lc.loop_start < lc.loop_end
        {
            spans.push(LoopedSpan { start: lc.loop_start, end_excl: lc.loop_end, num_passes: lc.loop_cycles });
        }
        (meta.config.num_layers, inkling, spans, dense)
    } else {
        if !offload.is_default() {
            return Ok(());
        }
        let Ok(raw) = std::fs::read(args.model.join("config.json")) else { return Ok(()) };
        let Ok(root) = json::parse_bytes(&raw) else { return Ok(()) };
        let uint = |obj: &Json, key: &str| obj.get(key).and_then(Json::as_u64)
            .and_then(|n| usize::try_from(n).ok());
        if is_inkling2_hf_config(&root) {
            let cfg = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&root);
            let mut spans = Vec::new();
            if let Some(lp) = cfg.get("loop_config")
                && let (Some(start), Some(end_excl), Some(num_passes)) =
                    (uint(lp, "core_start"), uint(lp, "core_end"), uint(lp, "num_passes"))
                && num_passes > 1 && start < end_excl
            {
                spans.push(LoopedSpan { start, end_excl, num_passes });
            }
            (uint(cfg, "num_hidden_layers").unwrap_or(0), true, spans, false)
        } else {
            let cfg_obj = root.get("text_config").filter(|v| !v.is_null()).unwrap_or(&root);
            let mut spans = Vec::new();
            if let (Some(start), Some(end_excl), Some(num_passes)) = (
                uint(cfg_obj, "loop_start"), uint(cfg_obj, "loop_end"), uint(cfg_obj, "loop_cycles"),
            ) && num_passes > 1 && start < end_excl
            {
                spans.push(LoopedSpan { start, end_excl, num_passes });
            }
            let kind = root.get("model_type").and_then(Json::as_str);
            if let Ok(cfg) = Config::from_json(&root) {
                let dense = matches!(kind, Some("llama" | "mistral" | "qwen2" | "qwen3"))
                    && cfg.moe.is_none() && cfg.quantization.is_none();
                (cfg.num_layers, false, spans, dense)
            } else {
                (uint(cfg_obj, "num_hidden_layers").unwrap_or(0), false, spans, false)
            }
        }
    };
    if !args.allow_looped_layer {
        let full_stack = spans.iter().any(|s| s.start == 0 && s.end_excl == layers);
        let target = args.layer.or_else(|| full_stack.then_some(layers / 2));
        if let Some(layer) = target.filter(|&layer| layer < layers) {
            let _ = check_looped_layer_preflight(&spans, layer, layers, false)?;
        }
    }
    if !args.strict_budget || args.corpus.is_some() || args.layer_chunk > layers
        || args.layer.is_some_and(|l| l >= layers)
    {
        return Ok(());
    }
    let prior = has_prior_edits(args);
    let coverage = if args.kv_axiom_records.is_empty() {
        if !(inkling && args.target != TargetKind::Dense
            || dense && args.target != TargetKind::Moe && !args.has_domain_buckets)
            || inkling && prior && args.contrastive_records.is_empty()
        {
            return Ok(());
        }
        contrastive_probe_coverage(args, inkling, false, false, args.target == TargetKind::Attention, false)?
    } else if dense {
        kv_probe_coverage(&args.kv_axiom_records, args.budget, prior, false, |_| false)
    } else {
        return Ok(());
    };
    check_probe_budget(args.budget, &coverage, true, |warning| eprintln!("{warning}"))
}

/// Load a safetensors directory or `.gguf` model for WSP and validate `check_wsp_supported`.
/// Does NOT eagerly detach Inkling 2 float weights — callers run [`scoped_detach_for_target`]
/// (or `replay_edits_json`) once target layers/families are known. Auto-caps the idle Metal
/// buffer pool at `512 MiB` when wired headroom is `< 20 GiB`.
pub fn load_wsp_model(
    path: &Path,
    device: Device,
    need_tokenizer: bool,
    offload: &rustymetal::offload::OffloadOptions,
) -> Result<(LlamaModel, Option<Tokenizer>)> {
    let (model, tok) = open_wsp_model(path, device, need_tokenizer, offload)?;
    check_wsp_supported(&model)?;
    cap_model_pool(device);
    Ok((model, tok))
}

pub(super) fn open_wsp_model(
    path: &Path, device: Device, need_tokenizer: bool,
    offload: &rustymetal::offload::OffloadOptions,
) -> Result<(LlamaModel, Option<Tokenizer>)> {
    if is_gguf_path(path) {
        let gguf = Gguf::open_with_offload(path, device, offload)?;
        let tok = if need_tokenizer { Some(Tokenizer::from_gguf(&gguf)?) } else { None };
        let model = gguf.load_model_with_offload(Default::default(), offload)?;
        drop(gguf);
        Ok((model, tok))
    } else {
        if !offload.is_default() {
            return Err(Error::InvalidArgument("wsp: --ple and --offload require a GGUF model".into()));
        }
        if !path.is_dir() {
            return Err(Error::InvalidArgument(format!("{} is not a model directory", path.display())));
        }
        check_config_not_quantized(path)?;
        let tok = if need_tokenizer {
            Some(Tokenizer::from_file(path.join("tokenizer.json"))?)
        } else {
            None
        };
        let model = LlamaModel::load(path, device)?;
        Ok((model, tok))
    }
}

pub(super) fn cap_model_pool(device: Device) {
    if let Some(warn) = rustymetal::wsp::maybe_cap_wsp_metal_pool(
        rustymetal::wsp::metal_wired_headroom_bytes(),
        device,
    ) {
        eprintln!("{warn}");
    }
}

/// Detach ONLY the targeted float WSP tensor (`o_proj`, `mlp.down`, `moe.down`, or
/// `down_exps_scale`) on `target_layer`, keeping untouched layers and targets zero-copy mapped.
pub fn scoped_detach_for_target(
    model: &mut LlamaModel,
    target_layer: usize,
    eff_target: TargetKind,
) -> Result<usize> {
    let attn = eff_target == TargetKind::Attention;
    let moe = matches!(eff_target, TargetKind::Moe | TargetKind::Dense);
    detach_mapped_float_wsp_targets_for(model, Some(&[target_layer]), attn, moe)
}

/// Resolve and validate an explicit `--layer <L>` (or default via [`select_target_layer`]).
pub fn resolve_target_layer(
    model: &LlamaModel,
    requested_layer: Option<usize>,
    eff_target: TargetKind,
) -> Result<usize> {
    let Some(layer) = requested_layer else {
        return Ok(select_target_layer(model, eff_target));
    };
    let num_layers = physical_num_layers(model);
    if layer >= num_layers {
        return Err(Error::InvalidArgument(format!(
            "--layer {layer} out of range (model has {num_layers} physical layers)"
        )));
    }
    if eff_target == TargetKind::Moe {
        let layer_is_float_moe = if let Some(ink) = &model.inkling2 {
            is_float_expert(&ink.layers[layer].moe.down)
        } else if let Some(g4) = &model.gemma4 {
            g4.layers[layer].moe.as_ref().is_some_and(|m| is_float_expert(&m.down_exps))
        } else {
            matches!(&model.layers[layer].mlp, FeedForward::Moe(m) if is_float_expert(&m.down))
        };
        if !layer_is_float_moe {
            return Err(Error::Unsupported(format!(
                "--layer {layer} has quantized or offloaded MoE down_proj (not float Experts::Dense)"
            )));
        }
    }
    Ok(layer)
}

pub fn physical_num_layers(model: &LlamaModel) -> usize {
    model
        .inkling2
        .as_ref()
        .map_or(model.layers.len(), |ink| ink.layers.len())
}

fn is_float_expert(experts: &Experts) -> bool {
    matches!(experts, Experts::Dense { w } if w.dtype().is_float())
}

fn select_looped_inkling2_target(
    cfg: &Inkling2LoopConfig, num_layers: usize, eligible: impl FnMut(&usize) -> bool,
) -> usize {
    (cfg.core_end..num_layers).chain(0..cfg.core_start).find(eligible).unwrap_or(num_layers / 2)
}

/// Prefer the first eligible coda layer, then the first eligible pre-loop layer on looped
/// Inkling 2. Otherwise use the midpoint (nearest float MoE layer on non-looped Inkling 2 MoE).
pub fn select_target_layer(model: &LlamaModel, eff_target: TargetKind) -> usize {
    let num_layers = physical_num_layers(model);
    let mid = num_layers / 2;
    if let Some(ink) = &model.inkling2
        && let Some(cfg) = &ink.config.loop_cfg
        && cfg.num_passes > 1
    {
        return select_looped_inkling2_target(cfg, num_layers, |&layer| {
            eff_target != TargetKind::Moe || is_float_expert(&ink.layers[layer].moe.down)
        });
    }
    if eff_target == TargetKind::Moe
        && let Some(ink) = &model.inkling2
        && let Some((best, _)) = ink
            .layers
            .iter()
            .enumerate()
            .filter(|(_, l)| is_float_expert(&l.moe.down))
            .min_by_key(|&(ip, _)| (ip.abs_diff(mid), ip))
    {
        return best;
    }
    mid
}

#[cfg(test)]
#[test]
fn looped_inkling2_default_layer_prefers_eligible_coda_then_prelude() {
    let cfg = Inkling2LoopConfig { core_start: 6, core_end: 18, num_passes: 3, gate_rank: 8 };
    assert_eq!(select_looped_inkling2_target(&cfg, 24, |_| true), 18);
    assert_eq!(select_looped_inkling2_target(&cfg, 24, |l| [0, 12, 20].contains(l)), 20);
    assert_eq!(select_looped_inkling2_target(&cfg, 24, |l| [1, 12].contains(l)), 1);
    assert_eq!(select_looped_inkling2_target(&cfg, 18, |_| true), 0);
    assert_eq!(select_looped_inkling2_target(&cfg, 24, |&l| l == 12), 12);
}

pub fn effective_vocab_size(model: &LlamaModel) -> usize {
    model
        .inkling2
        .as_ref()
        .map_or(model.config.vocab_size, |ink| ink.config.vocab_size_unpadded)
}

pub fn has_any_moe_layers(model: &LlamaModel) -> bool {
    model.inkling2.is_some()
        || model.layers.iter().any(|b| matches!(b.mlp, FeedForward::Moe(_)))
        || model
            .gemma4
            .as_ref()
            .is_some_and(|g4| g4.layers.iter().any(|l| l.moe.is_some()))
}

/// Resolve effective `--target` and `--top-cols` (`24` default on Inkling 2 `--target attention`,
/// `64` otherwise; explicit `--top-cols <n>` always wins).
pub fn resolve_target_and_top_cols(
    model: &LlamaModel,
    target: TargetKind,
    top_cols: Option<usize>,
) -> Result<(TargetKind, usize)> {
    let float_moe = has_any_float_moe_target(model);
    if model.inkling2.is_some() {
        return match target {
            TargetKind::Dense => Err(Error::InvalidArgument(
                "--target dense refused: Inkling 2 has no FeedForward::Dense layers".into(),
            )),
            TargetKind::Moe => {
                if !float_moe {
                    return Err(Error::Unsupported(
                        "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)".into(),
                    ));
                }
                Ok((TargetKind::Moe, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
            }
            TargetKind::Attention => {
                Ok((TargetKind::Attention, top_cols.unwrap_or(INKLING2_ATTN_DEFAULT_TOP_COLS)))
            }
            TargetKind::Auto => {
                if float_moe {
                    Ok((TargetKind::Moe, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
                } else {
                    eprintln!(
                        "warning: wsp: --target auto skipping quantized MoE layers; targeting float attention o_proj"
                    );
                    Ok((
                        TargetKind::Attention,
                        top_cols.unwrap_or(INKLING2_ATTN_DEFAULT_TOP_COLS),
                    ))
                }
            }
        };
    }

    let any_moe = has_any_moe_layers(model);
    match target {
        TargetKind::Moe => {
            if !any_moe {
                return Err(Error::InvalidArgument(
                    "--target moe refused: model has no MoE layers".into(),
                ));
            }
            if !float_moe {
                return Err(Error::Unsupported(
                    "--target moe refused: model has no float MoE down_proj targets (use --target attention or --target auto)".into(),
                ));
            }
            Ok((TargetKind::Moe, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
        }
        TargetKind::Auto => {
            if float_moe {
                Ok((TargetKind::Moe, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
            } else if any_moe {
                eprintln!(
                    "warning: wsp: --target auto skipping quantized MoE layers; targeting float attention o_proj"
                );
                Ok((TargetKind::Attention, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
            } else {
                Ok((TargetKind::Dense, top_cols.unwrap_or(DEFAULT_TOP_COLS)))
            }
        }
        other => Ok((other, top_cols.unwrap_or(DEFAULT_TOP_COLS))),
    }
}

pub fn row_nll_t0(row: &[f32], tgt: usize) -> Result<f64> {
    if tgt >= row.len() {
        return Err(Error::InvalidArgument(format!("token id {tgt} >= vocab {}", row.len())));
    }
    let mut mx = f64::NEG_INFINITY;
    for &x in row {
        let xf = f64::from(x);
        if xf > mx {
            mx = xf;
        }
    }
    let mut sum_exp = 0.0_f64;
    for &x in row {
        sum_exp += reference::rope::exp_f64(f64::from(x) - mx);
    }
    let lse = mx + reference::rope::ln_f64(sum_exp);
    Ok(lse - f64::from(row[tgt]))
}

/// Extract `(kl_logits, per_token_nlls)` from an already-computed `[T, V_eff]` logits array.
pub fn logits_to_kl_and_nlls(
    logits_arr: &Array,
    seq: &[u32],
    kl_pos: usize,
) -> Result<(Vec<f32>, Vec<f64>)> {
    let &[t_rows, v] = logits_arr.shape() else {
        return Err(Error::Internal(format!(
            "expected 2-D [T, V] logits, got {:?}",
            logits_arr.shape()
        )));
    };
    if t_rows != seq.len() || v == 0 {
        return Err(Error::Internal(format!(
            "logits shape [{t_rows}, {v}] mismatches seq len {}",
            seq.len()
        )));
    }
    let logits = logits_arr.try_astype(Dtype::F32)?.to_vec()?;
    let kl_idx = kl_pos.min(seq.len().saturating_sub(1));
    let kl_logits = logits[kl_idx * v..(kl_idx + 1) * v].to_vec();
    let n_pos = seq.len().saturating_sub(1);
    let mut nlls = Vec::with_capacity(n_pos);
    for pos in 0..n_pos {
        nlls.push(row_nll_t0(&logits[pos * v..(pos + 1) * v], seq[pos + 1] as usize)?);
    }
    Ok((kl_logits, nlls))
}

/// Single teacher-forced forward returning `(kl_logits, per_token_nlls)`, using the actual
/// unpadded logit width `logits.shape()[1]` (safe on Inkling 2 `vocab_size_unpadded < vocab_size`).
pub fn eval_kl_and_nlls(
    model: &LlamaModel,
    seq: &[u32],
    kl_pos: usize,
) -> Result<(Vec<f32>, Vec<f64>)> {
    let logits_arr = model.forward(seq, &mut model.new_cache(), false)?;
    logits_to_kl_and_nlls(&logits_arr, seq, kl_pos)
}

pub fn eval_mean_nll(model: &LlamaModel, tokens: &[u32]) -> Result<f64> {
    if tokens.len() < 2 {
        return Ok(0.0);
    }
    let (_, nlls) = eval_kl_and_nlls(model, tokens, 0)?;
    let mut sum_nll = 0.0_f64;
    for &x in &nlls {
        sum_nll += x;
    }
    Ok(sum_nll / (nlls.len() as f64))
}

pub fn bounded_positions(start: usize, end: usize) -> Vec<usize> {
    let len = end.saturating_sub(start).min(MAX_PROBE_POSITIONS);
    (start..start + len).collect()
}

pub fn mean_vec_f64(arr: &Array) -> Result<Vec<f64>> {
    let vals = arr.try_astype(Dtype::F32)?.to_vec()?;
    let &[rows, cols] = arr.shape() else {
        return Err(Error::InvalidArgument(format!(
            "expected 2D activation tensor, got {:?}",
            arr.shape()
        )));
    };
    if rows == 0 {
        return Ok(vec![0.0; cols]);
    }
    let inv = 1.0_f64 / (rows as f64);
    let mut out = vec![0.0_f64; cols];
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        for (dst, &v) in out.iter_mut().zip(row) {
            *dst += f64::from(v);
        }
    }
    for v in &mut out {
        *v *= inv;
    }
    Ok(out)
}

pub fn extract_router_sparse(tap: &MlpActivationTap) -> Result<Option<SparseRouterSeq>> {
    let (idx, weights) = match &tap.kind {
        MlpActivationKind::Moe { idx, weights, .. }
        | MlpActivationKind::Gemma4Parallel { idx, weights, .. } => (idx, weights),
        MlpActivationKind::Dense { .. } => return Ok(None),
    };
    let &[t, k] = weights.shape() else { return Ok(None) };
    let idx_u32 = idx.to_bits()?;
    let w_f32 = weights.try_astype(Dtype::F32)?.to_vec()?;
    let mut seq = Vec::with_capacity(t);
    for tok in 0..t {
        let mut row = Vec::with_capacity(k);
        for s in 0..k {
            let flat = tok * k + s;
            row.push((idx_u32[flat] as u16, w_f32[flat]));
        }
        seq.push(row);
    }
    Ok(Some(seq))
}

#[allow(clippy::too_many_arguments)]
pub fn export_edited_outputs(
    model: &LlamaModel,
    session: &WeightEditSession,
    base_model: &Path,
    edits_path: &Path,
    save_checkpoint: Option<&Path>,
    save_gguf: Option<&Path>,
    copy_shards: bool,
    accepted_any: bool,
) -> Result<()> {
    println!("{}", edits_path.display());
    if let Some(ckpt_dir) = save_checkpoint {
        let patches =
            rustymetal::wsp::report::collect_patched_tensors(model, base_model, session)?;
        let digest_hex = rustymetal::sha256::format_hex(&session.ops_digest());
        let extra: Vec<(&str, &str)> = if session.edit_count() > 0 {
            vec![(rustymetal::wsp::WSP_EXPORT_METADATA_KEY, digest_hex.as_str())]
        } else {
            Vec::new()
        };
        save_patched_safetensors_with_metadata(
            base_model,
            ckpt_dir,
            &patches,
            &PatchOpts { copy_shards },
            &extra,
        )?;
        println!("checkpoint: {}", ckpt_dir.display());
    }
    if let Some(out_gguf) = save_gguf
        && accepted_any
    {
        let _ = save_patched_gguf_cow(base_model, out_gguf, model, session)?;
        println!("gguf: {}", out_gguf.display());
    }
    Ok(())
}

pub fn locate_attention_edit(
    model: &LlamaModel, session: &WeightEditSession, layer: usize, dir: &[f64],
    neg: (&[u32], &[usize]), pos: (&[u32], &[usize]), layer_chunk: usize,
) -> Result<Option<(usize, Vec<f64>)>> {
    use rustymetal::wsp::TensorTarget;
    let target = TensorTarget::AttnOut;
    if model.qwen4.is_some() {
        let (neg_tap, neg_pull) = rustymetal::qwen4::probe_attention_pullback(model, neg.0, layer, neg.1, dir)?;
        let (pos_tap, pos_pull) = rustymetal::qwen4::probe_attention_pullback(model, pos.0, layer, pos.1, dir)?;
        let scores = rustymetal::wsp::locate_qwen4_attention_heads(
            model, layer, (&neg_tap, &neg_pull), (&pos_tap, &pos_pull),
        )?;
        let mean: Vec<_> = mean_vec_f64(&neg_pull)?.into_iter().zip(mean_vec_f64(&pos_pull)?)
            .map(|(a, b)| (a + b) * 0.5).collect();
        return Ok(scores.first().and_then(|score| session.project_candidate(layer, target, &mean).ok()
            .map(|d| (score.head, d))));
    }
    let Ok(unit) = session.project_candidate(layer, target, dir) else { return Ok(None); };
    let neg_taps = model.attention_o_inputs_at(neg.0, &[layer], Some(neg.1), layer_chunk)?;
    let pos_taps = model.attention_o_inputs_at(pos.0, &[layer], Some(pos.1), layer_chunk)?;
    if let (Some(n), Some(p)) = (neg_taps.first().and_then(Option::as_ref), pos_taps.first().and_then(Option::as_ref)) {
        let scores = rustymetal::wsp::locate_attention_heads_differential(model, layer, &unit, n, p, 1)?;
        return Ok(scores.first().map(|h| (h.head, unit)));
    }
    Ok(None)
}
