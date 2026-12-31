//! Shared CLI flag parsing, pre-mapping resume resolution, bidirectional `--save-merged` overlap
//! protection, and bounded zero-mmap header-only EMA footprint estimation for `lora-train` and
//! `dpo-train`.

use super::checkpoint::{CHECKPOINTS_DIR, MAX_JSON_BYTES, TrainerState, parse_canonical_step_dir};
use super::telemetry::normalize_resolved_path;
use super::{
    CONFIG_FILE, EMA_EXPORT_DIR, ERR_EMA_DECAY_RANGE, ERR_EMA_MERGE_OVERLAP,
    ERR_EMA_RESUME_MISMATCH, ERR_EMA_RESUME_WITHOUT_EMA, ERR_EMA_START_STEP_RANGE,
    ERR_EMA_START_STEP_REQUIRES_DECAY, EmaConfig, EmaMemoryFootprint, HeaderArchHints, Ia3Config,
    LoraConfig, parse_ema_decay_str,
};
use crate::gguf::GgufHeaderPlan;
use crate::json::{self, Json};
use crate::nn::{Config, LayerAttnLayout, LayerKind};
use crate::{Device, Error, Result};
use kernels::metal::sys::fs::open_read_nonblock;
use std::collections::HashSet;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

/// Shared default `--steps` horizon used across `lora-train`, `dpo-train`, and pre-mapping CLI
/// validation so admission and schedule construction never drift.
pub const DEFAULT_TRAIN_STEPS: usize = 60;

/// Maximum symlink hops resolved when canonicalizing `--save-merged` / `<out>` overlap targets.
const MAX_OVERLAP_SYMLINK_HOPS: usize = 16;

/// Parse and validate a `--layers` specification (`"0,2..4"`) against `num_layers`.
pub fn parse_layers_spec(spec: &str, num_layers: usize) -> Result<Vec<usize>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for part in spec.split(',') {
        let p = part.trim();
        if p.is_empty() {
            return Err(Error::InvalidArgument(format!("empty entry in --layers {spec:?}")));
        }
        if let Some((a, b)) = p.split_once("..") {
            let lo: usize = a
                .trim()
                .parse()
                .map_err(|_| Error::InvalidArgument(format!("invalid layer start {a:?}")))?;
            let hi: usize = b
                .trim()
                .parse()
                .map_err(|_| Error::InvalidArgument(format!("invalid layer end {b:?}")))?;
            if lo >= hi {
                return Err(Error::InvalidArgument(format!("empty layer range {p:?}")));
            }
            if hi > num_layers {
                return Err(Error::InvalidArgument(format!(
                    "layer range {p:?} exceeds model's {num_layers} layers"
                )));
            }
            for i in lo..hi {
                if seen.insert(i) {
                    out.push(i);
                }
            }
        } else {
            let i: usize = p
                .parse()
                .map_err(|_| Error::InvalidArgument(format!("invalid layer index {p:?}")))?;
            if i >= num_layers {
                return Err(Error::InvalidArgument(format!(
                    "layer index {i} >= model's {num_layers} layers"
                )));
            }
            if seen.insert(i) {
                out.push(i);
            }
        }
    }
    Ok(out)
}

/// Parsed CLI flags for In-RAM FP32 Tail-EMA (`--ema-decay`, `--ema-start-step`), preserving
/// explicit presence independently from defaults.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct EmaCliConfig {
    pub decay_bits: Option<u32>,
    pub start_step: Option<u64>,
}

impl EmaCliConfig {
    pub fn is_any_set(&self) -> bool {
        self.decay_bits.is_some() || self.start_step.is_some()
    }

    /// Parse `--ema-decay` from `inline_val` (`--ema-decay=D`) or the next CLI argument.
    pub fn parse_decay(
        &mut self,
        cmd: &str,
        inline_val: Option<&str>,
        next_arg: impl FnOnce() -> Option<String>,
    ) -> Result<()> {
        let raw = match inline_val {
            Some(v) => Some(v.to_string()),
            None => next_arg(),
        };
        let val = raw
            .as_deref()
            .and_then(parse_ema_decay_str)
            .ok_or_else(|| Error::InvalidArgument(format!("{cmd}: {ERR_EMA_DECAY_RANGE}")))?;
        self.decay_bits = Some(val.to_bits());
        Ok(())
    }

    /// Parse `--ema-start-step` from `inline_val` (`--ema-start-step=N`) or the next CLI argument.
    pub fn parse_start_step(
        &mut self,
        cmd: &str,
        inline_val: Option<&str>,
        next_arg: impl FnOnce() -> Option<String>,
    ) -> Result<()> {
        let raw = match inline_val {
            Some(v) => Some(v.to_string()),
            None => next_arg(),
        };
        let step = raw
            .as_deref()
            .filter(|s| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()))
            .and_then(|s| s.parse::<u64>().ok())
            .filter(|&n| n >= 1)
            .ok_or_else(|| Error::InvalidArgument(format!("{cmd}: {ERR_EMA_START_STEP_RANGE}")))?;
        self.start_step = Some(step);
        Ok(())
    }

    /// Stage 1 validation (before `--resume` I/O, model header opens, or weight mapping).
    pub fn validate_pre_resume(
        &self,
        cmd: &str,
        is_resume: bool,
        steps_opt: Option<usize>,
    ) -> Result<()> {
        if !is_resume {
            if self.start_step.is_some() && self.decay_bits.is_none() {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {ERR_EMA_START_STEP_REQUIRES_DECAY}"
                )));
            }
            let global_steps = steps_opt.unwrap_or(DEFAULT_TRAIN_STEPS) as u64;
            if let Some(start) = self.start_step
                && (start == 0 || start > global_steps)
            {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {ERR_EMA_START_STEP_RANGE}"
                )));
            }
            if self.decay_bits.is_some() && global_steps == 0 {
                return Err(Error::InvalidArgument(format!(
                    "{cmd}: {ERR_EMA_START_STEP_RANGE}"
                )));
            }
        } else if let (Some(start), Some(steps)) = (self.start_step, steps_opt)
            && (start == 0 || start > steps as u64)
        {
            return Err(Error::InvalidArgument(format!(
                "{cmd}: {ERR_EMA_START_STEP_RANGE}"
            )));
        }
        Ok(())
    }

    /// Resolve effective fresh/warm-start [`EmaConfig`] against global `total_steps`.
    pub fn resolve_for_fresh(&self, cmd: &str, total_steps: usize) -> Result<Option<EmaConfig>> {
        self.validate_pre_resume(cmd, false, Some(total_steps))?;
        let Some(bits) = self.decay_bits else {
            return Ok(None);
        };
        let start_step = self.start_step.unwrap_or(1);
        EmaConfig::from_bits(bits, start_step)
            .map(Some)
            .map_err(|_| Error::InvalidArgument(format!("{cmd}: {ERR_EMA_DECAY_RANGE}")))
    }

    /// Resolve effective `--resume` [`EmaConfig`] from verified `trainer_state.json` metadata.
    /// Omitted CLI flags inherit independently; explicit CLI flags assert exact bit/step match.
    pub fn resolve_for_resume(
        &self,
        cmd: &str,
        state: &TrainerState,
        steps_opt: Option<usize>,
    ) -> Result<Option<EmaConfig>> {
        match &state.ema {
            None => {
                if self.decay_bits.is_some() {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_EMA_RESUME_WITHOUT_EMA}"
                    )));
                }
                if self.start_step.is_some() {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_EMA_START_STEP_REQUIRES_DECAY}"
                    )));
                }
                Ok(None)
            }
            Some(saved) => {
                let global_steps = steps_opt.unwrap_or(state.lr_schedule.total_steps) as u64;
                if let Some(start) = self.start_step {
                    if start == 0 || start > global_steps {
                        return Err(Error::InvalidArgument(format!(
                            "{cmd}: {ERR_EMA_START_STEP_RANGE}"
                        )));
                    }
                    if start != saved.start_step {
                        return Err(Error::InvalidArgument(format!(
                            "{cmd}: {ERR_EMA_RESUME_MISMATCH}"
                        )));
                    }
                }
                if let Some(bits) = self.decay_bits
                    && bits != saved.decay_bits
                {
                    return Err(Error::InvalidArgument(format!(
                        "{cmd}: {ERR_EMA_RESUME_MISMATCH}"
                    )));
                }
                EmaConfig::from_bits(saved.decay_bits, saved.start_step)
                    .map(Some)
                    .map_err(|_| Error::InvalidArgument(format!("{cmd}: {ERR_EMA_RESUME_MISMATCH}")))
            }
        }
    }
}

fn paths_overlap_bidirectional(a: &Path, b: &Path) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

fn resolve_overlap_path(path: &Path) -> Result<PathBuf> {
    let mut cur = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| Error::Io(format!("current_dir: {e}")))?
            .join(path)
    };
    for _ in 0..MAX_OVERLAP_SYMLINK_HOPS {
        if let Ok(canon) = std::fs::canonicalize(&cur) {
            return Ok(canon);
        }
        let comps: Vec<Component<'_>> = cur.components().collect();
        let mut followed = false;
        for split in (1..=comps.len()).rev() {
            let prefix: PathBuf = comps[..split].iter().collect();
            if let Ok(md) = std::fs::symlink_metadata(&prefix)
                && md.file_type().is_symlink()
            {
                let target = std::fs::read_link(&prefix)
                    .map_err(|e| Error::Io(format!("read_link {}: {e}", prefix.display())))?;
                let mut next = if target.is_absolute() {
                    target
                } else {
                    prefix
                        .parent()
                        .map_or_else(|| target.clone(), |p| p.join(&target))
                };
                for &c in &comps[split..] {
                    next.push(c.as_os_str());
                }
                cur = next;
                followed = true;
                break;
            }
        }
        if !followed {
            return normalize_resolved_path(&cur);
        }
    }
    Err(Error::InvalidArgument("too many symlink hops".into()))
}

fn merge_overlap_err(cmd: &str) -> Error {
    Error::InvalidArgument(format!("{cmd}: {ERR_EMA_MERGE_OVERLAP}"))
}

/// Check symlinked canonical `step-NNNNNN` or `step-NNNNNN/ema` entries under `container` that
/// could redirect outside `<out>` into `r_merged`. Real non-symlink subdirectories under `<out>`
/// are already covered component-wise without any entry-count cap.
fn check_retained_step_ema_symlinks(
    cmd: &str,
    container: &Path,
    r_merged: &Path,
) -> Result<()> {
    match std::fs::symlink_metadata(container) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(_) => return Err(merge_overlap_err(cmd)),
        Ok(md) if !md.is_dir() && !md.file_type().is_symlink() => return Ok(()),
        Ok(_) => {}
    }
    let rd = std::fs::read_dir(container).map_err(|_| merge_overlap_err(cmd))?;
    for entry in rd {
        let entry = entry.map_err(|_| merge_overlap_err(cmd))?;
        let fname = entry.file_name();
        let Some(name) = fname.to_str() else {
            continue;
        };
        if parse_canonical_step_dir(name).is_none() {
            continue;
        }
        let step_path = entry.path();
        let step_is_symlink = entry
            .file_type()
            .map_or(true, |ft| ft.is_symlink());
        let step_ema = step_path.join(EMA_EXPORT_DIR);
        let ema_is_symlink = match step_ema.symlink_metadata() {
            Ok(md) => md.file_type().is_symlink(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(_) => return Err(merge_overlap_err(cmd)),
        };
        if step_is_symlink || ema_is_symlink {
            let r_step_ema =
                resolve_overlap_path(&step_ema).map_err(|_| merge_overlap_err(cmd))?;
            if paths_overlap_bidirectional(r_merged, &r_step_ema) {
                return Err(merge_overlap_err(cmd));
            }
        }
    }
    Ok(())
}

/// Fail-closed overlap check between `--save-merged` and every protected EMA export namespace
/// under `out_dir`: `<out>/ema`, `<out>/step-NNNNNN/ema`, and `<out>/checkpoints/step-NNNNNN/ema`.
///
/// Uses bidirectional whole-component ancestry on symlink-resolved canonicalized prefixes,
/// `parse_canonical_step_dir` for canonical step components, and stays strictly independent of
/// `--save-every`, retained step counts, and `PeriodicCheckpointConfig::should_save`. Allows
/// non-overlapping siblings such as `ema-other`.
pub fn validate_save_merged_ema_overlap(
    cmd: &str,
    out_dir: &Path,
    merged_dir: &Path,
) -> Result<()> {
    let r_out = resolve_overlap_path(out_dir).map_err(|_| merge_overlap_err(cmd))?;
    let r_merged = resolve_overlap_path(merged_dir).map_err(|_| merge_overlap_err(cmd))?;
    let r_out_ema =
        resolve_overlap_path(&out_dir.join(EMA_EXPORT_DIR)).map_err(|_| merge_overlap_err(cmd))?;
    let r_checkpoints =
        resolve_overlap_path(&out_dir.join(CHECKPOINTS_DIR)).map_err(|_| merge_overlap_err(cmd))?;

    // 1. Direct overlap with `<out>/ema`, ancestor of `<out>`, or ancestor/root of resolved
    //    `<out>/checkpoints` (covering symlinked `checkpoints` containers).
    if paths_overlap_bidirectional(&r_merged, &r_out_ema)
        || r_out.starts_with(&r_merged)
        || r_checkpoints.starts_with(&r_merged)
    {
        return Err(merge_overlap_err(cmd));
    }

    // 2. Component-wise overlap with `<out>/ema`, `<out>/step-NNNNNN/ema`, or
    //    `<out>/checkpoints/step-NNNNNN/ema` in either ancestor direction (without step enumeration).
    if let Ok(rel) = r_merged.strip_prefix(&r_out) {
        let comps: Vec<&str> = rel
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => s.to_str(),
                _ => None,
            })
            .collect();
        match comps.as_slice() {
            [c0, ..] if *c0 == EMA_EXPORT_DIR => return Err(merge_overlap_err(cmd)),
            [c0] if parse_canonical_step_dir(c0).is_some() => return Err(merge_overlap_err(cmd)),
            [c0, c1, ..] if parse_canonical_step_dir(c0).is_some() && *c1 == EMA_EXPORT_DIR => {
                return Err(merge_overlap_err(cmd));
            }
            [c0] if *c0 == CHECKPOINTS_DIR => return Err(merge_overlap_err(cmd)),
            [c0, c1] if *c0 == CHECKPOINTS_DIR && parse_canonical_step_dir(c1).is_some() => {
                return Err(merge_overlap_err(cmd));
            }
            [c0, c1, c2, ..]
                if *c0 == CHECKPOINTS_DIR
                    && parse_canonical_step_dir(c1).is_some()
                    && *c2 == EMA_EXPORT_DIR =>
            {
                return Err(merge_overlap_err(cmd));
            }
            _ => {}
        }
    }

    // 2b. Component-wise overlap relative to the symlink-resolved `<out>/checkpoints` root so
    //     ordinary retained `step-NNNNNN/ema` dirs under a symlinked `checkpoints` container are
    //     protected in both directions while allowing siblings like `step-NNNNNN/ema-other`.
    if let Ok(rel_ck) = r_merged.strip_prefix(&r_checkpoints) {
        let comps: Vec<&str> = rel_ck
            .components()
            .filter_map(|c| match c {
                Component::Normal(s) => s.to_str(),
                _ => None,
            })
            .collect();
        match comps.as_slice() {
            [] => return Err(merge_overlap_err(cmd)),
            [c0] if parse_canonical_step_dir(c0).is_some() => return Err(merge_overlap_err(cmd)),
            [c0, c1, ..] if parse_canonical_step_dir(c0).is_some() && *c1 == EMA_EXPORT_DIR => {
                return Err(merge_overlap_err(cmd));
            }
            _ => {}
        }
    }

    // 3. Catch symlinked retained step dirs or `<step>/ema` pointing outside `<out>` or outside a
    //    redirected `<out>/checkpoints` root into `r_merged`.
    check_retained_step_ema_symlinks(cmd, &r_out, &r_merged)?;
    check_retained_step_ema_symlinks(cmd, &r_checkpoints, &r_merged)?;
    Ok(())
}

/// Bounded read of read-only model / `--init-adapter` JSON files following HuggingFace Hub
/// cache symlinks (`../../blobs/<sha256>`) while rejecting FIFOs, sockets, directories, and
/// oversized files non-blockingly.
fn read_bounded_input_file(
    path: &Path,
    cap: usize,
    open: impl FnOnce(&Path) -> std::io::Result<std::fs::File>,
) -> Result<Vec<u8>> {
    let file = open(path)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let fmd = file
        .metadata()
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if !fmd.is_file() || fmd.len() > cap as u64 {
        return Err(Error::InvalidArgument(format!(
            "refused non-regular or oversized file {}",
            path.display()
        )));
    }
    let mut buf = Vec::with_capacity(usize::try_from(fmd.len()).unwrap_or(0));
    file.take((cap as u64).saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if buf.len() > cap {
        return Err(Error::Format(format!(
            "{}: size exceeds {cap} bytes",
            path.display()
        )));
    }
    Ok(buf)
}

fn json_usize(obj: &Json, key: &str) -> Option<usize> {
    obj.get(key)
        .and_then(Json::as_u64)
        .and_then(|v| usize::try_from(v).ok())
}

/// Populate Gemma 4 per-layer `LayerAttnLayout` on HF `config.json` (matching `gemma4/safetensors.rs`).
fn populate_hf_gemma4_layouts(cfg_root: &Json, text: &Json, c: &mut Config) -> Result<()> {
    let num_layers = c.num_layers;
    let swa_hd = json_usize(text, "head_dim").unwrap_or(c.head_dim);
    let glo_hd = json_usize(text, "global_head_dim")
        .or_else(|| json_usize(cfg_root, "global_head_dim"))
        .unwrap_or(512);
    let swa_kv = json_usize(text, "num_key_value_heads").unwrap_or(c.num_kv_heads);
    let attention_k_eq_v = text
        .get("attention_k_eq_v")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let glo_kv = if attention_k_eq_v {
        json_usize(text, "num_global_key_value_heads")
            .filter(|&n| n > 0)
            .unwrap_or(swa_kv)
    } else {
        swa_kv
    };
    let shared_kv = json_usize(text, "num_kv_shared_layers").unwrap_or(0);
    let first_shared = num_layers.saturating_sub(shared_kv);
    let double_wide = text
        .get("use_double_wide_mlp")
        .and_then(Json::as_bool)
        .unwrap_or(false);
    let mut is_swa_vec: Vec<bool> = match text.get("layer_types").filter(|v| !v.is_null()) {
        None => (0..num_layers)
            .map(|i| !((i + 1).is_multiple_of(6)))
            .collect(),
        Some(v) => {
            let arr = v
                .as_array()
                .ok_or_else(|| Error::Format("config.json: layer_types is not an array".into()))?;
            if arr.len() != num_layers {
                return Err(Error::Format(format!(
                    "config.json: layer_types has {} entries, need {num_layers}",
                    arr.len()
                )));
            }
            arr.iter()
                .map(|x| Ok(x.as_str() == Some("sliding_attention")))
                .collect::<Result<Vec<_>>>()?
        }
    };
    if let Some(last) = is_swa_vec.last_mut() {
        *last = false;
    }
    let mut layouts = Vec::with_capacity(num_layers);
    for (i, &is_swa) in is_swa_vec.iter().enumerate() {
        let is_shared = i >= first_shared;
        let inter_i = if double_wide && is_shared {
            c.intermediate_size.saturating_mul(2)
        } else {
            c.intermediate_size
        };
        layouts.push(LayerAttnLayout {
            head_dim: if is_swa { swa_hd } else { glo_hd },
            num_kv_heads: if is_swa { swa_kv } else { glo_kv },
            has_k_proj: !is_shared,
            has_v_proj: !is_shared && !(attention_k_eq_v && !is_swa),
            has_attn_gate: false,
            intermediate_size: (inter_i != c.intermediate_size).then_some(inter_i),
        });
    }
    c.head_dim = glo_hd;
    c.layer_attn = Some(layouts);
    Ok(())
}

/// Inspect model header config + [`HeaderArchHints`] using bounded non-mapping I/O (zero `mmap`).
fn load_header_model_config(
    model_path: &Path,
    gguf_plan: Option<&GgufHeaderPlan>,
) -> Result<(Config, HeaderArchHints)> {
    let gguf = model_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if gguf {
        let owned_plan;
        let plan = match gguf_plan {
            Some(p) => p,
            None => {
                owned_plan = GgufHeaderPlan::inspect(model_path)?;
                &owned_plan
            }
        };
        let g = plan.metadata_view(Device::Cpu);
        let mc = g.model_config()?;
        let n = mc.config.num_layers;
        let layer_has_q_norm = (0..n)
            .map(|i| g.info(&format!("blk.{i}.attn_q_norm.weight")).is_some())
            .collect();
        let layer_has_k_norm = (0..n)
            .map(|i| g.info(&format!("blk.{i}.attn_k_norm.weight")).is_some())
            .collect();
        let hints = HeaderArchHints {
            layer_has_q_norm,
            layer_has_k_norm,
            is_gemma4: mc.gemma4.is_some(),
            is_muse: mc.muse.is_some(),
            llama4_qk_norm: mc
                .llama4
                .as_ref()
                .map(|l4| (l4.use_qk_norm, l4.no_rope_layer_step)),
            has_untied_lm_head: g.info("output.weight").is_some(),
        };
        return Ok((mc.config, hints));
    }
    let raw = read_bounded_input_file(
        &model_path.join("config.json"),
        MAX_JSON_BYTES,
        crate::filemap::open_file_nonblocking,
    )?;
    let j = json::parse_bytes(&raw)?;
    let c = hf_training_config(&j)?;
    let text = j
        .get("text_config")
        .filter(|v| v.as_object().is_some())
        .unwrap_or(&j);
    let mt = text
        .get("model_type")
        .and_then(Json::as_str)
        .or_else(|| j.get("model_type").and_then(Json::as_str))
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_gemma4 = matches!(mt.as_str(), "gemma4" | "gemma4_text");
    let is_muse = matches!(mt.as_str(), "muse_glimmer" | "muse-glimmer");
    let llama4_qk_norm = if mt == "llama4" {
        let use_qk = text
            .get("use_qk_norm")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let step = json_usize(text, "no_rope_layer_step").unwrap_or(4);
        Some((use_qk, step))
    } else {
        None
    };
    let has_qk_arch = matches!(
        mt.as_str(),
        "qwen3"
            | "qwen3_moe"
            | "qwen3_5"
            | "qwen3_5_text"
            | "qwen3_5_moe"
            | "qwen3_5_moe_text"
            | "gemma4"
            | "gemma4_text"
            | "muse_glimmer"
            | "muse-glimmer"
    );
    let layer_has_qk: Vec<bool> = (0..c.num_layers)
        .map(|i| {
            let is_linear = c
                .hybrid
                .as_ref()
                .is_some_and(|h| h.layer_types.get(i).copied() == Some(LayerKind::Linear));
            has_qk_arch && !is_linear
        })
        .collect();
    let hints = HeaderArchHints {
        layer_has_q_norm: layer_has_qk.clone(),
        layer_has_k_norm: layer_has_qk,
        is_gemma4,
        is_muse,
        llama4_qk_norm,
        has_untied_lm_head: !c.tie_word_embeddings.unwrap_or(false),
    };
    Ok((c, hints))
}

pub(super) fn hf_training_config(root: &Json) -> Result<Config> {
    let mut config = Config::from_json(root)?;
    if crate::nn::is_gemma4_hf_config(root) {
        let text = crate::rope::text_config(root)?;
        populate_hf_gemma4_layouts(root, &text, &mut config)?;
    }
    Ok(config)
}

/// Bounded zero-mmap header-only EMA footprint estimation for fresh or `--init-adapter`
/// `--preflight-only` runs (with default GGUF header inspection and no explicit `--layers` spec).
#[allow(clippy::too_many_arguments)]
pub fn estimate_ema_footprint_from_headers(
    model_path: &Path,
    init_adapter: Option<&Path>,
    lora_cfg: &LoraConfig,
    use_ia3: bool,
    ia3_ffn_spec: Option<&[String]>,
    targets_explicit: bool,
    peft_experts: bool,
) -> Result<EmaMemoryFootprint> {
    estimate_ema_footprint_from_headers_with_plan(
        model_path,
        None,
        init_adapter,
        lora_cfg,
        None,
        use_ia3,
        ia3_ffn_spec,
        targets_explicit,
        peft_experts,
    )
}

/// Bounded zero-mmap header-only EMA footprint estimation honoring an optional pre-inspected
/// [`GgufHeaderPlan`], `--layers` validation/restriction, per-layer geometry, and architecture
/// `dora_skip_normed` rules.
#[allow(clippy::too_many_arguments)]
pub fn estimate_ema_footprint_from_headers_with_plan(
    model_path: &Path,
    gguf_plan: Option<&GgufHeaderPlan>,
    init_adapter: Option<&Path>,
    lora_cfg: &LoraConfig,
    layers_spec: Option<&str>,
    use_ia3: bool,
    ia3_ffn_spec: Option<&[String]>,
    targets_explicit: bool,
    peft_experts: bool,
) -> Result<EmaMemoryFootprint> {
    let (model_cfg, hints) = load_header_model_config(model_path, gguf_plan)?;

    if let Some(idir) = init_adapter {
        let raw = read_bounded_input_file(
            &idir.join(CONFIG_FILE),
            MAX_JSON_BYTES,
            open_read_nonblock,
        )?;
        let j = json::parse_bytes(&raw)?;
        if j.get("peft_type").and_then(Json::as_str) == Some("IA3") {
            let ic = Ia3Config::from_json(&j)?;
            return EmaMemoryFootprint::from_header_config(
                &model_cfg,
                lora_cfg,
                Some(&ic),
                peft_experts,
                &hints,
            );
        }
        let lc = LoraConfig::from_json(&j)?;
        return EmaMemoryFootprint::from_header_config(
            &model_cfg,
            &lc,
            None,
            peft_experts,
            &hints,
        );
    }

    let resolved_layers = layers_spec
        .map(|spec| parse_layers_spec(spec, model_cfg.num_layers))
        .transpose()?
        .or_else(|| lora_cfg.layers_to_transform.clone());

    if use_ia3 {
        let mut ic = Ia3Config::for_model(&model_cfg);
        if targets_explicit {
            ic.target_modules = lora_cfg.target_modules.clone();
        }
        if let Some(ffn) = ia3_ffn_spec {
            ic.feedforward_modules = ffn.to_vec();
        }
        ic.layers_to_transform = resolved_layers;
        ic.modules_to_save = lora_cfg.modules_to_save.clone();
        EmaMemoryFootprint::from_header_config(
            &model_cfg,
            lora_cfg,
            Some(&ic),
            peft_experts,
            &hints,
        )
    } else {
        let mut lc = lora_cfg.clone();
        if !targets_explicit {
            lc.target_modules = LoraConfig::for_model(&model_cfg).target_modules;
        }
        lc.layers_to_transform = resolved_layers;
        EmaMemoryFootprint::from_header_config(
            &model_cfg,
            &lc,
            None,
            peft_experts,
            &hints,
        )
    }
}
