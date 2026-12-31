//! Resolve reference cache paths identically before mapping and at cache load.

use rustymetal::dpo::{RefCacheKey, auto_ref_cache_path};
use rustymetal::lora::checkpoint::periodic_parent_root;
use rustymetal::{Array, Device, Error, Result};
use std::path::{Path, PathBuf};

pub(super) fn cache_paths(
    out: &Path,
    resume: Option<&Path>,
    explicit: Option<&Path>,
    rewrite: bool,
    key: &RefCacheKey,
) -> (PathBuf, PathBuf) {
    let out_cache = auto_ref_cache_path(out, key);
    if let Some(path) = explicit {
        return (path.to_path_buf(), out_cache);
    }
    if !rewrite
        && out_cache.symlink_metadata().is_err()
        && let Some(rdir) = resume.filter(|r| *r != out)
    {
        let resume_cache = auto_ref_cache_path(rdir, key);
        if resume_cache.symlink_metadata().is_ok() {
            return (resume_cache, out_cache);
        }
        if let Some(parent) = periodic_parent_root(rdir) {
            let cache = auto_ref_cache_path(parent, key);
            if cache.symlink_metadata().is_ok() {
                return (cache, out_cache);
            }
        }
    }
    (out_cache.clone(), out_cache)
}

pub(super) fn missing_init_cache(path: &Path) -> Error {
    Error::InvalidArgument(format!(
        "dpo-train: cannot recompute pi_ref = init_adapter reference logprobs during --resume (cache missing at {}); pass --cache-ref-logprobs <file> pointing to the step-0 cache",
        path.display()
    ))
}

pub(super) fn publish_attached_cache(
    out: &Path,
    cache: &Path,
    refs: &(Array, Array),
    key: &RefCacheKey,
    dev: Device,
) -> Result<()> {
    let normalized = PathBuf::from_iter(out.components());
    if let Ok(md) = std::fs::symlink_metadata(&normalized)
        && (md.file_type().is_symlink() || !md.is_dir())
    {
        return Err(Error::InvalidArgument(format!(
            "dpo-train: REFUSED: unsafe directory or symlink at '{}'",
            out.display()
        )));
    }
    std::fs::create_dir_all(&normalized)
        .map_err(|e| Error::Io(format!("{}: {e}", out.display())))?;
    rustymetal::dpo::save_ref_cache_atomic(cache, &refs.0, &refs.1, key, dev)
}

use rustymetal::dpo::{
    DpoConfig, InitAdapterSnapshot, PreferenceLossKind, PreferencePair, RefPolicyMode, VfdpoRolloutSpec,
    check_attached_step0, check_cached_dynamic_ntk_schedule, compute_ref_nlls_with_mode, load_ref_cache,
    save_ref_cache_atomic,
};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::{NONE_SHA256, model_and_tokenizer_sha256};
use rustymetal::lora::checkpoint::{PreferenceObjective, PreferenceReferenceKind};
use rustymetal::nn::LlamaModel;

pub(super) fn saved_anchor(saved: Option<&PreferenceObjective>) -> Option<(RefPolicyMode, &str)> {
    match saved? {
        PreferenceObjective::ApoDown { reference, init_adapter_sha256, .. }
        | PreferenceObjective::Cdpo { reference, init_adapter_sha256, .. } => {
            let mode = if *reference == PreferenceReferenceKind::InitCache {
                RefPolicyMode::AttachedInitAdapter
            } else {
                RefPolicyMode::BaseDetached
            };
            Some((mode, init_adapter_sha256))
        }
        PreferenceObjective::Vfdpo { init_adapter_sha256, .. } =>
            Some((RefPolicyMode::BaseDetached, init_adapter_sha256)),
        PreferenceObjective::TokenWeighted { .. } => None,
    }
}

pub(super) struct ReferenceSetup<'a> {
    pub path: &'a Path,
    pub out: &'a Path,
    pub resume: Option<&'a Path>,
    pub explicit_cache: Option<&'a Path>,
    pub rewrite_ref_logprobs: bool,
    pub ref_from_init_adapter: bool,
    pub init_snapshot: Option<&'a InitAdapterSnapshot>,
    pub resumed_ref_meta: Option<(RefPolicyMode, String)>,
    pub saved_objective: Option<&'a PreferenceObjective>,
    pub digests: Option<&'a (String, String, String)>,
    pub pairs: &'a [PreferencePair],
    pub delim: &'a ChatDelimiters,
    pub effective_raw: bool,
    pub pad: u32,
    pub batch: usize,
    pub accum: usize,
    pub total_steps: usize,
    pub start_step: usize,
    pub next: usize,
    pub save_trainer_state: bool,
    pub dpo_cfg: DpoConfig,
    pub dropout: f64,
}

pub(super) struct ReferenceOutcome {
    pub refs: (Array, Array),
    pub meta: (String, String),
    pub step0_refs: Option<(Array, Array)>,
}

impl ReferenceSetup<'_> {
    pub(super) fn load(self, model: &mut LlamaModel) -> Result<ReferenceOutcome> {
        let device = model.device;
        check_cached_dynamic_ntk_schedule(model, self.pairs, self.batch, self.accum, self.total_steps)?;
        let (mode, init_sha) = if let Some((mode, sha)) = saved_anchor(self.saved_objective) {
            (mode, sha.to_owned())
        } else if let Some((mode, sha)) = self.resumed_ref_meta {
            (mode, sha)
        } else {
            let mode = if self.ref_from_init_adapter { RefPolicyMode::AttachedInitAdapter } else { RefPolicyMode::BaseDetached };
            let sha = self.init_snapshot.map_or(NONE_SHA256, InitAdapterSnapshot::sha256).to_owned();
            (mode, sha)
        };
        let (base_sha, tok_sha) = match self.digests {
            Some((b, t, _)) => (b.clone(), t.clone()),
            None => model_and_tokenizer_sha256(self.path)?,
        };
        let key = RefCacheKey::from_parts(self.pairs, self.delim, self.effective_raw, tok_sha, base_sha, init_sha.clone(), self.pad)?
            .with_ref_mode(mode)?;
        let (cache_path, out_auto_cache) = cache_paths(self.out, self.resume, self.explicit_cache, self.rewrite_ref_logprobs, &key);
        let cache_disp = cache_path.display();
        let existed = cache_path.symlink_metadata().is_ok();
        let n = self.pairs.len();
        let refs = if existed && !self.rewrite_ref_logprobs {
            let refs = load_ref_cache(&cache_path, &key, device)?;
            eprintln!("ref logprobs: cache hit {cache_disp} ({n} pairs, pi_ref = {}, key {}…)", key.pi_ref, key.short_id());
            refs
        } else {
            if self.resume.is_some() && mode == RefPolicyMode::AttachedInitAdapter {
                return Err(missing_init_cache(&cache_path));
            }
            if self.explicit_cache.is_none() {
                std::fs::create_dir_all(self.out).map_err(|e| Error::Io(format!("{}: {e}", self.out.display())))?;
            }
            let refs = compute_ref_nlls_with_mode(model, self.pairs, self.pad, mode)?;
            save_ref_cache_atomic(&cache_path, &refs.0, &refs.1, &key, device)?;
            if self.rewrite_ref_logprobs && existed {
                eprintln!("ref logprobs: recomputed {n} pair(s), replaced {cache_disp} (pi_ref = {}, key {}…)", key.pi_ref, key.short_id());
            } else {
                eprintln!("ref logprobs: computed {n} pair(s) with pi_ref = {}, wrote {cache_disp} (key {}…)", key.pi_ref, key.short_id());
            }
            refs
        };
        let mut step0_refs = None;
        let attached = mode == RefPolicyMode::AttachedInitAdapter;
        if self.start_step == 0 && self.total_steps > 0 && attached {
            if matches!(self.dpo_cfg.kind, PreferenceLossKind::ApoDown | PreferenceLossKind::Cdpo) {
                let count = self.batch.saturating_mul(self.accum).min(n);
                let indices = (0..n).cycle().skip(self.next % n).take(count);
                check_attached_step0(model, self.pairs, indices, self.pad, self.dpo_cfg, &refs)?;
            } else if self.ref_from_init_adapter && self.dropout == 0.0 && self.dpo_cfg.label_smoothing == 0.0 {
                step0_refs = Some(refs.clone());
            }
        }
        if existed && !self.rewrite_ref_logprobs && self.save_trainer_state && attached
            && cache_path != out_auto_cache && out_auto_cache.symlink_metadata().is_err()
        {
            publish_attached_cache(self.out, &out_auto_cache, &refs, &key, device)?;
        }
        Ok(ReferenceOutcome { refs, meta: (key.pi_ref, init_sha), step0_refs })
    }
}

pub(super) fn resolve_fresh_binding(
    saved: Option<PreferenceObjective>,
    cfg: DpoConfig,
    weights: Option<String>,
    meta: Option<&(String, String)>,
    rollout: Option<VfdpoRolloutSpec>,
) -> Result<Option<PreferenceObjective>> {
    if saved.is_some() {
        return Ok(saved);
    }
    let (reference, sha) = match meta {
        Some((mode, sha)) if mode == rustymetal::dpo::PI_REF_INIT_ADAPTER => (PreferenceReferenceKind::InitCache, sha.as_str()),
        Some((_, sha)) => (PreferenceReferenceKind::BaseCache, sha.as_str()),
        None => (PreferenceReferenceKind::BaseLive, NONE_SHA256),
    };
    let beta_bits = cfg.beta.to_bits();
    let label_smoothing_bits = cfg.label_smoothing.to_bits();
    let init_adapter_sha256 = sha.to_owned();
    Ok(match cfg.kind {
        PreferenceLossKind::ApoDown => Some(PreferenceObjective::ApoDown { beta_bits, reference, init_adapter_sha256 }),
        PreferenceLossKind::Cdpo => Some(PreferenceObjective::Cdpo {
            beta_bits, label_smoothing_bits, reference, init_adapter_sha256,
        }),
        PreferenceLossKind::Vfdpo => Some(PreferenceObjective::Vfdpo {
            beta_bits, label_smoothing_bits, init_adapter_sha256,
            rollout: rollout.ok_or_else(|| Error::Internal("missing preference rollout spec".into()))?,
        }),
        PreferenceLossKind::TokenWeighted => Some(PreferenceObjective::TokenWeighted {
            beta_bits, gamma_bits: cfg.gamma.to_bits(),
            weights_sha256: weights.ok_or_else(|| Error::Internal("missing preference weights digest".into()))?,
        }),
        _ => None,
    })
}
