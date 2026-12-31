//! Resolve reference cache paths identically before mapping and at cache load.

use super::data::PreferenceData;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::dpo::ref_cache::{
    NONE_SHA256, init_adapter_sha256, model_and_tokenizer_sha256, validate_ref_cache_header,
};
use rustymetal::dpo::{
    DpoConfig, InitAdapterSnapshot, PreferenceLossKind, PreferencePair, RefCacheKey, RefPolicyMode,
    VfdpoRolloutSpec, auto_ref_cache_path, check_attached_step0, check_cached_dynamic_ntk_schedule,
    compute_ref_nlls_with_mode, load_ref_cache, save_ref_cache_atomic,
};
use rustymetal::lora::checkpoint::{
    PreferenceObjective, PreferenceReferenceKind, TrainerState, periodic_parent_root,
};
use rustymetal::lora::telemetry::paths::validate_ref_cache_destination;
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, Device, Error, Result};
use std::path::{Path, PathBuf};

pub(super) struct RefCachePaths<'a> {
    pub out: &'a Path,
    pub resume: Option<&'a Path>,
    pub explicit: Option<&'a Path>,
    pub rewrite: bool,
}

fn cache_exists(path: &Path) -> Result<bool> {
    match path.symlink_metadata() {
        Ok(_) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(Error::Io(format!("--cache-ref-logprobs {}: {e}", path.display()))),
    }
}

impl RefCachePaths<'_> {
    fn select(&self, key: &RefCacheKey) -> Result<(PathBuf, PathBuf)> {
        let out_cache = auto_ref_cache_path(self.out, key);
        if let Some(path) = self.explicit {
            return Ok((path.to_path_buf(), out_cache));
        }
        if let Some(rdir) = self.resume.filter(|r| *r != self.out)
            && !cache_exists(&out_cache)?
        {
            let resume_cache = auto_ref_cache_path(rdir, key);
            if cache_exists(&resume_cache)? {
                return Ok((resume_cache, out_cache));
            }
            if let Some(parent) = periodic_parent_root(rdir) {
                let cache = auto_ref_cache_path(parent, key);
                if cache_exists(&cache)? {
                    return Ok((cache, out_cache));
                }
            }
        }
        Ok((out_cache.clone(), out_cache))
    }

    pub(super) fn validate_write(&self, inputs: &[&Path]) -> Result<()> {
        if let Some(cache) = self.explicit
            && (self.rewrite || !cache_exists(cache)?)
        {
            validate_ref_cache_destination(cache, inputs, self.out, self.resume)?;
        }
        Ok(())
    }

    pub(super) fn precheck_explicit_init_resume(&self, attached_resume: bool) -> Result<()> {
        if attached_resume && let Some(cache) = self.explicit && !cache_exists(cache)? {
            return Err(missing_init_cache(cache));
        }
        Ok(())
    }

    pub(super) fn needs_header_check(&self, attached: bool) -> Result<bool> {
        if self.rewrite {
            return Ok(false);
        }
        if let Some(cache) = self.explicit {
            return cache_exists(cache);
        }
        Ok(self.resume.is_some() || (attached && self.out.is_dir()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn precheck_header(
        &self,
        model: &Path,
        init_adapter: Option<&Path>,
        state: Option<&TrainerState>,
        from_init: bool,
        data: &PreferenceData,
        raw: bool,
        vocab: usize,
    ) -> Result<()> {
        let anchor = saved_anchor(state.and_then(|st| st.preference_objective.as_ref()));
        let mode = anchor.map(|(mode, _)| mode).unwrap_or(if from_init {
            RefPolicyMode::AttachedInitAdapter
        } else {
            RefPolicyMode::BaseDetached
        });
        let init_sha = match anchor {
            Some((_, sha)) => sha.to_owned(),
            None => init_adapter_sha256(init_adapter)?,
        };
        let (base, tokenizer) = match state {
            Some(st) => (st.base_model_sha256.clone(), st.tokenizer_sha256.clone()),
            None => model_and_tokenizer_sha256(model)?,
        };
        let key = RefCacheKey::from_parts(
            &data.pairs, &data.delim, raw, tokenizer, base, init_sha, data.pad(vocab),
        )?.with_ref_mode(mode)?;
        let (cache, _) = self.select(&key)?;
        if cache_exists(&cache)? {
            validate_ref_cache_header(&cache, &key)?;
        } else if self.resume.is_some() && mode == RefPolicyMode::AttachedInitAdapter {
            return Err(missing_init_cache(&cache));
        }
        Ok(())
    }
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
    save_ref_cache_atomic(cache, &refs.0, &refs.1, key, dev)
}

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
    pub cache: RefCachePaths<'a>,
    pub protected_paths: &'a [&'a Path],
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
        let (cache_path, out_auto_cache) = self.cache.select(&key)?;
        let cache_disp = cache_path.display();
        let existed = cache_exists(&cache_path)?;
        let n = self.pairs.len();
        let refs = if existed && !self.cache.rewrite {
            let refs = load_ref_cache(&cache_path, &key, device)?;
            eprintln!("ref logprobs: cache hit {cache_disp} ({n} pairs, pi_ref = {}, key {}…)", key.pi_ref, key.short_id());
            refs
        } else {
            if self.cache.resume.is_some() && mode == RefPolicyMode::AttachedInitAdapter {
                return Err(missing_init_cache(&cache_path));
            }
            if self.cache.explicit.is_none() {
                std::fs::create_dir_all(self.cache.out).map_err(|e| Error::Io(format!("{}: {e}", self.cache.out.display())))?;
            }
            let refs = compute_ref_nlls_with_mode(model, self.pairs, self.pad, mode)?;
            if self.cache.explicit.is_some() {
                validate_ref_cache_destination(
                    &cache_path, self.protected_paths, self.cache.out, self.cache.resume,
                )?;
            }
            save_ref_cache_atomic(&cache_path, &refs.0, &refs.1, &key, device)?;
            if self.cache.rewrite && existed {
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
        if existed && !self.cache.rewrite && self.save_trainer_state && attached
            && cache_path != out_auto_cache && out_auto_cache.symlink_metadata().is_err()
        {
            publish_attached_cache(self.cache.out, &out_auto_cache, &refs, &key, device)?;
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
