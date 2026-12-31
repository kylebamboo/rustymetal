//! Resolve preference mode and consumed values before dataset or model I/O.

use rustymetal::dpo::{DpoConfig, PreferenceLossKind, check_dpo_init_adapter_anchor};
use rustymetal::lora::checkpoint::{
    ERR_PREFERENCE_OBJECTIVE_MISMATCH, PreferenceObjective, PreferenceReferenceKind, TrainerState,
};
use rustymetal::{Error, Result};

#[derive(Default)]
pub(in super::super) struct ObjectiveArgs {
    pub(in super::super) kind: Option<PreferenceLossKind>,
    pub(in super::super) beta: Vec<String>,
    pub(in super::super) gamma: Vec<String>,
    pub(in super::super) lambda: Option<String>,
    pub(in super::super) smoothing: Option<String>,
}

pub(in super::super) enum DpoObjectiveInput {
    Resolved {
        dpo_cfg: DpoConfig,
        saved_objective: Option<PreferenceObjective>,
        no_ref_cache: bool,
    },
    Deferred {
        objective: ObjectiveArgs,
        refs: ReferenceArgs,
    },
}

pub(in super::super) struct ReferenceArgs {
    pub(in super::super) explicit_cache: bool,
    pub(in super::super) rewrite: bool,
    pub(in super::super) no_cache: bool,
    pub(in super::super) from_init: bool,
    pub(in super::super) allow_base: bool,
}

pub(in super::super) fn cli_error(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("dpo-train: {message}"))
}

pub(in super::super) fn take_preference_value(
    inline: Option<&str>,
    args: &mut std::iter::Peekable<std::vec::IntoIter<String>>,
) -> String {
    if let Some(value) = inline {
        return value.to_owned();
    }
    if args.peek().is_some_and(|s| !s.starts_with("--")) {
        return args.next().unwrap_or_default();
    }
    String::new()
}

fn mode_number(raw: &[String], flag: &str) -> Result<Option<f32>> {
    let invalid = || match flag {
        "--beta" => {
            cli_error("--beta must be finite and > 0 after F32 conversion and denormal flushing")
        }
        _ => {
            cli_error("--gamma must be finite and >= 0 after F32 conversion and denormal flushing")
        }
    };
    let mut last = None;
    for value in raw {
        let value = value.parse::<f32>().map_err(|_| invalid())?;
        let flushed = reference::fp::flush(value);
        if !flushed.is_finite() || flushed < 0.0 || (flag == "--beta" && flushed == 0.0) {
            return Err(invalid());
        }
        last = Some(if flushed == 0.0 { 0.0 } else { flushed });
    }
    Ok(last)
}

pub(in super::super) fn objective_state_error(err: Error) -> Error {
    match err {
        Error::Format(s) if s == "trainer_state.json: VfDPO requires a detached base reference" => {
            cli_error("VfDPO requires a detached base reference")
        }
        Error::Format(s)
            if s.starts_with("trainer_state.json: invalid preference_objective")
                || s.starts_with("trainer_state.json: preference_objective binding")
                || s.starts_with("trainer_state.json: checkpoint_id mismatch") =>
        {
            Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into())
        }
        other => other,
    }
}

impl ReferenceArgs {
    fn any(&self) -> bool {
        self.explicit_cache || self.rewrite || self.no_cache || self.from_init || self.allow_base
    }

    fn validate(
        &self,
        kind: PreferenceLossKind,
        init: bool,
        saved: Option<PreferenceReferenceKind>,
    ) -> Result<bool> {
        if kind == PreferenceLossKind::TokenWeighted {
            if self.any() {
                return Err(cli_error(
                    "reference-cache and reference-anchor flags are not supported with --loss token-weighted",
                ));
            }
            return Ok(false);
        }

        if kind.requires_ref_cache() && self.from_init {
            return Err(cli_error("VfDPO requires a detached base reference"));
        }
        if saved == Some(PreferenceReferenceKind::InitCache) {
            for (set, option) in [
                (self.no_cache, "no-ref-cache"),
                (self.rewrite, "rewrite-ref-logprobs"),
            ] {
                if set {
                    return Err(cli_error(format!(
                        "--{option} cannot be combined with --resume on a checkpoint anchored to pi_ref = init_adapter"
                    )));
                }
            }
        }
        if self.no_cache && !kind.uses_reference_nlls() {
            return Err(cli_error("--no-ref-cache is only valid with --loss dpo"));
        }
        if self.no_cache && self.explicit_cache {
            return Err(cli_error(
                "--no-ref-cache cannot be combined with --cache-ref-logprobs",
            ));
        }
        if kind.requires_ref_cache() && self.no_cache {
            return Err(cli_error("--no-ref-cache is not supported with --loss vfdpo"));
        }
        if kind.supports_attached_init_ref() && kind != PreferenceLossKind::Dpo && self.from_init && self.allow_base {
            return Err(cli_error(
                "--allow-base-ref and --ref-from-init-adapter are mutually exclusive",
            ));
        }
        if self.from_init {
            if !kind.supports_attached_init_ref() {
                return Err(Error::InvalidArgument(
                    "--ref-from-init-adapter is only valid with --loss dpo".into(),
                ));
            }
            if !init {
                let suffix = "--ref-from-init-adapter requires --init-adapter <dir>";
                return Err(if kind != PreferenceLossKind::Dpo {
                    cli_error(suffix)
                } else {
                    Error::InvalidArgument(suffix.into())
                });
            }
            if self.no_cache {
                return Err(cli_error(
                    "--ref-from-init-adapter cannot be combined with --no-ref-cache",
                ));
            }
        }
        check_dpo_init_adapter_anchor(kind, init, self.from_init, self.allow_base)?;
        if self.explicit_cache && !kind.uses_reference_nlls() {
            return Err(Error::InvalidArgument(
                "--cache-ref-logprobs is only valid with --loss dpo".into(),
            ));
        }
        if self.rewrite && !kind.uses_reference_nlls() {
            return Err(Error::InvalidArgument(
                "--rewrite-ref-logprobs is only valid with --loss dpo".into(),
            ));
        }
        if self.rewrite && !self.explicit_cache {
            let suffix = "--rewrite-ref-logprobs requires --cache-ref-logprobs <file>";
            return Err(if kind != PreferenceLossKind::Dpo {
                cli_error(suffix)
            } else {
                Error::InvalidArgument(suffix.into())
            });
        }
        match saved {
            Some(PreferenceReferenceKind::BaseLive) if self.explicit_cache || self.rewrite => Err(
                Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()),
            ),
            Some(PreferenceReferenceKind::BaseCache) if self.no_cache => Err(
                Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into()),
            ),
            Some(route) => Ok(route == PreferenceReferenceKind::BaseLive),
            None => Ok(self.no_cache),
        }
    }
}

impl ObjectiveArgs {
    pub(in super::super) fn resolve(
        self,
        refs: ReferenceArgs,
        resume: Option<(&std::path::Path, &TrainerState)>,
        init: bool,
        has_data: bool,
    ) -> Result<(DpoConfig, Option<PreferenceObjective>, bool)> {
        if resume.is_some() && init {
            return Err(cli_error(
                "--resume and --init-adapter are mutually exclusive",
            ));
        }
        let saved = resume.and_then(|(_, state)| state.preference_objective.clone());
        let (saved_kind, saved_smoothing, saved_gamma) = match &saved {
            Some(PreferenceObjective::ApoDown { .. }) => (Some(PreferenceLossKind::ApoDown), None, None),
            Some(PreferenceObjective::TokenWeighted { gamma_bits, .. }) =>
                (Some(PreferenceLossKind::TokenWeighted), None, Some(*gamma_bits)),
            Some(PreferenceObjective::Cdpo { label_smoothing_bits, .. }) =>
                (Some(PreferenceLossKind::Cdpo), Some(*label_smoothing_bits), None),
            Some(PreferenceObjective::Vfdpo { label_smoothing_bits, .. }) =>
                (Some(PreferenceLossKind::Vfdpo), Some(*label_smoothing_bits), None),
            None => (None, None, None),
        };
        let saved_beta = saved.as_ref().map(PreferenceObjective::beta_bits);
        let route = saved.as_ref().and_then(PreferenceObjective::reference_kind);
        let kind = self.kind.or(saved_kind).unwrap_or_default();
        let bound = matches!(
            kind,
            PreferenceLossKind::ApoDown | PreferenceLossKind::TokenWeighted | PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo
        );
        let mismatch = || Error::InvalidArgument(ERR_PREFERENCE_OBJECTIVE_MISMATCH.into());
        if (saved_kind.is_some() && saved_kind != Some(kind))
            || (resume.is_some() && bound && saved_kind.is_none())
        {
            return Err(mismatch());
        }
        if matches!(kind, PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo)
            && let Some((dir, _)) = resume
            && let Some((mode, sha)) = super::ckpt::load_dpo_ref_meta(dir, false, false)?
        {
            if kind.requires_ref_cache() && mode == rustymetal::dpo::RefPolicyMode::AttachedInitAdapter {
                return Err(cli_error("VfDPO requires a detached base reference"));
            }
            if route.is_some_and(|r| r != PreferenceReferenceKind::BaseLive)
                && super::refs::saved_anchor(saved.as_ref()) != Some((mode, sha.as_str()))
            {
                return Err(mismatch());
            }
        }
        let no_ref_cache = refs.validate(kind, init, route)?;
        let disallowed = |flag| {
            Error::InvalidArgument(format!("{flag} is not valid with --loss {}", kind.as_str()))
        };
        match kind {
            PreferenceLossKind::ApoDown | PreferenceLossKind::TokenWeighted => {
                if self.smoothing.is_some() {
                    return Err(cli_error(
                        "--label-smoothing is not supported with --loss apo-down or token-weighted",
                    ));
                }
                if self.lambda.is_some() {
                    return Err(cli_error(format!(
                        "--lambda is not valid with --loss {}",
                        kind.as_str(),
                    )));
                }
                if kind == PreferenceLossKind::ApoDown && !self.gamma.is_empty() {
                    return Err(cli_error("--gamma is not valid with --loss apo-down"));
                }
            }
            PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo => {
                for (flag, seen) in [("--gamma", !self.gamma.is_empty()), ("--lambda", self.lambda.is_some())] {
                    if seen {
                        return Err(cli_error(format!("{flag} is not valid with --loss {}", kind.as_str())));
                    }
                }
            }
            PreferenceLossKind::Dpo if !self.gamma.is_empty() || self.lambda.is_some() => {
                return Err(disallowed("--gamma and --lambda"));
            }
            PreferenceLossKind::Simpo if self.lambda.is_some() => {
                return Err(disallowed("--lambda"));
            }
            PreferenceLossKind::Orpo
                if !self.beta.is_empty() || !self.gamma.is_empty() || self.smoothing.is_some() =>
            {
                return Err(disallowed("--beta, --gamma, and --label-smoothing"));
            }
            _ => {}
        }
        let beta = mode_number(&self.beta, "--beta")?;
        let gamma = mode_number(&self.gamma, "--gamma")?;
        if beta
            .zip(saved_beta)
            .is_some_and(|(b, bits)| b.to_bits() != bits)
            || gamma
                .zip(saved_gamma)
                .is_some_and(|(g, bits)| g.to_bits() != bits)
        {
            return Err(mismatch());
        }
        let beta = beta.or(saved_beta.map(f32::from_bits));
        let gamma = gamma.or(saved_gamma.map(f32::from_bits));
        let legacy_number = |value: Option<String>, default| {
            value
                .as_deref()
                .map_or(default, |raw| super::super::parse_number(raw) as f32)
        };
        let cfg = match kind {
            PreferenceLossKind::Cdpo | PreferenceLossKind::Vfdpo => {
                let smoothing = self.smoothing.as_deref().map(smoothing_number).transpose()?;
                if smoothing.zip(saved_smoothing).is_some_and(|(v, bits)| v.to_bits() != bits) {
                    return Err(mismatch());
                }
                let smoothing = smoothing.or(saved_smoothing.map(f32::from_bits));
                if kind == PreferenceLossKind::Cdpo {
                    DpoConfig::cdpo(beta.unwrap_or(0.1), smoothing.unwrap_or(0.1))
                } else {
                    DpoConfig::vfdpo(beta.unwrap_or(0.02), smoothing.unwrap_or(0.0))
                }
            }
            PreferenceLossKind::ApoDown => DpoConfig::apo_down(beta.unwrap_or(0.1)),
            PreferenceLossKind::TokenWeighted => {
                if !has_data {
                    return Err(cli_error("--loss token-weighted requires --data <file>"));
                }
                DpoConfig::token_weighted(beta.unwrap_or(2.0), gamma.unwrap_or(0.5))
            }
            PreferenceLossKind::Dpo => DpoConfig {
                label_smoothing: legacy_number(self.smoothing, 0.0),
                ..DpoConfig::dpo(beta.unwrap_or(0.1))
            },
            PreferenceLossKind::Simpo => DpoConfig {
                label_smoothing: legacy_number(self.smoothing, 0.0),
                ..DpoConfig::simpo(beta.unwrap_or(2.0), gamma.unwrap_or(0.5))
            },
            PreferenceLossKind::Orpo => DpoConfig::orpo(legacy_number(self.lambda, 0.1)),
        };
        cfg.validate()?;
        Ok((cfg, saved, no_ref_cache))
    }
}

fn smoothing_number(raw: &str) -> Result<f32> {
    let invalid = || cli_error("--label-smoothing must be finite in [0, 0.5) after F32 conversion");
    let v = reference::fp::flush(raw.parse::<f32>().map_err(|_| invalid())?);
    if !(0.0..0.5).contains(&v) {
        return Err(invalid());
    }
    Ok(if v == 0.0 { 0.0 } else { v })
}
