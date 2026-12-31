use super::{args::Args, error, paths::ManagedOutputs};
use rustymetal::dpo::rl::prime::{DEFAULT_PRM_BETA, PrimeError};
use rustymetal::lora::checkpoint::{PrmIdentity, RlObjective};
use rustymetal::lora::telemetry::paths_overlap;
use rustymetal::lora::{CONFIG_FILE, TRAINER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::{Error, Result};
use std::path::Path;

pub(super) const PRM_ADAPTER: &str = "--prm-adapter";
pub(super) const PRM_BETA: &str = "--prm-beta";

pub(super) fn parse_beta(value: &str) -> Result<f32> {
    value
        .parse::<f32>()
        .ok()
        .filter(|n| n.is_normal() && *n > 0.0)
        .ok_or_else(|| PrimeError::InvalidBeta.into())
}

pub(super) fn settings<'a>(
    args: &'a Args,
    saved: Option<&'a RlObjective>,
) -> Result<Option<(&'a Path, f32, Option<&'a PrmIdentity>)>> {
    let saved_prm = saved.and_then(RlObjective::prm);
    let beta = args.value(PRM_BETA).map(parse_beta).transpose()?;
    let dir = args.path(PRM_ADAPTER);
    if saved_prm.is_some() && dir.is_none() {
        return Err(PrimeError::ResumeAdapter.into());
    }
    let Some(dir) = dir else {
        if beta.is_some() {
            return Err(error(format_args!("{PRM_BETA} requires {PRM_ADAPTER}")));
        }
        return Ok(None);
    };
    if saved.is_some() && saved_prm.is_none() {
        return Err(PrimeError::ResumeEnable.into());
    }
    if args.value("--reward-cmd").is_none_or(str::is_empty) {
        return Err(PrimeError::OutcomeProvider.into());
    }
    let beta = beta.unwrap_or_else(|| saved_prm.map_or(DEFAULT_PRM_BETA, PrmIdentity::beta));
    if saved_prm.is_some_and(|saved| saved.beta().to_bits() != beta.to_bits()) {
        return Err(PrimeError::ResumeIdentity.into());
    }
    Ok(Some((dir, beta, saved_prm)))
}

pub(super) fn validate_output_root(dir: Option<&Path>, out: Option<&Path>) -> Result<()> {
    if let Some((dir, out)) = dir.zip(out)
        && paths_overlap(dir, out)?
    {
        return Err(PrimeError::OutputAlias.into());
    }
    Ok(())
}

pub(super) fn validate_outputs(
    dir: &Path,
    out: Option<&Path>,
    periodic: bool,
    telemetry: Option<&Path>,
) -> Result<()> {
    let files = [CONFIG_FILE, WEIGHTS_FILE, TRAINER_STATE_FILE];
    if let Some(out) = out {
        validate_output_root(Some(dir), Some(out))?;
        let managed = ManagedOutputs::inspect(out, periodic)?;
        for name in files {
            managed
                .validate_path(PRM_ADAPTER, &dir.join(name))
                .map_err(|err| match err {
                    Error::InvalidArgument(_) => PrimeError::OutputAlias.into(),
                    other => other,
                })?;
        }
    }
    if let Some(telemetry) = telemetry {
        if paths_overlap(dir, telemetry)? {
            return Err(PrimeError::OutputAlias.into());
        }
        for name in files {
            if paths_overlap(&dir.join(name), telemetry)? {
                return Err(PrimeError::OutputAlias.into());
            }
        }
    }
    Ok(())
}
