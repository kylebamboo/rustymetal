use super::super::WSP_PATCH_FLAG;
use rustymetal::lora::null_basis::NullBasisMode;
use rustymetal::{Error, Result};

#[derive(Default)]
pub(in super::super) struct NbArgs {
    pub path: Option<String>,
    pub id: Option<u32>,
    pub mode: Option<NullBasisMode>,
}

pub(in super::super) const DEFERRED_EMA_FLAGS: [&str; 2] =
    ["--ema-warmup-steps", "--ema-update-every"];

pub(in super::super) fn cli(message: impl std::fmt::Display) -> Error {
    Error::InvalidArgument(format!("lora-train: {message}"))
}

impl NbArgs {
    pub fn parse(
        &mut self,
        flag: &str,
        inline: Option<&str>,
        next: impl FnOnce() -> Option<String>,
    ) -> Result<()> {
        if flag == "--optimizer" {
            let value = inline.map(str::to_owned).or_else(next);
            if value.as_deref() != Some("riemannion") {
                return Err(cli("unknown flag --optimizer"));
            }
            return Ok(());
        }
        let seen = match flag {
            "--null-basis" => self.path.is_some(),
            "--null-basis-id" => self.id.is_some(),
            _ => self.mode.is_some(),
        };
        if seen {
            return Err(cli(format_args!("{flag} may be specified only once")));
        }
        let value = inline
            .map(str::to_owned)
            .or_else(next)
            .filter(|v| (inline.is_some() && flag != "--null-basis") || !v.starts_with('-'))
            .unwrap_or_default();
        match flag {
            "--null-basis" => {
                if value.is_empty() {
                    return Err(cli("--null-basis expects a bank file path"));
                }
                self.path = Some(value);
            }
            "--null-basis-id" => {
                self.id = value
                    .bytes()
                    .all(|b| b.is_ascii_digit())
                    .then(|| value.parse::<u32>().ok())
                    .flatten();
                if self.id.is_none() {
                    return Err(cli(
                        "--null-basis-id expects an unsigned decimal integer in 0..=4294967295",
                    ));
                }
            }
            _ => {
                self.mode = Some(match value.as_str() {
                    "direct" => NullBasisMode::Direct,
                    "complement" => NullBasisMode::Complement,
                    _ => {
                        return Err(cli(format_args!(
                            "--null-basis-mode must be direct or complement, got {value:?}"
                        )));
                    }
                });
            }
        }
        Ok(())
    }

    pub fn validate(&self, flags: &[String], targets: Option<&str>, resume: bool) -> Result<()> {
        let riemannion = flags.iter().any(|flag| flag == "--optimizer");
        if self.path.is_none() {
            if self.id.is_some() || self.mode.is_some() {
                return Err(cli(
                    "--null-basis-id and --null-basis-mode require --null-basis",
                ));
            }
            if let Some(flag) = flags
                .iter()
                .find(|f| DEFERRED_EMA_FLAGS.contains(&f.as_str()))
            {
                return Err(cli(format_args!("unknown flag {flag}")));
            }
            if riemannion {
                return Err(cli("unknown flag --optimizer"));
            }
            return Ok(());
        }
        for flag in [
            "--dora",
            "--ia3",
            "--init-adapter",
            WSP_PATCH_FLAG,
            "--max-lora-frob",
            "--train-norms",
            "--train-lm-head",
            "--modules-to-save",
            "--ema-decay",
            "--ema-start-step",
            "--targets routed-experts",
            "--optimizer riemannion",
        ]
        .into_iter()
        .chain(DEFERRED_EMA_FLAGS)
        {
            let present = match flag {
                "--targets routed-experts" => {
                    targets.is_some_and(|t| t.trim().eq_ignore_ascii_case("routed-experts"))
                }
                "--optimizer riemannion" => riemannion,
                _ => flags.iter().any(|f| f == flag),
            };
            if present {
                return Err(cli(format_args!(
                    "--null-basis cannot be combined with {flag}"
                )));
            }
        }
        if !resume && targets.is_none() {
            return Err(cli(
                "--null-basis requires explicit residual-input --targets on a fresh run",
            ));
        }
        Ok(())
    }
}
