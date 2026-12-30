use std::path::Path;

pub(super) fn validate_loop_guard_args(args: &[String], model: &Path) -> Result<(), String> {
    use rustymetal::serve::loop_guard::{LoopGuardFlags, check_encoder_path};
    let mut flags = LoopGuardFlags::default();
    let mut embeddings = false;
    let mut args = args.iter().map(String::as_str);
    while let Some(arg) = args.next() {
        let (flag, inline) = arg.split_once('=').map_or((arg, None), |(key, value)| (key, Some(value)));
        let mut value = || {
            inline.or_else(|| args.next())
                .map(str::to_owned).ok_or_else(|| format!("{flag} needs a value"))
        };
        match (flag, inline) {
            ("--", None) => break,
            ("--loop-guard", None) => flags.enabled = true,
            ("--effort-elasticity", None) => flags.elasticity = true,
            ("--embeddings" | "--embedding", None) => embeddings = true,
            ("--loop-guard-close-ratio", _) => flags.close_ratio = Some(value()?),
            ("--effort-default", _) => flags.effort_default = Some(value()?),
            ("--loop-guard" | "--effort-elasticity", Some(_)) => {
                return Err(format!("unknown flag {flag}"));
            }
            _ => {}
        }
    }
    if flags.resolve(embeddings)?.is_some() {
        check_encoder_path(model)?;
    }
    Ok(())
}
