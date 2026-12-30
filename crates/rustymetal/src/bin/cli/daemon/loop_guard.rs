use crate::serve::tokens::{Arg, Args, Values};
use std::path::Path;

pub(super) fn validate_loop_guard_args(args: &[String], model: Option<&Path>) -> Result<(), String> {
    use rustymetal::serve::loop_guard::{LoopGuardFlags, check_encoder_path};
    let mut flags = LoopGuardFlags::default();
    let mut embeddings = false;
    let mut args = Args::new(args.iter().cloned());
    while let Some(arg) = args.next_arg()? {
        let Arg::Option { name, values } = arg else { continue };
        match (name.as_str(), values) {
            ("--loop-guard", Values::None) => flags.enabled = true,
            ("--effort-elasticity", Values::None) => flags.elasticity = true,
            ("--embeddings" | "--embedding", Values::None) => embeddings = true,
            ("--loop-guard-close-ratio", Values::One(value)) => flags.close_ratio = Some(value),
            ("--effort-default", Values::One(value)) => flags.effort_default = Some(value),
            _ => {}
        }
    }
    if flags.resolve(embeddings)?.is_some() && let Some(model) = model {
        check_encoder_path(model)?;
    }
    Ok(())
}
