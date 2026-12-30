//! The offload subset of the shared serve token stream.

use crate::serve::tokens::{Arg, Args, Values};
use rustymetal::offload::{OffloadOptions, cli};

pub(super) fn validate(extra_args: &[String]) -> Result<OffloadOptions, String> {
    let mut opts = OffloadOptions::default();
    let (mut no_mmap, mut cpu, mut fuse_adapter, mut router_cap) = (false, false, false, false);
    let mut args = Args::new(extra_args.iter().cloned());
    while let Some(arg) = args.next_arg()? {
        let Arg::Option { name, values } = arg else {
            continue;
        };
        match (name.as_str(), values) {
            ("--cpu", Values::None) => cpu = true,
            ("--no-mmap", Values::None) => no_mmap = true,
            ("--fuse-adapter", Values::One(_)) => fuse_adapter = true,
            ("--memory-budget", Values::One(_)) => router_cap = true,
            (name, Values::None) if cli::is_offload_embed_flag(name) => opts.offload_embed = true,
            (name, Values::One(value)) if cli::is_offload_flag(name) => {
                cli::parse_offload_flag(name, &value, &mut opts)
                    .map_err(|what| format!("{name}: expected {what}, got {value:?}"))?;
            }
            _ => {}
        }
    }
    cli::validate_embed_cli(&opts, no_mmap, cpu, fuse_adapter)?;
    cli::validate_cli_combinations(&opts, no_mmap, cpu)?;
    cli::validate_serve_budget_flags(&opts, router_cap)?;
    Ok(opts)
}
