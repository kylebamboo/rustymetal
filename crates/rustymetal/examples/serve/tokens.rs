//! Token boundaries shared by serve and the daemon's passthrough preflight.

use std::iter::Peekable;

pub(crate) enum Values {
    None,
    One(String),
    Mtp(Option<String>),
    LayerRange(usize, usize),
}

pub(crate) enum Arg {
    Positional(String),
    Option { name: String, values: Values },
}

pub(crate) struct Args<I: Iterator<Item = String>> {
    args: Peekable<I>,
    only_positional: bool,
}

impl<I: Iterator<Item = String>> Args<I> {
    pub(crate) fn new(args: I) -> Self {
        Self { args: args.peekable(), only_positional: false }
    }

    pub(crate) fn next_arg(&mut self) -> Result<Option<Arg>, String> {
        let Some(mut arg) = self.args.next() else { return Ok(None) };
        if !self.only_positional && arg == "--" {
            self.only_positional = true;
            let Some(next) = self.args.next() else { return Ok(None) };
            arg = next;
        }
        if self.only_positional || !arg.starts_with('-') {
            return Ok(Some(Arg::Positional(arg)));
        }

        let (name, inline) = arg.split_once('=')
            .map_or((arg.as_str(), None), |(name, val)| (name, Some(val)));
        let values = if is_switch(name) {
            if inline.is_some() {
                return Err(format!("unknown flag {name}"));
            }
            Values::None
        } else {
            match (name, inline) {
                ("--mtp", None) => Values::Mtp(self.args.next_if(|v| matches!(v.as_str(), "0" | "1" | "2" | "3"))),
                ("--control-vector-layer-range", None) => {
                    let mut index = || self.args.next().and_then(|v| v.parse().ok())
                        .ok_or_else(|| "--control-vector-layer-range needs two layer indices A B".to_string());
                    Values::LayerRange(index()?, index()?)
                }
                (_, value) => Values::One(value.map(str::to_owned).or_else(|| self.args.next())
                    .ok_or_else(|| format!("{name} needs a value"))?),
            }
        };
        Ok(Some(Arg::Option { name: name.to_owned(), values }))
    }
}

fn is_switch(name: &str) -> bool {
    super::is_allow_routed_experts(name) || rustymetal::offload::cli::is_offload_embed_flag(name) || matches!(
        name,
        "-h" | "--help" | "--cpu" | "--exact" | "--t2" | "--fast"
            | "--no-tune-profile" | "--no-autotune" | "--autotune" | "--recalibrate"
            | "--f32-residual" | "--prefetch" | "--no-mmap" | "--low-mem" | "--no-mtp"
            | "--metrics" | "--spec-ngram" | "--no-spec-ngram" | "--loop-guard" | "--effort-elasticity"
            | "--sort-tools" | "--context-shift" | "--no-context-shift" | "--lora-init-without-apply"
            | "--jinja" | "--no-jinja" | "--no-arch-sampling-defaults" | "--embeddings" | "--embedding"
            | "--paged-kv" | "--allow-mmproj-mismatch" | "--allow-quant-transfer"
            | "--kv-tq4-protect-boundaries" | "--no-kv-tq4-protect-boundaries"
            | "--spill-deterministic" | "--no-spill-deterministic"
            | "--kv-spill-transcode-v2b" | "--no-kv-spill-transcode-v2b"
    )
}
