//! Shared argument parsing for the serve entry point.

pub(super) fn usage() -> ! {
    eprintln!(
        "usage: rustymetal serve [--host ADDR] [--port PORT] [--slots N] [--ctx-size N] [--alias NAME] [OPTIONS] <model-dir-or.gguf>\nRun `rustymetal serve --help` for full option details."
    );
    std::process::exit(2)
}

pub(super) fn positional(model: &mut Option<String>, arg: String) {
    if model.is_some() {
        eprintln!("unexpected extra positional argument {arg:?}");
        usage();
    }
    *model = Some(arg);
}

pub(super) fn option_value(
    arg: String,
    args: &mut impl Iterator<Item = String>,
) -> (String, String) {
    if let Some((name, value)) = arg.split_once('=') {
        return (name.into(), value.into());
    }
    let Some(value) = args.next() else {
        eprintln!("{arg} needs a value");
        usage();
    };
    (arg, value)
}
