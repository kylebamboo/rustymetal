use metal::{Error, Result};

#[allow(dead_code)]
mod registry;
mod route;
mod source;
#[cfg(test)]
mod tests;

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(super) use route::{Modules, map_function_error};

pub(crate) use route::{Manifest, load_domain};
pub(crate) use source::{digest, flattened, options};

#[allow(dead_code)]
pub(super) fn check_sm((major, minor): (i32, i32), detailed: bool) -> Result<()> {
    if major >= 8 && minor >= 0 {
        return Ok(());
    }
    let message = if detailed {
        format!("CUDA T2 requires SM 8.0+ (got sm_{major}{minor})")
    } else {
        "CUDA Exact requires SM80 or newer".into()
    };
    Err(Error::Unsupported(message))
}

#[allow(dead_code)]
fn missing_function(symbol: &str) -> Error {
    Error::Unsupported(format!("CUDA Exact kernel is unavailable: {symbol}"))
}

fn missing_image(domain: &str) -> Error {
    Error::Unsupported(format!(
        "CUDA Exact embedded kernel image is missing: {domain}"
    ))
}

#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(crate) enum Route {
    Default,
    Embedded,
    PtxJit,
    Nvrtc,
}

impl Route {
    #[allow(dead_code)]
    pub(crate) fn is_explicit(self) -> bool {
        !matches!(self, Self::Default)
    }

    fn compile_source(self, nvrtc_only: bool) -> bool {
        matches!(self, Self::Nvrtc) || matches!(self, Self::Default) && nvrtc_only
    }
}
