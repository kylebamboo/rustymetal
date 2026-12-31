use super::{Route, missing_image};
use crate::cuda_embed::{EmbeddedCudaDomain, EmbeddedCudaTier};
use metal::Result;

pub(super) fn load_domain<T>(
    route: Route,
    nvrtc_only: bool,
    domains: &[EmbeddedCudaDomain],
    domain: &str,
    load_image: impl FnOnce(&EmbeddedCudaDomain) -> Result<T>,
    compile: impl FnOnce(&str) -> Result<T>,
) -> Result<T> {
    if route.compile_source(nvrtc_only) {
        return compile(domain);
    }
    let image = domains
        .iter()
        .find(|entry| entry.name == domain && entry.tier == EmbeddedCudaTier::ExactT2)
        .ok_or_else(|| missing_image(domain))?;
    load_image(image)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "modules.rs"]
mod modules;
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) use modules::{Modules, map_function_error};
