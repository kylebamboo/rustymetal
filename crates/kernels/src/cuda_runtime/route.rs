use super::{Route, missing_image};
use crate::cuda_embed::{EmbeddedCudaDomain, EmbeddedCudaTier};
use metal::{Error, Result};

#[derive(Clone, Copy)]
pub(super) struct Manifest<'a> {
    pub domains: &'a [EmbeddedCudaDomain],
    pub native_sms: &'a [&'a str],
    pub nvrtc_only: bool,
}

pub(super) fn load_domain<T>(
    route: Route,
    manifest: Manifest<'_>,
    domain: &str,
    sm: (i32, i32),
    load_image: impl FnOnce(&EmbeddedCudaDomain) -> Result<T>,
    compile: impl FnOnce(&str) -> Result<T>,
) -> Result<T> {
    if route.compile_source(manifest.nvrtc_only) {
        return compile(domain);
    }
    let image = manifest
        .domains
        .iter()
        .find(|entry| entry.name == domain && entry.tier == EmbeddedCudaTier::ExactT2)
        .ok_or_else(|| missing_image(domain))?;
    if matches!(route, Route::Embedded) {
        let (major, minor) = sm;
        let target = format!("sm_{major}{minor}");
        if !manifest.native_sms.contains(&target.as_str()) {
            return Err(Error::Unsupported(format!(
                "CUDA baseline requires an exact {target} CUBIN in the manifest. Rebuild with RUSTYMETAL_CUDA_ARCHS including {target}."
            )));
        }
    }
    load_image(image)
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
#[path = "modules.rs"]
mod modules;
#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub(crate) use modules::{Modules, map_function_error};
