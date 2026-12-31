use super::{Manifest, load_domain};
use crate::cuda_embed::{self, EmbeddedCudaDomain};
use crate::cuda_runtime::{Route, check_sm, missing_function, registry, source};
use metal::{Device, Error, Library, Result};
use std::sync::OnceLock;

pub(crate) struct Provenance {
    pub compiler: String,
    pub flags: String,
    pub image_digest: String,
    pub source_digest: String,
    pub native_sms: &'static [&'static str],
}

type Entry = Result<(Library, Provenance)>;

pub(crate) struct Modules {
    cells: Box<[OnceLock<Entry>]>,
    core: Provenance,
    route: Route,
    prefix: Box<str>,
}

impl Modules {
    pub(crate) fn new(device: &Device, route: Route, prefix: &str) -> Result<(Library, Self)> {
        let (library, core) = load(device, registry::CORE, route, prefix)?;
        let modules = Self {
            cells: registry::DOMAINS.iter().map(|_| OnceLock::new()).collect(),
            core,
            route,
            prefix: prefix.into(),
        };
        Ok((library, modules))
    }

    fn entry(&self, device: &Device, index: usize) -> Result<&(Library, Provenance)> {
        self.cells[index]
            .get_or_init(|| load(device, index, self.route, &self.prefix))
            .as_ref()
            .map_err(Clone::clone)
    }

    pub(crate) fn library<'a>(
        &'a self,
        device: &Device,
        core: &'a Library,
        name: &str,
    ) -> Result<&'a Library> {
        let index = registry::owner(name)?;
        if index == registry::CORE {
            return Ok(core);
        }
        Ok(&self.entry(device, index)?.0)
    }

    pub(crate) fn fresh_library(&self, device: &Device, name: &str) -> Result<Library> {
        load(device, registry::owner(name)?, self.route, &self.prefix).map(|(library, _)| library)
    }

    pub(crate) fn provenance(&self, device: &Device, symbol: &str) -> Result<&Provenance> {
        let index = registry::owner(symbol)?;
        if index == registry::CORE {
            Ok(&self.core)
        } else {
            self.entry(device, index).map(|(_, provenance)| provenance)
        }
    }
}

pub(crate) fn map_function_error(symbol: &str, error: Error) -> Error {
    match error {
        Error::FunctionNotFound(_) => missing_function(symbol),
        other => other,
    }
}

fn load(device: &Device, index: usize, route: Route, prefix: &str) -> Entry {
    load_domain(
        route,
        Manifest {
            domains: cuda_embed::EMBEDDED_CUDA_DOMAINS,
            native_sms: cuda_embed::EMBEDDED_CUDA_NATIVE_SMS,
            nvrtc_only: cuda_embed::CUDA_NVRTC_ONLY,
        },
        registry::DOMAINS[index],
        device.compute_capability(),
        |image| load_embedded(device, image, route.is_explicit()),
        |domain| compile_source(device, domain, prefix),
    )
}

fn compile_source(device: &Device, domain: &str, prefix: &str) -> Entry {
    let sm = device.compute_capability();
    check_sm(sm, true)?;
    let options = source::options((sm.0 as u32, sm.1 as u32));
    let source = source::flattened(domain, prefix)?;
    let (library, (major, minor), image_digest) =
        device.load_nvrtc_module(domain, &source, &options)?;
    Ok((
        library,
        Provenance {
            compiler: format!("NVRTC {major}.{minor}"),
            flags: options.to_args().join(" "),
            source_digest: source::digest(source.as_bytes()),
            image_digest,
            native_sms: &[],
        },
    ))
}

fn load_embedded(device: &Device, image: &EmbeddedCudaDomain, explicit: bool) -> Entry {
    let library = device.load_module_bytes(image.bytes)?;
    let source_digest = if explicit {
        source::digest(source::flattened(image.name, "")?.as_bytes())
    } else {
        String::new()
    };
    Ok((
        library,
        Provenance {
            compiler: cuda_embed::EMBEDDED_CUDA_COMPILER.into(),
            flags: cuda_embed::EMBEDDED_CUDA_EXACT_FLAGS.into(),
            image_digest: image.sha256_hex.into(),
            source_digest,
            native_sms: cuda_embed::EMBEDDED_CUDA_NATIVE_SMS,
        },
    ))
}
