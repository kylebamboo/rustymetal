use super::*;
#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
use crate::archive::{ArchiveMode, open_pipeline_archive};

impl Context {
    fn from_library(
        device: Device,
        queue: CommandQueue,
        library: Library,
        fold_mutant: u32,
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        cuda: cuda_runtime::Modules,
    ) -> Self {
        let caps = GpuCaps::probe(&device);
        let max_buffer_length = device.max_buffer_length();
        Context {
            device,
            queue,
            library,
            max_buffer_length,
            caps,
            pipelines: Mutex::new(HashMap::new()),
            unarchived_compile: Mutex::new(()),
            binary_archive: None,
            domain_libs: None,
            #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
            use_pipeline_cache: false,
            #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
            cuda,
            generated: Mutex::new(generated::Generated::default()),
            generated_hits: std::sync::atomic::AtomicUsize::new(0),
            generated_misses: std::sync::atomic::AtomicUsize::new(0),
            fold_mutant,
            id: {
                static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                live_contexts().insert(id);
                id
            },
        }
    }

    #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
    pub(super) fn new_cuda(route: cuda_runtime::Route, mutant: u32, prefix: &str) -> Result<Self> {
        let device = Device::system_default()?;
        cuda_runtime::check_sm(device.compute_capability(), route.is_explicit())?;
        let queue = device.new_command_queue()?;
        let (library, cuda) = cuda_runtime::Modules::new(&device, route, prefix)?;
        Ok(Self::from_library(device, queue, library, mutant, cuda))
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    pub(super) fn with_library_source(source: &str, fold_mutant: u32) -> Result<Self> {
        let device = Device::system_default()?;
        let queue = device.new_command_queue()?;
        let library = device.new_library_with_source(source, &CompileOptions::bit_exact()?)?;
        let use_pipeline_cache =
            fold_mutant == 0 && std::env::var_os("RUSTYMETAL_NO_PIPELINE_CACHE").is_none();
        let binary_archive = if use_pipeline_cache {
            open_pipeline_archive(
                &device,
                domains::Domain::Core.tag(),
                source,
                ArchiveMode::BitExact,
            )
        } else {
            None
        };
        let domain_libs = if fold_mutant == 0 {
            Some(Box::new(std::array::from_fn(|_| {
                std::sync::OnceLock::new()
            })))
        } else {
            None
        };
        let mut context = Self::from_library(device, queue, library, fold_mutant);
        context.binary_archive = binary_archive;
        context.domain_libs = domain_libs;
        context.use_pipeline_cache = use_pipeline_cache;
        Ok(context)
    }

    pub(super) fn library_and_archive_for(
        &self,
        name: &str,
    ) -> Result<(&Library, Option<&PipelineArchive>)> {
        #[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
        return self
            .cuda
            .library(&self.device, &self.library, name)
            .map(|library| (library, None));

        #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
        self.metal_library_and_archive_for(name)
    }

    #[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
    fn metal_library_and_archive_for(
        &self,
        name: &str,
    ) -> Result<(&Library, Option<&PipelineArchive>)> {
        let Some(slots) = &self.domain_libs else {
            return Ok((&self.library, self.binary_archive.as_deref()));
        };
        let dom = domains::Domain::for_kernel(name);
        if dom == domains::Domain::Core {
            return Ok((&self.library, self.binary_archive.as_deref()));
        }
        let res = slots[dom as usize].get_or_init(|| {
            let src = dom.source(self.caps.simdgroup_bf16);
            let (opts, mode) = if dom.is_metal4() {
                (CompileOptions::metal4_t1()?, ArchiveMode::Metal4T1)
            } else if dom.is_fast() {
                (CompileOptions::fast_t1()?, ArchiveMode::FastT1)
            } else {
                (CompileOptions::bit_exact()?, ArchiveMode::BitExact)
            };
            let lib = self.device.new_library_with_source(&src, &opts)?;
            let arch = if self.use_pipeline_cache {
                open_pipeline_archive(&self.device, dom.tag(), &src, mode)
            } else {
                None
            };
            Ok((lib, arch))
        });
        let (lib, arch) = res.as_ref().map_err(Clone::clone)?;
        Ok((lib, arch.as_deref()))
    }
}
