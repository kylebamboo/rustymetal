//! Shared host-only fixtures and mock compiler/binder helpers for `cuda_sm_dispatch`.

use kernels::cuda_fast::{
    CheckedBindSpec, EmbeddedFastArtifact, FAST_DENSE_F16_ABI_REV, FAST_DENSE_F16_PARAM_SIZES,
    FastBindFailure, FastCompilerBackend, FastModuleBinder, FastRegistry,
};
use kernels::metal::cuda::{
    CompiledArtifact, CompiledArtifactKind, CudaFastContextCaps, CudaMetadataSource,
    CudaModuleLoadError, Dim3, FastArchTarget, FastNvrtcFailure,
};
use std::collections::HashMap;

/// Synthetic valid 64-bit little-endian EM_CUDA (190) ELF CUBIN image.
pub fn synthetic_elf64_cubin(tag: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; 64 + tag.len()];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2; // ELFCLASS64
    buf[5] = 1; // ELFDATA2LSB
    buf[6] = 1; // EV_CURRENT
    buf[18..20].copy_from_slice(&190u16.to_le_bytes()); // EM_CUDA
    buf[64..].copy_from_slice(tag);
    buf
}

/// Synthetic NUL-terminated PTX matching `target`, `version`, `entry_symbol`, and `param_sizes`.
pub fn synthetic_ptx(
    version: (u32, u32),
    target_str: &str,
    entry_symbol: &str,
    param_sizes: &[usize],
) -> Vec<u8> {
    let mut params = Vec::with_capacity(param_sizes.len());
    for (i, &sz) in param_sizes.iter().enumerate() {
        let decl = match sz {
            8 => format!(".param .u64 p{i}"),
            4 => format!(".param .u32 p{i}"),
            n => format!(".param .align 8 .b8 p{i}[{n}]"),
        };
        params.push(decl);
    }
    let body_ops = match target_str {
        "sm_90a" => concat!(
            "    .reg .f32 %f<8>;\n",
            "    .reg .b64 %rd<2>;\n",
            "    fence.proxy.async.shared::cta;\n",
            "    wgmma.fence.sync.aligned;\n",
            "    wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {%f0, %f1, %f2, %f3, %f4, %f5, %f6, %f7}, %rd0, %rd1, 1, 1, 1, 0, 0;\n",
            "    wgmma.commit_group.sync.aligned;\n",
            "    wgmma.wait_group.sync.aligned 0;\n",
        ),
        "sm_100a" => concat!(
            "    .reg .pred %p<1>;\n",
            "    .reg .b32 %r<6>;\n",
            "    .reg .b64 %rd<2>;\n",
            "    fence.proxy.async.shared::cta;\n",
            "    tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, {%r2, %r3, %r4, %r5}, %p0;\n",
            "    tcgen05.ld.sync.aligned.32x32b.x1.b32 {%r0}, [%r1];\n",
            "    tcgen05.wait::ld.sync.aligned;\n",
        ),
        _ => concat!(
            "    .reg .f32 %f<4>;\n",
            "    .reg .b32 %r<6>;\n",
            "    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%f0, %f1, %f2, %f3}, {%r0, %r1, %r2, %r3}, {%r4, %r5}, {%f0, %f1, %f2, %f3};\n",
        ),
    };
    let mut s = format!(
        ".version {}.{}\n.target {target_str}\n.address_size 64\n\n.visible .entry {entry_symbol}(\n    {}\n)\n{{\n{body_ops}    ret;\n}}\n",
        version.0,
        version.1,
        params.join(",\n    ")
    );
    s.push('\0');
    s.into_bytes()
}

/// Construct a valid `CudaFastContextCaps` for `(major, minor)` and `driver_version`.
pub fn caps_for(
    context_id: u64,
    major: i32,
    minor: i32,
    driver_version: Option<i32>,
) -> CudaFastContextCaps {
    CudaFastContextCaps {
        context_id,
        sm_major: Some(major),
        sm_minor: Some(minor),
        driver_version,
        warp_size: Some(32),
        multiprocessor_count: Some(132),
        max_threads_per_block: Some(1024),
        max_shared_mem_per_block: Some(49_152),
        max_shared_mem_per_block_optin: Some(232_448),
        max_block_dim: Some(Dim3::new(1024, 1024, 64)),
        max_grid_dim: Some(Dim3::new(2_147_483_647, 65_535, 65_535)),
    }
}

/// Build a valid embedded Fast native CUBIN manifest entry for `target`.
pub fn valid_embedded(target: FastArchTarget) -> EmbeddedFastArtifact {
    let variant = FastRegistry::variant_for(target);
    let bytes = synthetic_elf64_cubin(format!("cubin:{}:{}", target.sm_target(), variant.entry_symbol).as_bytes());
    let digest = kernels::cuda_embed::build_support::sha256_hex(&bytes);
    EmbeddedFastArtifact {
        tier: "fast_t1".into(),
        full_suffix: target.sm_target().into(),
        family_tag: target.family_tag().into(),
        variant: variant.id.into(),
        entry_symbol: variant.entry_symbol.into(),
        abi_revision: FAST_DENSE_F16_ABI_REV,
        compiler_provenance: "nvcc: NVIDIA CUDA compilation tools, release 12.8, V12.8.61".into(),
        compiler_version: (12, 8),
        image_kind: "cubin".into(),
        sha256_hex: digest,
        bytes,
    }
}

/// Mock `CudaMetadataSource` with explicit attribute overrides for context-caps testing.
pub struct MockMetadataSource {
    pub driver: Option<i32>,
    pub attrs: HashMap<i32, Option<i32>>,
}

impl CudaMetadataSource for MockMetadataSource {
    fn device_count(&mut self) -> Option<i32> {
        Some(1)
    }
    fn device_get(&mut self, ordinal: i32) -> Option<i32> {
        Some(ordinal)
    }
    fn device_name(&mut self, _dev: i32) -> Option<String> {
        Some("Mock GPU".into())
    }
    fn device_total_mem(&mut self, _dev: i32) -> Option<u64> {
        Some(80u64 << 30)
    }
    fn driver_version(&mut self) -> Option<i32> {
        self.driver
    }
    fn device_attribute(&mut self, _dev: i32, attr: i32) -> Option<i32> {
        self.attrs.get(&attr).copied().flatten()
    }
    fn is_windows(&self) -> bool {
        false
    }
}

/// Mock NVRTC compiler recording every invocation and simulating version/suffix/source behavior.
pub struct MockCompiler {
    pub version_res: Result<(i32, i32), FastNvrtcFailure>,
    pub identity: Option<String>,
    pub reject_targets: Vec<String>,
    pub emit_ptx_version: (u32, u32),
    pub override_ptx_target: Option<String>,
    pub override_probe_ptx: Option<Vec<u8>>,
    pub override_raw_ptx: Option<Vec<u8>>,
    pub source_compile_error: Option<(i32, String)>,
    pub version_calls: usize,
    pub compile_calls: Vec<(String, Vec<String>, String)>,
    pub panic_if_called: bool,
}

impl MockCompiler {
    pub fn accepting(version: (i32, i32), ptx_version: (u32, u32), id: Option<&str>) -> Self {
        Self {
            version_res: Ok(version),
            identity: id.map(str::to_string),
            reject_targets: Vec::new(),
            emit_ptx_version: ptx_version,
            override_ptx_target: None,
            override_probe_ptx: None,
            override_raw_ptx: None,
            source_compile_error: None,
            version_calls: 0,
            compile_calls: Vec::new(),
            panic_if_called: false,
        }
    }

    pub fn unavailable() -> Self {
        Self {
            version_res: Err(FastNvrtcFailure::Unavailable("libnvrtc absent".into())),
            identity: None,
            reject_targets: Vec::new(),
            emit_ptx_version: (8, 7),
            override_ptx_target: None,
            override_probe_ptx: None,
            override_raw_ptx: None,
            source_compile_error: None,
            version_calls: 0,
            compile_calls: Vec::new(),
            panic_if_called: false,
        }
    }

    pub fn fail_if_called() -> Self {
        let mut c = Self::unavailable();
        c.panic_if_called = true;
        c
    }
}

impl FastCompilerBackend for MockCompiler {
    fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure> {
        assert!(!self.panic_if_called, "NVRTC compiler must not be called on this path");
        self.version_calls += 1;
        self.version_res.clone()
    }

    fn identity(&mut self) -> Option<String> {
        assert!(!self.panic_if_called, "NVRTC identity must not be called on this path");
        self.identity.clone()
    }

    fn compile_ptx(
        &mut self,
        name: &str,
        _source: &str,
        args: &[String],
        target: &str,
    ) -> Result<CompiledArtifact, FastNvrtcFailure> {
        assert!(!self.panic_if_called, "NVRTC compile must not be called on this path");
        self.compile_calls.push((name.to_string(), args.to_vec(), target.to_string()));
        if self.reject_targets.iter().any(|t| t == target) {
            return Err(FastNvrtcFailure::UnsupportedTarget {
                target: target.to_string(),
                code: 5,
                log: format!("nvrtc: error: invalid value for --gpu-architecture (-arch): {target}"),
            });
        }
        let is_probe = name.contains("probe");
        if is_probe
            && let Some(ref raw) = self.override_probe_ptx
        {
            return Ok(CompiledArtifact {
                kind: CompiledArtifactKind::Ptx,
                bytes: raw.clone(),
                log: String::new(),
            });
        }
        if !is_probe
            && let Some((code, ref log)) = self.source_compile_error
        {
            return Err(FastNvrtcFailure::CompileError { code, log: log.clone() });
        }
        if !is_probe
            && let Some(ref raw) = self.override_raw_ptx
        {
            return Ok(CompiledArtifact {
                kind: CompiledArtifactKind::Ptx,
                bytes: raw.clone(),
                log: String::new(),
            });
        }
        let sm_target = self
            .override_ptx_target
            .clone()
            .unwrap_or_else(|| target.replace("compute_", "sm_"));
        let entry = if is_probe {
            match target {
                "compute_90a" => "rx_probe_sm90a_wgmma",
                "compute_100a" => "rx_probe_sm100a_tcgen05",
                _ => "rx_probe_sm120a_mma_sync",
            }
        } else {
            match target {
                "compute_90a" => "rx_fast_sm90a_dense_f16_v1",
                "compute_100a" => "rx_fast_sm100a_dense_f16_v1",
                _ => "rx_fast_sm120a_dense_f16_v1",
            }
        };
        let params: &[usize] = if is_probe {
            &[8, 8, 8]
        } else {
            FAST_DENSE_F16_PARAM_SIZES
        };
        Ok(CompiledArtifact {
            kind: CompiledArtifactKind::Ptx,
            bytes: synthetic_ptx(self.emit_ptx_version, &sm_target, entry, params),
            log: String::new(),
        })
    }
}

/// Mock driver loader & checked binder recording call counts and injecting failures.
pub struct MockBinder {
    pub context_id: u64,
    pub load_calls: usize,
    pub bind_calls: usize,
    pub portable_bind_calls: usize,
    pub load_error: Option<CudaModuleLoadError>,
    pub bind_error: Option<FastBindFailure>,
    pub portable_bind_error: Option<FastBindFailure>,
    pub reflected_param_layout: Option<Vec<(usize, usize)>>,
}

impl Default for MockBinder {
    fn default() -> Self {
        Self::for_context(1)
    }
}

impl MockBinder {
    pub fn for_context(context_id: u64) -> Self {
        Self {
            context_id,
            load_calls: 0,
            bind_calls: 0,
            portable_bind_calls: 0,
            load_error: None,
            bind_error: None,
            portable_bind_error: None,
            reflected_param_layout: None,
        }
    }
}

impl FastModuleBinder for MockBinder {
    type Module = (Vec<u8>, CompiledArtifactKind);
    type Bound = String;

    fn context_id(&self) -> u64 {
        self.context_id
    }

    fn load_module_fast(
        &mut self,
        image: &[u8],
        kind: CompiledArtifactKind,
    ) -> Result<Self::Module, CudaModuleLoadError> {
        self.load_calls += 1;
        if let Some(ref err) = self.load_error {
            return Err(err.clone());
        }
        Ok((image.to_vec(), kind))
    }

    fn bind_checked(
        &mut self,
        _module: &Self::Module,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure> {
        self.bind_calls += 1;
        if self.context_id != spec.context_id {
            return Err(FastBindFailure::CrossContext {
                expected: self.context_id,
                actual: spec.context_id,
            });
        }
        if let Some(ref got) = self.reflected_param_layout
            && got.as_slice() != spec.expected_param_layout
        {
            return Err(FastBindFailure::ParamLayoutMismatch {
                expected: spec.expected_param_layout.to_vec(),
                got: got.clone(),
            });
        }
        if let Some(ref err) = self.bind_error {
            return Err(err.clone());
        }
        Ok(format!("bound:{}", spec.entry_symbol))
    }

    fn bind_portable(
        &mut self,
        spec: &CheckedBindSpec<'_>,
    ) -> Result<Self::Bound, FastBindFailure> {
        self.portable_bind_calls += 1;
        if self.context_id != spec.context_id {
            return Err(FastBindFailure::CrossContext {
                expected: self.context_id,
                actual: spec.context_id,
            });
        }
        if let Some(ref err) = self.portable_bind_error {
            return Err(err.clone());
        }
        Ok(format!("portable:{}", spec.entry_symbol))
    }
}
