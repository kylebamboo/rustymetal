//! Pure-value CUDA architecture capabilities, floor checks, and context-free probe snapshots.
//!
//! Compiles unconditionally on macOS, Linux, and Windows with zero CUDA driver dependency.
//! Capability rows never treat `sm_120` as a superset of `sm_90` or `sm_100`.

/// Hardware matrix-multiply instruction family for a CUDA compute capability.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CudaMmaFamily {
    /// Warp-level `mma.sync` (`sm_80..=89`, `sm_120`; no `wgmma` or `tcgen05`).
    WarpMmaSync,
    /// Hopper warpgroup MMA (`wgmma`, `sm_90` / `sm_90a`).
    Wgmma,
    /// Blackwell datacenter tensor-memory MMA (`tcgen05` with TMEM per CTA, `sm_100` / `sm_100a`).
    Tcgen05Tmem { tmem_kib_per_cta: u32 },
}

/// Architectural capability and policy-ceiling row for a supported CUDA compute capability.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CudaArchCaps {
    /// Numeric compute capability (`major * 10 + minor`, e.g. `80..=89`, `90`, `100`, `120`).
    pub sm: u32,
    /// Architecture-specialized suffix target (`Some("sm_90a" | "sm_100a" | "sm_120a")`, or `None` for portable).
    pub specialized_target: Option<&'static str>,
    /// Matrix-multiply instruction family.
    pub mma_family: CudaMmaFamily,
    /// Hardware native FP4 MMA support.
    pub native_fp4: bool,
    /// Hardware native FP8 MMA support.
    pub native_fp8: bool,
    /// Hardware cluster size ceiling (Slice 1 keeps active CTA group size at `1`).
    pub cluster_ceiling: u8,
    /// Hardware TMA multicast support (Slice 1 keeps multicast inactive).
    pub tma_multicast: bool,
    /// Unified tensor/math pipeline architecture (`sm_100`, `sm_120`).
    pub unified_pipe: bool,
    /// Minimum CUDA driver version (`cuDriverGetVersion`, e.g. `12000` or `12080`).
    pub min_driver_version: i32,
    /// Minimum PTX ISA `(major, minor)` for JIT/PTX Fast routes (e.g. `(8, 0)` or `(8, 7)`).
    pub min_ptx_version: (u32, u32),
}

/// Execution artifact route used to evaluate driver and PTX floors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CudaRouteKind {
    /// Verified embedded native CUBIN/fatbin image: requires driver floor, no PTX/NVRTC prerequisite.
    EmbeddedNativeImage,
    /// Runtime PTX/JIT route: requires driver floor, PTX ISA floor, and effective target verification.
    JitPtx,
}

/// Checked driver/PTX floor eligibility for a Fast route.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CudaFloorStatus {
    /// All required floor and target-verification prerequisites are proven met.
    Eligible,
    /// At least one known driver or PTX version is strictly below the architecture row floor.
    BelowFloor { required_driver: i32, required_ptx: (u32, u32) },
    /// No proven violation, but required driver, PTX, or effective-target evidence is absent.
    Unverified,
}

/// Result of checking whether CUDA Fast capabilities apply to an execution mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModeRoutePolicy {
    /// T2 `ExecMode::Exact` firewall: Fast capability rows and floors do not apply (`0-ULP` untouched).
    ExactFirewall,
    /// T1 `ExecMode::Fast` capability/floor evaluation result.
    Fast(CudaFloorStatus),
}

impl CudaArchCaps {
    /// Resolve capabilities from checked `(major, minor)` compute capability.
    ///
    /// Fails closed (`None`) for unknown, partial, or unsupported CCs (e.g. `10.1`, `12.1`, `< 8.0`).
    pub const fn from_cc(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (8, 0..=9) => Some(Self {
                sm: (80 + minor) as u32,
                specialized_target: None,
                mma_family: CudaMmaFamily::WarpMmaSync,
                native_fp4: false,
                native_fp8: minor >= 9,
                cluster_ceiling: 1,
                tma_multicast: false,
                unified_pipe: false,
                min_driver_version: 12000,
                min_ptx_version: (8, 0),
            }),
            (9, 0) => Some(Self {
                sm: 90,
                specialized_target: Some("sm_90a"),
                mma_family: CudaMmaFamily::Wgmma,
                native_fp4: false,
                native_fp8: true,
                cluster_ceiling: 16,
                tma_multicast: true,
                unified_pipe: false,
                min_driver_version: 12000,
                min_ptx_version: (8, 0),
            }),
            (10, 0) => Some(Self {
                sm: 100,
                specialized_target: Some("sm_100a"),
                mma_family: CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 },
                native_fp4: true,
                native_fp8: true,
                cluster_ceiling: 16,
                tma_multicast: true,
                unified_pipe: true,
                min_driver_version: 12080,
                min_ptx_version: (8, 7),
            }),
            (12, 0) => Some(Self {
                sm: 120,
                specialized_target: Some("sm_120a"),
                mma_family: CudaMmaFamily::WarpMmaSync,
                native_fp4: true,
                native_fp8: true,
                cluster_ceiling: 12,
                tma_multicast: false,
                unified_pipe: true,
                min_driver_version: 12080,
                min_ptx_version: (8, 7),
            }),
            _ => None,
        }
    }

    /// Resolve capabilities only when both `major` and `minor` were queried cleanly.
    pub const fn from_checked_cc(major: Option<i32>, minor: Option<i32>) -> Option<Self> {
        match (major, minor) {
            (Some(maj), Some(min)) => Self::from_cc(maj, min),
            _ => None,
        }
    }

    /// Resolve static architectural capabilities for a canonical explicit target name.
    pub fn from_target_name(name: &str) -> Option<Self> {
        match name {
            "sm_90" => Self::from_cc(9, 0),
            "sm_100" => Self::from_cc(10, 0),
            "sm_120" => Self::from_cc(12, 0),
            _ => {
                let rest = name.strip_prefix("sm_8")?;
                let minor: i32 = rest.parse().ok()?;
                (0..=9).contains(&minor).then(|| Self::from_cc(8, minor)).flatten()
            }
        }
    }

    /// Whether this architecture supports Hopper `wgmma` (strictly `sm_90`; `false` on `sm_120` and `sm_100`).
    pub const fn has_wgmma(self) -> bool {
        matches!(self.mma_family, CudaMmaFamily::Wgmma)
    }

    /// Whether this architecture supports Blackwell datacenter `tcgen05` (`sm_100`; `false` on `sm_120`).
    pub const fn has_tcgen05(self) -> bool {
        matches!(self.mma_family, CudaMmaFamily::Tcgen05Tmem { .. })
    }

    /// Tensor memory per CTA in KiB (`256` on `sm_100`, `0` elsewhere).
    pub const fn tmem_kib_per_cta(self) -> u32 {
        match self.mma_family {
            CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta } => tmem_kib_per_cta,
            _ => 0,
        }
    }

    /// Active CTA group size in Slice 1 (always `1`; clustered launch is deferred).
    pub const fn active_cta_group_size(self) -> u8 {
        1
    }

    /// Whether TMA multicast is active in Slice 1 (always `false`; deferred).
    pub const fn active_tma_multicast(self) -> bool {
        false
    }

    /// Canonical `sm_<N>` label.
    pub fn sm_label(self) -> String {
        format!("sm_{}", self.sm)
    }

    /// Stable `AUTO_*` diagnostic code for this architecture row.
    pub const fn auto_route_code(self) -> &'static str {
        match self.sm {
            90 => "AUTO_SM90_WGMMA",
            100 => "AUTO_SM100_TCGEN05",
            120 => "AUTO_SM120_MMA_SYNC",
            _ => "AUTO_CUDA_PORTABLE",
        }
    }

    /// Format the pinned `E_CUDA_PTX_FLOOR` message for this architecture row.
    pub fn floor_error_message(self) -> String {
        let cuda_maj = self.min_driver_version / 1000;
        let cuda_min = (self.min_driver_version % 1000) / 10;
        let (ptx_maj, ptx_min) = self.min_ptx_version;
        format!(
            "CUDA Fast on {} requires CUDA {cuda_maj}.{cuda_min}+ (driver >={}) and PTX {ptx_maj}.{ptx_min}+",
            self.sm_label(),
            self.min_driver_version,
        )
    }

    /// Evaluate driver/PTX floor eligibility for a Fast route.
    ///
    /// - A known driver below `min_driver_version` or (for `JitPtx`) a known PTX below
    ///   `min_ptx_version` returns [`CudaFloorStatus::BelowFloor`] even if the other field is `None`.
    /// - `EmbeddedNativeImage` requires only a verified driver meeting `min_driver_version` and
    ///   `effective_target_verified` (zero PTX/NVRTC prerequisite).
    /// - `JitPtx` requires verified driver, verified PTX ISA, and `effective_target_verified`.
    pub const fn check_fast_floor(
        self,
        route: CudaRouteKind,
        driver_version: Option<i32>,
        ptx_version: Option<(u32, u32)>,
        effective_target_verified: bool,
    ) -> CudaFloorStatus {
        if let Some(drv) = driver_version
            && drv < self.min_driver_version
        {
            return CudaFloorStatus::BelowFloor {
                required_driver: self.min_driver_version,
                required_ptx: self.min_ptx_version,
            };
        }
        if matches!(route, CudaRouteKind::JitPtx)
            && let Some(ptx) = ptx_version
            && (ptx.0 < self.min_ptx_version.0
                || (ptx.0 == self.min_ptx_version.0 && ptx.1 < self.min_ptx_version.1))
        {
            return CudaFloorStatus::BelowFloor {
                required_driver: self.min_driver_version,
                required_ptx: self.min_ptx_version,
            };
        }
        if driver_version.is_none() || !effective_target_verified {
            return CudaFloorStatus::Unverified;
        }
        if matches!(route, CudaRouteKind::JitPtx) && ptx_version.is_none() {
            return CudaFloorStatus::Unverified;
        }
        CudaFloorStatus::Eligible
    }

    /// Evaluate Fast floor eligibility while preserving the T2 `ExecMode::Exact` firewall.
    pub const fn evaluate_mode_route(
        self,
        is_exact: bool,
        route: CudaRouteKind,
        driver_version: Option<i32>,
        ptx_version: Option<(u32, u32)>,
        effective_target_verified: bool,
    ) -> ModeRoutePolicy {
        if is_exact {
            ModeRoutePolicy::ExactFirewall
        } else {
            ModeRoutePolicy::Fast(self.check_fast_floor(
                route,
                driver_version,
                ptx_version,
                effective_target_verified,
            ))
        }
    }
}

/// Host driver model classification for CUDA VRAM reserve accounting.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum CudaDriverModel {
    Linux,
    WindowsWddm,
    WindowsTcc,
    #[default]
    Unknown,
}

/// Checked, context-free CUDA device metadata snapshot returned by `Device::probe_props`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaProbeProps {
    pub ordinal: i32,
    pub name: Option<String>,
    pub total_mem_bytes: Option<u64>,
    pub sm_major: Option<i32>,
    pub sm_minor: Option<i32>,
    pub multiprocessor_count: Option<i32>,
    pub warp_size: Option<i32>,
    pub driver_version: Option<i32>,
    pub ptx_version: Option<(u32, u32)>,
    pub driver_model: CudaDriverModel,
    pub route_kind: Option<CudaRouteKind>,
    pub effective_target_verified: bool,
}

impl CudaProbeProps {
    /// Resolve architectural capabilities from checked `(sm_major, sm_minor)`.
    pub const fn arch_caps(&self) -> Option<CudaArchCaps> {
        CudaArchCaps::from_checked_cc(self.sm_major, self.sm_minor)
    }
}

/// Checked, context-free Apple Metal metadata snapshot (zero `MTLCreateSystemDefaultDevice`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalProbeProps {
    pub name: Option<String>,
    pub apple7_simdgroup: Option<bool>,
    pub apple9_bf16: Option<bool>,
    pub apple10: Option<bool>,
    pub metal4: Option<bool>,
    pub wired_limit_mb: Option<u64>,
    pub recommended_working_set_bytes: Option<u64>,
    pub physical_memory_bytes: Option<u64>,
}

impl MetalProbeProps {
    /// Effective Metal wired ceiling derived strictly from verified positive inputs.
    pub fn effective_wired_limit(&self) -> Option<u64> {
        let from_mb = self
            .wired_limit_mb
            .filter(|&mb| mb > 0)
            .and_then(|mb| mb.checked_mul(1 << 20));
        from_mb.or_else(|| self.recommended_working_set_bytes.filter(|&b| b > 0))
    }
}

/// Context-free hardware discovery result from `Device::probe_props`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum DeviceProbeProps {
    Metal(MetalProbeProps),
    Cuda(CudaProbeProps),
    #[default]
    Unavailable,
}

/// Metadata-only CUDA driver query callbacks for deterministic testing and live discovery.
pub trait CudaMetadataSource {
    fn device_count(&mut self) -> Option<i32>;
    fn device_get(&mut self, ordinal: i32) -> Option<i32>;
    fn device_name(&mut self, dev: i32) -> Option<String>;
    fn device_total_mem(&mut self, dev: i32) -> Option<u64>;
    fn driver_version(&mut self) -> Option<i32>;
    fn device_attribute(&mut self, dev: i32, attr: i32) -> Option<i32>;
    fn is_windows(&self) -> bool;
}

/// Assemble a checked [`DeviceProbeProps`] using only metadata queries (zero context/allocation).
pub fn probe_cuda_props_with<S: CudaMetadataSource>(
    source: &mut S,
    ordinal: i32,
) -> DeviceProbeProps {
    use super::ffi::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        CU_DEVICE_ATTRIBUTE_TCC_DRIVER,
        CU_DEVICE_ATTRIBUTE_WARP_SIZE,
    };
    if ordinal < 0 {
        return DeviceProbeProps::Unavailable;
    }
    let Some(count) = source.device_count().filter(|&n| n > 0) else {
        return DeviceProbeProps::Unavailable;
    };
    if ordinal >= count {
        return DeviceProbeProps::Unavailable;
    }
    let Some(dev) = source.device_get(ordinal) else {
        return DeviceProbeProps::Unavailable;
    };
    let name = source.device_name(dev).filter(|s| !s.is_empty());
    let total_mem_bytes = source.device_total_mem(dev).filter(|&b| b > 0);
    let driver_version = source.driver_version().filter(|&v| v > 0);
    let sm_major = source
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .filter(|&v| v >= 0);
    let sm_minor = source
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .filter(|&v| v >= 0);
    let multiprocessor_count = source
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .filter(|&v| v > 0);
    let warp_size = source
        .device_attribute(dev, CU_DEVICE_ATTRIBUTE_WARP_SIZE)
        .filter(|&v| v > 0);
    let driver_model = if source.is_windows() {
        match source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_TCC_DRIVER) {
            Some(0) => CudaDriverModel::WindowsWddm,
            Some(1) => CudaDriverModel::WindowsTcc,
            _ => CudaDriverModel::Unknown,
        }
    } else {
        CudaDriverModel::Linux
    };
    DeviceProbeProps::Cuda(CudaProbeProps {
        ordinal,
        name,
        total_mem_bytes,
        sm_major,
        sm_minor,
        multiprocessor_count,
        warp_size,
        driver_version,
        ptx_version: None,
        driver_model,
        route_kind: None,
        effective_target_verified: false,
    })
}

/// Per-context checked CUDA attributes collected lazily on the Fast route only.
///
/// Every attribute is `Option` so unknown or failed driver queries disable affected specialized
/// rows rather than defaulting to zero or reusing another context's capabilities.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CudaFastContextCaps {
    /// Unique identifier for the owning retained CUDA context.
    pub context_id: u64,
    pub sm_major: Option<i32>,
    pub sm_minor: Option<i32>,
    pub driver_version: Option<i32>,
    pub warp_size: Option<i32>,
    pub multiprocessor_count: Option<i32>,
    pub max_threads_per_block: Option<i32>,
    pub max_shared_mem_per_block: Option<i32>,
    pub max_shared_mem_per_block_optin: Option<i32>,
    pub max_block_dim: Option<super::ffi::Dim3>,
    pub max_grid_dim: Option<super::ffi::Dim3>,
}

impl CudaFastContextCaps {
    /// Resolve architectural capabilities strictly from checked `(sm_major, sm_minor)`.
    pub const fn arch_caps(&self) -> Option<CudaArchCaps> {
        CudaArchCaps::from_checked_cc(self.sm_major, self.sm_minor)
    }

    /// True iff all resource-limit attributes required for checked Fast launch validation were
    /// queried cleanly and have positive valid bounds (`warp_size == 32`).
    pub fn has_required_resource_attrs(&self) -> bool {
        let Some(warp) = self.warp_size else { return false };
        let Some(max_threads) = self.max_threads_per_block else { return false };
        let Some(smem) = self.effective_shared_mem_limit() else { return false };
        let Some(block) = self.max_block_dim else { return false };
        let Some(grid) = self.max_grid_dim else { return false };
        let Some(sms) = self.multiprocessor_count else { return false };
        warp == 32
            && max_threads > 0
            && smem > 0
            && sms > 0
            && block.x > 0
            && block.y > 0
            && block.z > 0
            && grid.x > 0
            && grid.y > 0
            && grid.z > 0
    }

    /// Checked per-block static/dynamic shared memory ceiling (strictly positive).
    ///
    /// Clamped to `max_shared_mem_per_block` (matching `launch_threadgroups_checked`) until
    /// `cuFuncSetAttribute` opt-in shared memory configuration is wired end-to-end.
    pub fn effective_shared_mem_limit(&self) -> Option<usize> {
        let base = self.max_shared_mem_per_block.filter(|&v| v > 0)?;
        usize::try_from(base).ok()
    }
}

/// Collect checked per-context CUDA Fast capability and resource attributes via
/// [`CudaMetadataSource`] (shared between live `Device` and host-only tests).
pub fn collect_fast_context_caps_with<S: CudaMetadataSource>(
    source: &mut S,
    dev: i32,
    context_id: u64,
) -> CudaFastContextCaps {
    use super::ffi::{
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
        CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y,
        CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z,
        CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
        CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y,
        CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK,
        CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN,
        CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
        CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        CU_DEVICE_ATTRIBUTE_WARP_SIZE,
        Dim3,
    };
    let pos_u32 = |v: Option<i32>| v.filter(|&n| n > 0).and_then(|n| u32::try_from(n).ok());
    let bx = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_X));
    let by = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Y));
    let bz = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_BLOCK_DIM_Z));
    let gx = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X));
    let gy = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Y));
    let gz = pos_u32(source.device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_Z));
    CudaFastContextCaps {
        context_id,
        sm_major: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
            .filter(|&v| v >= 0),
        sm_minor: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
            .filter(|&v| v >= 0),
        driver_version: source.driver_version().filter(|&v| v > 0),
        warp_size: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_WARP_SIZE)
            .filter(|&v| v > 0),
        multiprocessor_count: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
            .filter(|&v| v > 0),
        max_threads_per_block: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_BLOCK)
            .filter(|&v| v > 0),
        max_shared_mem_per_block: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK)
            .filter(|&v| v > 0),
        max_shared_mem_per_block_optin: source
            .device_attribute(dev, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .filter(|&v| v > 0),
        max_block_dim: match (bx, by, bz) {
            (Some(x), Some(y), Some(z)) => Some(Dim3::new(x, y, z)),
            _ => None,
        },
        max_grid_dim: match (gx, gy, gz) {
            (Some(x), Some(y), Some(z)) => Some(Dim3::new(x, y, z)),
            _ => None,
        },
    }
}

#[cfg(test)]
#[path = "caps_tests.rs"]
mod tests;
