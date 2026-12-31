//! Closed architecture-suffixed CUDA Fast variant registry and checked geometry/contract guards.
//!
//! All three dense F16 candidates start as `qualification_only = true` until a matching C5
//! portable CUDA Fast warp-MMA baseline demonstrates `>= 10%` paired median GPU-time reduction.

use super::FastDispatchError;
use core::mem::offset_of;
use metal::MTLSize;
use metal::cuda::{CudaFastContextCaps, CudaMmaFamily, FastArchTarget};

/// ABI revision shared between Rust [`FastDenseF16Params`] and `fast_dense_abi.cuh`.
pub const FAST_DENSE_F16_ABI_REV: u32 = 1;

/// Reflected parameter byte sizes (`const u16* a`, `const u16* b`, `u16* c`, `RxFastDenseF16Params`).
pub const FAST_DENSE_F16_PARAM_SIZES: &[usize] = &[8, 8, 8, 48];

/// Exact reflected `(offset, size)` parameter ABI layout checked before `AUTO_*` emission.
pub const FAST_DENSE_F16_PARAM_LAYOUT: &[(usize, usize)] = &[(0, 8), (8, 8), (16, 8), (24, 48)];

/// Largest `K` representable without 32-bit rounded-tile overflow for `BK = 16` (`0xffff_fff0`).
pub const FAST_DENSE_F16_MAX_K: u32 = u32::MAX - 15;

/// Fixed-width C ABI parameter block mirroring `RxFastDenseF16Params` in `fast_dense_abi.cuh`.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FastDenseF16Params {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub abi_rev: u32,
    pub a_rs: u64,
    pub b_rs: u64,
    pub c_rs: u64,
    pub flags: u32,
    pub pad: u32,
}

const _: () = assert!(size_of::<FastDenseF16Params>() == 48);
const _: () = assert!(align_of::<FastDenseF16Params>() == 8);
const _: () = assert!(offset_of!(FastDenseF16Params, m) == 0);
const _: () = assert!(offset_of!(FastDenseF16Params, n) == 4);
const _: () = assert!(offset_of!(FastDenseF16Params, k) == 8);
const _: () = assert!(offset_of!(FastDenseF16Params, abi_rev) == 12);
const _: () = assert!(offset_of!(FastDenseF16Params, a_rs) == 16);
const _: () = assert!(offset_of!(FastDenseF16Params, b_rs) == 24);
const _: () = assert!(offset_of!(FastDenseF16Params, c_rs) == 32);
const _: () = assert!(offset_of!(FastDenseF16Params, flags) == 40);
const _: () = assert!(offset_of!(FastDenseF16Params, pad) == 44);

impl FastDenseF16Params {
    /// Serialize to 48 little-endian/native ABI bytes for `ComputeEncoder::set_bytes`.
    pub fn to_bytes(self) -> [u8; 48] {
        let mut out = [0u8; 48];
        out[0..4].copy_from_slice(&self.m.to_ne_bytes());
        out[4..8].copy_from_slice(&self.n.to_ne_bytes());
        out[8..12].copy_from_slice(&self.k.to_ne_bytes());
        out[12..16].copy_from_slice(&self.abi_rev.to_ne_bytes());
        out[16..24].copy_from_slice(&self.a_rs.to_ne_bytes());
        out[24..32].copy_from_slice(&self.b_rs.to_ne_bytes());
        out[32..40].copy_from_slice(&self.c_rs.to_ne_bytes());
        out[40..44].copy_from_slice(&self.flags.to_ne_bytes());
        out[44..48].copy_from_slice(&self.pad.to_ne_bytes());
        out
    }
}

/// Operand/output dtype classification for Fast GEMM contract checks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum FastDtype {
    F16,
    BF16,
    F32,
    Other,
}

impl FastDtype {
    pub const fn byte_size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
            Self::Other => 0,
        }
    }
}

/// Concrete dense GEMM launch request checked before artifact acquisition or driver dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastDenseF16Request {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
    pub a_dtype: FastDtype,
    pub b_dtype: FastDtype,
    pub c_dtype: FastDtype,
    pub a_rs: i64,
    pub a_cs: i64,
    pub b_rs: i64,
    pub b_cs: i64,
    pub c_rs: i64,
    pub c_cs: i64,
    /// Effective device addresses (base + byte offset) for alignment & output-aliasing checks.
    pub a_addr: u64,
    pub b_addr: u64,
    pub c_addr: u64,
    /// Requested cluster size (must be `1` in Slice 2).
    pub cluster_size: u8,
    /// Requested CTA group size (must be `1` in Slice 2).
    pub cta_group: u8,
    /// Requested TMA multicast (must be `false` in Slice 2).
    pub tma_multicast: bool,
}

impl FastDenseF16Request {
    /// Construct a valid contiguous single-batch row-major F16 GEMM request with non-overlapping
    /// 16-byte aligned addresses.
    pub fn contiguous_f16(m: usize, n: usize, k: usize) -> Self {
        let a_bytes = (m.saturating_mul(k).saturating_mul(2) as u64).next_multiple_of(256).max(256);
        let b_bytes = (k.saturating_mul(n).saturating_mul(2) as u64).next_multiple_of(256).max(256);
        let a_addr = 0x1000_0000u64;
        let b_addr = a_addr.saturating_add(a_bytes);
        let c_addr = b_addr.saturating_add(b_bytes);
        Self {
            m,
            n,
            k,
            batch: 1,
            a_dtype: FastDtype::F16,
            b_dtype: FastDtype::F16,
            c_dtype: FastDtype::F16,
            a_rs: k as i64,
            a_cs: 1,
            b_rs: n as i64,
            b_cs: 1,
            c_rs: n as i64,
            c_cs: 1,
            a_addr,
            b_addr,
            c_addr,
            cluster_size: 1,
            cta_group: 1,
            tma_multicast: false,
        }
    }
}

/// Static specialized Fast kernel descriptor in the closed registry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct FastDenseF16Variant {
    pub id: &'static str,
    pub target: FastArchTarget,
    pub family: CudaMmaFamily,
    pub entry_symbol: &'static str,
    pub abi_revision: u32,
    pub param_sizes: &'static [usize],
    pub param_layout: &'static [(usize, usize)],
    pub tile_m: u32,
    pub tile_n: u32,
    pub tile_k: u32,
    pub threads_per_block: u32,
    pub static_smem_bytes: usize,
    pub dynamic_smem_bytes: usize,
    pub qualification_only: bool,
    pub swizzle_enabled: bool,
}

/// Closed table of the three architecture-suffixed dense F16 qualification candidates.
pub const SPECIALIZED_DENSE_F16_VARIANTS: [FastDenseF16Variant; 3] = [
    FastDenseF16Variant {
        id: "dense_f16_v1",
        target: FastArchTarget::Sm90a,
        family: CudaMmaFamily::Wgmma,
        entry_symbol: "rx_fast_sm90a_dense_f16_v1",
        abi_revision: FAST_DENSE_F16_ABI_REV,
        param_sizes: FAST_DENSE_F16_PARAM_SIZES,
        param_layout: FAST_DENSE_F16_PARAM_LAYOUT,
        tile_m: 64,
        tile_n: 64,
        tile_k: 16,
        threads_per_block: 128,
        static_smem_bytes: (64 * 16 + 64 * 16) * 2,
        dynamic_smem_bytes: 0,
        qualification_only: true,
        swizzle_enabled: false,
    },
    FastDenseF16Variant {
        id: "dense_f16_v1",
        target: FastArchTarget::Sm100a,
        family: CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 },
        entry_symbol: "rx_fast_sm100a_dense_f16_v1",
        abi_revision: FAST_DENSE_F16_ABI_REV,
        param_sizes: FAST_DENSE_F16_PARAM_SIZES,
        param_layout: FAST_DENSE_F16_PARAM_LAYOUT,
        tile_m: 64,
        tile_n: 64,
        tile_k: 16,
        threads_per_block: 128,
        static_smem_bytes: (64 * 16 + 64 * 16) * 2 + 16,
        dynamic_smem_bytes: 0,
        qualification_only: true,
        swizzle_enabled: false,
    },
    FastDenseF16Variant {
        id: "dense_f16_v1",
        target: FastArchTarget::Sm120a,
        family: CudaMmaFamily::WarpMmaSync,
        entry_symbol: "rx_fast_sm120a_dense_f16_v1",
        abi_revision: FAST_DENSE_F16_ABI_REV,
        param_sizes: FAST_DENSE_F16_PARAM_SIZES,
        param_layout: FAST_DENSE_F16_PARAM_LAYOUT,
        tile_m: 32,
        tile_n: 32,
        tile_k: 16,
        threads_per_block: 128,
        static_smem_bytes: (32 * 16 + 16 * 32) * 2,
        dynamic_smem_bytes: 0,
        qualification_only: true,
        swizzle_enabled: false,
    },
];

/// Independently registered portable Fast fallback entry (absent by default until C5 lands).
#[derive(Copy, Clone, Debug)]
pub struct PortableFastEntry {
    pub variant_id: &'static str,
    pub entry_symbol: &'static str,
    pub abi_revision: u32,
    pub param_layout: &'static [(usize, usize)],
    pub tile_m: u32,
    pub tile_n: u32,
    pub threads_per_block: u32,
    pub static_smem_bytes: usize,
    pub supports_request: fn(&FastDenseF16Request) -> bool,
}

/// Checked launch geometry and serialized ABI parameters.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LaunchGeometry {
    pub grid: MTLSize,
    pub block: MTLSize,
    pub dynamic_smem: usize,
    pub params: FastDenseF16Params,
}

/// Selection outcome produced by [`FastRegistry::select`].
#[derive(Clone, Debug)]
pub enum SelectionOutcome {
    Specialized { variant: FastDenseF16Variant, geometry: LaunchGeometry },
    PortableFallback { entry: PortableFastEntry, geometry: LaunchGeometry, reason: String },
}

/// Registry controlling specialized vs portable CUDA Fast dispatch.
#[derive(Clone, Debug)]
pub struct FastRegistry {
    pub allow_qualification: bool,
    pub portable: Option<PortableFastEntry>,
}

impl FastRegistry {
    /// Production default: qualification-only rows are not auto-admitted until C5 payback passes,
    /// and no portable Fast dense F16 baseline is registered yet.
    pub const fn default_production() -> Self {
        Self { allow_qualification: false, portable: None }
    }

    /// Qualification harness registry admitting the three specialized candidates for testing.
    pub const fn for_qualification() -> Self {
        Self { allow_qualification: true, portable: None }
    }

    /// Attach an independently registered portable Fast entry.
    pub const fn with_portable(mut self, entry: PortableFastEntry) -> Self {
        self.portable = Some(entry);
        self
    }

    /// Look up the specialized variant for `target`.
    pub fn variant_for(target: FastArchTarget) -> FastDenseF16Variant {
        match target {
            FastArchTarget::Sm90a => SPECIALIZED_DENSE_F16_VARIANTS[0],
            FastArchTarget::Sm100a => SPECIALIZED_DENSE_F16_VARIANTS[1],
            FastArchTarget::Sm120a => SPECIALIZED_DENSE_F16_VARIANTS[2],
        }
    }

    /// Select either a specialized architecture-suffixed variant or a registered portable Fast
    /// fallback, failing closed on out-of-slice features (cluster > 1, multicast), invalid
    /// spans/aliasing, or absent portable registration.
    pub fn select(
        &self,
        caps: &CudaFastContextCaps,
        req: &FastDenseF16Request,
    ) -> Result<SelectionOutcome, FastDispatchError> {
        // Hard out-of-slice refusals (never eligible for SUBOPTIMAL_FALLBACK).
        if req.cluster_size != 1 || req.cta_group != 1 || req.tma_multicast {
            return Err(FastDispatchError::Unsupported(format!(
                "CUDA Fast Slice 2 admits cluster=1, cta_group=1, multicast=false only (got cluster={}, cta_group={}, multicast={})",
                req.cluster_size, req.cta_group, req.tma_multicast
            )));
        }
        // Reject zero/non-positive dims, span overflow, and output aliasing unconditionally.
        let (a_bytes, b_bytes, c_bytes) = validate_spans_and_aliasing(req)?;
        let _ = (a_bytes, b_bytes, c_bytes);

        match try_select_specialized(self.allow_qualification, caps, req) {
            Ok(outcome) => Ok(outcome),
            Err(miss_reason) => {
                if let Some(portable) = self.portable
                    && (portable.supports_request)(req)
                    && let Ok(geom) = build_checked_geometry(
                        caps,
                        req,
                        portable.tile_m,
                        portable.tile_n,
                        16,
                        portable.threads_per_block,
                        portable.static_smem_bytes,
                        0,
                        portable.abi_revision,
                    )
                {
                    return Ok(SelectionOutcome::PortableFallback {
                        entry: portable,
                        geometry: geom,
                        reason: miss_reason,
                    });
                }
                Err(FastDispatchError::Unsupported(format!(
                    "CUDA Fast dense F16 route unavailable ({miss_reason}); no eligible portable Fast variant registered"
                )))
            }
        }
    }
}

fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> Option<bool> {
    let a_end = a_start.checked_add(a_len)?;
    let b_end = b_start.checked_add(b_len)?;
    Some(a_start < b_end && b_start < a_end)
}

fn validate_spans_and_aliasing(req: &FastDenseF16Request) -> Result<(u64, u64, u64), FastDispatchError> {
    if req.m == 0 || req.n == 0 || req.k == 0 || req.batch == 0 {
        return Err(FastDispatchError::Unsupported(
            "CUDA Fast dense GEMM requires positive M, N, K, and batch".into(),
        ));
    }
    let a_eb = req.a_dtype.byte_size() as u64;
    let b_eb = req.b_dtype.byte_size() as u64;
    let c_eb = req.c_dtype.byte_size() as u64;
    if a_eb == 0 || b_eb == 0 || c_eb == 0 {
        return Err(FastDispatchError::Unsupported("unsupported Fast GEMM dtype".into()));
    }
    let m = u64::try_from(req.m).map_err(|_| FastDispatchError::Unsupported("M overflow".into()))?;
    let n = u64::try_from(req.n).map_err(|_| FastDispatchError::Unsupported("N overflow".into()))?;
    let k = u64::try_from(req.k).map_err(|_| FastDispatchError::Unsupported("K overflow".into()))?;
    let batch =
        u64::try_from(req.batch).map_err(|_| FastDispatchError::Unsupported("batch overflow".into()))?;
    let checked_bytes = |d0: u64, d1: u64, eb: u64, name: &str| -> Result<u64, FastDispatchError> {
        batch
            .checked_mul(d0)
            .and_then(|v| v.checked_mul(d1))
            .and_then(|v| v.checked_mul(eb))
            .ok_or_else(|| FastDispatchError::Unsupported(format!("{name} byte span overflow")))
    };
    let a_bytes = checked_bytes(m, k, a_eb, "A")?;
    let b_bytes = checked_bytes(k, n, b_eb, "B")?;
    let c_bytes = checked_bytes(m, n, c_eb, "C")?;
    let ca = ranges_overlap(req.c_addr, c_bytes, req.a_addr, a_bytes)
        .ok_or_else(|| FastDispatchError::Unsupported("C/A address range overflow".into()))?;
    let cb = ranges_overlap(req.c_addr, c_bytes, req.b_addr, b_bytes)
        .ok_or_else(|| FastDispatchError::Unsupported("C/B address range overflow".into()))?;
    if ca || cb {
        return Err(FastDispatchError::Unsupported(
            "CUDA Fast output buffer C must not alias input A or B".into(),
        ));
    }
    Ok((a_bytes, b_bytes, c_bytes))
}

fn try_select_specialized(
    allow_qualification: bool,
    caps: &CudaFastContextCaps,
    req: &FastDenseF16Request,
) -> Result<SelectionOutcome, String> {
    if !caps.has_required_resource_attrs() {
        return Err("missing or invalid required CUDA context resource attributes".into());
    }
    let (Some(maj), Some(min)) = (caps.sm_major, caps.sm_minor) else {
        return Err("missing checked CUDA compute capability".into());
    };
    let Some(target) = FastArchTarget::from_cc(maj, min) else {
        return Err(format!("CC {maj}.{min} has no specialized CUDA Fast row"));
    };
    let variant = FastRegistry::variant_for(target);
    if variant.qualification_only && !allow_qualification {
        return Err(format!(
            "{} dense F16 variant is qualification-only pending C5 payback gate",
            target.sm_target()
        ));
    }
    if req.batch != 1 {
        return Err(format!("specialized dense F16 requires batch == 1 (got {})", req.batch));
    }
    if req.a_dtype != FastDtype::F16
        || req.b_dtype != FastDtype::F16
        || req.c_dtype != FastDtype::F16
    {
        return Err("specialized dense GEMM requires F16 x F16 -> F16".into());
    }
    if req.a_cs != 1
        || req.b_cs != 1
        || req.c_cs != 1
        || req.a_rs != req.k as i64
        || req.b_rs != req.n as i64
        || req.c_rs != req.n as i64
    {
        return Err("specialized dense F16 requires contiguous row-major A, B, and C".into());
    }
    if !req.a_addr.is_multiple_of(16)
        || !req.b_addr.is_multiple_of(16)
        || !req.c_addr.is_multiple_of(16)
    {
        return Err("specialized dense F16 requires 16-byte aligned buffer addresses".into());
    }
    let geometry = build_checked_geometry(
        caps,
        req,
        variant.tile_m,
        variant.tile_n,
        variant.tile_k,
        variant.threads_per_block,
        variant.static_smem_bytes,
        variant.dynamic_smem_bytes,
        variant.abi_revision,
    )?;
    Ok(SelectionOutcome::Specialized { variant, geometry })
}

#[allow(clippy::too_many_arguments)]
fn build_checked_geometry(
    caps: &CudaFastContextCaps,
    req: &FastDenseF16Request,
    tile_m: u32,
    tile_n: u32,
    tile_k: u32,
    threads_per_block: u32,
    static_smem_bytes: usize,
    dynamic_smem_bytes: usize,
    abi_revision: u32,
) -> Result<LaunchGeometry, String> {
    let m = u32::try_from(req.m).map_err(|_| "M exceeds u32::MAX".to_string())?;
    let n = u32::try_from(req.n).map_err(|_| "N exceeds u32::MAX".to_string())?;
    let k = u32::try_from(req.k).map_err(|_| "K exceeds u32::MAX".to_string())?;
    let bk = tile_k.max(1);
    if k.checked_next_multiple_of(bk).is_none() {
        return Err(format!(
            "K ({k}) exceeds representable rounded u32 tile bound ({})",
            u32::MAX - (bk - 1)
        ));
    }
    let gx = n.div_ceil(tile_n.max(1));
    let gy = m.div_ceil(tile_m.max(1));
    let gz = 1u32;

    let max_grid = caps.max_grid_dim.ok_or_else(|| "missing max_grid_dim".to_string())?;
    if gx == 0 || gy == 0 || gx > max_grid.x || gy > max_grid.y || gz > max_grid.z {
        return Err(format!("grid ({gx}, {gy}, {gz}) exceeds context limit {max_grid:?}"));
    }
    let max_block = caps.max_block_dim.ok_or_else(|| "missing max_block_dim".to_string())?;
    let max_threads = caps
        .max_threads_per_block
        .filter(|&v| v > 0)
        .ok_or_else(|| "missing max_threads_per_block".to_string())? as u32;
    if threads_per_block == 0 || threads_per_block > max_block.x || threads_per_block > max_threads
    {
        return Err(format!(
            "block threads {threads_per_block} exceeds limit ({max_threads}, block.x={})",
            max_block.x
        ));
    }
    let smem_limit = caps
        .effective_shared_mem_limit()
        .ok_or_else(|| "missing shared memory limit".to_string())?;
    let total_smem = static_smem_bytes
        .checked_add(dynamic_smem_bytes)
        .ok_or_else(|| "shared memory overflow".to_string())?;
    if total_smem > smem_limit {
        return Err(format!("shared memory {total_smem} B exceeds limit {smem_limit} B"));
    }
    let a_rs = u64::try_from(req.a_rs).map_err(|_| "negative a_rs".to_string())?;
    let b_rs = u64::try_from(req.b_rs).map_err(|_| "negative b_rs".to_string())?;
    let c_rs = u64::try_from(req.c_rs).map_err(|_| "negative c_rs".to_string())?;
    Ok(LaunchGeometry {
        grid: MTLSize::new(gx as usize, gy as usize, gz as usize),
        block: MTLSize::new(threads_per_block as usize, 1, 1),
        dynamic_smem: dynamic_smem_bytes,
        params: FastDenseF16Params {
            m,
            n,
            k,
            abi_rev: abi_revision,
            a_rs,
            b_rs,
            c_rs,
            flags: 0,
            pad: 0,
        },
    })
}
