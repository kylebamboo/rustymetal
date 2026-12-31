//! Typed CUDA Fast-only architecture-suffixed compile plans and NVRTC suffix acceptance.
//!
//! Strictly isolated from T2 `ExecMode::Exact` (`NvrtcCompileOptions::bit_exact`). Never accepts
//! arbitrary arch overrides or Exact defines, and never infers `sm_120a` support from numeric
//! CUDA 12.8 compiler versions alone.

use super::{
    NVRTC_ERROR_COMPILATION, NVRTC_ERROR_INVALID_OPTION, NvrtcResult,
};
use crate::cuda::caps::CudaMmaFamily;
use std::collections::HashMap;
use std::sync::Mutex;

/// Exact specialized CUDA Fast target rows (never treat `sm_120a` as a superset of `90a`/`100a`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum FastArchTarget {
    /// Hopper (`CC 9.0`): `compute_90a` / `sm_90a`, `wgmma.mma_async`.
    Sm90a,
    /// Blackwell datacenter (`CC 10.0`): `compute_100a` / `sm_100a`, `tcgen05.mma` + TMEM.
    Sm100a,
    /// Blackwell GeForce/workstation (`CC 12.0`): `compute_120a` / `sm_120a`, warp `mma.sync` only.
    Sm120a,
}

impl FastArchTarget {
    /// All supported specialized Fast target rows in canonical order.
    pub const ALL: [Self; 3] = [Self::Sm90a, Self::Sm100a, Self::Sm120a];

    /// Resolve a specialized target strictly by exact `(major, minor)` compute capability.
    pub const fn from_cc(major: i32, minor: i32) -> Option<Self> {
        match (major, minor) {
            (9, 0) => Some(Self::Sm90a),
            (10, 0) => Some(Self::Sm100a),
            (12, 0) => Some(Self::Sm120a),
            _ => None,
        }
    }

    /// Parse an exact real architecture suffix (`sm_90a`, `sm_100a`, `sm_120a`).
    pub fn from_sm_str(s: &str) -> Option<Self> {
        match s {
            "sm_90a" => Some(Self::Sm90a),
            "sm_100a" => Some(Self::Sm100a),
            "sm_120a" => Some(Self::Sm120a),
            _ => None,
        }
    }

    /// Parse an exact virtual architecture suffix (`compute_90a`, `compute_100a`, `compute_120a`).
    pub fn from_compute_str(s: &str) -> Option<Self> {
        match s {
            "compute_90a" => Some(Self::Sm90a),
            "compute_100a" => Some(Self::Sm100a),
            "compute_120a" => Some(Self::Sm120a),
            _ => None,
        }
    }

    /// Exact real target spelling (`sm_90a`, `sm_100a`, `sm_120a`).
    pub const fn sm_target(self) -> &'static str {
        match self {
            Self::Sm90a => "sm_90a",
            Self::Sm100a => "sm_100a",
            Self::Sm120a => "sm_120a",
        }
    }

    /// Exact virtual target spelling passed to NVRTC (`compute_90a`, `compute_100a`, `compute_120a`).
    pub const fn compute_target(self) -> &'static str {
        match self {
            Self::Sm90a => "compute_90a",
            Self::Sm100a => "compute_100a",
            Self::Sm120a => "compute_120a",
        }
    }

    /// Checked `(major, minor)` compute capability.
    pub const fn cc(self) -> (i32, i32) {
        match self {
            Self::Sm90a => (9, 0),
            Self::Sm100a => (10, 0),
            Self::Sm120a => (12, 0),
        }
    }

    /// Matrix-multiply instruction family for this row.
    pub const fn family(self) -> CudaMmaFamily {
        match self {
            Self::Sm90a => CudaMmaFamily::Wgmma,
            Self::Sm100a => CudaMmaFamily::Tcgen05Tmem { tmem_kib_per_cta: 256 },
            Self::Sm120a => CudaMmaFamily::WarpMmaSync,
        }
    }

    /// Stable compact tag for cache key and manifest serialization.
    pub const fn family_tag(self) -> &'static str {
        match self {
            Self::Sm90a => "wgmma",
            Self::Sm100a => "tcgen05_tmem256",
            Self::Sm120a => "warp_mma_sync",
        }
    }

    /// Fixed preprocessor macro selecting this architecture family in Fast CUDA sources.
    pub const fn family_macro(self) -> &'static str {
        match self {
            Self::Sm90a => "-DRX_CUDA_FAST_SM90A=1",
            Self::Sm100a => "-DRX_CUDA_FAST_SM100A=1",
            Self::Sm120a => "-DRX_CUDA_FAST_SM120A=1",
        }
    }

    /// Pinned `AUTO_*` diagnostic emitted strictly after checked bind succeeds.
    pub const fn auto_code(self) -> &'static str {
        match self {
            Self::Sm90a => "AUTO_SM90_WGMMA",
            Self::Sm100a => "AUTO_SM100_TCGEN05",
            Self::Sm120a => "AUTO_SM120_MMA_SYNC",
        }
    }

    /// Minimum CUDA driver version (`cuDriverGetVersion`).
    pub const fn min_driver_version(self) -> i32 {
        match self {
            Self::Sm90a => 12000,
            Self::Sm100a | Self::Sm120a => 12080,
        }
    }

    /// Minimum CUDA toolkit/NVRTC `(major, minor)` version floor.
    pub const fn min_compiler_version(self) -> (i32, i32) {
        match self {
            Self::Sm90a => (12, 0),
            Self::Sm100a | Self::Sm120a => (12, 8),
        }
    }

    /// Minimum emitted PTX ISA `(major, minor)` floor.
    pub const fn min_ptx_version(self) -> (u32, u32) {
        match self {
            Self::Sm90a => (8, 0),
            Self::Sm100a | Self::Sm120a => (8, 7),
        }
    }

    /// True for Blackwell (`sm_100a` / `sm_120a`) where the CUDA 12.8 / PTX 8.7 floor applies.
    pub const fn is_blackwell(self) -> bool {
        matches!(self, Self::Sm100a | Self::Sm120a)
    }

    /// Compare a `(major, minor)` compiler version against this row's minimum compiler floor.
    pub const fn meets_compiler_floor(self, version: (i32, i32)) -> bool {
        let min = self.min_compiler_version();
        version.0 > min.0 || (version.0 == min.0 && version.1 >= min.1)
    }

    /// Compare a `(major, minor)` PTX ISA version against this row's minimum PTX floor.
    pub const fn meets_ptx_floor(self, ptx: (u32, u32)) -> bool {
        let min = self.min_ptx_version();
        ptx.0 > min.0 || (ptx.0 == min.0 && ptx.1 >= min.1)
    }
}

/// Typed Fast-only NVRTC compile plan (one typed arch option + fixed T1 flags/macros).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FastCompilePlan {
    pub target: FastArchTarget,
    pub tier: &'static str,
    pub variant: &'static str,
    pub entry_symbol: &'static str,
    pub abi_revision: u32,
}

impl FastCompilePlan {
    /// Deterministic ordered NVRTC CLI options for this Fast target row.
    ///
    /// Emits exactly one `--gpu-architecture=compute_Xa` flag, fixed T1 flags, `RX_CUDA_FAST=1`,
    /// and the single family selector macro. Never emits Exact flags or arbitrary overrides.
    pub fn to_nvrtc_args(&self) -> Vec<String> {
        vec![
            format!("--gpu-architecture={}", self.target.compute_target()),
            "--std=c++17".into(),
            "--fmad=true".into(),
            "--use_fast_math".into(),
            "-DRX_CUDA_FAST=1".into(),
            self.target.family_macro().into(),
        ]
    }
}

/// Self-contained live instruction witness compiled by NVRTC to prove exact suffix acceptance.
///
/// Each witness executes one target-family PTX instruction with a live output write so NVRTC
/// cannot dead-code eliminate the instruction or silently accept an unsupported arch suffix.
pub const fn suffix_acceptance_witness(target: FastArchTarget) -> &'static str {
    match target {
        FastArchTarget::Sm90a => {
            r#"extern "C" __global__ void rx_probe_sm90a_wgmma(unsigned long long desc_a, unsigned long long desc_b, float *out) {
#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM90A)
#error "missing RX_CUDA_FAST_SM90A"
#endif
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, 1, 1, 1, 0, 0;\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3), "+f"(d4), "+f"(d5), "+f"(d6), "+f"(d7)
        : "l"(desc_a), "l"(desc_b));
    asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (threadIdx.x == 0) out[0] = d0 + d1 + d2 + d3 + d4 + d5 + d6 + d7;
}
"#
        }
        FastArchTarget::Sm100a => {
            r#"extern "C" __global__ void rx_probe_sm100a_tcgen05(unsigned long long desc_a, unsigned long long desc_b, unsigned int idesc, unsigned int *out) {
#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM100A)
#error "missing RX_CUDA_FAST_SM100A"
#endif
    __shared__ alignas(8) unsigned long long mbar;
    __shared__ alignas(4) unsigned int tmem_addr;
    unsigned int mbar_smem = (unsigned int)__cvta_generic_to_shared(&mbar);
    unsigned int tmem_smem = (unsigned int)__cvta_generic_to_shared(&tmem_addr);
    if (threadIdx.x == 0u) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" :: "r"(mbar_smem) : "memory");
    }
    __syncthreads();
    if ((threadIdx.x >> 5) == 0u) {
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 32;\n"
                     :: "r"(tmem_smem) : "memory");
    }
    __syncthreads();
    unsigned int dst = tmem_addr;
    if (threadIdx.x == 0u) {
        unsigned int m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
        asm volatile(
            "{\n"
            "  .reg .pred p_acc;\n"
            "  setp.ne.u32 p_acc, 0, 0;\n"
            "  tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%4, %5, %6, %7}, p_acc;\n"
            "}\n"
            :: "r"(dst), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(m0), "r"(m1), "r"(m2), "r"(m3)
            : "memory");
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n"
                     :: "r"(mbar_smem) : "memory");
        asm volatile(
            "{\n"
            "  .reg .pred p_done;\n"
            "PROBE_WAIT:\n"
            "  mbarrier.try_wait.parity.shared::cta.b64 p_done, [%0], 0;\n"
            "  @!p_done bra PROBE_WAIT;\n"
            "}\n"
            :: "r"(mbar_smem) : "memory");
    }
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    unsigned int loaded = 0u;
    if ((threadIdx.x >> 5) == 0u) {
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x1.b32 {%0}, [%1];\n"
                     : "=r"(loaded) : "r"(dst) : "memory");
        asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    }
    __syncthreads();
    if ((threadIdx.x >> 5) == 0u) {
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 32;\n" :: "r"(dst) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
    }
    if (threadIdx.x == 0u) out[0] = loaded;
}
"#
        }
        FastArchTarget::Sm120a => {
            r#"extern "C" __global__ void rx_probe_sm120a_mma_sync(unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3, unsigned int b0, unsigned int b1, float *out) {
#if !defined(RX_CUDA_FAST) || !defined(RX_CUDA_FAST_SM120A)
#error "missing RX_CUDA_FAST_SM120A"
#endif
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    if (threadIdx.x == 0) out[0] = d0 + d1 + d2 + d3;
}
"#
        }
    }
}

/// Entry symbol name of [`suffix_acceptance_witness`] for `target`.
pub const fn suffix_acceptance_witness_symbol(target: FastArchTarget) -> &'static str {
    match target {
        FastArchTarget::Sm90a => "rx_probe_sm90a_wgmma",
        FastArchTarget::Sm100a => "rx_probe_sm100a_tcgen05",
        FastArchTarget::Sm120a => "rx_probe_sm120a_mma_sync",
    }
}

/// Typed NVRTC failure distinguishing missing compiler, unsupported target suffix, and source error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FastNvrtcFailure {
    /// NVRTC library is unavailable on this host.
    Unavailable(String),
    /// Loaded NVRTC rejected the requested `--gpu-architecture=<target>` option/suffix.
    UnsupportedTarget { target: String, code: NvrtcResult, log: String },
    /// NVRTC accepted the target option but source compilation failed.
    CompileError { code: NvrtcResult, log: String },
}

/// Classify a non-zero `nvrtcCompileProgram` result into target-option refusal vs source error.
pub fn classify_nvrtc_failure(
    code: NvrtcResult,
    target: &str,
    log: &str,
) -> FastNvrtcFailure {
    let lower = log.to_ascii_lowercase();
    let mentions_bad_arch = lower.contains("--gpu-architecture")
        || lower.contains("invalid value")
        || lower.contains("unsupported gpu architecture")
        || lower.contains("not supported for option")
        || (lower.contains(&target.to_ascii_lowercase()) && lower.contains("option"));
    if code == NVRTC_ERROR_INVALID_OPTION || (code == NVRTC_ERROR_COMPILATION && mentions_bad_arch) {
        FastNvrtcFailure::UnsupportedTarget {
            target: target.to_string(),
            code,
            log: log.to_string(),
        }
    } else {
        FastNvrtcFailure::CompileError { code, log: log.to_string() }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct AcceptanceKey {
    compiler_identity: String,
    target: FastArchTarget,
    ordered_args: Vec<String>,
}

type AcceptanceOutcome = Result<(u32, u32), FastNvrtcFailure>;

/// Per-process memoization of actual exact-suffix NVRTC compile acceptance.
///
/// Keyed by `(compiler_identity, target, ordered_args)` so a different compiler binary, target,
/// or option set is always probed independently.
#[derive(Debug, Default)]
pub struct NvrtcSuffixAcceptanceCache {
    entries: Mutex<HashMap<AcceptanceKey, AcceptanceOutcome>>,
}

impl NvrtcSuffixAcceptanceCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up cached suffix acceptance or run `probe` once for `(compiler_identity, target, args)`.
    ///
    /// When `compiler_identity` is empty (unresolved binary identity), bypasses memoization and
    /// runs `probe` directly so an unknown library swap can never reuse stale acceptance.
    pub fn check_or_probe(
        &self,
        compiler_identity: &str,
        target: FastArchTarget,
        ordered_args: &[String],
        probe: impl FnOnce() -> Result<(u32, u32), FastNvrtcFailure>,
    ) -> Result<(u32, u32), FastNvrtcFailure> {
        if compiler_identity.is_empty() {
            return probe();
        }
        let key = AcceptanceKey {
            compiler_identity: compiler_identity.to_string(),
            target,
            ordered_args: ordered_args.to_vec(),
        };
        if let Some(cached) = self
            .entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
            .cloned()
        {
            return cached;
        }
        let res = probe();
        self.entries
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, res.clone());
        res
    }
}
