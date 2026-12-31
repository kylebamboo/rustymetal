//! Bounded runtime thresholds for Tier T1 (`ExecMode::Fast`) kernel dispatch.
//!
//! [`T1Thresholds`] exposes a closed, `make test` + `fpcheck`-covered parameter tuple used
//! strictly on `ExecMode::Fast` GPU dispatch paths (`eval/{params,fast_matmul,fast_quant,fast_attn}.rs`).
//! `ExecMode::Exact` (`T2`), `--cpu`, and `--no-tune-profile` never read these thresholds and
//! always execute the fixed `0-ULP` `GPU == CPU` schedules.

use crate::{Error, ExecMode, Result};
use std::cell::Cell;
use std::marker::PhantomData;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Tested inclusive bounds for [`T1Thresholds::t1_gemm_min_m`] (never `<= 4` so `M = 1..=4`
/// decode and MTP verify paths remain untouched).
pub const T1_GEMM_MIN_M_BOUNDS: (u32, u32) = (5, 16);
/// Tested inclusive bounds for [`T1Thresholds::t1_gemm_mm64_min_m`].
pub const T1_GEMM_MM64_MIN_M_BOUNDS: (u32, u32) = (24, 64);
/// Tested inclusive bounds for [`T1Thresholds::t1_gguf_act_mm64_min_rows`].
pub const T1_GGUF_ACT_MM64_MIN_ROWS_BOUNDS: (usize, usize) = (24, 64);
/// Tested inclusive bounds for [`T1Thresholds::t1_moe_mm_min_rows`].
pub const T1_MOE_MM_MIN_ROWS_BOUNDS: (usize, usize) = (4, 32);
/// Tested inclusive bounds for [`T1Thresholds::flash_decode_splitk_target_tgs`].
pub const FLASH_DECODE_SPLITK_TARGET_TGS_BOUNDS: (usize, usize) = (128, 512);
/// Tested inclusive bounds for [`T1Thresholds::slc_strip_budget_mib`] (locked at `0` until a
/// serving consumer exists).
pub const SLC_STRIP_BUDGET_MIB_BOUNDS: (usize, usize) = (0, 0);

/// Bounded Tier T1 (`ExecMode::Fast`) dispatch thresholds.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct T1Thresholds {
    /// Minimum `M` rows for T1 `simdgroup_matrix` GEMM (`[5..=16]`, default `8`).
    pub t1_gemm_min_m: u32,
    /// Minimum `M` rows for T1 `mm64` vs `mm32` (`[24..=64]`, default `32`).
    pub t1_gemm_mm64_min_m: u32,
    /// Minimum rows for T1 `t1_gguf_mm64_act` vs `t1_gguf_mm16_act` (`[24..=64]`, default `32`).
    pub t1_gguf_act_mm64_min_rows: usize,
    /// Target threadgroup count for Split-K FlashDecoding (`[128..=512]`, default `256`;
    /// retains `min_keys` floor and `2..=32` split cap).
    pub flash_decode_splitk_target_tgs: usize,
    /// SLC strip budget in MiB (`[0..=0]`, default `0`; locked until a serving consumer exists).
    pub slc_strip_budget_mib: usize,
    /// Minimum routed rows for bucketed T1 MoE dispatch (default `32`).
    pub t1_moe_mm_min_rows: usize,
}

impl T1Thresholds {
    /// Static default T1 thresholds (matching the reviewed constants in `eval/params.rs` and
    /// `eval/fast_attn.rs`).
    pub const DEFAULT: Self = Self {
        t1_gemm_min_m: super::params::T1_GEMM_MIN_M,
        t1_gemm_mm64_min_m: super::params::T1_GEMM_MM64_MIN_M,
        t1_gguf_act_mm64_min_rows: super::params::T1_GGUF_ACT_MM64_MIN_ROWS,
        flash_decode_splitk_target_tgs: 256,
        slc_strip_budget_mib: 0,
        t1_moe_mm_min_rows: 32,
    };

    /// Validate every threshold against its tested inclusive bounds, failing closed with the
    /// pinned `Error::InvalidArgument` message on any out-of-bounds value.
    pub fn validate(&self) -> Result<()> {
        check_u32("t1_gemm_min_m", self.t1_gemm_min_m, T1_GEMM_MIN_M_BOUNDS)?;
        check_u32("t1_gemm_mm64_min_m", self.t1_gemm_mm64_min_m, T1_GEMM_MM64_MIN_M_BOUNDS)?;
        check_usize(
            "t1_gguf_act_mm64_min_rows",
            self.t1_gguf_act_mm64_min_rows,
            T1_GGUF_ACT_MM64_MIN_ROWS_BOUNDS,
        )?;
        check_usize(
            "flash_decode_splitk_target_tgs",
            self.flash_decode_splitk_target_tgs,
            FLASH_DECODE_SPLITK_TARGET_TGS_BOUNDS,
        )?;
        check_usize("t1_moe_mm_min_rows", self.t1_moe_mm_min_rows, T1_MOE_MM_MIN_ROWS_BOUNDS)?;
        check_usize("slc_strip_budget_mib", self.slc_strip_budget_mib, SLC_STRIP_BUDGET_MIB_BOUNDS)?;
        Ok(())
    }

    /// Pack a validated threshold tuple into a single `u64` for tear-free atomic loads/stores.
    pub const fn pack(self) -> u64 {
        (self.t1_gemm_min_m as u64 & 0xff)
            | ((self.t1_gemm_mm64_min_m as u64 & 0xff) << 8)
            | ((self.t1_gguf_act_mm64_min_rows as u64 & 0xff) << 16)
            | ((self.flash_decode_splitk_target_tgs as u64 & 0xffff) << 24)
            | ((self.slc_strip_budget_mib as u64 & 0xffff) << 40)
            | ((self.t1_moe_mm_min_rows as u64 & 0xff) << 56)
    }

    const fn unpack(bits: u64) -> Self {
        Self {
            t1_gemm_min_m: (bits & 0xff) as u32,
            t1_gemm_mm64_min_m: ((bits >> 8) & 0xff) as u32,
            t1_gguf_act_mm64_min_rows: ((bits >> 16) & 0xff) as usize,
            flash_decode_splitk_target_tgs: ((bits >> 24) & 0xffff) as usize,
            slc_strip_budget_mib: ((bits >> 40) & 0xffff) as usize,
            t1_moe_mm_min_rows: (bits >> 56) as usize,
        }
    }
}

impl Default for T1Thresholds {
    fn default() -> Self {
        Self::DEFAULT
    }
}

fn check_u32(field: &str, val: u32, (lo, hi): (u32, u32)) -> Result<()> {
    if val < lo || val > hi {
        return Err(Error::InvalidArgument(format!(
            "eval: T1 threshold {field}={val} outside tested bounds [{lo}..={hi}]"
        )));
    }
    Ok(())
}

fn check_usize(field: &str, val: usize, (lo, hi): (usize, usize)) -> Result<()> {
    if val < lo || val > hi {
        return Err(Error::InvalidArgument(format!(
            "eval: T1 threshold {field}={val} outside tested bounds [{lo}..={hi}]"
        )));
    }
    Ok(())
}

/// Process-wide active Tier T1 thresholds (bit-packed so concurrent dispatches never see a torn
/// tuple). Only read on `ExecMode::Fast` GPU dispatch paths.
static ACTIVE_T1_THRESHOLDS: AtomicU64 = AtomicU64::new(T1Thresholds::DEFAULT.pack());

thread_local! {
    static SCOPED_T1_THRESHOLDS: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Temporarily bind validated dispatch thresholds to the calling thread.
/// Drop nested guards in reverse order to restore the enclosing scope.
#[must_use]
pub struct T1ThresholdsGuard {
    previous: Option<u64>,
    thread_bound: PhantomData<Rc<()>>,
}

impl T1ThresholdsGuard {
    pub fn new(thresholds: T1Thresholds) -> Result<Self> {
        thresholds.validate()?;
        Ok(Self {
            previous: SCOPED_T1_THRESHOLDS.with(|active| active.replace(Some(thresholds.pack()))),
            thread_bound: PhantomData,
        })
    }
}

impl Drop for T1ThresholdsGuard {
    fn drop(&mut self) {
        SCOPED_T1_THRESHOLDS.with(|active| active.set(self.previous));
    }
}

/// Read the active [`T1Thresholds`] for `ExecMode::Fast` GPU dispatch.
#[inline]
pub fn active_t1_thresholds() -> T1Thresholds {
    T1Thresholds::unpack(
        SCOPED_T1_THRESHOLDS.with(Cell::get)
            .unwrap_or_else(|| ACTIVE_T1_THRESHOLDS.load(Ordering::Acquire)),
    )
}

/// Validate and install `thresholds` as the active Tier T1 thresholds.
///
/// Fails closed without modifying active state if any field is outside its tested bounds.
pub fn set_active_t1_thresholds(thresholds: T1Thresholds) -> Result<()> {
    thresholds.validate()?;
    ACTIVE_T1_THRESHOLDS.store(thresholds.pack(), Ordering::Release);
    Ok(())
}

/// Reset active Tier T1 thresholds back to [`T1Thresholds::DEFAULT`] (used by `--no-tune-profile`,
/// `--exact`/`--t2`, `--cpu`, and invalid/stale `tune_profile.json` fallback).
pub fn reset_active_t1_thresholds() {
    ACTIVE_T1_THRESHOLDS.store(T1Thresholds::DEFAULT.pack(), Ordering::Release);
}

/// Effective thresholds for `mode`: [`ExecMode::Exact`] strictly returns [`T1Thresholds::DEFAULT`]
/// without reading any runtime tuning state.
#[inline]
pub fn thresholds_for_mode(mode: ExecMode) -> T1Thresholds {
    match mode {
        ExecMode::Fast => active_t1_thresholds(),
        ExecMode::Exact => T1Thresholds::DEFAULT,
    }
}

/// Serializes unit tests that mutate [`ACTIVE_T1_THRESHOLDS`] against dispatch-lock tests.
#[cfg(test)]
pub(crate) static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::eval::fast_attn::{flash_decode_splits, flash_decode_splits_with};
    use crate::eval::fast_quant::{FastGgufActSchedule, fast_gguf_act_schedule};
    use crate::eval::params::{gguf_gemm_thresholds, use_t1_gemm, use_t1_gemm_mm64};
    use crate::{Array, AttnMask, Device, GgufWeight};
    use reference::gguf::GgufFormat;

    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            reset_active_t1_thresholds();
        }
    }

    fn lock_and_guard() -> (std::sync::MutexGuard<'static, ()>, ResetGuard) {
        let g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        reset_active_t1_thresholds();
        (g, ResetGuard)
    }

    #[test]
    fn moe_threshold_packs_in_high_byte_and_rejects_out_of_bounds() {
        for rows in [4, 8, 16, 32] {
            let tuple = T1Thresholds { t1_moe_mm_min_rows: rows, ..T1Thresholds::DEFAULT };
            assert!(tuple.validate().is_ok());
            assert_eq!(tuple.pack() >> 56, rows as u64);
            assert_eq!(T1Thresholds::unpack(tuple.pack()), tuple);
        }
        for rows in [3, 33] {
            let tuple = T1Thresholds { t1_moe_mm_min_rows: rows, ..T1Thresholds::DEFAULT };
            let Err(Error::InvalidArgument(message)) = tuple.validate() else {
                panic!("invalid MoE threshold was accepted");
            };
            assert_eq!(message, format!("eval: T1 threshold t1_moe_mm_min_rows={rows} outside tested bounds [4..=32]"));
        }
    }

    #[test]
    fn oob_and_exact() {
        let (_lock, _guard) = lock_and_guard();
        assert_eq!(T1Thresholds::default(), T1Thresholds::DEFAULT);
        assert!(T1Thresholds::DEFAULT.validate().is_ok());

        // Every OOB boundary refuses with the exact pinned string and never mutates active state.
        let oob_cases: [(&str, T1Thresholds, String); 12] = [
            (
                "gemm_min_m_lo",
                T1Thresholds { t1_gemm_min_m: 4, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]".into(),
            ),
            (
                "gemm_min_m_zero",
                T1Thresholds { t1_gemm_min_m: 0, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gemm_min_m=0 outside tested bounds [5..=16]".into(),
            ),
            (
                "gemm_min_m_hi",
                T1Thresholds { t1_gemm_min_m: 17, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gemm_min_m=17 outside tested bounds [5..=16]".into(),
            ),
            (
                "gemm_mm64_lo",
                T1Thresholds { t1_gemm_mm64_min_m: 23, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gemm_mm64_min_m=23 outside tested bounds [24..=64]".into(),
            ),
            (
                "gemm_mm64_hi",
                T1Thresholds { t1_gemm_mm64_min_m: 65, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gemm_mm64_min_m=65 outside tested bounds [24..=64]".into(),
            ),
            (
                "gguf_act_mm64_lo",
                T1Thresholds { t1_gguf_act_mm64_min_rows: 23, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gguf_act_mm64_min_rows=23 outside tested bounds [24..=64]".into(),
            ),
            (
                "gguf_act_mm64_hi",
                T1Thresholds { t1_gguf_act_mm64_min_rows: 65, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_gguf_act_mm64_min_rows=65 outside tested bounds [24..=64]".into(),
            ),
            (
                "splitk_lo",
                T1Thresholds { flash_decode_splitk_target_tgs: 127, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold flash_decode_splitk_target_tgs=127 outside tested bounds [128..=512]".into(),
            ),
            (
                "splitk_hi",
                T1Thresholds { flash_decode_splitk_target_tgs: 513, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold flash_decode_splitk_target_tgs=513 outside tested bounds [128..=512]".into(),
            ),
            (
                "moe_rows_lo",
                T1Thresholds { t1_moe_mm_min_rows: 3, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_moe_mm_min_rows=3 outside tested bounds [4..=32]".into(),
            ),
            (
                "moe_rows_hi",
                T1Thresholds { t1_moe_mm_min_rows: 33, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold t1_moe_mm_min_rows=33 outside tested bounds [4..=32]".into(),
            ),
            (
                "slc_strip_hi",
                T1Thresholds { slc_strip_budget_mib: 1, ..T1Thresholds::DEFAULT },
                "eval: T1 threshold slc_strip_budget_mib=1 outside tested bounds [0..=0]".into(),
            ),
        ];
        for (label, cand, want) in oob_cases {
            let err = cand.validate().unwrap_err();
            assert!(
                matches!(&err, Error::InvalidArgument(m) if m == &want),
                "{label}: expected verbatim {want:?}, got {err:?}"
            );
            let err2 = set_active_t1_thresholds(cand).unwrap_err();
            assert!(
                matches!(&err2, Error::InvalidArgument(m) if m == &want),
                "{label}: set_active expected verbatim {want:?}, got {err2:?}"
            );
            assert_eq!(active_t1_thresholds(), T1Thresholds::DEFAULT, "{label}: mutated active state");
        }

        // Admitted min/max boundary tuples validate and wire cleanly into Fast dispatch helpers.
        let lo_tuple = T1Thresholds {
            t1_gemm_min_m: 5,
            t1_gemm_mm64_min_m: 24,
            t1_gguf_act_mm64_min_rows: 24,
            flash_decode_splitk_target_tgs: 128,
            slc_strip_budget_mib: 0,
            t1_moe_mm_min_rows: 32,
        };
        let hi_tuple = T1Thresholds {
            t1_gemm_min_m: 16,
            t1_gemm_mm64_min_m: 64,
            t1_gguf_act_mm64_min_rows: 64,
            flash_decode_splitk_target_tgs: 512,
            slc_strip_budget_mib: 0,
            t1_moe_mm_min_rows: 32,
        };
        for cand in [lo_tuple, T1Thresholds::DEFAULT, hi_tuple] {
            set_active_t1_thresholds(cand).unwrap();
            assert_eq!(active_t1_thresholds(), cand);
            assert_eq!(thresholds_for_mode(ExecMode::Fast), cand);
            assert_eq!(thresholds_for_mode(ExecMode::Exact), T1Thresholds::DEFAULT);

            // M=1..=4 decode rows NEVER take T1 GEMM under any admitted threshold.
            for m in 1u32..=4 {
                assert!(!use_t1_gemm(m), "m={m} must stay below t1_gemm_min_m");
                assert!(!gguf_gemm_thresholds(m).0, "m={m} must stay on GGUF QMV");
            }
            assert!(!use_t1_gemm(cand.t1_gemm_min_m - 1));
            assert!(use_t1_gemm(cand.t1_gemm_min_m));
            // GGUF M=8..=15 always stay on fused T1 GEMM even when t1_gemm_min_m == 16.
            assert!(gguf_gemm_thresholds(8).0, "M=8 must route to fused T1 GGUF GEMM under {cand:?}");
            assert!(gguf_gemm_thresholds(15).0, "M=15 must route to fused T1 GGUF GEMM under {cand:?}");
            if cand.t1_gemm_min_m > 7 {
                assert!(!gguf_gemm_thresholds(7).0, "M=7 stays on QMV m7 when t1_gemm_min_m > 7");
            } else {
                assert!(gguf_gemm_thresholds(7).0, "M=7 uses T1 GEMM when t1_gemm_min_m <= 7");
            }
            assert!(!use_t1_gemm_mm64(cand.t1_gemm_mm64_min_m - 1));
            assert!(use_t1_gemm_mm64(cand.t1_gemm_mm64_min_m));
            assert_eq!(
                fast_gguf_act_schedule(cand.t1_gguf_act_mm64_min_rows - 1, true),
                Some(FastGgufActSchedule::Mm16)
            );
            assert_eq!(
                fast_gguf_act_schedule(cand.t1_gguf_act_mm64_min_rows, true),
                Some(FastGgufActSchedule::Mm64)
            );
            assert_eq!(
                flash_decode_splits(512, 32, 128),
                flash_decode_splits_with(512, 32, 128, cand.flash_decode_splitk_target_tgs)
            );
            // Split cap 2..=32 and min_keys floor stay intact across [128..=512].
            assert!(flash_decode_splits(100_000, 1, 128) <= 32);
            assert!(flash_decode_splits(100_000, 4096, 128) >= 2);
            assert_eq!(flash_decode_splits(15, 8, 512), 1);
            assert_eq!(flash_decode_splits(63, 8, 128), 1);
        }

        // ExecMode::Exact (T2) GPU == CPU remains strictly 0-ULP bit-identical regardless of
        // active T1Thresholds, and T1 Fast ops at all admitted boundaries stay inside T1 envelope.
        if crate::context().is_ok() {
            let (m_vals, n, k) = ([5usize, 12, 24, 32, 64], 32usize, 64usize);
            let w_data: Vec<f32> = (0..n * k).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
            let w_cpu = Array::from_slice(&w_data, &[k, n], Device::Cpu).unwrap();
            let w_gpu = Array::from_slice(&w_data, &[k, n], Device::Gpu).unwrap();

            // Q8_0 GGUF weight `[n, k]` and `[2*n, k]` (gate+up) for FastGgufMatmul & FastGgufAct.
            let mut raw = vec![0u8; n * (k / 32) * GgufFormat::Q8_0.block_bytes()];
            for (b, chunk) in raw
                .as_chunks_mut::<{ GgufFormat::Q8_0.block_bytes() }>()
                .0
                .iter_mut()
                .enumerate()
            {
                let scale = reference::fp::f32_to_f16(0.05 * (1.0 + (b % 3) as f32));
                chunk[0..2].copy_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    chunk[2 + j] = (((b * 7 + j * 3) % 21) as i8 - 10) as u8;
                }
            }
            let wg_cpu = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Cpu).unwrap();
            let wg_gpu = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[n, k], Device::Gpu).unwrap();
            let mut raw_act = raw.clone();
            raw_act.extend_from_slice(&raw);
            let wact_gpu = GgufWeight::from_blocks(&raw_act, GgufFormat::Q8_0, &[2 * n, k], Device::Gpu).unwrap();

            // M=1 and M=4 decode paths MUST produce bit-identical outputs across lo, DEFAULT, and hi.
            let mut m1_bits = Vec::new();
            let mut m4_bits = Vec::new();
            let x1 = Array::from_slice(&(0..k).map(|i| ((i % 13) as f32 - 6.0) * 0.04).collect::<Vec<_>>(), &[1, k], Device::Gpu).unwrap();
            let x4 = Array::from_slice(&(0..4 * k).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect::<Vec<_>>(), &[4, k], Device::Gpu).unwrap();
            for cand in [lo_tuple, T1Thresholds::DEFAULT, hi_tuple] {
                set_active_t1_thresholds(cand).unwrap();
                m1_bits.push(x1.try_fast_gguf_matmul(&wg_gpu).unwrap().to_bits().unwrap());
                m4_bits.push(x4.try_fast_gguf_matmul(&wg_gpu).unwrap().to_bits().unwrap());
            }
            assert_eq!(m1_bits[0], m1_bits[1], "M=1 decode drifted between lo and DEFAULT");
            assert_eq!(m1_bits[1], m1_bits[2], "M=1 decode drifted between DEFAULT and hi");
            assert_eq!(m4_bits[0], m4_bits[1], "M=4 decode drifted between lo and DEFAULT");
            assert_eq!(m4_bits[1], m4_bits[2], "M=4 decode drifted between DEFAULT and hi");

            // M=8 and M=15 under t1_gemm_min_m=16 MUST match DEFAULT (t1_gemm_min_m=8) bit-for-bit
            // (both dispatch fused T1 `t1_gguf_mm16`, never dropping to unfused T2 QMV).
            for m in [8usize, 15] {
                let xm_data: Vec<f32> = (0..m * k).map(|i| ((i % 29) as f32 - 14.0) * 0.04).collect();
                let xm_gpu = Array::from_slice(&xm_data, &[m, k], Device::Gpu).unwrap();
                set_active_t1_thresholds(T1Thresholds::DEFAULT).unwrap();
                let def_bits = xm_gpu.try_fast_gguf_matmul(&wg_gpu).unwrap().to_bits().unwrap();
                set_active_t1_thresholds(hi_tuple).unwrap();
                let hi_bits = xm_gpu.try_fast_gguf_matmul(&wg_gpu).unwrap().to_bits().unwrap();
                assert_eq!(hi_bits, def_bits, "M={m} under t1_gemm_min_m=16 must take fused T1 GEMM");
            }

            // FlashDecode at 2048 visible keys & 8 rows (D=64): 128 vs 512 dispatches 16 vs 32 splits.
            let (h, tk, d) = (8usize, 2048usize, 64usize);
            let qd: Vec<f32> = (0..h * d).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let kd: Vec<f32> = (0..h * tk * d).map(|i| ((i % 17) as f32 - 8.0) * 0.03).collect();
            let vd: Vec<f32> = (0..h * tk * d).map(|i| ((i % 11) as f32 - 5.0) * 0.04).collect();
            let (qc, kc, vc) = (
                Array::from_slice(&qd, &[1, h, 1, d], Device::Cpu).unwrap(),
                Array::from_slice(&kd, &[1, h, tk, d], Device::Cpu).unwrap(),
                Array::from_slice(&vd, &[1, h, tk, d], Device::Cpu).unwrap(),
            );
            let (qg, kg, vg) = (
                Array::from_slice(&qd, &[1, h, 1, d], Device::Gpu).unwrap(),
                Array::from_slice(&kd, &[1, h, tk, d], Device::Gpu).unwrap(),
                Array::from_slice(&vd, &[1, h, tk, d], Device::Gpu).unwrap(),
            );
            let scale = 1.0 / (d as f32).sqrt();
            let mask = AttnMask::Causal { offset: (tk - 1) as u32, window: 0 };
            let ac_bits = Array::try_attention(&qc, &kc, &vc, scale, mask).unwrap().to_bits().unwrap();
            let ar = Array::try_attention(&qc, &kc, &vc, scale, mask).unwrap().to_vec().unwrap();

            for (cand, want_splits) in [(lo_tuple, 16usize), (hi_tuple, 32usize)] {
                set_active_t1_thresholds(cand).unwrap();
                assert_eq!(flash_decode_splits(tk, h, d), want_splits, "cand={cand:?}");
                for m in m_vals {
                    let x_data: Vec<f32> = (0..m * k).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
                    let x_cpu = Array::from_slice(&x_data, &[m, k], Device::Cpu).unwrap();
                    let x_gpu = Array::from_slice(&x_data, &[m, k], Device::Gpu).unwrap();

                    // Exact dense matmul & Exact GGUF matmul: strict 0-ULP GPU == CPU.
                    let ex_c = x_cpu.try_matmul(&w_cpu).unwrap().to_bits().unwrap();
                    let ex_g = x_gpu.try_matmul(&w_gpu).unwrap().to_bits().unwrap();
                    assert_eq!(ex_g, ex_c, "Exact dense matmul drifted under {cand:?} m={m}");

                    let gx_c = x_cpu.try_gguf_matmul(&wg_cpu).unwrap().to_bits().unwrap();
                    let gx_g = x_gpu.try_gguf_matmul(&wg_gpu).unwrap().to_bits().unwrap();
                    assert_eq!(gx_g, gx_c, "Exact GGUF matmul drifted under {cand:?} m={m}");

                    // Fast dense & GGUF matmul + FastGgufAct stay inside T1 FP envelope.
                    let fg_ref = x_cpu.try_matmul(&w_cpu).unwrap().to_vec().unwrap();
                    let fg_fast = x_gpu.try_fast_matmul(&w_gpu).unwrap().to_vec().unwrap();
                    let err_dense = reference::check::max_abs_diff(&fg_fast, &fg_ref);
                    assert!(err_dense <= 1e-3, "FastMatmul err={err_dense} under {cand:?} m={m}");

                    let gg_ref = x_cpu.try_gguf_matmul(&wg_cpu).unwrap().to_vec().unwrap();
                    let gg_fast = x_gpu.try_fast_gguf_matmul(&wg_gpu).unwrap().to_vec().unwrap();
                    let err_gguf = reference::check::max_abs_diff(&gg_fast, &gg_ref);
                    assert!(err_gguf <= 1e-3, "FastGgufMatmul err={err_gguf} under {cand:?} m={m}");

                    let act_ref = x_cpu.try_gguf_matmul(&wg_cpu).unwrap();
                    let act_ref_v = Array::try_swiglu(&act_ref, &act_ref).unwrap().to_vec().unwrap();
                    let act_fast = x_gpu.try_fast_gguf_act(&wact_gpu, false).unwrap().to_vec().unwrap();
                    let err_act = reference::check::max_abs_diff(&act_fast, &act_ref_v);
                    assert!(err_act <= 1e-2, "FastGgufAct err={err_act} under {cand:?} m={m}");
                }

                // Flash decode under 16 vs 32 splits stays inside T1 FP envelope while Exact stays 0-ULP.
                let ag = Array::try_attention(&qg, &kg, &vg, scale, mask).unwrap();
                assert_eq!(ag.to_bits().unwrap(), ac_bits, "Exact attention drifted under {cand:?}");
                let af = Array::try_fast_flash_attention(&qg, &kg, &vg, scale, mask).unwrap().to_vec().unwrap();
                let err_attn = reference::check::max_abs_diff(&af, &ar);
                assert!(err_attn <= 1e-4, "FastFlashAttention err={err_attn} splits={want_splits}");
            }
        }
    }
}
