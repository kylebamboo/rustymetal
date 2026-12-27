//! Time existing Fast dispatch choices on unique loaded weight shapes.

use crate::{Array, Device, Dtype, Error, Result, T1Thresholds, T1ThresholdsGuard};
use std::collections::HashSet;
use std::time::{Duration, Instant};

const MAX_SHAPES_PER_LEVER: usize = 4;
const BUDGET: Duration = Duration::from_millis(60);

#[derive(Clone, Copy)]
enum Lever {
    Gemm,
    Mm64,
    GgufAct,
    Moe,
}

impl Lever {
    fn rows(self, kind: ScheduleKind) -> Option<usize> {
        match (self, kind) {
            (Self::Moe, ScheduleKind::Expert { count }) => {
                // Enough total rows for the early bucketed dispatch, below
                // the late cutoff. Larger expert pools need too many rows.
                let rows = count.div_ceil(4).max(12);
                (count > 0 && rows < 32).then_some(rows)
            }
            (Self::Moe, _) => None,
            (Self::Gemm, ScheduleKind::Gguf) => Some(6),
            (Self::Gemm, _) => Some(8),
            (Self::Mm64 | Self::GgufAct, _) => Some(32),
        }
    }

    fn threshold(self, t: &mut T1Thresholds, early: bool) {
        match self {
            Self::Gemm => t.t1_gemm_min_m = if early { 5 } else { 16 },
            Self::Mm64 => t.t1_gemm_mm64_min_m = if early { 24 } else { 64 },
            Self::GgufAct => t.t1_gguf_act_mm64_min_rows = if early { 24 } else { 64 },
            Self::Moe => t.t1_moe_mm_min_rows = if early { 4 } else { 32 },
        }
    }
}

#[derive(Clone, Copy)]
pub enum ScheduleKind {
    Dense,
    Gguf,
    FusedAct,
    Expert { count: usize },
}

type ScheduleOp<'a> = dyn Fn(&Array, &Array) -> Result<Array> + 'a;

pub struct ScheduleShape<'a> {
    pub kind: ScheduleKind,
    pub format: String,
    pub n: usize,
    pub k: usize,
    pub run: Box<ScheduleOp<'a>>,
}

struct Measurement {
    deadline: Instant,
    early: Duration,
    late: Duration,
    count: usize,
}

impl Measurement {
    fn new(deadline: Instant) -> Self {
        Self {
            deadline,
            early: Duration::ZERO,
            late: Duration::ZERO,
            count: 0,
        }
    }

    fn compare(
        &mut self,
        lever: Lever,
        shape: &ScheduleShape<'_>,
        base: T1Thresholds,
        dtype: Dtype,
    ) -> Result<()> {
        let k = shape.k;
        let Some(m) = lever.rows(shape.kind) else {
            return Ok(());
        };
        if k == 0 {
            return Ok(());
        }
        let Some(elements) = m.checked_mul(k).filter(|&n| n <= 1 << 20) else {
            return Ok(());
        };
        let (x, ids) = match shape.kind {
            ScheduleKind::Expert { count } => {
                let ids: Vec<_> = (0..m)
                    .map(|i| (i / 4).min(count.saturating_sub(1)) as u32)
                    .collect();
                (
                    Array::from_slice(&vec![0.25; elements], &[m, 1, k], Device::Gpu)?,
                    Array::from_indices(&ids, &[m, 1], Device::Gpu)?,
                )
            }
            _ => (
                Array::from_slice(&vec![0.25; elements], &[m, k], Device::Gpu)?,
                Array::from_indices(&[0], &[1, 1], Device::Gpu)?,
            ),
        };
        let x = x.try_astype(dtype)?;
        x.eval()?;
        let run = |early| -> Result<Duration> {
            let mut t = base;
            lever.threshold(&mut t, early);
            let _guard = T1ThresholdsGuard::new(t)?;
            let op = (shape.run)(&x, &ids)?;
            let start = Instant::now();
            op.eval()?;
            Ok(start.elapsed())
        };
        // Warm both alternatives before timing. Stop before launching the next pair.
        let _ = run(true)?;
        if Instant::now() >= self.deadline {
            return Ok(());
        }
        let _ = run(false)?;
        if Instant::now() >= self.deadline {
            return Ok(());
        }
        let early = run(true)?;
        let late = run(false)?;
        self.early += early;
        self.late += late;
        self.count += 1;
        Ok(())
    }

    fn winner(&self) -> Option<bool> {
        // Require a 10% separation to avoid writing a change on timing noise.
        if self.count == 0 {
            return None;
        }
        if self.early.as_nanos() * 10 < self.late.as_nanos() * 9 {
            return Some(true);
        }
        if self.late.as_nanos() * 10 < self.early.as_nanos() * 9 {
            return Some(false);
        }
        None
    }
}

fn measure<'a>(
    shapes: impl Iterator<Item = &'a ScheduleShape<'a>>,
    lever: Lever,
    t1: &mut T1Thresholds,
    dtype: Dtype,
    deadline: Instant,
) -> Result<bool> {
    let mut seen = HashSet::new();
    let mut measurement = Measurement::new(deadline);
    for shape in shapes {
        if seen.len() == MAX_SHAPES_PER_LEVER || Instant::now() >= deadline {
            break;
        }
        if seen.insert((&shape.format, shape.n, shape.k)) {
            match measurement.compare(lever, shape, *t1, dtype) {
                Ok(()) | Err(Error::Unsupported(_) | Error::InvalidArgument(_)) => {}
                Err(e) => return Err(e),
            }
        }
    }
    if let Some(early) = measurement.winner() {
        lever.threshold(t1, early);
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Compare threshold pairs using the caller's live Fast GPU operations.
pub fn probe_schedules(
    shapes: &[ScheduleShape<'_>],
    dtype: Dtype,
) -> Result<(T1Thresholds, Option<usize>)> {
    let deadline = Instant::now() + BUDGET;
    let mut t1 = T1Thresholds::DEFAULT;
    let experts = shapes
        .iter()
        .filter(|p| matches!(p.kind, ScheduleKind::Expert { .. }));
    let moe = measure(experts, Lever::Moe, &mut t1, dtype, deadline)?;
    let matmuls = || {
        shapes
            .iter()
            .filter(|p| matches!(p.kind, ScheduleKind::Dense | ScheduleKind::Gguf))
    };
    measure(matmuls(), Lever::Gemm, &mut t1, dtype, deadline)?;
    measure(matmuls(), Lever::Mm64, &mut t1, dtype, deadline)?;
    let fused = shapes
        .iter()
        .filter(|p| matches!(p.kind, ScheduleKind::FusedAct));
    measure(fused, Lever::GgufAct, &mut t1, dtype, deadline)?;
    Ok((t1, moe.then_some(t1.t1_moe_mm_min_rows)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn moe_probe_straddles_bucketed_dispatch_and_skips_large_pools() -> Result<()> {
        let lever = Lever::Moe;
        let mut early = T1Thresholds::DEFAULT;
        let mut late = early;
        lever.threshold(&mut early, true);
        lever.threshold(&mut late, false);
        early.validate()?;
        late.validate()?;
        assert_eq!((early.t1_moe_mm_min_rows, late.t1_moe_mm_min_rows), (4, 32));
        for count in 1..=124 {
            let rows = lever.rows(ScheduleKind::Expert { count });
            assert_eq!(rows, Some(count.div_ceil(4).max(12)));
            let rows = rows.unwrap_or_else(|| panic!("missing MoE rows for {count} experts"));
            let uses_buckets = |t1| {
                crate::moe::use_fast_gguf_bucketed(
                    reference::gguf::GgufFormat::Q4_0,
                    rows,
                    count,
                    32,
                    true,
                    t1,
                )
            };
            assert!(uses_buckets(early));
            assert!(!uses_buckets(late));
        }
        for count in [0, 125, 256] {
            assert_eq!(lever.rows(ScheduleKind::Expert { count }), None);
        }
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn gguf_schedule_probes_six_gemm_rows_with_dummy_routing() -> Result<()> {
        let gemm_ran = std::cell::Cell::new(false);
        let shape = ScheduleShape {
            kind: ScheduleKind::Gguf,
            format: "Q4_0".into(),
            n: 32,
            k: 32,
            run: Box::new(|x, ids| {
                assert_eq!(ids.shape(), &[1, 1]);
                if x.shape()[0] == 6 {
                    assert_eq!(x.shape(), &[6, 32]);
                    gemm_ran.set(true);
                }
                Ok(x.clone())
            }),
        };
        probe_schedules(&[shape], Dtype::F32)?;
        assert!(gemm_ran.get());
        Ok(())
    }
}
