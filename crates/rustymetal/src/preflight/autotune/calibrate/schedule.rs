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
    fn rows(self) -> usize {
        match self {
            Self::Gemm => 8,
            Self::Moe => 48,
            Self::Mm64 | Self::GgufAct => 32,
        }
    }

    fn threshold(self, t: &mut T1Thresholds, early: bool) {
        match self {
            Self::Gemm => t.t1_gemm_min_m = if early { 5 } else { 16 },
            Self::Mm64 => t.t1_gemm_mm64_min_m = if early { 24 } else { 64 },
            Self::GgufAct => t.t1_gguf_act_mm64_min_rows = if early { 24 } else { 64 },
            Self::Moe => t.t1_moe_mm_min_rows = if early { 4 } else { 16 },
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
        let m = match shape.kind {
            // Keep both arms eligible for bucketed dispatch while giving each
            // active expert eight routed rows, between the two cutoffs.
            ScheduleKind::Expert { count } if count >= 6 => 48.max(count.div_ceil(4).min(49)),
            ScheduleKind::Expert { count } => 8 * count,
            ScheduleKind::Gguf if matches!(lever, Lever::Gemm) => 6,
            _ => lever.rows(),
        };
        if m == 0 || k == 0 {
            return Ok(());
        }
        let Some(elements) = m.checked_mul(k).filter(|&n| n <= 1 << 20) else {
            return Ok(());
        };
        let x_shape = [m, 1, k];
        let dense_dims = [m, k];
        let dims = if matches!(shape.kind, ScheduleKind::Expert { .. }) {
            &x_shape[..]
        } else {
            &dense_dims
        };
        let x = Array::from_slice(&vec![0.25; elements], dims, Device::Gpu)?.try_astype(dtype)?;
        let ids = (0..m)
            .map(|i| (i / 8).min(m / 8 - 1) as u32)
            .collect::<Vec<_>>();
        let ids = Array::from_indices(&ids, &[m, 1], Device::Gpu)?;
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
