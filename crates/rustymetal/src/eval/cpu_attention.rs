//! Scoped CPU scheduling for complete dense Exact attention rows.

use crate::{AttnMask, Dtype};
use kernels::AttnParams;
use reference::attention::{AttnSpec, attention_row};
use reference::flash_attention::flash_attention_row;
use std::thread;

const MIN_PARALLEL_WORK: usize = 262_144;
const WORK_PER_LANE: usize = 131_072;
const MAX_LANES: usize = 8;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Kind {
    Default,
    Flash,
}

pub(crate) fn run(
    p: &AttnParams,
    mask: AttnMask,
    dt: Dtype,
    qkv: [&[f32]; 3],
    kind: Kind,
) -> Vec<u32> {
    let rows = Rows::new(p, mask, dt, qkv, kind);
    rows.run_with(
        rows.lanes(available_lanes),
        #[cfg(test)]
        || true,
    )
}

fn available_lanes() -> usize {
    thread::available_parallelism().map_or(1, |n| n.get())
}

struct Rows<'a> {
    len: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    spec: AttnSpec,
    qkv: [&'a [f32]; 3],
    kind: Kind,
}

impl<'a> Rows<'a> {
    fn new(p: &AttnParams, mask: AttnMask, dt: Dtype, qkv: [&'a [f32]; 3], kind: Kind) -> Self {
        let (tq, tk, d) = (p.tq as usize, p.tk as usize, p.d as usize);
        let h = p.h as usize;
        Self {
            len: p.b as usize * h * tq,
            h,
            hkv: p.hkv as usize,
            tq,
            spec: AttnSpec {
                tk,
                d,
                scale_t: p.scale,
                mask,
                dt,
            },
            qkv,
            kind,
        }
    }

    fn lanes(&self, available: impl FnOnce() -> usize) -> usize {
        let AttnSpec { tk, d, mask, .. } = self.spec;
        if self.len < 2 || d == 0 || tk == 0 {
            return 1;
        }
        let fmas = |keys: usize| 2usize.saturating_mul(d).saturating_mul(keys);
        let per_row = match self.kind {
            Kind::Default => fmas(tk),
            Kind::Flash => {
                let visible = match mask {
                    AttnMask::Causal { offset, window } => {
                        let end = tk.min((offset as usize).saturating_add(self.tq));
                        if window == 0 {
                            end
                        } else {
                            end.min(window as usize)
                        }
                    }
                    // Public Exact Flash accepts full and causal masks.
                    _ => tk,
                };
                tk.saturating_add(fmas(visible))
            }
        };
        let total = self.len.saturating_mul(per_row);
        if total < MIN_PARALLEL_WORK {
            return 1;
        }
        available()
            .min(MAX_LANES)
            .min(self.len)
            .min(total / WORK_PER_LANE)
            .max(1)
    }

    fn stored_row(&self, row: usize) -> impl Iterator<Item = u32> {
        let AttnSpec { tk, d, dt, .. } = self.spec;
        let [q, k, v] = self.qkv;
        let (query, head, batch) = (
            row % self.tq,
            (row / self.tq) % self.h,
            row / (self.tq * self.h),
        );
        let q_base = row * d;
        let kv_base = (batch * self.hkv + head / (self.h / self.hkv)) * tk * d;
        let q = &q[q_base..q_base + d];
        let k = &k[kv_base..kv_base + tk * d];
        let v = &v[kv_base..kv_base + tk * d];
        let values = match self.kind {
            Kind::Default => attention_row(&self.spec, q, k, v, query),
            Kind::Flash => flash_attention_row(&self.spec, q, k, v, query),
        };
        values.into_iter().map(move |x| dt.store(x))
    }

    fn run_with(&self, lanes: usize, #[cfg(test)] allow_spawn: impl FnMut() -> bool) -> Vec<u32> {
        if self.spec.d == 0 {
            return Vec::new();
        }
        // A failed launch drops the partial result after the scope joins its workers.
        if lanes > 1
            && let Some(out) = self.try_parallel(
                lanes,
                #[cfg(test)]
                allow_spawn,
            )
        {
            return out;
        }
        let mut out = Vec::with_capacity(self.len * self.spec.d);
        for row in 0..self.len {
            out.extend(self.stored_row(row));
        }
        out
    }

    fn write_chunk(&self, base: usize, out: &mut [u32]) {
        for (off, row) in out.chunks_exact_mut(self.spec.d).enumerate() {
            for (slot, value) in row.iter_mut().zip(self.stored_row(base + off)) {
                *slot = value;
            }
        }
    }

    fn try_parallel(
        &self,
        lanes: usize,
        #[cfg(test)] mut allow_spawn: impl FnMut() -> bool,
    ) -> Option<Vec<u32>> {
        let d = self.spec.d;
        let mut out = vec![0; self.len * d];
        let chunk_rows = self.len / lanes;
        let extra = self.len % lanes;
        let finished = thread::scope(|scope| {
            // Give one extra row to each of the first `extra` lanes. The caller owns lane 0.
            let first = chunk_rows + usize::from(extra > 0);
            let (caller, mut tail) = out.split_at_mut(first * d);
            let mut base = first;
            for lane in 1..lanes {
                let count = chunk_rows + usize::from(lane < extra);
                let (chunk, rest) = tail.split_at_mut(count * d);
                #[cfg(test)]
                if !allow_spawn() {
                    return false;
                }
                if thread::Builder::new()
                    .spawn_scoped(scope, move || self.write_chunk(base, chunk))
                    .is_err()
                {
                    return false;
                }
                tail = rest;
                base += count;
            }
            self.write_chunk(0, caller);
            true
        });
        // The scope also propagates panics, so no partially written output can escape.
        finished.then_some(out)
    }
}

#[cfg(test)]
mod tests;
