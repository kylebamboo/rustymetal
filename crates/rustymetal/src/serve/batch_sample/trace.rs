use super::EngineSlot;
use std::cell::RefCell;

#[derive(Debug, PartialEq, Eq)]
pub(in crate::serve) struct GpuPresamples {
    pub(in crate::serve) attempted: usize,
    pub(in crate::serve) rows: Vec<(usize, Vec<u32>, u32)>,
}

thread_local! {
    static TRACE: RefCell<Option<Vec<GpuPresamples>>> = const { RefCell::new(None) };
}

pub(in crate::serve) fn capture_gpu_presamples<T>(run: impl FnOnce() -> T) -> (T, Vec<GpuPresamples>) {
    struct Restore(Option<Vec<GpuPresamples>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            TRACE.replace(self.0.take());
        }
    }

    let restore = Restore(TRACE.replace(Some(Vec::new())));
    let result = run();
    let observations = TRACE.take().unwrap_or_default();
    drop(restore);
    (result, observations)
}

pub(super) fn record(slots: &[EngineSlot], sampled: &[Option<u32>], attempted: usize) {
    TRACE.with_borrow_mut(|trace| {
        if let Some(trace) = trace {
            let rows = sampled.iter().enumerate().filter_map(|(idx, token)| {
                let token = (*token)?;
                let logits = slots[idx].active.as_ref()?.next_logits.as_ref()?;
                Some((idx, logits.to_bits().unwrap(), token))
            }).collect();
            trace.push(GpuPresamples { attempted, rows });
        }
    });
}
