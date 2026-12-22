//! Unit tests for per-`eval` multi-window mapped `Storage` pinning (`mapped-window-pin`, Slice 1).

use super::*;
use crate::alloc::fault::GPU_COUNTERS as SERIAL;
use crate::safetensors::{self, SafeTensors};
use crate::tmp_path::TmpPath;
use kernels::metal::PAGE_SIZE;

struct PinBudgetGuard(Option<u64>);

impl PinBudgetGuard {
    fn set(budget: Option<u64>) -> Self {
        let prev = TEST_PIN_BUDGET.with(|c| c.replace(budget));
        PinBudgetGuard(prev)
    }
}

impl Drop for PinBudgetGuard {
    fn drop(&mut self) {
        TEST_PIN_BUDGET.with(|c| c.set(self.0));
    }
}

struct ProfileGuard;

impl ProfileGuard {
    fn on() -> Self {
        crate::alloc::set_kernel_profile(true);
        ProfileGuard
    }
}

impl Drop for ProfileGuard {
    fn drop(&mut self) {
        crate::alloc::set_kernel_profile(false);
    }
}

fn open_two_windows(elem_per_tensor: usize, window_limit: usize) -> Result<(TmpPath, SafeTensors, Array, Array)> {
    let p = TmpPath::new("rmx_pin_unit", "two_win.safetensors");
    let a_vals: Vec<f32> = (0..elem_per_tensor).map(|i| ((i % 97) as f32 - 48.0) * 0.03125).collect();
    let b_vals: Vec<f32> = (0..elem_per_tensor).map(|i| ((i % 89) as f32 - 44.0) * 0.03125).collect();
    let a = Array::from_slice(&a_vals, &[elem_per_tensor], Device::Cpu)?;
    let b = Array::from_slice(&b_vals, &[elem_per_tensor], Device::Cpu)?;
    safetensors::save(&p, &[("w0", &a), ("w1", &b)], &[])?;
    let st = SafeTensors::open_with_buffer_limit(&p, Device::Gpu, window_limit)?;
    assert!(st.is_mapped(), "expected mapped safetensors windows");
    let (w0, w1) = (st.get("w0")?, st.get("w1")?);
    Ok((p, st, w0, w1))
}

#[test]
fn collect_pinned_mapped_budget_and_window_count_gates() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = crate::context()?;
    // 1 page (16 KiB) of f32 per tensor; header + w0 + w1 spans 3 pages -> 2 windows at limit = 2 * PAGE_SIZE.
    let n = PAGE_SIZE / 4;
    let (_p, _st, w0, w1) = open_two_windows(n, 2 * PAGE_SIZE)?;
    let (Some(s0), Some(s1)) = (w0.storage(), w1.storage()) else {
        return Err(Error::Internal("mapped tensor missing storage".into()));
    };
    assert!(s0.is_mapped_file() && s1.is_mapped_file());
    assert!(!Arc::ptr_eq(&s0, &s1), "w0 and w1 must sit in distinct mapped windows");
    let total = (s0.buffer().len() + s1.buffer().len()) as u64;

    // 0 windows (owned inputs only) -> empty.
    let owned = Array::from_slice(&vec![1.0f32; n], &[n], Device::Gpu)?;
    let g0 = &owned + &owned;
    let (ord0, _) = order::ordered(&[&g0]);
    assert!(collect_pinned_mapped_with_budget(&ord0, u64::MAX).is_empty());

    // 1 window (referenced via multiple views + owned array) -> dedups by Arc::as_ptr to 1 -> empty (< 2 windows).
    let w0_tail = w0.try_slice(0, 0, n)?;
    let g1 = &(&w0 + &w0_tail) + &owned;
    let (ord1, _) = order::ordered(&[&g1]);
    assert!(collect_pinned_mapped_with_budget(&ord1, u64::MAX).is_empty());

    // 2 distinct windows (plus duplicate views of both): budget 0 and budget < total -> empty; budget == total -> 2 windows.
    let w1_tail = w1.try_slice(0, 0, n)?;
    let g2 = &(&(&w0 + &w0_tail) + &w1) + &w1_tail;
    let (ord2, _) = order::ordered(&[&g2]);
    assert!(collect_pinned_mapped_with_budget(&ord2, 0).is_empty(), "budget == 0 must skip pinning");
    assert!(collect_pinned_mapped_with_budget(&ord2, total - 1).is_empty(), "budget < total must skip pinning");
    let got = collect_pinned_mapped_with_budget(&ord2, total);
    assert_eq!(got.len(), 2, "budget == total with 2 distinct windows must pin both");
    assert!(Arc::ptr_eq(&got[0], &s0) && Arc::ptr_eq(&got[1], &s1));

    // Live wired ceiling pins small windows when profiling is off, and returns empty when profile_on().
    assert!(effective_wired_limit(ctx).is_some_and(|l| l > total));
    assert_eq!(collect_pinned_mapped(ctx, &ord2).len(), 2);
    let _prof = ProfileGuard::on();
    assert!(collect_pinned_mapped(ctx, &ord2).is_empty(), "profile_on() must skip pinning");
    Ok(())
}

#[test]
fn multi_cb_pinned_vs_zero_budget_bit_exact_and_retains_windows_across_owned_gap() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let n = PAGE_SIZE / 4; // 4096 f32 = [64, 64] matrix (16 KiB)
    let (_p, _st, w0_flat, w1_flat) = open_two_windows(n, 2 * PAGE_SIZE)?;
    let (Some(s0), Some(s1)) = (w0_flat.storage(), w1_flat.storage()) else {
        return Err(Error::Internal("mapped matrix missing storage".into()));
    };
    assert!(!Arc::ptr_eq(&s0, &s1));
    let x0_vals: Vec<f32> = (0..n).map(|i| ((i % 53) as f32 - 26.0) * 0.015625).collect();
    let own_vals: Vec<f32> = (0..n)
        .map(|i| if i / 64 == i % 64 { 0.9375 } else { ((i % 19) as f32 - 9.0) * 0.001953125 })
        .collect();

    // Build > 2 * SUBMIT_DISPATCHES (141 dispatches -> 3 CBs at SUBMIT_DISPATCHES = 64), viewing
    // w0_flat/w1_flat through fresh lazy `Prim::View` nodes each time so both runs match:
    //   CB 0 (dispatches 0..64): 32 matmuls on w0 + 32 matmuls on w_own
    //   CB 1 (dispatches 64..128): 64 matmuls reading ONLY w_own (0 mapped inputs in CB 1!)
    //   CB 2 (dispatches 128..141): 12 matmuls on w1 + 1 fused region (`eval/region.rs`)
    let build = || -> Result<Array> {
        let w0 = w0_flat.try_reshape(&[64, 64])?.t();
        let w1 = w1_flat.try_reshape(&[64, 64])?;
        let mut x = Array::from_slice(&x0_vals, &[64, 64], Device::Gpu)?;
        let w_own = Array::from_slice(&own_vals, &[64, 64], Device::Gpu)?;
        for _ in 0..32 {
            x = x.try_matmul(&w0)?;
        }
        for _ in 0..96 {
            x = x.try_matmul(&w_own)?;
        }
        for _ in 0..12 {
            x = x.try_matmul(&w1)?;
        }
        // Fusable elementwise tail reading w0 and w1 exercises `run_region` (`eval/region.rs`).
        Ok(&(&(&x + &w0) * &w1) + &w_own)
    };

    // 1. Inspect committed InFlight CBs via `eval_submit` (default fuse: true):
    let y_pin_ticket = build()?;
    let ticket_pin = eval_submit(&[&y_pin_ticket])?;
    assert_eq!(ticket_pin.batch.pinned_mapped.len(), 2);
    assert!(ticket_pin.batch.inflight.len() >= 3, "expected >= 3 CBs, got {}", ticket_pin.batch.inflight.len());
    for (ci, f) in ticket_pin.batch.inflight.iter().enumerate() {
        assert!(f.keep_alive.iter().any(|k| Arc::ptr_eq(k, &s0)), "CB {ci} missing pinned w0");
        assert!(f.keep_alive.iter().any(|k| Arc::ptr_eq(k, &s1)), "CB {ci} missing pinned w1");
    }
    let pin_cb_bytes: Vec<usize> = ticket_pin.batch.inflight.iter().map(|f| f.bytes).collect();
    ticket_pin.wait()?;
    let bits_pin_fused = y_pin_ticket.to_bits()?;

    let y_zero_ticket = build()?;
    let (zero_cb_bytes, mid_has_mapped) = {
        let _g = PinBudgetGuard::set(Some(0));
        let ticket_zero = eval_submit(&[&y_zero_ticket])?;
        assert!(ticket_zero.batch.pinned_mapped.is_empty());
        assert_eq!(ticket_zero.batch.inflight.len(), pin_cb_bytes.len());
        let mid = &ticket_zero.batch.inflight[1];
        let has_mapped = mid.keep_alive.iter().any(|k| Arc::ptr_eq(k, &s0) || Arc::ptr_eq(k, &s1));
        let bytes: Vec<usize> = ticket_zero.batch.inflight.iter().map(|f| f.bytes).collect();
        ticket_zero.wait()?;
        (bytes, has_mapped)
    };
    assert!(!mid_has_mapped, "unpinned middle all-owned CB should hold no mapped window");
    assert_eq!(pin_cb_bytes, zero_cb_bytes, "pinning must add 0 bytes to every CB's batch byte accounting");
    assert_eq!(bits_pin_fused, y_zero_ticket.to_bits()?, "0-ULP multi-CB fused parity failed");

    // 2. Also verify unfused (`EvalOptions { fuse: false }`) 0-ULP parity across multi-CB `eval_with`.
    let y_pin_unfused = build()?;
    eval_with(&[&y_pin_unfused], EvalOptions { fuse: false })?;
    let y_zero_unfused = build()?;
    {
        let _g = PinBudgetGuard::set(Some(0));
        eval_with(&[&y_zero_unfused], EvalOptions { fuse: false })?;
    }
    let bits_unfused = y_pin_unfused.to_bits()?;
    assert_eq!(bits_unfused, y_zero_unfused.to_bits()?, "0-ULP multi-CB unfused parity failed");
    assert_eq!(bits_pin_fused, bits_unfused, "fused vs unfused 0-ULP contract failed");
    Ok(())
}

#[test]
fn pinned_mapped_windows_do_not_inflate_batch_bytes_or_force_flushes() -> Result<()> {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let ctx = crate::context()?;
    // Two 32 MiB mapped windows (64 MiB total mapped).
    let n_win = 8 << 20; // 8M f32 = 32 MiB each
    let (_p, _st, w0, w1) = open_two_windows(n_win, 33 << 20)?;
    let (Some(s0), Some(s1)) = (w0.storage(), w1.storage()) else {
        return Err(Error::Internal("mapped 32 MiB tensor missing storage".into()));
    };
    assert!(!Arc::ptr_eq(&s0, &s1));
    assert!(s0.buffer().len() >= (32 << 20) && s1.buffer().len() >= (32 << 20));

    // Direct `ensure_open` check: pins both windows into `keep_alive` with 0 `bytes` / `open_bytes`.
    let mut probe = GpuBatch::new();
    probe.pinned_mapped = vec![s0.clone(), s1.clone()];
    probe.ensure_open(ctx)?;
    assert_eq!(probe.keep_alive.len(), 2);
    assert_eq!((probe.bytes, probe.open_bytes), (0, 0));
    drop(probe);

    // 7 nodes * 32 MiB output = 224 MiB (< 256 MiB BATCH_MAX_BYTES), while 224 + 64 = 288 MiB > BATCH_MAX_BYTES:
    // counting pinned windows toward `batch.bytes` would trigger a spurious mid-graph byte flush.
    let build = || -> Array {
        let mut x = &w0 + &w1;
        for i in 0..6 {
            x = &x + if i % 2 == 0 { &w0 } else { &w1 };
        }
        x
    };
    let cb0 = LOCAL_COMMAND_BUFFERS.with(std::cell::Cell::get);
    let y_pin = build();
    eval_with(&[&y_pin], EvalOptions { fuse: false })?;
    let used_pin = LOCAL_COMMAND_BUFFERS.with(std::cell::Cell::get) - cb0;
    assert_eq!(used_pin, 1, "224 MiB outputs (< 256 MiB) must stay 1 CB despite 64 MiB pinned windows");

    let cb1 = LOCAL_COMMAND_BUFFERS.with(std::cell::Cell::get);
    let y_zero = build();
    {
        let _g = PinBudgetGuard::set(Some(0));
        eval_with(&[&y_zero], EvalOptions { fuse: false })?;
    }
    let used_zero = LOCAL_COMMAND_BUFFERS.with(std::cell::Cell::get) - cb1;
    assert_eq!(used_pin, used_zero);
    assert_eq!(y_pin.try_slice(0, 0, 16)?.to_bits()?, y_zero.try_slice(0, 0, 16)?.to_bits()?);
    Ok(())
}
