//! Unit tests for per-slot bounded SWA ring transactions: early & late donated wrap-write
//! rollback with `0-ULP` retry parity against an unfaulted control, plus retained-allocation
//! parity with `PagedPoolGeometry::swa_slot_bytes` and `paged_swa_ring_rows`.

use super::*;
use crate::alloc::fault;
use std::sync::Arc;

fn make_swa_test_pool(dev: Device) -> Result<PagedKvPool> {
    let mut pool = PagedKvPool::new(1, 8, 1, 4, 8, Dtype::F32, dev)?;
    let spec = SwaLayerSpec { model_layer: 0, window: 4, ring: 8, hkv: 2, head_dim: 8 };
    pool.geom = PagedPoolGeometry {
        paged_layers: 1,
        hkv: 1,
        head_dim: 8,
        layer_to_pool: vec![None, Some(0)],
        has_recurrent: false,
        recurrent_layers: Vec::new(),
        swa_specs: vec![spec],
        layer_to_swa: vec![Some(0), None],
        irope_specs: Vec::new(),
        layer_to_irope: vec![None, None],
    };
    Ok(pool)
}

fn run_swa_step(
    pool: &mut PagedKvPool,
    seq: &mut PagedSeq,
    t: usize,
    fill: f32,
    fail_after: Option<usize>,
    with_late_root: bool,
) -> Result<(Array, Array, usize)> {
    let dev = pool.device();
    let q = Array::from_slice(&vec![fill; t * 8], &[1, 1, t, 8], dev)?;
    let kg = Array::from_slice(&vec![fill; t * 8], &[1, 1, t, 8], dev)?;
    let vg = Array::from_slice(&vec![fill + 0.5; t * 8], &[1, 1, t, 8], dev)?;
    let qs = Array::from_slice(&vec![fill + 0.25; 2 * t * 8], &[1, 2, t, 8], dev)?;
    let ks = Array::from_slice(&vec![fill + 1.0; 2 * t * 8], &[1, 2, t, 8], dev)?;
    let vs = Array::from_slice(&vec![fill + 2.0; 2 * t * 8], &[1, 2, t, 8], dev)?;
    let off = seq.len();
    let mut seqs = [seq];
    let mut tx = pool.begin_batch_append(&mut seqs, &[t])?;
    let out = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &kg, v: &vg }], 1.0, AttnImpl::Exact, ExecMode::Exact)?;
    let (swa_slot, ring_end) = tx.swa_slot(0, 0).expect("SWA ring slot");
    let (kb, vb) = swa::swa_append_raw(swa_slot, off, Dtype::F32, &ks, &vs)?;
    let swa_out = swa::swa_attend_slot(swa_slot, off, ring_end.max(off + t), &kb, &vb, &qs, 1.0, AttnImpl::Exact, false)?;
    tx.set_swa_layer(0, 0, kb, vb)?;
    let late = if with_late_root {
        // Chain > SUBMIT_DISPATCHES (64) non-fusible tiny matmuls after `swa_out` so `eval`
        // genuinely commits the command buffer containing the donated in-place SWA wrap
        // `WriteSlice` to Metal before the trailing allocation fault fires.
        let eye = Array::from_slice(&[0.25f32; 64], &[8, 8], dev)?;
        let mut acc = swa_out.clone();
        for _ in 0..72 {
            acc = acc.try_matmul(&eye)?;
        }
        Some(acc)
    } else {
        None
    };
    let mut roots: Vec<&Array> = out.iter().collect();
    roots.push(&swa_out);
    if let Some(ref l) = late {
        roots.push(l);
    }
    let eval_c0 = fault::count();
    if let Some(n) = fail_after {
        fault::fail_after(n);
    }
    let r = tx.commit_with_roots(&roots);
    fault::clear();
    let eval_allocs = fault::count().saturating_sub(eval_c0);
    r?;
    Ok((out[0].clone(), swa_out, eval_allocs))
}

#[test]
fn paged_batch_tx_swa_eval_fault_rolls_back_rings_and_tracks_highwater() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let mut pool = make_swa_test_pool(dev)?;
    let mut seq = pool.new_seq();
    let _ = run_swa_step(&mut pool, &mut seq, 4, 0.25, None, false)?;
    let _ = run_swa_step(&mut pool, &mut seq, 2, 0.5, None, false)?;
    assert_eq!(seq.len(), 6);
    assert_eq!(seq.swa_ring_end(), 6);
    let free_before = pool.num_free();
    let blocks_before = seq.blocks().to_vec();
    let (k0_vis_bits, v0_vis_bits) = {
        let (k0_before, v0_before) = seq.swa_rings()[0].stores().unwrap();
        (k0_before.try_slice(2, 2, 6)?.to_bits()?, v0_before.try_slice(2, 2, 6)?.to_bits()?)
    };

    // Early eval fault on a wrapped append (6 + 4 = 10 > ring 8) rolls back logical state and
    // conservatively bumps `swa_ring_highwater` to 10 so unsafe rewinds fail closed.
    assert!(run_swa_step(&mut pool, &mut seq, 4, 9.0, Some(0), false).is_err());
    assert_eq!(seq.len(), 6);
    assert_eq!(seq.blocks(), blocks_before.as_slice());
    assert_eq!(pool.num_free(), free_before);
    assert_eq!(seq.swa_ring_end(), 10, "wrapped eval fault must track swa_ring_highwater");
    assert!(matches!(
        seq.truncate(3),
        Err(Error::Unsupported(ref msg)) if msg == "prefix rewind target precedes retained SWA ring history"
    ));
    let (k0_after, v0_after) = seq.swa_rings()[0].stores().unwrap();
    assert_eq!(k0_after.try_slice(2, 2, 6)?.to_bits()?, k0_vis_bits);
    assert_eq!(v0_after.try_slice(2, 2, 6)?.to_bits()?, v0_vis_bits);

    let _ = run_swa_step(&mut pool, &mut seq, 3, 1.25, None, false)?;
    assert_eq!(seq.len(), 9);
    Ok(())
}

/// Late eval fault AFTER an actual donated in-place SWA wrap write of the admitted maximum span
/// `t = ring - window + 1` has executed: verifies the backing `Storage` pointer was reused and
/// wrapped rows `0..5` (including `len - window = 4`) were mutated in place before the fault
/// fired, preserved old rows `[(len + 1).saturating_sub(window)..len]` (`5..8`) stayed 0-ULP
/// intact, unsafe rewind refuses, and healthy continuation retries match an unfaulted clean
/// control at `0-ULP` (outputs + visible K/V).
#[test]
fn paged_batch_tx_swa_late_fault_after_donated_wrap_write_retries_0ulp() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let dev = Device::Gpu;
    let (window, ring) = (4usize, 8usize);
    let max_t = ring - window + 1; // admitted maximum span = 5; overwrites rows 0..5 including len - window = 4

    // 1. Measure exact allocation count inside `commit_with_roots` on a probe.
    //    Start at `len = 8 == ring` so appending `t = max_t = 5` (`8..13`) produces a SINGLE
    //    wrapped `WriteSlice` at physical rows `0..5` that donates `k0`/`v0` storage in place.
    let mut probe_pool = make_swa_test_pool(dev)?;
    let mut probe_seq = probe_pool.new_seq();
    let _ = run_swa_step(&mut probe_pool, &mut probe_seq, 4, 0.25, None, false)?;
    let _ = run_swa_step(&mut probe_pool, &mut probe_seq, 4, 0.5, None, false)?;
    let (_, _, eval_allocs) = run_swa_step(&mut probe_pool, &mut probe_seq, max_t, 9.0, None, true)?;
    assert!(eval_allocs >= 2, "expected multiple eval allocations in wrapped step, got {eval_allocs}");
    drop(probe_seq);
    drop(probe_pool);

    // 2. Build identical faulted sequence and clean unfaulted control at len = 8 == ring.
    let mut pool = make_swa_test_pool(dev)?;
    let mut seq = pool.new_seq();
    let _ = run_swa_step(&mut pool, &mut seq, 4, 0.25, None, false)?;
    let _ = run_swa_step(&mut pool, &mut seq, 4, 0.5, None, false)?;

    let mut ctrl_pool = make_swa_test_pool(dev)?;
    let mut ctrl_seq = ctrl_pool.new_seq();
    let _ = run_swa_step(&mut ctrl_pool, &mut ctrl_seq, 4, 0.25, None, false)?;
    let _ = run_swa_step(&mut ctrl_pool, &mut ctrl_seq, 4, 0.5, None, false)?;

    let free_before = pool.num_free();
    let blocks_before = seq.blocks().to_vec();
    let len0 = seq.len();
    let keep_start = (len0 + 1).saturating_sub(window); // 5
    let (k0_ptr, v0_ptr, k0_evicted_before, k0_row4_before, k0_vis_before, v0_vis_before) = {
        let (k0, v0) = seq.swa_rings()[0].stores().unwrap();
        (
            Arc::as_ptr(&k0.storage().unwrap()) as usize,
            Arc::as_ptr(&v0.storage().unwrap()) as usize,
            k0.try_slice(2, 0, max_t)?.to_bits()?,
            k0.try_slice(2, len0 - window, keep_start)?.to_bits()?,
            k0.try_slice(2, keep_start, len0)?.to_bits()?,
            v0.try_slice(2, keep_start, len0)?.to_bits()?,
        )
    };

    // 3. Fault on the very last allocation (`late_root`) AFTER donated max-span wrap WriteSlice executed.
    assert!(run_swa_step(&mut pool, &mut seq, max_t, 9.0, Some(eval_allocs - 1), true).is_err());
    assert_eq!(seq.len(), len0);
    assert_eq!(seq.blocks(), blocks_before.as_slice());
    assert_eq!(pool.num_free(), free_before);
    assert_eq!(seq.swa_ring_end(), len0 + max_t);

    let (k0_after, v0_after) = seq.swa_rings()[0].stores().unwrap();
    assert_eq!(Arc::as_ptr(&k0_after.storage().unwrap()) as usize, k0_ptr, "SWA K must donate in place");
    assert_eq!(Arc::as_ptr(&v0_after.storage().unwrap()) as usize, v0_ptr, "SWA V must donate in place");
    assert_ne!(
        k0_after.try_slice(2, 0, max_t)?.to_bits()?,
        k0_evicted_before,
        "donated max-span wrap WriteSlice must have overwritten evicted ring rows 0..5 before late fault"
    );
    assert_ne!(
        k0_after.try_slice(2, len0 - window, keep_start)?.to_bits()?,
        k0_row4_before,
        "admitted max-span wrap WriteSlice must overwrite row len - window (row 4)"
    );
    assert_eq!(
        k0_after.try_slice(2, keep_start, len0)?.to_bits()?,
        k0_vis_before,
        "preserved SWA K rows [(len + 1).saturating_sub(window)..len] must survive"
    );
    assert_eq!(
        v0_after.try_slice(2, keep_start, len0)?.to_bits()?,
        v0_vis_before,
        "preserved SWA V rows [(len + 1).saturating_sub(window)..len] must survive"
    );
    assert!(matches!(
        seq.truncate(len0 - 1),
        Err(Error::Unsupported(ref msg)) if msg == "prefix rewind target precedes retained SWA ring history"
    ));

    // 4. Healthy retry steps (starting with t = 1 so q = 8 attends strictly to preserved [5..8] + new 8)
    //    must match the unfaulted clean control at 0-ULP (outputs + visible K/V).
    for (t, fill) in [(1usize, 0.75f32), (3usize, 1.25f32), (max_t, 0.625f32)] {
        let (retry_g, retry_s, _) = run_swa_step(&mut pool, &mut seq, t, fill, None, false)?;
        let (ctrl_g, ctrl_s, _) = run_swa_step(&mut ctrl_pool, &mut ctrl_seq, t, fill, None, false)?;
        assert_eq!(retry_g.to_bits()?, ctrl_g.to_bits()?, "retry global output != clean control (t={t})");
        assert_eq!(retry_s.to_bits()?, ctrl_s.to_bits()?, "retry SWA output != clean control (t={t})");
        let len = seq.len();
        let layout = seq.swa_rings()[0].layout();
        let vis_start = (len + 1).saturating_sub(layout.window as usize);
        let (rk, rv) = seq.swa_rings()[0].stores().unwrap();
        let (ck, cv) = ctrl_seq.swa_rings()[0].stores().unwrap();
        let rk_vis = swa::swa_layer_rows(layout, seq.swa_ring_end(), rk, vis_start, len)?;
        let rv_vis = swa::swa_layer_rows(layout, seq.swa_ring_end(), rv, vis_start, len)?;
        let ck_vis = swa::swa_layer_rows(layout, ctrl_seq.swa_ring_end(), ck, vis_start, len)?;
        let cv_vis = swa::swa_layer_rows(layout, ctrl_seq.swa_ring_end(), cv, vis_start, len)?;
        assert_eq!(rk_vis.to_bits()?, ck_vis.to_bits()?, "retry preserved SWA K != clean control (t={t})");
        assert_eq!(rv_vis.to_bits()?, cv_vis.to_bits()?, "retry preserved SWA V != clean control (t={t})");
        let (rgk, rgv) = pool.gather_layer(0, &seq)?;
        let (cgk, cgv) = ctrl_pool.gather_layer(0, &ctrl_seq)?;
        assert_eq!(rgk.to_bits()?, cgk.to_bits()?, "retry global K != clean control (t={t})");
        assert_eq!(rgv.to_bits()?, cgv.to_bits()?, "retry global V != clean control (t={t})");
    }
    Ok(())
}

#[test]
fn gemma4_swa_slot_bytes_matches_retained_allocations() -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};

    assert_eq!(paged_swa_ring_rows(512, Some(512)), 1024);
    assert_eq!(paged_swa_ring_rows(512, Some(2048)), 2560);
    assert_eq!(paged_swa_ring_rows(512, None), 1536);

    let path = std::env::temp_dir().join(format!("rmx-g4-swa-bytes-{}.gguf", std::process::id()));
    let (d, im, h, hd_swa, hd_glo, win, n_layers, vocab) = (32usize, 32, 2, 16, 32, 4, 4, 32);
    let is_swa = vec![true, true, true, false];
    let hkv = vec![2u32, 2, 2, 1];
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())), ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)), ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::U32(im as u32)), ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(hkv.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)), ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)), ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)), ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)), ("gemma4.attention.sliding_window".into(), Value::U32(win as u32)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)), ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut add = |name: String, dims: &[usize]| {
        blobs.push(vec![0u8; dims.iter().product::<usize>() * 4]);
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: dims.to_vec() });
    };
    add("token_embd.weight".into(), &[d, vocab]);
    add("output_norm.weight".into(), &[d]);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let (hd, hk) = (if is_swa[i] { hd_swa } else { hd_glo }, hkv[i] as usize);
        for (nm, dims) in [
            ("attn_norm.weight", &[d][..]), ("attn_q.weight", &[d, h * hd][..]), ("attn_k.weight", &[d, hk * hd][..]),
            ("attn_output.weight", &[h * hd, d][..]), ("attn_q_norm.weight", &[hd][..]), ("attn_k_norm.weight", &[hd][..]),
            ("post_attention_norm.weight", &[d][..]), ("ffn_norm.weight", &[d][..]), ("ffn_gate.weight", &[d, im][..]),
            ("ffn_up.weight", &[d, im][..]), ("ffn_down.weight", &[im, d][..]), ("post_ffw_norm.weight", &[d][..]),
        ] {
            add(p(nm), dims);
        }
        if is_swa[i] { add(p("attn_v.weight"), &[d, hk * hd]); }
    }
    let mut w = GgufWriter::new(std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs { w.write_tensor(b)?; }
    w.finish()?;
    let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);

    let cfg = super::super::KvCacheConfig { prefill_chunk: Some(256), ..Default::default() };
    let ring = paged_swa_ring_rows(win, cfg.prefill_chunk);
    assert_eq!(ring, 320);
    let mut pool = PagedKvPool::for_model(&model, 8, 256, &cfg)?;
    let mut seq = pool.new_seq();
    let toks = vec![1u32; 256];
    for _ in 0..2 {
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&toks], &[false])?;
    }
    assert!(seq.len() >= ring);
    let mut seen = std::collections::HashMap::<usize, usize>::new();
    for swa in seq.swa_rings() {
        let (k, v) = swa.stores().expect("populated SWA ring");
        assert_eq!(k.shape()[2], ring);
        for arr in [k, v] {
            let stg = arr.storage().expect("evaluated GPU SWA ring Storage");
            seen.entry(Arc::as_ptr(&stg) as usize).or_insert_with(|| stg.buffer().len());
        }
    }
    let retained: usize = seen.values().sum();
    let budgeted = PagedPoolGeometry::swa_slot_bytes(&model, &cfg);
    assert_eq!(seen.len(), 6, "3 SWA layers retain 3 K + 3 V full-ring buffers");
    assert_eq!(budgeted, swa_ring_layer_bytes(3, 2, ring, hd_swa, Dtype::BF16));
    assert_eq!(budgeted, retained, "reserved SWA ring budget must equal retained GPU Storage bytes");
    Ok(())
}

/// Two slots sharing a forked SWA ring (with the original anchor dropped so only the two slots
/// hold the buffer) must never donate in place during a mixed batch: if `eval()` faults, the
/// non-wrapping sibling's SWA ring bytes and `swa_ring_highwater` remain completely intact.
#[test]
fn swa_shared_fork_rollback_preserves_sibling_ring() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    for dev in [Device::Gpu, Device::Cpu] {
        let mut pool = make_swa_test_pool(dev)?;
        let mut anchor = pool.new_seq();
        run_swa_step(&mut pool, &mut anchor, 4, 1.0, None, false)?;
        run_swa_step(&mut pool, &mut anchor, 2, 1.25, None, false)?;
        let mut slot_a = anchor.fork()?;
        let mut slot_b = anchor.fork()?;
        drop(anchor);

        let a_k_before = slot_a.swa_rings()[0].stores().unwrap().0.to_bits()?;
        let a_v_before = slot_a.swa_rings()[0].stores().unwrap().1.to_bits()?;
        let a_hw_before = slot_a.swa_ring_end();

        // Slot A appends 1 token (6 -> 7 <= ring=8, non-wrapping); Slot B appends 4 (6 -> 10 > 8, wrapping).
        let q_a = Array::from_slice(&[2.0f32; 8], &[1, 1, 1, 8], dev)?;
        let k_a = Array::from_slice(&[2.0f32; 8], &[1, 1, 1, 8], dev)?;
        let v_a = Array::from_slice(&[2.5f32; 8], &[1, 1, 1, 8], dev)?;
        let ks_a = Array::from_slice(&[3.0f32; 2 * 8], &[1, 2, 1, 8], dev)?;
        let vs_a = Array::from_slice(&[3.5f32; 2 * 8], &[1, 2, 1, 8], dev)?;

        let q_b = Array::from_slice(&[4.0f32; 4 * 8], &[1, 1, 4, 8], dev)?;
        let k_b = Array::from_slice(&[4.0f32; 4 * 8], &[1, 1, 4, 8], dev)?;
        let v_b = Array::from_slice(&[4.5f32; 4 * 8], &[1, 1, 4, 8], dev)?;
        let ks_b = Array::from_slice(&[9.0f32; 2 * 4 * 8], &[1, 2, 4, 8], dev)?;
        let vs_b = Array::from_slice(&[9.5f32; 2 * 4 * 8], &[1, 2, 4, 8], dev)?;

        for fail_k in 0..12 {
            let err = {
                let mut seqs = [&mut slot_a, &mut slot_b];
                let mut tx = pool.begin_batch_append(&mut seqs, &[1, 4])?;
                let (ka, va) = super::swa::swa_append_raw(tx.swa_slot(0, 0).unwrap().0, 6, Dtype::F32, &ks_a, &vs_a)?;
                let (kb, vb) = super::swa::swa_append_raw(tx.swa_slot(1, 0).unwrap().0, 6, Dtype::F32, &ks_b, &vs_b)?;
                tx.set_swa_layer(0, 0, ka, va)?;
                tx.set_swa_layer(1, 0, kb, vb)?;
                let outs = tx.write_and_attend_layer(
                    0,
                    &[SlotQkv { q: &q_a, k: &k_a, v: &v_a }, SlotQkv { q: &q_b, k: &k_b, v: &v_b }],
                    0.25,
                    AttnImpl::Exact,
                    ExecMode::Exact,
                )?;
                let late = outs[0].try_binary(&outs[0], crate::BinaryOp::Add)?;
                fault::fail_after(fail_k);
                let res = tx.commit_with_roots(&[&outs[0], &outs[1], &late]);
                fault::clear();
                res
            };
            if err.is_ok() {
                break;
            }
            assert_eq!(slot_a.len(), 6, "{dev:?} fail_k={fail_k}");
            assert_eq!(slot_a.swa_ring_end(), a_hw_before, "{dev:?} fail_k={fail_k}");
            let (ak, av) = slot_a.swa_rings()[0].stores().expect("slot_a ring must stay populated");
            assert_eq!(ak.to_bits()?, a_k_before, "{dev:?} fail_k={fail_k}: sibling K mutated");
            assert_eq!(av.to_bits()?, a_v_before, "{dev:?} fail_k={fail_k}: sibling V mutated");
        }
    }
    Ok(())
}

/// CPU (non-donating) multi-run wrapping SWA append must never drop `seq.swa` to `None` when a
/// mid-chain fault interrupts `eval()`, preserving history intact for the next retry.
#[test]
fn swa_cpu_multi_run_wrap_fault_never_drops_ring() -> Result<()> {
    let _guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let mut pool = make_swa_test_pool(Device::Cpu)?;
    let mut seq = pool.new_seq();
    run_swa_step(&mut pool, &mut seq, 4, 1.0, None, false)?;
    run_swa_step(&mut pool, &mut seq, 4, 1.5, None, false)?;
    run_swa_step(&mut pool, &mut seq, 4, 2.0, None, false)?;
    run_swa_step(&mut pool, &mut seq, 2, 2.5, None, false)?; // len=14, ring=8 -> next 4 tokens wrap 6..8 + 0..2
    let k_before = seq.swa_rings()[0].stores().unwrap().0.to_bits()?;
    let v_before = seq.swa_rings()[0].stores().unwrap().1.to_bits()?;
    for fail_k in 0..8 {
        let res = run_swa_step(&mut pool, &mut seq, 4, 3.0, Some(fail_k), true);
        if res.is_ok() {
            break;
        }
        assert_eq!(seq.len(), 14);
        let (k, v) = seq.swa_rings()[0].stores().expect("CPU SWA ring must never become None on fault");
        assert_eq!(k.to_bits()?, k_before, "fail_k={fail_k}: CPU K mutated");
        assert_eq!(v.to_bits()?, v_before, "fail_k={fail_k}: CPU V mutated");
    }
    Ok(())
}

/// Directly verifies `SwaPre::restore` walking a 2-run `WriteSlice` chain (`ws2(ws1(base))`)
/// when `ws1` evaluated into a fresh non-donated buffer (dropping `base`'s `Storage`) and `ws2`
/// remained unevaluated.
#[test]
fn swa_pre_restore_walks_evaluated_write_slice_intermediate() -> Result<()> {
    let dev = Device::Cpu;
    let base = Array::from_slice(&[1.0f32; 8], &[1, 1, 8, 1], dev)?;
    let pre = super::swa::SwaPre::of(&base).expect("evaluated base has Storage");
    let run1 = Array::from_slice(&[2.0f32; 2], &[1, 1, 2, 1], dev)?;
    let run2 = Array::from_slice(&[3.0f32; 2], &[1, 1, 2, 1], dev)?;
    let ws1 = Array::try_write_slice(&base, &run1, 2, 6)?;
    let ws2 = Array::try_write_slice(&ws1, &run2, 2, 0)?;
    drop(base);
    // Evaluating `ws1` on CPU allocates a fresh Storage and releases `base`'s Storage, so
    // `pre.buf.upgrade()` is None while `ws2` is still unevaluated.
    ws1.eval()?;
    assert!(!ws2.is_evaluated());
    let restored = pre.restore(&ws2).expect("must recover evaluated ws1 instead of None");
    assert!(restored.is_evaluated());
    assert_eq!(restored.to_vec()?, vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0]);
    Ok(())
}

#[test]
fn muse_paged_alloc_fault_donated_wrap_rollback_0ulp_retry_and_swa_bytes() -> Result<()> {
    use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    use std::collections::HashMap;

    let _fault_guard = fault::GPU_COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let path = crate::tmp_path::TmpPath::new("rmx-muse-fault", "model.gguf");
    let (d, im, h, hkv, hd, win, layers, vocab) = (32usize, 64, 4, 2, 16, 4, 4, 64);
    let k = |s: &str| format!("muse-glimmer.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        (k("block_count"), Value::U32(layers as u32)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.sliding_window"), Value::U32(win as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true, true, true, false]))),
        (k("vocab_size"), Value::U32(vocab as u32)),
    ];
    let (mut specs, mut blobs): (Vec<TensorSpec>, Vec<Vec<u8>>) = (Vec::new(), Vec::new());
    let mut seed = 0x5150_3333u64;
    let mut add = |name: String, dims: &[usize], scale: f32, center: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
        let bytes: Vec<u8> = (0..n)
            .flat_map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (center + ((x as f32 / u64::MAX as f32) * 2.0 - 1.0) * scale).to_le_bytes()
            })
            .collect();
        blobs.push(bytes);
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: dims.to_vec() });
    };
    add("token_embd.weight".into(), &[d, vocab], 0.3, 0.0);
    add("output_norm.weight".into(), &[d], 0.2, 1.0);
    add("output.weight".into(), &[d, vocab], 0.4, 0.0);
    for i in 0..layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), &[d], 0.2, 1.0);
        add(p("attn_q.weight"), &[d, h * hd], 0.2, 0.0);
        add(p("attn_k.weight"), &[d, hkv * hd], 0.2, 0.0);
        add(p("attn_v.weight"), &[d, hkv * hd], 0.2, 0.0);
        add(p("attn_output.weight"), &[h * hd, d], 0.2, 0.0);
        add(p("attn_q_norm.weight"), &[hd], 0.2, 1.0);
        add(p("attn_k_norm.weight"), &[hd], 0.2, 1.0);
        add(p("attn_gate.weight"), &[d, h * hd], 0.3, 0.0);
        add(p("post_attention_norm.weight"), &[d], 0.2, 1.0);
        add(p("ffn_norm.weight"), &[d], 0.2, 1.0);
        add(p("ffn_gate.weight"), &[d, im], 0.2, 0.0);
        add(p("ffn_up.weight"), &[d, im], 0.2, 0.0);
        add(p("ffn_down.weight"), &[im, d], 0.2, 0.0);
        add(p("post_ffw_norm.weight"), &[d], 0.2, 1.0);
    }
    let mut w = GgufWriter::new(std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;

    let model = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let cfg = super::super::KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };
    let ring = paged_swa_ring_rows(win, cfg.prefill_chunk);
    assert_eq!(ring, 64);

    let mut pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
    let mut ctrl_pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
    let (mut seq, mut ctrl) = (pool.new_seq(), ctrl_pool.new_seq());
    let toks: Vec<u32> = (0..64).map(|i| ((i * 5 + 1) % 58) as u32).collect();
    for chunk in [&toks[..32], &toks[32..64]] {
        let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[chunk], &[false])?;
        let _ = model.forward_batch_tokens_paged(&mut ctrl_pool, &mut [&mut ctrl], &[chunk], &[false])?;
    }

    let mut seen = HashMap::<usize, usize>::new();
    for swa in seq.swa_rings() {
        let (k, v) = swa.stores().expect("populated SWA ring");
        assert_eq!(k.shape()[2], ring);
        for arr in [k, v] {
            let stg = arr.storage().expect("evaluated GPU SWA Storage");
            seen.entry(Arc::as_ptr(&stg) as usize).or_insert_with(|| stg.buffer().len());
        }
    }
    let retained: usize = seen.values().sum();
    let budgeted = PagedPoolGeometry::swa_slot_bytes(&model, &cfg);
    assert_eq!(seen.len(), 6, "3 SWA layers retain 3 K + 3 V buffers");
    assert!(retained > 0 && retained <= budgeted, "retained {retained} > budgeted {budgeted}");

    // 1. Measure exact allocation count on a probe wrap step (`len = 64 == ring` -> wraps to rows `0..4`).
    let wrap_step = [10u32, 11, 12, 13];
    let eval_allocs = {
        let mut probe_pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
        let mut probe_seq = probe_pool.new_seq();
        for chunk in [&toks[..32], &toks[32..64]] {
            let _ = model.forward_batch_tokens_paged(&mut probe_pool, &mut [&mut probe_seq], &[chunk], &[false])?;
        }
        let c0 = fault::count();
        let _ = model.forward_batch_tokens_paged(&mut probe_pool, &mut [&mut probe_seq], &[&wrap_step], &[true])?;
        fault::count().saturating_sub(c0)
    };
    assert!(eval_allocs >= 4, "expected multiple GPU eval allocations on Muse wrap step, got {eval_allocs}");

    // 2. Capture pre-fault logical state, backing SWA Storage pointers, evicted & visible rows, and global K/V.
    let free0 = pool.num_free();
    let blks0 = seq.blocks().to_vec();
    let keep_start = (64usize + 1).saturating_sub(win); // 61
    let (k0_ptr, v0_ptr, k0_evicted0, k0_vis0, v0_vis0) = {
        let (k0, v0) = seq.swa_rings()[0].stores().unwrap();
        (
            Arc::as_ptr(&k0.storage().unwrap()) as usize,
            Arc::as_ptr(&v0.storage().unwrap()) as usize,
            k0.try_slice(2, 0, wrap_step.len())?.to_bits()?,
            k0.try_slice(2, keep_start, 64)?.to_bits()?,
            v0.try_slice(2, keep_start, 64)?.to_bits()?,
        )
    };
    let (gk0, gv0) = pool.gather_layer(0, &seq)?;
    let (gk0_bits, gv0_bits) = (gk0.to_bits()?, gv0.to_bits()?);

    // 3. Deterministic late fault on the final allocation (`eval_allocs - 1`), AFTER layer 0's donated
    //    in-place SWA wrap WriteSlice has been submitted and BEFORE `commit_with_roots` publishes.
    fault::fail_after(eval_allocs - 1);
    let res = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&wrap_step], &[true]);
    fault::clear();
    assert!(res.is_err(), "deterministic late alloc::fault at eval_allocs - 1 must fail");
    assert_eq!((seq.len(), pool.num_free(), seq.blocks()), (64, free0, blks0.as_slice()));
    assert_eq!(seq.swa_ring_end(), 64 + wrap_step.len(), "wrapped eval fault must bump swa_ring_highwater");
    assert!(matches!(
        seq.truncate(3),
        Err(Error::Unsupported(ref m)) if m == "prefix rewind target precedes retained SWA ring history"
    ));
    {
        let (k0_after, v0_after) = seq.swa_rings()[0].stores().unwrap();
        assert_eq!(Arc::as_ptr(&k0_after.storage().unwrap()) as usize, k0_ptr, "SWA K must donate in place");
        assert_eq!(Arc::as_ptr(&v0_after.storage().unwrap()) as usize, v0_ptr, "SWA V must donate in place");
        assert_ne!(
            k0_after.try_slice(2, 0, wrap_step.len())?.to_bits()?,
            k0_evicted0,
            "donated wrap WriteSlice must have overwritten evicted rows 0..4 before late fault"
        );
        assert_eq!(k0_after.try_slice(2, keep_start, 64)?.to_bits()?, k0_vis0, "visible SWA K rows must stay intact");
        assert_eq!(v0_after.try_slice(2, keep_start, 64)?.to_bits()?, v0_vis0, "visible SWA V rows must stay intact");
    }
    let (gk_post, gv_post) = pool.gather_layer(0, &seq)?;
    assert_eq!((gk_post.to_bits()?, gv_post.to_bits()?), (gk0_bits, gv0_bits), "global K/V must stay intact on rollback");

    // 4. Unconditional retry after late fault must match clean unfaulted control at 0-ULP (logits + global & SWA K/V).
    let retry = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&wrap_step], &[true])?;
    let want = model.forward_batch_tokens_paged(&mut ctrl_pool, &mut [&mut ctrl], &[&wrap_step], &[true])?;
    assert_eq!(retry[0].to_bits()?, want[0].to_bits()?, "post-fault retry logits != clean control");
    let (rk, rv) = pool.gather_layer(0, &seq)?;
    let (wk, wv) = ctrl_pool.gather_layer(0, &ctrl)?;
    assert_eq!((rk.to_bits()?, rv.to_bits()?), (wk.to_bits()?, wv.to_bits()?), "post-fault retry global K/V != control");
    for (s_got, s_want) in seq.swa_rings().iter().zip(ctrl.swa_rings()) {
        let (gk_r, gv_r) = s_got.stores().unwrap();
        let (wk_r, wv_r) = s_want.stores().unwrap();
        let start = seq.len() - ring;
        let k_got = swa::swa_layer_rows(s_got.layout(), seq.swa_ring_end(), gk_r, start, seq.len())?;
        let v_got = swa::swa_layer_rows(s_got.layout(), seq.swa_ring_end(), gv_r, start, seq.len())?;
        let k_wnt = swa::swa_layer_rows(s_want.layout(), ctrl.swa_ring_end(), wk_r, start, ctrl.len())?;
        let v_wnt = swa::swa_layer_rows(s_want.layout(), ctrl.swa_ring_end(), wv_r, start, ctrl.len())?;
        assert_eq!(k_got.to_bits()?, k_wnt.to_bits()?, "post-fault retry SWA layer {} K != control", s_got.model_layer);
        assert_eq!(v_got.to_bits()?, v_wnt.to_bits()?, "post-fault retry SWA layer {} V != control", s_got.model_layer);
    }

    // 5. Uncommitted drop of a fully staged Muse transaction (all global + SWA layers staged) leaves state untouched.
    {
        let (len_pre, free_pre, blks_pre, end_pre) = (seq.len(), pool.num_free(), seq.blocks().to_vec(), seq.swa_ring_end());
        let swa_pre: Vec<(Vec<u32>, Vec<u32>)> = seq.swa_rings().iter().map(|s| {
            let (k, v) = s.stores().unwrap();
            Ok((k.to_bits()?, v.to_bits()?))
        }).collect::<Result<_>>()?;
        let store_dt = pool.dtype();
        let q = Array::from_slice(&[0.1f32; 4 * 16], &[1, 4, 1, 16], Device::Gpu)?;
        let kv = Array::from_slice(&[0.2f32; 2 * 16], &[1, 2, 1, 16], Device::Gpu)?;
        {
            let mut seqs = [&mut seq];
            let mut tx = pool.begin_batch_append(&mut seqs, &[1])?;
            let _ = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &kv, v: &kv }], 0.25, AttnImpl::Exact, ExecMode::Exact)?;
            for swa_idx in 0..3 {
                let (slot, _) = tx.swa_slot(0, swa_idx).unwrap();
                let (kb, vb) = swa::swa_append_raw(slot, len_pre, store_dt, &kv, &kv)?;
                tx.set_swa_layer(0, swa_idx, kb, vb)?;
            }
            drop(tx); // Drop fully staged transaction BEFORE commit_with_roots.
        }
        assert_eq!((seq.len(), pool.num_free(), seq.blocks(), seq.swa_ring_end()), (len_pre, free_pre, blks_pre.as_slice(), end_pre));
        for (idx, (k_pre, v_pre)) in swa_pre.iter().enumerate() {
            let (k, v) = seq.swa_rings()[idx].stores().unwrap();
            assert_eq!((k.to_bits()?, v.to_bits()?), (k_pre.clone(), v_pre.clone()), "uncommitted drop mutated SWA layer {idx}");
        }
    }
    drop(seq);
    drop(ctrl);
    assert_eq!(pool.num_free(), pool.num_blocks(), "zero block leak after Drop");
    Ok(())
}
