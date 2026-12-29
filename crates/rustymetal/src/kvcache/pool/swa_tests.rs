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
