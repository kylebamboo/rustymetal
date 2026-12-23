//! Ragged `B >= 2` DeepSeek2 verify against `B` single-slot forwards, `0-ULP` under `ExecMode::Exact`.

use super::fixture::{build_synthetic_deepseek2_mtp_gguf, write_temp_gguf};
use rustymetal::gguf::Gguf;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::{Array, Device, ExecMode, Result};

const FAST: [&str; 5] = [
    "FastMlaAttention",
    "FastMhcPreMix",
    "FastMhcSinkhornPost",
    "FastKda",
    "FastFlashAttention",
];

fn assert_exact(roots: &[&Array]) {
    let stats = rustymetal::graph_stats(roots);
    for name in FAST {
        assert!(!stats.iter().any(|(n, _)| n.contains(name)), "exact batch dispatched {name}: {stats:?}");
    }
}

fn same(tag: &str, a: &Array, b: &Array) -> Result<()> {
    assert_eq!(a.shape(), b.shape(), "{tag} shape");
    assert_eq!(a.to_bits()?, b.to_bits()?, "{tag}");
    Ok(())
}

fn prefix(a: &Array, axis: isize, n: usize) -> Result<Vec<u32>> {
    let ax = usize::try_from(axis).unwrap_or(0);
    let len = a.shape()[ax];
    assert!(len >= n, "store axis {axis} has {len} rows, need {n}");
    if len == n { a.to_bits() } else { a.try_slice(axis, 0, n)?.try_contiguous()?.to_bits() }
}

fn caches_full(tag: &str, a: &rustymetal::kvcache::KvCache, b: &rustymetal::kvcache::KvCache) -> Result<()> {
    assert_eq!(a.len(), b.len(), "{tag} len");
    for i in 0..8 {
        match (a.mla_store(i), b.mla_store(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} mla {i}"), x, y)?,
            _ => panic!("{tag} mla layer {i} presence"),
        }
        match (a.linear_state(i), b.linear_state(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                same(&format!("{tag} conv {i}"), &x.conv, &y.conv)?;
                same(&format!("{tag} s {i}"), &x.s, &y.s)?;
            }
            _ => panic!("{tag} linear layer {i} presence"),
        }
        let (ak, ap) = a.index_stores(i);
        let (bk, bp) = b.index_stores(i);
        match (ak, bk) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} idxk {i}"), x, y)?,
            _ => panic!("{tag} idx key layer {i} presence"),
        }
        match (ap, bp) {
            (None, None) => {}
            (Some(x), Some(y)) => same(&format!("{tag} idxpool {i}"), x, y)?,
            _ => panic!("{tag} idx pool layer {i} presence"),
        }
    }
    Ok(())
}

fn caches_kept(tag: &str, a: &rustymetal::kvcache::KvCache, b: &rustymetal::kvcache::KvCache) -> Result<()> {
    assert_eq!(a.len(), b.len(), "{tag} len");
    let n = a.len();
    for i in 0..8 {
        match (a.mla_store(i), b.mla_store(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => assert_eq!(prefix(x, 2, n)?, prefix(y, 2, n)?, "{tag} mla {i}"),
            _ => panic!("{tag} mla layer {i} presence"),
        }
        match (a.linear_state(i), b.linear_state(i)) {
            (None, None) => {}
            (Some(x), Some(y)) => {
                same(&format!("{tag} conv {i}"), &x.conv, &y.conv)?;
                same(&format!("{tag} s {i}"), &x.s, &y.s)?;
            }
            _ => panic!("{tag} linear layer {i} presence"),
        }
        let (ak, bk) = (a.index_stores(i).0, b.index_stores(i).0);
        match (ak, bk) {
            (None, None) => {}
            (Some(x), Some(y)) => assert_eq!(prefix(x, 1, n)?, prefix(y, 1, n)?, "{tag} idxk {i}"),
            _ => panic!("{tag} idx key layer {i} presence"),
        }
    }
    Ok(())
}

fn prefill(model: &rustymetal::nn::LlamaModel, prompts: &[&[u32]]) -> Result<Vec<rustymetal::kvcache::KvCache>> {
    let mut out = Vec::with_capacity(prompts.len());
    for p in prompts {
        let mut cache = model.new_cache_with(KvCacheConfig::default())?;
        let rows = model.forward(p, &mut cache, true)?;
        let _ = rows.to_bits()?;
        cache.set_mtp_capture(true);
        out.push(cache);
    }
    Ok(out)
}

fn hidden_of(cache: &mut rustymetal::kvcache::KvCache) -> Result<Option<Array>> {
    Ok(cache.take_mtp_hidden())
}

/// B = 3, distinct offsets, ragged lengths, both `capture_spec_steps` settings, mixed
/// `all_rows_per_slot`. Exact mode must not build a Fast MLA / mHC / KDA / flash prim.
/// Batch and single-slot stay on the same device.
fn deepseek2_parity(model: &mut rustymetal::nn::LlamaModel) -> Result<()> {
    let dev = model.device;
    model.exec_mode = ExecMode::Exact;
    assert!(model.supports_batch_decode());

    let prompts: [&[u32]; 3] = [&[3, 11, 25, 7, 42], &[8, 9], &[4, 6, 8, 10, 12, 14, 16, 18]];
    let verify: [&[u32]; 3] = [&[9, 18, 27], &[3], &[11, 22, 33, 44]];
    let probe = [7u32];

    // Last-row logits on the long slots, full rows on the one-token slot. No spec capture.
    let mixed = [false, true, false];
    let mut batch = prefill(model, &prompts)?;
    let mut single = prefill(model, &prompts)?;
    let logits = {
        let mut refs: Vec<&mut rustymetal::kvcache::KvCache> = batch.iter_mut().collect();
        model.forward_batch_tokens_selected(&verify, &mut refs, false, &mixed)?
    };
    let mut singles = Vec::new();
    for (s, toks) in verify.iter().enumerate() {
        singles.push(model.forward(toks, &mut single[s], !mixed[s])?);
    }
    let mut hrefs = Vec::new();
    for cache in &mut single {
        hrefs.push(hidden_of(cache)?);
    }
    let mut hbatch = Vec::new();
    for cache in &mut batch {
        hbatch.push(hidden_of(cache)?);
    }
    let mut roots: Vec<&Array> = vec![&logits];
    for h in hbatch.iter().flatten() {
        roots.push(h);
    }
    assert_exact(&roots);
    let mut row = 0usize;
    for (s, toks) in verify.iter().enumerate() {
        let n = if mixed[s] || toks.len() == 1 { toks.len() } else { 1 };
        same(&format!("{dev:?} mixed logits {s}"), &logits.try_slice(0, row, row + n)?, &singles[s])?;
        row += n;
        match (&hbatch[s], &hrefs[s]) {
            (Some(a), Some(b)) => same(&format!("{dev:?} mixed hidden {s}"), a, b)?,
            (None, None) => panic!("{dev:?} mixed hidden {s} missing"),
            _ => panic!("{dev:?} mixed hidden {s} presence"),
        }
        caches_full(&format!("{dev:?} mixed cache {s}"), &batch[s], &single[s])?;
    }

    // Full rows with speculative capture (MLA stores no recurrent snapshot; the flag must not move bits).
    let all = [true, true, true];
    let mut batch = prefill(model, &prompts)?;
    let bases: Vec<usize> = batch.iter().map(|c| c.len()).collect();
    let mut single = prefill(model, &prompts)?;
    let logits = {
        let mut refs: Vec<&mut rustymetal::kvcache::KvCache> = batch.iter_mut().collect();
        model.forward_batch_tokens_selected(&verify, &mut refs, true, &all)?
    };
    let mut singles = Vec::new();
    for (s, toks) in verify.iter().enumerate() {
        singles.push(single[s].forward_speculative(model, toks)?);
    }
    let mut hrefs = Vec::new();
    for cache in &mut single {
        hrefs.push(hidden_of(cache)?);
    }
    let mut hbatch = Vec::new();
    for cache in &mut batch {
        hbatch.push(hidden_of(cache)?);
    }
    let mut roots: Vec<&Array> = vec![&logits];
    for h in hbatch.iter().flatten() {
        roots.push(h);
    }
    assert_exact(&roots);
    let mut row = 0usize;
    for (s, toks) in verify.iter().enumerate() {
        same(&format!("{dev:?} spec logits {s}"), &logits.try_slice(0, row, row + toks.len())?, &singles[s])?;
        row += toks.len();
        match (&hbatch[s], &hrefs[s]) {
            (Some(a), Some(b)) => same(&format!("{dev:?} spec hidden {s}"), a, b)?,
            _ => panic!("{dev:?} spec hidden {s} presence"),
        }
        caches_full(&format!("{dev:?} spec cache {s}"), &batch[s], &single[s])?;
    }

    // Reject the tail: slot 0 keeps the anchor, slot 1 is a single token, slot 2 keeps two.
    let keeps = [bases[0] + 1, bases[1] + 1, bases[2] + 2];
    batch[0].truncate_speculative_no_eval(keeps[0])?;
    batch[2].truncate_speculative_no_eval(keeps[2])?;
    let kept: [&[u32]; 3] = [&verify[0][..1], verify[1], &verify[2][..2]];
    let mut stepped = prefill(model, &prompts)?;
    for (s, toks) in kept.iter().enumerate() {
        for &tok in *toks {
            let row = model.forward(&[tok], &mut stepped[s], true)?;
            let _ = row.to_bits()?;
        }
        caches_kept(&format!("{dev:?} rewind {s}"), &batch[s], &stepped[s])?;
        let pb = model.forward(&probe, &mut batch[s], true)?;
        let ps = model.forward(&probe, &mut stepped[s], true)?;
        same(&format!("{dev:?} probe {s}"), &pb, &ps)?;
    }
    Ok(())
}

/// Same synthetic file on CPU and GPU. Each device compares its own batch to its own single-slot forwards.
#[test]
fn deepseek2_ragged_batch_matches_single_slot_exact() -> Result<()> {
    let bytes = build_synthetic_deepseek2_mtp_gguf("deepseek2", 1, true, false, 64)?;
    let path = write_temp_gguf("ds2_mtp_batch", &bytes)?;
    let mut cpu = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let mut gpu = Gguf::open(&path, Device::Gpu)?.load_model()?;
    let _ = std::fs::remove_file(&path);
    deepseek2_parity(&mut cpu)?;
    deepseek2_parity(&mut gpu)?;
    Ok(())
}
