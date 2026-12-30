//! Loader & GPU offload admission ledger tests for Llama 4 `--paged-kv`.

use super::tests_llama4_fixtures::{write_l4_dense_gguf, write_l4_moe_gguf};
use super::*;
use crate::serve::router::ModelEntryConfig;

/// Loader-level regression for Llama 4 (`C > 0`, `ctx_size < C`, `C == 0`, and BF16 `--f32-residual`):
/// 1. Header-only estimator equals loaded bundle KV reservation across `Auto -> dense`, `ctx_size < C`,
///    `C == 0` Exact vs explicit `Flash`, and BF16-embedding `f32_residual = true` (`C == 0` & `C > 0`).
/// 2. O(1) guard at `block_count = 1_000_000_000` rejects malformed headers and overflows cleanly.
#[test]
fn llama4_paged_estimate_parity_and_o1_oversized_guards() -> Result<()> {
    use crate::gguf::{GgmlType, Value};
    use crate::gguf_write::GgufWriter;
    use crate::kvcache::{KvCacheConfig, KvQuant, PagedKvPool, PagedPoolGeometry};
    use crate::serve::ServeConfig;
    use crate::serve::paged::{
        estimate_path_paged_kv_bytes_checked, estimate_path_paged_kv_bytes_with_mode,
        paged_raw_bytes_for_ctx, paged_slot_geometry,
    };
    use crate::{AttnImpl, Device, ExecMode};

    let tmp = crate::tmp_path::TmpPath::dir("loader-l4-paged", "case");
    let p_l4 = tmp.join("llama4_dense.gguf");
    write_l4_dense_gguf(&p_l4, 4, 4, 2, 16, 64, 32, 4, GgmlType::F32)?;

    let (slots, ctx, chunk) = (2usize, 512usize, 64usize);
    let (per_slot, block_size) = paged_slot_geometry(ctx, None);
    let nb = slots * per_slot;
    let mut entry = ModelEntryConfig::from_serve("l4", Some(p_l4.clone()), ServeConfig {
        paged_kv: true,
        slots,
        ctx_size: ctx,
        prefill_chunk: chunk,
        no_tune_profile: true,
        kv_config: KvCacheConfig::default(),
        ..Default::default()
    });
    entry.device = Device::Cpu;
    entry.exec_mode = ExecMode::Exact;

    let (est_total, tune) = estimate_model_bytes(&entry, None)?;
    let est_weights = estimate_path_weight_bytes(&p_l4)?;
    let kv_norm = KvCacheConfig { prefill_chunk: Some(chunk), ..Default::default() };
    let pre_kv = estimate_path_paged_kv_bytes_checked(&p_l4, ctx, slots, &kv_norm, false, chunk, None)?
        .ok_or_else(|| Error::Internal("missing Llama 4 paged estimate".into()))?;
    assert_eq!(est_total, est_weights.saturating_add(pre_kv));

    let bundle = load_model_bundle(&entry, tune, None, false, Arc::new(|| {}), None, None, None, None)?;
    let loaded_kv = bundle.memory_bytes.saturating_sub(bundle.model.weight_bytes() as u64);
    let want_loaded_kv = (PagedKvPool::estimate_bucketed_bytes_for_model(&bundle.model, nb, block_size, &bundle.kv_config) as u64)
        .saturating_add(paged_raw_bytes_for_ctx(&bundle.model, &bundle.kv_config, ctx, slots, None) as u64);
    assert_eq!(loaded_kv, want_loaded_kv);
    assert_eq!(loaded_kv, pre_kv, "Llama 4 pre-load estimate must equal loaded bundle KV bytes");
    let geom = PagedPoolGeometry::from_model(&bundle.model, &bundle.kv_config)?;
    assert_eq!((geom.paged_layers, geom.irope_specs.len()), (1, 3));

    // `--kv-quant auto` resolves to dense BF16 with identical pre-load and loaded budgets.
    let mut entry_auto = entry.clone();
    entry_auto.serve.kv_config.quant = Some(KvQuant::Auto);
    let (est_auto_total, tune_auto) = estimate_model_bytes(&entry_auto, None)?;
    assert_eq!(est_auto_total, est_weights.saturating_add(pre_kv));
    let bundle_auto = load_model_bundle(&entry_auto, tune_auto, None, false, Arc::new(|| {}), None, None, None, None)?;
    assert_eq!(bundle_auto.kv_config.quant, None);
    assert_eq!(bundle_auto.memory_bytes.saturating_sub(bundle_auto.model.weight_bytes() as u64), pre_kv);

    // `ctx_size < C` parity (`C = 8192, ctx_size = 256`) + Scout 4 GiB admission + engine boundary.
    let p_l4_bigc = tmp.join("llama4_bigc.gguf");
    write_l4_dense_gguf(&p_l4_bigc, 4, 4, 2, 16, 64, 32, 8192, GgmlType::F32)?;
    let mut entry_cap = entry;
    entry_cap.path = Some(p_l4_bigc.clone());
    entry_cap.serve.slots = 1;
    entry_cap.serve.ctx_size = 256;
    entry_cap.serve.prefill_chunk = 256;
    let (est_cap_total, tune_cap) = estimate_model_bytes(&entry_cap, None)?;
    let kv_cap = KvCacheConfig { prefill_chunk: Some(256), ..Default::default() };
    let pre_kv_cap = estimate_path_paged_kv_bytes_checked(&p_l4_bigc, 256, 1, &kv_cap, false, 256, None)?
        .ok_or_else(|| Error::Internal("missing ctx-capped Llama 4 estimate".into()))?;
    assert_eq!(est_cap_total, estimate_path_weight_bytes(&p_l4_bigc)?.saturating_add(pre_kv_cap));
    let bundle_cap = load_model_bundle(&entry_cap, tune_cap, None, false, Arc::new(|| {}), None, None, None, None)?;
    assert_eq!(bundle_cap.memory_bytes.saturating_sub(bundle_cap.model.weight_bytes() as u64), pre_kv_cap);
    assert!(
        PagedPoolGeometry::irope_slot_bytes_for_ctx(&bundle_cap.model, &bundle_cap.kv_config, Some(256))
            < PagedPoolGeometry::irope_slot_bytes(&bundle_cap.model, &bundle_cap.kv_config)
    );

    let p_scout_hdr = tmp.join("llama4_scout_hdr.gguf");
    GgufWriter::new(
        std::fs::File::create(&p_scout_hdr).map_err(|e| Error::Io(e.to_string()))?,
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(48)),
            ("llama4.attention.head_count".into(), Value::U32(40)),
            ("llama4.attention.head_count_kv".into(), Value::U32(8)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(8192)),
        ],
        vec![],
    )?
    .finish()?;
    let scout_cfg = ServeConfig { paged_kv: true, slots: 1, ctx_size: 256, prefill_chunk: 256, ..Default::default() };
    let scout_offload = crate::offload::OffloadOptions { mem_budget_mib: Some(4096), ..Default::default() };
    let pre_res = crate::serve::admission::precheck_llama4_paged(
        &p_scout_hdr, Device::Cpu, ExecMode::Exact, None, false, &scout_cfg, &scout_offload, false,
    )?;
    assert!(pre_res.is_some_and(|r| r.kv_bytes > 0), "precheck_llama4_paged must return Some(PagedLoadReserve)");

    let cap_kv = bundle_cap.kv_config;
    let cap_pool_bytes = PagedKvPool::estimate_bucketed_bytes_for_model(&bundle_cap.model, 1, block_size, &cap_kv) as u64;
    let cap_raw = paged_raw_bytes_for_ctx(&bundle_cap.model, &cap_kv, 256, 1, None) as u64;
    assert!(cap_raw < crate::serve::paged::paged_raw_bytes(&bundle_cap.model, &cap_kv, 1, None) as u64);
    let capped_total = bundle_cap.model.weight_bytes() as u64 + cap_raw + cap_pool_bytes;
    let spill = crate::serve::spill_arena::KvSpillConfig::default();
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_cap.model, cap_kv, 1, 256, None, None, &spill, Some(capped_total)).is_ok());
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_cap.model, cap_kv, 1, 256, None, None, &spill, Some(capped_total - 1)).is_err());

    // Actual `C == 0` loaded vs header parity for BOTH `Exact` and explicit `Flash`.
    let p_l4_c0 = tmp.join("llama4_c0.gguf");
    write_l4_dense_gguf(&p_l4_c0, 4, 4, 2, 16, 64, 32, 0, GgmlType::F32)?;
    let mut entry_c0_exact = ModelEntryConfig::from_serve("l4-c0-exact", Some(p_l4_c0.clone()), ServeConfig {
        paged_kv: true, slots: 2, ctx_size: 512, prefill_chunk: 64, no_tune_profile: true, ..Default::default()
    });
    entry_c0_exact.device = Device::Cpu;
    entry_c0_exact.exec_mode = ExecMode::Exact;
    entry_c0_exact.attn_impl = AttnImpl::Exact;
    let (est_c0_ex, tune_c0_ex) = estimate_model_bytes(&entry_c0_exact, None)?;
    let w_c0 = estimate_path_weight_bytes(&p_l4_c0)?;
    let kv_c0_norm = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };
    let pre_c0_ex = estimate_path_paged_kv_bytes_with_mode(
        &p_l4_c0, 512, 2, &kv_c0_norm, ExecMode::Exact, Device::Cpu, Some(AttnImpl::Exact), false, 64, None,
    )?
    .ok_or_else(|| Error::Internal("missing C=0 Exact estimate".into()))?;
    assert_eq!(est_c0_ex, w_c0.saturating_add(pre_c0_ex));
    let bundle_c0_ex = load_model_bundle(&entry_c0_exact, tune_c0_ex, None, false, Arc::new(|| {}), None, None, None, None)?;
    let loaded_c0_ex = bundle_c0_ex.memory_bytes.saturating_sub(bundle_c0_ex.model.weight_bytes() as u64);
    assert_eq!(loaded_c0_ex, pre_c0_ex, "C=0 Exact header vs loaded KV parity");

    let mut entry_c0_flash = entry_c0_exact;
    entry_c0_flash.alias = "l4-c0-flash".into();
    entry_c0_flash.attn_impl = AttnImpl::Flash;
    entry_c0_flash.serve.explicit_tune_overrides.insert(crate::serve::config::ExplicitServeOverrides::ATTN);
    let (est_c0_fl, tune_c0_fl) = estimate_model_bytes(&entry_c0_flash, None)?;
    let pre_c0_fl = estimate_path_paged_kv_bytes_with_mode(
        &p_l4_c0, 512, 2, &kv_c0_norm, ExecMode::Exact, Device::Cpu, Some(AttnImpl::Flash), false, 64, None,
    )?
    .ok_or_else(|| Error::Internal("missing C=0 Flash estimate".into()))?;
    assert_eq!(est_c0_fl, w_c0.saturating_add(pre_c0_fl));
    let bundle_c0_fl = load_model_bundle(&entry_c0_flash, tune_c0_fl, None, false, Arc::new(|| {}), None, None, None, None)?;
    assert_eq!(bundle_c0_fl.model.attn_impl, AttnImpl::Flash);
    let loaded_c0_fl = bundle_c0_fl.memory_bytes.saturating_sub(bundle_c0_fl.model.weight_bytes() as u64);
    assert_eq!(loaded_c0_fl, pre_c0_fl, "C=0 explicit Flash header vs loaded KV parity");
    assert_eq!(paged_raw_bytes_for_ctx(&bundle_c0_fl.model, &bundle_c0_fl.kv_config, 512, 2, None), 0);
    assert!(pre_c0_ex > pre_c0_fl);

    let c0_exact_total = bundle_c0_ex.model.weight_bytes() as u64 + loaded_c0_ex;
    let c0_flash_total = bundle_c0_fl.model.weight_bytes() as u64 + loaded_c0_fl;
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_c0_ex.model, bundle_c0_ex.kv_config, 2, 512, None, None, &spill, Some(c0_flash_total)).is_err());
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_c0_ex.model, bundle_c0_ex.kv_config, 2, 512, None, None, &spill, Some(c0_exact_total)).is_ok());
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_c0_fl.model, bundle_c0_fl.kv_config, 2, 512, None, None, &spill, Some(c0_flash_total)).is_ok());
    assert!(crate::serve::paged::PagedEngineState::new(&bundle_c0_fl.model, bundle_c0_fl.kv_config, 2, 512, None, None, &spill, Some(c0_flash_total - 1)).is_err());

    // BF16-embedding GGUF with `f32_residual = true`: BOTH `C == 0` Exact and `C > 0` mixed-store
    // must resolve `act_dt = F32` (while keeping default dense KV at `BF16`) with exact header == loaded parity.
    for (tag, swa) in [("bf16_c0_f32res", 0usize), ("bf16_c64_f32res", 64usize)] {
        let p_bf = tmp.join(format!("{tag}.gguf"));
        write_l4_dense_gguf(&p_bf, 4, 4, 2, 16, 64, 32, swa, GgmlType::BF16)?;
        let mut e_bf = ModelEntryConfig::from_serve(tag, Some(p_bf.clone()), ServeConfig {
            paged_kv: true, slots: 2, ctx_size: 512, prefill_chunk: 64, no_tune_profile: true, ..Default::default()
        });
        e_bf.device = Device::Cpu;
        e_bf.exec_mode = ExecMode::Exact;
        e_bf.attn_impl = AttnImpl::Exact;
        e_bf.f32_residual = true;
        let (est_bf, tune_bf) = estimate_model_bytes(&e_bf, None)?;
        let pre_f32 = estimate_path_paged_kv_bytes_with_mode(
            &p_bf, 512, 2, &kv_c0_norm, ExecMode::Exact, Device::Cpu, Some(AttnImpl::Exact), true, 64, None,
        )?
        .ok_or_else(|| Error::Internal("missing BF16 f32_residual estimate".into()))?;
        let pre_bf16 = estimate_path_paged_kv_bytes_with_mode(
            &p_bf, 512, 2, &kv_c0_norm, ExecMode::Exact, Device::Cpu, Some(AttnImpl::Exact), false, 64, None,
        )?
        .ok_or_else(|| Error::Internal("missing BF16 native estimate".into()))?;
        assert!(pre_f32 > pre_bf16, "{tag}: f32_residual=true ({pre_f32}) must exceed f32_residual=false ({pre_bf16})");
        assert_eq!(est_bf, estimate_path_weight_bytes(&p_bf)?.saturating_add(pre_f32));
        let b_bf = load_model_bundle(&e_bf, tune_bf, None, false, Arc::new(|| {}), None, None, None, None)?;
        assert_eq!(b_bf.model.activation_dtype(), crate::Dtype::F32);
        let loaded_bf = b_bf.memory_bytes.saturating_sub(b_bf.model.weight_bytes() as u64);
        assert_eq!(loaded_bf, pre_f32, "{tag}: header vs loaded KV parity under f32_residual=true");
    }

    // O(1) guard at 1e9 layers & 1e13 overflow guard.
    let p_bad = tmp.join("llama4_1e9_bad.gguf");
    GgufWriter::new(
        std::fs::File::create(&p_bad).map_err(|e| Error::Io(e.to_string()))?,
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U64(1_000_000_000)),
            ("llama4.attention.sliding_window".into(), Value::U32(8192)),
        ],
        vec![],
    )?
    .finish()?;
    match estimate_path_paged_kv_bytes_checked(&p_bad, 512, 2, &kv_norm, false, chunk, None) {
        Err(Error::Format(m)) => assert!(m.starts_with("Llama 4 paged KV geometry: "), "got {m}"),
        other => panic!("expected Llama 4 geometry Format error at 1e9 layers, got {other:?}"),
    }

    let p_ovf = tmp.join("llama4_1e13_ovf.gguf");
    GgufWriter::new(
        std::fs::File::create(&p_ovf).map_err(|e| Error::Io(e.to_string()))?,
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U64(10_000_000_000_000)),
            ("llama4.attention.head_count".into(), Value::U32(64)),
            ("llama4.attention.head_count_kv".into(), Value::U32(64)),
            ("llama4.attention.key_length".into(), Value::U32(128)),
            ("llama4.attention.sliding_window".into(), Value::U32(u32::MAX)),
        ],
        vec![],
    )?
    .finish()?;
    match estimate_path_paged_kv_bytes_checked(&p_ovf, 512, 2, &kv_norm, false, chunk, None) {
        Err(Error::Format(m)) => assert_eq!(m, "--paged-kv: local KV memory budget overflows"),
        other => panic!("expected local KV budget overflow error, got {other:?}"),
    }
    Ok(())
}

/// 2-layer multi-block `C == 0` Exact GPU prefill & multi-slot short-append workspace proof:
/// - Verifies header == loaded workspace parity for `slots = 1` and `slots = 2` (with `slots = 2`
///   bounding additional gather planes and per-node `Tq <= 4` decode scratch) and confirms the
///   corrected Exact workspace exceeds the old 2-plane gather by > 2 MiB.
/// - Exercises matched query caps (`ctx = 512`, `prefill_chunk = 256`, 256-token append at
///   `offset = 256`) and 2-slot short-append (`Tq = 3, 4` at `offset = 256`) at 0 ULP.
///   (Exact-limit `PagedEngineState::new` budget checks and process-global `alloc::peak_bytes()`
///   assertions live under `TELEMETRY_LOCK` in `tests/alloc_counters/paged_batch_zero_leak.rs`.)
#[test]
fn llama4_c0_exact_gpu_multiblock_prefill_workspace_budget() -> Result<()> {
    use crate::gguf::{GgmlType, Gguf};
    use crate::kvcache::{KV_BLOCK_SIZE, KvCacheConfig, PagedKvPool};
    use crate::serve::paged::{estimate_path_paged_kv_bytes_with_mode, paged_raw_bytes_for_ctx};
    use crate::{AttnImpl, Device, Dtype, ExecMode};

    let tmp = crate::tmp_path::TmpPath::dir("loader-l4-c0-gpu", "case");
    let path2 = tmp.join("llama4_c0_gpu_2l.gguf");
    let (h, hkv, hd, ff, v) = (8usize, 2, 64, 64, 32);
    write_l4_dense_gguf(&path2, 2, h, hkv, hd, ff, v, 0, GgmlType::F32)?;

    let mut model2 = Gguf::open(&path2, Device::Gpu)?.load_model()?;
    model2.exec_mode = ExecMode::Exact;
    model2.attn_impl = AttnImpl::Exact;

    let ctx = 512usize; // 2 blocks of KV_BLOCK_SIZE = 256
    let chunk = 256usize;
    let kv_cfg = KvCacheConfig { store_dtype: Some(Dtype::BF16), prefill_chunk: Some(chunk), ..Default::default() };

    let header_kv_1s = estimate_path_paged_kv_bytes_with_mode(
        &path2, ctx, 1, &kv_cfg, ExecMode::Exact, Device::Gpu, Some(AttnImpl::Exact), false, chunk, None,
    )?
    .ok_or_else(|| Error::Internal("missing C=0 2-layer 1-slot estimate".into()))?;
    let pool_bytes_1s = PagedKvPool::estimate_bucketed_bytes_for_model(&model2, 2, KV_BLOCK_SIZE, &kv_cfg) as u64;
    let raw_loaded_1s = paged_raw_bytes_for_ctx(&model2, &kv_cfg, ctx, 1, None) as u64;
    assert_eq!(header_kv_1s, pool_bytes_1s + raw_loaded_1s, "2-layer C=0 1-slot header vs loaded parity");

    let header_kv_2s = estimate_path_paged_kv_bytes_with_mode(
        &path2, ctx, 2, &kv_cfg, ExecMode::Exact, Device::Gpu, Some(AttnImpl::Exact), false, chunk, None,
    )?
    .ok_or_else(|| Error::Internal("missing C=0 2-layer 2-slot estimate".into()))?;
    let pool_bytes_2s = PagedKvPool::estimate_bucketed_bytes_for_model(&model2, 4, KV_BLOCK_SIZE, &kv_cfg) as u64;
    let raw_loaded_2s = paged_raw_bytes_for_ctx(&model2, &kv_cfg, ctx, 2, None) as u64;
    assert_eq!(header_kv_2s, pool_bytes_2s + raw_loaded_2s, "2-layer C=0 2-slot header vs loaded parity");
    assert!(raw_loaded_2s > raw_loaded_1s, "2-slot workspace ({raw_loaded_2s}) must exceed 1-slot ({raw_loaded_1s})");

    let old_gather = 2 * crate::alloc::bucket(hkv * ctx * hd * Dtype::BF16.size()) as u64;
    assert!(
        raw_loaded_1s > old_gather + (2 << 20),
        "corrected Exact workspace ({raw_loaded_1s}) must exceed old 2-plane gather ({old_gather}) by > 2 MiB"
    );

    // Matched query cap (chunk = 256): prefill 256 tokens, then append 256 tokens at offset = 256 -> full 512 ctx.
    let part1: Vec<u32> = (0..chunk).map(|i| (i % v) as u32).collect();
    let part2: Vec<u32> = (chunk..ctx).map(|i| ((i * 3 + 1) % v) as u32).collect();
    let mut c_ref = model2.new_cache_with(kv_cfg)?;
    let _ = model2.forward(&part1, &mut c_ref, false)?;
    let ref_logits = model2.forward(&part2, &mut c_ref, true)?;

    let mut pool1 = PagedKvPool::for_model(&model2, 2, KV_BLOCK_SIZE, &kv_cfg)?;
    let mut seq = pool1.new_seq();
    let _ = model2.forward_batch_tokens_paged(&mut pool1, &mut [&mut seq], &[&part1], &[false])?;
    let paged_logits = model2.forward_batch_tokens_paged(&mut pool1, &mut [&mut seq], &[&part2], &[false])?;
    assert_eq!(paged_logits[0].to_bits()?, ref_logits.to_bits()?, "2-layer C=0 Exact GPU 256@256 0-ULP parity");

    // 2-slot multi-slot short-append (`Tq = 3` and `Tq = 4` at `offset = 256`) on the 2-layer GPU model.
    let s0_tail = [1u32, 5, 9];
    let s1_tail = [2u32, 6, 10, 14];
    let mut r0 = model2.new_cache_with(kv_cfg)?;
    let mut r1 = model2.new_cache_with(kv_cfg)?;
    let _ = model2.forward(&part1, &mut r0, false)?;
    let _ = model2.forward(&part1, &mut r1, false)?;
    let ref_s0 = model2.forward(&s0_tail, &mut r0, true)?;
    let ref_s1 = model2.forward(&s1_tail, &mut r1, true)?;

    let mut pool2 = PagedKvPool::for_model(&model2, 4, KV_BLOCK_SIZE, &kv_cfg)?;
    let (mut sa, mut sb) = (pool2.new_seq(), pool2.new_seq());
    let _ = model2.forward_batch_tokens_paged(&mut pool2, &mut [&mut sa, &mut sb], &[&part1, &part1], &[false, false])?;
    let outs = model2.forward_batch_tokens_paged(
        &mut pool2, &mut [&mut sa, &mut sb], &[&s0_tail, &s1_tail], &[false, false],
    )?;
    assert_eq!(outs[0].to_bits()?, ref_s0.to_bits()?, "2-slot short-append slot 0 0-ULP parity");
    assert_eq!(outs[1].to_bits()?, ref_s1.to_bits()?, "2-slot short-append slot 1 0-ULP parity");
    Ok(())
}

/// Synthetic resident-vs-streamed GPU offload ledger test pairing Llama 4 standalone paged admission
/// (`plan_llama4_paged_offload`) directly against `moe_store::gguf_load::plan_and_build_gguf_offload`:
/// - `OffloadMode::None` / generous `Auto` -> `AllResident`
/// - Tight `Auto` (`9 MiB` cap) + **effective host cap (`9 MiB`) vs user `--mem-budget-mib` (`1024 MiB`)**:
///   both admission and planner pick identical `HybridMoePool`, `resident_layers`, `total_pool_bytes`,
///   `component_pools`, and `PrefillStagingMode`
/// - Mixed **`F32`-embedding + `BF16`-expert (`f32_residual = false`)**: both count `4 B/weight`
///   dense-cast descriptors and select identical rung, resident set, pool bytes, and staging mode
/// - Ultra-tight `Auto` / tight `Moe` error propagation, `Layer` OptA vs OptB, and split-sibling errors.
#[test]
fn llama4_paged_gpu_offload_resident_vs_streamed_ledger() -> Result<()> {
    use crate::gguf::{GgmlType, Gguf, Value};
    use crate::gguf_write::GgufWriter;
    use crate::moe_store::gguf_load::plan_and_build_gguf_offload;
    use crate::moe_store::gguf_scan::scan_llama4_header_moe_meta;
    use crate::moe_store::PrefillStagingMode;
    use crate::offload::{OffloadMode, OffloadOptions, OffloadRung, OffloadWeightFormat};
    use crate::preflight::autotune::ModelByteInventory;
    use crate::serve::admission::{llama4_paged_planned_weight_bytes, plan_llama4_paged_offload};
    use crate::{Device, Dtype};

    let tmp = crate::tmp_path::TmpPath::dir("loader-l4-offload-ledger", "case");
    let p_moe = tmp.join("llama4_moe_f32.gguf");
    write_l4_moe_gguf(&p_moe, GgmlType::F32)?;

    let hdr = crate::gguf::parse_header_from_file(&p_moe)?;
    let inv = ModelByteInventory::from_path(&p_moe)?;
    let resident_total = inv.resident_weight_bytes;
    let spine = inv.spine_resident_bytes();
    assert!(resident_total > spine * 2, "MoE experts must dominate spine");

    let facts = crate::preflight::probe_cpu();
    let cache = 4u64 << 20;
    let g = Gguf::open(&p_moe, Device::Gpu)?;
    let mc = g.model_config()?;

    let assert_plan_parity = |tag: &str,
                              path: &std::path::Path,
                              h: &crate::gguf::Header,
                              g_ref: &Gguf,
                              mc_ref: &crate::gguf::ModelConfig,
                              f32_res: bool,
                              off: &OffloadOptions,
                              cap: Option<u64>,
                              want_rung: OffloadRung|
     -> Result<u64> {
        let (w_adm, adm_opt) = plan_llama4_paged_offload(path, h, Device::Gpu, f32_res, off, cache, &facts, cap)?;
        let res = plan_and_build_gguf_offload(g_ref, mc_ref, f32_res, false, off, 0, false, Some(cache), cap, None)?;
        let adm = adm_opt.ok_or_else(|| Error::Internal(format!("{tag}: missing admission offload plan")))?;
        assert_eq!(adm.rung, want_rung, "{tag}: admission rung mismatch");
        assert_eq!(res.report.rung, want_rung, "{tag}: planner rung mismatch");
        assert_eq!(adm.partition, res.plan, "{tag}: admission and planner PartitionedMoePlan must match identically");
        if let Some(ref p) = adm.partition {
            let staging = match p.prefill_mode {
                PrefillStagingMode::OptATwoGpuBanks { bank_bytes } => bank_bytes.saturating_mul(3),
                PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } => bank_bytes.saturating_mul(2),
            };
            let inv_cur = ModelByteInventory::from_path(path)?;
            let sp = inv_cur.spine_resident_bytes();
            assert_eq!(w_adm, sp + p.resident_bytes + p.total_pool_bytes.max(staging), "{tag}: weight ledger formula");
        }
        Ok(w_adm)
    };

    // 1. OffloadMode::None and generous Auto -> AllResident.
    let off_none = OffloadOptions { mode: OffloadMode::None, mem_budget_mib: Some(1024), ..Default::default() };
    assert_eq!(
        llama4_paged_planned_weight_bytes(&p_moe, &hdr, Device::Gpu, false, &off_none, cache, &facts, Some(1 << 30))?,
        resident_total
    );
    let off_auto_big = OffloadOptions { mode: OffloadMode::Auto, mem_budget_mib: Some(1024), ..Default::default() };
    let w_big = assert_plan_parity("auto-big", &p_moe, &hdr, &g, &mc, false, &off_auto_big, Some(1 << 30), OffloadRung::AllResident)?;
    assert_eq!(w_big, resident_total);

    // 2. Host cap (9 MiB) vs user --mem-budget-mib (1024 MiB): BOTH admission and planner use effective
    //    cap `9 MiB` and pick identical HybridMoePool, resident_layers, total_pool_bytes, and prefill_mode;
    //    control without `budget_override_bytes` picks AllResident under the 1024 MiB user limit.
    let tight_budget = 9u64 << 20;
    let w_host_cap = assert_plan_parity(
        "host-cap-9m-vs-user-1024m", &p_moe, &hdr, &g, &mc, false, &off_auto_big, Some(tight_budget), OffloadRung::HybridMoePool,
    )?;
    assert!(w_host_cap > spine && w_host_cap < resident_total && w_host_cap + cache <= tight_budget);
    let res_no_cap = plan_and_build_gguf_offload(&g, &mc, false, false, &off_auto_big, 0, false, Some(cache), None, None)?;
    assert_eq!(res_no_cap.report.rung, OffloadRung::AllResident, "control: without effective cap override user 1024M picks AllResident");
    let off_auto_tight = OffloadOptions { mode: OffloadMode::Auto, mem_budget_mib: Some(9), ..Default::default() };
    let res_unshared = plan_and_build_gguf_offload(&g, &mc, false, false, &off_auto_tight, 0, false, None, Some(tight_budget), None)?;
    assert_eq!(res_unshared.report.rung, OffloadRung::AllResident, "control: without shared kv_reserve planner picks AllResident");

    // 3. Mixed F32-embedding + BF16-expert (`f32_residual = false`): metadata scanner counts 4 B/weight
    //    dense-cast descriptors, and BOTH admission and planner select identical HybridMoePool, resident_layers,
    //    total_pool_bytes, and prefill_mode at 9 MiB (where raw 2 B/weight file size would falsely fit AllResident).
    let p_mixed = tmp.join("llama4_moe_f32emb_bf16exp.gguf");
    write_l4_moe_gguf(&p_mixed, GgmlType::BF16)?;
    let hdr_mix = crate::gguf::parse_header_from_file(&p_mixed)?;
    let inv_mix = ModelByteInventory::from_path(&p_mixed)?;
    let metas_mix = scan_llama4_header_moe_meta(&p_mixed, &hdr_mix, false)?;
    assert_eq!(metas_mix.len(), 4);
    assert!(
        metas_mix.iter().all(|m| m.components.iter().all(|c| c.format == OffloadWeightFormat::Dense(Dtype::F32))),
        "F32-emb + BF16-expert (f32_residual=false) must cast expert descriptors to 4 B/weight F32"
    );
    assert!(inv_mix.resident_weight_bytes + cache < tight_budget, "raw 2B/weight file size would falsely fit 9 MiB");
    let g_mix = Gguf::open(&p_mixed, Device::Gpu)?;
    let mc_mix = g_mix.model_config()?;
    let _ = assert_plan_parity(
        "mixed-f32emb-bf16exp", &p_mixed, &hdr_mix, &g_mix, &mc_mix, false, &off_auto_big, Some(tight_budget), OffloadRung::HybridMoePool,
    )?;
    // Scoped backbone filter: paged Llama 4 (`is_paged_llama4 = true`) keeps `spine_resident_bytes() > 0`,
    // whereas generic non-paged GGUF (`kv_reserve_bytes: None` -> `is_paged_llama4 = false`) preserves
    // the original `non_ple_bytes.saturating_sub(total_moe_bytes)` formula untouched.
    let paged_bb = crate::moe_store::gguf_load::compute_fixed_backbone_bytes(&g_mix, &mc_mix, &metas_mix, false, true);
    let generic_bb = crate::moe_store::gguf_load::compute_fixed_backbone_bytes(&g_mix, &mc_mix, &metas_mix, false, false);
    assert_eq!(paged_bb, inv_mix.spine_resident_bytes());
    assert!(paged_bb > 0, "paged Llama 4 backbone must preserve spine bytes");
    assert_eq!(generic_bb, 0, "non-paged generic backbone must preserve original saturating_sub(total_moe_bytes)");
    let res_nonpaged_mix = plan_and_build_gguf_offload(
        &g_mix, &mc_mix, false, false, &off_auto_big, 0, false, None, Some(tight_budget), None,
    )?;
    assert_eq!(
        res_nonpaged_mix.report.rung,
        OffloadRung::AllResident,
        "non-paged mixed GGUF keeps original generic backbone (0) + estimate_load_kv -> AllResident at 9 MiB"
    );

    // 4. Ultra-tight Auto, Moe (ok & tight error), Layer (OptA vs OptB), and missing split sibling errors.
    let off_auto_tiny = OffloadOptions { mode: OffloadMode::Auto, mem_budget_mib: Some(5), ..Default::default() };
    assert!(llama4_paged_planned_weight_bytes(&p_moe, &hdr, Device::Gpu, false, &off_auto_tiny, cache, &facts, Some(5 << 20)).is_err());
    assert!(plan_and_build_gguf_offload(&g, &mc, false, false, &off_auto_tiny, 0, false, Some(cache), Some(5 << 20), None).is_err());

    let off_moe_ok = OffloadOptions { mode: OffloadMode::Moe, pin_moe_layers: vec![0], mem_budget_mib: Some(1024), ..Default::default() };
    let w_moe = assert_plan_parity("moe-ok", &p_moe, &hdr, &g, &mc, false, &off_moe_ok, Some(1 << 30), OffloadRung::HybridMoePool)?;
    assert!(w_moe > spine);
    let off_moe_tight = OffloadOptions { mode: OffloadMode::Moe, pin_moe_layers: vec![0], mem_budget_mib: Some(5), ..Default::default() };
    assert!(llama4_paged_planned_weight_bytes(&p_moe, &hdr, Device::Gpu, false, &off_moe_tight, cache, &facts, Some(5 << 20)).is_err());
    assert!(plan_and_build_gguf_offload(&g, &mc, false, false, &off_moe_tight, 0, false, Some(cache), Some(5 << 20), None).is_err());

    let off_layer_big = OffloadOptions { mode: OffloadMode::Layer, mem_budget_mib: Some(1024), ..Default::default() };
    let w_opta = assert_plan_parity("layer-opta", &p_moe, &hdr, &g, &mc, false, &off_layer_big, Some(1 << 30), OffloadRung::SequentialLayerDoubleBuffer)?;
    let off_layer_tight = OffloadOptions { mode: OffloadMode::Layer, mem_budget_mib: Some(8), ..Default::default() };
    let w_optb = assert_plan_parity("layer-optb", &p_moe, &hdr, &g, &mc, false, &off_layer_tight, Some(8 << 20), OffloadRung::SequentialLayerDoubleBuffer)?;
    assert!(w_opta > w_optb && w_optb > spine);

    let p_split = tmp.join("llama4_broken-00001-of-00002.gguf");
    GgufWriter::new(
        std::fs::File::create(&p_split).map_err(|e| Error::Io(e.to_string()))?,
        &[
            ("general.architecture".into(), Value::String("llama4".into())),
            ("llama4.block_count".into(), Value::U32(4)),
            ("split.count".into(), Value::U32(2)),
        ],
        vec![],
    )?
    .finish()?;
    let hdr_split = crate::gguf::parse_header_from_file(&p_split)?;
    assert!(llama4_paged_planned_weight_bytes(&p_split, &hdr_split, Device::Gpu, false, &OffloadOptions::default(), cache, &facts, Some(1 << 30)).is_err());
    Ok(())
}
