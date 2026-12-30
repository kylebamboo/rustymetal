use super::*;
use crate::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::kvcache::{PagedKvPool, PagedPoolGeometry};
use crate::serve::paged::{
    estimate_path_paged_kv_bytes_checked, paged_raw_bytes_for_ctx, paged_slot_geometry,
};
use crate::Device;

fn write_tiny_muse_gguf_with(path: &Path, w_ty: GgmlType, is_swa: Vec<bool>, win: usize) -> Result<()> {
    let (d, im, h, hkv, hd, vocab) = (32usize, 64, 4, 2, 16, 64);
    let layers = is_swa.len();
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
        (k("attention.sliding_window"), Value::U32(win as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa))),
        (k("vocab_size"), Value::U32(vocab as u32)),
    ];
    let (mut specs, mut blobs) = (Vec::new(), Vec::new());
    let mut add = |name: String, ty: GgmlType, dims: &[usize]| {
        let n: usize = dims.iter().product();
        let bpe = if ty == GgmlType::F32 { 4 } else { 2 };
        blobs.push(vec![0u8; n * bpe]);
        specs.push(TensorSpec { name, ty, dims: dims.to_vec() });
    };
    add("token_embd.weight".into(), w_ty, &[d, vocab]);
    add("output_norm.weight".into(), GgmlType::F32, &[d]);
    add("output.weight".into(), w_ty, &[d, vocab]);
    for i in 0..layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), GgmlType::F32, &[d]);
        add(p("attn_q.weight"), w_ty, &[d, h * hd]);
        add(p("attn_k.weight"), w_ty, &[d, hkv * hd]);
        add(p("attn_v.weight"), w_ty, &[d, hkv * hd]);
        add(p("attn_output.weight"), w_ty, &[h * hd, d]);
        add(p("attn_q_norm.weight"), GgmlType::F32, &[hd]);
        add(p("attn_k_norm.weight"), GgmlType::F32, &[hd]);
        add(p("attn_gate.weight"), w_ty, &[d, h * hd]);
        add(p("post_attention_norm.weight"), GgmlType::F32, &[d]);
        add(p("ffn_norm.weight"), GgmlType::F32, &[d]);
        add(p("ffn_gate.weight"), w_ty, &[d, im]);
        add(p("ffn_up.weight"), w_ty, &[d, im]);
        add(p("ffn_down.weight"), w_ty, &[im, d]);
        add(p("post_ffw_norm.weight"), GgmlType::F32, &[d]);
    }
    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

#[test]
fn muse_header_vs_loaded_budget_parity_o1_guard_and_errors() -> Result<()> {
    for (tag, w_ty, f32_res, store_dt) in [
        ("bf16", GgmlType::BF16, false, None),
        ("f32", GgmlType::F32, false, None),
        ("f32res-bf16store", GgmlType::BF16, true, Some(Dtype::BF16)),
        ("f32-f16store", GgmlType::F32, false, Some(Dtype::F16)),
    ] {
        let path = crate::tmp_path::TmpPath::new("rmx-muse-est", &format!("{tag}.gguf"));
        write_tiny_muse_gguf_with(&path, w_ty, vec![true, true, true, false], 4)?;
        let model = Gguf::open(&path, Device::Cpu)?
            .load_model_with(GgufLoadOptions { f32_residual: f32_res, skip_mtp: true })?;
        let (ctx, slots, chunk, radix_cap) = (512usize, 2usize, 64usize, Some(4usize));
        let kv = KvCacheConfig { store_dtype: store_dt, prefill_chunk: Some(chunk), ..Default::default() };
        let (per_slot, blk_sz) = paged_slot_geometry(ctx, kv.quant);
        let want = (PagedKvPool::estimate_bucketed_bytes_for_model(&model, slots * per_slot, blk_sz, &kv) as u64)
            .saturating_add(paged_raw_bytes_for_ctx(&model, &kv, ctx, slots, radix_cap) as u64);
        let got = if f32_res {
            estimate_path_paged_kv_bytes_muse_checked(
                &path, ctx, slots, &kv, true, ExecMode::Exact, None, chunk, radix_cap,
            )?
            .unwrap()
        } else {
            estimate_path_paged_kv_bytes_checked(&path, ctx, slots, &kv, false, chunk, radix_cap)?.unwrap()
        };
        assert_eq!(got, want, "{tag}: header estimate != loaded estimate");
        assert!(PagedPoolGeometry::swa_slot_bytes(&model, &kv) > 0);
    }

    // O(1) guard at 1_000_000_000 layers (both scalar period and omitted pattern).
    let kv = KvCacheConfig { prefill_chunk: Some(512), ..Default::default() };
    for (tag, include_pat) in [("scalar", true), ("omitted", false)] {
        let p_huge = crate::tmp_path::TmpPath::new("rmx-muse-1e9", &format!("{tag}.gguf"));
        let mut md = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U64(1_000_000_000)),
            ("muse-glimmer.embedding_length".into(), Value::U32(256)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(2)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
        ];
        if include_pat {
            md.push(("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)));
        }
        let mut w = GgufWriter::new(
            std::fs::File::create(&p_huge).map_err(|e| Error::Io(e.to_string()))?,
            &md,
            vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4, 4] }],
        )?;
        w.write_tensor(&[0u8; 4 * 4 * 2])?;
        w.finish()?;
        let est = estimate_path_paged_kv_bytes_checked(&p_huge, 512, 2, &kv, false, 512, None)?;
        assert!(est.is_some_and(|b| b > 0), "1e9 layers ({tag}) must stay O(1)");
    }

    // Checked arithmetic overflow -> pinned string.
    let p_ov = crate::tmp_path::TmpPath::new("rmx-muse-ov", "ov.gguf");
    let md_ov = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U64(u64::MAX / 4)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(8)),
        ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
        ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
    ];
    GgufWriter::new(std::fs::File::create(&p_ov).map_err(|e| Error::Io(e.to_string()))?, &md_ov, vec![])?.finish()?;
    let err = estimate_path_paged_kv_bytes_checked(&p_ov, 512, 2, &kv, false, 512, None).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "--paged-kv: local KV memory budget overflows"),
        "unexpected overflow err: {err:?}"
    );

    // Malformed header (truncated sliding_window_pattern) -> Error::Format("Muse-Glimmer paged KV geometry: ...")
    let p_bad = crate::tmp_path::TmpPath::new("rmx-muse-bad", "bad.gguf");
    let md_bad = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ("muse-glimmer.attention.sliding_window_pattern".into(), Value::Array(ArrayValue::Bool(vec![true, false]))),
    ];
    GgufWriter::new(std::fs::File::create(&p_bad).map_err(|e| Error::Io(e.to_string()))?, &md_bad, vec![])?.finish()?;
    let err = estimate_path_paged_kv_bytes_checked(&p_bad, 512, 2, &kv, false, 512, None).unwrap_err();
    assert!(
        matches!(err, Error::Format(ref m) if m.starts_with("Muse-Glimmer paged KV geometry: ")),
        "unexpected malformed err: {err:?}"
    );

    // Muse-30B/1.5 budget projection sanity: 52L (39 SWA / 13 global), Hkv=2, D=128, W=2048, BF16.
    // 3.25 MiB/blk global pool, 97.5 MiB/slot SWA at chunk=512, 156 MiB/slot SWA at chunk=2048.
    let p30 = crate::tmp_path::TmpPath::new("rmx-muse-30b", "hdr.gguf");
    let md30 = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U32(52)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(32)),
        ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(128)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(2048)),
        ("muse-glimmer.attention.sliding_window_pattern".into(), Value::U32(4)),
    ];
    let mut w30 = GgufWriter::new(
        std::fs::File::create(&p30).map_err(|e| Error::Io(e.to_string()))?,
        &md30,
        vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4, 4] }],
    )?;
    w30.write_tensor(&[0u8; 4 * 4 * 2])?;
    w30.finish()?;
    let swa_512 = crate::kvcache::pool::swa_ring_layer_bytes(39, 2, crate::kvcache::paged_swa_ring_rows(2048, Some(512)), 128, Dtype::BF16);
    let swa_2048 = crate::kvcache::pool::swa_ring_layer_bytes(39, 2, crate::kvcache::paged_swa_ring_rows(2048, Some(2048)), 128, Dtype::BF16);
    assert_eq!(swa_512, 39 * 2_621_440); // 97.5 MiB
    assert_eq!(swa_2048, 39 * 4_194_304); // 156 MiB
    let glo_1blk = PagedKvPool::estimate_bucketed_bytes(13, 1, 2, KV_BLOCK_SIZE, 128, Dtype::BF16, None, false);
    assert!(glo_1blk >= 13 * 262_144, "global 1-block pool must charge >= 3.25 MiB (got {glo_1blk})");
    assert!(estimate_path_paged_kv_bytes_checked(&p30, 256, 1, &kv, false, 512, Some(0))?.unwrap() > (glo_1blk + swa_512) as u64);

    // Exact SWA worst 256-aligned gather (`W=4, chunk=60` -> `ring=64`, `gather_tk=318 > 64`)
    // charges staging/scratch for `gather_tk`, strictly exceeding physical-ring-only sizing.
    let local_wide = muse_paged_local_bytes_checked(3, 4, 2, 16, 4, Some(60), Dtype::F32, Dtype::F32, 1, 0)?;
    let ring_only_persistent = crate::kvcache::pool::swa_ring_layer_bytes(3, 2, 64, 16, Dtype::F32);
    let ring_only_staging = crate::kvcache::pool::swa_ring_layer_bytes(1, 2, 64, 16, Dtype::F32);
    let ring_only_scratch = crate::eval::attention_scratch_bound(4, 60, 64, 4, usize::MAX);
    assert!(
        local_wide > ring_only_persistent + ring_only_staging + ring_only_scratch,
        "gather_tk=318 staging/scratch ({local_wide}) must exceed physical ring=64 bound"
    );

    // Unified geometry checks: non-dividing `head_count_kv` & non-divisible `embedding_length`.
    for (name, md_bad_geom) in [
        ("hkv_nodiv.gguf", vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.head_count_kv".into(), Value::U32(3)),
            ("muse-glimmer.attention.key_length".into(), Value::U32(16)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ]),
        ("emb_nodiv.gguf", vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            ("muse-glimmer.block_count".into(), Value::U32(4)),
            ("muse-glimmer.embedding_length".into(), Value::U32(30)),
            ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
            ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
        ]),
    ] {
        let pb = crate::tmp_path::TmpPath::new("rmx-muse-badgeom", name);
        GgufWriter::new(std::fs::File::create(&pb).map_err(|e| Error::Io(e.to_string()))?, &md_bad_geom, vec![])?.finish()?;
        let err = validate_path_paged_kv_muse(&pb, &super::super::ServeConfig { paged_kv: true, ..Default::default() }).unwrap_err();
        assert!(matches!(err, Error::Format(ref m) if m.starts_with("Muse-Glimmer paged KV geometry: ")), "{name}: {err:?}");
    }

    // Header-decidable explicit `--attn flash` (> 512) vs auto fallback, and `--kv-dtype f32` on BF16.
    let p_wide = crate::tmp_path::TmpPath::new("rmx-muse-wide", "d576.gguf");
    let md_wide = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        ("muse-glimmer.block_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.head_count".into(), Value::U32(4)),
        ("muse-glimmer.attention.head_count_kv".into(), Value::U32(2)),
        ("muse-glimmer.attention.key_length".into(), Value::U32(576)),
        ("muse-glimmer.attention.sliding_window".into(), Value::U32(4)),
    ];
    GgufWriter::new(std::fs::File::create(&p_wide).map_err(|e| Error::Io(e.to_string()))?, &md_wide, vec![])?.finish()?;
    let srv_paged = super::super::ServeConfig { paged_kv: true, ..Default::default() };
    validate_path_paged_kv_muse_with(&p_wide, &srv_paged, None, false)?;
    let err = validate_path_paged_kv_muse_with(&p_wide, &srv_paged, Some(AttnImpl::Flash), false).unwrap_err();
    assert_eq!(err, Error::Unsupported("paged_kv: --attn flash requires head_dim <= 512 (got 576)".into()));

    let mut srv_f32_kv = super::super::ServeConfig { paged_kv: true, ..Default::default() };
    srv_f32_kv.kv_config.store_dtype = Some(Dtype::F32);
    let err = validate_path_paged_kv_muse_with(&p30, &srv_f32_kv, None, false).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m.contains("KV store dtype F32 under BF16 activations")), "{err:?}");
    validate_path_paged_kv_muse_with(&p30, &srv_f32_kv, None, true)?;
    Ok(())
}

#[test]
fn muse_all_global_exact_workspace_parity_and_fast_flash_zero_overhead() -> Result<()> {
    // Zero-layer / zero-slot fast-outs and checked overflow.
    assert_eq!(
        muse_paged_exact_global_workspace_bytes_checked(0, 4, 2, 128, 32_768, Some(512), Dtype::F32, Dtype::F32, 1)?,
        0
    );
    assert_eq!(
        muse_paged_exact_global_workspace_bytes_checked(2, 4, 2, 128, 32_768, Some(512), Dtype::F32, Dtype::F32, 0)?,
        0
    );
    let ov_err = muse_paged_exact_global_workspace_bytes_checked(
        1, 4, 2, 128, usize::MAX, Some(512), Dtype::F32, Dtype::F32, 1,
    )
    .unwrap_err();
    assert_eq!(ov_err, Error::InvalidArgument(ERR_LOCAL_KV_BUDGET_OVERFLOW.into()));

    // Scale sanity: 32,768 keys, Hkv=2, D=128, F32 -> gathered K/V store staging alone >= 64 MiB.
    let ws_32k = muse_paged_exact_global_workspace_bytes_checked(
        1, 4, 2, 128, 32_768, Some(512), Dtype::F32, Dtype::F32, 1,
    )?;
    assert!(ws_32k > 64 * 1024 * 1024, "32k Exact global workspace must exceed 64 MiB (got {ws_32k})");

    // Mixed store_dt != act_dt adds cast staging beyond same-dtype store.
    let ws_same_bf16 = muse_paged_exact_global_workspace_bytes_checked(
        2, 4, 2, 16, 700, Some(64), Dtype::BF16, Dtype::BF16, 2,
    )?;
    let ws_mixed_bf16_f32 = muse_paged_exact_global_workspace_bytes_checked(
        2, 4, 2, 16, 700, Some(64), Dtype::BF16, Dtype::F32, 2,
    )?;
    assert!(ws_mixed_bf16_f32 > ws_same_bf16, "mixed store_dt != act_dt must reserve cast staging");

    // All-global (`n_swa == 0`) header == loaded parity at non-block-aligned `ctx = 700` across
    // same-dtype and mixed store/activation dtypes, verifying Fast & Flash incur 0 Exact-global charge.
    for (tag, w_ty, f32_res, store_dt) in [
        ("allglo-f32", GgmlType::F32, false, None),
        ("allglo-f32res-bf16store", GgmlType::BF16, true, Some(Dtype::BF16)),
        ("allglo-f32-f16store", GgmlType::F32, false, Some(Dtype::F16)),
    ] {
        let path = crate::tmp_path::TmpPath::new("rmx-muse-allglo", &format!("{tag}.gguf"));
        write_tiny_muse_gguf_with(&path, w_ty, vec![false, false], 0)?;
        let mut model = Gguf::open(&path, Device::Cpu)?
            .load_model_with(GgufLoadOptions { f32_residual: f32_res, skip_mtp: true })?;
        let (ctx, slots, chunk, radix_cap) = (700usize, 2usize, 64usize, Some(4usize));
        let kv = KvCacheConfig { store_dtype: store_dt, prefill_chunk: Some(chunk), ..Default::default() };
        let (per_slot, blk_sz) = paged_slot_geometry(ctx, kv.quant);
        let pool_bytes = PagedKvPool::estimate_bucketed_bytes_for_model(&model, slots * per_slot, blk_sz, &kv) as u64;

        // 1. ExecMode::Exact && AttnImpl::Exact -> reserves Exact global workspace (header == loaded).
        model.exec_mode = ExecMode::Exact;
        model.attn_impl = AttnImpl::Exact;
        let raw_exact = paged_raw_bytes_for_ctx(&model, &kv, ctx, slots, radix_cap) as u64;
        assert!(raw_exact > 0, "{tag}: Exact+Exact all-global must reserve workspace");
        let want_exact = pool_bytes + raw_exact;
        for explicit_attn in [None, Some(AttnImpl::Exact)] {
            let hdr_exact = estimate_path_paged_kv_bytes_muse_checked(
                &path, ctx, slots, &kv, f32_res, ExecMode::Exact, explicit_attn, chunk, radix_cap,
            )?
            .unwrap();
            assert_eq!(hdr_exact, want_exact, "{tag} Exact/{explicit_attn:?}: header != loaded");
        }
        if !f32_res {
            let hdr_checked = estimate_path_paged_kv_bytes_checked(
                &path, ctx, slots, &kv, false, chunk, radix_cap,
            )?
            .unwrap();
            assert_eq!(hdr_checked, want_exact, "{tag}: generic exact header != loaded");
        }

        // 2. ExecMode::Exact && AttnImpl::Flash -> zero Exact-global charge (header == loaded == pool_bytes).
        model.attn_impl = AttnImpl::Flash;
        assert_eq!(paged_raw_bytes_for_ctx(&model, &kv, ctx, slots, radix_cap), 0, "{tag}: Exact+Flash must charge 0");
        let hdr_exact_flash = estimate_path_paged_kv_bytes_muse_checked(
            &path, ctx, slots, &kv, f32_res, ExecMode::Exact, Some(AttnImpl::Flash), chunk, radix_cap,
        )?
        .unwrap();
        assert_eq!(hdr_exact_flash, pool_bytes, "{tag}: Exact+Flash header must equal pool_bytes only");

        // 3. ExecMode::Fast (Flash or Exact) -> zero Exact-global charge (header == loaded == pool_bytes).
        model.exec_mode = ExecMode::Fast;
        for attn in [AttnImpl::Flash, AttnImpl::Exact] {
            model.attn_impl = attn;
            assert_eq!(paged_raw_bytes_for_ctx(&model, &kv, ctx, slots, radix_cap), 0, "{tag}: Fast/{attn:?} must charge 0");
            let hdr_fast = estimate_path_paged_kv_bytes_muse_checked(
                &path, ctx, slots, &kv, f32_res, ExecMode::Fast, Some(attn), chunk, radix_cap,
            )?
            .unwrap();
            assert_eq!(hdr_fast, pool_bytes, "{tag}: Fast/{attn:?} header must equal pool_bytes only");
        }
        if !f32_res {
            let hdr_fast_generic = estimate_path_paged_kv_bytes_checked(
                &path, ctx, slots, &kv, true, chunk, radix_cap,
            )?
            .unwrap();
            assert_eq!(hdr_fast_generic, pool_bytes, "{tag}: generic fast_gpu header must equal pool_bytes only");
        }
    }
    Ok(())
}
