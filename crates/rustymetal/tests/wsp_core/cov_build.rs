use crate::tmp_path::TmpPath;
use crate::{write_dense_bf16, write_moe_bf16};
use reference::cholesky::{NB, PackedTileCholesky};
use rustymetal::nn::LlamaModel;
use rustymetal::steer::MlpActivationKind;
use rustymetal::wsp::{
    ALGO_DENSE_MM32, CovBuildConfig, CovCacheReader, CovStreamingWriter, CovTargetMode,
    WSP_COV_STRIP_CANDIDATES, accumulate_dense_gram_strip_t2, accumulate_moe_gram_t0,
    build_cov_cache, cov_corpus_sha256, resolve_cov_layer_chunk, select_wsp_cov_strip_rows,
};
use rustymetal::{Array, Device};

fn tile_bits(g: &PackedTileCholesky) -> Vec<u64> {
    g.raw_tiles()
        .iter()
        .flat_map(|t| t.iter().map(|v| v.to_bits()))
        .collect()
}

#[test]
fn dense_gram_strip_height_0ulp_invariance_and_fallback_strings() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-cov-strip", "work");
    let model_dir = work.join("dense");
    // Ragged d_ff = 131 spans 3 tiles (64 + 64 + 3) to exercise ragged-tail padding.
    write_dense_bf16(&model_dir, 2, 16, 131, 0x1111_2222_3333_4444);

    let m_cpu = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let m_gpu = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
    let toks: Vec<u32> = (1..=20).map(|x| x as u32).collect();

    // 1. Verify `mlp_activations_at` is 0-ULP GPU == CPU.
    let taps_cpu = m_cpu.mlp_activations_at(&toks, &[0, 1], None, 2).unwrap();
    let taps_gpu = m_gpu.mlp_activations_at(&toks, &[0, 1], None, 2).unwrap();
    for (tc, tg) in taps_cpu.iter().zip(taps_gpu.iter()) {
        let (MlpActivationKind::Dense { act: ac }, MlpActivationKind::Dense { act: ag }) =
            (&tc.kind, &tg.kind)
        else {
            panic!("expected Dense tap");
        };
        assert_eq!(ac.to_bits().unwrap(), ag.to_bits().unwrap(), "mlp_activations_at 0-ULP GPU==CPU");
    }

    // 2. Strip-height invariance across {1024, 512, 256, 128, 64} on GPU and CPU.
    let MlpActivationKind::Dense { act: act_gpu } = &taps_gpu[0].kind else { unreachable!() };
    let MlpActivationKind::Dense { act: act_cpu } = &taps_cpu[0].kind else { unreachable!() };
    let mut ref_gram = PackedTileCholesky::new_zeroed(131);
    accumulate_dense_gram_strip_t2(&mut ref_gram, act_cpu, 1024, 0, "dense_mlp").unwrap();
    let ref_bits = tile_bits(&ref_gram);

    for &strip in &WSP_COV_STRIP_CANDIDATES {
        let mut g_cpu = PackedTileCholesky::new_zeroed(131);
        accumulate_dense_gram_strip_t2(&mut g_cpu, act_cpu, strip, 0, "dense_mlp").unwrap();
        assert_eq!(tile_bits(&g_cpu), ref_bits, "CPU strip={strip} 0-ULP invariance");

        let mut g_gpu = PackedTileCholesky::new_zeroed(131);
        accumulate_dense_gram_strip_t2(&mut g_gpu, act_gpu, strip, 0, "dense_mlp").unwrap();
        assert_eq!(tile_bits(&g_gpu), ref_bits, "GPU strip={strip} 0-ULP invariance");
    }

    // 3. Pinned strip fallback note & refusal string.
    let (sr, note) = select_wsp_cov_strip_rows(14_336, 10_000_000).unwrap();
    assert_eq!(sr, 128);
    assert_eq!(
        note.as_deref(),
        Some("wsp build-cov: note: reducing gram strip_rows from 1024 to 128 to fit preflight buffer budget")
    );
    let err = crate::err_msg(select_wsp_cov_strip_rows(14_336, 1024).unwrap_err());
    assert_eq!(err, "wsp build-cov: strip buffer [64, 14336] f32 exceeds device allocation limit");

    // 4. Adaptive `--layer-chunk` default and hard width refusals.
    assert_eq!(resolve_cov_layer_chunk(600 << 20, 14_336, 32, None).unwrap(), 1);
    assert_eq!(resolve_cov_layer_chunk(100 << 20, 4_096, 32, None).unwrap(), 2);
    assert!(resolve_cov_layer_chunk(600 << 20, 14_336, 32, Some(5)).is_err());
    assert!(resolve_cov_layer_chunk(3200 << 20, 28_672, 32, Some(2)).is_err());
}

#[test]
fn moe_gram_t0_determinism_sigmoid_pre_input_and_zero_fire() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 3 experts (expert 2 never fires -> stays exact +0.0 and factors with absolute lambda2).
    let (b_tok, top_k, d_ff_exp) = (4usize, 2usize, 6usize);
    let idx: Vec<u32> = vec![0, 1, 1, 0, 0, 1, 1, 0];
    let weights: Vec<f32> = vec![0.75, 0.25, 0.6, 0.4, 0.8, 0.2, 0.5, 0.5];
    let mut act = vec![0.0_f32; b_tok * top_k * d_ff_exp];
    for (i, x) in act.iter_mut().enumerate() {
        *x = ((i as f32) * 0.13 - 1.7).sin();
    }

    // Case A: sigmoid_pre_input == false -> weighted by f64::from(w).
    let mut g_std = vec![
        PackedTileCholesky::new_zeroed(d_ff_exp),
        PackedTileCholesky::new_zeroed(d_ff_exp),
        PackedTileCholesky::new_zeroed(d_ff_exp),
    ];
    accumulate_moe_gram_t0(&mut g_std, &idx, &weights, &act, b_tok, top_k, d_ff_exp, false, 0)
        .unwrap();

    // Direct T0 oracle in token-then-slot order.
    let mut oracle_e0 = vec![0.0_f64; d_ff_exp * d_ff_exp];
    for t in 0..b_tok {
        for s in 0..top_k {
            let flat = t * top_k + s;
            if idx[flat] == 0 {
                let r = f64::from(weights[flat]);
                let row = &act[flat * d_ff_exp..(flat + 1) * d_ff_exp];
                for i in 0..d_ff_exp {
                    for j in 0..=i {
                        let prod = f64::from(row[i]) * f64::from(row[j]);
                        oracle_e0[i * d_ff_exp + j] += r * prod;
                    }
                }
            }
        }
    }
    let tile0 = g_std[0].tile(0, 0);
    for i in 0..d_ff_exp {
        for j in 0..=i {
            assert_eq!(tile0[i * NB + j].to_bits(), oracle_e0[i * d_ff_exp + j].to_bits());
        }
    }

    // Zero-fire expert 2 stays +0.0 (all bits 0u64) and factors cleanly with lambda2 I.
    assert!(tile_bits(&g_std[2]).iter().all(|&b| b == 0u64));
    let mut g_z = g_std[2].clone();
    for i in 0..d_ff_exp {
        g_z.tile_mut(0, 0)[i * NB + i] += 0.01;
    }
    g_z.factorize_t0(1, reference::ops::sqrt_f64).unwrap();

    // Case B: sigmoid_pre_input == true -> r_eff = 1.0 (NO double-weighting by router weight).
    let mut g_sig = vec![
        PackedTileCholesky::new_zeroed(d_ff_exp),
        PackedTileCholesky::new_zeroed(d_ff_exp),
        PackedTileCholesky::new_zeroed(d_ff_exp),
    ];
    accumulate_moe_gram_t0(&mut g_sig, &idx, &weights, &act, b_tok, top_k, d_ff_exp, true, 0)
        .unwrap();
    let mut oracle_sig0 = vec![0.0_f64; d_ff_exp * d_ff_exp];
    for t in 0..b_tok {
        for s in 0..top_k {
            let flat = t * top_k + s;
            if idx[flat] == 0 {
                let row = &act[flat * d_ff_exp..(flat + 1) * d_ff_exp];
                for i in 0..d_ff_exp {
                    for j in 0..=i {
                        let prod = f64::from(row[i]) * f64::from(row[j]);
                        oracle_sig0[i * d_ff_exp + j] += 1.0_f64 * prod;
                    }
                }
            }
        }
    }
    let tile_sig0 = g_sig[0].tile(0, 0);
    for i in 0..d_ff_exp {
        for j in 0..=i {
            assert_eq!(tile_sig0[i * NB + j].to_bits(), oracle_sig0[i * d_ff_exp + j].to_bits());
        }
    }
    assert_ne!(tile_bits(&g_sig[0]), tile_bits(&g_std[0]));

    // Case C: non-finite activation MUST abort even when router weight is 0.0.
    let mut g_nf = vec![PackedTileCholesky::new_zeroed(d_ff_exp)];
    let mut act_nf = vec![0.5_f32; d_ff_exp];
    act_nf[2] = f32::NAN;
    let nf_err = crate::err_msg(
        accumulate_moe_gram_t0(&mut g_nf, &[0], &[0.0_f32], &act_nf, 1, 1, d_ff_exp, false, 3)
            .unwrap_err(),
    );
    assert_eq!(
        nf_err,
        "wsp build-cov: non-finite value (NaN) in moe_expert_act at layer 3 target moe_down; aborting without writing cache"
    );
}

#[test]
fn cov_binary_roundtrip_corruption_key_mismatch_and_nonfinite_abort() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-cov-io", "work");
    let model_dir = work.join("moe");
    write_moe_bf16(&model_dir, 2, 16, 12, 4, 2, 0xaaaa_bbbb_cccc_dddd);
    let model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let toks: Vec<u32> = (1..=16).map(|x| x as u32).collect();
    let cov_path = work.join("cache.cov");

    let cfg = CovBuildConfig {
        target_mode: CovTargetMode::Moe,
        layers: Some(vec![0, 1]),
        layer_chunk: Some(1),
        ctx: 8,
        max_tokens: None,
        strip_budget_override: None,
        skip_preflight: true,
    };
    let rep = build_cov_cache(&model, &toks, Some(&model_dir), &cov_path, &[], &cfg).unwrap();
    assert_eq!(rep.header.entries.len(), 8); // 2 layers * 4 experts

    // TOC-only open + verify w0 & corpus + load single entry.
    let reader = CovCacheReader::open(&cov_path).unwrap();
    let w0 = &model.w0_identity().unwrap().w0_sha256;
    reader.verify_w0_sha256(w0).unwrap();
    reader.verify_corpus_sha256(&cov_corpus_sha256(&toks, 8, None)).unwrap();
    let g_loaded = reader.load_entry(0, "moe_down", Some(0), 12).unwrap();
    assert_eq!(g_loaded.dim(), 12);

    // Key mismatch pinned refusal string.
    let km_err = crate::err_msg(reader.verify_w0_sha256(&"0".repeat(64)).unwrap_err());
    assert_eq!(
        km_err,
        format!("WSP cov cache {}: key mismatch (w0_sha256, corpus_sha256, or layer/target)", cov_path.display())
    );
    let miss_err = reader.load_entry(99, "moe_down", Some(0), 12).unwrap_err().to_string();
    assert!(miss_err.contains("key mismatch (w0_sha256, corpus_sha256, or layer/target)"));

    // Corruption checks: bad magic, hdr_sha256, entry_sha256, non-zero padding, negative diag.
    let orig_bytes = std::fs::read(&cov_path).unwrap();

    let bad_magic = work.join("bad_magic.cov");
    let mut b = orig_bytes.clone();
    b[0] = b'X';
    std::fs::write(&bad_magic, &b).unwrap();
    let e = CovCacheReader::open(&bad_magic).err().unwrap().to_string();
    assert!(e.contains("integrity check failed (bad magic)"), "got: {e}");

    let bad_hdr = work.join("bad_hdr.cov");
    let mut b = orig_bytes.clone();
    b[60] ^= 0x01;
    std::fs::write(&bad_hdr, &b).unwrap();
    let e = CovCacheReader::open(&bad_hdr).err().unwrap().to_string();
    assert!(e.contains("integrity check failed (hdr_sha256 mismatch)"), "got: {e}");

    let bad_entry = work.join("bad_entry.cov");
    let mut b = orig_bytes.clone();
    let last = b.len() - 1;
    b[last] ^= 0xff;
    std::fs::write(&bad_entry, &b).unwrap();
    let r = CovCacheReader::open(&bad_entry).unwrap();
    let e = r.load_entry(1, "moe_down", Some(3), 12).unwrap_err().to_string();
    assert!(e.contains("integrity check failed (entry_sha256 mismatch)"), "got: {e}");

    // Non-zero upper/padding bits (with valid entry_sha256) must fail closed!
    let pad_path = work.join("bad_pad.cov");
    let mut g_pad = PackedTileCholesky::new_zeroed(4);
    g_pad.tile_mut(0, 0)[0] = 1.0;
    g_pad.tile_mut(0, 0)[1] = 1.0; // upper-tri slot (r=0, c=1) MUST be 0u64!
    let mut w_pad = CovStreamingWriter::new(&pad_path, &[]).unwrap();
    w_pad.push_entry(0, "dense_mlp", None, ALGO_DENSE_MM32, &g_pad).unwrap();
    w_pad.finish(&pad_path, w0, &"a".repeat(64), 4, &[]).unwrap();
    let r_pad = CovCacheReader::open(&pad_path).unwrap();
    let e = r_pad.load_entry(0, "dense_mlp", None, 4).unwrap_err().to_string();
    assert!(e.contains("integrity check failed (non-zero upper/padding bits)"), "got: {e}");

    // Negative diagonal (with valid entry_sha256) must fail closed!
    let neg_path = work.join("bad_neg.cov");
    let mut g_neg = PackedTileCholesky::new_zeroed(4);
    g_neg.tile_mut(0, 0)[0] = 2.0;
    g_neg.tile_mut(0, 0)[NB + 1] = -0.5;
    let mut w_neg = CovStreamingWriter::new(&neg_path, &[]).unwrap();
    w_neg.push_entry(0, "dense_mlp", None, ALGO_DENSE_MM32, &g_neg).unwrap();
    w_neg.finish(&neg_path, w0, &"a".repeat(64), 4, &[]).unwrap();
    let r_neg = CovCacheReader::open(&neg_path).unwrap();
    let e = r_neg.load_entry(0, "dense_mlp", None, 4).unwrap_err().to_string();
    assert!(e.contains("integrity check failed (negative diagonal entry)"), "got: {e}");

    // Non-finite activation aborts with pinned string without touching existing `.cov`.
    let nan_act = Array::from_slice(&[1.0_f32, f32::NAN, 2.0, 3.0], &[1, 4], Device::Cpu).unwrap();
    let mut g_nan = PackedTileCholesky::new_zeroed(4);
    let e = accumulate_dense_gram_strip_t2(&mut g_nan, &nan_act, 64, 0, "dense_mlp")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("wsp build-cov: non-finite value")
            && e.contains("at layer 0 target dense_mlp; aborting without writing cache"),
        "got: {e}"
    );
    assert_eq!(std::fs::read(&cov_path).unwrap(), orig_bytes);
}
