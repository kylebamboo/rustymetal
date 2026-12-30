//! Edge-case FP regression tests for Slice 1 (`paged-kv-muse-glimmer-dense`):
//! - Masked future `NaN`/`+Inf` in `V` on all-global Muse Exact multi-row prefill (CPU & GPU `0-ULP`)
//! - Exact SWA logical gather wider than physical ring (`W=4, chunk=60, offset=251, Tq=60 -> Tk=311 > 64`)
//! - Special values (`-0.0`, positive & negative subnormals) across CPU/GPU `Exact` & `Flash`
//! - BF16 separate F32 sigmoid cast discriminator (`bf16(o * bf16(sigmoid_f32(g))) != bf16(o * sigmoid_f32(g))`).

use super::paged_muse::{MuseFixtureOpts, assert_muse_planes_0ulp, encode_bytes, write_muse_fixture};
use super::{ALLOC_GATE, TmpPath, det_vec};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, PagedKvPool, paged_swa_ring_rows};
use rustymetal::lora::{LoraAdapter, LoraConfig, Targets};
use rustymetal::nn::Mixer;
use rustymetal::{Array, AttnImpl, BinaryOp, Device, Dtype, Error, Result};
use std::path::Path;

/// Write an all-global 1-layer Muse fixture whose `token 0` produces finite `Q/K/V` and `token 1`
/// produces finite `Q/K` with `V_base[1] = +Inf` (so combining with a `-Inf` `v_proj` LoRA yields
/// genuine `NaN` in `V[1]` while keeping `Q`, `K`, and `V[0]` finite despite FMA exact products).
fn write_all_global_nonfinite_v_muse(path: &Path) -> Result<()> {
    let (d, im, h, hkv, hd, vocab) = (32usize, 64, 4, 2, 16, 16);
    let k = |s: &str| format!("muse-glimmer.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("muse-glimmer".into())),
        (k("block_count"), Value::U32(1)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(500_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.sliding_window"), Value::U32(0)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![false]))),
        (k("vocab_size"), Value::U32(vocab as u32)),
    ];
    let (mut specs, mut blobs): (Vec<TensorSpec>, Vec<Vec<u8>>) = (Vec::new(), Vec::new());
    let mut add_vals = |name: String, dims: Vec<usize>, vals: Vec<f32>| {
        blobs.push(encode_bytes(&vals, GgmlType::F32));
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
    };
    // token_embd layout is [d, vocab] in GGUF (vocab rows of length d).
    let mut emb = vec![0.0f32; vocab * d];
    emb[0] = 1.0; // token 0: only col 0 non-zero
    emb[d + 1] = 1.0; // token 1: cols 1 & 2 non-zero, col 0 == 0.0
    emb[d + 2] = 1.0;
    for t in 2..vocab {
        emb[t * d] = 0.5 + 0.1 * t as f32;
    }
    add_vals("token_embd.weight".into(), vec![d, vocab], emb);
    add_vals("output_norm.weight".into(), vec![d], vec![1.0; d]);
    add_vals("output.weight".into(), vec![d, vocab], det_vec(101, d * vocab, 0.25));

    // attn_v layout is [d, hkv * hd] in GGUF (hkv*hd rows of length d).
    // Col 0 finite -> V[tok 0] finite; cols 1 & 2 = +3e38 -> V_base[tok 1] = +Inf.
    let mut wv = vec![0.0f32; hkv * hd * d];
    for r in 0..(hkv * hd) {
        wv[r * d] = 0.5;
        wv[r * d + 1] = 3.0e38;
        wv[r * d + 2] = 3.0e38;
    }
    add_vals("blk.0.attn_norm.weight".into(), vec![d], vec![1.0; d]);
    add_vals("blk.0.attn_q.weight".into(), vec![d, h * hd], det_vec(102, h * hd * d, 0.2));
    add_vals("blk.0.attn_k.weight".into(), vec![d, hkv * hd], det_vec(103, hkv * hd * d, 0.2));
    add_vals("blk.0.attn_v.weight".into(), vec![d, hkv * hd], wv);
    add_vals("blk.0.attn_output.weight".into(), vec![h * hd, d], det_vec(104, d * h * hd, 0.2));
    add_vals("blk.0.attn_q_norm.weight".into(), vec![hd], vec![1.0; hd]);
    add_vals("blk.0.attn_k_norm.weight".into(), vec![hd], vec![1.0; hd]);
    add_vals("blk.0.attn_gate.weight".into(), vec![d, h * hd], det_vec(105, h * hd * d, 0.2));
    add_vals("blk.0.post_attention_norm.weight".into(), vec![d], vec![1.0; d]);
    add_vals("blk.0.ffn_norm.weight".into(), vec![d], vec![1.0; d]);
    add_vals("blk.0.ffn_gate.weight".into(), vec![d, im], det_vec(106, im * d, 0.2));
    add_vals("blk.0.ffn_up.weight".into(), vec![d, im], det_vec(107, im * d, 0.2));
    add_vals("blk.0.ffn_down.weight".into(), vec![im, d], det_vec(108, d * im, 0.2));
    add_vals("blk.0.post_ffw_norm.weight".into(), vec![d], vec![1.0; d]);

    let mut w = GgufWriter::new(std::fs::File::create(path).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
    for b in &blobs {
        w.write_tensor(b)?;
    }
    w.finish()?;
    Ok(())
}

/// Regression for Exact global NoPE multi-row prefill with masked future `NaN`/`+Inf` in `V`:
/// Exact paged must match contiguous Exact at `0-ULP` (`to_bits()`) on CPU & GPU (propagating
/// masked future non-finites to row 0), while Flash stays finite and matches contiguous Flash `0-ULP`.
#[test]
fn muse_paged_exact_global_masked_future_nonfinite_0ulp() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), prefill_chunk: Some(64), ..Default::default() };

    let path = TmpPath::new("rmx-paged-muse-nonfin", "inf.gguf");
    write_all_global_nonfinite_v_muse(&path)?;
    for (tag, make_nan) in [("inf", false), ("nan", true)] {
        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?.load_model()?;
                model.attn_impl = attn;
                if make_nan {
                    // Add a rank-1 `v_proj` LoRA emitting `-Inf` on token 1 (0 on token 0/2) so
                    // `V_base (+Inf) + V_lora (-Inf) = NaN` in `V[1]` while `Q/K/V[0]` stay finite.
                    let lcfg = LoraConfig {
                        r: 1,
                        alpha: 1.0,
                        target_modules: Targets::Modules(vec!["v_proj".into()]),
                        ..LoraConfig::default()
                    };
                    let mut ad = LoraAdapter::new(&model, lcfg)?;
                    let mut a_vals = vec![0.0f32; model.config.hidden_size];
                    a_vals[1] = 1.0;
                    let b_vals = vec![-3.0e38f32; model.config.num_kv_heads * model.config.head_dim];
                    let params = vec![
                        Array::from_slice(&a_vals, ad.params()[0].shape(), dev)?,
                        Array::from_slice(&b_vals, ad.params()[1].shape(), dev)?,
                    ];
                    ad.set_params(params)?;
                    model.adapter = Some(ad);
                }
                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;

                // 1. Offset 0, 2-row prefill `[0, 1]` where V[1] is +Inf/NaN and masked for query row 0.
                let (mut s0, mut c0) = (pool.new_seq(), model.new_cache_with(cfg)?);
                let p0 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[0, 1]], &[true])?;
                let q0 = model.forward(&[0, 1], &mut c0, false)?;
                let p0_bits = p0[0].to_bits()?;
                assert_eq!(p0_bits, q0.to_bits()?, "{tag} offset=0 ({attn:?}, {dev:?})");
                // Pin stored V bit classification: pos 0 finite, future pos 1 is actual +Inf / NaN.
                let (_, gv) = pool.gather_layer(0, &s0)?;
                let v_pos0 = gv.try_slice(2, 0, 1)?.to_bits()?;
                let v_pos1 = gv.try_slice(2, 1, 2)?.to_bits()?;
                assert!(v_pos0.iter().all(|&b| f32::from_bits(b).is_finite()), "{tag}: stored V[0] must be finite");
                if make_nan {
                    assert!(v_pos1.iter().all(|&b| f32::from_bits(b).is_nan()), "{tag}: stored V[1] must be NaN");
                } else {
                    assert!(
                        v_pos1.iter().all(|&b| b == f32::INFINITY.to_bits()),
                        "{tag}: stored V[1] must be +Inf"
                    );
                }
                let row0 = p0[0].try_slice(0, 0, 1)?.to_vec()?;
                if attn == AttnImpl::Exact {
                    assert!(row0.iter().any(|v| v.is_nan()), "{tag} Exact row 0 must propagate masked future V non-finite");
                } else {
                    assert!(row0.iter().all(|v| v.is_finite()), "{tag} Flash row 0 must stay finite");
                }

                // 2. Non-zero offset ragged batch B=2: slot A `[0, 1]` (m_s=2) alongside slot B `[2]` (m_s=1).
                let (mut sa, mut sb) = (pool.new_seq(), pool.new_seq());
                let (mut ca, mut cb) = (model.new_cache_with(cfg)?, model.new_cache_with(cfg)?);
                let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut sa], &[&[0, 2]], &[false])?;
                let _ = model.forward(&[0, 2], &mut ca, true)?;
                let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut sb], &[&[0]], &[false])?;
                let _ = model.forward(&[0], &mut cb, true)?;
                let pr = model.forward_batch_tokens_paged(&mut pool, &mut [&mut sa, &mut sb], &[&[0, 1], &[2]], &[true, false])?;
                let qa = model.forward(&[0, 1], &mut ca, false)?;
                let qb = model.forward(&[2], &mut cb, true)?;
                assert_eq!(pr[0].to_bits()?, qa.to_bits()?, "{tag} ragged m_s=2 ({attn:?}, {dev:?})");
                assert_eq!(pr[1].to_bits()?, qb.to_bits()?, "{tag} ragged m_s=1 ({attn:?}, {dev:?})");
                dev_bits.push((p0_bits, pr[0].to_bits()?, pr[1].to_bits()?));
            }
            assert_eq!(dev_bits[0], dev_bits[1], "{tag} GPU != CPU ({attn:?})");
        }
    }
    Ok(())
}

/// Exercise an Exact SWA prefill whose 256-aligned logical gather (`Tk = 311`) is wider than the
/// physical ring (`ring = 64` at `W = 4, chunk = 60, offset = 251, Tq = 60`) at `0-ULP` CPU & GPU.
#[test]
fn muse_paged_swa_gather_wider_than_ring_0ulp() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx-paged-muse-widegather", "model.gguf");
    write_muse_fixture(&path, &MuseFixtureOpts { window: 4, ..Default::default() })?;
    let cfg = KvCacheConfig { prefill_chunk: Some(60), ..Default::default() };
    assert_eq!(paged_swa_ring_rows(4, cfg.prefill_chunk), 64);

    let toks: Vec<u32> = (0..311).map(|i| ((i * 7 + 3) % 60) as u32).collect();
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&path, dev)?.load_model()?;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 32, 16, &cfg)?;
            let mut seq = pool.new_seq();
            let mut cache = model.new_cache_with(cfg)?;
            // Advance to offset = 251 in legal chunks <= 60 (4 * 60 + 11 = 251).
            for &(lo, hi) in &[(0, 60), (60, 120), (120, 180), (180, 240), (240, 251)] {
                let _ = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&toks[lo..hi]], &[false])?;
                let _ = model.forward(&toks[lo..hi], &mut cache, true)?;
            }
            assert_eq!(seq.len(), 251);
            // Append Tq = 60 at offset = 251 -> w0 = (251+1-4) & !255 = 0, need = 311 -> Tk = 311 > ring = 64.
            let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&toks[251..311]], &[true])?;
            let c = model.forward(&toks[251..311], &mut cache, false)?;
            let pb = p[0].to_bits()?;
            assert_eq!(pb, c.to_bits()?, "wide gather Tk=311 > ring=64 ({attn:?}, {dev:?})");
            assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("wide gather ({attn:?}, {dev:?})"))?;
            dev_bits.push(pb);
        }
        assert_eq!(dev_bits[0], dev_bits[1], "wide gather GPU != CPU ({attn:?})");
    }
    Ok(())
}

/// Seed `-0.0` and positive/negative subnormals in CPU/GPU `Exact` & `Flash` `0-ULP` tests, and
/// verify a BF16 fixture that discriminates dropping the separate F32 sigmoid cast.
#[test]
fn muse_paged_special_values_and_bf16_sigmoid_cast_0ulp() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Special values: `-0.0`, positive subnormal `1e-40`, negative subnormal `-1e-40`, min subnormal `from_bits(1)`.
    let p_sp = TmpPath::new("rmx-paged-muse-spec", "special.gguf");
    {
        let (d, im, h, hkv, hd, vocab, layers) = (32usize, 64, 4, 2, 16, 32, 4);
        let k = |s: &str| format!("muse-glimmer.{s}");
        let md = vec![
            ("general.architecture".into(), Value::String("muse-glimmer".into())),
            (k("block_count"), Value::U32(layers as u32)),
            (k("context_length"), Value::U32(256)),
            (k("embedding_length"), Value::U32(d as u32)),
            (k("feed_forward_length"), Value::U32(im as u32)),
            (k("attention.head_count"), Value::U32(h as u32)),
            (k("attention.head_count_kv"), Value::U32(hkv as u32)),
            (k("attention.key_length"), Value::U32(hd as u32)),
            (k("attention.value_length"), Value::U32(hd as u32)),
            (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
            (k("rope.freq_base"), Value::F32(500_000.0)),
            (k("rope.freq_base_swa"), Value::F32(10_000.0)),
            (k("attention.sliding_window"), Value::U32(4)),
            (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(vec![true, true, true, false]))),
            (k("vocab_size"), Value::U32(vocab as u32)),
        ];
        let (mut specs, mut blobs) = (Vec::new(), Vec::new());
        let mut seed = 0x5150_cafeu64;
        let mut add = |name: String, dims: Vec<usize>, vals: Vec<f32>| {
            blobs.push(encode_bytes(&vals, GgmlType::F32));
            specs.push(TensorSpec { name, ty: GgmlType::F32, dims });
        };
        let mut emb = det_vec(seed, d * vocab, 0.3);
        let specials = [-0.0f32, f32::from_bits(1), -f32::from_bits(1), 1.0e-40, -1.0e-40, 0.0];
        // Token 0: col 0 = +1.0, rest 0.0 -> drives exact signs into K before `k_norm`.
        emb[0..d].fill(0.0);
        emb[0] = 1.0;
        for (i, &v) in specials.iter().enumerate() {
            emb[d + i] = -v; // token 1 carries negated specials
        }
        // Token 2 carries -0.0 across all columns except cols 1/2 (+/- min subnormal) so RMSNorm
        // and targeted `attn_v` rows preserve +/- subnormals in stored V.
        for j in 0..d {
            emb[2 * d + j] = -0.0f32;
        }
        emb[2 * d + 1] = f32::from_bits(1);
        emb[2 * d + 2] = -f32::from_bits(1);
        add("token_embd.weight".into(), vec![d, vocab], emb);
        add("output_norm.weight".into(), vec![d], vec![1.0; d]);
        add("output.weight".into(), vec![d, vocab], det_vec(seed + 1, d * vocab, 0.4));
        for i in 0..layers {
            seed += 20;
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), vec![d], vec![1.0; d]);
            add(p("attn_q.weight"), vec![d, h * hd], det_vec(seed + 1, h * hd * d, 0.25));
            let mut wk = det_vec(seed + 2, hkv * hd * d, 0.25);
            // Force head-0 dims 0, 1, 2 to (-1, +1, +1) on token 0 so `k_norm` emits exact
            // -0.0 (0x8000_0000), +subnormal, and -subnormal into stored K on both CPU and GPU.
            wk[0] = -1.0;
            wk[d] = 1.0;
            wk[2 * d] = 1.0;
            add(p("attn_k.weight"), vec![d, hkv * hd], wk);
            let mut wv = det_vec(seed + 3, hkv * hd * d, 0.25);
            // Rows 1..3 isolate +subnormal and -subnormal from token 2 into stored V.
            wv[d..3 * d].fill(0.0);
            wv[d + 1] = 1.0;
            wv[2 * d + 2] = 1.0;
            add(p("attn_v.weight"), vec![d, hkv * hd], wv);
            add(p("attn_output.weight"), vec![h * hd, d], det_vec(seed + 4, d * h * hd, 0.25));
            add(p("attn_q_norm.weight"), vec![hd], vec![1.0; hd]);
            let mut knw = vec![1.0f32; hd];
            knw[0] = 0.0; // (-negative) * 0.0 = -0.0 (0x8000_0000 in F32, 0x8000 in F16)
            knw[1] = 1.0e-5; // normal in F32 (survives DAZ/FTZ) -> +subnormal in F16 (2^-24..2^-14)
            knw[2] = -1.0e-5; // normal in F32 -> -subnormal in F16
            add(p("attn_k_norm.weight"), vec![hd], knw);
            add(p("attn_gate.weight"), vec![d, h * hd], det_vec(seed + 5, h * hd * d, 0.3));
            add(p("post_attention_norm.weight"), vec![d], vec![1.0; d]);
            add(p("ffn_norm.weight"), vec![d], vec![1.0; d]);
            add(p("ffn_gate.weight"), vec![d, im], det_vec(seed + 6, im * d, 0.25));
            add(p("ffn_up.weight"), vec![d, im], det_vec(seed + 7, im * d, 0.25));
            add(p("ffn_down.weight"), vec![im, d], det_vec(seed + 8, d * im, 0.25));
            add(p("post_ffw_norm.weight"), vec![d], vec![1.0; d]);
        }
        let mut w = GgufWriter::new(std::fs::File::create(&p_sp).map_err(|e| Error::Io(e.to_string()))?, &md, specs)?;
        for b in &blobs { w.write_tensor(b)?; }
        w.finish()?;
    }

    for (dt_tag, store_dt) in [("f32", Dtype::F32), ("f16", Dtype::F16)] {
        let cfg_sp = KvCacheConfig { store_dtype: Some(store_dt), prefill_chunk: Some(64), ..Default::default() };
        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&p_sp, dev)?.load_model()?;
                model.attn_impl = attn;
                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg_sp)?;
                let (mut seq, mut cache) = (pool.new_seq(), model.new_cache_with(cfg_sp)?);
                let p1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[0, 1, 2, 3, 4]], &[true])?;
                let c1 = model.forward(&[0, 1, 2, 3, 4], &mut cache, false)?;
                assert_eq!(p1[0].to_bits()?, c1.to_bits()?, "special values {dt_tag} prefill ({attn:?}, {dev:?})");
                assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("special values {dt_tag} ({attn:?}, {dev:?})"))?;
                // Pin stored K special bit patterns at pos 0 (SWA L0 & Global L3):
                // - F32: `-0.0` (`0x8000_0000`) survives into stored K (F32 subnormal inputs follow DAZ/FTZ).
                // - F16: `-0.0` (`0x8000`) AND genuine +/- F16 subnormals survive into stored K.
                let check_k_specials = |bits: &[u32], where_tag: &str| {
                    if store_dt == Dtype::F32 {
                        assert!(bits.contains(&0x8000_0000), "{where_tag} F32 ({attn:?}, {dev:?}): missing -0.0 in stored K");
                    } else {
                        assert!(bits.contains(&0x8000), "{where_tag} F16 ({attn:?}, {dev:?}): missing -0.0 in stored K");
                        assert!(
                            bits.iter().any(|&b| b > 0 && b < 0x0400),
                            "{where_tag} F16 ({attn:?}, {dev:?}): missing +subnormal in stored K"
                        );
                        assert!(
                            bits.iter().any(|&b| b > 0x8000 && b < 0x8400),
                            "{where_tag} F16 ({attn:?}, {dev:?}): missing -subnormal in stored K"
                        );
                    }
                };
                let (swa_k0, _) = seq.swa_rings()[0].stores().expect("populated SWA ring");
                check_k_specials(&swa_k0.try_slice(2, 0, 1)?.to_bits()?, "SWA L0");
                let (glo_k, _) = pool.gather_layer(0, &seq)?;
                check_k_specials(&glo_k.try_slice(2, 0, 1)?.to_bits()?, "Global L3");
                let p2 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[2, 0]], &[true])?;
                let c2 = model.forward(&[2, 0], &mut cache, false)?;
                assert_eq!(p2[0].to_bits()?, c2.to_bits()?, "special values {dt_tag} cont ({attn:?}, {dev:?})");
                dev_bits.push((p1[0].to_bits()?, p2[0].to_bits()?));
            }
            assert_eq!(dev_bits[0], dev_bits[1], "special values {dt_tag} GPU != CPU ({attn:?})");
        }
    }

    // 2. BF16 fixture that catches dropping the separate F32 -> BF16 sigmoid cast before multiplying `o`.
    let cfg = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };
    let p_bf16 = TmpPath::new("rmx-paged-muse-bf16gate", "bf16.gguf");
    write_muse_fixture(&p_bf16, &MuseFixtureOpts { weight_ty: GgmlType::BF16, ..Default::default() })?;
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&p_bf16, dev)?.load_model()?;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            let (mut seq, mut cache) = (pool.new_seq(), model.new_cache_with(cfg)?);
            let p = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[1, 3, 7, 11, 15]], &[true])?;
            let c = model.forward(&[1, 3, 7, 11, 15], &mut cache, false)?;
            let pb = p[0].to_bits()?;
            assert_eq!(pb, c.to_bits()?, "BF16 sigmoid gate ({attn:?}, {dev:?})");
            dev_bits.push(pb);
        }
        assert_eq!(dev_bits[0], dev_bits[1], "BF16 sigmoid gate GPU != CPU ({attn:?})");
    }
    // Live 1-layer BF16 fixture discriminator: using the fixture's ACTUAL pre-`o_proj` `o` and `g`
    // operands through the contracted forward + logits tail, verify that the separate-cast arm
    // (`bf16(o * bf16(sigmoid_f32(g)))`) matches live paged & contiguous logits at 0-ULP while
    // dropping ONLY the intermediate BF16 cast (`bf16(f32(o) * sigmoid_f32(g))`) alters logits bits.
    let p_bf16_1l = TmpPath::new("rmx-paged-muse-bf16gate1l", "bf16_1l.gguf");
    write_muse_fixture(
        &p_bf16_1l,
        &MuseFixtureOpts { weight_ty: GgmlType::BF16, is_swa: vec![false], window: 0, ..Default::default() },
    )?;
    let m1 = Gguf::open(&p_bf16_1l, Device::Cpu)?.load_model()?;
    let mut p1 = PagedKvPool::for_model(&m1, 8, 4, &cfg)?;
    let (mut s1, mut c1) = (p1.new_seq(), m1.new_cache_with(cfg)?);
    let span = [1u32, 3, 7, 11, 15];
    let live_paged = m1.forward_batch_tokens_paged(&mut p1, &mut [&mut s1], &[&span], &[true])?[0].to_bits()?;
    let live_contig = m1.forward(&span, &mut c1, false)?.to_bits()?;
    assert_eq!(live_paged, live_contig, "1-layer BF16 live paged != contiguous");
    let mu1 = m1.muse.as_ref().unwrap();
    let (c, layer, ml) = (&m1.config, &m1.layers[0], &mu1.layers[0]);
    let Mixer::Attention(a) = &layer.mixer else { unreachable!() };
    let mm = m1.effective_matmul();
    let emb = m1.embed.forward(&span, Device::Cpu)?.try_reshape(&[1, span.len(), c.hidden_size])?;
    let dt = emb.dtype();
    assert_eq!(dt, Dtype::BF16);
    let unit = Array::scalar(1.0, Device::Cpu)?.try_astype(dt)?.try_broadcast_to(&[c.hidden_size])?;
    let x = emb.try_rms_norm(&unit, c.rms_norm_eps)?;
    let h = layer.input_norm.forward(&x)?;
    let qkv = a.qkv.forward_with(&h, mm)?;
    let q = a.q_norm.as_ref().unwrap().forward(&qkv[0].try_reshape(&[1, span.len(), c.num_heads, c.head_dim])?)?.try_transpose(&[0, 2, 1, 3])?;
    let k = a.k_norm.as_ref().unwrap().forward(&qkv[1].try_reshape(&[1, span.len(), c.num_kv_heads, c.head_dim])?)?.try_transpose(&[0, 2, 1, 3])?;
    let v = qkv[2].try_reshape(&[1, span.len(), c.num_kv_heads, c.head_dim])?.try_transpose(&[0, 2, 1, 3])?;
    let o = AttnImpl::Exact.attend(&q, &k, &v, 1.0 / (c.head_dim as f32).sqrt(), rustymetal::AttnMask::Causal { offset: 0, window: 0 })?
        .try_transpose(&[0, 2, 1, 3])?.try_reshape(&[1, span.len(), c.num_heads * c.head_dim])?;
    let sig_f32 = rustymetal::linear::sigmoid_f32(&qkv[3].try_astype(Dtype::F32)?)?;
    let finish_tail = |o_gated: &Array| -> Result<Vec<u32>> {
        let yo = a.o.forward_with(o_gated, mm)?;
        let x1 = x.try_binary(&ml.post_attn_norm.forward(&yo)?, BinaryOp::Add)?;
        let h_ffn = layer.post_attn_norm.forward(&x1)?;
        let yf = layer.mlp.forward_with(&h_ffn, mm)?;
        let x2 = x1.try_binary(&ml.post_ffn_norm.forward(&yf)?, BinaryOp::Add)?;
        let normed = m1.norm.forward(&x2.try_reshape(&[span.len(), c.hidden_size])?)?;
        let raw = m1.lm_head.as_ref().unwrap().forward_with(&normed, mm)?;
        let mut z = raw.try_astype(Dtype::F32)?;
        if let Some(sc) = mu1.config.logit_scale {
            z = z.try_binary(&Array::scalar(sc, Device::Cpu)?, BinaryOp::Mul)?;
        }
        if mu1.config.final_logit_softcapping > 0.0 {
            z = rustymetal::inkling2::softcap_f32(&z, mu1.config.final_logit_softcapping)?;
        }
        z.try_astype(raw.dtype())?.to_bits()
    };
    let with_separate_cast = finish_tail(&o.try_binary(&sig_f32.try_astype(dt)?, BinaryOp::Mul)?)?;
    assert_eq!(with_separate_cast, live_paged, "BF16 separate-cast arm must match live paged logits at 0-ULP");
    assert_eq!(with_separate_cast, live_contig, "BF16 separate-cast arm must match live contiguous logits at 0-ULP");
    let without_separate_cast = finish_tail(
        &o.try_astype(Dtype::F32)?.try_binary(&sig_f32, BinaryOp::Mul)?.try_astype(dt)?,
    )?;
    assert_ne!(
        without_separate_cast, live_paged,
        "BF16 live fixture discriminator: dropping intermediate BF16 sigmoid cast must alter logits"
    );
    Ok(())
}
