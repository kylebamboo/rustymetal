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
use rustymetal::{Array, AttnImpl, Device, Dtype, Error, Result};
use std::path::Path;

/// Write an all-global 1-layer Muse fixture whose `token 0` produces finite `Q/K/V` and `token 1`
/// produces finite `Q/K` with `V[1] = +Inf` (`make_nan = false`) or `V[1] = NaN` (`make_nan = true`).
fn write_all_global_nonfinite_v_muse(path: &Path, make_nan: bool) -> Result<()> {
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
    // Col 0 finite -> V[tok 0] finite; cols 1 & 2 = +3e38/+3e38 (+Inf) or +3e38/-3e38 (NaN) -> V[tok 1] non-finite!
    let mut wv = vec![0.0f32; hkv * hd * d];
    for r in 0..(hkv * hd) {
        wv[r * d] = 0.5;
        wv[r * d + 1] = 3.0e38;
        wv[r * d + 2] = if make_nan { -3.0e38 } else { 3.0e38 };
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
    let cfg = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };

    for (tag, make_nan) in [("inf", false), ("nan", true)] {
        let path = TmpPath::new("rmx-paged-muse-nonfin", &format!("{tag}.gguf"));
        write_all_global_nonfinite_v_muse(&path, make_nan)?;
        for attn in [AttnImpl::Exact, AttnImpl::Flash] {
            let mut dev_bits = Vec::new();
            for dev in [Device::Gpu, Device::Cpu] {
                let mut model = Gguf::open(&path, dev)?.load_model()?;
                model.attn_impl = attn;
                let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;

                // 1. Offset 0, 2-row prefill `[0, 1]` where V[1] is +Inf/NaN and masked for query row 0.
                let (mut s0, mut c0) = (pool.new_seq(), model.new_cache_with(cfg)?);
                let p0 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut s0], &[&[0, 1]], &[true])?;
                let q0 = model.forward(&[0, 1], &mut c0, false)?;
                let p0_bits = p0[0].to_bits()?;
                assert_eq!(p0_bits, q0.to_bits()?, "{tag} offset=0 ({attn:?}, {dev:?})");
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
        for (i, &v) in specials.iter().enumerate() {
            emb[i] = v; // token 0 carries -0.0 and subnormals
            emb[d + i] = -v; // token 1 carries negated specials
        }
        // Token 2 is purely -0.0 and subnormals so RMSNorm/attention see subnormal inputs directly.
        for j in 0..d {
            emb[2 * d + j] = specials[j % specials.len()];
        }
        add("token_embd.weight".into(), vec![d, vocab], emb);
        add("output_norm.weight".into(), vec![d], vec![1.0; d]);
        add("output.weight".into(), vec![d, vocab], det_vec(seed + 1, d * vocab, 0.4));
        for i in 0..layers {
            seed += 20;
            let p = |s: &str| format!("blk.{i}.{s}");
            add(p("attn_norm.weight"), vec![d], vec![1.0; d]);
            add(p("attn_q.weight"), vec![d, h * hd], det_vec(seed + 1, h * hd * d, 0.25));
            add(p("attn_k.weight"), vec![d, hkv * hd], det_vec(seed + 2, hkv * hd * d, 0.25));
            let mut wv = det_vec(seed + 3, hkv * hd * d, 0.25);
            wv[..6].copy_from_slice(&specials);
            add(p("attn_v.weight"), vec![d, hkv * hd], wv);
            add(p("attn_output.weight"), vec![h * hd, d], det_vec(seed + 4, d * h * hd, 0.25));
            add(p("attn_q_norm.weight"), vec![hd], vec![1.0; hd]);
            add(p("attn_k_norm.weight"), vec![hd], vec![1.0; hd]);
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

    let cfg = KvCacheConfig { prefill_chunk: Some(64), ..Default::default() };
    for attn in [AttnImpl::Exact, AttnImpl::Flash] {
        let mut dev_bits = Vec::new();
        for dev in [Device::Gpu, Device::Cpu] {
            let mut model = Gguf::open(&p_sp, dev)?.load_model()?;
            model.attn_impl = attn;
            let mut pool = PagedKvPool::for_model(&model, 16, 4, &cfg)?;
            let (mut seq, mut cache) = (pool.new_seq(), model.new_cache_with(cfg)?);
            let p1 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[0, 1, 2, 3, 4]], &[true])?;
            let c1 = model.forward(&[0, 1, 2, 3, 4], &mut cache, false)?;
            assert_eq!(p1[0].to_bits()?, c1.to_bits()?, "special values prefill ({attn:?}, {dev:?})");
            assert_muse_planes_0ulp(&pool, &seq, &cache, 3, &format!("special values ({attn:?}, {dev:?})"))?;
            let p2 = model.forward_batch_tokens_paged(&mut pool, &mut [&mut seq], &[&[2, 0]], &[true])?;
            let c2 = model.forward(&[2, 0], &mut cache, false)?;
            assert_eq!(p2[0].to_bits()?, c2.to_bits()?, "special values cont ({attn:?}, {dev:?})");
            dev_bits.push((p1[0].to_bits()?, p2[0].to_bits()?));
        }
        assert_eq!(dev_bits[0], dev_bits[1], "special values GPU != CPU ({attn:?})");
    }

    // 2. BF16 fixture that catches dropping the separate F32 -> BF16 sigmoid cast before multiplying `o`.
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
    // Discriminator: verify BF16 separate sigmoid cast (`bf16(o * bf16(sigmoid_f32(g)))`)
    // differs from fused-F32 multiply (`bf16(f32(o) * sigmoid_f32(g))`) on BF16 tensors.
    let o_vals: Vec<f32> = det_vec(9001, 64, 1.5);
    let g_vals: Vec<f32> = det_vec(9002, 64, 2.5);
    let o_bf16 = Array::from_slice(&o_vals, &[1, 1, 64], Device::Cpu)?.try_astype(Dtype::BF16)?;
    let g_bf16 = Array::from_slice(&g_vals, &[1, 1, 64], Device::Cpu)?.try_astype(Dtype::BF16)?;
    let g_f32 = g_bf16.try_astype(Dtype::F32)?;
    let sig_f32: Vec<f32> = g_f32.to_vec()?.into_iter().map(|v| 1.0f32 / (1.0f32 + (-v).exp())).collect();
    let sig_arr = Array::from_slice(&sig_f32, &[1, 1, 64], Device::Cpu)?;
    let with_separate_cast = o_bf16.try_binary(&sig_arr.try_astype(Dtype::BF16)?, rustymetal::BinaryOp::Mul)?.to_bits()?;
    let without_separate_cast = o_bf16
        .try_astype(Dtype::F32)?
        .try_binary(&sig_arr, rustymetal::BinaryOp::Mul)?
        .try_astype(Dtype::BF16)?
        .to_bits()?;
    assert_ne!(
        with_separate_cast, without_separate_cast,
        "BF16 discriminator must separate rounded BF16 sigmoid gate from unrounded F32 multiply"
    );
    Ok(())
}
