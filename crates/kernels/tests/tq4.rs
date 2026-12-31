#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T2 Exact (`0-ULP`) and Tier T1 Fast GPU tests for Block-H64 Stage-1 TurboQuant KV cache
//! (`docs/FP_CONTRACT_TQ4.md`, `msl/kv_tq4.metal`, `msl/fast/flash_decode_tq4_t1.metal`).

use kernels::metal::MTLSize;
use kernels::{Context, KvTq4Params, T1Tq4DecodeParams, THREADGROUP};
use reference::dtype::Dtype;
use reference::fp::CANONICAL_NAN_F16;
use reference::kvcache::{Layout, Quant, Spec, dequantize_row, quantize_row};
use reference::rng::Rng;
use reference::tq4::{
    BLOCK, QS_WORDS_PER_BLOCK, attention_row_tq_k8v4, attention_row_tq4, decode_row, encode_row,
    rotate_row,
};

fn store_f32_as_dt_bytes(vals: &[f32], dt: Dtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dt.size());
    for &v in vals {
        let bits = dt.store(v);
        match dt {
            Dtype::F32 => out.extend_from_slice(&bits.to_ne_bytes()),
            Dtype::F16 | Dtype::BF16 => out.extend_from_slice(&(bits as u16).to_ne_bytes()),
            Dtype::U32 => out.extend_from_slice(&bits.to_ne_bytes()),
        }
    }
    out
}

fn read_dt_bits(buf: &kernels::metal::Buffer, n: usize, dt: Dtype) -> Vec<u32> {
    match dt {
        Dtype::F32 | Dtype::U32 => buf.to_vec::<u32>(0, n).unwrap(),
        Dtype::F16 | Dtype::BF16 => buf.to_vec::<u16>(0, n).unwrap().into_iter().map(u32::from).collect(),
    }
}

#[test]
fn tq4_params_sizes_match_msl() {
    let ctx = Context::new().unwrap();
    let y = ctx.empty::<u32>(1).unwrap();
    ctx.run_elementwise("kv_tq4_params_size", &[&y], 1).unwrap();
    assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![KvTq4Params::MSL_SIZE as u32]);
    assert_eq!(KvTq4Params::default().to_bytes().len(), KvTq4Params::MSL_SIZE);

    if !kernels::CUDA_BACKEND {
        ctx.run_elementwise("t1_tq4_params_size", &[&y], 1).unwrap();
        assert_eq!(y.to_vec::<u32>(0, 1).unwrap(), vec![T1Tq4DecodeParams::MSL_SIZE as u32]);
        assert_eq!(T1Tq4DecodeParams::default().to_bytes().len(), T1Tq4DecodeParams::MSL_SIZE);
    }
}

#[test]
fn tq4_pipeline_limits() {
    let ctx = Context::new().unwrap();
    let dtypes = ["f32", "f16", "bf16"];
    let dims = [64u32, 128, 256, 512];

    // T2 Exact (`Domain::Tq4Kv`): simd == 32, max_tg >= 256, sram == 0 for encode/write/decode/rotate/pv.
    for dt in dtypes {
        for (prefix, max_sram) in [
            ("kv_tq4_encode_", 0usize),
            ("kv_tq4_paged_write_", 0),
            ("kv_tq4_decode_", 0),
            ("kv_tq4_rotate_", 0),
            ("kv_tq4_pv_", 0),
            ("kv_tq4_paged_pv_", 0),
            ("kv_tq4_scores_", 2048),
            ("kv_tq4_paged_scores_", 2048),
            ("kv_tq4_scores_k8_", 2048),
            ("kv_tq4_paged_scores_k8_", 2048),
            ("kv_tq4_softmax_", 64),
            ("kv_tq4_paged_softmax_", 64),
        ] {
            let name = format!("{prefix}{dt}");
            let pso = ctx.pipeline(&name).unwrap();
            let simd = pso.thread_execution_width();
            let max_tg = pso.max_total_threads_per_threadgroup();
            let sram = pso.static_threadgroup_memory_length();
            println!("T2 {name:<32} simd={simd} max_tg={max_tg} sram={sram}B");
            assert_eq!(simd, 32, "{name}: simd width");
            assert!(max_tg >= 256, "{name}: max_tg={max_tg} < 256");
            assert!(sram <= max_sram, "{name}: sram={sram} > {max_sram}");
        }
    }

    if !kernels::CUDA_BACKEND {
        // T1 Fast (`Domain::FastTq4`): simd == 32, max_tg >= 128, sram == 0 reduce / <= 8224 decode, 0 spills.
        let t1_lib = ctx.compile_domain_for("t1_tq4_flash_decode_d64_f32").unwrap();
        let mut t1_spills = Vec::new();
        for dt in dtypes {
            let red_name = format!("t1_tq4_flash_decode_reduce_{dt}");
            let pso = ctx.pipeline(&red_name).unwrap();
            let simd = pso.thread_execution_width();
            let max_tg = pso.max_total_threads_per_threadgroup();
            let sram = pso.static_threadgroup_memory_length();
            let flags = ctx.device.compute_pipeline_spill_flags(&t1_lib.function(&red_name).unwrap()).unwrap();
            println!("T1 {red_name:<42} simd={simd} max_tg={max_tg} sram={sram}B spill={}/{}", u8::from(flags.register_spill), u8::from(flags.thread_invariant_register_spill));
            assert_eq!(simd, 32, "{red_name}: simd width");
            assert!(max_tg >= 128, "{red_name}: max_tg={max_tg} < 128");
            assert_eq!(sram, 0, "{red_name}: sram must be 0");
            if flags.register_spill {
                t1_spills.push(format!("{red_name} (register_spill=1)"));
            }

            for prefix in [
                "t1_tq4_flash_decode",
                "t1_tq4_flash_decode_paged",
                "t1_tq4_flash_decode_k8v4",
                "t1_tq4_flash_decode_k8v4_paged",
            ] {
                for d in dims {
                    let name = format!("{prefix}_d{d}_{dt}");
                    let pso = ctx.pipeline(&name).unwrap();
                    let simd = pso.thread_execution_width();
                    let max_tg = pso.max_total_threads_per_threadgroup();
                    let sram = pso.static_threadgroup_memory_length();
                    let flags = ctx.device.compute_pipeline_spill_flags(&t1_lib.function(&name).unwrap()).unwrap();
                    println!("T1 {name:<42} simd={simd} max_tg={max_tg} sram={sram}B spill={}/{}", u8::from(flags.register_spill), u8::from(flags.thread_invariant_register_spill));
                    assert_eq!(simd, 32, "{name}: simd width");
                    assert!(max_tg >= 128, "{name}: max_tg={max_tg} < 128");
                    assert!(sram <= 8224, "{name}: sram={sram} > 8224");
                    if flags.register_spill {
                        t1_spills.push(format!("{name} (register_spill=1)"));
                    }
                }
            }
        }
        assert!(t1_spills.is_empty(), "T1 TQ4 register spills: {t1_spills:?}");
    }
}

#[test]
fn tq4_encode_decode_rotate_zero_ulp_all_head_dims_and_specials() {
    let ctx = Context::new().unwrap();
    let mut rng = Rng::new(0x7041_u64);

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for d in [64usize, 128, 256, 512] {
            let (b, h, hkv, tq) = (1usize, 4usize, 2usize, 10usize);
            let n_blk = d / BLOCK;
            let qs_w = n_blk * QS_WORDS_PER_BLOCK;
            let layer = 7u32;

            // Build input rows including random + all adversarial special rows.
            let mut raw = vec![0.0f32; b * hkv * tq * d];
            for v in &mut raw {
                *v = rng.uniform(-2.0, 2.0);
            }
            for hk in 0..hkv {
                let row_at = |ti: usize| (hk * tq + ti) * d;
                // ti=0: +0.0, ti=1: -0.0, ti=2: tiny norm 1e-35 (sq <= 1e-30f)
                raw[row_at(0)..row_at(0) + d].fill(0.0);
                raw[row_at(1)..row_at(1) + d].fill(-0.0);
                raw[row_at(2)..row_at(2) + d].fill(1e-35);
                // ti=3: NaN, ti=4: +Inf, ti=5: -Inf
                raw[row_at(3) + 13] = f32::from_bits(0x7fa0_0001);
                raw[row_at(4) + 7] = f32::INFINITY;
                raw[row_at(5) + 31] = f32::NEG_INFINITY;
                // ti=6: f16 overflow (|sigma| >= 65520.0 -> CANONICAL_NAN_F16, qs=0)
                if dt != Dtype::F16 {
                    raw[row_at(6)..row_at(6) + d].fill(0.0);
                    raw[row_at(6)] = 65_520.0 * 16.0;
                    raw[row_at(7)..row_at(7) + d].fill(0.0);
                    raw[row_at(7)] = -65_520.0 * 16.0;
                }
            }
            // Quantise input through `dt` so CPU and GPU see identical loaded values.
            let x_loaded: Vec<f32> = raw.iter().map(|&v| dt.load(dt.store(v))).collect();
            let x_bytes = store_f32_as_dt_bytes(&raw, dt);
            let x_buf = ctx.buffer(&x_bytes).unwrap();

            for is_v in [false, true] {
                let qs_buf = ctx.empty::<u32>(b * hkv * tq * qs_w).unwrap();
                let meta_buf = ctx.empty::<u16>(b * hkv * tq * n_blk).unwrap();
                let dec_buf = ctx.empty::<u8>(b * hkv * tq * d * dt.size()).unwrap();
                let p = KvTq4Params {
                    qs_hs: (tq * qs_w) as u64,
                    meta_hs: (tq * n_blk) as u64,
                    src_hs: (tq * d) as u64,
                    b: b as u32,
                    h: h as u32,
                    hkv: hkv as u32,
                    tq: tq as u32,
                    d: d as u32,
                    tk: tq as u32,
                    kv_source_layer: layer,
                    is_v: u32::from(is_v),
                    ..KvTq4Params::default()
                };
                let pbytes = p.to_bytes();
                let total_blks = b * hkv * tq * n_blk;
                let enc_pso = ctx.pipeline(&format!("kv_tq4_encode_{}", dt.name())).unwrap();
                let dec_pso = ctx.pipeline(&format!("kv_tq4_decode_{}", dt.name())).unwrap();
                ctx.run(|enc| {
                    enc.set_pipeline(&enc_pso);
                    enc.set_buffer(0, &x_buf, 0);
                    enc.set_buffer(1, &qs_buf, 0);
                    enc.set_buffer(2, &meta_buf, 0);
                    enc.set_bytes(3, &pbytes);
                    enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));

                    enc.set_pipeline(&dec_pso);
                    enc.set_buffer(0, &qs_buf, 0);
                    enc.set_buffer(1, &meta_buf, 0);
                    enc.set_buffer(2, &dec_buf, 0);
                    enc.set_bytes(3, &pbytes);
                    let (threads, group) = p.decode_launch(kernels::CUDA_BACKEND)?;
                    enc.dispatch_threads(threads, group);
                    Ok(())
                })
                .unwrap();

                let gpu_qs = qs_buf.to_vec::<u32>(0, b * hkv * tq * qs_w).unwrap();
                let gpu_meta = meta_buf.to_vec::<u16>(0, b * hkv * tq * n_blk).unwrap();
                let gpu_dec = read_dt_bits(&dec_buf, b * hkv * tq * d, dt);

                for hk in 0..hkv {
                    for ti in 0..tq {
                        let row_slice = &x_loaded[(hk * tq + ti) * d..][..d];
                        let (want_qs, want_meta) = encode_row(row_slice, u64::from(layer), hk as u64, is_v).unwrap();
                        let q_off = (hk * tq + ti) * qs_w;
                        let m_off = (hk * tq + ti) * n_blk;
                        assert_eq!(
                            &gpu_qs[q_off..q_off + qs_w],
                            want_qs.as_slice(),
                            "qs 0-ULP mismatch dt={dt:?} d={d} hk={hk} ti={ti} is_v={is_v}"
                        );
                        assert_eq!(
                            &gpu_meta[m_off..m_off + n_blk],
                            want_meta.as_slice(),
                            "meta 0-ULP mismatch dt={dt:?} d={d} hk={hk} ti={ti} is_v={is_v}"
                        );
                        // Explicit guard checks on special rows.
                        if matches!(ti, 0..=2) {
                            assert!(want_meta.iter().all(|&m| m == 0x0000));
                            assert!(want_qs.iter().all(|&w| w == 0));
                        }
                        if matches!(ti, 3..=5) {
                            assert_eq!(want_meta[0], CANONICAL_NAN_F16);
                            assert_eq!(&want_qs[..QS_WORDS_PER_BLOCK], &[0u32; QS_WORDS_PER_BLOCK]);
                        }
                        if dt != Dtype::F16 && matches!(ti, 6..=7) {
                            assert_eq!(want_meta[0], CANONICAL_NAN_F16, "f16 overflow must poison to 0x7e00");
                            assert_eq!(&want_qs[..QS_WORDS_PER_BLOCK], &[0u32; QS_WORDS_PER_BLOCK]);
                        }
                        let want_dec: Vec<u32> = decode_row(&want_qs, &want_meta, d)
                            .unwrap()
                            .into_iter()
                            .map(|v| dt.store(v))
                            .collect();
                        let d_off = (hk * tq + ti) * d;
                        assert_eq!(
                            &gpu_dec[d_off..d_off + d],
                            want_dec.as_slice(),
                            "decode 0-ULP mismatch dt={dt:?} d={d} hk={hk} ti={ti} is_v={is_v}"
                        );
                    }
                }
            }

            // Test `kv_tq4_rotate` forward & inverse (0-ULP vs `reference::tq4::rotate_row`) with GQA.
            let q_raw: Vec<f32> = (0..b * h * tq * d).map(|_| rng.uniform(-1.5, 1.5)).collect();
            let q_loaded: Vec<f32> = q_raw.iter().map(|&v| dt.load(dt.store(v))).collect();
            let q_buf = ctx.buffer(&store_f32_as_dt_bytes(&q_raw, dt)).unwrap();
            let r_buf = ctx.empty::<u8>(b * h * tq * d * dt.size()).unwrap();
            for (is_v, inverse) in [(false, false), (true, true)] {
                let p = KvTq4Params {
                    b: b as u32,
                    h: h as u32,
                    hkv: hkv as u32,
                    tq: tq as u32,
                    d: d as u32,
                    kv_source_layer: layer,
                    is_v: u32::from(is_v),
                    inverse: u32::from(inverse),
                    ..KvTq4Params::default()
                };
                let pbytes = p.to_bytes();
                let total_blks = b * h * tq * n_blk;
                let rot_pso = ctx.pipeline(&format!("kv_tq4_rotate_{}", dt.name())).unwrap();
                ctx.run(|enc| {
                    enc.set_pipeline(&rot_pso);
                    enc.set_buffer(0, &q_buf, 0);
                    enc.set_buffer(1, &r_buf, 0);
                    enc.set_bytes(2, &pbytes);
                    enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));
                    Ok(())
                })
                .unwrap();
                let gpu_rot = read_dt_bits(&r_buf, b * h * tq * d, dt);
                for hh in 0..h {
                    let hk = hh / (h / hkv);
                    for ti in 0..tq {
                        let off = (hh * tq + ti) * d;
                        let want: Vec<u32> = rotate_row(&q_loaded[off..off + d], u64::from(layer), hk as u64, is_v, inverse)
                            .unwrap()
                            .into_iter()
                            .map(|v| dt.store(v))
                            .collect();
                        assert_eq!(
                            &gpu_rot[off..off + d],
                            want.as_slice(),
                            "rotate 0-ULP mismatch dt={dt:?} d={d} hh={hh} ti={ti} inv={inverse}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn tq4_paged_write_and_attention_zero_ulp_tq4_and_k8v4() {
    let ctx = Context::new().unwrap();
    let mut rng = Rng::new(0x51C1_u64);

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        for d in [64usize, 128, 256, 512] {
            let (b, h, hkv) = (1usize, 4usize, 2usize);
            let (seq_len, tq, offset) = (13usize, 3usize, 10usize);
            let (block_size, num_blocks) = (4usize, 6usize);
            let block_table: Vec<u32> = vec![4, 1, 5, 2]; // 4 logical blocks, tail slots 1..4 of phys=2 stay poisoned!
            let max_blocks = block_table.len();
            let n_blk = d / BLOCK;
            let qs_w = n_blk * QS_WORDS_PER_BLOCK;
            let layer = 11u32;
            let scale = dt.load(dt.store(1.0f32 / (d as f32).sqrt()));

            let q_raw: Vec<f32> = (0..b * h * tq * d).map(|_| rng.uniform(-1.2, 1.2)).collect();
            let k_raw: Vec<f32> = (0..b * hkv * seq_len * d).map(|_| rng.uniform(-1.2, 1.2)).collect();
            let v_raw: Vec<f32> = (0..b * hkv * seq_len * d).map(|_| rng.uniform(-1.2, 1.2)).collect();
            let q_ld: Vec<f32> = q_raw.iter().map(|&x| dt.load(dt.store(x))).collect();
            let k_ld: Vec<f32> = k_raw.iter().map(|&x| dt.load(dt.store(x))).collect();
            let v_ld: Vec<f32> = v_raw.iter().map(|&x| dt.load(dt.store(x))).collect();

            let q_buf = ctx.buffer(&store_f32_as_dt_bytes(&q_raw, dt)).unwrap();
            let k_src_buf = ctx.buffer(&store_f32_as_dt_bytes(&k_raw, dt)).unwrap();
            let v_src_buf = ctx.buffer(&store_f32_as_dt_bytes(&v_raw, dt)).unwrap();

            // 1. Contiguous encode K and V on GPU.
            let k_qs_buf = ctx.empty::<u32>(b * hkv * seq_len * qs_w).unwrap();
            let k_meta_buf = ctx.empty::<u16>(b * hkv * seq_len * n_blk).unwrap();
            let v_qs_buf = ctx.empty::<u32>(b * hkv * seq_len * qs_w).unwrap();
            let v_meta_buf = ctx.empty::<u16>(b * hkv * seq_len * n_blk).unwrap();

            // 2. Paged write K and V into NaN-poisoned pools (verifying Invariant I1).
            let pool_qs_len = num_blocks * hkv * block_size * qs_w;
            let pool_meta_len = num_blocks * hkv * block_size * n_blk;
            let k_pool_qs = ctx.buffer(&vec![0xffff_ffffu32; pool_qs_len]).unwrap();
            let k_pool_meta = ctx.buffer(&vec![CANONICAL_NAN_F16; pool_meta_len]).unwrap();
            let v_pool_qs = ctx.buffer(&vec![0xffff_ffffu32; pool_qs_len]).unwrap();
            let v_pool_meta = ctx.buffer(&vec![CANONICAL_NAN_F16; pool_meta_len]).unwrap();
            let bt_buf = ctx.buffer(&block_table).unwrap();
            let seqlens_buf = ctx.buffer(&[seq_len as u32]).unwrap();
            let offsets_buf = ctx.buffer(&[offset as u32]).unwrap();

            let enc_pso = ctx.pipeline(&format!("kv_tq4_encode_{}", dt.name())).unwrap();
            let pw_pso = ctx.pipeline(&format!("kv_tq4_paged_write_{}", dt.name())).unwrap();
            let total_blks = b * hkv * seq_len * n_blk;
            for (is_v, src, qs, meta, pqs, pmeta) in [
                (0u32, &k_src_buf, &k_qs_buf, &k_meta_buf, &k_pool_qs, &k_pool_meta),
                (1u32, &v_src_buf, &v_qs_buf, &v_meta_buf, &v_pool_qs, &v_pool_meta),
            ] {
                let ep = KvTq4Params {
                    qs_hs: (seq_len * qs_w) as u64,
                    meta_hs: (seq_len * n_blk) as u64,
                    src_hs: (seq_len * d) as u64,
                    b: b as u32,
                    h: h as u32,
                    hkv: hkv as u32,
                    tq: seq_len as u32,
                    d: d as u32,
                    kv_source_layer: layer,
                    is_v,
                    num_blocks: num_blocks as u32,
                    block_size: block_size as u32,
                    max_blocks: max_blocks as u32,
                    start_pos: 0,
                    n_write_blks: max_blocks as u32,
                    ..KvTq4Params::default()
                };
                let pbytes = ep.to_bytes();
                ctx.run(|enc| {
                    enc.set_pipeline(&enc_pso);
                    enc.set_buffer(0, src, 0);
                    enc.set_buffer(1, qs, 0);
                    enc.set_buffer(2, meta, 0);
                    enc.set_bytes(3, &pbytes);
                    enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));

                    enc.set_pipeline(&pw_pso);
                    enc.set_buffer(0, src, 0);
                    enc.set_buffer(1, &bt_buf, 0);
                    enc.set_buffer(2, pqs, 0);
                    enc.set_buffer(3, pmeta, 0);
                    enc.set_bytes(4, &pbytes);
                    enc.dispatch_threadgroups(MTLSize::x(total_blks.div_ceil(16)), MTLSize::x(THREADGROUP));
                    Ok(())
                })
                .unwrap();
            }

            // Build CPU reference decoded K/V (TQ4) and Q8 K (for TqK8V4).
            let mut k_hat = vec![vec![vec![0.0f32; d]; seq_len]; hkv];
            let mut v_hat = vec![vec![vec![0.0f32; d]; seq_len]; hkv];
            let q8_rw = Quant::Q8.row_words(d, dt);
            let mut k_q8_contig = vec![0u32; hkv * seq_len * q8_rw];
            let mut k_q8_pool = vec![0x7fc0_0000u32; num_blocks * hkv * block_size * q8_rw];
            let mut k_q8_deq = vec![vec![vec![0.0f32; d]; seq_len]; hkv];
            for hk in 0..hkv {
                for j in 0..seq_len {
                    let row_k = &k_ld[(hk * seq_len + j) * d..][..d];
                    let row_v = &v_ld[(hk * seq_len + j) * d..][..d];
                    let (kqs, km) = encode_row(row_k, u64::from(layer), hk as u64, false).unwrap();
                    let (vqs, vm) = encode_row(row_v, u64::from(layer), hk as u64, true).unwrap();
                    k_hat[hk][j] = decode_row(&kqs, &km, d).unwrap();
                    v_hat[hk][j] = decode_row(&vqs, &vm, d).unwrap();
                    let q8_row = quantize_row(row_k, Quant::Q8, dt);
                    k_q8_deq[hk][j] = dequantize_row(&q8_row, Quant::Q8, d, dt);
                    k_q8_contig[(hk * seq_len + j) * q8_rw..][..q8_rw].copy_from_slice(&q8_row);
                    let phys = block_table[j / block_size] as usize;
                    let in_blk = j % block_size;
                    let poff = ((phys * hkv + hk) * block_size + in_blk) * q8_rw;
                    k_q8_pool[poff..poff + q8_rw].copy_from_slice(&q8_row);
                }
            }
            let k_q8_buf = ctx.buffer(&k_q8_contig).unwrap();
            let k_q8_pool_buf = ctx.buffer(&k_q8_pool).unwrap();

            let spec = Spec { d, scale_t: scale, layout: Layout::FULL, dt };
            let mut want_tq4 = Vec::with_capacity(b * h * tq * d);
            let mut want_k8v4 = Vec::with_capacity(b * h * tq * d);
            for hh in 0..h {
                let hk = hh / (h / hkv);
                for i in 0..tq {
                    let qr = &q_ld[(hh * tq + i) * d..][..d];
                    let o_tq4 = attention_row_tq4(
                        &spec,
                        u64::from(layer),
                        hk as u64,
                        qr,
                        |j| &k_hat[hk][j],
                        |j| &v_hat[hk][j],
                        offset + i,
                    )
                    .unwrap();
                    let o_k8v4 = attention_row_tq_k8v4(
                        &spec,
                        u64::from(layer),
                        hk as u64,
                        qr,
                        |j| &k_q8_deq[hk][j],
                        |j| &v_hat[hk][j],
                        offset + i,
                    )
                    .unwrap();
                    want_tq4.extend(o_tq4.into_iter().map(|v| dt.store(v)));
                    want_k8v4.extend(o_k8v4.into_iter().map(|v| dt.store(v)));
                }
            }

            let rows = b * h * tq;
            let sc_buf = ctx.empty::<u8>(rows * seq_len * dt.size()).unwrap();
            let o_buf = ctx.empty::<u8>(rows * d * dt.size()).unwrap();
            let dummy = ctx.empty::<u32>(1).unwrap();
            let ap = KvTq4Params {
                qs_hs: (seq_len * qs_w) as u64,
                meta_hs: (seq_len * n_blk) as u64,
                k_q8_hs: (seq_len * q8_rw) as u64,
                b: b as u32,
                h: h as u32,
                hkv: hkv as u32,
                tq: tq as u32,
                d: d as u32,
                offset: offset as u32,
                tk: seq_len as u32,
                i0: 0,
                c: tq as u32,
                r0: 0,
                kv_source_layer: layer,
                num_blocks: num_blocks as u32,
                block_size: block_size as u32,
                max_blocks: max_blocks as u32,
                k_q8_row_len: q8_rw as u32,
                group: 64,
                scale,
                ..KvTq4Params::default()
            };
            let ap_bytes = ap.to_bytes();

            // Check all 4 T2 modes: contiguous Tq4, paged Tq4, contiguous TqK8V4, paged TqK8V4.
            for (label, paged, k_q8, want) in [
                ("contig_tq4", false, false, &want_tq4),
                ("paged_tq4", true, false, &want_tq4),
                ("contig_k8v4", false, true, &want_k8v4),
                ("paged_k8v4", true, true, &want_k8v4),
            ] {
                let s_name = match (paged, k_q8) {
                    (false, false) => format!("kv_tq4_scores_{}", dt.name()),
                    (true, false) => format!("kv_tq4_paged_scores_{}", dt.name()),
                    (false, true) => format!("kv_tq4_scores_k8_{}", dt.name()),
                    (true, true) => format!("kv_tq4_paged_scores_k8_{}", dt.name()),
                };
                let sm_name = if paged {
                    format!("kv_tq4_paged_softmax_{}", dt.name())
                } else {
                    format!("kv_tq4_softmax_{}", dt.name())
                };
                let pv_name = if paged {
                    format!("kv_tq4_paged_pv_{}", dt.name())
                } else {
                    format!("kv_tq4_pv_{}", dt.name())
                };
                let (s_pso, sm_pso, pv_pso) = (
                    ctx.pipeline(&s_name).unwrap(),
                    ctx.pipeline(&sm_name).unwrap(),
                    ctx.pipeline(&pv_name).unwrap(),
                );
                let (kqs_b, km_b) = match (paged, k_q8) {
                    (false, false) => (&k_qs_buf, &k_meta_buf),
                    (true, false) => (&k_pool_qs, &k_pool_meta),
                    (false, true) => (&k_q8_buf, &k_meta_buf),
                    (true, true) => (&k_q8_pool_buf, &k_pool_meta),
                };
                let (vqs_b, vm_b) = if paged { (&v_pool_qs, &v_pool_meta) } else { (&v_qs_buf, &v_meta_buf) };
                let (bt, sl, of) = if paged { (&bt_buf, &seqlens_buf, &offsets_buf) } else { (&dummy, &dummy, &dummy) };
                ctx.run(|enc| {
                    enc.set_pipeline(&s_pso);
                    enc.set_buffer(0, &q_buf, 0);
                    enc.set_buffer(1, kqs_b, 0);
                    enc.set_buffer(2, km_b, 0);
                    enc.set_buffer(3, &sc_buf, 0);
                    enc.set_bytes(4, &ap_bytes);
                    enc.set_buffer(5, bt, 0);
                    enc.set_buffer(6, sl, 0);
                    enc.set_buffer(7, of, 0);
                    enc.dispatch_threadgroups(MTLSize::new(seq_len.div_ceil(THREADGROUP), rows, 1), MTLSize::x(THREADGROUP));

                    enc.set_pipeline(&sm_pso);
                    enc.set_buffer(0, &sc_buf, 0);
                    enc.set_bytes(1, &ap_bytes);
                    enc.set_buffer(2, sl, 0);
                    enc.set_buffer(3, of, 0);
                    enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));

                    enc.set_pipeline(&pv_pso);
                    enc.set_buffer(0, &sc_buf, 0);
                    enc.set_buffer(1, vqs_b, 0);
                    enc.set_buffer(2, vm_b, 0);
                    enc.set_buffer(3, &o_buf, 0);
                    enc.set_bytes(4, &ap_bytes);
                    enc.set_buffer(5, bt, 0);
                    enc.set_buffer(6, sl, 0);
                    enc.set_buffer(7, of, 0);
                    enc.dispatch_threadgroups(MTLSize::new(n_blk.div_ceil(16), rows, 1), MTLSize::x(THREADGROUP));
                    Ok(())
                })
                .unwrap();

                let got = read_dt_bits(&o_buf, rows * d, dt);
                assert_eq!(got, *want, "T2 0-ULP attention mismatch {label} dt={dt:?} d={d}");
            }
        }
    }
}
