#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Tier T1 Fast Split-K FlashDecode and boundary/poison tests for Block-H64 Stage-1 TurboQuant
//! KV cache (`msl/fast/flash_decode_tq4_t1.metal`, `msl/kv_tq4.metal`).

use kernels::metal::MTLSize;
use kernels::{Context, KvTq4Params, T1Tq4DecodeParams, THREADGROUP};
use reference::dtype::Dtype;
use reference::fp::CANONICAL_NAN_F16;
use reference::kvcache::{Layout, Quant, Spec, dequantize_row, quantize_row};
use reference::rng::Rng;
use reference::tq4::{
    BLOCK, QS_WORDS_PER_BLOCK, attention_row_tq_k8v4, attention_row_tq4, decode_row, encode_row,
};

fn store_f32_as_dt_bytes(vals: &[f32], dt: Dtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * dt.size());
    for &v in vals {
        let bits = dt.store(v);
        match dt {
            Dtype::F32 | Dtype::U32 => out.extend_from_slice(&bits.to_ne_bytes()),
            Dtype::F16 | Dtype::BF16 => out.extend_from_slice(&(bits as u16).to_ne_bytes()),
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
fn tq4_t1_flash_decode_matches_t2_and_is_deterministic() {
    let ctx = Context::new().unwrap();
    let mut rng = Rng::new(0x71F0_u64);

    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let tol = match dt {
            Dtype::F32 => 1e-4f32,
            Dtype::F16 => 5e-3f32,
            Dtype::BF16 => 2.5e-2f32,
            Dtype::U32 => unreachable!(),
        };
        for d in [64usize, 128, 256, 512] {
            let (b, h, hkv, tq) = (1usize, 4usize, 2usize, 2usize);
            let (seq_len, offset) = (75usize, 73usize);
            let (block_size, num_blocks) = (16usize, 8usize);
            let block_table: Vec<u32> = vec![6, 2, 7, 0, 4]; // 5 logical blocks (80 slots; tail 75..80 NaN)
            let max_blocks = block_table.len();
            let n_blk = d / BLOCK;
            let qs_w = n_blk * QS_WORDS_PER_BLOCK;
            let q8_rw = Quant::Q8.row_words(d, dt);
            let layer = 5u32;
            let scale = 1.0f32 / (d as f32).sqrt();

            let q_raw: Vec<f32> = (0..b * h * tq * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let k_raw: Vec<f32> = (0..b * hkv * seq_len * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let v_raw: Vec<f32> = (0..b * hkv * seq_len * d).map(|_| rng.uniform(-0.8, 0.8)).collect();
            let q_ld: Vec<f32> = q_raw.iter().map(|&x| dt.load(dt.store(x))).collect();
            let k_ld: Vec<f32> = k_raw.iter().map(|&x| dt.load(dt.store(x))).collect();
            let v_ld: Vec<f32> = v_raw.iter().map(|&x| dt.load(dt.store(x))).collect();

            let mut k_qs = vec![0u32; hkv * seq_len * qs_w];
            let mut k_meta = vec![0u16; hkv * seq_len * n_blk];
            let mut v_qs = vec![0u32; hkv * seq_len * qs_w];
            let mut v_meta = vec![0u16; hkv * seq_len * n_blk];
            let mut k_q8 = vec![0u32; hkv * seq_len * q8_rw];

            let mut k_pqs = vec![0xffff_ffffu32; num_blocks * hkv * block_size * qs_w];
            let mut k_pm = vec![CANONICAL_NAN_F16; num_blocks * hkv * block_size * n_blk];
            let mut v_pqs = vec![0xffff_ffffu32; num_blocks * hkv * block_size * qs_w];
            let mut v_pm = vec![CANONICAL_NAN_F16; num_blocks * hkv * block_size * n_blk];
            let mut k_pq8 = vec![0x7fc0_0000u32; num_blocks * hkv * block_size * q8_rw];

            let mut k_hat = vec![vec![vec![0.0f32; d]; seq_len]; hkv];
            let mut v_hat = vec![vec![vec![0.0f32; d]; seq_len]; hkv];
            let mut k_q8_deq = vec![vec![vec![0.0f32; d]; seq_len]; hkv];

            for hk in 0..hkv {
                for j in 0..seq_len {
                    let rk = &k_ld[(hk * seq_len + j) * d..][..d];
                    let rv = &v_ld[(hk * seq_len + j) * d..][..d];
                    let (kqb, kmb) = encode_row(rk, u64::from(layer), hk as u64, false).unwrap();
                    let (vqb, vmb) = encode_row(rv, u64::from(layer), hk as u64, true).unwrap();
                    let q8r = quantize_row(rk, Quant::Q8, dt);
                    k_hat[hk][j] = decode_row(&kqb, &kmb, d).unwrap();
                    v_hat[hk][j] = decode_row(&vqb, &vmb, d).unwrap();
                    k_q8_deq[hk][j] = dequantize_row(&q8r, Quant::Q8, d, dt);

                    let ci = hk * seq_len + j;
                    k_qs[ci * qs_w..][..qs_w].copy_from_slice(&kqb);
                    k_meta[ci * n_blk..][..n_blk].copy_from_slice(&kmb);
                    v_qs[ci * qs_w..][..qs_w].copy_from_slice(&vqb);
                    v_meta[ci * n_blk..][..n_blk].copy_from_slice(&vmb);
                    k_q8[ci * q8_rw..][..q8_rw].copy_from_slice(&q8r);

                    let phys = block_table[j / block_size] as usize;
                    let slot = (phys * hkv + hk) * block_size + (j % block_size);
                    k_pqs[slot * qs_w..][..qs_w].copy_from_slice(&kqb);
                    k_pm[slot * n_blk..][..n_blk].copy_from_slice(&kmb);
                    v_pqs[slot * qs_w..][..qs_w].copy_from_slice(&vqb);
                    v_pm[slot * n_blk..][..n_blk].copy_from_slice(&vmb);
                    k_pq8[slot * q8_rw..][..q8_rw].copy_from_slice(&q8r);
                }
            }

            let spec = Spec { d, scale_t: dt.load(dt.store(scale)), layout: Layout::FULL, dt };
            let mut ref_tq4 = Vec::with_capacity(b * h * tq * d);
            let mut ref_k8v4 = Vec::with_capacity(b * h * tq * d);
            for hh in 0..h {
                let hk = hh / (h / hkv);
                for i in 0..tq {
                    let qr = &q_ld[(hh * tq + i) * d..][..d];
                    ref_tq4.extend(attention_row_tq4(&spec, u64::from(layer), hk as u64, qr, |j| &k_hat[hk][j], |j| &v_hat[hk][j], offset + i).unwrap());
                    ref_k8v4.extend(attention_row_tq_k8v4(&spec, u64::from(layer), hk as u64, qr, |j| &k_q8_deq[hk][j], |j| &v_hat[hk][j], offset + i).unwrap());
                }
            }

            let q_buf = ctx.buffer(&store_f32_as_dt_bytes(&q_raw, dt)).unwrap();
            let k_qs_buf = ctx.buffer(&k_qs).unwrap();
            let k_meta_buf = ctx.buffer(&k_meta).unwrap();
            let v_qs_buf = ctx.buffer(&v_qs).unwrap();
            let v_meta_buf = ctx.buffer(&v_meta).unwrap();
            let k_q8_buf = ctx.buffer(&k_q8).unwrap();
            let k_pqs_buf = ctx.buffer(&k_pqs).unwrap();
            let k_pm_buf = ctx.buffer(&k_pm).unwrap();
            let v_pqs_buf = ctx.buffer(&v_pqs).unwrap();
            let v_pm_buf = ctx.buffer(&v_pm).unwrap();
            let k_pq8_buf = ctx.buffer(&k_pq8).unwrap();
            let bt_buf = ctx.buffer(&block_table).unwrap();
            let seqlens_buf = ctx.buffer(&[seq_len as u32]).unwrap();
            let offsets_buf = ctx.buffer(&[offset as u32]).unwrap();
            let dummy = ctx.empty::<u32>(1).unwrap();

            let rows = b * h * tq;
            let red_pso = ctx.pipeline(&format!("t1_tq4_flash_decode_reduce_{}", dt.name())).unwrap();

            for splits in [1usize, 4usize] {
                let partials = ctx.empty::<f32>(rows * splits * (d + 2)).unwrap();
                let o_buf = ctx.empty::<u8>(rows * d * dt.size()).unwrap();

                for (label, paged, k_q8_mode, want) in [
                    ("t1_tq4", false, false, &ref_tq4),
                    ("t1_tq4_paged", true, false, &ref_tq4),
                    ("t1_k8v4", false, true, &ref_k8v4),
                    ("t1_k8v4_paged", true, true, &ref_k8v4),
                ] {
                    let prefix = match (paged, k_q8_mode) {
                        (false, false) => "t1_tq4_flash_decode",
                        (true, false) => "t1_tq4_flash_decode_paged",
                        (false, true) => "t1_tq4_flash_decode_k8v4",
                        (true, true) => "t1_tq4_flash_decode_k8v4_paged",
                    };
                    let dec_pso = ctx.pipeline(&format!("{prefix}_d{d}_{}", dt.name())).unwrap();
                    let p = T1Tq4DecodeParams {
                        qs_hs: (seq_len * qs_w) as u64,
                        meta_hs: (seq_len * n_blk) as u64,
                        k_q8_hs: (seq_len * q8_rw) as u64,
                        b: b as u32,
                        h: h as u32,
                        hkv: hkv as u32,
                        tq: tq as u32,
                        tk: seq_len as u32,
                        d: d as u32,
                        offset: offset as u32,
                        causal: 1,
                        splits: splits as u32,
                        kv_source_layer: layer,
                        k_q8_row_words: q8_rw as u32,
                        k_q8_group_shift: 6,
                        num_blocks: num_blocks as u32,
                        block_size: block_size as u32,
                        max_blocks: max_blocks as u32,
                        scale,
                    };
                    let pbytes = p.to_bytes();
                    let (kqs_b, km_b) = match (paged, k_q8_mode) {
                        (false, false) => (&k_qs_buf, &k_meta_buf),
                        (true, false) => (&k_pqs_buf, &k_pm_buf),
                        (false, true) => (&k_q8_buf, &k_meta_buf),
                        (true, true) => (&k_pq8_buf, &k_pm_buf),
                    };
                    let (vqs_b, vm_b) = if paged { (&v_pqs_buf, &v_pm_buf) } else { (&v_qs_buf, &v_meta_buf) };
                    let (bt, sl, of) = if paged { (&bt_buf, &seqlens_buf, &offsets_buf) } else { (&dummy, &dummy, &dummy) };

                    let run_once = || -> Vec<u32> {
                        ctx.run(|enc| {
                            enc.set_pipeline(&dec_pso);
                            enc.set_buffer(0, &q_buf, 0);
                            enc.set_buffer(1, kqs_b, 0);
                            enc.set_buffer(2, km_b, 0);
                            enc.set_buffer(3, vqs_b, 0);
                            enc.set_buffer(4, vm_b, 0);
                            enc.set_buffer(5, &partials, 0);
                            enc.set_bytes(6, &pbytes);
                            enc.set_buffer(7, bt, 0);
                            enc.set_buffer(8, sl, 0);
                            enc.set_buffer(9, of, 0);
                            enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

                            enc.set_pipeline(&red_pso);
                            enc.set_buffer(0, &partials, 0);
                            enc.set_buffer(1, &o_buf, 0);
                            enc.set_bytes(2, &pbytes);
                            enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(128), rows, 1), MTLSize::x(32));
                            Ok(())
                        })
                        .unwrap();
                        read_dt_bits(&o_buf, rows * d, dt)
                    };

                    let got1 = run_once();
                    let got2 = run_once();
                    assert_eq!(got1, got2, "{label} dt={dt:?} d={d} splits={splits} must be deterministic");
                    let max_err = got1
                        .iter()
                        .zip(want.iter())
                        .map(|(&gb, &wf)| {
                            let gf = dt.load(gb);
                            assert!(gf.is_finite(), "{label} dt={dt:?} d={d} splits={splits}: non-finite output");
                            (gf - wf).abs()
                        })
                        .fold(0.0f32, f32::max);
                    assert!(
                        max_err <= tol,
                        "{label} dt={dt:?} d={d} splits={splits}: max_err={max_err} > tol={tol}"
                    );
                }
            }
        }
    }
}

#[test]
fn tq4_f16_overflow_boundary_and_t1_poison_propagation() {
    let ctx = Context::new().unwrap();
    let d = 64usize;
    let layer = 0u32;
    let mut rows_f32 = vec![0.0f32; 3 * d];
    rows_f32[0..d].fill(1000.0);
    rows_f32[d] = 65_520.0 * 4.0;
    rows_f32[2 * d] = -65_520.0 * 4.0;

    let x_buf = ctx.buffer(&rows_f32).unwrap();
    let qs_buf = ctx.empty::<u32>(3 * QS_WORDS_PER_BLOCK).unwrap();
    let meta_buf = ctx.empty::<u16>(3).unwrap();
    let p = KvTq4Params {
        qs_hs: (3 * QS_WORDS_PER_BLOCK) as u64,
        meta_hs: 3,
        src_hs: (3 * d) as u64,
        b: 1,
        h: 1,
        hkv: 1,
        tq: 3,
        d: d as u32,
        kv_source_layer: layer,
        is_v: 0,
        ..KvTq4Params::default()
    };
    let pbytes = p.to_bytes();
    let enc_pso = ctx.pipeline("kv_tq4_encode_f32").unwrap();
    ctx.run(|enc| {
        enc.set_pipeline(&enc_pso);
        enc.set_buffer(0, &x_buf, 0);
        enc.set_buffer(1, &qs_buf, 0);
        enc.set_buffer(2, &meta_buf, 0);
        enc.set_bytes(3, &pbytes);
        enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
        Ok(())
    })
    .unwrap();
    let gpu_qs = qs_buf.to_vec::<u32>(0, 3 * QS_WORDS_PER_BLOCK).unwrap();
    let gpu_meta = meta_buf.to_vec::<u16>(0, 3).unwrap();
    for r in 0..3 {
        let (wqs, wm) = encode_row(&rows_f32[r * d..(r + 1) * d], 0, 0, false).unwrap();
        assert_eq!(&gpu_qs[r * QS_WORDS_PER_BLOCK..][..QS_WORDS_PER_BLOCK], wqs.as_slice());
        assert_eq!(gpu_meta[r], wm[0]);
    }
    assert!(reference::fp::f16_to_f32(gpu_meta[0]).is_finite());
    assert_eq!(gpu_meta[1], CANONICAL_NAN_F16);
    assert_eq!(gpu_meta[2], CANONICAL_NAN_F16);
    assert_eq!(&gpu_qs[QS_WORDS_PER_BLOCK..3 * QS_WORDS_PER_BLOCK], &[0u32; 2 * QS_WORDS_PER_BLOCK]);

    // T1 FlashDecode propagates poisoned meta=0x7e00 on key 0 across multi-iteration streams
    // (tk=24: 3 iters/stream for D=64, 6 iters/stream for D=128) for both KMeta and VMeta.
    for d_check in [64usize, 128] {
        let tk = 24usize;
        let n_blk = d_check / BLOCK;
        let qs_w = n_blk * QS_WORDS_PER_BLOCK;
        let q_buf = ctx.buffer(&vec![0.5f32; d_check]).unwrap();
        let k_qs = ctx.buffer(&vec![0u32; tk * qs_w]).unwrap();
        let v_qs = ctx.buffer(&vec![0u32; tk * qs_w]).unwrap();
        let partials = ctx.empty::<f32>(d_check + 2).unwrap();
        let o_buf = ctx.empty::<f32>(d_check).unwrap();
        let dummy = ctx.empty::<u32>(1).unwrap();
        let tp = T1Tq4DecodeParams {
            qs_hs: (tk * qs_w) as u64,
            meta_hs: (tk * n_blk) as u64,
            b: 1,
            h: 1,
            hkv: 1,
            tq: 1,
            tk: tk as u32,
            d: d_check as u32,
            offset: (tk - 1) as u32,
            causal: 1,
            splits: 1,
            kv_source_layer: 0,
            scale: 1.0f32 / (d_check as f32).sqrt(),
            ..T1Tq4DecodeParams::default()
        };
        let tp_bytes = tp.to_bytes();
        let dec_pso = ctx.pipeline(&format!("t1_tq4_flash_decode_d{d_check}_f32")).unwrap();
        let red_pso = ctx.pipeline("t1_tq4_flash_decode_reduce_f32").unwrap();

        for (label, poison_v, blk_idx) in [
            ("KMeta[0]", false, 0usize),
            ("VMeta[0]", true, 0usize),
            ("VMeta[last_blk]", true, n_blk - 1),
        ] {
            let mut k_meta_vec = vec![0x3c00u16; tk * n_blk];
            let mut v_meta_vec = vec![0x3c00u16; tk * n_blk];
            if poison_v {
                v_meta_vec[blk_idx] = CANONICAL_NAN_F16;
            } else {
                k_meta_vec[blk_idx] = CANONICAL_NAN_F16;
            }
            let k_meta = ctx.buffer(&k_meta_vec).unwrap();
            let v_meta = ctx.buffer(&v_meta_vec).unwrap();
            ctx.run(|enc| {
                enc.set_pipeline(&dec_pso);
                enc.set_buffer(0, &q_buf, 0);
                enc.set_buffer(1, &k_qs, 0);
                enc.set_buffer(2, &k_meta, 0);
                enc.set_buffer(3, &v_qs, 0);
                enc.set_buffer(4, &v_meta, 0);
                enc.set_buffer(5, &partials, 0);
                enc.set_bytes(6, &tp_bytes);
                enc.set_buffer(7, &dummy, 0);
                enc.set_buffer(8, &dummy, 0);
                enc.set_buffer(9, &dummy, 0);
                enc.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::x(128));

                enc.set_pipeline(&red_pso);
                enc.set_buffer(0, &partials, 0);
                enc.set_buffer(1, &o_buf, 0);
                enc.set_bytes(2, &tp_bytes);
                enc.dispatch_threadgroups(MTLSize::new(d_check.div_ceil(128), 1, 1), MTLSize::x(32));
                Ok(())
            })
            .unwrap();
            let out = o_buf.to_vec::<f32>(0, d_check).unwrap();
            assert!(
                out.iter().all(|v| v.is_nan()),
                "T1 D={d_check} tk={tk} must propagate poisoned {label}=0x7e00 on key 0 to NaN"
            );
        }
    }
}
