//! T2 Exact/CPU paged FlashAttention (`Prim::FlashAttentionPaged`), Fast GPU Flash fallback,
//! Exact/CPU paged `Tq4`/`TqK8V4` Flash (`T2FlashPrefillDecoded` + 128 MiB fallback), and Fast GPU
//! sealed KV Flash integration suite.

use super::{ALLOC_GATE, det_vec, tiny_gqa_model};
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, PagedKvPool, SlotQkv};
use rustymetal::{Array, AttnImpl, AttnMask, Device, Dtype, Error, ExecMode, Result};

#[allow(clippy::too_many_arguments)]
fn build_dense_pool_dev(
    dev: Device,
    num_blocks: usize,
    hkv: usize,
    bs: usize,
    d: usize,
    kv_dt: Dtype,
    k_seqs: &[(&[f32], usize, &[u32])],
    v_seqs: &[(&[f32], usize, &[u32])],
    tail_poison: Option<f32>,
) -> Result<(Array, Array)> {
    let total = num_blocks * hkv * bs * d;
    let fill = tail_poison.unwrap_or(0.0);
    let mut k_pool = vec![fill; total];
    let mut v_pool = vec![fill; total];
    for ((k_log, seq_len, table), (v_log, _, _)) in k_seqs.iter().zip(v_seqs) {
        for hk in 0..hkv {
            for j in 0..*seq_len {
                let phys = table[j / bs] as usize;
                let dst = ((phys * hkv + hk) * bs + (j % bs)) * d;
                let src = (hk * seq_len + j) * d;
                k_pool[dst..dst + d].copy_from_slice(&k_log[src..src + d]);
                v_pool[dst..dst + d].copy_from_slice(&v_log[src..src + d]);
            }
        }
    }
    let kp = Array::from_slice(&k_pool, &[num_blocks, hkv, bs, d], dev)?.try_astype(kv_dt)?;
    let vp = Array::from_slice(&v_pool, &[num_blocks, hkv, bs, d], dev)?.try_astype(kv_dt)?;
    Ok((kp, vp))
}

#[test]
fn paged_flash_0ulp_gpu_cpu_and_contiguous_all_dtypes_dims_and_ragged() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let dtypes = [
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F16),
        (Dtype::F32, Dtype::BF16),
    ];
    // Covers DC=1/2/4, decode mode=1 (nseg=1) and flash_combine (nseg>1), prefill (Tq>4), and odd bs.
    for (ci, &(d, h, hkv, tq, bs, seq_len)) in [
        (32usize, 4usize, 2usize, 1usize, 3usize, 19usize),
        (64, 4, 2, 4, 16, 160),   // decode multi-segment (nseg=2 -> flash_combine)
        (80, 2, 1, 5, 7, 41),     // non-power-of-2 D + prefill
        (128, 4, 2, 17, 32, 145), // prefill multi-segment
        (256, 2, 1, 2, 16, 135),  // DC=2 decode multi-segment
        (300, 2, 1, 6, 16, 35),   // DC=4 non-power-of-2 prefill (R=8, KC=128)
        (512, 2, 1, 1, 64, 150),  // DC=4 decode multi-segment
        (512, 2, 1, 9, 256, 40),  // DC=4 prefill
    ]
    .iter()
    .enumerate()
    {
        let offset = seq_len - tq;
        let n_blks = seq_len.div_ceil(bs);
        let num_blocks = n_blks + 3;
        let table: Vec<u32> = (0..n_blks).map(|i| (num_blocks - 1 - i) as u32).collect();
        let q_f = det_vec(1000 + ci as u64, h * tq * d, 0.5);
        let k_f = det_vec(2000 + ci as u64, hkv * seq_len * d, 0.5);
        let v_f = det_vec(3000 + ci as u64, hkv * seq_len * d, 0.5);
        let scale = 1.0f32 / (d as f32).sqrt();

        let subset: &[(Dtype, Dtype)] = if ci <= 2 || d == 512 { &dtypes } else { &dtypes[..3] };
        for &(q_dt, kv_dt) in subset {
            let q_g = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?.try_astype(q_dt)?;
            let q_c = Array::from_slice(&q_f, &[1, h, tq, d], Device::Cpu)?.try_astype(q_dt)?;
            let k_c = Array::from_slice(&k_f, &[1, hkv, seq_len, d], Device::Cpu)?.try_astype(kv_dt)?;
            let v_c = Array::from_slice(&v_f, &[1, hkv, seq_len, d], Device::Cpu)?.try_astype(kv_dt)?;
            let ref_bits = Array::try_flash_attention(
                &q_c, &k_c, &v_c, scale, AttnMask::Causal { offset: offset as u32, window: 0 },
            )?
            .to_bits()?;

            let (kp_g, vp_g) = build_dense_pool_dev(
                Device::Gpu, num_blocks, hkv, bs, d, kv_dt, &[(&k_f, seq_len, &table)], &[(&v_f, seq_len, &table)], None,
            )?;
            let (kp_c, vp_c) = build_dense_pool_dev(
                Device::Cpu, num_blocks, hkv, bs, d, kv_dt, &[(&k_f, seq_len, &table)], &[(&v_f, seq_len, &table)], None,
            )?;
            let bt_g = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
            let sl_g = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
            let off_g = Array::from_indices(&[offset as u32], &[1], Device::Gpu)?;
            let bt_c = Array::from_indices(&table, &[1, n_blks], Device::Cpu)?;
            let sl_c = Array::from_indices(&[seq_len as u32], &[1], Device::Cpu)?;
            let off_c = Array::from_indices(&[offset as u32], &[1], Device::Cpu)?;

            let gpu_bits = Array::try_flash_attention_paged(&q_g, &kp_g, &vp_g, &bt_g, &sl_g, &off_g, scale, bs)?.to_bits()?;
            let cpu_bits = Array::try_flash_attention_paged(&q_c, &kp_c, &vp_c, &bt_c, &sl_c, &off_c, scale, bs)?.to_bits()?;
            assert_eq!(cpu_bits, ref_bits, "CPU != contiguous d={d} tq={tq} bs={bs} {q_dt:?}/{kv_dt:?}");
            assert_eq!(gpu_bits, ref_bits, "GPU != contiguous d={d} tq={tq} bs={bs} {q_dt:?}/{kv_dt:?}");
        }
    }

    // Ragged B=3 batch spanning 1, 2, and 3 segments (seq_lens = [15, 130, 300]) so shorter
    // sequences exercise `js >= seq_len` skip on decode and variable `hi` on prefill.
    for (tq, d, bs) in [(1usize, 64usize, 16usize), (4, 128, 32), (6, 256, 16)] {
        let (b, h, hkv) = (3usize, 4usize, 2usize);
        let lens = [15usize, 130, 300];
        let offsets: Vec<u32> = lens.iter().map(|&l| (l - tq) as u32).collect();
        let max_blocks = lens[2].div_ceil(bs);
        let num_blocks: usize = lens.iter().map(|&l| l.div_ceil(bs)).sum::<usize>() + 2;
        let mut tables = Vec::with_capacity(b);
        let mut cursor = 1u32;
        for &l in &lens {
            let nb = l.div_ceil(bs);
            let t: Vec<u32> = (0..nb).rev().map(|k| cursor + k as u32).collect();
            cursor += nb as u32;
            tables.push(t);
        }
        let mut bt_flat = vec![0u32; b * max_blocks];
        for (s, t) in tables.iter().enumerate() {
            bt_flat[s * max_blocks..s * max_blocks + t.len()].copy_from_slice(t);
        }
        let ks: Vec<Vec<f32>> = (0..b).map(|s| det_vec(4100 + s as u64, hkv * lens[s] * d, 0.4)).collect();
        let vs: Vec<Vec<f32>> = (0..b).map(|s| det_vec(4200 + s as u64, hkv * lens[s] * d, 0.4)).collect();
        let q_f = det_vec(4300 + tq as u64, b * h * tq * d, 0.4);
        let scale = 1.0f32 / (d as f32).sqrt();
        let k_specs: Vec<(&[f32], usize, &[u32])> = (0..b).map(|s| (ks[s].as_slice(), lens[s], tables[s].as_slice())).collect();
        let v_specs: Vec<(&[f32], usize, &[u32])> = (0..b).map(|s| (vs[s].as_slice(), lens[s], tables[s].as_slice())).collect();

        for &(q_dt, kv_dt) in &[(Dtype::F32, Dtype::BF16), (Dtype::BF16, Dtype::BF16)] {
            let (kp_g, vp_g) = build_dense_pool_dev(Device::Gpu, num_blocks, hkv, bs, d, kv_dt, &k_specs, &v_specs, None)?;
            let (kp_c, vp_c) = build_dense_pool_dev(Device::Cpu, num_blocks, hkv, bs, d, kv_dt, &k_specs, &v_specs, None)?;
            let q_g = Array::from_slice(&q_f, &[b, h, tq, d], Device::Gpu)?.try_astype(q_dt)?;
            let q_c = Array::from_slice(&q_f, &[b, h, tq, d], Device::Cpu)?.try_astype(q_dt)?;
            let sl_u32: Vec<u32> = lens.iter().map(|&l| l as u32).collect();
            let bt_g = Array::from_indices(&bt_flat, &[b, max_blocks], Device::Gpu)?;
            let sl_g = Array::from_indices(&sl_u32, &[b], Device::Gpu)?;
            let off_g = Array::from_indices(&offsets, &[b], Device::Gpu)?;
            let bt_c = Array::from_indices(&bt_flat, &[b, max_blocks], Device::Cpu)?;
            let sl_c = Array::from_indices(&sl_u32, &[b], Device::Cpu)?;
            let off_c = Array::from_indices(&offsets, &[b], Device::Cpu)?;

            let gpu_bits = Array::try_flash_attention_paged(&q_g, &kp_g, &vp_g, &bt_g, &sl_g, &off_g, scale, bs)?.to_bits()?;
            let cpu_bits = Array::try_flash_attention_paged(&q_c, &kp_c, &vp_c, &bt_c, &sl_c, &off_c, scale, bs)?.to_bits()?;
            assert_eq!(gpu_bits, cpu_bits, "ragged B=3 GPU != CPU tq={tq} d={d} {q_dt:?}/{kv_dt:?}");

            let stride = h * tq * d;
            for s in 0..b {
                let qs = q_c.try_slice(0, s, s + 1)?;
                let kc = Array::from_slice(&ks[s], &[1, hkv, lens[s], d], Device::Cpu)?.try_astype(kv_dt)?;
                let vc = Array::from_slice(&vs[s], &[1, hkv, lens[s], d], Device::Cpu)?.try_astype(kv_dt)?;
                let ref_s = Array::try_flash_attention(
                    &qs, &kc, &vc, scale, AttnMask::Causal { offset: offsets[s], window: 0 },
                )?
                .to_bits()?;
                assert_eq!(&gpu_bits[s * stride..(s + 1) * stride], ref_s.as_slice(), "ragged slot {s} != contiguous");
            }
        }
    }
    Ok(())
}

#[test]
fn paged_flash_invariant_i1_poison_future_keys_and_refusals() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Invariant I1 stale-tail poison (NaN, +Inf, -Inf) + future-key NaN isolation across decode & prefill.
    for (d, tq, bs, seq_len) in [(64usize, 4usize, 3usize, 14usize), (128, 2, 16, 140), (300, 6, 16, 25), (512, 8, 16, 28)] {
        let (h, hkv) = (2usize, 1usize);
        let offset = seq_len - tq;
        let n_blks = seq_len.div_ceil(bs);
        let num_blocks = n_blks + 2;
        let table: Vec<u32> = (0..n_blks).rev().map(|i| (i + 1) as u32).collect();
        let q_f = det_vec(5100 + d as u64, h * tq * d, 0.4);
        let k_f = det_vec(5200 + d as u64, hkv * seq_len * d, 0.4);
        let v_f = det_vec(5300 + d as u64, hkv * seq_len * d, 0.4);
        let scale = 1.0f32 / (d as f32).sqrt();
        let q_g = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?;
        let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
        let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
        let off = Array::from_indices(&[offset as u32], &[1], Device::Gpu)?;
        let (kp0, vp0) = build_dense_pool_dev(
            Device::Gpu, num_blocks, hkv, bs, d, Dtype::F32, &[(&k_f, seq_len, &table)], &[(&v_f, seq_len, &table)], Some(0.0),
        )?;
        let base_bits = Array::try_flash_attention_paged(&q_g, &kp0, &vp0, &bt, &sl, &off, scale, bs)?.to_bits()?;
        for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (kp_x, vp_x) = build_dense_pool_dev(
                Device::Gpu, num_blocks, hkv, bs, d, Dtype::F32, &[(&k_f, seq_len, &table)], &[(&v_f, seq_len, &table)], Some(poison),
            )?;
            let got_bits = Array::try_flash_attention_paged(&q_g, &kp_x, &vp_x, &bt, &sl, &off, scale, bs)?.to_bits()?;
            assert_eq!(got_bits, base_bits, "I1 poisoned tail ({poison}) leaked d={d} tq={tq}");
        }
    }

    // Future-key NaN inside causal prefill matches contiguous try_flash_attention 0-ULP (rows < k_bad clean).
    let (h, hkv, tq, seq_len, bs, d) = (2usize, 1usize, 10usize, 10usize, 4usize, 64usize);
    let n_blks = seq_len.div_ceil(bs);
    let table: Vec<u32> = (0..n_blks).map(|i| i as u32).collect();
    let q_f = det_vec(5400, h * tq * d, 0.4);
    let mut k_p = det_vec(5401, hkv * seq_len * d, 0.4);
    let v_f = det_vec(5402, hkv * seq_len * d, 0.4);
    k_p[7 * d] = f32::NAN;
    let q_g = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?;
    let (kp, vp) = build_dense_pool_dev(
        Device::Gpu, n_blks, hkv, bs, d, Dtype::F32, &[(&k_p, seq_len, &table)], &[(&v_f, seq_len, &table)], None,
    )?;
    let bt = Array::from_indices(&table, &[1, n_blks], Device::Gpu)?;
    let sl = Array::from_indices(&[seq_len as u32], &[1], Device::Gpu)?;
    let off = Array::from_indices(&[0u32], &[1], Device::Gpu)?;
    let got = Array::try_flash_attention_paged(&q_g, &kp, &vp, &bt, &sl, &off, 0.125, bs)?.to_bits()?;
    let k_contig = Array::from_slice(&k_p, &[1, hkv, seq_len, d], Device::Gpu)?;
    let v_contig = Array::from_slice(&v_f, &[1, hkv, seq_len, d], Device::Gpu)?;
    let want = Array::try_flash_attention(&q_g, &k_contig, &v_contig, 0.125, AttnMask::Causal { offset: 0, window: 0 })?.to_bits()?;
    assert_eq!(got, want, "future-key NaN must match contiguous try_flash_attention 0-ULP");

    // 2. Pinned error strings: kernel D > 512, pool D > 512, and autograd refusal.
    let q576 = Array::from_slice(&vec![0.1f32; 576], &[1, 1, 1, 576], Device::Cpu)?;
    let kv576 = Array::from_slice(&vec![0.1f32; 4 * 576], &[1, 1, 4, 576], Device::Cpu)?;
    let bt1 = Array::from_indices(&[0u32], &[1, 1], Device::Cpu)?;
    let sl1 = Array::from_indices(&[1u32], &[1], Device::Cpu)?;
    let off0 = Array::from_indices(&[0u32], &[1], Device::Cpu)?;
    let err_d = Array::try_flash_attention_paged(&q576, &kv576, &kv576, &bt1, &sl1, &off0, 0.125, 4).unwrap_err();
    assert_eq!(err_d, Error::InvalidArgument("flash_attention_paged: head_dim 576 exceeds MAX_D (512)".into()));

    let pool576 = PagedKvPool::new(1, 2, 1, 4, 576, Dtype::F32, Device::Cpu)?;
    let seq576 = pool576.new_seq();
    let err_pool = pool576
        .try_attention_layer_with_mode(0, &seq576, &q576, 0.125, 0, AttnImpl::Flash, ExecMode::Exact)
        .unwrap_err();
    assert_eq!(err_pool, Error::Unsupported("paged_kv: --attn flash requires head_dim <= 512 (got 576)".into()));

    let q64 = Array::from_slice(&vec![0.1f32; 64], &[1, 1, 1, 64], Device::Gpu)?;
    let kv64 = Array::from_slice(&vec![0.1f32; 4 * 64], &[1, 1, 4, 64], Device::Gpu)?;
    let bt_g = Array::from_indices(&[0u32], &[1, 1], Device::Gpu)?;
    let sl_g = Array::from_indices(&[4u32], &[1], Device::Gpu)?;
    let off_g = Array::from_indices(&[3u32], &[1], Device::Gpu)?;
    let err_grad = rustymetal::grad::grad(
        |xs| {
            Array::try_flash_attention_paged(&xs[0], &kv64, &kv64, &bt_g, &sl_g, &off_g, 0.125, 4)?
                .try_reshape(&[64])?
                .try_sum(0)
        },
        &[q64],
    )
    .unwrap_err();
    assert_eq!(err_grad, Error::Unsupported("autodiff through FlashAttentionPaged is not supported".into()));
    Ok(())
}

#[test]
fn paged_fast_flash_fallback_labels_and_tq4_sealed_flash() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 1. Unsupported D (32, 80) in Fast GPU mode: AttnImpl::Flash -> FlashAttentionPaged +
    //    "t1_attn_flash_paged_t2_flash_fallback"; AttnImpl::Exact -> KvAttentionPaged + "t1_attn_flash_paged_t2_fallback".
    struct ProfileGuard;
    impl Drop for ProfileGuard {
        fn drop(&mut self) {
            set_kernel_profile(false);
            let _ = kernel_profile();
        }
    }
    set_kernel_profile(true);
    let _guard = ProfileGuard;
    let _ = kernel_profile();
    for d in [32usize, 80] {
        let (h, hkv, tq, seq_len, bs) = (2usize, 1usize, 4usize, 12usize, 4usize);
        let mut pool = PagedKvPool::new(1, 6, hkv, bs, d, Dtype::F32, Device::Gpu)?;
        let mut seq = pool.new_seq();
        let k = Array::from_slice(&det_vec(6100 + d as u64, hkv * seq_len * d, 0.4), &[1, hkv, seq_len, d], Device::Gpu)?;
        let v = Array::from_slice(&det_vec(6200 + d as u64, hkv * seq_len * d, 0.4), &[1, hkv, seq_len, d], Device::Gpu)?;
        {
            let mut tx = pool.begin_append(&mut seq, seq_len)?;
            tx.write_layer(0, &k, &v)?;
            tx.commit()?;
        }
        let q = Array::from_slice(&det_vec(6300 + d as u64, h * tq * d, 0.4), &[1, h, tq, d], Device::Gpu)?;
        let offset = (seq_len - tq) as u32;
        let _ = kernel_profile();
        let fast_flash = pool.try_attention_layer_with_mode(0, &seq, &q, 0.125, offset, AttnImpl::Flash, ExecMode::Fast)?.to_bits()?;
        let prof_flash = kernel_profile();
        let exact_flash = pool.try_attention_layer_with_mode(0, &seq, &q, 0.125, offset, AttnImpl::Flash, ExecMode::Exact)?.to_bits()?;
        assert_eq!(fast_flash, exact_flash, "D={d} Fast+Flash fallback must equal T2 FlashAttentionPaged 0-ULP");
        assert!(
            prof_flash.iter().any(|(l, _, _)| l == "t1_attn_flash_paged_t2_flash_fallback"),
            "D={d}: expected t1_attn_flash_paged_t2_flash_fallback, got {prof_flash:?}"
        );

        let _ = kernel_profile();
        let fast_exact = pool.try_attention_layer_with_mode(0, &seq, &q, 0.125, offset, AttnImpl::Exact, ExecMode::Fast)?.to_bits()?;
        let prof_exact = kernel_profile();
        let exact_exact = pool.try_attention_layer_with_mode(0, &seq, &q, 0.125, offset, AttnImpl::Exact, ExecMode::Exact)?.to_bits()?;
        assert_eq!(fast_exact, exact_exact, "D={d} Fast+Exact fallback must equal T2 KvAttentionPaged 0-ULP");
        assert!(
            prof_exact.iter().any(|(l, _, _)| l == "t1_attn_flash_paged_t2_fallback"),
            "D={d}: expected t1_attn_flash_paged_t2_fallback, got {prof_exact:?}"
        );
    }
    drop(_guard);

    // 2. Exact/CPU Tq4 & TqK8V4 + boundary-Q8 with AttnImpl::Flash:
    //    Tq<=4 -> KvTq4AttentionPaged (interior) / Flash+Q8 (boundary); Tq>4 -> T2FlashPrefillDecoded (0-ULP GPU == CPU).
    let (h, hkv, d, bs, seq_len) = (4usize, 2usize, 64usize, 16usize, 24usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let k_f = det_vec(7100, hkv * seq_len * d, 0.45);
    let v_f = det_vec(7200, hkv * seq_len * d, 0.45);
    for (qmode, dt) in [(KvQuant::Tq4, Dtype::BF16), (KvQuant::TqK8V4, Dtype::F16)] {
        let mut gp = PagedKvPool::new_with_config(3, 8, hkv, bs, d, dt, Device::Gpu, Some(qmode), true)?;
        let mut cp = PagedKvPool::new_with_config(3, 8, hkv, bs, d, dt, Device::Cpu, Some(qmode), true)?;
        let (mut gs, mut cs) = (gp.new_seq(), cp.new_seq());
        let kg = Array::from_slice(&k_f, &[1, hkv, seq_len, d], Device::Gpu)?.try_astype(dt)?;
        let vg = Array::from_slice(&v_f, &[1, hkv, seq_len, d], Device::Gpu)?.try_astype(dt)?;
        let kc = Array::from_slice(&k_f, &[1, hkv, seq_len, d], Device::Cpu)?.try_astype(dt)?;
        let vc = Array::from_slice(&v_f, &[1, hkv, seq_len, d], Device::Cpu)?.try_astype(dt)?;
        {
            let mut tx = gp.begin_append(&mut gs, seq_len)?;
            for l in 0..3 { tx.write_layer(l, &kg, &vg)?; }
            tx.commit()?;
        }
        {
            let mut tx = cp.begin_append(&mut cs, seq_len)?;
            for l in 0..3 { tx.write_layer(l, &kc, &vc)?; }
            tx.commit()?;
        }
        // Layer 0: boundary Q8 (passes AttnImpl::Flash); Layer 1: interior TQ4/TqK8V4.
        for layer in [0usize, 1] {
            for tq in [1usize, 4, 8] {
                let off = (seq_len - tq) as u32;
                let q_f = det_vec(7300 + tq as u64, h * tq * d, 0.45);
                let qg = Array::from_slice(&q_f, &[1, h, tq, d], Device::Gpu)?.try_astype(dt)?;
                let qc = Array::from_slice(&q_f, &[1, h, tq, d], Device::Cpu)?.try_astype(dt)?;
                let g_bits = gp.try_attention_layer_with_mode(layer, &gs, &qg, scale, off, AttnImpl::Flash, ExecMode::Exact)?.to_bits()?;
                let c_bits = cp.try_attention_layer_with_mode(layer, &cs, &qc, scale, off, AttnImpl::Flash, ExecMode::Exact)?.to_bits()?;
                assert_eq!(g_bits, c_bits, "{qmode:?} {dt:?} L{layer} Tq={tq}: Exact Flash GPU != CPU");
            }
        }
    }

    // 3. Fast GPU Sealed KV (`SealedTq4`, `TqK4V2`, `TqK3V2`) accepts `AttnImpl::Flash` (0-ULP == Exact in Fast)
    //    and still refuses `ExecMode::Exact`.
    for qmode in [KvQuant::SealedTq4, KvQuant::TqK4V2, KvQuant::TqK3V2] {
        let (sh, shkv, sd, sbs) = (4usize, 2usize, 64usize, 64usize);
        let mut p1 = PagedKvPool::new_with_config(1, 4, shkv, sbs, sd, Dtype::BF16, Device::Gpu, Some(qmode), false)?;
        let mut p2 = PagedKvPool::new_with_config(1, 4, shkv, sbs, sd, Dtype::BF16, Device::Gpu, Some(qmode), false)?;
        let (mut s1, mut s2) = (p1.new_seq(), p2.new_seq());
        let q = Array::from_slice(&det_vec(8100, sh * 20 * sd, 0.3), &[1, sh, 20, sd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let k = Array::from_slice(&det_vec(8200, shkv * 20 * sd, 0.3), &[1, shkv, 20, sd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let v = Array::from_slice(&det_vec(8300, shkv * 20 * sd, 0.3), &[1, shkv, 20, sd], Device::Gpu)?.try_astype(Dtype::BF16)?;
        let o_flash = {
            let mut seqs = [&mut s1];
            let mut tx = p1.begin_batch_append(&mut seqs, &[20])?;
            let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &k, v: &v }], 0.125, AttnImpl::Flash, ExecMode::Fast)?;
            tx.commit_with_roots(&[&o[0]])?;
            o[0].to_bits()?
        };
        let o_exact = {
            let mut seqs = [&mut s2];
            let mut tx = p2.begin_batch_append(&mut seqs, &[20])?;
            let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &k, v: &v }], 0.125, AttnImpl::Exact, ExecMode::Fast)?;
            tx.commit_with_roots(&[&o[0]])?;
            o[0].to_bits()?
        };
        assert_eq!(o_flash, o_exact, "{qmode:?}: Fast sealed Flash != Exact");

        let mut s_bad = p1.new_seq();
        let mut seqs = [&mut s_bad];
        let mut tx = p1.begin_batch_append(&mut seqs, &[20])?;
        let err = tx.write_and_attend_layer(0, &[SlotQkv { q: &q, k: &k, v: &v }], 0.125, AttnImpl::Flash, ExecMode::Exact).unwrap_err();
        assert_eq!(err, Error::Unsupported("paged sealed KV requires Fast GPU execution".into()));
    }
    Ok(())
}

#[test]
fn paged_tq4_flash_oversize_prefill_uses_t2_exact() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    // 2 * hkv(16) * seq_len(2049) * d(512) * 4 B = 134,283,264 B > 128 MiB (`KV_PREFILL_SCRATCH`),
    // so Exact+Flash prefill (Tq=6) deterministically routes to `KvTq4AttentionPaged` (0-ULP == Exact).
    let (h, hkv, d, bs, seq_len, tq) = (16usize, 16usize, 512usize, 256usize, 2049usize, 6usize);
    let n_blks = seq_len.div_ceil(bs);
    let mut pool = PagedKvPool::new_with_config(1, n_blks, hkv, bs, d, Dtype::F32, Device::Gpu, Some(KvQuant::Tq4), false)?;
    let mut seq = pool.new_seq();
    let k = Array::from_slice(&det_vec(8801, hkv * seq_len * d, 0.2), &[1, hkv, seq_len, d], Device::Gpu)?;
    let v = Array::from_slice(&det_vec(8802, hkv * seq_len * d, 0.2), &[1, hkv, seq_len, d], Device::Gpu)?;
    {
        let mut tx = pool.begin_append(&mut seq, seq_len)?;
        tx.write_layer(0, &k, &v)?;
        tx.commit()?;
    }
    let q = Array::from_slice(&det_vec(8803, h * tq * d, 0.2), &[1, h, tq, d], Device::Gpu)?;
    let off = (seq_len - tq) as u32;
    let flash_bits = pool.try_attention_layer_with_mode(0, &seq, &q, 0.05, off, AttnImpl::Flash, ExecMode::Exact)?.to_bits()?;
    let exact_bits = pool.try_attention_layer_with_mode(0, &seq, &q, 0.05, off, AttnImpl::Exact, ExecMode::Exact)?.to_bits()?;
    assert_eq!(flash_bits, exact_bits, "oversize (>128 MiB) Exact+Flash TQ4 prefill must use KvTq4AttentionPaged");
    Ok(())
}

#[test]
fn paged_forward_model_flash_exact_0ulp_and_fast() -> Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = ALLOC_GATE.read().unwrap_or_else(|e| e.into_inner());

    let mut gm = tiny_gqa_model(Device::Gpu)?;
    let mut cm = tiny_gqa_model(Device::Cpu)?;
    gm.exec_mode = ExecMode::Exact;
    gm.attn_impl = AttnImpl::Flash;
    cm.exec_mode = ExecMode::Exact;
    cm.attn_impl = AttnImpl::Flash;

    // 1. Exact GPU == Exact CPU == contiguous LlamaModel::forward (all AttnImpl::Flash, 0-ULP).
    let mut gp = PagedKvPool::for_model(&gm, 16, 4, &KvCacheConfig::default())?;
    let mut cp = PagedKvPool::for_model(&cm, 16, 4, &KvCacheConfig::default())?;
    let (mut gs0, mut cs0) = (gp.new_seq(), cp.new_seq());
    let prompt = [1u32, 2, 3, 4, 5, 6];
    let g_pre = gm.forward_batch_tokens_paged(&mut gp, &mut [&mut gs0], &[&prompt], &[true])?;
    let c_pre = cm.forward_batch_tokens_paged(&mut cp, &mut [&mut cs0], &[&prompt], &[true])?;
    let mut contig_cache = cm.new_cache();
    let contig_pre = cm.forward(&prompt, &mut contig_cache, false)?.try_reshape(&[prompt.len(), cm.config.vocab_size])?;
    assert_eq!(g_pre[0].to_bits()?, c_pre[0].to_bits()?, "Exact Flash paged prefill GPU != CPU");
    assert_eq!(g_pre[0].to_bits()?, contig_pre.to_bits()?, "Exact Flash paged prefill != contiguous Flash");

    // Ragged B=2 decode + prefill with CoW fork: GPU == CPU 0-ULP.
    let (mut gs1, mut cs1) = (gs0.fork_prefix(6)?, cs0.fork_prefix(6)?);
    let g_dec = gm.forward_batch_tokens_paged(&mut gp, &mut [&mut gs0, &mut gs1], &[&[7], &[8, 9, 10]], &[false, true])?;
    let c_dec = cm.forward_batch_tokens_paged(&mut cp, &mut [&mut cs0, &mut cs1], &[&[7], &[8, 9, 10]], &[false, true])?;
    assert_eq!(g_dec[0].to_bits()?, c_dec[0].to_bits()?, "Exact Flash ragged slot 0 GPU != CPU");
    assert_eq!(g_dec[1].to_bits()?, c_dec[1].to_bits()?, "Exact Flash ragged slot 1 GPU != CPU");

    // 2. Fast GPU + AttnImpl::Flash on Standard (D=32 hits T2 Flash fallback cleanly).
    gm.exec_mode = ExecMode::Fast;
    let mut gs2 = gs0.fork()?;
    let fast_out = gm.forward_batch_tokens_paged(&mut gp, &mut [&mut gs2], &[&[11]], &[false])?;
    assert!(fast_out[0].to_vec()?.iter().all(|v| v.is_finite()));
    Ok(())
}
