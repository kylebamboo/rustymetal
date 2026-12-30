use kernels::metal::{MTLSize, autorelease_pool};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight};

#[test]
fn t1_gguf_mm16_q3k_zero_with_max_f16_scale() {
    // All hmask bits set and all low crumbs zero produce q = 0. Stored s = 0
    // makes the f32 scale -32 * 65504, too large for half precision.
    let mut block = [0u8; 110];
    block[..32].fill(0xff);
    block[108..].copy_from_slice(&0x7bffu16.to_le_bytes());
    let (m, n, k) = (8u32, 3u32, 256u32);
    let raw = block.repeat(n as usize);
    let x = vec![1.0f32; (m * k) as usize];
    let w = GgufWeight::from_blocks(
        &raw,
        GgufFormat::Q3K,
        &[n as usize, k as usize],
        Device::Gpu,
    )
    .unwrap();
    let xa = Array::from_slice(&x, &[m as usize, k as usize], Device::Gpu).unwrap();
    let exact = xa.try_gguf_matmul(&w).unwrap().to_bits().unwrap();
    assert_eq!(exact, vec![0; (m * n) as usize]);
    assert_q3k_mm16_bits(&raw, &x, m, n, k, &exact);
    assert_eq!(
        xa.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap(),
        exact
    );
}

#[test]
fn t1_gguf_q3k_second_block_qmv_and_mm16() {
    let mut first = [0u8; 110];
    first[..32].fill(0xff);
    // Element 0 has hb = 1 and s = 33, so its weight is just the low crumb.
    first[96] = 1;
    first[104] = 2;
    first[108..].copy_from_slice(&0x3c00u16.to_le_bytes());
    let mut second = first;
    second[32] = 1;

    let (m, n, k) = (8u32, 3u32, 512u32);
    let raw = [first, second].as_flattened().repeat(n as usize);
    let w = GgufWeight::from_blocks(
        &raw,
        GgufFormat::Q3K,
        &[n as usize, k as usize],
        Device::Gpu,
    )
    .unwrap();
    let mut row = [0.0f32; 512];
    row[256] = 1.0;
    let xa = Array::from_slice(&row, &[1, k as usize], Device::Gpu).unwrap();
    let exact = xa.try_gguf_matmul(&w).unwrap().to_bits().unwrap();
    assert_eq!(exact, vec![1.0f32.to_bits(); n as usize]);
    assert_eq!(
        xa.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap(),
        exact,
        "QMV must read the low crumb from Q3_K block 1"
    );
    assert_q3k_mm16_bits(
        &raw,
        &row.repeat(m as usize),
        m,
        n,
        k,
        &exact.repeat(m as usize),
    );
}

fn assert_q3k_mm16_bits(raw: &[u8], x: &[f32], m: u32, n: u32, k: u32, exact: &[u32]) {
    // Select the production mm16 entry point directly so no capability- or
    // shape-triggered fallback can satisfy the assertion.
    let ctx = rustymetal::context().unwrap();
    if ctx.caps.simdgroup_f16_f32 {
        let pso = ctx.pipeline("t1_gguf_mm16_q3_k_f32").unwrap();
        let a = ctx.buffer(x).unwrap();
        let words: Vec<_> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| u16::from_le_bytes(b))
            .collect();
        let qs = ctx.buffer(&words).unwrap();
        let out = ctx.buffer(&vec![u32::MAX; (m * n) as usize]).unwrap();
        let mut params = [0u8; 48];
        let (dims, strides) = params.split_at_mut(16);
        for (bytes, dim) in dims.as_chunks_mut::<4>().0.iter_mut().zip([m, n, k, 1]) {
            *bytes = dim.to_ne_bytes();
        }
        for (bytes, stride) in
            strides
                .as_chunks_mut::<8>()
                .0
                .iter_mut()
                .zip([i64::from(m * k), i64::from(k), 1, 0])
        {
            *bytes = stride.to_ne_bytes();
        }
        autorelease_pool(|| {
            let cb = ctx.queue.command_buffer().unwrap();
            let enc = cb.compute_encoder().unwrap();
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &a, 0);
            enc.set_buffer(1, &qs, 0);
            enc.set_buffer(2, &qs, 0);
            enc.set_buffer(3, &out, 0);
            enc.set_bytes(4, &params);
            enc.dispatch_threadgroups(MTLSize::new(1, 1, 1), MTLSize::x(128));
            enc.end_encoding();
            cb.commit_and_wait().unwrap();
        });
        assert_eq!(out.to_vec::<u32>(0, exact.len()).unwrap(), exact);
    }
}

#[test]
fn t1_gguf_q2k_q3k_massive_activation_zero_weights() {
    // Q2_K has q=3, sc=5, min=15 and d=dmin=0x3d55. Each reconstructed
    // weight is exactly zero, but a factored dot can round a nonzero residual.
    // Q3_K has q=0 because its high mask is set and its low crumbs are zero.
    let mut q2 = [0xf5u8; 84];
    q2[16..80].fill(0xff);
    q2[80..84].copy_from_slice(&[0x55, 0x3d, 0x55, 0x3d]);
    let mut q3 = [0u8; 110];
    q3[..32].fill(0xff);
    q3[108..].copy_from_slice(&0x3c00u16.to_le_bytes());
    let x: Vec<f32> = (0..512)
        .map(|i| if i % 7 == 0 { -1e4 } else { 1e4 })
        .collect();
    let a = Array::from_slice(&x, &[1, 512], Device::Gpu).unwrap();
    for (fmt, block) in [
        (GgufFormat::Q2K, q2.as_slice()),
        (GgufFormat::Q3K, q3.as_slice()),
    ] {
        let w = GgufWeight::from_blocks(&block.repeat(6), fmt, &[3, 512], Device::Gpu).unwrap();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let a = a.astype(dt);
            let got = a.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
            assert_eq!(got, vec![0; 3], "{fmt:?} {dt:?}");
            assert_eq!(got, a.try_gguf_matmul(&w).unwrap().to_bits().unwrap());
        }
    }
}

fn fixture(fmt: GgufFormat) -> Vec<u8> {
    let mut raw = vec![0u8; 6 * fmt.block_bytes()];
    for (i, b) in raw.chunks_exact_mut(fmt.block_bytes()).enumerate() {
        match fmt {
            GgufFormat::Q2K => {
                b[..16].fill(0x12);
                b[16..80].fill([0xe4, 0x1b, 0x2d][i % 3]);
                b[80..].copy_from_slice(&[0x00, 0x24, 0x00, 0x24]);
            }
            GgufFormat::Q3K => {
                b[..32].fill([0x26, 0xa3, 0xe4][i % 3]);
                b[32..96].fill([0xe4, 0x1b, 0x2d][i % 3]);
                b[96..104].fill([0x51, 0xa8, 0x31][i % 3]);
                b[104..108].fill(0x55);
                b[108..].copy_from_slice(&0x2400u16.to_le_bytes());
            }
            _ => unreachable!(),
        }
    }
    raw
}

#[test]
fn t1_gguf_q2k_f16_bucket_act_pairs_match_singletons() {
    let dev = Device::Gpu;
    let fmt = GgufFormat::Q2K;
    let (e, n, k, rows) = (8, 3, 768, 32);
    // 32 routed rows meets the default bucket minimum and E * 4 selects QMV.
    // Include an odd output column and more than one K iteration per lane.
    let _thresholds =
        rustymetal::T1ThresholdsGuard::new(rustymetal::T1Thresholds::DEFAULT).unwrap();
    let mut raw = fixture(fmt).repeat(e * n * (k / 256) / 6);
    for (row, blocks) in raw
        .chunks_exact_mut(fmt.block_bytes() * (k / 256))
        .enumerate()
    {
        let scale = (0x2400 + 0x80 * row as u16).to_le_bytes();
        for block in blocks.chunks_exact_mut(fmt.block_bytes()) {
            block[80..82].copy_from_slice(&scale);
        }
    }
    let gate = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], dev).unwrap();
    raw.rotate_left(fmt.block_bytes());
    let up = GgufWeight::from_blocks(&raw, fmt, &[e, n, k], dev).unwrap();
    let mut rng = reference::rng::Rng::new(0x2b17);
    let x: Vec<_> = (0..rows * k).map(|_| rng.uniform(-0.25, 0.25)).collect();
    let a = Array::from_slice(&x, &[rows, 1, k], dev)
        .unwrap()
        .astype(Dtype::F16);
    let lengths = [1, 2, 3, 4, 5, 7, 4, 5];
    let mut ids: Vec<_> = lengths
        .iter()
        .enumerate()
        .flat_map(|(expert, &len)| std::iter::repeat_n(expert as u32, len))
        .collect();
    ids.push(e as u32);
    let idx = Array::from_indices(&ids, &[rows, 1], dev).unwrap();
    let fast = |idx: &Array| a.try_fast_gather_gguf_swiglu(idx, &gate, &up).unwrap();
    let y = fast(&idx);
    assert!(
        rustymetal::graph_stats(&[&y])
            .iter()
            .any(|(name, _)| name == "FastGatherGgufAct")
    );
    let got = y.to_bits().unwrap();
    assert_eq!(got.len(), rows * n);
    assert_eq!(got, fast(&idx).to_bits().unwrap());
    assert_eq!(got[(rows - 1) * n..], [0x7e00; 3]);

    let exact = a
        .try_gather_gguf_swiglu(&idx, &gate, &up)
        .unwrap()
        .to_vec()
        .unwrap();
    assert_eq!(exact.len(), got.len());
    for (&bits, &want) in got.iter().zip(&exact).take((rows - 1) * n) {
        let value = Dtype::F16.load(bits);
        assert!(value.is_finite() && want.is_finite());
        assert!((value - want).abs() <= 6e-2_f32.max(3e-2 * want.abs()));
    }
    for pos in 0..7 {
        let mut singletons = vec![e as u32; rows];
        let mut first = 0;
        for (expert, len) in lengths.into_iter().enumerate() {
            if pos < len {
                singletons[first + pos] = expert as u32;
            }
            first += len;
        }
        let idx = Array::from_indices(&singletons, &[rows, 1], dev).unwrap();
        let single = fast(&idx).to_bits().unwrap();
        for (row, &id) in singletons
            .iter()
            .enumerate()
            .filter(|(_, id)| **id < e as u32)
        {
            let span = row * n..(row + 1) * n;
            assert_eq!(got[span.clone()], single[span], "row {row}, expert {id}");
        }
    }
}

#[test]
fn t1_gguf_q2k_q3k_verbatim_schedule_and_split_parity() {
    let dev = Device::Gpu;
    let row: Vec<f32> = (0..256).map(|i| [0.125, -0.25, 0.5][i % 3]).collect();
    let a = Array::from_slice(&row.repeat(8), &[8, 256], dev).unwrap();
    let routes = Array::from_indices(&[1, 0, 2, 1, 0, 2, 1, 2], &[8, 1], dev).unwrap();
    for fmt in [GgufFormat::Q2K, GgufFormat::Q3K] {
        let raw = fixture(fmt);
        let width = fmt.block_bytes();
        let w = GgufWeight::from_blocks(&raw[..3 * width], fmt, &[3, 256], dev).unwrap();
        let fused = GgufWeight::from_blocks(&raw, fmt, &[3, 2, 256], dev).unwrap();
        let parts = fused.try_split_expert_rows(&[1, 1]).unwrap();
        for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let a = a.astype(dt);
            let one = a.try_slice(0, 0, 1).unwrap();
            let qmv = one.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
            let gemm = a.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap();
            // These dyadic fixtures have exactly representable f32 products and sums.
            assert_eq!(
                qmv,
                one.try_gguf_matmul(&w).unwrap().to_bits().unwrap(),
                "{fmt:?} {dt:?}"
            );
            assert_eq!(gemm, qmv.repeat(8), "{fmt:?} {dt:?}");
            assert_eq!(gemm, a.try_fast_gguf_matmul(&w).unwrap().to_bits().unwrap());

            let ma = a.try_reshape(&[8, 1, 256]).unwrap();
            for (half, part) in parts.iter().enumerate() {
                let own: Vec<_> = raw
                    .chunks_exact(2 * width)
                    .flat_map(|b| b[half * width..(half + 1) * width].iter().copied())
                    .collect();
                let owned = GgufWeight::from_blocks(&own, fmt, &[3, 1, 256], dev).unwrap();
                let got = ma
                    .try_fast_gather_gguf_matmul(&routes, part)
                    .unwrap()
                    .to_bits()
                    .unwrap();
                assert_eq!(
                    got,
                    ma.try_fast_gather_gguf_matmul(&routes, &owned)
                        .unwrap()
                        .to_bits()
                        .unwrap()
                );
                assert_eq!(
                    got,
                    ma.try_gather_gguf_matmul(&routes, &owned)
                        .unwrap()
                        .to_bits()
                        .unwrap()
                );
                let single = ma.try_slice(0, 0, 1).unwrap();
                let first_route = routes.try_slice(0, 0, 1).unwrap();
                assert_eq!(
                    got[..1],
                    single
                        .try_fast_gather_gguf_matmul(&first_route, part)
                        .unwrap()
                        .to_bits()
                        .unwrap()
                );
            }
        }
    }
}

#[test]
fn t1_gguf_q2k_q3k_matches_exact_within_contract() {
    let dev = Device::Gpu;
    let mut rng = reference::rng::Rng::new(0x2331);
    let x: Vec<_> = (0..8 * 256).map(|_| rng.uniform(-1.0, 1.0)).collect();
    let a = Array::from_slice(&x, &[8, 256], dev).unwrap();
    let routes = Array::from_indices(&[1, 0, 2, 1, 0, 2, 1, 2], &[8, 1], dev).unwrap();
    for fmt in [GgufFormat::Q2K, GgufFormat::Q3K] {
        let raw = fixture(fmt);
        let w = GgufWeight::from_blocks(&raw, fmt, &[6, 256], dev).unwrap();
        let experts = GgufWeight::from_blocks(&raw, fmt, &[3, 2, 256], dev).unwrap();
        let weights = w.try_dequantize(Dtype::F32).unwrap().to_vec().unwrap();
        for (dt, qmv, gemm, moe) in [
            (Dtype::F32, 2e-5, (1e-2_f32, 5e-3), (2e-2_f32, 1e-2)),
            (Dtype::F16, 2e-3, (1e-2_f32, 5e-3), (6e-2_f32, 3e-2)),
            (Dtype::BF16, 1.6e-2, (3e-2_f32, 2.5e-2), (6e-2_f32, 3e-2)),
        ] {
            let a = a.astype(dt);
            let one = a.try_slice(0, 0, 1).unwrap();
            let xr = one.to_vec().unwrap();
            let want = one.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
            let got = one.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
            for ((got, want), row) in got.into_iter().zip(want).zip(weights.as_chunks::<256>().0) {
                let scale = xr.iter().zip(row).map(|(x, w)| (x * w).abs()).sum::<f32>();
                assert!(
                    (got - want).abs() <= qmv * scale,
                    "{fmt:?} {dt:?} QMV: {got} vs {want}"
                );
            }

            let want = a.try_gguf_matmul(&w).unwrap().to_vec().unwrap();
            let got = a.try_fast_gguf_matmul(&w).unwrap().to_vec().unwrap();
            for (got, want) in got.into_iter().zip(want) {
                assert!(
                    (got - want).abs() <= gemm.0.max(gemm.1 * want.abs()),
                    "{fmt:?} {dt:?} GEMM: {got} vs {want}"
                );
            }

            let ma = a.try_reshape(&[8, 1, 256]).unwrap();
            let want = ma
                .try_gather_gguf_matmul(&routes, &experts)
                .unwrap()
                .to_vec()
                .unwrap();
            let got = ma
                .try_fast_gather_gguf_matmul(&routes, &experts)
                .unwrap()
                .to_vec()
                .unwrap();
            for (got, want) in got.into_iter().zip(want) {
                assert!(
                    (got - want).abs() <= moe.0.max(moe.1 * want.abs()),
                    "{fmt:?} {dt:?} MoE: {got} vs {want}"
                );
            }
        }
    }
}
