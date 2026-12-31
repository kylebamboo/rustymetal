//! First-device hardware correctness, tail/canary, and Exact firewall parity (`--ignored --exact`).
//!
//! Run on an eligible CUDA GPU (`CC 9.0`, `10.0`, or `12.0`):
//! `cargo test -p rustymetal-kernels --features cuda --test cuda_sm_dispatch first_device -- --ignored --exact`

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub fn run_first_device() {
    use kernels::Context;
    use kernels::cuda_fast::{
        EmbeddedFastArtifact, FastDenseF16Request, FastRegistry, LiveCudaFastBinder,
        LiveNvrtcBackend, prepare_and_bind_fast,
    };
    use kernels::metal::cuda::{FastArchTarget, FastPtxCache, NvrtcSuffixAcceptanceCache};
    use reference::dtype::Dtype;
    use reference::linalg;

    let ctx = Context::new().expect("CUDA Context::new");
    let caps = ctx.device.fast_context_caps().clone();
    let (maj, min) = (
        caps.sm_major.expect("sm_major"),
        caps.sm_minor.expect("sm_minor"),
    );
    let target = FastArchTarget::from_cc(maj, min)
        .unwrap_or_else(|| panic!("first_device requires CC 9.0, 10.0, or 12.0 (got {maj}.{min})"));
    let embedded = EmbeddedFastArtifact::from_build_manifest();
    let acceptance = NvrtcSuffixAcceptanceCache::new();
    let fast_cache = FastPtxCache::open_default();
    let registry = FastRegistry::for_qualification();
    let mut compiler = LiveNvrtcBackend::new();

    // Full tile + ragged M/N/K tail shapes with canary output guard bands.
    let shapes = [(64usize, 64usize, 16usize), (17, 19, 23), (65, 67, 35)];
    for &(m, n, k) in &shapes {
        let a_f32: Vec<f32> = (0..m * k)
            .map(|i| (((i * 37 + 11) % 29) as f32 - 14.0) * 0.03125)
            .collect();
        let b_f32: Vec<f32> = (0..k * n)
            .map(|i| (((i * 53 + 7) % 31) as f32 - 15.0) * 0.03125)
            .collect();
        let a_bits: Vec<u16> = a_f32.iter().map(|&v| Dtype::F16.store(v) as u16).collect();
        let b_bits: Vec<u16> = b_f32.iter().map(|&v| Dtype::F16.store(v) as u16).collect();
        let a_ref: Vec<f32> = a_bits.iter().map(|&h| Dtype::F16.load(h as u32)).collect();
        let b_ref: Vec<f32> = b_bits.iter().map(|&h| Dtype::F16.load(h as u32)).collect();

        // Reference oracle on identical F16 inputs via `reference::linalg::dot_chain`.
        let mut want = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                want[r * n + c] =
                    linalg::dot_chain(k, |kk| a_ref[r * k + kk], |kk| b_ref[kk * n + c]);
            }
        }

        let a_buf = ctx.buffer(&a_bits).expect("alloc A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc B");
        let canary_elems = 64usize;
        let canary_val: u16 = 0xDEAD;
        let init_c = vec![canary_val; m * n + canary_elems];
        let c_buf1 = ctx.buffer(&init_c).expect("alloc C1");
        let c_buf2 = ctx.buffer(&init_c).expect("alloc C2");

        let mut req = FastDenseF16Request::contiguous_f16(m, n, k);
        req.a_addr = a_buf.gpu_address();
        req.b_addr = b_buf.gpu_address();
        req.c_addr = c_buf1.gpu_address();

        let mut run_once = |c_buf: &kernels::metal::Buffer| -> Vec<u16> {
            let mut r = req.clone();
            r.c_addr = c_buf.gpu_address();
            ctx.run(|enc| {
                let mut binder = LiveCudaFastBinder { device: &ctx.device, encoder: enc };
                let plan = prepare_and_bind_fast(
                    &registry,
                    &caps,
                    &r,
                    &embedded,
                    &mut compiler,
                    &acceptance,
                    fast_cache.as_ref(),
                    &mut binder,
                )
                .expect("checked Fast bind");
                assert_eq!(plan.diagnostic.stable_line(), target.auto_code());
                enc.set_buffer(0, &a_buf, 0);
                enc.set_buffer(1, &b_buf, 0);
                enc.set_buffer(2, c_buf, 0);
                enc.set_bytes(3, &plan.geometry.params.to_bytes());
                enc.dispatch_threadgroups(plan.geometry.grid, plan.geometry.block);
                Ok(())
            })
            .expect("GPU run");
            c_buf.to_vec::<u16>(0, m * n + canary_elems).expect("read C")
        };

        let out1 = run_once(&c_buf1);
        let out2 = run_once(&c_buf2);
        // 0-ULP repeat determinism on identical artifact/inputs.
        assert_eq!(out1, out2, "non-deterministic Fast repeat for {m}x{n}x{k}");
        // Canary guard band untouched.
        assert!(
            out1[m * n..].iter().all(|&v| v == canary_val),
            "canary overrun for {m}x{n}x{k}"
        );
        // Dense F16 tolerance: |got - ref| <= 5e-3 + 5e-3 * |ref|.
        for (i, (&got_h, &w)) in out1[..m * n].iter().zip(&want).enumerate() {
            let g = Dtype::F16.load(got_h as u32);
            assert!(g.is_finite(), "non-finite output at {i}: got={g} want={w}");
            let diff = (g - w).abs();
            assert!(
                diff <= 5e-3 + 5e-3 * w.abs(),
                "shape {m}x{n}x{k} idx {i}: got={g} want={w} diff={diff}"
            );
        }
    }
}

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub fn run_first_device() {
    panic!("first_device requires a Linux/Windows CUDA host built with --features cuda");
}
