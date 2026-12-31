//! First-device hardware correctness, artifact-provenance, RN midpoint, Layout F / core-matrix
//! one-hot, tail/canary/scratch-poison, and paired Exact 0-ULP parity (`--ignored --exact`).
//!
//! Run on an eligible CUDA GPU (`CC 9.0`, `10.0`, or `12.0`):
//! `cargo test -p rustymetal-kernels --features cuda --test cuda_sm_dispatch first_device -- --ignored --exact`

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub fn run_first_device() {
    use kernels::cuda_fast::{
        EmbeddedFastArtifact, FastArtifactSource, FastCompilerBackend, FastDenseF16Request,
        FastRegistry, LiveCudaFastBinder, LiveNvrtcBackend, prepare_and_bind_fast,
    };
    use kernels::metal::MTLSize;
    use kernels::metal::cuda::{
        CompiledArtifact, FastArchTarget, FastNvrtcFailure, FastPtxCache,
        NvrtcSuffixAcceptanceCache,
    };
    use kernels::{Context, MatmulParams};
    use reference::dtype::Dtype;
    use reference::linalg;

    struct PanicNvrtcBackend;
    impl FastCompilerBackend for PanicNvrtcBackend {
        fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure> {
            panic!("prebuilt-without-NVRTC run must never call NVRTC::version");
        }
        fn identity(&mut self) -> Option<String> {
            panic!("prebuilt-without-NVRTC run must never call NVRTC::identity");
        }
        fn compile_ptx(
            &mut self,
            _: &str,
            _: &str,
            _: &[String],
            _: &str,
        ) -> Result<CompiledArtifact, FastNvrtcFailure> {
            panic!("prebuilt-without-NVRTC run must never call NVRTC::compile_ptx");
        }
    }

    let ctx = Context::new().expect("CUDA Context::new");
    let caps = ctx.device.fast_context_caps().clone();
    let (maj, min) = (caps.sm_major.expect("sm_major"), caps.sm_minor.expect("sm_minor"));
    let target = FastArchTarget::from_cc(maj, min)
        .unwrap_or_else(|| panic!("first_device requires CC 9.0, 10.0, or 12.0 (got {maj}.{min})"));
    let embedded = EmbeddedFastArtifact::from_build_manifest();
    let registry = FastRegistry::for_qualification();
    let canary_elems = 64usize;
    let canary_val: u16 = 0xDEAD;

    let ref_matmul_f16 = |m: usize, n: usize, k: usize, a_bits: &[u16], b_bits: &[u16]| -> (Vec<f32>, Vec<u16>) {
        let a_ref: Vec<f32> = a_bits.iter().map(|&h| Dtype::F16.load(h as u32)).collect();
        let b_ref: Vec<f32> = b_bits.iter().map(|&h| Dtype::F16.load(h as u32)).collect();
        let mut f32_out = vec![0.0f32; m * n];
        let mut f16_out = vec![0u16; m * n];
        for r in 0..m {
            for c in 0..n {
                let v = linalg::dot_chain(k, |kk| a_ref[r * k + kk], |kk| b_ref[kk * n + c]);
                f32_out[r * n + c] = v;
                f16_out[r * n + c] = Dtype::F16.store(v) as u16;
            }
        }
        (f32_out, f16_out)
    };

    let run_exact_c4 = |m: usize, n: usize, k: usize, a_buf: &kernels::metal::Buffer, b_buf: &kernels::metal::Buffer| -> Vec<u16> {
        let pipe = ctx.pipeline("matmul_f16").expect("C4 Exact matmul_f16 pipeline");
        let c_buf = ctx.buffer(&vec![0u16; m * n]).expect("alloc Exact C");
        let mp = MatmulParams {
            a_rs: k as i64,
            a_cs: 1,
            a_bs: (m * k) as i64,
            a_off: 0,
            b_rs: n as i64,
            b_cs: 1,
            b_bs: (k * n) as i64,
            b_off: 0,
            m: m as u32,
            n: n as u32,
            k: k as u32,
            batch: 1,
        };
        let grid = MTLSize::new(n.div_ceil(MatmulParams::TILE_N), m.div_ceil(MatmulParams::TILE_M), 1);
        let block = MTLSize::new(MatmulParams::THREADS_X, MatmulParams::THREADS_Y, 1);
        ctx.run(|enc| {
            enc.set_pipeline(&pipe);
            enc.set_buffer(0, a_buf, 0);
            enc.set_buffer(1, b_buf, 0);
            enc.set_buffer(2, &c_buf, 0);
            enc.set_bytes(3, &mp.to_bytes());
            enc.dispatch_threadgroups(grid, block);
            Ok(())
        })
        .expect("Exact C4 matmul_f16 GPU run");
        c_buf.to_vec::<u16>(0, m * n).expect("read Exact C")
    };

    let run_fast_with = |m: usize,
                         n: usize,
                         k: usize,
                         a_buf: &kernels::metal::Buffer,
                         b_buf: &kernels::metal::Buffer,
                         emb: &[EmbeddedFastArtifact],
                         comp: &mut dyn FastCompilerBackend,
                         acc: &NvrtcSuffixAcceptanceCache,
                         cache: Option<&FastPtxCache>|
     -> (Vec<u16>, Option<FastArtifactSource>, Option<String>) {
        let init_c = vec![canary_val; m * n + canary_elems];
        let c_buf = ctx.buffer(&init_c).expect("alloc Fast C");
        let mut req = FastDenseF16Request::contiguous_f16(m, n, k);
        req.a_addr = a_buf.gpu_address();
        req.b_addr = b_buf.gpu_address();
        req.c_addr = c_buf.gpu_address();
        let mut src_out = None;
        let mut dig_out = None;
        struct DynBackend<'a>(&'a mut dyn FastCompilerBackend);
        impl FastCompilerBackend for DynBackend<'_> {
            fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure> {
                self.0.version()
            }
            fn identity(&mut self) -> Option<String> {
                self.0.identity()
            }
            fn compile_ptx(
                &mut self,
                name: &str,
                source: &str,
                args: &[String],
                target: &str,
            ) -> Result<CompiledArtifact, FastNvrtcFailure> {
                self.0.compile_ptx(name, source, args, target)
            }
        }
        let mut wrapped = DynBackend(comp);
        ctx.run(|enc| {
            let mut binder = LiveCudaFastBinder { device: &ctx.device, encoder: enc };
            let plan = prepare_and_bind_fast(
                &registry,
                &caps,
                &req,
                emb,
                &mut wrapped,
                acc,
                cache,
                &mut binder,
            )
            .expect("checked Fast bind");
            assert_eq!(plan.diagnostic.stable_line(), target.auto_code());
            src_out = plan.artifact_source;
            dig_out = plan.artifact_digest;
            enc.set_buffer(0, a_buf, 0);
            enc.set_buffer(1, b_buf, 0);
            enc.set_buffer(2, &c_buf, 0);
            enc.set_bytes(3, &plan.geometry.params.to_bytes());
            enc.dispatch_threadgroups(plan.geometry.grid, plan.geometry.block);
            Ok(())
        })
        .expect("Fast GPU run");
        let out = c_buf.to_vec::<u16>(0, m * n + canary_elems).expect("read Fast C");
        assert!(out[m * n..].iter().all(|&v| v == canary_val), "canary overrun for {m}x{n}x{k}");
        (out[..m * n].to_vec(), src_out, dig_out)
    };

    // 1. Separately forced prebuilt-without-NVRTC verification (when embedded entry is present).
    if let Some(entry) = embedded.iter().find(|e| e.full_suffix == target.sm_target()) {
        let a_bits = vec![0x3c00u16; 64 * 16];
        let b_bits = vec![0x3c00u16; 16 * 64];
        let a_buf = ctx.buffer(&a_bits).expect("alloc A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc B");
        let mut no_nvrtc = PanicNvrtcBackend;
        let (out, src, dig) = run_fast_with(
            64,
            64,
            16,
            &a_buf,
            &b_buf,
            &embedded,
            &mut no_nvrtc,
            &NvrtcSuffixAcceptanceCache::new(),
            None,
        );
        assert_eq!(src, Some(FastArtifactSource::EmbeddedNativeCubin));
        assert_eq!(dig.as_deref(), Some(entry.sha256_hex.as_str()));
        assert!(out.iter().all(|&h| h == Dtype::F16.store(16.0) as u16));
    }

    // 2. Separately forced JIT run (embedded = &[], fresh temp FastPtxCache): assert NVRTC compile
    // on 1st run and disk cache hit with identical digest on 2nd run.
    let jit_cache_dir = std::env::temp_dir().join(format!("rmx-s2-device-jit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&jit_cache_dir);
    let jit_cache = FastPtxCache::open(&jit_cache_dir).expect("open temp FastPtxCache");
    let jit_acc = NvrtcSuffixAcceptanceCache::new();
    let mut live_nvrtc = LiveNvrtcBackend::new();

    // 3. Single-tile one-hot row/col witness (64x64x16) covering all 4 warp partitions (rows 0..63),
    // all 4 16-col chunks (cols 0..63), and active K lanes on BOTH sides of K=8 (k=3 and k=11).
    {
        let (m, n, k) = (64usize, 64usize, 16usize);
        let mut a_bits = vec![0u16; m * k];
        let mut b_bits = vec![0u16; k * n];
        for r in 0..m {
            a_bits[r * k + 3] = Dtype::F16.store((r + 1) as f32 * 0.25) as u16;
            a_bits[r * k + 11] = Dtype::F16.store((r + 1) as f32 * 0.125) as u16;
        }
        for c in 0..n {
            b_bits[3 * n + c] = Dtype::F16.store(1.0 + (c % 7) as f32 * 0.25) as u16;
            b_bits[11 * n + c] = Dtype::F16.store(0.5 + (c / 16) as f32 * 0.25) as u16;
        }
        let (_, want_bits) = ref_matmul_f16(m, n, k, &a_bits, &b_bits);
        let a_buf = ctx.buffer(&a_bits).expect("alloc onehot A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc onehot B");
        let (out1, src1, dig1) =
            run_fast_with(m, n, k, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        assert_eq!(src1, Some(FastArtifactSource::NvrtcCompiledPtx));
        assert!(dig1.as_ref().is_some_and(|d| d.len() == 64));
        let (out2, src2, dig2) =
            run_fast_with(m, n, k, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        assert_eq!(src2, Some(FastArtifactSource::FastDiskCachePtx));
        assert_eq!(dig2, dig1);
        assert_eq!(out1, out2, "one-hot 0-ULP repeat determinism");
        assert_eq!(out1, want_bits, "64x64x16 one-hot Layout F / K-major core-matrix mismatch");
        let exact_bits = run_exact_c4(m, n, k, &a_buf, &b_buf);
        assert_eq!(exact_bits, want_bits, "C4 Exact 0-ULP bit parity mismatch on one-hot");
    }

    // 4. Directed RN midpoint tie witness: 1.0 (0x3c00) * 1.0 + 3*2^-11 (0x1600) * 1.0 -> 0x3c02.
    {
        let a_bits = vec![0x3c00u16, 0x1600u16];
        let b_bits = vec![0x3c00u16, 0x3c00u16];
        let a_buf = ctx.buffer(&a_bits).expect("alloc rn A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc rn B");
        let (fast_bits, _, _) =
            run_fast_with(1, 1, 2, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        let exact_bits = run_exact_c4(1, 1, 2, &a_buf, &b_buf);
        assert_eq!(fast_bits, vec![0x3c02u16], "Fast RN midpoint tie must round to even 0x3c02");
        assert_eq!(exact_bits, vec![0x3c02u16], "Exact RN midpoint tie must round to even 0x3c02");
    }

    // 5. Poisoned-scratch + ragged K<8 (7x9x5) & K>=8 (17x19x23, 65x67x35) + paired Exact 0-ULP parity.
    {
        let poison_a = ctx.buffer(&vec![Dtype::F16.store(16.0) as u16; 64 * 16]).expect("poison A");
        let poison_b = ctx.buffer(&vec![Dtype::F16.store(-16.0) as u16; 16 * 64]).expect("poison B");
        let _ = run_fast_with(64, 64, 16, &poison_a, &poison_b, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
    }
    for &(m, n, k) in &[(7usize, 9usize, 5usize), (17, 19, 23), (65, 67, 35)] {
        let a_bits: Vec<u16> = (0..m * k)
            .map(|i| Dtype::F16.store((((i * 37 + 11) % 29) as f32 - 14.0) * 0.03125) as u16)
            .collect();
        let b_bits: Vec<u16> = (0..k * n)
            .map(|i| Dtype::F16.store((((i * 53 + 7) % 31) as f32 - 15.0) * 0.03125) as u16)
            .collect();
        let (want_f32, want_bits) = ref_matmul_f16(m, n, k, &a_bits, &b_bits);
        let a_buf = ctx.buffer(&a_bits).expect("alloc A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc B");

        let exact_bits = run_exact_c4(m, n, k, &a_buf, &b_buf);
        assert_eq!(exact_bits, want_bits, "C4 Exact 0-ULP bit parity failed for {m}x{n}x{k}");

        let (out1, _, _) =
            run_fast_with(m, n, k, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        let (out2, _, _) =
            run_fast_with(m, n, k, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        assert_eq!(out1, out2, "non-deterministic Fast repeat for {m}x{n}x{k}");
        for (i, (&got_h, &w)) in out1.iter().zip(&want_f32).enumerate() {
            let g = Dtype::F16.load(got_h as u32);
            assert!(g.is_finite(), "non-finite output at {i}: got={g} want={w}");
            let diff = (g - w).abs();
            assert!(diff <= 5e-3 + 5e-3 * w.abs(), "shape {m}x{n}x{k} idx {i}: got={g} want={w} diff={diff}");
        }
    }

    // 6. Directed special-value witnesses: cancellation, subnormal, signed-zero, near-overflow, nonfinite.
    let special_cases: [(&str, Vec<u16>, Vec<u16>, fn(u16) -> bool); 5] = [
        ("cancellation", vec![0x5000, 0xd000, 0x3400], vec![0x3c00, 0x3c00, 0x3c00], |h| h == 0x3400),
        ("subnormal", vec![0x0001, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0x0001),
        ("signed_zero", vec![0x8000, 0x0000], vec![0x3c00, 0x3c00], |h| (h & 0x7fff) == 0),
        ("near_overflow", vec![0x7bff, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0x7bff),
        ("nonfinite_nan", vec![0x7e00, 0x3c00], vec![0x3c00, 0x3c00], |h| (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0),
    ];
    for (label, a_bits, b_bits, pred) in special_cases {
        let k = a_bits.len();
        let a_buf = ctx.buffer(&a_bits).expect("alloc special A");
        let b_buf = ctx.buffer(&b_bits).expect("alloc special B");
        let (fast_bits, _, _) =
            run_fast_with(1, 1, k, &a_buf, &b_buf, &[], &mut live_nvrtc, &jit_acc, Some(&jit_cache));
        assert!(pred(fast_bits[0]), "special-value witness {label} failed: got {:#06x}", fast_bits[0]);
    }
    let _ = std::fs::remove_dir_all(&jit_cache_dir);
}

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub fn run_first_device() {
    panic!("first_device requires a Linux/Windows CUDA host built with --features cuda");
}
