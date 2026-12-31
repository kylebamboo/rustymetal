//! Split first-device hardware qualification gates (`--ignored --exact`):
//! - `first_device_native`: strictly no-NVRTC native embedded CUBIN gate (fails if absent).
//! - `first_device_jit`: forced NVRTC JIT + `FastPtxCache` gate verifying compiled-byte digest.
//! - `first_device`: runs BOTH `first_device_jit` and `first_device_native` unconditionally
//!   (fails if native embedded CUBINs are absent). On single-mode qualification hosts (e.g., a
//!   no-NVRTC native-only host or a generic C6 build without embedded suffix CUBINs), run
//!   `first_device_native` or `first_device_jit` directly with `-- --ignored --exact`.
//!
//! Paired Exact `--full` qualification command (run before and after Fast activation under the
//! same `--cuda-image` mode; `first_device_*` defaults to `Route::Default` and supports in-process
//! `RUSTYMETAL_CUDA_EXACT_IMAGE=default|embedded|nvrtc`, while `ptx-jit` must run via standalone
//! `fpcheck` so `CUDA_FORCE_PTX_JIT=1` / `CUDA_DISABLE_PTX_JIT=0` never affect native Fast CUBINs):
//! `cargo run --release -p rustymetal-kernels --features cuda --bin fpcheck -- --cuda-image <embedded|ptx-jit|nvrtc> --full`

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
mod live {
    use kernels::cuda_embed::build_support::sha256_hex;
    use kernels::cuda_fast::{
        EmbeddedFastArtifact, FastArtifactSource, FastCompilerBackend, FastDenseF16Request,
        FastRegistry, LiveCudaFastBinder, LiveNvrtcBackend, prepare_and_bind_fast,
    };
    use kernels::metal::MTLSize;
    use kernels::metal::cuda::{
        CompiledArtifact, FastArchTarget, FastNvrtcFailure, FastPtxCache,
        NvrtcSuffixAcceptanceCache,
    };
    use kernels::probe::{CudaSymbolProvenance, cuda_context, cuda_fast, cuda_symbol_provenance};
    use kernels::{Context, MatmulParams};
    use reference::dtype::Dtype;
    use reference::linalg;

    const CANARY_ELEMS: usize = 64;
    const CANARY_VAL: u16 = 0xDEAD;

    struct PanicNvrtcBackend;
    impl FastCompilerBackend for PanicNvrtcBackend {
        fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure> {
            panic!("first_device_native must never call NVRTC::version");
        }
        fn identity(&mut self) -> Option<String> {
            panic!("first_device_native must never call NVRTC::identity");
        }
        fn compile_ptx(
            &mut self,
            _: &str,
            _: &str,
            _: &[String],
            _: &str,
        ) -> Result<CompiledArtifact, FastNvrtcFailure> {
            panic!("first_device_native must never call NVRTC::compile_ptx");
        }
    }

    /// Wrapping live NVRTC backend recording SHA-256 of the real compiled production PTX bytes.
    struct RecordingNvrtcBackend {
        inner: LiveNvrtcBackend,
        last_shader_sha256: Option<String>,
    }
    impl RecordingNvrtcBackend {
        fn new() -> Self {
            Self { inner: LiveNvrtcBackend::new(), last_shader_sha256: None }
        }
    }
    impl FastCompilerBackend for RecordingNvrtcBackend {
        fn version(&mut self) -> Result<(i32, i32), FastNvrtcFailure> {
            self.inner.version()
        }
        fn identity(&mut self) -> Option<String> {
            self.inner.identity()
        }
        fn compile_ptx(
            &mut self,
            name: &str,
            source: &str,
            args: &[String],
            target: &str,
        ) -> Result<CompiledArtifact, FastNvrtcFailure> {
            let art = self.inner.compile_ptx(name, source, args, target)?;
            if !name.contains("probe") {
                self.last_shader_sha256 = Some(sha256_hex(&art.bytes));
            }
            Ok(art)
        }
    }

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

    fn ref_matmul_f16(m: usize, n: usize, k: usize, a_bits: &[u16], b_bits: &[u16]) -> (Vec<f32>, Vec<u16>) {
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
    }

    fn run_exact_c4(
        ctx: &Context,
        m: usize,
        n: usize,
        k: usize,
        a_buf: &kernels::metal::Buffer,
        b_buf: &kernels::metal::Buffer,
    ) -> Vec<u16> {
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
    }

    fn exact_cuda_image_mode() -> String {
        if let Ok(val) = std::env::var("RUSTYMETAL_CUDA_EXACT_IMAGE") {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                if trimmed == "ptx-jit" {
                    panic!(
                        "RUSTYMETAL_CUDA_EXACT_IMAGE=ptx-jit is not supported in-process because CUDA_FORCE_PTX_JIT=1 / CUDA_DISABLE_PTX_JIT=0 would perturb native Fast CUBIN loading; run standalone `cargo run --release -p rustymetal-kernels --features cuda --bin fpcheck -- --cuda-image ptx-jit --full` instead"
                    );
                }
                assert!(
                    matches!(trimmed, "default" | "embedded" | "nvrtc"),
                    "RUSTYMETAL_CUDA_EXACT_IMAGE must be default, embedded, or nvrtc (got {trimmed:?})"
                );
                return trimmed.to_string();
            }
        }
        "default".to_string()
    }

    fn run_exact_fpcheck_and_matmul(
        mode_label: &str,
        phase: &str,
        exact_image: &str,
        m: usize,
        n: usize,
        k: usize,
        a_oh: &[u16],
        b_oh: &[u16],
    ) -> (Vec<u16>, CudaSymbolProvenance) {
        let ctx_exact = if exact_image == "default" {
            Context::new()
                .unwrap_or_else(|e| panic!("{mode_label}/{phase}: Context::new() failed: {e}"))
        } else {
            cuda_context(exact_image).unwrap_or_else(|e| {
                panic!("{mode_label}/{phase}: cuda_context({exact_image:?}) failed: {e}")
            })
        };
        let checks = cuda_fast(&ctx_exact)
            .unwrap_or_else(|e| panic!("{mode_label}/{phase}: probe::cuda_fast failed: {e}"));
        for check in &checks {
            assert!(
                check.ok(),
                "{mode_label}/{phase}: Exact probe `{}` failed with {} mismatches ({:?})",
                check.name,
                check.mismatches,
                check.example
            );
        }
        let a_buf = ctx_exact.buffer(a_oh).expect("alloc Exact A");
        let b_buf = ctx_exact.buffer(b_oh).expect("alloc Exact B");
        let out = run_exact_c4(&ctx_exact, m, n, k, &a_buf, &b_buf);
        let prov = cuda_symbol_provenance(&ctx_exact, "matmul_f16").unwrap_or_else(|e| {
            panic!("{mode_label}/{phase}: observed matmul_f16 provenance failed: {e}")
        });
        (out, prov)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_fast_once(
        ctx: &Context,
        target: FastArchTarget,
        registry: &FastRegistry,
        m: usize,
        n: usize,
        k: usize,
        a_buf: &kernels::metal::Buffer,
        b_buf: &kernels::metal::Buffer,
        emb: &[EmbeddedFastArtifact],
        comp: &mut dyn FastCompilerBackend,
        acc: &NvrtcSuffixAcceptanceCache,
        cache: Option<&FastPtxCache>,
    ) -> (Vec<u16>, Option<FastArtifactSource>, Option<String>) {
        let caps = ctx.device.fast_context_caps().clone();
        let c_buf = ctx.buffer(&vec![CANARY_VAL; m * n + CANARY_ELEMS]).expect("alloc Fast C");
        let mut req = FastDenseF16Request::contiguous_f16(m, n, k);
        req.a_addr = a_buf.gpu_address();
        req.b_addr = b_buf.gpu_address();
        req.c_addr = c_buf.gpu_address();
        let (mut src_out, mut dig_out) = (None, None);
        let mut wrapped = DynBackend(comp);
        ctx.run(|enc| {
            let mut binder = LiveCudaFastBinder { device: &ctx.device, encoder: enc };
            let plan = prepare_and_bind_fast(
                registry, &caps, &req, emb, &mut wrapped, acc, cache, &mut binder,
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
        let out = c_buf.to_vec::<u16>(0, m * n + CANARY_ELEMS).expect("read Fast C");
        assert!(out[m * n..].iter().all(|&v| v == CANARY_VAL), "canary overrun for {m}x{n}x{k}");
        (out[..m * n].to_vec(), src_out, dig_out)
    }

    /// Run the full directed numerical, within-CTA scratch-poison, RN midpoint, Layout F / core-matrix,
    /// special-value (`±Inf`/`NaN`/subnormal/signed-zero/near-overflow/cancellation), and paired Exact
    /// off-vs-on 0-ULP parity suite through one resolved Fast route (`native` or `jit`).
    #[allow(clippy::too_many_arguments)]
    fn run_directed_qualification(
        mode_label: &str,
        ctx: &Context,
        target: FastArchTarget,
        emb: &[EmbeddedFastArtifact],
        comp: &mut dyn FastCompilerBackend,
        acc: &NvrtcSuffixAcceptanceCache,
        cache: Option<&FastPtxCache>,
        expected_first_src: FastArtifactSource,
        expected_second_src: FastArtifactSource,
        expected_digest: Option<&str>,
    ) {
        let registry = FastRegistry::for_qualification();

        // 1. One-hot 64x64x16 covering all 4 warp partitions (rows 0..63), all 4 16-col chunks
        // (cols 0..63), and active K lanes on BOTH sides of K=8 (k=3 and k=11), paired with
        // Exact off-vs-on 0-ULP parity before & after Fast activation/cache priming.
        let (m, n, k) = (64usize, 64usize, 16usize);
        let mut a_oh = vec![0u16; m * k];
        let mut b_oh = vec![0u16; k * n];
        for r in 0..m {
            a_oh[r * k + 3] = Dtype::F16.store((r + 1) as f32 * 0.25) as u16;
            a_oh[r * k + 11] = Dtype::F16.store((r + 1) as f32 * 0.125) as u16;
        }
        for c in 0..n {
            b_oh[3 * n + c] = Dtype::F16.store(1.0 + (c % 7) as f32 * 0.25) as u16;
            b_oh[11 * n + c] = Dtype::F16.store(0.5 + (c / 16) as f32 * 0.25) as u16;
        }
        let (_, want_oh) = ref_matmul_f16(m, n, k, &a_oh, &b_oh);
        let exact_image = exact_cuda_image_mode();

        // Paired Exact-off BEFORE Fast enablement / cache priming on a fresh cuda_context(exact_image),
        // running probe::cuda_fast + matmul_f16 and recording the actual loaded module provenance.
        let (exact_before, prov_before) =
            run_exact_fpcheck_and_matmul(mode_label, "exact-off", &exact_image, m, n, k, &a_oh, &b_oh);
        assert_eq!(exact_before, want_oh, "{mode_label}: Exact-off != reference at 0 ULP");

        let a_oh_buf = ctx.buffer(&a_oh).expect("alloc onehot A");
        let b_oh_buf = ctx.buffer(&b_oh).expect("alloc onehot B");
        let (out1, src1, dig1) =
            run_fast_once(ctx, target, &registry, m, n, k, &a_oh_buf, &b_oh_buf, emb, comp, acc, cache);
        assert_eq!(src1, Some(expected_first_src), "{mode_label}: 1st run artifact source");
        if let Some(exp) = expected_digest {
            assert_eq!(dig1.as_deref(), Some(exp), "{mode_label}: artifact digest mismatch");
        } else {
            assert!(dig1.as_ref().is_some_and(|d| d.len() == 64), "{mode_label}: missing 64-hex digest");
        }
        let (out2, src2, dig2) =
            run_fast_once(ctx, target, &registry, m, n, k, &a_oh_buf, &b_oh_buf, emb, comp, acc, cache);
        assert_eq!(src2, Some(expected_second_src), "{mode_label}: 2nd run artifact source");
        assert_eq!(dig2, dig1, "{mode_label}: repeat digest drifted");
        assert_eq!(out1, out2, "{mode_label}: 0-ULP repeat determinism failed");
        assert_eq!(out1, want_oh, "{mode_label}: 64x64x16 Layout F / K-major core-matrix mismatch");

        // Paired Exact-on AFTER Fast enablement & cache priming on a fresh cuda_context(exact_image):
        // must match actual observed loaded Exact provenance and Exact-off + reference bit-for-bit.
        let (exact_after, prov_after) =
            run_exact_fpcheck_and_matmul(mode_label, "exact-on", &exact_image, m, n, k, &a_oh, &b_oh);
        assert_eq!(
            prov_after, prov_before,
            "{mode_label}: observed loaded Exact matmul_f16 provenance drifted after Fast"
        );
        assert_eq!(exact_after, exact_before, "{mode_label}: Exact-on drifted vs Exact-off");
        assert_eq!(exact_after, want_oh, "{mode_label}: Exact-on != reference at 0 ULP");

        // 2. Directed RN midpoint tie: 1.0 (0x3c00) * 1.0 + 3*2^-11 (0x1600) * 1.0 -> 0x3c02.
        let a_rn = ctx.buffer(&[0x3c00u16, 0x1600u16]).expect("rn A");
        let b_rn = ctx.buffer(&[0x3c00u16, 0x3c00u16]).expect("rn B");
        let (rn_fast, _, _) =
            run_fast_once(ctx, target, &registry, 1, 1, 2, &a_rn, &b_rn, emb, comp, acc, cache);
        let rn_exact = run_exact_c4(ctx, 1, 1, 2, &a_rn, &b_rn);
        assert_eq!(rn_fast, vec![0x3c02u16], "{mode_label}: Fast RN midpoint tie must round to 0x3c02");
        assert_eq!(rn_exact, vec![0x3c02u16], "{mode_label}: Exact RN midpoint tie must round to 0x3c02");

        // 3. Genuine within-CTA poison-then-tail ragged shapes:
        // K=19 (k0=0 fills all 16 lanes with +/-8.0 sentinels, then k0=16 in the SAME CTA must
        // zero-fill lanes [3..16) with +0.0h) and K=27 (k0=16 must zero-fill lanes [11..16)),
        // plus K<8 (7x9x5) and multi-tile (65x67x35).
        for &(rm, rn, rk) in &[(17usize, 19usize, 19usize), (17, 19, 27), (7, 9, 5), (65, 67, 35)] {
            let mut a_bits = vec![0u16; rm * rk];
            let mut b_bits = vec![0u16; rk * rn];
            for r in 0..rm {
                for kk in 0..rk {
                    let v = if rk >= 16 && kk < 16 {
                        if (r + kk) % 2 == 0 { 8.0 } else { -8.0 }
                    } else {
                        ((((r * rk + kk) * 37 + 11) % 29) as f32 - 14.0) * 0.03125
                    };
                    a_bits[r * rk + kk] = Dtype::F16.store(v) as u16;
                }
            }
            for kk in 0..rk {
                for c in 0..rn {
                    let v = if rk >= 16 && kk < 16 {
                        if (kk + c) % 2 == 0 { 0.25 } else { -0.25 }
                    } else {
                        ((((kk * rn + c) * 53 + 7) % 31) as f32 - 15.0) * 0.03125
                    };
                    b_bits[kk * rn + c] = Dtype::F16.store(v) as u16;
                }
            }
            let (want_f32, want_bits) = ref_matmul_f16(rm, rn, rk, &a_bits, &b_bits);
            let a_buf = ctx.buffer(&a_bits).expect("alloc ragged A");
            let b_buf = ctx.buffer(&b_bits).expect("alloc ragged B");
            let exact_r = run_exact_c4(ctx, rm, rn, rk, &a_buf, &b_buf);
            assert_eq!(exact_r, want_bits, "{mode_label}: Exact 0-ULP mismatch for {rm}x{rn}x{rk}");
            let (r1, _, _) =
                run_fast_once(ctx, target, &registry, rm, rn, rk, &a_buf, &b_buf, emb, comp, acc, cache);
            let (r2, _, _) =
                run_fast_once(ctx, target, &registry, rm, rn, rk, &a_buf, &b_buf, emb, comp, acc, cache);
            assert_eq!(r1, r2, "{mode_label}: non-deterministic Fast repeat for {rm}x{rn}x{rk}");
            for (i, (&got_h, &w)) in r1.iter().zip(&want_f32).enumerate() {
                let g = Dtype::F16.load(got_h as u32);
                assert!(g.is_finite(), "{mode_label}: non-finite at {rm}x{rn}x{rk}[{i}]");
                let diff = (g - w).abs();
                assert!(
                    diff <= 5e-3 + 5e-3 * w.abs(),
                    "{mode_label}: {rm}x{rn}x{rk}[{i}] got={g} want={w} diff={diff}"
                );
            }
        }

        // 4. Directed special-value witnesses matching docs/fp-contract/cuda-fast.md:
        // cancellation, subnormal, signed-zero, near-overflow, +Inf, -Inf, and NaN.
        let special_cases: [(&str, Vec<u16>, Vec<u16>, fn(u16) -> bool); 7] = [
            ("cancellation", vec![0x5000, 0xd000, 0x3400], vec![0x3c00, 0x3c00, 0x3c00], |h| h == 0x3400),
            ("subnormal", vec![0x0001, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0x0001),
            ("signed_zero", vec![0x8000, 0x0000], vec![0x3c00, 0x3c00], |h| (h & 0x7fff) == 0),
            ("near_overflow", vec![0x7bff, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0x7bff),
            ("pos_inf", vec![0x7c00, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0x7c00),
            ("neg_inf", vec![0xfc00, 0x0000], vec![0x3c00, 0x3c00], |h| h == 0xfc00),
            ("nonfinite_nan", vec![0x7e00, 0x3c00], vec![0x3c00, 0x3c00], |h| (h & 0x7c00) == 0x7c00 && (h & 0x03ff) != 0),
        ];
        for (label, a_bits, b_bits, pred) in special_cases {
            let sk = a_bits.len();
            let a_buf = ctx.buffer(&a_bits).expect("special A");
            let b_buf = ctx.buffer(&b_bits).expect("special B");
            let (fast_bits, _, _) =
                run_fast_once(ctx, target, &registry, 1, 1, sk, &a_buf, &b_buf, emb, comp, acc, cache);
            assert!(pred(fast_bits[0]), "{mode_label}: special {label} failed: got {:#06x}", fast_bits[0]);
        }

        // Report the covered qualification envelope & observed Exact provenance per artifact.
        eprintln!(
            "[cuda_sm_dispatch:{mode_label}] target={} digest={} exact_image={} exact_matmul_digest={} envelope=64x64x16-onehot,1x1x2-rn-0x3c02,17x19x19-same-cta-poison,17x19x27-same-cta-poison,7x9x5,65x67x35,special(cancel,subnormal,signed0,near_ovf,+inf,-inf,nan),exact-off-vs-on-0ulp+cuda_fast",
            target.sm_target(),
            dig1.as_deref().unwrap_or("none"),
            exact_image,
            prov_before.image_digest
        );
    }

    pub fn run_first_device_native() {
        assert_ne!(
            std::env::var("CUDA_FORCE_PTX_JIT").ok().as_deref().map(str::trim),
            Some("1"),
            "first_device_native refuses CUDA_FORCE_PTX_JIT=1 so driver PTX-JIT overrides cannot perturb native Fast CUBIN loading"
        );
        let ctx = Context::new().expect("CUDA Context::new");
        let caps = ctx.device.fast_context_caps().clone();
        let (maj, min) = (caps.sm_major.expect("sm_major"), caps.sm_minor.expect("sm_minor"));
        let target = FastArchTarget::from_cc(maj, min)
            .unwrap_or_else(|| panic!("first_device_native requires CC 9.0, 10.0, or 12.0 (got {maj}.{min})"));
        let embedded = EmbeddedFastArtifact::from_build_manifest();
        let entry = embedded
            .iter()
            .find(|e| e.full_suffix == target.sm_target())
            .unwrap_or_else(|| {
                panic!(
                    "first_device_native requires a build-embedded {} CUBIN (rebuild with RUSTYMETAL_CUDA_FAST_SUFFIX_ARCHS={})",
                    target.sm_target(),
                    target.sm_target()
                )
            })
            .clone();
        let mut no_nvrtc = PanicNvrtcBackend;
        let acc = NvrtcSuffixAcceptanceCache::new();
        run_directed_qualification(
            "native",
            &ctx,
            target,
            &embedded,
            &mut no_nvrtc,
            &acc,
            None,
            FastArtifactSource::EmbeddedNativeCubin,
            FastArtifactSource::EmbeddedNativeCubin,
            Some(&entry.sha256_hex),
        );
    }

    pub fn run_first_device_jit() {
        let ctx = Context::new().expect("CUDA Context::new");
        let caps = ctx.device.fast_context_caps().clone();
        let (maj, min) = (caps.sm_major.expect("sm_major"), caps.sm_minor.expect("sm_minor"));
        let target = FastArchTarget::from_cc(maj, min)
            .unwrap_or_else(|| panic!("first_device_jit requires CC 9.0, 10.0, or 12.0 (got {maj}.{min})"));
        let jit_cache_dir = std::env::temp_dir().join(format!("rmx-s2-device-jit-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&jit_cache_dir);
        let jit_cache = FastPtxCache::open(&jit_cache_dir).expect("open temp FastPtxCache");
        let jit_acc = NvrtcSuffixAcceptanceCache::new();
        let mut rec_nvrtc = RecordingNvrtcBackend::new();
        run_directed_qualification(
            "jit",
            &ctx,
            target,
            &[],
            &mut rec_nvrtc,
            &jit_acc,
            Some(&jit_cache),
            FastArtifactSource::NvrtcCompiledPtx,
            FastArtifactSource::FastDiskCachePtx,
            None,
        );
        // Verify recorded compiled PTX bytes digest matches the cached entry digest.
        let compiled_digest = rec_nvrtc
            .last_shader_sha256
            .clone()
            .expect("JIT gate must compile production PTX and record its SHA-256");
        let a_b = ctx.buffer(&[0x3c00u16; 4]).expect("verify A");
        let b_b = ctx.buffer(&[0x3c00u16; 4]).expect("verify B");
        let (_, src, dig) = run_fast_once(
            &ctx,
            target,
            &FastRegistry::for_qualification(),
            2,
            2,
            2,
            &a_b,
            &b_b,
            &[],
            &mut rec_nvrtc,
            &jit_acc,
            Some(&jit_cache),
        );
        assert_eq!(src, Some(FastArtifactSource::FastDiskCachePtx));
        assert_eq!(dig.as_deref(), Some(compiled_digest.as_str()));
        let _ = std::fs::remove_dir_all(&jit_cache_dir);
    }

    /// Combined device qualification gate requiring BOTH JIT and native embedded CUBIN paths
    /// unconditionally (fails if embedded CUBINs are absent; run `first_device_native` or
    /// `first_device_jit` directly on single-mode qualification hosts).
    pub fn run_first_device() {
        run_first_device_jit();
        run_first_device_native();
    }
}

#[cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]
pub use live::{run_first_device, run_first_device_jit, run_first_device_native};

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub fn run_first_device() {
    panic!("first_device requires a Linux/Windows CUDA host built with --features cuda");
}

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub fn run_first_device_native() {
    panic!("first_device_native requires a Linux/Windows CUDA host built with --features cuda");
}

#[cfg(not(all(feature = "cuda", any(target_os = "linux", target_os = "windows"))))]
pub fn run_first_device_jit() {
    panic!("first_device_jit requires a Linux/Windows CUDA host built with --features cuda");
}
