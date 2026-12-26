#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Lock 3b (`prefill-s3b-moe-perm-combine`) integration tests:
//! 1. All `moe_perm_t1.metal` pipelines report `kernelRegisterSpill == 0` and exact SRAM
//!    budgets (`6,400 B` for `mm16_act_perm` / `mm16_perm` = 4 TGs/core, `0 B` for `perm_gather`
//!    and `combine_perm[_sigmoid]`).
//! 2. `SparseMoe` layer-level parity, `0-ULP` repeat determinism, split `[E, 2I, D]` views,
//!    mixed gate/up vs down formats, and `+ shared + residual` fusion across:
//!    - LFM2 (`E = 32, top_k = 4`, v3 sigmoid + `exp_probs_b`, `Q4_0`),
//!    - Muse / Qwen3-MoE (softmax, `Q4_0` / `Q6_K` / `Q8_0`, mixed `Q4_K` + `Q6_K`, `F32`/`F16`/`BF16`).
//! 3. Standalone & T2 safety locks:
//!    - Mistral Small 4 (`mm == Fast, mm_down == Exact`) does NOT use `FastMoePermGguf`,
//!    - Llama 4 (`sigmoid_pre_input == true`) does NOT use `FastMoePermGguf`,
//!    - `M < 16` and `rows <= E * 4` do NOT use `FastMoePermGguf`,
//!    - Standalone `FastGatherGgufAct` / `FastGatherGgufMatmul` never emit `FastMoePermGguf`,
//!    - `ExecMode::Exact` (`T2`) `0-ULP` GPU == CPU parity and `GatherMatmulDw` T2 bucket layout
//!      (`cnt = order + R`) remain untouched.

use kernels::Context;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::gguf::GgmlType;
use rustymetal::moe::{Experts, SharedExpert, SparseMoe, V3RoutingConfig};
use rustymetal::nn::{Linear, Mlp, Projections};
use rustymetal::{Array, Device, GgufFormat, GgufWeight, MatmulImpl};

const GGUF_FORMATS: [&str; 26] = [
    "q8_0", "q4_k", "q6_k", "q4_0", "q4_1", "q5_0", "q5_1", "q2_k", "q3_k", "q5_k", "iq4_nl", "iq4_xs",
    "iq2_xxs", "iq2_xs", "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m", "mxfp4", "nvfp4", "q1_0", "q2_0", "ptq1_0", "tq1_0", "tq2_0",
];
const DTYPES: [&str; 3] = ["f32", "f16", "bf16"];

fn encode_weight(r: &mut Rng, fmt: GgufFormat, ty: GgmlType, e: usize, n: usize, k: usize, scale: f32) -> GgufWeight {
    let vals: Vec<f32> = (0..e * n * k).map(|_| r.uniform(-scale, scale)).collect();
    let raw = rustymetal::gguf_quantize::encode(ty, &vals, k, 1, None).unwrap();
    GgufWeight::from_blocks(&raw, fmt, &[e, n, k], Device::Gpu).unwrap()
}

fn check_close(got: &[f32], want: &[f32], abs_tol: f32, rel_tol: f32, ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: length mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite() && w.is_finite(), "{ctx}[{i}]: non-finite got={g} want={w}");
        let lim = abs_tol + rel_tol * w.abs();
        assert!((g - w).abs() <= lim, "{ctx}[{i}]: got={g} want={w} diff={} > {lim}", (g - w).abs());
    }
}

fn dense_linear(r: &mut Rng, out_f: usize, in_f: usize, dt: Dtype, dev: Device) -> Linear {
    let vals: Vec<f32> = (0..out_f * in_f).map(|_| r.uniform(-0.3, 0.3)).collect();
    Linear::Dense {
        w: Array::from_slice(&vals, &[out_f, in_f], dev).unwrap().try_astype(dt).unwrap(),
        bias: None,
    }
}

#[test]
fn t1_moe_perm_all_pipelines_zero_register_spill_and_sram_budget() {
    let ctx = Context::new().unwrap();
    let moe_lib = ctx.compile_domain_for("t1_moe_perm_gather_f16").unwrap();
    let mut checked = 0usize;

    for fmt in GGUF_FORMATS {
        let act_name = format!("t1_moe_gguf_mm16_act_perm_{fmt}");
        let func = moe_lib.function(&act_name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
        assert!(!flags.register_spill, "{act_name}: kernelRegisterSpill must be 0");
        assert_eq!(ctx.pipeline(&act_name).unwrap().static_threadgroup_memory_length(), 6400, "{act_name}: SRAM == 6,400 B");
        checked += 1;

        for dt in DTYPES {
            let mm_name = format!("t1_moe_gguf_mm16_perm_{fmt}_{dt}");
            let func = moe_lib.function(&mm_name).unwrap();
            let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
            assert!(!flags.register_spill, "{mm_name}: kernelRegisterSpill must be 0");
            assert_eq!(ctx.pipeline(&mm_name).unwrap().static_threadgroup_memory_length(), 6400, "{mm_name}: SRAM == 6,400 B");
            checked += 1;
        }
    }

    for dt in DTYPES {
        for name in [format!("t1_moe_perm_gather_{dt}"), format!("t1_moe_combine_perm_{dt}")] {
            let func = moe_lib.function(&name).unwrap();
            let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
            assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
            assert_eq!(ctx.pipeline(&name).unwrap().static_threadgroup_memory_length(), 0, "{name}: 0 SRAM");
            checked += 1;
        }
    }

    for (lt, dt) in [("f32", "f32"), ("f16", "f16"), ("bf16", "bf16"), ("f32", "f16"), ("f32", "bf16")] {
        let name = format!("t1_moe_combine_perm_sigmoid_{lt}_{dt}");
        let func = moe_lib.function(&name).unwrap();
        let flags = ctx.device.compute_pipeline_spill_flags(&func).unwrap();
        assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
        assert_eq!(ctx.pipeline(&name).unwrap().static_threadgroup_memory_length(), 0, "{name}: 0 SRAM");
        checked += 1;
    }

    assert_eq!(checked, 115);
}

#[test]
fn t1_moe_perm_sparse_moe_lfm2_muse_qwen3_and_split_views() {
    let mut r = Rng::new(0x3b16_1001);

    // 1. LFM2-8B-A1B routing (`E = 32, top_k = 4`, v3 sigmoid + `exp_probs_b`, `Q4_0`, + shared + residual)
    {
        let (e, top_k, d, im, t) = (32usize, 4usize, 128usize, 96usize, 48usize); // rows=192 > E*4=128
        let dt = Dtype::F16;
        let moe = SparseMoe {
            router: dense_linear(&mut r, e, d, dt, Device::Gpu),
            gate: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25) },
            up: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25) },
            down: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.25) },
            top_k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig { sigmoid_routing: true, routed_scaling_factor: 1.25, n_group: 1, topk_group: 1 },
            exp_probs_b: Some(Array::from_slice(&(0..e).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[e], Device::Gpu).unwrap()),
            shared: Some(SharedExpert {
                mlp: Mlp {
                    gate_up: Projections::new(vec![
                        dense_linear(&mut r, 64, d, dt, Device::Gpu),
                        dense_linear(&mut r, 64, d, dt, Device::Gpu),
                    ]).unwrap(),
                    down: dense_linear(&mut r, d, 64, dt, Device::Gpu),
                },
                gate: Some(dense_linear(&mut r, 1, d, dt, Device::Gpu)),
            }),
        };
        let x = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.35, 0.35)).collect::<Vec<_>>(), &[1, t, d], Device::Gpu)
            .unwrap().try_astype(dt).unwrap();
        let res = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.35, 0.35)).collect::<Vec<_>>(), &[1, t, d], Device::Gpu)
            .unwrap().try_astype(dt).unwrap();

        let y_fast = moe.forward_down_add_with(&x, &res, MatmulImpl::Fast, MatmulImpl::Fast).unwrap();
        let stats = rustymetal::graph_stats(&[&y_fast]);
        assert!(
            stats.iter().any(|(name, cnt)| name.starts_with("FastMoePermGguf") && *cnt == 1),
            "LFM2 T={t}: expected FastMoePermGguf, got {stats:?}"
        );
        assert!(
            stats.iter().all(|(name, _)| !name.starts_with("FastGatherGguf")),
            "LFM2 T={t}: must not emit standalone FastGatherGguf*, got {stats:?}"
        );
        let y_fast2 = moe.forward_down_add_with(&x, &res, MatmulImpl::Fast, MatmulImpl::Fast).unwrap();
        assert_eq!(y_fast.to_bits().unwrap(), y_fast2.to_bits().unwrap(), "LFM2 repeat determinism");

        let y_exact = moe.forward_down_add_with(&x, &res, MatmulImpl::Exact, MatmulImpl::Exact).unwrap();
        check_close(
            &y_fast.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &y_exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            5e-2,
            3e-2,
            "LFM2 v3-sigmoid + shared + residual FastMoePermGguf vs Exact",
        );

        // `forward_traced_with` matches `forward_with` bit-for-bit on the same Fast schedule.
        let tr = moe.forward_traced_with(&x, MatmulImpl::Fast).unwrap();
        let plain = moe.forward_with(&x, MatmulImpl::Fast).unwrap();
        assert_eq!(tr.out.to_bits().unwrap(), plain.to_bits().unwrap(), "traced vs plain 0-ULP");
        assert_eq!(tr.idx.shape(), &[t, top_k]);
        assert_eq!(tr.weights.shape(), &[t, top_k]);
    }

    // 2. Muse / Qwen3-MoE softmax across Q4_0, Q6_K, Q8_0, and mixed Q4_K(gate/up) + Q6_K(down), F32/F16/BF16
    for (gu_fmt, gu_ty, dn_fmt, dn_ty, d, im, dt, abs_tol, rel_tol) in [
        (GgufFormat::Q4_0, GgmlType::Q4_0, GgufFormat::Q4_0, GgmlType::Q4_0, 96usize, 64usize, Dtype::F32, 4e-2f32, 2.5e-2f32),
        (GgufFormat::Q8_0, GgmlType::Q8_0, GgufFormat::Q8_0, GgmlType::Q8_0, 96, 64, Dtype::F16, 4.5e-2, 3e-2),
        (GgufFormat::Q6K, GgmlType::Q6_K, GgufFormat::Q6K, GgmlType::Q6_K, 256, 256, Dtype::BF16, 1.5e-1, 5e-2),
        (GgufFormat::Q4K, GgmlType::Q4_K, GgufFormat::Q6K, GgmlType::Q6_K, 256, 256, Dtype::F16, 5e-2, 3e-2),
        (GgufFormat::Q4_0, GgmlType::Q4_0, GgufFormat::NVFP4, GgmlType::NVFP4, 96, 64, Dtype::F16, 6e-2, 3.5e-2),
        (GgufFormat::MXFP4, GgmlType::MXFP4, GgufFormat::MXFP4, GgmlType::MXFP4, 96, 96, Dtype::F16, 6e-2, 3.5e-2),
    ] {
        let (e, top_k, t) = (8usize, 4usize, 24usize); // rows = 96 > E*4 = 32, T = 24 >= 16
        let moe = SparseMoe {
            router: dense_linear(&mut r, e, d, dt, Device::Gpu),
            gate: Experts::Gguf { w: encode_weight(&mut r, gu_fmt, gu_ty, e, im, d, 0.25) },
            up: Experts::Gguf { w: encode_weight(&mut r, gu_fmt, gu_ty, e, im, d, 0.25) },
            down: Experts::Gguf { w: encode_weight(&mut r, dn_fmt, dn_ty, e, d, im, 0.25) },
            top_k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
            exp_probs_b: None,
            shared: None,
        };
        let x = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[t, d], Device::Gpu)
            .unwrap().try_astype(dt).unwrap();
        let y_f = moe.forward_with(&x, MatmulImpl::Fast).unwrap();
        let stats = rustymetal::graph_stats(&[&y_f]);
        assert!(
            stats.iter().any(|(name, cnt)| name.starts_with("FastMoePermGguf") && *cnt == 1),
            "Muse {gu_fmt:?}/{dn_fmt:?} {dt:?}: expected FastMoePermGguf, got {stats:?}"
        );
        let y_e = moe.forward_with(&x, MatmulImpl::Exact).unwrap();
        check_close(
            &y_f.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            &y_e.try_astype(Dtype::F32).unwrap().to_vec().unwrap(),
            abs_tol,
            rel_tol,
            &format!("Muse {gu_fmt:?}/{dn_fmt:?} {dt:?}"),
        );
    }

    // 3. Split `[E, 2I, D]` fused gate_up view == separate weights `0-ULP` on `FastMoePermGguf`
    {
        let (e, top_k, t, d, im) = (4usize, 2usize, 20usize, 256usize, 256usize); // rows=40 > 16, T=20 >= 16
        let fused_vals: Vec<f32> = (0..e * 2 * im * d).map(|_| r.uniform(-0.25, 0.25)).collect();
        let raw_fused = rustymetal::gguf_quantize::encode(GgmlType::Q4_K, &fused_vals, d, 1, None).unwrap();
        let w_fused = GgufWeight::from_blocks(&raw_fused, GgufFormat::Q4K, &[e, 2 * im, d], Device::Gpu).unwrap();
        let views = w_fused.try_split_expert_rows(&[im, im]).unwrap();
        let row_bytes = (d / 256) * 144;
        let (mut g_raw, mut u_raw) = (Vec::new(), Vec::new());
        for ex in 0..e {
            let base = ex * 2 * im * row_bytes;
            g_raw.extend_from_slice(&raw_fused[base..base + im * row_bytes]);
            u_raw.extend_from_slice(&raw_fused[base + im * row_bytes..base + 2 * im * row_bytes]);
        }
        let wg_sep = GgufWeight::from_blocks(&g_raw, GgufFormat::Q4K, &[e, im, d], Device::Gpu).unwrap();
        let wu_sep = GgufWeight::from_blocks(&u_raw, GgufFormat::Q4K, &[e, im, d], Device::Gpu).unwrap();
        let wd = encode_weight(&mut r, GgufFormat::Q4K, GgmlType::Q4_K, e, d, im, 0.25);
        let router = dense_linear(&mut r, e, d, Dtype::F16, Device::Gpu);
        let mk_moe = |g: GgufWeight, u: GgufWeight| SparseMoe {
            router: router.clone(),
            gate: Experts::Gguf { w: g },
            up: Experts::Gguf { w: u },
            down: Experts::Gguf { w: wd.clone() },
            top_k,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
            exp_probs_b: None,
            shared: None,
        };
        let x = Array::from_slice(&(0..t * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[t, d], Device::Gpu)
            .unwrap().try_astype(Dtype::F16).unwrap();
        let y_split = mk_moe(views[0].clone(), views[1].clone()).forward_with(&x, MatmulImpl::Fast).unwrap();
        let y_sep = mk_moe(wg_sep, wu_sep).forward_with(&x, MatmulImpl::Fast).unwrap();
        assert_eq!(y_split.to_bits().unwrap(), y_sep.to_bits().unwrap(), "split [E, 2I, D] view must match separate 0-ULP");
    }
}

#[test]
fn t1_moe_perm_isolation_mistral_llama4_decode_standalone_and_t2_safety() {
    let mut r = Rng::new(0x3b16_1002);
    let (e, top_k, d, im) = (4usize, 4usize, 64usize, 64usize);
    let wg = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wu = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, im, d, 0.25);
    let wd = encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, e, d, im, 0.25);
    let router = dense_linear(&mut r, e, d, Dtype::F32, Device::Gpu);
    let base_moe = SparseMoe {
        router: router.clone(),
        gate: Experts::Gguf { w: wg.clone() },
        up: Experts::Gguf { w: wu.clone() },
        down: Experts::Gguf { w: wd.clone() },
        top_k,
        norm_topk_prob: true,
        sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig::default(),
        exp_probs_b: None,
        shared: None,
    };

    // 1. Mistral Small 4 (`mm == Fast, mm_down == Exact`) must NOT enter FastMoePermGguf.
    let x20 = Array::from_slice(&(0..20 * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[20, d], Device::Gpu).unwrap();
    let y_mistral = base_moe.forward_down_with(&x20, MatmulImpl::Fast, MatmulImpl::Exact).unwrap();
    let st_m = rustymetal::graph_stats(&[&y_mistral]);
    assert!(st_m.iter().all(|(n, _)| !n.starts_with("FastMoePermGguf")), "Mistral mm_down=Exact leaked: {st_m:?}");
    assert!(st_m.iter().any(|(n, _)| n.starts_with("GatherGgufMatmul")), "Mistral down must stay Exact: {st_m:?}");

    // 2. Llama 4 (`sigmoid_pre_input == true`) must NOT enter FastMoePermGguf.
    let mut llama4_moe = base_moe.clone();
    llama4_moe.sigmoid_pre_input = true;
    let y_l4 = llama4_moe.forward_with(&x20, MatmulImpl::Fast).unwrap();
    let st_l4 = rustymetal::graph_stats(&[&y_l4]);
    assert!(st_l4.iter().all(|(n, _)| !n.starts_with("FastMoePermGguf")), "Llama4 leaked: {st_l4:?}");

    // 3. `M = 15` (`< 16`) with `rows = 60 > E*4 = 16` must NOT enter FastMoePermGguf.
    let x15 = Array::from_slice(&(0..15 * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[15, d], Device::Gpu).unwrap();
    let y_15 = base_moe.forward_with(&x15, MatmulImpl::Fast).unwrap();
    let st_15 = rustymetal::graph_stats(&[&y_15]);
    assert!(st_15.iter().all(|(n, _)| !n.starts_with("FastMoePermGguf")), "M=15 leaked: {st_15:?}");

    // 4. `M = 16` with `E = 32, top_k = 4` (`rows = 64 <= E*4 = 128`) must NOT enter FastMoePermGguf.
    let moe_sparse = SparseMoe {
        router: dense_linear(&mut r, 32, d, Dtype::F32, Device::Gpu),
        gate: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, 32, im, d, 0.25) },
        up: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, 32, im, d, 0.25) },
        down: Experts::Gguf { w: encode_weight(&mut r, GgufFormat::Q4_0, GgmlType::Q4_0, 32, d, im, 0.25) },
        top_k: 4,
        norm_topk_prob: true,
        sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig::default(),
        exp_probs_b: None,
        shared: None,
    };
    let x16 = Array::from_slice(&(0..16 * d).map(|_| r.uniform(-0.3, 0.3)).collect::<Vec<_>>(), &[16, d], Device::Gpu).unwrap();
    let y_sp16 = moe_sparse.forward_with(&x16, MatmulImpl::Fast).unwrap();
    let st_sp = rustymetal::graph_stats(&[&y_sp16]);
    assert!(st_sp.iter().all(|(n, _)| !n.starts_with("FastMoePermGguf")), "rows <= E*4 leaked: {st_sp:?}");

    // 5. Standalone `FastGatherGgufAct` / `FastGatherGgufMatmul` never emit `FastMoePermGguf` and keep `[T, k, N]` layout.
    let idx20 = Array::from_indices(&(0..20 * top_k).map(|i| (i % e) as u32).collect::<Vec<_>>(), &[20, top_k], Device::Gpu).unwrap();
    let hb20 = x20.try_reshape(&[20, 1, d]).unwrap().try_broadcast_to(&[20, top_k, d]).unwrap();
    let act_sa = hb20.try_fast_gather_gguf_swiglu(&idx20, &wg, &wu).unwrap();
    let dn_sa = act_sa.try_fast_gather_gguf_matmul(&idx20, &wd).unwrap();
    let st_sa = rustymetal::graph_stats(&[&dn_sa]);
    assert!(st_sa.iter().all(|(n, _)| !n.starts_with("FastMoePermGguf")), "standalone ops leaked: {st_sa:?}");
    assert_eq!(dn_sa.shape(), &[20, top_k, d]);

    // 6. T2 `Exact` 0-ULP GPU == CPU parity + `GatherMatmulDw` (`moe_bucket` `cnt = order + R` safety lock).
    let (de, dt_m, dk, dn_dim) = (4usize, 16usize, 32usize, 24usize);
    let w_vals: Vec<f32> = (0..de * dn_dim * dk).map(|_| r.uniform(-0.25, 0.25)).collect();
    let x_vals: Vec<f32> = (0..dt_m * 4 * dk).map(|_| r.uniform(-0.3, 0.3)).collect();
    let i_vals: Vec<u32> = (0..dt_m * 4).map(|i| ((i * 3 + 1) % de) as u32).collect();
    let run_dw = |dev: Device| {
        let x = Array::from_slice(&x_vals, &[dt_m, 4, dk], dev).unwrap();
        let ix = Array::from_indices(&i_vals, &[dt_m, 4], dev).unwrap();
        let w = Array::from_slice(&w_vals, &[de, dn_dim, dk], dev).unwrap();
        let (val, grads) = rustymetal::grad::value_and_grad(
            |p| p[0].try_gather_matmul(&ix, &p[1])?.try_sum_axes(&[0, 1, 2], false),
            &[x, w],
        ).unwrap();
        (val.to_bits().unwrap(), grads[1].to_bits().unwrap())
    };
    let (vg, dwg) = run_dw(Device::Gpu);
    let (vc, dwc) = run_dw(Device::Cpu);
    assert_eq!(vg, vc, "T2 GatherMatmul GPU != CPU 0-ULP");
    assert_eq!(dwg, dwc, "T2 GatherMatmulDw (moe_bucket cnt = order + R) GPU != CPU 0-ULP");
}
