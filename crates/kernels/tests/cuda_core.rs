#![allow(clippy::unwrap_used, clippy::expect_used)]
#![cfg(all(feature = "cuda", any(target_os = "linux", target_os = "windows")))]

#[path = "cuda_core/attention.rs"]
mod attention;
#[path = "cuda_core/quant.rs"]
mod quant;
#[path = "tq4.rs"]
mod tq4;

use kernels::metal::{MTLSize, Pod, Result};
use kernels::{AttnParams, Context, GatherParams, KvTq4Params, Layout1, MatmulParams, THREADGROUP};
use reference::dtype::Dtype;
use reference::{linalg, ops, reduce};

fn echo<T: Pod + Default>(
    ctx: &Context,
    symbol: &str,
    params: &[u8],
    items: usize,
) -> Result<Vec<T>> {
    let pipeline = ctx.pipeline(symbol)?;
    let out = ctx.empty::<T>(items)?;
    ctx.run(|enc| {
        enc.set_pipeline(&pipeline);
        enc.set_bytes(0, params);
        enc.set_buffer(1, &out, 0);
        enc.dispatch_threads(MTLSize::x(1), MTLSize::x(THREADGROUP));
        Ok(())
    })?;
    out.to_vec(0, items)
}

#[test]
fn exact_boundary_smoke() -> Result<()> {
    let ctx = Context::new()?;
    let below_one = f32::from_bits(0x3f7f_ffff);
    let x = [f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.0, -0.0];
    let b = [below_one, below_one, 1.0, 1.0];
    let got = ctx.map_f32("probe_mul", &[&x, &b])?;
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0, 0x8000_0000, 0, 0x8000_0000]
    );
    let x_div = [0x00ff_ffff, 0x80ff_ffff].map(f32::from_bits);
    let y_div = [f32::from_bits(0x4000_0000); 2];
    let want = [0, 0x8000_0000];
    assert_eq!(x_div.map(|v| ops::div(v, y_div[0]).to_bits()), want);
    let quotients = ctx.map_f32("probe_div", &[&x_div, &y_div])?;
    assert_eq!(quotients.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), want);
    let got = ctx.map_f32("probe_rsqrt", &[&x, &b])?;
    assert_eq!(
        got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        x.map(|x| ops::rsqrt(x).to_bits())
    );
    for check in kernels::probe::fma_underflow_boundary(&ctx)? {
        assert_eq!(check.mismatches, 0, "{check:?}");
    }
    let bf_input = ctx.buffer(&[1u32, 0x0001_0000, 0x8001_0000, 0x7fc0_0101])?;
    let bf_out = ctx.empty::<u16>(4)?;
    ctx.run_elementwise("cuda_probe_f32_to_bf16", &[&bf_input, &bf_out], 4)?;
    assert_eq!(bf_out.to_vec::<u16>(0, 4)?, [0, 1, 0x8001, 0x7fc0]);

    let size = ctx.empty::<u32>(1)?;
    ctx.run_elementwise("matmul_params_size", &[&size], 1)?;
    assert_eq!(size.to_vec::<u32>(0, 1)?, [80]);
    ctx.run_elementwise("kv_tq4_params_size", &[&size], 1)?;
    assert_eq!(size.to_vec::<u32>(0, 1)?, [120]);

    let p = MatmulParams {
        a_rs: -3,
        a_cs: 4,
        a_bs: -7,
        a_off: 8,
        b_rs: -9,
        b_cs: 17,
        b_bs: -19,
        b_off: 27,
        m: 32,
        n: 43,
        k: 51,
        batch: 67,
    };
    let want = [-3i64, 4, -7, 8, -9, 17, -19, 27, 32, 43, 51, 67].map(|n| n as u64);
    assert_eq!(
        echo::<u64>(&ctx, "cuda_echo_matmul", &p.to_bytes(), 12)?,
        want
    );
    let p = KvTq4Params {
        qs_hs: 7,
        meta_hs: 17,
        k_q8_hs: 27,
        src_hs: 37,
        b: 43,
        h: 53,
        hkv: 61,
        tq: 73,
        d: 87,
        offset: 91,
        tk: 103,
        i0: 107,
        c: 109,
        r0: 113,
        kv_source_layer: 117,
        is_v: 127,
        inverse: 129,
        num_blocks: 131,
        block_size: 137,
        max_blocks: 139,
        start_pos: 143,
        n_write_blks: 147,
        k_q8_row_len: 149,
        group: 151,
        scale: -0.0,
        _pad: 0xdead_beef,
    };
    let want = [
        7,
        17,
        27,
        37,
        43,
        53,
        61,
        73,
        87,
        91,
        103,
        107,
        109,
        113,
        117,
        127,
        129,
        131,
        137,
        139,
        143,
        147,
        149,
        151,
        0x8000_0000u64,
        0xdead_beef,
    ];
    assert_eq!(echo::<u64>(&ctx, "cuda_echo_tq4", &p.to_bytes(), 26)?, want);
    let gather = GatherParams {
        x_ts: -3,
        x_js: 4,
        x_cs: -7,
        x_off: 8,
        w_es: 11,
        w_ns: -12,
        w_ks: 13,
        w_off: 14,
        t: 15,
        kk: 16,
        n: 17,
        k: 18,
        e: 19,
        idx_off: 20,
        max_items: 21,
        aux: 22,
    };
    let want = [
        -3i64, 4, -7, 8, 11, -12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
    ]
    .map(|x| x as u64);
    assert_eq!(
        echo::<u64>(&ctx, "cuda_echo_gather", &gather.to_bytes(), 16)?,
        want
    );

    let attention = AttnParams {
        b: 1,
        h: 2,
        hkv: 3,
        tq: 4,
        tk: 5,
        d: 6,
        offset: 7,
        window: 8,
        masked: 9,
        scale: -0.0,
        kv_hs: 11,
    };
    let want = [1, 2, 3, 4, 5, 6, 7, 8, 9, (-0.0f32).to_bits(), 11];
    assert_eq!(
        echo::<u32>(&ctx, "cuda_echo_attention", &attention.to_bytes(), 11)?,
        want
    );
    launch_refusals(&ctx)?;
    gathered_q8(&ctx)
}

fn launch_refusals(ctx: &Context) -> Result<()> {
    let out = ctx.empty::<u32>(1)?;
    let pipeline = ctx.pipeline("matmul_params_size")?;
    let props = ctx.device.props();
    let grid = MTLSize::new(1, props.max_grid_dim.y as usize + 1, 1);
    let block = MTLSize::x(props.max_block_dim.x as usize + 1);
    let normal = MTLSize::x(THREADGROUP);
    let smem = props.max_shared_mem_per_block as usize + 1;
    for (grid, block, bytes, message) in [
        (grid, normal, 0, "CUDA grid"),
        (MTLSize::x(1), block, 0, "CUDA block"),
        (MTLSize::x(1), normal, smem, "CUDA shared memory"),
    ] {
        let err = ctx
            .run(|enc| {
                enc.set_pipeline(&pipeline);
                enc.set_buffer(0, &out, 0);
                enc.set_value(1, 1u32);
                enc.set_threadgroup_memory_length(0, bytes);
                enc.dispatch_threadgroups(grid, block);
                Ok(())
            })
            .unwrap_err();
        assert!(
            matches!(err, kernels::metal::Error::CommandBuffer { message: detail, .. } if detail.starts_with(message))
        );
    }
    Ok(())
}

fn gathered_q8(ctx: &Context) -> Result<()> {
    let p = GatherParams {
        x_ts: 32,
        x_js: 32,
        x_cs: 1,
        t: 1,
        kk: 1,
        n: 1,
        k: 32,
        e: 1,
        ..GatherParams::default()
    };
    let a = ctx.buffer(&[2f32; 32])?;
    let idx = ctx.buffer(&[0u32])?;
    let mut block = [0xfffeu16; 17];
    block[0] = 0x3c00;
    let block = ctx.buffer(&block)?;
    let out = ctx.empty::<u32>(1)?;
    let pso = ctx.pipeline("gather_gguf_qmatvec_n8_q8_0_f32")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        for (slot, buf) in [&a, &block, &block, &a, &out].into_iter().enumerate() {
            enc.set_buffer(slot, buf, 0);
        }
        enc.set_bytes(5, &p.to_bytes());
        enc.set_buffer(6, &idx, 0);
        enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(32));
        Ok(())
    })?;
    assert_eq!(out.to_vec::<u32>(0, 1)?, [(-96f32).to_bits()]);
    Ok(())
}

#[test]
fn exact_views_rows_dense() -> Result<()> {
    let ctx = Context::new()?;
    let raw = [0x7fb0_0123, 0x8000_0000, 0x0000_0001, 0x3f80_0000u32];
    let x = ctx.buffer(&raw)?;
    let y = ctx.empty::<u32>(8)?;
    let mut layout = Layout1 {
        a_off: 3,
        ndim: 2,
        n: 8,
        ..Layout1::default()
    };
    layout.a_strides[..2].copy_from_slice(&[0, -1]);
    layout.shape[..2].copy_from_slice(&[2, 4]);
    let pso = ctx.pipeline("copy_strided_b32")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        enc.set_buffer(0, &x, 0);
        enc.set_buffer(1, &y, 0);
        enc.set_bytes(2, &layout.to_bytes());
        enc.dispatch_threads(MTLSize::x(8), MTLSize::x(THREADGROUP));
        Ok(())
    })?;
    let expected: Vec<_> = raw.iter().copied().rev().cycle().take(8).collect();
    assert_eq!(y.to_vec::<u32>(0, 8)?, expected);
    row_tree(&ctx)?;
    strided_rope(&ctx)?;
    matmul_tail(&ctx)
}

fn row_tree(ctx: &Context) -> Result<()> {
    let mut x = vec![-0.0f32; 513];
    x[1] = 0.0;
    x[130] = f32::from_bits(1);
    let mut cancellation = [0.0f32; 17];
    cancellation[0] = 16_777_216.0;
    cancellation[1] = 1.0;
    cancellation[16] = -cancellation[0];
    let tree = reduce::sum_row_f32(&cancellation).to_bits();
    assert_eq!(tree, 1.0f32.to_bits());
    let ascending = cancellation.iter().copied().fold(0.0, ops::add);
    assert_ne!(tree, ascending.to_bits(), "linear sum must fail the XOR tree witness");
    for (symbol, input, want) in [
        ("max_rows_f32", &x[..], reduce::max_row_f32(&x).to_bits()),
        ("argmax_rows_f32", &x, reduce::argmax_row_f32(&x)),
        ("sum_rows_f32", &cancellation, tree),
    ] {
        let a = ctx.buffer(input)?;
        let out = ctx.empty::<u32>(1)?;
        let pso = ctx.pipeline(symbol)?;
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            enc.set_buffer(0, &a, 0);
            enc.set_buffer(1, &out, 0);
            enc.set_value(2, input.len() as u32);
            enc.set_value(3, 0u32);
            enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
            Ok(())
        })?;
        assert_eq!(out.to_vec::<u32>(0, 1)?, [want], "{symbol}");
    }
    Ok(())
}

fn strided_rope(ctx: &Context) -> Result<()> {
    let input = [91.0f32, f32::from_bits(0x3f80_0001), 1.0, 1.0, 0.31, -0.0];
    let (c, s) = ([91.0, f32::from_bits(0x3f7f_ffff), -0.75], [-42.0, 1.0, 0.65]);
    let (x, cos, sin) = (ctx.buffer(&input)?, ctx.buffer(&c)?, ctx.buffer(&s)?);
    let y = ctx.empty::<u32>(5)?;
    let pso = ctx.pipeline("rope_f32")?;
    for traditional in [false, true] {
        ctx.run(|enc| {
            enc.set_pipeline(&pso);
            for (slot, buffer) in [&x, &y, &cos, &sin].into_iter().enumerate() {
                enc.set_buffer(slot, buffer, 0);
            }
            for (slot, value) in [
                (4, 1u32),
                (5, 5),
                (6, 4),
                (7, u32::from(traditional)),
                (8, 5),
                (9, 1),
                (10, 1),
                (11, 1),
            ] {
                enc.set_value(slot, value);
            }
            enc.dispatch_threads(MTLSize::x(5), MTLSize::x(THREADGROUP));
            Ok(())
        })?;
        let want = reference::rope::rotate(&input[1..], &c[1..], &s[1..], 4, traditional);
        let partner = if traditional { 2 } else { 3 };
        let contracted = ops::fma(input[1], c[1], -ops::mul(input[partner], s[1]));
        assert_eq!(want[0].to_bits(), 0);
        assert_ne!(want[0].to_bits(), contracted.to_bits());
        assert_eq!(
            y.to_vec::<u32>(0, 5)?,
            want.into_iter().map(f32::to_bits).collect::<Vec<_>>()
        );
    }
    Ok(())
}

fn matmul_tail(ctx: &Context) -> Result<()> {
    let (m, n, k) = (17, 33, 65);
    let a: Vec<_> = (0..m * k)
        .map(|i| Dtype::F16.store((i as i32 % 17 - 8) as f32 / 16.0) as u16)
        .collect();
    let b: Vec<_> = (0..k * n)
        .map(|i| Dtype::F16.store((i as i32 % 13 - 6) as f32 / 8.0) as u16)
        .collect();
    let ab = ctx.buffer(&a)?;
    let bb = ctx.buffer(&b)?;
    let out = ctx.empty::<u32>(m * n)?;
    let p = MatmulParams {
        a_rs: k as i64,
        a_cs: -1,
        a_off: k as i64 - 1,
        b_rs: n as i64,
        b_cs: 1,
        m: m as u32,
        n: n as u32,
        k: k as u32,
        batch: 1,
        ..MatmulParams::default()
    };
    let pso = ctx.pipeline("matmul_small_f16_f32")?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        enc.set_buffer(0, &ab, 0);
        enc.set_buffer(1, &bb, 0);
        enc.set_buffer(2, &out, 0);
        enc.set_bytes(3, &p.to_bytes());
        enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::new(16, 8, 1));
        Ok(())
    })?;
    let mut expected = Vec::new();
    for r in 0..m {
        for c in 0..n {
            expected.push(
                linalg::dot_chain(
                    k,
                    |kk| Dtype::F16.load(a[r * k + k - 1 - kk].into()),
                    |kk| Dtype::F16.load(b[kk * n + c].into()),
                )
                .to_bits(),
            );
        }
    }
    assert_eq!(out.to_vec::<u32>(0, m * n)?, expected);
    Ok(())
}
