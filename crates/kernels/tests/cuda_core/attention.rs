use kernels::metal::{MTLSize, Pod, Result};
use kernels::{AttnParams, Context, THREADGROUP};
use reference::attention::{AttnSpec, Mask, attention_row};
use reference::dtype::Dtype;
use reference::flash_attention::{self, flash_attention_row};
use reference::{linalg, norm, ops};

type Oracle = fn(&AttnSpec, &[f32], &[f32], &[f32], usize) -> Vec<f32>;

fn run<T: Pod + Default, KV: Pod>(
    ctx: &Context,
    symbol: &str,
    p: AttnParams,
    x: (&[T], &[KV], &[KV]),
) -> Result<Vec<T>> {
    let (a, b, c) = (ctx.buffer(x.0)?, ctx.buffer(x.1)?, ctx.buffer(x.2)?);
    let rows = (p.b * p.h * p.tq) as usize;
    let y = ctx.empty::<T>(rows * p.d as usize)?;
    let pso = ctx.pipeline(symbol)?;
    ctx.run(|enc| {
        enc.set_pipeline(&pso);
        for (slot, buffer) in [&a, &b, &c, &y].into_iter().enumerate() {
            enc.set_buffer(slot, buffer, 0);
        }
        enc.set_bytes(4, &p.to_bytes());
        enc.dispatch_threadgroups(MTLSize::x(rows), MTLSize::x(THREADGROUP));
        Ok(())
    })?;
    y.to_vec(0, rows * p.d as usize)
}

#[test]
fn independent_attention_oracles() -> Result<()> {
    let ctx = Context::new()?;
    const D: usize = 5;
    let dt = Dtype::F16;
    let values = |n, a, b| {
        (0..n)
            .map(|i| dt.store(((i * a % b) as f32 - 8.0) / 17.0) as u16)
            .collect::<Vec<_>>()
    };
    let q = values(2 * 2 * D, 7, 19);
    let load = |bits: &[u16]| {
        bits.iter()
            .map(|&v| dt.load(u32::from(v)))
            .collect::<Vec<_>>()
    };
    let qr = load(&q);
    let mut distinguished = false;
    for tk in [0, 31, 32, 127, 128, 255, 256] {
        let mut k = values(tk * D, 11, 23);
        let mut v = values(tk * D, 17, 29);
        for poisoned in [false, true] {
            let offset = tk.saturating_sub(3) as u32;
            if poisoned && tk > 0 {
                k[(tk - 1) * D] = 0x7c00;
                v[(tk - 1) * D + 1] = 0x7e00;
            }
            let kr = load(&k);
            let vr = load(&v);
            let p = AttnParams {
                b: 1,
                h: 2,
                hkv: 1,
                tq: 2,
                tk: tk as u32,
                d: D as u32,
                offset,
                window: 65,
                masked: 1,
                scale: 0.375,
                kv_hs: (tk * D) as u32,
            };
            let spec = AttnSpec {
                dt,
                tk,
                d: D,
                scale_t: p.scale,
                mask: Mask::Causal { offset, window: 65 },
            };
            let refs = |oracle: Oracle| {
                qr.as_chunks::<D>()
                    .0
                    .iter()
                    .enumerate()
                    .flat_map(|(row, q)| {
                        oracle(&spec, q, &kr, &vr, row % 2)
                            .into_iter()
                            .map(|v| dt.store(v) as u16)
                    })
                    .collect::<Vec<_>>()
            };
            let default = run(&ctx, "attention_f16", p, (&q, &k, &v))?;
            let flash = run(&ctx, "cuda_flash_f16", p, (&q, &k, &v))?;
            assert_eq!(
                default,
                refs(attention_row),
                "default tk={tk}, poisoned={poisoned}"
            );
            assert_eq!(
                flash,
                refs(flash_attention_row),
                "flash tk={tk}, poisoned={poisoned}"
            );
            distinguished |= !poisoned && tk > 0 && default != flash;

            let q32 = qr.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let spec32 = AttnSpec {
                dt: Dtype::F32,
                ..spec
            };
            let expected = qr
                .as_chunks::<D>()
                .0
                .iter()
                .enumerate()
                .flat_map(|(r, q)| {
                    attention_row(&spec32, q, &kr, &vr, r % 2)
                        .into_iter()
                        .map(|x| Dtype::F32.store(x))
                })
                .collect::<Vec<_>>();
            assert_eq!(
                run(&ctx, "attention_f32_kvf16", p, (&q32, &k, &v))?,
                expected
            );
        }
    }
    assert!(
        distinguished,
        "finite rows must distinguish the two exact oracles"
    );
    Ok(())
}

#[test]
fn default_attention_requires_probability_roundtrip() -> Result<()> {
    let ctx = Context::new()?;
    let spec = AttnSpec {
        dt: Dtype::F16,
        tk: 3,
        d: 1,
        scale_t: 1.0,
        mask: Mask::None,
    };
    let v = [5.0, 0.0, 0.0];
    let exact = spec
        .dt
        .store(attention_row(&spec, &[0.0], &[0.0; 3], &v, 0)[0]);
    let p = norm::softmax_row(&[0.0; 3]);
    let unrounded = spec.dt.store(linalg::dot_chain(3, |j| p[j], |j| v[j]));
    assert_ne!(exact, unrounded, "omit the F16 P roundtrip");
    let params = AttnParams {
        b: 1,
        h: 1,
        hkv: 1,
        tq: 1,
        tk: 3,
        d: 1,
        scale: 1.0,
        kv_hs: 3,
        ..AttnParams::default()
    };
    assert_eq!(
        run(
            &ctx,
            "attention_f16",
            params,
            (&[0u16], &[0u16; 3], &v.map(|x| spec.dt.store(x) as u16))
        )?,
        [exact as u16],
    );
    Ok(())
}

#[test]
fn flash_attention_requires_128_key_segments() -> Result<()> {
    let ctx = Context::new()?;
    const TK: usize = 257;
    let spec = AttnSpec {
        dt: Dtype::F32,
        tk: TK,
        d: 1,
        scale_t: 1.0,
        mask: Mask::None,
    };
    let k = [0.0; TK];
    let mut v = [0.0f32; TK];
    v[0] = 16_777_216.0;
    v[96] = 1.0;
    v[97] = -v[0];
    let want = flash_attention_row(&spec, &[0.0], &k, &v, 0)[0].to_bits();
    let mut shifted = flash_attention::Partial::empty(1);
    for start in (0..TK).step_by(96) {
        let scores = &k[start..(start + 96).min(TK)];
        let part = flash_attention::segment_partial(scores, start, |j| &v[j..j + 1], 1, |_| true);
        flash_attention::merge(&mut shifted, &part);
    }
    assert_eq!(want, 0);
    assert_eq!(
        ops::div(shifted.o[0], shifted.l).to_bits(),
        ops::div(1.0, TK as f32).to_bits(),
        "shift the segment boundary to key 96"
    );
    let params = AttnParams {
        b: 1,
        h: 1,
        hkv: 1,
        tq: 1,
        tk: TK as u32,
        d: 1,
        scale: 1.0,
        kv_hs: TK as u32,
        ..AttnParams::default()
    };
    assert_eq!(
        run(
            &ctx,
            "cuda_flash_f32",
            params,
            (&[0u32], &k.map(f32::to_bits), &v.map(f32::to_bits))
        )?,
        [want],
    );
    Ok(())
}
