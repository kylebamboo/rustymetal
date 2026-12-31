use kernels::metal::{MTLSize, Pod, Result};
use kernels::{AttnParams, Context, THREADGROUP};
use reference::attention::{AttnSpec, Mask, attention_row};
use reference::dtype::Dtype;
use reference::flash_attention::flash_attention_row;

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
