use kernels::metal::{MTLSize, Result};
use kernels::{Context, KvTq4Params, THREADGROUP};
use reference::dtype::Dtype;
use reference::tq4::encode_row;

#[test]
fn quant_layout_sign_and_odd_block() -> Result<()> {
    let ctx = Context::new()?;
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let finite = std::array::from_fn::<_, 64, _>(|i| {
            [0.5, -0.75, -0.0, 1e-35, -1e-40, 0.25, 0.125][i % 7]
        });
        let overflow = [if dt == Dtype::F16 { 65504.0 } else { 655200.0 }; 64];
        let mut nan = finite;
        nan[1] = f32::NAN;
        let mut inf = finite;
        inf[1] = f32::INFINITY;
        for (case, input) in [
            ("finite", finite),
            ("overflow", overflow),
            ("NaN", nan),
            ("Inf", inf),
        ] {
            let loaded = input.map(|x| dt.load(dt.store(x)));
            let (want_qs, want_meta) = encode_row(&loaded, 7, 0, false).unwrap();
            if case == "finite" {
                assert_ne!(want_meta, [0]);
                assert_ne!(want_meta, [0x7e00]);
            } else {
                assert_eq!(want_meta, [0x7e00], "{dt:?} {case}");
            }
            let mut bytes = Vec::new();
            for x in input {
                bytes.extend_from_slice(&dt.store(x).to_ne_bytes()[..dt.size()]);
            }
            let x = ctx.buffer(&bytes)?;
            let qs = ctx.empty::<u32>(8)?;
            let meta = ctx.empty::<u16>(1)?;
            let block_ids = ctx.buffer(&[0u32])?;
            let p = KvTq4Params {
                qs_hs: 8,
                meta_hs: 1,
                src_hs: 64,
                b: 1,
                h: 2,
                hkv: 1,
                tq: 1,
                d: 64,
                kv_source_layer: 7,
                num_blocks: 1,
                block_size: 1,
                n_write_blks: 1,
                ..KvTq4Params::default()
            };
            for (name, paged) in [("encode", false), ("paged_write", true)] {
                let pipeline = ctx.pipeline(&format!("kv_tq4_{name}_{}", dt.name()))?;
                ctx.run(|enc| {
                    enc.set_pipeline(&pipeline);
                    enc.set_buffer(0, &x, 0);
                    let base = usize::from(paged);
                    if paged {
                        enc.set_buffer(1, &block_ids, 0);
                    }
                    enc.set_buffer(1 + base, &qs, 0);
                    enc.set_buffer(2 + base, &meta, 0);
                    enc.set_bytes(3 + base, &p.to_bytes());
                    enc.dispatch_threadgroups(MTLSize::x(1), MTLSize::x(THREADGROUP));
                    Ok(())
                })?;
                assert_eq!(qs.to_vec::<u32>(0, 8)?, want_qs, "{dt:?} {case} {name}");
                assert_eq!(meta.to_vec::<u16>(0, 1)?, want_meta, "{dt:?} {case} {name}");
            }
        }
    }
    Ok(())
}
