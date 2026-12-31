use reference::attention::{AttnSpec, Mask, attention_row};
use reference::dtype::Dtype;
use reference::tq4::{self, BLOCK, QS_WORDS_PER_BLOCK};
use rustymetal::{Array, AttnMask, Device, Error, Result, alloc};

struct ScratchCap;

impl Drop for ScratchCap {
    fn drop(&mut self) {
        alloc::set_attention_scratch_cap(0);
    }
}

#[test]
fn exact_prefill_reuses_staged_scratch_with_mixed_gqa() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _cap = ScratchCap;
    const H: usize = 6;
    const HKV: usize = 3;
    const TQ: usize = 5;
    const TK: usize = 259;
    const D: usize = 7;
    const PASS_ROWS: usize = 7;
    let offset = 251;
    let window = 129;
    let scale = 0.375;
    let kv_shape = [1, HKV, TK, D];
    let pattern = |n, step, period, base| {
        (0..n)
            .map(|i| ((i * step % period) as f32 - base) / 17.0)
            .collect::<Vec<_>>()
    };
    let q = pattern((H / HKV) * TQ * D, 7, 19, 8.0).repeat(HKV);
    let k = pattern(HKV * TK * D, 11, 23, 8.0);
    let mut v = pattern(HKV * TK * D, 17, 29, 8.0);
    for value in &mut v[TK * D..2 * TK * D] {
        *value += 2.0;
    }
    let mask = AttnMask::Causal { offset, window };
    let spec = AttnSpec {
        tk: TK,
        d: D,
        scale_t: scale,
        mask: Mask::Causal { offset, window },
        dt: Dtype::F32,
    };
    for i in 0..TQ {
        assert_eq!(spec.mask.visible(i, TK - 1), Some(false));
    }

    let q_gpu = Array::from_slice(&q, &[1, H, TQ, D], Device::Gpu)?;
    for store in [Dtype::F16, Dtype::BF16] {
        let mut k_bits: Vec<_> = k.iter().map(|&x| store.store(x) as u16).collect();
        let mut v_bits: Vec<_> = v.iter().map(|&x| store.store(x) as u16).collect();
        // The last key is masked. A nonfinite K contaminates its group's softmax,
        // while a nonfinite V contaminates only its own output channel via 0 * Inf.
        k_bits[(HKV * TK - 1) * D] = store.store(f32::NAN) as u16;
        v_bits[(2 * TK - 1) * D + 1] = store.store(f32::INFINITY) as u16;
        let k_gpu = Array::from_bits16(&k_bits, &kv_shape, store, Device::Gpu)?;
        let v_gpu = Array::from_bits16(&v_bits, &kv_shape, store, Device::Gpu)?;
        let load = |bits: &[u16]| {
            bits.iter()
                .map(|&x| store.load(x.into()))
                .collect::<Vec<_>>()
        };
        let k_ref = load(&k_bits);
        let v_ref = load(&v_bits);
        let mut want = Vec::new();
        for (r, q_row) in q.as_chunks::<D>().0.iter().enumerate() {
            let hk = (r / TQ) / (H / HKV);
            let keys = hk * TK * D..(hk + 1) * TK * D;
            let row = attention_row(&spec, q_row, &k_ref[keys.clone()], &v_ref[keys], r % TQ);
            assert_eq!(row.iter().filter(|x| x.is_nan()).count(), [0, 1, D][hk]);
            want.extend(row.into_iter().map(|x| Dtype::F32.store(x)));
        }
        assert_ne!(
            want[0],
            want[2 * TQ * D],
            "finite groups need distinct outputs"
        );

        alloc::set_attention_scratch_cap(PASS_ROWS * TK * Dtype::F32.size());
        let out = Array::try_attention(&q_gpu, &k_gpu, &v_gpu, scale, mask)?;
        let before = alloc::dispatches();
        out.eval()?;
        assert_eq!(
            alloc::dispatches() - before,
            3 * (H * TQ).div_ceil(PASS_ROWS),
            "scores, softmax and PV in every scratch pass, including nonzero r0 and the short tail"
        );
        assert_eq!(out.to_bits()?, want, "stored {store:?}");
    }
    Ok(())
}

#[test]
fn exact_flash_rejects_mixed_kv() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let q = Array::from_slice(&[1.0], &[1, 1, 1, 1], Device::Gpu)?;
    let kv = Array::from_bits16(&[0x3c00], &[1, 1, 1, 1], Dtype::F16, Device::Gpu)?;
    let out = Array::try_flash_attention(&q, &kv, &kv, 1.0, AttnMask::None)?;
    assert!(matches!(
        out.eval(),
        Err(Error::Unsupported(message)) if message == "CUDA Exact kernel layout is unsupported: cuda_flash_f32"
    ));
    assert!(matches!(
        Array::try_flash_attention(&q, &q, &q, 1.0, AttnMask::BidirectionalWindow { half_window: 1 }),
        Err(Error::Unsupported(message)) if message == "flash attention does not implement AttnMask::BidirectionalWindow (use the default attention)"
    ));
    Ok(())
}

fn tq4_fixture(row: usize) -> ([u32; QS_WORDS_PER_BLOCK], u16) {
    let word = 0x1234_5678u32.rotate_left((row % 8 * 4) as u32);
    ([word; QS_WORDS_PER_BLOCK], 0x3c00 + (row % 31) as u16)
}

fn tq4_planes(batch: usize, tokens: usize) -> Result<(Array, Array)> {
    let mut qs = Vec::with_capacity(batch * tokens * QS_WORDS_PER_BLOCK);
    let mut meta = Vec::with_capacity(batch * tokens);
    for row in 0..batch * tokens {
        let (words, scale) = tq4_fixture(row);
        qs.extend(words);
        meta.push(scale);
    }
    Ok((
        Array::from_indices(&qs, &[batch, 1, tokens, QS_WORDS_PER_BLOCK], Device::Gpu)?,
        Array::from_bits16(&meta, &[batch, 1, tokens, 1], Dtype::F16, Device::Gpu)?,
    ))
}

#[test]
fn exact_tq4_decode_crosses_token_and_head_grid_limits() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for extent in [65_535, 65_536] {
        for (batch, tokens) in [(1, extent), (extent, 1)] {
            let (qs, meta) = tq4_planes(batch, tokens)?;
            let got = Array::try_kv_tq4_decode(&qs, &meta, Dtype::F32)?.to_bits()?;
            assert_eq!(got.len(), batch * tokens * BLOCK);
            for (row, actual) in got.as_chunks::<BLOCK>().0.iter().enumerate() {
                let (words, scale) = tq4_fixture(row);
                let want = tq4::decode_block(&words, scale).map(f32::to_bits);
                assert_eq!(actual, &want, "batch={batch}, tokens={tokens}, row={row}");
            }
        }
    }
    Ok(())
}

#[test]
fn exact_tq4_attention_passes_the_last_grid_row() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let _cap = ScratchCap;
    alloc::set_attention_scratch_cap(0);
    const B: usize = 512;
    const H: usize = 128;
    let layer = 3;
    let query = [0.0; BLOCK];
    let q = Array::from_slice(&vec![0.0; B * H * BLOCK], &[B, H, 1, BLOCK], Device::Gpu)?;
    let (qs, meta) = tq4_planes(B, 1)?;
    let out = Array::try_kv_tq4_attention(&q, &qs, Some(&meta), &qs, &meta, 1.0, 0, layer, false)?;
    let before = alloc::dispatches();
    out.eval()?;
    assert_eq!(
        alloc::dispatches() - before,
        6,
        "three stages across two row passes"
    );
    let got = out.to_bits()?;
    assert_eq!(got.len(), B * H * BLOCK);
    let spec = reference::kvcache::Spec {
        dt: Dtype::F32,
        d: BLOCK,
        scale_t: 1.0,
        layout: reference::kvcache::Layout::FULL,
    };
    for (batch, rows) in got.as_chunks::<{ H * BLOCK }>().0.iter().enumerate() {
        let (words, scale) = tq4_fixture(batch);
        let decoded = tq4::decode_block(&words, scale);
        let want = tq4::attention_row_tq4(
            &spec,
            layer.into(),
            0,
            &query,
            |_| &decoded,
            |_| &decoded,
            0,
        )
        .map_err(Error::Internal)?;
        let want = want
            .into_iter()
            .map(|x| Dtype::F32.store(x))
            .collect::<Vec<_>>();
        for (h, actual) in rows.as_chunks::<BLOCK>().0.iter().enumerate() {
            assert_eq!(actual.as_slice(), want, "batch={batch}, head={h}");
        }
    }
    Ok(())
}
