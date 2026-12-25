//! Zero-copy pointer-array batched Split-K FlashDecoding (`Prim::FastFlashDecodeBatch`) across
//! `B <= MAX_FLASH_DECODE_BATCH` independent slots (`ExecMode::Fast`, `D in {64, 128, 256, 512}`).

use super::NodeEncoder;
use crate::alloc::Storage;
use crate::array::Array;
use crate::layout::kv_head_stride;
use crate::{Error, Result};
use kernels::metal::MTLSize;
use std::sync::Arc;

/// Maximum slots in one pointer-array batched FlashDecode dispatch (fits inline constant buffers).
pub(crate) const MAX_FLASH_DECODE_BATCH: usize = 16;

pub(crate) fn check_batch_endpoints(meta: &[u32]) -> Result<()> {
    for row in meta.as_chunks::<4>().0 {
        crate::eval::fast_attn::check_t1_logical_endpoint(u64::from(row[3]))?;
    }
    Ok(())
}

fn build_slot_kv_tables(
    ks: &[Array],
    k_stors: &[Arc<Storage>],
    vs: &[Array],
    v_stors: &[Arc<Storage>],
    enc: &NodeEncoder<'_>,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let b = ks.len();
    let mut k_ptrs = Vec::with_capacity(b * 8);
    let mut v_ptrs = Vec::with_capacity(b * 8);
    let mut kv_hs_bytes = Vec::with_capacity(b * 8);
    for (((ka, ks_s), va), vs_s) in ks.iter().zip(k_stors).zip(vs).zip(v_stors) {
        let Some(k_hs) = kv_head_stride(ka.shape(), ka.strides()) else {
            return Err(Error::Internal("FastFlashDecodeBatch K is not head-strided".into()));
        };
        if kv_head_stride(va.shape(), va.strides()) != Some(k_hs) {
            return Err(Error::Internal("FastFlashDecodeBatch K/V head stride mismatch".into()));
        }
        enc.use_resource(ks_s.buffer(), false);
        enc.use_resource(vs_s.buffer(), false);
        let k_off = ka
            .offset()
            .checked_mul(ka.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch K offset overflow".into()))?;
        let v_off = va
            .offset()
            .checked_mul(va.dtype().size())
            .and_then(|o| u64::try_from(o).ok())
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch V offset overflow".into()))?;
        let k_addr = ks_s
            .buffer()
            .gpu_address()
            .checked_add(k_off)
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch K gpuAddress overflow".into()))?;
        let v_addr = vs_s
            .buffer()
            .gpu_address()
            .checked_add(v_off)
            .ok_or_else(|| Error::Internal("FastFlashDecodeBatch V gpuAddress overflow".into()))?;
        k_ptrs.extend_from_slice(&k_addr.to_ne_bytes());
        v_ptrs.extend_from_slice(&v_addr.to_ne_bytes());
        kv_hs_bytes.extend_from_slice(&(k_hs as u64).to_ne_bytes());
    }
    Ok((k_ptrs, v_ptrs, kv_hs_bytes))
}

/// Encode `Prim::FastFlashDecodeBatch` on GPU in 2 dispatches across all `B` slots:
/// `t1_attn_flash_decode_batch_d{D}_{dt}` followed by `t1_attn_flash_decode_reduce_{q_dt}`.
///
/// Inputs: `[q [1, H, M_tot, D], meta [M_tot, 4] u32, K_0..K_{B-1}, V_0..V_{B-1}]`.
/// Output: `[1, M_tot, H * D]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_flash_decode_batch_gpu(
    ctx: &kernels::Context,
    enc: &NodeEncoder<'_>,
    scale_bits: u32,
    num_slots: u16,
    max_vis: u32,
    node: &Array,
    inputs: &[Array],
    ins: &[Arc<Storage>],
    out: &Storage,
    scratch: &mut Vec<Arc<Storage>>,
) -> Result<usize> {
    let b = num_slots as usize;
    if b == 0 || b > MAX_FLASH_DECODE_BATCH || inputs.len() != 2 + 2 * b {
        return Err(Error::Internal(format!(
            "FastFlashDecodeBatch invalid slot count {b} for {} inputs",
            inputs.len()
        )));
    }
    crate::eval::fast_attn::check_t1_logical_endpoint(u64::from(max_vis))?;
    let q = &inputs[0];
    let meta = &inputs[1];
    let &[1, h, m_tot, d] = q.shape() else {
        return Err(Error::Internal(format!(
            "FastFlashDecodeBatch expects Q [1, H, M_tot, D], got {:?}",
            q.shape()
        )));
    };
    let hkv = inputs[2].shape()[1];
    let (k_ptrs, v_ptrs, kv_hs_bytes) =
        build_slot_kv_tables(&inputs[2..2 + b], &ins[2..2 + b], &inputs[2 + b..], &ins[2 + b..], enc)?;

    let rows = m_tot * h;
    let splits = super::fast_attn::flash_decode_splits(max_vis as usize, rows, d);
    let direct_out = splits == 1;

    let mut fp = [0u8; 88];
    fp[0..4].copy_from_slice(&1u32.to_ne_bytes()); // b = 1
    fp[4..8].copy_from_slice(&(h as u32).to_ne_bytes());
    fp[8..12].copy_from_slice(&(hkv as u32).to_ne_bytes());
    fp[12..16].copy_from_slice(&(m_tot as u32).to_ne_bytes()); // tq = m_tot
    fp[16..20].copy_from_slice(&max_vis.to_ne_bytes());
    fp[20..24].copy_from_slice(&(d as u32).to_ne_bytes());
    fp[36..40].copy_from_slice(&(splits as u32).to_ne_bytes());
    fp[40..44].copy_from_slice(&(d as u32).to_ne_bytes());
    fp[48..52].copy_from_slice(&scale_bits.to_ne_bytes());
    fp[52..56].copy_from_slice(&u32::from(direct_out).to_ne_bytes());
    fp[80..88].copy_from_slice(&(q.offset() as u64).to_ne_bytes());

    let dt = crate::kvcache::kernel_dt(node.dtype(), inputs[2].dtype());
    let dec_pso = ctx.pipeline(&format!("t1_attn_flash_decode_batch_d{d}_{dt}"))?;
    if direct_out {
        enc.set_pipeline(&dec_pso);
        enc.set_buffer(0, ins[0].buffer(), 0);
        enc.set_bytes(1, &k_ptrs);
        enc.set_bytes(2, &v_ptrs);
        enc.set_bytes(3, &kv_hs_bytes);
        enc.set_buffer(4, ins[1].buffer(), meta.offset() * 4);
        enc.set_buffer(5, out.buffer(), 0);
        enc.set_bytes(6, &fp);
        enc.set_buffer(7, out.buffer(), 0);
        enc.dispatch_threadgroups(MTLSize::new(1, rows, 1), MTLSize::x(128));
        return Ok(1);
    }

    let part_stride = d + 2;
    let partials = Arc::new(Storage::alloc(rows * splits * part_stride * 4)?);
    let red_pso = ctx.pipeline(&format!("t1_attn_flash_decode_reduce_{}", node.dtype().name()))?;

    enc.set_pipeline(&dec_pso);
    enc.set_buffer(0, ins[0].buffer(), 0);
    enc.set_bytes(1, &k_ptrs);
    enc.set_bytes(2, &v_ptrs);
    enc.set_bytes(3, &kv_hs_bytes);
    enc.set_buffer(4, ins[1].buffer(), meta.offset() * 4);
    enc.set_buffer(5, partials.buffer(), 0);
    enc.set_bytes(6, &fp);
    enc.set_buffer(7, out.buffer(), 0);
    enc.dispatch_threadgroups(MTLSize::new(splits, rows, 1), MTLSize::x(128));

    enc.set_pipeline(&red_pso);
    enc.set_buffer(0, partials.buffer(), 0);
    enc.set_buffer(1, out.buffer(), 0);
    enc.set_bytes(2, &fp);
    enc.dispatch_threadgroups(MTLSize::new(d.div_ceil(32), rows, 1), MTLSize::x(32));

    scratch.push(partials);
    Ok(2)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use crate::{Array, AttnMask, Device, Dtype, Error};

    #[test]
    fn fast_flash_decode_batch_d512_direct_write_split_floor_and_empty_nan() {
        let mut rng = reference::rng::Rng::new(0x0512_ba7c);
        let (d, h, hkv) = (512usize, 8usize, 2usize);
        for (tk, max_vis) in [(12usize, 12u32), (64, 64)] {
            let qv: Vec<f32> = (0..h * 2 * d).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let kv0: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let vv0: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let kv1: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let vv1: Vec<f32> = (0..hkv * tk * d).map(|_| rng.uniform(-0.6, 0.6)).collect();
            let q = Array::from_slice(&qv, &[1, h, 2, d], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
            let k0 = Array::from_slice(&kv0, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
            let v0 = Array::from_slice(&vv0, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
            let k1 = Array::from_slice(&kv1, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
            let v1 = Array::from_slice(&vv1, &[1, hkv, tk, d], Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap();
            let meta = [0u32, 0, 0, tk as u32, 1, 0, 0, tk as u32];
            let b1 = Array::try_fast_flash_decode_batch(
                &q, &meta, &[k0.clone(), k1.clone()], &[v0.clone(), v1.clone()], 1.0 / 22.627417, max_vis,
            )
            .unwrap();
            let b2 = Array::try_fast_flash_decode_batch(
                &q, &meta, &[k0.clone(), k1], &[v0.clone(), v1], 1.0 / 22.627417, max_vis,
            )
            .unwrap();
            assert_eq!(b1.to_bits().unwrap(), b2.to_bits().unwrap(), "batch d=512 tk={tk} determinism");

            let q0 = q.try_slice(2, 0, 1).unwrap();
            let s0 = Array::try_fast_flash_attention(
                &q0, &k0, &v0, 1.0 / 22.627417, AttnMask::Causal { offset: (tk - 1) as u32, window: 0 },
            )
            .unwrap()
            .try_transpose(&[0, 2, 1, 3])
            .unwrap()
            .try_reshape(&[1, 1, h * d])
            .unwrap();
            let got0 = b1.try_slice(1, 0, 1).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let ref0 = s0.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
            let scale = reference::check::max_finite_f32(ref0.iter().map(|x| x.abs())).max(1e-3);
            reference::check::assert_max_diff_le(&got0, &ref0, 2e-2 * scale, &format!("batch vs single d=512 tk={tk}"));
        }

        // Empty visible range (`k_start == k_end`) under `splits == 1` direct-write emits canonical qNaN
        let q = Array::from_slice(&vec![0.5f32; h * 2 * d], &[1, h, 2, d], Device::Gpu).unwrap();
        let k0 = Array::from_slice(&vec![0.5f32; hkv * 4 * d], &[1, hkv, 4, d], Device::Gpu).unwrap();
        let v0 = Array::from_slice(&vec![0.5f32; hkv * 4 * d], &[1, hkv, 4, d], Device::Gpu).unwrap();
        let meta = [0u32, 0, 2, 2, 0, 0, 0, 4];
        let out = Array::try_fast_flash_decode_batch(&q, &meta, &[k0.clone(), k0], &[v0.clone(), v0], 0.05, 4)
            .unwrap()
            .to_bits()
            .unwrap();
        assert!(out[..h * d].iter().all(|&b| b == 0x7fc0_0000), "empty slot 0 must emit canonical qNaN");
        assert!(out[h * d..].iter().all(|&b| b != 0x7fc0_0000), "valid slot 1 must stay finite");
    }

    #[test]
    fn t1_logical_endpoint_accepts_limit_and_refuses_next_row() {
        let a = Array::scalar(0.0, Device::Gpu).unwrap().try_broadcast_to(&[1, 1, 1, 64]).unwrap();
        let mask = |endpoint| AttnMask::Causal { offset: (endpoint - 1) as u32, window: 1 };
        let limit = super::super::fast_attn::T1_LOGICAL_ENDPOINT_MAX;
        let err = "attention logical endpoint 4294966272 exceeds T1 limit 4294966271";
        assert!(Array::try_fast_flash_attention(&a, &a, &a, 1.0, mask(limit)).is_ok());
        assert!(matches!(Array::try_fast_flash_attention(&a, &a, &a, 1.0, mask(limit + 1)),
            Err(Error::Unsupported(msg)) if msg == err));
        assert!(Array::try_fast_flash_decode_batch(&a, &[0, 1, limit as u32 - 1, limit as u32],
            std::slice::from_ref(&a), std::slice::from_ref(&a), 1.0, 1).is_ok());
        assert!(matches!(Array::try_fast_flash_decode_batch(&a, &[0, 1, limit as u32, limit as u32 + 1],
            std::slice::from_ref(&a), std::slice::from_ref(&a), 1.0, 1), Err(Error::Unsupported(msg)) if msg == err));
    }

    #[test]
    fn t1_wide_wrapped_prefill_and_mq_match_flat() {
        let (ring, offset, h, hkv) = (128, 254, 64, 2);
        let mut rng = reference::rng::Rng::new(37);
        for d in [256, 512] {
            for tq in [5, 15, 16, 32] {
                let tk = offset + tq;
                let mut sample = |shape: &[usize]| {
                    let vals: Vec<_> = (0..shape.iter().product()).map(|_| rng.uniform(-0.4, 0.4)).collect();
                    Array::from_slice(&vals, shape, Device::Gpu).unwrap().try_astype(Dtype::BF16).unwrap()
                };
                let (q, k, v) = (sample(&[1, h, tq, d]), sample(&[1, hkv, tk, d]), sample(&[1, hkv, tk, d]));
                let pack = |a: &Array| {
                    let seam = tk % ring;
                    Array::try_concatenate(&[
                        &a.try_slice(2, tk - seam, tk).unwrap(),
                        &a.try_slice(2, tk - ring, tk - seam).unwrap(),
                    ], 2).unwrap()
                };
                let mask = AttnMask::Causal { offset: offset as u32, window: 96 };
                let actual = Array::try_fast_flash_attention_ring(&q, &pack(&k), &pack(&v), 1.0, mask, ring as u32).unwrap();
                let expected = Array::try_fast_flash_attention(&q, &k, &v, 1.0, mask).unwrap();
                assert_eq!(actual.to_bits().unwrap(), expected.to_bits().unwrap(), "D={d} Tq={tq}");
            }
        }
    }
}
