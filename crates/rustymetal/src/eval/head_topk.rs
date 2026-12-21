//! Exact rerank over a gathered shortlist of LM-head vocab rows (slice 1 of the
//! `ExecMode::Fast` head top-k path: the pure-Rust gather + rerank; the coarse T1 top-k kernel
//! is slice 2 and out of scope here).
//!
//! The emitted token is the exact T2 argmax of the reranked head rows; the coarse pass (slice 2)
//! is a selector only, never an arithmetic path.

use crate::array::Array;
use crate::gguf_quant::GgufWeight;
use crate::Dtype;
use kernels::metal::{Error, Result};

/// Rerank the coarse top-k shortlist `ids` exactly: gather those vocab rows of the 2-D GGUF
/// head `head`, score them against the single-row hidden state `x` with the exact T2 GGUF
/// matrix-vector product (`gguf_qmatvec_n8` when `ids.len() <= QMV_N8_MAX_N`), and return the
/// winning **vocab token id**.
///
/// The selection is the reference argmax total order over `(flush(score), vocab_id)` with
/// identity `(f32::NEG_INFINITY, u32::MAX)` (`reference::reduce::argmax_combine`), so ties
/// (incl. `+0.0` vs `-0.0`) and NaNs resolve to the lowest vocab token id — the same winner as
/// `reference::reduce::argmax_row_f32` over the full row whenever that winner is in `ids`,
/// regardless of the order of `ids`.
///
/// Wired into the greedy decode branch by slice 2 (the coarse T1 top-k kernel), which is out of
/// scope for this slice.
#[allow(dead_code)]
pub(crate) fn rerank_argmax(x: &Array, head: &GgufWeight, ids: &Array) -> Result<u32> {
    if head.shape().len() != 2 {
        return Err(Error::InvalidArgument(format!(
            "head_topk: head {:?} is not 2-D [V, K]",
            head.shape()
        )));
    }
    let k = head.cols();
    if !x.dtype().is_float() {
        return Err(Error::InvalidArgument(format!(
            "head_topk: x must be a float array, got {:?}",
            x.dtype()
        )));
    }
    let nd = x.ndim();
    if !matches!(nd, 2 | 3) || x.shape()[..nd - 1].iter().any(|&d| d != 1) || x.shape()[nd - 1] != k {
        return Err(Error::InvalidArgument(format!(
            "head_topk: x {:?} is not a single-row [1, K] / [1, 1, K] matching head K={k}",
            x.shape()
        )));
    }
    if ids.dtype() != Dtype::U32 || ids.ndim() != 1 || ids.size() == 0 {
        return Err(Error::InvalidArgument(format!(
            "head_topk: ids must be non-empty 1-D U32, got {:?} {:?}",
            ids.shape(),
            ids.dtype()
        )));
    }
    let rows = head.try_take_rows(ids)?;
    let scores = x.try_gguf_matmul(&rows)?.try_astype(Dtype::F32)?;
    let scores = scores.to_vec()?;
    let ids = ids.to_bits()?;
    Ok(select_argmax(&scores, &ids))
}

/// The locked selection rule: fold `(flush(score), vocab_id)` with the reference argmax combine
/// from `(-inf, u32::MAX)`, so ties and NaNs resolve to the lowest vocab token id.
fn select_argmax(scores: &[f32], ids: &[u32]) -> u32 {
    debug_assert_eq!(scores.len(), ids.len());
    let mut best = (f32::NEG_INFINITY, u32::MAX);
    for (&score, &vocab_id) in scores.iter().zip(ids) {
        best = reference::reduce::argmax_combine(best, (reference::fp::flush(score), vocab_id));
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::{rerank_argmax, select_argmax};
    use crate::gguf::GgmlType;
    use crate::{Array, Device, Error, GgufFormat, GgufWeight};

    /// Gathered-row scores are bit-identical to the same indices of the full-row matmul for
    /// Q4_K and Q6_K on both devices, and `rerank_argmax` returns the full-row argmax whenever
    /// that winner is in `ids`.
    #[test]
    fn gathered_rows_bit_equal_and_rerank_matches_full_argmax() {
        let (n, k) = (64usize, 256usize);
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin() * 1.25).collect();
        for (fmt, ty) in [(GgufFormat::Q4K, GgmlType::Q4_K), (GgufFormat::Q6K, GgmlType::Q6_K)] {
            let raw = crate::gguf_quantize::encode(ty, &w_f32, k, 1, None).unwrap();
            let wg = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Gpu).unwrap();
            let wc = GgufWeight::from_blocks(&raw, fmt, &[n, k], Device::Cpu).unwrap();
            let x_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.071).cos() * 0.9).collect();
            let xg = Array::from_slice(&x_vals, &[1, k], Device::Gpu).unwrap();
            let xc = Array::from_slice(&x_vals, &[1, k], Device::Cpu).unwrap();

            let full_g = xg.try_gguf_matmul(&wg).unwrap().to_bits().unwrap();
            let full_c = xc.try_gguf_matmul(&wc).unwrap().to_bits().unwrap();
            assert_eq!(full_g, full_c, "full-row GPU/CPU parity {fmt:?}");
            let full_f32: Vec<f32> = full_g.iter().map(|&b| f32::from_bits(b)).collect();
            let winner = reference::reduce::argmax_row_f32(&full_f32);

            // A shortlist containing the winner plus scattered rows, deliberately unsorted.
            let mut ids: Vec<u32> = (0..n as u32).step_by(7).collect();
            if !ids.contains(&winner) {
                ids.push(winner);
            }
            ids.reverse();

            for dev in [Device::Gpu, Device::Cpu] {
                let (x, w, full) = if dev == Device::Gpu {
                    (&xg, &wg, &full_g)
                } else {
                    (&xc, &wc, &full_c)
                };
                let ids_arr = Array::from_indices(&ids, &[ids.len()], dev).unwrap();
                let gathered = x.try_gguf_matmul(&w.try_take_rows(&ids_arr).unwrap()).unwrap().to_bits().unwrap();
                assert_eq!(gathered.len(), ids.len());
                for (j, &id) in ids.iter().enumerate() {
                    assert_eq!(gathered[j], full[id as usize], "{fmt:?} {dev:?} gathered row {j} (vocab {id})");
                }
                assert_eq!(rerank_argmax(x, w, &ids_arr).unwrap(), winner, "{fmt:?} {dev:?}");
            }

            // The [1, 1, K] single-row form scores identically and reranks the same.
            let x3 = Array::from_slice(&x_vals, &[1, 1, k], Device::Gpu).unwrap();
            assert_eq!(x3.try_gguf_matmul(&wg).unwrap().to_bits().unwrap(), full_g, "{fmt:?} [1,1,K]");
            let ids_arr = Array::from_indices(&ids, &[ids.len()], Device::Gpu).unwrap();
            assert_eq!(rerank_argmax(&x3, &wg, &ids_arr).unwrap(), winner, "{fmt:?} [1,1,K]");
        }
    }

    /// The single-row GGUF matvec uses `Mr1N8` (`gguf_qmatvec_n8`) up to N = 1024 and `Mr1`
    /// beyond it.
    #[test]
    fn gguf_qmm_schedule_is_mr1n8_through_1024() {
        use super::super::quant::{QmmSchedule, gguf_qmm_schedule};
        for k in [16usize, 32, 1024] {
            assert_eq!(gguf_qmm_schedule(1, 1, k), QmmSchedule::Mr1N8, "k={k}");
        }
        assert_eq!(gguf_qmm_schedule(1, 1, 1025), QmmSchedule::Mr1);
    }

    /// The selection rule matches `argmax_row_f32` for equal scores, `+0.0` vs `-0.0`, NaN
    /// beating finite values, subnormal flushing, and unsorted shortlists.
    #[test]
    fn select_rule_matches_argmax_row_f32() {
        // (full row, shortlist vocab ids): every shortlist contains the full-row argmax and is
        // deliberately unsorted.
        let cases: Vec<(Vec<f32>, Vec<u32>)> = vec![
            // Equal scores: the lower vocab id wins (matching the full-row first-max).
            (vec![1.0, 3.0, 3.0, 2.0], vec![3, 1, 0]),
            // +0.0 vs -0.0 tie: the lower vocab id wins.
            (vec![-0.0, 0.0, -1.0], vec![2, 0, 1]),
            // NaN beats finite values; the lowest-vocab NaN wins.
            (vec![1.0, f32::NAN, 5.0, f32::NAN], vec![3, 0, 1]),
            // A NaN at a higher vocab id must not beat a NaN at a lower vocab id.
            (vec![f32::NAN, 2.0, f32::NAN], vec![2, 0]),
            // Subnormals flush to signed zero and tie with zero at the lower vocab id.
            (vec![f32::from_bits(1), f32::from_bits(5), 0.0], vec![2, 1, 0]),
        ];
        for (full, ids) in cases {
            let want = reference::reduce::argmax_row_f32(&full);
            assert!(ids.contains(&want), "shortlist must contain the full-row winner {want}");
            let subset: Vec<f32> = ids.iter().map(|&i| full[i as usize]).collect();
            assert_eq!(select_argmax(&subset, &ids), want, "full={full:?} ids={ids:?}");
        }
    }

    /// Input validation rejects empty / non-U32 / non-1-D `ids`, multi-row `x`, K mismatch,
    /// non-float `x`, and a non-2-D head.
    #[test]
    fn input_validation_rejects_bad_arguments() {
        let (n, k) = (16usize, 256usize);
        let w_f32: Vec<f32> = (0..n * k).map(|i| ((i as f32) * 0.137).sin()).collect();
        let raw = crate::gguf_quantize::encode(GgmlType::Q4_K, &w_f32, k, 1, None).unwrap();
        let head = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[n, k], Device::Gpu).unwrap();
        let x_vals: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.071).cos()).collect();
        let x = Array::from_slice(&x_vals, &[1, k], Device::Gpu).unwrap();
        let good_ids = Array::from_indices(&[0, 1, 2], &[3], Device::Gpu).unwrap();

        assert!(rerank_argmax(&x, &head, &good_ids).is_ok(), "good case");

        let empty = Array::from_indices(&[], &[0], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x, &head, &empty), Err(Error::InvalidArgument(_))));

        let f32_ids = Array::from_slice(&[0.0, 1.0], &[2], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x, &head, &f32_ids), Err(Error::InvalidArgument(_))));

        let mat_ids = Array::from_indices(&[0, 1, 2, 3], &[2, 2], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x, &head, &mat_ids), Err(Error::InvalidArgument(_))));

        let x2 = Array::from_slice(&x_vals.repeat(2), &[2, k], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x2, &head, &good_ids), Err(Error::InvalidArgument(_))));

        let x_short = Array::from_slice(&x_vals[..k - 1], &[1, k - 1], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x_short, &head, &good_ids), Err(Error::InvalidArgument(_))));

        let x_u32 = Array::from_indices(&vec![0; k], &[1, k], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x_u32, &head, &good_ids), Err(Error::InvalidArgument(_))));

        let head3 = GgufWeight::from_blocks(&raw, GgufFormat::Q4K, &[1, n, k], Device::Gpu).unwrap();
        assert!(matches!(rerank_argmax(&x, &head3, &good_ids), Err(Error::InvalidArgument(_))));
    }
}
