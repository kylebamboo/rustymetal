//! Qwen4 N-gram hashed Per-Layer Embeddings (`per_layer_token_embd`, `docs/FP_CONTRACT_QWEN4.md` §4):
//! - [`PleConfig`]: N-gram hash and head-slice hyper-parameters (`qwen4exp.ple.*`).
//! - [`PleTable`]: re-exported from [`crate::ple`].
//! - [`PleLayer`]: signed-sqrt gated multi-stream injection + dilated causal depthwise convolution.

use super::grouped_rms_norm_with;
use crate::linear::{conv_of_rows, sigmoid_f32, silu_f32};
use crate::nn::Linear;
pub use crate::ple::{PleStepTicket, PleTable};
use crate::{Array, BinaryOp, CompareOp, Dtype, Error, Result};

/// N-gram hashed Per-Layer Embedding (PLE) hyper-parameters (`qwen4exp.ple.*`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleConfig {
    pub layer: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Total PLE hash heads per token: `(ngram_size - 1) * heads_per_ngram`.
    pub fn n_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1).saturating_mul(self.heads_per_ngram)
    }

    /// Cached dilated-conv history rows: `(conv_kernel - 1) * ngram_size`.
    pub fn hist_rows(&self) -> usize {
        self.conv_kernel.saturating_sub(1).saturating_mul(self.ngram_size)
    }

    /// Validate PLE dimensions and head slices fail-closed before hashing or gathering.
    pub fn validate(&self, table_rows: usize) -> Result<usize> {
        if self.ngram_size < 2 || self.heads_per_ngram == 0 || self.head_dim == 0 || self.conv_kernel == 0 {
            return Err(Error::InvalidArgument(
                "PleConfig requires ngram_size >= 2 and positive heads_per_ngram, head_dim, conv_kernel".into(),
            ));
        }
        let nh = (self.ngram_size - 1)
            .checked_mul(self.heads_per_ngram)
            .ok_or_else(|| Error::Format("PleConfig n_heads overflow".into()))?;
        if self.layer_multipliers.len() < self.ngram_size
            || self.head_offsets.len() != nh
            || self.head_vocab_sizes.len() != nh
        {
            return Err(Error::Format(format!(
                "PleConfig slice lengths (mults={}, offsets={}, vocabs={}) do not match ngram_size={} / n_heads={nh}",
                self.layer_multipliers.len(),
                self.head_offsets.len(),
                self.head_vocab_sizes.len(),
                self.ngram_size
            )));
        }
        for h in 0..nh {
            let (off, vs) = (self.head_offsets[h], self.head_vocab_sizes[h]);
            let end = off.checked_add(vs).and_then(|e| usize::try_from(e).ok());
            if vs == 0 || end.is_none_or(|e| e > table_rows) {
                return Err(Error::Format(format!(
                    "PleConfig head {h} range ({off}, +{vs}) invalid or exceeds table rows {table_rows}"
                )));
            }
        }
        Ok(nh)
    }
}

/// Per-layer PLE injection block on the designated recurrent layer (`docs/FP_CONTRACT_QWEN4.md` §4.3).
pub struct PleLayer {
    pub key: Linear,
    pub value: Linear,
    pub norm_key: Array,
    pub norm_query: Array,
    pub norm_conv: Array,
    pub conv_taps: Vec<Array>,
    pub ngram_size: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl PleLayer {
    /// Inject `ple_emb` (`[B, T, H_ple * D_ple]`) into `res_hc` (`[B, T, H_c, D]`), returning
    /// `(res_hc', next_conv_hist)`.
    pub fn forward(&self, res_hc: &Array, ple_emb: &Array, prev_conv: Option<&Array>) -> Result<(Array, Array)> {
        self.forward_with(res_hc, ple_emb, prev_conv, crate::MatmulImpl::Exact)
    }

    pub fn forward_with(
        &self,
        res_hc: &Array,
        ple_emb: &Array,
        prev_conv: Option<&Array>,
        mm: crate::MatmulImpl,
    ) -> Result<(Array, Array)> {
        self.forward_with_spec(res_hc, ple_emb, prev_conv, mm, false, None)
            .map(|(r, h, _)| (r, h))
    }

    pub(crate) fn forward_with_spec(
        &self,
        res_hc: &Array,
        ple_emb: &Array,
        prev_conv: Option<&Array>,
        mm: crate::MatmulImpl,
        capture_steps: bool,
        unit_d: Option<&Array>,
    ) -> Result<(Array, Array, Vec<Array>)> {
        let &[b, t, hc, d] = res_hc.shape() else {
            return Err(Error::InvalidArgument(format!(
                "PleLayer expects [B, T, Hc, D], got {:?}",
                res_hc.shape()
            )));
        };
        let (dt, dev) = (res_hc.dtype(), res_hc.device());
        let hc_dim = hc * d;
        let key = grouped_rms_norm_with(
            &self.key.forward_with(ple_emb, mm)?.try_reshape(&[b, t, hc, d])?,
            &self.norm_key,
            self.eps,
            unit_d,
        )?;
        let val = self.value.forward_with(ple_emb, mm)?;
        let query = grouped_rms_norm_with(res_hc, &self.norm_query, self.eps, unit_d)?;
        let scale = Array::scalar(reference::ops::rsqrt(d as f32), dev)?.try_astype(dt)?;
        let s = key
            .try_binary(&query, BinaryOp::Mul)?
            .try_sum_axes(&[-1], true)?
            .try_binary(&scale, BinaryOp::Mul)?;
        let zero = Array::scalar(0.0, dev)?.try_astype(dt)?;
        let one = Array::scalar(1.0, dev)?.try_astype(dt)?;
        let neg_one = Array::scalar(-1.0, dev)?.try_astype(dt)?;
        let floor = Array::scalar(1e-6, dev)?.try_astype(dt)?;
        let mag = s.try_abs()?.try_binary(&floor, BinaryOp::Maximum)?.try_sqrt()?;
        let neg_or_zero = Array::try_where(&s.try_compare(&zero, CompareOp::Lt)?, &neg_one, &zero)?;
        let sgn = Array::try_where(&s.try_compare(&zero, CompareOp::Gt)?, &one, &neg_or_zero)?;
        let gate = sigmoid_f32(&sgn.try_binary(&mag, BinaryOp::Mul)?.try_astype(Dtype::F32)?)?.try_astype(dt)?;
        let gated = val.try_reshape(&[b, t, 1, d])?.try_binary(&gate, BinaryOp::Mul)?;
        let normed = grouped_rms_norm_with(&gated, &self.norm_conv, self.eps, unit_d)?.try_reshape(&[b, t, hc_dim])?;

        let hist = self.conv_kernel.saturating_sub(1) * self.ngram_size;
        let padded = if hist == 0 {
            normed.clone()
        } else {
            let zero_h;
            let h0 = match prev_conv {
                Some(p) => p,
                None => {
                    zero_h = Array::scalar(0.0, dev)?
                        .try_astype(dt)?
                        .try_broadcast_to(&[b, hist, hc_dim])?
                        .try_contiguous()?;
                    &zero_h
                }
            };
            Array::try_concatenate(&[h0, &normed], 1)?
        };
        let rows: Vec<Array> = (0..self.conv_kernel)
            .map(|k| padded.try_slice(1, k * self.ngram_size, k * self.ngram_size + t))
            .collect::<Result<_>>()?;
        let conv_raw = conv_of_rows(&rows, &self.conv_taps, dt)?;
        let conv_out = silu_f32(&conv_raw.try_astype(Dtype::F32)?)?
            .try_astype(dt)?
            .try_reshape(&[b, t, hc, d])?;
        let next_hist = if hist == 0 {
            Array::scalar(0.0, dev)?.try_astype(dt)?.try_broadcast_to(&[b, 0, hc_dim])?
        } else {
            padded.try_slice(1, t, t + hist)?.try_copy()?
        };
        let mut step_hists = Vec::new();
        if capture_steps && t > 1 {
            step_hists.reserve(t - 1);
            for p in 1..t {
                let sh = if hist == 0 {
                    next_hist.clone()
                } else {
                    padded.try_slice(1, p, p + hist)?.try_copy()?
                };
                step_hists.push(sh);
            }
        }
        let delta = gated.try_binary(&conv_out, BinaryOp::Add)?;
        Ok((res_hc.try_binary(&delta, BinaryOp::Add)?, next_hist, step_hists))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgmlType;
    use crate::{Device, Dtype};

    fn q8_0_table(rows: usize, cols: usize) -> Vec<u8> {
        assert!(cols.is_multiple_of(32));
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for blk in 0..(cols / 32) {
                out.extend_from_slice(&[0x00, 0x3c]);
                for j in 0..32 {
                    out.push(((r * 32 + j * 7 + blk * 3) % 251) as u8);
                }
            }
        }
        out
    }

    #[test]
    fn no_mmap_slices_table_only_and_matches_mmap_gather() {
        let (cols, rows) = (64usize, 64usize);
        let rb = (cols / 32) * 34;
        let table_bytes = rows * rb;
        let (offset, suffix) = (17usize, 13usize);
        let table = q8_0_table(rows, cols);
        let path = std::env::temp_dir().join(format!("rustymetal-ple-no-mmap-{}.bin", std::process::id()));
        let mut file_bytes = vec![0xa5u8; offset];
        file_bytes.extend_from_slice(&table);
        file_bytes.extend_from_slice(&vec![0x5au8; suffix][..]);
        std::fs::write(&path, &file_bytes).unwrap();

        let owned = PleTable::from_file_with_policy(
            &path,
            std::fs::File::open(&path).unwrap(),
            offset,
            offset + table_bytes,
            table_bytes,
            rows,
            cols,
            GgmlType::Q8_0,
            Some(0.5),
            false,
            false,
            false,
        )
        .unwrap();
        assert!(!owned.is_mapped());
        assert_eq!(owned.host_owned_bytes(), table_bytes);

        let mapped = PleTable::from_file_with_policy(
            &path,
            std::fs::File::open(&path).unwrap(),
            offset,
            offset + table_bytes,
            table_bytes,
            rows,
            cols,
            GgmlType::Q8_0,
            Some(0.5),
            true,
            false,
            false,
        )
        .unwrap();
        assert!(mapped.is_mapped());
        assert_eq!(mapped.host_owned_bytes(), 0);

        let pc = PleConfig {
            layer: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            head_dim: cols,
            conv_kernel: 1,
            eos_token_id: 7,
            layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9],
            head_offsets: vec![0],
            head_vocab_sizes: vec![u64::try_from(rows).unwrap()],
        };
        let seq: Vec<u32> = (0..8u32).map(|i| (i * 7 + 3) % 63).collect();
        let own_bits = owned.gather(&[], &seq, 1, &pc, Dtype::F32, Device::Cpu).unwrap().to_bits().unwrap();
        let map_bits = mapped.gather(&[], &seq, 1, &pc, Dtype::F32, Device::Cpu).unwrap().to_bits().unwrap();
        assert_eq!(own_bits, map_bits, "owned slice-read gather != mapped gather");
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn range_past_file_len_is_format_error_under_both_modes() {
        let (cols, rows) = (64usize, 64usize);
        let table_bytes = rows * (cols / 32) * 34;
        let offset = 4096usize;
        let end = offset + table_bytes;
        let path = std::env::temp_dir().join(format!("rustymetal-ple-trunc-{}.bin", std::process::id()));
        std::fs::write(&path, [0u8; 64]).unwrap();
        for allow_mmap in [false, true] {
            let res = PleTable::from_file_with_policy(
                &path,
                std::fs::File::open(&path).unwrap(),
                offset,
                end,
                table_bytes,
                rows,
                cols,
                GgmlType::Q8_0,
                None,
                allow_mmap,
                false,
                false,
            );
            assert!(matches!(res, Err(Error::Format(_))), "expected Error::Format (allow_mmap={allow_mmap})");
        }
        std::fs::remove_file(&path).ok();
    }
}
