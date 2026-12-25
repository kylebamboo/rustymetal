//! Bounded candidate edit-delta audit using the exporter's quantization kernels.

use super::edit_bundle::{EditBundleEntry, Mxfp8FeedbackOpts, io::patch_native_float_bytes};
use super::stream_ring::{RingLease, ShardCatalog};
use super::verify_quant::{
    ColumnQuantAudit, summarize_column_audits_t0, verify_column_edit_snr_t0,
};
use crate::{Array, Device, Dtype, Error, Result};
use reference::mxfp8::{
    decode_e4m3fn, decode_ue8m0, patch_fp8_bf16scale_in_place, patch_fp8_f32scale_in_place,
    patch_mxfp8_in_place,
};

pub(super) enum Format {
    Native(Dtype),
    Mx(String),
    Block {
        scale: String,
        dtype: Dtype,
        tile: [usize; 2],
    },
}

impl Format {
    pub(super) fn validate(
        catalog: &ShardCatalog,
        weight: &str,
        [m, n]: [usize; 2],
        block: Option<(usize, usize)>,
    ) -> Result<Self> {
        let w = catalog
            .get(weight)
            .ok_or_else(|| Error::Format(format!("missing {weight:?}")))?;
        if let Some(dt @ (Dtype::BF16 | Dtype::F16 | Dtype::F32)) = w.info.rustymetal_dtype() {
            return Ok(Self::Native(dt));
        }
        let invalid = || {
            Error::Format(format!(
                "wsp lowrank-edit: invalid spine format for {weight:?}"
            ))
        };
        if w.info.dtype != "F8_E4M3" {
            return Err(invalid());
        }
        let base = weight.strip_suffix(".weight").ok_or_else(invalid)?;
        let (scale, tensor) = [format!("{base}.weight_scale_inv"), format!("{base}.scale")]
            .into_iter()
            .find_map(|s| Some((s.clone(), catalog.get(&s)?)))
            .ok_or_else(invalid)?;
        let shape = tensor.info.shape.as_slice();
        match tensor.info.dtype.as_str() {
            "U8" | "F8_E8M0" if n.is_multiple_of(32) && shape == [m, n / 32] => Ok(Self::Mx(scale)),
            "F32" | "BF16" => {
                let [gm, gn] = match *shape {
                    [gm, gn] if gm > 0 && gn > 0 => [gm, gn],
                    [gm] if gm == m => [gm, 1],
                    _ => return Err(invalid()),
                };
                let tile = if let Some((bm, bn)) = block {
                    if [gm, gn] != [m.div_ceil(bm), n.div_ceil(bn)] {
                        return Err(invalid());
                    }
                    [bm, bn]
                } else if (gm == 1 || gm == m) && (gn == 1 || gn == n) {
                    [if gm == m { 1 } else { m }, if gn == n { 1 } else { n }]
                } else {
                    return Err(invalid());
                };
                let dtype = if tensor.info.dtype == "F32" {
                    Dtype::F32
                } else {
                    Dtype::BF16
                };
                Ok(Self::Block { scale, dtype, tile })
            }
            _ => Err(invalid()),
        }
    }

    pub(super) fn scale_name(&self) -> Option<&str> {
        match self {
            Self::Native(_) => None,
            Self::Mx(scale) | Self::Block { scale, .. } => Some(scale),
        }
    }

    pub(super) fn decode_lease(
        &self,
        lease: &RingLease,
        name: &str,
        shape: &[usize],
        device: Device,
    ) -> Result<Array> {
        let &[m, n] = shape else {
            return Err(Error::Format(format!(
                "wsp tune-loop: expected matrix {name:?}"
            )));
        };
        let scale = self
            .scale_name()
            .ok_or_else(|| Error::Internal("wsp tune-loop: missing FP8 scale format".into()))?;
        let scale = lease.raw_bytes(scale)?;
        let weight = lease.raw_bytes(name)?;
        if matches!(self, Self::Mx(_)) && scale.contains(&0xff) {
            return Err(Error::Format(format!(
                "wsp tune-loop: invalid UE8M0 scale for {name:?}"
            )));
        }
        let mut bits = Vec::with_capacity(weight.len());
        for i in 0..m {
            for j in 0..n {
                let f = match self {
                    Self::Mx(_) => super::prelude_glm5::mxfp8_dequant(
                        weight[i * n + j],
                        scale[i * (n / 32) + j / 32],
                    ),
                    Self::Block {
                        dtype,
                        tile: [bm, bn],
                        ..
                    } => reference::ops::mul(
                        decode_e4m3fn(weight[i * n + j]),
                        native(*dtype, &scale, (i / bm) * n.div_ceil(*bn) + j / bn),
                    ),
                    Self::Native(_) => {
                        return Err(Error::Internal(
                            "wsp tune-loop: unexpected native FP8 decoder".into(),
                        ));
                    }
                };
                if !f.is_finite() {
                    return Err(Error::Format(format!(
                        "wsp tune-loop: non-finite FP8 weight {name:?}"
                    )));
                }
                bits.push(reference::fp::f32_to_bf16(f));
            }
        }
        Array::from_bits16(&bits, shape, Dtype::BF16, device)
    }

    fn patch(
        &self,
        w: &mut [u8],
        scale: &mut [u8],
        entry: &EditBundleEntry,
        p: &[f64],
    ) -> Result<()> {
        let (m, n, q, r) = (
            entry.out_features,
            entry.in_features,
            &entry.q_f64,
            entry.rank,
        );
        let opts = Mxfp8FeedbackOpts::default();
        let invalid = |e| {
            Error::InvalidArgument(format!(
                "wsp tune-loop: quant audit for {}: {e}",
                entry.bundle_key()
            ))
        };
        match self {
            Self::Native(dt) => {
                patch_native_float_bytes(*dt, w, m, n, p, q, r)?;
            }
            Self::Mx(_) => {
                patch_mxfp8_in_place(w, scale, m, n, p, q, r, opts).map_err(invalid)?;
            }
            Self::Block {
                dtype: Dtype::F32,
                tile: [bm, bn],
                ..
            } => {
                let mut words: Vec<_> = scale
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|&x| f32::from_le_bytes(x))
                    .collect();
                patch_fp8_f32scale_in_place(w, &mut words, m, n, *bm, *bn, p, q, r, opts)
                    .map_err(invalid)?;
                for (dst, value) in scale.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                    *dst = value.to_le_bytes();
                }
            }
            Self::Block { tile: [bm, bn], .. } => {
                let mut words: Vec<_> = scale
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&x| u16::from_le_bytes(x))
                    .collect();
                patch_fp8_bf16scale_in_place(w, &mut words, m, n, *bm, *bn, p, q, r, opts)
                    .map_err(invalid)?;
                for (dst, value) in scale.as_chunks_mut::<2>().0.iter_mut().zip(words) {
                    *dst = value.to_le_bytes();
                }
            }
        }
        Ok(())
    }

    fn value(&self, w: &[u8], scale: &[u8], i: usize, j: usize, n: usize) -> Result<f64> {
        let pos = i * n + j;
        Ok(match self {
            Self::Native(dt) => f64::from(native(*dt, w, pos)),
            Self::Mx(_) => {
                let e = scale[i * (n / 32) + j / 32];
                let scale = decode_ue8m0(e).map_err(|e| Error::Format(e.into()))?;
                f64::from(decode_e4m3fn(w[pos])) * f64::from(scale)
            }
            Self::Block {
                dtype,
                tile: [bm, bn],
                ..
            } => {
                let scale = native(*dtype, scale, (i / bm) * n.div_ceil(*bn) + j / bn);
                f64::from(decode_e4m3fn(w[pos])) * f64::from(scale)
            }
        })
    }

    pub(super) fn audit(
        &self,
        catalog: &ShardCatalog,
        weight: &str,
        entry: &EditBundleEntry,
        gain: f32,
    ) -> Result<f64> {
        if gain == 0.0
            || entry.p_f64.iter().all(|&p| p == 0.0)
            || entry.q_f64.iter().all(|&q| q == 0.0)
        {
            return Ok(f64::INFINITY);
        }
        let p: Vec<_> = entry.p_f64.iter().map(|p| p * f64::from(gain)).collect();
        let w = catalog.read_raw(weight)?;
        let scale = self
            .scale_name()
            .map(|name| catalog.read_raw(name))
            .transpose()?
            .unwrap_or_default();
        let mut w_new = w.clone();
        let mut scale_new = scale.clone();
        self.patch(&mut w_new, &mut scale_new, entry, &p)?;
        let (m, n, r) = (entry.out_features, entry.in_features, entry.rank);
        let (mut base, mut ideal, mut edited) = (vec![0.0; m], vec![0.0; m], vec![0.0; m]);
        let mut audits: Vec<ColumnQuantAudit> = Vec::with_capacity(n);
        for j in 0..n {
            for i in 0..m {
                let mut delta = 0.0_f64;
                for k in 0..r {
                    delta += p[i * r + k] * entry.q_f64[j * r + k];
                }
                base[i] = self.value(&w, &scale, i, j, n)?;
                ideal[i] = base[i] + delta;
                edited[i] = self.value(&w_new, &scale_new, i, j, n)?;
            }
            audits.push(verify_column_edit_snr_t0(&base, &ideal, &base, &edited)?);
        }
        Ok(summarize_column_audits_t0(&audits)?.p05_snr_delta_db)
    }
}

fn native(dtype: Dtype, bytes: &[u8], i: usize) -> f32 {
    let bits = if dtype == Dtype::F32 {
        u32::from_le_bytes(bytes.as_chunks::<4>().0[i])
    } else {
        u32::from(u16::from_le_bytes(bytes.as_chunks::<2>().0[i]))
    };
    dtype.load(bits)
}
