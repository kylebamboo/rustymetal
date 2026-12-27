//! Auxiliary `RMSTREAM` v1 payloads (`<= 2` Gemma 4 YOCO donor `(K_d, V_d)` pairs and
//! `ple_all[:, :, L_start..N, :]` slice) encoded inside reserved header bytes (`112..152`) and
//! `256 B`-aligned chunk tail blocks for zero-copy `Array::from_storage` views.

use crate::alloc::Storage;
use crate::moe_store::METAL_BUFFER_OFFSET_ALIGN;
use crate::{Array, Device, Dtype, Error, Result};
use std::path::Path;
use std::sync::Arc;

/// Descriptor of one cached Gemma 4 YOCO donor `(K_d, V_d)` tensor pair (`[1, hkv, n_tok, hd]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YocoDonorSpec {
    pub slot: u32,
    pub hkv: u32,
    pub hd: u32,
}

/// Optional auxiliary payload layout stored in reserved `RMSTREAM` v1 header bytes `112..152`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RmStreamAuxSpec {
    pub yoco_donors: Vec<YocoDonorSpec>,
    pub ple_layers: u32,
    pub ple_dim: u32,
}

impl RmStreamAuxSpec {
    pub fn is_empty(&self) -> bool {
        self.yoco_donors.is_empty() && self.ple_layers == 0
    }

    /// Extra per-token bytes contributed by cached YOCO donors (`2 * hkv * hd * dt`) and PLE slice.
    pub fn aux_tok_bytes(&self, h_dtype: Dtype) -> Result<usize> {
        let elem = h_dtype.size();
        let mut total = 0usize;
        for d in &self.yoco_donors {
            let one = (d.hkv as usize)
                .checked_mul(d.hd as usize)
                .and_then(|v| v.checked_mul(2))
                .and_then(|v| v.checked_mul(elem))
                .ok_or_else(|| Error::InvalidArgument("RMSTREAM YOCO donor stride overflow".into()))?;
            total = total
                .checked_add(one)
                .ok_or_else(|| Error::InvalidArgument("RMSTREAM aux stride overflow".into()))?;
        }
        if self.ple_layers > 0 {
            let ple = (self.ple_layers as usize)
                .checked_mul(self.ple_dim as usize)
                .and_then(|v| v.checked_mul(elem))
                .ok_or_else(|| Error::InvalidArgument("RMSTREAM PLE stride overflow".into()))?;
            total = total
                .checked_add(ple)
                .ok_or_else(|| Error::InvalidArgument("RMSTREAM aux stride overflow".into()))?;
        }
        Ok(total)
    }

    pub(super) fn encode_header(&self, hdr: &mut [u8]) -> Result<()> {
        if self.yoco_donors.len() > 2 {
            return Err(Error::Unsupported(format!(
                "RMSTREAM supports <= 2 Gemma 4 YOCO donors, got {}",
                self.yoco_donors.len()
            )));
        }
        let mut flags = 0u32;
        if !self.yoco_donors.is_empty() {
            flags |= 1;
        }
        if self.ple_layers > 0 {
            flags |= 2;
        }
        hdr[112..116].copy_from_slice(&flags.to_le_bytes());
        hdr[116..120].copy_from_slice(&(self.yoco_donors.len() as u32).to_le_bytes());
        for (i, d) in self.yoco_donors.iter().enumerate() {
            let base = 120 + i * 12;
            hdr[base..base + 4].copy_from_slice(&d.slot.to_le_bytes());
            hdr[base + 4..base + 8].copy_from_slice(&d.hkv.to_le_bytes());
            hdr[base + 8..base + 12].copy_from_slice(&d.hd.to_le_bytes());
        }
        hdr[144..148].copy_from_slice(&self.ple_layers.to_le_bytes());
        hdr[148..152].copy_from_slice(&self.ple_dim.to_le_bytes());
        Ok(())
    }

    pub(super) fn decode_header(hdr: &[u8; 256], path: &Path) -> Result<Self> {
        let u32_at = |o: usize| u32::from_le_bytes([hdr[o], hdr[o + 1], hdr[o + 2], hdr[o + 3]]);
        let flags = u32_at(112);
        let n_donors = u32_at(116) as usize;
        if (flags & !3u32) != 0 || n_donors > 2 || ((flags & 1) != 0) != (n_donors > 0) {
            return Err(Error::Format(format!(
                "extent: REFUSED: corrupt prefix stream '{}': invalid aux flags/donors ({flags}/{n_donors})",
                path.display()
            )));
        }
        let mut yoco_donors = Vec::with_capacity(n_donors);
        for i in 0..n_donors {
            let base = 120 + i * 12;
            let slot = u32_at(base);
            let hkv = u32_at(base + 4);
            let hd = u32_at(base + 8);
            if hkv == 0 || hd == 0 {
                return Err(Error::Format(format!(
                    "extent: REFUSED: corrupt prefix stream '{}': donor {i} has zero hkv/hd ({hkv}/{hd})",
                    path.display()
                )));
            }
            if yoco_donors.iter().any(|d: &YocoDonorSpec| d.slot == slot) {
                return Err(Error::Format(format!(
                    "extent: REFUSED: corrupt prefix stream '{}': duplicate YOCO donor slot {slot}",
                    path.display()
                )));
            }
            yoco_donors.push(YocoDonorSpec { slot, hkv, hd });
        }
        let ple_layers = u32_at(144);
        let ple_dim = u32_at(148);
        if ((flags & 2) != 0) != (ple_layers > 0) {
            return Err(Error::Format(format!(
                "extent: REFUSED: corrupt prefix stream '{}': aux PLE flag/count mismatch ({flags}/{ple_layers})",
                path.display()
            )));
        }
        if ple_layers > 0 && ple_dim == 0 {
            return Err(Error::Format(format!(
                "extent: REFUSED: corrupt prefix stream '{}': ple_layers > 0 with ple_dim == 0",
                path.display()
            )));
        }
        Ok(Self { yoco_donors, ple_layers, ple_dim })
    }
}

/// Optional per-chunk auxiliary raw LE tensor bytes aligned to `256 B` after `records`.
#[derive(Clone, Debug, Default)]
pub struct RmStreamAuxChunkInput {
    /// Raw LE bytes of `(K_d, V_d)` for each donor in `RmStreamAuxSpec::yoco_donors`.
    pub yoco_kv_bytes: Vec<(Vec<u8>, Vec<u8>)>,
    /// Raw LE bytes of `ple_all[:, :, L_start..N, :]` (`[1, n_tok, ple_layers, ple_dim]`).
    pub ple_bytes: Option<Vec<u8>>,
}

pub(super) fn append_chunk_aux(
    buf: &mut Vec<u8>,
    start_len: usize,
    spec: &RmStreamAuxSpec,
    aux: Option<&RmStreamAuxChunkInput>,
    n_tok: usize,
    h_dtype: Dtype,
) -> Result<()> {
    if spec.is_empty() {
        return Ok(());
    }
    let Some(aux) = aux else {
        return Err(Error::InvalidArgument("RMSTREAM aux spec present without chunk aux bytes".into()));
    };
    if aux.yoco_kv_bytes.len() != spec.yoco_donors.len() {
        return Err(Error::InvalidArgument("RMSTREAM yoco donor count mismatch".into()));
    }
    let elem = h_dtype.size();
    let mut offsets = [0u64; 5]; // d0_k, d0_v, d1_k, d1_v, ple
    let align_up = |b: &mut Vec<u8>| -> u64 {
        let rel = (b.len() - start_len).next_multiple_of(METAL_BUFFER_OFFSET_ALIGN);
        b.resize(start_len + rel, 0);
        rel as u64
    };
    let aux_start_rel = align_up(buf);
    for (i, (ds, (kb, vb))) in spec.yoco_donors.iter().zip(&aux.yoco_kv_bytes).enumerate() {
        let want = n_tok * ds.hkv as usize * ds.hd as usize * elem;
        if kb.len() != want || vb.len() != want {
            return Err(Error::InvalidArgument(format!(
                "RMSTREAM donor {i} bytes ({}/{}) != expected {want}",
                kb.len(),
                vb.len()
            )));
        }
        offsets[i * 2] = align_up(buf);
        buf.extend_from_slice(kb);
        offsets[i * 2 + 1] = align_up(buf);
        buf.extend_from_slice(vb);
    }
    if spec.ple_layers > 0 {
        let Some(ref pb) = aux.ple_bytes else {
            return Err(Error::InvalidArgument("RMSTREAM missing chunk PLE bytes".into()));
        };
        let want = n_tok * spec.ple_layers as usize * spec.ple_dim as usize * elem;
        if pb.len() != want {
            return Err(Error::InvalidArgument(format!(
                "RMSTREAM PLE bytes {} != expected {want}",
                pb.len()
            )));
        }
        offsets[4] = align_up(buf);
        buf.extend_from_slice(pb);
    }
    let chunk_total = (buf.len() - start_len) as u64;
    let aux_total = chunk_total.saturating_sub(aux_start_rel);
    let ch_hdr = &mut buf[start_len..start_len + 128];
    ch_hdr[56..64].copy_from_slice(&chunk_total.to_le_bytes());
    ch_hdr[64..72].copy_from_slice(&aux_start_rel.to_le_bytes());
    for (idx, off) in offsets.iter().enumerate() {
        let o = 72 + idx * 8;
        ch_hdr[o..o + 8].copy_from_slice(&off.to_le_bytes());
    }
    ch_hdr[112..120].copy_from_slice(&aux_total.to_le_bytes());
    Ok(())
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(super) fn decode_chunk_aux(
    ch_hdr_raw: &[u8],
    spec: &RmStreamAuxSpec,
    storage: &Arc<Storage>,
    n_tok: usize,
    h_dtype: Dtype,
    byte_len: usize,
    rec_end: usize,
    device: Device,
    path: &Path,
) -> Result<(Vec<(usize, Array, Array)>, Option<Array>)> {
    if spec.is_empty() {
        return Ok((Vec::new(), None));
    }
    let u64_at = |o: usize| -> usize {
        u64::from_le_bytes([
            ch_hdr_raw[o], ch_hdr_raw[o + 1], ch_hdr_raw[o + 2], ch_hdr_raw[o + 3],
            ch_hdr_raw[o + 4], ch_hdr_raw[o + 5], ch_hdr_raw[o + 6], ch_hdr_raw[o + 7],
        ]) as usize
    };
    let elem = h_dtype.size();
    let mk_view = |off: usize, shape: &[usize], label: &str| -> Result<Array> {
        let n_elems: usize = shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| {
            Error::Format(format!("extent: REFUSED: corrupt prefix stream '{}': {label} shape overflow", path.display()))
        })?;
        let n_bytes = n_elems.checked_mul(elem).ok_or_else(|| {
            Error::Format(format!("extent: REFUSED: corrupt prefix stream '{}': {label} bytes overflow", path.display()))
        })?;
        if off < rec_end
            || !off.is_multiple_of(METAL_BUFFER_OFFSET_ALIGN)
            || off.checked_add(n_bytes).is_none_or(|e| e > byte_len)
        {
            return Err(Error::Format(format!(
                "extent: REFUSED: corrupt prefix stream '{}': {label} offset/bounds invalid",
                path.display()
            )));
        }
        Array::from_storage(Arc::clone(storage), h_dtype, shape, off / elem, device)
    };
    let mut donors = Vec::with_capacity(spec.yoco_donors.len());
    for (i, ds) in spec.yoco_donors.iter().enumerate() {
        let k_off = u64_at(72 + i * 16);
        let v_off = u64_at(80 + i * 16);
        let shape = [1, ds.hkv as usize, n_tok, ds.hd as usize];
        let k = mk_view(k_off, &shape, "yoco_k")?;
        let v = mk_view(v_off, &shape, "yoco_v")?;
        donors.push((ds.slot as usize, k, v));
    }
    let ple_slice = if spec.ple_layers > 0 {
        let p_off = u64_at(104);
        Some(mk_view(p_off, &[1, n_tok, spec.ple_layers as usize, spec.ple_dim as usize], "ple_slice")?)
    } else {
        None
    };
    Ok((donors, ple_slice))
}
