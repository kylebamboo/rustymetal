//! `repack_into_slices`: raw GGUF blocks -> aligned `qs` / `meta` planes (bits moved only);
//! Q4_0, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K and Q1_0 keep their GGUF bytes in `qs` with no `meta` plane.

use super::pack;
use super::{le16, le32, GgufFormat};

/// Repack raw GGUF blocks (`n` rows of `k` weights, rows back to back) directly into pre-allocated
/// destination slices (`qs_out` of length `n * fmt.qs_per_row(k)`, and either `meta_u32` or
/// `meta_u16` of length `n * fmt.meta_per_row(k)`, empty or `None` for an interleaved format). Exact: moves bits only, zero heap allocations.
pub fn repack_into_slices(
    fmt: GgufFormat,
    raw: &[u8],
    n: usize,
    k: usize,
    qs_out: &mut [u32],
    mut meta_u32: Option<&mut [u32]>,
    mut meta_u16: Option<&mut [u16]>,
) -> Result<(), String> {
    let len = fmt.raw_len(n, k)?;
    if raw.len() != len {
        return Err(format!("{}: {} bytes for [{n}, {k}], expected {len}", fmt.name(), raw.len()));
    }
    let q_words = n * fmt.qs_per_row(k);
    let m_elems = n * fmt.meta_per_row(k);
    if qs_out.len() != q_words {
        return Err(format!("{}: qs slice len {} != {q_words}", fmt.name(), qs_out.len()));
    }
    if let Some(m) = meta_u32.as_deref()
        && m.len() != m_elems
    {
        return Err(format!("{}: meta u32 slice len {} != {m_elems}", fmt.name(), m.len()));
    }
    if let Some(m) = meta_u16.as_deref()
        && m.len() != m_elems
    {
        return Err(format!("{}: meta u16 slice len {} != {m_elems}", fmt.name(), m.len()));
    }
    let mut qi = 0usize;
    let mut mi = 0usize;
    let mut push_meta = |v: u32| {
        if let Some(m) = meta_u32.as_deref_mut() {
            m[mi] = v;
        }
        if let Some(m) = meta_u16.as_deref_mut() {
            m[mi] = v as u16;
        }
        mi += 1;
    };
    use pack::pack16_q4;
    for blk in raw.chunks_exact(fmt.block_bytes()) {
        match fmt {
            GgufFormat::Q2K | GgufFormat::Q4K | GgufFormat::Q5K => {
                // These U32 carriers preserve each block's little-endian words.
                let words = blk.len() / 4;
                for w in 0..words {
                    qs_out[qi + w] = le32(&blk[4 * w..]);
                }
                qi += words;
            }
            GgufFormat::Q3K | GgufFormat::Q6K | GgufFormat::Q1_0 | GgufFormat::Q4_0 | GgufFormat::Q8_0 => {
                // Zero-extend each verbatim little-endian u16 in the F16 carrier.
                let words = blk.len() / 2;
                for u in 0..words {
                    qs_out[qi + u] = le16(&blk[2 * u..]);
                }
                qi += words;
            }
            GgufFormat::IQ4NL => {
                push_meta(le16(blk));
                pack16_q4(&blk[2..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::IQ1S | GgufFormat::IQ1M | GgufFormat::TQ1_0 | GgufFormat::TQ2_0 => {
                let w = &mut qs_out[qi..qi + 16];
                push_meta(match fmt {
                    GgufFormat::IQ1S => super::iq1::repack_iq1_s(blk, w),
                    GgufFormat::IQ1M => super::iq1::repack_iq1_m(blk, w),
                    GgufFormat::TQ1_0 => super::iq1::repack_tq1_0(blk, w),
                    _ => super::iq1::repack_tq2_0(blk, w),
                });
                qi += 16;
            }
            GgufFormat::Q2_0 | GgufFormat::PTQ1_0 => {
                let w = &mut qs_out[qi..qi + fmt.block_elems() / 16];
                push_meta(match fmt {
                    GgufFormat::Q2_0 => super::lowbit::repack_q2_0(blk, w),
                    _ => super::lowbit::repack_ptq1_0(blk, w),
                });
                qi += fmt.block_elems() / 16;
            }
            GgufFormat::NVFP4 => {
                // Compact META U32 [N, 1 + K/64]: word 0 = row_scale_2 (1.0f32 default; multiplied
                // in place by `apply_nvfp4_scales`), words 1.. = packed 4-byte LE UE4M3 scales.
                if (qi / 8).is_multiple_of(k / 64) {
                    push_meta(1.0_f32.to_bits());
                }
                let d4 = super::nvfp4::repack_nvfp4(blk, &mut qs_out[qi..qi + 8]);
                push_meta(d4);
                qi += 8;
            }
            GgufFormat::MXFP4 => {
                push_meta(blk[0] as u32);
                pack16_q4(&blk[1..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q4_1 => {
                push_meta(le32(blk));
                pack16_q4(&blk[4..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q5_0 => {
                push_meta(le16(blk));
                push_meta(le32(&blk[2..]));
                pack16_q4(&blk[6..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::Q5_1 => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                pack16_q4(&blk[8..], &mut qs_out[qi..qi + 4]);
                qi += 4;
            }
            GgufFormat::IQ4XS => {
                push_meta(le32(blk));
                push_meta(le32(&blk[4..]));
                let q = &blk[8..];
                for g in 0..8 {
                    pack16_q4(&q[16 * g..16 * (g + 1)], &mut qs_out[qi + 4 * g..qi + 4 * (g + 1)]);
                }
                qi += 32;
            }
            GgufFormat::IQ3XXS => {
                push_meta(le16(blk));
                for w in 0..8 {
                    push_meta(le32(&blk[66 + 4 * w..]));
                }
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
            GgufFormat::IQ3S => {
                push_meta(le16(blk));
                push_meta(le32(&blk[106..]));
                for w in 0..2 {
                    push_meta(le32(&blk[66 + 4 * w..]));
                }
                for w in 0..8 {
                    push_meta(le32(&blk[74 + 4 * w..]));
                }
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
            GgufFormat::IQ2XXS => {
                push_meta(le16(blk));
                let mut sc_word = 0u32;
                for ib32 in 0..8 {
                    let aux0 = le32(&blk[2 + 8 * ib32..]);
                    let aux1 = le32(&blk[6 + 8 * ib32..]);
                    sc_word |= ((aux1 >> 28) & 0xf) << (4 * ib32);
                    for h16 in 0..2 {
                        qs_out[qi + 2 * ib32 + h16] = ((aux0 >> (16 * h16)) & 0xffff) | (((aux1 >> (14 * h16)) & 0x3fff) << 16);
                    }
                }
                push_meta(sc_word);
                qi += 16;
            }
            GgufFormat::IQ2XS => {
                push_meta(le16(blk));
                push_meta(le32(&blk[66..]));
                push_meta(le32(&blk[70..]));
                for w in 0..16 {
                    qs_out[qi + w] = le32(&blk[2 + 4 * w..]);
                }
                qi += 16;
            }
            GgufFormat::IQ2S => {
                push_meta(le16(blk));
                push_meta(le32(&blk[66..]));
                push_meta(le32(&blk[70..]));
                push_meta(le32(&blk[74..]));
                push_meta(le32(&blk[78..]));
                for w in 0..16 {
                    qs_out[qi + w] = le16(&blk[2 + 2 * w..]) | (le16(&blk[34 + 2 * w..]) << 16);
                }
                qi += 16;
            }
        }
    }
    Ok(())
}
