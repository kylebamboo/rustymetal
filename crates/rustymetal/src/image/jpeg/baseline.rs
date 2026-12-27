//! Fail-closed, single-scan baseline JPEG for AVI samples.

use super::*;
use hf::StrictBits;

struct Baseline<'a> {
    frame: Frame,
    quant: [[u16; 64]; 4],
    dc: [Option<HuffTable>; 4],
    ac: [Option<HuffTable>; 4],
    order: [usize; 4],
    entropy: &'a [u8],
    jfif: bool,
    adobe: Option<u8>,
}

fn malformed() -> Error {
    Error::Format("video: malformed JPEG frame".into())
}

fn normalize(error: Error) -> Error {
    match error {
        Error::Allocation { .. } => error,
        _ => malformed(),
    }
}

fn header(data: &[u8], dims: (u32, u32)) -> Result<Baseline<'_>> {
    let mut r = Reader::new(data);
    if r.u16be()? != 0xffd8 || !data.ends_with(&[0xff, 0xd9]) {
        return Err(malformed());
    }
    let mut quant = [[0u16; 64]; 4];
    let mut dc = [const { None }; 4];
    let mut ac = [const { None }; 4];
    let mut frame = None;
    let mut jfif = false;
    let mut adobe = None;
    loop {
        if r.u8()? != 0xff {
            return Err(malformed());
        }
        let mut marker = r.u8()?;
        while marker == 0xff {
            marker = r.u8()?;
        }
        let len = seg_len(&mut r)?;
        let body = r.take(len)?;
        let mut s = Reader::new(body);
        match marker {
            0xc0 if frame.is_none() => {
                let f = parse_sof(body, false, dims.0 as usize * dims.1 as usize, true)?;
                if (f.w as u32, f.h as u32) != dims {
                    return Err(malformed());
                }
                frame = Some(f);
            }
            0xdb if !body.is_empty() => {
                while s.remaining() > 0 {
                    let table = quant.get_mut(s.u8()? as usize).ok_or_else(malformed)?;
                    for &k in &hf::NATURAL[..64] {
                        let v = s.u8()?;
                        if v == 0 {
                            return Err(malformed());
                        }
                        table[k] = u16::from(v);
                    }
                }
            }
            0xc4 if !body.is_empty() => {
                while s.remaining() > 0 {
                    let slot = s.u8()?;
                    let (tables, is_dc) = match slot {
                        0..=3 => (&mut dc, true),
                        16..=19 => (&mut ac, false),
                        _ => return Err(malformed()),
                    };
                    let counts: [u8; 16] = s.take(16)?.try_into().map_err(|_| malformed())?;
                    // JPEG reserves the all-ones code at each length for scan padding.
                    let mut free = 1i32;
                    for count in counts {
                        free = free * 2 - i32::from(count);
                        if free <= 0 {
                            return Err(malformed());
                        }
                    }
                    let symbols = s.take(counts.iter().map(|&n| usize::from(n)).sum())?;
                    if symbols.is_empty()
                        || symbols.iter().any(|&symbol| {
                            if is_dc {
                                symbol > 11
                            } else {
                                symbol & 15 > 10
                                    || (symbol & 15 == 0 && symbol != 0 && symbol != 0xf0)
                            }
                        })
                    {
                        return Err(malformed());
                    }
                    tables[usize::from(slot & 15)] = Some(HuffTable::new(&counts, symbols)?);
                }
            }
            0xe0..=0xef | 0xfe => {
                jfif |= marker == 0xe0 && body.starts_with(b"JFIF\0");
                if marker == 0xee && body.len() >= 12 && body.starts_with(b"Adobe") {
                    adobe = Some(body[11]);
                }
            }
            0xda => {
                let mut frame = frame.ok_or_else(malformed)?;
                let n = frame.comps.len();
                if s.u8()? as usize != n || len != 4 + 2 * n {
                    return Err(malformed());
                }
                let mut order = [0; 4];
                let mut used = 0u8;
                for index in &mut order[..n] {
                    let id = s.u8()?;
                    let ci = frame
                        .comps
                        .iter()
                        .position(|c| c.id == id)
                        .ok_or_else(malformed)?;
                    let t = s.u8()?;
                    let c = &mut frame.comps[ci];
                    c.dc_tbl = usize::from(t >> 4);
                    c.ac_tbl = usize::from(t & 15);
                    if used & (1 << ci) != 0
                        || quant[c.tq][0] == 0
                        || !dc.get(c.dc_tbl).is_some_and(Option::is_some)
                        || !ac.get(c.ac_tbl).is_some_and(Option::is_some)
                    {
                        return Err(malformed());
                    }
                    used |= 1 << ci;
                    *index = ci;
                }
                if s.take(3)? != [0, 63, 0] {
                    return Err(malformed());
                }
                return Ok(Baseline {
                    frame,
                    quant,
                    dc,
                    ac,
                    order,
                    jfif,
                    adobe,
                    entropy: &data[r.pos()..],
                });
            }
            _ => return Err(malformed()),
        }
    }
}

fn block(
    br: &mut StrictBits<'_>,
    dc: &HuffTable,
    ac: &HuffTable,
    last: &mut i32,
) -> Result<[i16; 64]> {
    let mut out = [0; 64];
    let size = br.symbol(dc)?;
    *last += hf::extend(br.bits(size)?, u32::from(size));
    out[0] = i16::try_from(*last).map_err(|_| malformed())?;
    let mut k = 1;
    while k < 64 {
        let rs = br.symbol(ac)?;
        if rs == 0 {
            break;
        }
        if rs == 0xf0 {
            k += 16;
            if k > 64 {
                return Err(malformed());
            }
        } else {
            k += usize::from(rs >> 4);
            if k >= 64 {
                return Err(malformed());
            }
            let size = rs & 15;
            out[hf::NATURAL[k]] = hf::extend(br.bits(size)?, u32::from(size)) as i16;
            k += 1;
        }
    }
    Ok(out)
}

impl Baseline<'_> {
    fn scan(&self, mut write: impl FnMut(usize, usize, usize, &[i16; 64])) -> Result<()> {
        let mut bits = StrictBits::new(self.entropy);
        let mut last = [0; 4];
        let f = &self.frame;
        let single = f.comps.len() == 1;
        let (cols, rows) = if single {
            (f.w.div_ceil(8), f.h.div_ceil(8))
        } else {
            (f.mcux, f.mcuy)
        };
        for y in 0..rows {
            for x in 0..cols {
                for &ci in &self.order[..f.comps.len()] {
                    let c = &f.comps[ci];
                    let dc = self.dc[c.dc_tbl].as_ref().ok_or_else(malformed)?;
                    let ac = self.ac[c.ac_tbl].as_ref().ok_or_else(malformed)?;
                    let (hs, vs) = if single { (1, 1) } else { (c.h, c.v) };
                    for by in y * vs..(y + 1) * vs {
                        for bx in x * hs..(x + 1) * hs {
                            write(ci, bx, by, &block(&mut bits, dc, ac, &mut last[ci])?);
                        }
                    }
                }
            }
        }
        bits.finish()
    }
}

pub(crate) fn baseline_scratch(data: &[u8], dims: (u32, u32)) -> Result<usize> {
    let Baseline { frame: f, .. } = header(data, dims).map_err(normalize)?;
    // Padded planes are released one by one after upsampling. The RGB output
    // is allocated after only the upsampled planes remain.
    let block_bytes = |c: &Comp| c.bw.checked_mul(c.bh)?.checked_mul(64);
    let mut padded = f
        .comps
        .iter()
        .try_fold(0usize, |n, c| block_bytes(c)?.checked_add(n))
        .ok_or_else(malformed)?;
    let pixels = f.w * f.h;
    let mut peak = (f.comps.len() + 3) * pixels;
    for (i, c) in f.comps.iter().enumerate() {
        let fancy = f.hmax / c.h == 2 && f.vmax / c.v <= 2;
        let row = if fancy {
            2 * (f.w * c.h).div_ceil(f.hmax) + 2
        } else {
            0
        };
        peak = peak.max(padded + (i + 1) * pixels + row);
        padded -= block_bytes(c).ok_or_else(malformed)?;
    }
    let bytes = peak + f.comps.capacity() * size_of::<Comp>();
    Ok(bytes)
}

pub(crate) fn validate_baseline(data: &[u8], dims: (u32, u32)) -> Result<()> {
    header(data, dims)
        .and_then(|h| h.scan(|_, _, _, _| {}))
        .map_err(normalize)
}

pub(crate) fn decode_baseline(data: &[u8], dims: (u32, u32)) -> Result<RgbImage> {
    let h = header(data, dims).map_err(normalize)?;
    let f = &h.frame;
    let mut padded = [const { None }; 4];
    for (i, c) in f.comps.iter().enumerate() {
        let data = super::super::try_filled(c.bw * c.bh * 64, 0)?;
        padded[i] = Some(Plane {
            data,
            stride: c.bw * 8,
            w: (f.w * c.h).div_ceil(f.hmax),
            h: (f.h * c.v).div_ceil(f.vmax),
        });
    }
    h.scan(|ci, bx, by, blk| {
        if let Some(plane) = &mut padded[ci] {
            let start = by * 8 * plane.stride + bx * 8;
            idct_islow(
                blk,
                &h.quant[f.comps[ci].tq],
                &mut plane.data[start..],
                plane.stride,
            );
        }
    })
    .map_err(normalize)?;
    let mut planes = [const { Vec::new() }; 4];
    for (i, (plane, c)) in padded.into_iter().zip(&f.comps).enumerate() {
        planes[i] = upsample(
            &plane.ok_or_else(malformed)?,
            f.hmax / c.h,
            f.vmax / c.v,
            f.w,
            f.h,
        )?;
    }
    rgb(f, &planes[..f.comps.len()], h.jfif, h.adobe)
}
