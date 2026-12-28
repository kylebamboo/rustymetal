use super::*;

struct Chunks<'a, 'b> {
    rest: &'a [u8],
    count: &'b mut usize,
}

impl<'a, 'b> Chunks<'a, 'b> {
    fn next(&mut self) -> Result<Option<(&'a [u8], &'a [u8])>> {
        if self.rest.is_empty() {
            return Ok(None);
        }
        *self.count += 1;
        limit(
            *self.count,
            MAX_CHUNKS,
            "video: RIFF chunk count exceeds 1024",
        )?;
        let tag = self.rest.get(..4).ok_or_else(malformed)?;
        let size = word(self.rest, 4)? as usize;
        let end = 8usize.checked_add(size).ok_or_else(malformed)?;
        let body = self.rest.get(8..end).ok_or_else(malformed)?;
        if !size.is_multiple_of(2) && self.rest.get(end) != Some(&0) {
            return Err(malformed());
        }
        self.rest = self.rest.get(end + size % 2..).ok_or_else(malformed)?;
        Ok(Some((tag, body)))
    }
}

fn word(bytes: &[u8], offset: usize) -> Result<u32> {
    let field = bytes.get(offset..offset + 4).ok_or_else(malformed)?;
    Ok(u32::from_le_bytes(
        field.try_into().map_err(|_| malformed())?,
    ))
}

fn pixels((w, h): (u32, u32)) -> Result<usize> {
    let w = w as usize;
    let h = h as usize;
    if w == 0 || h == 0 {
        return Err(malformed());
    }
    let msg = "video: frame dimensions exceed limit";
    limit(w.max(h), MAX_EDGE, msg)?;
    let n = w * h;
    limit(n, MAX_FRAME_PIXELS, msg)?;
    Ok(n)
}

fn stream(bytes: &[u8], count: &mut usize, dims: (u32, u32), frames: u32) -> Result<()> {
    let mut chunks = Chunks { rest: bytes, count };
    let mut head = false;
    let mut format = false;
    while let Some((tag, body)) = chunks.next()? {
        match tag {
            b"strh" if !head && body.len() == 56 => {
                if &body[..8] != b"vidsMJPG" {
                    return Err(unsupported());
                }
                if word(body, 32)? != frames {
                    return Err(malformed());
                }
                head = true;
            }
            b"strf" if head && !format && body.len() >= 40 => {
                if word(body, 0)? != 40 || body[12..14] != [1, 0] {
                    return Err(malformed());
                }
                if &body[16..20] != b"MJPG" {
                    return Err(unsupported());
                }
                let (w, h) = (word(body, 4)?, word(body, 8)?);
                if (w as i32) <= 0 || (h as i32) <= 0 || (w, h) != dims {
                    return Err(malformed());
                }
                format = true;
            }
            b"JUNK" | b"PAD " => {}
            _ => return Err(malformed()),
        }
    }
    if !format {
        return Err(malformed());
    }
    Ok(())
}

fn headers(bytes: &[u8], count: &mut usize) -> Result<((u32, u32), usize)> {
    let mut chunks = Chunks { rest: bytes, count };
    let mut main = None;
    let mut have_stream = false;
    while let Some((tag, body)) = chunks.next()? {
        match tag {
            b"avih" if main.is_none() && body.len() == 56 => {
                if word(body, 24)? != 1 {
                    return Err(unsupported());
                }
                let frames = word(body, 16)?;
                if word(body, 12)? & 0x20 != 0 || frames == 0 || word(body, 20)? != 0 {
                    return Err(malformed());
                }
                limit(frames as usize, MAX_FRAMES, "video: frame count exceeds 32")?;
                let dims = (word(body, 32)?, word(body, 36)?);
                pixels(dims)?;
                main = Some((dims, frames));
            }
            b"LIST" if body.starts_with(b"strl") => {
                let (dims, frames) = main.ok_or_else(malformed)?;
                if have_stream {
                    return Err(unsupported());
                }
                stream(&body[4..], chunks.count, dims, frames)?;
                have_stream = true;
            }
            b"JUNK" | b"PAD " => {}
            _ => return Err(malformed()),
        }
    }
    let (dims, frames) = main.ok_or_else(malformed)?;
    if !have_stream {
        return Err(malformed());
    }
    Ok((dims, frames as usize))
}

pub(super) fn parse(bytes: &[u8]) -> Result<EncodedVideo<'_>> {
    if !bytes.starts_with(b"RIFF") || bytes.get(8..12) != Some(b"AVI ") {
        return Err(unsupported());
    }
    // Count child chunks recursively, excluding the outer RIFF form.
    let mut rest = Chunks {
        rest: bytes,
        count: &mut 0,
    };
    let (_, form) = rest.next()?.ok_or_else(malformed)?;
    if !rest.rest.is_empty() {
        return Err(malformed());
    }
    let mut chunks = Chunks {
        rest: &form[4..],
        count: &mut 0,
    };
    let mut header = None;
    let mut found_movi = false;
    let mut found_index = false;
    let mut samples: [&[u8]; MAX_FRAMES] = [&[]; MAX_FRAMES];
    let mut count = 0;
    while let Some((tag, body)) = chunks.next()? {
        match tag {
            b"LIST" if body.starts_with(b"hdrl") && header.is_none() => {
                header = Some(headers(&body[4..], chunks.count)?);
            }
            b"LIST" if body.starts_with(b"movi") && header.is_some() && !found_movi => {
                found_movi = true;
                let mut media = Chunks {
                    rest: &body[4..],
                    count: chunks.count,
                };
                while let Some((id, sample)) = media.next()? {
                    match id {
                        b"00dc" => {
                            limit(count + 1, MAX_FRAMES, "video: frame count exceeds 32")?;
                            limit(
                                sample.len(),
                                MAX_SAMPLE,
                                "video: frame exceeds 4194304 encoded bytes",
                            )?;
                            samples[count] = sample;
                            count += 1;
                        }
                        b"JUNK" | b"PAD " => {}
                        _ => return Err(malformed()),
                    }
                }
            }
            b"idx1"
                if found_movi
                    && !found_index
                    && body.len().is_multiple_of(16)
                    && body.len() / 16 <= MAX_CHUNKS =>
            {
                found_index = true
            }
            b"JUNK" | b"PAD " => {}
            _ => return Err(malformed()),
        }
    }
    let (dimensions, declared) = header.ok_or_else(malformed)?;
    if !found_movi || count != declared {
        return Err(malformed());
    }
    limit(
        pixels(dimensions)? * count,
        MAX_TOTAL_PIXELS,
        "video: total pixels exceed 8388608",
    )?;
    Ok(EncodedVideo {
        encoded_bytes: bytes.len(),
        dimensions,
        samples,
        count,
        decode_peak: 0,
    })
}
