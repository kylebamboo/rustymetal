//! AVI fixtures assembled in physical frame order, with optional container padding.

pub fn chunk(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = tag.to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(body);
    if !body.len().is_multiple_of(2) {
        out.push(0);
    }
    out
}

pub fn put_u32(bytes: &mut [u8], at: usize, value: u32) {
    bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

pub fn avi(w: u32, h: u32, samples: &[&[u8]], padding: &[u8]) -> Vec<u8> {
    let mut avih = [0; 56];
    put_u32(&mut avih, 16, samples.len() as u32);
    put_u32(&mut avih, 24, 1);
    put_u32(&mut avih, 32, w);
    put_u32(&mut avih, 36, h);
    let mut strh = [0; 56];
    strh[..8].copy_from_slice(b"vidsMJPG");
    put_u32(&mut strh, 32, samples.len() as u32);
    let mut strf = [0; 40];
    put_u32(&mut strf, 0, 40);
    put_u32(&mut strf, 4, w);
    put_u32(&mut strf, 8, h);
    strf[12..14].copy_from_slice(&[1, 0]);
    strf[14..16].copy_from_slice(&[24, 0]);
    strf[16..20].copy_from_slice(b"MJPG");
    let mut stream = b"strl".to_vec();
    stream.extend(chunk(b"strh", &strh));
    stream.extend(chunk(b"strf", &strf));
    let mut header = b"hdrl".to_vec();
    header.extend(chunk(b"avih", &avih));
    header.extend(chunk(b"LIST", &stream));
    let mut media = b"movi".to_vec();
    for sample in samples {
        media.extend(chunk(b"00dc", sample));
    }
    let mut form = b"AVI ".to_vec();
    form.extend(chunk(b"LIST", &header));
    form.extend(chunk(b"LIST", &media));
    form.extend_from_slice(padding);
    chunk(b"RIFF", &form)
}
