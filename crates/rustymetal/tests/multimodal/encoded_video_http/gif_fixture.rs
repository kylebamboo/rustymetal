//! Small GIF89a with a red global background and a green pixel in subsequent frames.

pub(super) fn gif(w: u16, h: u16, frames: usize) -> Vec<u8> {
    let mut out = b"GIF89a".to_vec();
    out.extend(w.to_le_bytes());
    out.extend(h.to_le_bytes());
    out.extend([0x80, 0, 0, 190, 35, 50, 30, 210, 60]);
    // Transparent green pixel in frame zero. In the still decoder, a zero
    // background index and transparency yield black instead of the global red.
    out.extend([0x21, 0xf9, 4, 1, 0, 0, 1, 0]);
    out.extend([0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 1, 0x29, 0]);
    for _ in 1..frames {
        out.extend([0x2c, 1, 0, 0, 0, 1, 0, 1, 0, 0, 2, 1, 0x29, 0]);
    }
    out.push(0x3b);
    out
}
