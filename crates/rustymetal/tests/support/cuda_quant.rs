use rustymetal::{Device, GgufFormat, GgufWeight, Result};

pub const FORMATS: [GgufFormat; 6] = [
    GgufFormat::Q4_0,
    GgufFormat::Q4K,
    GgufFormat::Q6K,
    GgufFormat::Q8_0,
    GgufFormat::MXFP4,
    GgufFormat::NVFP4,
];

pub fn weights(
    device: Device,
    fmt: GgufFormat,
    shape: &[usize],
    specials: bool,
) -> Result<GgufWeight> {
    let k = shape[shape.len() - 1];
    let n: usize = shape[..shape.len() - 1].iter().product();
    let count = n * (k / fmt.block_elems());
    let mut raw = Vec::with_capacity(count * fmt.block_bytes());
    for i in 0..count {
        let mut block: Vec<_> = (0..fmt.block_bytes())
            .map(|j| (37 * i + 113 * j + 7) as u8)
            .collect();
        let mut scale: u16 = if i.is_multiple_of(2) { 0x3800 } else { 0xb400 };
        match fmt {
            GgufFormat::Q4_0 | GgufFormat::Q8_0 => block[..2].copy_from_slice(&scale.to_le_bytes()),
            GgufFormat::Q4K => {
                block[..2].copy_from_slice(&scale.to_le_bytes());
                block[2..4].copy_from_slice(&0x3001u16.to_le_bytes());
            }
            GgufFormat::Q6K => {
                if specials {
                    scale = [0x7c00, 0xfc00, 0x3800][i % 3];
                }
                block[208..].copy_from_slice(&scale.to_le_bytes());
            }
            GgufFormat::MXFP4 => {
                block[0] = if specials {
                    [0, 1, 2, 255][i % 4]
                } else {
                    124 + (i % 5) as u8
                }
            }
            GgufFormat::NVFP4 => block[..4].copy_from_slice(&[0, 0x7f, 0x80, 0xff]),
            _ => panic!("CUDA quant fixture missing for {fmt:?}"),
        }
        raw.extend_from_slice(&block);
    }
    if fmt == GgufFormat::NVFP4 && specials {
        let scales = (0..n)
            .map(|i| {
                if i.is_multiple_of(2) {
                    f32::from_bits(7 << 23)
                } else {
                    0.125
                }
            })
            .collect::<Vec<_>>();
        GgufWeight::from_blocks_scaled(&raw, fmt, shape, device, &scales)
    } else {
        GgufWeight::from_blocks(&raw, fmt, shape, device)
    }
}
