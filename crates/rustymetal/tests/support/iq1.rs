use reference::gguf::GgufFormat;
use reference::rng::Rng;

pub fn iq1_blocks(fmt: GgufFormat, count: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut raw: Vec<u8> = (0..count * fmt.block_bytes()).map(|_| rng.next_u32() as u8).collect();
    for block in raw.chunks_exact_mut(fmt.block_bytes()) {
        let d = 0x1c00 | (rng.next_u32() as u16 & 0x03ff); // 2^-8 .. 2^-7
        set_iq1_scale(fmt, block, d);
    }
    raw
}

pub fn set_iq1_scale(fmt: GgufFormat, block: &mut [u8], d: u16) {
    match fmt {
        GgufFormat::IQ1S => block[..2].copy_from_slice(&d.to_le_bytes()),
        GgufFormat::IQ1M => {
            for (i, high) in block[49..56].iter_mut().step_by(2).enumerate() {
                *high = (*high & 0x0f) | (((d >> (i * 4)) as u8 & 0xf) << 4);
            }
        }
        _ => unreachable!("IQ1 fixture for {fmt:?}"),
    }
}
