use reference::rng::Rng;
use rustymetal::GgufFormat;

pub const FORMATS: [GgufFormat; 2] = [GgufFormat::TQ1_0, GgufFormat::TQ2_0];

pub fn set_scale(block: &mut [u8], bits: u16) {
    let scale_offset = block.len() - 2;
    block[scale_offset..].copy_from_slice(&bits.to_le_bytes());
}

pub fn blocks(fmt: GgufFormat, count: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let mut raw = vec![0; count * fmt.block_bytes()];
    for block in raw.chunks_exact_mut(fmt.block_bytes()) {
        for byte in block.iter_mut() {
            *byte = (rng.next_u64() >> 56) as u8;
        }
        // Small signed and distinct scales keep all four TQ2 codes finite in GEMM.
        let bits = rng.next_u64() as u16;
        set_scale(block, 0x2000 | (bits & 0x83ff));
    }
    raw
}
