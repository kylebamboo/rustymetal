/// Buffer ABI shared by the dense T1 paged decode and prefill kernels.
pub struct T1PagedAttnParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub d: u32,
    pub num_blocks: u32,
    pub block_size: u32,
    pub max_blocks: u32,
    pub splits: u32,
    pub scale: f32,
    pub vec4: u32,
}

impl T1PagedAttnParams {
    pub fn to_bytes(&self) -> [u8; 44] {
        let words = [
            self.b, self.h, self.hkv, self.tq, self.d, self.num_blocks,
            self.block_size, self.max_blocks, self.splits, self.scale.to_bits(), self.vec4,
        ];
        let mut bytes = [0; 44];
        for (dst, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_ne_bytes();
        }
        bytes
    }
}

/// Buffer ABI for T2 paged FlashAttention (`msl/flash_attention_paged.metal`).
/// Mirrors `RxFlashPagedParams` (checked by `flash_paged_params_layout`).
#[derive(Copy, Clone, Debug, Default)]
pub struct FlashPagedParams {
    pub b: u32,
    pub h: u32,
    pub hkv: u32,
    pub tq: u32,
    pub d: u32,
    pub num_blocks: u32,
    pub block_size: u32,
    pub max_blocks: u32,
    pub nseg: u32,
    pub mode: u32,
    /// Already rounded to the activation dtype: `R(scale)`.
    pub scale: f32,
}

impl FlashPagedParams {
    pub const MSL_SIZE: usize = 44;

    pub fn to_bytes(&self) -> [u8; Self::MSL_SIZE] {
        let words = [
            self.b, self.h, self.hkv, self.tq, self.d, self.num_blocks,
            self.block_size, self.max_blocks, self.nseg, self.mode, self.scale.to_bits(),
        ];
        let mut bytes = [0; Self::MSL_SIZE];
        for (dst, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
            *dst = word.to_ne_bytes();
        }
        bytes
    }
}
