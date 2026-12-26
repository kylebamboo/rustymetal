//! Safe word-slice boundary for aarch64 sketch distance.

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::{
    vaddv_u8, vaddvq_u8, vcnt_u8, vcntq_u8, veor_u8, veorq_u8, vld1_u32, vld1q_u32, vreinterpret_u8_u32,
    vreinterpretq_u8_u32,
};

/// Count set bits in the XOR of paired words, up to the shorter slice.
pub fn xor_popcount(a: &[u32], b: &[u32]) -> usize {
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        let words = a.len().min(b.len());
        let (a, tail_a) = a[..words].as_chunks::<4>();
        let (b, tail_b) = b[..words].as_chunks::<4>();
        let mut sum = 0;
        for (a, b) in a.iter().zip(b) {
            // SAFETY: Both arrays hold 16 readable bytes. Each horizontal sum is at
            // most 128, so widen each vector's count before summing across vectors.
            let count = unsafe {
                let x = vreinterpretq_u8_u32(vld1q_u32(a.as_ptr()));
                let y = vreinterpretq_u8_u32(vld1q_u32(b.as_ptr()));
                vaddvq_u8(vcntq_u8(veorq_u8(x, y)))
            };
            sum += usize::from(count);
        }
        let (a, tail_a) = tail_a.as_chunks::<2>();
        let (b, tail_b) = tail_b.as_chunks::<2>();
        if let (Some(a), Some(b)) = (a.first(), b.first()) {
            // SAFETY: Both arrays hold the full eight bytes read by vld1_u32.
            let count = unsafe {
                let x = vreinterpret_u8_u32(vld1_u32(a.as_ptr()));
                let y = vreinterpret_u8_u32(vld1_u32(b.as_ptr()));
                vaddv_u8(vcnt_u8(veor_u8(x, y)))
            };
            sum += usize::from(count);
        }
        sum + scalar(tail_a, tail_b)
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    scalar(a, b)
}

fn scalar(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).map(|(&a, &b)| (a ^ b).count_ones() as usize).sum()
}
