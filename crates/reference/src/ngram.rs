//! Pure-Rust deterministic N-gram hash multiplier and prime bucket geometry generators (`T0`).
//!
//! Zero external crates, `#![forbid(unsafe_code)]`, checked integer arithmetic, and exact
//! compatibility with:
//! - Qwen4 SplitMix64 multiplier derivation (`seed = 1234`, `ple_layer_index`, `16` primes
//!   `>= 10_000_000` -> `160,003,086` active / `160,003,584` physical rows), and
//! - DeepSeek-V4.1 NumPy-compatible `SeedSequence` + `PCG64` (`XSL-RR-128/64`) + Lemire bounded
//!   integer sampling (`10007 * layer_id`, `compressed_vocab = 99_092`, `48` primes `>= 16_000_000`
//!   -> L1 `384,006,168` / L14 `384,016,682` local rows).

#![forbid(unsafe_code)]

use crate::tq4::splitmix64;

/// Default base seed for Qwen4 PLE multiplier derivation.
pub const QWEN4_NGRAM_SEED: u64 = 1234;
/// Per-PLE-layer stride mixed into the Qwen4 base seed (`10007 * ple_layer_index`).
pub const QWEN4_NGRAM_LAYER_STRIDE: u64 = 10_007;
/// SplitMix64 golden-ratio Weyl increment (`0x9e37_79b9_7f4a_7c15`).
pub const SPLITMIX64_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;
/// Qwen4 canonical vocabulary size (`Qwen4-35B-A3B`).
pub const QWEN4_CANONICAL_VOCAB_SIZE: u64 = 248_320;
/// Qwen4 canonical N-gram order (`ngram_size = 3` -> bigrams + trigrams).
pub const QWEN4_CANONICAL_NGRAM_SIZE: usize = 3;
/// Qwen4 canonical prime lower bound (`10_000_000`).
pub const QWEN4_NGRAM_VOCAB_BASE: u64 = 10_000_000;
/// Qwen4 canonical head count (`(3 - 1) * 8 = 16`).
pub const QWEN4_NGRAM_HEAD_COUNT: usize = 16;
/// Qwen4 canonical physical row alignment (`512`).
pub const QWEN4_NGRAM_ALIGN_ROWS: u64 = 512;
/// Qwen4 canonical active row total across 16 heads (`160,003,086`).
pub const QWEN4_CANONICAL_ACTIVE_ROWS: u64 = 160_003_086;
/// Qwen4 canonical physical row total aligned to `512` (`160,003,584`).
pub const QWEN4_CANONICAL_PHYSICAL_ROWS: u64 = 160_003_584;

/// DeepSeek-V4.1 per-layer PCG64 seed factor (`10007 * layer_id`).
pub const DEEPSEEK41_NGRAM_SEED_FACTOR: u64 = 10_007;
/// DeepSeek-V4.1 canonical compressed vocabulary size (`99_092`).
pub const DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB: u64 = 99_092;
/// DeepSeek-V4.1 canonical N-gram order (`ngram_size = 4` -> 2/3/4-grams).
pub const DEEPSEEK41_CANONICAL_NGRAM_SIZE: usize = 4;
/// DeepSeek-V4.1 canonical heads per N-gram (`8`).
pub const DEEPSEEK41_CANONICAL_HEADS_PER_NGRAM: usize = 8;
/// DeepSeek-V4.1 canonical heads per Engram layer (`(4 - 1) * 8 = 24`).
pub const DEEPSEEK41_NGRAM_HEADS_PER_LAYER: usize = 24;
/// DeepSeek-V4.1 canonical total Engram heads across L1 and L14 (`48`).
pub const DEEPSEEK41_NGRAM_TOTAL_HEADS: usize = 48;
/// DeepSeek-V4.1 canonical prime lower bound (`16_000_000`).
pub const DEEPSEEK41_NGRAM_VOCAB_BASE: u64 = 16_000_000;
/// DeepSeek-V4.1 canonical L1 active row total across 24 heads (`384,006,168`).
pub const DEEPSEEK41_CANONICAL_L1_ROWS: u64 = 384_006_168;
/// DeepSeek-V4.1 canonical L14 active row total across 24 heads (`384,016,682`).
pub const DEEPSEEK41_CANONICAL_L14_ROWS: u64 = 384_016_682;

/// Maximum inclusive row/modulus bound (`i32::MAX as u64 = 2,147,483,647`).
pub const MAX_PRIME_ROW_BOUND: u64 = i32::MAX as u64;

// NumPy SeedSequence & PCG64 (XSL-RR-128/64) exact constants.
const SEEDSEQ_INIT_A: u32 = 0x43b0_d7e5;
const SEEDSEQ_MULT_A: u32 = 0x931e_8875;
const SEEDSEQ_INIT_B: u32 = 0x8b51_f9dd;
const SEEDSEQ_MULT_B: u32 = 0x58f3_8ded;
const SEEDSEQ_MIX_MULT_L: u32 = 0xca01_f9dd;
const SEEDSEQ_MIX_MULT_R: u32 = 0x4973_f715;
const SEEDSEQ_XSHIFT: u32 = 16;
const SEEDSEQ_POOL_SIZE: usize = 4;
const PCG64_MULTIPLIER: u128 = (2_549_297_995_355_413_924_u128 << 64) | 4_865_540_595_714_422_341_u128;

/// Deterministic primality test over `u64` (shared across generator and addressing validator).
pub fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    if n == 2 || n == 3 {
        return true;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5_u64;
    while d.checked_mul(d).is_some_and(|sq| sq <= n) {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        let Some(next) = d.checked_add(6) else {
            break;
        };
        d = next;
    }
    true
}

/// Generate `count` consecutive prime moduli `>= lower_bound`, validating every candidate and
/// their cumulative row sum against [`MAX_PRIME_ROW_BOUND`] (`i32::MAX as u64`) with checked math.
pub fn consecutive_primes_after(lower_bound: u64, count: usize) -> Result<Vec<u64>, String> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if lower_bound > MAX_PRIME_ROW_BOUND {
        return Err(format!(
            "ngram prime lower_bound {lower_bound} exceeds MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
        ));
    }
    let start = lower_bound.max(2);
    let max_possible = MAX_PRIME_ROW_BOUND / start;
    if u64::try_from(count).is_err_and(|_| true) || (count as u64) > max_possible {
        return Err(format!(
            "ngram prime count {count} exceeds maximum possible ({max_possible}) for lower_bound {lower_bound} within MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
        ));
    }
    let mut primes = Vec::new();
    primes
        .try_reserve_exact(count)
        .map_err(|e| format!("ngram prime allocation of {count} entries failed: {e}"))?;
    let mut cand = start;
    let mut sum = 0_u64;
    while primes.len() < count {
        if cand > MAX_PRIME_ROW_BOUND {
            return Err(format!(
                "ngram prime search exceeded MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND}) after {} of {count} primes",
                primes.len()
            ));
        }
        if is_prime_u64(cand) {
            sum = sum
                .checked_add(cand)
                .filter(|&s| s <= MAX_PRIME_ROW_BOUND)
                .ok_or_else(|| {
                    format!(
                        "ngram cumulative prime row count exceeds MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
                    )
                })?;
            primes.push(cand);
        }
        if primes.len() == count {
            break;
        }
        cand = cand
            .checked_add(1)
            .ok_or_else(|| "ngram prime candidate overflowed u64".to_string())?;
    }
    Ok(primes)
}

/// Compute checked prefix offsets `[base_offset, base_offset + v0, ...]` and the exclusive end
/// row bound, validating every modulus (`>= 2`) and the exclusive end against [`MAX_PRIME_ROW_BOUND`].
pub fn checked_prefix_offsets(
    head_vocab_sizes: &[u64],
    base_offset: u64,
) -> Result<(Vec<u64>, u64), String> {
    if base_offset > MAX_PRIME_ROW_BOUND {
        return Err(format!(
            "ngram base_offset {base_offset} exceeds MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
        ));
    }
    let mut offsets = Vec::new();
    offsets
        .try_reserve_exact(head_vocab_sizes.len())
        .map_err(|e| format!("ngram prefix offsets allocation failed: {e}"))?;
    let mut cursor = base_offset;
    for (idx, &vs) in head_vocab_sizes.iter().enumerate() {
        if vs < 2 {
            return Err(format!("ngram head {idx} vocab size {vs} must be >= 2"));
        }
        offsets.push(cursor);
        cursor = cursor
            .checked_add(vs)
            .filter(|&end| end <= MAX_PRIME_ROW_BOUND)
            .ok_or_else(|| {
                format!(
                    "ngram head {idx} range ({cursor}, +{vs}) overflows or exceeds MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
                )
            })?;
    }
    Ok((offsets, cursor))
}

/// Round `active_rows` up to a multiple of `align` via `u64::checked_next_multiple_of`, validating
/// the aligned total against [`MAX_PRIME_ROW_BOUND`].
pub fn checked_aligned_rows(active_rows: u64, align: u64) -> Result<u64, String> {
    if align == 0 {
        return Err("ngram row alignment must be non-zero".to_string());
    }
    active_rows
        .checked_next_multiple_of(align)
        .filter(|&r| r <= MAX_PRIME_ROW_BOUND)
        .ok_or_else(|| {
            format!(
                "ngram aligned rows for ({active_rows}, align={align}) overflows or exceeds MAX_PRIME_ROW_BOUND ({MAX_PRIME_ROW_BOUND})"
            )
        })
}

/// Derive Qwen4 odd `u64` N-gram multipliers via SplitMix64 (`seed`, `ple_layer_index`,
/// `max_mult = (i64::MAX as u64) / vocab_size`).
///
/// For the canonical checkpoint (`seed = 1234`, `ple_layer_index = 0`, `ngram_size = 3`,
/// `vocab_size = 248_320`), returns `[23703573157769, 20109073645365, 8052911324071]`.
pub fn qwen4_layer_multipliers(
    seed: u64,
    ple_layer_index: u64,
    ngram_size: usize,
    vocab_size: u64,
) -> Result<Vec<u64>, String> {
    if ngram_size < 2 {
        return Err(format!("qwen4 ngram_size must be >= 2, got {ngram_size}"));
    }
    if vocab_size == 0 {
        return Err("qwen4 vocab_size must be > 0".to_string());
    }
    let max_mult = (i64::MAX as u64) / vocab_size;
    let half = max_mult / 2;
    if half == 0 {
        return Err(format!(
            "qwen4 vocab_size {vocab_size} leaves zero odd multiplier range (max_mult={max_mult})"
        ));
    }
    let layer_delta = ple_layer_index
        .checked_mul(QWEN4_NGRAM_LAYER_STRIDE)
        .ok_or_else(|| format!("qwen4 ple_layer_index {ple_layer_index} seed stride overflow"))?;
    let base_seed = seed
        .checked_add(layer_delta)
        .ok_or_else(|| format!("qwen4 base seed {seed} + {layer_delta} overflow"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(ngram_size)
        .map_err(|e| format!("qwen4 multiplier allocation of {ngram_size} entries failed: {e}"))?;
    for idx in 0..ngram_size {
        let step = u64::try_from(idx + 1)
            .map_err(|_| "qwen4 ngram index overflowed u64".to_string())?;
        let key = base_seed.wrapping_add(SPLITMIX64_GAMMA.wrapping_mul(step));
        let drawn = splitmix64(key);
        out.push((drawn % half) * 2 + 1);
    }
    Ok(out)
}

/// NumPy `SeedSequence(seed_u64).generate_state(4, dtype=np.uint64)` exact implementation.
fn numpy_seed_sequence_u64_4(seed_u64: u64) -> [u64; 4] {
    let lo = seed_u64 as u32;
    let hi = (seed_u64 >> 32) as u32;
    let ent_len = if hi != 0 { 2usize } else { 1usize };
    let ent = [lo, hi];

    let mut hash_const = SEEDSEQ_INIT_A;
    let mut hashmix = |mut val: u32| -> u32 {
        val ^= hash_const;
        hash_const = hash_const.wrapping_mul(SEEDSEQ_MULT_A);
        val = val.wrapping_mul(hash_const);
        val ^ (val >> SEEDSEQ_XSHIFT)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let res = SEEDSEQ_MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(SEEDSEQ_MIX_MULT_R.wrapping_mul(y));
        res ^ (res >> SEEDSEQ_XSHIFT)
    };

    let mut pool = [0_u32; SEEDSEQ_POOL_SIZE];
    for (i, slot) in pool.iter_mut().enumerate() {
        let v = if i < ent_len { ent[i] } else { 0 };
        *slot = hashmix(v);
    }
    for i_src in 0..SEEDSEQ_POOL_SIZE {
        for i_dst in 0..SEEDSEQ_POOL_SIZE {
            if i_src != i_dst {
                let h = hashmix(pool[i_src]);
                pool[i_dst] = mix(pool[i_dst], h);
            }
        }
    }

    let mut out_hash = SEEDSEQ_INIT_B;
    let mut words32 = [0_u32; 8];
    for (i, slot) in words32.iter_mut().enumerate() {
        let mut dv = pool[i % SEEDSEQ_POOL_SIZE];
        dv ^= out_hash;
        out_hash = out_hash.wrapping_mul(SEEDSEQ_MULT_B);
        dv = dv.wrapping_mul(out_hash);
        *slot = dv ^ (dv >> SEEDSEQ_XSHIFT);
    }
    [
        u64::from(words32[0]) | (u64::from(words32[1]) << 32),
        u64::from(words32[2]) | (u64::from(words32[3]) << 32),
        u64::from(words32[4]) | (u64::from(words32[5]) << 32),
        u64::from(words32[6]) | (u64::from(words32[7]) << 32),
    ]
}

/// Exact NumPy `PCG64` (`XSL-RR-128/64`) bit generator seeded via `SeedSequence`.
struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    fn from_seed(seed_u64: u64) -> Self {
        let w = numpy_seed_sequence_u64_4(seed_u64);
        let init_state = (u128::from(w[0]) << 64) | u128::from(w[1]);
        let init_seq = (u128::from(w[2]) << 64) | u128::from(w[3]);
        let inc = (init_seq << 1) | 1;
        let mut rng = Self { state: 0, inc };
        rng.step();
        rng.state = rng.state.wrapping_add(init_state);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG64_MULTIPLIER).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let x = ((s >> 64) as u64) ^ (s as u64);
        let rot = (s >> 122) as u32;
        x.rotate_right(rot)
    }

    /// Exact NumPy `distributions.c::bounded_lemire_uint64` for half-open `[0, bound)` (`bound >= 1`).
    fn next_bounded_u64(&mut self, bound: u64) -> u64 {
        if bound <= 1 {
            return 0;
        }
        let r = u128::from(bound);
        let mut m = u128::from(self.next_u64()) * r;
        let mut lo = m as u64;
        if lo < bound {
            let threshold = bound.wrapping_neg() % bound;
            while lo < threshold {
                m = u128::from(self.next_u64()) * r;
                lo = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Derive DeepSeek-V4.1 odd `u64` N-gram multipliers matching
/// `np.random.default_rng(10007 * layer_id).integers(0, multiplier_bound, size=(ngram_size,)) * 2 + 1`
/// where `multiplier_bound = (i64::MAX as u64 / compressed_vocab_size) / 2`.
pub fn deepseek41_layer_multipliers(
    layer_id: u64,
    ngram_size: usize,
    compressed_vocab_size: u64,
) -> Result<Vec<u64>, String> {
    if ngram_size < 2 {
        return Err(format!("deepseek41 ngram_size must be >= 2, got {ngram_size}"));
    }
    if compressed_vocab_size == 0 {
        return Err("deepseek41 compressed_vocab_size must be > 0".to_string());
    }
    let max_mult = (i64::MAX as u64) / compressed_vocab_size;
    let bound = max_mult / 2;
    if bound == 0 {
        return Err(format!(
            "deepseek41 compressed_vocab_size {compressed_vocab_size} leaves zero odd multiplier range (max_mult={max_mult})"
        ));
    }
    let seed = DEEPSEEK41_NGRAM_SEED_FACTOR
        .checked_mul(layer_id)
        .ok_or_else(|| format!("deepseek41 layer_id {layer_id} seed multiplication overflow"))?;
    let mut rng = NumpyPcg64::from_seed(seed);
    let mut out = Vec::new();
    out.try_reserve_exact(ngram_size)
        .map_err(|e| format!("deepseek41 multiplier allocation of {ngram_size} entries failed: {e}"))?;
    for _ in 0..ngram_size {
        out.push(rng.next_bounded_u64(bound) * 2 + 1);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "ngram/tests.rs"]
mod tests;
