use super::*;

#[test]
fn qwen4_checkpoint_splitmix64_and_prime_geometry() {
    let mults = qwen4_layer_multipliers(
        QWEN4_NGRAM_SEED,
        0,
        QWEN4_CANONICAL_NGRAM_SIZE,
        QWEN4_CANONICAL_VOCAB_SIZE,
    )
    .expect("canonical Qwen4 multipliers");
    assert_eq!(mults, vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]);
    assert!(mults.iter().all(|&m| m & 1 == 1));

    let primes = consecutive_primes_after(QWEN4_NGRAM_VOCAB_BASE, QWEN4_NGRAM_HEAD_COUNT)
        .expect("16 Qwen4 primes");
    assert_eq!(
        primes,
        vec![
            10_000_019, 10_000_079, 10_000_103, 10_000_121, 10_000_139, 10_000_141, 10_000_169,
            10_000_189, 10_000_223, 10_000_229, 10_000_247, 10_000_253, 10_000_261, 10_000_271,
            10_000_303, 10_000_339,
        ]
    );
    assert!(primes.windows(2).all(|w| w[0] < w[1]));

    let (offsets, active_rows) = checked_prefix_offsets(&primes, 0).expect("Qwen4 prefix offsets");
    assert_eq!(
        offsets,
        vec![
            0, 10_000_019, 20_000_098, 30_000_201, 40_000_322, 50_000_461, 60_000_602, 70_000_771,
            80_000_960, 90_001_183, 100_001_412, 110_001_659, 120_001_912, 130_002_173,
            140_002_444, 150_002_747,
        ]
    );
    assert_eq!(active_rows, QWEN4_CANONICAL_ACTIVE_ROWS);
    assert_eq!(active_rows, 160_003_086);
    let physical = checked_aligned_rows(active_rows, QWEN4_NGRAM_ALIGN_ROWS).expect("aligned rows");
    assert_eq!(physical, QWEN4_CANONICAL_PHYSICAL_ROWS);
    assert_eq!(physical, 160_003_584);

    // Layer index separation & boundaries.
    let mults_l1 = qwen4_layer_multipliers(
        QWEN4_NGRAM_SEED,
        1,
        QWEN4_CANONICAL_NGRAM_SIZE,
        QWEN4_CANONICAL_VOCAB_SIZE,
    )
    .expect("layer 1 multipliers");
    assert_ne!(mults_l1, mults);
    assert!(qwen4_layer_multipliers(QWEN4_NGRAM_SEED, 0, 1, QWEN4_CANONICAL_VOCAB_SIZE).is_err());
    assert!(qwen4_layer_multipliers(QWEN4_NGRAM_SEED, 0, 3, 0).is_err());
    assert!(qwen4_layer_multipliers(QWEN4_NGRAM_SEED, 0, 3, i64::MAX as u64).is_err());
    assert!(qwen4_layer_multipliers(u64::MAX, 1, 3, QWEN4_CANONICAL_VOCAB_SIZE).is_err());
    assert!(qwen4_layer_multipliers(0, u64::MAX, 3, QWEN4_CANONICAL_VOCAB_SIZE).is_err());

    // Exact prime search boundary at i32::MAX (which is Mersenne prime 2^31 - 1).
    assert!(is_prime_u64(MAX_PRIME_ROW_BOUND));
    assert_eq!(consecutive_primes_after(MAX_PRIME_ROW_BOUND, 1).expect("Mersenne prime"), vec![MAX_PRIME_ROW_BOUND]);
    assert!(consecutive_primes_after(MAX_PRIME_ROW_BOUND, 2).is_err());
    assert!(consecutive_primes_after(MAX_PRIME_ROW_BOUND + 1, 1).is_err());
    assert!(checked_aligned_rows(MAX_PRIME_ROW_BOUND, 512).is_err());
    assert!(checked_aligned_rows(16, 0).is_err());
}

#[test]
fn deepseek41_checkpoint_pcg64_l1_l14_and_prime_geometry() {
    let l1_mults = deepseek41_layer_multipliers(
        1,
        DEEPSEEK41_CANONICAL_NGRAM_SIZE,
        DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB,
    )
    .expect("L1 PCG64 multipliers");
    let l14_mults = deepseek41_layer_multipliers(
        14,
        DEEPSEEK41_CANONICAL_NGRAM_SIZE,
        DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB,
    )
    .expect("L14 PCG64 multipliers");
    // Independent golden vectors verified directly against NumPy 2.4.6
    // `np.random.default_rng(10007 * layer_id).integers(0, (i64::MAX // 99092) // 2, size=(4,)) * 2 + 1`.
    assert_eq!(
        l1_mults,
        vec![76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391]
    );
    assert_eq!(
        l14_mults,
        vec![67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591]
    );
    assert!(l1_mults.iter().all(|&m| m & 1 == 1));
    assert!(l14_mults.iter().all(|&m| m & 1 == 1));

    let primes = consecutive_primes_after(DEEPSEEK41_NGRAM_VOCAB_BASE, DEEPSEEK41_NGRAM_TOTAL_HEADS)
        .expect("48 DeepSeek primes");
    assert_eq!(primes.len(), 48);
    let (l1_primes, l14_primes) = primes.split_at(DEEPSEEK41_NGRAM_HEADS_PER_LAYER);
    let (l1_offsets, l1_rows) = checked_prefix_offsets(l1_primes, 0).expect("L1 offsets");
    let (l14_local_offsets, l14_rows) = checked_prefix_offsets(l14_primes, 0).expect("L14 local offsets");
    let (l14_shared_offsets, total_shared_rows) =
        checked_prefix_offsets(l14_primes, l1_rows).expect("L14 shared offsets");

    assert_eq!(l1_offsets.len(), 24);
    assert_eq!(l14_local_offsets.len(), 24);
    assert_eq!(l14_shared_offsets[0], l1_rows);
    assert_eq!(l1_rows, DEEPSEEK41_CANONICAL_L1_ROWS);
    assert_eq!(l1_rows, 384_006_168);
    assert_eq!(l14_rows, DEEPSEEK41_CANONICAL_L14_ROWS);
    assert_eq!(l14_rows, 384_016_682);
    assert_eq!(total_shared_rows, 384_006_168 + 384_016_682);

    // Overflow & boundary rejections.
    assert!(deepseek41_layer_multipliers(u64::MAX, 4, DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB).is_err());
    assert!(deepseek41_layer_multipliers(1, 1, DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB).is_err());
    assert!(deepseek41_layer_multipliers(1, 4, 0).is_err());
    assert!(deepseek41_layer_multipliers(1, 4, i64::MAX as u64).is_err());
    assert!(checked_prefix_offsets(&[MAX_PRIME_ROW_BOUND, 2], 0).is_err());
    assert!(checked_prefix_offsets(&[1], 0).is_err());
    assert!(checked_prefix_offsets(&[2], MAX_PRIME_ROW_BOUND).is_err());
    assert!(consecutive_primes_after(1_073_741_824, 3).is_err());

    // Impossible huge counts must fail closed before reserving memory (no capacity panic / OOM).
    assert!(consecutive_primes_after(DEEPSEEK41_NGRAM_VOCAB_BASE, 1usize << 60).is_err());
    assert!(consecutive_primes_after(DEEPSEEK41_NGRAM_VOCAB_BASE, usize::MAX).is_err());
    assert!(consecutive_primes_after(2, (MAX_PRIME_ROW_BOUND / 2) as usize + 1).is_err());
    assert!(consecutive_primes_after(0, (MAX_PRIME_ROW_BOUND / 2) as usize + 1).is_err());
    assert!(qwen4_layer_multipliers(QWEN4_NGRAM_SEED, 0, usize::MAX / 8, QWEN4_CANONICAL_VOCAB_SIZE).is_err());
    assert!(deepseek41_layer_multipliers(1, usize::MAX / 8, DEEPSEEK41_CANONICAL_COMPRESSED_VOCAB).is_err());
}
