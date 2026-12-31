//! Layout killer tests: Split32/Split16, Q8_0/CT, AutoAWQ, GPTQ, Marlin 16x64, Inkling-2, errors.

use super::{
    assert_invalid_scale, assert_non_finite, assert_requires_requant, assert_unsupported, must_ok,
};
use crate::transcode::cuda_pack::{
    AWQ_SHIFT, GPTQ_TILE_SCRATCH_BYTES, GptqVersion, GptqZeros, MARLIN_TILE_SCRATCH_BYTES,
    MAX_UNSHUFFLE_SCRATCH_BYTES, MarlinVariant, StripTile, choose_strip_n_tile, choose_strip_tile,
    marlin_scale_perm, marlin_scale_perm_single, marlin_weight_perm, unpack_gptq_qzeros_word,
    unpermute_marlin_qzeros, unpermute_marlin_scales, unshuffle_awq_gemm_strip,
    unshuffle_gptq_strip, unshuffle_marlin_k_strip, unshuffle_marlin_strip, validate_gptq_g_idx,
};
use crate::transcode::microscale::{
    Nvfp4OuterScale, expand_inkling2_mxfp8_scales, inkling2_nvfp4_expert_to_gguf,
};
use crate::transcode::swizzle::{
    ct_pack_to_mlx_row, mlx_u32_to_q8_0_block, q8_0_block_to_mlx_u32, q8_i8_to_u8, q8_u8_to_i8,
    swizzle_pair_to_split16, swizzle_pair_to_split16_block64, swizzle_pair_to_split32,
    swizzle_split16_to_pair, swizzle_split16_to_pair_block64, swizzle_split32_to_pair,
    validate_ct_zero_point_pad, validate_gguf_nvfp4_k, validate_pair_bytes,
};
use crate::transcode::{CtFormat, PackedCarrier, TranscodeError};

pub(in crate::transcode) fn run_layout_killer() {
    // 1. Split32 non-involutive vector.
    let pair32_words = [0x7654_3210u32, 0xfedc_ba98, 0x1357_9bdf, 0x0246_8ace];
    let mut pair32 = [0u8; 16];
    for (i, w) in pair32_words.iter().enumerate() {
        pair32[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    let want_qs32: [u8; 16] = [
        0xf0, 0xd1, 0xb2, 0x93, 0x74, 0x55, 0x36, 0x17, 0xe8, 0xc9, 0xaa, 0x8b, 0x6c, 0x4d, 0x2e,
        0x0f,
    ];
    let got_qs32 = swizzle_pair_to_split32(&pair32);
    assert_eq!(got_qs32, want_qs32);
    assert_eq!(swizzle_split32_to_pair(&got_qs32), pair32);
    assert_ne!(swizzle_pair_to_split32(&got_qs32), pair32, "Split32 is not an involution");

    // 2. Split16 non-involutive vector + K=48 GGUF NVFP4 refusal + pair byte validation.
    let pair16_words = [0x7654_3210u32, 0x8ace_9bdf];
    let mut pair16 = [0u8; 8];
    pair16[0..4].copy_from_slice(&pair16_words[0].to_le_bytes());
    pair16[4..8].copy_from_slice(&pair16_words[1].to_le_bytes());
    let want_qs16: [u8; 8] = [0xf0, 0xd1, 0xb2, 0x93, 0xe4, 0xc5, 0xa6, 0x87];
    let got_qs16 = swizzle_pair_to_split16(&pair16);
    assert_eq!(got_qs16, want_qs16);
    assert_eq!(swizzle_split16_to_pair(&got_qs16), pair16);
    assert_ne!(swizzle_pair_to_split16(&got_qs16), pair16, "Split16 is not an involution");
    let mut pair64 = [0u8; 32];
    for s in 0..4 {
        pair64[s * 8..s * 8 + 8].copy_from_slice(&pair16);
    }
    assert_eq!(swizzle_split16_to_pair_block64(&swizzle_pair_to_split16_block64(&pair64)), pair64);
    assert_unsupported(validate_gguf_nvfp4_k(48), "K=48 GGUF NVFP4");
    must_ok(validate_gguf_nvfp4_k(64), "K=64 GGUF NVFP4");
    assert_eq!(must_ok(validate_pair_bytes(4, 16, PackedCarrier::U32, 32), "pair U32"), 32);
    assert_unsupported(validate_pair_bytes(4, 6, PackedCarrier::U32, 12), "pair U32 k%8!=0");

    // 3. Q8_0 XOR-0x80 & compressed-tensors pad-bit guard.
    let i8_samples: [i8; 6] = [-128, -127, -1, 0, 1, 127];
    let u8_expect: [u8; 6] = [0, 1, 127, 128, 129, 255];
    for (&q, &u) in i8_samples.iter().zip(u8_expect.iter()) {
        assert_eq!(q8_i8_to_u8(q), u);
        assert_eq!(q8_u8_to_i8(u), q);
    }
    let mut blk_i8 = [0i8; 32];
    for (i, slot) in blk_i8.iter_mut().enumerate() {
        *slot = ((i as i32) * 8 - 128) as i8;
    }
    assert_eq!(mlx_u32_to_q8_0_block(&q8_0_block_to_mlx_u32(&blk_i8)), blk_i8);
    let mut ct_out = [0u32; 2];
    let ct_i8 = [(-128i8) as u8, (-1i8) as u8, 0, 127, 1, 2, 3, 4];
    must_ok(ct_pack_to_mlx_row(CtFormat::IntQuantized, 8, 8, &ct_i8, &mut ct_out), "CT int-quantized");
    assert_eq!(ct_out[0], u32::from_le_bytes([0, 127, 128, 255]));
    must_ok(ct_pack_to_mlx_row(CtFormat::PackQuantized, 4, 16, &pair16, &mut ct_out), "CT pack-quantized");
    assert_eq!(ct_out, pair16_words);
    must_ok(validate_ct_zero_point_pad(&[0x0000_0fff], 3, 4), "CT zero pad ok");
    assert_unsupported(validate_ct_zero_point_pad(&[0x0000_1fff], 3, 4), "CT non-zero pad refused");

    // 4. AutoAWQ gemm: c=[1..=8] <-> 0x8642_7531, 8x8 strip with n_start=8, version="gemv" refusal.
    let mut awq_word = 0u32;
    for (c, &shift) in AWQ_SHIFT.iter().enumerate() {
        awq_word |= ((c as u32) + 1) << shift;
    }
    assert_eq!(awq_word, 0x8642_7531);
    let (k_awq, n_awq, g_awq) = (32, 16, 32);
    let mut awq_qw = vec![0i32; k_awq * (n_awq / 8)];
    for r in 0..k_awq {
        let mut w_hi = 0u32;
        for (c, &shift) in AWQ_SHIFT.iter().enumerate() {
            let val = (((r + c) % 15) + 1) as u32;
            w_hi |= val << shift;
        }
        awq_qw[r * 2] = awq_word as i32;
        awq_qw[r * 2 + 1] = w_hi as i32;
    }
    let awq_qz = vec![awq_word as i32, awq_word as i32];
    let awq_sc: Vec<u16> = (0..n_awq as u16).map(|i| 0x3c00 + i).collect();
    let (mut out_awq_qw, mut out_awq_qz, mut out_awq_sc) = ([0u32; 8 * 4], [0u8; 8], [0u16; 8]);
    assert_unsupported(
        unshuffle_awq_gemm_strip(
            "gemv", k_awq, n_awq, g_awq, 0, 8, &awq_qw, &awq_qz, &awq_sc,
            &mut out_awq_qw, &mut out_awq_qz, &mut out_awq_sc,
        ),
        "AWQ version=gemv refused",
    );
    must_ok(
        unshuffle_awq_gemm_strip(
            "gemm", k_awq, n_awq, g_awq, 8, 8, &awq_qw, &awq_qz, &awq_sc,
            &mut out_awq_qw, &mut out_awq_qz, &mut out_awq_sc,
        ),
        "AWQ gemm strip n_start=8",
    );
    assert_eq!(out_awq_qz, [1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(out_awq_sc[0], 0x3c08);
    assert_eq!(out_awq_qw[0] & 0xf, 1);
    assert_eq!((out_awq_qw[0] >> 4) & 0xf, 2);

    // 5. GPTQ V1/V2, carry guard, explicit symmetry vs missing/truncated asymmetric, g_idx, n_start=8.
    let mut z4 = [0u8; 8];
    must_ok(unpack_gptq_qzeros_word(0x7777_7777, 4, GptqVersion::V1, &mut z4), "GPTQ V1 0x7777_7777");
    assert_eq!(z4, [8u8; 8]);
    must_ok(unpack_gptq_qzeros_word(0x7777_7777, 4, GptqVersion::V2, &mut z4), "GPTQ V2 0x7777_7777");
    assert_eq!(z4, [7u8; 8]);
    assert_invalid_scale(
        unpack_gptq_qzeros_word(0x0000_000f, 4, GptqVersion::V1, &mut z4),
        "GPTQ V1 0x0000_000f carry guard",
    );
    for bits in [4u32, 8] {
        must_ok(GptqZeros::from_metadata(true, None, 64, 16, 32, bits), "GPTQ sym absent ok");
        assert_unsupported(GptqZeros::from_metadata(false, None, 64, 16, 32, bits), "GPTQ asym absent refused");
        let short = vec![0i32; 1];
        assert_unsupported(GptqZeros::from_metadata(false, Some(&short), 64, 16, 32, bits), "GPTQ asym truncated refused");
    }
    let mut g_swap: Vec<i32> = (0i32..64).map(|k| k / 32).collect();
    g_swap.swap(31, 32);
    assert_requires_requant(validate_gptq_g_idx(Some(&g_swap), 64, 32), "GPTQ swapped g_idx[31..=32]");
    let mut g_oob = vec![0i32; 64];
    g_oob[63] = 2;
    assert_unsupported(validate_gptq_g_idx(Some(&g_oob), 64, 32), "GPTQ oob g_idx");

    let (k_g, n_g) = (32, 16);
    let gptq_qw_4: Vec<i32> = (0..4 * n_g).map(|i| (i as i32) + 1).collect();
    let gptq_sc: Vec<u16> = (0..n_g as u16).map(|i| 0x3c00 + i).collect();
    let (mut g_out_qw, mut g_out_qz, mut g_out_sc) = ([0u32; 8 * 4], [0u8; 8], [0u16; 8]);
    let sym4 = must_ok(GptqZeros::from_metadata(true, None, k_g, n_g, 32, 4), "sym4");
    must_ok(
        unshuffle_gptq_strip(
            GptqVersion::V1, 4, k_g, n_g, 32, 8, 8, &gptq_qw_4, sym4, &gptq_sc, None,
            &mut g_out_qw, &mut g_out_qz, &mut g_out_sc,
        ),
        "GPTQ 4b sym n_start=8",
    );
    assert_eq!(g_out_qz, [8u8; 8]);
    assert_eq!(g_out_qw[0], gptq_qw_4[8] as u32);
    let gptq_qw_8: Vec<i32> = (0..8 * n_g).map(|i| (i as i32) + 10).collect();
    let (mut g_out_qw8, mut g_out_qz8, mut g_out_sc8) = ([0u32; 8 * 8], [0u8; 8], [0u16; 8]);
    let sym8 = must_ok(GptqZeros::from_metadata(true, None, k_g, n_g, 32, 8), "sym8");
    must_ok(
        unshuffle_gptq_strip(
            GptqVersion::V2, 8, k_g, n_g, 32, 8, 8, &gptq_qw_8, sym8, &gptq_sc, None,
            &mut g_out_qw8, &mut g_out_qz8, &mut g_out_sc8,
        ),
        "GPTQ 8b sym n_start=8",
    );
    assert_eq!(g_out_qz8, [128u8; 8]);

    // 5b. Asymmetric GPTQ 8b exact 1 MiB fit (K=8192, N=128) + late V1 overflow sentinel check.
    assert_eq!(
        must_ok(choose_strip_n_tile(128, 8192, 8, 8, GPTQ_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES), "GPTQ 8b exact 1 MiB"),
        128
    );
    let (k_lim, n_lim, g_lim) = (8192usize, 128usize, 128usize);
    let ng_lim = k_lim / g_lim;
    let kw_lim = k_lim / 4;
    let qw_lim = vec![0x0102_0304i32; kw_lim * n_lim];
    let qz_lim = vec![0x0403_0201i32; ng_lim * (n_lim / 4)];
    let sc_lim = vec![0x3c00u16; ng_lim * n_lim];
    let mut out_qw_lim = vec![0u32; n_lim * kw_lim];
    let mut out_qz_lim = vec![0u8; n_lim * ng_lim];
    let mut out_sc_lim = vec![0u16; n_lim * ng_lim];
    let asym_lim = must_ok(GptqZeros::from_metadata(false, Some(&qz_lim), k_lim, n_lim, g_lim, 8), "asym8 1MiB");
    must_ok(
        unshuffle_gptq_strip(
            GptqVersion::V1, 8, k_lim, n_lim, g_lim, 0, n_lim, &qw_lim, asym_lim, &sc_lim, None,
            &mut out_qw_lim, &mut out_qz_lim, &mut out_sc_lim,
        ),
        "GPTQ asym 8b exact 1 MiB strip",
    );
    assert_eq!(out_qz_lim[0], 2);
    assert_eq!(out_qz_lim[ng_lim], 3);
    assert_eq!(out_qz_lim[2 * ng_lim], 4);
    assert_eq!(out_qz_lim[3 * ng_lim], 5);

    let mut qz_late = vec![0x7777_7777i32; 2 * 2];
    qz_late[3] = 0x7777_777f;
    let qw_late = vec![0x1234_5678i32; 8 * 16];
    let sc_late = vec![0x3c00u16; 2 * 16];
    let mut sent_qw = vec![0xdead_beefu32; 8 * 8];
    let mut sent_qz = vec![0xaau8; 8 * 2];
    let mut sent_sc = vec![0xbeefu16; 8 * 2];
    let asym_late = must_ok(GptqZeros::from_metadata(false, Some(&qz_late), 64, 16, 32, 4), "asym4 late");
    assert_invalid_scale(
        unshuffle_gptq_strip(
            GptqVersion::V1, 4, 64, 16, 32, 8, 8, &qw_late, asym_late, &sc_late, None,
            &mut sent_qw, &mut sent_qz, &mut sent_sc,
        ),
        "GPTQ V1 late overflow must fail closed",
    );
    assert!(sent_qw.iter().all(|&v| v == 0xdead_beef), "GPTQ late V1 overflow touched out_qweight");
    assert!(sent_qz.iter().all(|&v| v == 0xaa), "GPTQ late V1 overflow touched out_qzeros");
    assert!(sent_sc.iter().all(|&v| v == 0xbeef), "GPTQ late V1 overflow touched out_scales");

    // 6. Marlin 16x64 bijection, impulse, scale_perm/scale_perm_single, qzeros, exact 1 MiB & overflow.
    for bits in [4u32, 8] {
        let perm = must_ok(marlin_weight_perm(bits), "marlin_weight_perm");
        let mut seen = [false; 1024];
        for &v in &perm {
            assert!((v as usize) < 1024 && !seen[v as usize], "perm not bijection for {bits}b");
            seen[v as usize] = true;
        }
    }
    let mv4 = MarlinVariant { bits: 4, group_size: 32, sym: true, has_g_idx_sort: false };
    let mut b_imp = vec![0i32; 2 * 128];
    b_imp[17] = 0x000a_0000;
    let mut m_out = vec![0u32; 64 * 4];
    must_ok(unshuffle_marlin_strip(mv4, 32, 64, 0, 64, &b_imp, false, &mut m_out), "marlin impulse");
    assert_eq!((m_out[17 * 4] >> 4) & 0xf, 0xa, "Marlin impulse (k=1, n=17) = 0xa");

    let mv_sort = MarlinVariant { bits: 4, group_size: 32, sym: true, has_g_idx_sort: true };
    assert_requires_requant(unshuffle_marlin_strip(mv_sort, 32, 64, 0, 64, &b_imp, true, &mut m_out), "Marlin g_idx_sort w/ g_idx");
    assert_unsupported(unshuffle_marlin_strip(mv_sort, 32, 64, 0, 64, &b_imp, false, &mut m_out), "Marlin g_idx_sort no g_idx");

    let sp64 = marlin_scale_perm();
    let sp32 = marlin_scale_perm_single();
    let logical_sc_2g: Vec<u16> = (0..128u16).map(|i| 0x3c00 + i).collect();
    let mut packed_grp = vec![0u16; 128];
    for g in 0..2 {
        for t in 0..64 {
            packed_grp[g * 64 + t] = logical_sc_2g[g * 64 + sp64[t]];
        }
    }
    let mut unperm_grp = vec![0u16; 128];
    must_ok(unpermute_marlin_scales(mv4, 64, 64, &packed_grp, &mut unperm_grp), "marlin scale_perm");
    assert_eq!(unperm_grp, logical_sc_2g);

    let logical_sc: Vec<u16> = (0..64u16).map(|i| 0x3c00 + i).collect();
    let mv_chan = MarlinVariant { bits: 4, group_size: 16, sym: false, has_g_idx_sort: false };
    let mut packed_sng = vec![0u16; 64];
    for blk in 0..2 {
        for t in 0..32 {
            packed_sng[blk * 32 + t] = logical_sc[blk * 32 + sp32[t]];
        }
    }
    let mut unperm_sng = vec![0u16; 64];
    must_ok(unpermute_marlin_scales(mv_chan, 16, 64, &packed_sng, &mut unperm_sng), "marlin scale_perm_single");
    assert_eq!(unperm_sng, logical_sc);

    let inter4 = [0usize, 2, 4, 6, 1, 3, 5, 7];
    let logical_zp: Vec<u8> = (0..64u8).map(|i| i & 0x0f).collect();
    let mut zp_perm = [0u8; 64];
    for t in 0..64 {
        zp_perm[t] = logical_zp[sp64[t]];
    }
    let mut qz_packed = [0i32; 8];
    for w in 0..8 {
        let mut word = 0u32;
        for (s, &inter) in inter4.iter().enumerate() {
            word |= u32::from(zp_perm[w * 8 + inter]) << (s * 4);
        }
        qz_packed[w] = word as i32;
    }
    let mut qz_out = [0u8; 64];
    must_ok(unpermute_marlin_qzeros(mv_chan, 16, 64, &qz_packed, &mut qz_out), "marlin qzeros scale_perm");
    assert_eq!(&qz_out[..], &logical_zp[..]);

    assert_eq!(
        must_ok(choose_strip_n_tile(128, 16336, 8, 64, MARLIN_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES), "exact 1 MiB fit"),
        64
    );
    assert_eq!(
        must_ok(choose_strip_tile(128, 16336, 8, 64, 16, MARLIN_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES), "exact 1 MiB tile"),
        StripTile { n_tile: 64, k_tile: 16336, strip_bytes: 1_045_504, total_scratch_bytes: 1_048_576 }
    );
    for big_k in [16384usize, 32768] {
        assert_unsupported(
            choose_strip_n_tile(128, big_k, 8, 64, MARLIN_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES),
            "Marlin 8b full-K > 1 MiB refusal",
        );
        let tile = must_ok(
            choose_strip_tile(128, big_k, 8, 64, 16, MARLIN_TILE_SCRATCH_BYTES, MAX_UNSHUFFLE_SCRATCH_BYTES),
            "Marlin 8b bounded K-tile",
        );
        assert_eq!(tile.n_tile, 64);
        assert_eq!(tile.k_tile, 16336);
        assert!(tile.strip_bytes + MARLIN_TILE_SCRATCH_BYTES <= MAX_UNSHUFFLE_SCRATCH_BYTES);
    }
    let mv8_exact = MarlinVariant { bits: 8, group_size: 16336, sym: true, has_g_idx_sort: false };
    let b_exact = vec![0i32; (16336 / 16) * 256];
    let mut out_exact = vec![0u32; 64 * (16336 / 4)];
    must_ok(unshuffle_marlin_strip(mv8_exact, 16336, 64, 0, 64, &b_exact, false, &mut out_exact), "exact-fit G=K 16336 strip");

    let mv8_ovf = MarlinVariant { bits: 8, group_size: 32, sym: true, has_g_idx_sort: false };
    let mut b_128 = vec![0i32; 2 * (2 * 256)];
    b_128[2 * 256 + 256] = 0x1122_3344;
    let mut full_128 = vec![0u32; 128 * 8];
    must_ok(unshuffle_marlin_strip(mv8_ovf, 32, 128, 0, 128, &b_128, false, &mut full_128), "marlin full 128x32");
    let mut slab_out = vec![0u32; 64 * 4];
    must_ok(unshuffle_marlin_k_strip(mv8_ovf, 32, 128, 64, 64, 16, 16, &b_128, false, &mut slab_out), "marlin k_strip n=64 k=16");
    for r in 0..64 {
        assert_eq!(&slab_out[r * 4..r * 4 + 4], &full_128[(64 + r) * 8 + 4..(64 + r) * 8 + 8]);
    }

    let mut sentinel = vec![0xdead_beefu32; 64 * 4];
    assert_unsupported(
        unshuffle_marlin_k_strip(mv8_ovf, 32, 128, usize::MAX - 63, 64, 0, 16, &b_128, false, &mut sentinel),
        "Marlin aligned N-offset overflow",
    );
    assert!(sentinel.iter().all(|&v| v == 0xdead_beef), "N-overflow must leave sentinel untouched");
    assert_unsupported(
        unshuffle_marlin_k_strip(mv8_ovf, 32, 128, 0, 64, usize::MAX - 15, 16, &b_128, false, &mut sentinel),
        "Marlin aligned K-offset overflow",
    );
    assert!(sentinel.iter().all(|&v| v == 0xdead_beef), "K-overflow must leave sentinel untouched");

    // 7. Inkling-2 MXFP8 is_w13 [1, 64, 64] scale expansion + NVFP4 is_w13 repack.
    let w_mxfp8 = vec![0x38u8; 64 * 64];
    let scales_2d: [u8; 4] = [127, 127, 128, 128];
    let mut scales_1d = vec![0u8; 64 * 2];
    must_ok(expand_inkling2_mxfp8_scales(1, 64, 64, true, &w_mxfp8, &scales_2d, &mut scales_1d), "inkling2 MXFP8 w13");
    assert_eq!(scales_1d[15 * 2], 127);
    assert_eq!(scales_1d[16 * 2], 128);
    assert_eq!(scales_1d[32 * 2], 127);
    assert_eq!(scales_1d[48 * 2], 128);
    assert_invalid_scale(
        expand_inkling2_mxfp8_scales(1, 64, 64, true, &w_mxfp8, &[127, 0xff, 128, 128], &mut scales_1d),
        "inkling2 MXFP8 0xff scale",
    );
    let mut w_nan = w_mxfp8;
    w_nan[7] = 0x7f;
    assert_non_finite(
        expand_inkling2_mxfp8_scales(1, 64, 64, true, &w_nan, &scales_2d, &mut scales_1d),
        "inkling2 MXFP8 0x7f weight",
    );

    let mut ink_w = vec![0u8; 4 * 32];
    ink_w[0..32].copy_from_slice(&pair64);
    ink_w[32..64].fill(0x11);
    let ink_s: Vec<u8> = vec![
        0x38, 0x38, 0x38, 0x38, 0x40, 0x40, 0x40, 0x40, 0x30, 0x30, 0x30, 0x30, 0x28, 0x28, 0x28,
        0x28,
    ];
    let mut ink_gguf = vec![0u8; 4 * 36];
    let s_out = must_ok(
        inkling2_nvfp4_expert_to_gguf(4, 64, true, &ink_w, &ink_s, Nvfp4OuterScale::Inkling2 { amax: 6.0, denom: 12.0 }, &mut ink_gguf),
        "inkling2 NVFP4 w13",
    );
    assert_eq!(s_out, 0.5);
    assert_eq!(&ink_gguf[0..4], &[0x38; 4]);
    assert_eq!(&ink_gguf[4..36], &swizzle_pair_to_split16_block64(&pair64));
    assert_eq!(&ink_gguf[2 * 36..2 * 36 + 4], &[0x40; 4]);

    // 8. All 5 TranscodeError Display verbatim §4 strings pinned as independent literals.
    let cases = [
        (TranscodeError::unsupported_layout("ctx-layout"), "unsupported quantized layout"),
        (TranscodeError::invalid_scale("ctx-scale"), "invalid quantization scale"),
        (TranscodeError::non_finite_value("ctx-nan"), "non-finite decoded value"),
        (TranscodeError::requires_requant("ctx-requant"), "conversion requires requantization"),
        (
            TranscodeError::fidelity_mismatch("ctx-fidelity"),
            "requested fidelity cannot preserve decoded weights",
        ),
    ];
    for (err, expected) in cases {
        assert_eq!(err.to_string(), expected);
        assert!(!err.detail().is_empty());
    }
}
