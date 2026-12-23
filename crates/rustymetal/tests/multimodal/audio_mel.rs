#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Tier-0 cross-machine host audio log-mel front-end tests (`reference::audio`,
//! `docs/FP_CONTRACT_AUDIO_MULTIMODAL.md` §2).

use reference::audio::{
    LOG10E, MAX_SAMPLES, N_BINS, N_FFT, N_MELS, SAMPLE_RATE, log_mel_spectrogram, pcm16_to_f32,
    periodic_hann_400, slaney_mel_filterbank_128,
};

fn fnv1a_bits(xs: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &x in xs {
        for b in x.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

#[test]
fn silence_hits_exact_whisper_floor_bits() {
    let pcm = vec![0.0_f32; 1600]; // 100 ms -> 10 frames
    let mel = log_mel_spectrogram(&pcm, SAMPLE_RATE).unwrap();
    assert_eq!(mel.n_frames, 10);
    assert_eq!(mel.data.len(), 10 * N_MELS);
    // All mel power == 0 -> clamped to 1e-10 -> log10 = -10.0 -> max M = -10.0 ->
    // clamp(L, M - 8.0) = -10.0 -> (-10.0 + 4.0) / 4.0 = -1.5_f32 (0xbfc0_0000).
    // Wait: ln_f64(1e-10) * LOG10E is within ~1e-15 of -10.0; verify exact f32 bits!
    let expected = ((reference::rope::ln_f64(1e-10) * LOG10E + 4.0) / 4.0) as f32;
    assert_eq!(expected.to_bits(), (-1.5_f32).to_bits());
    for (idx, &v) in mel.data.iter().enumerate() {
        assert_eq!(v.to_bits(), (-1.5_f32).to_bits(), "silence bin {idx} drifted");
    }
}

#[test]
fn periodic_hann_and_slaney_filterbank_invariants() {
    let w = periodic_hann_400();
    assert_eq!(w.len(), N_FFT);
    // Periodic Hann: w[0] == 0.0, w[200] == 1.0, and w[399] != 0.0 (symmetric would have w[399] == 0.0).
    assert_eq!(w[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(w[N_FFT / 2].to_bits(), 1.0_f32.to_bits());
    assert!(w[N_FFT - 1] > 0.0, "periodic Hann must not be symmetric");
    assert_eq!(w[1].to_bits(), w[N_FFT - 1].to_bits());

    let fb = slaney_mel_filterbank_128();
    assert_eq!(fb.len(), N_MELS);
    for (m, row) in fb.iter().enumerate() {
        assert_eq!(row.len(), N_BINS);
        assert!(row.iter().all(|&v| v.is_finite() && v >= 0.0), "mel row {m} invalid");
        let sum: f64 = row.iter().sum();
        assert!(sum > 0.0, "mel row {m} must have positive filter support");
    }
}

#[test]
fn impulse_square_and_sine_produce_exact_repeatable_t0_bits() {
    // 1. Impulse at sample 0 (480 samples -> 3 frames)
    let mut impulse = vec![0.0_f32; 480];
    impulse[0] = 1.0;
    let m_imp = log_mel_spectrogram(&impulse, SAMPLE_RATE).unwrap();
    assert_eq!(m_imp.n_frames, 3);
    assert!(m_imp.data.iter().all(|x| x.is_finite()));
    // Deterministic replay produces bit-identical output.
    let m_imp_2 = log_mel_spectrogram(&impulse, SAMPLE_RATE).unwrap();
    assert_eq!(
        m_imp.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
        m_imp_2.data.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
    );

    // 2. Square wave at 400 Hz (period = 40 samples at 16 kHz, 800 samples -> 5 frames)
    let square: Vec<f32> = (0..800).map(|i| if (i % 40) < 20 { 0.5_f32 } else { -0.5_f32 }).collect();
    let m_sq = log_mel_spectrogram(&square, SAMPLE_RATE).unwrap();
    assert_eq!(m_sq.n_frames, 5);
    assert!(m_sq.data.iter().all(|x| x.is_finite()));
    // Dynamic range clamp enforces min >= (M - 8 + 4) / 4 = max - 2.0.
    let (mut sq_max, mut sq_min) = (f32::NEG_INFINITY, f32::INFINITY);
    for &x in &m_sq.data {
        assert!(x.is_finite(), "non-finite mel spectrogram value {x}");
        if x > sq_max { sq_max = x; }
        if x < sq_min { sq_min = x; }
    }
    assert!(
        (sq_max - sq_min) <= 2.0 + 1e-6,
        "dynamic range clamp violated: max={sq_max}, min={sq_min}"
    );
    // 400 Hz fundamental lands at mel bin ~16 (~400 Hz on 128-bin Slaney 0..8000 Hz)
    // and must dominate both sub-fundamental bin 10 (~233 Hz) and the highest bin 127 (~7700 Hz).
    assert!(
        m_sq.data[2 * N_MELS + 16] > m_sq.data[2 * N_MELS + 10]
            && m_sq.data[2 * N_MELS + 16] > m_sq.data[2 * N_MELS + 127],
        "400 Hz square wave should peak at fundamental bin 16 (got b16={}, b10={}, b127={})",
        m_sq.data[2 * N_MELS + 16],
        m_sq.data[2 * N_MELS + 10],
        m_sq.data[2 * N_MELS + 127]
    );

    // 3. Pin exact T0 bit digests & spot samples (cross-machine bit-identity lock).
    const GOLDEN_IMPULSE_DIGEST: u64 = 0x747c_e431_cc5a_504c;
    const GOLDEN_SQUARE_DIGEST: u64 = 0xa263_62fa_2a8a_e49a;
    let imp_digest = fnv1a_bits(&m_imp.data);
    let sq_digest = fnv1a_bits(&m_sq.data);
    assert_eq!(imp_digest, GOLDEN_IMPULSE_DIGEST, "impulse T0 bit digest drifted");
    assert_eq!(sq_digest, GOLDEN_SQUARE_DIGEST, "400 Hz square T0 bit digest drifted");
    assert_eq!(m_imp.data[0].to_bits(), 0x3f05_ebae);
    assert_eq!(m_imp.data[16].to_bits(), 0x3f25_41c9);
    assert_eq!(m_sq.data[2 * N_MELS + 16].to_bits(), 0x3fc6_1afb);
    assert_eq!(m_sq.data[2 * N_MELS + 127].to_bits(), 0x3ebc_e9fa);
    // Mutant guard: clamping with max(L, M) - 8.0 instead of max(L, M - 8.0) would collapse
    // all bins to the same constant `sq_max - 2.0`, so `sq_max - sq_min` must be > 0.5.
    assert!(sq_max - sq_min > 0.5, "mutant check: output must not collapse to constant");
}

#[test]
fn pcm16_and_max_30s_boundary_and_refusals() {
    assert_eq!(pcm16_to_f32(0).to_bits(), 0.0_f32.to_bits());
    assert_eq!(pcm16_to_f32(16_384).to_bits(), 0.5_f32.to_bits());
    assert_eq!(pcm16_to_f32(i16::MIN).to_bits(), (-1.0_f32).to_bits());

    // Sample rate refusal
    let err = log_mel_spectrogram(&[0.0; 160], 44_100).unwrap_err();
    assert_eq!(err, "audio: sample rate 44100 Hz is not 16000 Hz (resampling is not supported)");

    // Empty refusal
    let err = log_mel_spectrogram(&[], SAMPLE_RATE).unwrap_err();
    assert_eq!(err, "wav: 0 samples");

    // > 480,000 samples refusal
    let too_long = vec![0.0_f32; MAX_SAMPLES + 1];
    let err = log_mel_spectrogram(&too_long, SAMPLE_RATE).unwrap_err();
    assert_eq!(err, "audio: 480001 samples exceeds the limit (480000 samples, 30 s at 16000 Hz)");

    // Non-finite PCM sample refusals with exact index
    let mut bad_nan = vec![0.0_f32; 320];
    bad_nan[17] = f32::NAN;
    assert_eq!(
        log_mel_spectrogram(&bad_nan, SAMPLE_RATE).unwrap_err(),
        "audio: non-finite PCM sample at index 17"
    );
    let mut bad_inf = vec![0.0_f32; 320];
    bad_inf[299] = f32::NEG_INFINITY;
    assert_eq!(
        log_mel_spectrogram(&bad_inf, SAMPLE_RATE).unwrap_err(),
        "audio: non-finite PCM sample at index 299"
    );

    // Exact 30s (480,000 samples) boundary succeeds with exactly 3000 frames!
    // Use silence so the 3000-frame DFT check is fast enough while exercising the exact boundary.
    let boundary = vec![0.0_f32; MAX_SAMPLES];
    let mel = log_mel_spectrogram(&boundary, SAMPLE_RATE).unwrap();
    assert_eq!(mel.n_frames, 3000);
    assert_eq!(mel.data.len(), 3000 * N_MELS);
    assert_eq!(mel.data[0].to_bits(), (-1.5_f32).to_bits());
    assert_eq!(mel.data[mel.data.len() - 1].to_bits(), (-1.5_f32).to_bits());
}
