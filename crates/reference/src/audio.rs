//! Host Tier-0 (`f64`, no FMA, no `libm`) 16 kHz mono 128-bin Whisper log-mel front-end.
//!
//! Specification: `docs/FP_CONTRACT_AUDIO_MULTIMODAL.md` §2. Every arithmetic operation uses
//! IEEE-754 `f64` `+ - * /`, owned transcendentals in [`crate::rope`] (`sin_cos_f64`, `ln_f64`,
//! `exp_f64`, `PI`), and [`crate::ops`] (`mul`, `div`, `flush`) so the emitted row-major `F32`
//! `[T_frames, 128]` tensor is `0-ULP` bit-identical across macOS arm64 and Linux x86_64/aarch64.

use crate::fp::flush;
use crate::ops::{div, mul};
use crate::rope::{PI, exp_f64, ln_f64, sin_cos_f64};

/// Required audio sample rate in Hz (resampling is not supported).
pub const SAMPLE_RATE: u32 = 16_000;
/// Maximum samples per 30-second Whisper chunk (`30 * 16_000`).
pub const MAX_SAMPLES: usize = 480_000;
/// STFT window / DFT size in samples (`25 ms` at `16 kHz`).
pub const N_FFT: usize = 400;
/// One-sided real DFT bin count (`N_FFT / 2 + 1 = 201`, bins `0..=200`).
pub const N_BINS: usize = N_FFT / 2 + 1;
/// STFT hop length in samples (`10 ms` at `16 kHz`).
pub const HOP_LENGTH: usize = 160;
/// Reflect padding applied on each side of the PCM signal (`N_FFT / 2 = 200`).
pub const PAD_EACH_SIDE: usize = N_FFT / 2;
/// Number of Slaney Mel filterbank bins (`Qwen2.5-Omni` / Whisper large-v3).
pub const N_MELS: usize = 128;

/// Exact IEEE-754 `f64` representation of `log10(e)`.
pub const LOG10E: f64 = f64::from_bits(0x3fdb_cb7b_1526_e50d);
/// Minimum Mel power before `log10` (`1e-10`).
pub const MEL_FLOOR: f64 = 1e-10;

/// Exact PCM-16 signed integer to `f32` conversion (`ops::div(s as f32, 32768.0)`).
#[inline]
pub fn pcm16_to_f32(sample: i16) -> f32 {
    div(sample as f32, 32_768.0)
}

/// Separate IEEE-754 `f64` multiply (no FMA contraction).
#[inline]
fn f64_mul(a: f64, b: f64) -> f64 {
    a * b
}

/// Separate IEEE-754 `f64` add (no FMA contraction).
#[inline]
fn f64_add(a: f64, b: f64) -> f64 {
    a + b
}

/// Separate IEEE-754 `f64` subtract.
#[inline]
fn f64_sub(a: f64, b: f64) -> f64 {
    a - b
}

/// Separate IEEE-754 `f64` divide.
#[inline]
fn f64_div(a: f64, b: f64) -> f64 {
    a / b
}

/// Periodic 400-sample Hann window: `w[n] = flush(f32(0.5 - 0.5 * cos_f64((2*PI/400.0) * n)))`.
pub fn periodic_hann_400() -> [f32; N_FFT] {
    let mut w = [0.0_f32; N_FFT];
    let step = f64_div(f64_mul(2.0, PI), N_FFT as f64);
    for (n, slot) in w.iter_mut().enumerate() {
        let (_, c) = sin_cos_f64(f64_mul(step, n as f64));
        *slot = flush(f64_sub(0.5, f64_mul(0.5, c)) as f32);
    }
    w
}

/// Slaney Hz-to-Mel conversion (`fmin = 0.0`, linear `< 1000 Hz`, log `>= 1000 Hz`).
fn hz_to_mel_slaney(hz: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if hz < MIN_LOG_HZ {
        f64_div(hz, F_SP)
    } else {
        let logstep = f64_div(ln_f64(6.4), 27.0);
        f64_add(MIN_LOG_MEL, f64_div(ln_f64(f64_div(hz, MIN_LOG_HZ)), logstep))
    }
}

/// Slaney Mel-to-Hz inverse conversion (uses owned `exp_f64`, no `libm`).
fn mel_to_hz_slaney(mel: f64) -> f64 {
    const F_SP: f64 = 200.0 / 3.0;
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP; // 15.0
    if mel < MIN_LOG_MEL {
        f64_mul(F_SP, mel)
    } else {
        let logstep = f64_div(ln_f64(6.4), 27.0);
        f64_mul(MIN_LOG_HZ, exp_f64(f64_mul(logstep, f64_sub(mel, MIN_LOG_MEL))))
    }
}

/// Compact Slaney 128-bin Mel filterbank (`[N_MELS][N_BINS]` in `f64`, `sr = 16_000`, `n_fft = 400`,
/// `fmin = 0.0`, `fmax = 8000.0`, Slaney area normalization).
pub fn slaney_mel_filterbank_128() -> Vec<[f64; N_BINS]> {
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(8000.0);
    let mel_span = f64_sub(mel_max, mel_min);
    let mut f_pts = [0.0_f64; N_MELS + 2];
    for (i, slot) in f_pts.iter_mut().enumerate() {
        let m = f64_add(mel_min, f64_div(f64_mul(mel_span, i as f64), (N_MELS + 1) as f64));
        *slot = mel_to_hz_slaney(m);
    }
    let bin_hz = f64_div(SAMPLE_RATE as f64, N_FFT as f64); // 40.0 Hz
    let mut bank = vec![[0.0_f64; N_BINS]; N_MELS];
    for (m, row) in bank.iter_mut().enumerate() {
        let f_left = f_pts[m];
        let f_center = f_pts[m + 1];
        let f_right = f_pts[m + 2];
        let d_left = f64_sub(f_center, f_left);
        let d_right = f64_sub(f_right, f_center);
        let enorm = f64_div(2.0, f64_sub(f_right, f_left));
        for (k, slot) in row.iter_mut().enumerate() {
            let fk = f64_mul(bin_hz, k as f64);
            let lower = f64_div(f64_sub(fk, f_left), d_left);
            let upper = f64_div(f64_sub(f_right, fk), d_right);
            let tri = if lower < upper { lower } else { upper };
            *slot = if tri > 0.0 { f64_mul(tri, enorm) } else { 0.0 };
        }
    }
    bank
}

/// Mirror index `idx` into `0..len` (PyTorch `mode="reflect"` semantics around `0` and `len - 1`).
fn reflect_index(idx: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let m = idx.rem_euclid(period);
    if m < len as isize {
        m as usize
    } else {
        (period - m) as usize
    }
}

/// Precomputed 400-point DFT twiddle tables (`sin` and `cos` for `2*PI*m/400`, `m = 0..400`).
fn dft_twiddles_400() -> ([f64; N_FFT], [f64; N_FFT]) {
    let mut sin_tab = [0.0_f64; N_FFT];
    let mut cos_tab = [0.0_f64; N_FFT];
    let step = f64_div(f64_mul(2.0, PI), N_FFT as f64);
    for m in 0..N_FFT {
        let (s, c) = sin_cos_f64(f64_mul(step, m as f64));
        sin_tab[m] = s;
        cos_tab[m] = c;
    }
    (sin_tab, cos_tab)
}

/// Output of [`log_mel_spectrogram`]: row-major `F32` `[n_frames, 128]`.
#[derive(Clone, Debug, PartialEq)]
pub struct LogMel {
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Compute the contracted host Tier-0 128-bin Whisper log-mel spectrogram from mono `f32` PCM
/// sampled at exact `16_000` Hz (`1 <= pcm.len() <= 480_000`).
///
/// Returns row-major `F32` `[T_frames, 128]` (`T_frames = (pcm.len() / 160).max(1)`).
pub fn log_mel_spectrogram(pcm: &[f32], sample_rate: u32) -> Result<LogMel, String> {
    if sample_rate != SAMPLE_RATE {
        return Err(format!(
            "audio: sample rate {sample_rate} Hz is not 16000 Hz (resampling is not supported)"
        ));
    }
    if pcm.is_empty() {
        return Err("wav: 0 samples".into());
    }
    if pcm.len() > MAX_SAMPLES {
        return Err(format!(
            "audio: {} samples exceeds the limit ({MAX_SAMPLES} samples, 30 s at 16000 Hz)",
            pcm.len()
        ));
    }
    for (i, &s) in pcm.iter().enumerate() {
        if !s.is_finite() {
            return Err(format!("audio: non-finite PCM sample at index {i}"));
        }
    }

    let len = pcm.len();
    let padded_len = len + 2 * PAD_EACH_SIDE;
    let mut padded = Vec::with_capacity(padded_len);
    for p in 0..padded_len {
        let src = reflect_index(p as isize - PAD_EACH_SIDE as isize, len);
        padded.push(pcm[src]);
    }

    let n_frames = (len / HOP_LENGTH).max(1);
    let hann = periodic_hann_400();
    let (sin_tab, cos_tab) = dft_twiddles_400();
    let bank = slaney_mel_filterbank_128();

    let mut log_spec = vec![0.0_f64; n_frames * N_MELS];
    let mut max_val = f64::NEG_INFINITY;
    let mut xw = [0.0_f64; N_FFT];
    let mut power = [0.0_f64; N_BINS];

    for t in 0..n_frames {
        let base = t * HOP_LENGTH;
        for (n, xw_slot) in xw.iter_mut().enumerate() {
            *xw_slot = f64::from(mul(padded[base + n], hann[n]));
        }
        for (k, p_slot) in power.iter_mut().enumerate() {
            let mut re = 0.0_f64;
            let mut im_pos = 0.0_f64;
            for (n, &x) in xw.iter().enumerate() {
                let m = (k * n) % N_FFT;
                re = f64_add(re, f64_mul(x, cos_tab[m]));
                im_pos = f64_add(im_pos, f64_mul(x, sin_tab[m]));
            }
            let im = -im_pos;
            *p_slot = f64_add(f64_mul(re, re), f64_mul(im, im));
        }
        let row = &mut log_spec[t * N_MELS..(t + 1) * N_MELS];
        for (m, r_slot) in row.iter_mut().enumerate() {
            let mut mel = 0.0_f64;
            for (&f_mk, &pk) in bank[m].iter().zip(&power) {
                mel = f64_add(mel, f64_mul(f_mk, pk));
            }
            let clamped_mel = if mel > MEL_FLOOR { mel } else { MEL_FLOOR };
            let l = f64_mul(ln_f64(clamped_mel), LOG10E);
            if l > max_val {
                max_val = l;
            }
            *r_slot = l;
        }
    }

    let floor_db = f64_sub(max_val, 8.0);
    let mut data = Vec::with_capacity(n_frames * N_MELS);
    for &l in &log_spec {
        let c = if l > floor_db { l } else { floor_db };
        let norm = f64_div(f64_add(c, 4.0), 4.0);
        data.push(flush(norm as f32));
    }
    Ok(LogMel { n_frames, data })
}
