//! Host Tier-0 128-bin Whisper log-mel wrapper and Conv1 host im2col builder
//! (`docs/FP_CONTRACT_AUDIO_MULTIMODAL.md` §2).

use crate::{Error, Result};

/// Number of Slaney Mel bins produced by the Whisper front-end.
pub const N_MELS: usize = reference::audio::N_MELS;
/// Required sample rate in Hz (`16_000` Hz).
pub const SAMPLE_RATE: u32 = reference::audio::SAMPLE_RATE;

/// Host T0 row-major `F32 [n_frames, 128]` log-mel spectrogram.
#[derive(Clone, Debug, PartialEq)]
pub struct LogMelSpectrogram {
    pub n_frames: usize,
    pub data: Vec<f32>,
}

/// Compute the cross-machine bit-exact (T0) 128-bin log-mel spectrogram of 16 kHz mono `pcm`.
pub fn log_mel_16k(pcm: &[f32]) -> Result<LogMelSpectrogram> {
    let mel = reference::audio::log_mel_spectrogram(pcm, SAMPLE_RATE).map_err(|msg| {
        if msg == "wav: 0 samples" {
            Error::Format(msg)
        } else {
            Error::InvalidArgument(msg)
        }
    })?;
    Ok(LogMelSpectrogram { n_frames: mel.n_frames, data: mel.data })
}

/// Build host im2col `[t_in, 3 * c_in]` (tap-major: `[x[t-1], x[t], x[t+1]]`, zero-padded at
/// boundaries) for Conv1 (`k = 3, stride = 1, pad = 1`).
///
/// Using tap-major order matches the load-time weight transpose `[C_out, C_in, 3] -> [C_out, 3 * C_in]`
/// so the convolution executes as one single-FMA-chain `Linear::forward_with` (`0-ULP` GPU == CPU).
pub fn im2col_conv1_k3_s1_p1(mel: &[f32], t_in: usize, c_in: usize) -> Result<Vec<f32>> {
    if t_in == 0 {
        return Err(Error::InvalidArgument(
            "audio conv1d: expected non-empty input, kernel_size=3, stride in {1, 2}, got T=0, k=3, stride=1".into(),
        ));
    }
    let expected = t_in
        .checked_mul(c_in)
        .ok_or_else(|| Error::InvalidArgument("audio conv1d: input size overflow".into()))?;
    if c_in == 0 || mel.len() != expected {
        return Err(Error::InvalidArgument(format!(
            "audio conv1d: expected {expected} elements for [{t_in}, {c_in}], got {}",
            mel.len()
        )));
    }
    let row_w = c_in
        .checked_mul(3)
        .ok_or_else(|| Error::InvalidArgument("audio conv1d: im2col width overflow".into()))?;
    let total = t_in
        .checked_mul(row_w)
        .ok_or_else(|| Error::InvalidArgument("audio conv1d: im2col size overflow".into()))?;
    let mut out = vec![0.0f32; total];
    for t in 0..t_in {
        let dst = &mut out[t * row_w..(t + 1) * row_w];
        if t > 0 {
            let prev = &mel[(t - 1) * c_in..t * c_in];
            dst[..c_in].copy_from_slice(prev);
        }
        let cur = &mel[t * c_in..(t + 1) * c_in];
        dst[c_in..2 * c_in].copy_from_slice(cur);
        if t + 1 < t_in {
            let next = &mel[(t + 1) * c_in..(t + 2) * c_in];
            dst[2 * c_in..3 * c_in].copy_from_slice(next);
        }
    }
    Ok(out)
}
