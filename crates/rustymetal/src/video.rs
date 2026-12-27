//! Bounded, single-stream Motion JPEG AVI 1.0 input.

mod avi;
mod file;

use crate::image::{RgbImage, jpeg};
use crate::{Error, Result};

pub use file::{read_regular_file_capped, read_video_candidate};

const MAX_ENCODED: usize = 16_777_216;
const MAX_SAMPLE: usize = 4_194_304;
const MAX_FRAMES: usize = 32;
const MAX_EDGE: usize = 2048;
const MAX_FRAME_PIXELS: usize = 2_097_152;
const MAX_TOTAL_PIXELS: usize = 8_388_608;
const MAX_CHUNKS: usize = 1024;
const MAX_PREPARATION: usize = 67_108_864;

fn unsupported() -> Error {
    Error::Unsupported("video: expected AVI with one baseline MJPEG stream".into())
}

fn malformed() -> Error {
    Error::Format("video: malformed AVI container".into())
}

pub(crate) fn preparation_error() -> Error {
    Error::InvalidArgument("video: preparation exceeds 67108864 bytes".into())
}

fn limit(value: usize, max: usize, message: &str) -> Result<()> {
    if value > max {
        return Err(Error::InvalidArgument(message.into()));
    }
    Ok(())
}

/// A borrowed AVI with all frame headers and preparation limits checked.
#[derive(Debug)]
pub struct EncodedVideo<'a> {
    bytes: &'a [u8],
    dimensions: (u32, u32),
    samples: [&'a [u8]; MAX_FRAMES],
    count: usize,
    decode_peak: usize,
}

impl<'a> EncodedVideo<'a> {
    /// Check the container and all sample headers without allocating image buffers.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        limit(
            bytes.len(),
            MAX_ENCODED,
            "video: encoded size exceeds 16777216 bytes",
        )?;
        let mut clip = avi::parse(bytes)?;
        let mut decode_peak = 0;
        for sample in clip.samples() {
            decode_peak = decode_peak.max(jpeg::baseline_scratch(sample, clip.dimensions)?);
        }
        clip.decode_peak = decode_peak;
        clip.check_preparation(0, 0)?;
        for sample in clip.samples() {
            jpeg::validate_baseline(sample, clip.dimensions)?;
        }
        Ok(clip)
    }

    pub fn dimensions(&self) -> (u32, u32) {
        self.dimensions
    }

    pub fn frame_count(&self) -> usize {
        self.count
    }

    pub(crate) fn samples(&self) -> &[&'a [u8]] {
        &self.samples[..self.count]
    }

    /// Decode and visit one prevalidated RGB frame at a time in file order.
    /// The visitor owns each frame it receives. Its allocations are outside the decoder budget.
    pub fn visit_frames(&self, mut f: impl FnMut(usize, RgbImage) -> Result<()>) -> Result<()> {
        for (i, sample) in self.samples().iter().enumerate() {
            f(i, jpeg::decode_baseline(sample, self.dimensions)?)?;
        }
        Ok(())
    }

    pub(crate) fn check_preparation(&self, retained: usize, preprocess_peak: usize) -> Result<()> {
        let peak = self
            .bytes
            .len()
            .checked_add(retained)
            .and_then(|n| n.checked_add(self.decode_peak.max(preprocess_peak)))
            .ok_or_else(preparation_error)?;
        if peak > MAX_PREPARATION {
            return Err(preparation_error());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
