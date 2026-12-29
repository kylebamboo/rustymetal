//! Bounded, single-stream Motion JPEG AVI 1.0 input.

mod avi;
mod file;
pub(crate) mod lease;

use crate::image::{RgbImage, jpeg};
use crate::{Error, Result};

pub use file::{
    FrameInput, StillFrame, probe_frame_input, probe_frame_input_with_encoded, read_regular_file_capped,
};

pub(crate) const MAX_ENCODED: usize = 16_777_216;
pub(crate) const ENCODED_SIZE_ERROR: &str = "video: encoded size exceeds 16777216 bytes";
pub(crate) const UNSUPPORTED_FORMAT_ERROR: &str = "video: expected AVI with one baseline MJPEG stream";
const MAX_SAMPLE: usize = 4_194_304;
const MAX_FRAMES: usize = 32;
const MAX_EDGE: usize = 2048;
const MAX_FRAME_PIXELS: usize = 2_097_152;
pub(crate) const MAX_TOTAL_PIXELS: usize = 8_388_608;
const MAX_CHUNKS: usize = 1024;
const MAX_PREPARATION: usize = 67_108_864;

fn unsupported() -> Error {
    Error::Unsupported(UNSUPPORTED_FORMAT_ERROR.into())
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
    encoded_bytes: usize,
    dimensions: (u32, u32),
    samples: [&'a [u8]; MAX_FRAMES],
    count: usize,
    decode_peak: usize,
}

impl<'a> EncodedVideo<'a> {
    /// Check the container and all sample headers without allocating image buffers.
    pub fn parse(bytes: &'a [u8]) -> Result<Self> {
        Self::parse_with_storage(bytes, bytes.len())
    }

    /// Parse an owned input buffer and charge its full allocated capacity to preparation.
    #[doc(hidden)]
    pub fn parse_buffer(bytes: &'a Vec<u8>) -> Result<Self> {
        Self::parse_with_storage(bytes, bytes.capacity())
    }

    fn parse_with_storage(bytes: &'a [u8], encoded_bytes: usize) -> Result<Self> {
        limit(bytes.len(), MAX_ENCODED, ENCODED_SIZE_ERROR)?;
        let mut clip = avi::parse(bytes)?;
        clip.encoded_bytes = encoded_bytes;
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

    pub(crate) fn remaining_preparation_bytes(&self) -> usize {
        MAX_PREPARATION - self.encoded_bytes
    }

    pub(crate) fn check_preparation(&self, retained: usize, preprocess_peak: usize) -> Result<()> {
        let live = retained
            .checked_add(self.decode_peak.max(preprocess_peak))
            .ok_or_else(preparation_error)?;
        self.check_live_buffers(live)
    }

    pub(crate) fn check_live_buffers(&self, extra: usize) -> Result<()> {
        let peak = self
            .encoded_bytes
            .checked_add(extra)
            .ok_or_else(preparation_error)?;
        if peak > MAX_PREPARATION {
            return Err(preparation_error());
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
