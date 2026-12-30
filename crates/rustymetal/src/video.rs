//! Bounded Motion JPEG AVI 1.0 and GIF/APNG animation input.

mod apng;
mod avi;
mod file;
mod gif;
pub(crate) mod lease;

use crate::image::{RgbImage, jpeg};
use crate::{Error, Result};

pub use file::{
    FrameInput, StillFrame, probe_frame_input, probe_frame_input_with_encoded,
    read_regular_file_capped,
};

pub(crate) use apng::{PNG_SIGNATURE, is_animated_png};
pub(crate) use gif::is_animated_gif;

pub(crate) const MAX_ENCODED: usize = 16_777_216;
pub(crate) const ENCODED_SIZE_ERROR: &str = "video: encoded size exceeds 16777216 bytes";
pub(crate) const UNSUPPORTED_FORMAT_ERROR: &str =
    "video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation";
const MAX_SAMPLE: usize = 4_194_304;
const MAX_FRAMES: usize = 32;
const MAX_EDGE: usize = 2048;
const MAX_FRAME_PIXELS: usize = 2_097_152;
pub(crate) const MAX_TOTAL_PIXELS: usize = 8_388_608;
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

#[doc(hidden)]
#[derive(Debug)]
pub struct Avi<'a> {
    encoded_bytes: usize,
    dimensions: (u32, u32),
    samples: [&'a [u8]; MAX_FRAMES],
    count: usize,
    decode_peak: usize,
}

impl<'a> Avi<'a> {
    pub(crate) fn samples(&self) -> &[&'a [u8]] {
        &self.samples[..self.count]
    }
}

/// Borrowed encoded video with all frames and preparation limits checked.
#[derive(Debug)]
#[allow(clippy::large_enum_variant)] // Inline metadata keeps the parsers allocation-free.
pub enum EncodedVideo<'a> {
    Avi(Avi<'a>),
    Gif(gif::Gif<'a>),
    Apng(apng::Apng<'a>),
}

impl<'a> EncodedVideo<'a> {
    /// Check the container and all frame data without allocating image buffers.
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
        let clip = if matches!(bytes.get(..6), Some(b"GIF87a" | b"GIF89a")) {
            Self::Gif(gif::parse(bytes, encoded_bytes)?)
        } else if bytes.starts_with(PNG_SIGNATURE) {
            Self::Apng(apng::parse(bytes, encoded_bytes)?)
        } else if bytes.starts_with(b"RIFF") && matches!(bytes.get(8..12), Some(b"AVI " | b"AVIX"))
        {
            let mut avi = avi::parse(bytes)?;
            avi.encoded_bytes = encoded_bytes;
            let mut decode_peak = 0;
            for sample in avi.samples() {
                decode_peak = decode_peak.max(jpeg::baseline_scratch(sample, avi.dimensions)?);
            }
            avi.decode_peak = decode_peak;
            Self::Avi(avi)
        } else {
            return Err(Error::Unsupported(UNSUPPORTED_FORMAT_ERROR.into()));
        };
        clip.check_preparation(0, 0)?;
        match &clip {
            Self::Avi(avi) => {
                for sample in avi.samples() {
                    jpeg::validate_baseline(sample, avi.dimensions)?;
                }
            }
            Self::Gif(gif) => gif.validate()?,
            Self::Apng(apng) => apng.validate()?,
        }
        Ok(clip)
    }

    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Avi(avi) => avi.dimensions,
            Self::Gif(gif) => gif.dimensions(),
            Self::Apng(apng) => apng.dimensions(),
        }
    }

    pub fn frame_count(&self) -> usize {
        match self {
            Self::Avi(avi) => avi.count,
            Self::Gif(gif) => gif.frame_count(),
            Self::Apng(apng) => apng.frame_count(),
        }
    }

    /// Decode and visit one prevalidated RGB frame at a time in file order.
    /// The visitor owns each frame it receives. Its allocations are outside the decoder budget.
    pub fn visit_frames(&self, mut f: impl FnMut(usize, RgbImage) -> Result<()>) -> Result<()> {
        match self {
            Self::Avi(avi) => {
                for (i, sample) in avi.samples().iter().enumerate() {
                    f(i, jpeg::decode_baseline(sample, avi.dimensions)?)?;
                }
                Ok(())
            }
            Self::Gif(gif) => gif.visit_frames(f),
            Self::Apng(apng) => apng.visit_frames(f),
        }
    }

    fn encoded_bytes(&self) -> usize {
        match self {
            Self::Avi(avi) => avi.encoded_bytes,
            Self::Gif(gif) => gif.encoded_bytes,
            Self::Apng(apng) => apng.encoded_bytes,
        }
    }

    fn decode_peak(&self) -> usize {
        match self {
            Self::Avi(avi) => avi.decode_peak,
            Self::Gif(gif) => gif.decode_peak(),
            Self::Apng(apng) => apng.decode_peak(),
        }
    }

    pub(crate) fn remaining_preparation_bytes(&self) -> usize {
        MAX_PREPARATION - self.encoded_bytes()
    }

    pub(crate) fn check_preparation(&self, retained: usize, preprocess_peak: usize) -> Result<()> {
        let decode_retained = match self {
            Self::Avi(_) => 0,
            Self::Gif(gif) => gif.decode_retained(),
            Self::Apng(apng) => apng.decode_retained(),
        };
        let live = retained
            .checked_add(decode_retained)
            .and_then(|n| n.checked_add(self.decode_peak().max(preprocess_peak)))
            .ok_or_else(preparation_error)?;
        self.check_live_buffers(live)
    }

    pub(crate) fn check_live_buffers(&self, extra: usize) -> Result<()> {
        let peak = self
            .encoded_bytes()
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
