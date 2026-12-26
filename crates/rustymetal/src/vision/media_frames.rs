//! Plan ordered image frames and resize each composited canvas as it is decoded.

use super::media::{MediaStore, NO_PROJECTOR, PendingImage};
use crate::image::{self, MAX_PIXELS, MAX_TOTAL_PIXELS};
use crate::sha256::sha256;
use crate::{Error, Result};

impl MediaStore {
    /// Header-only plan for an encoded image or animation: (frame count, total projector tokens).
    pub fn plan_frames(&self, bytes: &[u8], max_frames: usize) -> Result<(usize, usize)> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        image::check_max_frames(max_frames)?;
        let info = image::info(bytes)?;
        image::check_frame_limits(&info, max_frames, MAX_PIXELS, MAX_TOTAL_PIXELS)?;
        let (_, _, tokens) = Self::plan_target(cfg, info.width, info.height)?;
        Ok((info.frame_count, info.frame_count * tokens))
    }

    /// Decode and resize one composited frame at a time under the image frame and pixel budgets.
    pub fn prepare_frames(&self, bytes: &[u8], max_frames: usize) -> Result<Vec<(PendingImage, Vec<u32>)>> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        image::check_max_frames(max_frames)?;
        let info = image::info(bytes)?;
        if !info.animated {
            return Ok(vec![self.prepare(bytes)?]);
        }
        image::check_frame_limits(&info, max_frames, MAX_PIXELS, MAX_TOTAL_PIXELS)?;
        let target = Self::plan_target(cfg, info.width, info.height)?;
        let mut frames = Vec::with_capacity(info.frame_count);
        let file_key = sha256(bytes);
        image::visit_frames(bytes, max_frames, MAX_PIXELS, MAX_TOTAL_PIXELS, |i, frame| {
            frames.push(self.prepare_image(cfg, frame, target, frame_key(file_key, i))?);
            Ok(())
        })?;
        Ok(frames)
    }
}

fn frame_key(file_key: [u8; 32], i: usize) -> [u8; 32] {
    if i == 0 {
        return file_key;
    }
    const PREFIX: &[u8] = b"rmx-webp-frame-v1\0";
    let mut input = [0; PREFIX.len() + 32 + 4];
    input[..PREFIX.len()].copy_from_slice(PREFIX);
    input[PREFIX.len()..PREFIX.len() + 32].copy_from_slice(&file_key);
    input[PREFIX.len() + 32..].copy_from_slice(&(i as u32).to_le_bytes());
    sha256(&input)
}
