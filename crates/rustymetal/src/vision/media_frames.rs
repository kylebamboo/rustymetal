//! Plan ordered image frames and resize each composited canvas as it is decoded.

use super::media::{MediaStore, NO_PROJECTOR, PendingImage};
use crate::image::{self, MAX_PIXELS, MAX_TOTAL_PIXELS};
use crate::sha256::sha256;
use crate::video::EncodedVideo;
use crate::{Array, Error, Result};

impl MediaStore {
    /// Validate the clip's projector sizing and preparation budget without decoding pixels.
    /// `prompt_ids` is the number of expanded prompt IDs retained during preparation.
    pub fn plan_encoded_video(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<usize> {
        Ok(self.encoded_video_target(clip, prompt_ids)?.2 * clip.frame_count())
    }

    fn encoded_video_target(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<(usize, usize, usize)> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let (w, h) = clip.dimensions();
        let (tw, th, tokens) = Self::plan_target(cfg, w as usize, h as usize)?;
        let (retained, scratch) = super::preprocess::video_preparation(cfg, w as usize, h as usize, tw, th)?;
        let staging = (size_of::<PendingImage>() + size_of::<&Array>()) * clip.frame_count();
        let retained = retained * (clip.frame_count() - 1);
        let base = prompt_ids.checked_mul(size_of::<u32>())
            .and_then(|n| n.checked_add(staging + retained))
            .ok_or_else(crate::video::preparation_error)?;
        clip.check_preparation(base, scratch)?;
        Ok((tw, th, tokens))
    }

    /// Decode and resize all samples before reserving any handles. Raw JPEG sample keys match
    /// the keys produced by the standalone image path.
    pub fn prepare_encoded_video(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<Vec<PendingImage>> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let (tw, th, n_tokens) = self.encoded_video_target(clip, prompt_ids)?;
        let mut staged = image::try_vec(clip.frame_count())?;
        clip.visit_frames(|i, full| {
            let (image, thumbnail) = super::preprocess::prepare_at(cfg, std::borrow::Cow::Owned(full), tw, th)?;
            let key = sha256(clip.samples()[i]);
            staged.push(PendingImage { key, image, thumbnail, n_tokens, handle: 0, entry: None });
            Ok(())
        })?;
        self.reserve_video_handles(&mut staged)?;
        Ok(staged)
    }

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
