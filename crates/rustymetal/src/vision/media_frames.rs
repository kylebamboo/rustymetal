//! Plan ordered image frames and resize each composited canvas as it is decoded.

use super::media::{MediaStore, NO_PROJECTOR, PendingImage};
use crate::image::{self, MAX_PIXELS, MAX_TOTAL_PIXELS};
use crate::sha256::{Sha256, sha256};
use crate::video::{EncodedVideo, preparation_error};
use crate::{Array, Error, Result};

struct VideoTarget {
    width: usize,
    height: usize,
    tokens: usize,
    reserve_base: usize,
}

impl MediaStore {
    /// Validate the clip's projector sizing and preparation budget without decoding pixels.
    /// `prompt_ids` is the number of expanded prompt IDs retained during preparation.
    pub fn plan_encoded_video(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<usize> {
        Ok(self.encoded_video_target(clip, prompt_ids)?.tokens * clip.frame_count())
    }

    fn encoded_video_target(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<VideoTarget> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let (w, h) = clip.dimensions();
        let (tw, th, tokens) = Self::plan_target(cfg, w as usize, h as usize)?;
        let (retained, scratch) = super::preprocess::video_preparation(cfg, w as usize, h as usize, tw, th)?;
        let frames = clip.frame_count();
        let staging = (size_of::<PendingImage>() + size_of::<&Array>()) * frames;
        let base = prompt_ids.checked_mul(size_of::<u32>())
            .and_then(|n| n.checked_add(staging))
            .ok_or_else(preparation_error)?;
        let decode_base = base.checked_add(retained * (frames - 1)).ok_or_else(preparation_error)?;
        clip.check_preparation(decode_base, scratch)?;
        let reserve_base = base.checked_add(retained * frames).ok_or_else(preparation_error)?;
        self.check_video_handle_budget(clip, reserve_base)?;
        Ok(VideoTarget { width: tw, height: th, tokens, reserve_base })
    }

    /// Decode and resize all frames before reserving any handles.
    pub fn prepare_encoded_video(&self, clip: &EncodedVideo<'_>, prompt_ids: usize) -> Result<Vec<PendingImage>> {
        let cfg = self.config().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        let VideoTarget { width, height, tokens: n_tokens, reserve_base } = self.encoded_video_target(clip, prompt_ids)?;
        let mut staged = image::try_vec(clip.frame_count())?;
        let keys = match clip {
            EncodedVideo::Avi(avi) => VideoKeys::JpegSamples(avi.samples()),
            EncodedVideo::Gif(gif) => VideoKeys::animation(b"rmx-gif-anim-frame-v1\0", gif.bytes),
            EncodedVideo::Apng(apng) => VideoKeys::animation(b"rmx-apng-anim-frame-v1\0", apng.bytes),
        };
        clip.visit_frames(|i, full| {
            let (image, thumbnail) = super::preprocess::prepare_at(cfg, std::borrow::Cow::Owned(full), width, height)?;
            let key = match &keys {
                VideoKeys::JpegSamples(samples) => sha256(samples[i]),
                VideoKeys::AnimationPrefix(prefix) => {
                    let mut hash = prefix.clone();
                    hash.update_u32_le(i as u32);
                    hash.finalize()
                }
            };
            staged.push(PendingImage { key, image, thumbnail, n_tokens, handle: 0, entry: None, vision_lease: None });
            Ok(())
        })?;
        self.reserve_video_handles(&mut staged, clip, reserve_base)?;
        for frame in &mut staged {
            frame.vision_lease = self.lease_vision_request();
        }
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

enum VideoKeys<'a> {
    JpegSamples(&'a [&'a [u8]]),
    AnimationPrefix(Sha256),
}

impl VideoKeys<'_> {
    fn animation(domain: &[u8], bytes: &[u8]) -> Self {
        let mut key = Sha256::new();
        key.update(domain);
        key.update(&sha256(bytes));
        Self::AnimationPrefix(key)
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
