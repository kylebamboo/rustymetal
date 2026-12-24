#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated vision, audio, image, and multimodal embedding suite.

#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod audio_encoder;
mod audio_mel;
mod audio_wav_safety;
mod image_decode;
mod image_webp;
mod mmproj_safety;
mod multimodal_embed;
mod pixtral_vision;
mod qwen4_vision;
mod s2_round1_fixes;
mod vision_encoder;
mod vision_glimmer;
mod vision_preprocess;
