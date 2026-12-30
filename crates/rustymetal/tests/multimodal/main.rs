#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Consolidated vision, audio, image, and multimodal embedding suite.

use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use std::sync::Mutex;

#[global_allocator]
static ALLOCATOR: metal::test_alloc::TestAllocator = metal::test_alloc::TestAllocator;

/// Process-global guard serializing all `ExecMode::Fast` GPU runs & kernel-profile captures across
/// tests in this binary (prevents concurrent `--test-threads` interference in `PROFILE_TABLE`).
pub(crate) static PROFILE_LOCK: Mutex<()> = Mutex::new(());

pub(crate) struct KernelProfileGuard;

impl KernelProfileGuard {
    pub(crate) fn on() -> Self {
        set_kernel_profile(true);
        let _ = kernel_profile();
        Self
    }

    pub(crate) fn drain(&self) -> Vec<(String, usize, f64)> {
        kernel_profile()
    }
}

impl Drop for KernelProfileGuard {
    fn drop(&mut self) {
        let _ = kernel_profile();
        set_kernel_profile(false);
    }
}

#[path = "../support/gemma4_safetensors.rs"]
pub(crate) mod gemma4_safetensors;
#[path = "../support/tmp_path.rs"]
pub(crate) mod tmp_path;

mod audio_encoder;
mod audio_fixture;
mod audio_mel;
mod audio_round1_fixes;
mod audio_wav_safety;
mod encoded_video;
mod encoded_video_gguf;
mod encoded_video_http;
mod http_audio_apis;
mod http_audio_s2;
mod http_chat_audio;
mod image_decode;
mod image_decoder_boundaries;
mod image_webp;
mod lazy_mmproj;
mod llama4_fixture;
mod llama4_vision;
mod mmproj_safety;
mod multimodal_embed;
mod multimodal_embed_wav_boundaries;
mod pixtral_vision;
mod qwen4_vision;
mod s2_round1_fixes;
mod vision_encoder;
mod vision_glimmer;
mod vision_preprocess;
mod vision_residency_boundaries;
