use super::expand_media_placeholders_checked;
use crate::mmproj::Modality;
use crate::tokenizer::Tokenizer;
use crate::video::{EncodedVideo, preparation_error};
use crate::vision::media::MediaStore;
use crate::{Error, Result};

/// Encode the raw CLI prompt within the budget left by the live AVI input.
#[doc(hidden)]
pub fn encode_encoded_video_prompt(
    clip: &EncodedVideo<'_>,
    tokenizer: &Tokenizer,
    text: &str,
    add_special_tokens: bool,
) -> Result<Vec<u32>> {
    tokenizer.encode_with_limit(
        text,
        add_special_tokens,
        clip.remaining_preparation_bytes() / size_of::<u32>(),
        preparation_error,
    )
}

/// Expand a single AVI span after checking the context and both preparation peaks.
#[doc(hidden)]
pub fn expand_encoded_video_prompt(
    store: &MediaStore,
    clip: &EncodedVideo<'_>,
    raw_tokens: Vec<u32>,
    max_seq: usize,
) -> Result<(Vec<u32>, usize, usize)> {
    let planned = store.plan_encoded_video(clip, 0)?;
    let (tokens, spans) = expand_media_placeholders_checked(
        &raw_tokens,
        Some(store.marker_ids()),
        None,
        &[(Modality::Vision, planned)],
        max_seq,
        |expanded_len| {
            let bytes = raw_tokens
                .capacity()
                .checked_add(expanded_len)
                .and_then(|n| n.checked_mul(size_of::<u32>()))
                .and_then(|n| n.checked_add(size_of::<(Modality, usize, usize)>()))
                .ok_or_else(preparation_error)?;
            clip.check_live_buffers(bytes)?;
            store.plan_encoded_video(clip, expanded_len)?;
            Ok(())
        },
    )?;
    let [(_, start, end)] = spans.as_slice() else {
        return Err(Error::Internal("expected one AVI vision span".into()));
    };
    Ok((tokens, *start, *end))
}
