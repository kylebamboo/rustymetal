//! Responses render and media preparation.
use super::super::chat::{self, EncodedChat, thinking_disabled_with_defaults};
use super::super::media::{
    self,
    tags::{MediaTags, render_error},
};
use super::super::params::{ParsedGenOpts, parse_gen_opts};
use super::super::sampling::SamplingContext;
use super::audio_history::AudioHistory;
use super::*;
use crate::grammar::{Grammar, GrammarActivation};

pub(super) struct Prepared {
    pub(super) chat_root: Json,
    pub(super) loop_guard: Option<GuardRequest>,
    pub(super) disable_think: bool,
    pub(super) opts: ParsedGenOpts,
    pub(super) enc: EncodedChat,
    pub(super) grammar: Option<(Grammar, GrammarActivation)>,
    pub(super) tools: Option<(tools::ToolFamily, Vec<tools::ToolDef>)>,
    pub(super) ext: super::super::logprobs::SampleExt,
    pub(super) images: Vec<crate::vision::media::PendingImage>,
    pub(super) audio: Vec<crate::vision::media::PendingAudio>,
}

/// Translate + parse + render: the same pipeline `/v1/chat/completions` runs.
pub(super) fn prepare(
    linked: &store::Resolved,
    audio: &AudioHistory,
    loop_depth: Option<usize>,
    sched: &SharedScheduler,
    tok: &Tokenizer,
    mut loop_guard: Option<GuardRequest>,
) -> Result<Prepared, HttpErr> {
    let effort = loop_guard.as_ref().and_then(GuardRequest::effort_for_responses);
    let chat_root = translate_request_with_effort(&linked.root, effort)?;
    if let Some(guard) = &mut loop_guard { guard.set_history(&chat_root, Wire::Responses); }
    let disable_think =
        thinking_disabled_with_defaults(&chat_root, &sched.chat_render.default_kwargs);
    let disable_think = loop_guard.as_ref().map_or(disable_think, |g| g.thinking_disabled(disable_think));
    let opts = parse_gen_opts(&chat_root, sched, SamplingContext::chat(disable_think))?;
    // `logit_bias` applies as on chat; per-token logprobs have no Responses output shape here yet.
    if chat_root.get("top_logprobs").is_some_and(|v| !v.is_null())
        || chat_root.get("logprobs").is_some_and(|v| !v.is_null())
    {
        return Err(bad(
            "\"top_logprobs\"/\"logprobs\" are not supported on /v1/responses",
        ));
    }
    let (ext, _) = super::super::logprobs::parse_sample_ext(&chat_root, true, tok.vocab_size())?;
    let mut images = sched.vision().map(|v| chat::MediaParts {
        marker: v.marker.clone(),
        files: Vec::new(),
    });
    let family = tools::ToolFamily::detect(tok, sched.is_qwen4);
    let (tool_defs, tool_choice) =
        tools::parse_tools_and_choice_sorted(&chat_root, sched.chat_render.sort_tools)
            .map_err(|e| bad(e.to_string()))?;
    let reasoning_scope = opts.lora.clone().with_loop_depth(loop_depth);
    let mut chat_root = chat_root;
    let mut enc = if !audio.is_empty() {
        let a = sched
            .audio()
            .ok_or_else(|| bad(crate::vision::media::NO_AUDIO_PROJECTOR))?;
        let img_marker = sched.vision().map(|v| v.marker.as_str());
        let tags = MediaTags::new(
            &chat_root,
            false,
            img_marker,
            &a.marker,
            sched.chat_render.has_active_jinja(),
        )?;
        let raw = chat::parse_messages_tagged(&chat_root, images.as_mut(), &tags)
            .map_err(render_error)?;
        let flattened =
            media::flatten_tagged_media(&chat_root, img_marker, &a.marker, false, &tags);
        let enc = sched
            .chat_render
            .encode_openai_media(
                tok,
                &flattened,
                &raw,
                &tool_defs,
                &tool_choice,
                family,
                disable_think,
                Some(&tags),
                &reasoning_scope,
            )
            .map_err(render_error)?;
        chat_root = media::flatten_media_with_audio(&chat_root, img_marker, Some(&a.marker));
        enc
    } else if let Some(enc) = store::encode_delta(
        linked,
        sched,
        tok,
        &chat_root,
        family,
        disable_think,
        &reasoning_scope,
    ) {
        enc
    } else {
        let raw = chat::parse_messages_media(&chat_root, images.as_mut())
            .map_err(|e| bad(e.to_string()))?;
        if let Some(m) = images.as_ref().filter(|m| !m.files.is_empty()) {
            chat_root = media::flatten_media(&chat_root, &m.marker);
        }
        sched
            .chat_render
            .encode_openai_media(
                tok,
                &chat_root,
                &raw,
                &tool_defs,
                &tool_choice,
                family,
                disable_think,
                None,
                &reasoning_scope,
            )
            .map_err(|e| bad(e.to_string()))?
    };
    let files = images.map(|m| m.files).unwrap_or_default();
    let (images, audio) = if audio.is_empty() {
        (
            media::apply_images(sched, &files, &mut enc).map_err(|e| bad(e.to_string()))?,
            Vec::new(),
        )
    } else {
        let clips = audio.clips().collect::<Vec<_>>();
        media::apply_media(sched, &files, &clips, &mut enc)?
    };
    let mut opts = opts;
    let grammar = match opts.grammar.take() {
        Some(g) => Some((g, GrammarActivation::OnAnswerStart)),
        None => tools::grammar_cache::compile(
            tok,
            &tool_defs,
            &tool_choice,
            family,
            tools::parse_parallel_tool_calls(&chat_root).unwrap_or(family.default_parallel()),
        )
        .map_err(|e| bad(e.to_string()))?,
    };
    let tools = if tool_choice == tools::ToolChoice::None || tool_defs.is_empty() {
        None
    } else {
        Some((family, tool_defs))
    };
    Ok(Prepared {
        chat_root,
        loop_guard,
        disable_think,
        opts,
        enc,
        grammar,
        tools,
        ext,
        images,
        audio,
    })
}
