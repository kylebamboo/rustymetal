//! Contracted Tier T2 (`Device::Gpu == Device::Cpu`, 0-ULP) causal decoder embedding readout
//! (`Qwen3-Embedding-*` and compatible causal models) and causal binary-logit relevance reranking
//! (`Qwen3-Reranker-*` and compatible causal models).
//!
//! Specification: `docs/FP_CONTRACT_EMBED_RERANK.md`.

mod video;
pub use video::{encode_encoded_video_prompt, expand_encoded_video_prompt};

use crate::linear::sigmoid_f32;
use crate::mmproj::Modality;
use crate::nn::{KvCache, LlamaModel};
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Dtype, Error, Result};

/// Default Qwen3-Reranker task instruction when omitted by the caller.
pub const DEFAULT_RERANK_INSTRUCTION: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Floor under the L2 norm (`torch.nn.functional.normalize`'s default `eps`): an all-zero vector
/// normalises to exact `+0.0` rather than `NaN` (`0 / 0`).
pub const L2_NORM_EPS: f32 = 1e-12;

/// The one L2 normalisation of every embedding path (causal, BERT and the other encoders),
/// along the last axis in `F32`: `x / max(sqrt(tree_sum(x^2)), 1e-12)`, the HF reference
/// `torch.nn.functional.normalize(x, p=2, dim=-1)` (`docs/FP_CONTRACT_EMBED_RERANK.md` §3).
/// The same vector gives the same bits on every path and on both devices.
pub fn l2_normalize_f32(x: &Array) -> Result<Array> {
    let x32 = x.try_astype(Dtype::F32)?;
    let sq = x32.try_binary(&x32, BinaryOp::Mul)?.try_sum_axes(&[-1], true)?;
    let denom = sq.try_sqrt()?.try_maximum(&Array::scalar(L2_NORM_EPS, x.device())?)?;
    x32.try_binary(&denom, BinaryOp::Div)
}

/// Token-axis pooling mode for causal embeddings (`docs/FP_CONTRACT_EMBED_RERANK.md` §2).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum EmbedPooling {
    /// Last token's post-norm hidden state `H_32[T - 1, :]` (default for `Qwen3-Embedding` & causal LLMs).
    #[default]
    Last,
    /// Fixed-tree arithmetic mean across tokens `mean_{t=0..T-1}(H_32[t, :])`.
    Mean,
}

impl EmbedPooling {
    pub fn parse(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("last") || s.eq_ignore_ascii_case("eos") {
            Ok(Self::Last)
        } else if s.eq_ignore_ascii_case("mean") {
            Ok(Self::Mean)
        } else {
            Err(Error::InvalidArgument(format!(
                "unsupported pooling_type {s:?} (expected \"last\" or \"mean\")"
            )))
        }
    }
}

/// Options for [`embed_tokens`].
#[derive(Copy, Clone, Debug)]
pub struct EmbedOptions {
    pub pooling: EmbedPooling,
    /// Optional Matryoshka output width `1 <= dimensions <= hidden_size`, sliced **before** L2 normalisation.
    pub dimensions: Option<usize>,
    /// Apply `f32` fixed-tree L2 normalisation (`true` by default).
    pub normalize: bool,
}

impl Default for EmbedOptions {
    fn default() -> Self {
        Self {
            pooling: EmbedPooling::Last,
            dimensions: None,
            normalize: true,
        }
    }
}

/// Apply optional Matryoshka `0..dimensions` truncation and optional `f32` L2 normalisation
/// [`l2_normalize_f32`] to a 1-D `F32 [D]` pooled vector (`docs/FP_CONTRACT_EMBED_RERANK.md` §3).
pub fn postprocess_embedding_1d(pooled_f32: &Array, opts: EmbedOptions) -> Result<Array> {
    if pooled_f32.ndim() != 1 || pooled_f32.dtype() != Dtype::F32 {
        return Err(Error::InvalidArgument(format!(
            "postprocess_embedding_1d expects F32 [D], got {:?} {:?}",
            pooled_f32.dtype(),
            pooled_f32.shape()
        )));
    }
    let d = pooled_f32.shape()[0];
    let v = match opts.dimensions {
        None => pooled_f32.clone(),
        Some(0) => {
            return Err(Error::InvalidArgument(
                "\"dimensions\" must be >= 1".into(),
            ));
        }
        Some(d_out) if d_out > d => {
            return Err(Error::InvalidArgument(format!(
                "\"dimensions\" ({d_out}) exceeds model hidden_size ({d})"
            )));
        }
        Some(d_out) if d_out == d => pooled_f32.clone(),
        Some(d_out) => pooled_f32.try_slice(0, 0, d_out)?,
    };
    if opts.normalize { l2_normalize_f32(&v) } else { Ok(v) }
}

/// Compute one `f32` embedding vector (`len == opts.dimensions.unwrap_or(hidden_size)`) for a
/// non-empty `tokens` sequence (`docs/FP_CONTRACT_EMBED_RERANK.md` §§1–3).
pub fn embed_tokens(model: &LlamaModel, tokens: &[u32], opts: EmbedOptions) -> Result<Vec<f32>> {
    if tokens.is_empty() {
        return Err(Error::InvalidArgument(
            "embedding input encoded to 0 tokens".into(),
        ));
    }
    let d = model.config.hidden_size;
    if let Some(d_out) = opts.dimensions
        && (d_out == 0 || d_out > d)
    {
        return Err(Error::InvalidArgument(format!(
            "\"dimensions\" ({d_out}) must be in 1..={d}"
        )));
    }
    let t = tokens.len();
    if let Some(max_pos) = model.max_position_embeddings
        && t > max_pos
    {
        return Err(Error::InvalidArgument(format!(
            "multimodal sequence length {t} exceeds max_position_embeddings {max_pos}"
        )));
    }
    let raw = model.hidden_states(tokens)?; // [T, D]
    readout_causal_embedding(model, &raw, t, opts)
}

/// One multimodal embedding span bounded by trained delimiter tokens (`vis_start`/`vis_end` or
/// `aud_start`/`aud_end`).
///
/// `start` is the index of the opening delimiter token and `end` is the index of the closing
/// delimiter token in `tokens`. Both delimiter rows are retained from the text embedding table;
/// only the interior rows `(start + 1)..end` (`len == end - start - 1`) are replaced by `embeds`.
pub struct MediaSpan<'a> {
    pub modality: Modality,
    pub start: usize,
    pub end: usize,
    pub embeds: &'a Array,
}

/// Configured media delimiter token IDs checked for pairwise distinctness at attach time.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct DelimiterIds {
    pub vis_start: Option<u32>,
    pub vis_end: Option<u32>,
    pub aud_start: Option<u32>,
    pub aud_end: Option<u32>,
}

impl DelimiterIds {
    /// Fail closed if any two configured delimiter IDs collide.
    pub fn validate_distinct(&self) -> Result<()> {
        let mut seen = Vec::with_capacity(4);
        for (name, id) in [
            ("vis_start", self.vis_start),
            ("vis_end", self.vis_end),
            ("aud_start", self.aud_start),
            ("aud_end", self.aud_end),
        ] {
            if let Some(tok) = id {
                if let Some((prev, _)) = seen.iter().find(|&&(_, v)| v == tok) {
                    return Err(Error::InvalidArgument(format!(
                        "embed: delimiter token IDs {prev} and {name} collide ({tok})"
                    )));
                }
                seen.push((name, tok));
            }
        }
        Ok(())
    }
}

/// Verify that `tokens` holds exact `want` occurrences of `placeholder_id` for `modality`.
pub fn validate_placeholder_count(
    tokens: &[u32],
    placeholder_id: u32,
    want: usize,
    modality: Modality,
) -> Result<()> {
    let got = tokens.iter().filter(|&&id| id == placeholder_id).count();
    if got != want {
        let m = modality.as_str();
        return Err(Error::InvalidArgument(format!(
            "prompt holds {got} {m} placeholder tokens for {want} {m} inputs"
        )));
    }
    Ok(())
}

/// Expanded multimodal token sequence plus `(start, end)` delimiter indices for each media span.
pub type ExpandedPrompt = (Vec<u32>, Vec<(usize, usize)>);
/// Expanded multimodal token sequence plus `(modality, start, end)` delimiter indices for each span.
pub type ExpandedMediaPrompt = (Vec<u32>, Vec<(Modality, usize, usize)>);

/// Expand single vision and/or audio placeholder tokens in `raw_tokens` into `planned` interior
/// placeholder runs (`(modality, n)`), validating placeholder counts, delimiter framing, distinct
/// delimiter IDs, and post-splice `expanded_len <= max_seq` BEFORE any pixel/PCM decode.
pub fn expand_media_placeholders(
    raw_tokens: &[u32],
    vis_markers: Option<(Option<u32>, u32, Option<u32>)>,
    aud_markers: Option<(Option<u32>, u32, Option<u32>)>,
    planned: &[(Modality, usize)],
    max_seq: usize,
) -> Result<ExpandedMediaPrompt> {
    expand_media_placeholders_checked(raw_tokens, vis_markers, aud_markers, planned, max_seq, |_| Ok(()))
}

fn expand_media_placeholders_checked(
    raw_tokens: &[u32],
    vis_markers: Option<(Option<u32>, u32, Option<u32>)>,
    aud_markers: Option<(Option<u32>, u32, Option<u32>)>,
    planned: &[(Modality, usize)],
    max_seq: usize,
    check: impl FnOnce(usize) -> Result<()>,
) -> Result<ExpandedMediaPrompt> {
    let want_vis = planned.iter().filter(|(m, _)| *m == Modality::Vision).count();
    let want_aud = planned.iter().filter(|(m, _)| *m == Modality::Audio).count();
    if let Some((_, vpad, _)) = vis_markers {
        validate_placeholder_count(raw_tokens, vpad, want_vis, Modality::Vision)?;
    } else if want_vis > 0 {
        return Err(Error::Unsupported("multimodal embedding splicing requires vision delimiter tokens".into()));
    }
    if let Some((_, apad, _)) = aud_markers {
        validate_placeholder_count(raw_tokens, apad, want_aud, Modality::Audio)?;
    } else if want_aud > 0 {
        return Err(Error::Unsupported("multimodal embedding splicing requires audio delimiter tokens".into()));
    }
    if planned.is_empty() {
        if raw_tokens.len() > max_seq {
            return Err(Error::InvalidArgument(format!("multimodal sequence length {} exceeds max_position_embeddings {max_seq}", raw_tokens.len())));
        }
        return Ok((raw_tokens.to_vec(), Vec::new()));
    }
    let vis_d = if want_vis > 0 {
        let Some((Some(b), p, Some(e))) = vis_markers else {
            return Err(Error::Unsupported("multimodal embedding splicing requires opening and closing vision delimiter tokens".into()));
        };
        Some((b, p, e))
    } else { None };
    let aud_d = if want_aud > 0 {
        let Some((Some(b), p, Some(e))) = aud_markers else {
            return Err(Error::Unsupported("multimodal embedding splicing requires opening and closing audio delimiter tokens".into()));
        };
        Some((b, p, e))
    } else { None };
    DelimiterIds {
        vis_start: vis_d.map(|x| x.0), vis_end: vis_d.map(|x| x.2),
        aud_start: aud_d.map(|x| x.0), aud_end: aud_d.map(|x| x.2),
    }.validate_distinct()?;
    let mut media_total = 0usize;
    for &(m, n) in planned {
        if n == 0 { return Err(Error::InvalidArgument(format!("{} input produced 0 media tokens", m.as_str()))); }
        media_total = media_total.checked_add(n).ok_or_else(|| Error::InvalidArgument("multimodal token count overflow".into()))?;
    }
    let expanded_len = raw_tokens.len().saturating_sub(planned.len()).checked_add(media_total)
        .ok_or_else(|| Error::InvalidArgument("multimodal token count overflow".into()))?;
    if expanded_len > max_seq {
        return Err(Error::InvalidArgument(format!("multimodal sequence length {expanded_len} exceeds max_position_embeddings {max_seq}")));
    }
    check(expanded_len)?;
    let mut out = crate::image::try_vec(expanded_len)?;
    let mut spans = crate::image::try_vec(planned.len())?;
    let mut idx = 0;
    for (i, &tok) in raw_tokens.iter().enumerate() {
        let matched = vis_d.filter(|d| tok == d.1).map(|d| (Modality::Vision, d))
            .or_else(|| aud_d.filter(|d| tok == d.1).map(|d| (Modality::Audio, d)));
        if let Some((m, (beg_id, pad_id, end_id))) = matched {
            if i == 0 || raw_tokens[i - 1] != beg_id || i + 1 >= raw_tokens.len() || raw_tokens[i + 1] != end_id {
                return Err(Error::InvalidArgument(format!("embed: {} placeholder token must be framed by opening and closing {} delimiters", m.as_str(), m.as_str())));
            }
            let (pm, n) = planned.get(idx).copied().ok_or_else(|| Error::InvalidArgument("embed: media placeholder order mismatch".into()))?;
            if pm != m { return Err(Error::InvalidArgument("embed: media placeholder modality order mismatch".into())); }
            idx += 1;
            let start = out.len() - 1;
            out.extend(std::iter::repeat_n(pad_id, n));
            spans.push((m, start, out.len()));
        } else {
            out.push(tok);
        }
    }
    Ok((out, spans))
}

/// Expand each single vision placeholder token in `raw_tokens` (`beg_id`, `pad_id`, `end_id`)
/// into `n` interior placeholder tokens (`planned_counts[i]`), validating placeholder count,
/// opening/closing delimiter framing, and post-splice `expanded_len <= max_seq` BEFORE any
/// pixel decode or embedding allocation.
pub fn expand_vision_placeholders(
    raw_tokens: &[u32],
    markers: (Option<u32>, u32, Option<u32>),
    planned_counts: &[usize],
    max_seq: usize,
) -> Result<ExpandedPrompt> {
    let planned: Vec<(Modality, usize)> = planned_counts.iter().map(|&n| (Modality::Vision, n)).collect();
    let (toks, spans) = expand_media_placeholders(raw_tokens, Some(markers), None, &planned, max_seq)?;
    Ok((toks, spans.into_iter().map(|(_, s, e)| (s, e)).collect()))
}

/// Concatenate per-frame projector outputs `[n_i, D]` along axis 0 into one span tensor
/// (`frames.len() == 1` clones zero-copy so 1-frame video is 0-ULP bit-identical to single image).
pub fn concat_frame_embeds(frames: &[&Array]) -> Result<Array> {
    match frames {
        [] => Err(Error::InvalidArgument("video input must contain at least 1 frame".into())),
        [only] => Ok((*only).clone()),
        many => Array::try_concatenate(many, 0),
    }
}

/// Splice projector rows into the interior `(start + 1)..end` of each [`MediaSpan`] while retaining
/// the trained opening (`start`) and closing (`end`) delimiter rows from `base` (`[T, D]`).
///
/// Validates sorted, disjoint, in-bounds spans and exact `end - start - 1 == projector_rows`,
/// applies a single RNE cast of each projector array to `base.dtype()`, and concatenates via
/// `Prim::Concat`. When `spans` is empty, returns `base.clone()` (0-ULP text-only identity).
pub fn splice_inputs_embeds(base: &Array, spans: &[MediaSpan<'_>]) -> Result<Array> {
    if base.ndim() != 2 {
        return Err(Error::InvalidArgument(format!(
            "splice_inputs_embeds expects 2-D [T, D] base, got {:?}",
            base.shape()
        )));
    }
    if spans.is_empty() {
        return Ok(base.clone());
    }
    let (seq_len, d) = (base.shape()[0], base.shape()[1]);
    let dt = base.dtype();
    let mut parts: Vec<Array> = Vec::with_capacity(spans.len() * 2 + 1);
    let mut prev_pos: usize = 0;
    let mut prev_end: Option<usize> = None;

    for span in spans {
        let mod_s = span.modality.as_str();
        if let Some(pe) = prev_end
            && span.start <= pe
        {
            return Err(Error::InvalidArgument(format!(
                "embed: {mod_s} spans overlap or are out of order"
            )));
        }
        if span.end >= seq_len || span.start >= span.end {
            return Err(Error::InvalidArgument(format!(
                "embed: {mod_s} span [{},{}) out of bounds for sequence length {seq_len}",
                span.start, span.end
            )));
        }
        if span.embeds.ndim() != 2 || span.embeds.shape()[1] != d {
            return Err(Error::InvalidArgument(format!(
                "embed: {mod_s} projector shape {:?} does not match model hidden_size {d}",
                span.embeds.shape()
            )));
        }
        let n = span.embeds.shape()[0];
        let interior_start = span.start + 1;
        let interior_len = span.end - interior_start;
        if interior_len != n {
            return Err(Error::InvalidArgument(format!(
                "embed: {mod_s} span [{interior_start},{}) length {interior_len} != projector rows {n}",
                span.end
            )));
        }
        // Retain text rows up through `span.start` (inclusive: preserves opening delimiter row).
        if interior_start > prev_pos {
            parts.push(base.try_slice(0, prev_pos, interior_start)?);
        }
        if n > 0 {
            parts.push(if span.embeds.dtype() == dt {
                span.embeds.clone()
            } else {
                span.embeds.try_astype(dt)?
            });
        }
        // Resume at `span.end` (inclusive: preserves closing delimiter row).
        prev_pos = span.end;
        prev_end = Some(span.end);
    }
    if prev_pos < seq_len {
        parts.push(base.try_slice(0, prev_pos, seq_len)?);
    }
    let refs: Vec<&Array> = parts.iter().collect();
    if refs.len() == 1 {
        Ok(parts.swap_remove(0))
    } else {
        Array::try_concatenate(&refs, 0)
    }
}

/// Verify that `model` supports causal `hidden_from_embeds` splicing before running any vision
/// projector work (`qwen4`/`gemma4`/non-standard decoder stacks fail closed).
pub fn check_causal_embed_inputs_supported(model: &LlamaModel) -> Result<()> {
    check_causal_embed_arch(model.arch_id())
}

/// Check whether a causal checkpoint architecture admits multimodal embedding splices.
pub fn check_causal_embed_arch(arch: crate::nn::ArchId) -> Result<()> {
    if !arch.base_caps().depth.supports_hidden_from_embeds {
        return Err(Error::Unsupported(
            "hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1".into(),
        ));
    }
    Ok(())
}

/// Resolve the required positive finite `max_position_embeddings` bound for causal multimodal
/// embedding planning. Fails closed when metadata is absent (`None`) or zero (`Some(0)`)
/// strictly before media file reads, decode, or forward allocation.
pub fn require_causal_multimodal_max_pos(max_position_embeddings: Option<usize>) -> Result<usize> {
    match max_position_embeddings {
        Some(n) if n > 0 => Ok(n),
        _ => Err(Error::InvalidArgument(
            "multimodal causal embedding requires positive max_position_embeddings metadata".into(),
        )),
    }
}

/// Compute one causal `f32` embedding from `tokens` plus zero or more interior [`MediaSpan`]
/// projector splices (zero KV cache, 1D sequential RoPE `0..expanded_seq_len`, post-splice
/// pooling -> Matryoshka -> `l2_normalize_f32`).
pub fn embed_inputs_embeds(
    model: &LlamaModel,
    tokens: &[u32],
    spans: &[MediaSpan<'_>],
    opts: EmbedOptions,
) -> Result<Vec<f32>> {
    check_causal_embed_inputs_supported(model)?;
    if tokens.is_empty() {
        return Err(Error::InvalidArgument(
            "embedding input encoded to 0 tokens".into(),
        ));
    }
    let d = model.config.hidden_size;
    if let Some(d_out) = opts.dimensions
        && (d_out == 0 || d_out > d)
    {
        return Err(Error::InvalidArgument(format!(
            "\"dimensions\" ({d_out}) must be in 1..={d}"
        )));
    }
    let t = tokens.len();
    let max_pos = match model.max_position_embeddings {
        Some(0) => 0,
        other => require_causal_multimodal_max_pos(other)?,
    };
    if max_pos == 0 || t > max_pos {
        return Err(Error::InvalidArgument(format!(
            "multimodal sequence length {t} exceeds max_position_embeddings {max_pos}"
        )));
    }
    let base = model.embed.forward(tokens, model.device)?.try_reshape(&[t, d])?;
    let spliced = splice_inputs_embeds(&base, spans)?;
    let raw = model.hidden_from_embeds(&spliced)?;
    readout_causal_embedding(model, &raw, t, opts)
}

fn readout_causal_embedding(
    model: &LlamaModel,
    raw: &Array,
    t: usize,
    opts: EmbedOptions,
) -> Result<Vec<f32>> {
    let d = model.config.hidden_size;
    let pooled = match opts.pooling {
        EmbedPooling::Last => {
            let last_raw = raw.try_slice(0, t - 1, t)?;
            let last_norm = model.norm_hidden_for_logits(&last_raw)?;
            last_norm.try_astype(Dtype::F32)?.try_reshape(&[d])?
        }
        EmbedPooling::Mean => {
            let all_norm = model.norm_hidden_for_logits(raw)?.try_astype(Dtype::F32)?;
            all_norm.try_mean(0)?
        }
    };
    let out = postprocess_embedding_1d(&pooled, opts)?;
    let vec = out.to_vec()?;
    if vec.iter().any(|x| !x.is_finite()) {
        return Err(Error::Internal(
            "embedding readout produced non-finite values".into(),
        ));
    }
    Ok(vec)
}

/// Encode `f32` embedding elements into standard RFC 4648 Base64 over little-endian IEEE-754 bytes
/// (`encoding_format: "base64"` in OpenAI `/v1/embeddings`).
pub fn encode_f32_le_base64(vals: &[f32]) -> String {
    const LUT: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push(LUT[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = bytes.len() - i;
    if rem == 1 {
        let n = (bytes[i] as u32) << 16;
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
        out.push(LUT[((n >> 18) & 63) as usize] as char);
        out.push(LUT[((n >> 12) & 63) as usize] as char);
        out.push(LUT[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

/// Resolve `(yes_token_id, no_token_id)` from `tok` for causal binary reranking
/// (`docs/FP_CONTRACT_EMBED_RERANK.md` §5).
pub fn resolve_yes_no_tokens(tok: &Tokenizer) -> Result<(u32, u32)> {
    for (y, n) in [("yes", "no"), ("Yes", "No"), (" yes", " no"), (" Yes", " No")] {
        if let (Some(yid), Some(nid)) = (tok.token_to_id(y), tok.token_to_id(n))
            && yid != nid
        {
            return Ok((yid, nid));
        }
    }
    // Fallback: single-token `encode(..., false)` for `"yes"` / `"no"`.
    if let (Ok(yv), Ok(nv)) = (tok.encode("yes", false), tok.encode("no", false))
        && yv.len() == 1
        && nv.len() == 1
        && yv[0] != nv[0]
    {
        return Ok((yv[0], nv[0]));
    }
    Err(Error::Unsupported(
        "tokenizer lacks distinct single-token \"yes\" and \"no\" IDs required for causal /v1/rerank".into(),
    ))
}

/// Encode `(shared_prefix_tokens, per_doc_suffix_tokens)` for `Qwen3-Reranker` / causal reranking
/// (`docs/FP_CONTRACT_EMBED_RERANK.md` §5.1).
pub fn encode_rerank_prompts(
    tok: &Tokenizer,
    query: &str,
    documents: &[String],
    instruction: Option<&str>,
) -> Result<(Vec<u32>, Vec<Vec<u32>>)> {
    if documents.is_empty() {
        return Err(Error::InvalidArgument(
            "\"documents\" array must not be empty".into(),
        ));
    }
    let instr = instruction
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_RERANK_INSTRUCTION);
    let is_chatml = tok.token_to_id("<|im_start|>").is_some() && tok.token_to_id("<|im_end|>").is_some();
    let has_think = tok.token_to_id("<think>").is_some() && tok.token_to_id("</think>").is_some();

    let encode_plain = |s: &str| -> Result<Vec<u32>> {
        if s.is_empty() {
            return Ok(Vec::new());
        }
        match tok.encode_with(s, false, false) {
            Ok(v) => Ok(v),
            Err(Error::Unsupported(_)) => tok.encode(s, false),
            Err(e) => Err(e),
        }
    };

    let mut prefix = Vec::new();
    if is_chatml {
        prefix.extend(tok.encode_with(
            "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n<|im_start|>user\n",
            false,
            true,
        )?);
        let user_head = format!("<Instruct>: {instr}\n<Query>: {query}\n<Document>: ");
        prefix.extend(encode_plain(&user_head)?);
    } else {
        if let Some(bos) = tok.adds_bos() {
            prefix.push(bos);
        }
        let head = format!(
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. Answer only \"yes\" or \"no\".\n<Instruct>: {instr}\n<Query>: {query}\n<Document>: "
        );
        prefix.extend(encode_plain(&head)?);
    }
    if prefix.is_empty() {
        return Err(Error::InvalidArgument("rerank prefix encoded to 0 tokens".into()));
    }

    let tail_tags = if is_chatml {
        if has_think {
            tok.encode_with("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", false, true)?
        } else {
            tok.encode_with("<|im_end|>\n<|im_start|>assistant\n", false, true)?
        }
    } else {
        encode_plain("\nAnswer: ")?
    };

    let mut suffixes = Vec::with_capacity(documents.len());
    for doc in documents {
        let mut suf = encode_plain(doc)?;
        suf.extend_from_slice(&tail_tags);
        if suf.is_empty() {
            return Err(Error::InvalidArgument(
                "rerank document suffix encoded to 0 tokens".into(),
            ));
        }
        suffixes.push(suf);
    }
    Ok((prefix, suffixes))
}

/// Binary `"yes"` vs `"no"` relevance score `sigmoid_f32(sub(f32(logits[yes_id]), f32(logits[no_id])))`
/// from final-position logits `[1, V]` or `[V]` (`docs/FP_CONTRACT_EMBED_RERANK.md` §5.2).
pub fn score_yes_no_logits(logits: &Array, yes_id: u32, no_id: u32) -> Result<f32> {
    let vocab = *logits
        .shape()
        .last()
        .ok_or_else(|| Error::InvalidArgument("logits must be at least 1-D".into()))?;
    let (yi, ni) = (yes_id as usize, no_id as usize);
    if yi >= vocab || ni >= vocab {
        return Err(Error::InvalidArgument(format!(
            "yes/no token IDs ({yi}, {ni}) exceed model vocab_size ({vocab})"
        )));
    }
    let flat = logits.try_reshape(&[vocab])?.try_astype(Dtype::F32)?;
    let l_yes = flat.try_slice(0, yi, yi + 1)?;
    let l_no = flat.try_slice(0, ni, ni + 1)?;
    let margin = l_yes.try_binary(&l_no, BinaryOp::Sub)?;
    let prob = sigmoid_f32(&margin)?;
    let s = prob.to_vec()?[0];
    if !s.is_finite() {
        return Err(Error::Internal(
            "rerank score produced a non-finite probability".into(),
        ));
    }
    Ok(s)
}

/// Flushed `f32` descending sort key (`-0.0 == +0.0`, ties broken by ascending `index`).
pub fn sort_rerank_scores(scores: &[f32], top_n: usize) -> Vec<(usize, f32)> {
    let flush = |x: f32| -> f32 {
        let b = x.to_bits();
        let exp = (b >> 23) & 0xff;
        if exp == 0 { 0.0 } else { x }
    };
    let mut items: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    items.sort_by(|&(ia, sa), &(ib, sb)| {
        let (fa, fb) = (flush(sa), flush(sb));
        fb.total_cmp(&fa).then_with(|| ia.cmp(&ib))
    });
    items.truncate(top_n.min(items.len()));
    items
}

/// Score and rank `documents` against `query`, reusing a single evaluated `KvCache` prefix across
/// all `N` documents (`O(1)` `truncate_stateless` on pure-attention models or `restore_prefix` on
/// recurrent/hybrid models; `docs/FP_CONTRACT_EMBED_RERANK.md` §5).
/// Returns `(ranked_index_and_score, total_prompt_tokens)`.
pub fn rerank_documents(
    model: &LlamaModel,
    tok: &Tokenizer,
    cache: &mut KvCache,
    query: &str,
    documents: &[String],
    instruction: Option<&str>,
    top_n: Option<usize>,
) -> Result<(Vec<(usize, f32)>, usize)> {
    let (yes_id, no_id) = resolve_yes_no_tokens(tok)?;
    let (prefix, suffixes) = encode_rerank_prompts(tok, query, documents, instruction)?;
    let k_out = top_n.unwrap_or(documents.len());
    if k_out == 0 {
        return Err(Error::InvalidArgument("\"top_n\" must be >= 1".into()));
    }

    let kv_cfg = *cache.config();
    let can_reuse_pfx = kv_cfg.window.is_none()
        && !matches!(model.config.rope_scaling, crate::rope::Scaling::Dynamic { .. });
    let pfx_len = prefix.len();
    let mut raw_scores = Vec::with_capacity(suffixes.len());
    let mut total_tokens = pfx_len;

    if !can_reuse_pfx {
        for (i, suf) in suffixes.iter().enumerate() {
            if i > 0 {
                total_tokens = total_tokens.saturating_add(suf.len());
            } else {
                total_tokens = pfx_len.saturating_add(suf.len());
            }
            let mut full = Vec::with_capacity(pfx_len + suf.len());
            full.extend_from_slice(&prefix);
            full.extend_from_slice(suf);
            *cache = model.new_cache_with(kv_cfg)?;
            let logits = model.forward(&full, cache, true)?;
            cache.eval_arrays(&[&logits])?;
            raw_scores.push(score_yes_no_logits(&logits, yes_id, no_id)?);
        }
        return Ok((sort_rerank_scores(&raw_scores, k_out), total_tokens));
    }

    *cache = model.new_cache_with(kv_cfg)?;
    let _ = model.forward(&prefix, cache, true)?;
    cache.eval_arrays(&[])?;
    let pfx_snap = if cache.has_recurrent_state() {
        Some(cache.snapshot_prefix()?)
    } else {
        None
    };

    for (i, suf) in suffixes.iter().enumerate() {
        if i > 0 {
            if let Some(snap) = &pfx_snap {
                cache.restore_prefix(snap)?;
            } else {
                cache.truncate_stateless(pfx_len)?;
            }
        }
        total_tokens = total_tokens.saturating_add(suf.len());
        let logits = model.forward(suf, cache, true)?;
        cache.eval_arrays(&[&logits])?;
        raw_scores.push(score_yes_no_logits(&logits, yes_id, no_id)?);
    }
    Ok((sort_rerank_scores(&raw_scores, k_out), total_tokens))
}
