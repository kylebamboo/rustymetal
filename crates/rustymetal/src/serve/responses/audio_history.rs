//! Request-owned WAV leases and positional bindings for sanitized Responses transcripts.

use super::super::audio_parts::{self, ActiveWav, WavPayload};
use super::store::{self, Resolved, ResponseEntry, ResponseStore};
use super::{HttpErr, bad};
use crate::json::Json;
use std::sync::Arc;

pub(super) const HISTORY_LIMIT: usize = 16 * 1024 * 1024;
pub(super) const RESPONSE_ID_LEN: usize = "resp_".len() + 32;

pub(super) fn history_too_large() -> HttpErr {
    bad("audio response history exceeds 16777216 bytes")
}

#[derive(Clone)]
struct Binding {
    item: usize,
    part: usize,
    wav: Arc<Vec<u8>>,
}

#[derive(Clone, Default)]
pub(super) struct AudioHistory(Vec<Binding>);

impl AudioHistory {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub(super) fn clips(&self) -> impl Iterator<Item = &[u8]> {
        self.0.iter().map(|b| b.wav.as_slice())
    }

    fn restore_render_slots(&self, root: &mut Json) -> Result<(), HttpErr> {
        for binding in &self.0 {
            let slot = field_mut(root, "input")
                .and_then(|input| array_item_mut(input, binding.item))
                .and_then(|item| {
                    let key = parts_key(item)?;
                    field_mut(item, key)
                })
                .and_then(|parts| array_item_mut(parts, binding.part));
            let Some(Json::Object(fields)) = slot else {
                return Err(bad("audio placeholders do not match rendered clip order"));
            };
            fields.push(("type".into(), super::jstr("input_audio")));
        }
        Ok(())
    }
}

fn field_mut<'a>(value: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    let Json::Object(fields) = value else {
        return None;
    };
    fields.iter_mut().find_map(|(k, v)| (k == key).then_some(v))
}

fn array_item_mut(value: &mut Json, index: usize) -> Option<&mut Json> {
    let Json::Array(items) = value else {
        return None;
    };
    items.get_mut(index)
}

fn input_items(root: &Json) -> &[Json] {
    root.get("input").and_then(Json::as_array).unwrap_or(&[])
}

fn parts_key(item: &Json) -> Option<&'static str> {
    match item.get("type").and_then(Json::as_str).unwrap_or("message") {
        "message" => Some("content"),
        "function_call_output" => Some("output"),
        _ => None,
    }
}

fn item_parts(item: &Json) -> &[Json] {
    parts_key(item)
        .and_then(|key| item.get(key))
        .and_then(Json::as_array)
        .unwrap_or(&[])
}

fn positions(items: &[Json]) -> impl Iterator<Item = (usize, usize, &Json)> {
    items.iter().enumerate().flat_map(|(i, item)| {
        item_parts(item).iter().enumerate()
            .filter_map(move |(p, part)| audio_parts::is_audio_part(part).then_some((i, p, part)))
    })
}

fn sanitized_leaf(leaf: &Json) -> impl Iterator<Item = (&str, &Json)> {
    leaf.get("cache_control")
        .filter(|cc| !cc.is_null())
        .map(|cc| ("cache_control", cc))
        .into_iter()
}

fn sanitize(items: &[Json]) -> Vec<Json> {
    items
        .iter()
        .map(|item| {
            let (Json::Object(fields), Some(parts_key)) = (item, parts_key(item)) else {
                return item.clone();
            };
            Json::Object(
                fields
                    .iter()
                    .map(|(key, value)| {
                        let value = match value {
                            Json::Array(parts) if key == parts_key => Json::Array(
                                parts
                                    .iter()
                                    .map(|part| {
                                        if audio_parts::is_audio_part(part) {
                                            super::obj(
                                                sanitized_leaf(part)
                                                    .map(|(k, v)| (k, v.clone()))
                                                    .collect(),
                                            )
                                        } else {
                                            part.clone()
                                        }
                                    })
                                    .collect(),
                            ),
                            _ => value.clone(),
                        };
                        (key.clone(), value)
                    })
                    .collect(),
            )
        })
        .collect()
}

/// Heap bytes of the owned value, with a length estimate for a freshly cloned value.
fn json_bytes(value: &Json, owned: bool) -> Option<usize> {
    match value {
        Json::String(s) => Some(if owned { s.capacity() } else { s.len() }),
        // JSON Number is a private string newtype. Parser and clone allocate its source text.
        Json::Number(n) => Some(n.as_str().len()),
        Json::Array(parts) => {
            let slots = if owned { parts.capacity() } else { parts.len() };
            parts
                .iter()
                .try_fold(slots.checked_mul(size_of::<Json>())?, |n, part| {
                    n.checked_add(json_bytes(part, owned)?)
                })
        }
        Json::Object(fields) => {
            let slots = if owned {
                fields.capacity()
            } else {
                fields.len()
            };
            fields.iter().try_fold(
                slots.checked_mul(size_of::<(String, Json)>())?,
                |n, (k, v)| {
                    n.checked_add(if owned { k.capacity() } else { k.len() })?
                        .checked_add(json_bytes(v, owned)?)
                },
            )
        }
        _ => Some(0),
    }
}

pub(super) fn cloned_items_bytes(items: &[Json]) -> Option<usize> {
    items
        .iter()
        .try_fold(items.len().checked_mul(size_of::<Json>())?, |n, item| {
            n.checked_add(json_bytes(item, false)?)
        })
}

fn sanitized_input_bytes(root: &Json) -> Option<usize> {
    if let Some(s) = root.get("input").and_then(Json::as_str) {
        return (size_of::<Json>()
            + 3 * size_of::<(String, Json)>()
            + "typemessageroleusercontent".len())
        .checked_add(s.len());
    }
    let items = input_items(root);
    items
        .iter()
        .try_fold(items.len().checked_mul(size_of::<Json>())?, |n, item| {
            let (Json::Object(fields), Some(parts_key)) = (item, parts_key(item)) else {
                return n.checked_add(json_bytes(item, false)?);
            };
            fields.iter().try_fold(
                n.checked_add(fields.len().checked_mul(size_of::<(String, Json)>())?)?,
                |n, (key, value)| {
                    let n = n.checked_add(key.len())?;
                    let Json::Array(parts) = value else {
                        return n.checked_add(json_bytes(value, false)?);
                    };
                    if key != parts_key {
                        return n.checked_add(json_bytes(value, false)?);
                    }
                    parts.iter().try_fold(
                        n.checked_add(parts.len().checked_mul(size_of::<Json>())?)?,
                        |n, part| {
                            if audio_parts::is_audio_part(part) {
                                sanitized_leaf(part).try_fold(n, |n, (k, v)| {
                                    n.checked_add(size_of::<(String, Json)>())?
                                        .checked_add(k.len())?
                                        .checked_add(json_bytes(v, false)?)
                                })
                            } else {
                                n.checked_add(json_bytes(part, false)?)
                            }
                        },
                    )
                },
            )
        })
}

const CLIP_OWNER_BYTES: usize = size_of::<Vec<u8>>() + 2 * size_of::<usize>();
const ENTRY_OWNER_BYTES: usize = size_of::<ResponseEntry>()
    + 2 * size_of::<usize>()
    + size_of::<(String, Arc<ResponseEntry>, usize)>();

fn charge(items: usize, bindings: usize, wav: usize, id: usize) -> Option<usize> {
    let bytes = ENTRY_OWNER_BYTES
        .checked_add(id)?
        .checked_add(items)?
        .checked_add(bindings.checked_mul(size_of::<Binding>())?)?
        .checked_add(wav)?;
    (bytes <= HISTORY_LIMIT).then_some(bytes)
}

pub(super) fn history_charge(items: &Vec<Json>, audio: &AudioHistory, id: usize) -> Option<usize> {
    let transcript = items.iter().try_fold(
        items.capacity().checked_mul(size_of::<Json>())?,
        |n, item| n.checked_add(json_bytes(item, true)?),
    )?;
    let wavs = audio.0.iter().try_fold(0_usize, |n, binding| {
        n.checked_add(CLIP_OWNER_BYTES)?
            .checked_add(binding.wav.capacity())
    })?;
    charge(transcript, audio.0.capacity(), wavs, id)
}

pub(super) struct RequestAudio {
    pub(super) linked: Resolved,
    pub(super) audio: AudioHistory,
    // Drop after both the parent snapshot and locally decoded WAV owners.
    pub(super) active: Option<ActiveWav>,
}

fn check_flags(root: &Json, has_projector: bool) -> Result<(), HttpErr> {
    audio_parts::check_generation(1, has_projector)?;
    match root.get("store") {
        None | Some(Json::Null) => {
            return Err(bad(
                "audio input on /v1/responses requires explicit store:true or store:false",
            ));
        }
        Some(Json::Bool(_)) => {}
        Some(_) => return Err(bad("\"store\" must be a boolean")),
    }
    if audio_parts::spill_requested(root)? {
        return Err(bad(audio_parts::SPILL_ERROR));
    }
    Ok(())
}

pub(super) fn resolve_for_count(root: &Json, store: &ResponseStore) -> Result<Resolved, HttpErr> {
    if positions(input_items(root)).next().is_some() {
        return Err(bad(audio_parts::COUNT_ERROR));
    }
    let (previous, ()) = store.snapshot(store::previous_id(root)?, |parent| {
        if parent.is_some_and(|p| !p.audio.is_empty()) {
            return Err(bad(audio_parts::COUNT_ERROR));
        }
        Ok(())
    })?;
    store::resolve_snapshot(root, previous, None)
}

pub(super) fn resolve_for_generation(
    root: &Json,
    store: &ResponseStore,
    projector: bool,
) -> Result<RequestAudio, HttpErr> {
    let fresh = || positions(input_items(root));
    let count = fresh().count();
    if count > 0 {
        check_flags(root, projector)?;
    }
    let persist = root.get("store").and_then(Json::as_bool) == Some(true);
    // Scan borrowed base64 outside the mutex. Defer field errors until after the
    // snapshot's combined count check, and defer all WAV allocation until admission.
    let payloads = if count <= crate::audio::MAX_AUDIO_CLIPS_PER_REQUEST {
        fresh()
            .map(|(_, _, part)| WavPayload::plan(part))
            .collect::<Result<Vec<_>, _>>()
    } else {
        Ok(Vec::new())
    };
    let unsupported = input_items(root).iter().find_map(|item| {
        let role = item.get("role").and_then(Json::as_str);
        if parts_key(item) == Some("content") && matches!(role, Some("system" | "developer")) {
            audio_parts::content_parts(item)
                .iter()
                .find(|p| audio_parts::is_audio_part(p))
                .and_then(|part| part.get("type"))
                .and_then(Json::as_str)
        } else {
            None
        }
    });
    let fresh_bytes = persist.then(|| sanitized_input_bytes(root)).flatten();
    let id = store::previous_id(root)?;
    use crate::serve::media::tags::{check_image_count, image_count};
    let fresh_images = if count > 0 || id.is_some() {
        image_count(input_items(root).iter().flat_map(item_parts), false)
    } else {
        0
    };
    let snapshot = store.snapshot(id, |parent| {
        let inherited = parent.map(|p| p.audio.0.as_slice()).unwrap_or(&[]);
        if count == 0 && inherited.is_empty() {
            return Ok(None);
        }
        check_flags(root, projector)?;
        let total = count + inherited.len();
        audio_parts::check_generation(total, projector)?;
        if let Some(ty) = unsupported {
            return Err(bad(format!("unsupported system block type {ty:?}")));
        }
        let inherited_images = image_count(
            parent.into_iter().flat_map(|p| p.canonical_items_transcript.iter()).flat_map(item_parts),
            false,
        );
        check_image_count(fresh_images + inherited_images)?;
        let payloads = payloads.as_ref().map_err(Clone::clone)?;
        let combined = audio_parts::combined_wav_size(
            inherited
                .iter()
                .map(|b| b.wav.len())
                .chain(payloads.iter().map(|p| p.len)),
        )?;
        let inherited_slack: usize = inherited
            .iter()
            .map(|b| b.wav.capacity() - b.wav.len())
            .sum();
        let allocated = combined
            .checked_add(inherited_slack)
            .ok_or_else(history_too_large)?;
        if persist {
            let prior = parent.map_or(Some(0), |p| p.cloned_items_bytes);
            let preflight = prior
                .and_then(|prior| prior.checked_add(fresh_bytes?))
                .and_then(|items| {
                    charge(
                        items,
                        total,
                        allocated.checked_add(total.checked_mul(CLIP_OWNER_BYTES)?)?,
                        RESPONSE_ID_LEN,
                    )
                });
            preflight.ok_or_else(history_too_large)?;
        }
        ActiveWav::acquire(allocated).map(Some)
    })?;

    // The guard precedes every WAV owner on error paths as well as in the returned request.
    let active = snapshot.1;
    let previous = snapshot.0;
    let inherited = previous.as_ref().map_or(0, |p| p.audio.0.len());
    let mut audio = AudioHistory(Vec::with_capacity(inherited + count));
    let sanitized = (count != 0).then(|| sanitize(input_items(root)));
    let offset = previous
        .as_ref()
        .map_or(0, |p| p.canonical_items_transcript.len());
    if let Some(p) = &previous {
        audio.0.extend_from_slice(&p.audio.0);
    }
    let mut linked = store::resolve_snapshot(root, previous, sanitized)?;
    if active.is_some() && linked.items.is_empty() {
        super::translate_request(&linked.root)?;
    }
    if active.is_some() {
        let payloads = payloads?;
        if persist {
            // Check the actual transcript capacity and expected allocations before decoding.
            let existing_bytes = history_charge(&linked.items, &audio, RESPONSE_ID_LEN)
                .ok_or_else(history_too_large)?;
            let total = payloads.iter().try_fold(existing_bytes, |n, p| {
                n.checked_add(CLIP_OWNER_BYTES)?.checked_add(p.len)
            });
            total
                .filter(|&n| n <= HISTORY_LIMIT)
                .ok_or_else(history_too_large)?;
        }
        for ((item, part, _), payload) in fresh().zip(payloads) {
            audio.0.push(Binding {
                item: offset + item,
                part,
                wav: Arc::new(payload.decode()?),
            });
        }
    }
    audio.restore_render_slots(&mut linked.root)?;
    Ok(RequestAudio {
        linked,
        audio,
        active,
    })
}

#[cfg(test)]
mod tests;

// Test the HTTP commit boundary with a valid clip and a transcript exactly at the preflight limit.
#[cfg(test)]
pub(in crate::serve) fn history_boundary(root: &Json, wav_len: usize) -> Option<usize> {
    let overhead = ENTRY_OWNER_BYTES
        .checked_add(RESPONSE_ID_LEN)?
        .checked_add(sanitized_input_bytes(root)?)?
        .checked_add(size_of::<Binding>())?
        .checked_add(CLIP_OWNER_BYTES)?
        .checked_add(wav_len)?;
    HISTORY_LIMIT.checked_sub(overhead)
}
