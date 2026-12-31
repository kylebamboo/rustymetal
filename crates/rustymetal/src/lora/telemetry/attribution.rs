//! Serialization of the optional Stage 0 Metal buffer ledger in LoRA kernel traces.

use crate::array::train_trace::{Attention, HeadOp, Role};
use crate::eval::profile::train_attribution::{
    CANDIDATES, Decision, Report, Signature, Totals, phase_name,
};
use crate::json::Json;
use std::collections::BTreeMap;

fn member_json(member: &Signature) -> Json {
    use Role::*;
    let (role, geometry) = match member.role() {
        Other => ("other", Json::Null),
        Unknown => ("unknown", Json::Null),
        AmbiguousHeadTailJoin => ("ambiguous_head_tail_join", Json::Null),
        Decoder(layer) | Moe(layer) => ("decoder", obj([("layer", number(*layer))])),
        Head(h, op) => {
            let role = match op {
                HeadOp::Projection => "head_projection",
                HeadOp::Post => "head_post",
                HeadOp::Tail => "head_tail",
                HeadOp::HiddenGradient => "head_hidden_gradient",
            };
            (
                role,
                obj([
                    ("tied", Json::Bool(h.tied)),
                    ("rows", range(h.rows)),
                    ("hidden", number(h.hidden)),
                    ("vocab", number(h.vocab)),
                    ("eligible_3a_exact", Json::Bool(h.exact)),
                    ("eligible_3a_fast", Json::Bool(h.fast)),
                ]),
            )
        }
        AttentionForward(a) => ("attention_forward", attention(a)),
        AttentionScores(a) => ("attention_scores", attention(a)),
        AttentionValue(a) => ("attention_value", attention(a)),
        AttentionGqa(a) => ("attention_gqa_fold", attention(a)),
        AttentionFold(a, ranges) => {
            let mut geometry = attention_fields(a);
            geometry.push((
                "contributors",
                Json::Array(
                    ranges
                        .iter()
                        .map(|&(q, k)| obj([("query", range(q)), ("keys", range(k))]))
                        .collect(),
                ),
            ));
            ("attention_key_fold", obj(geometry))
        }
    };
    obj([
        ("bucket", Json::String(member.bucket())),
        ("role", Json::String(role.into())),
        (
            "phase",
            member
                .tag
                .as_ref()
                .map_or(Json::Null, |tag| Json::String(phase_name(tag.phase).into())),
        ),
        ("geometry", geometry),
    ])
}

impl Report {
    pub(crate) fn to_json(&self) -> Json {
        fn time(ns: u64, step: u64) -> [(&'static str, Json); 3] {
            [
                ("gpu_ns", Json::from_u64(ns)),
                (
                    "gpu_ms",
                    Json::from_f64(ns as f64 / 1e6).unwrap_or(Json::Null),
                ),
                (
                    "share",
                    if step == 0 {
                        Json::Null
                    } else {
                        Json::from_f64(ns as f64 / step as f64).unwrap_or(Json::Null)
                    },
                ),
            ]
        }
        fn totals(t: &Totals, step: u64) -> Json {
            obj(time(t.ns, step).into_iter().chain([
                ("buffers", Json::from_u64(t.buffers as u64)),
                ("dispatches", Json::from_u64(t.dispatches as u64)),
            ]))
        }
        let step = self.measured.ns;
        let summary = |map: &BTreeMap<String, Totals>| {
            Json::Object(
                map.iter()
                    .map(|(k, t)| (k.clone(), totals(t, step)))
                    .collect(),
            )
        };
        obj([
            ("step", totals(&self.measured, step)),
            ("ledger_ns", Json::from_u64(self.ledger_ns)),
            (
                "rounding_remainder_ns",
                Json::from_u64(step.abs_diff(self.ledger_ns)),
            ),
            ("mixed_ns", Json::from_u64(self.mixed_ns)),
            ("unknown_ns", Json::from_u64(self.unknown_ns)),
            (
                "swap_used_before_bytes",
                self.swap_used_bytes.0.map_or(Json::Null, Json::from_u64),
            ),
            (
                "swap_used_after_bytes",
                self.swap_used_bytes.1.map_or(Json::Null, Json::from_u64),
            ),
            ("buckets", summary(&self.buckets)),
            ("phases", summary(&self.phases)),
            (
                "candidates",
                Json::Object(
                    CANDIDATES
                        .into_iter()
                        .enumerate()
                        .map(|(i, name)| {
                            (
                                name.into(),
                                obj(time(self.credited[i], step).into_iter().chain([(
                                    "possible_extra_ns",
                                    Json::from_u64(self.possible_extra[i]),
                                )])),
                            )
                        })
                        .collect(),
                ),
            ),
            (
                "buffers",
                Json::Array(
                    self.records
                        .iter()
                        .map(|record| {
                            obj([
                                ("ordinal", Json::from_u64(record.ordinal as u64)),
                                ("status", Json::String(record.timing.status().into())),
                                ("dispatches", Json::from_u64(record.dispatches as u64)),
                                (
                                    "gpu_ns",
                                    record.timing.ns().map_or(Json::Null, Json::from_u64),
                                ),
                                (
                                    "members",
                                    Json::Array(record.members.iter().map(member_json).collect()),
                                ),
                            ])
                        })
                        .collect(),
                ),
            ),
            (
                "decision",
                Json::String(
                    match self.decision {
                        Decision::Incomplete => "incomplete",
                        Decision::NoWinner => "no_winner",
                        Decision::Winner(i) => CANDIDATES[i],
                    }
                    .into(),
                ),
            ),
            (
                "diagnostic",
                self.diagnostic()
                    .map_or(Json::Null, |s| Json::String(s.into())),
            ),
            (
                "failure",
                self.failure.map_or(Json::Null, |s| Json::String(s.into())),
            ),
        ])
    }
}

fn number(n: usize) -> Json {
    Json::from_u64(n as u64)
}

fn range((lo, hi): (usize, usize)) -> Json {
    Json::Array(vec![number(lo), number(hi)])
}

fn attention(a: &Attention) -> Json {
    obj(attention_fields(a))
}

fn attention_fields(a: &Attention) -> Vec<(&'static str, Json)> {
    let mask = match a.mask {
        crate::AttnMask::None => obj([("kind", Json::String("none".into()))]),
        crate::AttnMask::Causal { window, offset } => obj([
            ("kind", Json::String("causal".into())),
            ("window", Json::from_u64(u64::from(window))),
            ("offset", Json::from_u64(u64::from(offset))),
        ]),
        crate::AttnMask::BidirectionalWindow { half_window } => obj([
            ("kind", Json::String("bidirectional".into())),
            ("half_window", Json::from_u64(u64::from(half_window))),
        ]),
    };
    vec![
        ("layer", number(a.layer)),
        ("mask", mask),
        ("head_dim", number(a.dim)),
        ("query_heads", number(a.q_heads)),
        ("kv_heads", number(a.kv_heads)),
        ("batch", number(a.batch)),
        ("dtype", Json::String(a.dtype.name().into())),
        ("resident", Json::Bool(a.resident)),
        ("eligible_3b_fast", Json::Bool(a.eligible)),
        ("scale_bits", Json::from_u64(u64::from(a.scale_bits))),
        ("query", range(a.query)),
        ("keys", range(a.keys)),
    ]
}

fn obj(fields: impl IntoIterator<Item = (&'static str, Json)>) -> Json {
    Json::Object(fields.into_iter().map(|(k, v)| (k.into(), v)).collect())
}
