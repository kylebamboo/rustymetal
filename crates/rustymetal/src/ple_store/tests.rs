#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
use crate::json::Json;
use crate::ple::PleTable;
use crate::ple_ring::{HostVecRingChannel, TableRingChannel, write_canonical_zero_span};
use crate::qwen4::PleConfig;
use crate::tmp_path::TmpPath;
use crate::{Device, Dtype};
use std::collections::BTreeMap;

fn make_distinct_f32_table(rows: usize, cols: usize) -> PleTable {
    let mut data = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            data.push(((r * 17 + c * 3 + 1) as f32) * 0.125_f32);
        }
    }
    PleTable::from_f32(data, rows, cols).unwrap()
}

#[test]
fn qwen4_eos_hashes_then_cuts_and_image_pad_does_not_cut() {
    let eos = 77u32;
    let image_pad = 88u32;
    let vocab_size = 128usize;
    let cols = 4usize;
    let head_vocab_sizes = vec![17u64, 19, 23, 29];
    let head_offsets = vec![0u64, 17, 36, 59];
    let rows = 88usize;
    let cfg = PleConfig {
        layer: 2,
        ngram_size: 3,
        heads_per_ngram: 2,
        head_dim: cols,
        conv_kernel: 4,
        eos_token_id: eos,
        layer_multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
        head_offsets,
        head_vocab_sizes,
    };
    let table = make_distinct_f32_table(rows, cols);
    let limits = BTreeMap::from([(0u16, rows)]);
    let plan = NgramIndexPlan::Qwen4(Qwen4PlePlan {
        table_id: 0,
        config: cfg.clone(),
        vocab_size,
        image_token_id: Some(image_pad),
    });

    // Normal -> image_pad -> normal -> EOS -> normal -> normal
    let seq = [5u32, image_pad, 11, eos, 13, 19];
    let oracle_rows = reference::qwen4::ple_ngram_rows(
        &[],
        &seq,
        1,
        cfg.ngram_size,
        cfg.heads_per_ngram,
        eos,
        &cfg.layer_multipliers,
        &cfg.head_offsets,
        &cfg.head_vocab_sizes,
    );
    let oracle_bits = table
        .gather(&[], &seq, 1, &cfg, Dtype::F32, Device::Cpu)
        .unwrap()
        .to_bits()
        .unwrap();

    // Verify image_pad did NOT cut history (pos 2 sees [11, image_pad, 5] != [11, eos, eos]),
    // EOS hashed with real predecessors ([eos, 11, image_pad]), and pos 4 cut history ([13, eos, eos]).
    let cut_rows_pos2 = reference::qwen4::ple_ngram_rows(
        &[eos, eos],
        &[11],
        1,
        3,
        2,
        eos,
        &cfg.layer_multipliers,
        &cfg.head_offsets,
        &cfg.head_vocab_sizes,
    );
    assert_ne!(&oracle_rows[8..12], &cut_rows_pos2[..], "image_pad must NOT cut history");
    let eos_real_rows = reference::qwen4::ple_ngram_rows(
        &[image_pad, 11],
        &[eos],
        1,
        3,
        2,
        eos,
        &cfg.layer_multipliers,
        &cfg.head_offsets,
        &cfg.head_vocab_sizes,
    );
    assert_eq!(&oracle_rows[12..16], &eos_real_rows[..], "EOS must hash with real predecessors");
    let after_eos_rows = reference::qwen4::ple_ngram_rows(
        &[eos, eos],
        &[13],
        1,
        3,
        2,
        eos,
        &cfg.layer_multipliers,
        &cfg.head_offsets,
        &cfg.head_vocab_sizes,
    );
    assert_eq!(&oracle_rows[16..20], &after_eos_rows[..], "step after EOS must cut history");

    // Chunked across image_pad and EOS breaks via plan_step / commit_step!
    let mut cursors = [EngramContextCursor::new()];
    let mut chunked_rows = Vec::new();
    for chunk in [&seq[0..2], &seq[2..4], &seq[4..6]] {
        let batch: Vec<BatchTokenPos> = chunk
            .iter()
            .enumerate()
            .map(|(p, &t)| BatchTokenPos { lane: 0, pos: p, token: t, kind: TokenStepKind::Normal })
            .collect();
        let staged = plan.plan_step(&cursors, None, &batch, chunk.len(), &limits).unwrap();
        NgramIndexPlan::commit_step(&mut cursors, None, &staged).unwrap();
        for &(_, opt) in &staged.layer_requests[0] {
            chunked_rows.push(opt.unwrap() as usize);
        }
    }
    assert_eq!(chunked_rows, oracle_rows);
    let chunked_bits = table
        .gather_rows(&chunked_rows, Dtype::F32, Device::Cpu)
        .unwrap()
        .to_bits()
        .unwrap();
    assert_eq!(chunked_bits, oracle_bits);
}

#[test]
fn deepseek41_dead_token_pad_latches_and_gathers_live_rows() {
    let token_map = vec![3, 5, -1, 7, 11];
    let rows = 40usize;
    let cols = 4usize;
    let table = make_distinct_f32_table(rows, cols);
    let limits = BTreeMap::from([(0u16, rows)]);
    let plan = DeepSeekEngramPlan {
        ngram_size: 3,
        heads_per_ngram: 1,
        compressed_vocab_size: 16,
        token_map: token_map.clone(),
        pad_token_id: 0,
        compressed_pad: 3,
        layers: vec![
            DeepSeekEngramLayerPlan {
                layer_id: 1,
                table_id: 0,
                multipliers: vec![11, 13, 17],
                head_offsets: vec![0, 7],
                head_vocab_sizes: vec![7, 11],
            },
            DeepSeekEngramLayerPlan {
                layer_id: 14,
                table_id: 0,
                multipliers: vec![19, 23, 29],
                head_offsets: vec![18, 29],
                head_vocab_sizes: vec![11, 11],
            },
        ],
        zero_gate_engram_mask: false,
    };
    let idx_plan = NgramIndexPlan::DeepSeek41(plan.clone());
    let oracle_hash = |m: &[u64], offs: &[u64], primes: &[u64], c0: u64, c1: u64, c2: u64| {
        let p1 = c0.wrapping_mul(m[0]) ^ c1.wrapping_mul(m[1]);
        let p2 = p1 ^ c2.wrapping_mul(m[2]);
        [offs[0] + p1 % primes[0], offs[1] + p2 % primes[1]]
    };

    // Tokens: [1 (live=5), 2 (dead=-1), 3 (live=7)], prev = [3 (live=7), 2 (dead=-1)]
    let prev = [3u32, 2];
    let toks = [1u32, 2, 3];
    let mut c_full = [EngramContextCursor::new()];
    c_full[0].advance(&prev);
    let batch: Vec<BatchTokenPos> = toks
        .iter()
        .enumerate()
        .map(|(pos, &t)| BatchTokenPos {
            lane: 0,
            pos,
            token: t,
            kind: if token_map[t as usize] < 0 { TokenStepKind::DeadBarrier } else { TokenStepKind::Normal },
        })
        .collect();
    let staged_full = idx_plan.plan_step(&c_full, None, &batch, toks.len(), &limits).unwrap();
    for (li, layer) in plan.layers.iter().enumerate() {
        let want = [
            oracle_hash(&layer.multipliers, &layer.head_offsets, &layer.head_vocab_sizes, 5, 3, 3),
            oracle_hash(&layer.multipliers, &layer.head_offsets, &layer.head_vocab_sizes, 3, 3, 3),
            oracle_hash(&layer.multipliers, &layer.head_offsets, &layer.head_vocab_sizes, 7, 3, 3),
        ]
        .concat();
        let got: Vec<u64> = staged_full.layer_requests[li].iter().map(|&(_, r)| r.unwrap()).collect();
        assert_eq!(got, want, "layer {li} pad-latch mismatch");
        // Verify gathered words are non-zero live rows (never replaced by +0.0 skip).
        let opts: Vec<Option<u64>> = staged_full.layer_requests[li].iter().map(|&(_, r)| r).collect();
        let bits = table.gather_rows_opt(&opts, Dtype::F32, Device::Cpu).unwrap().to_bits().unwrap();
        assert!(bits.iter().all(|&b| b != 0), "dead token must gather live latched row");
    }

    // Split across prefill boundary [1] then [2, 3] matches full pass bit-for-bit!
    let mut c_split = [EngramContextCursor::new()];
    c_split[0].advance(&prev);
    let mut split_l1 = Vec::new();
    let mut split_l14 = Vec::new();
    for chunk in [&toks[..1], &toks[1..]] {
        let cb: Vec<BatchTokenPos> = chunk
            .iter()
            .enumerate()
            .map(|(pos, &t)| BatchTokenPos {
                lane: 0,
                pos,
                token: t,
                kind: if token_map[t as usize] < 0 { TokenStepKind::DeadBarrier } else { TokenStepKind::Normal },
            })
            .collect();
        let st = idx_plan.plan_step(&c_split, None, &cb, chunk.len(), &limits).unwrap();
        NgramIndexPlan::commit_step(&mut c_split, None, &st).unwrap();
        split_l1.extend_from_slice(&st.layer_requests[0]);
        split_l14.extend_from_slice(&st.layer_requests[1]);
    }
    assert_eq!(split_l1, staged_full.layer_requests[0]);
    assert_eq!(split_l14, staged_full.layer_requests[1]);
}

#[test]
fn deepseek41_explicit_first_generated_fallback_and_bad_token_map_fail_closed() {
    // 1. Validate DeepSeekEngramPlan rejects bad token_map, bad pad, out-of-range compressed IDs, short table rows.
    let limits = BTreeMap::from([(0u16, 100usize)]);
    let base_plan = DeepSeekEngramPlan {
        ngram_size: 3,
        heads_per_ngram: 1,
        compressed_vocab_size: 8,
        token_map: vec![2, 5, -1, 7],
        pad_token_id: 0,
        compressed_pad: 2,
        layers: vec![DeepSeekEngramLayerPlan {
            layer_id: 1,
            table_id: 0,
            multipliers: vec![11, 13, 17],
            head_offsets: vec![0, 11],
            head_vocab_sizes: vec![11, 13],
        }],
        zero_gate_engram_mask: false,
    };
    assert!(base_plan.validate(&limits).is_ok());

    let mut bad_pad = base_plan.clone();
    bad_pad.pad_token_id = 2; // maps to -1 (dead)
    assert!(bad_pad.validate(&limits).is_err());

    let mut bad_cid = base_plan.clone();
    bad_cid.token_map[1] = 8; // >= compressed_vocab_size
    assert!(bad_cid.validate(&limits).is_err());

    let short_limits = BTreeMap::from([(0u16, 20usize)]);
    assert!(base_plan.validate(&short_limits).is_err());

    // 2. Exercise GGUF loader metadata validation via synthetic GGUF files!
    let write_gguf_meta = |label: &str, extra: Vec<(String, Value)>, table_rows: usize| -> crate::Result<()> {
        let path = TmpPath::new("ds41-engram-meta", &format!("{label}.gguf"));
        let mut meta = vec![
            ("general.architecture".into(), Value::String("deepseek41".into())),
            ("deepseek41.block_count".into(), Value::U32(40)),
            ("deepseek41.context_length".into(), Value::U32(128)),
            ("deepseek41.embedding_length".into(), Value::U32(16)),
            ("deepseek41.feed_forward_length".into(), Value::U32(32)),
            ("deepseek41.vocab_size".into(), Value::U32(4)),
            ("deepseek41.attention.head_count".into(), Value::U32(2)),
            ("deepseek41.attention.head_count_kv".into(), Value::U32(1)),
            ("deepseek41.attention.key_length".into(), Value::U32(8)),
            ("deepseek41.attention.value_length".into(), Value::U32(8)),
            ("deepseek41.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
            ("deepseek41.rope.dimension_count".into(), Value::U32(2)),
            ("deepseek41.expert_count".into(), Value::U32(2)),
            ("deepseek41.expert_used_count".into(), Value::U32(1)),
            ("deepseek41.expert_feed_forward_length".into(), Value::U32(8)),
            ("deepseek41.expert_gating_func".into(), Value::U32(4)),
            ("deepseek41.hyper_connection.count".into(), Value::U32(2)),
            ("deepseek41.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0; 40]))),
            ("deepseek41.ple.layers".into(), Value::Array(ArrayValue::U32(vec![1]))),
            ("deepseek41.ple.ngram_size".into(), Value::U32(3)),
            ("deepseek41.ple.heads_per_ngram".into(), Value::U32(1)),
            ("deepseek41.embedding_length_per_layer_input".into(), Value::U32(4)),
        ];
        meta.extend(extra);
        let raw_table = vec![0_u8; table_rows * 4 * 4];
        let file = std::fs::File::create(&path).map_err(|e| crate::Error::Io(e.to_string()))?;
        let specs = vec![crate::gguf_write::TensorSpec {
            name: "per_layer_token_embd.weight".into(),
            ty: GgmlType::F32,
            dims: vec![4, table_rows],
        }];
        let mut w = crate::gguf_write::GgufWriter::new(file, &meta, specs)?;
        w.write_tensor(&raw_table)?;
        w.finish()?;
        let g = Gguf::open(&path, Device::Cpu)?;
        let _ = crate::gguf::load_engram_for_test(&g, 4, 40)?;
        Ok(())
    };

    // Missing token_map -> pinned diagnostic.
    let e_missing = write_gguf_meta("missing-map", vec![], 32).unwrap_err().to_string();
    assert!(
        e_missing.contains("GGUF metadata: missing deepseek41.engram.token_map; refusing to guess a Unicode normalisation"),
        "unexpected error: {e_missing}"
    );

    // Wrong length token_map -> pinned diagnostic.
    let e_len = write_gguf_meta(
        "bad-len",
        vec![("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1])))],
        32,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_len.contains("GGUF metadata: deepseek41.engram.token_map length 2 != vocab_size 4"),
        "unexpected error: {e_len}"
    );

    // Missing pad_token_id -> pinned diagnostic.
    let e_pad = write_gguf_meta(
        "missing-pad",
        vec![("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2])))],
        32,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_pad.contains("GGUF metadata: missing deepseek41.engram.pad_token_id"),
        "unexpected error: {e_pad}"
    );

    // Dead pad_token_id -> pinned diagnostic.
    let e_dead_pad = write_gguf_meta(
        "dead-pad",
        vec![
            ("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2]))),
            ("deepseek41.engram.pad_token_id".into(), Value::U32(2)),
        ],
        32,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_dead_pad.contains("GGUF metadata: deepseek41.engram.pad_token_id 2 out of range or maps to dead token"),
        "unexpected error: {e_dead_pad}"
    );

    // Partial hash metadata (only multipliers present) -> pinned diagnostic.
    let e_partial = write_gguf_meta(
        "partial-hash",
        vec![
            ("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2]))),
            ("deepseek41.engram.pad_token_id".into(), Value::U32(0)),
            ("deepseek41.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![3, 5, 7]))),
        ],
        32,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_partial.contains("GGUF metadata: deepseek41 inconsistent engram metadata lengths"),
        "unexpected error: {e_partial}"
    );

    // Explicit-first metadata (all three hash keys present) succeeds with small explicit table!
    assert!(
        write_gguf_meta(
            "explicit-ok",
            vec![
                ("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2]))),
                ("deepseek41.engram.pad_token_id".into(), Value::U32(0)),
                ("deepseek41.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![11, 13, 17]))),
                ("deepseek41.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, 7]))),
                ("deepseek41.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![7, 11]))),
            ],
            32,
        )
        .is_ok()
    );

    // All-absent hash metadata -> generative fallback derives 16_000_000+ primes and rejects short tensor rows!
    let e_gen_short = write_gguf_meta(
        "gen-short",
        vec![
            ("deepseek41.engram.token_map".into(), Value::Array(ArrayValue::I32(vec![0, 1, -1, 2]))),
            ("deepseek41.engram.pad_token_id".into(), Value::U32(0)),
        ],
        32,
    )
    .unwrap_err()
    .to_string();
    assert!(
        e_gen_short.contains("GGUF metadata: deepseek41 engram head 0 range (0, +16000057) invalid or exceeds table rows 32"),
        "unexpected error: {e_gen_short}"
    );
}

#[test]
fn plan_step_is_atomic_across_layers_and_draft_rollback() {
    let token_map = vec![1, 2, 3, 4, 5, 6, 7, 8];
    let limits = BTreeMap::from([(0u16, 40usize), (1u16, 40usize)]);
    let plan = NgramIndexPlan::DeepSeek41(DeepSeekEngramPlan {
        ngram_size: 3,
        heads_per_ngram: 1,
        compressed_vocab_size: 10,
        token_map,
        pad_token_id: 0,
        compressed_pad: 1,
        layers: vec![
            DeepSeekEngramLayerPlan {
                layer_id: 1,
                table_id: 0,
                multipliers: vec![11, 13, 17],
                head_offsets: vec![0, 7],
                head_vocab_sizes: vec![7, 11],
            },
            DeepSeekEngramLayerPlan {
                layer_id: 14,
                table_id: 1,
                multipliers: vec![23, 29, 31],
                head_offsets: vec![0, 13],
                head_vocab_sizes: vec![13, 17],
            },
        ],
        zero_gate_engram_mask: false,
    });

    // 2 lanes: lane 0 active, lane 1 inactive pad.
    let mut cursors = [EngramContextCursor::new(), EngramContextCursor::new()];
    cursors[0].advance(&[1, 2]);
    cursors[1].advance(&[4, 5]);
    let snapshot = cursors;

    // Failure in lane 1 (OOV token 99) -> zero mutation to either cursor!
    let bad_batch = [
        BatchTokenPos { lane: 0, pos: 0, token: 3, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 99, kind: TokenStepKind::Normal },
    ];
    assert!(plan.plan_step(&cursors, None, &bad_batch, 1, &limits).is_err());
    assert_eq!(cursors, snapshot);

    // Inactive lane 1 emits None and does NOT advance its cursor on commit!
    let ragged_batch = [
        BatchTokenPos { lane: 0, pos: 0, token: 3, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 0, kind: TokenStepKind::InactiveBatchPad },
    ];
    let staged = plan.plan_step(&cursors, None, &ragged_batch, 1, &limits).unwrap();
    assert_eq!(staged.layer_requests[0][2], (0, None));
    assert_eq!(staged.layer_requests[0][3], (0, None));
    assert_eq!(staged.layer_requests[1][2], (1, None));
    assert_eq!(staged.layer_requests[1][3], (1, None));
    assert_eq!(cursors, snapshot, "plan_step must be read-only");
    NgramIndexPlan::commit_step(&mut cursors, None, &staged).unwrap();
    assert_eq!(cursors[0].prev_tokens(3), &[1, 2, 3]);
    assert_eq!(cursors[1], snapshot[1], "inactive lane cursor must not advance");

    // MTP / DSpark draft accept/reject rollback via O(1) Copy snapshot!
    let pre_draft = cursors;
    let draft = [
        BatchTokenPos { lane: 0, pos: 0, token: 4, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 0, pos: 1, token: 5, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 0, pos: 2, token: 6, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 0, kind: TokenStepKind::InactiveBatchPad },
        BatchTokenPos { lane: 1, pos: 1, token: 0, kind: TokenStepKind::InactiveBatchPad },
        BatchTokenPos { lane: 1, pos: 2, token: 0, kind: TokenStepKind::InactiveBatchPad },
    ];
    let _draft_staged = plan.plan_step(&cursors, None, &draft, 3, &limits).unwrap();
    // Accept only first token (4), reject (5, 6), replay replacement (7) from snapshot!
    let mut replay_cursors = pre_draft;
    let acc1 = [
        BatchTokenPos { lane: 0, pos: 0, token: 4, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 0, kind: TokenStepKind::InactiveBatchPad },
    ];
    let st_acc = plan.plan_step(&replay_cursors, None, &acc1, 1, &limits).unwrap();
    NgramIndexPlan::commit_step(&mut replay_cursors, None, &st_acc).unwrap();
    let repl = [
        BatchTokenPos { lane: 0, pos: 0, token: 7, kind: TokenStepKind::Normal },
        BatchTokenPos { lane: 1, pos: 0, token: 0, kind: TokenStepKind::InactiveBatchPad },
    ];
    let st_repl = plan.plan_step(&replay_cursors, None, &repl, 1, &limits).unwrap();
    NgramIndexPlan::commit_step(&mut replay_cursors, None, &st_repl).unwrap();

    // Compare against clean serial decoding of [1, 2, 3, 4, 7].
    let mut clean = [EngramContextCursor::new(), EngramContextCursor::new()];
    clean[0].advance(&[1, 2, 3, 4]);
    clean[1] = pre_draft[1];
    let st_clean = plan.plan_step(&clean, None, &repl, 1, &limits).unwrap();
    assert_eq!(st_repl.layer_requests, st_clean.layer_requests);
    assert_eq!(replay_cursors[0].prev_tokens(4), &[2, 3, 4, 7]);
}

#[test]
fn deepseek41_explicit_history_ngram_9_and_10_survives_chunk_split() {
    for ngram_size in [9usize, 10usize] {
        let heads = ngram_size - 1;
        let multipliers: Vec<u64> = (0..ngram_size).map(|i| (i as u64) * 6 + 11).collect();
        let head_vocab_sizes = reference::ngram::consecutive_primes_after(11, heads).unwrap();
        let (head_offsets, total_rows) = reference::ngram::checked_prefix_offsets(&head_vocab_sizes, 0).unwrap();
        let rows = total_rows as usize;
        let table = make_distinct_f32_table(rows, 2);
        let limits = BTreeMap::from([(0u16, rows)]);
        let token_map: Vec<i32> = (0..32i32).collect();
        let plan = NgramIndexPlan::DeepSeek41(DeepSeekEngramPlan {
            ngram_size,
            heads_per_ngram: 1,
            compressed_vocab_size: 32,
            token_map,
            pad_token_id: 0,
            compressed_pad: 0,
            layers: vec![DeepSeekEngramLayerPlan {
                layer_id: 1,
                table_id: 0,
                multipliers,
                head_offsets,
                head_vocab_sizes,
            }],
            zero_gate_engram_mask: false,
        });

        // Two sequences of length `ngram_size` differing ONLY in token 0 (the earliest predecessor
        // inside the final token's `ngram_size`-gram, exceeding 8-slot cursor for `ngram_size=10`).
        let seq_a: Vec<u32> = (1..=(ngram_size as u32)).collect();
        let mut seq_b = seq_a.clone();
        seq_b[0] = 25;

        let run_unsplit = |seq: &[u32]| {
            let cursors = [EngramContextCursor::new()];
            let lh = [Vec::<u32>::new()];
            let batch: Vec<BatchTokenPos> = seq
                .iter()
                .enumerate()
                .map(|(p, &t)| BatchTokenPos { lane: 0, pos: p, token: t, kind: TokenStepKind::Normal })
                .collect();
            let st = plan
                .plan_step(&cursors, Some(&lh), &batch, seq.len(), &limits)
                .unwrap();
            let opts: Vec<Option<u64>> = st.layer_requests[0].iter().map(|&(_, r)| r).collect();
            let bits = table.gather_rows_opt(&opts, Dtype::F32, Device::Cpu).unwrap().to_bits().unwrap();
            (st.layer_requests[0].clone(), bits)
        };
        let run_split = |seq: &[u32], split_at: usize| {
            let mut cursors = [EngramContextCursor::new()];
            let mut lh = [Vec::<u32>::new()];
            let mut all_reqs = Vec::new();
            for chunk in [&seq[..split_at], &seq[split_at..]] {
                let batch: Vec<BatchTokenPos> = chunk
                    .iter()
                    .enumerate()
                    .map(|(p, &t)| BatchTokenPos { lane: 0, pos: p, token: t, kind: TokenStepKind::Normal })
                    .collect();
                let st = plan
                    .plan_step(&cursors, Some(&lh), &batch, chunk.len(), &limits)
                    .unwrap();
                NgramIndexPlan::commit_step(&mut cursors, Some(&mut lh), &st).unwrap();
                all_reqs.extend_from_slice(&st.layer_requests[0]);
            }
            let opts: Vec<Option<u64>> = all_reqs.iter().map(|&(_, r)| r).collect();
            let bits = table.gather_rows_opt(&opts, Dtype::F32, Device::Cpu).unwrap().to_bits().unwrap();
            (all_reqs, bits)
        };

        let (unsplit_a, bits_a) = run_unsplit(&seq_a);
        let (unsplit_b, _) = run_unsplit(&seq_b);
        assert_ne!(
            unsplit_a.last(),
            unsplit_b.last(),
            "earliest predecessor must influence final head for ngram_size={ngram_size}"
        );
        let (split_a, split_bits_a) = run_split(&seq_a, ngram_size - 1);
        assert_eq!(split_a, unsplit_a, "chunk split mismatch for ngram_size={ngram_size}");
        assert_eq!(split_bits_a, bits_a);
    }
}

#[test]
fn inactive_batch_pad_zeroes_dirty_reused_slots_in_active_dtype() {
    let mut ring = HostVecRingChannel::new(128);
    let cols = 4usize;
    for dt in [Dtype::F32, Dtype::F16, Dtype::BF16] {
        let elem_bytes = dt.size();
        let active_elems = 2 * cols; // 2 lanes: lane 0 live, lane 1 InactiveBatchPad

        // Step t-2: poison slot 0 with nonzero + negative-zero bit patterns!
        let b0 = {
            let mut g0 = ring.acquire_write_slot(0, dt, active_elems).unwrap();
            let buf = g0.as_mut_bytes().unwrap();
            match dt {
                Dtype::F32 => {
                    for (i, c) in buf.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                        *c = if i % 2 == 0 { (-0.0_f32).to_bits() } else { 0x3f80_0000 }.to_le_bytes();
                    }
                }
                Dtype::F16 | Dtype::BF16 => {
                    for (i, c) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        *c = if i % 2 == 0 { 0x8000_u16 } else { 0x3c00_u16 }.to_le_bytes();
                    }
                }
                Dtype::U32 => unreachable!(),
            }
            g0.publish().unwrap()
        };
        // Rotate to slot 1 so slot 0 can be released and reused.
        let b1 = {
            let mut g1 = ring.acquire_write_slot(1, dt, active_elems).unwrap();
            g1.as_mut_bytes().unwrap().fill(0xff);
            g1.publish().unwrap()
        };
        ring.release_read_slot(0, b0.generation).unwrap();
        ring.release_read_slot(1, b1.generation).unwrap();

        // Reuse slot 0: write live lane 0, explicitly overwrite skipped lane 1 with canonical +0.0!
        let b0_reused = {
            let mut g0 = ring.acquire_write_slot(0, dt, active_elems).unwrap();
            assert_eq!(g0.slot(), 0);
            let buf = g0.as_mut_bytes().unwrap();
            let split = cols * elem_bytes;
            match dt {
                Dtype::F32 => {
                    let words: Vec<u32> = [1.5_f32, -2.25, 3.0, 4.5].iter().map(|v| v.to_bits()).collect();
                    crate::ple_ring::write_u32_words_le(&mut buf[..split], &words).unwrap();
                }
                Dtype::F16 | Dtype::BF16 => {
                    let rdt = if dt == Dtype::F16 { reference::dtype::Dtype::F16 } else { reference::dtype::Dtype::BF16 };
                    let words: Vec<u16> = [1.5_f32, -2.25, 3.0, 4.5].iter().map(|&v| rdt.store(v) as u16).collect();
                    crate::ple_ring::write_u16_words_le(&mut buf[..split], &words).unwrap();
                }
                Dtype::U32 => unreachable!(),
            }
            write_canonical_zero_span(&mut buf[split..], dt).unwrap();
            g0.publish().unwrap()
        };
        let (_, slice) = ring.acquire_read_slot(0, b0_reused.generation).unwrap();
        let split = cols * elem_bytes;
        assert!(slice[split..].iter().all(|&b| b == 0), "reused dirty slot must be literal +0.0 for {dt:?}");
        assert!(slice[..split].iter().any(|&b| b != 0), "live neighbor must preserve exact bits for {dt:?}");
        ring.release_read_slot(0, b0_reused.generation).unwrap();
    }
}

#[test]
fn ple_identity_codec_preserves_wire_and_validation() {
    let digest = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    let id = PleIdentity {
        shard_header_sha256: digest.into(),
        table_id: 2,
        rows: 160_003_584,
        cols: 256,
        format: "Q8_0".into(),
        ngram_size: 3,
        heads_per_ngram: 8,
    };
    let j = id.to_json();
    let fields = j.as_object().unwrap();
    let keys: Vec<&str> = fields.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        vec![
            "shard_header_sha256",
            "table_id",
            "rows",
            "cols",
            "format",
            "ngram_size",
            "heads_per_ngram"
        ]
    );
    assert_eq!(PleIdentity::from_json(&j).unwrap(), id);

    // Duplicate key takes last occurrence (rfind).
    let mut dup_fields = fields.to_vec();
    dup_fields.push(("table_id".into(), Json::from_u64(7)));
    let parsed_dup = PleIdentity::from_json(&Json::Object(dup_fields)).unwrap();
    assert_eq!(parsed_dup.table_id, 7);

    // Malformed digest error text preserved verbatim.
    let mut bad = id.clone();
    bad.shard_header_sha256 = "NOTHEX".into();
    let err = PleIdentity::from_json(&bad.to_json()).unwrap_err().to_string();
    assert!(
        err.contains("session.json: ple_identity.shard_header_sha256 must be 64-char lowercase hex"),
        "unexpected error: {err}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn darwin_policy_adapter_maps_second_shard_nocache_and_rdahead_causes() {
    use kernels::metal::sys::scatter::{
        AlignedDiskRead, DarwinCacheCause, DarwinCacheOp, DarwinCachePolicy,
        DarwinScatterOpenError, ScatterBackendKind, ScatterReadBackend,
    };
    use std::path::PathBuf;

    struct DummyBackend(ScatterBackendKind);
    impl ScatterReadBackend for DummyBackend {
        fn kind(&self) -> ScatterBackendKind { self.0 }
        fn shard_count(&self) -> usize { 2 }
        fn shard_len(&self, _: usize) -> Option<u64> { Some(4096) }
        fn read_scatter(
            &self,
            _: &[AlignedDiskRead],
            _: &mut dyn FnMut(usize, &[u8]) -> std::io::Result<()>,
        ) -> std::io::Result<()> {
            Ok(())
        }
    }

    assert_eq!(select_darwin_cache_policy(100, u64::MAX, false), DarwinCachePolicy::Disabled);
    assert_eq!(select_darwin_cache_policy(100, 100, false), DarwinCachePolicy::Preferred);
    assert_eq!(select_darwin_cache_policy(100, u64::MAX, true), DarwinCachePolicy::Required);

    let shard2 = PathBuf::from("/tmp/ple-shard-00002.gguf");
    let raw_nc_err = std::io::Error::from_raw_os_error(45);
    let raw_nc_text = raw_nc_err.to_string();
    let (b1, w1) = map_darwin_scatter_open_result(Ok((
        Box::new(DummyBackend(ScatterBackendKind::DarwinBufferedPool)),
        Some(DarwinCacheCause {
            shard_idx: 1,
            path: shard2.clone(),
            op: DarwinCacheOp::NoCache,
            error: raw_nc_err,
        }),
    )))
    .unwrap();
    assert_eq!(b1.kind(), ScatterBackendKind::DarwinBufferedPool);
    assert_eq!(
        w1.unwrap(),
        format!(
            "warning: offload: F_NOCACHE unavailable for {} ({raw_nc_text}); continuing with OS page cache",
            shard2.display()
        )
    );

    let raw_ra_err = std::io::Error::from_raw_os_error(22);
    let raw_ra_text = raw_ra_err.to_string();
    let (_, w2) = map_darwin_scatter_open_result(Ok((
        Box::new(DummyBackend(ScatterBackendKind::DarwinBufferedPool)),
        Some(DarwinCacheCause {
            shard_idx: 1,
            path: shard2.clone(),
            op: DarwinCacheOp::ReadAhead,
            error: raw_ra_err,
        }),
    )))
    .unwrap();
    assert_eq!(
        w2.unwrap(),
        format!(
            "warning: offload: F_NOCACHE unavailable for {} (F_RDAHEAD: {raw_ra_text}); continuing with OS page cache",
            shard2.display()
        )
    );

    // Required mode: F_NOCACHE preserves exact raw OS error; F_RDAHEAD reports path, op, and OS error.
    let e_nc = map_darwin_scatter_open_result(Err(DarwinScatterOpenError::CacheControlRefused(
        DarwinCacheCause {
            shard_idx: 1,
            path: shard2.clone(),
            op: DarwinCacheOp::NoCache,
            error: std::io::Error::from_raw_os_error(45),
        },
    )))
    .err()
    .unwrap();
    assert_eq!(e_nc, crate::Error::Io(raw_nc_text));

    let e_ra = map_darwin_scatter_open_result(Err(DarwinScatterOpenError::CacheControlRefused(
        DarwinCacheCause {
            shard_idx: 1,
            path: shard2.clone(),
            op: DarwinCacheOp::ReadAhead,
            error: std::io::Error::from_raw_os_error(22),
        },
    )))
    .err()
    .unwrap()
    .to_string();
    assert!(e_ra.contains("F_RDAHEAD") && e_ra.contains(&shard2.display().to_string()) && e_ra.contains(&raw_ra_text));

    // Verified identity swap / nofollow refusal fails closed as Error::Io.
    let e_swap = map_darwin_scatter_open_result(Err(DarwinScatterOpenError::Io(
        std::io::Error::new(std::io::ErrorKind::InvalidInput, "refusing symlink or non-regular file"),
    )))
    .err()
    .unwrap()
    .to_string();
    assert!(e_swap.contains("refusing symlink or non-regular file"));
}
