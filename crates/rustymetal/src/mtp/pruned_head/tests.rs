use super::*;
use crate::gguf::{ArrayValue, GgmlType, Header, Value};
use crate::grammar::{
    DraftMaskPlan, GrammarActivation, GrammarDraftProbe, GrammarSession, VocabByteTrie,
    compile_gbnf,
};
use crate::mtp::DraftSampling;
use crate::mtp::cascade::{CascadeKv, CascadeMeta, ProposeArgs, propose};
use crate::random::{SamplerChainParams, SamplerState};
use crate::{Array, Device, Dtype, Error, GgufFormat, GgufWeight, Result};
use std::sync::atomic::{AtomicUsize, Ordering};

fn unique_tmp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rustymetal_pruned_head_{tag}_{}_{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn synth_tokenizer(tokens: Vec<String>) -> Result<Tokenizer> {
    let v = tokens.len();
    let eos = (v - 1) as u32;
    let mut types = vec![1i32; v];
    types[v - 1] = 3;
    let meta = vec![
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(eos)),
    ];
    Tokenizer::from_gguf_header(&Header {
        version: 3,
        alignment: 32,
        metadata: meta,
        tensors: vec![],
        data_start: 32,
    })
}

fn synth_dense_head(vocab: usize, d: usize, device: Device) -> Result<Linear> {
    let vals: Vec<f32> = (0..vocab * d)
        .map(|i| ((i as f32) * 0.137).sin() * 0.5)
        .collect();
    Ok(Linear::Dense {
        w: Array::from_slice(&vals, &[vocab, d], device)?,
        bias: None,
    })
}

#[test]
fn explicit_missing() -> Result<()> {
    let dir = unique_tmp_dir("explicit_missing");
    let head = synth_dense_head(64, 8, Device::Cpu)?;
    let sha = [0x11u8; 32];
    let default_path = dir.join(DEFAULT_PRUNED_HEAD_FILENAME);

    for (mode, n) in [
        (PrunedDraftHeadMode::Blocks256, "256"),
        (PrunedDraftHeadMode::Blocks512, "512"),
    ] {
        let err = PrunedDraftHead::load_for_linear(mode, None, Some(&dir), &head, 64, &sha)
            .err()
            .expect("explicit missing default table must refuse");
        let want = format!(
            "mtp: --pruned-draft-head {n} requires frequency table {} (missing)",
            default_path.display()
        );
        assert!(
            matches!(err, Error::Io(ref msg) if msg == &want),
            "expected exact Error::Io({want:?}), got {err:?}"
        );

        let override_path = dir.join("custom_missing_freq.bin");
        let err_ov = PrunedDraftHead::load_for_linear(
            mode,
            Some(&override_path),
            Some(&dir),
            &head,
            64,
            &sha,
        )
        .err()
        .expect("explicit missing override table must refuse");
        let want_ov = format!(
            "mtp: --pruned-draft-head {n} requires frequency table {} (missing)",
            override_path.display()
        );
        assert!(
            matches!(err_ov, Error::Io(ref msg) if msg == &want_ov),
            "expected exact Error::Io({want_ov:?}), got {err_ov:?}"
        );
    }

    // Off mode ignores missing tables completely.
    let (off_head, off_warn) =
        PrunedDraftHead::load_for_linear(PrunedDraftHeadMode::Off, None, Some(&dir), &head, 64, &sha)?;
    assert!(off_head.is_none());
    assert!(off_warn.is_none());

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn auto_fallback() -> Result<()> {
    let dir = unique_tmp_dir("auto_fallback");
    let head = synth_dense_head(64, 8, Device::Cpu)?;
    let sha = [0x22u8; 32];
    let default_path = dir.join(DEFAULT_PRUNED_HEAD_FILENAME);

    let (loaded, warn) = PrunedDraftHead::load_for_linear(
        PrunedDraftHeadMode::Auto,
        None,
        Some(&dir),
        &head,
        64,
        &sha,
    )?;
    assert!(loaded.is_none(), "missing auto table must fall back to full lm_head");
    let want = format!(
        "mtp: warning: frequency table {} missing; falling back to full lm_head",
        default_path.display()
    );
    assert_eq!(warn.as_deref(), Some(want.as_str()));

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn bad_rmvf() -> Result<()> {
    let dir = unique_tmp_dir("bad_rmvf");
    let head = synth_dense_head(32, 8, Device::Cpu)?;
    let sha = [0x5Au8; 32];
    let vocab = 32usize;

    let check_mismatch = |label: &str, bytes: &[u8]| {
        let p = dir.join(format!("{label}.bin"));
        std::fs::write(&p, bytes).unwrap();
        let prefix = format!("mtp: pruned draft head table {} mismatch: ", p.display());
        for mode in [
            PrunedDraftHeadMode::Blocks256,
            PrunedDraftHeadMode::Blocks512,
            PrunedDraftHeadMode::Auto,
        ] {
            let err = PrunedDraftHead::load_for_linear(
                mode,
                Some(&p),
                Some(&dir),
                &head,
                vocab,
                &sha,
            )
            .err()
            .unwrap_or_else(|| panic!("{label} ({mode:?}) must fail closed"));
            assert!(
                matches!(err, Error::Format(ref msg) if msg.starts_with(&prefix)),
                "{label} ({mode:?}): expected Error::Format starting with {prefix:?}, got {err:?}"
            );
        }
    };

    // 1. Truncated header (< 48 bytes)
    check_mismatch("trunc_header", b"RMVF\0\0\0\x01short");
    // 2. Bad magic / version
    let mut bad_magic = encode_rmvf(vocab as u32, sha, &[0, 1, 2]);
    bad_magic[7] = 2;
    check_mismatch("bad_version", &bad_magic);
    // 3. vocab_size mismatch
    check_mismatch("bad_vocab", &encode_rmvf(64, sha, &[0, 1, 2]));
    // 4. tokenizer_sha256 mismatch
    let mut wrong_sha = sha;
    wrong_sha[0] ^= 0xFF;
    check_mismatch("bad_sha", &encode_rmvf(vocab as u32, wrong_sha, &[0, 1, 2]));
    // 5. count == 0
    check_mismatch("zero_count", &encode_rmvf(vocab as u32, sha, &[]));
    // 6. count > vocab_size
    let mut over_count = encode_rmvf(vocab as u32, sha, &[0, 1]);
    over_count[44..48].copy_from_slice(&((vocab as u32) + 1).to_le_bytes());
    check_mismatch("over_count", &over_count);
    // 7. Trailing garbage / truncated payload
    let mut trailing = encode_rmvf(vocab as u32, sha, &[0, 1, 2]);
    trailing.extend_from_slice(&[0u8; 4]);
    check_mismatch("trailing_bytes", &trailing);
    let mut short_payload = encode_rmvf(vocab as u32, sha, &[0, 1, 2]);
    short_payload.truncate(short_payload.len() - 2);
    check_mismatch("short_payload", &short_payload);
    // 8. Out-of-range token_id (>= vocab_size)
    check_mismatch("oob_token", &encode_rmvf(vocab as u32, sha, &[0, vocab as u32]));
    // 9. Duplicate token_id
    check_mismatch("dup_token", &encode_rmvf(vocab as u32, sha, &[3, 7, 3]));

    // 10. File size > 16 MiB cap refused before reading whole file.
    let huge = dir.join("huge.bin");
    let f = std::fs::File::create(&huge).unwrap();
    f.set_len((RMVF_MAX_FILE_BYTES as u64) + 4).unwrap();
    let err = read_rmvf_file(&huge, vocab, &sha).unwrap_err();
    let prefix = format!("mtp: pruned draft head table {} mismatch: ", huge.display());
    assert!(
        matches!(err, Error::Format(ref msg) if msg.starts_with(&prefix) && msg.contains("exceeds")),
        "expected size-cap mismatch, got {err:?}"
    );

    // 11. Non-regular files (directory and `/dev/zero` on Unix) refused cleanly without unbounded allocation.
    let dir_err = read_rmvf_file(&dir, vocab, &sha).unwrap_err();
    let dir_prefix = format!("mtp: pruned draft head table {} mismatch: ", dir.display());
    assert!(
        matches!(dir_err, Error::Format(ref msg) if msg.starts_with(&dir_prefix) && msg.contains("expected a regular file")),
        "expected regular-file refusal for directory, got {dir_err:?}"
    );
    for mode in [
        PrunedDraftHeadMode::Blocks256,
        PrunedDraftHeadMode::Blocks512,
        PrunedDraftHeadMode::Auto,
    ] {
        let load_dir_err = PrunedDraftHead::load_for_linear(
            mode,
            Some(&dir),
            Some(&dir),
            &head,
            vocab,
            &sha,
        )
        .err()
        .expect("directory RMVF path must fail closed");
        assert!(
            matches!(load_dir_err, Error::Format(ref msg) if msg.starts_with(&dir_prefix) && msg.contains("expected a regular file")),
            "expected regular-file refusal for directory ({mode:?}), got {load_dir_err:?}"
        );
    }
    #[cfg(unix)]
    {
        let dev_zero = Path::new("/dev/zero");
        let zero_prefix = format!("mtp: pruned draft head table {} mismatch: ", dev_zero.display());
        let zero_err = read_rmvf_file(dev_zero, vocab, &sha).unwrap_err();
        assert!(
            matches!(zero_err, Error::Format(ref msg) if msg.starts_with(&zero_prefix) && msg.contains("expected a regular file")),
            "expected regular-file refusal for /dev/zero, got {zero_err:?}"
        );
        for mode in [
            PrunedDraftHeadMode::Blocks256,
            PrunedDraftHeadMode::Blocks512,
            PrunedDraftHeadMode::Auto,
        ] {
            let load_zero_err = PrunedDraftHead::load_for_linear(
                mode,
                Some(dev_zero),
                Some(&dir),
                &head,
                vocab,
                &sha,
            )
            .err()
            .expect("/dev/zero RMVF path must fail closed");
            assert!(
                matches!(load_zero_err, Error::Format(ref msg) if msg.starts_with(&zero_prefix) && msg.contains("expected a regular file")),
                "expected regular-file refusal for /dev/zero ({mode:?}), got {load_zero_err:?}"
            );
        }
    }

    // Valid table round-trips cleanly.
    let good = dir.join("good.bin");
    let ids = vec![15u32, 2, 31, 0, 9];
    std::fs::write(&good, encode_rmvf(vocab as u32, sha, &ids)).unwrap();
    let (loaded, warn) = PrunedDraftHead::load_for_linear(
        PrunedDraftHeadMode::Blocks256,
        Some(&good),
        Some(&dir),
        &head,
        vocab,
        &sha,
    )?;
    assert!(warn.is_none());
    let ph = loaded.expect("valid RMVF must load");
    assert_eq!(ph.block_size, PRUNED_HEAD_BLOCK_SIZE);
    assert_eq!(ph.block_count, 256);
    assert_eq!(ph.token_ids, ids);

    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

#[test]
fn gather_no_requant_dense_quantized_gguf_bit_exact() -> Result<()> {
    let (vocab, k) = (64usize, 256usize);
    let w_f32: Vec<f32> = (0..vocab * k)
        .map(|i| ((i as f32) * 0.137).sin() * 1.1)
        .collect();
    let bias_f32: Vec<f32> = (0..vocab).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let x_f32: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.071).cos() * 0.8).collect();
    let subset: Vec<u32> = vec![63, 7, 19, 0, 42, 31, 5, 58];

    for dev in [Device::Cpu, Device::Gpu] {
        let x = Array::from_slice(&x_f32, &[1, k], dev)?;

        // 1. Dense F32 + bias and BF16 without bias.
        for (dt, with_bias) in [(Dtype::F32, true), (Dtype::BF16, false)] {
            let w = Array::from_slice(&w_f32, &[vocab, k], dev)?.try_astype(dt)?;
            let bias = with_bias
                .then(|| Array::from_slice(&bias_f32, &[vocab], dev)?.try_astype(dt))
                .transpose()?;
            let full_head = Linear::Dense { w, bias };
            let pruned = PrunedDraftHead::from_linear(&full_head, 256, &subset)?;
            assert!(matches!(pruned.head, Linear::Dense { .. }), "dense must stay dense");
            let x_in = x.try_astype(dt)?;
            let full_bits = full_head.forward_with(&x_in, MatmulImpl::Exact)?.to_bits()?;
            let sub_bits = pruned.forward_with(&x_in, MatmulImpl::Exact)?.to_bits()?;
            assert_eq!(sub_bits.len(), subset.len());
            for (j, &tok) in subset.iter().enumerate() {
                assert_eq!(sub_bits[j], full_bits[tok as usize], "dense {dt:?} {dev:?} j={j}");
                assert_eq!(pruned.remap_token(j as u32)?, tok);
            }
            assert!(pruned.remap_token(subset.len() as u32).is_err());
        }

        // 2. MLX affine Quantized (group=64, bits=4) gathered without re-quantising.
        let (packed, sc_bits, bi_bits) =
            reference::quant::quantize(&w_f32, vocab, k, 64, 4, Dtype::F32)
                .map_err(Error::InvalidArgument)?;
        let words = reference::quant::words_per_row(k, 4);
        let sc_f32: Vec<f32> = sc_bits.iter().map(|&b| f32::from_bits(b)).collect();
        let bi_f32: Vec<f32> = bi_bits.iter().map(|&b| f32::from_bits(b)).collect();
        let wq = Array::from_indices(&packed, &[vocab, words], dev)?;
        let scales = Array::from_slice(&sc_f32, &[vocab, k / 64], dev)?;
        let biases = Array::from_slice(&bi_f32, &[vocab, k / 64], dev)?;
        let full_q = Linear::Quantized {
            wq,
            scales,
            biases,
            group: 64,
            bits: 4,
            bias: None,
        };
        let pruned_q = PrunedDraftHead::from_linear(&full_q, 512, &subset)?;
        assert!(
            matches!(pruned_q.head, Linear::Quantized { group: 64, bits: 4, .. }),
            "quantized head must stay quantized without re-quantising"
        );
        let full_bits = full_q.forward_with(&x, MatmulImpl::Exact)?.to_bits()?;
        let sub_bits = pruned_q.forward_with(&x, MatmulImpl::Exact)?.to_bits()?;
        for (j, &tok) in subset.iter().enumerate() {
            assert_eq!(sub_bits[j], full_bits[tok as usize], "quantized {dev:?} j={j}");
        }

        // 3. GGUF Q4_K and Q6_K gathered without re-quantising.
        for (fmt, ty) in [(GgufFormat::Q4K, GgmlType::Q4_K), (GgufFormat::Q6K, GgmlType::Q6_K)] {
            let raw = crate::gguf_quantize::encode(ty, &w_f32, k, 1, None)?;
            let gw = GgufWeight::from_blocks(&raw, fmt, &[vocab, k], dev)?;
            let full_g = Linear::Gguf { w: gw, bias: None };
            let pruned_g = PrunedDraftHead::from_linear(&full_g, 256, &subset)?;
            assert!(
                matches!(pruned_g.head, Linear::Gguf { ref w, .. } if w.format() == fmt),
                "GGUF head must keep format {fmt:?} without re-quantising"
            );
            let full_bits = full_g.forward_with(&x, MatmulImpl::Exact)?.to_bits()?;
            let sub_bits = pruned_g.forward_with(&x, MatmulImpl::Exact)?.to_bits()?;
            for (j, &tok) in subset.iter().enumerate() {
                assert_eq!(sub_bits[j], full_bits[tok as usize], "gguf {fmt:?} {dev:?} j={j}");
            }
        }
    }
    Ok(())
}

/// Minimal single-block `CascadeKv` mock for testing `propose` pruning + grammar/sampled bypass.
struct MockCascadeState {
    meta: CascadeMeta,
}

impl MockCascadeState {
    fn new() -> Self {
        Self { meta: CascadeMeta::new(1) }
    }
}

impl CascadeKv for MockCascadeState {
    fn meta(&self) -> &CascadeMeta {
        &self.meta
    }
    fn meta_mut(&mut self) -> &mut CascadeMeta {
        &mut self.meta
    }
    fn rewind_kv(&mut self, lens: &[usize]) {
        self.meta.lens.clone_from_slice(lens);
    }
    fn arrays(&self) -> Vec<&Array> {
        Vec::new()
    }
}

#[test]
fn propose_pruned_head_remaps_and_bypasses_grammar_and_sampled() -> Result<()> {
    // Build a 16-token vocab:
    // - token 0 = "a", token 1 = "b", token 2 = "c", ..., token 15 = "<|im_end|>"
    let mut toks: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    for i in 3..15 {
        toks.push(format!("t{i}"));
    }
    toks.push("<|im_end|>".into());
    let v = toks.len();
    let eos = (v - 1) as u32;
    let tok = synth_tokenizer(toks)?;
    let trie = VocabByteTrie::build(&tok, &[eos], v)?;

    // Build a 16 x 4 linear head where hidden = [1, 0, 0, 0] produces distinct logits:
    // - Full-vocab winner is token 1 ("b", logit = +9.0), which is NOT in the pruned subset!
    // - Pruned subset is [7, 11, 0, 4] (so subset index j = 1 corresponds to token_id = 11),
    //   and token 11 has logit = +5.0 (highest within the pruned subset).
    let d = 4usize;
    let mut w_vals = vec![0.0f32; v * d];
    for r in 0..v {
        w_vals[r * d] = -2.0;
    }
    w_vals[d] = 9.0;      // "b": full-vocab winner, OUTSIDE pruned subset
    w_vals[2 * d] = 4.0;  // "c": allowed by grammar "b" | "c", OUTSIDE pruned subset
    w_vals[11 * d] = 5.0; // "t11": pruned-subset winner at subset index j = 1
    let full_head = Linear::Dense {
        w: Array::from_slice(&w_vals, &[v, d], Device::Cpu)?,
        bias: None,
    };
    let subset = vec![7u32, 11, 0, 4];
    let pruned = PrunedDraftHead::from_linear(&full_head, 256, &subset)?;
    let h_last = Array::from_slice(&[1.0f32, 0.0, 0.0, 0.0], &[1, 1, d], Device::Cpu)?;

    let run_with = |grammar: Option<(&mut GrammarDraftProbe<'_>, &VocabByteTrie)>,
                    sampling: Option<&DraftSampling<'_>>,
                    ph: Option<&PrunedDraftHead>|
     -> Result<(Vec<u32>, Vec<bool>)> {
        let mut st = MockCascadeState::new();
        let mut used_pruned = Vec::new();
        let mut run = |s: &mut MockCascadeState,
                       _m: usize,
                       h_in: &Array,
                       toks_in: &[u32],
                       mode: DraftLogitsMode<'_>|
         -> Result<(Array, Option<Array>)> {
            s.meta_mut().lens[0] += toks_in.len();
            let h2d = h_in.try_reshape(&[toks_in.len(), d])?;
            let logits = match mode {
                DraftLogitsMode::Skip => None,
                DraftLogitsMode::Full => {
                    used_pruned.push(false);
                    Some(full_head.forward_with(&h2d, MatmulImpl::Exact)?)
                }
                DraftLogitsMode::Pruned(p) => {
                    used_pruned.push(true);
                    Some(p.forward_with(&h2d, MatmulImpl::Exact)?)
                }
            };
            let out = Array::from_slice(&[1.0f32, 0.0, 0.0, 0.0].repeat(toks_in.len()), &[1, toks_in.len(), d], Device::Cpu)?;
            Ok((out, logits))
        };
        let draft = propose(
            &mut run,
            &mut st,
            ProposeArgs {
                vocab_size: v,
                h_last: &h_last,
                verified_tok: 0,
                stop_ids: &[eos],
                max_draft: 1,
                grammar,
                sampling,
                p_min: 0.0,
                pruned_head: ph,
            },
        )?;
        Ok((draft, used_pruned))
    };

    // 1. Greedy + no grammar: uses PrunedDraftHead and remaps subset index j=1 -> token_id 11!
    let (draft_pruned, flags_pruned) = run_with(None, None, Some(&pruned))?;
    assert_eq!(flags_pruned, vec![true], "greedy non-grammar step must use PrunedDraftHead");
    assert_eq!(draft_pruned, vec![11], "subset winner j=1 must remap to token_ids[1]=11");

    // 2. Greedy + active DraftMaskPlan::Multiple grammar ("b" | "c"): MUST bypass to full head!
    let mut sess = GrammarSession::new(
        &compile_gbnf(r#"root ::= "b" | "c""#)?,
        GrammarActivation::OnAnswerStart,
        true,
        v,
    )?;
    let mut probe = sess.draft_probe();
    let (draft_gram, flags_gram) = run_with(Some((&mut probe, &trie)), None, Some(&pruned))?;
    assert_eq!(
        flags_gram,
        vec![false],
        "active DraftMaskPlan::Multiple grammar step must bypass PrunedDraftHead"
    );
    assert_eq!(draft_gram, vec![1], "full head picks grammar-allowed token 1 ('b')");

    // 3. Greedy + dormant grammar: stays on PrunedDraftHead!
    let mut dormant_sess = GrammarSession::new(
        &compile_gbnf(r#"root ::= "b" | "c""#)?,
        GrammarActivation::OnAnswerStart,
        false,
        v,
    )?;
    let mut dormant_probe = dormant_sess.draft_probe();
    let (draft_dormant, flags_dormant) =
        run_with(Some((&mut dormant_probe, &trie)), None, Some(&pruned))?;
    assert_eq!(flags_dormant, vec![true], "dormant grammar step may use PrunedDraftHead");
    assert_eq!(draft_dormant, vec![11]);

    // 4. Non-greedy / sampled request (temperature > 0): MUST bypass to full head!
    let params = SamplerChainParams { temperature: 0.8, top_k: 1, ..SamplerChainParams::default() };
    let sampler_state = SamplerState::new(&params, crate::random::DryBreakers::default(), &[]);
    let ds = DraftSampling { params: &params, state: &sampler_state, seed: 42, base_step: 0 };
    let (draft_sampled, flags_sampled) = run_with(None, Some(&ds), Some(&pruned))?;
    assert_eq!(
        flags_sampled,
        vec![false],
        "non-greedy sampled request (temperature > 0) must bypass PrunedDraftHead"
    );
    assert_eq!(draft_sampled, vec![1], "full head + top_k=1 selects full-vocab winner 1");

    // 5. Direct helper checks for should_bypass / should_bypass_temperature.
    assert!(!PrunedDraftHead::should_bypass(None, None));
    assert!(!PrunedDraftHead::should_bypass(None, Some(DraftMaskPlan::Dormant)));
    assert!(PrunedDraftHead::should_bypass(None, Some(DraftMaskPlan::Multiple)));
    assert!(PrunedDraftHead::should_bypass(Some(&ds), None));
    assert!(!PrunedDraftHead::should_bypass_temperature(0.0));
    assert!(PrunedDraftHead::should_bypass_temperature(0.01));
    assert!(PrunedDraftHead::should_bypass_temperature(f32::NAN));
    Ok(())
}

#[test]
fn tokenizer_sha256_detects_vocab_change() -> Result<()> {
    let t1 = synth_tokenizer(vec!["a".into(), "b".into(), "<|eos|>".into()])?;
    let t2 = synth_tokenizer(vec!["a".into(), "b".into(), "<|eos|>".into()])?;
    let t3 = synth_tokenizer(vec!["b".into(), "a".into(), "<|eos|>".into()])?;
    assert_eq!(tokenizer_sha256(&t1), tokenizer_sha256(&t2));
    assert_ne!(tokenizer_sha256(&t1), tokenizer_sha256(&t3));
    Ok(())
}
