#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Inkling 2 (`inkling2` / `inkling2_loop`) T2 bit-exactness (`GPU == CPU == reference`),
//! cache/chunk/decode equivalence, non-equivalent mutation checks, `"inkling2"` GGUF tokenizer,
//! and fail-closed loader/subsystem refusal tests (`docs/FP_CONTRACT_INKLING2.md`).


#[path = "../support/tmp_path.rs"]
mod tmp_path;
use tmp_path::TmpPath;

use rustymetal::finetune::{FullTrainConfig, FullTrainer};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Header, Value};
use rustymetal::gguf_quantize::{
    PlanOverrides, QuantImatrix, QuantType, QuantizeOptions, plan_overridden, quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::imatrix::{CollectOptions, Imatrix, ImatrixCollector, collect_imatrix};
use rustymetal::inkling2::{
    Inkling2Controller, ShortConvWeight, depth_mix, l2_clip_f32, loop_control, shortconv, situ_f32,
    softcap_f32, tanh_f32,
};
use rustymetal::kvcache::{KvCacheConfig, KvQuant, KvUse};
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::nn::{Linear, Projections};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error, MatmulImpl};
use std::path::Path;

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn synth_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

#[derive(Clone)]
struct SynthInklingOpts {
    arch: &'static str,
    loop_passes: u32,
    varying: bool,
    quant_q8: bool,
    weight_bf16: bool,
    final_softcap: f32,
    zero_ctrl_gain: bool,
    sink_scale: f32,
    rel_bias_scale: f32,
    dyn_conv_scale: f32,
    extra_tensor: Option<(&'static str, GgmlType, Vec<usize>)>,
    vocab_unpadded_override: Option<u32>,
    /// Optional override for `(d, h, hkv, hd)` (default `(32, 4, 2, 8)`).
    dims_override: Option<(usize, usize, usize, usize)>,
    /// Optional override for `expert_feed_forward_length` (default `32`).
    im_override: Option<usize>,
    /// Optional `(layer_idx, attn_norm_const, attn_proj_scale)` for overflow atomicity tests.
    attn_norm_override: Option<(usize, f32, f32)>,
    /// Optional override for physical layer count (default `6`).
    n_layers_override: Option<usize>,
    /// Optional override for `(core_start, core_end)` on `inkling2_loop` (default `(2, 4)`).
    core_range_override: Option<(usize, usize)>,
}

impl Default for SynthInklingOpts {
    fn default() -> Self {
        Self {
            arch: "inkling2_loop",
            loop_passes: 3,
            varying: false,
            quant_q8: true,
            weight_bf16: false,
            final_softcap: 30.0,
            zero_ctrl_gain: false,
            sink_scale: 1.0,
            rel_bias_scale: 1.0,
            dyn_conv_scale: 1.0,
            extra_tensor: None,
            vocab_unpadded_override: None,
            dims_override: None,
            im_override: None,
            attn_norm_override: None,
            n_layers_override: None,
            core_range_override: None,
        }
    }
}

fn encode_tensor_bytes(vals: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| {
                let b = reference::dtype::Dtype::BF16.store(v) as u16;
                b.to_le_bytes()
            })
            .collect(),
        GgmlType::Q8_0 => {
            let mut out = Vec::with_capacity((vals.len() / 32) * 34);
            for block in vals.as_chunks::<32>().0 {
                let amax = reference::check::max_finite_f32(block.iter().map(|&v| v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                let d_f16 = reference::dtype::Dtype::F16.store(d) as u16;
                out.extend_from_slice(&d_f16.to_le_bytes());
                for &v in block {
                    let q = (v * id).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
            out
        }
        other => vec![0u8; (vals.len() / other.block_size()) * other.type_size()],
    }
}

fn write_synth_inkling_gguf(path: &Path, o: &SynthInklingOpts) {
    let arch = o.arch;
    let (d, h, hkv, hd) = o.dims_override.unwrap_or((32, 4, 2, 8));
    let (d_rel, rel_ext, swa_w) = (4usize, 8usize, 4usize);
    let (n_layers, res_blk, k_conv) = (o.n_layers_override.unwrap_or(6usize), 2usize, 4usize);
    let (core_start, core_end) = o.core_range_override.unwrap_or((2usize, 4usize));
    let (n_exp, top_k, im) = (4usize, 2usize, o.im_override.unwrap_or(32usize));
    let (v_pad, v_unpad_real) = (64usize, 50usize);
    let v_unpad_meta = o.vocab_unpadded_override.unwrap_or(v_unpad_real as u32);
    let is_swa: Vec<bool> = (0..n_layers).map(|i| i % 2 == 0).collect();

    let tok_strs: Vec<String> = (0..v_unpad_real)
        .map(|i| match i {
            45 => "<|message_system|>".into(),
            46 => "<|message_user|>".into(),
            47 => "<|message_model|>".into(),
            48 => "<|content_text|>".into(),
            49 => "<|content_model_end_sampling|>".into(),
            _ => format!("t{i}"),
        })
        .collect();
    let tok_types: Vec<i32> = (0..v_unpad_real).map(|i| if i >= 45 { 3 } else { 1 }).collect();

    let k = |s: &str| format!("{arch}.{s}");
    let mut md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        ("general.name".into(), Value::String("synth-inkling2".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::Array(ArrayValue::U32(vec![h as u32; n_layers]))),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(vec![hkv as u32; n_layers]))),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("attention.key_length_swa"), Value::U32(hd as u32)),
        (k("attention.value_length_swa"), Value::U32(hd as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("rope.dimension_count"), Value::U32(0)),
        (k("vocab_size"), Value::U32(v_pad as u32)),
        (k("vocab_size_unpadded"), Value::U32(v_unpad_meta)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(im as u32)),
        (k("expert_weights_scale"), Value::F32(8.0)),
        (k("activation.situ_beta"), Value::F32(4.0)),
        (k("activation.situ_linear_beta"), Value::F32(25.0)),
        (k("attn_res.block_size"), Value::U32(res_blk as u32)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("final_logit_softcapping"), Value::F32(o.final_softcap)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.relative_length"), Value::U32(d_rel as u32)),
        (k("attention.relative_extent"), Value::U32(rel_ext as u32)),
        (k("attention.qk_clip"), Value::F32(6.0)),
        (k("attention.relative_clip"), Value::F32(3.0)),
        (k("attention.log_scale_floor"), Value::U32(3)),
        (k("attention.log_scale_alpha"), Value::F32(0.25)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("inkling2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(49)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(false)),
    ];
    if arch == "inkling2_loop" {
        md.extend([
            (k("loop.start"), Value::U32(core_start as u32)),
            (k("loop.end"), Value::U32(core_end as u32)),
            (k("loop.count"), Value::U32(o.loop_passes)),
            (k("loop.gate_rank"), Value::U32(4)),
        ]);
        if o.varying {
            md.push((k("loop.varying"), Value::Bool(true)));
        }
    }

    let w_ty = if o.quant_q8 {
        GgmlType::Q8_0
    } else if o.weight_bf16 {
        GgmlType::BF16
    } else {
        GgmlType::F32
    };
    let f_ty = if o.weight_bf16 { GgmlType::BF16 } else { GgmlType::F32 };

    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals = if name.ends_with("norm.weight") {
            if let Some((li, norm_c, _)) = o.attn_norm_override
                && name == format!("blk.{li}.attn_norm.weight")
            {
                vec![norm_c; n_el]
            } else {
                synth_vals(n_el, seed, 0.2).into_iter().map(|v| 1.0 + v).collect()
            }
        } else if scale == 0.0 {
            vec![0.0f32; n_el]
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes = encode_tensor_bytes(&vals, ty);
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };

    add("token_embd.weight".into(), w_ty, vec![d, v_pad], 0.5);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("output_res_query.weight".into(), GgmlType::F32, vec![d], 0.6);
    add("output.weight".into(), w_ty, vec![d, v_pad], 0.4);

    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let ext = if swa { swa_w } else { rel_ext };
        let proj_mul = o.attn_norm_override.filter(|&(li, _, _)| li == i).map_or(1.0, |(_, _, s)| s);
        add(p("attn_q.weight"), w_ty, vec![d, h * hd], 0.4 * proj_mul);
        add(p("attn_k.weight"), w_ty, vec![d, hkv * hd], 0.4 * proj_mul);
        add(p("attn_v.weight"), w_ty, vec![d, hkv * hd], 0.4 * proj_mul);
        add(p("attn_output.weight"), f_ty, vec![h * hd, d], 0.4);
        add(p("attn_gate.weight"), w_ty, vec![d, h * hd], 0.5 * proj_mul);
        add(p("attn_rel.weight"), w_ty, vec![d, h * d_rel], 0.5 * proj_mul);
        add(p("attn_sink_proj.weight"), w_ty, vec![d, h], 0.7 * o.sink_scale * proj_mul);
        add(p("attn_q_clip.weight"), GgmlType::F32, vec![hd, h], 1.2);
        add(p("attn_rel_clip.weight"), GgmlType::F32, vec![d_rel, h], 1.2);
        add(p("attn_rel_bias.weight"), GgmlType::F32, vec![d_rel, ext], 0.9 * o.rel_bias_scale);
        add(p("attn_k_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_v_conv.weight"), GgmlType::F32, vec![k_conv, hkv * hd], 0.35);
        add(p("attn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        add(p("ffn_post_conv.weight"), GgmlType::F32, vec![k_conv, d], 0.35);
        if swa {
            add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        } else {
            add(p("attn_q_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_v_inp_norm.weight"), GgmlType::F32, vec![d], 1.0);
            add(p("attn_k_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5 * o.dyn_conv_scale);
            add(p("attn_v_conv_proj.weight"), w_ty, vec![d, k_conv * hkv], 0.5 * o.dyn_conv_scale);
        }
        if i > 0 {
            let dims = if swa { vec![d] } else { vec![d, 3] };
            add(p("attn_res_query.weight"), GgmlType::F32, dims, 0.6);
        }
        add(p("ffn_res_query.weight"), GgmlType::F32, vec![d], 0.6);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.8);
        add(p("exp_probs_b.bias"), GgmlType::F32, vec![n_exp], 0.15);
        add(p("ffn_gate_up_exps.weight"), w_ty, vec![d, 2 * im, n_exp], 0.45);
        add(p("ffn_down_exps.weight"), w_ty, vec![im, d, n_exp], 0.45);
    }

    if arch == "inkling2_loop" {
        let rank = 4usize;
        for ip in core_start..core_end {
            let p = |s: &str| format!("blk.{ip}.{s}");
            add(p("loop_msg_query.weight"), GgmlType::F32, vec![d, 4], 0.7);
            for nm in ["q", "k", "v", "ffn"] {
                add(p(&format!("loop_{nm}_ctrl_down.weight")), f_ty, vec![2 * d, rank], 0.5);
                let g_scale = if o.zero_ctrl_gain { 0.0 } else { 0.8 };
                add(p(&format!("loop_{nm}_ctrl_gain.weight")), f_ty, vec![rank, d], g_scale);
                add(p(&format!("loop_{nm}_ctrl_forget.weight")), f_ty, vec![rank, d], 0.5);
            }
        }
    }

    if let Some((ename, ety, edims)) = &o.extra_tensor {
        add((*ename).to_string(), *ety, edims.clone(), 0.2);
    }

    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}

mod adapters;
mod depth_probe;
mod grad_checkpoint;
mod loop_and_refusals;
mod loop_aux_and_guards;
mod primitives;

mod hf_mixed;

#[path = "../support/sidecar.rs"]
mod sidecar;

#[test]
fn sidecar_inkling2_padded_vocab_greedy_and_virtual_conv_rollback_parity() -> rustymetal::Result<()> {
    let tmp = TmpPath::dir("rustymetal_inkling2", "sidecar");
    let path = tmp.join("inkling.gguf");
    write_synth_inkling_gguf(&path, &SynthInklingOpts { quant_q8: false, ..Default::default() });
    let prompt = &[1, 2, 3, 4, 5, 6];
    sidecar::train_and_verify(
        &path, &tmp.join("draft"), rustymetal::hf_to_gguf::OutputQuant::Q4K, prompt,
    )?;
    let model = Gguf::open(path, Device::Cpu)?.load_model()?;
    let eval = |cache: &rustymetal::nn::KvCache, logits: &Array| -> rustymetal::Result<()> {
        let mut roots = cache.arrays();
        roots.push(logits);
        rustymetal::eval(&roots)
    };
    let draft = [7, 8, 9, 10];
    for keep in 1..draft.len() {
        let mut cache = model.new_cache();
        let pre = model.forward(prompt, &mut cache, true)?;
        eval(&cache, &pre)?;
        let verified = cache.forward_speculative(&model, &draft)?;
        eval(&cache, &verified)?;
        cache.truncate_speculative(prompt.len() + keep)?;
        assert_eq!(cache.len(), prompt.len() + keep);
        let next = model.forward(&[11], &mut cache, true)?;
        eval(&cache, &next)?;

        let mut baseline = model.new_cache();
        for input in [prompt.as_slice(), &draft[..keep]] {
            let logits = model.forward(input, &mut baseline, true)?;
            eval(&baseline, &logits)?;
        }
        let expected = model.forward(&[11], &mut baseline, true)?;
        eval(&baseline, &expected)?;
        assert_eq!(expected.to_bits()?, next.to_bits()?, "kept {keep} rows");

        let tokens: Vec<u32> = prompt
            .iter()
            .chain(&draft[..keep])
            .copied()
            .chain([11])
            .collect();
        let conv = |ca: &rustymetal::nn::KvCache| {
            use rustymetal::kvcache::rewind::{capture_turn_checkpoint, kv_quant_tag};
            capture_turn_checkpoint(ca, &tokens, None, 0, kv_quant_tag(ca.config()))
                .map(|ck| ck.inkling2_conv)
        };
        assert_eq!(conv(&cache)?, conv(&baseline)?, "kept {keep} rows");
    }
    Ok(())
}

#[test]
fn sidecar_artifacts_reject_invalid_metadata_and_shortlist_tables() -> rustymetal::Result<()> {
    use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
    use rustymetal::mtp::PrunedDraftHeadMode;
    use rustymetal::mtp::pruned_head::{RMVF_HEADER_BYTES, encode_rmvf};
    use rustymetal::mtp::sidecar::{SidecarDraftHead, train::TrainOptions};
    use rustymetal::nn::draft_checkpoint::{DRAFT_HEAD_ARCH, DraftField};

    let tmp = TmpPath::dir("rustymetal_inkling2", "sidecar-boundaries");
    // With one metadata pair, truncation reaches the architecture value reader.
    let (header, _) = rustymetal::gguf_write::header_bytes(
        &[("general.architecture".into(), Value::String(DRAFT_HEAD_ARCH.into()))],
        &[],
    )?;
    let marker = DRAFT_HEAD_ARCH.as_bytes();
    let start = header.windows(marker.len()).position(|bytes| bytes == marker).unwrap();
    let truncated = tmp.join("truncated.gguf");
    std::fs::write(&truncated, &header[..start + marker.len() - 1]).unwrap();
    let result = SidecarDraftHead::recognizes(&truncated);
    assert!(
        matches!(&result, Err(Error::Format(msg)) if msg.contains("value of \"general.architecture\"")),
        "{result:?}"
    );

    let target_path = tmp.join("target.gguf");
    write_synth_inkling_gguf(&target_path, &SynthInklingOpts::default());
    let file = Gguf::open(target_path, Device::Cpu)?;
    let tok = Tokenizer::from_gguf(&file)?;
    let target = file.load_model()?;
    let digest = rustymetal::mtp::pruned_head_tokenizer_sha256(&tok);
    let mut checkpoint = rustymetal::lora::train_draft_head(
        &target,
        digest,
        &[vec![1, 2, 3, 4, 5, 6]],
        TrainOptions {
            steps: 1,
            top_k: 8,
            shortlist_k: 0,
            ..Default::default()
        },
    )?;
    let load = |path: &Path, mode| SidecarDraftHead::load(path, &target, &tok, mode, None);
    for (format, quant) in [("safe", OutputQuant::Bf16), ("gguf", OutputQuant::Q8)] {
        let out = tmp.join(format);
        save_draft_head(&out, &checkpoint, quant)?;
        assert!(SidecarDraftHead::recognizes(&out)?);
        let weight_bytes = load(&out, None)?.weight_bytes();
        for (case, key, bad) in [
            ("arch", "target_arch", DraftField::Text("llama".into())),
            (
                "width",
                "target_hidden_size",
                DraftField::Size(target.config.hidden_size + 1),
            ),
            (
                "width-type",
                "target_hidden_size",
                DraftField::Text(target.config.hidden_size.to_string()),
            ),
            (
                "padded-vocab",
                "vocab_size_unpadded",
                DraftField::Size(target.config.vocab_size),
            ),
        ] {
            let idx = checkpoint
                .fields
                .iter()
                .position(|(name, _)| *name == key)
                .unwrap();
            let original = std::mem::replace(&mut checkpoint.fields[idx].1, bad);
            let artifact = tmp.join(format!("{format}-{case}"));
            save_draft_head(&artifact, &checkpoint, quant)?;
            checkpoint.fields[idx].1 = original;
            assert!(SidecarDraftHead::recognizes(&artifact)?);
            let expected = format!("draft head: {key} mismatch");
            let result = load(&artifact, None);
            assert!(
                matches!(&result, Err(Error::InvalidArgument(msg)) if msg == &expected),
                "{format} {case}: {:?}", result.err()
            );
        }

        if quant == OutputQuant::Q8 {
            continue;
        }

        // The tokenizer has 50 entries while Inkling's target LM head is padded to 64 rows.
        let vocab = u32::try_from(tok.vocab_size()).unwrap();
        assert!((vocab as usize) < target.config.vocab_size);
        let table = out.join("mtp_vocab_freq.bin");
        let valid = encode_rmvf(vocab, digest, &[0, vocab - 1]);
        std::fs::write(&table, &valid).unwrap();
        assert!(load(&out, None)?.weight_bytes() > weight_bytes);
        for (bytes, diagnostic) in [
            (valid[..RMVF_HEADER_BYTES - 1].to_vec(), "header truncated"),
            (encode_rmvf(vocab, digest, &[0, 0]), "duplicate token_id 0"),
            (encode_rmvf(vocab, digest, &[0, vocab]), ">= vocab_size"),
        ] {
            std::fs::write(&table, bytes).unwrap();
            for mode in [None, Some(PrunedDraftHeadMode::Auto)] {
                let result = load(&out, mode);
                assert!(
                    matches!(&result, Err(Error::Format(msg)) if msg.contains(diagnostic)),
                    "expected {diagnostic}: {:?}", result.err()
                );
            }
            assert_eq!(
                load(&out, Some(PrunedDraftHeadMode::Off))?.weight_bytes(),
                weight_bytes
            );
        }
        std::fs::remove_file(&table).unwrap();

        let weights = out.join("model.safetensors");
        let bytes = std::fs::read(&weights).unwrap();
        std::fs::write(&weights, &bytes[..9]).unwrap();
        assert!(SidecarDraftHead::recognizes(&out)?);
        assert!(matches!(
            load(&out, None),
            Err(Error::Format(msg)) if msg.contains("header extends past the end of the file")
        ));
        std::fs::write(
            out.join("config.json"),
            r#"{"general.architecture":"rustymetal.draft_head","#,
        )
        .unwrap();
        assert!(matches!(
            SidecarDraftHead::recognizes(&out),
            Err(Error::Format(msg)) if msg.contains("JSON error at byte")
        ));
    }
    Ok(())
}

#[test]
fn sidecar_aligned_q4k_export_matches_reference_and_refuses_hadamard() -> rustymetal::Result<()> {
    use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
    use rustymetal::mtp::sidecar::{SidecarDraftHead, train::TrainOptions};

    let tmp = TmpPath::dir("rustymetal_inkling2", "sidecar-q4k");
    let target_path = tmp.join("target.gguf");
    write_synth_inkling_gguf(&target_path, &SynthInklingOpts {
        quant_q8: false,
        weight_bf16: true,
        dims_override: Some((256, 8, 2, 32)),
        ..Default::default()
    });
    let file = Gguf::open(target_path, Device::Cpu)?;
    let tok = Tokenizer::from_gguf(&file)?;
    let mut target = file.load_model()?;
    target.exec_mode = rustymetal::ExecMode::Exact;
    let checkpoint = rustymetal::lora::train_draft_head(
        &target,
        rustymetal::mtp::pruned_head_tokenizer_sha256(&tok),
        &[vec![1, 2, 3, 4, 5, 6]],
        TrainOptions { steps: 1, top_k: 8, shortlist_k: 0, ..Default::default() },
    )?;
    let out = tmp.join("draft");
    save_draft_head(&out, &checkpoint, OutputQuant::Q4K)?;
    let file = Gguf::open(out.join("model.gguf"), Device::Cpu)?;
    assert_eq!(file.tensors().len(), 9);
    for info in file.tensors() {
        let expected = if info.name == "draft_norm.weight" { GgmlType::BF16 } else { GgmlType::Q4_K };
        assert_eq!(info.ty, expected, "{}", info.name);
    }
    let (_, q) = checkpoint.weights.iter().find(|(name, _)| *name == "attn_q.weight").unwrap();
    let reference = reference::gguf_quant::quantize(
        reference::gguf::GgufFormat::Q4K, &q.try_slice(0, 0, 1)?.to_vec()?, None,
    ).unwrap();
    let packed = file.raw_bytes("attn_q.weight")?;
    assert_eq!(reference.len(), file.info("attn_q.weight").unwrap().row_bytes());
    assert_eq!(&packed[..reference.len()], &reference);
    let head = SidecarDraftHead::load(&out, &target, &tok, None, None)?;
    sidecar::verify(&head, &target, &[1, 2, 3, 4, 5, 6])?;

    let mut metadata = file.header().metadata.clone();
    metadata.push(("prism.hadamard.version".into(), Value::U32(1)));
    let specs = file.tensors().iter().map(|t| TensorSpec {
        name: t.name.clone(), ty: t.ty, dims: t.dims.clone(),
    }).collect();
    let mut writer = GgufWriter::new(Vec::new(), &metadata, specs)?;
    for t in file.tensors() {
        writer.write_tensor(&file.raw_bytes(&t.name)?)?;
    }
    let folded = tmp.join("folded.gguf");
    std::fs::write(&folded, writer.finish()?).unwrap();
    assert!(SidecarDraftHead::recognizes(&folded)?);
    assert!(matches!(
        SidecarDraftHead::load(&folded, &target, &tok, None, None),
        Err(Error::Unsupported(msg)) if msg ==
            "GGUF file with Hadamard-folded weights (prism.hadamard.*): the input rotation is not implemented"
    ));
    Ok(())
}

#[test]
fn sidecar_glm5_rank_three_prompt_verify_and_rollback() -> rustymetal::Result<()> {
    use rustymetal::glm5::model::Glm5Mixer;
    use rustymetal::glm5::{Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm};
    use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
    use rustymetal::mtp::sidecar::{SidecarDraftHead, SidecarState, train::TrainOptions};

    let tmp = TmpPath::dir("rustymetal_glm5", "sidecar");
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny/model.gguf");
    let prompt = &[1, 2, 3, 4, 5, 6];
    let file = Gguf::open(path, Device::Cpu)?;
    let mut model = file.load_model()?;
    model.exec_mode = rustymetal::ExecMode::Exact;
    // The numerical fixture has model weights only. Supply a tokenizer for the
    // sidecar provenance check while exercising the target with fixed token IDs.
    let vocab = model.config.vocab_size;
    let tok = Tokenizer::from_gguf_header(&Header {
        version: 3,
        alignment: 32,
        data_start: 0,
        tensors: vec![],
        metadata: vec![
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(
                (0..vocab).map(|id| format!("t{id}")).collect(),
            ))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ],
    })?;
    let checkpoint = rustymetal::lora::train_draft_head(
        &model,
        rustymetal::mtp::pruned_head_tokenizer_sha256(&tok),
        &[prompt.to_vec()],
        TrainOptions { steps: 1, top_k: 8, shortlist_k: 0, ..Default::default() },
    )?;
    let out = tmp.join("head");
    save_draft_head(&out, &checkpoint, OutputQuant::Bf16)?;
    let head = SidecarDraftHead::load(&out, &model, &tok, None, None)?;
    sidecar::verify(&head, &model, prompt)?;

    let mut cache = model.new_cache();
    cache.set_mtp_capture(true);
    let eval = |cache: &rustymetal::nn::KvCache, logits: &Array| {
        let mut roots = cache.arrays();
        roots.push(logits);
        rustymetal::eval(&roots)
    };
    let prefill = model.forward(prompt, &mut cache, true)?;
    eval(&cache, &prefill)?;
    let width = model.config.hidden_size;
    assert_eq!(cache.take_mtp_hidden().unwrap().shape(), &[1, prompt.len(), width]);
    let verify = cache.forward_speculative(&model, &[7, 8, 9])?;
    eval(&cache, &verify)?;
    assert_eq!(cache.take_mtp_hidden().unwrap().shape(), &[1, 3, width]);
    cache.truncate_speculative(prompt.len() + 1)?;
    let actual = model.forward(&[10], &mut cache, true)?;
    eval(&cache, &actual)?;

    let mut plain = model.new_cache();
    let prefill = model.forward(prompt, &mut plain, true)?;
    eval(&plain, &prefill)?;
    let kept = model.forward(&[7], &mut plain, true)?;
    eval(&plain, &kept)?;
    let expected = model.forward(&[10], &mut plain, true)?;
    eval(&plain, &expected)?;
    assert_eq!(bits(&actual.to_vec()?), bits(&expected.to_vec()?));

    let mut state = SidecarState::default();
    for shape in [vec![1, 2, 2, width], vec![2, width + 1]] {
        let malformed = Array::scalar(0.0, Device::Cpu)?.try_broadcast_to(&shape)?;
        let err = head.advance_verified(&model, &mut state, prompt.len(), &malformed, &[7]);
        assert!(matches!(err, Err(Error::InvalidArgument(msg)) if msg == format!(
            "draft head: expected hidden rows [T, {width}] or [1, T, {width}], got {shape:?}"
        )));
    }

    // Reuse a DSA layer to construct an MTP head. Validation should refuse it before
    // evaluating any weights or consuming its four-dimensional capture.
    let glm5 = model.glm5.as_mut().unwrap();
    let dsa_layer = glm5.layers.iter().position(|l| matches!(l.mixer, Glm5Mixer::Dsa(_))).unwrap();
    let layer = glm5.layers.swap_remove(dsa_layer);
    let Glm5Mixer::Dsa(dsa) = layer.mixer else { unreachable!() };
    glm5.mtp = Some(Box::new(Glm5MtpHead { blocks: vec![Glm5MtpBlock {
        enorm: layer.input_norm.clone(),
        hnorm: Glm5MtpHnorm::MultiStream {
            weight: Array::scalar(1.0, Device::Cpu)?.try_broadcast_to(&[2, width])?,
            eps: 1e-5,
        },
        eh_proj: dsa.o_proj.clone(),
        input_norm: layer.input_norm,
        dsa: *dsa,
        post_attn_norm: layer.post_attn_norm,
        mlp: layer.mlp,
        head_norm: None,
        head_proj: None,
    }] }));
    assert!(matches!(
        SidecarDraftHead::validate_target(&model, cache.config()),
        Err(Error::Unsupported(msg)) if msg ==
            "--draft-head target does not support sidecar verification in this KV mode"
    ));
    Ok(())
}
