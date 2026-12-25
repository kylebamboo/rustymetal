//! Small heterogeneous Gemma 4 GGUF shared by the SWA cache and attention suites.

use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use std::path::Path;

pub(crate) fn write_gemma4_ring_fixture_window(p: &Path, with_shared: bool, window: u32) {
    let (d, im, h, hd_swa, hd_glo, n_layers, vocab) = (32, 32, 2, 64, 64, 4, 32);
    let (shared, d_ple) = if with_shared { (2, 8) } else { (0, 0) };
    let is_swa = vec![true, false, true, false];
    let hkv = if with_shared {
        vec![2u32, 1, 0, 0]
    } else {
        vec![2u32, 1, 2, 1]
    };
    let mut md = vec![
        (
            "general.architecture".into(),
            Value::String("gemma4".into()),
        ),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(4096)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        (
            "gemma4.feed_forward_length".into(),
            Value::Array(ArrayValue::I32(
                (0..n_layers)
                    .map(|i| {
                        if i < n_layers - shared {
                            im as i32
                        } else {
                            (2 * im) as i32
                        }
                    })
                    .collect(),
            )),
        ),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        (
            "gemma4.attention.head_count_kv".into(),
            Value::Array(ArrayValue::U32(hkv.clone())),
        ),
        (
            "gemma4.attention.key_length".into(),
            Value::U32(hd_glo as u32),
        ),
        (
            "gemma4.attention.value_length".into(),
            Value::U32(hd_glo as u32),
        ),
        (
            "gemma4.attention.key_length_swa".into(),
            Value::U32(hd_swa as u32),
        ),
        (
            "gemma4.attention.value_length_swa".into(),
            Value::U32(hd_swa as u32),
        ),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        (
            "gemma4.attention.layer_norm_rms_epsilon".into(),
            Value::F32(1e-6),
        ),
        ("gemma4.attention.sliding_window".into(), Value::U32(window)),
        (
            "gemma4.attention.sliding_window_pattern".into(),
            Value::Array(ArrayValue::Bool(is_swa.clone())),
        ),
        (
            "gemma4.attention.shared_kv_layers".into(),
            Value::U32(shared as u32),
        ),
        (
            "gemma4.embedding_length_per_layer_input".into(),
            Value::U32(d_ple as u32),
        ),
        ("gemma4.final_logit_softcapping".into(), Value::F32(30.0)),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        (
            "tokenizer.ggml.tokens".into(),
            Value::Array(ArrayValue::String(
                (0..vocab).map(|i| format!("t{i}")).collect(),
            )),
        ),
    ];
    if !with_shared {
        md.retain(|(key, _)| key != "gemma4.embedding_length_per_layer_input");
    }
    let mut r = Rng::new(501);
    let mut specs = Vec::new();
    let mut blobs = Vec::new();
    let mut push = |name: String, dims: Vec<usize>, center: f32| {
        let n: usize = dims.iter().product();
        blobs.push(
            (0..n)
                .flat_map(|_| (center + r.uniform(-0.2, 0.2)).to_le_bytes())
                .collect::<Vec<_>>(),
        );
        specs.push(TensorSpec {
            name,
            ty: GgmlType::F32,
            dims,
        });
    };
    push("token_embd.weight".into(), vec![d, vocab], 0.0);
    push("output_norm.weight".into(), vec![d], 1.0);
    if with_shared {
        push(
            "per_layer_token_embd.weight".into(),
            vec![n_layers * d_ple, vocab],
            0.0,
        );
        push(
            "per_layer_model_proj.weight".into(),
            vec![d, n_layers * d_ple],
            0.0,
        );
        push("per_layer_proj_norm.weight".into(), vec![d_ple], 1.0);
    }
    for i in 0..n_layers {
        let nm = |s: &str| format!("blk.{i}.{s}");
        let hd = if is_swa[i] { hd_swa } else { hd_glo };
        let fi = if i < n_layers - shared { im } else { 2 * im };
        push(nm("attn_norm.weight"), vec![d], 1.0);
        push(nm("attn_q.weight"), vec![d, h * hd], 0.0);
        if i < n_layers - shared {
            let hk = hkv[i] as usize;
            push(nm("attn_k.weight"), vec![d, hk * hd], 0.0);
            push(nm("attn_v.weight"), vec![d, hk * hd], 0.0);
            push(nm("attn_k_norm.weight"), vec![hd], 1.0);
        }
        push(nm("attn_output.weight"), vec![h * hd, d], 0.0);
        push(nm("attn_q_norm.weight"), vec![hd], 1.0);
        push(nm("post_attention_norm.weight"), vec![d], 1.0);
        push(nm("ffn_norm.weight"), vec![d], 1.0);
        push(nm("ffn_gate.weight"), vec![d, fi], 0.0);
        push(nm("ffn_up.weight"), vec![d, fi], 0.0);
        push(nm("ffn_down.weight"), vec![fi, d], 0.0);
        push(nm("post_ffw_norm.weight"), vec![d], 1.0);
        if with_shared {
            push(nm("inp_gate.weight"), vec![d, d_ple], 0.0);
            push(nm("proj.weight"), vec![d_ple, d], 0.0);
            push(nm("post_norm.weight"), vec![d], 1.0);
        }
        push(nm("layer_output_scale.weight"), vec![1], 0.9);
    }
    let mut w = GgufWriter::new(std::fs::File::create(p).unwrap(), &md, specs).unwrap();
    for b in &blobs {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}
