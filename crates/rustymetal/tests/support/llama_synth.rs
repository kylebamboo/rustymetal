//! Synthetic dense Llama GGUF (`generated` by integration tests that need a small generic
//! architecture model; 3 layers, d=32, im=64, h=4, hkv=2, hd=8, vocab=64, F32 weights).
use rustymetal::gguf::{GgmlType, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use std::path::Path;

pub const LLAMA_VOCAB: usize = 64;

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

pub fn write_synth_llama_gguf(path: &Path) {
    let (d, im, h, hkv, hd, n_layers, vocab) = (32usize, 64usize, 4usize, 2usize, 8usize, 3usize, LLAMA_VOCAB);
    let k = |s: &str| format!("llama.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("general.name".into(), Value::String("synth-llama".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(256)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::U32(hkv as u32)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 700u64;
    let mut add = |name: String, dims: Vec<usize>, scale: f32| {
        seed += 1;
        let n_el: usize = dims.iter().product();
        let vals: Vec<f32> = if name.ends_with("norm.weight") {
            synth_vals(n_el, seed, 0.25).into_iter().map(|v| 1.0 + v).collect()
        } else {
            synth_vals(n_el, seed, scale)
        };
        let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
    };
    add("token_embd.weight".into(), vec![d, vocab], 0.35);
    add("output_norm.weight".into(), vec![d], 1.0);
    add("output.weight".into(), vec![d, vocab], 0.35);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), vec![d], 1.0);
        add(p("attn_q.weight"), vec![d, h * hd], 0.4);
        add(p("attn_k.weight"), vec![d, hkv * hd], 0.4);
        add(p("attn_v.weight"), vec![d, hkv * hd], 0.4);
        add(p("attn_output.weight"), vec![h * hd, d], 0.4);
        add(p("ffn_norm.weight"), vec![d], 1.0);
        add(p("ffn_gate.weight"), vec![d, im], 0.4);
        add(p("ffn_up.weight"), vec![d, im], 0.4);
        add(p("ffn_down.weight"), vec![im, d], 0.4);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let file = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &md, specs).unwrap();
    for (_, bytes) in &entries {
        w.write_tensor(bytes).unwrap();
    }
    w.finish().unwrap();
}
