#![allow(clippy::unwrap_used)] // test fixtures

use rustymetal::wsp::W0Identity;
use rustymetal::{Array, Device, Dtype, safetensors};
use std::path::Path;

pub const D: usize = 32;
pub const TARGETS: &str = "q_proj,k_proj,v_proj,gate_proj,up_proj";
pub const MODEL_CONFIG: &str = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":32,"vocab_size":64,"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}"#;

pub fn write_model(dir: &Path, full: bool) {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), MODEL_CONFIG).unwrap();
    let vocab: Vec<_> = (b'a'..=b'z')
        .map(char::from)
        .chain((33u8..=96).map(char::from))
        .chain(['Ġ', 'Ċ', '{', '|', '}', '~'])
        .enumerate()
        .map(|(i, c)| format!("{}:{}", rustymetal::json::json_quote(&c.to_string()), i + 1))
        .collect();
    let tokenizer = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{"<unk>":0,{}}},"merges":[]}},
        "pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},
        "decoder":{{"type":"ByteLevel"}},"added_tokens":[]}}"#,
        vocab.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tokenizer).unwrap();
    let mut tensors = Vec::new();
    let mut rng = reference::rng::Rng::new(89);
    let mut put = |name: String, shape: &[usize], norm| {
        let values: Vec<_> = (0..shape.iter().product())
            .map(|_| rng.uniform(-0.12, 0.12) + if norm { 1.0 } else { 0.0 })
            .collect();
        tensors.push((
            name,
            Array::from_slice(&values, shape, Device::Cpu)
                .unwrap()
                .astype(Dtype::BF16),
        ));
    };
    if full {
        put("model.embed_tokens.weight".into(), &[64, D], false);
        put("model.norm.weight".into(), &[D], true);
        put("lm_head.weight".into(), &[64, D], false);
    }
    for layer in 0..2 {
        let prefix = format!("model.layers.{layer}");
        for m in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{prefix}.self_attn.{m}.weight"), &[D, D], false);
        }
        for m in ["gate_proj", "up_proj", "down_proj"] {
            put(format!("{prefix}.mlp.{m}.weight"), &[D, D], false);
        }
        if full {
            for m in ["q_norm", "k_norm"] {
                put(format!("{prefix}.self_attn.{m}.weight"), &[16], true);
            }
            for m in ["input_layernorm", "post_attention_layernorm"] {
                put(format!("{prefix}.{m}.weight"), &[D], true);
            }
        }
    }
    safetensors::save(
        dir.join("model.safetensors"),
        &tensors
            .iter()
            .map(|(n, a)| (n.as_str(), a))
            .collect::<Vec<_>>(),
        &[],
    )
    .unwrap();
}

pub fn columns(rank: usize, replacement: bool) -> Vec<f32> {
    // Use two columns from each four-row Hadamard block before filling in the
    // other two. The protected span at rank four then occupies eight rows.
    // All entries are also exact BF16 values for the CLI bank fixture.
    let blocks = D / 4;
    (0..D)
        .flat_map(|row| {
            (0..rank).map(move |col| {
                let block = (col / 2 + usize::from(replacement)) % blocks;
                let code = col % 2 + 2 * (col / (2 * blocks));
                if row / 4 != block {
                    0.0
                } else if ((row % 4) & code).count_ones().is_multiple_of(2) {
                    0.5
                } else {
                    -0.5
                }
            })
        })
        .collect()
}

pub fn write_bank(
    path: &Path,
    w0: &str,
    entries: &[(u32, &[usize])],
    rank: usize,
    values: &[f32],
    dtype: Dtype,
) {
    let mut tensors = Vec::new();
    let array = Array::from_slice(values, &[D, rank], Device::Cpu)
        .unwrap()
        .astype(dtype);
    let mut manifest = Vec::new();
    for &(id, layers) in entries {
        manifest.push(format!(r#"{{"id":{id},"name":"entry-{id}","rank":{rank},"layers":{layers:?},"ortho_err_f64":0.0}}"#));
        if layers.is_empty() {
            tensors.push((format!("subspace.{id}.readout.U"), &array));
        }
        for &layer in layers {
            tensors.push((format!("subspace.{id}.layer.{layer}.U"), &array));
        }
    }
    let hook = if entries[0].1.is_empty() {
        "readout_pre_norm"
    } else {
        "trunk_layers"
    };
    let manifest = format!("[{}]", manifest.join(","));
    safetensors::save(
        path,
        &tensors
            .iter()
            .map(|(n, a)| (n.as_str(), *a))
            .collect::<Vec<_>>(),
        &[
            ("rustymetal.format", "rmx-subspace-bank-v1"),
            ("w0_sha256", w0),
            ("hidden_size", "32"),
            ("hook_point", hook),
            ("subspaces", &manifest),
        ],
    )
    .unwrap();
}

pub fn w0(dir: &Path) -> String {
    W0Identity::from_safetensors_dir_header_only(dir)
        .unwrap()
        .w0_sha256
}
