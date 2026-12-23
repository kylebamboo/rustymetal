#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `generate --fuse-adapter DIR` (crates/rustymetal/examples/generate.rs): loads a PEFT adapter and
//! merges it into the dense float base at load (`LoraAdapter::load_into` then
//! `LoraAdapter::merge_attached(model, None)`), leaving `model.adapter = None` and every weight's
//! dtype unchanged; the CLI refuses `--fuse-adapter` beside `--adapter` or `--mtp`, and a
//! quantised base is refused up front by `merge_attached`'s dense-float check.

#[path = "../../examples/generate/main.rs"]
#[allow(dead_code)]
mod generate;

#[allow(unused_imports)]
pub(crate) use crate::moe_synth;

use moe_synth::TmpPath;
use reference::dtype::Dtype;
use reference::rng::Rng;
use rustymetal::lora::{LoraAdapter, LoraConfig, save_merged_checkpoint};
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Projections};
use rustymetal::{Array, Device, Error, safetensors};
use std::ffi::OsStr;
use std::path::Path;
use std::process::{Command, Output};

const V: usize = 700; // matches tests/fixtures/tokenizer_qwen.json's 700-entry vocab
const L: usize = 2;
const D: usize = 32;
const H: usize = 4;
const HKV: usize = 2;
const HD: usize = 8;
const F: usize = 64;
const TOKENS: [u32; 12] = [3, 17, 63, 0, 42, 11, 7, 51, 1, 29, 8, 19];
const BIN: &str = env!("CARGO_BIN_EXE_rustymetal");
const MISSING: &str = "/nonexistent/rustymetal-lora-fuse/model.gguf";

fn bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn logits_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    let cfg = rustymetal::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    bits(&m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap())
}

fn logits_f32(m: &LlamaModel, toks: &[u32]) -> Vec<f32> {
    let cfg = rustymetal::kvcache::KvCacheConfig {
        store_dtype: Some(m.activation_dtype()),
        ..Default::default()
    };
    m.forward(toks, &mut m.new_cache_with(cfg).unwrap(), false).unwrap().to_vec().unwrap()
}

fn row_gap(a: &[f32], b: &[f32], cols: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut worst = 0.0f64;
    for (ra, rb) in a.chunks(cols).zip(b.chunks(cols)) {
        let scale = reference::check::max_finite_f64(rb.iter().map(|&y| f64::from(y).abs())).max(1e-12);
        let ra64: Vec<f64> = ra.iter().map(|&x| f64::from(x)).collect();
        let rb64: Vec<f64> = rb.iter().map(|&y| f64::from(y)).collect();
        let d = reference::check::max_abs_diff_f64(&ra64, &rb64);
        worst = worst.max(d / scale);
    }
    worst
}

/// Write the stripped `tokenizer_qwen.json` fixture (special entries only) so the 700-entry vocab
/// matches `V` and "hi" encodes as ids 74, 75.
fn write_tokenizer(dir: &Path) {
    let fix = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut tj = rustymetal::json::parse_bytes(&std::fs::read(fix.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let rustymetal::json::Json::Object(fields) = &mut tj
        && let Some((_, rustymetal::json::Json::Array(arr))) = fields.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        arr.retain(|t| t.get("special").and_then(|b| b.as_bool()) == Some(true));
    }
    std::fs::write(dir.join("tokenizer.json"), tj.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"bos_token":null,"eos_token":"<|im_end|>"}"#).unwrap();
}

/// A tiny tied-Qwen3 dense float checkpoint (`model.safetensors` + `config.json` + tokenizer).
fn write_dense_model(dir: &Path, dt: Dtype, seed: u64) {
    std::fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{D},"num_hidden_layers":{L},"num_attention_heads":{H},
        "num_key_value_heads":{HKV},"head_dim":{HD},"intermediate_size":{F},"vocab_size":{V},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tokenizer(dir);
    let mut r = Rng::new(seed);
    let mut arrs: Vec<(String, Array)> = vec![];
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        let a = Array::from_slice(&v, shape, Device::Cpu).unwrap();
        arrs.push((name, if dt == Dtype::F32 { a } else { a.astype(dt) }));
    };
    add("model.embed_tokens.weight".into(), &[V, D], 0.5, 0.0);
    for i in 0..L {
        let lp = format!("model.layers.{i}");
        for (n, o, k) in [
            ("q_proj", H * HD, D),
            ("k_proj", HKV * HD, D),
            ("v_proj", HKV * HD, D),
            ("o_proj", D, H * HD),
        ] {
            add(format!("{lp}.self_attn.{n}.weight"), &[o, k], 1.0 / (k as f32).sqrt(), 0.0);
        }
        add(format!("{lp}.self_attn.q_norm.weight"), &[HD], 0.3, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[HD], 0.3, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[F, D], 1.0 / (D as f32).sqrt(), 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[D, F], 1.0 / (F as f32).sqrt(), 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[D], 0.3, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[D], 0.3, 1.0);
    }
    add("model.norm.weight".into(), &[D], 0.3, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

/// A PEFT-layout adapter directory for `model` with non-zero A/B parameters, so any merge moves
/// the base weights visibly.
fn save_nonzero_adapter(model: &LlamaModel, ad_dir: &Path) {
    let mut ad = LoraAdapter::new(model, LoraConfig { r: 2, alpha: 4.0, seed: 7, ..LoraConfig::all_linear() }).unwrap();
    let mut params = ad.params();
    for (k, p) in params.iter_mut().enumerate() {
        let v: Vec<f32> = (0..p.size()).map(|i| (((i + 3 * k) % 11) as f32 - 5.0) * 0.01).collect();
        *p = Array::from_slice(&v, p.shape(), p.device()).unwrap();
    }
    ad.set_params(params).unwrap();
    ad.save(ad_dir).unwrap();
}

#[test]
fn fuse_adapter_matches_adapter_and_merge_into_and_clears_model_adapter() {
    for dt in [Dtype::F32, Dtype::BF16, Dtype::F16] {
        let base = TmpPath::dir("rustymetal-lora-fuse", &format!("base-{dt:?}"));
        let ad_dir = TmpPath::dir("rustymetal-lora-fuse", &format!("ad-{dt:?}"));
        write_dense_model(&base, dt, 101);

        let m0 = LlamaModel::load(&base, Device::Cpu).unwrap();
        let base_bits = logits_bits(&m0, &TOKENS);
        save_nonzero_adapter(&m0, &ad_dir);

        // `--fuse-adapter`: load_into then merge_attached(model, None)
        let mut m_fuse = LlamaModel::load(&base, Device::Cpu).unwrap();
        generate::fuse_adapter_into(&ad_dir, &mut m_fuse).unwrap();
        assert!(m_fuse.adapter.is_none(), "{dt:?}: fuse must leave model.adapter = None");
        assert_eq!(m_fuse.activation_dtype(), dt, "{dt:?}: activation dtype changed");
        let attn = m_fuse.layers[0].attn().unwrap();
        match &attn.qkv {
            Projections::Fused { layer: Linear::Dense { w: qkv, .. }, .. } => {
                assert_eq!(qkv.dtype(), dt, "{dt:?}: qkv weight dtype changed");
            }
            Projections::Separate(parts) => {
                assert_eq!(parts.len(), 3, "{dt:?}: expected 3 separate qkv parts");
                for part in parts {
                    let Linear::Dense { w, .. } = part else {
                        panic!("{dt:?}: expected dense qkv part");
                    };
                    assert_eq!(w.dtype(), dt, "{dt:?}: qkv weight dtype changed");
                }
            }
            _ => panic!("{dt:?}: expected dense fused or separate qkv"),
        }
        let FeedForward::Dense(mlp) = &m_fuse.layers[0].mlp else { panic!("{dt:?}: expected dense mlp") };
        match &mlp.gate_up {
            Projections::Fused { layer: Linear::Dense { w, .. }, .. } => {
                assert_eq!(w.dtype(), dt, "{dt:?}: gate/up weight dtype changed");
            }
            Projections::Separate(parts) => {
                assert_eq!(parts.len(), 2, "{dt:?}: expected 2 separate gate/up parts");
                for part in parts {
                    let Linear::Dense { w, .. } = part else {
                        panic!("{dt:?}: expected dense gate/up part");
                    };
                    assert_eq!(w.dtype(), dt, "{dt:?}: gate/up weight dtype changed");
                }
            }
            _ => panic!("{dt:?}: expected dense fused or separate gate/up"),
        }
        let Linear::Dense { w: down, .. } = &mlp.down else { panic!("{dt:?}: expected dense down") };
        assert_eq!(down.dtype(), dt, "{dt:?}: down weight dtype changed");

        let fused_bits = logits_bits(&m_fuse, &TOKENS);
        assert_ne!(fused_bits, base_bits, "{dt:?}: fuse did not change logits");

        // Reference: load_into + merge_into must be bit-identical to the fuse helper
        let mut m_ref = LlamaModel::load(&base, Device::Cpu).unwrap();
        LoraAdapter::load_into(&ad_dir, &mut m_ref).unwrap();
        let ad = m_ref.adapter.take().unwrap();
        ad.merge_into(&mut m_ref, None).unwrap();
        assert!(m_ref.adapter.is_none());
        assert_eq!(fused_bits, logits_bits(&m_ref, &TOKENS), "{dt:?}: fuse != merge_into");

        // `--adapter` (attached, unmerged) computes the same function: exact in F32
        let mut m_att = LlamaModel::load(&base, Device::Cpu).unwrap();
        LoraAdapter::load_into(&ad_dir, &mut m_att).unwrap();
        if dt == Dtype::F32 {
            let gap = row_gap(&logits_f32(&m_fuse, &TOKENS), &logits_f32(&m_att, &TOKENS), V);
            assert!(gap <= 1e-5, "F32 fused vs attached row gap {gap:.3e} > 1e-5");
        }
    }
}

fn generate_cli(extra: &[&OsStr], model_dir: &Path) -> Output {
    let mut c = Command::new(BIN);
    c.arg("generate").args(["--cpu", "--raw", "--seed", "0"]);
    for a in extra {
        c.arg(a);
    }
    c.arg(model_dir).args(["hi", "4"]).output().unwrap()
}

#[test]
fn cli_fuse_adapter_matches_adapter_and_merged_checkpoint() {
    let base = TmpPath::dir("rustymetal-lora-fuse", "cli-base");
    let ad_dir = TmpPath::dir("rustymetal-lora-fuse", "cli-ad");
    let merged = TmpPath::dir("rustymetal-lora-fuse", "cli-merged");
    write_dense_model(&base, Dtype::F32, 707);
    let m = LlamaModel::load(&base, Device::Cpu).unwrap();
    save_nonzero_adapter(&m, &ad_dir);

    // Standalone merged checkpoint written through `merge_into` (save_merged_checkpoint)
    let mut m2 = LlamaModel::load(&base, Device::Cpu).unwrap();
    LoraAdapter::load_into(&ad_dir, &mut m2).unwrap();
    let ad = m2.adapter.take().unwrap();
    save_merged_checkpoint(&mut m2, &ad, &base, &merged, None).unwrap();

    let fused = generate_cli(&[OsStr::new("--fuse-adapter"), ad_dir.as_os_str()], &base);
    assert!(fused.status.success(), "fuse stderr: {}", String::from_utf8_lossy(&fused.stderr));
    let fused_err = String::from_utf8_lossy(&fused.stderr);
    assert!(fused_err.contains("with fused LoRA adapter"), "stderr: {fused_err}");
    assert!(!fused.stdout.is_empty(), "--fuse-adapter produced no output");

    let attached = generate_cli(&[OsStr::new("--adapter"), ad_dir.as_os_str()], &base);
    assert!(attached.status.success(), "adapter stderr: {}", String::from_utf8_lossy(&attached.stderr));
    assert_eq!(fused.stdout, attached.stdout, "--fuse-adapter output != --adapter output");

    let merged_out = generate_cli(&[], &merged);
    assert!(merged_out.status.success(), "merged stderr: {}", String::from_utf8_lossy(&merged_out.stderr));
    assert_eq!(fused.stdout, merged_out.stdout, "--fuse-adapter output != merged checkpoint output");
}

fn cli(args: &[&str]) -> Output {
    Command::new(BIN).arg("generate").args(args).output().unwrap()
}

#[test]
fn cli_refuses_fuse_adapter_beside_adapter_or_mtp_and_help_lists_it() {
    let help = cli(&["--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("--fuse-adapter DIR"), "help missing --fuse-adapter DIR");

    let beside_adapter: &[&[&str]] = &[
        &["--fuse-adapter", "AD", "--adapter", "BAD", MISSING, "hi", "2"],
        &["--adapter", "BAD", "--fuse-adapter", "AD", MISSING, "hi", "2"],
    ];
    for args in beside_adapter {
        let o = cli(args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains("--fuse-adapter cannot be combined with --adapter"), "{args:?}: {err}");
        assert!(o.stdout.is_empty(), "{args:?}: {}", String::from_utf8_lossy(&o.stdout));
    }

    let beside_mtp: &[&[&str]] = &[
        &["--fuse-adapter", "AD", "--mtp=2", MISSING, "hi", "2"],
        &["--fuse-adapter", "AD", "--mtp", "2", MISSING, "hi", "2"],
        &["--fuse-adapter", "AD", "--mtp", MISSING, "hi", "2"],
    ];
    for args in beside_mtp {
        let o = cli(args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert_eq!(o.status.code(), Some(2), "{args:?}: {err}");
        assert!(err.contains("--mtp cannot be combined with --fuse-adapter"), "{args:?}: {err}");
        assert!(o.stdout.is_empty(), "{args:?}: {}", String::from_utf8_lossy(&o.stdout));
    }

    // `--no-mtp` and `--mtp=0` are allowed beside `--fuse-adapter` (fails later on the missing model)
    for args in [
        ["--fuse-adapter", "AD", "--no-mtp", MISSING, "hi", "2"],
        ["--fuse-adapter", "AD", "--mtp=0", MISSING, "hi", "2"],
    ] {
        let o = cli(&args);
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(!o.status.success());
        assert!(!err.contains("cannot be combined"), "{args:?}: {err}");
    }
}

#[test]
fn quantized_base_is_refused_up_front_by_merge_attached() {
    let q_dir = moe_synth::write(&moe_synth::synth(moe_synth::Spec::qwen3(true), 601), "fuse-q4");
    write_tokenizer(&q_dir);
    let q_ad_dir = TmpPath::dir("rustymetal-lora-fuse", "q-ad");
    {
        let qm = LlamaModel::load(&q_dir, Device::Gpu).unwrap();
        let mut ad = LoraAdapter::new(&qm, LoraConfig::default()).unwrap();
        let mut params = ad.params();
        for p in &mut params {
            *p = Array::from_slice(&vec![0.02f32; p.size()], p.shape(), p.device()).unwrap();
        }
        ad.set_params(params).unwrap();
        ad.save(&q_ad_dir).unwrap();
    }

    // In process: fuse_adapter_into refuses the MLX-quantised base and leaves the weights untouched
    let mut qm = LlamaModel::load(&q_dir, Device::Gpu).unwrap();
    let before = logits_bits(&qm, &TOKENS);
    match generate::fuse_adapter_into(&q_ad_dir, &mut qm) {
        Err(Error::Unsupported(msg)) => assert!(msg.contains("non-quantised dense"), "{msg}"),
        Err(other) => panic!("expected Unsupported, got {other:?}"),
        Ok(()) => panic!("quantised base must be refused"),
    }
    assert!(qm.adapter.is_some(), "failed merge_attached must restore the attached adapter");
    qm.adapter = None;
    assert_eq!(logits_bits(&qm, &TOKENS), before, "failed fuse must not change quantised weights");

    // The unified CLI refuses before generating anything
    let out = Command::new(BIN)
        .args(["generate", "--raw", "--fuse-adapter"])
        .arg(&q_ad_dir)
        .arg(&q_dir)
        .args(["hi", "2"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success());
    assert!(err.contains("LoRA merge_into requires a non-quantised dense"), "stderr: {err}");
    assert!(out.stdout.is_empty(), "refusal must happen before generation: {}", String::from_utf8_lossy(&out.stdout));
}
