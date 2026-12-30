//! End-to-end `dpo-train` CLI tests for Slice T2:
//! - Byte-identical saved checkpoints ON vs OFF (cached ref & `--no-ref-cache`, `accum=1` & `accum=2`).
//! - `crate::json::parse` validation of every JSONL line including DPO `chosen_logp_delta`,
//!   `rejected_logp_delta`, `margin` on `micro_batch`, T1 periodic + final `checkpoint_write`, and `run_end`.
//! - GPU `--trace-kernels --trace-kernels-steps 2..=2` verifying ref-cache precompute & step 1 are
//!   excluded and per-step `kernel_trace_active` stamps match.

use crate::tmp_path::TmpPath;
use reference::rng::Rng;
use rustymetal::json::{self, Json};
use rustymetal::lora::{OPTIMIZER_STATE_FILE, WEIGHTS_FILE};
use rustymetal::{Array, Device, Dtype, safetensors};
use std::fs;
use std::path::Path;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn run_cmd(args: &[&str]) -> (Option<i32>, String, String) {
    let out = Command::new(bin()).args(args).output().unwrap();
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn write_tiny_disk_model(dir: &Path, seed: u64) {
    let (v, d, h, hkv, hd, f, l) = (64usize, 64usize, 4usize, 2usize, 32usize, 128usize, 1usize);
    fs::create_dir_all(dir).unwrap();
    let cfg = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{l},"num_attention_heads":{h},"num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":1000000.0,"tie_word_embeddings":false}}"#
    );
    fs::write(dir.join("config.json"), cfg).unwrap();
    let mut vocab = vec![r#""<unk>":0"#.to_string(), r#"" ":1"#.to_string()];
    for (idx, ch) in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789".chars().enumerate() {
        vocab.push(format!("\"{ch}\":{}", idx + 2));
    }
    let tok = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab.join(",")
    );
    fs::write(dir.join("tokenizer.json"), tok).unwrap();
    let mut r = Rng::new(seed);
    let mut owned: Vec<(String, Array)> = Vec::new();
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        owned.push((name.to_string(), Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight", &[v, d], 0.6, 0.0);
    for (n, o, k) in [("q_proj", h * hd, d), ("k_proj", hkv * hd, d), ("v_proj", hkv * hd, d), ("o_proj", d, h * hd)] {
        add(&format!("model.layers.0.self_attn.{n}.weight"), &[o, k], 0.3 / (k as f32).sqrt(), 0.0);
    }
    add("model.layers.0.self_attn.q_norm.weight", &[hd], 0.1, 1.0);
    add("model.layers.0.self_attn.k_norm.weight", &[hd], 0.1, 1.0);
    add("model.layers.0.mlp.gate_proj.weight", &[f, d], 0.3 / (d as f32).sqrt(), 0.0);
    add("model.layers.0.mlp.up_proj.weight", &[f, d], 0.3 / (d as f32).sqrt(), 0.0);
    add("model.layers.0.mlp.down_proj.weight", &[d, f], 0.3 / (f as f32).sqrt(), 0.0);
    add("model.layers.0.input_layernorm.weight", &[d], 0.1, 1.0);
    add("model.layers.0.post_attention_layernorm.weight", &[d], 0.1, 1.0);
    add("model.norm.weight", &[d], 0.1, 1.0);
    add("lm_head.weight", &[v, d], 0.3 / (d as f32).sqrt(), 0.0);
    let refs: Vec<(&str, &Array)> = owned.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

fn parse_jsonl(path: &Path) -> Vec<Json> {
    let text = fs::read_to_string(path).unwrap();
    assert!(!text.trim().is_empty(), "{} is empty", path.display());
    text.lines().map(|l| json::parse(l).unwrap_or_else(|e| panic!("bad JSONL line {l:?}: {e}"))).collect()
}

#[test]
fn dpo_train_cli_telemetry_byte_parity_schema_and_gpu_trace() {
    let root = TmpPath::dir("dpo-s2-cli", "root");
    let model = root.join("model");
    write_tiny_disk_model(&model, 53);
    let data = root.join("dpo.jsonl");
    fs::write(
        &data,
        "{\"prompt\":\"ab\",\"chosen\":\"cd\",\"rejected\":\"ef\"}\n{\"prompt\":\"de\",\"chosen\":\"ac\",\"rejected\":\"bf\"}\n{\"prompt\":\"gh\",\"chosen\":\"ab\",\"rejected\":\"cd\"}\n",
    )
    .unwrap();
    let ms = model.to_str().unwrap();
    let ds = data.to_str().unwrap();

    for no_ref in [false, true] {
        for accum in [1usize, 2usize] {
            let tag = format!("nr{}_a{accum}", usize::from(no_ref));
            let out_off = root.join(format!("off_{tag}"));
            let out_on = root.join(format!("on_{tag}"));
            let telem = root.join(format!("telem_{tag}.jsonl"));
            let accum_s = accum.to_string();

            let mut base_args = vec![
                "dpo-train", "--cpu", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4",
                "--steps", "4", "--save-every", "2", "--accum", &accum_s, "--seed", "5",
            ];
            if no_ref {
                base_args.push("--no-ref-cache");
            }

            let mut args_off = base_args.clone();
            args_off.extend(["--out", out_off.to_str().unwrap(), ms]);
            let (c0, _, e0) = run_cmd(&args_off);
            assert_eq!(c0, Some(0), "dpo off {tag} failed: {e0}");

            let mut args_on = base_args;
            args_on.extend(["--telemetry-jsonl", telem.to_str().unwrap(), "--out", out_on.to_str().unwrap(), ms]);
            let (c1, _, e1) = run_cmd(&args_on);
            assert_eq!(c1, Some(0), "dpo on {tag} failed: {e1}");

            assert_eq!(
                fs::read(out_off.join(WEIGHTS_FILE)).unwrap(),
                fs::read(out_on.join(WEIGHTS_FILE)).unwrap(),
                "dpo {tag}: adapter_model.safetensors bytes differ with telemetry ON"
            );
            assert_eq!(
                fs::read(out_off.join(OPTIMIZER_STATE_FILE)).unwrap(),
                fs::read(out_on.join(OPTIMIZER_STATE_FILE)).unwrap(),
                "dpo {tag}: optimizer_state.safetensors bytes differ with telemetry ON"
            );

            let evs = parse_jsonl(&telem);
            assert_eq!(evs.first().unwrap().get("event").and_then(Json::as_str), Some("run_start"));
            assert_eq!(evs.first().unwrap().get("trainer").and_then(Json::as_str), Some("dpo-train"));
            assert_eq!(evs.last().unwrap().get("event").and_then(Json::as_str), Some("run_end"));
            assert_eq!(evs.last().unwrap().get("completed_opt_steps").and_then(Json::as_u64), Some(4));

            let mbs: Vec<&Json> = evs.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("micro_batch")).collect();
            assert_eq!(mbs.len(), 4 * accum);
            for mb in &mbs {
                assert!(mb.get("chosen_logp_delta").and_then(Json::as_f64).is_some());
                assert!(mb.get("rejected_logp_delta").and_then(Json::as_f64).is_some());
                assert!(mb.get("margin").and_then(Json::as_f64).is_some());
            }
            if accum == 1 {
                assert!(mbs.iter().all(|e| e.get("elapsed_ms").is_some_and(Json::is_null)));
            } else {
                assert!(mbs.iter().all(|e| e.get("elapsed_ms").and_then(Json::as_f64).is_some()));
            }
            let ckpts: Vec<&Json> = evs.iter().filter(|e| e.get("event").and_then(Json::as_str) == Some("checkpoint_write")).collect();
            assert_eq!(ckpts.len(), 2);
            assert_eq!(ckpts[0].get("reason").and_then(Json::as_str), Some("periodic_step"));
            assert_eq!(ckpts[1].get("reason").and_then(Json::as_str), Some("completed"));
        }
    }

    // GPU --trace-kernels --trace-kernels-steps 2..=2 excludes ref-cache precompute & step 1
    // (Metal-only; non-macOS platforms assert the pinned exit-2 Metal refusal with zero writes).
    let out_gpu = root.join("gpu_trace_out");
    let telem_gpu = root.join("gpu_telem.jsonl");
    let trace_gpu = root.join("gpu_trace_step2.json");
    let (cg, _, eg) = run_cmd(&[
        "dpo-train", "--raw", "--skip-preflight", "--data", ds, "--rank", "2", "--alpha", "4", "--steps", "3",
        "--telemetry-jsonl", telem_gpu.to_str().unwrap(),
        "--trace-kernels", trace_gpu.to_str().unwrap(),
        "--trace-kernels-steps", "2..=2",
        "--out", out_gpu.to_str().unwrap(), ms,
    ]);
    if cfg!(target_os = "macos") {
        assert_eq!(cg, Some(0), "dpo gpu trace failed: {eg}");
        let tjson = json::parse(&fs::read_to_string(&trace_gpu).unwrap()).unwrap();
        assert_eq!(tjson.get("trainer").and_then(Json::as_str), Some("dpo-train"));
        let steps = tjson.get("steps").and_then(Json::as_array).unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(steps[0].get("opt_step").and_then(Json::as_u64), Some(2));
        assert!(!steps[0].get("kernel_profile").and_then(Json::as_array).unwrap().is_empty());
        assert!(!steps[0].get("kernel_trace").and_then(Json::as_array).unwrap().is_empty());

        let evs_g = parse_jsonl(&telem_gpu);
        let opt_flags: Vec<(u64, bool)> = evs_g
            .iter()
            .filter(|e| e.get("event").and_then(Json::as_str) == Some("opt_step"))
            .map(|e| (
                e.get("opt_step").and_then(Json::as_u64).unwrap(),
                e.get("kernel_trace_active").and_then(Json::as_bool).unwrap(),
            ))
            .collect();
        assert_eq!(opt_flags, vec![(1, false), (2, true), (3, false)]);
    } else {
        assert_eq!(cg, Some(2), "non-Metal dpo trace must fail with exit 2: {eg}");
        assert_eq!(eg, "dpo-train: --trace-kernels requires the Metal GPU backend\n");
        assert!(!telem_gpu.exists() && !trace_gpu.exists(), "non-Metal refusal must not write files");
    }
}
