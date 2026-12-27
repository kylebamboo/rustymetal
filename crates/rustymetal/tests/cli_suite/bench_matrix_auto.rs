#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `examples/bench_matrix.rs --kv-dtype auto` / `--attn auto` and the `scripts/bench_matrix.py`
//! harness changes:
//! - KV auto resolves to the model's activation dtype when that is 16-bit (`bf16` on a
//!   bf16-embedding GGUF, `f16` under f32 activations) and the load line prints
//!   `kv_dtype=<resolved>`;
//! - an explicit `--kv-dtype f16` on a bf16-activation model is still refused (the dispatch that
//!   needs auto in the first place);
//! - `--attn auto` resolves to `flash` on a standard GQA model (`LlamaModel::low_mem_flash`) and
//!   the load line prints `attn=<resolved>`; the Qwen4 side (`Exact`, explicit `flash` refused
//!   verbatim) is locked in `tests/qwen4/split_gguf.rs`;
//! - the Python harness unit tests (`scripts/test_bench_matrix.py`): the `auto`/`f16` -> `rx`
//!   result key mapping, the `--attn auto` default, the resolved load-line fields and the
//!   `/usr/bin/time -l` footer stripping in failure reports.

#[path = "../../examples/bench_matrix.rs"]
mod bench_matrix;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use bench_matrix::{attn_name, auto_kv_dtype, load_result, resolve_attn};
use rustymetal::gguf::{GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::{AttnImpl, Device, Dtype, Error, ExecMode, Result};
use std::io::BufWriter;
use std::path::Path;
use tmp_path::TmpPath;

const V: usize = 64;
const D: usize = 64;
const H: usize = 2;
const HKV: usize = 1;
const HD: usize = 32;
const F: usize = 64;

fn bytes(v: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|x| (Dtype::BF16.store(*x) as u16).to_le_bytes()).collect(),
        t => panic!("unexpected tensor type {t:?}"),
    }
}

/// A one-layer synthetic Qwen3 GGUF (tied embeddings, `q_norm`/`k_norm`) with every tensor in
/// `ty`: all-BF16 gives a bf16 embedding (bf16 activations), all-F32 gives f32 activations.
fn write_qwen3(ty: GgmlType, name: &str) -> TmpPath {
    write_qwen3_hd(ty, D, HD, name)
}

fn write_qwen3_hd(ty: GgmlType, d: usize, hd: usize, name: &str) -> TmpPath {
    let path = TmpPath::new("rustymetal-bench-kv-auto", name);
    let k = |s: &str| format!("qwen3.{s}");
    let md = vec![
        ("general.architecture".to_string(), Value::String("qwen3".into())),
        (k("block_count"), Value::U32(1)),
        (k("context_length"), Value::U32(4096)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(F as u32)),
        (k("attention.head_count"), Value::U32(H as u32)),
        (k("attention.head_count_kv"), Value::U32(HKV as u32)),
        (k("attention.key_length"), Value::U32(hd as u32)),
        (k("attention.value_length"), Value::U32(hd as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("vocab_size"), Value::U32(V as u32)),
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = vec![];
    let mut add = |name: &str, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let v: Vec<f32> = (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((seed >> 33) as u32) as f32 / (1u32 << 31) as f32;
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        tensors.push((name.to_string(), shape.to_vec(), bytes(&v, ty)));
    };
    add("token_embd.weight", &[V, d], 0.5, 0.0);
    add("blk.0.attn_norm.weight", &[d], 0.2, 1.0);
    add("blk.0.attn_q.weight", &[H * hd, d], 0.2, 0.0);
    add("blk.0.attn_k.weight", &[HKV * hd, d], 0.2, 0.0);
    add("blk.0.attn_v.weight", &[HKV * hd, d], 0.2, 0.0);
    add("blk.0.attn_output.weight", &[d, H * hd], 0.2, 0.0);
    add("blk.0.attn_q_norm.weight", &[hd], 0.2, 1.0);
    add("blk.0.attn_k_norm.weight", &[hd], 0.2, 1.0);
    add("blk.0.ffn_norm.weight", &[d], 0.2, 1.0);
    add("blk.0.ffn_gate.weight", &[F, d], 0.2, 0.0);
    add("blk.0.ffn_up.weight", &[F, d], 0.2, 0.0);
    add("blk.0.ffn_down.weight", &[d, F], 0.2, 0.0);
    add("output_norm.weight", &[d], 0.2, 1.0);
    let specs: Vec<TensorSpec> = tensors.iter().map(|(n, shape, _)| TensorSpec { name: n.clone(), ty, dims: shape.iter().rev().copied().collect() }).collect();
    let mut w = GgufWriter::new(BufWriter::new(std::fs::File::create(&*path).unwrap()), &md, specs).unwrap();
    for (_, _, data) in &tensors {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
    path
}

/// The activation dtype `bench_matrix` sees after `load_model_with`.
fn activation(path: &Path) -> Dtype {
    Gguf::open(path, Device::Gpu).unwrap().load_model_with(GgufLoadOptions { f32_residual: false, skip_mtp: true }).unwrap().activation_dtype()
}

/// `examples/bench_matrix.rs` over a tiny slice of the matrix (`--prefill 4 --decode 4 --steps 1
/// --reps 1`; the example still runs its one-second GPU warm-up on a successful call).
fn cli(path: &Path, kv: &str) -> Result<()> {
    cli_attn(path, kv, None)
}

fn cli_attn(path: &Path, kv: &str, attn: Option<&str>) -> Result<()> {
    let mut args = vec![path.to_str().unwrap().to_string(), "--prefill".into(), "4".into(), "--decode".into(), "4".into(), "--steps".into(), "1".into(), "--reps".into(), "1".into(), "--kv-dtype".into(), kv.to_string()];
    if let Some(a) = attn {
        args.extend(["--attn".to_string(), a.to_string()]);
    }
    bench_matrix::run_cli(args)
}

#[test]
fn auto_dtype_mapping_and_load_line() {
    assert_eq!(auto_kv_dtype(Dtype::BF16), Dtype::BF16);
    assert_eq!(auto_kv_dtype(Dtype::F16), Dtype::F16);
    assert_eq!(auto_kv_dtype(Dtype::F32), Dtype::F16);
    assert_eq!(load_result(1.25, Some(Dtype::BF16), AttnImpl::Exact), "RESULT kind=load secs=1.25 kv_dtype=bf16 attn=exact");
    assert_eq!(load_result(0.5, Some(Dtype::F16), AttnImpl::Flash), "RESULT kind=load secs=0.50 kv_dtype=f16 attn=flash");
    assert_eq!(load_result(0.0, None, AttnImpl::Exact), "RESULT kind=load secs=0.00 kv_dtype=default attn=exact");
    assert_eq!(attn_name(AttnImpl::Exact), "exact");
    assert_eq!(attn_name(AttnImpl::Flash), "flash");
}

#[test]
fn attn_auto_mapping() {
    // auto: flash only where the model's decode path supports it
    assert_eq!(resolve_attn(None, true), AttnImpl::Flash);
    assert_eq!(resolve_attn(None, false), AttnImpl::Exact);
    // an explicit choice is never overridden by auto resolution
    assert_eq!(resolve_attn(Some(AttnImpl::Exact), true), AttnImpl::Exact);
    assert_eq!(resolve_attn(Some(AttnImpl::Flash), false), AttnImpl::Flash);
}

#[test]
fn attn_auto_resolves_to_flash_on_standard_gqa() {
    let f32 = write_qwen3(GgmlType::F32, "attn-gqa.gguf");
    let model = Gguf::open(&f32, Device::Gpu).unwrap().load_model_with(GgufLoadOptions { f32_residual: false, skip_mtp: true }).unwrap();
    assert!(model.low_mem_flash(), "standard GQA (head_dim 32 <= 512) supports flash");
    let resolved = resolve_attn(None, model.low_mem_flash());
    assert_eq!(resolved, AttnImpl::Flash);
    assert_eq!(load_result(1.0, Some(Dtype::F16), resolved), "RESULT kind=load secs=1.00 kv_dtype=f16 attn=flash");
    // the CLI runs `--attn auto` (flash) and explicit `--attn flash` on this GQA model
    cli_attn(&f32, "auto", Some("auto")).unwrap();
    cli_attn(&f32, "auto", Some("flash")).unwrap();
}

#[test]
fn auto_resolves_to_bf16_under_bf16_activations_and_f16_under_f32() {
    let bf16 = write_qwen3(GgmlType::BF16, "bf16.gguf");
    let f32 = write_qwen3(GgmlType::F32, "f32.gguf");
    for (p, act, want) in [(&*bf16, Dtype::BF16, "kv_dtype=bf16"), (&*f32, Dtype::F32, "kv_dtype=f16")] {
        assert_eq!(activation(p), act, "{}", p.display());
        let line = load_result(1.0, Some(auto_kv_dtype(activation(p))), AttnImpl::Exact);
        assert!(line.contains(want), "{line} (want {want})");
        assert!(line.ends_with(" attn=exact"), "{line}");
    }
}

#[test]
fn run_cli_auto_runs_both_embeddings_and_explicit_f16_still_refuses_bf16() {
    let bf16 = write_qwen3(GgmlType::BF16, "cli-bf16.gguf");
    let f32 = write_qwen3(GgmlType::F32, "cli-f32.gguf");
    cli(&bf16, "auto").unwrap();
    cli(&f32, "auto").unwrap();
    match cli(&bf16, "f16").unwrap_err() {
        Error::InvalidArgument(msg) => assert!(msg.contains("KV store dtype F16 under BF16 activations"), "{msg}"),
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
}

#[test]
fn attn_auto_falls_back_off_flash_for_q4_while_explicit_flash_fails_closed() {
    let f32_hd64 = write_qwen3_hd(GgmlType::F32, 128, 64, "attn-q4-gqa.gguf");
    let model = Gguf::open(&f32_hd64, Device::Gpu)
        .unwrap()
        .load_model_with(GgufLoadOptions { f32_residual: false, skip_mtp: true })
        .unwrap();
    let q4_kv = KvCacheConfig { quant: Some(KvQuant::Q4), ..Default::default() };
    assert!(model.low_mem_flash());
    assert_eq!(
        rustymetal::serve::profile::resolve_attn_for_model(None, ExecMode::Fast, &model, &q4_kv),
        AttnImpl::Exact,
        "--attn auto must fall back off Flash for Q4 KV",
    );
    assert_eq!(
        rustymetal::serve::profile::resolve_attn_for_model(Some(AttnImpl::Flash), ExecMode::Fast, &model, &q4_kv),
        AttnImpl::Flash,
        "explicit --attn flash must stay fail-closed",
    );
    let base_args = |attn_val: &str| {
        vec![
            f32_hd64.to_str().unwrap().to_string(),
            "--prefill".into(), "4".into(),
            "--decode".into(), "4".into(),
            "--steps".into(), "1".into(),
            "--reps".into(), "1".into(),
            "--kv-quant".into(), "q4".into(),
            "--attn".into(), attn_val.into(),
        ]
    };
    bench_matrix::run_cli(base_args("auto")).unwrap();
    match bench_matrix::run_cli(base_args("flash")).unwrap_err() {
        Error::Unsupported(msg) => assert!(msg.contains("flash attention needs an 8-bit KV cache"), "{msg}"),
        other => panic!("expected Unsupported for explicit --attn flash + --kv-quant q4, got {other:?}"),
    }
}

#[test]
fn python_bench_matrix_unit_tests_pass() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = std::process::Command::new("python3").arg("scripts/test_bench_matrix.py").current_dir(&root).output().unwrap();
    assert!(out.status.success(), "python3 scripts/test_bench_matrix.py failed:\n{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
}
