#![allow(clippy::unwrap_used, clippy::expect_used)]
//! End-to-end integration test for `crates/capi`:
//! 1. Builds the `cdylib` (`librustymetal_capi.dylib`),
//! 2. Compiles and runs a C11 consumer against `crates/capi/include/rustymetal.h` with
//!    `cc -std=c11 -Wall -Wextra -Werror`,
//! 3. Runs a zero-dependency `python3` `ctypes` consumer importing `crates/capi/python/rustymetal`
//!    and verifying `0`-ULP `GPU == CPU` parity on `Array`, `Tokenizer` (WordPiece), `LlamaModel`
//!    (Phi-4 GGUF + KV cache + greedy decode), and `BertModel` (`nomic-bert` GGUF embeddings).

use crate::common::{compile_c, find_or_build_cdylib, gt_f32, write_gguf};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{ArrayValue, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

pub(super) fn write_nomic_bert(path: &Path, mut rand_vec: impl FnMut(usize, f32) -> Vec<f32>) {
    let (d, h, inter) = (32, 4, 64);
    let wp_tokens = vec![
        "[PAD]".into(),
        "[UNK]".into(),
        "[CLS]".into(),
        "[SEP]".into(),
        "\u{2581}rust".into(),
        "ymetal".into(),
        "\u{2581}fast".into(),
        "\u{2581}!".into(),
    ];
    let wp_types = vec![3, 3, 3, 3, 1, 1, 1, 1];
    let nomic_md = vec![
        ("general.architecture".into(), Value::String("nomic-bert".into())),
        ("nomic-bert.embedding_length".into(), Value::U32(d as u32)),
        ("nomic-bert.block_count".into(), Value::U32(1)),
        ("nomic-bert.attention.head_count".into(), Value::U32(h as u32)),
        ("nomic-bert.attention.layer_norm_epsilon".into(), Value::F32(1e-12)),
        ("nomic-bert.feed_forward_length".into(), Value::U32(inter as u32)),
        ("nomic-bert.context_length".into(), Value::U32(64)),
        ("nomic-bert.rope.freq_base".into(), Value::F32(1000.0)),
        ("nomic-bert.pooling_type".into(), Value::U32(1)),
        ("tokenizer.ggml.model".into(), Value::String("bert".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(wp_tokens))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(wp_types))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.seperator_token_id".into(), Value::U32(3)),
        ("tokenizer.ggml.unknown_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.token_type_count".into(), Value::U32(2)),
    ];
    let nomic_ts = vec![
        gt_f32("token_embd.weight", &rand_vec(8 * d, 0.1), &[8, d]),
        gt_f32("token_types.weight", &rand_vec(2 * d, 0.05), &[2, d]),
        gt_f32("token_embd_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("token_embd_norm.bias", &vec![0.0; d], &[d]),
        gt_f32("blk.0.attn_qkv.weight", &rand_vec(3 * d * d, 0.1), &[3 * d, d]),
        gt_f32("blk.0.attn_output.weight", &rand_vec(d * d, 0.1), &[d, d]),
        gt_f32("blk.0.attn_output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.attn_output_norm.bias", &vec![0.0; d], &[d]),
        gt_f32("blk.0.ffn_up.weight", &rand_vec(inter * d, 0.1), &[inter, d]),
        gt_f32("blk.0.ffn_gate.weight", &rand_vec(inter * d, 0.1), &[inter, d]),
        gt_f32("blk.0.ffn_down.weight", &rand_vec(d * inter, 0.1), &[d, inter]),
        gt_f32("blk.0.layer_output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.layer_output_norm.bias", &vec![0.0; d], &[d]),
    ];
    write_gguf(path, &nomic_md, &nomic_ts);
}

#[test]
fn c11_header_and_python_ctypes_bindings_are_bit_exact() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let dylib = find_or_build_cdylib(&manifest_dir);
    let dylib_dir = dylib.parent().unwrap();

    let work = TmpPath::dir("rustymetal-capi-e2e", "work");

    // 1. Write synthetic Phi-4 (`phi3`) GGUF and `nomic-bert` + WordPiece GGUF fixtures
    let mut state = 0x4341_5049_5445_5354u64;
    let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 40) as f32) / ((1u64 << 24) as f32);
                (2.0 * u - 1.0) * scale
            })
            .collect()
    };

    let (v, d, h, kv, hd, inter) = (16usize, 32, 4, 2, 8, 64);
    let qkv = h * hd + 2 * kv * hd;
    let phi_gguf = work.join("phi4.gguf");
    let phi_md = vec![
        ("general.architecture".into(), Value::String("phi3".into())),
        ("phi3.embedding_length".into(), Value::U32(d as u32)),
        ("phi3.feed_forward_length".into(), Value::U32(inter as u32)),
        ("phi3.block_count".into(), Value::U32(1)),
        ("phi3.attention.head_count".into(), Value::U32(h as u32)),
        ("phi3.attention.head_count_kv".into(), Value::U32(kv as u32)),
        ("phi3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("phi3.rope.freq_base".into(), Value::F32(250_000.0)),
        ("phi3.vocab_size".into(), Value::U32(v as u32)),
    ];
    let phi_ts = vec![
        gt_f32("token_embd.weight", &rand_vec(v * d, 0.1), &[v, d]),
        gt_f32("output_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("output.weight", &rand_vec(v * d, 0.1), &[v, d]),
        gt_f32("blk.0.attn_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.ffn_norm.weight", &vec![1.0; d], &[d]),
        gt_f32("blk.0.attn_qkv.weight", &rand_vec(qkv * d, 0.1), &[qkv, d]),
        gt_f32("blk.0.attn_output.weight", &rand_vec(d * d, 0.1), &[d, d]),
        gt_f32("blk.0.ffn_up.weight", &rand_vec(2 * inter * d, 0.1), &[2 * inter, d]),
        gt_f32("blk.0.ffn_down.weight", &rand_vec(d * inter, 0.1), &[d, inter]),
    ];
    write_gguf(&phi_gguf, &phi_md, &phi_ts);

    let nomic_gguf = work.join("nomic_bert.gguf");
    write_nomic_bert(&nomic_gguf, &mut rand_vec);

    // 2. Compile and run a strict C11 program against `crates/capi/include/rustymetal.h`
    let c_src = work.join("consumer.c");
    let c_bin = work.join("consumer");
    std::fs::write(
        &c_src,
        r#"
#include "rustymetal.h"
#include <assert.h>
#include <string.h>

int main(void) {
    assert(RX_CAPI_ABI_VERSION == 1u);
    assert(rx_abi_version() == RX_CAPI_ABI_VERSION);
    assert(strcmp(rx_version(), "@VERSION@") == 0);
    assert(rx_array_eval(0) == RX_ERR_INVALID_HANDLE);

    /* Pin rx_device_t and rx_dtype_t wire discriminants independently against header values */
    assert((int)RX_DEVICE_GPU == 0);
    assert((int)RX_DEVICE_CPU == 1);
    assert((int)RX_DTYPE_F32 == 0);
    assert((int)RX_DTYPE_F16 == 1);
    assert((int)RX_DTYPE_BF16 == 2);
    assert((int)RX_DTYPE_U32 == 3);

    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const uint32_t uvals[2] = {3u, 9u};
    const size_t shape[2] = {2, 2};
    const size_t ushape[1] = {2};
    rx_array_handle g1 = 0, g2 = 0, c1 = 0, c2 = 0;
    assert(rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_GPU, &g1) == RX_OK);
    assert(rx_array_matmul(g1, g1, &g2) == RX_OK);
    assert(rx_array_from_f32(vals, 4, shape, 2, RX_DEVICE_CPU, &c1) == RX_OK);
    assert(rx_array_matmul(c1, c1, &c2) == RX_OK);

    rx_device_t dev_out = (rx_device_t)-1;
    rx_dtype_t dt_out = (rx_dtype_t)-1;
    assert(rx_array_device(g1, &dev_out) == RX_OK && (int)dev_out == 0 && dev_out == RX_DEVICE_GPU);
    assert(rx_array_device(c1, &dev_out) == RX_OK && (int)dev_out == 1 && dev_out == RX_DEVICE_CPU);
    assert(rx_array_dtype(c1, &dt_out) == RX_OK && (int)dt_out == 0 && dt_out == RX_DTYPE_F32);

    rx_array_handle f16_h = 0, bf16_h = 0, u32_h = 0, bad_h = UINT64_MAX;
    assert(rx_array_astype(c1, RX_DTYPE_F16, &f16_h) == RX_OK);
    assert(rx_array_dtype(f16_h, &dt_out) == RX_OK && (int)dt_out == 1 && dt_out == RX_DTYPE_F16);
    assert(rx_array_astype(c1, RX_DTYPE_BF16, &bf16_h) == RX_OK);
    assert(rx_array_dtype(bf16_h, &dt_out) == RX_OK && (int)dt_out == 2 && dt_out == RX_DTYPE_BF16);
    assert(rx_array_from_u32(uvals, 2, ushape, 1, RX_DEVICE_CPU, &u32_h) == RX_OK);
    assert(rx_array_dtype(u32_h, &dt_out) == RX_OK && (int)dt_out == 3 && dt_out == RX_DTYPE_U32);
    assert(rx_array_free(f16_h) == RX_OK);
    assert(rx_array_free(bf16_h) == RX_OK);
    assert(rx_array_free(u32_h) == RX_OK);

    assert(rx_array_from_f32(vals, 4, shape, 2, (rx_device_t)-1, &bad_h) == RX_ERR_INVALID_ARGUMENT);
    assert(bad_h == UINT64_MAX && strcmp(rx_last_error(), "invalid rx_device_t -1 (expected 0=GPU or 1=CPU)") == 0);
    assert(rx_array_from_f32(vals, 4, shape, 2, (rx_device_t)2, &bad_h) == RX_ERR_INVALID_ARGUMENT);
    assert(bad_h == UINT64_MAX && strcmp(rx_last_error(), "invalid rx_device_t 2 (expected 0=GPU or 1=CPU)") == 0);
    assert(rx_array_astype(c1, (rx_dtype_t)-1, &bad_h) == RX_ERR_INVALID_ARGUMENT);
    assert(bad_h == UINT64_MAX && strcmp(rx_last_error(), "invalid rx_dtype_t -1") == 0);
    assert(rx_array_astype(c1, (rx_dtype_t)4, &bad_h) == RX_ERR_INVALID_ARGUMENT);
    assert(bad_h == UINT64_MAX && strcmp(rx_last_error(), "invalid rx_dtype_t 4") == 0);

    uint32_t bg[4] = {0}, bc[4] = {0};
    assert(rx_array_to_bits(g2, bg, 4) == RX_OK);
    assert(rx_array_to_bits(c2, bc, 4) == RX_OK);
    assert(memcmp(bg, bc, sizeof(bg)) == 0);

    assert(rx_array_free(g1) == RX_OK);
    assert(rx_array_free(g2) == RX_OK);
    assert(rx_array_free(c1) == RX_OK);
    assert(rx_array_free(c2) == RX_OK);
    assert(rx_array_free(g2) == RX_ERR_INVALID_HANDLE);

    /* rx_last_error_copy survives later failing calls (rx_last_error's pointer does not). */
    char first[256];
    size_t elen = 0;
    assert(rx_last_error_copy(NULL, 0, &elen) == RX_OK && elen > 0);
    assert(rx_last_error_copy(first, sizeof first, &elen) == RX_OK && strlen(first) == elen);
    assert(rx_array_free(999999) == RX_ERR_INVALID_HANDLE);
    char second[256];
    assert(rx_last_error_copy(second, sizeof second, &elen) == RX_OK);
    assert(first[0] != '\0' && second[0] != '\0');
    char tiny[4];
    assert(rx_last_error_copy(tiny, sizeof tiny, &elen) == RX_OK && strlen(tiny) == 3 && elen > 3);
    assert(rx_last_error_copy(NULL, 0, NULL) == RX_ERR_INVALID_ARGUMENT);
    return 0;
}
"#
        .replace("@VERSION@", env!("CARGO_PKG_VERSION")),
    )
    .unwrap();
    let c_bin = compile_c(&manifest_dir, dylib_dir, &c_src, &c_bin);
    let c_run = Command::new(&c_bin).output().unwrap();
    assert!(c_run.status.success(), "C11 test binary failed:\n{}", String::from_utf8_lossy(&c_run.stderr));

    // 3. Run Python `ctypes` bindings end-to-end across Array, WordPiece Tokenizer, LlamaModel, and BertModel
    let py_script = r#"
import os, sys
import rustymetal as rx

assert rx.EXPECTED_ABI_VERSION == 1
assert rx.abi_version() == 1
assert rx.version() == "@VERSION@"

# Array GPU == CPU 0-ULP parity
ag = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.GPU)
bg = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.GPU)
yg = (ag @ bg).softmax(-1)

ac = rx.Array.from_f32([1.5, -0.5, 2.0, 0.25, -1.0, 3.0], [2, 3], rx.Device.CPU)
bc = rx.Array.from_f32([0.5, 1.0, -1.5, 2.0, 0.25, -0.75], [3, 2], rx.Device.CPU)
yc = (ac @ bc).softmax(-1)
assert yg.shape == (2, 2)
assert yg.to_bits() == yc.to_bits(), "Python Array GPU != CPU"

# Phi-4 GGUF causal decoder + KV cache + greedy generation GPU == CPU
phi_path = sys.argv[1]
mg = rx.LlamaModel.load_gguf(phi_path, rx.Device.GPU)
mc = rx.LlamaModel.load_gguf(phi_path, rx.Device.CPU)
assert mg.vocab_size == 16 and mg.hidden_size == 32
cg, cc = mg.new_cache(), mc.new_cache()
lg = mg.forward([1, 4, 7], cg, last_only=False)
lc = mc.forward([1, 4, 7], cc, last_only=False)
assert len(cg) == 3 and len(cc) == 3
assert lg.to_bits() == lc.to_bits(), "Python Phi-4 forward GPU != CPU"
assert mg.generate_greedy([1, 4], 4) == mc.generate_greedy([1, 4], 4), "Python greedy decode GPU != CPU"

# nomic-bert GGUF + WordPiece tokenizer GPU == CPU
nomic_path = sys.argv[2]
tok = rx.Tokenizer.from_gguf(nomic_path)
ids = tok.encode("RustyMetal fast!", add_special_tokens=True)
assert ids == [2, 4, 5, 6, 7, 3], f"unexpected WordPiece ids: {ids}"
assert tok.decode(ids, skip_special_tokens=True) == "rustymetal fast!"

eg = rx.BertModel.load_gguf(nomic_path, rx.Device.GPU)
ec = rx.BertModel.load_gguf(nomic_path, rx.Device.CPU)
assert eg.embedding_dim == 32
em_g = eg.embed(ids, pooling=rx.Pooling.MEAN, truncate_dim=16, normalize=True)
em_c = ec.embed(ids, pooling=rx.Pooling.MEAN, truncate_dim=16, normalize=True)
assert em_g.shape == (16,)
assert em_g.to_bits() == em_c.to_bits(), "Python nomic-bert Matryoshka embed GPU != CPU"
norm_sq = sum(x * x for x in em_g.to_list())
assert abs(norm_sq - 1.0) < 1e-6, f"expected unit L2 norm, got {norm_sq}"

# Error handling surfaces RustyMetalError cleanly
try:
    eg.embed(ids, truncate_dim=999)
    raise AssertionError("expected RustyMetalError")
except rx.RustyMetalError as exc:
    assert "Matryoshka" in exc.message
"#
    .replace("@VERSION@", env!("CARGO_PKG_VERSION"));
    let py_out = Command::new("python3")
        .args(["-B", "-c"])
        .arg(py_script)
        .arg(&phi_gguf)
        .arg(&nomic_gguf)
        .env("PYTHONPATH", manifest_dir.join("python"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("RUSTYMETAL_CAPI_LIB", &dylib)
        .output()
        .unwrap();
    drop(work);
    assert!(
        py_out.status.success(),
        "Python ctypes test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&py_out.stdout),
        String::from_utf8_lossy(&py_out.stderr)
    );
}
