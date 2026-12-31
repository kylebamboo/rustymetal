#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::models::*;
use super::*;
use std::ffi::CStr;

fn last_err_str() -> String {
    // SAFETY: `rx_last_error()` always returns a valid NUL-terminated thread-local or static string.
    unsafe { CStr::from_ptr(rx_last_error()).to_str().unwrap().to_string() }
}

#[test]
fn abi_version_matches_contract() {
    assert_eq!(RX_CAPI_ABI_VERSION, 1);
    assert_eq!(rx_abi_version(), RX_CAPI_ABI_VERSION);
}

#[test]
fn handle_safety_null_guards_and_gpu_cpu_bit_parity() {
    // SAFETY: `rx_version` returns a static NUL-terminated string.
    let ver = unsafe { CStr::from_ptr(rx_version()).to_str().unwrap() };
    assert_eq!(ver, env!("CARGO_PKG_VERSION"));

    // Forged, zero, and double-freed handles fail cleanly with RX_ERR_INVALID_HANDLE (never UB)
    assert_eq!(rx_array_eval(0), RX_ERR_INVALID_HANDLE);
    assert!(last_err_str().contains("null handle"));
    assert_eq!(rx_array_free(999_999_999), RX_ERR_INVALID_HANDLE);

    // Null pointer guards
    let mut h: u64 = 0;
    let dims = [2usize, 3];
    // SAFETY: Testing intentional null `data` pointer rejection with non-zero length.
    assert_eq!(unsafe { rx_array_from_f32(std::ptr::null(), 6, dims.as_ptr(), 2, 0, &mut h) }, RX_ERR_INVALID_ARGUMENT);
    let vals_a = [1.0f32, -2.0, 0.5, 3.0, -1.5, 2.25];
    let vals_b = [0.25f32, 1.5, -0.5, 2.0, 0.75, -1.25];
    assert_eq!(
        // SAFETY: Testing intentional null `out_handle` rejection.
        unsafe { rx_array_from_f32(vals_a.as_ptr(), 6, dims.as_ptr(), 2, 0, std::ptr::null_mut()) },
        RX_ERR_INVALID_ARGUMENT
    );

    // GPU == CPU bit parity through the C ABI across matmul, layer_norm, softmax, and swiglu
    let run_on = |dev: i32| -> Vec<u32> {
        let (mut a, mut b, mut b_t, mut mm, mut w, mut bi, mut ln, mut sm, mut sg) =
            (0u64, 0, 0, 0, 0, 0, 0, 0, 0);
        let dims_bt = [3usize, 2];
        let dims_w = [2usize];
        let w_vals = [1.25f32, 0.85];
        let bi_vals = [0.1f32, -0.2];
        // SAFETY: All slices and output pointers are valid local stack variables with matching lengths.
        unsafe {
            assert_eq!(rx_array_from_f32(vals_a.as_ptr(), 6, dims.as_ptr(), 2, dev, &mut a), RX_OK);
            assert_eq!(rx_array_from_f32(vals_b.as_ptr(), 6, dims.as_ptr(), 2, dev, &mut b), RX_OK);
            assert_eq!(rx_array_from_f32(vals_b.as_ptr(), 6, dims_bt.as_ptr(), 2, dev, &mut b_t), RX_OK);
            assert_eq!(rx_array_matmul(a, b_t, &mut mm), RX_OK);
            assert_eq!(rx_array_from_f32(w_vals.as_ptr(), 2, dims_w.as_ptr(), 1, dev, &mut w), RX_OK);
            assert_eq!(rx_array_from_f32(bi_vals.as_ptr(), 2, dims_w.as_ptr(), 1, dev, &mut bi), RX_OK);
            assert_eq!(rx_array_layer_norm(mm, w, bi, 1e-5, &mut ln), RX_OK);
            assert_eq!(rx_array_softmax(ln, -1, &mut sm), RX_OK);
            assert_eq!(rx_array_swiglu(ln, sm, &mut sg), RX_OK);
        }
        let mut sz = 0usize;
        let mut sh = [0usize; 2];
        // SAFETY: Valid stack output pointers.
        unsafe {
            assert_eq!(rx_array_size(sg, &mut sz), RX_OK);
            assert_eq!(rx_array_shape(sg, sh.as_mut_ptr(), 2), RX_OK);
        }
        assert_eq!((sz, sh), (4, [2, 2]));
        let mut out_bits = vec![0u32; sz];
        // SAFETY: `out_bits` has capacity `sz`.
        unsafe {
            assert_eq!(rx_array_to_bits(sg, out_bits.as_mut_ptr(), sz), RX_OK);
        }
        for handle in [a, b, b_t, mm, w, bi, ln, sm, sg] {
            assert_eq!(rx_array_free(handle), RX_OK);
        }
        // Double-free returns RX_ERR_INVALID_HANDLE cleanly
        assert_eq!(rx_array_free(sg), RX_ERR_INVALID_HANDLE);
        out_bits
    };
    let cpu_bits = run_on(1);
    assert_eq!(cpu_bits.len(), 4);
    #[cfg(target_os = "macos")]
    assert_eq!(run_on(0), cpu_bits, "C ABI GPU == CPU 0-ULP parity");
}

#[test]
fn tokenizer_wordpiece_encode_and_decode_through_c_abi() {
    let tok_json = r###"{
        "added_tokens": [
            {"id": 0, "content": "[PAD]", "special": true},
            {"id": 1, "content": "[UNK]", "special": true},
            {"id": 2, "content": "[CLS]", "special": true},
            {"id": 3, "content": "[SEP]", "special": true}
        ],
        "normalizer": {"type": "BertNormalizer", "lowercase": true},
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "rust": 4, "##ymetal": 5, "!": 6}
        },
        "post_processor": {
            "type": "BertProcessing",
            "sep": ["[SEP]", 3],
            "cls": ["[CLS]", 2]
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": true}
    }"###;
    let mut th = 0u64;
    // SAFETY: `tok_json` is valid UTF-8 with length `tok_json.len()`.
    assert_eq!(unsafe { rx_tokenizer_from_json(tok_json.as_ptr().cast::<c_char>(), tok_json.len(), &mut th) }, RX_OK);
    let mut vs = 0usize;
    // SAFETY: Valid stack pointer `vs`.
    assert_eq!(unsafe { rx_tokenizer_vocab_size(th, &mut vs) }, RX_OK);
    assert_eq!(vs, 7);

    let text = "RustyMetal!";
    let mut need = 0usize;
    // Size query (out_ids = null, capacity = 0)
    assert_eq!(
        // SAFETY: `text` is valid UTF-8; `out_ids` is null with `capacity == 0` for size query.
        unsafe { rx_tokenizer_encode(th, text.as_ptr().cast::<c_char>(), text.len(), true, std::ptr::null_mut(), 0, &mut need) },
        RX_OK
    );
    assert_eq!(need, 5);
    let mut ids = vec![0u32; need];
    assert_eq!(
        // SAFETY: `ids` has capacity `need`.
        unsafe { rx_tokenizer_encode(th, text.as_ptr().cast::<c_char>(), text.len(), true, ids.as_mut_ptr(), ids.len(), &mut need) },
        RX_OK
    );
    assert_eq!(ids, vec![2, 4, 5, 6, 3]);

    let mut byte_len = 0usize;
    assert_eq!(
        // SAFETY: `ids` is valid; `out_utf8` is null with `capacity == 0` for size query.
        unsafe { rx_tokenizer_decode(th, ids.as_ptr(), ids.len(), true, std::ptr::null_mut(), 0, &mut byte_len) },
        RX_OK
    );
    let mut buf = vec![0u8; byte_len];
    assert_eq!(
        // SAFETY: `buf` has capacity `byte_len`.
        unsafe { rx_tokenizer_decode(th, ids.as_ptr(), ids.len(), true, buf.as_mut_ptr().cast::<c_char>(), buf.len(), &mut byte_len) },
        RX_OK
    );
    assert_eq!(std::str::from_utf8(&buf).unwrap(), "rustymetal!");
    assert_eq!(rx_tokenizer_free(th), RX_OK);
    assert_eq!(rx_tokenizer_free(th), RX_ERR_INVALID_HANDLE);
}

#[test]
fn sampler_params_struct_is_versioned_and_validated() {
    use super::generate::*;
    assert_eq!(
        std::mem::size_of::<RxSamplerParams>(),
        RX_SAMPLER_PARAMS_V1_SIZE
    );
    assert_eq!(std::mem::align_of::<RxSamplerParams>(), 8);
    let mut buf = [0u64; 20]; // 160 bytes: a "newer" caller struct
    buf[19] = u64::MAX;
    let p = buf.as_mut_ptr().cast::<RxSamplerParams>();
    // All later accesses go through `p` / `tail` so they stay valid aliases of `buf`.
    // SAFETY: index 19 is in bounds of the 20-element `buf`.
    let tail = unsafe { p.cast::<u64>().add(19) };
    // SAFETY: `buf` is 160 aligned bytes, more than the 144-byte struct.
    unsafe {
        assert_eq!(rx_sampler_params_default(p, 143), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(
            rx_sampler_params_default(std::ptr::null_mut(), 144),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(rx_sampler_params_default(p, 160), RX_OK);
        assert_eq!(
            ((*p).struct_size, *tail),
            (160, 0),
            "tail past v1 is zeroed"
        );
        assert_eq!(
            ((*p).top_p, (*p).repeat_last_n, (*p).mirostat_eta),
            (1.0, 64, 0.1)
        );
    }
    let mut n = 0usize;
    let prompt = [1u32];
    // Parameter validation happens before the model handle is touched, so handle 0 shows parameter
    // errors; a size query still needs a live handle (tests_model.rs covers the live-handle query).
    // SAFETY: `p` points to an initialised 160-byte params struct; `n` is a valid output.
    unsafe {
        (*p).max_new_tokens = 5;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_HANDLE
        );
        *tail = 1;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_UNSUPPORTED
        );
        *tail = 0;
        (*p).struct_size = 100;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).struct_size = 160;
        (*p).top_p = 1.5;
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        assert!(last_err_str().contains("top_p"));
        (*p).top_p = 1.0;
        (*p).mirostat = 258; // would wrap to 2 as u8
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).mirostat = 0;
        (*p).dry_sequence_breakers_len = 2; // null array with a length
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, std::ptr::null_mut(), 0, &mut n),
            RX_ERR_INVALID_ARGUMENT
        );
        (*p).dry_sequence_breakers_len = 0;
        let mut out = [0u32; 5];
        assert_eq!(
            rx_model_generate(0, prompt.as_ptr(), 1, p, out.as_mut_ptr(), 5, &mut n),
            RX_ERR_INVALID_HANDLE
        );
    }
    assert_eq!(
        rx_model_set_exec_mode(0, RX_EXEC_MODE_FAST),
        RX_ERR_INVALID_HANDLE
    );
    assert_eq!(rx_model_set_exec_mode(0, 9), RX_ERR_INVALID_ARGUMENT);
    // SAFETY: Intentional invalid-handle / null-path calls.
    unsafe {
        assert_eq!(
            rx_model_lora_detach(0, std::ptr::null_mut()),
            RX_ERR_INVALID_HANDLE
        );
        assert_eq!(
            rx_model_lora_load(0, std::ptr::null()),
            RX_ERR_INVALID_ARGUMENT
        );
    }
}

#[test]
fn unaligned_out_ptrs_reject_without_leaking_handles_or_mutating_caller_buffers() {
    use super::generate::*;
    // 1. `rx_sampler_params_default` with `struct_size > v1` must reject an unaligned `out`
    //    pointer before zero-filling caller memory.
    let mut sampler_sentinel = [0xAAu8; 224];
    // SAFETY: Passing intentionally misaligned pointer inside valid stack buffer.
    unsafe {
        let unaligned_params = sampler_sentinel.as_mut_ptr().add(1).cast::<RxSamplerParams>();
        assert_eq!(rx_sampler_params_default(unaligned_params, 200), RX_ERR_INVALID_ARGUMENT);
        assert!(last_err_str().contains("unaligned"), "{}", last_err_str());
        assert_eq!(
            rx_sampler_params_default(unaligned_params, RX_SAMPLER_PARAMS_V1_SIZE),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert!(
        sampler_sentinel.iter().all(|&b| b == 0xAA),
        "rx_sampler_params_default modified caller buffer on unaligned out pointer"
    );

    // 2. Array constructors & ops must reject unaligned `out_handle` without inserting into `arrays()`.
    let unique_shape = [1usize, 3, 5, 7];
    let f32_vals = [0.25f32; 105];
    let u32_vals = [1u32; 105];
    let mut handle_sentinel = [0xCCu8; 24];
    assert_eq!(arrays().count_where(|a| a.shape() == unique_shape), 0);
    // SAFETY: Valid input slices; intentionally unaligned `out_handle` inside stack buffer.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(
            rx_array_from_f32(f32_vals.as_ptr(), f32_vals.len(), unique_shape.as_ptr(), 4, 1, bad_out),
            RX_ERR_INVALID_ARGUMENT
        );
        assert!(last_err_str().contains("unaligned"), "{}", last_err_str());
        assert_eq!(
            rx_array_from_u32(u32_vals.as_ptr(), u32_vals.len(), unique_shape.as_ptr(), 4, 1, bad_out),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert_eq!(arrays().count_where(|a| a.shape() == unique_shape), 0, "leaked array handle");
    assert!(handle_sentinel.iter().all(|&b| b == 0xCC), "handle sentinel modified");

    // Use distinct source and matmul result shapes to isolate leak counts from parallel tests.
    let op_shape = [3usize, 7];
    let op_vals = [0.5f32; 21];
    let w_shape = [7usize];
    let w_vals = [1.0f32; 7];
    let bt_shape = [7usize, 5];
    let bt_vals = [0.5f32; 35];
    let mm_shape = [3usize, 5];
    let (mut src, mut bt, mut w) = (0u64, 0u64, 0u64);
    // SAFETY: Valid slices and aligned output pointers.
    unsafe {
        assert_eq!(rx_array_from_f32(op_vals.as_ptr(), op_vals.len(), op_shape.as_ptr(), 2, 1, &mut src), RX_OK);
        assert_eq!(rx_array_from_f32(bt_vals.as_ptr(), bt_vals.len(), bt_shape.as_ptr(), 2, 1, &mut bt), RX_OK);
        assert_eq!(rx_array_from_f32(w_vals.as_ptr(), 7, w_shape.as_ptr(), 1, 1, &mut w), RX_OK);
    }
    let before_op = arrays().count_where(|a| a.shape() == op_shape);
    assert_eq!(arrays().count_where(|a| a.shape() == mm_shape), 0);
    // SAFETY: Valid input handles; intentionally unaligned `out_handle`.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(rx_array_astype(src, 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_to_device(src, 1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_add(src, src, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_mul(src, src, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_matmul(src, bt, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_softmax(src, -1, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_rms_norm(src, w, 1e-5, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_layer_norm(src, w, w, 1e-5, bad_out), RX_ERR_INVALID_ARGUMENT);
        assert_eq!(rx_array_swiglu(src, src, bad_out), RX_ERR_INVALID_ARGUMENT);
    }
    assert_eq!(arrays().count_where(|a| a.shape() == op_shape), before_op, "array op leaked handle");
    assert_eq!(arrays().count_where(|a| a.shape() == mm_shape), 0, "matmul leaked handle");
    assert!(handle_sentinel.iter().all(|&b| b == 0xCC), "handle sentinel modified");
    for h in [src, bt, w] {
        assert_eq!(rx_array_free(h), RX_OK);
    }

    // 3. Tokenizer constructor & encode/decode reject unaligned `out_handle` / `out_len` / `out_ids`.
    let tok_json = r###"{
        "added_tokens": [{"id": 0, "content": "[UNK]", "special": true}],
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "vocab": {
                "[UNK]": 0, "a": 1, "b": 2, "c": 3, "d": 4, "e": 5, "f": 6, "g": 7, "h": 8,
                "i": 9, "j": 10, "k": 11, "l": 12, "m": 13, "n": 14, "o": 15, "p": 16
            }
        }
    }"###;
    assert_eq!(tokenizers().count_where(|t| t.vocab_size() == 17), 0);
    // SAFETY: Valid JSON; intentionally unaligned `out_handle`.
    unsafe {
        let bad_out = handle_sentinel.as_mut_ptr().add(1).cast::<u64>();
        assert_eq!(
            rx_tokenizer_from_json(tok_json.as_ptr().cast::<c_char>(), tok_json.len(), bad_out),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert_eq!(tokenizers().count_where(|t| t.vocab_size() == 17), 0, "leaked tokenizer handle");
    assert!(handle_sentinel.iter().all(|&b| b == 0xCC), "handle sentinel modified");

    let mut th = 0u64;
    assert_eq!(
        // SAFETY: Valid JSON and aligned output handle.
        unsafe { rx_tokenizer_from_json(tok_json.as_ptr().cast::<c_char>(), tok_json.len(), &mut th) },
        RX_OK
    );
    let mut len_sentinel = [0xEEu8; 24];
    let mut ids_sentinel = [0xDDu8; 24];
    let mut out_len = 0x55usize;
    let sample = "a";
    let ids = [1u32];
    // SAFETY: Valid tokenizer handle; intentionally unaligned `out_len` and `out_ids`.
    unsafe {
        let bad_len = len_sentinel.as_mut_ptr().add(1).cast::<usize>();
        let bad_ids = ids_sentinel.as_mut_ptr().add(1).cast::<u32>();
        assert_eq!(
            rx_tokenizer_encode(th, sample.as_ptr().cast::<c_char>(), 1, false, std::ptr::null_mut(), 0, bad_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_tokenizer_encode(th, sample.as_ptr().cast::<c_char>(), 1, false, bad_ids, 4, &mut out_len),
            RX_ERR_INVALID_ARGUMENT
        );
        assert_eq!(
            rx_tokenizer_decode(th, ids.as_ptr(), 1, false, std::ptr::null_mut(), 0, bad_len),
            RX_ERR_INVALID_ARGUMENT
        );
    }
    assert_eq!(out_len, 0x55, "rx_tokenizer_encode mutated out_len before rejecting unaligned out_ids");
    assert!(len_sentinel.iter().all(|&b| b == 0xEE));
    assert!(ids_sentinel.iter().all(|&b| b == 0xDD));
    assert_eq!(rx_tokenizer_free(th), RX_OK);
}

fn parse_c_enum(header: &str, enum_name: &str) -> HashMap<String, i32> {
    let start_marker = format!("typedef enum {enum_name} {{");
    let start = header
        .find(&start_marker)
        .unwrap_or_else(|| panic!("missing `{start_marker}` in include/rustymetal.h"));
    let body_start = start + start_marker.len();
    let body_end = header[body_start..]
        .find('}')
        .unwrap_or_else(|| panic!("unterminated enum `{enum_name}` in include/rustymetal.h"));
    let mut entries = HashMap::new();
    for raw_line in header[body_start..body_start + body_end].lines() {
        let line = raw_line.split("/*").next().unwrap_or("").trim().trim_end_matches(',');
        if line.is_empty() {
            continue;
        }
        let (name, val) = line
            .split_once('=')
            .unwrap_or_else(|| panic!("expected `NAME = VALUE` in `{enum_name}`, got `{line}`"));
        let parsed = val
            .trim()
            .parse::<i32>()
            .unwrap_or_else(|e| panic!("invalid i32 value `{val}` for `{name}`: {e}"));
        let prev = entries.insert(name.trim().to_string(), parsed);
        assert!(prev.is_none(), "duplicate enum entry `{name}` in `{enum_name}`");
    }
    entries
}

#[test]
fn abi_codes_pin_device_and_dtype_discriminants_against_header_and_reject_unknowns() {
    let header = include_str!("../include/rustymetal.h");
    let device_enum = parse_c_enum(header, "rx_device_t");
    let dtype_enum = parse_c_enum(header, "rx_dtype_t");

    // Pin header enum cardinality and every numeric discriminant independently (no round-trip-only checks).
    assert_eq!(device_enum.len(), 2, "unexpected rx_device_t variant count: {device_enum:?}");
    assert_eq!(device_enum.get("RX_DEVICE_GPU"), Some(&0));
    assert_eq!(device_enum.get("RX_DEVICE_CPU"), Some(&1));

    assert_eq!(dtype_enum.len(), 4, "unexpected rx_dtype_t variant count: {dtype_enum:?}");
    assert_eq!(dtype_enum.get("RX_DTYPE_F32"), Some(&0));
    assert_eq!(dtype_enum.get("RX_DTYPE_F16"), Some(&1));
    assert_eq!(dtype_enum.get("RX_DTYPE_BF16"), Some(&2));
    assert_eq!(dtype_enum.get("RX_DTYPE_U32"), Some(&3));

    // Pin private `abi_codes` constants independently against literal wire values and header values.
    assert_eq!(abi_codes::DEVICE_GPU, 0);
    assert_eq!(abi_codes::DEVICE_CPU, 1);
    assert_eq!(abi_codes::DTYPE_F32, 0);
    assert_eq!(abi_codes::DTYPE_F16, 1);
    assert_eq!(abi_codes::DTYPE_BF16, 2);
    assert_eq!(abi_codes::DTYPE_U32, 3);

    // Pin decode direction (`parse_device` / `parse_dtype`) independently for every wire value.
    assert!(matches!(parse_device(0), Ok(Device::Gpu)));
    assert!(matches!(parse_device(1), Ok(Device::Cpu)));
    assert!(matches!(parse_dtype(0), Ok(Dtype::F32)));
    assert!(matches!(parse_dtype(1), Ok(Dtype::F16)));
    assert!(matches!(parse_dtype(2), Ok(Dtype::BF16)));
    assert!(matches!(parse_dtype(3), Ok(Dtype::U32)));

    // Pin encode direction (`device_code` / `dtype_code`) independently against literal wire values.
    assert_eq!(device_code(Device::Gpu), 0);
    assert_eq!(device_code(Device::Cpu), 1);
    assert_eq!(dtype_code(Dtype::F32), 0);
    assert_eq!(dtype_code(Dtype::F16), 1);
    assert_eq!(dtype_code(Dtype::BF16), 2);
    assert_eq!(dtype_code(Dtype::U32), 3);

    // Out-of-range unknown rejection with verbatim diagnostics.
    for bad_device in [-1, 2, i32::MIN, i32::MAX] {
        match parse_device(bad_device) {
            Err(FfiError::InvalidArg(msg)) => {
                assert_eq!(msg, format!("invalid rx_device_t {bad_device} (expected 0=GPU or 1=CPU)"));
            }
            Ok(dev) => panic!("unknown device {bad_device} unexpectedly parsed as {dev:?}"),
            Err(_) => panic!("expected FfiError::InvalidArg for device {bad_device}"),
        }
    }
    for bad_dtype in [-1, 4, i32::MIN, i32::MAX] {
        match parse_dtype(bad_dtype) {
            Err(FfiError::InvalidArg(msg)) => {
                assert_eq!(msg, format!("invalid rx_dtype_t {bad_dtype}"));
            }
            Ok(dt) => panic!("unknown dtype {bad_dtype} unexpectedly parsed as {dt:?}"),
            Err(_) => panic!("expected FfiError::InvalidArg for dtype {bad_dtype}"),
        }
    }
}

#[test]
fn c_abi_array_entrypoints_enforce_device_and_dtype_wire_codes() {
    let f32_vals = [1.0f32, -2.5];
    let u32_vals = [7u32, 42];
    let shape = [2usize];

    let mut cpu_f32 = 0u64;
    let mut cpu_u32 = 0u64;
    let mut f32_cast = 0u64;
    let mut f16_cast = 0u64;
    let mut bf16_cast = 0u64;
    let mut u32_cast = 0u64;
    let mut cpu_moved = 0u64;
    let mut dev = -1i32;
    let mut dt = -1i32;

    // SAFETY: All input slices and output scalar pointers are valid aligned local variables.
    unsafe {
        assert_eq!(rx_array_from_f32(f32_vals.as_ptr(), 2, shape.as_ptr(), 1, 1, &mut cpu_f32), RX_OK);
        assert_eq!(rx_array_device(cpu_f32, &mut dev), RX_OK);
        assert_eq!(dev, 1);
        assert_eq!(rx_array_dtype(cpu_f32, &mut dt), RX_OK);
        assert_eq!(dt, 0);

        assert_eq!(rx_array_from_u32(u32_vals.as_ptr(), 2, shape.as_ptr(), 1, 1, &mut cpu_u32), RX_OK);
        assert_eq!(rx_array_device(cpu_u32, &mut dev), RX_OK);
        assert_eq!(dev, 1);
        assert_eq!(rx_array_dtype(cpu_u32, &mut dt), RX_OK);
        assert_eq!(dt, 3);

        assert_eq!(rx_array_astype(cpu_f32, 0, &mut f32_cast), RX_OK);
        assert_eq!(rx_array_dtype(f32_cast, &mut dt), RX_OK);
        assert_eq!(dt, 0);

        assert_eq!(rx_array_astype(cpu_f32, 1, &mut f16_cast), RX_OK);
        assert_eq!(rx_array_dtype(f16_cast, &mut dt), RX_OK);
        assert_eq!(dt, 1);

        assert_eq!(rx_array_astype(cpu_f32, 2, &mut bf16_cast), RX_OK);
        assert_eq!(rx_array_dtype(bf16_cast, &mut dt), RX_OK);
        assert_eq!(dt, 2);

        assert_eq!(rx_array_astype(cpu_u32, 3, &mut u32_cast), RX_OK);
        assert_eq!(rx_array_dtype(u32_cast, &mut dt), RX_OK);
        assert_eq!(dt, 3);

        let mut unsupported_out = u64::MAX;
        assert_eq!(rx_array_astype(cpu_f32, 3, &mut unsupported_out), RX_ERR_UNSUPPORTED);
        assert_eq!(unsupported_out, u64::MAX);

        assert_eq!(rx_array_to_device(cpu_f32, 1, &mut cpu_moved), RX_OK);
        assert_eq!(rx_array_device(cpu_moved, &mut dev), RX_OK);
        assert_eq!(dev, 1);
    }

    #[cfg(target_os = "macos")]
    {
        let mut gpu_f32 = 0u64;
        let mut to_gpu = 0u64;
        let mut to_cpu = 0u64;
        // SAFETY: Valid local slices and aligned stack output pointers.
        unsafe {
            assert_eq!(rx_array_from_f32(f32_vals.as_ptr(), 2, shape.as_ptr(), 1, 0, &mut gpu_f32), RX_OK);
            assert_eq!(rx_array_device(gpu_f32, &mut dev), RX_OK);
            assert_eq!(dev, 0);
            assert_eq!(rx_array_dtype(gpu_f32, &mut dt), RX_OK);
            assert_eq!(dt, 0);

            assert_eq!(rx_array_to_device(cpu_f32, 0, &mut to_gpu), RX_OK);
            assert_eq!(rx_array_device(to_gpu, &mut dev), RX_OK);
            assert_eq!(dev, 0);

            assert_eq!(rx_array_to_device(gpu_f32, 1, &mut to_cpu), RX_OK);
            assert_eq!(rx_array_device(to_cpu, &mut dev), RX_OK);
            assert_eq!(dev, 1);
        }
        for h in [gpu_f32, to_gpu, to_cpu] {
            assert_eq!(rx_array_free(h), RX_OK);
        }
    }

    for bad_device in [-1i32, 2] {
        let expected = format!("invalid rx_device_t {bad_device} (expected 0=GPU or 1=CPU)");
        let mut unchanged = u64::MAX;
        // SAFETY: Valid local slices and output pointer; intentionally invalid device wire code.
        unsafe {
            assert_eq!(
                rx_array_from_f32(f32_vals.as_ptr(), 2, shape.as_ptr(), 1, bad_device, &mut unchanged),
                RX_ERR_INVALID_ARGUMENT
            );
            assert_eq!(unchanged, u64::MAX);
            assert_eq!(last_err_str(), expected);

            assert_eq!(
                rx_array_from_u32(u32_vals.as_ptr(), 2, shape.as_ptr(), 1, bad_device, &mut unchanged),
                RX_ERR_INVALID_ARGUMENT
            );
            assert_eq!(unchanged, u64::MAX);
            assert_eq!(last_err_str(), expected);

            assert_eq!(rx_array_to_device(cpu_f32, bad_device, &mut unchanged), RX_ERR_INVALID_ARGUMENT);
            assert_eq!(unchanged, u64::MAX);
            assert_eq!(last_err_str(), expected);
        }
    }

    for bad_dtype in [-1i32, 4] {
        let expected = format!("invalid rx_dtype_t {bad_dtype}");
        let mut unchanged = u64::MAX;
        // SAFETY: Valid handle and output pointer; intentionally invalid dtype wire code.
        unsafe {
            assert_eq!(rx_array_astype(cpu_f32, bad_dtype, &mut unchanged), RX_ERR_INVALID_ARGUMENT);
            assert_eq!(unchanged, u64::MAX);
            assert_eq!(last_err_str(), expected);
        }
    }

    for h in [cpu_f32, cpu_u32, f32_cast, f16_cast, bf16_cast, u32_cast, cpu_moved] {
        assert_eq!(rx_array_free(h), RX_OK);
    }
}
