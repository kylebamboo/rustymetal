#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 3 (`prune-width-ridge`) contract & integration suite (`docs/FP_CONTRACT_PRUNE.md` §5):
//! T2 GPU `matmul_f32` == `reference::linalg::dot_chain` (0 ULP), `B in {1,7,512,513}` + Ruling #4
//! `-0.0` non-pollution + strip-vs-full 0-ULP across `S_strip in {64,256,1024}`; Pass-1 T0 saliency
//! tie-break & unexcited `+0.0_f64` preservation; verbatim `E3.1–E3.15`, strip note, `W2.1`, SIGBUS,
//! `--dry-run`; HF (multimodal + multi-shard + fused `gate_up`) & GGUF (`16 KiB` alignment +
//! `nemotron_h` array `[0,512]->[0,256]`) `CPU == GPU` 0-ULP byte-identity; rolling `H_l` T3
//! `< 0.15 * uncomp` held-out MSE; `PeakMemTracer`, `HOSTMEM_*` zero-leak, and interrupt atomicity.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use kernels::metal::{HOSTMEM_LIVE, HOSTMEM_MAPPED_LIVE};
use reference::ops::sqrt_f64;
use reference::rng::Rng;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec, request_interrupt};
use rustymetal::hf_to_gguf::{ConvertOptions, TensorHook, convert_hf_dir};
use rustymetal::json;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::PeakMemTracer;
use rustymetal::prune::reap::TokenWeight;
use rustymetal::prune::reap_collect::filter_valid_calibration_tokens;
use rustymetal::prune::reap_slice::IMATRIX_INVALIDATION_WARNING;
use rustymetal::prune::safetensors_stream::StreamReader;
use rustymetal::prune::width_ridge::{
    WidthRidgeOptions, WidthTarget, auto_gram_strip_budget_bytes, check_model_exact_contract,
    map_cholesky_damping_err, map_cholesky_factorize_err, pass2_fixed_scratch_bytes,
    resolve_target_width, select_gram_strip_rows, select_saliency_columns_t0,
    validate_calibration_token_floor, validate_pre_load_options, width_ridge_dry_run_path,
    width_ridge_path,
};
use rustymetal::prune_ridge::{
    CholeskyError, NB, PackedTileCholesky, accumulate_delta_ridge_microbatch_f32_to_f64,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, Dtype, Error, ExecMode};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::Arc;
use tmp_path::TmpPath;

fn f32b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16b(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|&v| (Dtype::BF16.store(v) as u16).to_le_bytes()).collect()
}

fn write_gguf(path: &Path, meta: &[(&str, Value)], tensors: &[(&str, GgmlType, &[usize], &[u8])]) {
    let md: Vec<(String, Value)> = meta.iter().map(|(k, v)| ((*k).into(), v.clone())).collect();
    let specs = tensors.iter().map(|(n, ty, d, _)| TensorSpec { name: (*n).into(), ty: *ty, dims: d.to_vec() }).collect();
    let mut w = GgufWriter::new(Vec::new(), &md, specs).unwrap();
    for (_, _, _, data) in tensors {
        w.write_tensor(data).unwrap();
    }
    std::fs::write(path, w.finish().unwrap()).unwrap();
}

fn write_st(path: &Path, entries: &[(&str, &str, &[usize], &[u8])]) {
    let mut h = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut off = 0usize;
    for (name, dt, shape, bytes) in entries {
        let end = off + bytes.len();
        let sh: Vec<String> = shape.iter().map(usize::to_string).collect();
        h.push(',');
        json::write_string(name, &mut h);
        h.push_str(&format!(":{{\"dtype\":{dt:?},\"shape\":[{}],\"data_offsets\":[{off},{end}]}}", sh.join(",")));
        off = end;
    }
    h.push('}');
    let mut hb = h.into_bytes();
    hb.resize(hb.len().div_ceil(8) * 8, b' ');
    let mut out = (hb.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&hb);
    for (_, _, _, b) in entries {
        out.extend_from_slice(b);
    }
    std::fs::write(path, out).unwrap();
}

fn copy_qwen_tokenizer(dir: &Path) {
    let fix = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let mut tok = json::parse_bytes(&std::fs::read(fix.join("tokenizer_qwen.json")).unwrap()).unwrap();
    if let json::Json::Object(o) = &mut tok
        && let Some((_, json::Json::Array(added))) = o.iter_mut().find(|(k, _)| k == "added_tokens")
    {
        added.retain(|a| a.get("content").and_then(json::Json::as_str) != Some("é"));
    }
    std::fs::write(dir.join("tokenizer.json"), tok.to_json()).unwrap();
    std::fs::write(dir.join("tokenizer_config.json"), r#"{"eos_token":"<|im_end|>"}"#).unwrap();
}

fn make_calib_exact_tokens_seeded(dir: &Path, target_n: usize, seed: u64) -> String {
    let tok = Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
    let excl = [0u32, 1, 2];
    let count = |s: &str| filter_valid_calibration_tokens(&tok, &tok.encode(s, false).unwrap(), &excl).len();
    let mut rng = Rng::new(seed);
    let mut text = String::from("<|im_start|><|im_end|>");
    let vocab_pool = [
        "alpha ", "beta ", "gamma ", "delta ", "omega ", "sigma ", "theta ", "kappa ",
        "rust ", "metal ", "matrix ", "ridge ", "cholesky ", "prune ", "tensor ", "layer ",
        "0 ", "1 ", "2 ", "3 ", "4 ", "5 ", "6 ", "7 ", "8 ", "9 ", "Quick ", "Fox ",
    ];
    while count(&text) + 8 <= target_n {
        let idx = (rng.uniform(0.0, vocab_pool.len() as f32) as usize).min(vocab_pool.len() - 1);
        text.push_str(vocab_pool[idx]);
    }
    while count(&text) < target_n {
        text.push('!');
    }
    while count(&text) > target_n {
        text.pop();
    }
    assert_eq!(count(&text), target_n);
    text
}

fn make_calib_exact_tokens(dir: &Path, target_n: usize) -> String {
    make_calib_exact_tokens_seeded(dir, target_n, 0x5151_2026)
}

fn build_dense_qwen3_hf(dir: &Path, d_ff: usize, use_bf16: bool, multimodal: bool, multishard: bool, fused_gate_up: bool) {
    std::fs::create_dir_all(dir).unwrap();
    let (v, d, hd) = (704usize, 16usize, 8usize);
    let cfg = if multimodal {
        format!(r#"{{"architectures":["Qwen3VLForConditionalGeneration"],"model_type":"qwen3_vl","vision_config":{{"hidden_size":8,"intermediate_size":32}},"text_config":{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":{d_ff},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0}}}}"#)
    } else {
        format!(r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":{d_ff},"vocab_size":{v},"rms_norm_eps":1e-6,"rope_theta":10000.0,"tie_word_embeddings":true,"bos_token_id":1,"eos_token_id":2,"pad_token_id":0}}"#)
    };
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    copy_qwen_tokenizer(dir);

    let dt_str = if use_bf16 { "BF16" } else { "F32" };
    let pfx = if multimodal { "model.language_model." } else { "model." };
    let mut rng = Rng::new(0x2026_0303);
    let enc = |vals: &[f32]| if use_bf16 { bf16b(vals) } else { f32b(vals) };
    let mk = |r: &mut Rng, n_el: usize, sc: f32, b: f32| -> Vec<u8> {
        enc(&(0..n_el).map(|_| b + r.uniform(-sc, sc)).collect::<Vec<_>>())
    };

    let emb_rank = 6usize;
    let emb_basis: Vec<f32> = (0..emb_rank * d).map(|_| rng.uniform(-0.5, 0.5)).collect();
    let mut emb_vals = vec![0.0_f32; v * d];
    for tok_i in 0..v {
        let lat: Vec<f32> = (0..emb_rank).map(|_| rng.uniform(-0.7, 0.7)).collect();
        for j in 0..d {
            let mut s = rng.uniform(-0.02, 0.02);
            for (r, &lr) in lat.iter().enumerate() {
                s += lr * emb_basis[r * d + j];
            }
            emb_vals[tok_i * d + j] = s;
        }
    }
    let mut s1: Vec<(String, &str, Vec<usize>, Vec<u8>)> = vec![
        (format!("{pfx}embed_tokens.weight"), dt_str, vec![v, d], enc(&emb_vals)),
        (format!("{pfx}norm.weight"), dt_str, vec![d], mk(&mut rng, d, 0.05, 1.0)),
    ];
    if multimodal {
        s1.push(("vision_tower.patch_embed.weight".into(), dt_str, vec![8, 32], mk(&mut rng, 256, 0.2, 0.0)));
    }
    let mut s2: Vec<(String, &str, Vec<usize>, Vec<u8>)> = Vec::new();

    for l in 0..2 {
        let dst = if multishard && l == 1 { &mut s2 } else { &mut s1 };
        for (n, sh, sc, b) in [
            ("input_layernorm.weight", vec![d], 0.05, 1.0),
            ("post_attention_layernorm.weight", vec![d], 0.05, 1.0),
            ("self_attn.q_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.k_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.v_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.o_proj.weight", vec![d, d], 0.2, 0.0),
            ("self_attn.q_norm.weight", vec![hd], 0.05, 1.0),
            ("self_attn.k_norm.weight", vec![hd], 0.05, 1.0),
        ] {
            dst.push((format!("{pfx}layers.{l}.{n}"), dt_str, sh.clone(), mk(&mut rng, sh.iter().product(), sc, b)));
        }
        let (mut gate_w, mut up_w, mut down_w) = (vec![0.0; d_ff * d], vec![0.0; d_ff * d], vec![0.0; d * d_ff]);
        let unit_vec = |r: &mut Rng, len: usize, scale: f32| -> Vec<f32> {
            let raw: Vec<f32> = (0..len).map(|_| r.uniform(-1.0, 1.0)).collect();
            let norm = reference::ops::sqrt(raw.iter().map(|x| x * x).sum::<f32>()).max(1e-6);
            raw.into_iter().map(|x| x * (scale / norm)).collect()
        };
        for pair in 0..(d_ff / 2) {
            let base_g = unit_vec(&mut rng, d, 0.9);
            let base_u = base_g.iter().map(|&g| 0.7 * g + rng.uniform(-0.2, 0.2)).collect::<Vec<_>>();
            let base_d = unit_vec(&mut rng, d, 0.6);
            let (ck, cd) = (2 * pair, 2 * pair + 1);
            for (j, ((&bg, &bu), &bd)) in base_g.iter().zip(&base_u).zip(&base_d).enumerate() {
                gate_w[ck * d + j] = bg;
                up_w[ck * d + j] = bu;
                down_w[j * d_ff + ck] = bd;
                gate_w[cd * d + j] = bg + rng.uniform(-0.008, 0.008);
                up_w[cd * d + j] = bu + rng.uniform(-0.008, 0.008);
                down_w[j * d_ff + cd] = 0.25_f32 * bd;
            }
        }
        if fused_gate_up {
            let mut gu = gate_w;
            gu.extend_from_slice(&up_w);
            dst.push((format!("{pfx}layers.{l}.mlp.gate_up_proj.weight"), dt_str, vec![2 * d_ff, d], enc(&gu)));
        } else {
            dst.push((format!("{pfx}layers.{l}.mlp.gate_proj.weight"), dt_str, vec![d_ff, d], enc(&gate_w)));
            dst.push((format!("{pfx}layers.{l}.mlp.up_proj.weight"), dt_str, vec![d_ff, d], enc(&up_w)));
        }
        dst.push((format!("{pfx}layers.{l}.mlp.down_proj.weight"), dt_str, vec![d, d_ff], enc(&down_w)));
    }

    if multishard {
        let e1: Vec<_> = s1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        let e2: Vec<_> = s2.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        write_st(&dir.join("model-00001-of-00002.safetensors"), &e1);
        write_st(&dir.join("model-00002-of-00002.safetensors"), &e2);
        let mut wm: Vec<String> = s1.iter().map(|(n, ..)| format!("\"{n}\":\"model-00001-of-00002.safetensors\"")).collect();
        wm.extend(s2.iter().map(|(n, ..)| format!("\"{n}\":\"model-00002-of-00002.safetensors\"")));
        std::fs::write(dir.join("model.safetensors.index.json"), format!("{{\"metadata\":{{\"total_size\":1}},\"weight_map\":{{{}}}}}", wm.join(","))).unwrap();
    } else {
        s1.extend(s2);
        let e: Vec<_> = s1.iter().map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.as_slice())).collect();
        write_st(&dir.join("model.safetensors"), &e);
    }
}

fn convert_to_gguf(hf_dir: &Path, out_gguf: &Path, outtype: GgmlType) {
    let mut opts = ConvertOptions::new(outtype);
    opts.pre_tokenizer = Some("qwen2".into());
    convert_hf_dir(hf_dir, out_gguf, &opts).unwrap();
}

fn eval_logits_f32(m: &LlamaModel, tokens: &[u32]) -> Vec<f32> {
    let mut cache = m.new_cache();
    m.forward(tokens, &mut cache, false).unwrap().try_astype(Dtype::F32).unwrap().to_vec().unwrap()
}

#[test]
fn t2_gram_and_rhs_dot_chain_parity_microbatch_unpadded_and_strip_sizes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (n_s, n_p, d_model, total_b) = (256usize, 64usize, 12usize, 513usize);
    let mut rng = Rng::new(0x1111_2222);
    let z_s: Vec<f32> = (0..total_b * n_s).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let z_p: Vec<f32> = (0..total_b * n_p).map(|_| rng.uniform(-1.5, 1.5)).collect();
    let w_p: Vec<f32> = (0..d_model * n_p).map(|_| rng.uniform(-0.5, 0.5)).collect();

    for &b_len in &[1usize, 7, 512] {
        let zs_b = &z_s[..b_len * n_s];
        let a_gpu = Array::from_slice(zs_b, &[b_len, n_s], Device::Gpu).unwrap().try_t().unwrap().try_contiguous().unwrap();
        let g_gpu = a_gpu.try_matmul_f32(&a_gpu.try_t().unwrap()).unwrap().to_vec().unwrap();
        let (mut col_i, mut col_j) = (vec![0.0_f32; b_len], vec![0.0_f32; b_len]);
        for i in [0usize, 1, 63, 64, 127, 255] {
            for (t, slot) in col_i.iter_mut().enumerate() {
                *slot = zs_b[t * n_s + i];
            }
            for j in 0..=i {
                for (t, slot) in col_j.iter_mut().enumerate() {
                    *slot = zs_b[t * n_s + j];
                }
                assert_eq!(g_gpu[i * n_s + j].to_bits(), reference::linalg::dot_chain(b_len, |t| col_i[t], |t| col_j[t]).to_bits(), "B={b_len} ({i},{j})");
            }
        }
    }

    assert_eq!((-3.25_f32 * 0.0_f32).to_bits(), 0x8000_0000);
    let z_zero = Array::from_slice(&[0.0_f32; 4], &[1, 4], Device::Gpu).unwrap().try_t().unwrap();
    for v in z_zero.try_matmul_f32(&z_zero.try_t().unwrap()).unwrap().to_vec().unwrap() {
        assert_eq!(v.to_bits(), 0x0000_0000);
    }

    let run_strips = |dev: Device, strip: usize| -> (PackedTileCholesky, Vec<f64>) {
        let mut gram = PackedTileCholesky::new_zeroed(n_s);
        let mut rhs = vec![0.0_f64; d_model * n_s];
        let wp_arr = Array::from_slice(&w_p, &[d_model, n_p], dev).unwrap();
        let mut t0 = 0usize;
        while t0 < total_b {
            let t1 = (t0 + 512).min(total_b);
            let b = t1 - t0;
            let z_st = Array::from_slice(&z_s[t0 * n_s..t1 * n_s], &[b, n_s], dev).unwrap().try_t().unwrap().try_contiguous().unwrap();
            let rt = Array::from_slice(&z_p[t0 * n_p..t1 * n_p], &[b, n_p], dev).unwrap().try_matmul_f32(&wp_arr.try_t().unwrap()).unwrap();
            let mut r0 = 0usize;
            while r0 < n_s {
                let r1 = (r0 + strip).min(n_s);
                let a_s = z_st.try_slice(0, r0, r1).unwrap();
                let gs = a_s.try_matmul_f32(&z_st.try_slice(0, 0, r1).unwrap().try_t().unwrap()).unwrap().to_vec().unwrap();
                let rs = a_s.try_matmul_f32(&rt).unwrap().to_vec().unwrap();
                for bi in (r0 / NB)..r1.div_ceil(NB) {
                    let ib = (n_s - bi * NB).min(NB);
                    for bj in 0..=bi {
                        let jb = (n_s - bj * NB).min(NB);
                        let tile = gram.tile_mut(bi, bj);
                        for r in 0..ib {
                            let ig = bi * NB + r;
                            if (r0..r1).contains(&ig) {
                                let c_lim = if bi == bj { r + 1 } else { jb };
                                for c in 0..c_lim {
                                    tile[r * NB + c] += f64::from(gs[(ig - r0) * r1 + bj * NB + c]);
                                }
                            }
                        }
                    }
                }
                for il in 0..(r1 - r0) {
                    for m in 0..d_model {
                        rhs[m * n_s + r0 + il] += f64::from(rs[il * d_model + m]);
                    }
                }
                r0 = r1;
            }
            t0 = t1;
        }
        (gram, rhs)
    };

    let (g_ref, rhs_ref) = run_strips(Device::Cpu, 1024);
    for (dev, strip) in [(Device::Gpu, 64), (Device::Gpu, 256), (Device::Gpu, 1024), (Device::Cpu, 64)] {
        let (g_got, rhs_got) = run_strips(dev, strip);
        for (ta, tb) in g_ref.raw_tiles().iter().zip(g_got.raw_tiles()) {
            for (&a, &b) in ta.iter().zip(tb) {
                assert_eq!(a.to_bits(), b.to_bits(), "Gram mismatch dev={dev:?} strip={strip}");
            }
        }
        for (&a, &b) in rhs_ref.iter().zip(&rhs_got) {
            assert_eq!(a.to_bits(), b.to_bits(), "RHS mismatch dev={dev:?} strip={strip}");
        }
    }
}

#[test]
fn pass1_saliency_tie_break_ascending_order_and_unexcited_column_preservation() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let energy = [4.0_f64, 9.0, 9.0, 0.0, 16.0, 9.0];
    let (keep_s, pruned_p, _) = select_saliency_columns_t0(&energy, &[1.0_f32; 6], 1, 6, 1, 3, 0, "down", None).unwrap();
    assert_eq!((keep_s, pruned_p), (vec![1, 2, 4], vec![0, 3, 5]));

    let (n_s, n_p, d_model, b) = (4usize, 2usize, 2usize, 8usize);
    let mut z_s = vec![0.75_f32; b * n_s];
    for t in 0..b {
        z_s[t * n_s + 2] = 0.0_f32;
    }
    let (z_p, w_old_p) = (vec![1.25_f32; b * n_p], vec![-0.8_f32; d_model * n_p]);
    let (mut gram, mut rhs) = (PackedTileCholesky::new_zeroed(n_s), vec![0.0_f64; d_model * n_s]);
    accumulate_delta_ridge_microbatch_f32_to_f64(&mut gram, &mut rhs, &z_s, &z_p, &w_old_p, b, d_model, n_p).unwrap();
    gram.apply_relative_damping_t0(0.05).unwrap();
    gram.factorize_t0(2, sqrt_f64).unwrap();
    gram.solve_rhs_rows_in_place_t0(&mut rhs, d_model, 2).unwrap();
    for m in 0..d_model {
        assert_eq!(rhs[m * n_s + 2].to_bits(), 0);
        for dt in [Dtype::BF16, Dtype::F16, Dtype::F32] {
            let orig_bits = dt.store(-0.375_f32);
            let new_f32 = (f64::from(dt.load(orig_bits)) + rhs[m * n_s + 2]) as f32;
            assert_eq!(dt.store(new_f32), orig_bits);
        }
    }
}

#[test]
fn width_ridge_refusals_e3_1_to_e3_15_strip_note_sigbus_and_dry_run() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-width-refusals", "root");
    let calib_dummy = work.join("dummy.txt");
    std::fs::write(&calib_dummy, "hello world").unwrap();

    for (tgt, want) in [
        (WidthTarget::KeepDff(300), "width-ridge: --keep-d-ff 300 is not a multiple of 256"),
        (WidthTarget::KeepDff(0), "width-ridge: --keep-d-ff 0 is outside 256..=512"),
        (WidthTarget::KeepDff(768), "width-ridge: --keep-d-ff 768 is outside 256..=512"),
        (WidthTarget::PruneRatio(0.75), "width-ridge: --prune-ratio 0.75 leaves new_d_ff 0 below 256"),
        (WidthTarget::Combined { keep_d_ff: 256, prune_ratio: 0.5 }, "width-ridge: --keep-d-ff and --prune-ratio cannot be combined"),
    ] {
        assert_eq!(resolve_target_width(512, tgt).unwrap_err(), Error::InvalidArgument(want.into()));
    }

    let mut bad = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    bad.lambda_0 = 0.005;
    assert_eq!(validate_pre_load_options(&bad).unwrap_err(), Error::InvalidArgument("width-ridge: --lambda0 0.005 is outside [0.01, 0.10]".into()));
    bad.lambda_0 = f64::NAN;
    assert_eq!(validate_pre_load_options(&bad).unwrap_err(), Error::InvalidArgument("width-ridge: --lambda0 is not finite".into()));
    bad.lambda_0 = 0.05;
    bad.r_blk = 33;
    assert_eq!(validate_pre_load_options(&bad).unwrap_err(), Error::InvalidArgument("width-ridge: invalid row block size 33 (expected 1..=32)".into()));

    assert_eq!(
        validate_calibration_token_floor(639, 256).unwrap_err(),
        Error::InvalidArgument("width-ridge: insufficient calibration tokens: got 639 usable tokens, need >= 640 (2.5 * |S| for |S|=256)".into())
    );
    assert!(validate_calibration_token_floor(640, 256).is_ok());

    let (strip_256, note_256) = select_gram_strip_rows(256, 256 * 256 * 4).unwrap();
    assert_eq!(strip_256, 256);
    assert_eq!(note_256.as_deref(), Some("width-ridge: note: reducing gram strip_rows from 1024 to 256 to fit preflight buffer budget"));
    assert_eq!(
        select_gram_strip_rows(256, 64 * 256 * 4 - 1).unwrap_err(),
        Error::Unsupported("width-ridge: strip buffer [64, 256] f32 exceeds device allocation limit".into())
    );
    // 31B Pass-2 buffer accounting: `3*B*old_d_ff*4 + B*d_model*4 + d_model*(old_d_ff-keep)*4` (pruned terms 0 when keep==old),
    // and concurrent `g_strip + rs` (`67 MiB + 21 MiB = 88 MiB` at strip=1024) halves 80 MiB headroom to strip=512 (kept at 1024 when keep==old).
    assert_eq!(pass2_fixed_scratch_bytes(512, 5376, 21504, 17152), 3 * 512 * 21504 * 4 + 512 * 5376 * 4 + 5376 * 4352 * 4);
    assert_eq!(pass2_fixed_scratch_bytes(512, 5376, 21504, 21504), 3 * 512 * 21504 * 4);
    assert_eq!(select_gram_strip_rows(17152, auto_gram_strip_budget_bytes(Some(80 << 20), 16 << 30, 5376, 21504, 17152)).unwrap().0, 512);
    assert_eq!(select_gram_strip_rows(21504, auto_gram_strip_budget_bytes(Some(86 << 20), 16 << 30, 5376, 21504, 21504)).unwrap().0, 1024);

    assert_eq!(
        map_cholesky_factorize_err(CholeskyError::NotPositiveDefinite { index: 129, diag: -0.25 }, 3),
        Error::InvalidArgument("width-ridge: Cholesky failed (NotPositiveDefinite) at layer 3, pivot col 129 (diag=-2.5e-1); increase --lambda0 or calibration tokens".into())
    );
    assert_eq!(
        map_cholesky_damping_err(CholeskyError::InvalidDamping { lambda_0: 0.05, trace: 0.0 }, 0, "down"),
        Error::InvalidArgument("width-ridge: Gram trace is zero at layer 0 (degenerate calibration)".into())
    );
    assert_eq!(
        map_cholesky_damping_err(CholeskyError::InvalidDamping { lambda_0: 0.05, trace: f64::NAN }, 2, "blk.2.ffn_down.weight"),
        Error::Format("width-ridge: non-finite value (NaN) in gram_trace at layer 2 (tensor blk.2.ffn_down.weight); aborting without writing output".into())
    );

    let opts_256 = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    let e31_gguf = work.join("e31.gguf");
    write_gguf(
        &e31_gguf,
        &[("general.architecture", Value::String("qwen3".into())), ("qwen3.block_count", Value::U32(2)), ("qwen3.feed_forward_length", Value::Array(ArrayValue::U32(vec![512, 512])))],
        &[("token_embd.weight", GgmlType::F32, &[8, 8], &[0u8; 256])],
    );
    assert_eq!(
        width_ridge_dry_run_path(&e31_gguf, &calib_dummy, &opts_256).unwrap_err(),
        Error::Unsupported("width-ridge: qwen3.feed_forward_length is an array (per-layer values are not supported)".into())
    );

    let e32_gguf = work.join("e32.gguf");
    write_gguf(
        &e32_gguf,
        &[("general.architecture", Value::String("qwen3".into())), ("qwen3.block_count", Value::U32(2)), ("qwen3.feed_forward_length", Value::U32(512))],
        &[
            ("blk.0.ffn_gate.weight", GgmlType::F32, &[4, 512], &vec![0u8; 8192]),
            ("blk.0.ffn_up.weight", GgmlType::F32, &[4, 512], &vec![0u8; 8192]),
            ("blk.0.ffn_down.weight", GgmlType::F32, &[512, 4], &vec![0u8; 8192]),
            ("blk.1.ffn_gate.weight", GgmlType::F32, &[4, 256], &vec![0u8; 4096]),
            ("blk.1.ffn_up.weight", GgmlType::F32, &[4, 256], &vec![0u8; 4096]),
            ("blk.1.ffn_down.weight", GgmlType::F32, &[256, 4], &vec![0u8; 4096]),
        ],
    );
    assert_eq!(
        width_ridge_dry_run_path(&e32_gguf, &calib_dummy, &opts_256).unwrap_err(),
        Error::Unsupported("width-ridge: dense MLP widths differ across layers (512 vs 256)".into())
    );

    let e38_gguf = work.join("e38.gguf");
    write_gguf(
        &e38_gguf,
        &[("general.architecture", Value::String("qwen3moe".into())), ("qwen3moe.block_count", Value::U32(1))],
        &[("blk.0.ffn_down_exps.weight", GgmlType::F32, &[8, 4, 2], &[0u8; 256])],
    );
    assert_eq!(
        width_ridge_dry_run_path(&e38_gguf, &calib_dummy, &opts_256).unwrap_err(),
        Error::Unsupported("width-ridge: model has no dense MLP layers".into())
    );

    let hf_dir = work.join("hf-valid");
    build_dense_qwen3_hf(&hf_dir, 512, false, false, false, false);
    let (calib_639, calib_640) = (work.join("c639.txt"), work.join("c640.txt"));
    std::fs::write(&calib_639, make_calib_exact_tokens(&hf_dir, 639)).unwrap();
    std::fs::write(&calib_640, make_calib_exact_tokens(&hf_dir, 640)).unwrap();

    let mut fast_m = LlamaModel::load(&hf_dir, Device::Cpu).unwrap();
    fast_m.exec_mode = ExecMode::Fast;
    assert_eq!(
        check_model_exact_contract(&fast_m).unwrap_err(),
        Error::Unsupported("width-ridge: ExecMode::Fast is outside the T2 contract; use the default Exact mode".into())
    );

    let dry_out = work.join("never-written-dry");
    assert_eq!(width_ridge_dry_run_path(&hf_dir, &calib_640, &opts_256).unwrap().to_json_line(), r#"{"keep":256,"dropped":256,"layers":2}"#);
    let cli_dry = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["prune", "width-ridge", "--input", hf_dir.to_str().unwrap(), "--output", dry_out.to_str().unwrap(), "--calib", calib_640.to_str().unwrap(), "--prune-ratio", "0.5", "--dry-run"])
        .output()
        .unwrap();
    assert!(cli_dry.status.success() && !dry_out.exists());
    assert_eq!(String::from_utf8_lossy(&cli_dry.stdout).trim(), r#"{"keep":256,"dropped":256,"layers":2}"#);

    let out_e37 = work.join("out-e37");
    assert_eq!(
        width_ridge_path(&hf_dir, &out_e37, &calib_639, Device::Cpu, &opts_256).unwrap_err(),
        Error::InvalidArgument("width-ridge: insufficient calibration tokens: got 639 usable tokens, need >= 640 (2.5 * |S| for |S|=256)".into())
    );
    assert!(!out_e37.exists());

    let mut opts_e314 = opts_256.clone();
    opts_e314.gram_strip_budget_bytes = Some(64 * 256 * 4 - 1);
    let out_e314 = work.join("out-e314");
    assert_eq!(
        width_ridge_path(&hf_dir, &out_e314, &calib_640, Device::Cpu, &opts_e314).unwrap_err(),
        Error::Unsupported("width-ridge: strip buffer [64, 256] f32 exceeds device allocation limit".into())
    );
    assert!(!out_e314.exists());

    assert!(width_ridge_path(&hf_dir, &hf_dir, &calib_640, Device::Cpu, &opts_256).unwrap_err().to_string().contains("is the input directory"));
    let gguf_in = work.join("base.gguf");
    convert_to_gguf(&hf_dir, &gguf_in, GgmlType::BF16);
    let gguf_before = std::fs::read(&gguf_in).unwrap();
    assert!(width_ridge_path(&gguf_in, &gguf_in, &calib_640, Device::Cpu, &opts_256).unwrap_err().to_string().contains("is one of the input files"));
    assert_eq!(std::fs::read(&gguf_in).unwrap(), gguf_before);

    // E3.12 end-to-end (zero gate_proj -> Z=0 -> Gram trace is zero at layer 0; zero output/partials).
    let hf_zero = work.join("hf-zero-trace");
    build_dense_qwen3_hf(&hf_zero, 512, false, false, false, false);
    let mut z_patched = std::fs::read(hf_zero.join("model.safetensors")).unwrap();
    let rdr = StreamReader::open(hf_zero.join("model.safetensors")).unwrap();
    let data_start = z_patched.len() - rdr.tensors().iter().map(|t| t.end).max().unwrap();
    let gt = rdr.info("model.layers.0.mlp.gate_proj.weight").unwrap().clone();
    let down_t = rdr.info("model.layers.0.mlp.down_proj.weight").unwrap().clone();
    drop(rdr);
    z_patched[data_start + gt.begin..data_start + gt.end].fill(0);
    std::fs::write(hf_zero.join("model.safetensors"), &z_patched).unwrap();
    let (gguf_zero, out_e312) = (work.join("zero.gguf"), work.join("out-e312.gguf"));
    convert_to_gguf(&hf_zero, &gguf_zero, GgmlType::F32);
    assert_eq!(
        width_ridge_path(&gguf_zero, &out_e312, &calib_640, Device::Cpu, &opts_256).unwrap_err(),
        Error::InvalidArgument("width-ridge: Gram trace is zero at layer 0 (degenerate calibration)".into())
    );
    assert!(!out_e312.exists());

    // E3.11 end-to-end (NaN in layer-0 down_proj.weight; zero output and zero .partial files left).
    let hf_nan = work.join("hf-nan");
    build_dense_qwen3_hf(&hf_nan, 512, false, false, false, false);
    let mut nan_bytes = std::fs::read(hf_nan.join("model.safetensors")).unwrap();
    nan_bytes[data_start + down_t.begin..data_start + down_t.begin + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    std::fs::write(hf_nan.join("model.safetensors"), &nan_bytes).unwrap();
    let out_e311 = work.join("out-e311");
    assert_eq!(
        width_ridge_path(&hf_nan, &out_e311, &calib_640, Device::Cpu, &opts_256).unwrap_err(),
        Error::Format("width-ridge: non-finite value (NaN) in down_weight at layer 0 (tensor model.layers.0.mlp.down_proj.weight); aborting without writing output".into())
    );
    assert!(!out_e311.exists());
    let leftovers: Vec<String> = std::fs::read_dir(&work).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".partial")).collect();
    assert!(leftovers.is_empty(), "leftover .partial files: {leftovers:?}");
}

#[test]
fn width_ridge_end_to_end_hf_and_gguf_cpu_gpu_bit_exact_strip_threads_and_cli() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("prune-width-e2e", "root");

    let hf_mm = work.join("hf-mm-fused");
    build_dense_qwen3_hf(&hf_mm, 512, true, true, true, true);
    let calib = work.join("calib_650.txt");
    std::fs::write(&calib, make_calib_exact_tokens(&hf_mm, 650)).unwrap();

    let mut opts = WidthRidgeOptions::new(WidthTarget::PruneRatio(0.5));
    opts.token_weight = TokenWeight::PostNorm;
    let (out_hf_cpu, out_hf_gpu) = (work.join("out-hf-cpu"), work.join("out-hf-gpu"));
    let rep_c = width_ridge_path(&hf_mm, &out_hf_cpu, &calib, Device::Cpu, &opts).unwrap();
    let rep_g = width_ridge_path(&hf_mm, &out_hf_gpu, &calib, Device::Gpu, &opts).unwrap();
    assert_eq!((rep_c.old_d_ff, rep_c.new_d_ff, rep_c.dense_layers_pruned, rep_c.usable_tokens), (512, 256, 2, 650));
    assert_eq!(rep_c.new_d_ff, rep_g.new_d_ff);

    for rel in ["config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"] {
        assert_eq!(std::fs::read(out_hf_cpu.join(rel)).unwrap(), std::fs::read(out_hf_gpu.join(rel)).unwrap(), "CPU != GPU on {rel}");
    }
    let out_cfg = json::parse_bytes(&std::fs::read(out_hf_gpu.join("config.json")).unwrap()).unwrap();
    assert_eq!(out_cfg.get("text_config").unwrap().get("intermediate_size").and_then(json::Json::as_u64), Some(256));
    assert_eq!(out_cfg.get("vision_config").unwrap().get("intermediate_size").and_then(json::Json::as_u64), Some(32));
    let s1_in = StreamReader::open(hf_mm.join("model-00001-of-00002.safetensors")).unwrap();
    let s1_out = StreamReader::open(out_hf_gpu.join("model-00001-of-00002.safetensors")).unwrap();
    assert_eq!(s1_in.tensor_slice("vision_tower.patch_embed.weight").unwrap(), s1_out.tensor_slice("vision_tower.patch_embed.weight").unwrap());
    let reloaded_hf = LlamaModel::load(&out_hf_gpu, Device::Gpu).unwrap();
    assert_eq!(reloaded_hf.config.intermediate_size, 256);
    assert!(eval_logits_f32(&reloaded_hf, &[3, 4, 5, 6]).iter().all(|v| v.is_finite()));

    let hf_plain = work.join("hf-plain");
    build_dense_qwen3_hf(&hf_plain, 512, true, false, false, false);
    let raw_gguf = work.join("plain-raw.gguf");
    convert_to_gguf(&hf_plain, &raw_gguf, GgmlType::BF16);
    let g_src = Gguf::open_with_buffer_limit(&raw_gguf, Device::Cpu, 0).unwrap();
    let mut meta_16k = g_src.header().metadata.clone();
    meta_16k.retain(|(k, _)| k != "general.alignment");
    meta_16k.insert(1, ("general.alignment".into(), Value::U32(16384)));
    let specs_16k = g_src.tensors().iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut gw = GgufWriter::new(Vec::new(), &meta_16k, specs_16k).unwrap();
    for t in g_src.tensors() {
        gw.write_tensor(&g_src.raw_bytes(&t.name).unwrap()).unwrap();
    }
    let gguf_16k = work.join("plain-16k.gguf");
    std::fs::write(&gguf_16k, gw.finish().unwrap()).unwrap();
    drop(g_src);

    let out_g_cpu = work.join("out-cpu.gguf");
    let base_opts = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    width_ridge_path(&gguf_16k, &out_g_cpu, &calib, Device::Cpu, &base_opts).unwrap();
    let gold_bytes = std::fs::read(&out_g_cpu).unwrap();

    for (tag, strip_budget, th, rblk) in [
        ("gpu-s1024-t1-r32", None, 1usize, 32usize),
        ("gpu-s256-t4-r16", Some(256 * 256 * 4), 4, 16),
        ("gpu-s64-t8-r1", Some(64 * 256 * 4), 8, 1),
    ] {
        let mut o = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
        o.gram_strip_budget_bytes = strip_budget;
        o.threads = th;
        o.r_blk = rblk;
        let out_p = work.join(format!("{tag}.gguf"));
        let rep = width_ridge_path(&gguf_16k, &out_p, &calib, Device::Gpu, &o).unwrap();
        assert_eq!(rep.gram_strip_rows, strip_budget.map_or(1024, |b| (b / (256 * 4)) as usize));
        assert_eq!(std::fs::read(&out_p).unwrap(), gold_bytes, "mismatch on {tag}");
    }

    let g_out = Gguf::open(&out_g_cpu, Device::Gpu).unwrap();
    assert_eq!((g_out.header().alignment, g_out.header().data_start % 16384), (16384, 0));
    assert_eq!(g_out.get("qwen3.feed_forward_length"), Some(&Value::U32(256)));
    assert!(eval_logits_f32(&g_out.load_model().unwrap(), &[3, 4, 5, 6]).iter().all(|v| v.is_finite()));

    let cli_out = work.join("out-cli.gguf");
    let cli = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["prune", "width-ridge", "--input", gguf_16k.to_str().unwrap(), "--output", cli_out.to_str().unwrap(), "--calib", calib.to_str().unwrap(), "--prune-ratio", "0.5", "--low-mem", "--trace-peak-mem", "--threads", "4"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&cli.stderr);
    assert!(cli.status.success(), "CLI failed: {stderr}");
    assert!(stderr.contains(IMATRIX_INVALIDATION_WARNING) && stderr.contains("preflight: peak-mem trace:"), "{stderr}");
    assert_eq!(std::fs::read(&cli_out).unwrap(), gold_bytes);

    let g_tok = Gguf::open_with_buffer_limit(&raw_gguf, Device::Cpu, 0).unwrap();
    let mut nh_meta: Vec<(String, Value)> = vec![
        ("general.architecture".into(), Value::String("nemotron_h".into())),
        ("nemotron_h.block_count".into(), Value::U32(2)),
        ("nemotron_h.embedding_length".into(), Value::U32(16)),
        ("nemotron_h.attention.head_count".into(), Value::Array(ArrayValue::U32(vec![2, 2]))),
        ("nemotron_h.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(vec![2, 0]))),
        ("nemotron_h.attention.key_length".into(), Value::U32(8)),
        ("nemotron_h.feed_forward_length".into(), Value::Array(ArrayValue::U32(vec![0, 512]))),
        ("nemotron_h.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("nemotron_h.ssm.inner_size".into(), Value::U32(16)),
        ("nemotron_h.ssm.time_step_rank".into(), Value::U32(2)),
        ("nemotron_h.ssm.state_size".into(), Value::U32(8)),
        ("nemotron_h.ssm.group_count".into(), Value::U32(1)),
        ("nemotron_h.ssm.conv_kernel".into(), Value::U32(4)),
    ];
    for (k, v) in &g_tok.header().metadata {
        if k.starts_with("tokenizer.") {
            nh_meta.push((k.clone(), v.clone()));
        }
    }
    let mut rng = Rng::new(0x9999);
    let mk_f32 = |n: usize, sc: f32, b: f32, r: &mut Rng| f32b(&(0..n).map(|_| b + r.uniform(-sc, sc)).collect::<Vec<_>>());
    let (emb_b, nrm_b, q_b) = (mk_f32(16 * 704, 0.3, 0.0, &mut rng), mk_f32(16, 0.05, 1.0, &mut rng), mk_f32(256, 0.2, 0.0, &mut rng));
    let (up_b, dn_b) = (mk_f32(16 * 512, 0.4, 0.1, &mut rng), mk_f32(512 * 16, 0.3, 0.0, &mut rng));
    let nh_meta_refs: Vec<(&str, Value)> = nh_meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    let nh_in = work.join("nh.gguf");
    write_gguf(
        &nh_in,
        &nh_meta_refs,
        &[
            ("token_embd.weight", GgmlType::F32, &[16, 704], &emb_b),
            ("output_norm.weight", GgmlType::F32, &[16], &nrm_b),
            ("blk.0.attn_norm.weight", GgmlType::F32, &[16], &nrm_b),
            ("blk.0.attn_q.weight", GgmlType::F32, &[16, 16], &q_b),
            ("blk.0.attn_k.weight", GgmlType::F32, &[16, 16], &q_b),
            ("blk.0.attn_v.weight", GgmlType::F32, &[16, 16], &q_b),
            ("blk.0.attn_output.weight", GgmlType::F32, &[16, 16], &q_b),
            ("blk.1.attn_norm.weight", GgmlType::F32, &[16], &nrm_b),
            ("blk.1.ffn_up.weight", GgmlType::F32, &[16, 512], &up_b),
            ("blk.1.ffn_down.weight", GgmlType::F32, &[512, 16], &dn_b),
        ],
    );
    let (nh_c, nh_g) = (work.join("nh-cpu.gguf"), work.join("nh-gpu.gguf"));
    width_ridge_path(&nh_in, &nh_c, &calib, Device::Cpu, &base_opts).unwrap();
    width_ridge_path(&nh_in, &nh_g, &calib, Device::Gpu, &base_opts).unwrap();
    assert_eq!(std::fs::read(&nh_c).unwrap(), std::fs::read(&nh_g).unwrap());
    let g_nh = Gguf::open(&nh_g, Device::Gpu).unwrap();
    assert_eq!(g_nh.get("nemotron_h.feed_forward_length"), Some(&Value::Array(ArrayValue::U32(vec![0, 256]))));
    assert!(eval_logits_f32(&g_nh.load_model().unwrap(), &[3, 4, 5]).iter().all(|x| x.is_finite()));
}

#[test]
fn width_ridge_sequential_compensation_gain_and_interrupt_memory_hygiene() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("RUSTYMETAL_WIDTH_MEM_ISOLATED").is_none() {
        let out = Command::new(std::env::current_exe().unwrap())
            .env("RUSTYMETAL_WIDTH_MEM_ISOLATED", "1")
            .args(["--exact", "width_ridge::width_ridge_sequential_compensation_gain_and_interrupt_memory_hygiene", "--nocapture"])
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "stdout:\n{stdout}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr));
    } else {
        let prev_cap = rustymetal::alloc::max_cached_bytes();
    rustymetal::alloc::set_max_cached_bytes(0);

    let work = TmpPath::dir("prune-width-gain-mem", "root");
    let hf_in = work.join("hf-f32");
    build_dense_qwen3_hf(&hf_in, 512, false, false, false, false);
    let calib = work.join("calib.txt");
    std::fs::write(&calib, make_calib_exact_tokens(&hf_in, 640)).unwrap();

    let (live_before, mapped_before) = (HOSTMEM_LIVE.load(SeqCst), HOSTMEM_MAPPED_LIVE.load(SeqCst));
    let rss_before = kernels::metal::sys::resident_size().unwrap_or(0);
    let tracer = PeakMemTracer::start();

    let mut opts_low = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    opts_low.low_mem = true;
    opts_low.lambda_0 = 0.01;
    let out_ridge = work.join("out-ridge");
    let rep = width_ridge_path(&hf_in, &out_ridge, &calib, Device::Gpu, &opts_low).unwrap();
    let trace = tracer.finish();
    let rss_delta = kernels::metal::sys::resident_size().unwrap_or(0).saturating_sub(rss_before);
    assert_eq!(rep.dense_layers_pruned, 2);
    assert!(trace.samples > 0 && rss_delta <= 256 * (1 << 20), "rss_delta={rss_delta}");

    let st_orig = StreamReader::open(hf_in.join("model.safetensors")).unwrap();
    let st_ridge = StreamReader::open(out_ridge.join("model.safetensors")).unwrap();
    let read_f32s = |sr: &StreamReader, name: &str| -> Vec<f32> {
        sr.tensor_slice(name).unwrap().as_chunks::<4>().0.iter().copied().map(f32::from_le_bytes).collect()
    };
    let mut m_orig = LlamaModel::load(&hf_in, Device::Cpu).unwrap();
    let mut m_ridge = LlamaModel::load(&out_ridge, Device::Cpu).unwrap();
    let mut m_uncomp = LlamaModel::load(&out_ridge, Device::Cpu).unwrap();
    for l in 0..2 {
        let g_orig = read_f32s(&st_orig, &format!("model.layers.{l}.mlp.gate_proj.weight"));
        let g_pruned = read_f32s(&st_ridge, &format!("model.layers.{l}.mlp.gate_proj.weight"));
        let d_orig = read_f32s(&st_orig, &format!("model.layers.{l}.mlp.down_proj.weight"));
        let keep_cols: Vec<usize> = (0..256)
            .map(|r| {
                let row = &g_pruned[r * 16..(r + 1) * 16];
                (0..512).find(|&c| &g_orig[c * 16..(c + 1) * 16] == row).unwrap()
            })
            .collect();
        let mut d_uncomp = Vec::with_capacity(16 * 256);
        for m in 0..16 {
            for &c in &keep_cols {
                d_uncomp.push(d_orig[m * 512 + c]);
            }
        }
        let rustymetal::nn::FeedForward::Dense(ref mut mlp_u) = m_uncomp.layers[l].mlp else { panic!() };
        mlp_u.down = rustymetal::nn::Linear::Dense { w: Array::from_slice(&d_uncomp, &[16, 256], Device::Cpu).unwrap(), bias: None };
    }
    m_orig.exec_mode = ExecMode::Exact;
    m_ridge.exec_mode = ExecMode::Exact;
    m_uncomp.exec_mode = ExecMode::Exact;
    let val_text = make_calib_exact_tokens_seeded(&hf_in, 128, 0x9999_beef);
    let tok_v = Tokenizer::from_file(hf_in.join("tokenizer.json")).unwrap();
    let val_ids = filter_valid_calibration_tokens(&tok_v, &tok_v.encode(&val_text, false).unwrap(), &[0, 1, 2]);
    let y_orig = eval_logits_f32(&m_orig, &val_ids);
    let y_ridge = eval_logits_f32(&m_ridge, &val_ids);
    let y_uncomp = eval_logits_f32(&m_uncomp, &val_ids);

    let (mut err_uncomp_sq, mut err_ridge_sq) = (0.0_f64, 0.0_f64);
    for ((&yo, &yu), &yr) in y_orig.iter().zip(&y_uncomp).zip(&y_ridge) {
        let (du, dr) = (f64::from(yo) - f64::from(yu), f64::from(yo) - f64::from(yr));
        err_uncomp_sq += du * du;
        err_ridge_sq += dr * dr;
    }
    assert!(err_uncomp_sq > 0.0);
    assert!(err_ridge_sq < 0.15 * err_uncomp_sq, "expected >6x held-out 2-layer MSE drop: uncomp={err_uncomp_sq}, ridge={err_ridge_sq}");
    drop((m_orig, m_ridge, m_uncomp, st_orig, st_ridge));

    rustymetal::alloc::set_max_cached_bytes(0);
    assert_eq!(rustymetal::alloc::live_bytes(), 0);
    assert_eq!((HOSTMEM_LIVE.load(SeqCst), HOSTMEM_MAPPED_LIVE.load(SeqCst)), (live_before, mapped_before));

    let mut int_opts = WidthRidgeOptions::new(WidthTarget::KeepDff(256));
    int_opts.on_tensor = Some(TensorHook(Arc::new(|idx| if idx == 3 { request_interrupt(); })));
    let int_hf_out = work.join("interrupted-hf");
    assert_eq!(width_ridge_path(&hf_in, &int_hf_out, &calib, Device::Cpu, &int_opts).unwrap_err(), Error::Interrupted);
    assert!(!int_hf_out.exists());

    let gguf_in = work.join("int-src.gguf");
    convert_to_gguf(&hf_in, &gguf_in, GgmlType::F32);
    let existing_gguf = work.join("existing-out.gguf");
    std::fs::write(&existing_gguf, b"keep-existing-target-intact").unwrap();
    assert_eq!(width_ridge_path(&gguf_in, &existing_gguf, &calib, Device::Cpu, &int_opts).unwrap_err(), Error::Interrupted);
    assert_eq!(std::fs::read(&existing_gguf).unwrap(), b"keep-existing-target-intact");
    let partials: Vec<String> = std::fs::read_dir(&work).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).filter(|n| n.ends_with(".partial")).collect();
    assert!(partials.is_empty(), "leftover .partial files: {partials:?}");

        rustymetal::alloc::set_max_cached_bytes(prev_cap);
    }
}
