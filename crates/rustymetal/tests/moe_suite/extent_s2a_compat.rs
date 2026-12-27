#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 2a end-to-end tests:
//! 1. Quantized Core (`Q4_K`, `Q4_0`, `MXFP4`) `extent init|step` in `Exact` T2 (`0-ULP` GPU==CPU +
//!    pinned T2 scalar warning) and opt-in GPU `--fast-train` (`"exec_mode":"fast_train"`), plus
//!    `--allow-t2-quant-backward` for `Q8_0`.
//! 2. Gemma 4 YOCO (`num_kv_shared_layers = 2`, `<= 2` donors cached) + PLE `RMSTREAM` v1 prefix
//!    cache & replay (`0-ULP` vs uncached forward & checkpointed backward).
//! 3. `Qwen4` (`hc = 4`) extent overlay forward + checkpoint replay + `RMSTREAM` `hc = 4` prefix
//!    cache (`0-ULP` vs uncached; `L_start > ple.layer` skips PLE reads).
//! 4. `--allow-quant-transfer` (`core_compat_sha256` match vs fail-closed default / mismatch) and
//!    symmetric `s_l * R_l` router temperature / `R_l`-only seal fold (`§8.1 b1aa8b41`).

use crate::extent_s1b_e2e::{write_synth_gemma4_gguf, write_synth_lfm2_gguf};
use crate::moe_synth::tmp_path::TmpPath;
use crate::tiny_qwen4;
use rustymetal::extent::{
    CoreDriftThresholds, ExtentCliArgs, ExtentInitOptions, ExtentSealOptions, ExtentStepOptions,
    PrefixResumeState, RouterSymmetryTransform, SealQuantPolicy, StagingDir, cache_teacher_doc,
    check_gemma4_yoco_boundary, check_gemma4_yoco_prefix_cache, fold_router_rotation_only_f32,
    forward_prefix_state_until, forward_with_extent_overlay, forward_with_extent_overlay_prefix,
    gemma4_yoco_required_donors, init_extent_workspace, inspect_extent_gguf,
    load_open_weights_safetensors, mount_extents_onto_model,
    mount_extents_onto_model_with_transforms, run_extent_step, seal_extent_workspace,
};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::nn::LlamaModel;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, ExecMode, MatmulImpl};
use std::collections::BTreeMap;
use std::path::Path;

fn det_vals(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            (((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32) * scale
        })
        .collect()
}

fn encode_ty(vals: &[f32], cols: usize, ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::Q4_0 | GgmlType::Q4_K | GgmlType::MXFP4 | GgmlType::Q8_0 => {
            let fmt = match ty {
                GgmlType::Q4_0 => reference::gguf::GgufFormat::Q4_0,
                GgmlType::Q4_K => reference::gguf::GgufFormat::Q4K,
                GgmlType::MXFP4 => reference::gguf::GgufFormat::MXFP4,
                GgmlType::Q8_0 => reference::gguf::GgufFormat::Q8_0,
                _ => unreachable!(),
            };
            let mut out = Vec::new();
            for row in vals.chunks_exact(cols) {
                out.extend_from_slice(&reference::gguf_quant::quantize(fmt, row, None).unwrap());
            }
            out
        }
        other => panic!("unsupported ty {other:?}"),
    }
}

fn write_lfm2_with_d(path: &Path, expert_ty: GgmlType, d: usize) {
    let (nh, nkv, hd, k_conv, e, ff, fe, vocab) = (4usize, 2usize, d / 4, 3usize, 4usize, d, d, 264usize);
    let layers = "CCAC";
    let arch = "lfm2moe";
    let k = |s: &str| format!("{arch}.{s}");
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let mut bs: Vec<u8> = (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF).collect();
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut extra = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut map = ['\0'; 256];
    for (&b, &c) in bs.iter().zip(&cs) {
        map[b as usize] = char::from_u32(c).unwrap();
    }
    let mut toks: Vec<String> = vec!["<pad>".into(), "<eos>".into(), "<bos>".into(), "<unk>".into()];
    toks.extend(map.into_iter().map(|c| c.to_string()));
    while toks.len() < vocab {
        toks.push(format!("w{}", toks.len()));
    }
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (k("block_count"), Value::U32(4)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(ff as u32)),
        (k("attention.head_count"), Value::U32(nh as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(kv))),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-5)),
        (k("rope.freq_base"), Value::F32(10_000.0)),
        (k("shortconv.l_cache"), Value::U32(k_conv as u32)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        (k("expert_count"), Value::U32(e as u32)),
        (k("expert_used_count"), Value::U32(2)),
        (k("expert_feed_forward_length"), Value::U32(fe as u32)),
        (k("leading_dense_block_count"), Value::U32(2)),
        (k("expert_gating_func"), Value::U32(2)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("lfm2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 100u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, offset: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let cols = dims[0];
        let v: Vec<f32> = det_vals(n, seed, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name, ty, dims }, encode_ty(&v, cols, ty)));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.4, 0.0);
    add("token_embd_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    for (i, c) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        if c == 'C' {
            add(p("shortconv.in_proj.weight"), GgmlType::BF16, vec![d, 3 * d], 0.2, 0.0);
            add(p("shortconv.conv.weight"), GgmlType::F32, vec![k_conv, d], 0.25, 0.0);
            add(p("shortconv.out_proj.weight"), GgmlType::BF16, vec![d, d], 0.2, 0.0);
        } else {
            add(p("attn_q.weight"), GgmlType::BF16, vec![d, nh * hd], 0.2, 0.0);
            add(p("attn_k.weight"), GgmlType::BF16, vec![d, nkv * hd], 0.2, 0.0);
            add(p("attn_v.weight"), GgmlType::BF16, vec![d, nkv * hd], 0.2, 0.0);
            add(p("attn_output.weight"), GgmlType::BF16, vec![nh * hd, d], 0.2, 0.0);
            add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
            add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        if i < 2 {
            add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, ff], 0.2, 0.0);
            add(p("ffn_up.weight"), GgmlType::BF16, vec![d, ff], 0.2, 0.0);
            add(p("ffn_down.weight"), GgmlType::BF16, vec![ff, d], 0.2, 0.0);
        } else {
            add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, e], 0.6, 0.0);
            add(p("exp_probs_b.bias"), GgmlType::F32, vec![e], 0.15, 0.0);
            add(p("ffn_gate_exps.weight"), expert_ty, vec![d, fe, e], 0.2, 0.0);
            add(p("ffn_up_exps.weight"), expert_ty, vec![d, fe, e], 0.2, 0.0);
            add(p("ffn_down_exps.weight"), expert_ty, vec![fe, d, e], 0.2, 0.0);
        }
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

fn load_exact(path: &Path, dev: Device) -> (LlamaModel, Tokenizer) {
    let g = Gguf::open(path, dev).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    m.matmul_impl = MatmulImpl::Exact;
    (m, tok)
}

fn lax_drift() -> CoreDriftThresholds {
    CoreDriftThresholds {
        max_kl: 100.0,
        max_ppl_rel: 100.0,
        max_router_tv: 1.0,
        min_router_jaccard: 0.0,
        max_router_js: None,
    }
}

#[test]
fn quant_core_init_step_exact_t2_and_fast_train_and_allow_t2_flag() {
    for &(ty, d, label) in &[
        (GgmlType::Q4_K, 256usize, "Q4_K"),
        (GgmlType::Q4_0, 32usize, "Q4_0"),
        (GgmlType::MXFP4, 32usize, "MXFP4"),
    ] {
        let dir = TmpPath::dir("s2a", &format!("quant_{label}"));
        let core = dir.join("core.gguf");
        write_lfm2_with_d(&core, ty, d);

        let (mut m_cpu, tok_cpu) = load_exact(&core, Device::Cpu);
        let (mut m_gpu, tok_gpu) = load_exact(&core, Device::Gpu);
        let ws_cpu = dir.join("ws_cpu.extent.open");
        let ws_gpu = dir.join("ws_gpu.extent.open");
        let ws_ft = dir.join("ws_ft.extent.open");

        let init_opts = ExtentInitOptions {
            extent_id: format!("q_{}", label.to_ascii_lowercase()),
            layers: vec![2, 3],
            experts_per_layer: 1,
            seal_at_docs: 1,
            anchor_probes: Vec::new(),
            index_card: format!("{label} core test"),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 42,
        };
        init_extent_workspace(&mut m_cpu, &core, &tok_cpu, &ws_cpu, &init_opts).unwrap();
        init_extent_workspace(&mut m_gpu, &core, &tok_gpu, &ws_gpu, &init_opts).unwrap();
        init_extent_workspace(&mut m_gpu, &core, &tok_gpu, &ws_ft, &init_opts).unwrap();

        let doc = "Quantized core auto-extent training document with distinct vocabulary.";
        cache_teacher_doc(&m_cpu, &core, &tok_cpu, &ws_cpu, "d1", doc, Some(16), &[]).unwrap();
        cache_teacher_doc(&m_gpu, &core, &tok_gpu, &ws_gpu, "d1", doc, Some(16), &[]).unwrap();
        cache_teacher_doc(&m_gpu, &core, &tok_gpu, &ws_ft, "d1", doc, Some(16), &[]).unwrap();

        let step_exact = ExtentStepOptions {
            lr: 5e-4,
            grad_checkpoint: 1,
            skip_preflight: true,
            drift: lax_drift(),
            ..ExtentStepOptions::default()
        };
        let out_cpu = run_extent_step(&mut m_cpu, &core, &tok_cpu, &ws_cpu, &step_exact).unwrap();
        let out_gpu = run_extent_step(&mut m_gpu, &core, &tok_gpu, &ws_gpu, &step_exact).unwrap();
        let want_warn = format!(
            "warning: extent: using T2 scalar GgufMatmulT backward on {label} Core; expect reduced step throughput"
        );
        assert!(out_cpu.warnings.contains(&want_warn), "missing pinned T2 warning on CPU: {:?}", out_cpu.warnings);
        assert!(out_gpu.warnings.contains(&want_warn), "missing pinned T2 warning on GPU: {:?}", out_gpu.warnings);
        assert_eq!(out_gpu.receipt.exec_mode, "exact");
        assert!(out_gpu.receipt.to_json_line().contains("\"exec_mode\":\"exact\""));

        // Exact T2 quantized Core backward GPU == CPU must be strict 0-ULP!
        let (st_c, _) = StagingDir::open_exclusive(&ws_cpu).unwrap();
        let (st_g, _) = StagingDir::open_exclusive(&ws_gpu).unwrap();
        let ov_c = load_open_weights_safetensors(&ws_cpu.join(&st_c.manifest.weights_file), &st_c.manifest, Device::Cpu).unwrap();
        let ov_g = load_open_weights_safetensors(&ws_gpu.join(&st_g.manifest.weights_file), &st_g.manifest, Device::Gpu).unwrap();
        for l in [2usize, 3] {
            assert_eq!(ov_c[&l].router_w.to_bits().unwrap(), ov_g[&l].router_w.to_bits().unwrap(), "{label} l={l} router_w GPU!=CPU");
            assert_eq!(ov_c[&l].gate.to_bits().unwrap(), ov_g[&l].gate.to_bits().unwrap(), "{label} l={l} gate GPU!=CPU");
            assert_eq!(ov_c[&l].down.to_bits().unwrap(), ov_g[&l].down.to_bits().unwrap(), "{label} l={l} down GPU!=CPU");
        }

        // Opt-in `--fast-train` on GPU: succeeds, no T2 scalar warning, echoes `"exec_mode":"fast_train"`.
        let step_ft = ExtentStepOptions { fast_train: true, ..step_exact.clone() };
        let out_ft = run_extent_step(&mut m_gpu, &core, &tok_gpu, &ws_ft, &step_ft).unwrap();
        assert!(!out_ft.warnings.contains(&want_warn), "--fast-train should not emit T2 scalar warning");
        assert_eq!(out_ft.receipt.exec_mode, "fast_train");
        assert!(out_ft.receipt.to_json_line().contains("\"exec_mode\":\"fast_train\""));

        // `--fast-train` on CPU fails closed.
        let err_cpu_ft = run_extent_step(&mut m_cpu, &core, &tok_cpu, &ws_cpu, &step_ft).unwrap_err();
        assert!(err_cpu_ft.to_string().contains("--fast-train requires Device::Gpu"), "got: {err_cpu_ft}");
    }

    // Q8_0 requires explicit `--allow-t2-quant-backward`.
    let dir = TmpPath::dir("s2a", "q8_gate");
    let q8_core = dir.join("q8.gguf");
    write_synth_lfm2_gguf(&q8_core, GgmlType::Q8_0, 2);
    let (mut m_q8, tok_q8) = load_exact(&q8_core, Device::Cpu);
    let ws_q8 = dir.join("ws_q8.extent.open");
    let mut init_q8 = ExtentInitOptions {
        extent_id: "q8_test".into(),
        layers: vec![2, 3],
        experts_per_layer: 1,
        seal_at_docs: 1,
        anchor_probes: Vec::new(),
        index_card: String::new(),
        no_prefix_cache: false,
        allow_t2_quant_backward: false,
        seed: 7,
    };
    let err = init_extent_workspace(&mut m_q8, &q8_core, &tok_q8, &ws_q8, &init_q8).unwrap_err();
    assert!(err.to_string().contains("Slice 1 training requires BF16 Core weights"));
    init_q8.allow_t2_quant_backward = true;
    init_extent_workspace(&mut m_q8, &q8_core, &tok_q8, &ws_q8, &init_q8).unwrap();
    cache_teacher_doc(&m_q8, &q8_core, &tok_q8, &ws_q8, "d1", "q8 doc text", Some(12), &[]).unwrap();
    let step_q8 = ExtentStepOptions {
        allow_t2_quant_backward: true,
        skip_preflight: true,
        drift: lax_drift(),
        ..ExtentStepOptions::default()
    };
    let out_q8 = run_extent_step(&mut m_q8, &q8_core, &tok_q8, &ws_q8, &step_q8).unwrap();
    assert!(out_q8.warnings.iter().any(|w| w.contains("using T2 scalar GgufMatmulT backward on Q8_0 Core")));
}

#[test]
fn gemma4_yoco_prefix_cache_and_step_zero_ulp() {
    let dir = TmpPath::dir("s2a", "gemma4_yoco");
    let g4_path = dir.join("g4_yoco.gguf");
    // 4 layers: SWA donor 0, Global donor 1, shared SWA 2, shared Global 3 (`<= 2` donors cached).
    write_synth_gemma4_gguf(&g4_path, GgmlType::BF16, 2);

    for dev in [Device::Cpu, Device::Gpu] {
        let (mut m, tok) = load_exact(&g4_path, dev);
        // Slice 1 boundary helper still refuses split at L_start = 2.
        assert!(check_gemma4_yoco_boundary(&m, 2, false).is_err());
        // Slice 2a YOCO prefix cache lifts refusal when `<= 2` donors (`[0, 1]`).
        check_gemma4_yoco_prefix_cache(&m, 2, false).unwrap();
        assert_eq!(gemma4_yoco_required_donors(&m, 2).unwrap(), vec![0, 1]);

        let toks = vec![2u32, 10, 11, 12, 13, 14];
        let st = forward_prefix_state_until(&m, &toks, 2).unwrap();
        assert_eq!(st.yoco_donors.len(), 2);
        let resume = PrefixResumeState {
            h: &st.h,
            l_start: 2,
            yoco_donors: &st.yoco_donors,
            ple_slice: st.ple_slice.as_ref(),
        };
        let empty = BTreeMap::new();
        let (h_full, _, _) = forward_with_extent_overlay(&m, &toks, None, &empty, &[2, 3], false).unwrap();
        let (h_cached, _, _) = forward_with_extent_overlay_prefix(&m, &toks, Some(&resume), &empty, &[2, 3], false).unwrap();
        rustymetal::eval(&[&h_full, &h_cached]).unwrap();
        assert_eq!(h_full.to_bits().unwrap(), h_cached.to_bits().unwrap(), "Gemma4 YOCO prefix forward != uncached on {dev:?}");

        // End-to-end `init` + `step` with YOCO prefix cache vs `--no-prefix-cache` must match 0-ULP!
        let ws_cached = dir.join(format!("ws_c_{dev:?}.extent.open"));
        let ws_nocache = dir.join(format!("ws_nc_{dev:?}.extent.open"));
        let mut init_o = ExtentInitOptions {
            extent_id: "g4_yoco".into(),
            layers: vec![2, 3],
            experts_per_layer: 1,
            seal_at_docs: 1,
            anchor_probes: Vec::new(),
            index_card: String::new(),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 19,
        };
        init_extent_workspace(&mut m, &g4_path, &tok, &ws_cached, &init_o).unwrap();
        init_o.no_prefix_cache = true;
        init_extent_workspace(&mut m, &g4_path, &tok, &ws_nocache, &init_o).unwrap();

        let doc = "Gemma 4 YOCO donor KV prefix stream parity verification.";
        cache_teacher_doc(&m, &g4_path, &tok, &ws_cached, "d1", doc, Some(10), &[]).unwrap();
        cache_teacher_doc(&m, &g4_path, &tok, &ws_nocache, "d1", doc, Some(10), &[]).unwrap();

        let step_c = ExtentStepOptions {
            grad_checkpoint: 1,
            no_prefix_cache: false,
            skip_preflight: true,
            drift: lax_drift(),
            ..ExtentStepOptions::default()
        };
        let step_nc = ExtentStepOptions { no_prefix_cache: true, ..step_c.clone() };
        run_extent_step(&mut m, &g4_path, &tok, &ws_cached, &step_c).unwrap();
        run_extent_step(&mut m, &g4_path, &tok, &ws_nocache, &step_nc).unwrap();

        let (sc, _) = StagingDir::open_exclusive(&ws_cached).unwrap();
        let (snc, _) = StagingDir::open_exclusive(&ws_nocache).unwrap();
        let ov_c = load_open_weights_safetensors(&ws_cached.join(&sc.manifest.weights_file), &sc.manifest, dev).unwrap();
        let ov_nc = load_open_weights_safetensors(&ws_nocache.join(&snc.manifest.weights_file), &snc.manifest, dev).unwrap();
        for l in [2usize, 3] {
            assert_eq!(ov_c[&l].router_w.to_bits().unwrap(), ov_nc[&l].router_w.to_bits().unwrap(), "G4 YOCO {dev:?} l={l} router_w");
            assert_eq!(ov_c[&l].gate.to_bits().unwrap(), ov_nc[&l].gate.to_bits().unwrap(), "G4 YOCO {dev:?} l={l} gate");
            assert_eq!(ov_c[&l].down.to_bits().unwrap(), ov_nc[&l].down.to_bits().unwrap(), "G4 YOCO {dev:?} l={l} down");
        }
    }
}

#[test]
fn qwen4_hc4_extent_overlay_prefix_cache_and_ple_skip() {
    let dir = TmpPath::dir("s2a", "qwen4_hc4");
    let q4_path = dir.join("q4.gguf");
    tiny_qwen4::write_dense(&q4_path, 4).unwrap();

    for dev in [Device::Cpu, Device::Gpu] {
        let (mut m, tok) = load_exact(&q4_path, dev);
        assert_eq!(m.qwen4.as_ref().unwrap().config.hc_count, 4);
        assert_eq!(m.qwen4.as_ref().unwrap().config.ple.as_ref().unwrap().layer, 1);

        let toks = vec![1u32, 2, 3, 4, 5, 6];
        // Split at L_start = 2 (`L_start > ple.layer = 1`): skips PLE reads on resume!
        let st = forward_prefix_state_until(&m, &toks, 2).unwrap();
        assert_eq!(st.h.shape(), [1, toks.len(), 4, m.config.hidden_size]);
        let resume = PrefixResumeState {
            h: &st.h,
            l_start: 2,
            yoco_donors: &[],
            ple_slice: None,
        };
        let empty = BTreeMap::new();
        let (h_full, _, _) = forward_with_extent_overlay(&m, &toks, None, &empty, &[2, 3], false).unwrap();
        let (h_pref, _, _) = forward_with_extent_overlay_prefix(&m, &toks, Some(&resume), &empty, &[2, 3], false).unwrap();
        rustymetal::eval(&[&h_full, &h_pref]).unwrap();
        assert_eq!(h_full.to_bits().unwrap(), h_pref.to_bits().unwrap(), "Qwen4 HC=4 prefix forward != uncached on {dev:?}");

        // End-to-end `init` + `cache-teacher` + `step` with `RMSTREAM` `hc=4` prefix cache vs uncached.
        let ws_c = dir.join(format!("ws_c_{dev:?}.extent.open"));
        let ws_nc = dir.join(format!("ws_nc_{dev:?}.extent.open"));
        let q4_anchors: Vec<String> = (0..16u8)
            .map(|i| format!("abcde{}", (b'a' + i) as char))
            .collect();
        let init_o = ExtentInitOptions {
            extent_id: "q4_hc4".into(),
            layers: vec![2, 3],
            experts_per_layer: 1,
            seal_at_docs: 1,
            anchor_probes: q4_anchors,
            index_card: "qwen4 hc4 test".into(),
            no_prefix_cache: false,
            allow_t2_quant_backward: false,
            seed: 23,
        };
        init_extent_workspace(&mut m, &q4_path, &tok, &ws_c, &init_o).unwrap();
        init_extent_workspace(&mut m, &q4_path, &tok, &ws_nc, &init_o).unwrap();

        let doc = "abcdefghijklmnopqrstuv";
        cache_teacher_doc(&m, &q4_path, &tok, &ws_c, "d1", doc, Some(10), &[]).unwrap();
        cache_teacher_doc(&m, &q4_path, &tok, &ws_nc, "d1", doc, Some(10), &[]).unwrap();

        let step_c = ExtentStepOptions {
            grad_checkpoint: 1,
            no_prefix_cache: false,
            skip_preflight: true,
            drift: lax_drift(),
            ..ExtentStepOptions::default()
        };
        let step_nc = ExtentStepOptions { no_prefix_cache: true, ..step_c.clone() };
        run_extent_step(&mut m, &q4_path, &tok, &ws_c, &step_c).unwrap();
        run_extent_step(&mut m, &q4_path, &tok, &ws_nc, &step_nc).unwrap();

        let (sc, _) = StagingDir::open_exclusive(&ws_c).unwrap();
        let (snc, _) = StagingDir::open_exclusive(&ws_nc).unwrap();
        let ov_c = load_open_weights_safetensors(&ws_c.join(&sc.manifest.weights_file), &sc.manifest, dev).unwrap();
        let ov_nc = load_open_weights_safetensors(&ws_nc.join(&snc.manifest.weights_file), &snc.manifest, dev).unwrap();
        for l in [2usize, 3] {
            assert_eq!(ov_c[&l].router_w.to_bits().unwrap(), ov_nc[&l].router_w.to_bits().unwrap(), "Qwen4 {dev:?} l={l} router_w");
            assert_eq!(ov_c[&l].gate.to_bits().unwrap(), ov_nc[&l].gate.to_bits().unwrap(), "Qwen4 {dev:?} l={l} gate");
            assert_eq!(ov_c[&l].down.to_bits().unwrap(), ov_nc[&l].down.to_bits().unwrap(), "Qwen4 {dev:?} l={l} down");
        }
    }
}

#[test]
fn allow_quant_transfer_and_symmetric_router_transform() {
    let dir = TmpPath::dir("s2a", "quant_transfer");
    let bf16_core = dir.join("core_bf16.gguf");
    let q40_core = dir.join("core_q40.gguf");
    let mismatch_core = dir.join("core_mismatch.gguf");
    write_lfm2_with_d(&bf16_core, GgmlType::BF16, 32);
    write_lfm2_with_d(&q40_core, GgmlType::Q4_0, 32);
    write_lfm2_with_d(&mismatch_core, GgmlType::Q4_0, 64);

    let (mut m_bf16, tok) = load_exact(&bf16_core, Device::Cpu);
    let ws = dir.join("ws.extent.open");
    let init_o = ExtentInitOptions {
        extent_id: "transfer_ext".into(),
        layers: vec![2, 3],
        experts_per_layer: 1,
        seal_at_docs: 1,
        anchor_probes: Vec::new(),
        index_card: String::new(),
        no_prefix_cache: false,
        allow_t2_quant_backward: false,
        seed: 31,
    };
    init_extent_workspace(&mut m_bf16, &bf16_core, &tok, &ws, &init_o).unwrap();
    cache_teacher_doc(&m_bf16, &bf16_core, &tok, &ws, "d1", "quant transfer test doc", Some(10), &[]).unwrap();
    run_extent_step(
        &mut m_bf16,
        &bf16_core,
        &tok,
        &ws,
        &ExtentStepOptions { skip_preflight: true, drift: lax_drift(), ..ExtentStepOptions::default() },
    ).unwrap();

    // Seal with optional orthogonal rotation R_l folded alone (`s_l = 1.0`).
    let d = m_bf16.config.hidden_size;
    let mut rot = vec![0.0_f32; d * d];
    for i in 0..d {
        // Orthogonal permutation-with-sign matrix (`R^T R = I`).
        let j = (i + 1) % d;
        rot[i * d + j] = if i % 2 == 0 { 1.0 } else { -1.0 };
    }
    let ext_plain = dir.join("plain.extent.gguf");
    seal_extent_workspace(
        &m_bf16,
        &bf16_core,
        &tok,
        &ws,
        &ext_plain,
        &ExtentSealOptions { quant: SealQuantPolicy::Fixed(GgmlType::BF16), allow_unexamined: true, ..Default::default() },
    ).unwrap();
    let ext_rot = dir.join("rot.extent.gguf");
    let mut rot_map = BTreeMap::new();
    rot_map.insert(2usize, rot.clone());
    seal_extent_workspace(
        &m_bf16,
        &bf16_core,
        &tok,
        &ws,
        &ext_rot,
        &ExtentSealOptions {
            quant: SealQuantPolicy::Fixed(GgmlType::BF16),
            allow_unexamined: true,
            router_rotation_by_layer: rot_map,
            ..Default::default()
        },
    ).unwrap();
    let hdr_plain = inspect_extent_gguf(&ext_plain).unwrap();
    let hdr_rot = inspect_extent_gguf(&ext_rot).unwrap();
    assert_eq!(hdr_plain.meta.core_compat_sha256, hdr_rot.meta.core_compat_sha256);

    // Default mount onto differently-quantized Q4_0 Core fails closed (`core fingerprint mismatch`).
    let (mut m_q40, _) = load_exact(&q40_core, Device::Cpu);
    let args_strict = ExtentCliArgs { extents: vec![ext_plain.clone()], ..Default::default() };
    let err_fp = mount_extents_onto_model(&mut m_q40, &q40_core, &args_strict, 1, None)
        .err()
        .expect("expected strict fingerprint mismatch");
    assert!(err_fp.to_string().contains("core fingerprint mismatch"), "got: {err_fp}");

    // Opt-in `--allow-quant-transfer` succeeds via `core_compat_sha256` + symmetric `s_l * R_l`.
    let args_xfer = ExtentCliArgs {
        extents: vec![ext_plain.clone()],
        allow_quant_transfer: true,
        ..Default::default()
    };
    let mut tf_map = BTreeMap::new();
    tf_map.insert(2usize, RouterSymmetryTransform { scale: 2.5, rotation_d_by_d: Some(rot.clone()) });
    let mounted = mount_extents_onto_model_with_transforms(&mut m_q40, &q40_core, &args_xfer, 1, None, &tf_map).unwrap();
    assert!(mounted.infos.iter().any(|s| s.contains("--allow-quant-transfer")), "missing xfer info: {:?}", mounted.infos);

    // Structurally incompatible Core still fails closed even with `--allow-quant-transfer`.
    let (mut m_bad, _) = load_exact(&mismatch_core, Device::Cpu);
    let err_compat = mount_extents_onto_model(&mut m_bad, &mismatch_core, &args_xfer, 1, None)
        .err()
        .expect("expected core compat mismatch");
    assert!(err_compat.to_string().contains("core compat mismatch"), "got: {err_compat}");

    // Verify symmetric `s_l * R_l` logit symmetry & `fold_router_rotation_only_f32` unit-scale property.
    let w_test = Array::from_slice(&det_vals(5 * d, 777, 0.5), &[5, d], Device::Cpu).unwrap();
    let b_test = Array::from_slice(&det_vals(5, 778, 0.2), &[5], Device::Cpu).unwrap();
    let tf = RouterSymmetryTransform { scale: 3.0, rotation_d_by_d: Some(rot.clone()) };
    let (w_tf, b_tf) = tf.apply_symmetric_f32(&w_test, Some(&b_test)).unwrap();
    let w_rot_only = fold_router_rotation_only_f32(&w_test, &rot).unwrap();
    let r_arr = Array::from_slice(&rot, &[d, d], Device::Cpu).unwrap();
    let x = Array::from_slice(&det_vals(4 * d, 779, 0.5), &[4, d], Device::Cpu).unwrap();
    let x_rot = x.try_matmul(&r_arr.try_t().unwrap()).unwrap();
    let logits_base = x.try_matmul(&w_test.try_t().unwrap()).unwrap().try_binary(&b_test, rustymetal::BinaryOp::Add).unwrap();
    let logits_tf = x_rot.try_matmul(&w_tf.try_t().unwrap()).unwrap().try_binary(&b_tf.unwrap(), rustymetal::BinaryOp::Add).unwrap();
    let logits_rot_only = x_rot.try_matmul(&w_rot_only.try_t().unwrap()).unwrap();
    let logits_orig_nobias = x.try_matmul(&w_test.try_t().unwrap()).unwrap();
    rustymetal::eval(&[&logits_base, &logits_tf, &logits_rot_only, &logits_orig_nobias]).unwrap();
    for (a, b) in logits_base.to_vec().unwrap().iter().zip(logits_tf.to_vec().unwrap()) {
        assert!((a * 3.0 - b).abs() < 1e-4, "symmetric scale+rotation mismatch: {}*3 != {}", a, b);
    }
    for (a, b) in logits_orig_nobias.to_vec().unwrap().iter().zip(logits_rot_only.to_vec().unwrap()) {
        assert!((a - b).abs() < 1e-5, "R_l-only fold must preserve unit scale: {a} != {b}");
    }

    // Invalid scale / rotation must fail closed.
    let bad_s = RouterSymmetryTransform { scale: 0.0, rotation_d_by_d: None };
    assert!(bad_s.validate(d).unwrap_err().to_string().contains("invalid router symmetry scale"));
    let bad_nan = RouterSymmetryTransform { scale: f32::NAN, rotation_d_by_d: None };
    assert!(bad_nan.validate(d).is_err());
    let bad_r = RouterSymmetryTransform { scale: 1.0, rotation_d_by_d: Some(vec![1.0; d]) };
    assert!(bad_r.validate(d).unwrap_err().to_string().contains("invalid router rotation"));
}

/// Synthetic 4-layer Gemma 4 MoE GGUF with BOTH YOCO (`shared_kv_layers = 2`) AND PLE (`d_ple = 8`)
/// to prove `RMSTREAM` v1 caches both `<= 2` YOCO donors AND `ple_all[:, :, L_start..N, :]` to 0-ULP.
fn write_gemma4_yoco_ple(path: &Path) {
    let (d, im, h, hd_swa, hd_glo, swa_w, n_layers, vocab, d_ple) =
        (32usize, 32usize, 2usize, 16usize, 32usize, 3usize, 4usize, 264usize, 8usize);
    let is_swa = vec![true, false, true, false];
    let hkv_per_layer = vec![2u32, 1, 2, 1];
    let (n_exp, top_k, eff) = (4usize, 2usize, 32usize);
    let mut toks: Vec<String> = vec!["<pad>".into(), "<eos>".into(), "<bos>".into(), "<unk>".into()];
    let mut tok_types: Vec<i32> = vec![3, 3, 3, 2];
    for b in 0..=255u8 {
        toks.push(format!("<0x{b:02X}>"));
        tok_types.push(6);
    }
    while toks.len() < vocab {
        toks.push(format!("p{}", toks.len()));
        tok_types.push(1);
    }
    let k = |s: &str| format!("gemma4.{s}");
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        (k("block_count"), Value::U32(n_layers as u32)),
        (k("context_length"), Value::U32(128)),
        (k("embedding_length"), Value::U32(d as u32)),
        (k("feed_forward_length"), Value::U32(im as u32)),
        (k("attention.head_count"), Value::U32(h as u32)),
        (k("attention.head_count_kv"), Value::Array(ArrayValue::U32(hkv_per_layer.clone()))),
        (k("attention.key_length"), Value::U32(hd_glo as u32)),
        (k("attention.value_length"), Value::U32(hd_glo as u32)),
        (k("attention.key_length_swa"), Value::U32(hd_swa as u32)),
        (k("attention.value_length_swa"), Value::U32(hd_swa as u32)),
        (k("rope.dimension_count"), Value::U32(hd_glo as u32)),
        (k("rope.dimension_count_swa"), Value::U32(hd_swa as u32)),
        (k("rope.freq_base"), Value::F32(1_000_000.0)),
        (k("rope.freq_base_swa"), Value::F32(10_000.0)),
        (k("attention.layer_norm_rms_epsilon"), Value::F32(1e-6)),
        (k("attention.sliding_window"), Value::U32(swa_w as u32)),
        (k("attention.sliding_window_pattern"), Value::Array(ArrayValue::Bool(is_swa.clone()))),
        (k("attention.shared_kv_layers"), Value::U32(2)),
        (k("embedding_length_per_layer_input"), Value::U32(d_ple as u32)),
        (k("final_logit_softcapping"), Value::F32(30.0)),
        (k("vocab_size"), Value::U32(vocab as u32)),
        (k("expert_count"), Value::U32(n_exp as u32)),
        (k("expert_used_count"), Value::U32(top_k as u32)),
        (k("expert_feed_forward_length"), Value::U32(eff as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ("tokenizer.ggml.bos_token_id".into(), Value::U32(2)),
        ("tokenizer.ggml.eos_token_id".into(), Value::U32(1)),
        ("tokenizer.ggml.add_bos_token".into(), Value::Bool(true)),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut seed = 800u64;
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, scale: f32, offset: f32| {
        seed += 1;
        let n: usize = dims.iter().product();
        let cols = dims[0];
        let v: Vec<f32> = det_vals(n, seed, scale).into_iter().map(|x| x + offset).collect();
        entries.push((TensorSpec { name, ty, dims }, encode_ty(&v, cols, ty)));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.35, 0.0);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 0.1, 1.0);
    add("rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], 0.0, 1.0);
    add("per_layer_token_embd.weight".into(), GgmlType::BF16, vec![n_layers * d_ple, vocab], 0.25, 0.0);
    add("per_layer_model_proj.weight".into(), GgmlType::BF16, vec![d, n_layers * d_ple], 0.2, 0.0);
    add("per_layer_proj_norm.weight".into(), GgmlType::F32, vec![d_ple], 0.1, 1.0);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        let swa = is_swa[i];
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.25, 0.0);
        if i < 2 {
            add(p("attn_k.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            if swa {
                add(p("attn_v.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.25, 0.0);
            }
            add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        }
        add(p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.25, 0.0);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 0.1, 1.0);
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(p("ffn_up.weight"), GgmlType::BF16, vec![d, im], 0.25, 0.0);
        add(p("ffn_down.weight"), GgmlType::BF16, vec![im, d], 0.25, 0.0);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("inp_gate.weight"), GgmlType::BF16, vec![d, d_ple], 0.2, 0.0);
        add(p("proj.weight"), GgmlType::BF16, vec![d_ple, d], 0.2, 0.0);
        add(p("post_norm.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("layer_output_scale.weight"), GgmlType::F32, vec![1], 0.0, 0.9);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, n_exp], 0.6, 0.0);
        add(p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], 0.0, 1.0);
        add(p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 0.1, 1.0);
        add(p("ffn_gate_exps.weight"), GgmlType::BF16, vec![d, eff, n_exp], 0.25, 0.0);
        add(p("ffn_up_exps.weight"), GgmlType::BF16, vec![d, eff, n_exp], 0.25, 0.0);
        add(p("ffn_down_exps.weight"), GgmlType::BF16, vec![eff, d, n_exp], 0.25, 0.0);
        add(p("ffn_down_exps.scale"), GgmlType::F32, vec![n_exp], 0.1, 0.5);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn gemma4_yoco_plus_ple_rmstream_prefix_cache_zero_ulp() {
    let dir = TmpPath::dir("s2a", "g4_yoco_ple");
    let g4_path = dir.join("g4_yoco_ple.gguf");
    write_gemma4_yoco_ple(&g4_path);
    let (mut m, tok) = load_exact(&g4_path, Device::Gpu);

    let toks = vec![2u32, 12, 13, 14, 15, 16];
    let st = forward_prefix_state_until(&m, &toks, 2).unwrap();
    assert_eq!(st.yoco_donors.len(), 2);
    let ple = st.ple_slice.as_ref().expect("expected cached ple_all[:, :, 2..4, :]");
    assert_eq!(ple.shape(), [1, toks.len(), 2, 8]);

    let ws_c = dir.join("ws_c.extent.open");
    let ws_nc = dir.join("ws_nc.extent.open");
    let init_o = ExtentInitOptions {
        extent_id: "g4_ple".into(),
        layers: vec![2, 3],
        experts_per_layer: 1,
        seal_at_docs: 1,
        anchor_probes: Vec::new(),
        index_card: String::new(),
        no_prefix_cache: false,
        allow_t2_quant_backward: false,
        seed: 55,
    };
    init_extent_workspace(&mut m, &g4_path, &tok, &ws_c, &init_o).unwrap();
    init_extent_workspace(&mut m, &g4_path, &tok, &ws_nc, &init_o).unwrap();
    let doc = "Gemma 4 YOCO plus per-layer embedding prefix stream.";
    cache_teacher_doc(&m, &g4_path, &tok, &ws_c, "d1", doc, Some(10), &[]).unwrap();
    cache_teacher_doc(&m, &g4_path, &tok, &ws_nc, "d1", doc, Some(10), &[]).unwrap();
    let step_c = ExtentStepOptions { grad_checkpoint: 1, skip_preflight: true, drift: lax_drift(), ..Default::default() };
    let step_nc = ExtentStepOptions { no_prefix_cache: true, ..step_c.clone() };
    run_extent_step(&mut m, &g4_path, &tok, &ws_c, &step_c).unwrap();
    run_extent_step(&mut m, &g4_path, &tok, &ws_nc, &step_nc).unwrap();

    let (sc, _) = StagingDir::open_exclusive(&ws_c).unwrap();
    let (snc, _) = StagingDir::open_exclusive(&ws_nc).unwrap();
    let ov_c = load_open_weights_safetensors(&ws_c.join(&sc.manifest.weights_file), &sc.manifest, Device::Gpu).unwrap();
    let ov_nc = load_open_weights_safetensors(&ws_nc.join(&snc.manifest.weights_file), &snc.manifest, Device::Gpu).unwrap();
    for l in [2usize, 3] {
        assert_eq!(ov_c[&l].router_w.to_bits().unwrap(), ov_nc[&l].router_w.to_bits().unwrap());
        assert_eq!(ov_c[&l].gate.to_bits().unwrap(), ov_nc[&l].gate.to_bits().unwrap());
        assert_eq!(ov_c[&l].down.to_bits().unwrap(), ov_nc[&l].down.to_bits().unwrap());
    }
}
