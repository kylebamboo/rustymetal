#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Targeted regression tests for Slice 1 (`wsp-session-persist-and-patch`) Fix Packet items:
//! 1. `--wsp-patch session.json` preserves non-default `collinearity_floor` 0-ULP on norm-preserving
//!    `ProjectColumns` and folds the floor into `canonical_patch_digest` / `serve` KV fingerprints.
//! 2. `wsp edit` preflights `--session-state` against `<out>/edits.json` (direct + hard link) at
//!    exit 2 and runs `export_edited_outputs` before `save_state` so failed exports preserve prior
//!    `session.json` bytes.
//! 3. `wsp edit` fails closed on `--wsp-patch` + `--save-checkpoint` / `--save-gguf` (exit 2), and
//!    `WeightEditSession::rollback` restores pre-existing `initial_wsp_patch_digest`.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use crate::mla_and_kda_fixtures::build_glm5next_gguf;
use rustymetal::gguf::Gguf;
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::serve::{PersistConfig, ServeConfig, serve_with_listener};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::report::ParsedReplayOp;
use rustymetal::wsp::{
    ColumnTarget, DEFAULT_COLLINEARITY_FLOOR, EditOp, ParsedSessionState, TensorTarget,
    WeightEditSession, apply_wsp_patch_file, canonical_ops_digest, canonical_patch_digest,
};
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use tmp_path::TmpPath;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_rustymetal")
}

fn write_tiny_tokenizer(dir: &Path, vocab: usize) {
    let mut vocab_entries = Vec::with_capacity(vocab);
    for i in 0..vocab {
        let tok = if i == 0 {
            "<|endoftext|>".to_string()
        } else if i <= 15 {
            ((b'a' + (i as u8 - 1)) as char).to_string()
        } else {
            format!("t{i}")
        };
        vocab_entries.push(format!("\"{tok}\":{i}"));
    }
    let tok_json = format!(
        r#"{{"version":"1.0","model":{{"type":"BPE","vocab":{{{}}},"merges":[]}},"pre_tokenizer":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"decoder":{{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}},"added_tokens":[]}}"#,
        vocab_entries.join(",")
    );
    std::fs::write(dir.join("tokenizer.json"), tok_json).unwrap();
}

fn write_dense_bf16(dir: &Path, seed: u64, d: usize, layers: usize) {
    let (v, h, hkv, hd, f) = (16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":{h},
        "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
        "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
    );
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_tiny_tokenizer(dir, v);
    let mut s = seed;
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u64 << 24) as f32);
                center + (2.0 * u - 1.0) * scale
            })
            .collect();
        arrs.push((name, Array::from_slice(&vals, shape, Device::Cpu).unwrap().astype(Dtype::BF16)));
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.35, 0.0);
    for l in 0..layers {
        let lp = format!("model.layers.{l}");
        add(format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.25, 0.0);
        add(format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25, 0.0);
        add(format!("{lp}.self_attn.q_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.self_attn.k_norm.weight"), &[hd], 0.1, 1.0);
        add(format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.25, 0.0);
        add(format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.25, 0.0);
        add(format!("{lp}.input_layernorm.weight"), &[d], 0.1, 1.0);
        add(format!("{lp}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
    }
    add("model.norm.weight".into(), &[d], 0.1, 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
}

fn down_bits(m: &LlamaModel, layer: usize) -> Vec<u32> {
    match &m.layers[layer].mlp {
        FeedForward::Dense(mlp) => match &mlp.down {
            Linear::Dense { w, .. } => w.to_bits().unwrap(),
            _ => unreachable!(),
        },
        _ => unreachable!(),
    }
}

fn down_col0_f32(m: &LlamaModel, layer: usize) -> Vec<f32> {
    let bits = down_bits(m, layer);
    let rows = m.config.hidden_size;
    let cols = bits.len() / rows;
    (0..rows).map(|r| Dtype::BF16.load(bits[r * cols])).collect()
}

fn glm5_down(model: &mut LlamaModel) -> &mut Array {
    let FeedForward::Dense(mlp) = &mut model.glm5.as_mut().unwrap().layers[0].mlp else {
        panic!("expected a dense GLM-5 fixture layer");
    };
    let Linear::Dense { w, .. } = &mut mlp.down else {
        panic!("expected a float GLM-5 down projection");
    };
    w
}

fn glm5_restore_fixture(work: &Path, model_dir: &Path) -> LlamaModel {
    let gguf_path = work.join("glm5.gguf");
    std::fs::write(&gguf_path, build_glm5next_gguf(0x6153, "kda_out.weight")).unwrap();
    let gguf = Gguf::open(&gguf_path, Device::Cpu).unwrap();
    let g5 = gguf.load_model().unwrap();
    assert!(g5.glm5.as_ref().unwrap().config.hc_mult > 1);

    // Give the synthetic GLM-5 model a matching W0 through a safetensors fixture.
    let (width, layers) = (g5.config.hidden_size, g5.config.num_layers);
    write_dense_bf16(model_dir, 0x6153, width, layers);
    let mut model = LlamaModel::load(model_dir, Device::Cpu).unwrap();
    model.config = g5.config;
    model.embed = g5.embed;
    model.norm = g5.norm;
    model.lm_head = g5.lm_head;
    model.layers.clear();
    model.glm5 = g5.glm5;

    *glm5_down(&mut model) = gguf.array("blk.0.ffn_down.weight").unwrap();
    model
}

#[test]
fn glm5_mhc_session_restore_refuses_each_basis_before_detach_and_replays_empty_basis() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-glm5-restore", "work");
    let mut model = glm5_restore_fixture(&work, &work.join("identity"));
    let width = model.config.hidden_size;
    let target = glm5_down(&mut model);
    assert!(target.is_mapped_weight());
    let original_bits = target.to_bits().unwrap();
    let cols = target.shape()[1];
    let initial_epoch = model.wsp_edit_epoch();
    let initial_digest = model.wsp_patch_digest();
    assert!(!model.wsp_mutated());

    let op = EditOp::ScaleColumns {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: vec![0],
        scale: 0.5,
    };
    let state = ParsedSessionState {
        w0_identity: model.w0_identity().unwrap().clone(),
        ple_identity: None,
        collinearity_floor: DEFAULT_COLLINEARITY_FLOOR,
        protected_ffn_basis: Default::default(),
        committed_basis: Default::default(),
        committed_keys: Default::default(),
        ops: vec![ParsedReplayOp {
            op: op.clone(),
            safetensors_tensor_name: Some("model.layers.0.mlp.down_proj.weight".into()),
            target_label: "layer.0.dense_mlp.down_proj".into(),
        }],
    };
    let mut unit = vec![0.0; width];
    unit[0] = 1.0;
    let mut protected = state.clone();
    protected.protected_ffn_basis.insert(0, vec![unit.clone()]);
    let mut committed = state.clone();
    committed.committed_basis.insert((0, TensorTarget::AttnOut), vec![unit]);

    for (field, with_basis) in [("protected_ffn_basis", protected), ("committed_basis", committed)] {
        let error = WeightEditSession::load_parsed_state(&mut model, with_basis).err().expect(field);
        let Error::Unsupported(message) = error else {
            panic!("{field}: {error}");
        };
        assert_eq!(
            message,
            "wsp: residual-direction edits, locators, AddRank1, and MGS are not supported on GLM-5 mHC multi-stream layers (token-dependent H_post pullback)",
            "{field}",
        );
        let target = glm5_down(&mut model);
        assert!(target.is_mapped_weight(), "{field} detached the edit target");
        assert_eq!(target.to_bits().unwrap(), original_bits, "{field} changed weight bits");
        assert_eq!(model.wsp_edit_epoch(), initial_epoch, "{field} changed the edit epoch");
        assert_eq!(model.wsp_patch_digest(), initial_digest, "{field} changed the digest");
        assert!(!model.wsp_mutated(), "{field} marked the model mutated");
    }

    let restored = WeightEditSession::load_parsed_state(&mut model, state).unwrap();
    assert_eq!(restored.applied_edits().len(), 1);
    assert_eq!(restored.open_snapshots(), 0);
    assert!(restored.protected_ffn_basis(0).is_empty());
    let mut expected_bits = original_bits;
    for bits in expected_bits.iter_mut().step_by(cols) {
        *bits = (f32::from_bits(*bits) * 0.5).to_bits();
    }
    let target = glm5_down(&mut model);
    assert!(!target.is_mapped_weight());
    assert_eq!(target.to_bits().unwrap(), expected_bits);
    assert!(model.wsp_mutated());
    assert_eq!(model.wsp_edit_epoch(), initial_epoch + 1);
    assert_eq!(model.wsp_patch_digest(), Some(canonical_ops_digest(&[op])));
}

#[test]
fn glm5_mhc_refuses_mixed_and_malformed_persisted_bases_before_detaching_weights() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-glm5-restore", "persisted");
    let model_dir = work.join("identity");
    let mut glm = glm5_restore_fixture(&work, &model_dir);
    let mut dense = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    assert_eq!(glm.w0_identity(), dense.w0_identity());

    let mut unit = vec![0.0; dense.config.hidden_size];
    unit[0] = 1.0;
    let op = EditOp::ScaleColumns {
        layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5,
    };
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut dense).unwrap();
    let mut session = WeightEditSession::new(&dense).unwrap();
    session.seed_protected_ffn_direction(0, &unit).unwrap();
    session.commit_direction(1, TensorTarget::AttnOut, &unit).unwrap();
    let unedited_dense = down_bits(&dense, 0);
    session.apply(&mut dense, &op).unwrap();
    let dense_expected = down_bits(&dense, 0);
    assert_ne!(dense_expected, unedited_dense);
    let valid_path = work.join("mixed.json");
    session.save_state(&dense, &valid_path).unwrap();
    let valid = std::fs::read_to_string(&valid_path).unwrap();
    let json::Json::Object(fields) = json::parse(&valid).unwrap() else {
        panic!("expected a persisted session object");
    };
    let original_bits = glm5_down(&mut glm).to_bits().unwrap();
    let initial_epoch = glm.wsp_edit_epoch();
    let initial_digest = glm.wsp_patch_digest();
    let check_unchanged = |model: &mut LlamaModel| {
        let target = glm5_down(model);
        assert!(target.is_mapped_weight());
        assert_eq!(target.to_bits().unwrap(), original_bits);
        assert_eq!(model.wsp_edit_epoch(), initial_epoch);
        assert_eq!(model.wsp_patch_digest(), initial_digest);
        assert!(!model.wsp_mutated());
    };

    let mut nonfinite = vec![json::Json::String("0000000000000000".into()); unit.len()];
    nonfinite[0] = json::Json::String("7ff0000000000000".into());
    let bad_committed = format!(
        r#"[{{"layer":1,"target":"attn_out","expert":null,"vectors_f64_bits_hex":[{}]}}]"#,
        json::Json::Array(nonfinite).to_json(),
    );
    for (field, replacement) in [
        ("protected_ffn_basis", r#"{"0":[["3ff0000000000000"]]}"#),
        ("committed_basis", bad_committed.as_str()),
    ] {
        let mut malformed = fields.clone();
        malformed.iter_mut().find(|(k, _)| k == field).unwrap().1 =
            json::parse(replacement).unwrap();
        let path = work.join(format!("{field}.json"));
        std::fs::write(&path, json::Json::Object(malformed).to_json()).unwrap();
        let err = WeightEditSession::load_state(&mut glm, &path).err().unwrap();
        let expected = format!(
            "session.json {field}: expected 16-char lowercase hex finite orthonormal f64"
        );
        assert!(matches!(err, Error::Format(ref msg) if *msg == expected), "{err:?}");
        check_unchanged(&mut glm);
    }

    let err = WeightEditSession::load_state(&mut glm, &valid_path).err().unwrap();
    assert!(matches!(
        err, Error::Unsupported(ref msg) if msg.contains("GLM-5 mHC multi-stream")
    ), "{err:?}");
    check_unchanged(&mut glm);
    assert_eq!(std::fs::read_to_string(&valid_path).unwrap(), valid);

    let mut control = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let restored = WeightEditSession::load_state(&mut control, &valid_path).unwrap();
    assert_eq!(down_bits(&control, 0), dense_expected);
    assert_eq!(control.wsp_patch_digest(), Some(canonical_ops_digest(&[op])));
    assert_eq!(restored.applied_edits().len(), 1);
    assert_eq!(restored.open_snapshots(), 0);
    let restored_path = work.join("restored.json");
    restored.save_state(&control, &restored_path).unwrap();
    let expected = json::parse(&valid).unwrap();
    let actual = json::parse(&std::fs::read_to_string(&restored_path).unwrap()).unwrap();
    for field in ["protected_ffn_basis", "committed_basis"] {
        assert_eq!(actual.get(field), expected.get(field), "{field}");
    }
}

fn http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> (u16, String) {
    let mut s = TcpStream::connect(addr).unwrap();
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    s.write_all(req.as_bytes()).unwrap();
    let mut resp = String::new();
    s.read_to_string(&mut resp).unwrap();
    let code = resp.lines().next().unwrap().split_whitespace().nth(1).unwrap().parse().unwrap();
    (code, resp)
}

#[test]
fn session_overlay_preserves_non_default_collinearity_floor_0ulp_and_kv_fingerprint() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-floor-overlay", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0x5555_4444_3333_2222, 16, 2);

    // Construct a unit direction `d` with cosine ~0.71 against column 0 so `alpha = 1.0`,
    // `norm_preserving = true` gives `n_new / n_old ≈ 0.70`, which triggers norm restoration
    // under default floor 0.15 but skips norm restoration under non-default floor 0.90.
    let probe_m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let col0 = down_col0_f32(&probe_m, 0);
    let mut ortho = vec![0.0_f32; col0.len()];
    ortho[0] = -col0[1];
    ortho[1] = col0[0];
    let c0_norm = col0.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let o_norm = ortho.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
    let mut dir_f32: Vec<f32> = col0
        .iter()
        .zip(&ortho)
        .map(|(&a, &b)| ((a as f64) / c0_norm * 0.71 + (b as f64) / o_norm * 0.70) as f32)
        .collect();
    let d_norm = dir_f32.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt() as f32;
    for x in &mut dir_f32 {
        *x /= d_norm;
    }

    let op = EditOp::ProjectColumns {
        layer: 0,
        target: ColumnTarget::DenseMlp,
        cols: vec![0],
        dir_f32,
        alpha: 1.0,
        norm_preserving: true,
    };

    // Apply at default floor (0.15) vs non-default floor (0.90).
    let mut m_015 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_015).unwrap();
    let mut s_015 = WeightEditSession::new(&m_015).unwrap();
    s_015.apply(&mut m_015, &op).unwrap();
    let state_015 = work.join("state_015.json");
    s_015.save_state(&m_015, &state_015).unwrap();

    let mut m_090 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_090).unwrap();
    let mut s_090 = WeightEditSession::with_collinearity_floor(&m_090, 0.90).unwrap();
    s_090.apply(&mut m_090, &op).unwrap();
    let state_090 = work.join("state_090.json");
    s_090.save_state(&m_090, &state_090).unwrap();

    let bits_015 = down_bits(&m_015, 0);
    let bits_090 = down_bits(&m_090, 0);
    assert_ne!(
        bits_015, bits_090,
        "test setup must trigger norm-restoration divergence between floor 0.15 and 0.90"
    );

    // Digest invariants: default floor == canonical_ops_digest; non-default differs.
    let ops = [op];
    assert_eq!(
        canonical_patch_digest(&ops, DEFAULT_COLLINEARITY_FLOOR),
        canonical_ops_digest(&ops)
    );
    assert_ne!(canonical_patch_digest(&ops, 0.90), canonical_ops_digest(&ops));
    assert_eq!(m_015.wsp_patch_digest(), Some(canonical_ops_digest(&ops)));
    assert_eq!(m_090.wsp_patch_digest(), Some(canonical_patch_digest(&ops, 0.90)));
    assert_ne!(m_015.wsp_patch_digest(), m_090.wsp_patch_digest());

    // Resume via `--session-state` and overlay via `--wsp-patch`: both match direct 0.90 0-ULP!
    let mut m_resume = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let _s_res = WeightEditSession::load_state(&mut m_resume, &state_090).unwrap();
    assert_eq!(down_bits(&m_resume, 0), bits_090, "load_state 0.90 must match direct 0-ULP");
    assert_eq!(m_resume.wsp_patch_digest(), m_090.wsp_patch_digest());

    let mut m_overlay = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let rep = apply_wsp_patch_file(&mut m_overlay, &model_dir, &state_090).unwrap();
    assert!(rep.from_session_state);
    assert_eq!(
        down_bits(&m_overlay, 0),
        bits_090,
        "--wsp-patch session.json must preserve non-default collinearity_floor 0-ULP"
    );
    assert_eq!(m_overlay.wsp_patch_digest(), m_090.wsp_patch_digest());

    // Persistent `serve` KV-cache fingerprint rejects `.rmxkv` saved under floor 0.15 when restarted
    // under floor 0.90 even though `ops[]` is identical!
    let slot_dir = work.join("kv_slots_floor");
    std::fs::create_dir_all(&slot_dir).unwrap();
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let cfg_for = |digest: [u8; 32]| ServeConfig {
        slots: 1,
        ctx_size: 32,
        prefill_chunk: 16,
        default_max_tokens: 2,
        persist: PersistConfig {
            slot_save_path: Some(slot_dir.clone()),
            model_id: format!(
                "{};wsp={}",
                rustymetal::serve::slot_store::file_identity(&model_dir),
                rustymetal::sha256::format_hex(&digest)
            ),
            ..Default::default()
        },
        ..Default::default()
    };

    // Server 1: floor 0.15 saves slot 0.
    {
        let l1 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a1 = l1.local_addr().unwrap();
        let sc1 = cfg_for(m_015.wsp_patch_digest().unwrap());
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let srv = s.spawn(|| serve_with_listener(l1, &m_015, &tok, sc1, Some(tx)));
            let h1 = rx.recv().unwrap();
            let (c1, _) =
                http_post(a1, "/v1/completions", r#"{"prompt":"abcd","max_tokens":1,"temperature":0}"#);
            let (c2, r2) = http_post(a1, "/slots/0?action=save", r#"{"filename":"f015.rmxkv"}"#);
            h1.shutdown();
            let (_, res) = srv.join().unwrap().unwrap();
            res.unwrap();
            assert_eq!(c1, 200);
            assert_eq!(c2, 200, "floor 0.15 slot save failed: {r2}");
        });
    }

    // Server 2: floor 0.90 refuses to restore `f015.rmxkv` (identical `ops[]`, different floor).
    {
        let l2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let a2 = l2.local_addr().unwrap();
        let sc2 = cfg_for(m_090.wsp_patch_digest().unwrap());
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let srv = s.spawn(|| serve_with_listener(l2, &m_090, &tok, sc2, Some(tx)));
            let h2 = rx.recv().unwrap();
            let (code, body) =
                http_post(a2, "/slots/0?action=restore", r#"{"filename":"f015.rmxkv"}"#);
            h2.shutdown();
            let (_, res) = srv.join().unwrap().unwrap();
            res.unwrap();
            assert_ne!(
                code, 200,
                "floor 0.15 KV slot MUST be rejected under floor 0.90 (identical ops[]): {body}"
            );
            assert!(body.contains("wsp"), "rejection should name wsp mismatch: {body}");
        });
    }
}

#[test]
fn wsp_edit_refuses_session_state_edits_json_alias_and_preserves_state_on_export_failure() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-edit-alias-export", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0x1111_2222_3333_4444, 16, 2);

    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        r#"{"prompt_tokens":[1,2,3,4,5,6,7,8],"neg_span":[1,4],"pos_span":[4,7]}"#,
    )
    .unwrap();

    // Seed a valid prior `session.json` to ensure neither alias refusal nor export failure clobbers it.
    let mut m0 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m0).unwrap();
    let mut s0 = WeightEditSession::new(&m0).unwrap();
    s0.apply(
        &mut m0,
        &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
    )
    .unwrap();

    // 1a. Direct alias: `--session-state <out>/edits.json` -> exit 2, prior bytes preserved.
    let out_direct = work.join("out_direct");
    std::fs::create_dir_all(&out_direct).unwrap();
    let direct_alias = out_direct.join("edits.json");
    s0.save_state(&m0, &direct_alias).unwrap();
    let prior_direct = std::fs::read(&direct_alias).unwrap();
    let res_direct = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--out", out_direct.to_str().unwrap(),
            "--session-state", direct_alias.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_direct.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&res_direct.stderr)
            .contains("refusing to overwrite active input file:"),
        "stderr: {}",
        String::from_utf8_lossy(&res_direct.stderr)
    );
    assert_eq!(std::fs::read(&direct_alias).unwrap(), prior_direct);

    // 1b. Hard-link alias: `<out>/edits.json` hard-linked to `state.json` -> exit 2, prior bytes preserved.
    let out_hlink = work.join("out_hlink");
    std::fs::create_dir_all(&out_hlink).unwrap();
    let state_hlink = work.join("state_hlink.json");
    s0.save_state(&m0, &state_hlink).unwrap();
    let prior_hlink = std::fs::read(&state_hlink).unwrap();
    std::fs::hard_link(&state_hlink, out_hlink.join("edits.json")).unwrap();
    let res_hlink = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--out", out_hlink.to_str().unwrap(),
            "--session-state", state_hlink.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_hlink.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&res_hlink.stderr)
            .contains("refusing to overwrite active input file:"),
        "stderr: {}",
        String::from_utf8_lossy(&res_hlink.stderr)
    );
    assert_eq!(std::fs::read(&state_hlink).unwrap(), prior_hlink);

    // 1c. Dangling symlink `<out>/edits.json -> <absent_session_state>`: must fail closed at exit 2
    //     and leave `<absent_session_state>` absent (even on guard reject).
    let out_dangling = work.join("out_dangling");
    std::fs::create_dir_all(&out_dangling).unwrap();
    let absent_state = work.join("absent_session_state.json");
    assert!(!absent_state.exists());
    std::os::unix::fs::symlink(&absent_state, out_dangling.join("edits.json")).unwrap();
    let res_dangling = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--max-kl", "0.0",
            "--out", out_dangling.to_str().unwrap(),
            "--session-state", absent_state.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(res_dangling.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&res_dangling.stderr)
            .contains("refusing to overwrite active input file:"),
        "stderr: {}",
        String::from_utf8_lossy(&res_dangling.stderr)
    );
    assert!(
        !absent_state.exists(),
        "dangling symlink <out>/edits.json must not create absent --session-state target"
    );

    // 2. Post-guard-accept export failure (`--save-checkpoint <regular_file>` passes preflight,
    //    writes `<out>/edits.json` with `guards.accepted == true`, then fails inside
    //    `export_edited_outputs` BEFORE `save_state`, preserving prior `session.json` bytes).
    let out_exp_fail = work.join("out_exp_fail");
    std::fs::create_dir_all(&out_exp_fail).unwrap();
    let not_a_dir_ckpt = work.join("not_a_dir_ckpt");
    std::fs::write(&not_a_dir_ckpt, b"regular file blocking checkpoint dir creation").unwrap();
    let state_exp = work.join("state_export_fail.json");
    s0.save_state(&m0, &state_exp).unwrap();
    let prior_exp = std::fs::read(&state_exp).unwrap();
    let res_exp = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--max-kl", "10.0",
            "--out", out_exp_fail.to_str().unwrap(),
            "--session-state", state_exp.to_str().unwrap(),
            "--save-checkpoint", not_a_dir_ckpt.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        !res_exp.status.success(),
        "expected export failure when --save-checkpoint is an existing regular file"
    );
    let exp_stderr = String::from_utf8_lossy(&res_exp.stderr);
    assert!(
        exp_stderr.contains("not_a_dir_ckpt"),
        "stderr should report checkpoint export failure on not_a_dir_ckpt: {exp_stderr}"
    );
    let edits_doc = rustymetal::json::parse(
        &std::fs::read_to_string(out_exp_fail.join("edits.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        edits_doc.get("guards").and_then(|g| g.get("accepted")).and_then(|v| v.as_bool()),
        Some(true),
        "test must exercise post-guard-accept export failure, got edits.json: {}",
        edits_doc.to_json()
    );
    assert_eq!(
        std::fs::read(&state_exp).unwrap(),
        prior_exp,
        "failed checkpoint export after guard accept must never overwrite prior session.json"
    );
}

#[test]
fn wsp_edit_refuses_wsp_patch_with_save_checkpoint_and_rollback_restores_initial_digest() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-patch-export-rb", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0x7777_6666_5555_4444, 16, 2);

    let mut m0 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m0).unwrap();
    let mut s0 = WeightEditSession::new(&m0).unwrap();
    s0.apply(
        &mut m0,
        &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 },
    )
    .unwrap();
    let patch_path = work.join("base.edits.json");
    std::fs::write(&patch_path, s0.edits_json()).unwrap();
    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        r#"{"prompt_tokens":[1,2,3,4,5,6,7,8],"neg_span":[1,4],"pos_span":[4,7]}"#,
    )
    .unwrap();

    // 1. CLI fail-closed: `--wsp-patch` + `--save-checkpoint` -> exit 2.
    let ckpt_out = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--wsp-patch", patch_path.to_str().unwrap(),
            "--save-checkpoint", work.join("ckpt_out").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(ckpt_out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&ckpt_out.stderr).contains(
            "--wsp-patch cannot be combined with --save-checkpoint or --save-gguf; use --session-state for cumulative export"
        ),
        "stderr: {}",
        String::from_utf8_lossy(&ckpt_out.stderr)
    );

    // 2. CLI fail-closed: `--wsp-patch` + `--save-gguf` -> exit 2.
    let gguf_out = Command::new(bin())
        .args([
            "wsp", "edit", "--cpu",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--wsp-patch", patch_path.to_str().unwrap(),
            "--save-gguf", work.join("out.gguf").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(gguf_out.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&gguf_out.stderr).contains(
            "--wsp-patch cannot be combined with --save-checkpoint or --save-gguf; use --session-state for cumulative export"
        ),
        "stderr: {}",
        String::from_utf8_lossy(&gguf_out.stderr)
    );

    // 3. Rollback onto a model that started with a `--wsp-patch` overlay restores `initial_wsp_patch_digest`.
    let mut m1 = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let rep = apply_wsp_patch_file(&mut m1, &model_dir, &patch_path).unwrap();
    let d0 = rep.digest.unwrap();
    assert!(m1.wsp_mutated());
    assert_eq!(m1.wsp_patch_digest(), Some(d0));

    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m1).unwrap();
    let mut s1 = WeightEditSession::new(&m1).unwrap();
    s1.snapshot();
    s1.apply(
        &mut m1,
        &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![2], scale: 0.25 },
    )
    .unwrap();
    assert_ne!(m1.wsp_patch_digest(), Some(d0));
    assert!(s1.rollback(&mut m1).unwrap());
    assert!(m1.wsp_mutated(), "base --wsp-patch mutation flag must stay true after rollback");
    assert_eq!(
        m1.wsp_patch_digest(),
        Some(d0),
        "rollback emptying round-2 ops must restore initial_wsp_patch_digest"
    );
}
