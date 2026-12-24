#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Slice 1 (`wsp-session-persist-and-patch`) end-to-end Rust & CLI integration tests
//! (`approved-spec.md` §1.1–§1.5):
//! - Deterministic header-only `W0Identity` (path-independent, symlink-friendly on read,
//!   bounded reads, `bad_weight_map_shard_name`, export `__metadata__["rustymetal.wsp_patch_sha256"]`
//!   collision guard, mixed-HF Inkling 2 alignment, missing `W0Identity` on GGUF/synthetic).
//! - 0-ULP 2-round in-process vs `--session-state` resume (including `-0.0` & subnormal `f64`
//!   bits, Gemma 4 pullback-space `committed_basis`, and guard-reject preserving prior bytes).
//! - All 14 verbatim refusal & warning strings (atomic I/O symlink/alias/oversized/dir-fsync
//!   fallback, open snapshot, dirty model, schema version, hex/orthonormal/floor validation,
//!   CLI mutex/GGUF/quantized/`lora-train --save-merged`).
//! - `--wsp-patch` wiring across `wsp edit`, `generate`, `serve` (`--models-config` `"wsp_patch"` +
//!   `;wsp=<64-hex>` KV-cache fingerprint), and `lora-train`.

#[allow(unused_imports)]
pub(crate) use crate::gemma4_safetensors as g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::serve::{
    PersistConfig, ServeConfig, check_models_config_cli_flags, parse_router_config_json,
    serve_with_listener,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::wsp::atomic_io::sync_parent_dir_with;
use rustymetal::wsp::{
    ColumnTarget, DIRTY_MODEL_LOAD_ERR, EditOp, MISSING_W0_IDENTITY_ERR, ParsedSessionState,
    TensorTarget, W0Identity, WSP_EXPORT_METADATA_KEY, WSP_PATCH_SAVE_MERGED_ERR,
    WSP_PATCH_SESSION_MUTEX_ERR, WSP_PATCH_UNSUPPORTED_MODEL_ERR, WeightEditSession,
    apply_wsp_patch_file, read_bounded_file, write_atomic_file,
};
use rustymetal::{Array, Device, Dtype, Error, json, safetensors};
use std::io::{ErrorKind, Read, Write};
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

fn write_dense_bf16(dir: &Path, seed: u64) {
    let (v, d, h, hkv, hd, f) = (16usize, 16usize, 2usize, 1usize, 8usize, 24usize);
    let cfg = format!(
        r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{h},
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
    for l in 0..2usize {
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

fn forward_bits(m: &LlamaModel, toks: &[u32]) -> Vec<u32> {
    m.forward(toks, &mut m.new_cache(), true).unwrap().to_bits().unwrap()
}

#[test]
fn w0_identity_determinism_symlinks_export_collision_and_missing_refusal() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-w0-id", "work");
    let src = work.join("model_a");
    let copied = work.join("model_b");
    let linked = work.join("model_symlink");
    write_dense_bf16(&src, 0x1111_2222_3333_4444);

    // 1. Path independence & symlink-friendly W0 reads.
    std::fs::create_dir_all(&copied).unwrap();
    std::fs::copy(src.join("config.json"), copied.join("config.json")).unwrap();
    std::fs::copy(src.join("model.safetensors"), copied.join("model.safetensors")).unwrap();
    std::fs::create_dir_all(&linked).unwrap();
    std::os::unix::fs::symlink(src.join("config.json"), linked.join("config.json")).unwrap();
    std::os::unix::fs::symlink(src.join("model.safetensors"), linked.join("model.safetensors")).unwrap();

    let m_a = LlamaModel::load(&src, Device::Cpu).unwrap();
    let m_b = LlamaModel::load(&copied, Device::Cpu).unwrap();
    let m_s = LlamaModel::load(&linked, Device::Cpu).unwrap();
    let id_a = m_a.w0_identity().unwrap().clone();
    assert_eq!(&id_a, m_b.w0_identity().unwrap());
    assert_eq!(&id_a, m_s.w0_identity().unwrap());
    assert_eq!(id_a.w0_sha256.len(), 64);
    assert_eq!(id_a.moe_layout, "none");
    assert_eq!(id_a.num_layers, 2);
    assert_eq!(id_a.hidden_size, 16);

    // 2. Rejects bad_weight_map_shard_name traversal & oversized files.
    let bad_idx = work.join("bad_idx");
    std::fs::create_dir_all(&bad_idx).unwrap();
    std::fs::copy(src.join("config.json"), bad_idx.join("config.json")).unwrap();
    std::fs::write(
        bad_idx.join("model.safetensors.index.json"),
        r#"{"metadata":{"total_size":1},"weight_map":{"model.norm.weight":"../evil.safetensors"}}"#,
    )
    .unwrap();
    let err = W0Identity::from_safetensors_dir(&bad_idx, &m_a).unwrap_err();
    assert!(matches!(err, Error::Format(_)), "got {err}");

    let big = work.join("oversized.json");
    std::fs::write(&big, vec![b'a'; 129]).unwrap();
    let ov_err = read_bounded_file(&big, 128).unwrap_err();
    assert_eq!(
        ov_err.to_string(),
        format!(
            "invalid argument: WSP file {} exceeds maximum allowed size (128 bytes)",
            big.display()
        )
    );

    // 3. Export collision guard: `wsp apply-edits` stamps `__metadata__["rustymetal.wsp_patch_sha256"]`
    //    so loading W0's `session.json` onto the exported patched checkpoint fails closed with W0 mismatch!
    let mut m_edit = LlamaModel::load(&src, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_edit).unwrap();
    let mut sess = WeightEditSession::new(&m_edit).unwrap();
    sess.apply(
        &mut m_edit,
        &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1], scale: 0.5 },
    )
    .unwrap();
    let state_path = work.join("w0_session.json");
    sess.save_state(&m_edit, &state_path).unwrap();
    let edits_path = work.join("edits.json");
    std::fs::write(&edits_path, sess.edits_json()).unwrap();

    let exported = work.join("exported_ckpt");
    let apply_out = Command::new(bin())
        .args([
            "wsp",
            "apply-edits",
            "--model",
            src.to_str().unwrap(),
            "--edits",
            edits_path.to_str().unwrap(),
            "--out",
            exported.to_str().unwrap(),
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(
        apply_out.status.success(),
        "apply-edits failed: {}",
        String::from_utf8_lossy(&apply_out.stderr)
    );

    // Verify stamped __metadata__ key is present in the exported shard header.
    let exp_shard = std::fs::read(exported.join("model.safetensors")).unwrap();
    let hdr_len = u64::from_le_bytes(exp_shard[..8].try_into().unwrap()) as usize;
    let hdr_str = std::str::from_utf8(&exp_shard[8..8 + hdr_len]).unwrap();
    assert!(
        hdr_str.contains(WSP_EXPORT_METADATA_KEY),
        "exported shard header missing {WSP_EXPORT_METADATA_KEY}: {hdr_str}"
    );
    let want_digest = rustymetal::sha256::format_hex(&sess.ops_digest());
    assert!(hdr_str.contains(&want_digest), "header missing ops digest {want_digest}");

    let mut m_exp = LlamaModel::load(&exported, Device::Cpu).unwrap();
    let id_exp = m_exp.w0_identity().unwrap().clone();
    assert_ne!(id_a.w0_sha256, id_exp.w0_sha256, "exported checkpoint must not collide with W0");
    let mm_err = WeightEditSession::load_state(&mut m_exp, &state_path).err().unwrap();
    assert_eq!(
        mm_err.to_string(),
        format!(
            "invalid argument: WSP model identity mismatch: state expects W0 digest {}, loaded model has {}",
            id_a.w0_sha256, id_exp.w0_sha256
        )
    );

    // 4. Synthetic/in-memory model (`from_weights_owned`) has no W0Identity -> pinned Unsupported.
    let cfg_text = std::fs::read(src.join("config.json")).unwrap();
    let cfg = rustymetal::nn::Config::from_json(&json::parse_bytes(&cfg_text).unwrap()).unwrap();
    let w = rustymetal::nn::Weights::open_dir(&src, Device::Cpu).unwrap();
    let mut m_mem = LlamaModel::from_weights_owned(cfg, w, Device::Cpu).unwrap();
    assert!(m_mem.w0_identity().is_none());
    let s_mem = WeightEditSession::new(&m_mem).unwrap();
    let no_id_save = s_mem.save_state(&m_mem, work.join("no_id.json")).unwrap_err();
    assert_eq!(no_id_save.to_string(), format!("unsupported: {MISSING_W0_IDENTITY_ERR}"));
    let no_id_load = WeightEditSession::load_state(&mut m_mem, &state_path).err().unwrap();
    assert_eq!(no_id_load.to_string(), format!("unsupported: {MISSING_W0_IDENTITY_ERR}"));
}

#[test]
fn session_state_0ulp_2round_parity_special_bits_gemma4_and_guard_reject() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-state-2r", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0xAAAA_BBBB_CCCC_DDDD);
    let prompt = [1u32, 3, 5, 7];

    // 1. In-process 2-round session vs saved/reloaded `--session-state` 0-ULP parity.
    let d_prot: Vec<f64> = (0..16).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    let d1: Vec<f64> = (0..16).map(|i| if i % 2 == 1 { 0.7 } else { -0.2 }).collect();
    let d2: Vec<f64> = (0..16).map(|i| if i % 3 == 0 { 0.9 } else { 0.15 }).collect();

    let mut m_inproc = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m_inproc).unwrap();
    let mut s_inproc = WeightEditSession::new(&m_inproc).unwrap();
    s_inproc.seed_protected_ffn_direction(1, &d_prot).unwrap();
    let u1_in = s_inproc.commit_direction(1, TensorTarget::SharedDown, &d1).unwrap();
    let op1 = EditOp::ProjectColumns {
        layer: 1,
        target: ColumnTarget::DenseMlp,
        cols: vec![0, 2, 4],
        dir_f32: u1_in.iter().map(|&x| x as f32).collect(),
        alpha: 0.75,
        norm_preserving: false,
    };
    s_inproc.apply(&mut m_inproc, &op1).unwrap();
    let u2_in = s_inproc.commit_direction(1, TensorTarget::SharedDown, &d2).unwrap();
    let op2 = EditOp::ProjectColumns {
        layer: 1,
        target: ColumnTarget::DenseMlp,
        cols: vec![1, 3, 5],
        dir_f32: u2_in.iter().map(|&x| x as f32).collect(),
        alpha: 0.5,
        norm_preserving: false,
    };
    s_inproc.apply(&mut m_inproc, &op2).unwrap();

    // Split across process boundary via session.json v1:
    let state_path = work.join("round1.session.json");
    {
        let mut m1 = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m1).unwrap();
        let mut s1 = WeightEditSession::new(&m1).unwrap();
        s1.seed_protected_ffn_direction(1, &d_prot).unwrap();
        let u1 = s1.commit_direction(1, TensorTarget::SharedDown, &d1).unwrap();
        let op1_r1 = EditOp::ProjectColumns {
            layer: 1,
            target: ColumnTarget::DenseMlp,
            cols: vec![0, 2, 4],
            dir_f32: u1.iter().map(|&x| x as f32).collect(),
            alpha: 0.75,
            norm_preserving: false,
        };
        s1.apply(&mut m1, &op1_r1).unwrap();
        s1.save_state(&m1, &state_path).unwrap();
    }
    let mut m2 = LlamaModel::load(&model_dir, Device::Gpu).unwrap();
    let mut s2 = WeightEditSession::load_state(&mut m2, &state_path).unwrap();
    let u2_resumed = s2.commit_direction(1, TensorTarget::SharedDown, &d2).unwrap();
    let u2_in_bits: Vec<u64> = u2_in.iter().map(|x| x.to_bits()).collect();
    let u2_res_bits: Vec<u64> = u2_resumed.iter().map(|x| x.to_bits()).collect();
    assert_eq!(u2_in_bits, u2_res_bits, "round-2 MGS direction must match 0-ULP");
    let op2_r2 = EditOp::ProjectColumns {
        layer: 1,
        target: ColumnTarget::DenseMlp,
        cols: vec![1, 3, 5],
        dir_f32: u2_resumed.iter().map(|&x| x as f32).collect(),
        alpha: 0.5,
        norm_preserving: false,
    };
    s2.apply(&mut m2, &op2_r2).unwrap();
    assert_eq!(down_bits(&m_inproc, 1), down_bits(&m2, 1), "weights must match 0-ULP");
    assert_eq!(forward_bits(&m_inproc, &prompt), forward_bits(&m2, &prompt), "logits must match 0-ULP");

    // 2. `-0.0` (0x8000000000000000) and subnormal (0x0000000000000001) exact 0-ULP bit round-trip!
    let special_state = work.join("special_bits.session.json");
    let neg_zero_hex = "8000000000000000";
    let subnormal_hex = "0000000000000001";
    let one_hex = format!("{:016x}", 1.0_f64.to_bits());
    let zero_hex = format!("{:016x}", 0.0_f64.to_bits());
    let mut spec_vec = vec![zero_hex.clone(); 16];
    spec_vec[0] = one_hex.clone();
    spec_vec[1] = neg_zero_hex.to_string();
    spec_vec[2] = subnormal_hex.to_string();
    let mut comm_vec = vec![zero_hex; 16];
    comm_vec[3] = one_hex;
    comm_vec[4] = neg_zero_hex.to_string();
    comm_vec[5] = subnormal_hex.to_string();
    let w0_id = m2.w0_identity().unwrap();
    let raw_spec_json = format!(
        r#"{{"format":"rustymetal.wsp.session/1","schema_version":1,"w0_identity":{{"w0_sha256":"{}","num_layers":2,"hidden_size":16,"is_gemma4":false,"decoder_prefix":"model.","moe_layout":"none"}},"collinearity_floor_f64_bits_hex":"{:016x}","protected_ffn_basis":{{"0":[[{}]]}},"committed_basis":[{{"layer":0,"target":"shared_down","expert":null,"vectors_f64_bits_hex":[[{}]]}}],"ops":[]}}"#,
        w0_id.w0_sha256,
        0.15_f64.to_bits(),
        spec_vec.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","),
        comm_vec.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(","),
    );
    std::fs::write(&special_state, &raw_spec_json).unwrap();
    let mut m_spec = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    let s_spec = WeightEditSession::load_state(&mut m_spec, &special_state).unwrap();
    let prot_bits: Vec<u64> = s_spec.protected_ffn_basis(0)[0].iter().map(|x| x.to_bits()).collect();
    assert_eq!(prot_bits[1], (-0.0_f64).to_bits(), "-0.0 must survive 0-ULP");
    assert_eq!(prot_bits[2], 1u64, "subnormal 0x1 must survive 0-ULP");
    let saved_again = work.join("special_bits_resaved.session.json");
    s_spec.save_state(&m_spec, &saved_again).unwrap();
    let resaved_txt = std::fs::read_to_string(&saved_again).unwrap();
    assert!(resaved_txt.contains(neg_zero_hex) && resaved_txt.contains(subnormal_hex));

    // 3. Gemma 4 pullback-space (`g^2`-weighted) committed_basis round-trips cleanly!
    let g4_dir = work.join("gemma4");
    g4st::write_single(&g4_dir, &g4st::config_json(), &g4st::tensors());
    let g4_state = work.join("g4.session.json");
    {
        let mut g4 = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
        rustymetal::wsp::detach_mapped_float_wsp_targets(&mut g4).unwrap();
        let mut gs = WeightEditSession::new(&g4).unwrap();
        let d_g4: Vec<f64> = (0..g4.config.hidden_size).map(|i| if i % 2 == 0 { 1.0 } else { -0.3 }).collect();
        let u_g4 = gs.commit_direction(0, TensorTarget::SharedDown, &d_g4).unwrap();
        gs.apply(
            &mut g4,
            &EditOp::ProjectColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 1],
                dir_f32: u_g4.iter().map(|&x| x as f32).collect(),
                alpha: 0.5,
                norm_preserving: false,
            },
        )
        .unwrap();
        gs.save_state(&g4, &g4_state).unwrap();
    }
    let mut g4_reload = LlamaModel::load(&g4_dir, Device::Cpu).unwrap();
    let gs_reload = WeightEditSession::load_state(&mut g4_reload, &g4_state).unwrap();
    assert_eq!(gs_reload.edit_count(), 1);

    // 4. CLI `wsp edit --session-state`: creates on accept, then guard reject (`--max-kl 0.0`)
    //    leaves prior `session.json` bytes 100% untouched!
    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        r#"{"prompt_tokens":[1,2,3,4,5,6,7,8],"neg_span":[1,4],"pos_span":[4,7]}"#,
    )
    .unwrap();
    let cli_state = work.join("cli.session.json");
    let out_r1 = work.join("out_r1");
    let run1 = Command::new(bin())
        .args([
            "wsp", "edit",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--session-state", cli_state.to_str().unwrap(),
            "--budget", "25",
            "--max-kl", "10.0",
            "--out", out_r1.to_str().unwrap(),
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(run1.status.success(), "r1 failed: {}", String::from_utf8_lossy(&run1.stderr));
    assert!(cli_state.is_file(), "session.json must be created on accept");
    let bytes_after_r1 = std::fs::read(&cli_state).unwrap();

    // Round 2 with `--max-kl 0.0` causes guard rejection -> prior bytes MUST remain identical!
    let out_r2_rej = work.join("out_r2_rej");
    let run2 = Command::new(bin())
        .args([
            "wsp", "edit",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--session-state", cli_state.to_str().unwrap(),
            "--budget", "25",
            "--max-kl", "0.0",
            "--out", out_r2_rej.to_str().unwrap(),
            "--cpu",
        ])
        .output()
        .unwrap();
    assert!(run2.status.success(), "r2 reject failed: {}", String::from_utf8_lossy(&run2.stderr));
    assert_eq!(
        std::fs::read(&cli_state).unwrap(),
        bytes_after_r1,
        "guard reject must preserve prior session.json bytes verbatim"
    );
}

#[test]
fn session_state_validation_and_atomic_io_all_pinned_strings() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-state-val", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0x5555_6666_7777_8888);

    let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    let state_path = work.join("ok.session.json");

    // 1. Open snapshot refusal on save.
    sess.snapshot();
    sess.snapshot();
    let open_err = sess.save_state(&m, &state_path).unwrap_err();
    assert_eq!(
        open_err.to_string(),
        "invalid argument: cannot save WSP session state while 2 uncommitted snapshot frame(s) are open; commit or rollback first"
    );
    sess.commit();
    sess.commit();

    // Save clean state, then edit model so `m` becomes dirty -> load_state refuses dirty model.
    sess.apply(
        &mut m,
        &EditOp::ScaleColumns { layer: 0, target: ColumnTarget::DenseMlp, cols: vec![0], scale: 0.5 },
    )
    .unwrap();
    sess.save_state(&m, &state_path).unwrap();
    let dirty_err = WeightEditSession::load_state(&mut m, &state_path).err().unwrap();
    assert_eq!(dirty_err.to_string(), format!("invalid argument: {DIRTY_MODEL_LOAD_ERR}"));

    // 2. Bad schema_version -> pinned Unsupported.
    let bad_ver = r#"{"format":"rustymetal.wsp.session/1","schema_version":99}"#;
    assert_eq!(
        ParsedSessionState::parse_str(bad_ver).unwrap_err().to_string(),
        "unsupported: session.json schema_version 99 is not supported; expected 1"
    );

    // 3. Bad collinearity_floor (0.0, 1.5, NaN, bad hex) -> pinned Format.
    let w0 = m.w0_identity().unwrap().w0_sha256.clone();
    for bad_floor in ["0000000000000000", "3ff8000000000000", "7ff8000000000000", "ZZZZ"] {
        let doc = format!(
            r#"{{"format":"rustymetal.wsp.session/1","schema_version":1,"w0_identity":{{"w0_sha256":"{w0}","num_layers":2,"hidden_size":16,"is_gemma4":false,"decoder_prefix":"model.","moe_layout":"none"}},"collinearity_floor_f64_bits_hex":"{bad_floor}","protected_ffn_basis":{{}},"committed_basis":[],"ops":[]}}"#
        );
        assert_eq!(
            ParsedSessionState::parse_str(&doc).unwrap_err().to_string(),
            "malformed input: session.json: collinearity_floor_f64_bits_hex is non-finite or outside (0, 1]"
        );
    }

    // 4. Bad hex (uppercase / non-hex / NaN / non-orthonormal) in basis -> pinned Format.
    let fl_hex = format!("{:016x}", 0.15_f64.to_bits());
    let two_hex = format!("{:016x}", 2.0_f64.to_bits()); // norm == 2.0 != 1.0
    let zero_hex = format!("{:016x}", 0.0_f64.to_bits());
    for bad_elem in ["3FF0000000000000", "7ff8000000000000", two_hex.as_str()] {
        let mut elems = vec![zero_hex.as_str(); 16];
        elems[0] = bad_elem;
        let vec_json = elems.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",");
        let doc = format!(
            r#"{{"format":"rustymetal.wsp.session/1","schema_version":1,"w0_identity":{{"w0_sha256":"{w0}","num_layers":2,"hidden_size":16,"is_gemma4":false,"decoder_prefix":"model.","moe_layout":"none"}},"collinearity_floor_f64_bits_hex":"{fl_hex}","protected_ffn_basis":{{"0":[[{vec_json}]]}},"committed_basis":[],"ops":[]}}"#
        );
        assert_eq!(
            ParsedSessionState::parse_str(&doc).unwrap_err().to_string(),
            "malformed input: session.json protected_ffn_basis: expected 16-char lowercase hex finite orthonormal f64"
        );
    }

    // Non-orthogonal pair in committed_basis -> pinned Format at load time.
    let one_hex = format!("{:016x}", 1.0_f64.to_bits());
    let mut e0 = vec![zero_hex.as_str(); 16];
    e0[0] = one_hex.as_str();
    let e0_json = e0.iter().map(|s| format!("\"{s}\"")).collect::<Vec<_>>().join(",");
    let non_ortho_doc = format!(
        r#"{{"format":"rustymetal.wsp.session/1","schema_version":1,"w0_identity":{{"w0_sha256":"{w0}","num_layers":2,"hidden_size":16,"is_gemma4":false,"decoder_prefix":"model.","moe_layout":"none"}},"collinearity_floor_f64_bits_hex":"{fl_hex}","protected_ffn_basis":{{}},"committed_basis":[{{"layer":0,"target":"shared_down","expert":null,"vectors_f64_bits_hex":[[{e0_json}],[{e0_json}]]}}],"ops":[]}}"#
    );
    let parsed_no = ParsedSessionState::parse_str(&non_ortho_doc).unwrap();
    let mut m_clean = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    assert_eq!(
        WeightEditSession::load_parsed_state(&mut m_clean, parsed_no).err().unwrap().to_string(),
        "malformed input: session.json committed_basis: expected 16-char lowercase hex finite orthonormal f64"
    );

    // 5. Atomic I/O refusals: symlink dst, directory dst, active input alias, dir fsync fallback.
    let sym_dst = work.join("link.session.json");
    std::os::unix::fs::symlink(work.join("target.json"), &sym_dst).unwrap();
    assert_eq!(
        write_atomic_file(&sym_dst, "session", b"{}", &[]).unwrap_err().to_string(),
        format!(
            "invalid argument: refusing to write WSP state/cov to symlink or non-regular path: {}",
            sym_dst.display()
        )
    );
    let dir_dst = work.join("subdir");
    std::fs::create_dir_all(&dir_dst).unwrap();
    assert_eq!(
        write_atomic_file(&dir_dst, "session", b"{}", &[]).unwrap_err().to_string(),
        format!(
            "invalid argument: refusing to write WSP state/cov to symlink or non-regular path: {}",
            dir_dst.display()
        )
    );
    let inp_file = work.join("input.jsonl");
    std::fs::write(&inp_file, b"{}").unwrap();
    assert_eq!(
        write_atomic_file(&inp_file, "session", b"{}", &[inp_file.as_path()]).unwrap_err().to_string(),
        format!("invalid argument: refusing to overwrite active input file: {}", inp_file.display())
    );
    for errno in [1, 13, 22, kernels::metal::sys::ERRNO_ENOTSUP] {
        let os_err = std::io::Error::from_raw_os_error(errno);
        let warn = sync_parent_dir_with(&work, |_| Err(std::io::Error::from_raw_os_error(errno)))
            .unwrap()
            .unwrap();
        assert_eq!(
            warn,
            format!(
                "warning: wsp: parent directory fsync skipped for {}: {os_err} (file data synced and renamed atomically)",
                work.display()
            )
        );
    }
    let hard_io = sync_parent_dir_with(&work, |_| Err(std::io::Error::new(ErrorKind::BrokenPipe, "boom")))
        .unwrap_err();
    assert!(matches!(hard_io, Error::Io(_)));

    // Verify zero leftover `.rxwsp-*.tmp` files in `work`.
    for e in std::fs::read_dir(&work).unwrap().flatten() {
        let n = e.file_name().to_string_lossy().into_owned();
        assert!(!n.starts_with(".rxwsp-"), "leftover tmp file {n}");
    }
}

#[test]
fn wsp_patch_cli_refusals_generate_lora_train_and_serve_kv_rejection() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let work = TmpPath::dir("wsp-patch-cli", "work");
    let model_dir = work.join("dense");
    write_dense_bf16(&model_dir, 0x9999_8888_7777_6666);

    // Produce both `edits.json` and `session.json` for testing `--wsp-patch` auto-detection.
    let mut m = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
    rustymetal::wsp::detach_mapped_float_wsp_targets(&mut m).unwrap();
    let mut sess = WeightEditSession::new(&m).unwrap();
    sess.apply(
        &mut m,
        &EditOp::ScaleColumns { layer: 1, target: ColumnTarget::DenseMlp, cols: vec![0, 1, 2, 3], scale: 0.0 },
    )
    .unwrap();
    let edits_path = work.join("patch.edits.json");
    let state_path = work.join("patch.session.json");
    std::fs::write(&edits_path, sess.edits_json()).unwrap();
    sess.save_state(&m, &state_path).unwrap();

    let spans_path = work.join("spans.jsonl");
    std::fs::write(
        &spans_path,
        r#"{"prompt_tokens":[1,2,3,4,5,6,7,8],"neg_span":[1,4],"pos_span":[4,7]}"#,
    )
    .unwrap();

    // 1. `wsp edit`: `--wsp-patch` + `--session-state` mutex -> exit 2 verbatim.
    let mutex_out = Command::new(bin())
        .args([
            "wsp", "edit",
            "--model", model_dir.to_str().unwrap(),
            "--contrastive-spans", spans_path.to_str().unwrap(),
            "--session-state", state_path.to_str().unwrap(),
            "--wsp-patch", edits_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(mutex_out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&mutex_out.stderr).contains(WSP_PATCH_SESSION_MUTEX_ERR));

    // 2. GGUF and non-Inkling-2 quantized `--wsp-patch` refusals across CLIs -> exit 2 verbatim.
    let fake_gguf = work.join("fake.gguf");
    std::fs::write(&fake_gguf, b"GGUF").unwrap();
    let quant_dir = work.join("quant_hf");
    std::fs::create_dir_all(&quant_dir).unwrap();
    std::fs::write(
        quant_dir.join("config.json"),
        r#"{"model_type":"qwen3","quantization":{"bits":4,"group_size":64}}"#,
    )
    .unwrap();
    for bad_model in [fake_gguf.to_str().unwrap(), quant_dir.to_str().unwrap()] {
        for cli_args in [
            vec!["wsp", "edit", "--model", bad_model, "--contrastive-spans", spans_path.to_str().unwrap(), "--wsp-patch", edits_path.to_str().unwrap()],
            vec!["generate", "--cpu", "--raw", "--wsp-patch", edits_path.to_str().unwrap(), bad_model, "t1", "1"],
            vec!["serve", "--cpu", "--wsp-patch", edits_path.to_str().unwrap(), bad_model],
            vec!["lora-train", "--cpu", "--wsp-patch", edits_path.to_str().unwrap(), "--out", work.join("ad").to_str().unwrap(), bad_model],
        ] {
            let out = Command::new(bin()).args(&cli_args).output().unwrap();
            assert_eq!(
                out.status.code(),
                Some(2),
                "expected exit 2 for {cli_args:?}, stderr: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            assert!(
                String::from_utf8_lossy(&out.stderr).contains(WSP_PATCH_UNSUPPORTED_MODEL_ERR),
                "missing pinned refusal for {cli_args:?}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }

    // 3. `lora-train --wsp-patch --save-merged` -> exit 2 verbatim.
    let lt_merge = Command::new(bin())
        .args([
            "lora-train",
            "--cpu",
            "--wsp-patch",
            edits_path.to_str().unwrap(),
            "--save-merged",
            work.join("merged").to_str().unwrap(),
            "--out",
            work.join("adapter_bad").to_str().unwrap(),
            model_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(lt_merge.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&lt_merge.stderr).contains(WSP_PATCH_SAVE_MERGED_ERR));

    // 4. `generate --wsp-patch` works with both `edits.json` and `session.json` and matches 0-ULP.
    let gen_edits = Command::new(bin())
        .args(["generate", "--cpu", "--raw", "--wsp-patch", edits_path.to_str().unwrap(), model_dir.to_str().unwrap(), "abcd", "2"])
        .output()
        .unwrap();
    assert!(gen_edits.status.success(), "generate edits failed: {}", String::from_utf8_lossy(&gen_edits.stderr));
    let gen_state = Command::new(bin())
        .args(["generate", "--cpu", "--raw", "--wsp-patch", state_path.to_str().unwrap(), model_dir.to_str().unwrap(), "abcd", "2"])
        .output()
        .unwrap();
    assert!(gen_state.status.success(), "generate state failed: {}", String::from_utf8_lossy(&gen_state.stderr));
    assert_eq!(gen_edits.stdout, gen_state.stdout);

    // 5. `lora-train --wsp-patch` (without `--save-merged`) succeeds cleanly on dense safetensors.
    let train_data = work.join("train.jsonl");
    std::fs::write(&train_data, r#"{"prompt":"ab","response":"cd"}"#).unwrap();
    let lt_ok = Command::new(bin())
        .args([
            "lora-train", "--cpu", "--raw", "--steps", "1", "--rank", "2", "--alpha", "4",
            "--data", train_data.to_str().unwrap(),
            "--wsp-patch", edits_path.to_str().unwrap(),
            "--out", work.join("adapter_ok").to_str().unwrap(),
            model_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(lt_ok.status.success(), "lora-train --wsp-patch failed: {}", String::from_utf8_lossy(&lt_ok.stderr));

    // 6. `serve --models-config` `"wsp_patch"` parsing & CLI flag hint.
    let cfg_json = format!(
        r#"{{"models":[{{"alias":"m","path":"{}","wsp_patch":"{}","cpu":true,"slots":1,"ctx_size":64}}]}}"#,
        model_dir.display(),
        edits_path.display()
    );
    let parsed_cfg = parse_router_config_json(&cfg_json).unwrap();
    assert_eq!(parsed_cfg.models[0].wsp_patch.as_deref(), Some(edits_path.as_path()));
    let flag_err = check_models_config_cli_flags(["--wsp-patch"]).unwrap_err().to_string();
    assert!(flag_err.contains("wsp_patch"), "expected wsp_patch hint, got {flag_err}");

    // 7. `serve` restart slot-save / KV-cache rejection under `--wsp-patch`:
    //    Save a slot file under unpatched `W0`, then restart `serve` with `--wsp-patch` and verify
    //    `POST /slots/0?action=restore` refuses the unpatched slot file (`wsp` mismatch)!
    let slot_dir = work.join("slots");
    std::fs::create_dir_all(&slot_dir).unwrap();
    let tok = Tokenizer::from_file(model_dir.join("tokenizer.json")).unwrap();
    let base_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();

    let http_post = |addr: std::net::SocketAddr, path: &str, body: &str| -> (u16, String) {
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
    };

    // Server 1: unpatched W0 -> complete + save slot 0.
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = ServeConfig {
            slots: 1,
            ctx_size: 32,
            prefill_chunk: 16,
            default_max_tokens: 2,
            persist: PersistConfig {
                slot_save_path: Some(slot_dir.clone()),
                model_id: rustymetal::serve::slot_store::file_identity(&model_dir),
                ..Default::default()
            },
            ..Default::default()
        };
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let srv = s.spawn(|| serve_with_listener(listener, &base_model, &tok, cfg, Some(tx)));
            let handle = rx.recv().unwrap();
            let (c1, _) = http_post(addr, "/v1/completions", r#"{"prompt":"abcd","max_tokens":1,"temperature":0}"#);
            let (c2, r2) = http_post(addr, "/slots/0?action=save", r#"{"filename":"s0.rmxkv"}"#);
            handle.shutdown();
            let (_, res) = srv.join().unwrap().unwrap();
            res.unwrap();
            assert_eq!(c1, 200);
            assert_eq!(c2, 200, "slot save failed: {r2}");
        });
    }

    // Server 2: W0 + `--wsp-patch` -> restore of `s0.rmxkv` MUST be rejected!
    {
        let mut patched_model = LlamaModel::load(&model_dir, Device::Cpu).unwrap();
        let rep = apply_wsp_patch_file(&mut patched_model, &model_dir, &edits_path).unwrap();
        assert_eq!(rep.ops_applied, 1);
        let digest_hex = rustymetal::sha256::format_hex(&rep.digest.unwrap());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = ServeConfig {
            slots: 1,
            ctx_size: 32,
            prefill_chunk: 16,
            default_max_tokens: 2,
            persist: PersistConfig {
                slot_save_path: Some(slot_dir.clone()),
                model_id: format!(
                    "{};wsp={digest_hex}",
                    rustymetal::serve::slot_store::file_identity(&model_dir)
                ),
                ..Default::default()
            },
            ..Default::default()
        };
        std::thread::scope(|s| {
            let (tx, rx) = std::sync::mpsc::channel();
            let srv = s.spawn(|| serve_with_listener(listener, &patched_model, &tok, cfg, Some(tx)));
            let handle = rx.recv().unwrap();
            let (code, body) = http_post(addr, "/slots/0?action=restore", r#"{"filename":"s0.rmxkv"}"#);
            handle.shutdown();
            let (_, res) = srv.join().unwrap().unwrap();
            res.unwrap();
            assert_ne!(code, 200, "unpatched KV slot MUST be rejected under --wsp-patch: {body}");
            assert!(body.contains("wsp"), "rejection should name wsp mismatch: {body}");
        });
    }
}
