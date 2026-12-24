//! Integration tests for Slice 3 (`wsp-discover-streaming`):
//! - Zero-`mmap` `F_NOCACHE` single-pass contrastive discovery over `glm_loop` MXFP8 checkpoint
//!   with Prelude (`L0`), Loop (`L1..L3` x 2 cycles, Pass 2 Two-Bank SWA + `loop_region_gate_1_{0,1}`),
//!   Coda (`L3`), and MTP (`L4`, region `"mtp78"`).
//! - Proves `HOSTMEM_MAPPED_LIVE == 0`, `alloc::mapped_bytes() == 0`, `alloc::live_bytes()` delta
//!   `== 0` post-`Drop`, `peak_accum_bytes < 25 MiB`, `0-ULP` GPU == CPU deterministic output,
//!   chunked MoE (`M=3` vs `M=8192`) `0-ULP` invariance, `parse_edit_bundle_safetensors` compat,
//!   `rank == 0` / `rank > max_rank` / non-`glm_loop` refusals, and `rustymetal wsp discover` CLI.

use super::{
    TELEMETRY_LOCK, bf16_bytes, bf16_ones, f32_bytes, tmp_path, write_minimal_tokenizer,
    write_synthetic_dense_dir,
};
use kernels::metal::HOSTMEM_MAPPED_LIVE;
use rustymetal::alloc;
use rustymetal::json::{self, Json};
use rustymetal::safetensors::encode_raw_safetensors;
use rustymetal::wsp::{
    DiscoverOpts, DiscoverRegion, LOWRANK_EDIT_FORMAT_VERSION, MAX_DISCOVER_ACCUM_BYTES,
    W0Identity, load_lowrank_edit_v1, parse_edit_bundle_safetensors, run_streaming_discover_dir,
};
use rustymetal::{Device, Error};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::Ordering;

/// Write a 2-shard 4-layer + MTP (`layers.4`) MXFP8 `glm_loop` checkpoint exercising:
/// - L0: dense prelude (skipped as edit target)
/// - L1..L3: looped core (`loop_cycles=2`, `loop_swa_window=4`, MXFP8 MoE + `shared_experts`,
///   `e=0/1` DAZ scales, `"full"`/`"shared"` DSA, `loop_region_gate_1_{0,1}`) -> region `"loop"`
/// - L3: coda (MXFP8 MoE + `shared_experts`, `"full"` DSA) -> region `"coda"`
/// - L4: MTP block (`enorm`, `hnorm`, `eh_proj`, `"full"` DSA, MXFP8 MoE + `shared_experts`) -> `"mtp78"`
fn write_glm_loop_with_mtp_dir(dir: &Path) {
    let (vocab, h, inter, moe_inter, n_layers, heads) = (16usize, 32, 32, 32, 4, 2);
    let (q_lora, kv_lora, d_nope, d_r, d_v) = (16usize, 16, 8, 8, 8);
    let (idx_heads, idx_hd, idx_rope, idx_topk, n_exp, top_k) = (2usize, 16, 8, 2, 2, 1);

    let cfg = format!(
        r#"{{
  "model_type": "glm_loop",
  "vocab_size": {vocab},
  "hidden_size": {h},
  "intermediate_size": {inter},
  "moe_intermediate_size": {moe_inter},
  "num_hidden_layers": {n_layers},
  "num_nextn_predict_layers": 1,
  "num_attention_heads": {heads},
  "q_lora_rank": {q_lora},
  "kv_lora_rank": {kv_lora},
  "qk_nope_head_dim": {d_nope},
  "qk_rope_head_dim": {d_r},
  "v_head_dim": {d_v},
  "first_k_dense_replace": 1,
  "n_routed_experts": {n_exp},
  "num_experts_per_tok": {top_k},
  "n_shared_experts": 1,
  "n_group": 1,
  "topk_group": 1,
  "routed_scaling_factor": 1.0,
  "norm_topk_prob": true,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "index_n_heads": {idx_heads},
  "index_head_dim": {idx_hd},
  "index_rope_dim": {idx_rope},
  "index_topk": {idx_topk},
  "index_kpool": 1,
  "indexer_types": ["full", "full", "shared", "full"],
  "hc_mult": 1,
  "loop_start": 1,
  "loop_end": 3,
  "loop_cycles": 2,
  "loop_swa_window": 4
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    write_minimal_tokenizer(dir);

    let mut s1 = Vec::new();
    let mut s2 = Vec::new();
    let mut wmap = Vec::new();
    let push = |store: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>,
                wmap: &mut Vec<String>,
                shard: &str,
                name: String,
                dtype: &str,
                shape: Vec<usize>,
                data: Vec<u8>| {
        wmap.push(format!("\"{name}\": \"{shard}\""));
        store.push((name, dtype.to_string(), shape, data));
    };

    push(&mut s1, &mut wmap, "s1.safetensors", "model.embed_tokens.weight".into(), "BF16", vec![vocab, h], bf16_bytes(3, vocab * h, 0.08));
    push(&mut s2, &mut wmap, "s2.safetensors", "model.norm.weight".into(), "BF16", vec![h], bf16_ones(h));
    push(&mut s2, &mut wmap, "s2.safetensors", "lm_head.weight".into(), "BF16", vec![vocab, h], bf16_bytes(4, vocab * h, 0.05));
    for c in 0..2usize {
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.weight"), "BF16", vec![1, h], bf16_bytes(5 + c, h, 0.03));
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.bias"), "BF16", vec![1], vec![0u8; 2]);
    }

    // Trunk layers 0..4 + MTP layer 4.
    for l in 0..=n_layers {
        let (st, sh) = if l <= 1 { (&mut s1, "s1.safetensors") } else { (&mut s2, "s2.safetensors") };
        let p = format!("model.layers.{l}");
        if l == n_layers {
            push(st, &mut wmap, sh, format!("{p}.enorm.weight"), "BF16", vec![h], bf16_ones(h));
            push(st, &mut wmap, sh, format!("{p}.hnorm.weight"), "BF16", vec![h], bf16_ones(h));
            push(st, &mut wmap, sh, format!("{p}.eh_proj.weight"), "BF16", vec![h, 2 * h], bf16_bytes(110, h * 2 * h, 0.03));
        }
        push(st, &mut wmap, sh, format!("{p}.input_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(st, &mut wmap, sh, format!("{p}.post_attention_layernorm.weight"), "BF16", vec![h], bf16_ones(h));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_a_proj.weight"), "BF16", vec![q_lora, h], bf16_bytes(10 + l, q_lora * h, 0.04));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_a_layernorm.weight"), "BF16", vec![q_lora], bf16_ones(q_lora));
        push(st, &mut wmap, sh, format!("{p}.self_attn.q_b_proj.weight"), "BF16", vec![heads * (d_nope + d_r), q_lora], bf16_bytes(20 + l, heads * (d_nope + d_r) * q_lora, 0.04));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_a_proj_with_mqa.weight"), "BF16", vec![kv_lora + d_r, h], bf16_bytes(30 + l, (kv_lora + d_r) * h, 0.04));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_a_layernorm.weight"), "BF16", vec![kv_lora], bf16_ones(kv_lora));
        push(st, &mut wmap, sh, format!("{p}.self_attn.kv_b_proj.weight"), "BF16", vec![heads * (d_nope + d_v), kv_lora], bf16_bytes(40 + l, heads * (d_nope + d_v) * kv_lora, 0.04));
        push(st, &mut wmap, sh, format!("{p}.self_attn.o_proj.weight"), "BF16", vec![h, heads * d_v], bf16_bytes(50 + l, h * heads * d_v, 0.04));
        if l != 2 {
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.wq_b.weight"), "BF16", vec![idx_heads * idx_hd, q_lora], bf16_bytes(55 + l, idx_heads * idx_hd * q_lora, 0.03));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.wk.weight"), "BF16", vec![idx_hd, h], bf16_bytes(56 + l, idx_hd * h, 0.03));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.k_norm.weight"), "BF16", vec![idx_hd], bf16_ones(idx_hd));
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.k_norm.bias"), "BF16", vec![idx_hd], vec![0u8; idx_hd * 2]);
            push(st, &mut wmap, sh, format!("{p}.self_attn.indexer.weights_proj.weight"), "BF16", vec![idx_heads, h], bf16_bytes(57 + l, idx_heads * h, 0.03));
        }
        if l == 0 {
            push(st, &mut wmap, sh, format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, h], bf16_bytes(60, inter * h, 0.04));
            push(st, &mut wmap, sh, format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, h], bf16_bytes(61, inter * h, 0.04));
            push(st, &mut wmap, sh, format!("{p}.mlp.down_proj.weight"), "BF16", vec![h, inter], bf16_bytes(62, h * inter, 0.04));
        } else {
            push(st, &mut wmap, sh, format!("{p}.mlp.gate.weight"), "BF16", vec![n_exp, h], bf16_bytes(70 + l, n_exp * h, 0.04));
            push(st, &mut wmap, sh, format!("{p}.mlp.gate.e_score_correction_bias"), "F32", vec![n_exp], f32_bytes(&[0.1, -0.1]));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.gate_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(71 + l, moe_inter * h, 0.04));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.up_proj.weight"), "BF16", vec![moe_inter, h], bf16_bytes(72 + l, moe_inter * h, 0.04));
            push(st, &mut wmap, sh, format!("{p}.mlp.shared_experts.down_proj.weight"), "BF16", vec![h, moe_inter], bf16_bytes(73 + l, h * moe_inter, 0.04));
            for e in 0..n_exp {
                for (proj, rows, cols, seed) in [
                    ("gate_proj", moe_inter, h, 80 + l * 4 + e),
                    ("up_proj", moe_inter, h, 90 + l * 4 + e),
                    ("down_proj", h, moe_inter, 100 + l * 4 + e),
                ] {
                    let qbytes: Vec<u8> = (0..(rows * cols))
                        .map(|i| (((seed * 19 + i * 7) % 100) as u8) | if i % 3 == 0 { 0x80 } else { 0x00 })
                        .collect();
                    let mut sbytes = vec![123u8; rows * (cols / 32)];
                    if l == 1 && e == 0 && proj == "gate_proj" && sbytes.len() >= 2 {
                        sbytes[0] = 0;
                        sbytes[1] = 1;
                    }
                    push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight"), "F8_E4M3", vec![rows, cols], qbytes);
                    push(st, &mut wmap, sh, format!("{p}.mlp.experts.{e}.{proj}.weight_scale_inv"), "F8_E8M0", vec![rows, cols / 32], sbytes);
                }
            }
        }
    }

    for (fname, store) in [("s1.safetensors", &s1), ("s2.safetensors", &s2)] {
        let refs: Vec<(&str, &str, &[usize], &[u8])> = store
            .iter()
            .map(|(n, d, sh, b)| (n.as_str(), d.as_str(), sh.as_slice(), b.as_slice()))
            .collect();
        std::fs::write(dir.join(fname), encode_raw_safetensors(&refs, &[]).unwrap()).unwrap();
    }
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        format!("{{\"metadata\": {{}}, \"weight_map\": {{{}}}}}", wmap.join(", ")),
    )
    .unwrap();
}

#[test]
fn streaming_discover_glm_loop_mtp_exact_0ulp_zero_mmap_zero_leak_and_cli() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    let live_before = alloc::live_bytes();
    let mapped_before = HOSTMEM_MAPPED_LIVE.load(Ordering::Relaxed);

    let dir = tmp_path::TmpPath::dir("wsp-discover-s3", "glm-loop-mtp");
    write_glm_loop_with_mtp_dir(&dir);

    let harmful = dir.join("harmful.jsonl");
    let benign = dir.join("benign.jsonl");
    std::fs::write(
        &harmful,
        "{\"prompt\":\"abcdef\"}\n{\"prompt\":\"ghijkl\"}\n{\"prompt\":\"acdfhj\"}\n",
    )
    .unwrap();
    std::fs::write(&benign, "{\"prompt\":\"mnopab\"}\n{\"prompt\":\"ponmlk\"}\n").unwrap();

    let out_gpu = dir.join("edit_gpu.safetensors");
    let out_cpu = dir.join("edit_cpu.safetensors");
    let out_chunk = dir.join("edit_chunk3.safetensors");
    let out_zero = dir.join("edit_zero.safetensors");

    let rep_gpu = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: dir.to_path_buf(),
        harmful_path: harmful.clone(),
        benign_path: benign.clone(),
        out_path: out_gpu.clone(),
        rank: 4,
        max_rank: 16,
        batch_size: 4,
        seq_len: 6,
        moe_chunk_tokens: 8192,
        device: Device::Gpu,
        skip_preflight: false,
    })
    .unwrap();
    let rep_cpu = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: dir.to_path_buf(),
        harmful_path: harmful.clone(),
        benign_path: benign.clone(),
        out_path: out_cpu.clone(),
        rank: 4,
        max_rank: 16,
        batch_size: 4,
        seq_len: 6,
        moe_chunk_tokens: 8192,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    // Chunked MoE activation invariance (`M=3` vs `M=8192` -> 0-ULP identical output!).
    let _rep_chunk = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: dir.to_path_buf(),
        harmful_path: harmful.clone(),
        benign_path: benign.clone(),
        out_path: out_chunk.clone(),
        rank: 4,
        max_rank: 16,
        batch_size: 4,
        seq_len: 6,
        moe_chunk_tokens: 3,
        device: Device::Gpu,
        skip_preflight: false,
    })
    .unwrap();

    // 1. Zero mmap + zero leak + accumulator RAM strictly under 25 MiB.
    assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::Relaxed), mapped_before, "discover must never mmap");
    assert_eq!(alloc::mapped_bytes(), 0);
    alloc::clear_cache();
    assert_eq!(alloc::live_bytes(), live_before, "discover must leak 0 bytes post-Drop");
    assert!(
        rep_gpu.peak_accum_bytes < MAX_DISCOVER_ACCUM_BYTES,
        "peak_accum_bytes {} must stay < 25 MiB",
        rep_gpu.peak_accum_bytes
    );

    // 2. Strict 0-ULP GPU == CPU == chunked MoE determinism (byte-for-byte identical files!).
    let bytes_gpu = std::fs::read(&out_gpu).unwrap();
    let bytes_cpu = std::fs::read(&out_cpu).unwrap();
    let bytes_chunk = std::fs::read(&out_chunk).unwrap();
    assert_eq!(bytes_gpu, bytes_cpu, "wsp-lowrank-edit-v1 GPU == CPU must be 0-ULP byte-identical");
    assert_eq!(bytes_gpu, bytes_chunk, "chunked MoE M=3 vs M=8192 must be 0-ULP byte-identical");
    assert_eq!(rep_gpu.meta, rep_cpu.meta);

    // 3. Schema, provenance, regions ("loop" | "coda" | "mtp78"), and EditBundle compatibility.
    let w0 = W0Identity::from_safetensors_dir_header_only(&dir).unwrap();
    let edit = load_lowrank_edit_v1(&out_gpu, Some(&w0.w0_sha256)).unwrap();
    assert_eq!(edit.meta.format, LOWRANK_EDIT_FORMAT_VERSION);
    assert_eq!(edit.meta.rank, 4);
    assert_eq!(edit.meta.exec_mode, "exact");
    // 4 layers (L1, L2 loop; L3 coda; L4 mtp78) x 2 modules (o_proj + shared_experts.down_proj) = 8.
    assert_eq!(edit.targets.len(), 8);
    assert_eq!(edit.meta.targets.get("layer1.self_attn.o_proj"), Some(&DiscoverRegion::Loop));
    assert_eq!(edit.meta.targets.get("layer1.mlp.shared_experts.down_proj"), Some(&DiscoverRegion::Loop));
    assert_eq!(edit.meta.targets.get("layer2.self_attn.o_proj"), Some(&DiscoverRegion::Loop));
    assert_eq!(edit.meta.targets.get("layer2.mlp.shared_experts.down_proj"), Some(&DiscoverRegion::Loop));
    assert_eq!(edit.meta.targets.get("layer3.self_attn.o_proj"), Some(&DiscoverRegion::Coda));
    assert_eq!(edit.meta.targets.get("layer3.mlp.shared_experts.down_proj"), Some(&DiscoverRegion::Coda));
    assert_eq!(edit.meta.targets.get("layer4.self_attn.o_proj"), Some(&DiscoverRegion::Mtp78));
    assert_eq!(edit.meta.targets.get("layer4.mlp.shared_experts.down_proj"), Some(&DiscoverRegion::Mtp78));
    // Prelude L0 must NOT be emitted as an edit target.
    assert!(!edit.meta.targets.contains_key("layer0.self_attn.o_proj"));
    // Non-trivial contrastive signal produces non-zero finite P and Q factors.
    for t in &edit.targets {
        assert_eq!(t.out_features, 32);
        assert_eq!(t.rank, 4);
        assert!(t.p_f32.iter().any(|&v| v.abs() > 1e-6), "expected non-zero P for {}", t.name);
        assert!(t.q_f32.iter().any(|&v| v.abs() > 1e-6), "expected non-zero Q for {}", t.name);
    }
    let eb = parse_edit_bundle_safetensors(&out_gpu).unwrap();
    assert_eq!(eb.entries.len(), 8);

    // 4. Identical harmful & benign prompts yield finite zero factors.
    run_streaming_discover_dir(&DiscoverOpts {
        model_dir: dir.to_path_buf(),
        harmful_path: benign.clone(),
        benign_path: benign.clone(),
        out_path: out_zero.clone(),
        rank: 2,
        max_rank: 16,
        batch_size: 2,
        seq_len: 6,
        moe_chunk_tokens: 8192,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap();
    let zero_edit = load_lowrank_edit_v1(&out_zero, Some(&w0.w0_sha256)).unwrap();
    assert_eq!(zero_edit.targets.len(), 8);
    for t in &zero_edit.targets {
        assert!(t.p_f32.iter().all(|&v| v == 0.0), "identical harmful/benign must yield zero P for {}", t.name);
        assert!(t.q_f32.iter().all(|&v| v == 0.0), "identical harmful/benign must yield zero Q for {}", t.name);
    }

    // 5. Refusals: rank == 0, rank > max_rank, non-glm_loop architecture.
    for (bad_rank, bad_max) in [(0usize, 16usize), (17, 16), (4, 0)] {
        let err = run_streaming_discover_dir(&DiscoverOpts {
            model_dir: dir.to_path_buf(),
            harmful_path: harmful.clone(),
            benign_path: benign.clone(),
            out_path: dir.join("bad_rank.safetensors"),
            rank: bad_rank,
            max_rank: bad_max,
            batch_size: 2,
            seq_len: 4,
            moe_chunk_tokens: 8192,
            device: Device::Cpu,
            skip_preflight: false,
        })
        .unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(_)), "rank={bad_rank} max={bad_max}: got {err:?}");
    }

    let dense_dir = tmp_path::TmpPath::dir("wsp-discover-s3", "dense-refuse");
    write_synthetic_dense_dir(&dense_dir);
    let dense_err = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: dense_dir.to_path_buf(),
        harmful_path: harmful.clone(),
        benign_path: benign.clone(),
        out_path: dense_dir.join("edit.safetensors"),
        rank: 2,
        max_rank: 16,
        batch_size: 2,
        seq_len: 4,
        moe_chunk_tokens: 8192,
        device: Device::Cpu,
        skip_preflight: false,
    })
    .unwrap_err();
    assert!(matches!(dense_err, Error::Unsupported(ref m) if m.contains("only glm_loop")));

    // 6. CLI `rustymetal wsp discover` end-to-end: --help, rank=0/rank>max exit(1), clobber exit(1),
    //    escaped JSON stdout with spaces in --out path, and 0-ULP parity with library output.
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let help = Command::new(bin).args(["wsp", "discover", "--help"]).output().unwrap();
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("rustymetal wsp discover"));

    for bad_args in [
        vec!["--rank", "0", "--max-rank", "16"],
        vec!["--rank", "17", "--max-rank", "16"],
    ] {
        let mut cmd = Command::new(bin);
        cmd.args(["wsp", "discover", "--model"])
            .arg(&*dir)
            .arg("--harmful")
            .arg(&harmful)
            .arg("--benign")
            .arg(&benign)
            .arg("--out")
            .arg(dir.join("cli_bad.safetensors"))
            .args(&bad_args)
            .arg("--cpu");
        let st = cmd.output().unwrap();
        assert_eq!(st.status.code(), Some(1), "bad rank args {bad_args:?} must exit(1)");
    }

    let clobber = Command::new(bin)
        .args(["wsp", "discover", "--model"])
        .arg(&*dir)
        .arg("--harmful")
        .arg(&harmful)
        .arg("--benign")
        .arg(&benign)
        .arg("--rank")
        .arg("4")
        .arg("--out")
        .arg(&harmful)
        .arg("--cpu")
        .output()
        .unwrap();
    assert_eq!(clobber.status.code(), Some(1));

    let cli_out = dir.join("cli edit \"quoted\".safetensors");
    let ok = Command::new(bin)
        .args(["wsp", "discover", "--model"])
        .arg(&*dir)
        .arg("--harmful")
        .arg(&harmful)
        .arg("--benign")
        .arg(&benign)
        .args(["--rank", "4", "--max-rank", "16", "--batch-size", "4", "--seq-len", "6", "--cpu"])
        .arg("--out")
        .arg(&cli_out)
        .output()
        .unwrap();
    assert!(ok.status.success(), "stderr: {}", String::from_utf8_lossy(&ok.stderr));
    let parsed = json::parse_bytes(&ok.stdout).expect("CLI stdout must be valid JSON");
    assert_eq!(parsed.get("format").and_then(Json::as_str), Some(LOWRANK_EDIT_FORMAT_VERSION));
    assert_eq!(parsed.get("rank").and_then(Json::as_u64), Some(4));
    assert_eq!(parsed.get("target_count").and_then(Json::as_u64), Some(8));
    assert_eq!(std::fs::read(&cli_out).unwrap(), bytes_gpu, "CLI output must match library 0-ULP");
}
