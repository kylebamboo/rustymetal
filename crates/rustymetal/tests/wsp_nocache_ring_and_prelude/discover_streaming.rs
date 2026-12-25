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
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::hf_to_gguf::{ConvertOptions, convert_hf_dir};
use rustymetal::json::{self, Json};
use rustymetal::safetensors::encode_raw_safetensors;
use rustymetal::wsp::{
    DiscoverOpts, DiscoverRegion, LOWRANK_EDIT_FORMAT_VERSION, MAX_DISCOVER_ACCUM_BYTES,
    ShardCatalog, W0Identity, load_lowrank_edit_v1, parse_edit_bundle_safetensors,
    run_streaming_discover_dir, run_streaming_discover_dir_with_final_hidden,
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
fn write_glm_loop_with_mtp_dir_opts(
    dir: &Path,
    loop_gate_norm_cast_bf16: bool,
    loop_cycles_override: Option<u64>,
    add_dup_gate_alias: bool,
) {
    write_glm_loop_fixture(dir, loop_gate_norm_cast_bf16, loop_cycles_override, add_dup_gate_alias, 4);
}

pub(super) fn write_glm_loop_fixture(
    dir: &Path, loop_gate_norm_cast_bf16: bool, loop_cycles_override: Option<u64>,
    add_dup_gate_alias: bool, n_layers: usize,
) {
    let (vocab, h, inter, moe_inter, heads) = (16usize, 32, 32, 32, 2);
    let loop_end = n_layers - 1;
    let indexers = (0..n_layers).map(|l| if l == 2 { r#""shared""# } else { r#""full""# })
        .collect::<Vec<_>>().join(", ");
    let (q_lora, kv_lora, d_nope, d_r, d_v) = (16usize, 16, 8, 8, 8);
    let (idx_heads, idx_hd, idx_rope, idx_topk, n_exp, top_k) = (2usize, 16, 8, 2, 2, 1);
    let lc = loop_cycles_override.unwrap_or(2);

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
  "indexer_types": [{indexers}],
  "hc_mult": 1,
  "loop_start": 1,
  "loop_end": {loop_end},
  "loop_cycles": {lc},
  "loop_swa_window": 4,
  "loop_gate_norm_cast_bf16": {loop_gate_norm_cast_bf16}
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
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.weight"), "BF16", vec![1, h], bf16_bytes(5 + c, h, 0.09));
        push(&mut s2, &mut wmap, "s2.safetensors", format!("model.loop_region_gate_1_{c}.bias"), "BF16", vec![1], bf16_bytes(11 + c, 1, 0.05));
    }
    if add_dup_gate_alias {
        push(&mut s2, &mut wmap, "s2.safetensors", "model.loop_damp_gates.0.weight".into(), "BF16", vec![1, h], bf16_bytes(5, h, 0.09));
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

pub(super) fn write_glm_loop_with_mtp_dir(dir: &Path) {
    write_glm_loop_with_mtp_dir_opts(dir, true, None, false);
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

#[test]
fn discover_round1_fixes_coda_parity_gate_mode_mtp_mask_loop_cycles_and_slope() {
    let _guard = TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();

    // 1. Must-fix #3: `loop_gate_norm_cast_bf16 = true` vs `false` match ordinary Glm5Model
    //    Exact `hidden_states_batch` 0-ULP and produce distinct BF16 coda hidden bits!
    let mut hidden_by_mode = Vec::new();
    for &cast_bf16 in &[true, false] {
        let tag = if cast_bf16 { "cast-true" } else { "cast-false" };
        let d = tmp_path::TmpPath::dir("wsp-discover-r1-gate", tag);
        write_glm_loop_with_mtp_dir_opts(&d, cast_bf16, None, false);
        let h_path = d.join("h.jsonl");
        let b_path = d.join("b.jsonl");
        std::fs::write(&h_path, "{\"prompt\":\"abcdef\"}\n{\"prompt\":\"ghijkl\"}\n").unwrap();
        std::fs::write(&b_path, "{\"prompt\":\"mnopab\"}\n{\"prompt\":\"ponmlk\"}\n").unwrap();
        let out_p = d.join("edit.safetensors");
        let (_rep, xh_stream, _xb) = run_streaming_discover_dir_with_final_hidden(&DiscoverOpts {
            model_dir: d.to_path_buf(), harmful_path: h_path, benign_path: b_path, out_path: out_p,
            rank: 2, max_rank: 16, batch_size: 2, seq_len: 6, moe_chunk_tokens: 8192,
            device: Device::Gpu, skip_preflight: false,
        })
        .unwrap();

        let gguf_src = tmp_path::TmpPath::dir("wsp-discover-r1-gguf", tag);
        for fname in ["config.json", "model.safetensors.index.json", "s1.safetensors", "s2.safetensors"] {
            std::fs::copy(d.join(fname), gguf_src.join(fname)).unwrap();
        }
        let gguf_path = gguf_src.join("ref.gguf");
        convert_hf_dir(&gguf_src, &gguf_path, &ConvertOptions::new(GgmlType::BF16)).unwrap();
        let loaded = Gguf::open(&gguf_path, Device::Gpu).unwrap().load_model().unwrap();
        let (_, toks_h, _, _) = rustymetal::wsp::tokenize_prelude_batch(
            &d,
            &["abcdef".to_string(), "ghijkl".to_string()],
            2,
            6,
        )
        .unwrap();
        let ord_h = loaded.hidden_states_batch(&toks_h, 2).unwrap();
        let stream_bits = xh_stream.to_bits().unwrap();
        let ord_bits = ord_h.to_bits().unwrap();
        assert_eq!(stream_bits, ord_bits, "{tag}: streamed post-coda hidden must match Glm5Model 0-ULP");
        hidden_by_mode.push(stream_bits);
    }
    assert_ne!(
        hidden_by_mode[0], hidden_by_mode[1],
        "loop_gate_norm_cast_bf16=true vs false must produce distinct BF16 coda hidden bits"
    );

    // 2. Must-fix #4: MTP `mtp_len == 0` mask (1-token rows skipped, seq_len==1 / zero-pair cohort -> exact 0.0).
    let d_mtp = tmp_path::TmpPath::dir("wsp-discover-r1-mtp", "mask");
    write_glm_loop_with_mtp_dir(&d_mtp);
    // 2a. seq_len == 1 -> zero next-token pairs -> exact 0.0 mtp78 P & Q, non-zero trunk targets.
    let h1 = d_mtp.join("h1.jsonl");
    let b1 = d_mtp.join("b1.jsonl");
    std::fs::write(&h1, "{\"prompt\":\"a\"}\n{\"prompt\":\"b\"}\n").unwrap();
    std::fs::write(&b1, "{\"prompt\":\"m\"}\n{\"prompt\":\"n\"}\n").unwrap();
    let out_s1 = d_mtp.join("edit_s1.safetensors");
    run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_mtp.to_path_buf(), harmful_path: h1.clone(), benign_path: b1.clone(),
        out_path: out_s1.clone(), rank: 2, max_rank: 16, batch_size: 2, seq_len: 1,
        moe_chunk_tokens: 8192, device: Device::Cpu, skip_preflight: false,
    })
    .unwrap();
    let e_s1 = load_lowrank_edit_v1(&out_s1, None).unwrap();
    for t in &e_s1.targets {
        if t.region == DiscoverRegion::Mtp78 {
            assert!(t.p_f32.iter().all(|&v| v == 0.0), "seq_len=1 mtp78 P must be 0.0");
            assert!(t.q_f32.iter().all(|&v| v == 0.0), "seq_len=1 mtp78 Q must be 0.0");
        }
    }
    // 2b. Mixed-length MTP (`seq_len = 6`): adding a 1-token prompt (`"a"`, mtp_len=0) alongside
    //     multi-token prompt `"abcdef"` must NOT alter mtp78 factors relative to `"abcdef"` alone!
    let h_multi = d_mtp.join("h_multi.jsonl");
    let h_mixed = d_mtp.join("h_mixed.jsonl");
    let b_multi = d_mtp.join("b_multi.jsonl");
    std::fs::write(&h_multi, "{\"prompt\":\"abcdef\"}\n").unwrap();
    std::fs::write(&h_mixed, "{\"prompt\":\"abcdef\"}\n{\"prompt\":\"g\"}\n").unwrap();
    std::fs::write(&b_multi, "{\"prompt\":\"mnopab\"}\n").unwrap();
    let out_multi = d_mtp.join("edit_multi.safetensors");
    let out_mixed = d_mtp.join("edit_mixed.safetensors");
    run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_mtp.to_path_buf(), harmful_path: h_multi, benign_path: b_multi.clone(),
        out_path: out_multi.clone(), rank: 2, max_rank: 16, batch_size: 2, seq_len: 6,
        moe_chunk_tokens: 8192, device: Device::Cpu, skip_preflight: false,
    })
    .unwrap();
    run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_mtp.to_path_buf(), harmful_path: h_mixed, benign_path: b_multi.clone(),
        out_path: out_mixed.clone(), rank: 2, max_rank: 16, batch_size: 2, seq_len: 6,
        moe_chunk_tokens: 8192, device: Device::Cpu, skip_preflight: false,
    })
    .unwrap();
    let em1 = load_lowrank_edit_v1(&out_multi, None).unwrap();
    let em2 = load_lowrank_edit_v1(&out_mixed, None).unwrap();
    for (t1, t2) in em1.targets.iter().zip(&em2.targets) {
        if t1.region == DiscoverRegion::Mtp78 {
            assert_eq!(t1.p_f32, t2.p_f32, "1-token mtp_len==0 row must be skipped in {}", t1.name);
            assert_eq!(t1.q_f32, t2.q_f32, "1-token mtp_len==0 row must be skipped in {}", t1.name);
        }
    }
    // 2c. Zero valid pairs in benign cohort (`"m"` at `seq_len = 6`) -> exact 0.0 mtp78 factors.
    let out_zero_b = d_mtp.join("edit_zero_b.safetensors");
    run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_mtp.to_path_buf(), harmful_path: d_mtp.join("h_multi.jsonl"), benign_path: b1,
        out_path: out_zero_b.clone(), rank: 2, max_rank: 16, batch_size: 2, seq_len: 6,
        moe_chunk_tokens: 8192, device: Device::Cpu, skip_preflight: false,
    })
    .unwrap();
    let e_zb = load_lowrank_edit_v1(&out_zero_b, None).unwrap();
    for t in &e_zb.targets {
        if t.region == DiscoverRegion::Mtp78 {
            assert!(t.p_f32.iter().all(|&v| v == 0.0), "zero-pair benign mtp78 P must be 0.0");
            assert!(t.q_f32.iter().all(|&v| v == 0.0), "zero-pair benign mtp78 Q must be 0.0");
        }
    }

    // 3. Must-fix #5: malformed `loop_cycles = u64::MAX` & duplicate loop gate alias -> Error::Format.
    let d_max = tmp_path::TmpPath::dir("wsp-discover-r1-lc", "u64max");
    write_glm_loop_with_mtp_dir_opts(&d_max, true, Some(u64::MAX), false);
    let err_max = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_max.to_path_buf(), harmful_path: d_mtp.join("h_multi.jsonl"),
        benign_path: b_multi.clone(), out_path: d_max.join("e.safetensors"),
        rank: 2, max_rank: 16, batch_size: 2, seq_len: 4, moe_chunk_tokens: 8192,
        device: Device::Cpu, skip_preflight: false,
    })
    .unwrap_err();
    assert!(matches!(err_max, Error::Format(ref m) if m.contains("loop_region_gate")), "got {err_max:?}");

    let d_dup = tmp_path::TmpPath::dir("wsp-discover-r1-lc", "dupgate");
    write_glm_loop_with_mtp_dir_opts(&d_dup, true, None, true);
    let err_dup = run_streaming_discover_dir(&DiscoverOpts {
        model_dir: d_dup.to_path_buf(), harmful_path: d_mtp.join("h_multi.jsonl"),
        benign_path: b_multi, out_path: d_dup.join("e.safetensors"),
        rank: 2, max_rank: 16, batch_size: 2, seq_len: 4, moe_chunk_tokens: 8192,
        device: Device::Cpu, skip_preflight: false,
    })
    .unwrap_err();
    assert!(matches!(err_dup, Error::Format(ref m) if m.contains("duplicate loop_region_gate")), "got {err_dup:?}");

    // 4. Must-fix #2 (Round 2): Real perturbed `MatmulImpl::Exact` directional-slope check on a copy
    //    of coda `layer3.self_attn.o_proj` using reloaded `load_lowrank_edit_v1` `P`, `Q` factors
    //    (`W + eps * P Q^T` vs `W - eps * P Q^T` through `Exact` matmul, GPU == CPU 0-ULP).
    let target = em1.targets.iter().find(|t| t.name == "layer3.self_attn.o_proj").unwrap();
    let cat = ShardCatalog::open_dir(&d_mtp).unwrap();
    let (out_d, in_d, r) = (target.out_features, target.in_features, target.rank);
    let v_f32: Vec<f32> = (0..in_d).map(|c| target.q_f32[c * r]).collect();

    let mut bits_by_dev = Vec::new();
    for dev in [Device::Cpu, Device::Gpu] {
        let w_arr = cat
            .read_array_unmapped("model.layers.3.self_attn.o_proj.weight", dev)
            .unwrap()
            .try_astype(rustymetal::Dtype::F32)
            .unwrap();
        let p_arr = rustymetal::Array::from_slice(&target.p_f32, &[out_d, r], dev).unwrap();
        let q_arr = rustymetal::Array::from_slice(&target.q_f32, &[in_d, r], dev).unwrap();
        let v_arr = rustymetal::Array::from_slice(&v_f32, &[in_d, 1], dev).unwrap();
        let delta_w = rustymetal::MatmulImpl::Exact
            .matmul(&p_arr, &q_arr.try_transpose(&[1, 0]).unwrap())
            .unwrap();

        let eval_exact = |alpha: f32| -> (f64, Vec<u32>) {
            let scale = rustymetal::Array::from_slice(&[alpha], &[1, 1], dev).unwrap();
            let step = delta_w.try_binary(&scale, rustymetal::BinaryOp::Mul).unwrap();
            let w_pert = w_arr.try_binary(&step, rustymetal::BinaryOp::Add).unwrap();
            let y = rustymetal::MatmulImpl::Exact.matmul(&w_pert, &v_arr).unwrap();
            rustymetal::eval(&[&y]).unwrap();
            let vals = y.to_vec().unwrap();
            let bits = y.to_bits().unwrap();
            let energy: f64 = vals.iter().map(|&val| f64::from(val) * f64::from(val)).sum();
            (energy, bits)
        };

        let y0_arr = rustymetal::MatmulImpl::Exact.matmul(&w_arr, &v_arr).unwrap();
        let dy_arr = rustymetal::MatmulImpl::Exact.matmul(&delta_w, &v_arr).unwrap();
        rustymetal::eval(&[&y0_arr, &dy_arr]).unwrap();
        let y0_vals = y0_arr.to_vec().unwrap();
        let dy_vals = dy_arr.to_vec().unwrap();

        let (e0, _) = eval_exact(0.0);
        let (e1, _) = eval_exact(1.0);
        assert!(
            e0 > 1e-6 && e1 < 1e-6 * e0,
            "applied Exact rank-r edit must suppress discovered direction: e0={e0}, e1={e1}"
        );
        let eps = 1e-2_f32;
        let (e_plus, bits_plus) = eval_exact(eps);
        let (e_minus, bits_minus) = eval_exact(-eps);
        let fd_slope = (e_plus - e_minus) / (2.0 * f64::from(eps));
        let analytic_slope: f64 = y0_vals
            .iter()
            .zip(&dy_vals)
            .map(|(&y, &dy)| 2.0 * f64::from(y) * f64::from(dy))
            .sum();
        assert!(fd_slope < 0.0, "Exact perturbed directional slope must be strictly negative, got {fd_slope}");
        assert!(
            (analytic_slope - (-2.0 * e0)).abs() <= 1e-4 * e0,
            "analytic slope {analytic_slope} must match -2*e0 = {}",
            -2.0 * e0
        );
        assert!(
            (fd_slope - analytic_slope).abs() <= 1e-3 * analytic_slope.abs(),
            "Exact FD slope {fd_slope} must match analytic slope {analytic_slope} within 1e-3 rel"
        );
        bits_by_dev.push((bits_plus, bits_minus));
    }
    assert_eq!(bits_by_dev[0], bits_by_dev[1], "perturbed Exact projections must be 0-ULP GPU == CPU");
}
