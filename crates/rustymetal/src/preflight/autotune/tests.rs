#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::eval::t1_thresholds::{T1Thresholds, active_t1_thresholds, reset_active_t1_thresholds};
use crate::tmp_path::TmpPath;
use crate::{Error, ExecMode};
use std::fs;
use std::path::Path;

const MIB: u64 = 1 << 20;

fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], usize)]) {
    let mut header = String::from("{");
    let mut offset = 0usize;
    for (i, (name, dtype, shape, nbytes)) in tensors.iter().enumerate() {
        if i > 0 {
            header.push(',');
        }
        let shape_s: Vec<String> = shape.iter().map(ToString::to_string).collect();
        let end = offset + nbytes;
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
            shape_s.join(",")
        ));
        offset = end;
    }
    header.push('}');
    let hb = header.as_bytes();
    let mut out = Vec::with_capacity(8 + hb.len() + offset);
    out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    out.extend_from_slice(hb);
    out.resize(out.len() + offset, 0);
    fs::write(path, out).unwrap();
}

fn write_minimal_gguf(path: &Path, arch: &str, tied: bool, moe: bool) {
    use crate::gguf::{GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};
    let mut meta = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(2)),
        (format!("{arch}.embedding_length"), Value::U32(64)),
        (format!("{arch}.attention.head_count"), Value::U32(4)),
        (format!("{arch}.attention.head_count_kv"), Value::U32(2)),
        (format!("{arch}.attention.key_length"), Value::U32(16)),
        (format!("{arch}.attention.value_length"), Value::U32(16)),
    ];
    if moe {
        meta.push((format!("{arch}.expert_count"), Value::U32(8)));
        meta.push((format!("{arch}.expert_used_count"), Value::U32(2)));
    }
    let emb = vec![0u8; 64 * 128 * 2];
    let dense = vec![0u8; 64 * 64 * 2];
    let exps = vec![0u8; 64 * 32 * 8 * 2];
    let shexp = vec![0u8; 64 * 32 * 2];
    let norm = vec![0u8; 64 * 4];
    let mut specs = vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 128] }];
    let mut blobs: Vec<&[u8]> = vec![&emb];
    if !tied {
        specs.push(TensorSpec { name: "output.weight".into(), ty: GgmlType::F16, dims: vec![64, 128] });
        blobs.push(&emb);
    }
    for l in 0..2 {
        specs.push(TensorSpec { name: format!("blk.{l}.attn_q.weight"), ty: GgmlType::F16, dims: vec![64, 64] });
        blobs.push(&dense);
    }
    if moe {
        for l in 0..2 {
            specs.push(TensorSpec { name: format!("blk.{l}.ffn_down_exps.weight"), ty: GgmlType::F16, dims: vec![64, 32, 8] });
            blobs.push(&exps);
        }
        specs.push(TensorSpec { name: "blk.0.ffn_down_shexp.weight".into(), ty: GgmlType::F16, dims: vec![64, 32] });
        blobs.push(&shexp);
    }
    specs.push(TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] });
    blobs.push(&norm);

    let file = fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(file, &meta, specs).unwrap();
    for data in blobs {
        w.write_tensor(data).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn union_fraction_endpoints_bounds_and_monotonicity() {
    // Exact zero / degenerate endpoints.
    assert_eq!(union_fraction(0, 64, 4), 0.0);
    assert_eq!(union_fraction(8, 0, 4), 0.0);
    assert_eq!(union_fraction(8, 64, 0), 0.0);
    assert_eq!(expected_distinct_experts(8, 64, 0), 0.0);

    // Exact top_k >= n_experts endpoint.
    assert_eq!(union_fraction(64, 64, 1), 1.0);
    assert_eq!(union_fraction(80, 64, 3), 1.0);

    // Exact r == 1 endpoint: a / n with zero log1p/expm1 drift.
    assert_eq!(union_fraction(8, 256, 1), 8.0 / 256.0);
    assert_eq!(union_fraction(1, 512, 1), 1.0 / 512.0);
    assert_eq!(expected_distinct_experts(8, 256, 1), 8.0);

    // Closed-form check & bounds a..=min(n, a * r) across realistic MoE shapes.
    for (a, n) in [(1usize, 512usize), (2, 8), (8, 64), (8, 256)] {
        let mut prev = 0.0f64;
        for r in [1usize, 2, 4, 8, 32, 256, 10_000] {
            let f = union_fraction(a, n, r);
            assert!(f.is_finite() && (0.0..=1.0).contains(&f));
            assert!(f >= prev, "non-monotonic for a={a} n={n} r={r}: {f} < {prev}");
            prev = f;

            let expected = expected_distinct_experts(a, n, r);
            let lo = a.min(n) as f64;
            let hi = n.min(a.saturating_mul(r)) as f64;
            assert!(expected >= lo && expected <= hi, "a={a} n={n} r={r}: {expected} not in [{lo}..={hi}]");
        }
    }
    // Check 1 - (1 - 2/8)^2 = 1 - (0.75)^2 = 0.4375 exact.
    assert!((union_fraction(2, 8, 2) - 0.4375).abs() < 1e-12);
}

#[test]
fn header_only_inventory_dedups_tied_residency_counts_reads_and_never_mmaps() {
    let dir = TmpPath::dir("autotune_inv", "st");
    let cfg = r#"{
        "model_type": "glm_loop",
        "hidden_size": 64,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "tie_word_embeddings": true,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "loop_start": 1,
        "loop_end": 3,
        "loop_cycles": 2,
        "num_nextn_predict_layers": 1
    }"#;
    fs::write(dir.join("config.json"), cfg).unwrap();
    write_safetensors(
        &dir.join("model.safetensors"),
        &[
            ("model.embed_tokens.weight", "BF16", &[128, 64], 128 * 64 * 2),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[64, 64], 64 * 64 * 2),
            ("model.layers.1.self_attn.q_proj.weight", "BF16", &[64, 64], 64 * 64 * 2),
            ("model.layers.1.mlp.experts.0.down_proj.weight", "BF16", &[64, 32], 64 * 32 * 2),
            ("model.layers.1.mlp.shared_expert.down_proj.weight", "BF16", &[64, 32], 64 * 32 * 2),
            ("model.layers.2.self_attn.q_proj.weight", "BF16", &[64, 64], 64 * 64 * 2),
            ("model.layers.3.self_attn.q_proj.weight", "BF16", &[64, 64], 64 * 64 * 2),
            ("model.layers.4.mlp.down_proj.weight", "BF16", &[64, 64], 64 * 64 * 2),
            ("vision_tower.patch.weight", "BF16", &[64, 64], 64 * 64 * 2),
        ],
    );

    let mapped_before = crate::alloc::mapped_bytes();
    let inv = ModelByteInventory::from_path(&dir).unwrap();
    let mapped_after = crate::alloc::mapped_bytes();
    assert_eq!(mapped_after, mapped_before, "safetensors header-only inventory must never mmap");

    assert_eq!(inv.model_arch, "glm_loop");
    assert!(inv.tied_embeddings);
    assert_eq!(inv.embed_bytes, 16384);
    assert_eq!(inv.lm_head_read_bytes, 16384, "tied lm_head still counts read per visit");
    assert!(inv.has_mtp);
    // Resident weights exclude vision_tower and count embed_tokens once.
    let expected_resident = 16384 + 8192 + 8192 + 4096 + 4096 + 8192 + 8192 + 8192;
    assert_eq!(inv.resident_weight_bytes, expected_resident);
    // 3 body regions: pre (layer 0, cycles=1), looped (layers 1..3, cycles=2), post (layer 3, cycles=1).
    assert_eq!(inv.regions.len(), 3);
    assert_eq!(inv.regions[0].cycles, 1);
    assert_eq!(inv.regions[0].dense_bytes, 8192);
    assert_eq!(inv.regions[1].cycles, 2);
    assert_eq!(inv.regions[1].dense_bytes, 8192 + 4096 + 8192);
    assert_eq!(inv.regions[1].routed_expert_pool_bytes, 4096);
    assert_eq!(inv.regions[2].cycles, 1);
    assert_eq!(inv.regions[2].dense_bytes, 8192);
    assert_eq!(inv.mtp_region.as_ref().unwrap().dense_bytes, 8192);
    assert_eq!(detect_model_arch(&dir).as_deref(), Some("glm_loop"));

    // Verify step reads multiply looped region by 2 cycles + scale routed experts by union_fraction.
    let step_r1 = inv.step_weight_read_bytes(1, false);
    // lm_head (16384) + pre (8192) + 2*(20480 + 4096*(2/8)) + post (8192)
    assert_eq!(step_r1, 16384 + 8192 + 2 * (20480 + 1024) + 8192);

    // GGUF header-only inventory: tied + MoE + zero mmap.
    let gguf_path = TmpPath::new("autotune_inv", "model.gguf");
    write_minimal_gguf(&gguf_path, "qwen3moe", true, true);
    let mapped_before = crate::alloc::mapped_bytes();
    let ginv = ModelByteInventory::from_path(&gguf_path).unwrap();
    let mapped_after = crate::alloc::mapped_bytes();
    assert_eq!(mapped_after, mapped_before, "GGUF header-only inventory must never mmap");
    assert_eq!(ginv.model_arch, "qwen3moe");
    assert!(ginv.tied_embeddings);
    assert_eq!(ginv.embed_bytes, 64 * 128 * 2);
    assert_eq!(ginv.lm_head_read_bytes, ginv.embed_bytes);
    assert_eq!(ginv.regions.len(), 1);
    assert_eq!(ginv.regions[0].routed_expert_pool_bytes, 2 * 64 * 32 * 8 * 2);
    assert_eq!(ginv.regions[0].n_experts, 8);
    assert_eq!(ginv.regions[0].top_k, 2);
    assert_eq!(detect_model_arch(&gguf_path).as_deref(), Some("qwen3moe"));

    // Untied GGUF counts both token_embd and output in residency.
    let gguf_untied = TmpPath::new("autotune_inv", "untied.gguf");
    write_minimal_gguf(&gguf_untied, "llama", false, false);
    let uinv = ModelByteInventory::from_path(&gguf_untied).unwrap();
    assert!(!uinv.tied_embeddings);
    assert_eq!(uinv.embed_bytes, 64 * 128 * 2);
    assert_eq!(uinv.lm_head_read_bytes, 64 * 128 * 2);
    assert!(uinv.resident_weight_bytes >= 2 * 64 * 128 * 2);

    // Non-regular files are cleanly refused without unbounded allocation.
    #[cfg(unix)]
    {
        assert!(crate::gguf::parse_header_from_file(Path::new("/dev/zero")).is_err());
        assert!(ModelByteInventory::from_path(Path::new("/dev/zero")).is_err());
    }
}

#[test]
fn solve_knobs_budget_f16_vs_tq4_mtp_guard_hybrid_pool_and_chunk_buckets() {
    // 1. Memory budget = min(effective_wired_limit, ram - max(2 GiB, ram / 20)).
    let f96 = Facts {
        physical_memory: Some(96 * GIB),
        recommended_working_set: 72 * GIB,
        ..Facts::default()
    };
    assert_eq!(autotune_memory_budget(&f96), Some(72 * GIB));
    let f96_high_wired = Facts {
        physical_memory: Some(96 * GIB),
        wired_limit_bytes: Some(93 * GIB),
        ..Facts::default()
    };
    assert_eq!(autotune_memory_budget(&f96_high_wired), Some(96 * GIB - (96 * GIB) / 20));
    let f24 = Facts {
        physical_memory: Some(24 * GIB),
        wired_limit_bytes: Some(23 * GIB),
        ..Facts::default()
    };
    assert_eq!(autotune_memory_budget(&f24), Some(22 * GIB));

    // 2. Prefer F16 when f16_total <= 0.75 * pool_budget AND kv_step < 0.15 * base_weight_step.
    let inv = ModelByteInventory {
        model_arch: "qwen3".into(),
        resident_weight_bytes: 20 * GIB,
        lm_head_read_bytes: 512 * MIB,
        regions: vec![RegionWeightBytes {
            cycles: 1,
            dense_bytes: 20 * GIB,
            ..Default::default()
        }],
        num_layers: 32,
        num_hybrid_layers: 4,
        hybrid_state_bytes_per_slot_snapshot: 64 * MIB,
        f16_kv_bytes_per_token: 64 * 1024, // 64 KiB / tok -> 2048 tok = 128 MiB/slot
        tq4_kv_bytes_per_token: Some(17 * 1024),
        has_mtp: false,
        is_mla: false,
        ..Default::default()
    };
    let req = KnobSolveRequest {
        target_slots: 2,
        target_ctx: 4096,
        spec_k: 2,
        uses_mtp_or_draft: false,
        tq4_supported: true,
        prefill_scratch_bytes_per_token: 4 * MIB,
        ..Default::default()
    };
    let solved = solve_knobs(&inv, &f96, &req).unwrap();
    assert_eq!(solved.kv_choice, KvChoice::F16);
    assert_eq!(solved.slots, 2);
    assert_eq!(solved.ctx_size, 4096);
    // Hybrid state pool = eff_slots * (best_k + 2) * snapshot = 2 * 4 * 64 MiB = 512 MiB.
    assert_eq!(solved.hybrid_state_pool_bytes, 2 * (2 + 2) * 64 * MIB);
    assert!(PREFILL_CHUNK_BUCKETS.contains(&solved.prefill_chunk));
    assert_eq!(solved.prefill_chunk, 2048);

    // 3. When F16 exceeds 75% pool budget (or 15% BW), TQ4 is chosen if supported and not MTP/draft.
    let tight_facts = Facts {
        physical_memory: Some(32 * GIB),
        wired_limit_bytes: Some(24 * GIB),
        ..Facts::default()
    };
    // pool_budget = 24 - 20 = 4 GiB. 2 slots * 32768 * 64 KiB = 4 GiB F16 (exceeds 0.75 * 4 GiB).
    let long_req = KnobSolveRequest {
        target_slots: 2,
        target_ctx: 32768,
        spec_k: 0,
        uses_mtp_or_draft: false,
        tq4_supported: true,
        ..Default::default()
    };
    let solved_tq4 = solve_knobs(&inv, &tight_facts, &long_req).unwrap();
    assert_eq!(solved_tq4.kv_choice, KvChoice::Tq4);
    assert_eq!(solved_tq4.slots, 2);
    assert_eq!(solved_tq4.ctx_size, 32768);
    assert!(PREFILL_CHUNK_BUCKETS.contains(&solved_tq4.prefill_chunk));

    // 4. NEVER choose TQ4 on MTP / draft — must stay on F16 and reduce slots/ctx instead.
    let mtp_req = KnobSolveRequest {
        uses_mtp_or_draft: true,
        spec_k: 3,
        ..long_req.clone()
    };
    let solved_mtp = solve_knobs(&inv, &tight_facts, &mtp_req).unwrap();
    assert_eq!(solved_mtp.kv_choice, KvChoice::F16, "TQ4 must never be chosen on MTP/draft");
    assert!(solved_mtp.reduced_to_fit);
    assert_eq!(solved_mtp.slots, 1);
    assert_eq!(solved_mtp.hybrid_state_pool_bytes, (3 + 2) * 64 * MIB);

    // 5. Reject when neither F16 nor TQ4 fits even at 1 slot + min_ctx.
    let tiny_facts = Facts {
        physical_memory: Some(24 * GIB),
        wired_limit_bytes: Some(20 * GIB + 64 * MIB),
        ..Facts::default()
    };
    let err = solve_knobs(&inv, &tiny_facts, &mtp_req).unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)), "expected refusal when budget too tight, got {err:?}");

    // 6. Prefill chunk bucket strictly respects scratch budget and ITL cap in {64, 128, 256, 512, 1024}.
    let scratch_req = KnobSolveRequest {
        target_slots: 1,
        target_ctx: 1024,
        spec_k: 0,
        prefill_scratch_bytes_per_token: 10 * MIB, // 256 * 10 MiB = 2.5 GiB fits, 512 * 10 MiB = 5 GiB doesn't
        ..Default::default()
    };
    let solved_chunk = solve_knobs(&inv, &tight_facts, &scratch_req).unwrap();
    assert_eq!(solved_chunk.prefill_chunk, 256);

    // 7. Context reduction when even 1 slot at target_ctx exceeds pool_budget (F16-only / MLA).
    let mla_inv = ModelByteInventory {
        is_mla: true,
        tq4_kv_bytes_per_token: None,
        hybrid_state_bytes_per_slot_snapshot: 0,
        ..inv.clone()
    };
    let ctx_shrink_req = KnobSolveRequest {
        target_slots: 1,
        target_ctx: 131072, // 131072 * 64 KiB = 8 GiB > 4 GiB pool_budget
        spec_k: 0,
        uses_mtp_or_draft: false,
        tq4_supported: true,
        min_ctx: Some(256),
        ..Default::default()
    };
    let shrunk = solve_knobs(&mla_inv, &tight_facts, &ctx_shrink_req).unwrap();
    assert_eq!(shrunk.kv_choice, KvChoice::F16, "MLA must never choose TQ4");
    assert!(shrunk.reduced_to_fit);
    assert_eq!(shrunk.slots, 1);
    assert!(shrunk.ctx_size >= 256 && shrunk.ctx_size < 131072);

    // 8. When F16 fits in <= 75% pool budget BUT kv_step >= 15% base_weight_step, TQ4 is chosen
    //    only when transfer savings exceed codec overhead, and never when inv.has_mtp && spec_k > 0.
    let bw_heavy_inv = ModelByteInventory {
        num_layers: 16,
        resident_weight_bytes: 2 * GIB,
        lm_head_read_bytes: 64 * MIB,
        regions: vec![RegionWeightBytes { cycles: 1, dense_bytes: 2 * GIB, ..Default::default() }],
        hybrid_state_bytes_per_slot_snapshot: 0,
        f16_kv_bytes_per_token: 64 * 1024, // 8192 * 64 KiB = 512 MiB > 0.15 * 2 GiB (~307 MiB)
        tq4_kv_bytes_per_token: Some(17 * 1024),
        has_mtp: false,
        is_mla: false,
        ..Default::default()
    };
    let bw_req = KnobSolveRequest {
        target_slots: 1,
        target_ctx: 8192,
        spec_k: 0,
        tq4_supported: true,
        ..Default::default()
    };
    let bw_tq4 = solve_knobs(&bw_heavy_inv, &f96, &bw_req).unwrap();
    assert_eq!(bw_tq4.kv_choice, KvChoice::Tq4);
    let bw_codec_heavy = KnobSolveRequest {
        tq4_codec_overhead_bytes_per_token: Some(64 * 1024),
        ..bw_req.clone()
    };
    let bw_f16 = solve_knobs(&bw_heavy_inv, &f96, &bw_codec_heavy).unwrap();
    assert_eq!(bw_f16.kv_choice, KvChoice::F16);
    let mtp_inv = ModelByteInventory { has_mtp: true, ..bw_heavy_inv };
    let bw_mtp = solve_knobs(&mtp_inv, &f96, &KnobSolveRequest { spec_k: 2, ..bw_req }).unwrap();
    assert_eq!(bw_mtp.kv_choice, KvChoice::F16, "checkpoint MTP with spec_k > 0 must forbid TQ4");

    // 9. Zero KV geometry on a non-cacheless inventory fails closed with Error::Format.
    let zero_kv_inv = ModelByteInventory {
        num_layers: 8,
        f16_kv_bytes_per_token: 0,
        tq4_kv_bytes_per_token: Some(0),
        resident_weight_bytes: GIB,
        ..Default::default()
    };
    assert!(matches!(
        solve_knobs(&zero_kv_inv, &f96, &KnobSolveRequest::default()),
        Err(Error::Format(_))
    ));
}

#[test]
fn tune_profile_loader_stale_fallback_and_escape_hatches() {
    struct ResetGuard;
    impl Drop for ResetGuard {
        fn drop(&mut self) {
            reset_active_t1_thresholds();
        }
    }
    let _lock = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_active_t1_thresholds();
    let _guard = ResetGuard;

    let key = TuneProfileKey {
        chip_name: "Apple M3 Ultra".into(),
        macos_build: "24D70".into(),
        rustymetal_git_sha: "c2f6b1dd105d".into(),
        topology_key: "qwen3".into(),
        ..Default::default()
    };
    let good_json = r#"{
        "schema_version": 2,
        "entries": [
            {
                "chip_name": "Apple M3 Ultra",
                "macos_build": "24D70",
                "rustymetal_git_sha": "c2f6b1dd105d",
                "topology_key": "qwen3",
                "draft_key": "", "serve_profile": "", "gpu_cores": 0, "wired_ram_bucket_gib": 0,
                "t1_thresholds": {
                    "t1_gemm_min_m": 12,
                    "t1_gemm_mm64_min_m": 48,
                    "t1_gguf_act_mm64_min_rows": 48,
                    "flash_decode_splitk_target_tgs": 512,
                    "slc_strip_budget_mib": 0
                }
            }
        ]
    }"#;
    let p = TmpPath::new("tune_prof", "good.json");
    fs::write(&p, good_json).unwrap();

    // Valid Fast mode applies thresholds.
    let (applied, warn) = apply_serve_tune_profile(Some(&p), &key, ExecMode::Fast, false, false);
    assert!(warn.is_none());
    assert_eq!(applied.t1_gemm_min_m, 12);
    assert_eq!(applied.t1_gemm_mm64_min_m, 48);
    assert_eq!(applied.flash_decode_splitk_target_tgs, 512);
    assert_eq!(active_t1_thresholds(), applied);

    // --no-tune-profile, --exact, and --cpu silently skip and force T1Thresholds::DEFAULT.
    for (mode, cpu, no_prof) in [
        (ExecMode::Fast, false, true),
        (ExecMode::Exact, false, false),
        (ExecMode::Fast, true, false),
    ] {
        let (t, w) = apply_serve_tune_profile(Some(&p), &key, mode, cpu, no_prof);
        assert!(w.is_none(), "expected silent skip for ({mode:?}, cpu={cpu}, no_prof={no_prof}), got {w:?}");
        assert_eq!(t, T1Thresholds::DEFAULT);
        assert_eq!(active_t1_thresholds(), T1Thresholds::DEFAULT);
    }

    // Stale SHA emits the exact verbatim warning and resets to DEFAULT.
    let stale_key = TuneProfileKey {
        rustymetal_git_sha: "000000000000".into(),
        ..key.clone()
    };
    let (t_stale, w_stale) = apply_serve_tune_profile(Some(&p), &stale_key, ExecMode::Fast, false, false);
    assert_eq!(t_stale, T1Thresholds::DEFAULT);
    assert_eq!(
        w_stale.as_deref(),
        Some("serve: ignoring tune_profile.json entry (rustymetal_git_sha mismatch); using default static T1")
    );

    // OOB threshold in tune_profile.json emits the exact verbatim warning and resets to DEFAULT.
    let oob_json = good_json.replace("\"t1_gemm_min_m\": 12", "\"t1_gemm_min_m\": 4");
    let p_oob = TmpPath::new("tune_prof", "oob.json");
    fs::write(&p_oob, oob_json).unwrap();
    let (t_oob, w_oob) = apply_serve_tune_profile(Some(&p_oob), &key, ExecMode::Fast, false, false);
    assert_eq!(t_oob, T1Thresholds::DEFAULT);
    assert_eq!(
        w_oob.as_deref(),
        Some("serve: ignoring tune_profile.json entry (eval: T1 threshold t1_gemm_min_m=4 outside tested bounds [5..=16]); using default static T1")
    );

    // Non-regular file (directory and /dev/zero on Unix) emits verbatim warning cleanly.
    let dir = TmpPath::dir("tune_prof", "dir");
    let (_, w_dir) = apply_serve_tune_profile(Some(&dir), &key, ExecMode::Fast, false, false);
    assert_eq!(
        w_dir.as_deref(),
        Some("serve: ignoring tune_profile.json entry (expected a regular file); using default static T1")
    );
    #[cfg(unix)]
    {
        let (_, w_zero) = apply_serve_tune_profile(Some(Path::new("/dev/zero")), &key, ExecMode::Fast, false, false);
        assert_eq!(
            w_zero.as_deref(),
            Some("serve: ignoring tune_profile.json entry (expected a regular file); using default static T1")
        );
    }
}

#[test]
fn headers_reject_bad_split_overflow_missing_config_fifo_and_classify_mlx_ple_engram() {
    use crate::gguf::{ArrayValue, GgmlType, Value};
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let write_custom_gguf = |path: &Path, meta: &[(String, Value)], specs: Vec<TensorSpec>, blobs: &[&[u8]]| {
        let f = fs::File::create(path).unwrap();
        let mut w = GgufWriter::new(f, meta, specs).unwrap();
        for b in blobs {
            w.write_tensor(b).unwrap();
        }
        w.finish().unwrap();
    };
    let base_meta = || -> Vec<(String, Value)> {
        vec![
            ("general.architecture".into(), Value::String("llama".into())),
            ("llama.block_count".into(), Value::U32(2)),
            ("llama.embedding_length".into(), Value::U32(64)),
            ("llama.attention.head_count".into(), Value::U32(4)),
            ("llama.attention.head_count_kv".into(), Value::U32(2)),
            ("llama.attention.key_length".into(), Value::U32(16)),
            ("llama.attention.value_length".into(), Value::U32(16)),
        ]
    };
    let norm = vec![0u8; 64 * 4];

    // 1. Unbounded / invalid / mismatched split.count & split.no > 0 fail closed immediately.
    for (name, extra_meta) in [
        ("huge-00001-of-00002.gguf", vec![("split.count".into(), Value::U64(1_000_000_000))]),
        ("zero-00001-of-00002.gguf", vec![("split.count".into(), Value::U32(0))]),
        ("mismatch-00001-of-00003.gguf", vec![("split.count".into(), Value::U32(2))]),
        ("count1-mismatch-00001-of-00002.gguf", vec![("split.count".into(), Value::U32(1))]),
        ("nonsplit.gguf", vec![("split.count".into(), Value::U32(2))]),
        ("shard2-00002-of-00002.gguf", vec![("split.no".into(), Value::U32(1)), ("split.count".into(), Value::U32(2))]),
        ("max-split-no-00002-of-00002.gguf", vec![("split.no".into(), Value::U64(u64::MAX))]),
    ] {
        let p = TmpPath::new("autotune_split_bad", name);
        let mut md = base_meta();
        md.extend(extra_meta);
        write_custom_gguf(
            &p,
            &md,
            vec![TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] }],
            &[&norm],
        );
        let err = ModelByteInventory::from_path(&p).unwrap_err();
        assert!(matches!(err, Error::Format(_)), "{name}: expected Format err, got {err:?}");
    }

    // Valid uppercase .GGUF 2-shard split succeeds cleanly.
    let sdir = TmpPath::dir("autotune_split_ok", "upper");
    let s1 = sdir.join("m-00001-of-00002.GGUF");
    let s2 = sdir.join("m-00002-of-00002.GGUF");
    let mut md1 = base_meta();
    md1.push(("split.no".into(), Value::U32(0)));
    md1.push(("split.count".into(), Value::U32(2)));
    let mut md2 = base_meta();
    md2.push(("split.no".into(), Value::U32(1)));
    md2.push(("split.count".into(), Value::U32(2)));
    let emb = vec![0u8; 64 * 128 * 2];
    write_custom_gguf(
        &s1,
        &md1,
        vec![TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 128] }],
        &[&emb],
    );
    write_custom_gguf(
        &s2,
        &md2,
        vec![TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] }],
        &[&norm],
    );
    let split_inv = ModelByteInventory::from_path(&s1).unwrap();
    assert_eq!(split_inv.resident_weight_bytes, (emb.len() + norm.len()) as u64);

    // 2. Overflowing loop_cycles = u64::MAX and head_count_kv sum fail closed with Error::Format.
    let ov_gguf = TmpPath::new("autotune_ov", "loop.gguf");
    let mut md_ov = base_meta();
    md_ov.push(("llama.loop_cycles".into(), Value::U64(u64::MAX)));
    write_custom_gguf(
        &ov_gguf,
        &md_ov,
        vec![TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] }],
        &[&norm],
    );
    assert!(matches!(ModelByteInventory::from_path(&ov_gguf), Err(Error::Format(_))));

    let ov_kv = TmpPath::new("autotune_ov", "kvsum.gguf");
    let md_kv = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(2)),
        ("llama.embedding_length".into(), Value::U32(64)),
        ("llama.attention.head_count".into(), Value::U32(4)),
        ("llama.attention.head_count_kv".into(), Value::Array(ArrayValue::U64(vec![u64::MAX, 1]))),
        ("llama.attention.key_length".into(), Value::U32(16)),
    ];
    write_custom_gguf(
        &ov_kv,
        &md_kv,
        vec![TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] }],
        &[&norm],
    );
    assert!(matches!(ModelByteInventory::from_path(&ov_kv), Err(Error::Format(_))));

    // Overflowing loop_cycles in config.json fails closed.
    let ov_st = TmpPath::dir("autotune_ov", "st");
    fs::write(
        ov_st.join("config.json"),
        format!(
            r#"{{"model_type":"glm_loop","hidden_size":64,"num_hidden_layers":4,"num_attention_heads":4,"head_dim":16,"loop_start":1,"loop_end":3,"loop_cycles":{}}}"#,
            u64::MAX
        ),
    )
    .unwrap();
    write_safetensors(&ov_st.join("model.safetensors"), &[("model.embed_tokens.weight", "BF16", &[8, 8], 128)]);
    assert!(matches!(ModelByteInventory::from_path(&ov_st), Err(Error::Format(_))));

    // 3. Missing config.json fails closed for both dir and single .safetensors; companion config.json works.
    let nocfg_dir = TmpPath::dir("autotune_nocfg", "d");
    let st_file = nocfg_dir.join("model.safetensors");
    write_safetensors(&st_file, &[("model.embed_tokens.weight", "BF16", &[16, 64], 16 * 64 * 2)]);
    assert!(matches!(ModelByteInventory::from_path(&nocfg_dir), Err(Error::Format(_))));
    assert!(matches!(ModelByteInventory::from_path(&st_file), Err(Error::Format(_))));

    // Add companion config.json with MLX .switch_mlp. routed experts + coexisting tied lm_head.weight.
    fs::write(
        nocfg_dir.join("config.json"),
        r#"{"model_type":"qwen3_moe","hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":16,"tie_word_embeddings":true,"num_experts":8,"num_experts_per_tok":2}"#,
    )
    .unwrap();
    write_safetensors(
        &st_file,
        &[
            ("model.embed_tokens.weight", "BF16", &[16, 64], 2048),
            ("lm_head.weight", "BF16", &[16, 64], 2048),
            ("model.layers.0.self_attn.q_proj.weight", "BF16", &[64, 64], 8192),
            ("model.layers.0.mlp.switch_mlp.down_proj.weight", "BF16", &[8, 64, 32], 32768),
            ("model.layers.0.mlp.shared_expert.down_proj.weight", "BF16", &[64, 32], 4096),
        ],
    );
    let mlx_inv = ModelByteInventory::from_path(&st_file).unwrap();
    assert!(mlx_inv.tied_embeddings);
    assert_eq!(mlx_inv.lm_head_read_bytes, 2048);
    // Tied lm_head.weight is omitted from resident_weight_bytes (embed + q_proj + switch_mlp + shared_expert).
    assert_eq!(mlx_inv.resident_weight_bytes, 2048 + 8192 + 32768 + 4096);
    assert_eq!(mlx_inv.regions[0].routed_expert_pool_bytes, 32768, ".switch_mlp. must be routed");
    assert_eq!(mlx_inv.regions[0].dense_bytes, 8192 + 4096);

    // 4. Canonical GGUF PLE / Engram exclusion (per-layer PLE + Engram .weight -> host_only_ple_bytes; .scale skipped).
    let ple_gguf = TmpPath::new("autotune_ple", "engram.gguf");
    let ple_w = vec![0u8; 64 * 32 * 2];
    let ple_s = vec![0u8; 64 * 4];
    write_custom_gguf(
        &ple_gguf,
        &base_meta(),
        vec![
            TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 128] },
            TensorSpec { name: "blk.0.per_layer_token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 32] },
            TensorSpec { name: "blk.0.per_layer_token_embd.scale".into(), ty: GgmlType::F32, dims: vec![64] },
            TensorSpec { name: "engram.token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 32] },
            TensorSpec { name: "engram.token_embd.scale".into(), ty: GgmlType::F32, dims: vec![64] },
            TensorSpec { name: "blk.1.engram.token_embd.weight".into(), ty: GgmlType::F16, dims: vec![64, 32] },
            TensorSpec { name: "blk.1.engram.token_embd.scale".into(), ty: GgmlType::F32, dims: vec![64] },
            TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![64] },
        ],
        &[&emb, &ple_w, &ple_s, &ple_w, &ple_s, &ple_w, &ple_s, &norm],
    );
    let pinv = ModelByteInventory::from_path(&ple_gguf).unwrap();
    assert_eq!(pinv.host_only_ple_bytes, (3 * ple_w.len()) as u64);
    assert_eq!(pinv.resident_weight_bytes, (emb.len() + norm.len()) as u64);
    assert_eq!(pinv.regions[0].dense_bytes, norm.len() as u64);

    // 5. Writer-less FIFO fails immediately without blocking (O_NONBLOCK + is_file()).
    #[cfg(unix)]
    {
        let fdir = TmpPath::dir("autotune_fifo", "d");
        let fifo_prof = fdir.join("tune_profile.json");
        let fifo_gguf = fdir.join("model.gguf");
        let fifo_st = fdir.join("model.safetensors");
        for p in [&fifo_prof, &fifo_gguf, &fifo_st] {
            let st = std::process::Command::new("mkfifo").arg(p).status().unwrap();
            assert!(st.success(), "mkfifo failed for {}", p.display());
        }
        let key = TuneProfileKey {
            chip_name: "Apple M3 Ultra".into(),
            macos_build: "24D70".into(),
            rustymetal_git_sha: "c2f6b1dd".into(),
            topology_key: "llama".into(),
            ..Default::default()
        };
        assert_eq!(
            resolve_tune_profile(Some(&fifo_prof), &key, ExecMode::Fast, false, false),
            TuneProfileLoadOutcome::Ignored {
                warning: "serve: ignoring tune_profile.json entry (expected a regular file); using default static T1".into(),
            }
        );
        assert!(matches!(crate::gguf::parse_header_from_file(&fifo_gguf), Err(Error::Format(_))));
        assert!(matches!(crate::safetensors::parse_header_from_file(&fifo_st), Err(Error::Format(_))));
        assert!(matches!(ModelByteInventory::from_path(&fifo_gguf), Err(Error::Format(_))));
    }
}

#[test]
fn tune_profile_serve_knobs_parse_legacy_and_fail_closed() {
    struct ResetGuard;
    impl Drop for ResetGuard { fn drop(&mut self) { reset_active_t1_thresholds(); } }
    let _lock = crate::eval::t1_thresholds::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    reset_active_t1_thresholds();
    let _guard = ResetGuard;

    // 1. Canonical ServeProfile strict parse rejects legacy aliases; parse_with_legacy maps them.
    for (legacy, canon) in [("latency", ServeProfile::Interactive), ("balanced", ServeProfile::Auto), ("throughput", ServeProfile::Batch)] {
        assert_eq!(
            ServeProfile::parse(legacy).unwrap_err(),
            Error::InvalidArgument(format!("unknown --profile {legacy:?} (expected auto, interactive, code, desktop, team, or batch)"))
        );
        assert_eq!(ServeProfile::parse_with_legacy(legacy).unwrap(), (canon, Some(legacy)));
    }
    for name in ServeProfile::ALL_NAMES {
        let p = ServeProfile::parse(name).unwrap();
        assert_eq!(ServeProfile::parse_with_legacy(name).unwrap(), (p, None));
    }
    assert_eq!(
        (parse_byte_size("48G"), parse_byte_size("512M"), parse_byte_size("64K"), parse_byte_size("1T"), parse_byte_size("123"), parse_byte_size("bogus")),
        (Some(48u64 << 30), Some(512u64 << 20), Some(64u64 << 10), Some(1u64 << 40), Some(123), None)
    );

    // 2. Valid serve_knobs with legacy profile alias loads cleanly; absent/null serve_knobs -> Ok(None).
    let key = TuneProfileKey {
        chip_name: "Apple M3 Ultra".into(), macos_build: "24D70".into(),
        rustymetal_git_sha: "c2f6b1dd105d".into(), topology_key: "qwen3".into(),
        ..Default::default()
    };
    let make_doc = |knobs_field: &str| format!(
        r#"{{"schema_version":2,"entries":[{{"chip_name":"Apple M3 Ultra","macos_build":"24D70","rustymetal_git_sha":"c2f6b1dd105d","topology_key":"qwen3","draft_key":"","serve_profile":"","gpu_cores":0,"wired_ram_bucket_gib":0,"t1_thresholds":{{"t1_gemm_min_m":12,"slc_strip_budget_mib":0}}{knobs_field}}}]}}"#
    );
    let p_full = TmpPath::new("tune_knobs", "full.json");
    fs::write(&p_full, make_doc(r#","serve_knobs":{"spec_k":2,"kv_quant":"tq4","slots":4,"prefill_chunk":512,"profile":"latency","pruned_draft_head":"auto"}"#)).unwrap();
    let res = apply_serve_tune_profile_entry(Some(&p_full), &key, ExecMode::Fast, false, false);
    assert!(res.applied && res.notice.is_none() && res.t1_thresholds.t1_gemm_min_m == 12 && active_t1_thresholds().t1_gemm_min_m == 12);
    assert_eq!(res.serve_knobs, Some(TunedServeKnobs {
        attn: None,
        spec_k: Some(2), kv_quant: Some(KvChoice::Tq4), slots: Some(4),
        prefill_chunk: Some(512), profile: Some(ServeProfile::Interactive), pruned_draft_head: Some("auto"),
    }));
    let p_null = TmpPath::new("tune_knobs", "null.json");
    fs::write(&p_null, make_doc(r#","serve_knobs":null"#)).unwrap();
    let res_null = apply_serve_tune_profile_entry(Some(&p_null), &key, ExecMode::Fast, false, false);
    assert!(res_null.applied && res_null.serve_knobs.is_none());

    // 3. Escape hatches return pinned bypass notice on *_entry while wrapper stays silent.
    for (mode, cpu, no_prof, want_reason) in [
        (ExecMode::Fast, false, true, "--no-tune-profile"),
        (ExecMode::Exact, true, false, "--cpu"),
        (ExecMode::Exact, false, false, "--exact/--t2"),
    ] {
        let e = apply_serve_tune_profile_entry(Some(&p_full), &key, mode, cpu, no_prof);
        assert!(!e.applied && e.bypassed && e.serve_knobs.is_none() && e.t1_thresholds == T1Thresholds::DEFAULT && active_t1_thresholds() == T1Thresholds::DEFAULT);
        assert_eq!(e.notice.as_deref(), Some(format!("serve: skipping tune_profile.json ({want_reason}); using default static T1").as_str()));
        assert!(apply_serve_tune_profile(Some(&p_full), &key, mode, cpu, no_prof).1.is_none());
    }

    // 4. Any invalid serve_knobs field ignores the entire entry and resets T1 thresholds to DEFAULT.
    for bad_field in [
        r#","serve_knobs":123"#, r#","serve_knobs":{"spec_k":5}"#, r#","serve_knobs":{"kv_quant":"q8"}"#,
        r#","serve_knobs":{"slots":0}"#, r#","serve_knobs":{"prefill_chunk":99}"#,
        r#","serve_knobs":{"profile":"turbo"}"#, r#","serve_knobs":{"pruned_draft_head":"128"}"#,
    ] {
        let _ = apply_serve_tune_profile_entry(Some(&p_full), &key, ExecMode::Fast, false, false);
        assert_eq!(active_t1_thresholds().t1_gemm_min_m, 12);
        let p_bad = TmpPath::new("tune_knobs", "bad.json");
        fs::write(&p_bad, make_doc(bad_field)).unwrap();
        let bad = apply_serve_tune_profile_entry(Some(&p_bad), &key, ExecMode::Fast, false, false);
        assert!(!bad.applied && !bad.bypassed && bad.serve_knobs.is_none() && bad.t1_thresholds == T1Thresholds::DEFAULT && active_t1_thresholds() == T1Thresholds::DEFAULT, "{bad_field}");
        assert!(bad.notice.as_deref().is_some_and(|m| m.starts_with("serve: ignoring tune_profile.json entry (")), "{bad_field}: {:?}", bad.notice);
    }
}
