//! Zero-weight CLI contract for Slice T2 (`--telemetry-jsonl`, `--trace-kernels`,
//! `--trace-kernels-steps`, deferred `--verify-recompute-norms`) across both `lora-train` and
//! `dpo-train` against `MISSING` model (`< 1 s`, zero weights).

use crate::{MISSING, TmpPath, run_code, run_full};
use rustymetal::lora::TRAINER_STATE_FILE;
use rustymetal::lora::checkpoint::{
    AdamWState, LrScheduleState, OPTIMIZER_KIND_ADAMW, ParamManifestEntry, SaveReason, TrainerState,
};
use rustymetal::optim::LrScheduleKind;
use rustymetal::sha256::Sha256;
use std::fs;
use std::io::Write;
use std::os::unix::fs::symlink;
use std::path::Path;

fn assert_exit2_exact(args: &[&str], expected_line: &str) {
    let (code, _, err) = run_code(args);
    assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
    assert_eq!(
        err,
        format!("{expected_line}\n"),
        "{args:?}: stderr mismatch"
    );
}

fn assert_exit2_contains(args: &[&str], needle: &str) {
    let (code, _, err) = run_code(args);
    assert_eq!(code, Some(2), "{args:?}: expected exit 2, got {code:?}: {err}");
    assert!(err.contains(needle), "{args:?}: expected {needle:?} in stderr, got: {err:?}");
}

fn minimal_split_gguf_header(split_count: u32) -> Vec<u8> {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"GGUF");
    bytes.extend_from_slice(&3u32.to_le_bytes()); // version 3
    bytes.extend_from_slice(&0u64.to_le_bytes()); // tensor_count = 0
    bytes.extend_from_slice(&1u64.to_le_bytes()); // metadata_kv_count = 1
    let key = b"split.count";
    bytes.extend_from_slice(&(key.len() as u64).to_le_bytes());
    bytes.extend_from_slice(key);
    bytes.extend_from_slice(&4u32.to_le_bytes()); // UINT32
    bytes.extend_from_slice(&split_count.to_le_bytes());
    bytes
}

fn write_padded_split_gguf_header(path: &Path, split_count: u32, pad_mib: usize) {
    let pad_bytes = pad_mib * 1024 * 1024;
    let mut f = fs::File::create(path).unwrap();
    f.write_all(b"GGUF").unwrap();
    f.write_all(&3u32.to_le_bytes()).unwrap(); // version 3
    f.write_all(&0u64.to_le_bytes()).unwrap(); // tensor_count = 0
    f.write_all(&2u64.to_le_bytes()).unwrap(); // metadata_kv_count = 2
    let desc = b"general.description";
    f.write_all(&(desc.len() as u64).to_le_bytes()).unwrap();
    f.write_all(desc).unwrap();
    f.write_all(&8u32.to_le_bytes()).unwrap(); // STRING
    f.write_all(&(pad_bytes as u64).to_le_bytes()).unwrap();
    let chunk = vec![b'a'; 1024 * 1024];
    for _ in 0..pad_mib {
        f.write_all(&chunk).unwrap();
    }
    let key = b"split.count";
    f.write_all(&(key.len() as u64).to_le_bytes()).unwrap();
    f.write_all(key).unwrap();
    f.write_all(&4u32.to_le_bytes()).unwrap(); // UINT32
    f.write_all(&split_count.to_le_bytes()).unwrap();
}

fn write_synth_resume_state(dir: &Path, completed_steps: u32, total_steps: usize, tampered: bool) {
    fs::create_dir_all(dir).unwrap();
    let hex64 = "a".repeat(64);
    let mut state = TrainerState {
        preference_objective: None,
        rl_objective: None,
        checkpoint_id: String::new(),
        adapter_model_sha256: hex64.clone(),
        adapter_config_sha256: hex64.clone(),
        optimizer_state_sha256: hex64.clone(),
        base_model_sha256: hex64.clone(),
        wsp_patch_digest: None,
        tokenizer_sha256: hex64.clone(),
        model_arch_fingerprint: hex64.clone(),
        peft_type: "LORA".into(),
        peft_experts: false,
        seed: 0,
        dropout_bits: 0.0_f64.to_bits(),
        completed_steps,
        dropout_step: completed_steps,
        next_example_idx: (completed_steps as usize) * 2,
        dataset_len: 3,
        epoch: (completed_steps as usize * 2) / 3,
        dataset_sha256: hex64,
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        batch: 1,
        accum: 1,
        lr_schedule: LrScheduleState {
            kind: LrScheduleKind::Constant,
            max_lr_bits: 1e-3_f32.to_bits(),
            min_lr_bits: 0.0_f32.to_bits(),
            warmup_steps: 0,
            total_steps,
        },
        optimizer_kind: OPTIMIZER_KIND_ADAMW.into(),
        save_reason: Some(SaveReason::PeriodicStep),
        train_plan: None,
        nb_lora: None,
        ema: None,
        adamw: Some(AdamWState {
            b1_bits: 0.9_f32.to_bits(),
            b2_bits: 0.999_f32.to_bits(),
            eps_bits: 1e-8_f32.to_bits(),
            weight_decay_bits: 0.0_f32.to_bits(),
            loraplus_lr_ratio_bits: 1.0_f32.to_bits(),
            lr_mults_bits: vec![1.0_f32.to_bits()],
            wd_mults_bits: vec![1.0_f32.to_bits()],
        }),
        riemannion: None,
        params: vec![ParamManifestEntry {
            name: "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".into(),
            shape: vec![2, 4],
            dtype: "F32".into(),
            saved_storage_dtype: None,
        }],
    };

    // Mirror the v1 identity framing so resume reaches trace-step validation.
    // This fixture has no WSP, train plan, EMA, or preference objective extension.
    let mut id = Sha256::new();
    id.update_len_prefixed(b"rustymetal.lora-checkpoint-id.v1");
    let schedule = &state.lr_schedule;
    for field in [
        state.adapter_model_sha256.as_str(),
        state.adapter_config_sha256.as_str(),
        state.base_model_sha256.as_str(),
        state.tokenizer_sha256.as_str(),
        state.model_arch_fingerprint.as_str(),
        state.peft_type.as_str(),
        state.dataset_sha256.as_str(),
        schedule.kind.as_str(),
    ] {
        id.update_len_prefixed(field.as_bytes());
    }
    id.update(&[
        u8::from(state.peft_experts),
        u8::from(state.uses_external_data),
        u8::from(state.raw_mode),
        u8::from(state.no_append_eos),
    ]);
    id.update_u64_le(state.seed);
    id.update_u64_le(state.dropout_bits);
    id.update_u32_le(state.completed_steps);
    id.update_u32_le(state.dropout_step);
    id.update_u64_le(state.next_example_idx as u64);
    id.update_u64_le(state.dataset_len as u64);
    id.update_u64_le(state.batch as u64);
    id.update_u64_le(state.accum as u64);
    id.update_u32_le(schedule.max_lr_bits);
    id.update_u32_le(schedule.min_lr_bits);
    id.update_u64_le(schedule.warmup_steps as u64);
    id.update_u64_le(schedule.total_steps as u64);

    let adamw = state.adamw.as_ref().unwrap();
    id.update_u32_le(adamw.b1_bits);
    id.update_u32_le(adamw.b2_bits);
    id.update_u32_le(adamw.eps_bits);
    id.update_u32_le(adamw.weight_decay_bits);
    id.update_u32_le(adamw.loraplus_lr_ratio_bits);
    for multipliers in [&adamw.lr_mults_bits, &adamw.wd_mults_bits] {
        id.update_u64_le(multipliers.len() as u64);
        for &bits in multipliers {
            id.update_u32_le(bits);
        }
    }
    id.update_u64_le(state.params.len() as u64);
    for param in &state.params {
        id.update_len_prefixed(param.name.as_bytes());
        id.update_len_prefixed(param.dtype.as_bytes());
        let saved_dtype = param.saved_storage_dtype.as_deref().unwrap_or("");
        id.update_len_prefixed(saved_dtype.as_bytes());
        id.update_u64_le(param.shape.len() as u64);
        for &dim in &param.shape {
            id.update_u64_le(dim as u64);
        }
    }
    state.checkpoint_id = if tampered { "a".repeat(64) } else { id.finalize_hex() };
    fs::write(dir.join(TRAINER_STATE_FILE), state.to_json()).unwrap();
}

pub(super) fn run_contract() {
    let work = TmpPath::dir("train-s2-cli-contract", "root");
    let out_dir = work.join("out");
    let data_file = work.join("data.jsonl");
    let init_dir = work.join("init_ad");
    let resume_dir = work.join("resume_ckpt");
    let tampered_resume_dir = work.join("tampered_resume_ckpt");
    let merged_dir = work.join("merged");
    let ref_cache = work.join("ref_cache.safetensors");
    let yield_file = work.join("yield.flag");
    let yield_empty_dir = work.join("yield_dir");
    let existing_trace = work.join("existing_trace.json");
    let telem_dir = work.join("telem_as_dir");
    let telem_a = work.join("telem_a.jsonl");
    let telem_hard = work.join("trace_hard.json");
    let telem_sym = work.join("trace_sym.json");
    let good_telem = work.join("good_telem.jsonl");
    let good_trace = work.join("good_trace.json");

    // External symlink targets & hardlinks for actual model, indexed shard, split GGUF,
    // init-adapter, and resume-checkpoint files.
    let snapshot_dir = work.join("snapshot");
    let ext_model = work.join("ext_model.safetensors");
    let hard_model = work.join("hard_model.safetensors");
    let idx_snapshot = work.join("indexed_snapshot");
    let ext_idx_s1 = work.join("ext_idx_s1.safetensors");
    let ext_idx_s2 = work.join("ext_idx_s2.safetensors");
    let hard_idx_s2 = work.join("hard_idx_s2.safetensors");
    let gguf_dir = work.join("split_gguf");
    let gguf_s1 = gguf_dir.join("model-00001-of-00002.gguf");
    let gguf_s2_link = gguf_dir.join("model-00002-of-00002.gguf");
    let ext_gguf_s2 = work.join("ext_gguf_s2.gguf");
    let hard_gguf_s2 = work.join("hard_gguf_s2.gguf");
    let ext_adapter = work.join("ext_adapter.safetensors");
    let hard_adapter = work.join("hard_adapter.safetensors");
    let ext_opt = work.join("ext_opt.safetensors");
    let hard_opt = work.join("hard_opt.safetensors");

    // Canonical periodic step resume `<old-out>/checkpoints/step-000001` parent fallback sentinels
    let parent_out = work.join("parent_out");
    let parent_step = parent_out.join("checkpoints/step-000001");
    let parent_ref = parent_out.join("ref_nlls_0123456789abcdef.safetensors");
    let hard_parent_ref = work.join("hard_parent_ref.safetensors");
    let parent_loop_ref = parent_out.join("loop_depth_ref.json");
    let hard_parent_loop_ref = work.join("hard_parent_loop_ref.json");
    let parent_loop_hist = parent_out.join("loop_depth_history.jsonl");
    let hard_parent_loop_hist = work.join("hard_parent_loop_hist.jsonl");
    let parent_unrelated = parent_out.join("unrelated.jsonl");

    // Incomplete-discovery fixtures: > 64 MiB index naming non-`model*` shard, > 64 MiB split
    // GGUF primary header + normal-size control, > 1024 split GGUF, and > 256 checkpoint-dir scan.
    let big_idx_snap = work.join("big_idx_snap");
    let big_part = big_idx_snap.join("part.safetensors");
    let hard_big_part = work.join("hard_big_part.safetensors");
    let big_hdr_gguf_dir = work.join("big_hdr_gguf");
    let big_hdr_g1 = big_hdr_gguf_dir.join("hdr-00001-of-00002.gguf");
    let big_hdr_g2 = big_hdr_gguf_dir.join("hdr-00002-of-00002.gguf");
    let norm_hdr_gguf_dir = work.join("norm_hdr_gguf");
    let norm_hdr_g1 = norm_hdr_gguf_dir.join("hdr-00001-of-00002.gguf");
    let norm_hdr_g2 = norm_hdr_gguf_dir.join("hdr-00002-of-00002.gguf");
    let hard_big_hdr_g2 = work.join("hard_big_hdr_g2.gguf");
    let overcap_gguf_dir = work.join("overcap_gguf");
    let overcap_g1 = overcap_gguf_dir.join("big-00001-of-01025.gguf");
    let overcap_g1025 = overcap_gguf_dir.join("big-01025-of-01025.gguf");
    let hard_overcap_g = work.join("hard_overcap_g1025.gguf");
    let crowded_out = work.join("crowded_ckpts_out");
    let crowded_ckpt_file = crowded_out.join("checkpoints/step-000257/adapter_model.safetensors");
    let hard_cap_ckpt = work.join("hard_cap_ckpt.safetensors");

    fs::create_dir_all(&out_dir).unwrap();
    fs::create_dir_all(&init_dir).unwrap();
    fs::create_dir_all(&merged_dir).unwrap();
    fs::create_dir_all(&yield_empty_dir).unwrap();
    fs::create_dir_all(&telem_dir).unwrap();
    fs::create_dir_all(&snapshot_dir).unwrap();
    fs::create_dir_all(&idx_snapshot).unwrap();
    fs::create_dir_all(&gguf_dir).unwrap();
    fs::write(&data_file, "{}\n").unwrap();
    fs::write(&ref_cache, b"stub").unwrap();
    fs::write(&existing_trace, b"{}\n").unwrap();
    fs::write(&telem_a, b"").unwrap();
    fs::hard_link(&telem_a, &telem_hard).unwrap();
    symlink(&telem_a, &telem_sym).unwrap();
    write_synth_resume_state(&resume_dir, 4, 6, false);
    write_synth_resume_state(&tampered_resume_dir, 4, 6, true);

    fs::write(&ext_model, b"SENTINEL_MODEL_SHARD").unwrap();
    fs::hard_link(&ext_model, &hard_model).unwrap();
    symlink(&ext_model, snapshot_dir.join("model.safetensors")).unwrap();
    fs::write(snapshot_dir.join("tokenizer.json"), b"{}").unwrap();

    fs::write(&ext_idx_s1, b"SENTINEL_IDX_S1").unwrap();
    fs::write(&ext_idx_s2, b"SENTINEL_IDX_S2").unwrap();
    fs::hard_link(&ext_idx_s2, &hard_idx_s2).unwrap();
    symlink(&ext_idx_s1, idx_snapshot.join("shard-a.safetensors")).unwrap();
    symlink(&ext_idx_s2, idx_snapshot.join("shard-b.safetensors")).unwrap();
    fs::write(
        idx_snapshot.join("model.safetensors.index.json"),
        r#"{"weight_map":{"x":"shard-a.safetensors","y":"shard-b.safetensors"}}"#,
    )
    .unwrap();

    fs::write(&gguf_s1, minimal_split_gguf_header(2)).unwrap();
    fs::write(&ext_gguf_s2, b"SENTINEL_GGUF_S2").unwrap();
    fs::hard_link(&ext_gguf_s2, &hard_gguf_s2).unwrap();
    symlink(&ext_gguf_s2, &gguf_s2_link).unwrap();

    fs::write(&ext_adapter, b"SENTINEL_ADAPTER").unwrap();
    fs::hard_link(&ext_adapter, &hard_adapter).unwrap();
    symlink(&ext_adapter, init_dir.join("adapter_model.safetensors")).unwrap();

    fs::write(&ext_opt, b"SENTINEL_OPTIMIZER").unwrap();
    fs::hard_link(&ext_opt, &hard_opt).unwrap();
    symlink(&ext_opt, resume_dir.join("optimizer_state.safetensors")).unwrap();

    write_synth_resume_state(&parent_step, 2, 6, false);
    fs::write(&parent_ref, b"SENTINEL_PARENT_REF").unwrap();
    fs::hard_link(&parent_ref, &hard_parent_ref).unwrap();
    fs::write(&parent_loop_ref, b"SENTINEL_PARENT_LOOP_REF").unwrap();
    fs::hard_link(&parent_loop_ref, &hard_parent_loop_ref).unwrap();
    fs::write(&parent_loop_hist, b"SENTINEL_PARENT_LOOP_HIST").unwrap();
    fs::hard_link(&parent_loop_hist, &hard_parent_loop_hist).unwrap();

    fs::create_dir_all(&big_idx_snap).unwrap();
    fs::write(&big_part, b"SENTINEL_BIG_PART").unwrap();
    fs::hard_link(&big_part, &hard_big_part).unwrap();
    {
        let mut idx_f = fs::File::create(big_idx_snap.join("model.safetensors.index.json")).unwrap();
        let pad = vec![b' '; 1024 * 1024];
        idx_f.write_all(br#"{"weight_map":{"w":"part.safetensors"}"#).unwrap();
        for _ in 0..64 {
            idx_f.write_all(&pad).unwrap();
        }
        idx_f.write_all(b"}\n").unwrap();
    }
    fs::create_dir_all(&big_hdr_gguf_dir).unwrap();
    fs::create_dir_all(&norm_hdr_gguf_dir).unwrap();
    write_padded_split_gguf_header(&big_hdr_g1, 2, 65);
    fs::write(&big_hdr_g2, b"SENTINEL_BIG_HDR_S2").unwrap();
    fs::hard_link(&big_hdr_g2, &hard_big_hdr_g2).unwrap();
    fs::write(&norm_hdr_g1, minimal_split_gguf_header(2)).unwrap();
    fs::hard_link(&big_hdr_g2, &norm_hdr_g2).unwrap();

    fs::create_dir_all(&overcap_gguf_dir).unwrap();
    fs::write(&overcap_g1, minimal_split_gguf_header(1025)).unwrap();
    fs::write(&overcap_g1025, b"SENTINEL_OVERCAP_GGUF").unwrap();
    fs::hard_link(&overcap_g1025, &hard_overcap_g).unwrap();
    for i in 1..=257 {
        fs::create_dir_all(crowded_out.join(format!("checkpoints/step-{i:06}"))).unwrap();
    }
    fs::write(&crowded_ckpt_file, b"SENTINEL_CAP_EXISTING").unwrap();
    fs::hard_link(&crowded_ckpt_file, &hard_cap_ckpt).unwrap();

    let out_s = out_dir.to_str().unwrap();
    let data_s = data_file.to_str().unwrap();
    let init_s = init_dir.to_str().unwrap();
    let res_s = resume_dir.to_str().unwrap();
    let tampered_res_s = tampered_resume_dir.to_str().unwrap();
    let merged_s = merged_dir.to_str().unwrap();
    let ref_s = ref_cache.to_str().unwrap();
    let yf_s = yield_file.to_str().unwrap();
    let yd_s = yield_empty_dir.to_str().unwrap();
    let inside_yd = yield_empty_dir.join("diag.jsonl");
    let inside_yd_s = inside_yd.to_str().unwrap();
    let inside_ckpt = out_dir.join("checkpoints/step-000001/t.jsonl");
    let inside_ckpt_s = inside_ckpt.to_str().unwrap();
    let ex_tr_s = existing_trace.to_str().unwrap();
    let telem_dir_s = telem_dir.to_str().unwrap();
    let telem_a_s = telem_a.to_str().unwrap();
    let telem_hard_s = telem_hard.to_str().unwrap();
    let telem_sym_s = telem_sym.to_str().unwrap();
    let gt_s = good_telem.to_str().unwrap();
    let gtr_s = good_trace.to_str().unwrap();
    let snap_s = snapshot_dir.to_str().unwrap();
    let ext_model_s = ext_model.to_str().unwrap();
    let hard_model_s = hard_model.to_str().unwrap();
    let idx_snap_s = idx_snapshot.to_str().unwrap();
    let ext_idx_s2_s = ext_idx_s2.to_str().unwrap();
    let hard_idx_s2_s = hard_idx_s2.to_str().unwrap();
    let gguf_s1_s = gguf_s1.to_str().unwrap();
    let ext_gguf_s2_s = ext_gguf_s2.to_str().unwrap();
    let hard_gguf_s2_s = hard_gguf_s2.to_str().unwrap();
    let ext_adapter_s = ext_adapter.to_str().unwrap();
    let hard_adapter_s = hard_adapter.to_str().unwrap();
    let ext_opt_s = ext_opt.to_str().unwrap();
    let hard_opt_s = hard_opt.to_str().unwrap();
    let pstep_s = parent_step.to_str().unwrap();
    let pref_s = parent_ref.to_str().unwrap();
    let hpref_s = hard_parent_ref.to_str().unwrap();
    let plref_s = parent_loop_ref.to_str().unwrap();
    let hplref_s = hard_parent_loop_ref.to_str().unwrap();
    let plhist_s = parent_loop_hist.to_str().unwrap();
    let hplhist_s = hard_parent_loop_hist.to_str().unwrap();
    let punrel_s = parent_unrelated.to_str().unwrap();
    let big_idx_s = big_idx_snap.to_str().unwrap();
    let hbig_part_s = hard_big_part.to_str().unwrap();
    let big_hdr_g1_s = big_hdr_g1.to_str().unwrap();
    let norm_hdr_g1_s = norm_hdr_g1.to_str().unwrap();
    let hbig_hdr_g2_s = hard_big_hdr_g2.to_str().unwrap();
    let overcap_g1_s = overcap_g1.to_str().unwrap();
    let hovercap_g_s = hard_overcap_g.to_str().unwrap();
    let crowded_out_s = crowded_out.to_str().unwrap();
    let hcap_ckpt_s = hard_cap_ckpt.to_str().unwrap();
    let trailing_telem_s = format!("{}/nonexistent_telem/", work.display());
    let trailing_trace_s = format!("{}/nonexistent_trace/", work.display());

    let is_metal_host = cfg!(target_os = "macos");

    for cmd in ["lora-train", "dpo-train"] {
        let metal_only_msg = format!("{cmd}: --trace-kernels requires the Metal GPU backend");

        // 1. --help documents all 3 Slice T2 flags
        let (ok, help_out, help_err) = run_full(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {help_err}");
        for flag in ["--telemetry-jsonl", "--trace-kernels", "--trace-kernels-steps"] {
            assert!(help_out.contains(flag), "{cmd} --help missing {flag}");
        }

        // 2. Deferred --verify-recompute-norms must fail with exact unknown-flag diagnostic
        assert_exit2_exact(
            &[cmd, "--verify-recompute-norms", "--out", out_s, MISSING],
            &format!("{cmd}: unknown flag --verify-recompute-norms"),
        );

        // 3. Space vs equals parity, empty/missing values (incl. before --cpu/--preflight-only),
        //    and explicit `./--cpu` path preservation
        for args in [
            vec![cmd, "--telemetry-jsonl", "", "--out", out_s, MISSING],
            vec![cmd, "--telemetry-jsonl=", "--out", out_s, MISSING],
            vec![cmd, "--telemetry-jsonl", "   ", "--out", out_s, MISSING],
            vec![cmd, "--out", out_s, MISSING, "--telemetry-jsonl"],
            vec![cmd, "--out", out_s, MISSING, "--telemetry-jsonl", "--preflight-only"],
            vec![cmd, "--telemetry-jsonl", "--cpu", "--out", out_s, MISSING],
        ] {
            assert_exit2_exact(&args, &format!("{cmd}: --telemetry-jsonl requires a nonempty path"));
        }
        for args in [
            vec![cmd, "--trace-kernels", "", "--out", out_s, MISSING],
            vec![cmd, "--trace-kernels=", "--out", out_s, MISSING],
            vec![cmd, "--out", out_s, MISSING, "--trace-kernels"],
            vec![cmd, "--out", out_s, MISSING, "--trace-kernels", "--cpu"],
            vec![cmd, "--trace-kernels", "--preflight-only", "--out", out_s, MISSING],
        ] {
            assert_exit2_exact(&args, &format!("{cmd}: --trace-kernels requires a nonempty path"));
        }
        assert_exit2_exact(
            &[cmd, "--trace-kernels", gtr_s, "--trace-kernels-steps", "--cpu", "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"),
        );

        // Explicit `./--cpu` path is preserved (not treated as a flag), with zero writes.
        let dot_cpu_telem = run_code(&[cmd, "--telemetry-jsonl", "./--cpu", "--out", out_s, MISSING]);
        assert_ne!(
            dot_cpu_telem.0,
            Some(2),
            "{cmd}: explicit ./--cpu telemetry path should pass pre-load: {}",
            dot_cpu_telem.2
        );
        assert_exit2_exact(
            &[cmd, "--cpu", "--trace-kernels", "./--cpu", "--out", out_s, MISSING],
            &metal_only_msg,
        );
        if is_metal_host {
            let dot_cpu_trace = run_code(&[cmd, "--trace-kernels", "./--cpu", "--out", out_s, MISSING]);
            assert_ne!(
                dot_cpu_trace.0,
                Some(2),
                "{cmd}: explicit ./--cpu trace path should pass pre-load on Metal: {}",
                dot_cpu_trace.2
            );
        } else {
            assert_exit2_exact(
                &[cmd, "--trace-kernels", "./--cpu", "--out", out_s, MISSING],
                &metal_only_msg,
            );
        }
        assert!(!Path::new("./--cpu").exists(), "{cmd}: pre-load must not create ./--cpu");

        // Telemetry-only space vs equals passes pre-load on ALL platforms.
        let eq_telem = format!("--telemetry-jsonl={gt_s}");
        let sp_telem = run_code(&[cmd, "--telemetry-jsonl", gt_s, "--steps", "4", "--out", out_s, MISSING]);
        let eq_telem_res = run_code(&[cmd, &eq_telem, "--steps=4", "--out", out_s, MISSING]);
        assert_eq!(sp_telem, eq_telem_res, "{cmd}: telemetry space vs equals mismatch");
        assert_ne!(
            sp_telem.0,
            Some(2),
            "{cmd}: valid telemetry-only flags should pass pre-load: {}",
            sp_telem.2
        );
        assert!(!good_telem.exists(), "{cmd}: pre-load must not create telemetry file");

        // Trace space vs equals: passes pre-load on Metal; returns pinned exit-2 Metal refusal on non-Metal.
        let eq_trace = format!("--trace-kernels={gtr_s}");
        let eq_steps = "--trace-kernels-steps=1..=2";
        if is_metal_host {
            let sp = run_code(&[
                cmd, "--telemetry-jsonl", gt_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "1..=2",
                "--steps", "4", "--out", out_s, MISSING,
            ]);
            let eq = run_code(&[cmd, &eq_telem, &eq_trace, eq_steps, "--steps=4", "--out", out_s, MISSING]);
            assert_eq!(sp, eq, "{cmd}: space vs equals mismatch");
            assert_ne!(sp.0, Some(2), "{cmd}: valid flags should pass pre-load validation: {}", sp.2);
        } else {
            assert_exit2_exact(
                &[
                    cmd, "--telemetry-jsonl", gt_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "1..=2",
                    "--steps", "4", "--out", out_s, MISSING,
                ],
                &metal_only_msg,
            );
            assert_exit2_exact(
                &[cmd, &eq_telem, &eq_trace, eq_steps, "--steps=4", "--out", out_s, MISSING],
                &metal_only_msg,
            );
        }
        assert!(!good_telem.exists() && !good_trace.exists(), "{cmd}: pre-load must not create diag files");

        // 4. --preflight-only conflicts for all 3 flags (all platforms)
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--telemetry-jsonl", gt_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl cannot be combined with --preflight-only"),
        );
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--trace-kernels", gtr_s, MISSING],
            &format!("{cmd}: --trace-kernels cannot be combined with --preflight-only"),
        );
        assert_exit2_exact(
            &[cmd, "--preflight-only", "--trace-kernels-steps", "1", MISSING],
            &format!("{cmd}: --trace-kernels-steps cannot be combined with --preflight-only"),
        );

        // 5. --trace-kernels-steps without --trace-kernels, malformed bounds, and --cpu refusal (all platforms)
        assert_exit2_exact(
            &[cmd, "--trace-kernels-steps", "1", "--out", out_s, MISSING],
            &format!("{cmd}: --trace-kernels-steps requires --trace-kernels"),
        );
        for bad in ["", "0", "0..=2", "3..=2", "1..2", "+1", "-1", "abc"] {
            let eq_bad = format!("--trace-kernels-steps={bad}");
            assert_exit2_exact(
                &[cmd, "--trace-kernels", gtr_s, "--trace-kernels-steps", bad, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"),
            );
            assert_exit2_exact(
                &[cmd, "--trace-kernels", gtr_s, &eq_bad, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels-steps expects N or N..=M with 1 <= N <= M"),
            );
        }
        assert_exit2_exact(
            &[cmd, "--cpu", "--trace-kernels", gtr_s, "--out", out_s, MISSING],
            &metal_only_msg,
        );

        // 6. Step-range bounds against --steps, --max-steps-this-run, and --resume metadata (4/6),
        //    including supported resume window with matching --steps 6 + --max-steps-this-run 1.
        if is_metal_host {
            let range_msg = format!("{cmd}: --trace-kernels-steps must be within this invocation's optimizer steps");
            assert_exit2_exact(
                &[cmd, "--steps", "3", "--trace-kernels", gtr_s, "--trace-kernels-steps", "4", "--out", out_s, MISSING],
                &range_msg,
            );
            assert_exit2_exact(
                &[cmd, "--steps", "6", "--max-steps-this-run", "2", "--trace-kernels", gtr_s, "--trace-kernels-steps", "2..=3", "--out", out_s, MISSING],
                &range_msg,
            );
            for out_of_win in ["4", "1..=5", "5..=7"] {
                assert_exit2_exact(
                    &[cmd, "--resume", res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", out_of_win, "--out", out_s, MISSING],
                    &range_msg,
                );
            }
            // An invalid trace window takes precedence over checkpoint binding.
            assert_exit2_exact(
                &[cmd, "--resume", tampered_res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "4", "--out", out_s, MISSING],
                &range_msg,
            );
            assert_exit2_contains(
                &[cmd, "--resume", tampered_res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "5", "--out", out_s, MISSING],
                &format!("{cmd}: trainer_state.json: checkpoint_id mismatch ("),
            );
            let in_win = run_code(&[
                cmd, "--resume", res_s, "--trace-kernels", gtr_s, "--trace-kernels-steps", "5..=6", "--out", out_s, MISSING,
            ]);
            assert_ne!(in_win.0, Some(2), "{cmd}: in-window 5..=6 should pass pre-load: {}", in_win.2);

            // Supported resume window with matching --steps 6 + --max-steps-this-run 1 => window 5..=5
            for out_of_slice in ["4", "6", "5..=6"] {
                assert_exit2_exact(
                    &[
                        cmd, "--resume", res_s, "--steps", "6", "--max-steps-this-run", "1",
                        "--trace-kernels", gtr_s, "--trace-kernels-steps", out_of_slice, "--out", out_s, MISSING,
                    ],
                    &range_msg,
                );
            }
            let in_slice = run_code(&[
                cmd, "--resume", res_s, "--steps", "6", "--max-steps-this-run", "1",
                "--trace-kernels", gtr_s, "--trace-kernels-steps", "5", "--out", out_s, MISSING,
            ]);
            assert_ne!(in_slice.0, Some(2), "{cmd}: in-slice step 5 should pass pre-load: {}", in_slice.2);
            assert!(!good_trace.exists(), "{cmd}: step-window checks must not write trace file");
        } else {
            assert_exit2_exact(
                &[
                    cmd, "--resume", res_s, "--steps", "6", "--max-steps-this-run", "1",
                    "--trace-kernels", gtr_s, "--trace-kernels-steps", "5", "--out", out_s, MISSING,
                ],
                &metal_only_msg,
            );
            assert!(!good_trace.exists());
        }

        // 7. Distinct-path checks (identical, hardlink, symlink)
        if is_metal_host {
            let distinct_msg = format!("{cmd}: telemetry and kernel trace paths must be distinct");
            assert_exit2_exact(
                &[cmd, "--telemetry-jsonl", gt_s, "--trace-kernels", gt_s, "--out", out_s, MISSING],
                &distinct_msg,
            );
            assert_exit2_exact(
                &[cmd, "--telemetry-jsonl", telem_a_s, "--trace-kernels", telem_hard_s, "--out", out_s, MISSING],
                &distinct_msg,
            );
            assert_exit2_exact(
                &[cmd, "--telemetry-jsonl", telem_a_s, "--trace-kernels", telem_sym_s, "--out", out_s, MISSING],
                &distinct_msg,
            );
        }

        // 8. Input/output/yield overlap checks (incl. external symlink targets & hardlinks of
        //    actual model shards, split GGUF siblings, init-adapter weights, and resume checkpoints)
        let diag_flags: &[&str] = if is_metal_host {
            &["--telemetry-jsonl", "--trace-kernels"]
        } else {
            &["--telemetry-jsonl"]
        };
        for &diag_flag in diag_flags {
            let expected = format!("{cmd}: {diag_flag} path overlaps a training input or output");
            assert_exit2_exact(&[cmd, diag_flag, MISSING, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, data_s, "--data", data_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, res_s, "--resume", res_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(
                &[cmd, diag_flag, tampered_res_s, "--resume", tampered_res_s, "--out", out_s, MISSING],
                &expected,
            );
            assert_exit2_exact(&[cmd, diag_flag, out_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, inside_ckpt_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, merged_s, "--save-merged", merged_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, yf_s, "--yield-on-file", yf_s, "--out", out_s, MISSING], &expected);
            assert_exit2_exact(&[cmd, diag_flag, inside_yd_s, "--yield-on-file", yd_s, "--out", out_s, MISSING], &expected);

            // External symlink targets & hardlinks of actual files inside reserved dirs / split GGUFs
            assert_exit2_exact(&[cmd, diag_flag, ext_model_s, "--out", out_s, snap_s], &expected);
            assert_exit2_exact(&[cmd, diag_flag, hard_model_s, "--out", out_s, snap_s], &expected);
            assert_exit2_exact(&[cmd, diag_flag, ext_idx_s2_s, "--out", out_s, idx_snap_s], &expected);
            assert_exit2_exact(&[cmd, diag_flag, hard_idx_s2_s, "--out", out_s, idx_snap_s], &expected);
            assert_exit2_exact(&[cmd, diag_flag, ext_gguf_s2_s, "--out", out_s, gguf_s1_s], &expected);
            assert_exit2_exact(&[cmd, diag_flag, hard_gguf_s2_s, "--out", out_s, gguf_s1_s], &expected);
            for target in [init_s, ext_adapter_s, hard_adapter_s] {
                let mut args = vec![cmd, diag_flag, target, "--init-adapter", init_s];
                args.extend((cmd == "dpo-train").then_some("--allow-base-ref"));
                args.extend(["--out", out_s, MISSING]);
                assert_exit2_exact(&args, &expected);
            }
            assert_exit2_exact(
                &[cmd, diag_flag, ext_opt_s, "--resume", res_s, "--out", out_s, MISSING],
                &expected,
            );
            assert_exit2_exact(
                &[cmd, diag_flag, hard_opt_s, "--resume", res_s, "--out", out_s, MISSING],
                &expected,
            );
            if cmd == "dpo-train" {
                assert_exit2_exact(
                    &[cmd, diag_flag, ref_s, "--cache-ref-logprobs", ref_s, "--out", out_s, MISSING],
                    &expected,
                );
                // Canonical periodic step resume into different `--out`: parent auto ref cache
                for target in [pref_s, hpref_s] {
                    assert_exit2_exact(
                        &[cmd, diag_flag, target, "--resume", pstep_s, "--out", out_s, MISSING],
                        &expected,
                    );
                }
            } else {
                // Canonical periodic step resume into different `--out`: parent loop-depth baseline/history
                for target in [plref_s, hplref_s, plhist_s, hplhist_s] {
                    assert_exit2_exact(
                        &[cmd, diag_flag, target, "--resume", pstep_s, "--out", out_s, MISSING],
                        &expected,
                    );
                }
            }

            // Incomplete discovery (> 64 MiB index naming non-model shard, > 1024 split GGUF,
            // and > 256 checkpoints scan cap) fails closed on true external hardlink aliases.
            let incomplete_prefix = format!("{cmd}: {diag_flag} cannot verify disjointness from training inputs");
            assert_exit2_contains(
                &[cmd, diag_flag, hbig_part_s, "--out", out_s, big_idx_s],
                &incomplete_prefix,
            );
            assert_exit2_contains(
                &[cmd, diag_flag, hovercap_g_s, "--out", out_s, overcap_g1_s],
                &incomplete_prefix,
            );
            let (ckpt_code, _, ckpt_err) = run_code(&[cmd, diag_flag, hcap_ckpt_s, "--out", crowded_out_s, MISSING]);
            assert_eq!(ckpt_code, Some(2), "{cmd}: crowded ckpt hardlink must exit 2: {ckpt_err}");
            assert!(
                ckpt_err.contains(&incomplete_prefix) || ckpt_err == format!("{expected}\n"),
                "{cmd}: unexpected crowded ckpt diagnostic: {ckpt_err:?}"
            );
        }
        // Valid > 64 MiB primary split GGUF header fails closed on external shard-2 hardlink
        // under `--cpu --telemetry-jsonl`, while normal-size header returns exact overlap.
        assert_exit2_contains(
            &[cmd, "--cpu", "--telemetry-jsonl", hbig_hdr_g2_s, "--out", out_s, big_hdr_g1_s],
            &format!("{cmd}: --telemetry-jsonl cannot verify disjointness from training inputs"),
        );
        assert_exit2_exact(
            &[cmd, "--cpu", "--telemetry-jsonl", hbig_hdr_g2_s, "--out", out_s, norm_hdr_g1_s],
            &format!("{cmd}: --telemetry-jsonl path overlaps a training input or output"),
        );
        // Unrelated sibling inside `<old-out>` is NOT falsely reserved on canonical-step resume.
        let unrel_res = run_code(&[cmd, "--telemetry-jsonl", punrel_s, "--resume", pstep_s, "--out", out_s, MISSING]);
        assert_ne!(
            unrel_res.0,
            Some(2),
            "{cmd}: unrelated sibling in parent root must not fail pre-load: {}",
            unrel_res.2
        );
        assert!(!parent_unrelated.exists(), "{cmd}: unrelated sibling must not be created pre-load");
        assert!(!yield_file.exists(), "{cmd}: yield file sentinel must not be created");
        assert!(fs::read_dir(&yield_empty_dir).unwrap().next().is_none(), "{cmd}: empty yield dir must stay empty");
        assert_eq!(fs::read(&ext_model).unwrap(), b"SENTINEL_MODEL_SHARD");
        assert_eq!(fs::read(&ext_idx_s2).unwrap(), b"SENTINEL_IDX_S2");
        assert_eq!(fs::read(&ext_gguf_s2).unwrap(), b"SENTINEL_GGUF_S2");
        assert_eq!(fs::read(&ext_adapter).unwrap(), b"SENTINEL_ADAPTER");
        assert_eq!(fs::read(&ext_opt).unwrap(), b"SENTINEL_OPTIMIZER");
        assert_eq!(fs::read(&parent_ref).unwrap(), b"SENTINEL_PARENT_REF");
        assert_eq!(fs::read(&parent_loop_ref).unwrap(), b"SENTINEL_PARENT_LOOP_REF");
        assert_eq!(fs::read(&parent_loop_hist).unwrap(), b"SENTINEL_PARENT_LOOP_HIST");
        assert_eq!(fs::read(&big_part).unwrap(), b"SENTINEL_BIG_PART");
        assert_eq!(fs::read(&big_hdr_g2).unwrap(), b"SENTINEL_BIG_HDR_S2");
        assert_eq!(fs::read(&overcap_g1025).unwrap(), b"SENTINEL_OVERCAP_GGUF");
        assert_eq!(fs::read(&crowded_ckpt_file).unwrap(), b"SENTINEL_CAP_EXISTING");

        // 9. Existing --trace-kernels target, non-regular --telemetry-jsonl targets, and trailing `/`
        if is_metal_host {
            assert_exit2_exact(
                &[cmd, "--trace-kernels", ex_tr_s, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels output already exists"),
            );
            assert_exit2_exact(
                &[cmd, "--trace-kernels", &trailing_trace_s, "--out", out_s, MISSING],
                &format!("{cmd}: --trace-kernels must be a regular file path"),
            );
        } else {
            assert_exit2_exact(
                &[cmd, "--trace-kernels", ex_tr_s, "--out", out_s, MISSING],
                &metal_only_msg,
            );
        }
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_dir_s, "--out", out_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl must be a regular file path"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", telem_sym_s, "--out", out_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl must be a regular file path"),
        );
        assert_exit2_exact(
            &[cmd, "--telemetry-jsonl", &trailing_telem_s, "--out", out_s, MISSING],
            &format!("{cmd}: --telemetry-jsonl must be a regular file path"),
        );
        assert!(!work.join("nonexistent_telem").exists(), "{cmd}: trailing slash must not create file");
        assert!(!work.join("nonexistent_trace").exists(), "{cmd}: trailing slash must not create file");
    }
}
