#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::budget::{ProbeBudget, ProbeLiveTelemetry};
use super::cli::detached_resume_need;
use super::headers::{hash_model_header_and_samples_sha256, inspect_train_header};
use super::profile::{TrainProfileV1, read_train_profile, write_train_profile_atomic};
use super::profile_key::TrainProfileKeyInputs;
use super::selection::{
    PhaseCFinalist, TrialStepObservation, run_phase_c_trials,
};
use super::{TrainAutotuneRequest, resolve_or_calibrate_train_plan_with_refresh};
use crate::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair};
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::lora::checkpoint::{SavedTrainPlan, TrainerState};
use crate::lora::{
    DpoMemoryMode, LoraAdapter, LoraConfig, ScheduleTrainShape, TrainingMemorySpec,
    estimate_memory_for_schedule,
};
use crate::nn::{Config, LlamaModel, TrainingCheckpointSchedule, Weights};
use crate::preflight::{Facts, Level, Need};
use crate::{Array, Device, Dtype, Error, json, safetensors};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_tmp_dir(tag: &str) -> PathBuf {
    let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "rmx-train-probe-adm-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn mib(n: u64) -> u64 {
    n << 20
}

fn gib(n: u64) -> u64 {
    n << 30
}

fn facts_with_wired(wired_bytes: u64) -> Facts {
    Facts {
        gpu: "Apple M3 Ultra".into(),
        recommended_working_set: wired_bytes,
        physical_memory: Some(wired_bytes.saturating_mul(2)),
        wired_limit_mb: Some(wired_bytes >> 20),
        wired_limit_bytes: Some(wired_bytes),
        reclaimable_bytes: Some(wired_bytes.saturating_mul(2)),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    }
}

fn tiny_qwen3_model(layers: usize, with_lm_head: bool) -> LlamaModel {
    let dev = Device::Cpu;
    let (v, d, inter) = (32usize, 16usize, 32usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":8,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrays.insert(
            name,
            Array::from_slice(&vec![val; n], shape, dev)
                .unwrap()
                .try_astype(Dtype::BF16)
                .unwrap(),
        );
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.1);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.1);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[8], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[8], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap();
    let mut lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() };
    if with_lm_head {
        lcfg = lcfg.with_lm_head();
    }
    LoraAdapter::new(&m, lcfg).unwrap().install_into(&mut m).unwrap();
    m
}

fn base_key_inputs(dpo_seq_widths: Option<(usize, usize)>, max_seq_len: usize) -> TrainProfileKeyInputs {
    TrainProfileKeyInputs {
        rustymetal_git_sha: "abc1234".into(),
        trainer: "dpo-train".into(),
        loss_and_ref_policy: "Dpo:ref_cache=1".into(),
        gpu_device_signature: "M3U;80;84;24A".into(),
        model_arch_fingerprint: "v1:fam=qwen3:L=2".into(),
        model_header_sample_sha256: "a".repeat(64),
        wsp_patch_digest: None,
        offload_mode: "none".into(),
        map_weight_files: true,
        adapter_and_kernel_flags: "r=2".into(),
        max_seq_len,
        dpo_seq_widths,
        dynamic_ntk_cap: None,
        budget_bytes: gib(8),
        pinned_batch: None,
        accum: 1,
    }
}

fn write_tiny_f32_qwen3_gguf(path: &Path) {
    let (n_layers, d, im, h, hd, vocab) = (2usize, 16usize, 32usize, 2usize, 8usize, 32usize);
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3".into())),
        ("qwen3.block_count".into(), Value::U32(n_layers as u32)),
        ("qwen3.context_length".into(), Value::U32(128)),
        ("qwen3.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3.feed_forward_length".into(), Value::U32(im as u32)),
        ("qwen3.attention.head_count".into(), Value::U32(h as u32)),
        ("qwen3.attention.head_count_kv".into(), Value::U32(h as u32)),
        ("qwen3.attention.key_length".into(), Value::U32(hd as u32)),
        ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("qwen3.rope.freq_base".into(), Value::F32(10_000.0)),
        ("qwen3.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
        ("tokenizer.ggml.pre".into(), Value::String("qwen2".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        let mut bytes = Vec::with_capacity(n * 4);
        for _ in 0..n {
            bytes.extend_from_slice(&val.to_le_bytes());
        }
        entries.push((TensorSpec { name, ty: GgmlType::F32, dims }, bytes));
    };
    add("token_embd.weight".into(), vec![d, vocab], 0.1);
    add("output_norm.weight".into(), vec![d], 1.0);
    add("output.weight".into(), vec![d, vocab], 0.1);
    for i in 0..n_layers {
        let p = |s: &str| format!("blk.{i}.{s}");
        add(p("attn_norm.weight"), vec![d], 1.0);
        add(p("attn_q.weight"), vec![d, d], 0.1);
        add(p("attn_k.weight"), vec![d, d], 0.1);
        add(p("attn_v.weight"), vec![d, d], 0.1);
        add(p("attn_output.weight"), vec![d, d], 0.1);
        add(p("attn_q_norm.weight"), vec![hd], 1.0);
        add(p("attn_k_norm.weight"), vec![hd], 1.0);
        add(p("ffn_norm.weight"), vec![d], 1.0);
        add(p("ffn_gate.weight"), vec![d, im], 0.1);
        add(p("ffn_up.weight"), vec![d, im], 0.1);
        add(p("ffn_down.weight"), vec![im, d], 0.1);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

fn write_gemma4_gguf_array_meta(path: &Path) {
    // 4 layers, scalar SWA period 3 -> swa_pattern_from_period(4, 3) = [true, true, false, true]
    // Array-encoded feed_forward_length, uniform array expert_feed_forward_length, U64 head_count_kv.
    let (n_layers, d, im, eff, h, hd_glo, hd_swa, swa_w, vocab) =
        (4usize, 16usize, 24usize, 12usize, 2usize, 16usize, 8usize, 4usize, 32usize);
    let is_swa = reference::muse::swa_pattern_from_period(n_layers, 3);
    assert_eq!(is_swa, vec![true, true, false, true]);
    let hkv_per_layer: Vec<u64> = vec![2, 2, 1, 2];
    let ffn_per_layer: Vec<u64> = vec![im as u64; n_layers];
    let eff_per_layer: Vec<u64> = vec![eff as u64; n_layers];
    let tok_strs: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    let tok_types: Vec<i32> = vec![1; vocab];
    let md = vec![
        ("general.architecture".into(), Value::String("gemma4".into())),
        ("gemma4.block_count".into(), Value::U32(n_layers as u32)),
        ("gemma4.context_length".into(), Value::U32(128)),
        ("gemma4.embedding_length".into(), Value::U32(d as u32)),
        ("gemma4.feed_forward_length".into(), Value::Array(ArrayValue::U64(ffn_per_layer))),
        ("gemma4.attention.head_count".into(), Value::U32(h as u32)),
        ("gemma4.attention.head_count_kv".into(), Value::Array(ArrayValue::U64(hkv_per_layer.clone()))),
        ("gemma4.attention.key_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.value_length".into(), Value::U32(hd_glo as u32)),
        ("gemma4.attention.key_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.attention.value_length_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.dimension_count".into(), Value::U32(hd_glo as u32)),
        ("gemma4.rope.dimension_count_swa".into(), Value::U32(hd_swa as u32)),
        ("gemma4.rope.freq_base".into(), Value::F32(1_000_000.0)),
        ("gemma4.rope.freq_base_swa".into(), Value::F32(10_000.0)),
        ("gemma4.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("gemma4.attention.sliding_window".into(), Value::U32(swa_w as u32)),
        ("gemma4.attention.sliding_window_pattern".into(), Value::U32(3)),
        ("gemma4.expert_count".into(), Value::U32(4)),
        ("gemma4.expert_used_count".into(), Value::U32(2)),
        ("gemma4.expert_feed_forward_length".into(), Value::Array(ArrayValue::U64(eff_per_layer))),
        ("gemma4.vocab_size".into(), Value::U32(vocab as u32)),
        ("tokenizer.ggml.model".into(), Value::String("gemma4".into())),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(tok_strs))),
        ("tokenizer.ggml.token_type".into(), Value::Array(ArrayValue::I32(tok_types))),
        ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
    ];
    let mut entries: Vec<(TensorSpec, Vec<u8>)> = Vec::new();
    let mut add = |name: String, ty: GgmlType, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        let bytes = match ty {
            GgmlType::F32 => val.to_le_bytes().repeat(n),
            GgmlType::BF16 => reference::fp::f32_to_bf16(val).to_le_bytes().repeat(n),
            _ => unreachable!(),
        };
        entries.push((TensorSpec { name, ty, dims }, bytes));
    };
    add("token_embd.weight".into(), GgmlType::BF16, vec![d, vocab], 0.1);
    add("output_norm.weight".into(), GgmlType::F32, vec![d], 1.0);
    add("rope_freqs.weight".into(), GgmlType::F32, vec![hd_glo / 2], 1.0);
    for (i, &swa) in is_swa.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let hd = if swa { hd_swa } else { hd_glo };
        let hkv = hkv_per_layer[i] as usize;
        add(p("attn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("attn_q.weight"), GgmlType::BF16, vec![d, h * hd], 0.1);
        add(p("attn_k.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.1);
        if swa {
            add(p("attn_v.weight"), GgmlType::BF16, vec![d, hkv * hd], 0.1);
        }
        add(p("attn_output.weight"), GgmlType::BF16, vec![h * hd, d], 0.1);
        add(p("attn_q_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(p("attn_k_norm.weight"), GgmlType::F32, vec![hd], 1.0);
        add(p("post_attention_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate.weight"), GgmlType::BF16, vec![d, im], 0.1);
        add(p("ffn_up.weight"), GgmlType::BF16, vec![d, im], 0.1);
        add(p("ffn_down.weight"), GgmlType::BF16, vec![im, d], 0.1);
        add(p("post_ffw_norm.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_inp.weight"), GgmlType::F32, vec![d, 4], 0.1);
        add(p("ffn_gate_inp.scale"), GgmlType::F32, vec![d], 1.0);
        add(p("ffn_gate_up_exps.weight"), GgmlType::BF16, vec![d, 2 * eff, 4], 0.1);
        add(p("ffn_down_exps.weight"), GgmlType::BF16, vec![eff, d, 4], 0.1);
        add(p("pre_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("post_ffw_norm_1.weight"), GgmlType::F32, vec![d], 1.0);
        add(p("post_ffw_norm_2.weight"), GgmlType::F32, vec![d], 1.0);
    }
    let specs: Vec<TensorSpec> = entries.iter().map(|(s, _)| s.clone()).collect();
    let f = std::fs::File::create(path).unwrap();
    let mut w = GgufWriter::new(f, &md, specs).unwrap();
    for (_, b) in &entries {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

#[test]
fn headers_symlink_and_gemma4_topology_parity() {
    let root = fresh_tmp_dir("hdrs");

    // 1. F32 GGUF detached header == loaded TrainingMemorySpec (activation_dtype_bytes == 4!).
    let f32_gguf = root.join("qwen3_f32.gguf");
    write_tiny_f32_qwen3_gguf(&f32_gguf);
    let topo_f32 = inspect_train_header(&f32_gguf, false).unwrap();
    assert!(topo_f32.selective_supported);
    let spec_f32 = topo_f32.memory_spec.as_ref().unwrap();
    assert_eq!(spec_f32.activation_dtype_bytes, 4);
    let loaded_f32 = crate::gguf::Gguf::open(&f32_gguf, Device::Cpu).unwrap().load_model().unwrap();
    assert_eq!(*spec_f32, TrainingMemorySpec::from_model(&loaded_f32).unwrap());

    // 2. GGUF Gemma 4 with scalar SWA period 3 + array FFN / uniform expert FFN / U64 head_count_kv
    //    matches loaded model's TrainingMemorySpec bit-for-bit!
    let g4_gguf = root.join("gemma4_arr.gguf");
    write_gemma4_gguf_array_meta(&g4_gguf);
    let topo_g4 = inspect_train_header(&g4_gguf, false).unwrap();
    assert!(topo_g4.selective_supported);
    let spec_g4 = topo_g4.memory_spec.as_ref().unwrap();
    let loaded_g4 = crate::gguf::Gguf::open(&g4_gguf, Device::Cpu).unwrap().load_model().unwrap();
    let loaded_g4_spec = TrainingMemorySpec::from_model(&loaded_g4).unwrap();
    assert_eq!(*spec_g4, loaded_g4_spec);

    // Cross-check detached_resume_need activation_bytes == loaded estimate_memory_for_schedule!
    let lcfg = LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::default() };
    let sched = TrainingCheckpointSchedule::Mask(vec![false, false, true, false]);
    let loaded_est = estimate_memory_for_schedule(
        &loaded_g4,
        &lcfg,
        &sched,
        ScheduleTrainShape { seq_len: 32, batch: 2, dpo: DpoMemoryMode::None },
    )
    .unwrap();
    let dummy_state = TrainerState {
        checkpoint_id: "0".repeat(64), base_model_sha256: "0".repeat(64),
        tokenizer_sha256: "0".repeat(64), model_arch_fingerprint: "v1".into(), peft_type: "LORA".into(),
        peft_experts: false, seed: 0, dropout_bits: 0, completed_steps: 0, dropout_step: 0,
        next_example_idx: 0, epoch: 0, dataset_len: 1, dataset_sha256: "0".repeat(64),
        uses_external_data: false, raw_mode: true, no_append_eos: false, batch: 2, accum: 1,
        optimizer_kind: "adamw".into(), save_reason: None,
        lr_schedule: crate::lora::checkpoint::LrScheduleState {
            kind: crate::optim::LrScheduleKind::Constant, max_lr_bits: 1e-3f32.to_bits(),
            min_lr_bits: 0, warmup_steps: 0, total_steps: 4,
        },
        adamw: crate::lora::checkpoint::AdamWState {
            b1_bits: 0.9f32.to_bits(), b2_bits: 0.999f32.to_bits(), eps_bits: 1e-8f32.to_bits(),
            weight_decay_bits: 0, loraplus_lr_ratio_bits: 1.0f32.to_bits(),
            lr_mults_bits: vec![], wd_mults_bits: vec![],
        },
        adapter_model_sha256: "0".repeat(64), adapter_config_sha256: "0".repeat(64),
        optimizer_state_sha256: "0".repeat(64), wsp_patch_digest: None,
        train_plan: Some(SavedTrainPlan::Mask { ckpt_mask: vec![false, false, true, false] }),
        params: vec![],
    };
    let det_need = detached_resume_need(&g4_gguf, false, &dummy_state, 0, false, false, (32, 32)).unwrap();
    assert_eq!(det_need.activation_bytes, loaded_est.activation_bytes + loaded_est.logit_bytes);

    // 3. HF Gemma 4 defaults: omitted global_head_dim -> 512, omitted sliding_window -> 512,
    //    and final layer forced Global even when layer_types is omitted (5 layers) or explicitly sliding!
    let hf_omit = root.join("hf_g4_omit");
    std::fs::create_dir_all(&hf_omit).unwrap();
    std::fs::write(
        hf_omit.join("config.json"),
        r#"{"model_type":"gemma4","text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":5,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64}}"#,
    )
    .unwrap();
    let topo_omit = inspect_train_header(&hf_omit, false).unwrap();
    let spec_omit = topo_omit.memory_spec.unwrap();
    assert_eq!(spec_omit.layers.len(), 5);
    assert!(spec_omit.layers[..4].iter().all(|l| l.is_swa && l.sliding_window == 512 && l.head_dim == 16));
    assert!(!spec_omit.layers[4].is_swa && spec_omit.layers[4].sliding_window == 0 && spec_omit.layers[4].head_dim == 512);

    let hf_forced = root.join("hf_g4_forced");
    std::fs::create_dir_all(&hf_forced).unwrap();
    std::fs::write(
        hf_forced.join("config.json"),
        r#"{"model_type":"gemma4","global_head_dim":64,"text_config":{"model_type":"gemma4_text","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":64,"vocab_size":64,"layer_types":["sliding_attention","sliding_attention"]}}"#,
    )
    .unwrap();
    let topo_forced = inspect_train_header(&hf_forced, false).unwrap();
    let spec_forced = topo_forced.memory_spec.unwrap();
    assert!(spec_forced.layers[0].is_swa && spec_forced.layers[0].sliding_window == 512);
    assert!(!spec_forced.layers[1].is_swa && spec_forced.layers[1].head_dim == 64);

    // 4. Symlinked GGUF & HF Hub SafeTensors blob shards hash identically to their target files!
    #[cfg(unix)]
    {
        let real_hash = hash_model_header_and_samples_sha256(&f32_gguf).unwrap();
        let sym_gguf = root.join("link_qwen3_f32.gguf");
        std::os::unix::fs::symlink(&f32_gguf, &sym_gguf).unwrap();
        assert_eq!(hash_model_header_and_samples_sha256(&sym_gguf).unwrap(), real_hash);

        let blobs = root.join("blobs");
        let snap = root.join("snapshots").join("rev1");
        let direct = root.join("direct_hf");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snap).unwrap();
        std::fs::create_dir_all(&direct).unwrap();
        let cfg = r#"{"model_type":"qwen3","hidden_size":16,"num_hidden_layers":1,"vocab_size":32}"#;
        let w = Array::from_slice(&[1.0f32; 16], &[4, 4], Device::Cpu).unwrap();
        let blob_shard = blobs.join("sha256_blob_01");
        safetensors::save(&blob_shard, &[("w", &w)], &[]).unwrap();
        std::fs::write(snap.join("config.json"), cfg).unwrap();
        std::os::unix::fs::symlink(&blob_shard, snap.join("model.safetensors")).unwrap();
        std::fs::write(direct.join("config.json"), cfg).unwrap();
        std::fs::copy(&blob_shard, direct.join("model.safetensors")).unwrap();
        assert_eq!(
            hash_model_header_and_samples_sha256(&snap).unwrap(),
            hash_model_header_and_samples_sha256(&direct).unwrap()
        );
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn phase_b_anchor_admission_and_phase_c_shrink() {
    let root = fresh_tmp_dir("phase_bc_adm");
    let cache_dir = root.join("profiles");
    let budget_bytes = mib(1000); // 94% = 940 MiB, 95% = 950 MiB
    let facts_big = facts_with_wired(gib(10));
    let base_snap = ProbeLiveTelemetry {
        alloc_live_bytes: mib(900),
        alloc_step_peak_bytes: mib(900),
        metal_allocated_bytes: mib(900),
        self_phys_footprint_bytes: Some(mib(900)),
        swap_used_bytes: Some(0),
    };

    // 1. Oversized 1st Phase B anchor (static 900 + transient 100 = 1000 > 940 MiB):
    //    0 step calls, Err(no plan), no profile file written.
    let mut m = tiny_qwen3_model(2, false);
    let step_calls = AtomicUsize::new(0);
    let req = TrainAutotuneRequest {
        cmd: "lora-train",
        recalibrate: true,
        explicit_mem_budget: Some(budget_bytes),
        pinned_batch: Some(1),
        max_data_width: 64,
        profile_dir: Some(cache_dir.clone()),
        key_inputs_base: base_key_inputs(None, 64),
        opt_state_to_materialize: &[],
    };
    let err = resolve_or_calibrate_train_plan_with_refresh(
        &mut m,
        req,
        || (facts_big.clone(), base_snap),
        || base_snap,
        |_| true,
        |_, _, _, _| {
            let transient = mib(100);
            Ok((Need { base_weight_bytes: mib(900), trainable_state_bytes: 0, activation_bytes: transient, pool_bytes: 0 }, transient))
        },
        |_, _, _| Ok(Level::Pass),
        |_, _, _, _| {
            step_calls.fetch_add(1, Ordering::Relaxed);
            Ok(64)
        },
    )
    .unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err}");
    assert_eq!(step_calls.load(Ordering::Relaxed), 0, "oversized 1st anchor must never dispatch");
    assert!(!cache_dir.exists(), "no profile may be written on oversized 1st anchor");

    // 2. Oversized 2nd Phase B anchor (anchor 1 N=2 has transient 40 MiB -> 940 == 94% exact admitted;
    //    anchor 2 N=1 has transient 41 MiB -> 941 > 94% refused):
    //    anchor 1 runs once, anchor 2 gets 0 calls, Err(no plan), no profile written.
    let step_calls2 = AtomicUsize::new(0);
    let req2 = TrainAutotuneRequest {
        cmd: "lora-train",
        recalibrate: true,
        explicit_mem_budget: Some(budget_bytes),
        pinned_batch: Some(1),
        max_data_width: 64,
        profile_dir: Some(cache_dir.clone()),
        key_inputs_base: base_key_inputs(None, 64),
        opt_state_to_materialize: &[],
    };
    let err2 = resolve_or_calibrate_train_plan_with_refresh(
        &mut m,
        req2,
        || (facts_big.clone(), base_snap),
        || ProbeLiveTelemetry { alloc_step_peak_bytes: mib(940), ..base_snap },
        |_| true,
        |_, _, _, mask| {
            let ck = mask.iter().filter(|&&b| b).count();
            let transient = if ck == 2 { mib(40) } else { mib(41) };
            Ok((Need { base_weight_bytes: mib(900), trainable_state_bytes: 0, activation_bytes: transient, pool_bytes: 0 }, transient))
        },
        |_, _, _| Ok(Level::Pass),
        |_, _, _, _| {
            step_calls2.fetch_add(1, Ordering::Relaxed);
            Ok(64)
        },
    )
    .unwrap_err();
    assert!(matches!(err2, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err2}");
    assert_eq!(step_calls2.load(Ordering::Relaxed), 1, "anchor 1 (exact 94%) admitted; anchor 2 (>94%) must never dispatch");
    assert!(!cache_dir.exists(), "no profile may be written on oversized 2nd anchor");

    // 3. Phase C headroom shrink BEFORE 1st finalist (predicted 900 MiB under initial 1000 MiB budget;
    //    live facts shrink to 800 MiB with idle 600 MiB -> 94% of 800 = 752 MiB < 900 MiB):
    //    0 calls for excluded candidate, returns Err(no plan).
    let idle_600 = ProbeLiveTelemetry {
        alloc_live_bytes: mib(600),
        alloc_step_peak_bytes: mib(600),
        metal_allocated_bytes: mib(600),
        self_phys_footprint_bytes: Some(mib(600)),
        swap_used_bytes: Some(0),
    };
    let mut b_shrink = ProbeBudget::initialize("lora-train", &facts_big, idle_600, Some(mib(1000))).unwrap();
    let cands_1 = vec![PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(900) }];
    // Wired limit such that 90% wired = 800 MiB -> wired = 889 MiB -> live budget = 800 MiB.
    let facts_800 = facts_with_wired(889 * mib(1));
    let c_calls = AtomicUsize::new(0);
    let err_c = run_phase_c_trials(
        "lora-train",
        2,
        &cands_1,
        &mut b_shrink,
        Some(mib(1000)),
        || (facts_800.clone(), idle_600),
        |_, _, _| {
            c_calls.fetch_add(1, Ordering::Relaxed);
            unreachable!("excluded finalist must not execute");
        },
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err_c, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err_c}");
    assert_eq!(c_calls.load(Ordering::Relaxed), 0);

    // 4. Exact 94% equality after shrink admitted (predicted 752 MiB on refreshed 800 MiB budget):
    let mut b_eq = ProbeBudget::initialize("lora-train", &facts_big, idle_600, Some(mib(1000))).unwrap();
    // Use exact 1000 MiB explicit budget with wired ceiling giving 800 MiB exact: 90% of 889 MiB = 800.1 -> use wired 1000 MiB * 0.90 = 900 MiB exact, 94% of 900 = 846 MiB exact!
    let facts_900 = facts_with_wired(mib(1000)); // 90% = 900 MiB exact; 94% of 900 = 846 MiB exact.
    let cands_eq = vec![PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(846) }];
    let eq_calls = AtomicUsize::new(0);
    let out_eq = run_phase_c_trials(
        "lora-train",
        2,
        &cands_eq,
        &mut b_eq,
        Some(mib(1000)),
        || (facts_900.clone(), idle_600),
        |_, _, _| {
            eq_calls.fetch_add(1, Ordering::Relaxed);
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(846), ..idle_600 },
            })
        },
        |_| {},
    )
    .unwrap();
    assert_eq!(eq_calls.load(Ordering::Relaxed), 3, "exact 94% equality finalist must run 1 warmup + 2 timed");
    assert_eq!(out_eq.winner.predicted_peak_bytes, mib(846));

    // 5. Shrink BEFORE 2nd finalist: (a) 1st winner still safe -> retained, 2nd gets 0 calls;
    //    (b) 1st winner now unsafe -> NOT retained, Err(no plan), 2nd gets 0 calls.
    let cands_2 = vec![
        PhaseCFinalist { batch: 1, ckpt_layers: 2, predicted_peak_bytes: mib(400) },
        PhaseCFinalist { batch: 2, ckpt_layers: 0, predicted_peak_bytes: mib(850) },
    ];
    let idle_200 = ProbeLiveTelemetry {
        alloc_live_bytes: mib(200),
        alloc_step_peak_bytes: mib(200),
        metal_allocated_bytes: mib(200),
        self_phys_footprint_bytes: Some(mib(200)),
        swap_used_bytes: Some(0),
    };
    let mut b_keep = ProbeBudget::initialize("lora-train", &facts_big, idle_200, Some(mib(1000))).unwrap();
    let refresh_idx = AtomicUsize::new(0);
    let b2_calls = AtomicUsize::new(0);
    let mut warns = Vec::new();
    let kept = run_phase_c_trials(
        "lora-train",
        2,
        &cands_2,
        &mut b_keep,
        Some(mib(1000)),
        || {
            let i = refresh_idx.fetch_add(1, Ordering::Relaxed);
            // Refresh 0: full 1000 MiB; Refresh 1: shrinks to 600 MiB (94%=564 >= 400, 95%=570 >= 420; 850 > 564).
            let f = if i == 0 { facts_big.clone() } else { facts_with_wired(mib(667)) };
            (f, idle_200)
        },
        |b, _, _| {
            if b == 2 {
                b2_calls.fetch_add(1, Ordering::Relaxed);
            }
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(420), ..idle_200 },
            })
        },
        |msg| warns.push(msg.to_string()),
    )
    .unwrap();
    assert_eq!(kept.winner.batch, 1);
    assert_eq!(b2_calls.load(Ordering::Relaxed), 0, "unsafe 2nd finalist must get 0 calls");
    assert_eq!(warns.len(), 1);

    // (b) Shrink to 400 MiB (94% = 376 MiB < 400, 95% = 380 MiB < 420): prior winner invalidated!
    let mut b_drop = ProbeBudget::initialize("lora-train", &facts_big, idle_200, Some(mib(1000))).unwrap();
    let refresh_idx2 = AtomicUsize::new(0);
    let b2_calls2 = AtomicUsize::new(0);
    let err_drop = run_phase_c_trials(
        "lora-train",
        2,
        &cands_2,
        &mut b_drop,
        Some(mib(1000)),
        || {
            let i = refresh_idx2.fetch_add(1, Ordering::Relaxed);
            let f = if i == 0 { facts_big.clone() } else { facts_with_wired(mib(445)) };
            (f, idle_200)
        },
        |b, _, _| {
            if b == 2 {
                b2_calls2.fetch_add(1, Ordering::Relaxed);
            }
            Ok(TrialStepObservation {
                elapsed_ms: 1.0,
                forward_rows: 64,
                telemetry: ProbeLiveTelemetry { alloc_step_peak_bytes: mib(420), ..idle_200 },
            })
        },
        |_| {},
    )
    .unwrap_err();
    assert!(matches!(err_drop, Error::InvalidArgument(ref s) if s.contains("found no plan within the memory budget")), "got: {err_drop}");
    assert_eq!(b2_calls2.load(Ordering::Relaxed), 0);

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dpo_profile_key_binds_both_ordered_widths() {
    let root = fresh_tmp_dir("dpo_widths");
    let cache_dir = root.join("profiles");

    let k_1024_32 = base_key_inputs(Some((1024, 32)), 1024).compute_hex();
    let k_32_1024 = base_key_inputs(Some((32, 1024)), 1024).compute_hex();
    let k_1024_1024 = base_key_inputs(Some((1024, 1024)), 1024).compute_hex();
    assert_ne!(k_1024_32, k_1024_1024);
    assert_ne!(k_1024_32, k_32_1024);
    assert_ne!(k_32_1024, k_1024_1024);

    // Writing a fixed-budget (1024, 32) profile cannot satisfy a (1024, 1024) lookup.
    let prof = TrainProfileV1 {
        profile_key: k_1024_32.clone(),
        num_layers: 2,
        batch: 2,
        ckpt_mask: vec![false, false],
        measured_static_bytes: mib(100),
        measured_step_peak_bytes: mib(400),
        forward_rows_per_ms: 50.0,
        calibrated_ms: 10,
    };
    write_train_profile_atomic(&cache_dir, &prof).unwrap();
    assert!(read_train_profile(&cache_dir, &k_1024_32).unwrap().is_some());
    assert!(
        read_train_profile(&cache_dir, &k_1024_1024).unwrap().is_none(),
        "(1024, 1024) must not reuse a (1024, 32) cached profile"
    );

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn profile_key_validation_and_trailing_slash_dir() {
    let root = fresh_tmp_dir("key_val");
    let cache_dir = root.join("never_created");
    let bad_keys = [
        "".to_string(),
        "abc".to_string(),
        "é".repeat(32),
        "🦀".repeat(16),
        "A".repeat(64),
        format!("../{}", "a".repeat(61)),
        format!("{}/x", "a".repeat(62)),
    ];
    for key in &bad_keys {
        assert!(read_train_profile(&cache_dir, key).is_err(), "read must reject bad key {key:?}");
        let prof = TrainProfileV1 {
            profile_key: key.clone(),
            num_layers: 2,
            batch: 1,
            ckpt_mask: vec![true, false],
            measured_static_bytes: 1,
            measured_step_peak_bytes: 2,
            forward_rows_per_ms: 1.0,
            calibrated_ms: 1,
        };
        assert!(write_train_profile_atomic(&cache_dir, &prof).is_err(), "write must reject bad key {key:?}");
        assert!(!cache_dir.exists(), "invalid key {key:?} must not create cache dir");
    }

    #[cfg(unix)]
    {
        let real_dir = root.join("real_dir");
        std::fs::create_dir_all(&real_dir).unwrap();
        let sym_dir = root.join("sym_dir");
        std::os::unix::fs::symlink(&real_dir, &sym_dir).unwrap();
        let trailing = PathBuf::from(format!("{}/", sym_dir.display()));
        let ok_key = "a".repeat(64);
        let prof = TrainProfileV1 {
            profile_key: ok_key.clone(),
            num_layers: 2,
            batch: 1,
            ckpt_mask: vec![true, false],
            measured_static_bytes: 1,
            measured_step_peak_bytes: 2,
            forward_rows_per_ms: 1.0,
            calibrated_ms: 1,
        };
        assert!(read_train_profile(&trailing, &ok_key).is_err(), "trailing-slash symlink dir must be refused on read");
        assert!(write_train_profile_atomic(&trailing, &prof).is_err(), "trailing-slash symlink dir must be refused on write");
    }

    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn dpo_eval_batch_grad_refuses_selective_trainable_lm_head() {
    let mut m = tiny_qwen3_model(2, true);
    m.apply_checkpoint_schedule(TrainingCheckpointSchedule::Mask(vec![true, false])).unwrap();
    let mut dtr = DpoTrainer::new(&m, DpoConfig::dpo(0.1), 1e-3, 0.0).unwrap();
    let pair = PreferencePair {
        chosen_tokens: vec![1, 2, 3, 4],
        rejected_tokens: vec![1, 2, 5, 6],
        prompt_len: 2,
    };
    let batch = PreferenceBatch::single(pair).unwrap();
    let err = dtr.step_batch(&mut m, &batch).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref s) if s == crate::nn::ERR_SELECTIVE_FROZEN_LM_HEAD),
        "got: {err}"
    );
    let err_p = dtr.probe_fwd_bwd_step(&mut m, 1, 4, 4, true).unwrap_err();
    assert!(
        matches!(err_p, Error::InvalidArgument(ref s) if s == crate::nn::ERR_SELECTIVE_FROZEN_LM_HEAD),
        "got: {err_p}"
    );
}
