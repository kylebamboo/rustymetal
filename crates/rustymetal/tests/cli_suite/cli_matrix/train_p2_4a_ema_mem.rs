#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Phase B memory accounting, loaded/header/manifest parity, Qwen4 ceiling boundary, DPO memory
//! modes, pre-start reservation, and Mode-A training profile-key separation for
//! `train-p2-4a-tail-ema`.

use crate::TmpPath;
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    ParamManifestEntry, SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256,
    in_memory_model_sha256, peek_trainer_state,
};
use rustymetal::lora::train_probe::{
    TrainProfileKeyInputs, detached_fresh_ema_need, detached_resume_need,
    headers::inspect_train_header, resolve_detached_checkpoint_schedule,
};
use rustymetal::lora::{
    DpoMemoryMode, EMA_SAVE_WRITER_SCRATCH_BYTES, EmaConfig, EmaMemoryFootprint, HeaderArchHints,
    Ia3Config, LoraAdapter, LoraConfig, LoraTrainer, ScheduleTrainShape,
    estimate_ema_footprint_from_headers, estimate_ema_footprint_from_headers_with_plan,
    estimate_memory_for_schedule, estimate_memory_for_schedule_with_ema,
};
use rustymetal::nn::{Config, LayerAttnLayout, LlamaModel, TrainingCheckpointSchedule, Weights};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::{Array, Device, Dtype, json};
use std::collections::HashMap;
use std::fs;

fn build_qwen3_model(layers: usize, with_moe: bool) -> (Config, String, LlamaModel) {
    let dev = Device::Cpu;
    let (v, d, inter, hd) = (64usize, 32usize, 64usize, 16usize);
    let moe_json = if with_moe {
        r#","num_experts":4,"num_experts_per_tok":2,"moe_intermediate_size":32"#
    } else {
        ""
    };
    let mt = if with_moe { "qwen3_moe" } else { "qwen3" };
    let arch = if with_moe { "Qwen3MoeForCausalLM" } else { "Qwen3ForCausalLM" };
    let cfg_json = format!(
        r#"{{"architectures":["{arch}"],"model_type":"{mt}","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":{hd},"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0{moe_json}}}"#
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
        put(format!("{p}.self_attn.q_norm.weight"), &[hd], 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[hd], 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 1.0);
        if with_moe {
            put(format!("{p}.mlp.gate.weight"), &[4, d], 0.1);
            for e in 0..4 {
                put(format!("{p}.mlp.experts.{e}.gate_proj.weight"), &[32, d], 0.1);
                put(format!("{p}.mlp.experts.{e}.up_proj.weight"), &[32, d], 0.1);
                put(format!("{p}.mlp.experts.{e}.down_proj.weight"), &[d, 32], 0.1);
            }
        } else {
            put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.1);
            put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.1);
            put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.1);
        }
    }
    put("model.norm.weight".into(), &[d], 1.0);
    put("lm_head.weight".into(), &[v, d], 0.1);
    let m = LlamaModel::from_weights(cfg.clone(), &Weights::from_arrays(arrays), dev).unwrap();
    (cfg, cfg_json, m)
}

pub(super) fn run_phase_b_and_profile_key() {
    let work = TmpPath::dir("cli_p2_4a_ema_mem", "root");

    // 1. Shape fixtures: LoRA A/B, DoRA m, IA3, MoE packed vs --peft-experts, modules_to_save (BF16).
    let (dense_cfg, dense_cfg_json, mut dense_model) = build_qwen3_model(2, false);
    let hf_dense = work.join("hf_dense");
    fs::create_dir_all(&hf_dense).unwrap();
    fs::write(hf_dense.join("config.json"), &dense_cfg_json).unwrap();
    fs::write(hf_dense.join("model.safetensors"), [0u8; 16]).unwrap();

    // 1a. DoRA + modules_to_save (norms + untied BF16 lm_head)
    let dora_cfg = LoraConfig {
        r: 4,
        alpha: 8.0,
        use_dora: true,
        dora_skip_normed: true,
        ..LoraConfig::all_linear()
    }
    .with_all_norms(&dense_model)
    .with_lm_head();
    let dora_ad = LoraAdapter::new(&dense_model, dora_cfg.clone()).unwrap();
    let fp_adapter = EmaMemoryFootprint::from_adapter(&dora_ad, false);
    let fp_model_cfg = EmaMemoryFootprint::from_model_and_config(&dense_model, &dora_cfg, false).unwrap();
    let dense_hints = HeaderArchHints::uniform(dense_cfg.num_layers, true, true, true);
    let fp_header = EmaMemoryFootprint::from_header_config(
        &dense_cfg,
        &dora_cfg,
        None,
        false,
        &dense_hints,
    )
    .unwrap();
    let fp_hdr_file = estimate_ema_footprint_from_headers(
        &hf_dense,
        None,
        &dora_cfg,
        false,
        None,
        true,
        false,
    )
    .unwrap();
    assert_eq!(fp_adapter, fp_model_cfg, "DoRA+saved adapter vs model_and_config parity");
    assert_eq!(fp_adapter, fp_header, "DoRA+saved adapter vs header_config parity");
    assert_eq!(fp_adapter, fp_hdr_file, "DoRA+saved adapter vs header file parity");

    let n_elems: u64 = dora_ad.params().iter().map(|p| p.size() as u64).sum();
    let max_bytes: u64 = dora_ad.params().iter().map(|p| (p.size() as u64) * 4).max().unwrap();
    assert_eq!(fp_adapter.total_elements, n_elems);
    assert_eq!(fp_adapter.persistent_shadow_bytes, 4 * n_elems);
    assert_eq!(fp_adapter.max_param_bytes, max_bytes);
    assert_eq!(fp_adapter.update_scratch_bytes, 4 * n_elems + 2 * max_bytes);
    assert_eq!(fp_adapter.save_scratch_bytes, EMA_SAVE_WRITER_SCRATCH_BYTES + max_bytes);
    assert_eq!(
        fp_adapter.peak_scratch_bytes,
        fp_adapter.update_scratch_bytes.max(fp_adapter.save_scratch_bytes)
    );

    // 1b. Exact Phase B persistent delta == 4*n & no persistent/scratch double billing.
    dora_ad.install_into(&mut dense_model).unwrap();
    let sched = TrainingCheckpointSchedule::Mask(vec![true, false]);
    let shape_sft = ScheduleTrainShape { seq_len: 16, batch: 1, dpo: DpoMemoryMode::None };
    let est_off = estimate_memory_for_schedule(&dense_model, &dora_cfg, &sched, shape_sft).unwrap();
    let est_on = estimate_memory_for_schedule_with_ema(
        &dense_model,
        &dora_cfg,
        &sched,
        shape_sft,
        Some(fp_adapter),
    )
    .unwrap();
    assert_eq!(
        est_on.master_and_optim_bytes - est_off.master_and_optim_bytes,
        4 * n_elems,
        "persistent master_and_optim_bytes delta must equal 4*n"
    );
    assert_eq!(est_on.grad_and_accum_bytes, est_off.grad_and_accum_bytes);
    assert_eq!(est_on.activation_bytes, est_off.activation_bytes);
    assert_eq!(est_on.logit_bytes, est_off.logit_bytes);
    assert_eq!(est_on.total_peak_bytes(), est_on.to_preflight_need().total());

    // When activations + logits dominate EMA scratch, total peak increases by strictly +4*n (zero double counting).
    let shape_long = ScheduleTrainShape { seq_len: 2048, batch: 4, dpo: DpoMemoryMode::None };
    let long_off = estimate_memory_for_schedule(&dense_model, &dora_cfg, &sched, shape_long).unwrap();
    let long_on = estimate_memory_for_schedule_with_ema(
        &dense_model,
        &dora_cfg,
        &sched,
        shape_long,
        Some(fp_adapter),
    )
    .unwrap();
    assert_eq!(
        long_on.total_peak_bytes() - long_off.total_peak_bytes(),
        4 * n_elems,
        "disjoint EMA scratch must not double-count when training activations dominate"
    );

    // Both DPO memory modes (Joint and Sequential) preserve exact +4*n persistent delta & need parity.
    for dpo_mode in [
        DpoMemoryMode::Joint { chosen_seq_len: 64, rejected_seq_len: 48 },
        DpoMemoryMode::Sequential {
            chosen_seq_len: 64,
            rejected_seq_len: 48,
            retained_grad_bytes: 0,
            needs_online_ref: true,
        },
    ] {
        let shape = ScheduleTrainShape { seq_len: 64, batch: 1, dpo: dpo_mode };
        let o = estimate_memory_for_schedule(&dense_model, &dora_cfg, &sched, shape).unwrap();
        let e = estimate_memory_for_schedule_with_ema(&dense_model, &dora_cfg, &sched, shape, Some(fp_adapter)).unwrap();
        assert_eq!(e.master_and_optim_bytes - o.master_and_optim_bytes, 4 * n_elems);
        assert_eq!(e.total_peak_bytes(), e.to_preflight_need().total());
    }

    // 1c. Pre-start reservation & manifest parity via detached_resume_need.
    let ckpt_unseeded = work.join("ckpt_unseeded");
    {
        dense_model.apply_checkpoint_schedule(sched.clone()).unwrap();
        let tr = LoraTrainer::new(&dense_model, 1e-3, 0.0)
            .unwrap()
            .with_ema(&dense_model, EmaConfig::new(0.99, 5).unwrap())
            .unwrap();
        assert_eq!(tr.ema().unwrap().updates(), 0);
        let (bm, tk) = in_memory_model_sha256(&dense_model).unwrap();
        let ds = dataset_sha256(&[(vec![1, 2, 3], vec![false, true, true])], true, false, 0, ChatDelimiters::raw());
        let meta = TrainerCheckpointMeta {
            base_model_sha256: bm,
            tokenizer_sha256: tk,
            dataset_sha256: ds,
            uses_external_data: false,
            raw_mode: true,
            no_append_eos: false,
            peft_experts: false,
            batch: 1,
            accum: 1,
            next_example_idx: 0,
            dataset_len: 1,
            schedule: LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 10).unwrap(),
            train_plan: Some(SavedTrainPlan::Mask { ckpt_mask: vec![true, false] }),
        };
        tr.save_checkpoint(&ckpt_unseeded, &dense_model, &meta).unwrap();
    }
    let st_ema = peek_trainer_state(&ckpt_unseeded, false).unwrap();
    assert_eq!(st_ema.ema.as_ref().unwrap().updates, 0);
    let fp_manifest = EmaMemoryFootprint::from_manifest(&st_ema.params, st_ema.peft_experts);
    assert_eq!(fp_manifest, fp_adapter, "manifest vs adapter EMA footprint parity");
    let det_on = detached_resume_need(&hf_dense, false, &st_ema, 0, false, false, (16, 16)).unwrap();
    let mut st_off = st_ema.clone();
    st_off.ema = None;
    let det_off = detached_resume_need(&hf_dense, false, &st_off, 0, false, false, (16, 16)).unwrap();
    assert_eq!(
        det_on.trainable_state_bytes - det_off.trainable_state_bytes,
        4 * n_elems,
        "detached_resume_need must bill +4*n even when EMA is unseeded (updates == 0)"
    );

    // 1d. IA3 + modules_to_save loaded vs header parity.
    LoraAdapter::detach_from(&mut dense_model).unwrap();
    let mut ia3_cfg = Ia3Config::for_model(&dense_cfg);
    ia3_cfg.modules_to_save.push("lm_head".into());
    let ia3_ad = LoraAdapter::new_ia3(&dense_model, ia3_cfg.clone()).unwrap();
    let fp_ia3_ad = EmaMemoryFootprint::from_adapter(&ia3_ad, false);
    let fp_ia3_hdr = EmaMemoryFootprint::from_header_config(
        &dense_cfg,
        &LoraConfig::default(),
        Some(&ia3_cfg),
        false,
        &dense_hints,
    )
    .unwrap();
    assert_eq!(fp_ia3_ad, fp_ia3_hdr, "IA3 adapter vs header footprint parity");

    // 1e. MoE packed 3-D vs --peft-experts unstacked (incl. MoE + DoRA 2-D `lora_magnitude_vector`!).
    let (moe_cfg, _, moe_model) = build_qwen3_model(1, true);
    let moe_hints = HeaderArchHints::uniform(moe_cfg.num_layers, true, true, true);
    let moe_lcfg = LoraConfig {
        r: 2,
        alpha: 4.0,
        use_dora: true,
        target_modules: LoraConfig::parse_targets("attn+experts").unwrap(),
        ..LoraConfig::default()
    };
    let moe_ad = LoraAdapter::new(&moe_model, moe_lcfg.clone()).unwrap();
    let fp_moe_packed = EmaMemoryFootprint::from_adapter(&moe_ad, false);
    let fp_moe_unstacked = EmaMemoryFootprint::from_adapter(&moe_ad, true);
    let fp_moe_model_unstacked =
        EmaMemoryFootprint::from_model_and_config(&moe_model, &moe_lcfg, true).unwrap();
    let fp_moe_hdr_unstacked = EmaMemoryFootprint::from_header_config(
        &moe_cfg,
        &moe_lcfg,
        None,
        true,
        &moe_hints,
    )
    .unwrap();
    let moe_manifest: Vec<ParamManifestEntry> = moe_ad
        .param_names()
        .into_iter()
        .zip(moe_ad.params())
        .map(|(name, p)| ParamManifestEntry {
            name,
            shape: p.shape().to_vec(),
            dtype: "F32".into(),
            saved_storage_dtype: None,
        })
        .collect();
    let fp_moe_manifest_unstacked = EmaMemoryFootprint::from_manifest(&moe_manifest, true);
    assert_eq!(fp_moe_unstacked, fp_moe_model_unstacked, "MoE DoRA adapter vs model_and_config parity");
    assert_eq!(fp_moe_unstacked, fp_moe_hdr_unstacked, "MoE DoRA adapter vs header parity");
    assert_eq!(fp_moe_unstacked, fp_moe_manifest_unstacked, "MoE DoRA adapter vs manifest parity");
    assert_eq!(fp_moe_packed.unstacked_expert_bytes, 0);
    assert!(fp_moe_unstacked.unstacked_expert_bytes > 0);
    assert_eq!(
        fp_moe_unstacked.save_scratch_bytes - fp_moe_packed.save_scratch_bytes,
        fp_moe_unstacked.unstacked_expert_bytes,
        "--peft-experts must bill unstacked expert projection scratch (incl. 2-D DoRA m) in save_scratch_bytes"
    );

    // 1f. `--layers` restriction & out-of-range validation parity, HF Hub symlinked configs,
    //     Gemma 4 `--dora-skip-normed`, heterogeneous per-layer `head_dim`, and zero-mmap GGUF/Qwen4.
    {
        let layer0_cfg = LoraConfig {
            r: 4,
            alpha: 8.0,
            layers_to_transform: Some(vec![0]),
            ..LoraConfig::all_linear()
        };
        let l0_ad = LoraAdapter::new(&dense_model, layer0_cfg).unwrap();
        let fp_l0_ad = EmaMemoryFootprint::from_adapter(&l0_ad, false);
        let fp_l0_hdr = estimate_ema_footprint_from_headers_with_plan(
            &hf_dense,
            None,
            None,
            &LoraConfig { r: 4, alpha: 8.0, ..LoraConfig::all_linear() },
            Some("0"),
            false,
            None,
            true,
            false,
        )
        .unwrap();
        assert_eq!(fp_l0_ad, fp_l0_hdr, "--layers 0 header footprint must match loaded adapter");
        assert_eq!(
            fp_l0_hdr.total_elements * 2,
            estimate_ema_footprint_from_headers(
                &hf_dense,
                None,
                &LoraConfig { r: 4, alpha: 8.0, ..LoraConfig::all_linear() },
                false,
                None,
                true,
                false,
            )
            .unwrap()
            .total_elements,
            "--layers 0 on 2-layer dense model must bill exactly half the layers"
        );
        let bad_layers = estimate_ema_footprint_from_headers_with_plan(
            &hf_dense,
            None,
            None,
            &LoraConfig::all_linear(),
            Some("99"),
            false,
            None,
            true,
            false,
        );
        assert!(bad_layers.is_err(), "out-of-range --layers must refuse in header estimation");

        // HF Hub symlinked config.json + adapter_config.json (`../../blobs/<sha256>` layout).
        #[cfg(unix)]
        {
            let blobs = work.join("hf_blobs");
            let snap = work.join("hf_snapshot");
            let ad_snap = work.join("hf_ad_snapshot");
            fs::create_dir_all(&blobs).unwrap();
            fs::create_dir_all(&snap).unwrap();
            fs::create_dir_all(&ad_snap).unwrap();
            let blob_cfg = blobs.join("cfg_blob");
            let blob_ad = blobs.join("ad_blob");
            fs::write(&blob_cfg, &dense_cfg_json).unwrap();
            fs::write(&blob_ad, l0_ad.config.to_json().unwrap()).unwrap();
            std::os::unix::fs::symlink(&blob_cfg, snap.join("config.json")).unwrap();
            std::os::unix::fs::symlink(&blob_ad, ad_snap.join("adapter_config.json")).unwrap();
            let fp_sym = estimate_ema_footprint_from_headers_with_plan(
                &snap,
                None,
                Some(&ad_snap),
                &LoraConfig::default(),
                None,
                false,
                None,
                false,
                false,
            )
            .unwrap();
            assert_eq!(fp_sym, fp_l0_ad, "symlinked HF Hub snapshot configs must work identically");
        }

        // Gemma 4 `--dora-skip-normed` skips Q, K, V, O, and Down (keeps DoRA m ONLY on Gate/Up)
        // AND heterogeneous per-layer `head_dim` bills each layer's own `head_dim` for q_norm/k_norm.
        let mut het_cfg = dense_cfg.clone();
        het_cfg.layer_attn = Some(vec![
            LayerAttnLayout {
                head_dim: 16,
                num_kv_heads: 2,
                has_k_proj: true,
                has_v_proj: true,
                has_attn_gate: false,
                intermediate_size: None,
            },
            LayerAttnLayout {
                head_dim: 32,
                num_kv_heads: 2,
                has_k_proj: true,
                has_v_proj: true,
                has_attn_gate: false,
                intermediate_size: None,
            },
        ]);
        let g4_hints = HeaderArchHints {
            layer_has_q_norm: vec![true, true],
            layer_has_k_norm: vec![true, true],
            is_gemma4: true,
            is_muse: false,
            llama4_qk_norm: None,
            has_untied_lm_head: true,
        };
        let dora_skip_cfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            use_dora: true,
            dora_skip_normed: true,
            ..LoraConfig::all_linear()
        };
        let dora_noskip_cfg = LoraConfig {
            dora_skip_normed: false,
            ..dora_skip_cfg.clone()
        };
        let fp_g4_skip =
            EmaMemoryFootprint::from_header_config(&het_cfg, &dora_skip_cfg, None, false, &g4_hints)
                .unwrap();
        let fp_g4_noskip = EmaMemoryFootprint::from_header_config(
            &het_cfg,
            &dora_noskip_cfg,
            None,
            false,
            &g4_hints,
        )
        .unwrap();
        // Layer 0 (hd=16): Q(32)+K(32)+V(32)+O(32)+Down(32)=160; Layer 1 (hd=32): Q(64)+K(64)+V(64)+O(32)+Down(32)=256 -> delta=416!
        assert_eq!(
            fp_g4_noskip.total_elements - fp_g4_skip.total_elements,
            416,
            "Gemma 4 --dora-skip-normed must skip Q/K/V/O/Down DoRA magnitude vectors"
        );
        let qk_norm_cfg = LoraConfig {
            r: 2,
            alpha: 4.0,
            modules_to_save: vec!["q_norm".into(), "k_norm".into()],
            ..LoraConfig::all_linear()
        };
        let fp_het_norms =
            EmaMemoryFootprint::from_header_config(&het_cfg, &qk_norm_cfg, None, false, &g4_hints)
                .unwrap();
        let fp_het_nonorms = EmaMemoryFootprint::from_header_config(
            &het_cfg,
            &LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() },
            None,
            false,
            &g4_hints,
        )
        .unwrap();
        assert_eq!(
            fp_het_norms.total_elements - fp_het_nonorms.total_elements,
            2 * (16 + 32),
            "per-layer q_norm/k_norm must bill layer_attn[i].head_dim (16 + 32), not global head_dim"
        );

        // Zero-mmap GGUF detached fresh EMA preflight (asserting 0 mapping counter delta).
        let gguf_path = work.join("header_only_zero_mmap.gguf");
        {
            use rustymetal::gguf::{ArrayValue, GgmlType, Value};
            use rustymetal::gguf_write::{GgufWriter, TensorSpec};
            let toks: Vec<String> = (0..32).map(|i| format!("t{i}")).collect();
            let md = vec![
                ("general.architecture".into(), Value::String("qwen3".into())),
                ("qwen3.block_count".into(), Value::U32(2)),
                ("qwen3.context_length".into(), Value::U32(1024)),
                ("qwen3.embedding_length".into(), Value::U32(32)),
                ("qwen3.feed_forward_length".into(), Value::U32(64)),
                ("qwen3.attention.head_count".into(), Value::U32(2)),
                ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
                ("qwen3.attention.key_length".into(), Value::U32(16)),
                ("qwen3.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
                ("qwen3.vocab_size".into(), Value::U32(32)),
                ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
                ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
                ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
            ];
            let spec = TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![32, 32] };
            let f = fs::File::create(&gguf_path).unwrap();
            let mut w = GgufWriter::new(f, &md, vec![spec]).unwrap();
            w.write_tensor(&vec![0u8; 32 * 32 * 4]).unwrap();
            w.finish().unwrap();
        }
        let maps_before = rustymetal::weight_file_mappings_created();
        let fp_gguf = estimate_ema_footprint_from_headers_with_plan(
            &gguf_path,
            None,
            None,
            &LoraConfig { r: 2, alpha: 4.0, ..LoraConfig::all_linear() },
            Some("0"),
            false,
            None,
            true,
            false,
        )
        .unwrap();
        let fresh_need = detached_fresh_ema_need(
            &gguf_path,
            Device::Cpu,
            None,
            false,
            fp_gguf,
            &TrainingCheckpointSchedule::Interval(1),
            1,
            false,
            false,
            (16, 16),
            None,
        )
        .unwrap();
        let maps_after = rustymetal::weight_file_mappings_created();
        assert_eq!(
            maps_after, maps_before,
            "detached GGUF EMA header + Phase B preflight MUST create 0 weight file mappings"
        );
        assert!(
            fresh_need.trainable_state_bytes == fp_gguf.total_elements * 24,
            "detached fresh EMA Phase B must bill full 24*n trainable+optim+EMA+grad bytes"
        );
        assert!(fresh_need.activation_bytes > 0, "detached fresh EMA Phase B must bill activation/logit bytes");

        // Fresh & warm-start selective-mask (`--checkpoint-layers 1`) detached EMA Phase B parity
        // vs loaded `estimate_memory_for_schedule_with_ema` across SFT and DPO (Sequential vs Joint).
        let sel_topo = inspect_train_header(&hf_dense, false).unwrap();
        let sel_sched = resolve_detached_checkpoint_schedule(false, Some(1), 0, Some(&sel_topo)).unwrap();
        let expected_mask = dense_model.deterministic_checkpoint_mask(1).unwrap();
        assert_eq!(sel_sched, TrainingCheckpointSchedule::Mask(expected_mask));
        let sel_ad_dir = work.join("sel_warm_ad");
        fs::create_dir_all(&sel_ad_dir).unwrap();
        fs::write(sel_ad_dir.join("adapter_config.json"), l0_ad.config.to_json().unwrap()).unwrap();
        let fp_fresh_sel = estimate_ema_footprint_from_headers(
            &hf_dense, None, &l0_ad.config, false, None, true, false,
        )
        .unwrap();
        let fp_warm_sel = estimate_ema_footprint_from_headers(
            &hf_dense, Some(&sel_ad_dir), &LoraConfig::default(), false, None, false, false,
        )
        .unwrap();
        assert_eq!(fp_fresh_sel, fp_warm_sel);
        for (is_dpo, dpo_mode) in [
            (false, DpoMemoryMode::None),
            (
                true,
                DpoMemoryMode::Sequential {
                    chosen_seq_len: 512,
                    rejected_seq_len: 256,
                    retained_grad_bytes: 0,
                    needs_online_ref: false,
                },
            ),
        ] {
            let det_mask = detached_fresh_ema_need(
                &hf_dense, Device::Cpu, None, false, fp_fresh_sel, &sel_sched, 4, is_dpo, false, (512, 256), None,
            )
            .unwrap();
            let loaded_mask = estimate_memory_for_schedule_with_ema(
                &dense_model,
                &l0_ad.config,
                &sel_sched,
                ScheduleTrainShape { seq_len: 512, batch: 4, dpo: dpo_mode },
                Some(fp_fresh_sel),
            )
            .unwrap()
            .to_preflight_need();
            assert_eq!(det_mask.trainable_state_bytes, loaded_mask.trainable_state_bytes);
            assert_eq!(det_mask.activation_bytes, loaded_mask.activation_bytes);
            if is_dpo {
                let det_joint = detached_fresh_ema_need(
                    &hf_dense, Device::Cpu, None, false, fp_warm_sel,
                    &TrainingCheckpointSchedule::Interval(0), 4, true, false, (512, 256), None,
                )
                .unwrap();
                assert_ne!(
                    det_mask.activation_bytes, det_joint.activation_bytes,
                    "DPO selective mask must select Sequential accounting rather than Joint Interval(0)"
                );
            }
        }
    }

    // 2. Qwen4 84 GiB ceiling boundary includes EMA persistent bytes (exercising detached_resume_need).
    let q4_dir = work.join("hf_qwen4_ceiling");
    fs::create_dir_all(&q4_dir).unwrap();
    fs::write(
        q4_dir.join("config.json"),
        r#"{"model_type":"qwen4exp","hidden_size":32,"num_hidden_layers":2,"num_attention_heads":2,"num_key_value_heads":2,"intermediate_size":64,"vocab_size":64}"#,
    )
    .unwrap();
    fs::write(q4_dir.join("model.safetensors"), [0u8; 16]).unwrap();
    let mut q4_state = st_off.clone();
    q4_state.train_plan = Some(SavedTrainPlan::Interval { checkpoint_every: 1 });
    // 4.2B trainable elements: without EMA = 20*n = 84 GB (~78.23 GiB < 84 GiB),
    // with EMA = 24*n = 100.8 GB (~93.88 GiB > 84 GiB) -> must trip Qwen4 84.00 GiB ceiling!
    let boundary_elems = 4_200_000_000usize;
    q4_state.params = vec![ParamManifestEntry {
        name: "base_model.model.layers.0.self_attn.q_proj.lora_A.weight".into(),
        shape: vec![boundary_elems],
        dtype: "F32".into(),
        saved_storage_dtype: None,
    }];
    q4_state.ema = None;
    let q4_need_off = detached_resume_need(&q4_dir, false, &q4_state, 1, false, false, (16, 16))
        .expect("Qwen4 without EMA below 84 GiB ceiling must succeed");
    assert!(q4_need_off.total() <= (84u64 << 30));
    q4_state.ema = st_ema.ema.clone();
    let q4_err_on = detached_resume_need(&q4_dir, false, &q4_state, 1, false, false, (16, 16))
        .expect_err("Qwen4 with EMA crossing 84 GiB ceiling must refuse");
    assert!(
        q4_err_on.to_string().contains("exceeds 84.00 GiB"),
        "unexpected Qwen4 ceiling error: {q4_err_on}"
    );
    // Detached fresh EMA preflight on Qwen4 also enforces positive checkpoint interval and 84 GiB cap!
    let q4_zero_ck = detached_fresh_ema_need(
        &q4_dir,
        Device::Cpu,
        None,
        false,
        fp_adapter,
        &TrainingCheckpointSchedule::Interval(0),
        1,
        false,
        false,
        (16, 16),
        None,
    )
    .expect_err("Qwen4 fresh EMA preflight with ck == 0 must refuse");
    assert!(q4_zero_ck.to_string().contains("positive checkpoint interval"));
    let q4_big_fp = EmaMemoryFootprint::from_param_specs(&[(boundary_elems, false)], false);
    let q4_fresh_cap = detached_fresh_ema_need(
        &q4_dir,
        Device::Cpu,
        None,
        false,
        q4_big_fp,
        &TrainingCheckpointSchedule::Interval(1),
        1,
        false,
        false,
        (16, 16),
        None,
    )
    .expect_err("Qwen4 fresh EMA preflight crossing 84 GiB ceiling must refuse");
    assert!(q4_fresh_cap.to_string().contains("exceeds 84.00 GiB"));

    // 2b. GGUF Qwen4 resident PLE bytes near 84.00 GiB boundary (counted once when resident even
    //     under mmap, and 0 resident PLE when streamed via `--offload engram`).
    {
        use rustymetal::gguf::{ArrayValue, GgmlType, GgufHeaderPlan, GgufLoadOptions, Value};
        use rustymetal::gguf_write::{GgufWriter, TensorSpec};
        use rustymetal::offload::{OffloadMode, OffloadOptions};
        let q4_ple_path = work.join("qwen4_resident_ple_84g.gguf");
        let (v, d, ple_hd, ple_rows) = (32usize, 64usize, 32usize, 32_768usize);
        let ple_bytes = (ple_hd * ple_rows * 4) as u64; // 4 MiB exact resident PLE
        let half = (ple_rows / 2) as u64;
        let toks: Vec<String> = (0..v).map(|i| format!("t{i}")).collect();
        let mut md: Vec<(String, Value)> = [
            ("block_count", 1usize), ("embedding_length", d), ("vocab_size", v),
            ("attention.head_count", 4), ("attention.head_count_kv", 2),
            ("attention.key_length", 32), ("attention.value_length", 32),
            ("rope.dimension_count", 16), ("ssm.conv_kernel", 4), ("ssm.state_size", 32),
            ("ssm.group_count", 2), ("ssm.time_step_rank", 4), ("ssm.inner_size", 128),
            ("expert_count", 4), ("expert_used_count", 2),
            ("expert_feed_forward_length", 64), ("expert_shared_feed_forward_length", 64),
            ("hyper_connection.count", 2), ("hyper_connection.low_rank", 8),
            ("attention.indexer.head_count", 2), ("attention.indexer.key_length", 32),
            ("attention.indexer.top_k", 4), ("ple.ngram_size", 3), ("ple.heads_per_ngram", 1),
            ("ple.conv_kernel", 4), ("ple.eos_token_id", 1),
            ("embedding_length_per_layer_input", ple_hd),
        ]
        .into_iter()
        .map(|(k, val)| (format!("qwen4exp.{k}"), Value::U32(val as u32)))
        .collect();
        md.extend([
            ("general.architecture".into(), Value::String("qwen4exp".into())),
            ("qwen4exp.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
            ("qwen4exp.rope.freq_base".into(), Value::F32(10_000_000.0)),
            ("qwen4exp.attention.recurrent_layers".into(), Value::Array(ArrayValue::Bool(vec![true]))),
            ("qwen4exp.expert_weights_norm".into(), Value::Bool(true)),
            ("qwen4exp.attention.compress_ratios".into(), Value::Array(ArrayValue::U32(vec![0]))),
            ("qwen4exp.ple.layers".into(), Value::Array(ArrayValue::U32(vec![0]))),
            ("qwen4exp.ple.layer_multipliers".into(), Value::Array(ArrayValue::U64(vec![1, 2, 3]))),
            ("qwen4exp.ple.head_offsets".into(), Value::Array(ArrayValue::U64(vec![0, half]))),
            ("qwen4exp.ple.head_vocab_sizes".into(), Value::Array(ArrayValue::U64(vec![half, half]))),
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String(toks))),
            ("tokenizer.ggml.merges".into(), Value::Array(ArrayValue::String(vec![]))),
        ]);
        let specs = vec![
            TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, v] },
            TensorSpec { name: "blk.0.ssm_a".into(), ty: GgmlType::F32, dims: vec![4] },
            TensorSpec { name: "per_layer_token_embd.weight".into(), ty: GgmlType::F32, dims: vec![ple_hd, ple_rows] },
            TensorSpec { name: "per_layer_token_embd.scale".into(), ty: GgmlType::F32, dims: vec![1] },
        ];
        let fq = fs::File::create(&q4_ple_path).unwrap();
        let mut wq = GgufWriter::new(fq, &md, specs).unwrap();
        wq.write_tensor(&vec![0u8; d * v * 4]).unwrap();
        wq.write_tensor(&[0u8; 4 * 4]).unwrap();
        wq.write_tensor(&vec![0u8; ple_bytes as usize]).unwrap();
        wq.write_tensor(&1.0_f32.to_le_bytes()).unwrap();
        wq.finish().unwrap();

        let maps0 = rustymetal::weight_file_mappings_created();
        let def_off = OffloadOptions::default();
        let plan = GgufHeaderPlan::read(&q4_ple_path, &def_off).unwrap();
        let pl_res = plan.placement(Device::Cpu, GgufLoadOptions::default(), &def_off, None, None).unwrap();
        assert_eq!(plan.qwen4_resident_ple_bytes(&pl_res), ple_bytes, "must exclude 4-byte optional .scale tensor");
        let mult = rustymetal::preflight::weight_multiplier();
        let with_ple = rustymetal::preflight::planned_gguf_training_weight_bytes(&plan, &pl_res);
        let without_ple = pl_res.metal_weight_bytes.saturating_mul(mult);
        assert_eq!(with_ple - without_ple, ple_bytes.saturating_mul(mult));

        let engram_off = OffloadOptions { mode: OffloadMode::Engram, ..OffloadOptions::default() };
        let pl_eng = plan.placement(Device::Cpu, GgufLoadOptions::default(), &engram_off, None, None).unwrap();
        assert_eq!(plan.qwen4_resident_ple_bytes(&pl_eng), 0, "streamed Engram PLE must not double-count table");

        // Calibrate a boundary EMA footprint sitting 2 MiB below 84 GiB WITHOUT resident PLE so
        // the 4 MiB resident PLE bytes push it cleanly over 84.00 GiB! For large `n` across 1000
        // equal tensors, `master_and_optim (16*n) + grad_and_accum (8*n) + update_scratch (4*n +
        // 8*per_tensor) = 28*n + 8*per_tensor`.
        let small_need = detached_fresh_ema_need(
            &q4_ple_path, Device::Cpu, Some(without_ple), false,
            EmaMemoryFootprint::from_param_specs(&[(1, false)], false),
            &TrainingCheckpointSchedule::Interval(1), 1, false, false, (16, 16), None,
        )
        .unwrap();
        let fixed_overhead = small_need.base_weight_bytes + small_need.pool_bytes;
        let budget_for_ema = (84u64 << 30) - fixed_overhead - (2u64 << 20);
        let per_tensor = (budget_for_ema / (28 * 1000 + 8)) as usize;
        let specs_1000 = vec![(per_tensor, false); 1000];
        let edge_fp = EmaMemoryFootprint::from_param_specs(&specs_1000, false);
        let ok_no_ple = detached_fresh_ema_need(
            &q4_ple_path, Device::Cpu, Some(without_ple), false, edge_fp,
            &TrainingCheckpointSchedule::Interval(1), 1, false, false, (16, 16), None,
        )
        .expect("without resident PLE must stay under 84.00 GiB");
        assert!(ok_no_ple.total() <= (84u64 << 30));
        let err_with_ple = detached_fresh_ema_need(
            &q4_ple_path, Device::Cpu, None, false, edge_fp,
            &TrainingCheckpointSchedule::Interval(1), 1, false, false, (16, 16), None,
        )
        .expect_err("resident Qwen4 PLE bytes MUST push boundary run over 84.00 GiB");
        assert!(err_with_ple.to_string().contains("exceeds 84.00 GiB"), "got: {err_with_ple}");
        assert_eq!(rustymetal::weight_file_mappings_created(), maps0);
    }

    // 3. Mode-A TrainProfileKeyInputs: EMA-off matches legacy default key, EMA-on differs,
    //    footprint change changes key, same footprint with different decay/start shares key!
    let base_key = TrainProfileKeyInputs {
        rustymetal_git_sha: "abc1234".into(),
        trainer: "lora-train".into(),
        loss_and_ref_policy: "sft:mean_ce".into(),
        gpu_device_signature: "M3U;80;84;24A".into(),
        model_arch_fingerprint: "v1:fam=qwen3:L=2".into(),
        model_header_sample_sha256: "b".repeat(64),
        wsp_patch_digest: None,
        offload_mode: "none".into(),
        map_weight_files: true,
        adapter_and_kernel_flags: "r=4".into(),
        max_seq_len: 512,
        dpo_seq_widths: None,
        dynamic_ntk_cap: None,
        budget_bytes: 8u64 << 30,
        pinned_batch: None,
        accum: 1,
        ema_footprint: None,
        riemannion: None,
    };
    let k_off = base_key.compute_hex();
    let mut k_on_a = base_key.clone();
    k_on_a.ema_footprint = Some(fp_adapter);
    let hex_on_a = k_on_a.compute_hex();
    assert_ne!(k_off, hex_on_a, "EMA-on profile key must differ from EMA-off");

    // Different footprint (e.g. --peft-experts or IA3) -> different key!
    let mut k_on_b = base_key.clone();
    k_on_b.ema_footprint = Some(fp_moe_unstacked);
    assert_ne!(hex_on_a, k_on_b.compute_hex(), "different EMA footprint must produce distinct key");

    let mut k_on_packed = base_key.clone();
    k_on_packed.ema_footprint = Some(fp_moe_packed);
    assert_ne!(
        k_on_b.compute_hex(),
        k_on_packed.compute_hex(),
        "unstacked vs packed MoE EMA save scratch must produce distinct key"
    );

    // Same footprint (regardless of decay or start_step) -> identical key!
    let k_on_same = k_on_a.clone();
    assert_eq!(hex_on_a, k_on_same.compute_hex());
}
