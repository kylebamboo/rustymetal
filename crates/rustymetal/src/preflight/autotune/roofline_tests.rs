use super::*;
use crate::gguf::{ArrayValue, GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::kvcache::{KvCacheConfig, KvUse};
use crate::nn::{Attention, Block, Config, Embedding, FeedForward, Linear, LlamaModel, Mixer, Mlp, Projections, RmsNorm};
use crate::{Array, AttnImpl, Device, Dtype, ExecMode, MatmulImpl};

const MIB: u64 = 1 << 20;

fn facts(gpu: &str, pool: u64) -> Facts {
    Facts { gpu: gpu.into(), wired_limit_bytes: Some(pool), ..Facts::default() }
}

fn inventory(arch: &str, fields: &[(&str, Value)]) -> Result<ModelByteInventory> {
    let path = crate::tmp_path::TmpPath::new("roofline", "metadata.gguf");
    let mut metadata = vec![("general.architecture".into(), Value::String(arch.into()))];
    metadata.extend(fields.iter().map(|(k, v)| (format!("{arch}.{k}"), v.clone())));
    let specs = vec![TensorSpec {
        name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![1, 1],
    }];
    let file = std::fs::File::create(&*path).map_err(|e| Error::Io(e.to_string()))?;
    let mut writer = GgufWriter::new(file, &metadata, specs)?;
    writer.write_tensor(&[0; 2])?;
    writer.finish()?;
    ModelByteInventory::from_path(&path)
}

fn tiny_model(num_layers: usize, heads: usize, kv_heads: usize, head_dim: usize) -> Result<LlamaModel> {
    let weight = Array::from_slice(&[0.0f32], &[1, 1], Device::Cpu)?.try_astype(Dtype::F16)?;
    let norm = RmsNorm::new(weight.clone(), 1e-5);
    Ok(LlamaModel {
        config: Config {
            hidden_size: head_dim * heads, num_layers, num_heads: heads, num_kv_heads: kv_heads, head_dim,
            intermediate_size: 1, vocab_size: 1, rms_norm_eps: 1e-5, rope_theta: 1e4,
            rope_scaling: crate::rope::Scaling::None, tie_word_embeddings: Some(true),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        },
        embed: Embedding(Linear::Dense { w: weight, bias: None }, false),
        layers: Vec::new(), norm, lm_head: None, device: Device::Cpu, adapter: None,
        attn_impl: AttnImpl::Exact, matmul_impl: MatmulImpl::Exact, exec_mode: ExecMode::Exact,
        install_in_progress: false, steer: None, decoder_prefix: "model.".into(), lm_head_prefix: "lm_head".into(),
        qwen4: None, llama4: None, inkling2: None, muse: None, gemma4: None, deepseek2: None,
        glm5: None, gpt_oss: None, nemotron_h: None, nemochonk: None, nanbeige: None,
        f32_residual: false, checkpoint_every: 0, media: None, sampling_arch: None,
        source_dir: None, max_position_embeddings: None, pooling_type: None,
        w0_identity: None, wsp_mutated: false, wsp_patch_digest: None, wsp_edit_epoch: 0,
    })
}

fn dummy_mlp(model: &LlamaModel) -> Result<FeedForward> {
    let linear = model.embed.linear();
    Ok(FeedForward::Dense(Mlp {
        gate_up: Projections::new(vec![linear.clone(); 2])?, down: linear.clone(),
    }))
}

fn check_parity(inv: &ModelByteInventory, model: &LlamaModel, context: usize, chunk: usize) -> usize {
    let cfg = KvCacheConfig { prefill_chunk: Some(chunk), store_dtype: Some(Dtype::F16), ..Default::default() };
    let est = model.kv_estimate(context, context, &cfg, KvUse::PromptThenDecode);
    let expected = inv.kv_residency_bytes(context, 1, KvChoice::F16, chunk) + inv.hybrid_state_bytes_per_slot_snapshot;
    // These fixtures align capacity and each plane to a page. The two accounting paths
    // must agree to the byte.
    assert!(expected > 0 && expected < 256 * MIB);
    assert_eq!(est.bytes as u64, expected);
    assert_eq!(est.bytes_per_token as u64, inv.f16_kv_bytes_per_token);
    est.bytes
}

#[test]
fn gemma4_26b_31b_e4b_ring_inventory_matches_runtime() -> Result<()> {
    use crate::gemma4::{Gemma4Config, Gemma4Extra, resolve_gemma4_layer_topology};
    // Scaled head dimensions keep the fixtures lightweight. Preserve each donor topology,
    // including global k_eq_v geometry and E4B's shared tail.
    for (layers, shared, kv, global_kv) in [(30, 0, 4, 2), (60, 0, 4, 4), (42, 18, 2, 2)] {
        let is_swa: Vec<_> = (0..layers).map(|i| (i + 1) % 6 != 0).collect();
        let kv_by_layer: Vec<_> = is_swa.iter().map(|&swa| if swa { kv } else { global_kv }).collect();
        let inv = inventory("gemma4", &[
            ("block_count", Value::U32(layers as u32)),
            ("attention.head_count_kv", Value::Array(ArrayValue::U32(kv_by_layer.iter().map(|&v| v as u32).collect()))),
            ("attention.shared_kv_layers", Value::U32(shared as u32)),
            ("attention.key_length", Value::U32(128)), ("attention.key_length_swa", Value::U32(64)),
            ("attention.sliding_window", Value::U32(512)), ("attention.sliding_window_pattern", Value::U32(6)),
        ])?;
        let cfg = Gemma4Config {
            sliding_window: 512, is_swa, head_dim_global: 128, head_dim_swa: 64,
            num_kv_heads_per_layer: kv_by_layer, rope_freq_base_global: 1e6, rope_freq_base_swa: 1e4,
            final_logit_softcapping: 0.0, num_experts: 0, num_experts_per_tok: 0,
            expert_intermediate_size: 0, hidden_size_per_layer_input: 0, vocab_size_per_layer_input: 0,
            num_kv_shared_layers: shared, use_double_wide_mlp: false,
        };
        let topology = resolve_gemma4_layer_topology(&cfg, layers, 1, &[])?;
        let mut model = tiny_model(layers, 8, kv, 64)?;
        model.gemma4 = Some(Box::new(Gemma4Extra {
            config: cfg, topology, ple: None, rope_freqs_global: None, layers: Vec::new(),
        }));
        assert!(inv.arch_caps.swa_storage_is_ring);
        check_parity(&inv, &model, 4096, 1024);
        check_parity(&inv, &model, 4096, 2048);
    }
    Ok(())
}

#[test]
fn muse_glimmer_15_ring_inventory_matches_runtime() -> Result<()> {
    let inv = inventory("muse-glimmer", &[
        ("block_count", Value::U32(52)), ("attention.head_count_kv", Value::U32(2)),
        ("attention.key_length", Value::U32(128)), ("attention.sliding_window", Value::U32(2048)),
    ])?;
    let mut model = tiny_model(52, 8, 2, 128)?;
    let proj = model.embed.linear().clone();
    let block = Block {
        mixer: Mixer::Attention(Attention {
            qkv: Projections::new(vec![proj.clone(); 3])?, o: proj,
            q_norm: None, k_norm: None, output_gate: false,
        }),
        mlp: dummy_mlp(&model)?, input_norm: model.norm.clone(), post_attn_norm: model.norm.clone(),
    };
    model.layers = vec![block; 52];
    model.muse = Some(Box::new(crate::muse::MuseExtra {
        config: crate::muse::MuseConfig {
            is_swa: (1..=52).map(|i| i % 4 != 0).collect(),
            sliding_window: 2048, rope_freq_base_swa: 1e4, post_norm_eps: 1e-8,
            logit_scale: None, final_logit_softcapping: 0.0,
        },
        layers: Vec::new(),
    }));
    assert!(inv.arch_caps.swa_storage_is_ring);
    check_parity(&inv, &model, 4096, 1024);
    Ok(())
}

#[test]
fn nemochonk_mqa_index_and_gdp_inventory_matches_runtime() -> Result<()> {
    use crate::nemochonk::{NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaConfig, NemoChonkExtra, NemoChonkGdpConfig, NemoChonkMoeConfig};
    let inv = inventory("nemochonk", &[
        ("block_count", Value::U32(2)), ("attention.key_length", Value::U32(128)),
        ("attention.head_count_kv", Value::Array(ArrayValue::U32(vec![0, 1]))),
        ("attention.indexer.top_k", Value::U32(2048)), ("attention.indexer.key_length", Value::U32(128)),
        ("ssm.group_count", Value::U32(16)), ("ssm.time_step_rank", Value::U32(16)),
        ("ssm.inner_size", Value::U32(2048)), ("ssm.state_size", Value::U32(128)),
        ("ssm.conv_kernel", Value::U32(9)),
    ])?;
    let mut model = tiny_model(2, 8, 1, 128)?;
    model.nemochonk = Some(Box::new(NemoChonkExtra {
        config: NemoChonkConfig {
            num_streams: 3,
            blocks: vec![NemoChonkBlockSpec { is_gdp: true, ffn: None }, NemoChonkBlockSpec { is_gdp: false, ffn: None }],
            gdp: NemoChonkGdpConfig {
                num_groups: 16, num_heads: 16, k_head_dim: 128, v_head_dim: 128, conv_kernel: 9,
                num_householder: 3, decay_min: None,
            },
            dsa: NemoChonkDsaConfig { num_heads: 4, head_dim: 128, top_k: 2048, norm_eps: 1e-6 },
            moe: NemoChonkMoeConfig {
                num_experts: 512, num_experts_per_tok: 10, latent_size: 8, shared_experts: 1,
                norm_topk_prob: true, routed_scale: 1.0, router_bias_space: "score".into(), relu_clamp: 0.0,
            },
            unemb_logits_in_fp32: true,
        },
        head_read: [0.; 3], layers: Vec::new(),
    }));
    assert_eq!(inv.dsa_index_bpt, 512);
    assert_eq!(inv.kv_decode_step_bytes(4096, 1, KvChoice::F16), 512 * (2048 + 4096));
    check_parity(&inv, &model, 4096, 1024);
    Ok(())
}

fn glm_model() -> Result<LlamaModel> {
    use crate::deepseek2::{DeepSeek2Config, MlaQueryProj};
    use crate::glm5::model::{Glm5DsaBlock, Glm5DsaIndexer, Glm5KdaBlock, Glm5Layer, Glm5Mixer, KdaQkv};
    use crate::glm5::{Glm5Config, Glm5Extra, Glm5LayerKind};
    let mut model = tiny_model(4, 8, 1, 128)?;
    let proj = model.embed.linear().clone();
    let nw = model.norm.weight.clone();
    let norm = model.norm.clone();
    let schedule = Glm5Config::default_schedule(4, 4);
    let mla = DeepSeek2Config {
        q_lora_rank: None, kv_lora_rank: 512, qk_nope_head_dim: 128, qk_rope_head_dim: 64, v_head_dim: 128,
        num_heads: 8, attn_scale: 1.0, rope_traditional: false, mistral4: false, exact_moe_down: false,
    };
    let mut layers = Vec::new();
    for &kind in &schedule {
        let mixer = match kind {
            Glm5LayerKind::Kda => Glm5Mixer::Kda(Box::new(Glm5KdaBlock {
                qkv: KdaQkv::Fused(proj.clone()), conv_weight: nw.clone(), f_a: proj.clone(),
                f_b: proj.clone(), a_log: nw.clone(), a_negated: false, dt_bias: None,
                beta_proj: proj.clone(), g_a: proj.clone(), g_b: None, out_norm: norm.clone(),
                o_proj: proj.clone(), hk: 8, hv: 8, dk: 128, dv: 128, conv_kernel: 5,
            })),
            Glm5LayerKind::Dsa => Glm5Mixer::Dsa(Box::new(Glm5DsaBlock {
                q_proj: MlaQueryProj::Direct(proj.clone()), kv_a: proj.clone(), kv_a_norm: norm.clone(),
                w_uk: nw.clone(), w_uv: nw.clone(), o_proj: proj.clone(), share_group: None,
                indexer: Some(Glm5DsaIndexer {
                    q_proj: proj.clone(), k_proj: proj.clone(), k_norm: None, head_weights: proj.clone(),
                    num_heads: 4, head_dim: 128, topk: 2048, kpool: 4, always_select_tail: true,
                    q_from_q_lora: false, weights_scale: 1.0, score_scale: 1.0, hadamard: false,
                    rope_dim: 128, rope_traditional: false, rope_at_tail: false,
                }),
            })),
        };
        layers.push(Glm5Layer {
            input_norm: norm.clone(), mixer, attn_mhc: None, post_attn_norm: norm.clone(),
            mlp: dummy_mlp(&model)?, ffn_mhc: None,
        });
    }
    model.glm5 = Some(Box::new(Glm5Extra {
        config: Glm5Config {
            mla, layer_types: schedule, hc_mult: 4, mhc_sinkhorn_iters: 20,
            index_num_heads: 4, index_head_dim: 128, index_rope_dim: 128, index_rope_traditional: false,
            index_rope_at_tail: false, index_k_norm_eps: 1e-6, index_weights_scale: 1.0,
            index_score_scale: 1.0, index_hadamard: false, index_topk: 2048, index_kpool: 4,
            index_kpool_always_select_tail: true, index_share_for_mtp_iteration: false,
            index_share_groups: Vec::new(), kda_num_k_heads: 8, kda_num_v_heads: 8, kda_head_k_dim: 128,
            kda_head_v_dim: 128, kda_conv_kernel: 5, mla_nope: false, loop_cfg: None,
        },
        layers, loop_gates: Vec::new(), mtp: None,
    }));
    Ok(model)
}

#[test]
fn glm53_flash_mla_dsa_kpool_and_kda_inventory_matches_runtime() -> Result<()> {
    let model = glm_model()?;
    let inv = inventory("glm5next", &[
        ("block_count", Value::U32(4)), ("attention.head_count", Value::U32(8)),
        ("attention.kv_lora_rank", Value::U32(512)), ("rope.dimension_count", Value::U32(64)),
        ("attention.index_head_count", Value::U32(4)), ("attention.index_head_dim", Value::U32(128)),
        ("kda.conv_kernel", Value::U32(5)),
    ])?;
    let ctx = 4096;
    let mla = ctx * 576 * 2;
    let index = (ctx + ctx / 4) * 128 * 4;
    let kda = 3 * (8 * 128 * 128 * 4 + 4 * 3 * 8 * 128 * 4);
    assert_eq!(inv.hybrid_state_bytes_per_slot_snapshot, kda as u64);
    assert_eq!(check_parity(&inv, &model, ctx, 1024), mla + index + kda);
    Ok(())
}

#[test]
fn glm_loop_pass_two_bills_window_and_keeps_flat_backing_in_peak() -> Result<()> {
    let mut model = glm_model()?;
    let glm = model.glm5.as_mut().ok_or_else(|| Error::Internal("missing synthetic GLM".into()))?;
    glm.config.loop_cfg = Some(crate::glm5::Glm5LoopConfig {
        loop_start: 3, loop_end: 4, loop_cycles: 2, loop_swa_window: 128, loop_gate_norm_cast_bf16: true,
    });
    let cfg = KvCacheConfig { store_dtype: Some(Dtype::F16), ..Default::default() };
    let est = model.kv_estimate(4096, 4096, &cfg, KvUse::MultiTurn);
    let latent_row = 576 * 2;
    let kda = 3 * (8 * 128 * 128 * 4 + 4 * 3 * 8 * 128 * 4);
    assert_eq!(est.bytes, (4096 + 128) * latent_row + (4096 + 1024) * 128 * 4 + kda);
    assert_eq!(est.growth_bytes, (4096 - 128) * latent_row);
    assert_eq!(est.checkpoint_bytes, kda);
    Ok(())
}

#[test]
fn flat_swa_and_ring_residency_are_independent_of_windowed_sparse_reads() {
    let mut inv = ModelByteInventory {
        f16_kv_bytes_per_token: 44, global_f16_kv_bpt: 16, swa_f16_kv_bpt: 24,
        dsa_index_bpt: 4, dsa_top_k: Some(2048),
        arch_caps: ArchTuneCaps { swa_window: Some(513), index_kpool: Some(4), ..Default::default() },
        ..Default::default()
    };
    let ctx = 8192;
    let index = (ctx + ctx / 4) * 4;
    let step = 2 * (2048 * 16 + 513 * 24 + ctx * 4);
    assert_eq!(inv.kv_residency_bytes(ctx as usize, 2, KvChoice::F16, 64), 2 * (ctx * 40 + index));
    assert_eq!(inv.kv_decode_step_bytes(ctx as usize, 2, KvChoice::F16), step);
    inv.arch_caps.swa_storage_is_ring = true;
    for chunk in PREFILL_CHUNK_BUCKETS {
        let ring = crate::kvcache::swa_ring_rows(513, Some(chunk));
        assert_eq!(caps::swa_ring_rows(513, chunk), ring);
        assert_eq!(inv.kv_residency_bytes(ctx as usize, 2, KvChoice::F16, chunk),
            2 * (ctx * 16 + ring as u64 * 24 + index));
        assert_eq!(inv.kv_residency_bytes(100, 1, KvChoice::F16, chunk), 100 * 40 + 125 * 4);
    }
    assert_eq!(inv.kv_decode_step_bytes(ctx as usize, 2, KvChoice::F16), step);
}

#[test]
fn flat_windowed_kv_stays_f16_when_only_residency_is_bandwidth_heavy() -> Result<()> {
    let inv = ModelByteInventory {
        num_layers: 1, f16_kv_bytes_per_token: 64 << 10, swa_f16_kv_bpt: 64 << 10,
        tq4_kv_bytes_per_token: Some(17 << 10),
        arch_caps: ArchTuneCaps { swa_window: Some(512), ..Default::default() },
        lm_head_read_bytes: GIB, ..Default::default()
    };
    let req = KnobSolveRequest { target_slots: 1, target_ctx: 16_384, ..Default::default() };
    let solved = solve_knobs(&inv, &facts("Apple M4 Max", 4 * GIB), &req)?;
    assert_eq!(solved.kv_choice, KvChoice::F16);
    assert_eq!(solved.kv_total_bytes, GIB);
    assert_eq!(solved.kv_step_bytes, 32 * MIB);
    Ok(())
}

#[test]
fn sparse_moe_288e_and_512e_select_2048_within_chunk_limits() -> Result<()> {
    let apple = facts("Apple M3 Ultra", 8 * GIB);
    for (n_experts, top_k) in [(288, 8), (512, 10)] {
        let inv = ModelByteInventory {
            num_layers: 1, f16_kv_bytes_per_token: 1024,
            regions: vec![RegionWeightBytes {
                cycles: 1, routed_expert_pool_bytes: 2 * GIB, n_experts, top_k, ..Default::default()
            }],
            ..Default::default()
        };
        let req = KnobSolveRequest {
            target_slots: 1, target_ctx: 4096, prefill_scratch_bytes_per_token: 2 * MIB,
            max_chunk_ms: Some(4.0), ..Default::default()
        };
        assert_eq!(solve_knobs(&inv, &apple, &req)?.prefill_chunk, 2048);
        let constrained = facts("Apple M3 Ultra", 2 * GIB + 8 * MIB);
        let scratch_only = KnobSolveRequest { max_chunk_ms: None, ..req.clone() };
        assert_eq!(solve_knobs(&inv, &constrained, &scratch_only)?.prefill_chunk, 1024);
        // Scratch caps the chunk at 512, where the expert occupancy is below sixteen.
        let constrained = facts("Apple M3 Ultra", GIB + 8 * MIB);
        assert_eq!(solve_knobs(&inv, &constrained, &scratch_only)?.prefill_chunk, 512);
        let strict = KnobSolveRequest { max_chunk_ms: Some(3.5), ..req };
        assert!(solve_knobs(&inv, &constrained, &strict)?.prefill_chunk < 512);
    }
    Ok(())
}

#[test]
fn facts_bandwidth_and_splitk_seeds_are_monotone() -> Result<()> {
    let mut prev = (0.0, 0);
    for (gpu, expected_bw) in [
        ("Apple M4", 150e9), ("Apple M4 Pro", 200e9), ("Apple M4 Max", 400e9), ("Apple M3 Ultra", 650e9),
    ] {
        let facts = facts(gpu, 16 * GIB);
        let now = gpu_roofline(&facts, 2);
        assert_eq!(now.0, expected_bw);
        assert!(now.0 >= prev.0 && now.1 >= prev.1);
        assert!(now.1 >= gpu_roofline(&facts, 8).1);
        assert!((128..=512).contains(&now.1));
        prev = now;
    }
    assert_eq!(gpu_roofline(&facts("cpu", GIB), 8).0, 400e9);
    let inv = ModelByteInventory {
        arch_caps: ArchTuneCaps { min_kv_heads: 2, ..Default::default() },
        num_layers: 1, f16_kv_bytes_per_token: 2 << 20, ..Default::default()
    };
    let req = KnobSolveRequest {
        target_ctx: 256, max_chunk_ms: Some(10.0), ..Default::default()
    };
    let base = solve_knobs(&inv, &facts("Apple M4", 16 * GIB), &req)?;
    let ultra = solve_knobs(&inv, &facts("Apple M3 Ultra", 16 * GIB), &req)?;
    assert_eq!((base.prefill_chunk, ultra.prefill_chunk), (512, 2048));
    assert_eq!((base.recommended_splitk_target_tgs, ultra.recommended_splitk_target_tgs), (128, 512));
    Ok(())
}

#[test]
fn ring_chunk_headroom_and_host_rewind_allow_four_snapshots() -> Result<()> {
    let inv = ModelByteInventory {
        num_layers: 2, num_hybrid_layers: 1, hybrid_state_bytes_per_slot_snapshot: MIB,
        f16_kv_bytes_per_token: 8192, swa_f16_kv_bpt: 8192,
        arch_caps: ArchTuneCaps { swa_window: Some(1024), swa_storage_is_ring: true, ..Default::default() },
        ..Default::default()
    };
    let req = KnobSolveRequest {
        target_slots: 2, target_ctx: 8192, prefill_scratch_bytes_per_token: 4096, ..Default::default()
    };
    let solved = solve_knobs(&inv, &facts("Apple M4", 45 * MIB), &req)?;
    assert_eq!(solved.slots, 2);
    assert_eq!(solved.prefill_chunk, 1024);
    assert_eq!(solved.kv_total_bytes, 32 * MIB);
    assert_eq!(solved.recommended_rewind_budget_mib, (16 + 1) * 2 * 4);
    Ok(())
}

#[test]
fn spine_counts_active_dense_regions_once_and_untied_head() {
    let region = |cycles, dense_bytes| RegionWeightBytes {
        cycles, dense_bytes, routed_expert_pool_bytes: 1000, ..Default::default()
    };
    let mut inv = ModelByteInventory {
        embed_bytes: 100, lm_head_read_bytes: 90, regions: vec![region(7, 50), region(0, 80)],
        mtp_region: Some(region(1, 40)), draft_head_region: Some(region(1, 30)), ..Default::default()
    };
    assert_eq!(inv.spine_resident_bytes(), 2390);
    inv.tied_embeddings = true;
    assert_eq!(inv.spine_resident_bytes(), 2300);
}

#[test]
fn sealed_tq4_verification_and_ram_based_spec_limits() -> Result<()> {
    let mut inv = ModelByteInventory {
        num_layers: 1, f16_kv_bytes_per_token: 64 << 10, tq4_kv_bytes_per_token: Some(16 << 10),
        arch_caps: ArchTuneCaps {
            topology_key: "test".into(),
            kv_quant_cap: KvQuantCap::SealedTq4 { supports_spec_verify: true },
            ..Default::default()
        },
        draft_head_region: Some(RegionWeightBytes { cycles: 1, dense_bytes: 4 * MIB, ..Default::default() }),
        draft_swa_kv_bytes_per_slot: 8 * MIB,
        ..Default::default()
    };
    let req = KnobSolveRequest {
        target_slots: 4, target_ctx: 32_768, spec_k: 3, prefill_scratch_bytes_per_token: 128 << 10,
        ..Default::default()
    };
    let solved = solve_knobs(&inv, &facts("Apple M3 Ultra", 6 * GIB), &req)?;
    assert_eq!(solved.kv_choice, KvChoice::Tq4);
    assert_eq!(solved.pool_budget_bytes, 6 * GIB - 4 * MIB);
    assert_eq!(solved.base_weight_step_bytes, 4 * MIB);
    assert_eq!((solved.slots, solved.spec_max_slots, solved.spec_max_ctx), (4, 3, 98_304));

    let tight = solve_knobs(&inv, &facts("Apple M4", 2560 * MIB), &req)?;
    assert_eq!((tight.spec_max_slots, tight.spec_max_ctx), (3, 32_768));
    for cap in [KvQuantCap::LegacyTq4, KvQuantCap::SealedTq4 { supports_spec_verify: false }] {
        inv.arch_caps.kv_quant_cap = cap;
        assert_eq!(solve_knobs(&inv, &facts("Apple M3 Ultra", 6 * GIB), &req)?.kv_choice, KvChoice::F16);
    }
    let no_spec = KnobSolveRequest { spec_k: 0, ..req };
    let solved = solve_knobs(&inv, &facts("Apple M3 Ultra", 6 * GIB), &no_spec)?;
    assert_eq!(solved.kv_choice, KvChoice::Tq4);
    assert_eq!((solved.spec_max_slots, solved.spec_max_ctx), (0, 0));
    assert_eq!(solved.pool_budget_bytes, 6 * GIB);
    Ok(())
}

#[test]
fn inkling2_loop_header_assigns_each_virtual_slot_its_ring_geometry() -> Result<()> {
    let inv = inventory("inkling2_loop", &[
        ("block_count", Value::U32(4)), ("attention.head_count_kv", Value::U32(2)),
        ("attention.key_length", Value::U32(128)), ("attention.sliding_window", Value::U32(512)),
        ("attention.sliding_window_pattern", Value::Array(ArrayValue::Bool(vec![false, true, true, false]))),
        ("loop.start", Value::U32(1)), ("loop.end", Value::U32(3)), ("loop.count", Value::U32(2)),
    ])?;
    assert!(inv.arch_caps.swa_storage_is_ring);
    assert_eq!((inv.arch_caps.global_layer_count, inv.arch_caps.swa_layer_count), (2, 4));
    assert_eq!(inv.kv_residency_bytes(4096, 1, KvChoice::F16, 1024), (2 * 4096 + 4 * 1536) * 1024);
    Ok(())
}

#[test]
fn solve_preserves_preflight_errors_for_invalid_requests_and_memory_failure() {
    let inv = ModelByteInventory {
        num_layers: 1, f16_kv_bytes_per_token: 64, resident_weight_bytes: 512, ..Default::default()
    };
    let req = KnobSolveRequest { target_slots: 1, target_ctx: 32, ..Default::default() };
    let message = |inv: &ModelByteInventory, facts: &Facts, req: &KnobSolveRequest| {
        match solve_knobs(inv, facts, req) {
            Err(Error::InvalidArgument(msg) | Error::Format(msg) | Error::Unsupported(msg)) => msg,
            other => panic!("expected a preflight sizing error, got {other:?}"),
        }
    };
    let roomy = facts("cpu", 4 * GIB);
    assert_eq!(message(&inv, &roomy, &KnobSolveRequest { target_slots: 0, ..req.clone() }),
        "preflight: target_slots must be >= 1");
    assert_eq!(message(&inv, &roomy, &KnobSolveRequest { target_ctx: 1, ..req.clone() }),
        "preflight: target_ctx must be >= 2");
    assert_eq!(message(&ModelByteInventory::default(), &roomy, &req),
        "preflight: missing KV geometry in model inventory (cannot size slots/context with zero KV bytes)");
    assert_eq!(message(&inv, &Facts::default(), &req),
        "preflight: unable to determine host memory budget for autotune");
    assert_eq!(message(&inv, &facts("cpu", 512), &req),
        "preflight: fixed residency (512 B) exceeds memory budget (512 B)");
    assert_eq!(message(&inv, &facts("cpu", 544), &KnobSolveRequest {
        prefill_scratch_bytes_per_token: 1, ..req.clone()
    }), "preflight: minimum prefill chunk scratch (64 B) exceeds pool budget (32 B)");
    assert_eq!(message(&inv, &facts("cpu", 544), &req),
        "preflight: neither F16 nor eligible TQ4 KV fits in pool budget (32 B) even after reducing slots/context");
}

#[test]
fn inkling2_hf_local_layers_follow_the_configured_loop_core() -> Result<()> {
    let dir = crate::tmp_path::TmpPath::dir("roofline", "inkling2");
    let config = r#"{
        "model_type":"inkling2_loop", "num_hidden_layers":4, "hidden_size":1024,
        "num_attention_heads":8, "num_key_value_heads":2, "head_dim":128,
        "sliding_window_size":512, "local_layer_ids":[1,2],
        "loop_config":{"core_start":1,"core_end":3,"num_passes":2}
    }"#;
    std::fs::write(dir.join("config.json"), config).map_err(|e| Error::Io(e.to_string()))?;
    let header = br#"{"model.embed_tokens.weight":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}}"#;
    let mut st = (header.len() as u64).to_le_bytes().to_vec();
    st.extend_from_slice(header);
    st.extend_from_slice(&[0; 2]);
    std::fs::write(dir.join("model.safetensors"), st).map_err(|e| Error::Io(e.to_string()))?;
    let inv = ModelByteInventory::from_path(&dir)?;
    assert!(inv.arch_caps.swa_storage_is_ring);
    assert_eq!((inv.arch_caps.global_layer_count, inv.arch_caps.swa_layer_count), (2, 4));
    assert_eq!(inv.kv_residency_bytes(4096, 1, KvChoice::F16, 1024), (2 * 4096 + 4 * 1536) * 1024);
    Ok(())
}
