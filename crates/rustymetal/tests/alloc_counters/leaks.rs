#![allow(clippy::unwrap_used, clippy::expect_used)] // tests/examples/tools may unwrap
#![deny(unsafe_code)]
//! Leak accounting (own test binary: the counters are process-wide).

use rustymetal::{Array, Device, alloc, live_nodes};

#[test]
fn graphs_buffers_and_host_memory_are_released() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for round in 0..50 {
        for dev in [Device::Gpu, Device::Cpu] {
            {
                let x: Vec<f32> = (0..10_000).map(|i| i as f32 * 0.001).collect();
                let a = Array::from_slice(&x, &[100, 100], dev).unwrap();
                let mut mem = kernels::metal::HostMem::zeroed(400).unwrap();
                mem.as_mut_slice::<f32>()[..100].copy_from_slice(&x[..100]);
                let b = Array::from_host_mem(mem, &[100], dev).unwrap();
                let c = ((&a.t() + &b) * a.clone()).exp().sum(-1);
                let v = c.to_vec().unwrap();
                assert_eq!(v.len(), 100);
                // an unevaluated graph must also free cleanly
                let _dangling = (&c + &c).sum(0);
                // device moves (view nodes) must not leak either
                let _moved = c.on(Device::Cpu).on(Device::Gpu);
            }
        }
        if round == 0 {
            assert!(alloc::cached_bytes() > 0, "pool should be reusing buffers");
        }
    }
    // A deep chain must drop without stack overflow.
    {
        let mut x = Array::from_slice(&[1.0], &[1], Device::Gpu).unwrap();
        for _ in 0..200_000 {
            x = &x + &x;
        }
    }
    // Streamed `PleTable` (`PlePrefetchPool` + `PleRowCache2Q`) and mapped `PleTable` must join
    // workers, unmap files, and release all graph nodes, Metal buffers, and HostMem on drop.
    {
        use rustymetal::Dtype;
        use rustymetal::gguf::GgmlType;
        use rustymetal::offload::OffloadWeightFormat;
        use rustymetal::ple_store::PleTensorDescriptor;
        use rustymetal::qwen4::{PleConfig, PleTable};

        let (rows, cols) = (32usize, 32usize);
        let rb = 34usize; // 1 Q8_0 block of 32 elements
        let mut raw = Vec::with_capacity(rows * rb);
        for r in 0..rows {
            raw.extend_from_slice(&0x3c00u16.to_le_bytes());
            for c in 0..32 {
                raw.push(((r * 7 + c * 3) & 0x7f) as u8);
            }
        }
        let path = std::env::temp_dir().join(format!("rustymetal-leaks-ple-{}.bin", std::process::id()));
        std::fs::write(&path, &raw).unwrap();
        let cfg = PleConfig {
            layer: 0,
            ngram_size: 2,
            heads_per_ngram: 1,
            head_dim: cols,
            conv_kernel: 1,
            eos_token_id: 0,
            layer_multipliers: vec![0x9e37_79b9_7f4a_7c15, 0xbf58_476d_1ce4_e5b9],
            head_offsets: vec![0],
            head_vocab_sizes: vec![rows as u64],
        };
        let desc = PleTensorDescriptor {
            table_id: 0,
            tensor_name: "per_layer_token_embd.weight".into(),
            shard_path: path.clone(),
            data_offset: 0,
            rows,
            cols,
            row_bytes: rb,
            format: OffloadWeightFormat::Gguf(rustymetal::GgufFormat::Q8_0),
            scale: None,
            has_scale_tensor: false,
        };
        let streamed = PleTable::from_streamed_descriptor(desc, 256, Dtype::BF16, u64::MAX).unwrap();
        let mapped = PleTable::from_mapped_file(&path, 0, rows, cols, GgmlType::Q8_0, None).unwrap();
        for step in 0..16u32 {
            let toks = [step % 16, (step * 3 + 1) % 16];
            for dev in [Device::Gpu, Device::Cpu] {
                let s = streamed.gather(&[], &toks, 1, &cfg, Dtype::BF16, dev).unwrap();
                let m = mapped.gather(&[], &toks, 1, &cfg, Dtype::BF16, dev).unwrap();
                assert_eq!(s.to_bits().unwrap(), m.to_bits().unwrap());
            }
        }
        drop((streamed, mapped));
        std::fs::remove_file(&path).ok();
    }
    // Slice 2 `MoeOffloadStore` (Rung 2 decode, chunked S=16, prefill S=32 Opt A & Opt B) must
    // join its prefill worker and release all Unpooled HostMem, Metal buffers, and graph nodes.
    {
        use rustymetal::moe_store::{
            ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource,
            ComponentSpec, LookaheadConfig, LookaheadRouterWeights, MoeOffloadStore,
            MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
            build_logical_schedule, dispatch_arch,
        };
        use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
        use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 32usize);
        let fmt = OffloadWeightFormat::Gguf(rustymetal::GgufFormat::Q8_0);
        let s_gu = ComponentSpec::from_format("gu", fmt, inter, d).unwrap();
        let s_dn = ComponentSpec::from_format("dn", fmt, d, inter).unwrap();
        let decode_planes = (s_gu.plane_count() + s_dn.plane_count()) as isize;
        let raw_gu = vec![0x01u8; s_gu.raw_expert_bytes * e];
        let raw_dn = vec![0x01u8; s_dn.raw_expert_bytes * e];
        let p_gu = std::env::temp_dir().join(format!("rustymetal-leaks-moe-gu-{}.bin", std::process::id()));
        let p_dn = std::env::temp_dir().join(format!("rustymetal-leaks-moe-dn-{}.bin", std::process::id()));
        std::fs::write(&p_gu, &raw_gu).unwrap();
        std::fs::write(&p_dn, &raw_dn).unwrap();
        let f_gu: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&p_gu, 0, 0).unwrap());
        let f_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&p_dn, 0, 0).unwrap());
        for opt_a in [true, false] {
            for dev in [Device::Gpu, Device::Cpu] {
                for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
                    let layers: Vec<PhysicalMoeLayerDesc> = (0..2u16)
                        .map(|phys_layer| PhysicalMoeLayerDesc {
                            phys_layer,
                            topology: MoeTopologyKind::SplitGateUpDown,
                            visit_count_per_forward: 1,
                            num_experts: e,
                            top_k,
                            components: vec![
                                ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&f_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                                ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: Arc::clone(&f_gu), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                                ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&f_dn), source_id: 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                            ],
                        })
                        .collect();
                    let bank_bytes = layers[0].aligned_bank_bytes().unwrap();
                    let mut pools: BTreeMap<ComponentPoolKey, ComponentPoolAllocation> = BTreeMap::new();
                    for s in [s_gu, s_dn] {
                        pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 6, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
                    }
                    let plan = PartitionedMoePlan {
                        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
                        component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                        max_layer_arena_bytes: bank_bytes,
                        prefill_mode: if opt_a { PrefillStagingMode::OptATwoGpuBanks { bank_bytes } } else { PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } },
                        total_pool_bytes: 0,
                    };
                    let la_cfg = (rung == OffloadRung::HybridMoePool && opt_a).then(|| {
                        let mut routers = BTreeMap::new();
                        routers.insert(1u16, LookaheadRouterWeights::from_f32(e, d, vec![0.1f32; e * d]));
                        let sched = build_logical_schedule(2, &[0u16, 1].into_iter().collect(), None);
                        let mut cfg = LookaheadConfig::new(sched, routers);
                        cfg.staging_budget_bytes = 8 * 1024 * 1024;
                        cfg
                    });
                    let store = MoeOffloadStore::new_with_lookahead(rung, layers, &plan, dev, la_cfg).unwrap();
                    let h0 = store.handle_for(0, ComponentRole::Down).unwrap();
                    let h1 = store.handle_for(1, ComponentRole::Down).unwrap();
                    if rung == OffloadRung::HybridMoePool {
                        // Construction allocates the decode component planes only.
                        assert_eq!(
                            kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                            decode_planes,
                        );
                    }
                    for s in [1usize, 16, 32, 1] {
                        let hb = Array::from_slice(&vec![0.1f32; s * top_k * d], &[s, top_k, d], dev).unwrap().astype(rustymetal::Dtype::BF16);
                        let idx_v: Vec<u32> = (0..s * top_k).map(|i| (i % e) as u32).collect();
                        let idx = Array::from_indices(&idx_v, &[s, top_k], dev).unwrap();
                        let out0 = dispatch_arch::run_sparse_moe(&h0, &hb, &idx, rustymetal::MatmulImpl::Exact, rustymetal::MatmulImpl::Exact, [None, None, None]).unwrap();
                        let out1 = dispatch_arch::run_sparse_moe(&h1, &out0, &idx, rustymetal::MatmulImpl::Exact, rustymetal::MatmulImpl::Exact, [None, None, None]).unwrap();
                        let _ = out1.to_bits().unwrap();
                        drop((hb, idx, out0, out1));
                        if rung == OffloadRung::HybridMoePool {
                            let want_hm = if s >= 32 { if opt_a { 2 } else { 1 } } else { decode_planes };
                            assert_eq!(
                                kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed),
                                want_hm,
                                "decode pools & prefill banks must be mutually exclusive (s={s}, opt_a={opt_a}, dev={dev:?})"
                            );
                        }
                    }
                    drop((h0, h1, store));
                }
            }
        }
        drop((f_gu, f_dn));
        std::fs::remove_file(&p_gu).ok();
        std::fs::remove_file(&p_dn).ok();
    }
    assert_eq!(live_nodes(), 0, "graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "array storage leaked");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0);
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "zero-copy host memory leaked");
    assert_eq!(kernels::metal::HOSTMEM_MAPPED_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "mapped host memory leaked");
}

#[test]
fn multimodal_text_video_audio_20_rounds_zero_leak_and_zero_kv() {
    use rustymetal::audio::{MAX_SAMPLES, encode_pcm16_wav_16k};
    use rustymetal::embed::{
        EmbedOptions, EmbedPooling, MediaSpan, concat_frame_embeds, embed_inputs_embeds,
        embed_tokens, expand_media_placeholders,
    };
    use rustymetal::gguf::{ArrayValue, GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    use rustymetal::mmproj::Modality;
    use rustymetal::nn::{Config, LlamaModel, Weights};
    use rustymetal::tokenizer::Tokenizer;
    use rustymetal::ExecMode;
    use std::collections::HashMap;

    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let base_live_bytes = alloc::live_bytes();
    let dir = std::env::temp_dir().join(format!("rustymetal-mm-leaks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let vis_path = dir.join("vis.gguf");
    let aud_path = dir.join("aud.gguf");
    let pack = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let det = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|k| ((k as f32) * 0.13 + s).sin() * 0.1).collect() };

    {
        let (e, ff, p) = (16usize, 32usize, 4usize);
        let ts: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("v.patch_embd.weight", vec![p, p, 3, e], det(p * p * 3 * e, 0.1)),
            ("v.patch_embd.bias", vec![e], det(e, 0.2)),
            ("v.position_embd.weight", vec![e, 4], det(e * 4, 0.3)),
            ("v.blk.0.ln1.weight", vec![e], vec![1.0; e]),
            ("v.blk.0.ln1.bias", vec![e], vec![0.0; e]),
            ("v.blk.0.attn_qkv.weight", vec![e, 3 * e], det(e * 3 * e, 0.4)),
            ("v.blk.0.attn_qkv.bias", vec![3 * e], vec![0.0; 3 * e]),
            ("v.blk.0.attn_out.weight", vec![e, e], det(e * e, 0.5)),
            ("v.blk.0.attn_out.bias", vec![e], vec![0.0; e]),
            ("v.blk.0.ln2.weight", vec![e], vec![1.0; e]),
            ("v.blk.0.ln2.bias", vec![e], vec![0.0; e]),
            ("v.blk.0.ffn_up.weight", vec![e, ff], det(e * ff, 0.6)),
            ("v.blk.0.ffn_up.bias", vec![ff], vec![0.0; ff]),
            ("v.blk.0.ffn_down.weight", vec![ff, e], det(ff * e, 0.7)),
            ("v.blk.0.ffn_down.bias", vec![e], vec![0.0; e]),
            ("v.post_ln.weight", vec![e], vec![1.0; e]),
            ("v.post_ln.bias", vec![e], vec![0.0; e]),
            ("mm.0.weight", vec![4 * e, 4 * e], det(16 * e * e, 0.8)),
            ("mm.0.bias", vec![4 * e], vec![0.0; 4 * e]),
            ("mm.2.weight", vec![4 * e, e], det(4 * e * e, 0.9)),
            ("mm.2.bias", vec![e], vec![0.0; e]),
        ];
        let md = vec![
            ("general.architecture".into(), Value::String("clip".into())),
            ("clip.has_vision_encoder".into(), Value::Bool(true)),
            ("clip.vision.projector_type".into(), Value::String("qwen3vl_merger".into())),
            ("clip.vision.patch_size".into(), Value::U32(p as u32)),
            ("clip.vision.embedding_length".into(), Value::U32(e as u32)),
            ("clip.vision.feed_forward_length".into(), Value::U32(ff as u32)),
            ("clip.vision.block_count".into(), Value::U32(1)),
            ("clip.vision.attention.head_count".into(), Value::U32(2)),
            ("clip.vision.projection_dim".into(), Value::U32(e as u32)),
            ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
            ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5; 3]))),
            ("clip.vision.image_min_pixels".into(), Value::U32(64)),
            ("clip.vision.image_max_pixels".into(), Value::U32(64)),
        ];
        let specs: Vec<TensorSpec> = ts.iter().map(|(n, d, _)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: d.clone() }).collect();
        let mut w = GgufWriter::new(std::fs::File::create(&vis_path).unwrap(), &md, specs).unwrap();
        for (_, _, vals) in &ts { w.write_tensor(&pack(vals)).unwrap(); }
        w.finish().unwrap();
    }
    {
        let (e, ff) = (16usize, 32usize);
        let ts: Vec<(&str, Vec<usize>, Vec<f32>)> = vec![
            ("a.conv1d.0.weight", vec![3, 128, e], det(e * 128 * 3, 0.1)),
            ("a.conv1d.0.bias", vec![e], vec![0.0; e]),
            ("a.conv1d.1.weight", vec![3, e, e], det(e * e * 3, 0.2)),
            ("a.conv1d.1.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.ln1.weight", vec![e], vec![1.0; e]),
            ("a.blk.0.ln1.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.attn_q.weight", vec![e, e], det(e * e, 0.3)),
            ("a.blk.0.attn_q.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.attn_k.weight", vec![e, e], det(e * e, 0.4)),
            ("a.blk.0.attn_v.weight", vec![e, e], det(e * e, 0.5)),
            ("a.blk.0.attn_v.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.attn_out.weight", vec![e, e], det(e * e, 0.6)),
            ("a.blk.0.attn_out.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.ln2.weight", vec![e], vec![1.0; e]),
            ("a.blk.0.ln2.bias", vec![e], vec![0.0; e]),
            ("a.blk.0.ffn_up.weight", vec![e, ff], det(e * ff, 0.7)),
            ("a.blk.0.ffn_up.bias", vec![ff], vec![0.0; ff]),
            ("a.blk.0.ffn_down.weight", vec![ff, e], det(ff * e, 0.8)),
            ("a.blk.0.ffn_down.bias", vec![e], vec![0.0; e]),
            ("a.post_ln.weight", vec![e], vec![1.0; e]),
            ("a.post_ln.bias", vec![e], vec![0.0; e]),
            ("mm.a.0.weight", vec![e, e], det(e * e, 0.9)),
            ("mm.a.0.bias", vec![e], vec![0.0; e]),
        ];
        let md = vec![
            ("general.architecture".into(), Value::String("clip".into())),
            ("clip.has_audio_encoder".into(), Value::Bool(true)),
            ("clip.audio.projector_type".into(), Value::String("qwen2.5o".into())),
            ("clip.audio.embedding_length".into(), Value::U32(e as u32)),
            ("clip.audio.attention.head_count".into(), Value::U32(2)),
            ("clip.audio.feed_forward_length".into(), Value::U32(ff as u32)),
            ("clip.audio.block_count".into(), Value::U32(1)),
            ("clip.audio.projection_dim".into(), Value::U32(e as u32)),
            ("clip.audio.num_mel_bins".into(), Value::U32(128)),
            ("clip.audio.n_window".into(), Value::U32(100)),
            ("clip.audio.stack_factor".into(), Value::U32(2)),
        ];
        let specs: Vec<TensorSpec> = ts.iter().map(|(n, d, _)| TensorSpec { name: (*n).into(), ty: GgmlType::F32, dims: d.clone() }).collect();
        let mut w = GgufWriter::new(std::fs::File::create(&aud_path).unwrap(), &md, specs).unwrap();
        for (_, _, vals) in &ts { w.write_tensor(&pack(vals)).unwrap(); }
        w.finish().unwrap();
    }

    let tok_json = r###"{"version":"1.0","added_tokens":[{"id":10,"content":"<|vision_start|>","special":true},{"id":11,"content":"<|image_pad|>","special":true},{"id":12,"content":"<|vision_end|>","special":true},{"id":13,"content":"<|audio_bos|>","special":true},{"id":14,"content":"<|AUDIO|>","special":true},{"id":15,"content":"<|audio_eos|>","special":true}],"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,"vocab":{"[PAD]":0,"[CLS]":1,"[SEP]":2,"[UNK]":3,"hi":4,"<|vision_start|>":10,"<|image_pad|>":11,"<|vision_end|>":12,"<|audio_bos|>":13,"<|AUDIO|>":14,"<|audio_eos|>":15}}}"###;
    let tok = Tokenizer::from_json(&rustymetal::json::parse_bytes(tok_json.as_bytes()).unwrap()).unwrap();
    // 8x8 24-bit BMP (1 merged token per frame) & full 30s WAV (480,000 samples -> 750 tokens) + 100 ms WAV
    let mut bmp = vec![0u8; 54 + 8 * 8 * 3];
    let bmp_len = bmp.len() as u32;
    bmp[0..2].copy_from_slice(b"BM");
    bmp[2..6].copy_from_slice(&bmp_len.to_le_bytes());
    bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
    bmp[14..18].copy_from_slice(&40u32.to_le_bytes());
    bmp[18..22].copy_from_slice(&8i32.to_le_bytes());
    bmp[22..26].copy_from_slice(&8i32.to_le_bytes());
    bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
    bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
    let wav_30s = encode_pcm16_wav_16k(&vec![0.0f32; MAX_SAMPLES]);
    let wav_short = encode_pcm16_wav_16k(&vec![0.05f32; 1600]);

    for dev in [Device::Gpu, Device::Cpu] {
        let (v, d, h, hd, inter) = (32usize, 16usize, 2usize, 8usize, 32usize);
        let mut map = HashMap::new();
        let arr = |vals: Vec<f32>, shape: &[usize]| Array::from_slice(&vals, shape, dev).unwrap();
        map.insert("model.embed_tokens.weight".into(), arr(det(v * d, 0.1), &[v, d]));
        map.insert("model.norm.weight".into(), arr(vec![1.0; d], &[d]));
        map.insert("model.layers.0.input_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
        map.insert("model.layers.0.post_attention_layernorm.weight".into(), arr(vec![1.0; d], &[d]));
        for (k, s) in [("q", 0.2), ("k", 0.3), ("v", 0.4), ("o", 0.5)] {
            map.insert(format!("model.layers.0.self_attn.{k}_proj.weight"), arr(det(d * d, s), &[d, d]));
        }
        map.insert("model.layers.0.mlp.gate_proj.weight".into(), arr(det(inter * d, 0.6), &[inter, d]));
        map.insert("model.layers.0.mlp.up_proj.weight".into(), arr(det(inter * d, 0.7), &[inter, d]));
        map.insert("model.layers.0.mlp.down_proj.weight".into(), arr(det(d * inter, 0.8), &[d, inter]));
        let cfg = Config {
            hidden_size: d, num_layers: 1, num_heads: h, num_kv_heads: h, head_dim: hd,
            intermediate_size: inter, vocab_size: v, rms_norm_eps: 1e-6, rope_theta: 1_000_000.0,
            rope_scaling: rustymetal::rope::Scaling::None, tie_word_embeddings: Some(true),
            quantization: None, moe: None, hybrid: None, language_model_prefix: false,
            layer_attn: None, attn_temp_scale: None, sliding_window: None,
        };
        let mut model = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap();
        model.max_position_embeddings = Some(1024);
        let _ = rustymetal::vision::attach(&mut model, &tok, &vis_path, ExecMode::Exact, (None, None)).unwrap();
        let store = rustymetal::audio::attach(&mut model, &tok, &aud_path, ExecMode::Exact).unwrap();
        let opts = EmbedOptions { pooling: EmbedPooling::Last, dimensions: None, normalize: true };
        let raw_mm = tok.encode("hi <|vision_start|><|image_pad|><|vision_end|> <|audio_bos|><|AUDIO|><|audio_eos|>", true).unwrap();

        for round in 0..20usize {
            // 1. Text-only zero-KV embed
            let vt = embed_tokens(&model, &[4, 4, 4], opts).unwrap();
            assert_eq!(vt.len(), d);
            // 2. 32-frame video + audio (full 30s WAV on rounds 0 & 19; 100 ms WAV on intermediate rounds)
            let wav = if round == 0 || round == 19 { &wav_30s } else { &wav_short };
            let n_aud = store.plan_audio(wav).unwrap();
            let (toks, sp) = expand_media_placeholders(
                &raw_mm, Some(store.marker_ids()), store.audio_marker_ids(),
                &[(Modality::Vision, 32), (Modality::Audio, n_aud)], 1024,
            ).unwrap();
            let mut frames = Vec::with_capacity(32);
            for _ in 0..32 {
                let (mut p, _) = store.prepare(&bmp).unwrap();
                store.ensure(&mut p).unwrap();
                frames.push(p);
            }
            let frefs: Vec<&Array> = frames.iter().map(|f| &f.entry.as_ref().unwrap().embeds).collect();
            let vid = concat_frame_embeds(&frefs).unwrap();
            let (mut pa, _) = store.prepare_audio(wav).unwrap();
            store.ensure_audio(&mut pa).unwrap();
            let aud = &pa.entry.as_ref().unwrap().embeds;
            let vm = embed_inputs_embeds(&model, &toks, &[
                MediaSpan { modality: Modality::Vision, start: sp[0].1, end: sp[0].2, embeds: &vid },
                MediaSpan { modality: Modality::Audio, start: sp[1].1, end: sp[1].2, embeds: aud },
            ], opts).unwrap();
            assert_eq!(vm.len(), d);
        }
        drop((store, model));
    }
    std::fs::remove_dir_all(&dir).ok();
    assert_eq!(live_nodes(), 0, "multimodal graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "multimodal array storage leaked");
    assert_eq!(alloc::live_bytes(), base_live_bytes, "multimodal live_bytes delta != 0");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0, "multimodal pooled cache not drained");
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "multimodal HostMem leaked");
    assert_eq!(kernels::metal::HOSTMEM_MAPPED_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "multimodal mapped HostMem leaked");
}

#[test]
fn extent_split_bucket_and_collapse_drop_releases_metal_buffers() {
    use rustymetal::moe::{Experts, SplitExperts, combine_experts};
    use rustymetal::{Dtype, MatmulImpl};

    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    alloc::clear_cache();
    let base_live_bytes = alloc::live_bytes();
    {
        let (e_core, e_ext, n, k, t, top_k) = (4usize, 2usize, 16usize, 32usize, 3usize, 2usize);
        let core_w = Array::from_slice(&vec![0.05f32; e_core * n * k], &[e_core, n, k], Device::Gpu).unwrap();
        let ext_f32 = Array::from_slice(&vec![0.07f32; e_ext * n * k], &[e_ext, n, k], Device::Gpu).unwrap();
        let ext_bf16 = ext_f32.try_astype(Dtype::BF16).unwrap();
        let x = Array::from_slice(&vec![0.1f32; t * top_k * k], &[t, top_k, k], Device::Gpu).unwrap();
        let idx = Array::from_indices(&[0u32, 3, 2, 4, 4, 5], &[t, top_k], Device::Gpu).unwrap();

        let split = SplitExperts::new(Experts::Dense { w: core_w.clone() }, Experts::Dense { w: ext_bf16 }, Device::Gpu).unwrap();
        let y_split = split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_vec().unwrap();
        assert!(y_split.iter().all(|v| v.is_finite()));

        let (collapsed, ok) = combine_experts(Experts::Dense { w: core_w }, Experts::Dense { w: ext_f32 }, Device::Gpu).unwrap();
        assert!(ok);
        let y_one = collapsed.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_vec().unwrap();
        assert!(y_one.iter().all(|v| v.is_finite()));
    }
    assert_eq!(live_nodes(), 0, "extent graph nodes leaked");
    assert_eq!(alloc::live_buffers(), 0, "extent Metal/array buffers leaked");
    assert_eq!(alloc::live_bytes(), base_live_bytes, "extent live_bytes delta != 0");
    alloc::clear_cache();
    assert_eq!(alloc::cached_bytes(), 0, "extent pooled cache not drained");
    assert_eq!(kernels::metal::HOSTMEM_LIVE.load(std::sync::atomic::Ordering::Relaxed), 0, "extent HostMem leaked");
}
