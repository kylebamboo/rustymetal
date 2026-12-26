#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
#![deny(unsafe_code)]
//! Slice 3 Fix Packet regression tests (`attach_model_lookahead`, LFM2-MoE `2*k+1 -> k` mapping,
//! lazy `BF16 -> F32` `try_astype` router evaluation, `RX_MOE_LOOKAHEAD=0` opt-out, and
//! `LookaheadStagingPool` cap clamp / duplicate `used_bytes` / `abandon()` cursor reset).

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::moe::Experts;
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentRole, ComponentSource, ComponentSpec, LookaheadConfig,
    LookaheadRouterWeights, LookaheadStagingPool, MAX_STAGING_POOL_BYTES, MoeOffloadStore,
    MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
    build_logical_schedule, dispatch_arch,
};
use rustymetal::nemotron_h::NhMixer;
use rustymetal::nn::FeedForward;
use rustymetal::offload::{OffloadMode, OffloadOptions, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::RandomAccessBlob;
use rustymetal::{Array, Device, Dtype, MatmulImpl};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use tmp_path::TmpPath;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect()
}

fn pattern_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed;
    (0..n).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((s >> 32) as i32 as f32) / (i32::MAX as f32)) * scale
    }).collect()
}

fn write_synth_lfm2_moe_gguf(path: &Path) {
    // 4 GGUF layers (`CCAC`): blk.0 dense, blk.1..=3 MoE (so nh.layers has 8 NhBlocks, with
    // nh.layers[3], nh.layers[5], nh.layers[7] holding Ffn(Moe) for phys_layer 1, 2, 3).
    let (v, d, nh, nkv, hd, k_conv, e, top_k, ff, fe) = (32, 32, 4, 2, 8, 3, 6, 2, 32, 32);
    let layers = "CCAC";
    let kv: Vec<u32> = layers.chars().map(|c| if c == 'A' { nkv as u32 } else { 0 }).collect();
    let md = vec![
        ("general.architecture".into(), Value::String("lfm2moe".into())),
        ("lfm2moe.block_count".into(), Value::U32(4)),
        ("lfm2moe.context_length".into(), Value::U32(64)),
        ("lfm2moe.embedding_length".into(), Value::U32(d as u32)),
        ("lfm2moe.feed_forward_length".into(), Value::U32(ff as u32)),
        ("lfm2moe.attention.head_count".into(), Value::U32(nh as u32)),
        ("lfm2moe.attention.head_count_kv".into(), Value::Array(ArrayValue::U32(kv))),
        ("lfm2moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
        ("lfm2moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("lfm2moe.shortconv.l_cache".into(), Value::U32(k_conv as u32)),
        ("lfm2moe.vocab_size".into(), Value::U32(v as u32)),
        ("lfm2moe.expert_count".into(), Value::U32(e as u32)),
        ("lfm2moe.expert_used_count".into(), Value::U32(top_k as u32)),
        ("lfm2moe.expert_feed_forward_length".into(), Value::U32(fe as u32)),
        ("lfm2moe.leading_dense_block_count".into(), Value::U32(1)),
        ("lfm2moe.expert_gating_func".into(), Value::U32(2)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut specs = Vec::new();
    let mut data = Vec::new();
    let mut push_f32 = |name: String, shape: &[usize], seed: u64, scale: f32, bias: f32| {
        let vals: Vec<f32> = pattern_f32(shape.iter().product(), seed, scale).into_iter().map(|x| x + bias).collect();
        specs.push(TensorSpec { name, ty: GgmlType::F32, dims: shape.iter().rev().copied().collect() });
        data.push(f32_bytes(&vals));
    };
    push_f32("token_embd.weight".into(), &[v, d], 1, 0.3, 0.0);
    push_f32("token_embd_norm.weight".into(), &[d], 2, 0.1, 1.0);
    for (i, ch) in layers.chars().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        let b = (i as u64 + 1) * 100;
        push_f32(p("attn_norm.weight"), &[d], b + 1, 0.1, 1.0);
        if ch == 'C' {
            push_f32(p("shortconv.in_proj.weight"), &[3 * d, d], b + 2, 0.15, 0.0);
            push_f32(p("shortconv.out_proj.weight"), &[d, d], b + 3, 0.15, 0.0);
            push_f32(p("shortconv.conv.weight"), &[d, k_conv], b + 4, 0.2, 0.0);
        } else {
            push_f32(p("attn_q.weight"), &[nh * hd, d], b + 2, 0.15, 0.0);
            push_f32(p("attn_k.weight"), &[nkv * hd, d], b + 3, 0.15, 0.0);
            push_f32(p("attn_v.weight"), &[nkv * hd, d], b + 4, 0.15, 0.0);
            push_f32(p("attn_output.weight"), &[d, nh * hd], b + 5, 0.15, 0.0);
            push_f32(p("attn_q_norm.weight"), &[hd], b + 6, 0.1, 1.0);
            push_f32(p("attn_k_norm.weight"), &[hd], b + 7, 0.1, 1.0);
        }
        push_f32(p("ffn_norm.weight"), &[d], b + 8, 0.1, 1.0);
        if i == 0 {
            push_f32(p("ffn_gate.weight"), &[ff, d], b + 9, 0.15, 0.0);
            push_f32(p("ffn_up.weight"), &[ff, d], b + 10, 0.15, 0.0);
            push_f32(p("ffn_down.weight"), &[d, ff], b + 11, 0.15, 0.0);
        } else {
            push_f32(p("ffn_gate_inp.weight"), &[e, d], b + 12, 0.2, 0.0);
            push_f32(p("exp_probs_b.bias"), &[e], b + 13, 0.1, 0.0);
            push_f32(p("ffn_gate_exps.weight"), &[e, fe, d], b + 14, 0.15, 0.0);
            push_f32(p("ffn_up_exps.weight"), &[e, fe, d], b + 15, 0.15, 0.0);
            push_f32(p("ffn_down_exps.weight"), &[e, d, fe], b + 16, 0.15, 0.0);
        }
    }
    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for buf in &data { w.write_tensor(buf).unwrap(); }
    w.finish().unwrap();
}

fn write_synth_qwen3moe_lazy_router_gguf(path: &Path) {
    // `token_embd.weight` is F32 (act = F32), while `blk.{0,1}.ffn_gate_inp.weight` is BF16!
    // `load_standard_model` therefore creates lazy `State::Pending` `BF16 -> F32` `try_astype` router weights.
    let (v, d, nh, hd, e, top_k, fe) = (32, 32, 2, 16, 6, 2, 32);
    let md = vec![
        ("general.architecture".into(), Value::String("qwen3moe".into())),
        ("qwen3moe.block_count".into(), Value::U32(2)),
        ("qwen3moe.context_length".into(), Value::U32(64)),
        ("qwen3moe.embedding_length".into(), Value::U32(d as u32)),
        ("qwen3moe.feed_forward_length".into(), Value::U32(fe as u32)),
        ("qwen3moe.expert_feed_forward_length".into(), Value::U32(fe as u32)),
        ("qwen3moe.expert_count".into(), Value::U32(e as u32)),
        ("qwen3moe.expert_used_count".into(), Value::U32(top_k as u32)),
        ("qwen3moe.attention.head_count".into(), Value::U32(nh as u32)),
        ("qwen3moe.attention.head_count_kv".into(), Value::U32(nh as u32)),
        ("qwen3moe.attention.key_length".into(), Value::U32(hd as u32)),
        ("qwen3moe.attention.value_length".into(), Value::U32(hd as u32)),
        ("qwen3moe.rope.freq_base".into(), Value::F32(10000.0)),
        ("qwen3moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-6)),
        ("tokenizer.ggml.tokens".into(), Value::Array(ArrayValue::String((0..v).map(|i| format!("t{i}")).collect()))),
    ];
    let mut specs = Vec::new();
    let mut data = Vec::new();
    let mut push = |name: String, ty: GgmlType, shape: &[usize], seed: u64, scale: f32, bias: f32| {
        let vals: Vec<f32> = pattern_f32(shape.iter().product(), seed, scale).into_iter().map(|x| x + bias).collect();
        specs.push(TensorSpec { name, ty, dims: shape.iter().rev().copied().collect() });
        data.push(if ty == GgmlType::BF16 { bf16_bytes(&vals) } else { f32_bytes(&vals) });
    };
    push("token_embd.weight".into(), GgmlType::F32, &[v, d], 11, 0.3, 0.0);
    push("output_norm.weight".into(), GgmlType::F32, &[d], 12, 0.1, 1.0);
    push("output.weight".into(), GgmlType::F32, &[v, d], 13, 0.2, 0.0);
    for i in 0..2usize {
        let p = |s: &str| format!("blk.{i}.{s}");
        let b = (i as u64 + 1) * 200;
        push(p("attn_norm.weight"), GgmlType::F32, &[d], b + 1, 0.1, 1.0);
        push(p("attn_q.weight"), GgmlType::F32, &[nh * hd, d], b + 2, 0.15, 0.0);
        push(p("attn_k.weight"), GgmlType::F32, &[nh * hd, d], b + 3, 0.15, 0.0);
        push(p("attn_v.weight"), GgmlType::F32, &[nh * hd, d], b + 4, 0.15, 0.0);
        push(p("attn_output.weight"), GgmlType::F32, &[d, nh * hd], b + 5, 0.15, 0.0);
        push(p("attn_q_norm.weight"), GgmlType::F32, &[hd], b + 6, 0.1, 1.0);
        push(p("attn_k_norm.weight"), GgmlType::F32, &[hd], b + 7, 0.1, 1.0);
        push(p("ffn_norm.weight"), GgmlType::F32, &[d], b + 8, 0.1, 1.0);
        // BF16 router weight in an F32-activation GGUF -> lazy `State::Pending` `try_astype(F32)`!
        push(p("ffn_gate_inp.weight"), GgmlType::BF16, &[e, d], b + 9, 0.25, 0.0);
        push(p("ffn_gate_exps.weight"), GgmlType::BF16, &[e, fe, d], b + 10, 0.15, 0.0);
        push(p("ffn_up_exps.weight"), GgmlType::BF16, &[e, fe, d], b + 11, 0.15, 0.0);
        push(p("ffn_down_exps.weight"), GgmlType::BF16, &[e, d, fe], b + 12, 0.15, 0.0);
    }
    let mut w = GgufWriter::new(File::create(path).unwrap(), &md, specs).unwrap();
    for buf in &data { w.write_tensor(buf).unwrap(); }
    w.finish().unwrap();
}

#[test]
fn lfm2_moe_router_attachment_maps_odd_nh_blocks_to_phys_layer_with_hop_1() {
    let dir = TmpPath::dir("rustymetal-la-lfm2", "attach");
    let path = dir.join("lfm2moe.gguf");
    write_synth_lfm2_moe_gguf(&path);

    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let res_opts = OffloadOptions { mode: OffloadMode::None, ..OffloadOptions::default() };
    let g_off = Gguf::open_with_offload(&path, Device::Gpu, &off_opts).unwrap();
    let g_res = Gguf::open_with_offload(&path, Device::Gpu, &res_opts).unwrap();
    let m_off = g_off.load_model_with_offload(GgufLoadOptions::default(), &off_opts).unwrap();
    let m_res = g_res.load_model_with_offload(GgufLoadOptions::default(), &res_opts).unwrap();

    // Verify LFM2 NhBlocks 3, 5, 7 map to phys_layer 1, 2, 3 and attach lookahead across hops 1->2 and 2->3.
    let nh = m_off.nemotron_h.as_ref().unwrap();
    assert_eq!(nh.layers.len(), 8);
    let mut store_opt = None;
    for k in 1..=3usize {
        let NhMixer::Ffn(FeedForward::Moe(moe)) = &nh.layers[2 * k + 1].mixer else { panic!("expected Moe at {}", 2 * k + 1) };
        let Experts::Offloaded(h) = &moe.down else { panic!("expected Offloaded at blk.{k}") };
        assert_eq!(h.phys_layer, k as u16);
        store_opt = Some(Arc::clone(&h.store));
    }
    let store = store_opt.unwrap();
    assert!(store.lookahead_stats().is_some(), "LFM2-MoE lookahead must attach");

    let y_off = m_off.forward(&[3], &mut m_off.new_cache(), true).unwrap();
    let y_res = m_res.forward(&[3], &mut m_res.new_cache(), true).unwrap();
    assert_eq!(y_off.to_bits().unwrap(), y_res.to_bits().unwrap(), "LFM2-MoE lookahead 0-ULP mismatch");
    let st = store.lookahead_stats().unwrap();
    // 2 hop-1 transitions (blk.1 -> blk.2 and blk.2 -> blk.3), each dispatching base_k=2 candidates -> 4 predictions!
    assert_eq!(
        st.predictions_dispatched, 4,
        "expected both hop-1 transitions (blk.1->blk.2 and blk.2->blk.3) to dispatch 2 predictions each: {st:?}"
    );
    assert_eq!(st.staged_hits + st.staged_misses, 4, "both target layers must observe their dispatched predictions: {st:?}");
}

#[test]
fn lazy_bf16_to_f32_router_attaches_and_rx_moe_lookahead_zero_opts_out() {
    let dir = TmpPath::dir("rustymetal-la-lazy", "attach");
    let path = dir.join("qwen3moe_bf16_router.gguf");
    write_synth_qwen3moe_lazy_router_gguf(&path);

    let off_opts = OffloadOptions { mode: OffloadMode::Moe, moe_cache_mib: 4, ..OffloadOptions::default() };
    let res_opts = OffloadOptions { mode: OffloadMode::None, ..OffloadOptions::default() };
    let g_off = Gguf::open_with_offload(&path, Device::Gpu, &off_opts).unwrap();
    let g_res = Gguf::open_with_offload(&path, Device::Gpu, &res_opts).unwrap();
    let m_off = g_off.load_model_with_offload(GgufLoadOptions::default(), &off_opts).unwrap();
    let m_res = g_res.load_model_with_offload(GgufLoadOptions::default(), &res_opts).unwrap();

    let FeedForward::Moe(moe0) = &m_off.layers[0].mlp else { panic!("expected Moe at layer 0") };
    let Experts::Offloaded(h0) = &moe0.down else { panic!("expected Offloaded at layer 0") };
    if std::env::var("RX_MOE_LOOKAHEAD").ok().as_deref() == Some("0") {
        assert!(h0.store.lookahead_stats().is_none(), "RX_MOE_LOOKAHEAD=0 must disable lookahead attachment");
        let y_off = m_off.forward(&[5], &mut m_off.new_cache(), true).unwrap();
        let y_res = m_res.forward(&[5], &mut m_res.new_cache(), true).unwrap();
        assert_eq!(y_off.to_bits().unwrap(), y_res.to_bits().unwrap());
    } else {
        assert!(h0.store.lookahead_stats().is_some(), "lazy BF16->F32 router weight must be evaluated and attached");
        let y_off = m_off.forward(&[5], &mut m_off.new_cache(), true).unwrap();
        let y_res = m_res.forward(&[5], &mut m_res.new_cache(), true).unwrap();
        assert_eq!(y_off.to_bits().unwrap(), y_res.to_bits().unwrap(), "lazy-router lookahead 0-ULP mismatch");
        let st = h0.store.lookahead_stats().unwrap();
        assert_eq!(st.predictions_dispatched, 2, "layer 0 must predict 2 candidates for layer 1: {st:?}");
        assert_eq!(st.staged_hits + st.staged_misses, 2, "layer 1 must evaluate all dispatched predictions: {st:?}");

        // Verify RX_MOE_LOOKAHEAD=0 opt-out in an isolated child process (zero unsafe set_var).
        let out = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "lookahead_attach::lazy_bf16_to_f32_router_attaches_and_rx_moe_lookahead_zero_opts_out"])
            .env("RX_MOE_LOOKAHEAD", "0")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("1 passed"),
            "RX_MOE_LOOKAHEAD=0 child failed:\nstdout: {stdout}\nstderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

#[test]
fn staging_pool_cap_clamp_duplicate_used_bytes_and_abandon_cursor_reset() {
    struct MemBlob(Vec<u8>);
    impl RandomAccessBlob for MemBlob {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> rustymetal::Result<()> {
            let s = offset as usize;
            buf.copy_from_slice(&self.0[s..s + buf.len()]);
            Ok(())
        }
    }

    // 1. Capacity upper-bound clamp to MAX_STAGING_POOL_BYTES (16 MiB).
    let pool = LookaheadStagingPool::new(usize::MAX);
    assert_eq!(pool.capacity_bytes(), MAX_STAGING_POOL_BYTES);

    // 2. Duplicate candidates deduplicate and never over-count `used_bytes`.
    let spec = ComponentSpec::from_format("d", OffloadWeightFormat::Dense(Dtype::BF16), 8, 8).unwrap();
    let exp_bytes = spec.arena_total_expert_bytes().unwrap();
    let blob: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(vec![0x11u8; exp_bytes * 4]));
    let desc = PhysicalMoeLayerDesc {
        phys_layer: 0, topology: MoeTopologyKind::UpDownOnly, visit_count_per_forward: 1, num_experts: 4, top_k: 1,
        components: vec![ComponentSource {
            role: ComponentRole::Down, spec, blob: Arc::clone(&blob), source_id: 1, tensor_data_offset: 0,
            expert_file_stride_bytes: spec.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new(),
        }],
    };
    assert_eq!(pool.stage_predictions(&desc, &[0, 0, 0]), 1);
    for _ in 0..100 {
        if pool.used_bytes() == exp_bytes { break; }
        std::thread::sleep(std::time::Duration::from_millis(2));
    }
    assert_eq!(pool.used_bytes(), exp_bytes, "duplicate candidates must not inflate used_bytes");
    let (got, _) = pool.fulfill_true_misses(0, &[0]);
    assert_eq!(got.len(), 1);
    assert_eq!(pool.used_bytes(), 0);
    drop(pool);

    // 3. `abandon()` resets `cursor_pos = 0` on Decode -> Prefill (S=32) -> Decode for a looped schedule.
    let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 32usize);
    let s_gu = ComponentSpec::from_format("gu", OffloadWeightFormat::Dense(Dtype::BF16), inter, d).unwrap();
    let s_dn = ComponentSpec::from_format("dn", OffloadWeightFormat::Dense(Dtype::BF16), d, inter).unwrap();
    let b_gu: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(bf16_bytes(&pattern_f32(e * inter * d, 7, 0.2))));
    let b_dn: Arc<dyn RandomAccessBlob> = Arc::new(MemBlob(bf16_bytes(&pattern_f32(e * d * inter, 8, 0.2))));
    let layers: Vec<PhysicalMoeLayerDesc> = (0..2u16).map(|pl| PhysicalMoeLayerDesc {
        phys_layer: pl, topology: MoeTopologyKind::SplitGateUpDown, visit_count_per_forward: 2, num_experts: e, top_k,
        components: vec![
            ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&b_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: Arc::clone(&b_gu), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&b_dn), source_id: 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
        ],
    }).collect();
    let bank_bytes = layers[0].aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    for s in [s_gu, s_dn] {
        pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 6, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
    }
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
        component_pools: pools, max_layer_arena_bytes: bank_bytes,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes }, total_pool_bytes: 0,
    };
    let sched = build_logical_schedule(2, &[0u16, 1].into_iter().collect(), Some((0, 2, 2))); // [0, 1, 0, 1]
    let mut routers = BTreeMap::new();
    routers.insert(0u16, LookaheadRouterWeights::from_f32(e, d, vec![0.1f32; e * d]));
    routers.insert(1u16, LookaheadRouterWeights::from_f32(e, d, vec![0.1f32; e * d]));
    let s_on = MoeOffloadStore::new_with_lookahead(OffloadRung::HybridMoePool, layers.clone(), &plan, Device::Cpu, Some(LookaheadConfig::new(sched, routers))).unwrap();
    let s_off = MoeOffloadStore::new(OffloadRung::HybridMoePool, layers, &plan, Device::Cpu).unwrap();

    // Partial looped decode (stop after Pass 0 Layer 0), then Prefill S=32 (calls abandon() -> resets cursor_pos=0),
    // then full post-prefill decode Pass 0 Layer 0 -> Layer 1.
    let h1 = Array::from_slice(&vec![0.1f32; top_k * d], &[1, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx1 = Array::from_indices(&[0u32, 1], &[1, top_k], Device::Cpu).unwrap();
    let _ = dispatch_arch::run_sparse_moe(&s_on.handle_for(0, ComponentRole::Down).unwrap(), &h1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    let _ = dispatch_arch::run_sparse_moe(&s_off.handle_for(0, ComponentRole::Down).unwrap(), &h1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    let h32 = Array::from_slice(&vec![0.1f32; 32 * top_k * d], &[32, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx32 = Array::from_indices(&vec![0u32; 32 * top_k], &[32, top_k], Device::Cpu).unwrap();
    let _ = dispatch_arch::run_sparse_moe(&s_on.handle_for(0, ComponentRole::Down).unwrap(), &h32, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    let _ = dispatch_arch::run_sparse_moe(&s_off.handle_for(0, ComponentRole::Down).unwrap(), &h32, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    let y0_on = dispatch_arch::run_sparse_moe(&s_on.handle_for(0, ComponentRole::Down).unwrap(), &h1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    let y0_off = dispatch_arch::run_sparse_moe(&s_off.handle_for(0, ComponentRole::Down).unwrap(), &h1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    let y1_on = dispatch_arch::run_sparse_moe(&s_on.handle_for(1, ComponentRole::Down).unwrap(), &y0_on, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    let y1_off = dispatch_arch::run_sparse_moe(&s_off.handle_for(1, ComponentRole::Down).unwrap(), &y0_off, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    assert_eq!(y1_on.to_bits().unwrap(), y1_off.to_bits().unwrap());
    assert_eq!(s_on.directory_snapshot(), s_off.directory_snapshot());
    let st = s_on.lookahead_stats().unwrap();
    assert_eq!(st.staged_hits + st.staged_misses, 2, "post-prefill decode must align with Pass 0: {st:?}");
}
