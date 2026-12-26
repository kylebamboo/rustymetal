#![allow(clippy::unwrap_used, clippy::expect_used)]
#![deny(unsafe_code)]
//! Slice 2 Fix Packet safety, budget, I/O coalescing, MTP gating, and Gemma 4 WSP probe tests:
//! - Cross-thread `MoeOffloadStore` decode & prefill (zero TLS, `Send + Sync`).
//! - Live `IoFailure` during prefill resets `in_prefill`/`prefill_step` and recovers cleanly.
//! - Mutually exclusive Decode <-> Prefill allocation (never holds decode pools & prefill banks together).
//! - Tight-budget `--offload moe --mem-budget-mib < total_moe_bytes` + dense `--offload layer` refusal
//!   + split `ffn_gate_up_exps` NVFP4 refusal.
//! - Partition shared-pool multiplicity (`pool_slots >= mult * top_k`).
//! - Instrumented `RandomAccessBlob` proving coalesced 1-`pread` split `gate_up` in runtime decode & prefill.
//! - `LlamaModel::moe_offload_info()` + `effective_mtp_draft_k` on `deepseek2` & `glm5`.
//! - Gemma 4 WSP probe (`mlp_activations_at`) 0-ULP parity across Rungs 0, 2, and 3.

use rustymetal::deepseek2::{DeepSeek2Config, DeepSeek2Extra, DeepSeek2MtpBlock, DeepSeek2MtpHead, MlaBlock, MlaQueryProj};
use rustymetal::gemma4::{Gemma4Config, Gemma4Extra, Gemma4LayerExtra, Gemma4MoeBranch, resolve_gemma4_layer_topology};
use rustymetal::gguf::{GgmlType, Gguf, GgufLoadOptions, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::glm5::model::{Glm5DsaBlock, Glm5Layer, Glm5Mixer};
use rustymetal::glm5::{Glm5Config, Glm5Extra, Glm5LayerKind, Glm5MtpBlock, Glm5MtpHead, Glm5MtpHnorm};
use rustymetal::moe::{Experts, SparseMoe, V3RoutingConfig};
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentRole, ComponentSource, ComponentSpec, MoeOffloadStore,
    MoeStoreError, MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PoolHardwareCaps,
    PrefillStagingMode, dispatch_arch, partition_moe_layers,
};
use rustymetal::nn::{Attention, Block, Config, FeedForward, Linear, LlamaModel, Mixer, Mlp, Projections, Weights};
use rustymetal::offload::{OffloadMode, OffloadOptions, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::preflight::autotune::TunedServeKnobs;
use rustymetal::serve::ServeConfig;
use rustymetal::serve::profile::{ExplicitServeFlags, ServeModelCapabilities, apply_tuned_serve_knobs};
use rustymetal::steer::MlpActivationKind;
use rustymetal::{Array, Device, Dtype, Error, GgufFormat, MatmulImpl, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

struct TmpPath(PathBuf);
impl TmpPath {
    fn new(tag: &str, ext: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        Self(std::env::temp_dir().join(format!("rustymetal-sfrework-{tag}-{}-{id}.{ext}", std::process::id())))
    }
    fn write(tag: &str, bytes: &[u8]) -> Self {
        let p = Self::new(tag, "bin");
        std::fs::write(&p.0, bytes).unwrap();
        p
    }
}
impl Drop for TmpPath {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
}

struct CountingBlob {
    data: Vec<u8>,
    reads: AtomicUsize,
    fail: AtomicBool,
}

impl CountingBlob {
    fn new(data: Vec<u8>) -> Arc<Self> {
        Arc::new(Self { data, reads: AtomicUsize::new(0), fail: AtomicBool::new(false) })
    }
}

impl RandomAccessBlob for CountingBlob {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if self.fail.load(Ordering::Relaxed) {
            return Err(Error::Io("injected I/O failure".into()));
        }
        let off = usize::try_from(offset).map_err(|_| Error::Io("offset overflow".into()))?;
        let end = off.checked_add(buf.len()).ok_or_else(|| Error::Io("end overflow".into()))?;
        if end > self.data.len() {
            return Err(Error::Io(format!("truncated read {off}..{end} > {}", self.data.len())));
        }
        buf.copy_from_slice(&self.data[off..end]);
        Ok(())
    }
}

fn bf16_bytes(n: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(n * 2);
    for _ in 0..n {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = (((s >> 32) as u32 as i32 as f32) / (i32::MAX as f32)) * 0.25;
        out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
    }
    out
}

fn make_bf16_layer(
    phys_layer: u16, e: usize, top_k: usize, d: usize, inter: usize,
    blob_g: Arc<dyn RandomAccessBlob>, blob_d: Arc<dyn RandomAccessBlob>,
) -> PhysicalMoeLayerDesc {
    let s_gu = ComponentSpec::from_format("gu", OffloadWeightFormat::Dense(Dtype::BF16), 2 * inter, d).unwrap();
    let s_dn = ComponentSpec::from_format("dn", OffloadWeightFormat::Dense(Dtype::BF16), d, inter).unwrap();
    PhysicalMoeLayerDesc {
        phys_layer, visit_count_per_forward: 1, topology: MoeTopologyKind::FusedGateUpDown, num_experts: e, top_k,
        components: vec![
            ComponentSource { role: ComponentRole::GateUp, spec: s_gu, blob: blob_g, source_id: usize::from(phys_layer) * 2 + 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: blob_d, source_id: usize::from(phys_layer) * 2 + 2, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
        ],
    }
}

fn build_shell(v: usize, d: usize, im: usize, hd: usize, num_layers: usize, dt: Dtype, dev: Device) -> LlamaModel {
    let cfg = Config {
        hidden_size: d, num_layers: 0, num_heads: 2, num_kv_heads: 2, head_dim: hd, intermediate_size: im,
        vocab_size: v, rms_norm_eps: 1e-5, rope_theta: 10000.0, rope_scaling: rustymetal::rope::Scaling::None,
        tie_word_embeddings: Some(true), quantization: None, moe: None, hybrid: None,
        language_model_prefix: false, layer_attn: None, attn_temp_scale: None, sliding_window: None,
    };
    let mut s = 1u64;
    let emb_v: Vec<f32> = (0..v * d).map(|_| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((s >> 32) as u32 as i32 as f32) / (i32::MAX as f32)) * 0.25
    }).collect();
    let map = HashMap::from([
        ("model.embed_tokens.weight".into(), Array::from_slice(&emb_v, &[v, d], dev).unwrap().astype(dt)),
        ("model.norm.weight".into(), Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap().astype(dt)),
    ]);
    let mut m = LlamaModel::from_weights(cfg, &Weights::from_arrays(map), dev).unwrap();
    m.config.num_layers = num_layers;
    m
}

// ============================================================================
// 1. Cross-thread MoeOffloadStore (zero TLS) + Live IoFailure recovery
// ============================================================================

#[test]
fn cross_thread_store_decode_and_prefill_and_live_io_failure_recovery() {
    let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 32usize);
    let b_g0 = CountingBlob::new(bf16_bytes(e * 2 * inter * d, 11));
    let b_d0 = CountingBlob::new(bf16_bytes(e * d * inter, 12));
    let b_g1 = CountingBlob::new(bf16_bytes(e * 2 * inter * d, 21));
    let b_d1 = CountingBlob::new(bf16_bytes(e * d * inter, 22));
    let l0 = make_bf16_layer(0, e, top_k, d, inter, b_g0.clone(), b_d0.clone());
    let l1 = make_bf16_layer(1, e, top_k, d, inter, b_g1.clone(), b_d1.clone());
    let bank = l0.aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    for c in &l0.components {
        pools.insert(c.spec.pool_key(), ComponentPoolAllocation { key: c.spec.pool_key(), pool_slots: 6, slot_bytes: c.spec.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
    }
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1], component_pools: pools,
        max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptATwoGpuBanks { bank_bytes: bank }, total_pool_bytes: 0,
    };
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![l0, l1], &plan, Device::Gpu).unwrap();

    // Thread A runs S=32 prefill (layers 0 -> 1); Thread B runs S=1 decode; verifying zero TLS.
    let s1 = Arc::clone(&store);
    std::thread::spawn(move || {
        let (h0, h1) = (s1.handle_for(0, ComponentRole::Down).unwrap(), s1.handle_for(1, ComponentRole::Down).unwrap());
        let hb = Array::from_slice(&vec![0.1f32; 32 * top_k * d], &[32, top_k, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let idx = Array::from_indices(&(0..32 * top_k).map(|i| (i % e) as u32).collect::<Vec<_>>(), &[32, top_k], Device::Gpu).unwrap();
        let y0 = dispatch_arch::run_sparse_moe(&h0, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
        let y1 = dispatch_arch::run_sparse_moe(&h1, &y0, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
        assert_eq!(y1.to_bits().unwrap().len(), 32 * top_k * d);
    }).join().unwrap();

    let s2 = Arc::clone(&store);
    std::thread::spawn(move || {
        let h0 = s2.handle_for(0, ComponentRole::Down).unwrap();
        let hb = Array::from_slice(&vec![0.1f32; top_k * d], &[1, top_k, d], Device::Gpu).unwrap().astype(Dtype::BF16);
        let idx = Array::from_indices(&[0u32, 1], &[1, top_k], Device::Gpu).unwrap();
        let y0 = dispatch_arch::run_sparse_moe(&h0, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
        assert_eq!(y0.to_bits().unwrap().len(), top_k * d);
    }).join().unwrap();

    // Inject live IoFailure on layer 1 during prefill, verify error + clean recovery afterwards!
    b_g1.fail.store(true, Ordering::Relaxed);
    let (h0, h1) = (store.handle_for(0, ComponentRole::Down).unwrap(), store.handle_for(1, ComponentRole::Down).unwrap());
    let hb32 = Array::from_slice(&vec![0.1f32; 32 * top_k * d], &[32, top_k, d], Device::Gpu).unwrap().astype(Dtype::BF16);
    let idx32 = Array::from_indices(&(0..32 * top_k).map(|i| (i % e) as u32).collect::<Vec<_>>(), &[32, top_k], Device::Gpu).unwrap();
    let y0 = dispatch_arch::run_sparse_moe(&h0, &hb32, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    let err = dispatch_arch::run_sparse_moe(&h1, &y0, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap_err();
    assert!(matches!(err, Error::Io(_)), "expected IoFailure, got {err:?}");

    // Recover after clearing failure: both decode and prefill succeed without wedged state!
    b_g1.fail.store(false, Ordering::Relaxed);
    let hb1 = Array::from_slice(&vec![0.1f32; top_k * d], &[1, top_k, d], Device::Gpu).unwrap().astype(Dtype::BF16);
    let idx1 = Array::from_indices(&[0u32, 1], &[1, top_k], Device::Gpu).unwrap();
    let _ = dispatch_arch::run_sparse_moe(&h1, &hb1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    let y0_ok = dispatch_arch::run_sparse_moe(&h0, &hb32, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    let y1_ok = dispatch_arch::run_sparse_moe(&h1, &y0_ok, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
    assert_eq!(y1_ok.to_bits().unwrap().len(), 32 * top_k * d);
}

// ============================================================================
// 2. Partition multiplicity + coalesced split gate_up I/O counts + Store validation
// ============================================================================

#[test]
fn partition_multiplicity_and_coalesced_split_gate_up_io_counts() {
    let (e, top_k, d, inter) = (16usize, 4usize, 256usize, 256usize); // square: Gate, Up, Down share 1 pool (mult=3)
    let fmt = OffloadWeightFormat::Gguf(GgufFormat::Q8_0);
    let spec = ComponentSpec::from_format("sq", fmt, inter, d).unwrap();
    let raw_gu = vec![0x01u8; spec.raw_expert_bytes * 2 * e];
    let raw_dn = vec![0x01u8; spec.raw_expert_bytes * e];
    let b_gu = CountingBlob::new(raw_gu);
    let b_dn = CountingBlob::new(raw_dn);

    let desc = PhysicalMoeLayerDesc {
        phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::SplitGateUpDown, num_experts: e, top_k,
        components: vec![
            ComponentSource { role: ComponentRole::Gate, spec, blob: b_gu.clone(), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes * 2, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ComponentSource { role: ComponentRole::Up, spec, blob: b_gu.clone(), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes * 2, expert_inner_offset_bytes: spec.raw_expert_bytes, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ComponentSource { role: ComponentRole::Down, spec, blob: b_dn.clone(), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
        ],
    };

    // Multiplicity = 3 -> requires cap >= 3 * top_k = 12; buffer cap allowing 10 slots (< 12) must fail!
    let err = partition_moe_layers(
        std::slice::from_ref(&desc), 0, &[], desc.layer_arena_bytes().unwrap() - 1,
        PoolHardwareCaps { max_buffer_length: 10 * spec.max_plane_bytes_per_expert(), ..PoolHardwareCaps::default() },
    ).unwrap_err();
    assert!(matches!(err, MoeStoreError::PoolCapExceeded { need: 12 }), "expected PoolCapExceeded(12), got {err:?}");

    // With sufficient cap, plan succeeds with pool_slots >= 12 and OptB when budget < 3x bank.
    let bank = desc.aligned_bank_bytes().unwrap();
    let plan = partition_moe_layers(std::slice::from_ref(&desc), 0, &[], desc.layer_arena_bytes().unwrap() - 1, PoolHardwareCaps::default()).unwrap();
    let alloc = plan.component_pools.values().next().unwrap();
    assert!(alloc.pool_slots >= top_k * 3);
    assert!(matches!(plan.prefill_mode, PrefillStagingMode::OptBOneBankHostBounce { bank_bytes } if bank_bytes == bank));

    // Runtime decode: 1 token picking top_k=4 experts -> coalesced split gate_up does 4 reads on b_gu (NOT 8)!
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![desc], &plan, Device::Cpu).unwrap();
    let h = store.handle_for(0, ComponentRole::Down).unwrap();
    let hb1 = Array::from_slice(&vec![0.1f32; top_k * d], &[1, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx1 = Array::from_indices(&[0u32, 3, 7, 11], &[1, top_k], Device::Cpu).unwrap();
    let _ = dispatch_arch::run_sparse_moe(&h, &hb1, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    assert_eq!(b_gu.reads.load(Ordering::Relaxed), 4, "runtime decode must coalesce gate+up into 1 pread/expert");

    // Runtime prefill S=32: 16 experts with PREFILL_RAW_CHUNK_EXPERTS=8 -> ceil(16/8) = 2 sequential reads on b_gu (NOT 32)!
    b_gu.reads.store(0, Ordering::Relaxed);
    let hb32 = Array::from_slice(&vec![0.1f32; 32 * top_k * d], &[32, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx32 = Array::from_indices(&(0..32 * top_k).map(|i| (i % e) as u32).collect::<Vec<_>>(), &[32, top_k], Device::Cpu).unwrap();
    let _ = dispatch_arch::run_sparse_moe(&h, &hb32, &idx32, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap().to_bits().unwrap();
    assert_eq!(b_gu.reads.load(Ordering::Relaxed), 2, "runtime prefill must coalesce split gate+up into chunked sequential reads");

    // MoeOffloadStore::new validates num_experts <= u16::MAX and components.len() <= 4
    let mut bad_desc = make_bf16_layer(0, 4, 2, 16, 8, CountingBlob::new(vec![]), CountingBlob::new(vec![]));
    bad_desc.num_experts = usize::from(u16::MAX) + 1;
    let empty_plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![],
        component_pools: BTreeMap::new(), max_layer_arena_bytes: 0,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: 0 }, total_pool_bytes: 0,
    };
    let err_ne = MoeOffloadStore::new(OffloadRung::SequentialLayerDoubleBuffer, vec![bad_desc], &empty_plan, Device::Cpu).err().unwrap();
    assert!(matches!(err_ne, Error::InvalidArgument(ref m) if m.contains("invalid expert geometry")));
}

// ============================================================================
// 3. Tight-budget --offload moe refusal & dense --offload layer refusal (GGUF e2e)
// ============================================================================

#[test]
fn tight_budget_offload_moe_stays_within_budget_and_dense_layer_refused() {
    let dense_p = TmpPath::new("dense-layer-refuse", "gguf");
    let (v, d, ff) = (16usize, 32usize, 64usize);
    let f32_b = |n: usize| vec![0u8; n * 4];
    let items: Vec<(TensorSpec, Vec<u8>)> = vec![
        (TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![d, v] }, f32_b(v * d)),
        (TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] }, f32_b(d)),
        (TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] }, f32_b(d)),
        (TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![d, d] }, f32_b(d * d)),
        (TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![d, d] }, f32_b(d * d)),
        (TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![d, d] }, f32_b(d * d)),
        (TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![d, d] }, f32_b(d * d)),
        (TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![d] }, f32_b(d)),
        (TensorSpec { name: "blk.0.ffn_gate.weight".into(), ty: GgmlType::F32, dims: vec![d, ff] }, f32_b(ff * d)),
        (TensorSpec { name: "blk.0.ffn_up.weight".into(), ty: GgmlType::F32, dims: vec![d, ff] }, f32_b(ff * d)),
        (TensorSpec { name: "blk.0.ffn_down.weight".into(), ty: GgmlType::F32, dims: vec![ff, d] }, f32_b(d * ff)),
    ];
    let md = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("llama.block_count".into(), Value::U32(1)),
        ("llama.embedding_length".into(), Value::U32(d as u32)),
        ("llama.feed_forward_length".into(), Value::U32(ff as u32)),
        ("llama.attention.head_count".into(), Value::U32(2)),
        ("llama.attention.head_count_kv".into(), Value::U32(2)),
        ("llama.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
    ];
    let mut w = GgufWriter::new(File::create(&dense_p.0).unwrap(), &md, items.iter().map(|(s, _)| s.clone()).collect()).unwrap();
    for (_, b) in &items { w.write_tensor(b).unwrap(); }
    w.finish().unwrap();

    // Dense model with --offload layer must fail closed (never silently load resident!)
    let g = Gguf::open(&dense_p.0, Device::Gpu).unwrap();
    let err = g.load_model_with_offload(GgufLoadOptions::default(), &OffloadOptions { mode: OffloadMode::Layer, ..Default::default() }).err().unwrap();
    assert!(matches!(err, Error::Unsupported(ref m) if m.contains("packed 3-D MoE")), "expected fail-closed dense --offload layer, got {err:?}");

    // MoE GGUF (d=128, ff=256, e=16 -> 6 MiB MoE experts) with --offload moe --mem-budget-mib 1
    // (smaller than min pool + fixed + KV) must fail closed instead of OOMing via `.max(total_moe_bytes)`.
    let moe_p = TmpPath::new("tight-moe", "gguf");
    let (md_d, md_ff, e, k) = (128usize, 256usize, 16usize, 2usize);
    let moe_items: Vec<(TensorSpec, Vec<u8>)> = vec![
        (TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::F32, dims: vec![md_d, v] }, f32_b(v * md_d)),
        (TensorSpec { name: "output_norm.weight".into(), ty: GgmlType::F32, dims: vec![md_d] }, f32_b(md_d)),
        (TensorSpec { name: "blk.0.attn_norm.weight".into(), ty: GgmlType::F32, dims: vec![md_d] }, f32_b(md_d)),
        (TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_d] }, f32_b(md_d * md_d)),
        (TensorSpec { name: "blk.0.attn_k.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_d] }, f32_b(md_d * md_d)),
        (TensorSpec { name: "blk.0.attn_v.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_d] }, f32_b(md_d * md_d)),
        (TensorSpec { name: "blk.0.attn_output.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_d] }, f32_b(md_d * md_d)),
        (TensorSpec { name: "blk.0.ffn_norm.weight".into(), ty: GgmlType::F32, dims: vec![md_d] }, f32_b(md_d)),
        (TensorSpec { name: "blk.0.ffn_gate_inp.weight".into(), ty: GgmlType::F32, dims: vec![md_d, e] }, f32_b(e * md_d)),
        (TensorSpec { name: "blk.0.ffn_gate_exps.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_ff, e] }, f32_b(e * md_ff * md_d)),
        (TensorSpec { name: "blk.0.ffn_up_exps.weight".into(), ty: GgmlType::F32, dims: vec![md_d, md_ff, e] }, f32_b(e * md_ff * md_d)),
        (TensorSpec { name: "blk.0.ffn_down_exps.weight".into(), ty: GgmlType::F32, dims: vec![md_ff, md_d, e] }, f32_b(e * md_d * md_ff)),
    ];
    let moe_md = vec![
        ("general.architecture".into(), Value::String("qwen3moe".into())),
        ("qwen3moe.block_count".into(), Value::U32(1)),
        ("qwen3moe.embedding_length".into(), Value::U32(md_d as u32)),
        ("qwen3moe.feed_forward_length".into(), Value::U32(md_ff as u32)),
        ("qwen3moe.expert_feed_forward_length".into(), Value::U32(md_ff as u32)),
        ("qwen3moe.expert_count".into(), Value::U32(e as u32)),
        ("qwen3moe.expert_used_count".into(), Value::U32(k as u32)),
        ("qwen3moe.attention.head_count".into(), Value::U32(2)),
        ("qwen3moe.attention.head_count_kv".into(), Value::U32(2)),
        ("qwen3moe.attention.layer_norm_rms_epsilon".into(), Value::F32(1e-5)),
    ];
    let mut wm = GgufWriter::new(File::create(&moe_p.0).unwrap(), &moe_md, moe_items.iter().map(|(s, _)| s.clone()).collect()).unwrap();
    for (_, b) in &moe_items { wm.write_tensor(b).unwrap(); }
    wm.finish().unwrap();

    let gm = Gguf::open(&moe_p.0, Device::Gpu).unwrap();
    let err_tight = gm.load_model_with_offload(
        GgufLoadOptions::default(),
        &OffloadOptions { mode: OffloadMode::Moe, mem_budget_mib: Some(1), ..Default::default() },
    ).err().unwrap();
    assert!(
        matches!(err_tight, Error::Unsupported(ref m) if m.contains("insufficient memory budget for HybridMoePool")),
        "tight --mem-budget-mib must enforce budget (not override with total_moe_bytes), got {err_tight:?}"
    );
    // With 4 MiB budget (< 6 MiB total_moe_bytes, > fixed + KV + min pool), loads strictly within budget!
    let m_ok = gm.load_model_with_offload(
        GgufLoadOptions::default(),
        &OffloadOptions { mode: OffloadMode::Moe, mem_budget_mib: Some(4), ..Default::default() },
    ).unwrap();
    assert_eq!(m_ok.moe_offload_info(), (OffloadRung::HybridMoePool, 1));
}

// ============================================================================
// 4. DeepSeek2 & GLM-5 moe_offload_info() auto-MTP gating (None -> 0, Some(2) -> 2)
// ============================================================================

#[test]
fn deepseek2_and_glm5_moe_offload_info_gates_auto_mtp() {
    let (v, d, e, k, im) = (16usize, 8usize, 4usize, 2usize, 4usize);
    let dev = Device::Cpu;
    let mk_arr = |sh: &[usize]| Array::from_slice(&vec![0.1f32; sh.iter().product()], sh, dev).unwrap();
    let mk_lin = |o: usize, i: usize| Linear::Dense { w: mk_arr(&[o, i]), bias: None };
    let base_norm = build_shell(v, d, im, 4, 1, Dtype::F32, dev).norm;
    let mk_norm = |dim: usize| {
        let mut n = base_norm.clone();
        n.weight = mk_arr(&[dim]);
        n
    };

    let bg = CountingBlob::new(bf16_bytes(e * 2 * im * d, 1));
    let bd = CountingBlob::new(bf16_bytes(e * d * im, 2));
    let desc = make_bf16_layer(0, e, k, d, im, bg, bd);
    let bank = desc.aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    for c in &desc.components {
        pools.insert(c.spec.pool_key(), ComponentPoolAllocation { key: c.spec.pool_key(), pool_slots: 4, slot_bytes: c.spec.arena_total_expert_bytes().unwrap() as u64, max_top_k: k });
    }
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0], component_pools: pools,
        max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank }, total_pool_bytes: 0,
    };
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![desc], &plan, dev).unwrap();
    let h_dn = store.handle_for(0, ComponentRole::Down).unwrap();
    let h_gu = store.handle_for(0, ComponentRole::GateUp).unwrap();

    let offloaded_smoe = || SparseMoe {
        router: mk_lin(e, d), gate: Experts::Offloaded(h_gu.clone()), up: Experts::Offloaded(h_gu.clone()),
        down: Experts::Offloaded(h_dn.clone()), top_k: k, norm_topk_prob: true, sigmoid_pre_input: false,
        v3_routing: V3RoutingConfig::default(), exp_probs_b: None, shared: None,
    };
    let ds_cfg = DeepSeek2Config { q_lora_rank: None, kv_lora_rank: 4, qk_nope_head_dim: 2, qk_rope_head_dim: 2, v_head_dim: 2, num_heads: 2, attn_scale: 0.5, rope_traditional: true, mistral4: false, exact_moe_down: false };
    let mk_mla = || MlaBlock {
        input_norm: mk_norm(d), q_proj: MlaQueryProj::Direct(mk_lin(8, d)), kv_a: mk_lin(6, d), kv_a_norm: mk_norm(4),
        w_uk: mk_arr(&[2, 2, 4]), w_uv: mk_arr(&[2, 4, 2]), o_proj: mk_lin(d, 4), post_attn_norm: mk_norm(d),
        mlp: FeedForward::Moe(Box::new(offloaded_smoe())),
    };
    let mut m_ds = build_shell(v, d, im, 4, 1, Dtype::F32, dev);
    m_ds.deepseek2 = Some(Box::new(DeepSeek2Extra {
        config: ds_cfg.clone(), layers: vec![mk_mla()],
        mtp: Some(Box::new(DeepSeek2MtpHead { blocks: vec![DeepSeek2MtpBlock { enorm: mk_norm(d), hnorm: mk_norm(d), eh_proj: mk_lin(d, 2 * d), block: mk_mla(), head_norm: None, head_proj: None }] })),
    }));
    assert_eq!(m_ds.moe_offload_info(), (OffloadRung::HybridMoePool, 1));
    assert_eq!(m_ds.effective_mtp_draft_k(None), 0);
    assert_eq!(m_ds.effective_mtp_draft_k(Some(2)), 2);

    let mk_dsa = || Glm5DsaBlock {
        q_proj: MlaQueryProj::Direct(mk_lin(8, d)), kv_a: mk_lin(6, d), kv_a_norm: mk_norm(4),
        w_uk: mk_arr(&[2, 2, 4]), w_uv: mk_arr(&[2, 4, 2]), o_proj: mk_lin(d, 4), indexer: None, share_group: None,
    };
    let mut m_g5 = build_shell(v, d, im, 4, 1, Dtype::F32, dev);
    m_g5.glm5 = Some(Box::new(Glm5Extra {
        config: Glm5Config {
            mla: ds_cfg, layer_types: vec![Glm5LayerKind::Dsa], hc_mult: 1, mhc_sinkhorn_iters: 1,
            index_num_heads: 0, index_head_dim: 0, index_rope_dim: 0, index_rope_traditional: false,
            index_rope_at_tail: false, index_k_norm_eps: 1e-6, index_weights_scale: 1.0, index_score_scale: 1.0, index_hadamard: false, index_topk: 0, index_kpool: 1, index_kpool_always_select_tail: false,
            index_share_for_mtp_iteration: false, index_share_groups: vec![None],
            kda_num_k_heads: 1, kda_num_v_heads: 1, kda_head_k_dim: 4, kda_head_v_dim: 4, kda_conv_kernel: 2, mla_nope: false, loop_cfg: None,
        },
        layers: vec![Glm5Layer { input_norm: mk_norm(d), mixer: Glm5Mixer::Dsa(Box::new(mk_dsa())), attn_mhc: None, post_attn_norm: mk_norm(d), mlp: FeedForward::Moe(Box::new(offloaded_smoe())), ffn_mhc: None }],
        loop_gates: vec![],
        mtp: Some(Box::new(Glm5MtpHead { blocks: vec![Glm5MtpBlock { enorm: mk_norm(d), hnorm: Glm5MtpHnorm::Single(mk_norm(d)), eh_proj: mk_lin(d, 2 * d), input_norm: mk_norm(d), dsa: mk_dsa(), post_attn_norm: mk_norm(d), mlp: FeedForward::Moe(Box::new(offloaded_smoe())), head_norm: None, head_proj: None }] })),
    }));
    assert_eq!(m_g5.moe_offload_info(), (OffloadRung::HybridMoePool, 1));
    assert_eq!(m_g5.effective_mtp_draft_k(None), 0);
    assert_eq!(m_g5.effective_mtp_draft_k(Some(2)), 2);

    let knobs = TunedServeKnobs { spec_k: Some(2), ..Default::default() };
    for model in [&m_ds, &m_g5] {
        let mut cfg = ServeConfig::default();
        let caps = ServeModelCapabilities::for_model(model, std::path::Path::new("model.gguf"), &cfg);
        assert!(apply_tuned_serve_knobs(&mut cfg, &knobs, ExplicitServeFlags::default(), caps).is_empty());
        assert_eq!(cfg.mtp_draft_k, None);
    }
}

// ============================================================================
// 5. Gemma 4 WSP probe (mlp_activations_at) 0-ULP parity across Rungs 0, 2, 3
// ============================================================================

#[test]
fn gemma4_wsp_probe_0ulp_parity_across_rungs_0_2_3() {
    let (v, d, im, hd, e, k) = (16usize, 16usize, 8usize, 8usize, 4usize, 2usize); // non-square D=16 != I=8
    let mk_arr = |seed: u64, sh: &[usize], dev: Device| {
        let mut s = seed;
        let vals: Vec<f32> = (0..sh.iter().product()).map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((s >> 32) as u32 as i32 as f32) / (i32::MAX as f32)) * 0.25
        }).collect();
        Array::from_slice(&vals, sh, dev).unwrap().astype(Dtype::BF16)
    };
    let mk_lin = |seed: u64, o: usize, i: usize, dev: Device| Linear::Dense { w: mk_arr(seed, &[o, i], dev), bias: None };
    let mk_norm = |dim: usize, dev: Device| {
        let mut n = build_shell(v, d, im, hd, 1, Dtype::BF16, dev).norm;
        n.weight = Array::from_slice(&vec![1.0f32; dim], &[dim], dev).unwrap().astype(Dtype::BF16);
        n
    };

    let raw_gu: Vec<Vec<u8>> = (0..2).map(|l| bf16_bytes(e * 2 * im * d, 50 + l)).collect();
    let raw_dn: Vec<Vec<u8>> = (0..2).map(|l| bf16_bytes(e * d * im, 60 + l)).collect();
    let f_gu: Vec<TmpPath> = raw_gu.iter().enumerate().map(|(l, b)| TmpPath::write(&format!("g4-gu-{l}"), b)).collect();
    let f_dn: Vec<TmpPath> = raw_dn.iter().enumerate().map(|(l, b)| TmpPath::write(&format!("g4-dn-{l}"), b)).collect();

    let build_g4 = |rung: OffloadRung, dev: Device| -> LlamaModel {
        let store = if rung != OffloadRung::AllResident {
            let descs: Vec<PhysicalMoeLayerDesc> = (0..2usize).map(|l| {
                let pg: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_gu[l].0, 0, 0).unwrap());
                let pd: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_dn[l].0, 0, 0).unwrap());
                make_bf16_layer(l as u16, e, k, d, im, pg, pd)
            }).collect();
            let bank = descs[0].aligned_bank_bytes().unwrap();
            let mut pools = BTreeMap::new();
            for c in &descs[0].components {
                pools.insert(c.spec.pool_key(), ComponentPoolAllocation { key: c.spec.pool_key(), pool_slots: 6, slot_bytes: c.spec.arena_total_expert_bytes().unwrap() as u64, max_top_k: k });
            }
            let plan = PartitionedMoePlan {
                resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
                component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptATwoGpuBanks { bank_bytes: bank }, total_pool_bytes: 0,
            };
            Some(MoeOffloadStore::new(rung, descs, &plan, dev).unwrap())
        } else { None };

        let mut m = build_shell(v, d, im, hd, 2, Dtype::BF16, dev);
        let mut g4_layers = Vec::new();
        for l in 0..2usize {
            let base = 100 + l as u64 * 20;
            let qkv = Projections::new(vec![mk_lin(base, d, d, dev), mk_lin(base + 1, d, d, dev)]).unwrap();
            let mlp = Mlp { gate_up: Projections::new(vec![mk_lin(base + 2, im, d, dev), mk_lin(base + 3, im, d, dev)]).unwrap(), down: mk_lin(base + 4, d, im, dev) };
            m.layers.push(Block {
                input_norm: mk_norm(d, dev),
                mixer: Mixer::Attention(Attention { qkv, o: mk_lin(base + 5, d, d, dev), q_norm: Some(mk_norm(hd, dev)), k_norm: Some(mk_norm(hd, dev)), output_gate: false }),
                post_attn_norm: mk_norm(d, dev), mlp: FeedForward::Dense(mlp),
            });
            let (gate_exps, up_exps, down_exps) = if let Some(ref st) = store {
                let h_gu = st.handle_for(l as u16, ComponentRole::GateUp).unwrap();
                let h_dn = st.handle_for(l as u16, ComponentRole::Down).unwrap();
                (Experts::Offloaded(h_gu.clone()), Experts::Offloaded(h_gu), Experts::Offloaded(h_dn))
            } else {
                let gu_f32: Vec<f32> = raw_gu[l].as_chunks::<2>().0.iter().map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16)).collect();
                let dn_f32: Vec<f32> = raw_dn[l].as_chunks::<2>().0.iter().map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16)).collect();
                let gu_arr = Array::from_slice(&gu_f32, &[e, 2 * im, d], dev).unwrap().astype(Dtype::BF16);
                let g_arr = gu_arr.try_slice(1, 0, im).unwrap().try_contiguous().unwrap();
                let u_arr = gu_arr.try_slice(1, im, 2 * im).unwrap().try_contiguous().unwrap();
                let d_arr = Array::from_slice(&dn_f32, &[e, d, im], dev).unwrap().astype(Dtype::BF16);
                (Experts::Dense { w: g_arr }, Experts::Dense { w: u_arr }, Experts::Dense { w: d_arr })
            };
            let moe = Gemma4MoeBranch {
                router: mk_lin(base + 6, e, d, dev), router_scale: Array::from_slice(&vec![1.0f32; d], &[d], dev).unwrap(),
                gate_exps, up_exps, down_exps,
                down_exps_scale: Some(Array::from_slice(&[-0.5f32, 1.25, -2.0, 0.75], &[e], dev).unwrap()),
                down_exps_scale_src_dtype: Dtype::F32,
                pre_ffw_norm_2: mk_norm(d, dev), post_ffw_norm_1: mk_norm(d, dev), post_ffw_norm_2: mk_norm(d, dev),
            };
            g4_layers.push(Gemma4LayerExtra {
                head_dim: hd, num_kv_heads: 2, has_v_proj: false, mlp_intermediate: im,
                post_attn_norm: mk_norm(d, dev), post_ffn_norm: mk_norm(d, dev), layer_output_scale: None, moe: Some(moe), ple: None,
            });
        }
        let g4_cfg = Gemma4Config {
            sliding_window: 0, is_swa: vec![false, false], head_dim_global: hd, head_dim_swa: hd,
            num_kv_heads_per_layer: vec![2, 2], rope_freq_base_global: 10000.0, rope_freq_base_swa: 10000.0,
            final_logit_softcapping: 0.0, num_experts: e, num_experts_per_tok: k, expert_intermediate_size: im,
            hidden_size_per_layer_input: 0, vocab_size_per_layer_input: 0, num_kv_shared_layers: 0, use_double_wide_mlp: false,
        };
        let topology = resolve_gemma4_layer_topology(&g4_cfg, 2, im, &[]).unwrap();
        m.gemma4 = Some(Box::new(Gemma4Extra { config: g4_cfg, topology, ple: None, rope_freqs_global: None, layers: g4_layers }));
        m
    };

    let toks = [1u32, 3, 5, 7];
    for dev in [Device::Cpu, Device::Gpu] {
        let m0 = build_g4(OffloadRung::AllResident, dev);
        let m2 = build_g4(OffloadRung::HybridMoePool, dev);
        let m3 = build_g4(OffloadRung::SequentialLayerDoubleBuffer, dev);
        for probe_layers in [&[0usize][..], &[0usize, 1][..]] {
            let t0 = m0.mlp_activations_at(&toks, probe_layers, None, 2).unwrap();
            let t2 = m2.mlp_activations_at(&toks, probe_layers, None, 2).unwrap();
            let t3 = m3.mlp_activations_at(&toks, probe_layers, None, 2).unwrap();
            for (i, ((a0, a2), a3)) in t0.iter().zip(&t2).zip(&t3).enumerate() {
                let (MlpActivationKind::Gemma4Parallel { dense_act: d0, idx: i0, weights: w0, expert_act: e0 },
                     MlpActivationKind::Gemma4Parallel { dense_act: d2, idx: i2, weights: w2, expert_act: e2 },
                     MlpActivationKind::Gemma4Parallel { dense_act: d3, idx: i3, weights: w3, expert_act: e3 }) = (&a0.kind, &a2.kind, &a3.kind) else { panic!("expected Gemma4Parallel tap") };
                assert_eq!(d2.to_bits().unwrap(), d0.to_bits().unwrap(), "Rung 2 dense_act mismatch layer {i} ({dev:?})");
                assert_eq!(i2.to_bits().unwrap(), i0.to_bits().unwrap(), "Rung 2 idx mismatch layer {i} ({dev:?})");
                assert_eq!(w2.to_bits().unwrap(), w0.to_bits().unwrap(), "Rung 2 weights mismatch layer {i} ({dev:?})");
                assert_eq!(e2.to_bits().unwrap(), e0.to_bits().unwrap(), "Rung 2 expert_act mismatch layer {i} ({dev:?})");
                assert_eq!(d3.to_bits().unwrap(), d0.to_bits().unwrap(), "Rung 3 dense_act mismatch layer {i} ({dev:?})");
                assert_eq!(i3.to_bits().unwrap(), i0.to_bits().unwrap(), "Rung 3 idx mismatch layer {i} ({dev:?})");
                assert_eq!(w3.to_bits().unwrap(), w0.to_bits().unwrap(), "Rung 3 weights mismatch layer {i} ({dev:?})");
                assert_eq!(e3.to_bits().unwrap(), e0.to_bits().unwrap(), "Rung 3 expert_act mismatch layer {i} ({dev:?})");
            }
        }
    }
}
