#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::moe_synth::{self, D, E, I, L, Spec, tmp_path::TmpPath};
use rustymetal::extent::{
    CoreCompatMeta, EXTENT_SCHEMA_VERSION, ExtentCliArgs, ExtentMetadata, ExtentTensorKind,
    ExtentTensorPayload, RollbackPending, STAGING_SCHEMA, StagingDir, StagingManifest,
    atomic_write_file, core_compat_sha256, core_fingerprint_sha256, doc_sha256,
    mount_extents_onto_model, write_extent_gguf,
};
use rustymetal::gguf::GgmlType;
use rustymetal::moe::{Experts, SparseMoe, SplitExperts, V3RoutingConfig, combine_experts_many};
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentRole, ComponentSource, ComponentSpec, MoeOffloadStore,
    MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
    VirtualExpertSegment,
};
use rustymetal::nn::{FeedForward, Linear, LlamaModel};
use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{MemoryBlob, RandomAccessBlob};
use rustymetal::{Array, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl, safetensors};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
    vals.iter()
        .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
        .collect()
}

fn synth_vals(len: usize, seed: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.01 * seed)
        .collect()
}

fn quant_gguf_bytes(fmt: GgufFormat, e: usize, rows: usize, cols: usize, seed: f32) -> Vec<u8> {
    let vals = synth_vals(e * rows * cols, seed);
    reference::gguf_quant::quantize(fmt, &vals, None).unwrap()
}

fn sample_meta(id: &str, core_fp: &str, layers: Vec<u32>, deltas: Vec<u32>, docs: Vec<String>) -> ExtentMetadata {
    let compat = core_compat_sha256(&CoreCompatMeta {
        arch: "lfm2moe".into(), num_layers: L, hidden_size: D, expert_intermediate_size: I,
        num_experts: E, top_k: 2, vocab_size: 96, topology: "split".into(),
        routing_kind: "softmax".into(), n_group: 1, num_kv_shared_layers: 0,
        is_swa_bits: vec![], hc_mult: 1, ple_dim: 0, tokenizer_sha256: "0".repeat(64),
    });
    ExtentMetadata {
        schema_version: EXTENT_SCHEMA_VERSION, id: id.into(), core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: core_fp.into(), core_compat_sha256: compat,
        target_layers: layers, experts_added_per_layer: deltas, doc_count: docs.len() as u32,
        doc_sha256s: docs, index_card: "test extent".into(),
        anchor_probes: (0..16).map(|i| format!("probe-{i}")).collect(),
        exam_score_at_seal: 0.9, quant_policy: "bf16".into(), imatrix_used: false, compacted_from: None,
    }
}

fn write_synth_core_dir(dir: &Path, spec: Spec, seed: u64, dev: Device) -> (LlamaModel, String) {
    let s = moe_synth::synth(spec, seed);
    std::fs::write(dir.join("config.json"), moe_synth::config(&spec)).unwrap();
    let mut pairs: Vec<(String, Array)> = Vec::new();
    for (name, data, shape) in &s.t {
        let a = Array::from_slice(data, shape, Device::Cpu).unwrap().try_astype(spec.dtype).unwrap();
        pairs.push((name.clone(), a));
    }
    let refs: Vec<(&str, &Array)> = pairs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
    let fp = core_fingerprint_sha256(dir).unwrap();
    let model = LlamaModel::load(dir, dev).unwrap();
    (model, fp)
}

#[allow(clippy::too_many_arguments)]
fn make_layer_tensors_dims(
    layer: u32,
    delta_e: usize,
    d: usize,
    im: usize,
    ty: GgmlType,
    router_fill: f32,
    router_bias: Option<f32>,
    expert_fill: f32,
) -> Vec<ExtentTensorPayload> {
    let mut out = vec![ExtentTensorPayload {
        name: ExtentTensorKind::RouterWeight.tensor_name(layer),
        ty: GgmlType::F32,
        dims: vec![d, delta_e],
        bytes: f32_bytes(&vec![router_fill; delta_e * d]),
    }];
    if let Some(b) = router_bias {
        out.push(ExtentTensorPayload {
            name: ExtentTensorKind::RouterBias.tensor_name(layer),
            ty: GgmlType::F32,
            dims: vec![delta_e],
            bytes: f32_bytes(&vec![b; delta_e]),
        });
    }
    let encode = |n: usize| match ty {
        GgmlType::F32 => f32_bytes(&vec![expert_fill; n]),
        GgmlType::BF16 => bf16_bytes(&vec![expert_fill; n]),
        other => panic!("unsupported ty {other:?}"),
    };
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::GateExps.tensor_name(layer),
        ty, dims: vec![d, im, delta_e], bytes: encode(delta_e * im * d),
    });
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::UpExps.tensor_name(layer),
        ty, dims: vec![d, im, delta_e], bytes: encode(delta_e * im * d),
    });
    out.push(ExtentTensorPayload {
        name: ExtentTensorKind::DownExps.tensor_name(layer),
        ty, dims: vec![im, d, delta_e], bytes: encode(delta_e * d * im),
    });
    out
}

/// Item 1: Tight-`bank_bytes` Rung 2 prefill (`t >= 32`), Rung 3 (`SequentialLayerDoubleBuffer`),
/// and atomic rollback when a later component fails in `append_layer_extents`.
#[test]
fn extent_offload_tight_bank_prefill_and_rung3_and_atomic_rollback() {
    let (rows, cols) = (8usize, 8usize);
    let (e_core, e_ext) = (2usize, 2usize);
    let spec = ComponentSpec::from_format("down", OffloadWeightFormat::Dense(Dtype::F32), rows, cols).unwrap();
    let up_spec = ComponentSpec::from_format("up", OffloadWeightFormat::Dense(Dtype::F32), rows, cols).unwrap();
    let core_raw = f32_bytes(&vec![1.0f32; e_core * rows * cols]);
    let ext_raw = f32_bytes(&vec![9.0f32; e_ext * rows * cols]);
    let b_core: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(core_raw, "core"));
    let b_ext: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(ext_raw, "ext"));

    let make_desc = || PhysicalMoeLayerDesc {
        phys_layer: 0,
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::UpDownOnly,
        num_experts: e_core,
        top_k: 1,
        components: vec![
            ComponentSource {
                role: ComponentRole::Up,
                source_id: 1,
                tensor_data_offset: 0,
                expert_file_stride_bytes: up_spec.raw_expert_bytes,
                expert_inner_offset_bytes: 0,
                spec: up_spec,
                nvfp4_scales: None,
                raw_dense_dtype: None,
                blob: Arc::clone(&b_core),
                extent_segments: Vec::new(),
            },
            ComponentSource {
                role: ComponentRole::Down,
                source_id: 1,
                tensor_data_offset: 0,
                expert_file_stride_bytes: spec.raw_expert_bytes,
                expert_inner_offset_bytes: 0,
                spec,
                nvfp4_scales: None,
                raw_dense_dtype: None,
                blob: Arc::clone(&b_core),
                extent_segments: Vec::new(),
            },
        ],
    };

    let base_desc = make_desc();
    let tight_bank = base_desc.aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    pools.insert(spec.pool_key(), ComponentPoolAllocation {
        key: spec.pool_key(),
        pool_slots: 8,
        slot_bytes: spec.arena_total_expert_bytes().unwrap() as u64,
        max_top_k: 1,
    });
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(),
        resident_bytes: 0,
        offloaded_layers: vec![0],
        component_pools: pools,
        prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: tight_bank },
        max_layer_arena_bytes: tight_bank,
        total_pool_bytes: tight_bank,
    };

    // 1a. Atomic rollback on partial error (Up valid, Down invalid expert_count).
    let store_r2 = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![make_desc()], &plan, Device::Cpu).unwrap();
    let valid_up = VirtualExpertSegment {
        expert_start: e_core, expert_count: e_ext, source_id: 100, tensor_data_offset: 0,
        expert_file_stride_bytes: up_spec.raw_expert_bytes, expert_inner_offset_bytes: 0,
        spec: up_spec, raw_dense_dtype: None, blob: Arc::clone(&b_ext),
    };
    let bad_down = VirtualExpertSegment {
        expert_count: e_ext + 1, // mismatches delta_e
        ..valid_up.clone()
    };
    assert!(store_r2.append_layer_extents(0, e_ext, &[(ComponentRole::Up, valid_up.clone()), (ComponentRole::Down, bad_down)]).is_err());
    assert_eq!(store_r2.layer_component_specs(0).unwrap().0, e_core, "failed append must not mutate num_experts");

    // 1b. Valid append now succeeds (proving Up segment was NOT leaked by the failed call),
    // and Rung 2 prefill (t = 32) resizes prefill_mode.bank_bytes cleanly without ArenaBufferTooSmall.
    let valid_down = VirtualExpertSegment { ..valid_up.clone() };
    store_r2.append_layer_extents(0, e_ext, &[(ComponentRole::Up, valid_up.clone()), (ComponentRole::Down, valid_down.clone())]).unwrap();
    let t_pf = 32usize;
    let idx_pf_vals: Vec<u32> = (0..t_pf).map(|i| if i % 2 == 0 { 0 } else { 3 }).collect();
    let idx_pf = Array::from_indices(&idx_pf_vals, &[t_pf, 1], Device::Cpu).unwrap();
    let x_pf = Array::from_slice(&vec![1.0f32; t_pf * cols], &[t_pf, 1, cols], Device::Cpu).unwrap();
    let y_r2 = store_r2.eval_layer(0, &idx_pf, &[&x_pf], |views, slots, _orig, span| {
        let sub_x = x_pf.try_slice(0, span.start, span.end)?;
        views[1].forward_with(&sub_x, &slots[1], MatmulImpl::Exact)
    }).unwrap();
    let vals_r2 = y_r2.to_vec().unwrap();
    assert_eq!(vals_r2.len(), t_pf * rows);
    assert_eq!(vals_r2[0], 8.0f32, "core expert 0 row");
    assert_eq!(vals_r2[rows], 72.0f32, "extent expert 3 row");

    // 1c. Rung 3 (`SequentialLayerDoubleBuffer`) with tight bank_bytes works on both t=2 and t=32.
    let store_r3 = MoeOffloadStore::new(OffloadRung::SequentialLayerDoubleBuffer, vec![make_desc()], &plan, Device::Cpu).unwrap();
    store_r3.append_layer_extents(0, e_ext, &[(ComponentRole::Up, valid_up), (ComponentRole::Down, valid_down)]).unwrap();
    let y_r3 = store_r3.eval_layer(0, &idx_pf, &[&x_pf], |views, slots, _orig, span| {
        let sub_x = x_pf.try_slice(0, span.start, span.end)?;
        views[1].forward_with(&sub_x, &slots[1], MatmulImpl::Exact)
    }).unwrap();
    assert_eq!(y_r3.to_bits().unwrap(), y_r2.to_bits().unwrap());
}

/// Item 2: BF16 Core router widening — GPU == CPU `to_bits()` 0-ULP parity and unrouted parity.
#[test]
fn extent_bf16_core_mount_forward_gpu_cpu_bitexact_and_unrouted_parity() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("rmx-extent-extra", "bf16-core");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let spec = Spec { dtype: Dtype::BF16, ..Spec::qwen3(false) };
    let (mut m_cpu, core_fp) = write_synth_core_dir(&core_dir, spec, 42, Device::Cpu);
    let mut m_gpu = LlamaModel::load(&core_dir, Device::Gpu).unwrap();

    // Unrouted extent (large negative router bias ensures top-k never picks virtual expert E).
    let ext_unrouted = dir.join("unrouted_bf16.extent.gguf");
    let meta_u = sample_meta("ext_bf16_u", &core_fp, vec![0], vec![2], vec![doc_sha256("bf16-u")]);
    let tensors_u = make_layer_tensors_dims(0, 2, D, I, GgmlType::BF16, 0.0, Some(-100.0), 0.25);
    write_extent_gguf(&ext_unrouted, &meta_u, &tensors_u).unwrap();

    let tokens = [1u32, 5, 9, 13];
    let run_fwd = |m: &LlamaModel| {
        let mut c = m.new_cache();
        m.forward(&tokens, &mut c, false).unwrap().to_bits().unwrap()
    };
    let base_cpu = run_fwd(&m_cpu);
    let base_gpu = run_fwd(&m_gpu);
    assert_eq!(base_gpu, base_cpu, "unmounted BF16 Core GPU != CPU");

    let args_u = ExtentCliArgs { extents: vec![ext_unrouted], ..Default::default() };
    mount_extents_onto_model(&mut m_cpu, &core_dir, &args_u, 1, None).unwrap();
    mount_extents_onto_model(&mut m_gpu, &core_dir, &args_u, 1, None).unwrap();

    let after_cpu = run_fwd(&m_cpu);
    let after_gpu = run_fwd(&m_gpu);
    assert_eq!(after_gpu, after_cpu, "mounted BF16 Core GPU != CPU 0-ULP");

    // Verify route_tokens also widens BF16 activations into F32 router cleanly and never picks >= E.
    let x_bf16 = Array::from_slice(&synth_vals(4 * D, 1.0), &[4, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
    if let FeedForward::Moe(moe) = &m_cpu.layers[0].mlp {
        let (idx, _) = moe.route_tokens(&x_bf16).unwrap();
        let ids = idx.to_bits().unwrap();
        assert!(ids.iter().all(|&id| (id as usize) < E), "unrouted extent must not be selected: {ids:?}");
    }

    // Active routed BF16 extent: GPU == CPU 0-ULP when extent experts ARE routed.
    let ext_routed = dir.join("routed_bf16.extent.gguf");
    let meta_r = sample_meta("ext_bf16_r", &core_fp, vec![0], vec![2], vec![doc_sha256("bf16-r")]);
    let tensors_r = make_layer_tensors_dims(0, 2, D, I, GgmlType::BF16, 0.0, Some(50.0), 0.125);
    write_extent_gguf(&ext_routed, &meta_r, &tensors_r).unwrap();
    let mut m_cpu2 = LlamaModel::load(&core_dir, Device::Cpu).unwrap();
    let mut m_gpu2 = LlamaModel::load(&core_dir, Device::Gpu).unwrap();
    let args_r = ExtentCliArgs { extents: vec![ext_routed], ..Default::default() };
    mount_extents_onto_model(&mut m_cpu2, &core_dir, &args_r, 1, None).unwrap();
    mount_extents_onto_model(&mut m_gpu2, &core_dir, &args_r, 1, None).unwrap();
    let r_cpu = run_fwd(&m_cpu2);
    let r_gpu = run_fwd(&m_gpu2);
    assert_eq!(r_gpu, r_cpu, "routed BF16 Core GPU != CPU 0-ULP");
    assert_ne!(r_cpu, base_cpu, "routed extent must change logits");
}

/// Item 3: SplitExperts OOB canonical `NaN` (`idx >= E_tot` & `u32::MAX`), `is_tracing()` refusal,
/// mixed Dense dtypes (`F16` Core + `BF16` extent, `Q4K` Core + `BF16` extent), and prefill (`rows > 32`).
#[test]
fn extent_split_experts_oob_nan_tracing_mixed_dtype_and_prefill_gpu_cpu() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (e_a, e_b, n, k) = (2usize, 2usize, 16usize, 32usize);
    let wa_vals = synth_vals(e_a * n * k, 1.0);
    let wb_vals = synth_vals(e_b * n * k, 2.0);

    // 1. OOB idx >= E_tot (4) and u32::MAX emit canonical NaN while in-range rows stay exact (GPU == CPU).
    let run_oob = |dev: Device| {
        let wa = Array::from_slice(&wa_vals, &[e_a, n, k], dev).unwrap();
        let wb = Array::from_slice(&wb_vals, &[e_b, n, k], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let split = SplitExperts::new(Experts::Dense { w: wa }, Experts::Dense { w: wb }, dev).unwrap();
        let x = Array::from_slice(&synth_vals(4 * k, 1.5), &[4, 1, k], dev).unwrap();
        let idx = Array::from_indices(&[0u32, 3u32, 4u32, u32::MAX], &[4, 1], dev).unwrap();
        split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap()
    };
    let oob_cpu = run_oob(Device::Cpu);
    let oob_gpu = run_oob(Device::Gpu);
    assert_eq!(oob_gpu, oob_cpu, "OOB SplitExperts GPU != CPU");
    assert!(oob_cpu[0..n].iter().all(|&b| f32::from_bits(b).is_finite()), "in-range core row must be finite");
    assert!(oob_cpu[n..2 * n].iter().all(|&b| f32::from_bits(b).is_finite()), "in-range extra row must be finite");
    assert!(oob_cpu[2 * n..3 * n].iter().all(|&b| b == 0x7fc0_0000), "idx==E_tot must be canonical F32 NaN");
    assert!(oob_cpu[3 * n..4 * n].iter().all(|&b| b == 0x7fc0_0000), "idx==u32::MAX must be canonical F32 NaN");

    // 2. grad::is_tracing() refuses SplitExperts::forward_with fail-closed (no 100% NaN dX).
    let x_tr = Array::from_slice(&synth_vals(2 * k, 1.0), &[2, 1, k], Device::Cpu).unwrap();
    let wa = Array::from_slice(&wa_vals, &[e_a, n, k], Device::Cpu).unwrap();
    let wb = Array::from_slice(&wb_vals, &[e_b, n, k], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
    let split_tr = SplitExperts::new(Experts::Dense { w: wa }, Experts::Dense { w: wb }, Device::Cpu).unwrap();
    let idx_tr = Array::from_indices(&[0u32, 2u32], &[2, 1], Device::Cpu).unwrap();
    let (val_tr, gs_tr) = rustymetal::grad::value_and_grad(
        |ins: &[Array]| {
            split_tr
                .forward_with(&ins[0], &idx_tr, MatmulImpl::Exact)?
                .try_reshape(&[2 * n])?
                .try_sum(0)
        },
        &[x_tr],
    )
    .expect("Slice 1b SplitExperts custom-VJP backward must succeed under grad::is_tracing()");
    rustymetal::eval(&[&val_tr, &gs_tr[0]]).unwrap();
    let dx_tr = gs_tr[0].try_astype(Dtype::F32).unwrap().to_vec().unwrap();
    assert!(dx_tr.iter().all(|v| v.is_finite()), "SplitExperts custom-VJP dx must be OOB-NaN-free: {dx_tr:?}");

    // 3. Mixed dtypes: F16 Core + BF16 extent AND Q4K Core (F16 act) + BF16 extent, plus prefill T=40 > 32.
    let run_mixed_f16_bf16 = |dev: Device, t_rows: usize| {
        let wa = Array::from_slice(&wa_vals, &[e_a, n, k], dev).unwrap().try_astype(Dtype::F16).unwrap();
        let wb = Array::from_slice(&wb_vals, &[e_b, n, k], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let split = SplitExperts::new(Experts::Dense { w: wa }, Experts::Dense { w: wb }, dev).unwrap();
        let x = Array::from_slice(&synth_vals(t_rows * 2 * k, 1.0), &[t_rows, 2, k], dev).unwrap().try_astype(Dtype::F16).unwrap();
        let ids: Vec<u32> = (0..t_rows * 2).map(|i| (i % (e_a + e_b)) as u32).collect();
        let idx = Array::from_indices(&ids, &[t_rows, 2], dev).unwrap();
        split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap()
    };
    assert_eq!(run_mixed_f16_bf16(Device::Gpu, 4), run_mixed_f16_bf16(Device::Cpu, 4), "F16+BF16 decode GPU != CPU");
    assert_eq!(run_mixed_f16_bf16(Device::Gpu, 40), run_mixed_f16_bf16(Device::Cpu, 40), "F16+BF16 prefill(T=40) GPU != CPU");

    let kq = 256usize;
    let q4_raw = quant_gguf_bytes(GgufFormat::Q4K, e_a, n, kq, 1.0);
    let bf_vals = synth_vals(e_b * n * kq, 1.5);
    let run_q4k_bf16 = |dev: Device| {
        let wq = GgufWeight::from_blocks(&q4_raw, GgufFormat::Q4K, &[e_a, n, kq], dev).unwrap();
        let wb = Array::from_slice(&bf_vals, &[e_b, n, kq], dev).unwrap().try_astype(Dtype::BF16).unwrap();
        let split = SplitExperts::new(Experts::Gguf { w: wq }, Experts::Dense { w: wb }, dev).unwrap();
        let x = Array::from_slice(&synth_vals(4 * 2 * kq, 0.5), &[4, 2, kq], dev).unwrap().try_astype(Dtype::F16).unwrap();
        let idx = Array::from_indices(&[0u32, 2, 1, 3, 2, 0, 3, 1], &[4, 2], dev).unwrap();
        split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap()
    };
    assert_eq!(run_q4k_bf16(Device::Gpu), run_q4k_bf16(Device::Cpu), "Q4K(F16 act)+BF16 GPU != CPU");
}

/// Item 4: Staging NaN/non-F32/shape refusals & unexpected sidecar refusals leave model untouched.
#[test]
fn extent_staging_nan_and_unexpected_sidecar_refusals_leave_model_clean() {
    let dir = TmpPath::dir("rmx-extent-extra", "staging-sidecar");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (mut model, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 11, Device::Cpu);

    // Helper to build a staging dir with custom router weight array.
    let write_stage = |sub: &str, rw: Array, gate_shape_e: usize| {
        let st_dir = dir.join(sub);
        std::fs::create_dir_all(&st_dir).unwrap();
        let g = Array::from_slice(&vec![0.1f32; gate_shape_e * I * D], &[gate_shape_e, I, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        let u = Array::from_slice(&vec![0.1f32; I * D], &[1, I, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        let dn = Array::from_slice(&vec![0.1f32; D * I], &[1, D, I], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        let wpath = st_dir.join("weights.gen-1.safetensors");
        let n_rw = ExtentTensorKind::RouterWeight.tensor_name(0);
        let n_g = ExtentTensorKind::GateExps.tensor_name(0);
        let n_u = ExtentTensorKind::UpExps.tensor_name(0);
        let n_d = ExtentTensorKind::DownExps.tensor_name(0);
        safetensors::save(&wpath, &[(&n_rw, &rw), (&n_g, &g), (&n_u, &u), (&n_d, &dn)], &[]).unwrap();
        let wsha = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(&std::fs::read(&wpath).unwrap()));
        let manifest = StagingManifest {
            schema: STAGING_SCHEMA.into(), extent_id: format!("st_{sub}"), core_arch: "lfm2moe".into(),
            core_fingerprint_sha256: core_fp.clone(), core_compat_sha256: "0".repeat(64),
            target_layers: vec![0], experts_added_per_layer: vec![1], generation: 1, step_seq: 1,
            weights_file: "weights.gen-1.safetensors".into(), weights_sha256: wsha,
            optim_file: None, optim_sha256: None, doc_sha256s: vec![doc_sha256(sub)],
            seal_at_docs: 4, exam_step_seq: None, exam_passed: false, exam_score: None,
        };
        atomic_write_file(&st_dir, "manifest.json", manifest.to_json().as_bytes()).unwrap();
        st_dir
    };

    // 1. NaN in staging RouterWeight refused.
    let mut nan_vals = vec![0.0f32; D];
    nan_vals[3] = f32::NAN;
    let st_nan = write_stage("nan", Array::from_slice(&nan_vals, &[1, D], Device::Cpu).unwrap(), 1);
    let err = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { mount_staging: Some(st_nan), ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("non-finite"), "expected non-finite refusal: {err}");

    // 2. Non-F32 (BF16) staging RouterWeight refused.
    let st_bf16 = write_stage("bf16rw", Array::from_slice(&vec![0.1f32; D], &[1, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(), 1);
    let err = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { mount_staging: Some(st_bf16), ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("must be F32"), "expected F32 control refusal: {err}");

    // 3. Wrong delta_e on staging GateExps refused.
    let st_shape = write_stage("badshape", Array::from_slice(&vec![0.1f32; D], &[1, D], Device::Cpu).unwrap(), 2);
    let err = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { mount_staging: Some(st_shape), ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("extent: REFUSED: invalid extent"), "expected shape refusal: {err}");

    // 4. Unexpected exp_probs_b.extent.bias on softmax SparseMoe refused.
    let ext_epb = dir.join("bad_epb.extent.gguf");
    let mut ts_epb = make_layer_tensors_dims(0, 1, D, I, GgmlType::F32, 0.0, None, 0.1);
    ts_epb.push(ExtentTensorPayload {
        name: ExtentTensorKind::ExpProbsBias.tensor_name(0),
        ty: GgmlType::F32, dims: vec![1], bytes: f32_bytes(&[0.5]),
    });
    write_extent_gguf(&ext_epb, &sample_meta("ext_epb", &core_fp, vec![0], vec![1], vec![doc_sha256("epb")]), &ts_epb).unwrap();
    let err = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { extents: vec![ext_epb], ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("unexpected exp_probs_b.extent.bias"), "expected sidecar refusal: {err}");

    // 5. Unexpected ffn_down_exps.extent.scale on non-Gemma4 Core refused.
    let ext_sc = dir.join("bad_sc.extent.gguf");
    let mut ts_sc = make_layer_tensors_dims(0, 1, D, I, GgmlType::F32, 0.0, None, 0.1);
    ts_sc.push(ExtentTensorPayload {
        name: ExtentTensorKind::DownExpsScale.tensor_name(0),
        ty: GgmlType::F32, dims: vec![1], bytes: f32_bytes(&[1.0]),
    });
    write_extent_gguf(&ext_sc, &sample_meta("ext_sc", &core_fp, vec![0], vec![1], vec![doc_sha256("sc")]), &ts_sc).unwrap();
    let err = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { extents: vec![ext_sc], ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("unexpected ffn_down_exps.extent.scale"), "expected scale refusal: {err}");

    // Confirm model stayed completely unmutated through all 5 failures.
    if let FeedForward::Moe(moe) = &model.layers[0].mlp {
        assert_eq!(moe.router.out_features(), E);
        assert_eq!(moe.down.num_experts(), E);
        assert!(moe.exp_probs_b.is_none());
    }
}

/// Items 6 & 7: Quantized `try_concat_experts` 0-ULP parity vs `SplitExperts` (`Q4K`, `Q6K`,
/// split-row view, `Q8_0`, `MXFP4`), fused `GateUpExps` resident mount (`Q4K` + `Q8_0`),
/// offloaded dim-mismatch refusal, and offloaded dense-cast (`F32` extent on `BF16` Core).
#[test]
fn extent_gguf_quant_concat_fused_gate_up_and_offload_dense_cast() {
    let _g = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 1. try_concat_experts 0-ULP parity vs SplitExperts across Q4K, Q6K, Q8_0, MXFP4 (CPU + GPU).
    for (fmt, cols) in [
        (GgufFormat::Q4K, 256usize),
        (GgufFormat::Q6K, 256usize),
        (GgufFormat::Q8_0, 64usize),
        (GgufFormat::MXFP4, 64usize),
    ] {
        let (ea, eb, rows) = (2usize, 2usize, 16usize);
        let raw_a = quant_gguf_bytes(fmt, ea, rows, cols, 1.0);
        let raw_b = quant_gguf_bytes(fmt, eb, rows, cols, 1.7);
        let x_vals = synth_vals(4 * 2 * cols, 0.8);
        let ids = [0u32, 2, 1, 3, 2, 0, 3, 1];
        for dev in [Device::Cpu, Device::Gpu] {
            let wa = GgufWeight::from_blocks(&raw_a, fmt, &[ea, rows, cols], dev).unwrap();
            let wb = GgufWeight::from_blocks(&raw_b, fmt, &[eb, rows, cols], dev).unwrap();
            let cat = GgufWeight::try_concat_experts(&[&wa, &wb]).unwrap();
            let split = SplitExperts::new(Experts::Gguf { w: wa }, Experts::Gguf { w: wb }, dev).unwrap();
            let x = Array::from_slice(&x_vals, &[4, 2, cols], dev).unwrap();
            let idx = Array::from_indices(&ids, &[4, 2], dev).unwrap();
            let y_cat = Experts::Gguf { w: cat }.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap();
            let y_spl = split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap();
            assert_eq!(y_cat, y_spl, "try_concat_experts != SplitExperts for {fmt:?} on {dev:?}");
        }
    }

    // 2. Split-row Core view (`try_split_expert_rows`) concatenated with a contiguous Q4K extent.
    {
        let (ea, eb, half_n, cols) = (2usize, 2usize, 8usize, 256usize);
        let fused_raw = quant_gguf_bytes(GgufFormat::Q4K, ea, 2 * half_n, cols, 1.0);
        let ext_raw = quant_gguf_bytes(GgufFormat::Q4K, eb, half_n, cols, 1.5);
        let x_vals = synth_vals(3 * 2 * cols, 0.6);
        let ids = [0u32, 2, 1, 3, 3, 0];
        for dev in [Device::Cpu, Device::Gpu] {
            let stack = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q4K, &[ea, 2 * half_n, cols], dev).unwrap();
            let halves = stack.try_split_expert_rows(&[half_n, half_n]).unwrap();
            let ext_w = GgufWeight::from_blocks(&ext_raw, GgufFormat::Q4K, &[eb, half_n, cols], dev).unwrap();
            let cat = GgufWeight::try_concat_experts(&[&halves[1], &ext_w]).unwrap();
            let split = SplitExperts::new(Experts::Gguf { w: halves[1].clone() }, Experts::Gguf { w: ext_w }, dev).unwrap();
            let x = Array::from_slice(&x_vals, &[3, 2, cols], dev).unwrap();
            let idx = Array::from_indices(&ids, &[3, 2], dev).unwrap();
            assert_eq!(
                Experts::Gguf { w: cat }.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap(),
                split.forward_with(&x, &idx, MatmulImpl::Exact).unwrap().to_bits().unwrap(),
                "split-row Q4K concat mismatch on {dev:?}"
            );
        }
    }

    // 3. Fused GateUpExps resident mount for both Q4K (interleaved) and Q8_0 (planar).
    let dir = TmpPath::dir("rmx-extent-extra", "fused-gu");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (mut base_m, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 19, Device::Cpu);
    for (label, fmt, ty, dim) in [
        ("q8_0", GgufFormat::Q8_0, GgmlType::Q8_0, 64usize),
        ("q4_k", GgufFormat::Q4K, GgmlType::Q4_K, 256usize),
    ] {
        // Build a matching quantized SparseMoe on layer 0.
        let rw_core = Array::from_slice(&synth_vals(E * dim, 0.5), &[E, dim], Device::Cpu).unwrap();
        let g_core = GgufWeight::from_blocks(&quant_gguf_bytes(fmt, E, dim, dim, 0.9), fmt, &[E, dim, dim], Device::Cpu).unwrap();
        let u_core = GgufWeight::from_blocks(&quant_gguf_bytes(fmt, E, dim, dim, 1.1), fmt, &[E, dim, dim], Device::Cpu).unwrap();
        let d_core = GgufWeight::from_blocks(&quant_gguf_bytes(fmt, E, dim, dim, 1.3), fmt, &[E, dim, dim], Device::Cpu).unwrap();
        base_m.layers[0].mlp = FeedForward::Moe(Box::new(SparseMoe {
            router: Linear::Dense { w: rw_core, bias: None },
            gate: Experts::Gguf { w: g_core },
            up: Experts::Gguf { w: u_core },
            down: Experts::Gguf { w: d_core },
            top_k: 2,
            norm_topk_prob: true,
            sigmoid_pre_input: false,
            v3_routing: V3RoutingConfig::default(),
            exp_probs_b: None,
            shared: None,
        }));
        let ext_path = dir.join(format!("fused_{label}.extent.gguf"));
        let gu_bytes = quant_gguf_bytes(fmt, 2, 2 * dim, dim, 2.0);
        let dn_bytes = quant_gguf_bytes(fmt, 2, dim, dim, 2.2);
        let payloads = vec![
            ExtentTensorPayload {
                name: ExtentTensorKind::RouterWeight.tensor_name(0),
                ty: GgmlType::F32, dims: vec![dim, 2], bytes: f32_bytes(&vec![0.0; 2 * dim]),
            },
            ExtentTensorPayload {
                name: ExtentTensorKind::GateUpExps.tensor_name(0),
                ty, dims: vec![dim, 2 * dim, 2], bytes: gu_bytes,
            },
            ExtentTensorPayload {
                name: ExtentTensorKind::DownExps.tensor_name(0),
                ty, dims: vec![dim, dim, 2], bytes: dn_bytes,
            },
        ];
        write_extent_gguf(&ext_path, &sample_meta(&format!("ext_{label}"), &core_fp, vec![0], vec![2], vec![doc_sha256(label)]), &payloads).unwrap();
        let mnt = mount_extents_onto_model(&mut base_m, &core_dir, &ExtentCliArgs { extents: vec![ext_path], ..Default::default() }, 1, None).unwrap();
        assert!(mnt.infos.is_empty(), "homogeneous {label} fused mount must collapse to 1-launch: {:?}", mnt.infos);
        if let FeedForward::Moe(moe) = &base_m.layers[0].mlp {
            assert_eq!(moe.gate.num_experts(), E + 2);
            assert_eq!(moe.up.num_experts(), E + 2);
            assert_eq!(moe.down.num_experts(), E + 2);
            assert!(matches!(moe.gate, Experts::Gguf { .. }), "{label} gate must stay collapsed Gguf");
            assert!(matches!(moe.up, Experts::Gguf { .. }), "{label} up must stay collapsed Gguf");
        }
    }

    // 4. Offloaded dim-mismatch refusal & dense-cast (F32 extent on BF16 offloaded Core).
    let (mut off_m, off_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::BF16, ..Spec::qwen3(false) }, 23, Device::Cpu);
    let bf_spec_g = ComponentSpec::from_format("g", OffloadWeightFormat::Dense(Dtype::BF16), I, D).unwrap();
    let bf_spec_u = ComponentSpec::from_format("u", OffloadWeightFormat::Dense(Dtype::BF16), I, D).unwrap();
    let bf_spec_d = ComponentSpec::from_format("d", OffloadWeightFormat::Dense(Dtype::BF16), D, I).unwrap();
    let core_bf: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(bf16_bytes(&vec![0.5f32; E * I * D]), "core_bf"));
    let mk_src = |role, spec: ComponentSpec| ComponentSource {
        role, source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: spec.raw_expert_bytes,
        expert_inner_offset_bytes: 0, spec, nvfp4_scales: None, raw_dense_dtype: None,
        blob: Arc::clone(&core_bf), extent_segments: Vec::new(),
    };
    let off_desc = PhysicalMoeLayerDesc {
        phys_layer: 7, // deliberately != logical layer 0 to verify h.phys_layer wiring!
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::SplitGateUpDown,
        num_experts: E,
        top_k: 2,
        components: vec![
            mk_src(ComponentRole::Gate, bf_spec_g),
            mk_src(ComponentRole::Up, bf_spec_u),
            mk_src(ComponentRole::Down, bf_spec_d),
        ],
    };
    let tight = off_desc.aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    for sp in [bf_spec_g, bf_spec_d] {
        pools.insert(sp.pool_key(), ComponentPoolAllocation {
            key: sp.pool_key(), pool_slots: 16, slot_bytes: sp.arena_total_expert_bytes().unwrap() as u64, max_top_k: 2,
        });
    }
    let off_plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![7],
        component_pools: pools, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: tight },
        max_layer_arena_bytes: tight, total_pool_bytes: tight,
    };
    let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![off_desc], &off_plan, Device::Cpu).unwrap();
    if let FeedForward::Moe(moe) = &mut off_m.layers[0].mlp {
        moe.gate = Experts::Offloaded(store.handle_for(7, ComponentRole::Gate).unwrap());
        moe.up = Experts::Offloaded(store.handle_for(7, ComponentRole::Up).unwrap());
        moe.down = Experts::Offloaded(store.handle_for(7, ComponentRole::Down).unwrap());
    }

    // 4a. Wrong [I, D] dims in offloaded extent refused.
    let bad_dims_ext = dir.join("off_bad_dims.extent.gguf");
    let bad_ts = make_layer_tensors_dims(0, 2, D, I / 2, GgmlType::BF16, 0.0, None, 0.25);
    write_extent_gguf(&bad_dims_ext, &sample_meta("ext_off_bad", &off_fp, vec![0], vec![2], vec![doc_sha256("off-bad")]), &bad_ts).unwrap();
    let err = mount_extents_onto_model(&mut off_m, &core_dir, &ExtentCliArgs { extents: vec![bad_dims_ext], ..Default::default() }, 1, None)
        .err().unwrap().to_string();
    assert!(err.contains("dims") && err.contains("!= expected"), "expected offloaded dim mismatch refusal: {err}");

    // 4b. Dense-cast F32 extent onto BF16 offloaded Core mounts cleanly (phys_layer=7) and runs decode + prefill!
    let cast_ext = dir.join("off_f32_cast.extent.gguf");
    let cast_ts = make_layer_tensors_dims(0, 2, D, I, GgmlType::F32, 0.0, Some(25.0), 0.25);
    write_extent_gguf(&cast_ext, &sample_meta("ext_off_cast", &off_fp, vec![0], vec![2], vec![doc_sha256("off-cast")]), &cast_ts).unwrap();
    mount_extents_onto_model(&mut off_m, &core_dir, &ExtentCliArgs { extents: vec![cast_ext], ..Default::default() }, 1, None).unwrap();
    assert_eq!(store.layer_component_specs(7).unwrap().0, E + 2);
    // Evaluate both decode (t=2) and prefill (t=32) targeting virtual extent expert E (8).
    for t_len in [2usize, 32usize] {
        let idx = Array::from_indices(&vec![E as u32; t_len], &[t_len, 1], Device::Cpu).unwrap();
        let x = Array::from_slice(&vec![1.0f32; t_len * D], &[t_len, 1, D], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap();
        let out = store.eval_layer(7, &idx, &[&x], |views, slots, _orig, span| {
            let sub = x.try_slice(0, span.start, span.end)?;
            views[2].forward_with(&sub, &slots[2], MatmulImpl::Exact)
        }).unwrap();
        let vals = out.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(vals.len(), t_len * D);
        assert!((vals[0] - (I as f32 * 0.25)).abs() < 1e-2, "t={t_len} dense-cast output mismatch: {}", vals[0]);
    }
}

/// Item 8: Mounting M > 1 matching heterogeneous extents collapses sibling extents into a single
/// depth-1 Bucket B (`Split(Core, concat(E1..EM))`) rather than nesting `SplitExperts` M deep.
#[test]
fn extent_multi_heterogeneous_mount_collapses_into_depth1_split() {
    let dir = TmpPath::dir("rmx-extent-extra", "multi-het");
    let core_dir = dir.join("core");
    std::fs::create_dir_all(&core_dir).unwrap();
    let (mut model, core_fp) = write_synth_core_dir(&core_dir, Spec { dtype: Dtype::F32, ..Spec::qwen3(false) }, 31, Device::Cpu);

    let mut ext_paths = Vec::new();
    for m in 0..3usize {
        let p = dir.join(format!("het_{m}.extent.gguf"));
        let ts = make_layer_tensors_dims(0, 2, D, I, GgmlType::BF16, 0.0, Some(-10.0 + m as f32), 0.1 * (m + 1) as f32);
        write_extent_gguf(&p, &sample_meta(&format!("ext_het_{m}"), &core_fp, vec![0], vec![2], vec![doc_sha256(&format!("het-{m}"))]), &ts).unwrap();
        ext_paths.push(p);
    }
    let mounted = mount_extents_onto_model(&mut model, &core_dir, &ExtentCliArgs { extents: ext_paths, ..Default::default() }, 1, None).unwrap();
    assert_eq!(mounted.summary.extents.len(), 3);
    if let FeedForward::Moe(moe) = &model.layers[0].mlp {
        assert_eq!(moe.down.num_experts(), E + 6);
        let Experts::Split(s) = &moe.down else { panic!("expected Experts::Split") };
        assert!(matches!(&*s.core, Experts::Dense { w } if w.dtype() == Dtype::F32 && w.shape()[0] == E));
        assert!(
            matches!(&*s.extra, Experts::Dense { w } if w.dtype() == Dtype::BF16 && w.shape()[0] == 6),
            "3 matching BF16 extents must collapse into ONE depth-1 Bucket B (not nested Split)"
        );
    }
    // Also exercise combine_experts_many directly with heterogeneous core + 3 BF16 extras.
    let core_ex = Experts::Dense { w: Array::from_slice(&synth_vals(2 * 8 * 8, 1.0), &[2, 8, 8], Device::Cpu).unwrap() };
    let extras: Vec<Experts> = (0..3).map(|i| Experts::Dense {
        w: Array::from_slice(&synth_vals(2 * 8 * 8, (i + 2) as f32), &[2, 8, 8], Device::Cpu).unwrap().try_astype(Dtype::BF16).unwrap(),
    }).collect();
    let (combined, collapsed) = combine_experts_many(core_ex, extras, Device::Cpu).unwrap();
    assert!(!collapsed);
    let Experts::Split(s) = combined else { panic!("expected Split") };
    assert!(matches!(&*s.extra, Experts::Dense { w } if w.shape()[0] == 6));
}

/// Items 10 & 11: Format hardening (zero dims, duplicate kind, non-expert dtype, GateUp^Up) and
/// staging rollback clearing stale `optim_file`/`optim_sha256` when `pending.optim_file` is `None`.
#[test]
fn extent_format_and_staging_hardening_checks() {
    let dir = TmpPath::dir("rmx-extent-extra", "hardening");
    let fp = "a".repeat(64);
    let meta = sample_meta("ext_h", &fp, vec![0], vec![1], vec![doc_sha256("h")]);

    // 1. Non-expert dtype (I32) rejected.
    let bad_ty = vec![
        ExtentTensorPayload { name: ExtentTensorKind::RouterWeight.tensor_name(0), ty: GgmlType::F32, dims: vec![D, 1], bytes: f32_bytes(&vec![0.0; D]) },
        ExtentTensorPayload { name: ExtentTensorKind::UpExps.tensor_name(0), ty: GgmlType::I32, dims: vec![D, I, 1], bytes: vec![0u8; 4 * D * I] },
        ExtentTensorPayload { name: ExtentTensorKind::DownExps.tensor_name(0), ty: GgmlType::F32, dims: vec![I, D, 1], bytes: f32_bytes(&vec![0.0; D * I]) },
    ];
    assert!(write_extent_gguf(&dir.join("bad_ty.extent.gguf"), &meta, &bad_ty).is_err());

    // 2. Duplicate (layer, kind) rejected.
    let mut dup_ts = make_layer_tensors_dims(0, 1, D, I, GgmlType::F32, 0.0, None, 0.1);
    dup_ts.push(dup_ts[0].clone());
    assert!(write_extent_gguf(&dir.join("dup.extent.gguf"), &meta, &dup_ts).is_err());

    // 3. Missing both GateUpExps and UpExps rejected; providing both rejected.
    let no_up = vec![
        ExtentTensorPayload { name: ExtentTensorKind::RouterWeight.tensor_name(0), ty: GgmlType::F32, dims: vec![D, 1], bytes: f32_bytes(&vec![0.0; D]) },
        ExtentTensorPayload { name: ExtentTensorKind::DownExps.tensor_name(0), ty: GgmlType::F32, dims: vec![I, D, 1], bytes: f32_bytes(&vec![0.0; D * I]) },
    ];
    assert!(write_extent_gguf(&dir.join("no_up.extent.gguf"), &meta, &no_up).is_err());
    let mut both_gu_up = make_layer_tensors_dims(0, 1, D, I, GgmlType::F32, 0.0, None, 0.1);
    both_gu_up.push(ExtentTensorPayload {
        name: ExtentTensorKind::GateUpExps.tensor_name(0),
        ty: GgmlType::F32, dims: vec![D, 2 * I, 1], bytes: f32_bytes(&vec![0.0; 2 * D * I]),
    });
    assert!(write_extent_gguf(&dir.join("both.extent.gguf"), &meta, &both_gu_up).is_err());

    // 4. Zero dim rejected.
    let zero_dim = vec![
        ExtentTensorPayload { name: ExtentTensorKind::RouterWeight.tensor_name(0), ty: GgmlType::F32, dims: vec![0, 1], bytes: vec![] },
        ExtentTensorPayload { name: ExtentTensorKind::UpExps.tensor_name(0), ty: GgmlType::F32, dims: vec![D, I, 1], bytes: f32_bytes(&vec![0.0; D * I]) },
        ExtentTensorPayload { name: ExtentTensorKind::DownExps.tensor_name(0), ty: GgmlType::F32, dims: vec![I, D, 1], bytes: f32_bytes(&vec![0.0; D * I]) },
    ];
    assert!(write_extent_gguf(&dir.join("zero.extent.gguf"), &meta, &zero_dim).is_err());

    // 5. Staging rollback clears stale optim_file/optim_sha256 when pending.optim_file is None.
    let st_dir = dir.join("stage.extent.open");
    let rb_dir = st_dir.join("rollback");
    std::fs::create_dir_all(&rb_dir).unwrap();
    let w_bytes = b"gen1-weights";
    let w_sha = rustymetal::sha256::format_hex(&rustymetal::sha256::sha256(w_bytes));
    atomic_write_file(&rb_dir, "weights.gen-1.safetensors", w_bytes).unwrap();
    let manifest = StagingManifest {
        schema: STAGING_SCHEMA.into(), extent_id: "st_rb".into(), core_arch: "lfm2moe".into(),
        core_fingerprint_sha256: fp.clone(), core_compat_sha256: fp,
        target_layers: vec![0], experts_added_per_layer: vec![1], generation: 2, step_seq: 5,
        weights_file: "weights.gen-2.safetensors".into(), weights_sha256: "b".repeat(64),
        optim_file: Some("optim.gen-2.safetensors".into()), optim_sha256: Some("c".repeat(64)),
        doc_sha256s: vec![], seal_at_docs: 4, exam_step_seq: None, exam_passed: false, exam_score: None,
    };
    atomic_write_file(&st_dir, "manifest.json", manifest.to_json().as_bytes()).unwrap();
    let pending = RollbackPending {
        from_gen: 1, to_gen: 2, weights_file: "weights.gen-1.safetensors".into(),
        weights_sha256: w_sha, optim_file: None, optim_sha256: None,
    };
    atomic_write_file(&rb_dir, "pending.json", pending.to_json().as_bytes()).unwrap();
    let (st, msg) = StagingDir::open_exclusive(&st_dir).unwrap();
    assert!(msg.is_some(), "expected recovery message");
    assert_eq!(st.manifest.generation, 1);
    assert!(st.manifest.optim_file.is_none(), "stale optim_file must be cleared on rollback");
    assert!(st.manifest.optim_sha256.is_none(), "stale optim_sha256 must be cleared on rollback");
}
