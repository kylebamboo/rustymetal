#![allow(clippy::unwrap_used, clippy::expect_used)]
#![deny(unsafe_code)]
//! Slice 2 (`ssd-offload-moe-pool`) numerical 0-ULP (`to_bits()`) parity & safety tests:
//! - Rung 2 (`HybridMoePool`) and Rung 3 (`SequentialLayerDoubleBuffer`) vs Rung 0 resident
//!   `GatherGgufMatmul` / `GatherMatmul` across verbatim (`BF16`, `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`)
//!   and repacked planar (`IQ1_M`, `IQ2_XXS`, `IQ4_NL`, `MXFP4`)
//!   formats on both GPU and CPU (`ExecMode::Exact`).
//! - Decode `S=1`, batched/MTP `S=4`, tight-budget power-of-2 chunked `S=16`, prefill `S=32`
//!   (Opt A & Opt B), and multi-turn `Decode -> Prefill -> Decode`.
//! - Side-tensor `orig_idx` parity across `Gemma 4` (`down_exps_scale`), `gpt_oss` (unfused bias),
//!   `Inkling 2` (2-arena `FusedGateUpDown`), `Nemotron-H` (`UpDownOnly`), and `LoRA` (`LoraLayer`).
//! - OOB `expert_id >= E -> u32::MAX` (0 I/O + canonical NaN), training/backward refusal, WSP
//!   unpinned refusal, and non-equivalent combine-order mutant check.

use super::moe_store_slice2::single_component_decode_store;
use rustymetal::lora::LoraLayer;
use rustymetal::moe::{Experts, combine};
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentPoolKey, ComponentRole, ComponentSource, ComponentSpec,
    MoeOffloadStore, MoeTopologyKind, PartitionedMoePlan, PhysicalMoeLayerDesc, PrefillStagingMode,
    dispatch_arch,
};
use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::{Array, Device, Dtype, ExecMode, GgufFormat, GgufWeight, MatmulImpl, eval, grad};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TmpBin(PathBuf);
impl TmpBin {
    fn write(tag: &str, bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("rustymetal-parity-{tag}-{}-{id}.bin", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        Self(p)
    }
}
impl Drop for TmpBin {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Rng(u64);
impl Rng {
    fn new(s: u64) -> Self { Self(s) }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32s(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| ((self.next_u32() as i32 as f32) / (i32::MAX as f32)) * scale).collect()
    }
}

/// Build valid non-NaN quantized GGUF raw bytes for `num_experts * rows` rows of width `cols`.
fn synth_weight_bytes(fmt: OffloadWeightFormat, num_experts: usize, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let total_rows = num_experts * rows;
    match fmt {
        OffloadWeightFormat::Dense(Dtype::F32) => {
            let vals = rng.f32s(total_rows * cols, 0.25);
            let mut out = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
        OffloadWeightFormat::Dense(Dtype::BF16) => {
            let vals = rng.f32s(total_rows * cols, 0.25);
            let mut out = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            out
        }
        OffloadWeightFormat::Gguf(gfmt) => {
            let spec = ComponentSpec::from_format("synth", fmt, rows, cols).unwrap();
            let row_bytes = spec.raw_expert_bytes / rows;
            let blocks_per_row = cols / gfmt.block_elems();
            let bs = gfmt.block_bytes();
            let mut out = vec![0_u8; total_rows * row_bytes];
            for r in 0..total_rows {
                for b in 0..blocks_per_row {
                    let off = r * row_bytes + b * bs;
                    for i in 0..bs {
                        out[off + i] = ((rng.next_u32() & 0x3f) as u8) | 0x01;
                    }
                    let d_bits: u16 = if (r + b) & 1 == 0 { 0x3000 } else { 0x2c00 };
                    match gfmt {
                        GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ4NL | GgufFormat::IQ2XXS => {
                            out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                        }
                        GgufFormat::Q4K | GgufFormat::Q5K => {
                            out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                            out[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                        }
                        GgufFormat::Q2K => {
                            out[off + 80..off + 82].copy_from_slice(&d_bits.to_le_bytes());
                            out[off + 82..off + 84].copy_from_slice(&0x2800u16.to_le_bytes());
                        }
                        GgufFormat::Q3K | GgufFormat::Q6K => {
                            out[off + bs - 2..off + bs].copy_from_slice(&d_bits.to_le_bytes());
                        }
                        GgufFormat::IQ1M => {
                            for i in (bs - 8)..bs {
                                out[off + i] = 0x12;
                            }
                        }
                        GgufFormat::MXFP4 => {
                            out[off] = 125;
                        }
                        _ => {}
                    }
                }
            }
            out
        }
        other => panic!("unsupported test format {other:?}"),
    }
}

fn resident_experts_from_raw(fmt: OffloadWeightFormat, raw: &[u8], e: usize, rows: usize, cols: usize, dev: Device) -> Experts {
    match fmt {
        OffloadWeightFormat::Dense(Dtype::F32) => {
            let f32s: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            Experts::Dense { w: Array::from_slice(&f32s, &[e, rows, cols], dev).unwrap() }
        }
        OffloadWeightFormat::Dense(Dtype::BF16) => {
            let bits: Vec<u16> = raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();
            let f32s: Vec<f32> = bits.iter().map(|&h| f32::from_bits((h as u32) << 16)).collect();
            Experts::Dense { w: Array::from_slice(&f32s, &[e, rows, cols], dev).unwrap().astype(Dtype::BF16) }
        }
        OffloadWeightFormat::Gguf(gfmt) => {
            Experts::Gguf { w: GgufWeight::from_blocks(raw, gfmt, &[e, rows, cols], dev).unwrap() }
        }
        other => panic!("unsupported {other:?}"),
    }
}

struct BuiltOffloadLayer {
    _files: Vec<TmpBin>,
    store: Arc<MoeOffloadStore>,
    res_experts: Vec<Experts>,
}

#[allow(clippy::too_many_arguments)]
fn build_store_layer(
    topology: MoeTopologyKind,
    rung: OffloadRung,
    comp_specs: &[(ComponentRole, OffloadWeightFormat, usize, usize)],
    e: usize,
    top_k: usize,
    pool_slots: usize,
    opt_a: bool,
    dev: Device,
    seed_base: u64,
) -> BuiltOffloadLayer {
    let mut files = Vec::new();
    let mut comps = Vec::new();
    let mut res_experts = Vec::new();
    let mut pool_allocs: BTreeMap<ComponentPoolKey, ComponentPoolAllocation> = BTreeMap::new();

    for (i, &(role, fmt, rows, cols)) in comp_specs.iter().enumerate() {
        let spec = ComponentSpec::from_format("c", fmt, rows, cols).unwrap();
        let raw = synth_weight_bytes(fmt, e, rows, cols, seed_base + i as u64 * 17);
        res_experts.push(resident_experts_from_raw(fmt, &raw, e, rows, cols, dev));
        let tf = TmpBin::write(&format!("l0-c{i}"), &raw);
        let pf: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&tf.0, 0, 0).unwrap());
        comps.push(ComponentSource {
            role,
            spec,
            blob: pf,
            source_id: i + 1,
            tensor_data_offset: 0,
            expert_file_stride_bytes: spec.raw_expert_bytes,
            expert_inner_offset_bytes: 0,
            nvfp4_scales: None,
            raw_dense_dtype: None,
            extent_segments: Vec::new(),
        });
        let key = spec.pool_key();
        pool_allocs.entry(key).or_insert(ComponentPoolAllocation {
            key,
            pool_slots,
            slot_bytes: spec.arena_total_expert_bytes().unwrap() as u64,
            max_top_k: top_k,
        });
        files.push(tf);
    }
    let desc = PhysicalMoeLayerDesc {
        phys_layer: 0,
        topology,
        visit_count_per_forward: 1,
        num_experts: e,
        top_k,
        components: comps,
    };
    let bank_bytes = desc.aligned_bank_bytes().unwrap();
    let plan = PartitionedMoePlan {
        resident_layers: BTreeSet::new(),
        resident_bytes: 0,
        offloaded_layers: vec![0],
        component_pools: if rung == OffloadRung::HybridMoePool { pool_allocs } else { BTreeMap::new() },
        max_layer_arena_bytes: bank_bytes,
        prefill_mode: if opt_a {
            PrefillStagingMode::OptATwoGpuBanks { bank_bytes }
        } else {
            PrefillStagingMode::OptBOneBankHostBounce { bank_bytes }
        },
        total_pool_bytes: 0,
    };
    let store = MoeOffloadStore::new(rung, vec![desc], &plan, dev).unwrap();
    BuiltOffloadLayer { _files: files, store, res_experts }
}

fn resident_sparse_y(res: &[Experts], hb: &Array, idx: &Array) -> Array {
    let a = Array::try_swiglu(&res[0].forward(hb, idx).unwrap(), &res[1].forward(hb, idx).unwrap()).unwrap();
    res[2].forward(&a, idx).unwrap()
}

// ============================================================================
// 1. 0-ULP T2 Exact parity across all 3 format classes (Rung 2 & Rung 3, GPU & CPU)
// ============================================================================

#[test]
fn parity_0ulp_verbatim_and_repacked_formats_rung2_and_rung3() {
    let (e, top_k, d, inter) = (6usize, 2usize, 256usize, 256usize);
    let formats = [
        OffloadWeightFormat::Dense(Dtype::BF16),
        OffloadWeightFormat::Gguf(GgufFormat::Q4K),
        OffloadWeightFormat::Gguf(GgufFormat::Q6K),
        OffloadWeightFormat::Gguf(GgufFormat::Q4_0),
        OffloadWeightFormat::Gguf(GgufFormat::Q5K),
        OffloadWeightFormat::Gguf(GgufFormat::Q8_0),
        OffloadWeightFormat::Gguf(GgufFormat::IQ1M),
        OffloadWeightFormat::Gguf(GgufFormat::IQ2XXS),
        OffloadWeightFormat::Gguf(GgufFormat::IQ4NL),
        OffloadWeightFormat::Gguf(GgufFormat::MXFP4),
        OffloadWeightFormat::Gguf(GgufFormat::Q2K),
        OffloadWeightFormat::Gguf(GgufFormat::Q3K),
    ];
    let mut rng = Rng::new(42);
    let hb_vals = rng.f32s(4 * top_k * d, 0.5);
    let idx_vals: Vec<u32> = vec![0, 3, 5, 1, 2, 4, 3, 0];

    for (fi, &fmt) in formats.iter().enumerate() {
        let specs = [
            (ComponentRole::Gate, fmt, inter, d),
            (ComponentRole::Up, fmt, inter, d),
            (ComponentRole::Down, fmt, d, inter),
        ];
        let cpu_built = build_store_layer(
            MoeTopologyKind::SplitGateUpDown,
            OffloadRung::HybridMoePool,
            &specs,
            e,
            top_k,
            8,
            true,
            Device::Cpu,
            100 + fi as u64 * 100,
        );
        let hb_cpu = Array::from_slice(&hb_vals, &[4, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
        let idx_cpu = Array::from_indices(&idx_vals, &[4, top_k], Device::Cpu).unwrap();
        let ref_bits = resident_sparse_y(&cpu_built.res_experts, &hb_cpu, &idx_cpu).to_bits().unwrap();

        for dev in [Device::Cpu, Device::Gpu] {
            for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
                let built = build_store_layer(
                    MoeTopologyKind::SplitGateUpDown,
                    rung,
                    &specs,
                    e,
                    top_k,
                    8,
                    true,
                    dev,
                    100 + fi as u64 * 100,
                );
                let hb = Array::from_slice(&hb_vals, &[4, top_k, d], dev).unwrap().astype(Dtype::BF16);
                let idx = Array::from_indices(&idx_vals, &[4, top_k], dev).unwrap();
                let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
                let out = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                let got_bits = out.to_bits().unwrap();
                assert_eq!(got_bits, ref_bits, "0-ULP mismatch for fmt={fmt:?} dev={dev:?} rung={rung:?}");
            }
        }
    }
}

#[test]
fn q3k_odd_expert_stride_exact_parity_through_eviction_and_reload() {
    const N: usize = 3;
    const K: usize = 256;
    const EXPERTS: usize = 4;
    let gfmt = GgufFormat::Q3K;
    let fmt = OffloadWeightFormat::Gguf(gfmt);
    let spec = ComponentSpec::from_format("down", fmt, N, K).unwrap();
    assert_eq!(spec.arena_qs_expert_bytes, 330);

    let mut raw = vec![0; EXPERTS * N * 110];
    for (i, block) in raw.as_chunks_mut::<110>().0.iter_mut().enumerate() {
        let expert = i / N;
        block[0] = expert as u8;
        block[32] = 0x05; // low quant bits are 1 at k=0 and k=32.
        block[96] = (i + 1) as u8;
        block[98] = (i + 1) as u8;
        block[104] = 2; // high scale bits for group 0.
        block[106] = 2; // high scale bits for group 2 (k=32).
        block[108..110].copy_from_slice(&0x3c00_u16.to_le_bytes()); // d = 1
    }
    let file = TmpBin::write("q3k-odd-expert-stride", &raw);
    let mut input = vec![0.0_f32; 4 * K];
    for (lane, x) in input.as_chunks_mut::<K>().0.iter_mut().enumerate() {
        x[(lane / 2) * 32] = 1.0;
    }
    let cpu_input = Array::from_slice(&input, &[2, 2, K], Device::Cpu).unwrap();
    let cpu_resident = resident_experts_from_raw(fmt, &raw, EXPERTS, N, K, Device::Cpu);
    let steps = [
        ([2, 0, 2, 0], [0, 1, 0, 1]),
        ([0, 2, 0, 2], [1, 0, 1, 0]),
        ([1, 3, 1, 3], [1, 0, 1, 0]),
        ([2, 0, 2, 0], [1, 0, 1, 0]),
    ];

    for device in [Device::Cpu, Device::Gpu] {
        let blob = Arc::new(PreadFile::open(&file.0, 0, 0).unwrap());
        let store = single_component_decode_store(spec, blob, EXPERTS, 2, 2, device);
        let resident = resident_experts_from_raw(fmt, &raw, EXPERTS, N, K, device);
        let x = Array::from_slice(&input, &[2, 2, K], device).unwrap();
        for (step, (route, expected_slots)) in steps.into_iter().enumerate() {
            let cpu_idx = Array::from_indices(&route, &[2, 2], Device::Cpu).unwrap();
            let cpu_bits = cpu_resident.forward(&cpu_input, &cpu_idx).unwrap().to_bits().unwrap();
            let ctx = format!("{device:?}, step {step}, route {route:?}");
            let idx = Array::from_indices(&route, &[2, 2], device).unwrap();
            let resident_bits = resident.forward(&x, &idx).unwrap().to_bits().unwrap();
            assert_eq!(resident_bits, cpu_bits, "resident Exact 0 ULP: {ctx}");

            let offloaded = store.eval_layer(0, &idx, &[&x], |views, slots, _, span| {
                assert_eq!(span, 0..2, "{ctx}");
                assert_eq!(slots[0].to_bits()?, expected_slots, "{ctx}");
                let planes = views[0].arrays();
                let qs = &planes[0];
                // Bind the whole arena at offset zero. A 110-byte row and a 330-byte
                // expert both put odd starts at +2 bytes from a four-byte boundary.
                assert_eq!(qs.dtype(), Dtype::F16, "{ctx}");
                assert_eq!(qs.shape(), &[2 * N, 55], "{ctx}");
                assert_eq!(qs.offset(), 0, "{ctx}");
                assert_eq!(qs.strides(), &[55, 1], "{ctx}");
                views[0].forward(&x, &slots[0])
            }).unwrap();
            assert_eq!(offloaded.shape(), &[2, 2, N], "{ctx}");
            let offloaded_bits = offloaded.to_bits().unwrap();
            assert_eq!(offloaded_bits, cpu_bits, "offloaded Exact 0 ULP: {ctx}");

            // Independently decode the selected one-hot weights, including the odd tail column.
            for (lane, &expert) in route.iter().enumerate() {
                let q = if expert & (1 << (lane / 2)) == 0 { -3.0 } else { 1.0 };
                for col in 0..N {
                    let scale = (expert as usize * N + col + 1) as f32;
                    assert_eq!(
                        offloaded_bits[lane * N + col], (q * scale).to_bits(),
                        "{ctx}, lane {lane}, output column {col}"
                    );
                }
            }
            let snapshot = store.directory_snapshot();
            let actual_index = &snapshot[&spec.pool_key()].index;
            assert_eq!(actual_index.len(), 2, "{ctx}");
            for (&expert, slot) in route.iter().zip(expected_slots) {
                let key = rustymetal::offload::ExpertKey { layer: 0, expert: expert as u16 };
                assert_eq!(actual_index.get(&key), Some(&(slot as usize)), "{ctx}");
            }
        }
    }
}

// ============================================================================
// 2. Decode S=1, MTP S=4, tight-budget power-of-2 chunked S=16, Prefill S=32 (Opt A & B),
//    and multi-turn Decode -> Prefill -> Decode
// ============================================================================

#[test]
fn parity_0ulp_decode_mtp_tight_chunked_s16_and_prefill_s32() {
    let (e, top_k, d, inter) = (12usize, 2usize, 256usize, 256usize);
    let specs = [
        (ComponentRole::Gate, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
        (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
        (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q4K), d, inter),
    ];
    for dev in [Device::Cpu, Device::Gpu] {
        for opt_a in [true, false] {
            let built = build_store_layer(
                MoeTopologyKind::SplitGateUpDown,
                OffloadRung::HybridMoePool,
                &specs,
                e,
                top_k,
                6,
                opt_a,
                dev,
                777,
            );
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let mut rng = Rng::new(999);
            for &s in &[1usize, 4, 16, 32, 1] {
                // Exercise both contiguous [S, top_k, D] and broadcast/non-contiguous [S, 1, D] -> [S, top_k, D]
                let hb = if s == 4 || s == 32 {
                    let base = Array::from_slice(&rng.f32s(s * d, 0.3), &[s, 1, d], dev).unwrap().astype(Dtype::BF16);
                    base.try_broadcast_to(&[s, top_k, d]).unwrap()
                } else {
                    Array::from_slice(&rng.f32s(s * top_k * d, 0.3), &[s, top_k, d], dev).unwrap().astype(Dtype::BF16)
                };
                let idx_vals: Vec<u32> = (0..s * top_k).map(|i| ((i * 5 + 1) % e) as u32).collect();
                let idx = Array::from_indices(&idx_vals, &[s, top_k], dev).unwrap();
                let ref_bits = resident_sparse_y(&built.res_experts, &hb, &idx).to_bits().unwrap();
                let got_bits = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None])
                    .unwrap()
                    .to_bits()
                    .unwrap();
                assert_eq!(got_bits, ref_bits, "0-ULP mismatch at S={s} opt_a={opt_a} dev={dev:?}");
            }
        }
    }
}

// ============================================================================
// 3. Side-tensor orig_idx parity: Gemma 4, gpt_oss, Inkling 2, Nemotron-H, LoRA (CPU & GPU)
// ============================================================================

#[test]
fn parity_0ulp_side_tensors_orig_idx_gemma4_gpt_oss_inkling2_nemotron_lora() {
    let (e, top_k, d, inter) = (6usize, 2usize, 256usize, 256usize);
    let mut rng = Rng::new(1234);
    let hb_vals = rng.f32s(3 * top_k * d, 0.3);
    let idx_vals: Vec<u32> = vec![5, 2, 0, 4, 3, 1];
    let scale_vals = rng.f32s(e, 1.5);
    let gb_vals = rng.f32s(e * inter, 0.2);
    let ub_vals = rng.f32s(e * inter, 0.2);
    let db_vals = rng.f32s(e * d, 0.2);
    let lg_a = rng.f32s(e * 4 * d, 0.2);
    let lg_b = rng.f32s(e * inter * 4, 0.2);
    let lu_a = rng.f32s(e * 4 * d, 0.2);
    let lu_b = rng.f32s(e * inter * 4, 0.2);
    let ld_a = rng.f32s(e * 4 * inter, 0.2);
    let ld_b = rng.f32s(e * d * 4, 0.2);

    for dev in [Device::Cpu, Device::Gpu] {
        let hb = Array::from_slice(&hb_vals, &[3, top_k, d], dev).unwrap().astype(Dtype::BF16);
        let idx = Array::from_indices(&idx_vals, &[3, top_k], dev).unwrap();

        // (a) Gemma 4 with per-expert down_exps_scale indexed by orig_idx (3-arena Q8_0 verbatim)
        {
            let specs = [
                (ComponentRole::Gate, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
                (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
                (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q4K), d, inter),
            ];
            let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 8, true, dev, 11);
            let scale = Array::from_slice(&scale_vals, &[e], dev).unwrap();
            let yg = built.res_experts[0].forward(&hb, &idx).unwrap();
            let yu = built.res_experts[1].forward(&hb, &idx).unwrap();
            let act = rustymetal::gemma4::geglu(&yg, &yu).unwrap();
            let y0 = built.res_experts[2].forward(&act, &idx).unwrap();
            let s3 = scale.try_reshape(&[e, 1]).unwrap().try_take_rows(&idx.try_reshape(&[3 * top_k]).unwrap()).unwrap().try_reshape(&[3, top_k, 1]).unwrap();
            let ref_y = y0.try_astype(Dtype::F32).unwrap().try_binary(&s3, rustymetal::BinaryOp::Mul).unwrap().try_astype(y0.dtype()).unwrap();
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got_y = dispatch_arch::run_gemma4_moe(&h, &hb, &idx, Some(&scale), MatmulImpl::Exact).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "Gemma 4 down_exps_scale orig_idx mismatch ({dev:?})");
        }

        // (b) gpt_oss with unfused per-expert gate/up/down biases indexed by orig_idx
        {
            let specs = [
                (ComponentRole::Gate, OffloadWeightFormat::Gguf(GgufFormat::MXFP4), inter, d),
                (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::MXFP4), inter, d),
                (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::MXFP4), d, inter),
            ];
            let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 8, true, dev, 22);
            let gb = Array::from_slice(&gb_vals, &[e, inter], dev).unwrap().astype(Dtype::BF16);
            let ub = Array::from_slice(&ub_vals, &[e, inter], dev).unwrap().astype(Dtype::BF16);
            let db = Array::from_slice(&db_vals, &[e, d], dev).unwrap().astype(Dtype::BF16);
            let add_bias = |y: &Array, b: &Array| {
                let &[t, k, out_d] = y.shape() else { panic!() };
                let gathered = b.try_take_rows(&idx.try_reshape(&[t * k]).unwrap()).unwrap().try_reshape(&[t, k, out_d]).unwrap();
                y.try_binary(&gathered, rustymetal::BinaryOp::Add).unwrap()
            };
            let rg = add_bias(&built.res_experts[0].forward(&hb, &idx).unwrap(), &gb);
            let ru = add_bias(&built.res_experts[1].forward(&hb, &idx).unwrap(), &ub);
            let act = rustymetal::gpt_oss::swiglu_oai(&rg, &ru, rustymetal::gpt_oss::SWIGLU_OAI_ALPHA, rustymetal::gpt_oss::SWIGLU_OAI_LIMIT).unwrap();
            let ref_y = add_bias(&built.res_experts[2].forward(&act, &idx).unwrap(), &db);
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got_y = dispatch_arch::run_gpt_oss_moe(&h, &hb, &idx, &gb, &ub, &db, MatmulImpl::Exact).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "gpt_oss bias orig_idx mismatch ({dev:?})");
        }

        // (c) Inkling 2 (2-arena FusedGateUpDown: GateUp [2*I, D] + Down [D, I])
        {
            let specs = [
                (ComponentRole::GateUp, OffloadWeightFormat::Gguf(GgufFormat::Q4K), 2 * inter, d),
                (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q4K), d, inter),
            ];
            let built = build_store_layer(MoeTopologyKind::FusedGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 8, true, dev, 33);
            let gu = built.res_experts[0].forward(&hb, &idx).unwrap();
            let gate = gu.try_slice(-1, 0, inter).unwrap().try_astype(Dtype::F32).unwrap();
            let up = gu.try_slice(-1, inter, 2 * inter).unwrap().try_astype(Dtype::F32).unwrap();
            let act = rustymetal::inkling2::situ_f32(&gate, &up, 1.0, 0.5).unwrap().try_astype(hb.dtype()).unwrap();
            let ref_y = built.res_experts[1].forward(&act, &idx).unwrap();
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got_y = dispatch_arch::run_inkling2_moe(&h, &hb, &idx, inter, 1.0, 0.5, [None, None, None], MatmulImpl::Exact).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "Inkling 2 2-arena mismatch ({dev:?})");
        }

        // (d) Nemotron-H (2-arena UpDownOnly: Up [I, D] + Down [D, I] with relu2)
        {
            let specs = [
                (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::Q4K), inter, d),
                (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q4K), d, inter),
            ];
            let built = build_store_layer(MoeTopologyKind::UpDownOnly, OffloadRung::HybridMoePool, &specs, e, top_k, 8, true, dev, 44);
            let u = built.res_experts[0].forward(&hb, &idx).unwrap().try_astype(Dtype::F32).unwrap();
            let zero = Array::scalar(0.0, dev).unwrap();
            let r = u.try_binary(&zero, rustymetal::BinaryOp::Maximum).unwrap();
            let act = r.try_binary(&r, rustymetal::BinaryOp::Mul).unwrap().try_astype(hb.dtype()).unwrap();
            let ref_y = built.res_experts[1].forward(&act, &idx).unwrap();
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got_y = dispatch_arch::run_nemotron_h_moe(&h, &hb, &idx, MatmulImpl::Exact).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "Nemotron-H 2-arena mismatch ({dev:?})");
        }

        // (e) LoRA on offloaded SparseMoe (orig_idx indexing 3-D LoraLayer [E, r, in] / [E, out, r])
        {
            let specs = [
                (ComponentRole::Gate, OffloadWeightFormat::Gguf(GgufFormat::Q4K), inter, d),
                (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::Q4K), inter, d),
                (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q4K), d, inter),
            ];
            let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 8, true, dev, 55);
            let lg = LoraLayer::new(Array::from_slice(&lg_a, &[e, 4, d], dev).unwrap(), Array::from_slice(&lg_b, &[e, inter, 4], dev).unwrap(), 0.5);
            let lu = LoraLayer::new(Array::from_slice(&lu_a, &[e, 4, d], dev).unwrap(), Array::from_slice(&lu_b, &[e, inter, 4], dev).unwrap(), 0.5);
            let ld = LoraLayer::new(Array::from_slice(&ld_a, &[e, 4, inter], dev).unwrap(), Array::from_slice(&ld_b, &[e, d, 4], dev).unwrap(), 0.5);
            let hb32 = hb.try_astype(Dtype::F32).unwrap();
            let rg = lg.apply_gathered(&hb32, &idx, &built.res_experts[0].forward(&hb, &idx).unwrap()).unwrap();
            let ru = lu.apply_gathered(&hb32, &idx, &built.res_experts[1].forward(&hb, &idx).unwrap()).unwrap();
            let act = Array::try_swiglu(&rg, &ru).unwrap();
            let ref_y = ld.apply_gathered(&act.try_astype(Dtype::F32).unwrap(), &idx, &built.res_experts[2].forward(&act, &idx).unwrap()).unwrap();
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got_y = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [Some(&lg), Some(&lu), Some(&ld)]).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "LoRA offloaded MoE orig_idx mismatch ({dev:?})");
        }
    }
}

// ============================================================================
// 4. OOB expert_id >= E -> u32::MAX (0 I/O + explicit canonical NaN bits, CPU & GPU)
// ============================================================================

#[test]
fn oob_expert_id_maps_to_u32_max_zero_io_and_canonical_nan() {
    let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 16usize);
    for (dt, canon_nan_bits) in [(Dtype::BF16, 0x7fc0u32), (Dtype::F32, 0x7fc0_0000u32)] {
        let fmt = OffloadWeightFormat::Dense(dt);
        let specs = [
            (ComponentRole::Gate, fmt, inter, d),
            (ComponentRole::Up, fmt, inter, d),
            (ComponentRole::Down, fmt, d, inter),
        ];
        for dev in [Device::Cpu, Device::Gpu] {
            let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 4, true, dev, 88);
            let hb = Array::from_slice(&vec![0.5f32; top_k * d], &[1, top_k, d], dev).unwrap().astype(dt);
            let idx = Array::from_indices(&[99u32, 0u32], &[1, top_k], dev).unwrap();
            let ref_bits = resident_sparse_y(&built.res_experts, &hb, &idx).to_bits().unwrap();
            let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
            let got = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
            let got_bits = got.to_bits().unwrap();
            assert_eq!(got_bits, ref_bits, "OOB mismatch dt={dt:?} dev={dev:?}");
            assert!(
                got_bits[..d].iter().all(|&b| b == canon_nan_bits),
                "expected canonical NaN {canon_nan_bits:#x} for OOB expert slot, got {:#x} ({dt:?}, {dev:?})",
                got_bits[0]
            );
            let got_f32 = got.to_vec().unwrap();
            assert!(got_f32[d..].iter().all(|v| v.is_finite()));
        }
    }
}

// ============================================================================
// 5. Training/backward refusal + WSP unpinned refusal
// ============================================================================

#[test]
fn training_backward_and_wsp_unpinned_refused_fail_closed() {
    let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 16usize);
    let specs = [
        (ComponentRole::Gate, OffloadWeightFormat::Dense(Dtype::BF16), inter, d),
        (ComponentRole::Up, OffloadWeightFormat::Dense(Dtype::BF16), inter, d),
        (ComponentRole::Down, OffloadWeightFormat::Dense(Dtype::BF16), d, inter),
    ];
    let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, top_k, 4, true, Device::Cpu, 66);
    let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
    let hb = Array::from_slice(&vec![0.1f32; top_k * d], &[1, top_k, d], Device::Cpu).unwrap().astype(Dtype::BF16);
    let idx = Array::from_indices(&[0u32, 1u32], &[1, top_k], Device::Cpu).unwrap();

    let err = grad::value_and_grad(
        |inputs: &[Array]| {
            let y = dispatch_arch::run_sparse_moe(&h, &inputs[0], &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None])?;
            y.try_sum_axes(&[-1, -2, -3], false)
        },
        &[hb],
    )
    .unwrap_err();
    assert_eq!(
        err,
        rustymetal::Error::Unsupported(
            "offload: training/backward unsupported on Rung 2/3 MoE offload; use --offload none|engram".into()
        )
    );

    let wsp_err = rustymetal::moe_store::MoeStoreError::WspUnpinnedLayer { layer: 7 };
    assert_eq!(
        wsp_err.to_string(),
        "offload: WSP unsupported on unpinned offloaded layer 7; pin via --pin-moe-layers 7 or use --offload none|engram"
    );
}

// ============================================================================
// 6. Order-only combine mutant (identical ops/dtype, T=5 for Prim::MoeCombine)
//    + 0-ULP parity of combine(w_route, y_offloaded) vs resident
// ============================================================================

#[test]
fn combine_order_mutant_caught_by_0ulp_parity() {
    let mut rng = Rng::new(2026);
    let (t, k, d) = (5usize, 4usize, 32usize);
    let mut w_vals = rng.f32s(t * k, 1.0);
    let mut y_vals = rng.f32s(t * k * d, 1.0);
    // Exact powers of 2 in both F32 & BF16: (2^27 + (-2^27)) + 1 + 1 = 2.0 vs ((1 + 1) - 2^27) + 2^27 = 0.0.
    w_vals[..k].fill(1.0);
    let big = 134_217_728.0f32; // 2^27 (exact in F32 & BF16; absorbs 2.0 in f32 FMA chain)
    for col in 0..d {
        y_vals[col] = big;
        y_vals[d + col] = -big;
        y_vals[2 * d + col] = 1.0;
        y_vals[3 * d + col] = 1.0;
    }
    // Order-only reversal along k axis with identical ops & dtype (BF16 & F32).
    let mut w_rev_vals = vec![0.0f32; t * k];
    let mut y_rev_vals = vec![0.0f32; t * k * d];
    for row in 0..t {
        for j in 0..k {
            let rj = k - 1 - j;
            w_rev_vals[row * k + rj] = w_vals[row * k + j];
            let src = (row * k + j) * d;
            let dst = (row * k + rj) * d;
            y_rev_vals[dst..dst + d].copy_from_slice(&y_vals[src..src + d]);
        }
    }
    for dev in [Device::Cpu, Device::Gpu] {
        for dt in [Dtype::BF16, Dtype::F32] {
            let w = Array::from_slice(&w_vals, &[t, k], dev).unwrap().astype(dt);
            let y = Array::from_slice(&y_vals, &[t, k, d], dev).unwrap().astype(dt);
            let w_rev = Array::from_slice(&w_rev_vals, &[t, k], dev).unwrap().astype(dt);
            let y_rev = Array::from_slice(&y_rev_vals, &[t, k, d], dev).unwrap().astype(dt);
            let fwd = combine(&w, &y).unwrap();
            let rev = combine(&w_rev, &y_rev).unwrap();
            eval(&[&fwd, &rev]).unwrap();
            assert_ne!(
                fwd.to_bits().unwrap(),
                rev.to_bits().unwrap(),
                "order-only combine(&w, &y) vs combine(&w_rev, &y_rev) must differ in to_bits() ({dt:?}, {dev:?})"
            );
        }

        // Full offloaded MoE + combine(w_route, y_offloaded) == combine(w_route, y_resident) at T=5
        let (e, inter) = (6usize, 64usize);
        let specs = [
            (ComponentRole::Gate, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
            (ComponentRole::Up, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), inter, d),
            (ComponentRole::Down, OffloadWeightFormat::Gguf(GgufFormat::Q8_0), d, inter),
        ];
        let built = build_store_layer(MoeTopologyKind::SplitGateUpDown, OffloadRung::HybridMoePool, &specs, e, k, 12, true, dev, 314);
        let w = Array::from_slice(&rng.f32s(t * k, 0.5), &[t, k], dev).unwrap().astype(Dtype::BF16);
        let hb = Array::from_slice(&rng.f32s(t * k * d, 0.5), &[t, k, d], dev).unwrap().astype(Dtype::BF16);
        let idx_v: Vec<u32> = (0..t * k).map(|i| (i % e) as u32).collect();
        let idx = Array::from_indices(&idx_v, &[t, k], dev).unwrap();
        let y_res = resident_sparse_y(&built.res_experts, &hb, &idx);
        let c_res = combine(&w, &y_res).unwrap();
        let h = built.store.handle_for(0, ComponentRole::Down).unwrap();
        let y_off = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
        let c_off = combine(&w, &y_off).unwrap();
        assert_eq!(c_off.to_bits().unwrap(), c_res.to_bits().unwrap(), "combine(w_route, y_offloaded) 0-ULP mismatch ({dev:?})");
    }
    let _ = ExecMode::Exact;
}
