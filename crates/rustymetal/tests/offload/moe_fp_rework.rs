#![allow(clippy::unwrap_used, clippy::expect_used)]
#![deny(unsafe_code)]
//! Slice 2 Fix Packet numerical 0-ULP parity tests:
//! - Non-square (`d != inter`) 2-arena `FusedGateUpDown` on `run_gemma4_moe` & `run_sparse_moe`
//!   (`BF16`, `Q4_K`, `Q4_0`, even-`I` `Q6_K`) + odd-`I` `Q6_K` 3-arena fallback.
//! - Special-float inputs (`NaN` non-canonical, `±0.0`, `±Inf`, min-subnormal) across `BF16`,
//!   `Q4_K`, `Q8_0`, `MXFP4`, `IQ2_XXS` at `S=1` and `S=32`, Rungs 2 & 3, CPU & GPU.
//! - Typed `Nvfp4Scales` (`Scalar`, `PerExpert` with `E % rows == 0 && E >= rows`, `PerRow`)
//!   repack + 0-ULP parity vs resident `GgufWeight::from_blocks_scaled`.
//! - Dense float dtype casting (`F32 -> BF16`, `BF16 -> F32`, `F16 -> F32`) 0-ULP parity.
//! - Multi-layer (2-layer) prefill `S=32` (Opt A & Opt B) + 2-layer Rung 3 0-ULP parity.

use rustymetal::moe::Experts;
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentRole, ComponentSource, ComponentSpec,
    MoeArchKind, MoeOffloadStore, MoeTopologyKind, Nvfp4Scales, PartitionedMoePlan,
    PhysicalMoeLayerDesc, PrefillStagingMode, dispatch_arch, use_fused_gate_up_arena,
};
use rustymetal::offload::{OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::{Array, BinaryOp, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct TmpBin(PathBuf);
impl TmpBin {
    fn write(tag: &str, bytes: &[u8]) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("rustymetal-fprework-{tag}-{}-{id}.bin", std::process::id()));
        std::fs::write(&p, bytes).unwrap();
        Self(p)
    }
}
impl Drop for TmpBin {
    fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); }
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

fn synth_bytes(fmt: OffloadWeightFormat, e: usize, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let mut rng = Rng::new(seed);
    let total_rows = e * rows;
    match fmt {
        OffloadWeightFormat::Dense(Dtype::F32) => {
            let mut out = Vec::with_capacity(total_rows * cols * 4);
            for v in rng.f32s(total_rows * cols, 0.25) { out.extend_from_slice(&v.to_le_bytes()); }
            out
        }
        OffloadWeightFormat::Dense(Dtype::BF16) => {
            let mut out = Vec::with_capacity(total_rows * cols * 2);
            for v in rng.f32s(total_rows * cols, 0.25) {
                out.extend_from_slice(&((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            out
        }
        OffloadWeightFormat::Dense(Dtype::F16) => {
            let mut out = Vec::with_capacity(total_rows * cols * 2);
            for v in rng.f32s(total_rows * cols, 0.25) {
                let h = reference::fp::f32_to_f16(v);
                out.extend_from_slice(&h.to_le_bytes());
            }
            out
        }
        OffloadWeightFormat::Gguf(gfmt) => {
            let spec = ComponentSpec::from_format("synth", fmt, rows, cols).unwrap();
            let row_bytes = spec.raw_expert_bytes / rows;
            let blocks_per_row = cols / gfmt.block_elems();
            let bs = gfmt.block_bytes();
            let mut out = vec![0u8; total_rows * row_bytes];
            for r in 0..total_rows {
                for b in 0..blocks_per_row {
                    let off = r * row_bytes + b * bs;
                    for i in 0..bs { out[off + i] = ((rng.next_u32() & 0x3f) as u8) | 0x01; }
                    let d_bits: u16 = if (r + b) & 1 == 0 { 0x3000 } else { 0x2c00 };
                    match gfmt {
                        GgufFormat::Q8_0 | GgufFormat::Q4_0 | GgufFormat::IQ2XXS => {
                            out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                        }
                        GgufFormat::Q4K => {
                            out[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                            out[off + 2..off + 4].copy_from_slice(&0x2800u16.to_le_bytes());
                        }
                        GgufFormat::Q6K => {
                            out[off + bs - 2..off + bs].copy_from_slice(&d_bits.to_le_bytes());
                        }
                        GgufFormat::MXFP4 => { out[off] = 125; }
                        GgufFormat::NVFP4 => {
                            // 4 sub-blocks of 16 elems: 4 ue4m3 scales + 32 packed nibbles (36B/64 elems)
                            for s in 0..4 { out[off + s] = 0x38; }
                        }
                        _ => {}
                    }
                }
            }
            out
        }
        other => panic!("unsupported {other:?}"),
    }
}

fn res_experts(fmt: OffloadWeightFormat, raw: &[u8], e: usize, rows: usize, cols: usize, dev: Device) -> Experts {
    match fmt {
        OffloadWeightFormat::Dense(Dtype::F32) => {
            let v: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            Experts::Dense { w: Array::from_slice(&v, &[e, rows, cols], dev).unwrap() }
        }
        OffloadWeightFormat::Dense(Dtype::BF16) => {
            let v: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|&c| f32::from_bits((u16::from_le_bytes(c) as u32) << 16)).collect();
            Experts::Dense { w: Array::from_slice(&v, &[e, rows, cols], dev).unwrap().astype(Dtype::BF16) }
        }
        OffloadWeightFormat::Dense(Dtype::F16) => {
            let v: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|&c| reference::fp::f16_to_f32(u16::from_le_bytes(c))).collect();
            Experts::Dense { w: Array::from_slice(&v, &[e, rows, cols], dev).unwrap().astype(Dtype::F16) }
        }
        OffloadWeightFormat::Gguf(gfmt) => Experts::Gguf { w: GgufWeight::from_blocks(raw, gfmt, &[e, rows, cols], dev).unwrap() },
        other => panic!("unsupported {other:?}"),
    }
}

fn res_split_gu(fmt: OffloadWeightFormat, raw_gu: &[u8], e: usize, inter: usize, d: usize, dev: Device) -> (Experts, Experts) {
    let spec = ComponentSpec::from_format("half", fmt, inter, d).unwrap();
    let half = spec.raw_expert_bytes;
    let (mut g_raw, mut u_raw) = (Vec::with_capacity(e * half), Vec::with_capacity(e * half));
    for ex in raw_gu.chunks_exact(2 * half) {
        g_raw.extend_from_slice(&ex[..half]);
        u_raw.extend_from_slice(&ex[half..]);
    }
    (res_experts(fmt, &g_raw, e, inter, d, dev), res_experts(fmt, &u_raw, e, inter, d, dev))
}

// ============================================================================
// 1. Non-square (D != I) 2-arena FusedGateUpDown (Gemma 4 + SparseMoe) & odd-I Q6_K 3-arena
// ============================================================================

#[test]
fn parity_0ulp_nonsquare_fused_2arena_gemma4_and_sparse_moe_and_odd_q6k_3arena() {
    let (e, top_k, d, inter) = (6usize, 2usize, 512usize, 256usize); // D=512 != I=256 (both multiples of 256 for Q4_K/Q6_K)
    assert_ne!(d, inter);
    let mut rng = Rng::new(7001);
    let hb_vals = rng.f32s(4 * top_k * d, 0.35);
    let idx_vals: Vec<u32> = vec![0, 5, 3, 1, 4, 2, 1, 0];
    let scale_vals = rng.f32s(e, 1.25);

    let formats = [
        OffloadWeightFormat::Dense(Dtype::BF16),
        OffloadWeightFormat::Gguf(GgufFormat::Q4K),
        OffloadWeightFormat::Gguf(GgufFormat::Q4_0),
        OffloadWeightFormat::Gguf(GgufFormat::Q6K),
    ];
    for (fi, &fmt) in formats.iter().enumerate() {
        assert!(use_fused_gate_up_arena(MoeArchKind::Gemma4, fmt, inter, d));
        assert!(use_fused_gate_up_arena(MoeArchKind::DeepSeek2, fmt, inter, d));
        let raw_gu = synth_bytes(fmt, e, 2 * inter, d, 100 + fi as u64 * 10);
        let raw_dn = synth_bytes(fmt, e, d, inter, 200 + fi as u64 * 10);
        let f_gu = TmpBin::write("ns-gu", &raw_gu);
        let f_dn = TmpBin::write("ns-dn", &raw_dn);
        let p_gu: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_gu.0, 0, 0).unwrap());
        let p_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_dn.0, 0, 0).unwrap());
        let s_gu = ComponentSpec::from_format("gu", fmt, 2 * inter, d).unwrap();
        let s_dn = ComponentSpec::from_format("dn", fmt, d, inter).unwrap();

        for dev in [Device::Cpu, Device::Gpu] {
            for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
                let desc = PhysicalMoeLayerDesc {
                    phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::FusedGateUpDown,
                    num_experts: e, top_k,
                    components: vec![
                        ComponentSource { role: ComponentRole::GateUp, spec: s_gu, blob: Arc::clone(&p_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                        ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&p_dn), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                    ],
                };
                let bank = desc.aligned_bank_bytes().unwrap();
                let mut pools = BTreeMap::new();
                for s in [s_gu, s_dn] {
                    pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 6, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
                }
                let plan = PartitionedMoePlan {
                    resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0],
                    component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                    max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptATwoGpuBanks { bank_bytes: bank }, total_pool_bytes: 0,
                };
                let store = MoeOffloadStore::new(rung, vec![desc], &plan, dev).unwrap();
                let h = store.handle_for(0, ComponentRole::Down).unwrap();
                let hb = Array::from_slice(&hb_vals, &[4, top_k, d], dev).unwrap().astype(Dtype::BF16);
                let idx = Array::from_indices(&idx_vals, &[4, top_k], dev).unwrap();
                let (rg, ru) = res_split_gu(fmt, &raw_gu, e, inter, d, dev);
                let rd = res_experts(fmt, &raw_dn, e, d, inter, dev);

                // SparseMoe (DeepSeek2 / Mistral 4) 2-arena
                let ref_sp = rd.forward(&Array::try_swiglu(&rg.forward(&hb, &idx).unwrap(), &ru.forward(&hb, &idx).unwrap()).unwrap(), &idx).unwrap();
                let got_sp = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                assert_eq!(got_sp.to_bits().unwrap(), ref_sp.to_bits().unwrap(), "SparseMoe non-square 2-arena {fmt:?} {dev:?} {rung:?}");

                // Gemma 4 2-arena with down_exps_scale
                let scale = Array::from_slice(&scale_vals, &[e], dev).unwrap();
                let act = rustymetal::gemma4::geglu(&rg.forward(&hb, &idx).unwrap(), &ru.forward(&hb, &idx).unwrap()).unwrap();
                let y0 = rd.forward(&act, &idx).unwrap();
                let s3 = scale.try_reshape(&[e, 1]).unwrap().try_take_rows(&idx.try_reshape(&[4 * top_k]).unwrap()).unwrap().try_reshape(&[4, top_k, 1]).unwrap();
                let ref_g4 = y0.try_astype(Dtype::F32).unwrap().try_binary(&s3, BinaryOp::Mul).unwrap().try_astype(y0.dtype()).unwrap();
                let got_g4 = dispatch_arch::run_gemma4_moe(&h, &hb, &idx, Some(&scale), MatmulImpl::Exact).unwrap();
                assert_eq!(got_g4.to_bits().unwrap(), ref_g4.to_bits().unwrap(), "Gemma4 non-square 2-arena {fmt:?} {dev:?} {rung:?}");
            }
        }
    }

    // Odd-I Q6_K (I = 63, D = 256 -> 1 Q6_K block = 210B/row, 63 * 210 = 13230 % 4 != 0) -> 3-arena SplitGateUpDown fallback
    let (odd_i, odd_d) = (63usize, 256usize);
    let q6 = OffloadWeightFormat::Gguf(GgufFormat::Q6K);
    assert!(!use_fused_gate_up_arena(MoeArchKind::Gemma4, q6, odd_i, odd_d));
    let raw_gu = synth_bytes(q6, e, 2 * odd_i, odd_d, 303);
    let raw_dn_bf = synth_bytes(OffloadWeightFormat::Dense(Dtype::BF16), e, odd_d, odd_i, 305);
    let f_gu = TmpBin::write("odd-q6-gu", &raw_gu);
    let f_dn = TmpBin::write("odd-q6-dn", &raw_dn_bf);
    let p_gu: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_gu.0, 0, 0).unwrap());
    let p_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_dn.0, 0, 0).unwrap());
    let s_half = ComponentSpec::from_format("q6_half", q6, odd_i, odd_d).unwrap();
    let s_dn = ComponentSpec::from_format("dn_bf", OffloadWeightFormat::Dense(Dtype::BF16), odd_d, odd_i).unwrap();
    let hb_odd_vals = rng.f32s(4 * top_k * odd_d, 0.35);
    for dev in [Device::Cpu, Device::Gpu] {
        let desc = PhysicalMoeLayerDesc {
            phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::SplitGateUpDown, num_experts: e, top_k,
            components: vec![
                ComponentSource { role: ComponentRole::Gate, spec: s_half, blob: Arc::clone(&p_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_half.raw_expert_bytes * 2, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                ComponentSource { role: ComponentRole::Up, spec: s_half, blob: Arc::clone(&p_gu), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_half.raw_expert_bytes * 2, expert_inner_offset_bytes: s_half.raw_expert_bytes, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&p_dn), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
            ],
        };
        let bank = desc.aligned_bank_bytes().unwrap();
        let mut pools = BTreeMap::new();
        pools.insert(s_half.pool_key(), ComponentPoolAllocation { key: s_half.pool_key(), pool_slots: 12, slot_bytes: s_half.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k * 2 });
        pools.insert(s_dn.pool_key(), ComponentPoolAllocation { key: s_dn.pool_key(), pool_slots: 6, slot_bytes: s_dn.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
        let plan = PartitionedMoePlan {
            resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0], component_pools: pools,
            max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank }, total_pool_bytes: 0,
        };
        let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![desc], &plan, dev).unwrap();
        let h = store.handle_for(0, ComponentRole::Down).unwrap();
        let hb = Array::from_slice(&hb_odd_vals, &[4, top_k, odd_d], dev).unwrap().astype(Dtype::BF16);
        let idx = Array::from_indices(&idx_vals, &[4, top_k], dev).unwrap();
        let (rg, ru) = res_split_gu(q6, &raw_gu, e, odd_i, odd_d, dev);
        let rd = res_experts(OffloadWeightFormat::Dense(Dtype::BF16), &raw_dn_bf, e, odd_d, odd_i, dev);
        let ref_y = rd.forward(&rustymetal::gemma4::geglu(&rg.forward(&hb, &idx).unwrap(), &ru.forward(&hb, &idx).unwrap()).unwrap(), &idx).unwrap();
        let got_y = dispatch_arch::run_gemma4_moe(&h, &hb, &idx, None, MatmulImpl::Exact).unwrap();
        assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "odd-I Q6_K 3-arena mismatch ({dev:?})");
    }
}

// ============================================================================
// 2. Special-float inputs (NaN, ±0.0, ±Inf, min-subnormal) S=1 & S=32, Rung 2/3, CPU & GPU
// ============================================================================

#[test]
fn parity_0ulp_special_float_inputs_cpu_and_gpu_s1_and_s32() {
    let (e, top_k, d, inter) = (4usize, 2usize, 256usize, 256usize);
    let specials = [
        f32::from_bits(0x7fc1_2345), // non-canonical qNaN
        0.0f32,
        -0.0f32,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x0001_0000), // BF16 min-subnormal (0x0001)
        f32::from_bits(0x0000_0001), // F32 min-subnormal
        0.125f32,
    ];
    let formats = [
        OffloadWeightFormat::Dense(Dtype::BF16),
        OffloadWeightFormat::Gguf(GgufFormat::Q4K),
        OffloadWeightFormat::Gguf(GgufFormat::Q8_0),
        OffloadWeightFormat::Gguf(GgufFormat::MXFP4),
        OffloadWeightFormat::Gguf(GgufFormat::IQ2XXS),
    ];
    for (fi, &fmt) in formats.iter().enumerate() {
        let raw_g = synth_bytes(fmt, e, inter, d, 500 + fi as u64 * 3);
        let raw_u = synth_bytes(fmt, e, inter, d, 501 + fi as u64 * 3);
        let raw_d = synth_bytes(fmt, e, d, inter, 502 + fi as u64 * 3);
        let (fg, fu, fd) = (TmpBin::write("sp-g", &raw_g), TmpBin::write("sp-u", &raw_u), TmpBin::write("sp-d", &raw_d));
        let (pg, pu, pd): (Arc<dyn RandomAccessBlob>, Arc<dyn RandomAccessBlob>, Arc<dyn RandomAccessBlob>) = (
            Arc::new(PreadFile::open(&fg.0, 0, 0).unwrap()),
            Arc::new(PreadFile::open(&fu.0, 0, 0).unwrap()),
            Arc::new(PreadFile::open(&fd.0, 0, 0).unwrap()),
        );
        let s_gu = ComponentSpec::from_format("gu", fmt, inter, d).unwrap();
        let s_dn = ComponentSpec::from_format("dn", fmt, d, inter).unwrap();
        for dev in [Device::Cpu, Device::Gpu] {
            let (rg, ru, rd) = (
                res_experts(fmt, &raw_g, e, inter, d, dev),
                res_experts(fmt, &raw_u, e, inter, d, dev),
                res_experts(fmt, &raw_d, e, d, inter, dev),
            );
            for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
                let desc = PhysicalMoeLayerDesc {
                    phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::SplitGateUpDown, num_experts: e, top_k,
                    components: vec![
                        ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&pg), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                        ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: Arc::clone(&pu), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                        ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&pd), source_id: 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                    ],
                };
                let bank = desc.aligned_bank_bytes().unwrap();
                let mut pools = BTreeMap::new();
                pools.insert(s_gu.pool_key(), ComponentPoolAllocation { key: s_gu.pool_key(), pool_slots: 12, slot_bytes: s_gu.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k * 3 });
                let plan = PartitionedMoePlan {
                    resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0],
                    component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                    max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank }, total_pool_bytes: 0,
                };
                let store = MoeOffloadStore::new(rung, vec![desc], &plan, dev).unwrap();
                let h = store.handle_for(0, ComponentRole::Down).unwrap();
                for &s in &[1usize, 32] {
                    let hb_v: Vec<f32> = (0..s * top_k * d).map(|i| specials[i % specials.len()]).collect();
                    let idx_v: Vec<u32> = (0..s * top_k).map(|i| (i % e) as u32).collect();
                    let hb = Array::from_slice(&hb_v, &[s, top_k, d], dev).unwrap().astype(Dtype::BF16);
                    let idx = Array::from_indices(&idx_v, &[s, top_k], dev).unwrap();
                    let ref_y = rd.forward(&Array::try_swiglu(&rg.forward(&hb, &idx).unwrap(), &ru.forward(&hb, &idx).unwrap()).unwrap(), &idx).unwrap();
                    let got_y = dispatch_arch::run_sparse_moe(&h, &hb, &idx, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                    assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "special-float mismatch fmt={fmt:?} S={s} {rung:?} {dev:?}");
                }
            }
        }
    }
}

// ============================================================================
// 3. NVFP4 typed Nvfp4Scales (Scalar, PerExpert with E % rows == 0, PerRow) 0-ULP parity
// ============================================================================

#[test]
fn parity_0ulp_nvfp4_scalar_per_expert_e_div_rows_and_per_row() {
    // Choose E = 8, rows = 4 so E % rows == 0 && E >= rows (the exact ambiguity bug!)
    let (e, rows, cols, top_k) = (8usize, 4usize, 64usize, 2usize);
    let fmt = OffloadWeightFormat::Gguf(GgufFormat::NVFP4);
    let spec_up = ComponentSpec::from_format("nv_up", fmt, rows, cols).unwrap();
    let spec_dn = ComponentSpec::from_format("nv_dn", OffloadWeightFormat::Dense(Dtype::BF16), cols, rows).unwrap();
    let raw_up = synth_bytes(fmt, e, rows, cols, 901);
    let raw_dn = synth_bytes(OffloadWeightFormat::Dense(Dtype::BF16), e, cols, rows, 902);
    let (f_up, f_dn) = (TmpBin::write("nv-up", &raw_up), TmpBin::write("nv-dn", &raw_dn));
    let p_up: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_up.0, 0, 0).unwrap());
    let p_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_dn.0, 0, 0).unwrap());

    let cases: Vec<(&str, Vec<f32>, Nvfp4Scales)> = vec![
        ("scalar", vec![1.5], Nvfp4Scales::Scalar(1.5)),
        ("per_expert_e_div_rows", (0..e).map(|i| 0.5 + i as f32 * 0.25).collect(), Nvfp4Scales::PerExpert(Arc::from((0..e).map(|i| 0.5 + i as f32 * 0.25).collect::<Vec<_>>()))),
        ("per_row", (0..e * rows).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect(), Nvfp4Scales::PerRow { scales: Arc::from((0..e * rows).map(|i| 0.25 + (i % 7) as f32 * 0.125).collect::<Vec<_>>()), expert_row_stride: rows, inner_row_offset: 0 }),
    ];

    let mut rng = Rng::new(903);
    let hb_v = rng.f32s(4 * top_k * cols, 0.5);
    let idx_v: Vec<u32> = vec![0, 7, 4, 2, 6, 1, 5, 3];

    for (label, raw_sc, typed_sc) in cases {
        for dev in [Device::Cpu, Device::Gpu] {
            let res_up = Experts::Gguf { w: GgufWeight::from_blocks_scaled(&raw_up, GgufFormat::NVFP4, &[e, rows, cols], dev, &raw_sc).unwrap() };
            let res_dn = res_experts(OffloadWeightFormat::Dense(Dtype::BF16), &raw_dn, e, cols, rows, dev);
            let desc = PhysicalMoeLayerDesc {
                phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::UpDownOnly, num_experts: e, top_k,
                components: vec![
                    ComponentSource { role: ComponentRole::Up, spec: spec_up, blob: Arc::clone(&p_up), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: spec_up.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: Some(typed_sc.clone()), raw_dense_dtype: None, extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Down, spec: spec_dn, blob: Arc::clone(&p_dn), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: spec_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                ],
            };
            let bank = desc.aligned_bank_bytes().unwrap();
            let mut pools = BTreeMap::new();
            for s in [spec_up, spec_dn] {
                pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 8, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
            }
            let plan = PartitionedMoePlan {
                resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0], component_pools: pools,
                max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank }, total_pool_bytes: 0,
            };
            let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![desc], &plan, dev).unwrap();
            let h = store.handle_for(0, ComponentRole::Down).unwrap();
            let hb = Array::from_slice(&hb_v, &[4, top_k, cols], dev).unwrap().astype(Dtype::BF16);
            let idx = Array::from_indices(&idx_v, &[4, top_k], dev).unwrap();
            let u = res_up.forward(&hb, &idx).unwrap().try_astype(Dtype::F32).unwrap();
            let r = u.try_binary(&Array::scalar(0.0, dev).unwrap(), BinaryOp::Maximum).unwrap();
            let ref_y = res_dn.forward(&r.try_binary(&r, BinaryOp::Mul).unwrap().try_astype(Dtype::BF16).unwrap(), &idx).unwrap();
            let got_y = dispatch_arch::run_nemotron_h_moe(&h, &hb, &idx, MatmulImpl::Exact).unwrap();
            assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "NVFP4 {label} mismatch ({dev:?})");
        }
    }
}

// ============================================================================
// 4. Dense float dtype casting (F32 -> BF16, BF16 -> F32, F16 -> F32) 0-ULP parity
// ============================================================================

#[test]
fn parity_0ulp_dense_float_dtype_cast_f32_bf16_f16() {
    let (e, top_k, d, inter) = (4usize, 2usize, 64usize, 32usize);
    let mut rng = Rng::new(404);
    for (raw_dt, target_dt) in [(Dtype::F32, Dtype::BF16), (Dtype::BF16, Dtype::F32), (Dtype::F16, Dtype::F32)] {
        let raw_up = synth_bytes(OffloadWeightFormat::Dense(raw_dt), e, inter, d, 410);
        let raw_dn = synth_bytes(OffloadWeightFormat::Dense(raw_dt), e, d, inter, 411);
        let (f_up, f_dn) = (TmpBin::write("dc-up", &raw_up), TmpBin::write("dc-dn", &raw_dn));
        let p_up: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_up.0, 0, 0).unwrap());
        let p_dn: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&f_dn.0, 0, 0).unwrap());
        let s_up = ComponentSpec::from_dense_cast("up", raw_dt, target_dt, inter, d).unwrap();
        let s_dn = ComponentSpec::from_dense_cast("dn", raw_dt, target_dt, d, inter).unwrap();
        assert!(s_up.validate() && s_dn.validate());

        for dev in [Device::Cpu, Device::Gpu] {
            let Experts::Dense { w: w_up_raw } = res_experts(OffloadWeightFormat::Dense(raw_dt), &raw_up, e, inter, d, dev) else { panic!() };
            let Experts::Dense { w: w_dn_raw } = res_experts(OffloadWeightFormat::Dense(raw_dt), &raw_dn, e, d, inter, dev) else { panic!() };
            let res_up = Experts::Dense { w: w_up_raw.try_astype(target_dt).unwrap() };
            let res_dn = Experts::Dense { w: w_dn_raw.try_astype(target_dt).unwrap() };
            let desc = PhysicalMoeLayerDesc {
                phys_layer: 0, visit_count_per_forward: 1, topology: MoeTopologyKind::UpDownOnly, num_experts: e, top_k,
                components: vec![
                    ComponentSource { role: ComponentRole::Up, spec: s_up, blob: Arc::clone(&p_up), source_id: 1, tensor_data_offset: 0, expert_file_stride_bytes: s_up.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: Some(raw_dt), extent_segments: Vec::new() },
                    ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&p_dn), source_id: 2, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: Some(raw_dt), extent_segments: Vec::new() },
                ],
            };
            let bank = desc.aligned_bank_bytes().unwrap();
            let mut pools = BTreeMap::new();
            for s in [s_up, s_dn] {
                pools.insert(s.pool_key(), ComponentPoolAllocation { key: s.pool_key(), pool_slots: 4, slot_bytes: s.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
            }
            let plan = PartitionedMoePlan {
                resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0], component_pools: pools,
                max_layer_arena_bytes: bank, prefill_mode: PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank }, total_pool_bytes: 0,
            };
            let store = MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![desc], &plan, dev).unwrap();
            let h = store.handle_for(0, ComponentRole::Down).unwrap();
            for &s in &[2usize, 32] {
                let hb = Array::from_slice(&rng.f32s(s * top_k * d, 0.3), &[s, top_k, d], dev).unwrap().astype(target_dt);
                let idx_v: Vec<u32> = (0..s * top_k).map(|i| (i % e) as u32).collect();
                let idx = Array::from_indices(&idx_v, &[s, top_k], dev).unwrap();
                let u = res_up.forward(&hb, &idx).unwrap().try_astype(Dtype::F32).unwrap();
                let r = u.try_binary(&Array::scalar(0.0, dev).unwrap(), BinaryOp::Maximum).unwrap();
                let ref_y = res_dn.forward(&r.try_binary(&r, BinaryOp::Mul).unwrap().try_astype(target_dt).unwrap(), &idx).unwrap();
                let got_y = dispatch_arch::run_nemotron_h_moe(&h, &hb, &idx, MatmulImpl::Exact).unwrap();
                assert_eq!(got_y.to_bits().unwrap(), ref_y.to_bits().unwrap(), "dense cast {raw_dt:?}->{target_dt:?} S={s} {dev:?}");
            }
        }
    }
}

// ============================================================================
// 5. 2-layer prefill S=32 (Opt A & Opt B) + 2-layer Rung 3 0-ULP parity
// ============================================================================

#[test]
fn parity_0ulp_two_layer_prefill_opt_a_opt_b_and_rung3() {
    let (e, top_k, d, inter, s) = (6usize, 2usize, 256usize, 128usize, 32usize);
    let fmt = OffloadWeightFormat::Gguf(GgufFormat::Q8_0);
    let s_gu = ComponentSpec::from_format("gu", fmt, inter, d).unwrap();
    let s_dn = ComponentSpec::from_format("dn", fmt, d, inter).unwrap();
    let mut files = Vec::new();
    let mut raw_layers = Vec::new();
    for l in 0..2u64 {
        let rg = synth_bytes(fmt, e, inter, d, 800 + l * 10);
        let ru = synth_bytes(fmt, e, inter, d, 801 + l * 10);
        let rd = synth_bytes(fmt, e, d, inter, 802 + l * 10);
        let (fg, fu, fd) = (TmpBin::write("2l-g", &rg), TmpBin::write("2l-u", &ru), TmpBin::write("2l-d", &rd));
        let blobs: [Arc<dyn RandomAccessBlob>; 3] = [
            Arc::new(PreadFile::open(&fg.0, 0, 0).unwrap()),
            Arc::new(PreadFile::open(&fu.0, 0, 0).unwrap()),
            Arc::new(PreadFile::open(&fd.0, 0, 0).unwrap()),
        ];
        files.extend([fg, fu, fd]);
        raw_layers.push((rg, ru, rd, blobs));
    }
    let mut rng = Rng::new(888);
    let hb_v = rng.f32s(s * top_k * d, 0.25);
    let idx0_v: Vec<u32> = (0..s * top_k).map(|i| (i % e) as u32).collect();
    let idx1_v: Vec<u32> = (0..s * top_k).map(|i| ((i * 3 + 1) % e) as u32).collect();

    for dev in [Device::Cpu, Device::Gpu] {
        let hb = Array::from_slice(&hb_v, &[s, top_k, d], dev).unwrap().astype(Dtype::BF16);
        let idx0 = Array::from_indices(&idx0_v, &[s, top_k], dev).unwrap();
        let idx1 = Array::from_indices(&idx1_v, &[s, top_k], dev).unwrap();
        // Resident 2-layer chain: out0 -> out1
        let mut x_ref = hb.clone();
        for (l, (rg, ru, rd, _)) in raw_layers.iter().enumerate() {
            let eg = res_experts(fmt, rg, e, inter, d, dev);
            let eu = res_experts(fmt, ru, e, inter, d, dev);
            let ed = res_experts(fmt, rd, e, d, inter, dev);
            let ix = if l == 0 { &idx0 } else { &idx1 };
            let a = Array::try_swiglu(&eg.forward(&x_ref, ix).unwrap(), &eu.forward(&x_ref, ix).unwrap()).unwrap();
            x_ref = ed.forward(&a, ix).unwrap();
        }
        let ref_bits = x_ref.to_bits().unwrap();

        for rung in [OffloadRung::HybridMoePool, OffloadRung::SequentialLayerDoubleBuffer] {
            for opt_a in [true, false] {
                let descs: Vec<PhysicalMoeLayerDesc> = (0..2usize).map(|l| {
                    let blobs = &raw_layers[l].3;
                    PhysicalMoeLayerDesc {
                        phys_layer: l as u16, visit_count_per_forward: 1, topology: MoeTopologyKind::SplitGateUpDown,
                        num_experts: e, top_k,
                        components: vec![
                            ComponentSource { role: ComponentRole::Gate, spec: s_gu, blob: Arc::clone(&blobs[0]), source_id: l * 3 + 1, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                            ComponentSource { role: ComponentRole::Up, spec: s_gu, blob: Arc::clone(&blobs[1]), source_id: l * 3 + 2, tensor_data_offset: 0, expert_file_stride_bytes: s_gu.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                            ComponentSource { role: ComponentRole::Down, spec: s_dn, blob: Arc::clone(&blobs[2]), source_id: l * 3 + 3, tensor_data_offset: 0, expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0, nvfp4_scales: None, raw_dense_dtype: None, extent_segments: Vec::new() },
                        ],
                    }
                }).collect();
                let bank = descs[0].aligned_bank_bytes().unwrap();
                let mut pools = BTreeMap::new();
                pools.insert(s_gu.pool_key(), ComponentPoolAllocation { key: s_gu.pool_key(), pool_slots: 12, slot_bytes: s_gu.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k * 2 });
                pools.insert(s_dn.pool_key(), ComponentPoolAllocation { key: s_dn.pool_key(), pool_slots: 6, slot_bytes: s_dn.arena_total_expert_bytes().unwrap() as u64, max_top_k: top_k });
                let plan = PartitionedMoePlan {
                    resident_layers: BTreeSet::new(), resident_bytes: 0, offloaded_layers: vec![0, 1],
                    component_pools: if rung == OffloadRung::HybridMoePool { pools } else { BTreeMap::new() },
                    max_layer_arena_bytes: bank,
                    prefill_mode: if opt_a { PrefillStagingMode::OptATwoGpuBanks { bank_bytes: bank } } else { PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank } },
                    total_pool_bytes: 0,
                };
                let store = MoeOffloadStore::new(rung, descs, &plan, dev).unwrap();
                let h0 = store.handle_for(0, ComponentRole::Down).unwrap();
                let h1 = store.handle_for(1, ComponentRole::Down).unwrap();
                let y0 = dispatch_arch::run_sparse_moe(&h0, &hb, &idx0, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                let y1 = dispatch_arch::run_sparse_moe(&h1, &y0, &idx1, MatmulImpl::Exact, MatmulImpl::Exact, [None, None, None]).unwrap();
                assert_eq!(y1.to_bits().unwrap(), ref_bits, "2-layer prefill S=32 mismatch rung={rung:?} opt_a={opt_a} dev={dev:?}");
            }
        }
    }
}
