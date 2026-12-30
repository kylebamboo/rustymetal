//! Direct F32 and four-row F16 and BF16 bucketed Q6_K gate/up QMV.

use kernels::Context;
use reference::rng::Rng;
use rustymetal::gpt_oss::{SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT, swiglu_oai};
use rustymetal::{Array, BinaryOp, Device, Dtype, GgufFormat, GgufWeight, MatmulImpl, T1Thresholds, T1ThresholdsGuard};

fn tail_threshold() -> rustymetal::Result<T1ThresholdsGuard> {
    T1ThresholdsGuard::new(T1Thresholds {
        t1_moe_mm_min_rows: 16,
        ..T1Thresholds::DEFAULT
    })
}

#[test]
fn t1_q6k_act_direct_f32_and_bucket_f16_bf16_have_zero_lane_spill_and_sram() -> rustymetal::Result<()> {
    let ctx = Context::new()?;
    let names = [
        "t1_moe_gguf_qmv_act_q6_k_f32",
        "t1_moe_gguf_bucket_qmv_act_q6_k_f16",
        "t1_moe_gguf_bucket_qmv_act_q6_k_bf16",
    ];
    let lib = ctx.compile_domain_for(names[0])?;
    for name in names {
        let func = lib.function(name)?;
        let flags = ctx.device.compute_pipeline_spill_flags(&func)?;
        assert!(!flags.register_spill, "{name}: kernelRegisterSpill must be 0");
        assert_eq!(ctx.device.new_compute_pipeline(&func)?.static_threadgroup_memory_length(), 0, "{name}");
    }
    Ok(())
}

fn random_q6k(rng: &mut Rng, blocks: usize) -> Vec<u8> {
    let mut raw = vec![0; blocks * 210];
    for b in raw.as_chunks_mut::<210>().0 {
        for byte in &mut b[..208] {
            *byte = rng.next_u32() as u8;
        }
        // Keep weights well-conditioned even for scales of magnitude 128.
        b[208..].copy_from_slice(&(0x1000u16 | (rng.next_u32() & 0x3ff) as u16).to_le_bytes());
    }
    raw
}

fn layouts(xv: &[f32], t: usize, slots: usize, k: usize, dt: Dtype) -> rustymetal::Result<[Array; 3]> {
    let input = |v: &[f32], shape: &[usize]| Array::from_slice(v, shape, Device::Gpu)?.try_astype(dt);
    let shape = [t, slots, k];
    let aligned = input(xv, &shape)?;
    let padded = [&[0.0], xv].concat();
    let offset = input(&padded, &[padded.len()])?.try_slice(0, 1, padded.len())?.try_reshape(&shape)?;
    let mut tx = vec![0.0; xv.len()];
    for time in 0..t {
        for slot in 0..slots {
            for col in 0..k {
                tx[(time * k + col) * slots + slot] = xv[(time * slots + slot) * k + col];
            }
        }
    }
    let strided = input(&tx, &[t, k, slots])?.try_transpose(&[0, 2, 1])?;
    assert_eq!(offset.offset(), 1);
    assert_eq!(strided.strides()[2], slots as isize);
    Ok([aligned, offset, strided])
}

fn fast(
    x: &Array, idx: &Array, gate: &GgufWeight, up: &GgufWeight, biases: &[Array; 2], aux: usize,
) -> rustymetal::Result<Array> {
    match aux {
        0 => x.try_fast_gather_gguf_swiglu(idx, gate, up),
        1 => x.try_gather_gguf_geglu(idx, gate, up, MatmulImpl::Fast),
        _ => x.try_fast_gather_gguf_swiglu_oai(idx, gate, up, &biases[0], &biases[1], SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT),
    }
}

fn exact(
    x: &Array, idx: &Array, gate: &GgufWeight, up: &GgufWeight, biases: &[Array; 2], aux: usize,
) -> rustymetal::Result<Array> {
    match aux {
        0 => x.try_gather_gguf_swiglu(idx, gate, up),
        1 => x.try_gather_gguf_geglu(idx, gate, up, MatmulImpl::Exact),
        _ => {
            let t = idx.shape()[0];
            let slots = idx.shape()[1];
            let n = gate.shape()[1];
            let flat_idx = idx.try_reshape(&[t * slots])?;
            let add_bias = |w: &GgufWeight, bias: &Array| {
                let b = bias.try_take_rows(&flat_idx)?.try_reshape(&[t, slots, n])?;
                x.try_gather_gguf_matmul(idx, w)?.try_binary(&b, BinaryOp::Add)
            };
            swiglu_oai(&add_bias(gate, &biases[0])?, &add_bias(up, &biases[1])?, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT)
        }
    }
}

#[test]
fn t1_q6k_act_layouts_split_experts_singleton_and_multi_row_parity() -> rustymetal::Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _threshold = tail_threshold()?;
    let mut rng = Rng::new(0x626b_37a1);
    let e = 8usize;
    let n = 37usize;
    let lengths = [1, 2, 3, 4, 5, 7, 4, 5];
    let groups: Vec<Vec<usize>> = lengths.iter().scan(0, |start, &len| {
        let group = (*start..*start + len).collect();
        *start += len;
        Some(group)
    }).collect();
    let mut bucket_ids = [e as u32; 32];
    for (expert, group) in groups.iter().enumerate() {
        for &row in group {
            bucket_ids[row] = expert as u32;
        }
    }
    for k in [256, 512] {
        let shape = [e, n, k];
        let gate_raw = random_q6k(&mut rng, e * n * k / 256);
        let up_raw = random_q6k(&mut rng, e * n * k / 256);
        let row_size = n * k / 256 * 210;
        let fused_raw: Vec<u8> = gate_raw.chunks_exact(row_size).zip(up_raw.chunks_exact(row_size))
            .flat_map(|(g, u)| g.iter().chain(u).copied()).collect();

        let weights = |device| -> rustymetal::Result<[GgufWeight; 2]> {
            Ok([
                GgufWeight::from_blocks(&gate_raw, GgufFormat::Q6K, &shape, device)?,
                GgufWeight::from_blocks(&up_raw, GgufFormat::Q6K, &shape, device)?,
            ])
        };
        let [gate, up] = weights(Device::Gpu)?;
        let [cg, cu] = weights(Device::Cpu)?;
        let views = GgufWeight::from_blocks(&fused_raw, GgufFormat::Q6K, &[e, 2 * n, k], Device::Gpu)?
            .try_split_expert_rows(&[n, n])?;
        let gv: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.2, 0.2)).collect();
        let uv: Vec<f32> = (0..e * n).map(|_| rng.uniform(-0.2, 0.2)).collect();

        for (dt, t, slots, ids, abs_tol, rel_tol, qnan) in [
            (Dtype::F32, 1, 3, [0, 1, e as u32].as_slice(), 2e-2_f32, 1e-2_f32, 0x7fc0_0000),
            (Dtype::F16, 16, 2, bucket_ids.as_slice(), 6e-2, 3e-2, 0x7e00),
            (Dtype::BF16, 16, 2, bucket_ids.as_slice(), 6e-2, 3e-2, 0x7fc0),
        ] {
            let xb: Vec<f32> = (0..ids.len() * k).map(|_| rng.uniform(-0.5, 0.5)).collect();
            let idx = Array::from_indices(ids, &[t, slots], Device::Gpu)?;
            let ci = Array::from_indices(ids, &[t, slots], Device::Cpu)?;
            let cx = Array::from_slice(&xb, &[t, slots, k], Device::Cpu)?.try_astype(dt)?;
            let biases = |dev| -> rustymetal::Result<[Array; 2]> {
                Ok([
                    Array::from_slice(&gv, &[e, n], dev)?.try_astype(dt)?,
                    Array::from_slice(&uv, &[e, n], dev)?.try_astype(dt)?,
                ])
            };
            let gpu_bias = biases(Device::Gpu)?;
            let cpu_bias = biases(Device::Cpu)?;
            let xs = layouts(&xb, t, slots, k, dt)?;
            for aux in 0..=2 {
                let cpu = exact(&cx, &ci, &cg, &cu, &cpu_bias, aux)?.to_bits()?;
                let want = exact(&xs[0], &idx, &gate, &up, &gpu_bias, aux)?.to_bits()?;
                let label = format!("Q6_K K={k} {dt:?} aux={aux}");
                assert_eq!(want.len(), ids.len() * n, "{label}");
                assert_eq!(cpu.len(), want.len(), "{label}");
                for (row, &expert) in ids.iter().enumerate().filter(|(_, id)| **id < e as u32) {
                    let span = row * n..(row + 1) * n;
                    assert_eq!(cpu[span.clone()], want[span], "{label} Exact row={row}, expert={expert}");
                }
                for (layout, x) in xs.iter().enumerate() {
                    let y = fast(x, &idx, &gate, &up, &gpu_bias, aux)?.to_bits()?;
                    assert_eq!(y, fast(x, &idx, &gate, &up, &gpu_bias, aux)?.to_bits()?, "{label} layout={layout} repeat");
                    let split = fast(x, &idx, &views[0], &views[1], &gpu_bias, aux)?;
                    let prim = if aux == 2 { "FastGatherGgufSwiGluOai" } else { "FastGatherGgufAct" };
                    let fused = rustymetal::graph_stats(&[&split]).iter().any(|(name, _)| name == prim);
                    // The 37-row up offset at K=256 is only 2 B aligned. The existing
                    // split fallback copies that half, so the two expert strides differ.
                    assert_eq!(fused, k == 512, "{label} layout={layout} split fusion");
                    if fused {
                        assert_eq!(y, split.to_bits()?, "{label} layout={layout} split expert stride");
                    }
                    for (row, &expert) in ids.iter().enumerate() {
                        let span = row * n..(row + 1) * n;
                        if expert as usize >= e {
                            assert!(y[span].iter().all(|&b| b == qnan), "{label} layout={layout} OOB row={row}");
                            continue;
                        }
                        for (&a, &b) in y[span.clone()].iter().zip(&want[span]) {
                            let (a, b) = (dt.load(a), dt.load(b));
                            assert!(
                                a.is_finite() && b.is_finite() && (a - b).abs() <= abs_tol.max(rel_tol * b.abs()),
                                "{label} layout={layout} row={row}: {a} vs {b}",
                            );
                        }
                    }
                    if dt != Dtype::F32 {
                        for pos in 0..7 {
                            let mut singleton_ids = [e as u32; 32];
                            for (expert, group) in groups.iter().enumerate() {
                                if let Some(&row) = group.get(pos) {
                                    singleton_ids[row] = expert as u32;
                                }
                            }
                            let idx1 = Array::from_indices(&singleton_ids, &[t, slots], Device::Gpu)?;
                            let singleton = fast(x, &idx1, &gate, &up, &gpu_bias, aux)?.to_bits()?;
                            for &row in groups.iter().filter_map(|g| g.get(pos)) {
                                let span = row * n..(row + 1) * n;
                                assert_eq!(singleton[span.clone()], y[span], "{label} layout={layout} rem==1 row={row}");
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn q6k_constant(code: u8, sc: i8, d: u16) -> [u8; 210] {
    let mut block = [0; 210];
    block[..128].fill((code & 15) * 0x11);
    block[128..192].fill((code >> 4) * 0x55);
    block[192..208].fill(sc as u8);
    block[208..].copy_from_slice(&d.to_le_bytes());
    block
}

#[test]
fn t1_q6k_act_centered_codes_mask_large_inputs_and_preserve_infinite_weights() -> rustymetal::Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _threshold = tail_threshold()?;
    let (e, n, k) = (8, 37, 256);
    let shape = [e, n, k];
    let gg = |bytes: &[u8]| GgufWeight::from_blocks(bytes, GgufFormat::Q6K, &shape, Device::Gpu);
    let mask = q6k_constant(32, -128, 0x7400);
    let gate = gg(&mask.repeat(e * n))?;
    // Odd 210-byte stride, including the unpaired final column.
    let mut raw = Vec::new();
    for r in 0..n {
        let mut b = q6k_constant(32, 0, 0x0c00);
        for (s, scale) in [-128_i8, 127, 0, -1].into_iter().cycle().take(16).enumerate() {
            b[192 + s] = scale as u8;
        }
        for (j, byte) in [1, 17, 33, 49].into_iter().enumerate() {
            let code = (j + 1) as u8;
            b[byte] = if r % 2 == 0 { code } else { code << 4 };
        }
        raw.extend_from_slice(&b);
    }
    let up = gg(&raw.repeat(e))?;
    let mut small = [0.0; 256];
    for (i, x) in [1, 17, 33, 49, 65, 81, 97, 113].into_iter().enumerate() {
        small[x] = if i % 2 == 0 { 0.5 } else { -0.25 };
    }
    let mut large = small;
    large[0] = 1000.0;
    large[32] = -1000.0;
    let gb = Array::from_slice(&vec![1.0; e * n], &[e, n], Device::Gpu)?;
    let ub = Array::from_slice(&vec![-1.0; e * n], &[e, n], Device::Gpu)?;
    for (dt, rows) in [(Dtype::F32, 1), (Dtype::F16, 16), (Dtype::BF16, 16)] {
        let idx = Array::from_indices(&vec![0; rows], &[rows, 1], Device::Gpu)?;
        let x = |v: &[f32]| Array::from_slice(&v.repeat(rows), &[rows, 1, k], Device::Gpu)?.try_astype(dt);
        // OAI gate factor rounds to exactly 1 and the up bias cancels its +1.
        let y = |a: &Array| a.try_fast_gather_gguf_swiglu_oai(&idx, &gate, &up, &gb, &ub, 128.0, 1_000_000.0);
        let ax = x(&large)?;
        let got = y(&ax)?.to_bits()?;
        assert_eq!(got, y(&x(&small)?)?.to_bits()?, "{dt:?} q=32 outlier weights");
        assert_eq!(got, ax.try_gather_gguf_matmul(&idx, &up)?.to_bits()?, "{dt:?} signed segment scales");
    }

    let finite_gate = gg(&q6k_constant(33, 1, 0x1c00).repeat(e * n))?; // dot(1, w) = 1
    let inf_columns: Vec<u8> = [
        q6k_constant(33, 1, 0x7c00), q6k_constant(33, 1, 0xfc00),
        q6k_constant(33, -1, 0x7c00), q6k_constant(32, 1, 0x7c00),
        q6k_constant(33, 0, 0xfc00),
        q6k_constant(33, 1, 0x7e00),
    ].into_iter().cycle().take(e * n).flatten().collect();
    let up = gg(&inf_columns)?;
    for (dt, rows, valid_rows, qnan) in [
        (Dtype::F32, 1, 1, 0x7fc0_0000),
        (Dtype::F16, 16, 1, 0x7e00),
        (Dtype::F16, 16, 2, 0x7e00),
        (Dtype::BF16, 16, 1, 0x7fc0),
        (Dtype::BF16, 16, 2, 0x7fc0),
    ] {
        let mut ids = vec![e as u32; rows];
        ids[..valid_rows].fill(0);
        let idx = Array::from_indices(&ids, &[rows, 1], Device::Gpu)?;
        let x = Array::from_slice(&vec![1.0; rows * k], &[rows, 1, k], Device::Gpu)?.try_astype(dt)?;
        let got = x.try_fast_gather_gguf_swiglu(&idx, &finite_gate, &up)?.to_bits()?;
        assert_eq!(got.len(), rows * n);
        for (row, output) in got.chunks_exact(n).enumerate() {
            for (col, &bits) in output.iter().enumerate() {
                let label = format!("{dt:?} valid_rows={valid_rows} row={row} col={col}");
                if row >= valid_rows {
                    assert_eq!(bits, qnan, "{label} OOB qNaN");
                    continue;
                }
                let value = dt.load(bits);
                match col % 6 {
                    0 => assert_eq!(value, f32::INFINITY, "{label}"),
                    1 | 2 => assert_eq!(value, f32::NEG_INFINITY, "{label}"),
                    _ => assert!(value.is_nan(), "{label}: {value}"),
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t1_q6k_act_reads_the_third_super_block_in_direct_and_bucketed_kernels() -> rustymetal::Result<()> {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _threshold = tail_threshold()?;
    let (e, n, k) = (8, 37, 768);
    // With X = 1, only the super-block at seg >= 32 contributes. Both dots
    // are exactly 1, the OAI gate factor rounds to 1, and the up bias cancels its +1.
    let zero = q6k_constant(32, 1, 0x1c00);
    let active = q6k_constant(33, 1, 0x1c00);
    let raw = [zero, zero, active].concat().repeat(e * n);
    let weight = GgufWeight::from_blocks(&raw, GgufFormat::Q6K, &[e, n, k], Device::Gpu)?;
    let gb = Array::from_slice(&vec![0.0; e * n], &[e, n], Device::Gpu)?;
    let ub = Array::from_slice(&vec![-1.0; e * n], &[e, n], Device::Gpu)?;
    let run = |dt, rows, valid_rows| -> rustymetal::Result<Vec<u32>> {
        let mut ids = vec![e as u32; rows];
        ids[..valid_rows].fill(0);
        let idx = Array::from_indices(&ids, &[rows, 1], Device::Gpu)?;
        let x = Array::from_slice(&vec![1.0; rows * k], &[rows, 1, k], Device::Gpu)?.try_astype(dt)?;
        x.try_fast_gather_gguf_swiglu_oai(&idx, &weight, &weight, &gb, &ub, 128.0, 1_000_000.0)?.to_bits()
    };
    assert_eq!(run(Dtype::F32, 1, 1)?, vec![1.0f32.to_bits(); n], "direct F32 K=768");
    for dt in [Dtype::F16, Dtype::BF16] {
        let singleton = run(dt, 16, 1)?;
        let multi = run(dt, 16, 2)?;
        assert_eq!(singleton[..n], vec![dt.store(1.0); n], "{dt:?} K=768 rem==1");
        assert_eq!(multi[..n], singleton[..n], "{dt:?} K=768 rem>=2 first row");
        assert_eq!(multi[n..2 * n], singleton[..n], "{dt:?} K=768 rem>=2 second row");
    }
    Ok(())
}
