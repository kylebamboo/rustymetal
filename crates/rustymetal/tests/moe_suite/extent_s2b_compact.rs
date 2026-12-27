#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Slice 2b (`extent-s2b-rem-compaction`) integration tests:
//! - T0 host `f64` REAP accumulation (`((w * |scale|) * norm)`, no FMA, `sqrt_f64`),
//!   deterministic `total_cmp` tie-breaking, and `n_group > 1` group budgets.
//! - `--no-heal` raw-byte homogeneous slice (`0` FP ops, `peak_metal_alloc_bytes == 0`,
//!   `ΔE = 1` non-collapse, `general.alignment = 256`, `extent.compacted_from`, bit-identical
//!   repeatability, GPU == CPU `0-ULP` live REAP collection).
//! - `--heal` BF16 dequant + frozen-teacher anchor-distillation + local `imatrix` + seal +
//!   T0 Core-drift exit-30 atomic rollback.
//! - Pinned refusal strings (`--no-heal` mismatched `GgmlType`, `MAX_EXPERTS (4096)`,
//!   `n_group`, `NVFP4`, `core_fingerprint_sha256`, symlinks, CLI exit `{0, 1, 2, 30}`).

use crate::extent_s1b_e2e::{write_synth_gemma4_gguf, write_synth_lfm2_gguf};
use crate::moe_synth::tmp_path::TmpPath;
use rustymetal::extent::{
    CompactCriterion, CompactLayerStats, CoreDriftThresholds, DEFAULT_ANCHOR_PROBES, EXIT_OK,
    EXIT_ROLLED_BACK, EXTENT_ALIGNMENT, EXTENT_RECEIPT_SCHEMA, EXTENT_SCHEMA_VERSION,
    ExtentCliArgs, ExtentCompactOptions, ExtentMetadata, ExtentTensorKind, ExtentTensorPayload,
    SealQuantPolicy, accumulate_extent_reap_step_t0, compact_extents, compact_extents_no_heal_raw,
    core_fingerprint_sha256, doc_sha256, encode_compact_scores_json, inspect_extent_gguf,
    mount_extents_onto_model, parse_compact_scores_json, select_kept_extent_experts_t0,
    write_extent_gguf,
};
use rustymetal::gguf::{self, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::{self, Json};
use rustymetal::preflight::PeakMemTracer;
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, Dtype, ExecMode, MatmulImpl};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::Path;
use std::process::Command;

fn det_f32(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9E37_79B9_7F4A_7C15;
    (0..n)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s = s.wrapping_add((i as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            let u = ((s >> 40) as i32 - (1 << 23)) as f32 / (1 << 23) as f32;
            u * scale
        })
        .collect()
}

fn encode_f32s(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn encode_expert_vals(v: &[f32], ty: GgmlType) -> Vec<u8> {
    match ty {
        GgmlType::F32 => encode_f32s(v),
        GgmlType::BF16 => v
            .iter()
            .flat_map(|&x| (reference::dtype::Dtype::BF16.store(x) as u16).to_le_bytes())
            .collect(),
        GgmlType::F16 => v
            .iter()
            .flat_map(|&x| (reference::dtype::Dtype::F16.store(x) as u16).to_le_bytes())
            .collect(),
        GgmlType::Q8_0 => {
            reference::gguf_quant::quantize(reference::gguf::GgufFormat::Q8_0, v, None).unwrap()
        }
        other => panic!("unexpected synth expert type {other:?}"),
    }
}

/// Write a valid `.extent.gguf` targeting `layers` (`D=32, I=32`) for synthetic `lfm2moe` or `gemma4`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_synth_extent(
    path: &Path,
    id: &str,
    core_arch: &str,
    core_fp: &str,
    layers: &[u32],
    delta_e: u32,
    ty: GgmlType,
    seed: u64,
    doc_tag: &str,
    router_bias_val: f32,
) {
    let (d, inter, de) = (32usize, 32usize, delta_e as usize);
    let mut payloads = Vec::new();
    for (li, &l) in layers.iter().enumerate() {
        let s0 = seed + (li as u64) * 31;
        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::RouterWeight.tensor_name(l),
            ty: GgmlType::F32,
            dims: vec![d, de],
            bytes: encode_f32s(&det_f32(d * de, s0 + 1, 0.35)),
        });
        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::RouterBias.tensor_name(l),
            ty: GgmlType::F32,
            dims: vec![de],
            bytes: encode_f32s(&vec![router_bias_val; de]),
        });
        if core_arch == "gemma4" {
            let scales: Vec<f32> = (0..de).map(|e| 0.4 + 0.1 * (e as f32)).collect();
            payloads.push(ExtentTensorPayload {
                name: ExtentTensorKind::DownExpsScale.tensor_name(l),
                ty: GgmlType::F32,
                dims: vec![de],
                bytes: encode_f32s(&scales),
            });
        } else if core_arch == "lfm2moe" {
            payloads.push(ExtentTensorPayload {
                name: ExtentTensorKind::ExpProbsBias.tensor_name(l),
                ty: GgmlType::F32,
                dims: vec![de],
                bytes: encode_f32s(&vec![0.0; de]),
            });
        }
        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::GateExps.tensor_name(l),
            ty,
            dims: vec![d, inter, de],
            bytes: encode_expert_vals(&det_f32(de * inter * d, s0 + 2, 0.15), ty),
        });
        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::UpExps.tensor_name(l),
            ty,
            dims: vec![d, inter, de],
            bytes: encode_expert_vals(&det_f32(de * inter * d, s0 + 3, 0.15), ty),
        });
        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::DownExps.tensor_name(l),
            ty,
            dims: vec![inter, d, de],
            bytes: encode_expert_vals(&det_f32(de * d * inter, s0 + 4, 0.15), ty),
        });
    }
    let meta = ExtentMetadata {
        schema_version: EXTENT_SCHEMA_VERSION,
        id: id.into(),
        core_arch: core_arch.into(),
        core_fingerprint_sha256: core_fp.into(),
        core_compat_sha256: "a".repeat(64),
        target_layers: layers.to_vec(),
        experts_added_per_layer: vec![delta_e; layers.len()],
        doc_count: 1,
        doc_sha256s: vec![doc_sha256(doc_tag)],
        index_card: format!("card:{id}"),
        anchor_probes: DEFAULT_ANCHOR_PROBES.iter().map(|s| (*s).to_owned()).collect(),
        exam_score_at_seal: 0.92,
        quant_policy: ty.name().to_owned(),
        imatrix_used: false,
        compacted_from: None,
    };
    write_extent_gguf(path, &meta, &payloads).unwrap();
}

/// Write a tiny header-only GGUF with custom `(arch, expert_count, n_group)` for preflight refusal tests.
fn write_header_only_core_gguf(path: &Path, arch: &str, expert_count: u32, n_group: u32) {
    let md = vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(4)),
        (format!("{arch}.expert_count"), Value::U32(expert_count)),
        (format!("{arch}.expert_group_count"), Value::U32(n_group)),
    ];
    let spec = TensorSpec { name: "dummy.weight".into(), ty: GgmlType::F32, dims: vec![4] };
    let mut w = GgufWriter::new(fs::File::create(path).unwrap(), &md, vec![spec]).unwrap();
    w.write_tensor(&encode_f32s(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    w.finish().unwrap();
}

/// Rewrite a BF16 synthetic Core GGUF into an F16 Core GGUF so `model.activation_dtype() == Dtype::F16`.
fn rewrite_bf16_gguf_to_f16(src: &Path, dst: &Path) {
    let raw = fs::read(src).unwrap();
    let hdr = gguf::parse_header(&raw).unwrap();
    let (mut specs, mut payloads) = (Vec::with_capacity(hdr.tensors.len()), Vec::with_capacity(hdr.tensors.len()));
    for t in &hdr.tensors {
        let off = hdr.data_start + t.offset;
        let dims = t.dims.clone();
        let nb = TensorSpec { name: t.name.clone(), ty: t.ty, dims: dims.clone() }.nbytes().unwrap();
        let src_bytes = &raw[off..off + nb];
        if t.ty == GgmlType::BF16 {
            let f16_bytes: Vec<u8> = src_bytes
                .as_chunks::<2>().0
                .iter()
                .flat_map(|c| {
                    let f = reference::dtype::Dtype::BF16.load(u32::from(u16::from_le_bytes(*c)));
                    (reference::dtype::Dtype::F16.store(f) as u16).to_le_bytes()
                })
                .collect();
            specs.push(TensorSpec { name: t.name.clone(), ty: GgmlType::F16, dims });
            payloads.push(f16_bytes);
        } else {
            specs.push(TensorSpec { name: t.name.clone(), ty: t.ty, dims });
            payloads.push(src_bytes.to_vec());
        }
    }
    let mut w = GgufWriter::new(fs::File::create(dst).unwrap(), &hdr.metadata, specs).unwrap();
    for b in &payloads {
        w.write_tensor(b).unwrap();
    }
    w.finish().unwrap();
}

fn load_exact(path: &Path, dev: Device) -> (rustymetal::nn::LlamaModel, Tokenizer) {
    let g = Gguf::open(path, dev).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = g.load_model().unwrap();
    m.exec_mode = ExecMode::Exact;
    m.matmul_impl = MatmulImpl::Exact;
    (m, tok)
}

#[test]
fn reap_t0_scoring_left_association_tie_break_and_group_budget() {
    let mut st = CompactLayerStats::new_zeroed(4);
    // 2 tokens, top_k=2, d_out=2, e_core=4 -> virtual extent IDs 4..8.
    // Slot (0,0): Core ID 2 (ignored); Slot (0,1): Ext 1 (global 5);
    // Slot (1,0): Ext 3 (global 7); Slot (1,1): Ext 1 (global 5).
    let idx = [2u32, 5, 7, 5];
    let w_dt = [0.9_f32, 0.5, 0.25, 0.5];
    let y = [
        99.0_f32, 99.0, // core slot (ignored)
        3.0, 4.0,       // ext 1: norm = 5.0
        6.0, 8.0,       // ext 3: norm = 10.0
        0.0, 2.0,       // ext 1: norm = 2.0
    ];
    let scales = [1.0_f32, -2.0, 1.0, 4.0]; // abs: [1, 2, 1, 4]
    accumulate_extent_reap_step_t0(&mut st, 2, 4, 2, 2, 2, &idx, &w_dt, &y, Some(&scales)).unwrap();
    assert_eq!(st.token_passes, 2);
    assert_eq!(st.fire, vec![0, 2, 0, 1]);
    // Ext 1: ((0.5 * 2.0) * 5.0) + ((0.5 * 2.0) * 2.0) = 5.0 + 2.0 = 7.0
    // Ext 3: ((0.25 * 4.0) * 10.0) = 10.0
    assert_eq!(st.wsum[1].to_bits(), 7.0_f64.to_bits());
    assert_eq!(st.wsum[3].to_bits(), 10.0_f64.to_bits());

    // Non-finite expert output fails closed without mutating `st`.
    let before = st.clone();
    let bad_y = [0.0, 0.0, f32::NAN, 1.0, 1.0, 1.0, 1.0, 1.0];
    assert!(accumulate_extent_reap_step_t0(&mut st, 2, 4, 2, 2, 2, &idx, &w_dt, &bad_y, Some(&scales)).is_err());
    assert_eq!(st, before);

    // Exact tie breaking: scores [5.0, 5.0, 5.0, 1.0] -> keep 2 picks [0, 1] (lowest indices).
    let tie_st = CompactLayerStats { token_passes: 4, fire: vec![1, 1, 1, 1], wsum: vec![5.0, 5.0, 5.0, 1.0] };
    assert_eq!(select_kept_extent_experts_t0(2, &tie_st, 2, 1, CompactCriterion::ReapMean).unwrap(), vec![0, 1]);

    // Group-routed (n_group=2): group 0 = {0,1} picks 1; group 1 = {2,3} picks 2.
    let grp_st = CompactLayerStats { token_passes: 4, fire: vec![1, 1, 1, 1], wsum: vec![1.0, 9.0, 8.0, 2.0] };
    assert_eq!(select_kept_extent_experts_t0(2, &grp_st, 2, 2, CompactCriterion::ReapMean).unwrap(), vec![1, 2]);
    let err = select_kept_extent_experts_t0(2, &grp_st, 3, 2, CompactCriterion::ReapMean).unwrap_err();
    assert!(
        err.to_string().contains("extent: REFUSED: added experts 3 not divisible by v3_routing n_group=2 at layer 2"),
        "unexpected n_group err: {err}"
    );

    // JSON round-trip preserves f64 bits exactly + symlink refusal.
    let tmp = TmpPath::dir("extent_s2b", "scores");
    let map = BTreeMap::from([(2u32, st.clone())]);
    let json_bytes = encode_compact_scores_json(&map).unwrap();
    let jp = tmp.join("scores.json");
    fs::write(&jp, &json_bytes).unwrap();
    let parsed = parse_compact_scores_json(&jp).unwrap();
    assert_eq!(parsed[&2].wsum[1].to_bits(), st.wsum[1].to_bits());
    let link = tmp.join("scores_link.json");
    symlink(&jp, &link).unwrap();
    let sym_err = parse_compact_scores_json(&link).unwrap_err();
    assert!(sym_err.to_string().contains("extent: REFUSED: unsafe path or symlink at"));
}

#[test]
fn no_heal_raw_byte_slice_0_fp_ops_0_metal_alloc_and_bit_identical_determinism() {
    let tmp = TmpPath::dir("extent_s2b", "no_heal_raw");
    let core_p = tmp.join("lfm2_q8.gguf");
    write_synth_lfm2_gguf(&core_p, GgmlType::Q8_0, 2);
    let core_fp = core_fingerprint_sha256(&core_p).unwrap();

    let ext_a = tmp.join("a.extent.gguf");
    let ext_b = tmp.join("b.extent.gguf");
    write_synth_extent(&ext_a, "ext_a", "lfm2moe", &core_fp, &[2, 3], 2, GgmlType::Q8_0, 11, "doc_a", -0.5);
    write_synth_extent(&ext_b, "ext_b", "lfm2moe", &core_fp, &[2, 3], 2, GgmlType::Q8_0, 29, "doc_b", -0.5);

    // Precomputed scores select candidate indices [1, 2] (expert 1 from ext_a, expert 0 from ext_b).
    let scores = BTreeMap::from([
        (2u32, CompactLayerStats { token_passes: 8, fire: vec![1, 1, 1, 1], wsum: vec![0.1, 9.0, 7.0, 0.2] }),
        (3u32, CompactLayerStats { token_passes: 8, fire: vec![1, 1, 1, 1], wsum: vec![0.2, 8.0, 6.0, 0.1] }),
    ]);
    let opts = ExtentCompactOptions {
        extent_id: "compacted_q8".into(),
        keep_experts: 2,
        heal: false,
        precomputed_scores: Some(scores),
        ..ExtentCompactOptions::default()
    };

    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let out1 = tmp.join("out1.extent.gguf");
    let out2 = tmp.join("out2.extent.gguf");
    let metal_base = PeakMemTracer::start().finish().peak_metal_alloc_bytes;
    let live_before = rustymetal::alloc::live_bytes();
    let tracer = PeakMemTracer::start();
    let res1 = compact_extents_no_heal_raw(&core_p, &[ext_a.clone(), ext_b.clone()], &out1, &opts).unwrap();
    let mem = tracer.finish();
    assert_eq!(
        mem.peak_metal_alloc_bytes.saturating_sub(metal_base),
        0,
        "--no-heal raw-byte slice must allocate 0 Metal bytes (base={metal_base}, peak={})",
        mem.peak_metal_alloc_bytes
    );
    assert_eq!(rustymetal::alloc::live_bytes(), live_before);
    drop(_guard);

    let res2 = compact_extents_no_heal_raw(&core_p, &[ext_a.clone(), ext_b.clone()], &out2, &opts).unwrap();
    assert_eq!(res1.output_sha256, res2.output_sha256);
    assert_eq!(fs::read(&out1).unwrap(), fs::read(&out2).unwrap(), "repeated runs must be bit-identical");

    assert_eq!(res1.receipt.exit_code, EXIT_OK);
    assert_eq!(res1.receipt.inputs_count, 2);
    assert_eq!(res1.receipt.experts_before, 8);
    assert_eq!(res1.receipt.experts_after, 4);
    assert!(!res1.receipt.rolled_back);
    assert_eq!(res1.kept_per_layer[&2], vec![1, 2]);
    assert_eq!(res1.kept_per_layer[&3], vec![1, 2]);

    // Verify metadata, alignment=256, compacted_from, and exact raw-byte equality of Q8_0 slices!
    let hdr_out = inspect_extent_gguf(&out1).unwrap();
    assert_eq!(hdr_out.alignment, EXTENT_ALIGNMENT as usize);
    assert_eq!(hdr_out.meta.compacted_from, Some(vec!["ext_a".into(), "ext_b".into()]));
    assert_eq!(hdr_out.meta.experts_added_per_layer, vec![2, 2]);

    let hdr_a = inspect_extent_gguf(&ext_a).unwrap();
    let hdr_b = inspect_extent_gguf(&ext_b).unwrap();
    let bytes_a = fs::read(&ext_a).unwrap();
    let bytes_b = fs::read(&ext_b).unwrap();
    let bytes_out = fs::read(&out1).unwrap();
    for kind in [ExtentTensorKind::RouterWeight, ExtentTensorKind::GateExps, ExtentTensorKind::DownExps] {
        let ta = hdr_a.tensors.iter().find(|t| t.layer == 2 && t.kind == kind).unwrap();
        let tb = hdr_b.tensors.iter().find(|t| t.layer == 2 && t.kind == kind).unwrap();
        let to = hdr_out.tensors.iter().find(|t| t.layer == 2 && t.kind == kind).unwrap();
        let stride = ta.nbytes / 2;
        let mut want = Vec::with_capacity(stride * 2);
        want.extend_from_slice(&bytes_a[ta.file_offset as usize + stride..ta.file_offset as usize + 2 * stride]);
        want.extend_from_slice(&bytes_b[tb.file_offset as usize..tb.file_offset as usize + stride]);
        assert_eq!(&bytes_out[to.file_offset as usize..to.file_offset as usize + to.nbytes], want.as_slice());
    }

    // Verify ΔE = 1 non-collapse (E_old=2 -> M=1) and clean mounting onto Core!
    let scores_1 = BTreeMap::from([
        (2u32, CompactLayerStats { token_passes: 4, fire: vec![1, 1], wsum: vec![0.1, 5.0] }),
        (3u32, CompactLayerStats { token_passes: 4, fire: vec![1, 1], wsum: vec![4.0, 0.2] }),
    ]);
    let out_m1 = tmp.join("out_m1.extent.gguf");
    let opts_m1 = ExtentCompactOptions {
        extent_id: "compacted_m1".into(),
        keep_experts: 1,
        precomputed_scores: Some(scores_1),
        ..ExtentCompactOptions::default()
    };
    compact_extents_no_heal_raw(&core_p, &[ext_a], &out_m1, &opts_m1).unwrap();
    let hdr_m1 = inspect_extent_gguf(&out_m1).unwrap();
    assert_eq!(hdr_m1.meta.experts_added_per_layer, vec![1, 1]);
    let g_t = hdr_m1.tensors.iter().find(|t| t.layer == 2 && t.kind == ExtentTensorKind::GateExps).unwrap();
    assert_eq!(g_t.dims, vec![32, 32, 1], "ΔE=1 must not collapse trailing dim");

    // Mount both M=2 and M=1 (ΔE=1) compacted sidecars independently onto Core and run forward cleanly.
    for ext_out in [out1, out_m1] {
        let (mut model, _tok) = load_exact(&core_p, Device::Cpu);
        let cli = ExtentCliArgs { extents: vec![ext_out], ..ExtentCliArgs::default() };
        let _mounted = mount_extents_onto_model(&mut model, &core_p, &cli, 1, None).unwrap();
        let h = model.hidden_states(&[2, 10, 11, 12]).unwrap();
        rustymetal::eval(&[&h]).unwrap();
        assert!(h.to_vec().unwrap().iter().all(|v| v.is_finite()));
    }
}

#[test]
fn live_reap_collection_gpu_equals_cpu_0ulp_and_no_heal_e2e() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("extent_s2b", "gpu_cpu");
    for (arch, is_gemma) in [("lfm2moe", false), ("gemma4", true)] {
        let core_p = tmp.join(format!("{arch}_core.gguf"));
        if is_gemma {
            write_synth_gemma4_gguf(&core_p, GgmlType::BF16, 0);
        } else {
            write_synth_lfm2_gguf(&core_p, GgmlType::BF16, 2);
        }
        let core_fp = core_fingerprint_sha256(&core_p).unwrap();
        let layers: &[u32] = if is_gemma { &[1, 2] } else { &[2, 3] };
        let ext_a = tmp.join(format!("{arch}_a.extent.gguf"));
        let ext_b = tmp.join(format!("{arch}_b.extent.gguf"));
        // Positive router bias ensures candidate extent experts fire during anchor probes!
        write_synth_extent(&ext_a, &format!("{arch}_a"), arch, &core_fp, layers, 2, GgmlType::BF16, 101, "da", 2.0);
        write_synth_extent(&ext_b, &format!("{arch}_b"), arch, &core_fp, layers, 2, GgmlType::BF16, 202, "db", 2.0);

        // ExecMode::Fast must be refused with pinned exit-2 string.
        let (mut m_fast, tok_fast) = load_exact(&core_p, Device::Cpu);
        m_fast.exec_mode = ExecMode::Fast;
        let opts = ExtentCompactOptions {
            extent_id: format!("{arch}_cmp"),
            keep_experts: 2,
            heal: false,
            ..ExtentCompactOptions::default()
        };
        let fast_err = compact_extents(&mut m_fast, &core_p, &tok_fast, &[ext_a.clone(), ext_b.clone()], &tmp.join("never.gguf"), &opts).unwrap_err();
        assert_eq!(fast_err.to_string(), "invalid argument: extent compact requires ExecMode::Exact (T2)");

        // Run live T2/T0 REAP collection + --no-heal on CPU and GPU; assert 0-ULP score & output parity!
        let (mut m_cpu, tok_cpu) = load_exact(&core_p, Device::Cpu);
        let (mut m_gpu, tok_gpu) = load_exact(&core_p, Device::Gpu);
        let out_cpu = tmp.join(format!("{arch}_cpu.extent.gguf"));
        let out_gpu = tmp.join(format!("{arch}_gpu.extent.gguf"));
        let r_cpu = compact_extents(&mut m_cpu, &core_p, &tok_cpu, &[ext_a.clone(), ext_b.clone()], &out_cpu, &opts).unwrap();
        let r_gpu = compact_extents(&mut m_gpu, &core_p, &tok_gpu, &[ext_a, ext_b], &out_gpu, &opts).unwrap();

        for &l in layers {
            let sc = &r_cpu.scores_per_layer[&l];
            let sg = &r_gpu.scores_per_layer[&l];
            assert_eq!(sc.token_passes, sg.token_passes);
            assert_eq!(sc.fire, sg.fire);
            assert!(sc.fire.iter().sum::<u64>() > 0, "{arch} layer {l} recorded 0 extent fires");
            let bc: Vec<u64> = sc.wsum.iter().map(|x| x.to_bits()).collect();
            let bg: Vec<u64> = sg.wsum.iter().map(|x| x.to_bits()).collect();
            assert_eq!(bc, bg, "{arch} layer {l} GPU vs CPU REAP wsum must be 0-ULP identical");
        }
        assert_eq!(r_cpu.kept_per_layer, r_gpu.kept_per_layer);
        assert_eq!(r_cpu.output_sha256, r_gpu.output_sha256, "{arch} GPU vs CPU compacted file must be byte-identical");
    }

    // Regression: F16 Gemma 4 Core (`activation_dtype() == Dtype::F16`) live REAP collection must cast
    // `tap.act_in` to BF16 before `op.down` and match GPU == CPU at 0-ULP without dtype crash.
    let f16_core = tmp.join("gemma4_f16.gguf");
    rewrite_bf16_gguf_to_f16(&tmp.join("gemma4_core.gguf"), &f16_core);
    let f16_fp = core_fingerprint_sha256(&f16_core).unwrap();
    let (fa, fb) = (tmp.join("g4f16_a.extent.gguf"), tmp.join("g4f16_b.extent.gguf"));
    write_synth_extent(&fa, "g4f16_a", "gemma4", &f16_fp, &[1, 2], 2, GgmlType::F16, 303, "fa", 2.0);
    write_synth_extent(&fb, "g4f16_b", "gemma4", &f16_fp, &[1, 2], 2, GgmlType::F16, 307, "fb", 2.0);
    let (mut mf_cpu, tf_cpu) = load_exact(&f16_core, Device::Cpu);
    let (mut mf_gpu, tf_gpu) = load_exact(&f16_core, Device::Gpu);
    assert_eq!(mf_cpu.activation_dtype(), Dtype::F16);
    assert_eq!(mf_gpu.activation_dtype(), Dtype::F16);
    let f16_opts = ExtentCompactOptions { extent_id: "g4f16_cmp".into(), keep_experts: 2, ..ExtentCompactOptions::default() };
    let rf_cpu = compact_extents(&mut mf_cpu, &f16_core, &tf_cpu, &[fa.clone(), fb.clone()], &tmp.join("f16_cpu.extent.gguf"), &f16_opts).unwrap();
    let rf_gpu = compact_extents(&mut mf_gpu, &f16_core, &tf_gpu, &[fa, fb], &tmp.join("f16_gpu.extent.gguf"), &f16_opts).unwrap();
    for l in [1u32, 2] {
        assert!(rf_cpu.scores_per_layer[&l].fire.iter().sum::<u64>() > 0);
        let bc: Vec<u64> = rf_cpu.scores_per_layer[&l].wsum.iter().map(|x| x.to_bits()).collect();
        let bg: Vec<u64> = rf_gpu.scores_per_layer[&l].wsum.iter().map(|x| x.to_bits()).collect();
        assert_eq!(bc, bg, "F16 Core layer {l} GPU vs CPU REAP wsum must be 0-ULP identical");
    }
    assert_eq!(rf_cpu.output_sha256, rf_gpu.output_sha256);
}

#[test]
fn heal_anchor_distill_imatrix_seal_determinism_and_exit30_rollback() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = TmpPath::dir("extent_s2b", "heal");
    let core_p = tmp.join("lfm2_bf16.gguf");
    write_synth_lfm2_gguf(&core_p, GgmlType::BF16, 2);
    let core_fp = core_fingerprint_sha256(&core_p).unwrap();

    let ext_a = tmp.join("ha.extent.gguf");
    let ext_b = tmp.join("hb.extent.gguf");
    // Use Q8_0 inputs to prove `--heal` dequantizes `dequant_f32 -> BF16`, heals, collects imatrix, and re-seals!
    write_synth_extent(&ext_a, "heal_a", "lfm2moe", &core_fp, &[2], 2, GgmlType::Q8_0, 31, "hdoc_a", -3.0);
    write_synth_extent(&ext_b, "heal_b", "lfm2moe", &core_fp, &[2], 2, GgmlType::Q8_0, 47, "hdoc_b", -3.0);

    let heal_opts = ExtentCompactOptions {
        extent_id: "healed_lfm2".into(),
        keep_experts: 2,
        heal: true,
        quant: SealQuantPolicy::Fixed(GgmlType::Q8_0),
        use_imatrix: true,
        epochs: 1,
        lr: 1e-4,
        ..ExtentCompactOptions::default()
    };

    let (mut m_cpu, tok_cpu) = load_exact(&core_p, Device::Cpu);
    let (mut m_gpu, tok_gpu) = load_exact(&core_p, Device::Gpu);
    let out_cpu = tmp.join("healed_cpu.extent.gguf");
    let out_gpu = tmp.join("healed_gpu.extent.gguf");
    let r_cpu = compact_extents(&mut m_cpu, &core_p, &tok_cpu, &[ext_a.clone(), ext_b.clone()], &out_cpu, &heal_opts).unwrap();
    let r_gpu = compact_extents(&mut m_gpu, &core_p, &tok_gpu, &[ext_a.clone(), ext_b.clone()], &out_gpu, &heal_opts).unwrap();

    assert_eq!(r_cpu.receipt.exit_code, EXIT_OK);
    assert!(!r_cpu.receipt.rolled_back);
    assert!(r_cpu.receipt.guard_kl.is_some_and(|v| v.is_finite() && v <= 0.08));
    assert!(r_cpu.receipt.guard_router_tv.is_some_and(|v| v.is_finite() && v <= 0.10));
    assert_eq!(r_cpu.output_sha256, r_gpu.output_sha256, "--heal GPU vs CPU must be bit-identical");

    let hdr = inspect_extent_gguf(&out_cpu).unwrap();
    assert_eq!(hdr.alignment, EXTENT_ALIGNMENT as usize);
    assert!(hdr.meta.imatrix_used);
    assert_eq!(hdr.meta.compacted_from, Some(vec!["heal_a".into(), "heal_b".into()]));
    assert_eq!(hdr.meta.experts_added_per_layer, vec![2]);

    // Mount healed Q8_0 sidecar onto Core to verify valid GGUF v3 layout.
    let (mut m_mnt, _) = load_exact(&core_p, Device::Cpu);
    let cli = ExtentCliArgs { extents: vec![out_cpu], ..ExtentCliArgs::default() };
    let _mounted = mount_extents_onto_model(&mut m_mnt, &core_p, &cli, 1, None).unwrap();

    // Also verify Gemma 4 `--heal` preserves `down_exps_scale` and seals cleanly via `--quant auto`.
    let g4_core = tmp.join("g4_bf16.gguf");
    write_synth_gemma4_gguf(&g4_core, GgmlType::BF16, 0);
    let g4_fp = core_fingerprint_sha256(&g4_core).unwrap();
    let (g4_a, g4_b) = (tmp.join("g4a.extent.gguf"), tmp.join("g4b.extent.gguf"));
    write_synth_extent(&g4_a, "g4_a", "gemma4", &g4_fp, &[1], 2, GgmlType::BF16, 61, "g4da", -4.0);
    write_synth_extent(&g4_b, "g4_b", "gemma4", &g4_fp, &[1], 2, GgmlType::BF16, 67, "g4db", -4.0);
    let (mut g4_m, g4_tok) = load_exact(&g4_core, Device::Cpu);
    let g4_out = tmp.join("g4_healed.extent.gguf");
    let g4_opts = ExtentCompactOptions {
        extent_id: "g4_healed".into(),
        keep_experts: 2,
        heal: true,
        quant: SealQuantPolicy::Auto,
        use_imatrix: true,
        epochs: 1,
        ..ExtentCompactOptions::default()
    };
    let g4_res = compact_extents(&mut g4_m, &g4_core, &g4_tok, &[g4_a, g4_b], &g4_out, &g4_opts).unwrap();
    assert_eq!(g4_res.receipt.exit_code, EXIT_OK);
    let g4_hdr = inspect_extent_gguf(&g4_out).unwrap();
    assert!(g4_hdr.tensors.iter().any(|t| t.layer == 1 && t.kind == ExtentTensorKind::DownExpsScale));

    // Force T0 guard breach (tight thresholds + high router bias) -> exit 30 rollback leaving sentinel untouched!
    let ext_hi_a = tmp.join("hi_a.extent.gguf");
    let ext_hi_b = tmp.join("hi_b.extent.gguf");
    write_synth_extent(&ext_hi_a, "hi_a", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 51, "hi1", 6.0);
    write_synth_extent(&ext_hi_b, "hi_b", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 59, "hi2", 6.0);

    let sentinel = tmp.join("sentinel.extent.gguf");
    fs::write(&sentinel, b"PRESERVE_ME").unwrap();
    let mut breach_opts = heal_opts;
    breach_opts.drift = CoreDriftThresholds {
        max_kl: 0.0,
        max_ppl_rel: 0.0,
        max_router_tv: 0.0,
        min_router_jaccard: 1.0,
        max_router_js: None,
    };
    let rb = compact_extents(&mut m_cpu, &core_p, &tok_cpu, &[ext_hi_a, ext_hi_b], &sentinel, &breach_opts).unwrap();
    assert_eq!(rb.receipt.exit_code, EXIT_ROLLED_BACK);
    assert_eq!(rb.receipt.status, "rolled_back");
    assert!(rb.receipt.rolled_back);
    assert!(!rb.receipt.breached_guards.is_empty());
    assert!(rb.output_sha256.is_none());
    assert!(
        rb.rollback_stderr
            .as_deref()
            .is_some_and(|s| s.starts_with("extent: ROLLED BACK compact (exit 30): breached [")),
        "unexpected rollback stderr: {:?}",
        rb.rollback_stderr
    );
    assert_eq!(fs::read(&sentinel).unwrap(), b"PRESERVE_ME", "exit-30 rollback must leave existing output untouched");
}

#[test]
fn compact_fail_closed_matrix_pinned_strings_and_symlink_hygiene() {
    let tmp = TmpPath::dir("extent_s2b", "fail_closed");
    let core_p = tmp.join("core.gguf");
    write_synth_lfm2_gguf(&core_p, GgmlType::BF16, 2);
    let core_fp = core_fingerprint_sha256(&core_p).unwrap();

    let ext_bf16 = tmp.join("e_bf16.extent.gguf");
    let ext_q8 = tmp.join("e_q8.extent.gguf");
    let ext_bf16_b = tmp.join("e_bf16_b.extent.gguf");
    write_synth_extent(&ext_bf16, "e_bf16", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 1, "d1", -1.0);
    write_synth_extent(&ext_q8, "e_q8", "lfm2moe", &core_fp, &[2], 2, GgmlType::Q8_0, 2, "d2", -1.0);
    write_synth_extent(&ext_bf16_b, "e_bf16_b", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 3, "d3", -1.0);

    let scores = BTreeMap::from([(2u32, CompactLayerStats { token_passes: 4, fire: vec![1; 4], wsum: vec![1.0, 2.0, 3.0, 4.0] })]);
    let base_opts = ExtentCompactOptions {
        extent_id: "cmp".into(),
        keep_experts: 2,
        precomputed_scores: Some(scores),
        ..ExtentCompactOptions::default()
    };

    // 1. Mismatched GgmlType under --no-heal -> exact pinned string.
    let e_mix = compact_extents_no_heal_raw(&core_p, &[ext_bf16.clone(), ext_q8], &tmp.join("mix.gguf"), &base_opts).unwrap_err();
    assert!(
        e_mix.to_string().contains("extent compact: --no-heal needs matching GgmlType (BF16 vs Q8_0 at blk.2.gate)"),
        "unexpected mismatch err: {e_mix}"
    );

    // 2. Total virtual experts > MAX_EXPERTS (4096) -> exact pinned string.
    let core_big = tmp.join("core_4094.gguf");
    write_header_only_core_gguf(&core_big, "lfm2moe", 4094, 1);
    let big_fp = core_fingerprint_sha256(&core_big).unwrap();
    let big_a = tmp.join("big_a.extent.gguf");
    let big_b = tmp.join("big_b.extent.gguf");
    write_synth_extent(&big_a, "big_a", "lfm2moe", &big_fp, &[2], 2, GgmlType::BF16, 10, "ba", 0.0);
    write_synth_extent(&big_b, "big_b", "lfm2moe", &big_fp, &[2], 2, GgmlType::BF16, 11, "bb", 0.0);
    let e_max = compact_extents_no_heal_raw(&core_big, &[big_a, big_b], &tmp.join("max.gguf"), &base_opts).unwrap_err();
    assert!(
        e_max.to_string().contains("extent compact: total virtual experts 4098 > MAX_EXPERTS (4096)"),
        "unexpected MAX_EXPERTS err: {e_max}"
    );

    // 3. Group-routed n_group > 1 divisibility -> exact pinned string.
    let core_grp = tmp.join("core_grp.gguf");
    write_header_only_core_gguf(&core_grp, "deepseek2", 8, 2);
    let grp_fp = core_fingerprint_sha256(&core_grp).unwrap();
    let grp_a = tmp.join("grp_a.extent.gguf");
    let grp_b = tmp.join("grp_b.extent.gguf");
    write_synth_extent(&grp_a, "grp_a", "deepseek2", &grp_fp, &[2], 2, GgmlType::BF16, 20, "ga", 0.0);
    write_synth_extent(&grp_b, "grp_b", "deepseek2", &grp_fp, &[2], 2, GgmlType::BF16, 21, "gb", 0.0);
    let mut grp_opts = base_opts.clone();
    grp_opts.keep_experts = 3;
    let e_grp = compact_extents_no_heal_raw(&core_grp, &[grp_a, grp_b], &tmp.join("grp.gguf"), &grp_opts).unwrap_err();
    assert!(
        e_grp.to_string().contains("extent: REFUSED: added experts 3 not divisible by v3_routing n_group=2 at layer 2"),
        "unexpected n_group err: {e_grp}"
    );

    // 4. NVFP4 quant policy refusal -> exact pinned string.
    let e_nv = SealQuantPolicy::parse("nvfp4").unwrap_err();
    assert!(e_nv.to_string().contains("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)"));

    // 5. Fingerprint mismatch, duplicate ID, M >= E_old, M == 0, output clobber, symlink output/input.
    let wrong_fp = tmp.join("wrong_fp.extent.gguf");
    write_synth_extent(&wrong_fp, "wrong_fp", "lfm2moe", &"0".repeat(64), &[2], 2, GgmlType::BF16, 5, "w", 0.0);
    assert!(compact_extents_no_heal_raw(&core_p, &[wrong_fp], &tmp.join("wf.gguf"), &base_opts).unwrap_err().to_string().contains("extent: REFUSED: core fingerprint mismatch"));

    assert!(compact_extents_no_heal_raw(&core_p, &[ext_bf16.clone(), ext_bf16.clone()], &tmp.join("dup.gguf"), &base_opts).unwrap_err().to_string().contains("extent: REFUSED: duplicate extent.id"));

    let mut bad_m = base_opts.clone();
    bad_m.keep_experts = 4;
    assert!(compact_extents_no_heal_raw(&core_p, &[ext_bf16.clone(), ext_bf16_b.clone()], &tmp.join("bm.gguf"), &bad_m).is_err());

    assert!(compact_extents_no_heal_raw(&core_p, &[ext_bf16.clone(), ext_bf16_b.clone()], &ext_bf16, &base_opts).is_err());

    let sym_out = tmp.join("sym_out.extent.gguf");
    symlink(&ext_bf16, &sym_out).unwrap();
    assert!(compact_extents_no_heal_raw(&core_p, &[ext_bf16.clone(), ext_bf16_b], &sym_out, &base_opts).unwrap_err().to_string().contains("extent: REFUSED: unsafe path or symlink at"));
}

#[test]
fn compact_cli_subprocess_exits_receipts_and_fail_closed_flags() {
    let bin = env!("CARGO_BIN_EXE_rustymetal");
    let tmp = TmpPath::dir("extent_s2b", "cli");
    let core_p = tmp.join("core.gguf");
    write_synth_lfm2_gguf(&core_p, GgmlType::BF16, 2);
    let core_fp = core_fingerprint_sha256(&core_p).unwrap();

    let ext_a = tmp.join("ca.extent.gguf");
    let ext_b = tmp.join("cb.extent.gguf");
    let ext_q8 = tmp.join("cq8.extent.gguf");
    write_synth_extent(&ext_a, "cli_a", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 71, "cd1", 5.0);
    write_synth_extent(&ext_b, "cli_b", "lfm2moe", &core_fp, &[2], 2, GgmlType::BF16, 73, "cd2", 5.0);
    write_synth_extent(&ext_q8, "cli_q8", "lfm2moe", &core_fp, &[2], 2, GgmlType::Q8_0, 79, "cd3", 5.0);

    let scores_p = tmp.join("scores.json");
    let scores = BTreeMap::from([(2u32, CompactLayerStats { token_passes: 4, fire: vec![1, 1, 1, 1], wsum: vec![0.5, 4.0, 3.0, 0.1] })]);
    fs::write(&scores_p, encode_compact_scores_json(&scores).unwrap()).unwrap();

    // 1. `--help` -> exit 0.
    let help = Command::new(bin).args(["extent", "compact", "--help"]).output().unwrap();
    assert_eq!(help.status.code(), Some(0));

    // 2. `--fast` -> exit 2, empty stdout.
    let fast = Command::new(bin)
        .args(["extent", "compact", "--fast", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--keep-experts", "1", "--output", tmp.join("f.gguf").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(fast.status.code(), Some(2));
    assert!(fast.stdout.is_empty());
    assert!(String::from_utf8_lossy(&fast.stderr).contains("extent compact requires ExecMode::Exact (T2)"));

    // 3. `--heal` + `--no-heal` & heal-only flag under `--no-heal` -> exit 2, empty stdout.
    let both = Command::new(bin)
        .args(["extent", "compact", "--heal", "--no-heal", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--keep-experts", "1", "--output", tmp.join("b.gguf").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(both.status.code(), Some(2));
    assert!(both.stdout.is_empty());

    let orphan_lr = Command::new(bin)
        .args(["extent", "compact", "--no-heal", "--lr=1e-4", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--keep-experts", "1", "--output", tmp.join("o.gguf").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(orphan_lr.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&orphan_lr.stderr).contains("requires --heal"));

    // 4. Mismatched GgmlType under `--no-heal` -> exit 2, empty stdout, exact pinned string.
    let mix = Command::new(bin)
        .args(["extent", "compact", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--extent", ext_q8.to_str().unwrap(), "--scores", scores_p.to_str().unwrap(), "--keep-experts", "2", "--output", tmp.join("m.gguf").to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(mix.status.code(), Some(2));
    assert!(mix.stdout.is_empty());
    assert!(String::from_utf8_lossy(&mix.stderr).contains("extent compact: --no-heal needs matching GgmlType (BF16 vs Q8_0 at blk.2.gate)"));

    // 5. Valid `--no-heal --scores --trace-peak-mem` -> exit 0, 1-line JSON receipt on stdout, `peak_metal=0 B` on stderr.
    let out_ok = tmp.join("ok.extent.gguf");
    let ok = Command::new(bin)
        .args(["extent", "compact", "--no-heal", "--trace-peak-mem", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--extent", ext_b.to_str().unwrap(), "--scores", scores_p.to_str().unwrap(), "--keep-experts=2", "--output", out_ok.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(ok.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&ok.stderr));
    let stdout_s = String::from_utf8_lossy(&ok.stdout);
    let lines: Vec<&str> = stdout_s.lines().collect();
    assert_eq!(lines.len(), 1, "expected 1-line JSON receipt, got: {stdout_s:?}");
    let rec = json::parse(lines[0]).unwrap();
    assert_eq!(rec.get("schema").and_then(Json::as_str), Some(EXTENT_RECEIPT_SCHEMA));
    assert_eq!(rec.get("cmd").and_then(Json::as_str), Some("compact"));
    assert_eq!(rec.get("exit_code").and_then(Json::as_u64), Some(0));
    assert_eq!(rec.get("inputs_count").and_then(Json::as_u64), Some(2));
    assert_eq!(rec.get("experts_before").and_then(Json::as_u64), Some(4));
    assert_eq!(rec.get("experts_after").and_then(Json::as_u64), Some(2));
    assert_eq!(rec.get("rolled_back").and_then(Json::as_bool), Some(false));
    let ok_err = String::from_utf8_lossy(&ok.stderr);
    assert!(ok_err.contains("peak_metal_delta=0 B"), "stderr: {ok_err}");
    assert!(ok_err.contains("alloc_peak=0 B"), "stderr: {ok_err}");

    // 6. `--heal` breach -> exit 30 + 1-line JSON receipt on stdout + pinned rollback string on stderr.
    let out_rb = tmp.join("rb.extent.gguf");
    let rb = Command::new(bin)
        .args(["extent", "compact", "--heal", "--cpu", "--max-kl", "0.0", "--max-router-tv", "0.0", "-m", core_p.to_str().unwrap(), "--extent", ext_a.to_str().unwrap(), "--extent", ext_b.to_str().unwrap(), "--scores", scores_p.to_str().unwrap(), "--keep-experts", "2", "--output", out_rb.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(rb.status.code(), Some(30), "stderr: {}", String::from_utf8_lossy(&rb.stderr));
    assert!(!out_rb.exists(), "rolled-back compact must not create output file");
    let rb_out = String::from_utf8_lossy(&rb.stdout);
    let rb_rec = json::parse(rb_out.trim()).unwrap();
    assert_eq!(rb_rec.get("exit_code").and_then(Json::as_u64), Some(30));
    assert_eq!(rb_rec.get("rolled_back").and_then(Json::as_bool), Some(true));
    assert!(String::from_utf8_lossy(&rb.stderr).contains("extent: ROLLED BACK compact (exit 30): breached ["));

    // 7. Fail-closed CLI matrix: --calib + --no-heal --scores, --imatrix + --no-imatrix, heal-only flags,
    //    --quant nvfp4, compact drift prefix, and pre-load header/output refusal BEFORE load_model_exact.
    let calib_p = tmp.join("calib.txt");
    fs::write(&calib_p, "hello calibration line\n").unwrap();
    let run_cli = |extra: &[&str]| Command::new(bin).args(["extent", "compact"]).args(extra).output().unwrap();
    let (cs, eas, ebs, eqs, ss, cals, out_s) = (
        core_p.to_str().unwrap(), ext_a.to_str().unwrap(), ext_b.to_str().unwrap(), ext_q8.to_str().unwrap(),
        scores_p.to_str().unwrap(), calib_p.to_str().unwrap(), tmp.join("never2.gguf").to_str().unwrap().to_owned(),
    );
    let r_calib = run_cli(&["--no-heal", "--scores", ss, "--calib", cals, "-m", cs, "--extent", eas, "--extent", ebs, "--keep-experts", "2", "--output", &out_s]);
    assert_eq!(r_calib.status.code(), Some(2));
    assert!(r_calib.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_calib.stderr).contains("extent compact: --calib cannot be combined with --no-heal and --scores (scores are precomputed)"));

    let r_im = run_cli(&["--heal", "--imatrix", "--no-imatrix", "-m", cs, "--extent", eas, "--keep-experts", "1", "--output", &out_s]);
    assert_eq!(r_im.status.code(), Some(2));
    assert!(r_im.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_im.stderr).contains("extent compact: --imatrix and --no-imatrix cannot be combined"));

    for bad_pair in [["--imatrix", "--no-heal"], ["--quant=q8_0", "--no-heal"], ["--max-kl=0.05", "--no-heal"]] {
        let r = run_cli(&[bad_pair[0], bad_pair[1], "-m", cs, "--extent", eas, "--keep-experts", "1", "--output", &out_s]);
        assert_eq!(r.status.code(), Some(2), "stderr: {}", String::from_utf8_lossy(&r.stderr));
        assert!(r.stdout.is_empty());
        assert!(String::from_utf8_lossy(&r.stderr).contains("requires --heal"));
    }

    let r_nv = run_cli(&["--heal", "--quant", "nvfp4", "-m", cs, "--extent", eas, "--keep-experts", "1", "--output", &out_s]);
    assert_eq!(r_nv.status.code(), Some(1));
    assert!(r_nv.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_nv.stderr).contains("extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)"));

    let r_kl = run_cli(&["--heal", "--max-kl", "-1", "-m", cs, "--extent", eas, "--keep-experts", "1", "--output", &out_s]);
    assert_eq!(r_kl.status.code(), Some(2));
    assert!(r_kl.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_kl.stderr).contains("extent compact: --max-kl must be finite >= 0"));

    // Pre-load validation proof: header-only Core GGUF cannot be loaded by `load_model_exact`, so
    // live `--no-heal` (no `--scores`) and `--heal` MUST fail with exact header/output errors first.
    let hdr_core = tmp.join("hdr_only.gguf");
    write_header_only_core_gguf(&hdr_core, "lfm2moe", 4, 1);
    let h_sym = tmp.join("h_sym.extent.gguf");
    symlink(&ext_a, &h_sym).unwrap();
    let r_pre_sym = run_cli(&["-m", hdr_core.to_str().unwrap(), "--extent", eas, "--extent", ebs, "--keep-experts", "2", "--output", h_sym.to_str().unwrap()]);
    assert_eq!(r_pre_sym.status.code(), Some(1));
    assert!(r_pre_sym.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_pre_sym.stderr).contains("extent: REFUSED: unsafe path or symlink at"));

    let r_pre_mix = run_cli(&["-m", hdr_core.to_str().unwrap(), "--extent", eas, "--extent", eqs, "--keep-experts", "2", "--output", &out_s]);
    assert_eq!(r_pre_mix.status.code(), Some(2));
    assert!(r_pre_mix.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_pre_mix.stderr).contains("extent compact: --no-heal needs matching GgmlType (BF16 vs Q8_0 at blk.2.gate)"));

    let r_pre_heal = run_cli(&["--heal", "-m", hdr_core.to_str().unwrap(), "--extent", eas, "--extent", eqs, "--keep-experts", "2", "--output", &out_s]);
    assert_eq!(r_pre_heal.status.code(), Some(2));
    assert!(r_pre_heal.stdout.is_empty());
    assert!(String::from_utf8_lossy(&r_pre_heal.stderr).contains("extent compact: mixed-quant compaction unsupported"));
}

#[test]
fn compact_scores_reject_duplicate_numeric_layer_ids() {
    let tmp = TmpPath::dir("extent_s2b", "duplicate_scores");
    for key in ["02", "+2", "2"] {
        let json = format!(r#"{{"schema":"rustymetal.extent.reap/1","layers":{{"2":{{"token_passes":1,"fire":[1,1],"wsum":[5,1]}},"{key}":{{"token_passes":1,"fire":[1,1],"wsum":[1,5]}}}}}}"#);
        fs::write(tmp.join("scores.json"), json).unwrap();
        let (expected, exit_code) = if key == "2" { (format!("duplicate key {key:?}"), 1) } else { (format!("extent compact: duplicate layer 2 in scores JSON (key {key:?})"), 2) };
        assert!(matches!(parse_compact_scores_json(&tmp.join("scores.json")), Err(rustymetal::Error::Format(msg)) if msg == expected || (exit_code == 1 && msg.ends_with(&expected))), "key {key:?}");
        let result = Command::new(env!("CARGO_BIN_EXE_rustymetal")).current_dir(&tmp)
            .args(["extent", "compact", "--heal", "--cpu", "-m", "missing.gguf", "--extent", "missing.extent.gguf", "--scores", "scores.json", "--keep-experts", "1", "--output", "out.extent.gguf"]).output().unwrap();
        assert_eq!((result.status.code(), result.stdout.as_slice()), (Some(exit_code), &[][..]));
        assert!(String::from_utf8_lossy(&result.stderr).trim_end().ends_with(&expected), "key {key:?}, stderr: {}", String::from_utf8_lossy(&result.stderr));
    }
}
