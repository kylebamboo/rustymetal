#![allow(clippy::unwrap_used)]

use super::{
    Device, GgmlType, Gguf, SynthGemma4Opts, TmpPath, write_synth_gemma4_with_weight_type,
};

/// Repacked Gemma 4 weights release their file pages. Verbatim Q4_0 and Q8_0 weights retain them.
#[test]
fn gemma4_load_releases_only_repacked_quantised_file_pages() {
    let tmp = TmpPath::dir("rustymetal_gemma4", "release");
    for ty in [GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q8_0] {
        let path = tmp.join(format!("g4_{ty:?}.gguf"));
        write_synth_gemma4_with_weight_type(&path, &SynthGemma4Opts::default(), ty);
        for dev in [Device::Cpu, Device::Gpu] {
            let g = Gguf::open(&path, dev).unwrap();
            assert_eq!(g.released_bytes(), 0);
            let m = g.load_model().unwrap();
            let quantised: usize = g
                .tensors()
                .iter()
                .filter(|t| t.ty == ty)
                .map(|t| t.nbytes)
                .sum();
            assert!(quantised > 0);
            let expected = if ty == GgmlType::Q4_1 { quantised } else { 0 };
            assert_eq!(g.released_bytes(), expected, "{dev:?} {ty:?}");
            if expected == 0 {
                assert!(
                    m.weight_bytes_split().1 > 0,
                    "{dev:?}: {ty:?} weights stay mapped"
                );
            }
        }
    }
}

#[test]
fn gemma4_q4_0_odd_fused_gate_up_copies_both_halves() {
    use super::write_synth_gemma4_with_expert_shape;
    use rustymetal::moe::Experts;
    use rustymetal::{Array, GgufFormat, GgufWeight};

    let tmp = TmpPath::dir("rustymetal_gemma4", "q40_gate_up");
    for (e, i) in [(1, 3), (3, 3), (3, 4)] {
        let path = tmp.join(format!("g4_e{e}_i{i}.gguf"));
        write_synth_gemma4_with_expert_shape(
            &path,
            &SynthGemma4Opts::default(),
            GgmlType::Q4_0,
            (e, 1, i),
        );
        let g = Gguf::open(&path, Device::Cpu).unwrap();
        let m = g.load_model().unwrap();
        let moe = m.gemma4.as_ref().unwrap().layers[0].moe.as_ref().unwrap();
        let name = "blk.0.ffn_gate_up_exps.weight";
        let bytes = g.raw_bytes(name).unwrap();
        let mut g_raw = Vec::new();
        let mut u_raw = Vec::new();
        for expert in bytes.chunks_exact(2 * i * 18) {
            let (gate, up) = expert.split_at(i * 18);
            g_raw.extend_from_slice(gate);
            u_raw.extend_from_slice(up);
        }
        let x = Array::from_slice(&[0.25f32; 64], &[1, 2, 32], Device::Cpu).unwrap();
        let idx = Array::from_indices(&[0, e as u32 - 1], &[1, 2], Device::Cpu).unwrap();
        for (actual, raw) in [(&moe.gate_exps, g_raw), (&moe.up_exps, u_raw)] {
            let Experts::Gguf { w } = actual else {
                panic!("expected Q4_0 experts")
            };
            let plane = w.distinct_planes()[0];
            assert_eq!(plane.is_mapped_weight(), i % 2 == 0, "E={e}, I={i}");
            assert_eq!(plane.shape()[0], if i % 2 == 0 { e * 2 * i } else { e * i });
            let reference =
                GgufWeight::from_blocks(&raw, GgufFormat::Q4_0, &[e, i, 32], Device::Cpu).unwrap();
            assert_eq!(
                x.try_gather_gguf_matmul(&idx, w)
                    .unwrap()
                    .to_bits()
                    .unwrap(),
                x.try_gather_gguf_matmul(&idx, &reference)
                    .unwrap()
                    .to_bits()
                    .unwrap(),
            );
        }
    }
}
