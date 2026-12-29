#![allow(clippy::unwrap_used)]

use super::{Device, GgmlType, Gguf, SynthGemma4Opts, TmpPath, write_synth_gemma4_with_weight_type};

/// Repacked Gemma 4 weights release their file pages. Verbatim Q8_0 weights retain them.
#[test]
fn gemma4_load_releases_only_repacked_quantised_file_pages() {
    let tmp = TmpPath::dir("rustymetal_gemma4", "release");
    for ty in [GgmlType::Q4_0, GgmlType::Q8_0] {
        let path = tmp.join(format!("g4_{ty:?}.gguf"));
        write_synth_gemma4_with_weight_type(&path, &SynthGemma4Opts::default(), ty);
        for dev in [Device::Cpu, Device::Gpu] {
            let g = Gguf::open(&path, dev).unwrap();
            assert_eq!(g.released_bytes(), 0);
            let m = g.load_model().unwrap();
            let quantised: usize = g.tensors().iter().filter(|t| t.ty == ty).map(|t| t.nbytes).sum();
            assert!(quantised > 0);
            let expected = if ty == GgmlType::Q4_0 { quantised } else { 0 };
            assert_eq!(g.released_bytes(), expected, "{dev:?} {ty:?}");
            if ty == GgmlType::Q8_0 {
                assert!(m.weight_bytes_split().1 > 0, "{dev:?}: Q8_0 weights stay mapped");
            }
        }
    }
}
