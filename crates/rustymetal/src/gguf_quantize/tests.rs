use super::plan::{Category, category, layer_of, n_dims, use_more_bits};

#[test]
fn use_more_bits_matches_gguf_reference() {
    let got: Vec<usize> = (0..28).filter(|&i| use_more_bits(i, 28)).collect();
    assert_eq!(got, [0, 1, 2, 5, 8, 11, 14, 17, 20, 23, 24, 25, 26, 27]);
    assert_eq!((0..8).filter(|&i| use_more_bits(i, 8)).collect::<Vec<_>>(), [0, 3, 6, 7]);
}

#[test]
fn categories_and_layers() {
    assert_eq!(category("blk.3.attn_q.weight"), Category::AttnQ);
    assert_eq!(category("blk.3.attn_k.weight"), Category::AttnK);
    assert_eq!(category("blk.3.attn_v.weight"), Category::AttnV);
    assert_eq!(category("blk.3.ffn_down.weight"), Category::FfnDown);
    assert_eq!(category("blk.3.ffn_gate.weight"), Category::Other);
    assert_eq!(category("output.weight"), Category::Output);
    assert_eq!(category("token_embd.weight"), Category::TokenEmbd);
    assert_eq!(layer_of("blk.12.attn_q.weight"), 12);
    assert_eq!(layer_of("output_norm.weight"), -1);
    assert_eq!(n_dims(&[1024, 1]), 1);
    assert_eq!(n_dims(&[1024, 3, 1]), 2);
}

#[test]
fn deepseek41_plan_exclusions_and_attn_output_a_category() {
    use super::{QuantSource, QuantType, plan};
    use crate::gguf::{GgmlType, TensorInfo, Value};
    use crate::{Error, Result};
    use std::path::PathBuf;

    struct MemSource {
        md: Vec<(String, Value)>,
        tensors: Vec<TensorInfo>,
    }
    impl QuantSource for MemSource {
        fn metadata(&self) -> &[(String, Value)] {
            &self.md
        }
        fn tensors(&self) -> &[TensorInfo] {
            &self.tensors
        }
        fn tensor_bytes(&self, _i: usize) -> Result<Vec<u8>> {
            Ok(Vec::new())
        }
        fn input_files(&self) -> Vec<PathBuf> {
            Vec::new()
        }
    }

    assert_eq!(category("blk.0.attn_output_a.weight"), Category::AttnOut);
    assert_eq!(category("blk.0.attn_output_b.weight"), Category::Other);

    let ti = |name: &str, ty: GgmlType, dims: &[usize]| TensorInfo {
        name: name.into(),
        ty,
        dims: dims.to_vec(),
        offset: 0,
        nbytes: 0,
    };
    let excluded_names = [
        "blk.1.engram_gate.weight",
        "blk.14.engram_kv_b.weight",
        "blk.1.engram_hc_scale.weight",
        "blk.2.indexer_compressor_ape.weight",
        "blk.0.indexer.q_proj.weight",
        "blk.0.indexer.k_proj.weight",
        "blk.0.hc_attn_fn.weight",
        "blk.0.hc_attn_base.weight",
        "blk.0.hc_attn_scale.weight",
        "blk.0.hc_ffn_fn.weight",
        "blk.0.hc_ffn_base.weight",
        "blk.0.hc_ffn_scale.weight",
        "output_hc_fn.weight",
        "output_hc_base.weight",
        "output_hc_scale.weight",
    ];
    let mut tensors: Vec<TensorInfo> = excluded_names
        .iter()
        .enumerate()
        .map(|(i, n)| ti(n, if i % 2 == 0 { GgmlType::F32 } else { GgmlType::BF16 }, &[256, 4]))
        .collect();
    let q_base = tensors.len();
    tensors.extend([
        ti("blk.0.attn_output_a.weight", GgmlType::BF16, &[512, 128, 8]),
        ti("blk.0.attn_output_b.weight", GgmlType::BF16, &[256, 512, 8]),
        ti("blk.1.engram_kv.weight", GgmlType::BF16, &[256, 256]),
        ti("blk.0.indexer_compressor_kv.weight", GgmlType::BF16, &[256, 256]),
        ti("blk.0.hc_attn_down.weight", GgmlType::BF16, &[256, 64]),
        ti("blk.0.hc_attn_up.weight", GgmlType::BF16, &[256, 256]),
    ]);

    // Under K-mix (`Q3KM` on a K_MIX_ARCHS entry), `attn_output_a.weight` maps to `AttnOut`
    // (`Q4_K`), `attn_output_b.weight` maps to `Other` (`Q3_K`), and every excluded tensor
    // preserves its input float `GgmlType`.
    let llama_src = MemSource {
        md: vec![
            ("general.architecture".into(), Value::String("llama".into())),
            ("llama.block_count".into(), Value::U32(16)),
            ("llama.attention.head_count".into(), Value::U32(8)),
        ],
        tensors: tensors.clone(),
    };
    let planned = plan(&llama_src, QuantType::Q3KM).unwrap();
    for (i, orig) in tensors[..q_base].iter().enumerate() {
        assert_eq!(planned[i], orig.ty, "{} must be excluded from quantisation", orig.name);
    }
    assert_eq!(planned[q_base], GgmlType::Q4_K, "attn_output_a.weight -> AttnOut -> Q4_K");
    assert_eq!(planned[q_base + 1], GgmlType::Q3_K, "attn_output_b.weight -> Other -> Q3_K");
    for i in (q_base + 2)..tensors.len() {
        assert_eq!(planned[i], GgmlType::Q3_K, "{} must remain quantisable", tensors[i].name);
    }

    // `deepseek41` stays OUT of `K_MIX_ARCHS`: K-mix refuses `deepseek41`, while pure quant succeeds.
    let ds_src = MemSource {
        md: vec![
            ("general.architecture".into(), Value::String("deepseek41".into())),
            ("deepseek41.block_count".into(), Value::U32(40)),
        ],
        tensors: tensors.clone(),
    };
    match plan(&ds_src, QuantType::Q4KM) {
        Err(Error::Unsupported(msg)) => {
            assert!(msg.contains("not \"deepseek41\""), "unexpected K-mix refusal: {msg}");
        }
        other => panic!("expected Unsupported for deepseek41 K-mix, got {other:?}"),
    }
    let pure = plan(&ds_src, QuantType::Q8_0).unwrap();
    for (i, orig) in tensors[..q_base].iter().enumerate() {
        assert_eq!(pure[i], orig.ty, "{} must stay unquantised on deepseek41", orig.name);
    }
    for i in q_base..tensors.len() {
        assert_eq!(pure[i], GgmlType::Q8_0, "{} must quantise under pure Q8_0", tensors[i].name);
    }
}
