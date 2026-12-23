//! Unit tests of `gguf`: GGML type table, HF name mapping, and shard prefetch ranges.

use super::prefetch::{is_ple_tensor_name, prefetch_shard_ranges};
use super::*;

#[test]
fn type_table_is_complete() {
    for (ty, id, block, size) in GGML_TYPES {
        assert_eq!(GgmlType::from_id(id), Some(ty));
        assert_eq!((ty.id(), ty.block_size(), ty.type_size()), (id, block, size));
    }
    let ids: std::collections::HashSet<u32> = GGML_TYPES.iter().map(|t| t.1).collect();
    assert_eq!(ids.len(), GGML_TYPES.len());
    assert_eq!(GgmlType::from_id(43), Some(GgmlType::F8_E4M3));
    assert_eq!(
        (GgmlType::F8_E4M3.block_size(), GgmlType::F8_E4M3.type_size(), GgmlType::F8_E4M3.dtype()),
        (1, 1, None)
    );
    assert_eq!(crate::GgufFormat::from_ggml_type(GgmlType::F8_E4M3.id()), None, "F8_E4M3 stays PLE-only");
    assert!(!SUPPORTED_QUANT.contains("F8_E4M3"), "SUPPORTED_QUANT must not advertise F8_E4M3 for matmuls");
    assert_eq!(GgmlType::from_id(4), None, "retired id");
}

#[test]
fn names_map() {
    assert_eq!(hf_name("blk.3.attn_q.bias", 4).as_deref(), Some("model.layers.3.self_attn.q_proj.bias"));
    assert_eq!(hf_name("token_embd.weight", 1).as_deref(), Some("model.embed_tokens.weight"));
    assert_eq!(hf_name("blk.4.attn_q.weight", 4), None, "layer out of range");
    assert_eq!(hf_name("blk.01.attn_q.weight", 4), None, "non-canonical layer number");
    assert_eq!(hf_name("blk.0.attn_q.scales", 4), None);
    assert_eq!(hf_name("rope_freqs.weight", 4), None);
}

#[test]
fn prefetch_shard_ranges_excludes_all_ple_tensors() {
    assert!(is_ple_tensor_name("per_layer_token_embd.weight"));
    assert!(is_ple_tensor_name("per_layer_token_embd.scale"));
    assert!(is_ple_tensor_name("per_layer_token_embd.layer14.weight"));
    assert!(!is_ple_tensor_name("token_embd.weight"));
    assert!(!is_ple_tensor_name("per_layer_model_proj.weight"));

    // A shard whose data section begins 4096 bytes into a 100_000-byte read-only view.
    let raw = 4096usize;
    let map_len = 100_000usize;

    // No PLE tensor (a non-PLE shard, or a model without one): hint the whole data range.
    assert_eq!(prefetch_shard_ranges(raw, map_len, &[]), vec![(raw, map_len - raw)]);

    // PLE tensor in the middle of the data section: only the non-empty prefix and suffix.
    let (t_off, t_bytes) = (20_000usize, 30_000usize);
    let (abs_start, abs_end) = (raw + t_off, raw + t_off + t_bytes);
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[(abs_start, abs_end)]),
        vec![(raw, t_off), (abs_end, map_len - abs_end)]
    );

    // Multiple `per_layer_token_embd.*` tensors on one shard (e.g. `.weight` and `.scale`,
    // out of order, separated by another tensor): carves out every PLE range and hints only
    // the non-PLE gaps.
    let scale_range = (80_000usize, 80_032usize);
    let weight_range = (abs_start, abs_end);
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[scale_range, weight_range]),
        vec![
            (raw, t_off),
            (abs_end, scale_range.0 - abs_end),
            (scale_range.1, map_len - scale_range.1),
        ]
    );

    // Adjacent / overlapping `per_layer_token_embd.*` spans merge cleanly with no zero-length hint.
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[(abs_end, abs_end + 64), (abs_start, abs_end)]),
        vec![(raw, t_off), (abs_end + 64, map_len - (abs_end + 64))]
    );

    // PLE tensor flush with the start of the data section: the empty prefix is skipped.
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[(raw, raw + t_bytes)]),
        vec![(raw + t_bytes, map_len - (raw + t_bytes))]
    );

    // PLE tensor flush with the end of the view: the empty suffix is skipped.
    let abs_start = 50_000usize;
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[(abs_start, map_len)]),
        vec![(raw, abs_start - raw)]
    );

    // PLE tensor covering the whole data section (dedicated Engram shard): nothing to hint.
    assert_eq!(
        prefetch_shard_ranges(raw, map_len, &[(raw, map_len)]),
        Vec::<(usize, usize)>::new()
    );

    // A view whose data section is empty hints nothing even without a PLE tensor.
    assert_eq!(prefetch_shard_ranges(map_len, map_len, &[]), Vec::<(usize, usize)>::new());
}

#[test]
fn mapped_weight_and_gguf_weight_reject_overflowing_shapes() -> Result<()> {
    use crate::gguf_write::{GgufWriter, TensorSpec};
    let tmp = crate::tmp_path::TmpPath::dir("rmx_gguf_shape_overflow", "test");
    let path = tmp.join("overflow.gguf");
    let specs = vec![
        TensorSpec { name: "q4k.weight".into(), ty: GgmlType::Q4_K, dims: vec![256, 1] },
        TensorSpec { name: "nv.weight".into(), ty: GgmlType::NVFP4, dims: vec![64, 1] },
    ];
    let file = std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?;
    let mut w = GgufWriter::new(file, &[], specs)?;
    w.write_tensor(&[0u8; 144])?;
    w.write_tensor(&[0u8; 36])?;
    w.finish()?;

    let g = Gguf::open(&path, Device::Cpu)?;
    let bad_shape = [1usize << 40, 1usize << 40, 0];
    match g.mapped_weight("q4k.weight", 0, 144, crate::GgufFormat::Q4K, &bad_shape) {
        Err(Error::Format(m)) => assert!(m.contains("overflow"), "mapped_weight: {m}"),
        other => panic!("expected Error::Format overflow from mapped_weight, got {:?}", other.err()),
    }
    match g.gguf_weight("nv.weight", crate::GgufFormat::NVFP4, &bad_shape) {
        Err(Error::Format(m)) => assert!(m.contains("overflow"), "gguf_weight: {m}"),
        other => panic!("expected Error::Format overflow from gguf_weight, got {:?}", other.err()),
    }
    Ok(())
}
