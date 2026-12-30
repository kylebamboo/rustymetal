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

#[test]
fn q1_0_loader_maps_aligned_blocks_and_copies_a_misaligned_tensor() -> Result<()> {
    use crate::GgufFormat;
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let tmp = crate::tmp_path::TmpPath::dir("rmx_gguf_q1_0", "test");
    let path = tmp.join("weight.gguf");
    let names = ["aligned", "copy_me"];
    let specs = names.iter().map(|name| TensorSpec {
        name: (*name).into(), ty: GgmlType::Q1_0, dims: vec![128, 1],
    }).collect();
    let file = std::fs::File::create(&path).map_err(|e| Error::Io(e.to_string()))?;
    let mut writer = GgufWriter::new(file, &[("general.alignment".into(), Value::U32(2))], specs)?;
    let mut raw = [0xa5; 18];
    raw[..2].copy_from_slice(&0x3c00u16.to_le_bytes());
    for _ in names {
        writer.write_tensor(&raw)?;
    }
    writer.finish()?;

    for device in [Device::Cpu, Device::Gpu] {
        let gg = Gguf::open(&path, device)?;
        assert!(gg.is_mapped());
        let want: Vec<_> = raw.as_chunks::<2>().0.iter().map(|&b| u32::from(u16::from_le_bytes(b))).collect();
        for (name, mapped) in names.into_iter().zip([true, false]) {
            let w = gg.gguf_weight(name, GgufFormat::Q1_0, &[1, 128])?;
            let (qs, meta) = w.planes();
            assert_eq!(qs.is_mapped_weight(), mapped, "{name}");
            assert_eq!(qs.ptr_id(), meta.ptr_id());
            assert_eq!(qs.to_bits()?, want);
            let exact: Vec<_> = (0..128).map(|k| {
                let set = ((0xa5 >> (k % 8)) & 1) == 1;
                (if set { 1.0f32 } else { -1.0f32 }).to_bits()
            }).collect();
            assert_eq!(w.try_dequantize(Dtype::F32)?.to_bits()?, exact);
        }
    }
    Ok(())
}

#[test]
fn q1_0_transpose_preserves_width_and_binding_errors() -> Result<()> {
    use crate::array::Prim;
    use crate::GgufFormat;

    let fmt = GgufFormat::Q1_0;
    for device in [Device::Cpu, Device::Gpu] {
        let g = Array::from_slice(&[1.0], &[1, 1], device)?;
        let bad = Array::from_bits16(&[0; 8], &[1, 8], Dtype::F16, device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &bad, &bad), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: Q1_0 qs [1, 8] is not a whole number of blocks per row"));
        let qs = Array::from_bits16(&[0; 9], &[1, 9], Dtype::F16, device)?;
        let meta = Array::from_bits16(&[0; 9], &[1, 9], Dtype::F16, device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &qs, &meta), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: interleaved Q1_0 binds one array as qs and meta, got qs [1, 9] and meta [1, 9]"));

        let malformed = Array::op(Prim::GgufMatmulT(fmt), Dtype::F32, vec![1, 128], device, vec![g, bad.clone(), bad])?;
        assert!(matches!(malformed.to_bits(), Err(Error::Internal(m)) if m == "Q1_0: qs row width 8"));
    }
    Ok(())
}

#[test]
fn q5_k_transpose_preserves_width_and_binding_errors() -> Result<()> {
    use crate::array::Prim;
    use crate::GgufFormat;

    let fmt = GgufFormat::Q5K;
    for device in [Device::Cpu, Device::Gpu] {
        let g = Array::from_slice(&[1.0], &[1, 1], device)?;
        let bad = Array::from_indices(&[0u32; 43], &[1, 43], device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &bad, &bad), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: Q5K qs [1, 43] is not a whole number of blocks per row"));
        let qs = Array::from_indices(&[0u32; 44], &[1, 44], device)?;
        let meta = Array::from_indices(&[0u32; 44], &[1, 44], device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &qs, &meta), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: interleaved Q5K binds one array as qs and meta, got qs [1, 44] and meta [1, 44]"));

        let malformed = Array::op(Prim::GgufMatmulT(fmt), Dtype::F32, vec![1, 256], device, vec![g, bad.clone(), bad])?;
        assert!(matches!(malformed.to_bits(), Err(Error::Internal(m)) if m == "Q5K: qs row width 43"));
    }
    Ok(())
}

#[test]
fn q8_0_transpose_preserves_width_and_binding_errors() -> Result<()> {
    use crate::array::Prim;
    use crate::GgufFormat;

    let fmt = GgufFormat::Q8_0;
    for device in [Device::Cpu, Device::Gpu] {
        let g = Array::from_slice(&[1.0], &[1, 1], device)?;
        let bad = Array::from_bits16(&[0; 16], &[1, 16], Dtype::F16, device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &bad, &bad), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: Q8_0 qs [1, 16] is not a whole number of blocks per row"));
        let qs = Array::from_bits16(&[0; 17], &[1, 17], Dtype::F16, device)?;
        let meta = Array::from_bits16(&[0; 17], &[1, 17], Dtype::F16, device)?;
        assert!(matches!(g.try_gguf_matmul_t(fmt, &qs, &meta), Err(Error::InvalidArgument(m))
            if m == "gguf_matmul_t: interleaved Q8_0 binds one array as qs and meta, got qs [1, 17] and meta [1, 17]"));

        let malformed = Array::op(Prim::GgufMatmulT(fmt), Dtype::F32, vec![1, 32], device, vec![g, bad.clone(), bad])?;
        assert!(matches!(malformed.to_bits(), Err(Error::Internal(m)) if m == "Q8_0: qs row width 16"));
    }
    Ok(())
}

#[test]
fn q2k_q3k_width_and_single_binding_refusals() -> Result<()> {
    use crate::GgufFormat;
    use crate::array::Prim;

    for device in [Device::Cpu, Device::Gpu] {
        for (fmt, label, bad_width, width) in [
            (GgufFormat::Q2K, "Q2K", 16, 21),
            (GgufFormat::Q3K, "Q3K", 54, 55),
        ] {
            let carrier = |w| {
                if fmt == GgufFormat::Q3K {
                    Array::from_bits16(&vec![0; w], &[1, w], Dtype::F16, device)
                } else {
                    Array::from_indices(&vec![0; w], &[1, w], device)
                }
            };
            let g = Array::from_slice(&[1.0], &[1, 1], device)?;
            let bad = carrier(bad_width)?;
            let qs = carrier(width)?;
            let meta = carrier(width)?;
            let bad_shape = format!("gguf_matmul_t: {label} qs [1, {bad_width}] is not a whole number of blocks per row");
            let bad_bind = format!("gguf_matmul_t: interleaved {label} binds one array as qs and meta, got qs [1, {width}] and meta [1, {width}]");
            let bad_internal = format!("{label}: qs row width {bad_width}");
            assert!(matches!(g.try_gguf_matmul_t(fmt, &bad, &bad), Err(Error::InvalidArgument(m)) if m == bad_shape));
            assert!(matches!(g.try_gguf_matmul_t(fmt, &qs, &meta), Err(Error::InvalidArgument(m)) if m == bad_bind));
            let malformed = Array::op(Prim::GgufMatmulT(fmt), Dtype::F32, vec![1, 256], device, vec![g, bad.clone(), bad])?;
            assert!(matches!(malformed.to_bits(), Err(Error::Internal(m)) if m == bad_internal));
        }
    }
    Ok(())
}

#[test]
fn q2k_q3k_loader_maps_or_copies_verbatim() -> Result<()> {
    use crate::{GgufFormat, GgufWeight};
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let tmp = crate::tmp_path::TmpPath::dir("rmx_gguf_q2k_q3k", "test");
    for (fmt, ty, fmt_name, data_align) in [
        (GgufFormat::Q2K, GgmlType::Q2_K, "q2_k", 16),
        (GgufFormat::Q3K, GgmlType::Q3_K, "q3_k", 8),
    ] {
        let path = tmp.join(fmt_name);
        let names = ["first", "second"];
        let specs: Vec<_> = names.iter().map(|&name| TensorSpec { name: name.into(), ty, dims: vec![256, 1] }).collect();
        let mut block: Vec<_> = (0..fmt.block_bytes()).map(|i| (i * 53 + 11) as u8).collect();
        let scales = if fmt == GgufFormat::Q2K { &[80usize, 82][..] } else { &[108usize][..] };
        for &offset in scales {
            block[offset..offset + 2].copy_from_slice(&0x3400u16.to_le_bytes());
        }
        // FileImage needs an 8-byte-aligned data section for mmap windows. Q2_K also needs a
        // 16-byte tensor base. Keep the natural 84/110-byte stride to misalign the second tensor.
        let write = |pad| -> Result<Vec<u8>> {
            let md = [("general.alignment".into(), Value::U32(2)), ("general.name".into(), Value::String("x".repeat(pad)))];
            let mut w = GgufWriter::new(Vec::new(), &md, specs.clone())?;
            for _ in names {
                w.write_tensor(&block)?;
            }
            w.finish()
        };
        let first = write(0)?;
        let start = parse_header(&first)?.data_start;
        let bytes = write((data_align - start % data_align) % data_align)?;
        assert_eq!(parse_header(&bytes)?.data_start % data_align, 0);
        std::fs::write(&path, bytes).map_err(|e| Error::Io(e.to_string()))?;

        for dev in [Device::Cpu, Device::Gpu] {
            let g = Gguf::open(&path, dev)?;
            // A one-byte limit cannot hold even one mapping page on any host.
            let window_miss = Gguf::open_with_buffer_limit(&path, dev, 1)?;
            let want = GgufWeight::from_blocks(&block, fmt, &[1, 256], dev)?;
            let x = Array::from_slice(&[0.25; 256], &[1, 256], dev)?;
            for (loader, name, mapped) in [(&g, "first", true), (&g, "second", false), (&window_miss, "first", false)] {
                let got = loader.gguf_weight(name, fmt, &[1, 256])?;
                let (qs, meta) = got.planes();
                assert_eq!(qs.is_mapped_weight(), mapped, "{fmt:?} {dev:?} {name}");
                assert_eq!(qs.ptr_id(), meta.ptr_id());
                assert_eq!(qs.to_bits()?, want.planes().0.to_bits()?);
                assert_eq!(got.try_dequantize(Dtype::F32)?.to_bits()?, want.try_dequantize(Dtype::F32)?.to_bits()?);
                assert_eq!(x.try_gguf_matmul(&got)?.to_bits()?, x.try_gguf_matmul(&want)?.to_bits()?);
            }
            let bad_k = format!("{fmt_name}: K = 255 must be a positive multiple of 256");
            assert!(matches!(g.gguf_weight("first", fmt, &[1, 255]), Err(Error::Format(m))
                if m == format!("GGUF tensor \"first\": {bad_k}")));
            assert!(matches!(GgufWeight::from_blocks(&[], fmt, &[1, 255], dev), Err(Error::InvalidArgument(m)) if m == bad_k));
            assert!(matches!(GgufWeight::from_blocks(&[], fmt, &[1, 0], dev), Err(Error::InvalidArgument(m))
                if m == format!("{fmt_name}: K = 0 must be a positive multiple of 256")));
            assert!(matches!(GgufWeight::from_blocks(&block[1..], fmt, &[1, 256], dev), Err(Error::InvalidArgument(m))
                if m == format!("{fmt_name}: {} bytes for [1, 256], expected {}", block.len() - 1, block.len())));
        }
    }
    Ok(())
}

#[test]
fn q3k_fused_gate_up_odd_half_uses_owned_verbatim() -> Result<()> {
    use crate::GgufFormat;
    use crate::gguf_write::{GgufWriter, TensorSpec};

    let tmp = crate::tmp_path::TmpPath::dir("rmx_gguf_q3k_gate_up", "test");
    let path = tmp.join("experts.gguf");
    let dims = [("odd", 1), ("even", 2)];
    let specs = dims.iter().map(|&(name, half)| TensorSpec {
        name: name.into(), ty: GgmlType::Q3_K, dims: vec![256, 2 * half, 2],
    }).collect();
    let mut writer = GgufWriter::new(Vec::new(), &[], specs)?;
    for (_, half) in dims {
        writer.write_tensor(&vec![0xa5; 440 * half])?;
    }
    std::fs::write(&path, writer.finish()?).map_err(|e| Error::Io(e.to_string()))?;
    let g = Gguf::open(&path, Device::Gpu)?;
    let fmt = GgufFormat::Q3K;
    for (name, half) in dims {
        let t = g.info(name).ok_or_else(|| Error::Internal(format!("missing {name} tensor")))?;
        let shape = [2, 2 * half, 256];
        let whole = g.gguf_weight(name, fmt, &shape)?;
        assert!(whole.planes().0.is_mapped_weight());
        let mapped = g.mapped_gate_up_weight(t, fmt, 2, half, 256)?;
        assert_eq!(mapped.is_some(), half == 2);
        let weight = match mapped {
            Some(w) => w,
            None => crate::GgufWeight::from_blocks(&g.raw_bytes(name)?, fmt, &shape, Device::Gpu)?,
        };
        let parts = weight.try_split_expert_rows(&[half, half])?;
        for part in parts {
            assert_eq!(part.try_planes()?.0.to_bits()?, vec![0xa5a5; 2 * half * 55]);
        }
    }
    Ok(())
}
