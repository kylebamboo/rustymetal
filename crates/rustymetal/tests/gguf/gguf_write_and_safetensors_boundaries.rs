//! GGUF directory and streaming checks plus Safetensors loader boundary cases.

use super::gguf_writer::{Md, T, TmpPath, build, put_str};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, MAX_DEPTH, MAX_DIMS, Value, parse_header};
use rustymetal::gguf_write::{
    GgufWriter, PleExportMode, TensorSpec, check_output, export_gguf_ple_split, header_bytes,
};
use rustymetal::safetensors::{MAX_HEADER_BYTES, SafeTensors, encode_raw_safetensors};
use rustymetal::{Device, Dtype, Error, Result};
use std::fs;
use std::os::unix::fs::{PermissionsExt, symlink};

fn spec(name: &str, ty: GgmlType, dims: &[usize]) -> TensorSpec {
    TensorSpec {
        name: name.into(),
        ty,
        dims: dims.to_vec(),
    }
}

fn invalid<T>(result: Result<T>, diagnostic: &str) {
    match result {
        Err(Error::InvalidArgument(msg)) => {
            assert!(msg.contains(diagnostic), "wanted {diagnostic:?}, got {msg}")
        }
        Err(error) => panic!("wanted invalid argument containing {diagnostic:?}, got {error}"),
        Ok(_) => panic!("wanted invalid argument containing {diagnostic:?}"),
    }
}

fn format_error<T>(result: Result<T>, diagnostic: &str) {
    match result {
        Err(Error::Format(msg)) => assert!(msg.contains(diagnostic), "wanted {diagnostic:?}, got {msg}"),
        Err(error) => panic!("wanted format error containing {diagnostic:?}, got {error}"),
        Ok(_) => panic!("wanted format error containing {diagnostic:?}"),
    }
}

#[test]
fn gguf_tensor_specs_check_rank_block_width_and_sizes_before_writing() -> Result<()> {
    for (tensor, diagnostic) in [
        (spec("rank-zero", GgmlType::F32, &[]), "0 dimensions"),
        (
            spec("rank-five", GgmlType::F32, &[1; MAX_DIMS + 1]),
            "5 dimensions",
        ),
        (spec("unaligned-row", GgmlType::Q8_0, &[31, 2]), "not a multiple"),
        (spec("cross-row", GgmlType::Q8_0, &[16, 2]), "not a multiple"),
        (
            spec("byte-overflow", GgmlType::F32, &[usize::MAX]),
            "size overflows",
        ),
        (
            spec("row-product-overflow", GgmlType::Q8_0, &[32, usize::MAX / 2, 3]),
            "size overflows",
        ),
    ] {
        invalid(tensor.nbytes(), diagnostic);
        let mut output = Vec::new();
        invalid(GgufWriter::new(&mut output, &[], vec![tensor]), diagnostic);
        assert!(output.is_empty());
    }
    let align = [("general.alignment".into(), Value::U32(32))];
    let near_max = spec("large", GgmlType::F32, &[usize::MAX / 4]);
    assert_eq!(near_max.nbytes()?, usize::MAX & !3);
    invalid(header_bytes(&align, &[near_max]), "data section size overflows");
    assert_eq!(spec("two-blocks", GgmlType::Q8_0, &[64, 2]).nbytes()?, 136);
    Ok(())
}

#[test]
fn empty_axes_round_trip_without_consuming_the_next_tensors_payload() -> Result<()> {
    let tensors = vec![
        spec("empty_inner", GgmlType::Q8_0, &[0, 2]),
        spec("empty_outer", GgmlType::F32, &[2, 0]),
        spec("next", GgmlType::F32, &[1]),
    ];
    let mut writer = GgufWriter::new(Vec::new(), &[], tensors)?;
    assert_eq!(writer.begin_tensor()?, 0);
    writer.write_tensor_chunk(&[])?;
    invalid(writer.write_tensor_chunk(&[0]), "exceeds expected 0");
    writer.end_tensor()?;
    writer.write_tensor(&[])?;
    writer.write_tensor(&(-0.0_f32).to_le_bytes())?;
    let file = writer.finish()?;
    let header = parse_header(&file)?;
    assert_eq!(header.tensors[0].dims, [0, 2]);
    assert_eq!(header.tensors[1].dims, [2, 0]);
    assert_eq!(
        header
            .tensors
            .iter()
            .map(|t| (t.nbytes, t.offset))
            .collect::<Vec<_>>(),
        [(0, 0), (0, 0), (4, 0)]
    );
    let path = TmpPath::new("gguf-write-boundaries", "empty.gguf");
    fs::write(&path, file).unwrap();
    let loaded = Gguf::open(&path, Device::Cpu)?;
    assert!(loaded.raw_bytes("empty_inner")?.is_empty());
    assert_eq!(loaded.array("next")?.to_bits()?, [(-0.0_f32).to_bits()]);
    Ok(())
}

#[test]
fn gguf_writer_and_reader_agree_on_duplicate_keys_names_and_alignment() -> Result<()> {
    let value = Value::String("qwen3".into());
    let duplicate = [
        ("general.architecture".into(), value.clone()),
        ("general.architecture".into(), value),
    ];
    invalid(header_bytes(&duplicate, &[]), "duplicate metadata key");
    format_error(
        parse_header(&build(&[("k", Md::U32(1)), ("k", Md::U32(2))], &[], 32)),
        "duplicate metadata key",
    );
    let tensor = spec("same", GgmlType::F32, &[1]);
    invalid(
        header_bytes(&[], &[tensor.clone(), tensor]),
        "duplicate tensor name",
    );
    let t = || T {
        name: "same".into(),
        ty: GgmlType::F32,
        dims: vec![1],
        data: vec![0; 4],
    };
    format_error(
        parse_header(&build(&[], &[t(), t()], 32)),
        "duplicate tensor name",
    );
    for (bad, raw_bad) in [
        (Value::U32(0), Md::U32(0)),
        (Value::U32(3), Md::U32(3)),
        (Value::U64(32), Md::U64(32)),
        (Value::String("32".into()), Md::Str("32".into())),
    ] {
        invalid(
            header_bytes(&[("general.alignment".into(), bad)], &[]),
            "u32 power of two",
        );
        format_error(
            parse_header(&build(&[("general.alignment", raw_bad)], &[], 32)),
            "u32 power of two",
        );
    }
    let md = [("general.alignment".into(), Value::U32(64))];
    let (header, layout) = header_bytes(
        &md,
        &[spec("a", GgmlType::F32, &[1]), spec("b", GgmlType::F16, &[3])],
    )?;
    assert_eq!(header.len() % 64, 0);
    assert_eq!(layout, [(0, 4), (64, 6)]);
    Ok(())
}

#[test]
fn gguf_nested_array_depth_limit_matches_reader() -> Result<()> {
    let nesting = |depth| {
        (1..depth).fold(ArrayValue::String(vec!["東京".into()]), |a, _| {
            ArrayValue::Array(vec![a])
        })
    };
    let metadata = [("nested".into(), Value::Array(nesting(MAX_DEPTH)))];
    let (file, layout) = header_bytes(&metadata, &[])?;
    assert!(layout.is_empty());
    assert_eq!(parse_header(&file)?.metadata, metadata);
    invalid(
        header_bytes(&[("nested".into(), Value::Array(nesting(MAX_DEPTH + 1)))], &[]),
        "arrays nested deeper",
    );

    let nested = (1..=MAX_DEPTH).fold(Md::Arr(8, vec![Md::Str("leaf".into())]), |prev, _| {
        Md::Arr(9, vec![prev])
    });
    format_error(
        parse_header(&build(&[("nested", nested)], &[], 32)),
        "arrays nested deeper",
    );
    Ok(())
}

#[test]
fn gguf_streaming_rejects_wrong_counts_and_preserves_the_current_tensor() -> Result<()> {
    let md = [("general.alignment".into(), Value::U32(64))];
    let tensors = vec![
        spec("first", GgmlType::F32, &[2]),
        spec("second", GgmlType::F16, &[2]),
    ];
    let inputs = [1.25_f32.to_le_bytes(), (-0.0_f32).to_le_bytes()];
    let halves = [0x3c00_u16.to_le_bytes(), 0x8000_u16.to_le_bytes()];
    let mut writer = GgufWriter::new(Vec::new(), &md, tensors.clone())?;
    invalid(writer.write_tensor_chunk(&inputs[0]), "without begin_tensor");
    invalid(writer.end_tensor(), "without begin_tensor");
    invalid(writer.write_tensor(&inputs[0]), "4 bytes, expected 8");
    assert_eq!(writer.next_tensor().unwrap().name, "first");
    assert_eq!(writer.begin_tensor()?, 8);
    writer.write_tensor_chunk(&inputs[0])?;
    invalid(writer.begin_tensor(), "previous chunked tensor was not ended");
    invalid(
        writer.write_tensor_slices(&[&inputs[1]]),
        "previous chunked tensor was not ended",
    );
    invalid(writer.write_tensor_chunk(&[0; 5]), "exceeds expected 8");
    writer.write_tensor_chunk(&inputs[1])?;
    writer.end_tensor()?;
    assert_eq!(writer.next_tensor().unwrap().name, "second");
    invalid(
        writer.write_tensor_slices(&[&halves[0], &[0; 3]]),
        "5 bytes, expected 4",
    );
    writer.write_tensor_slices(&[&[], &halves[0], &halves[1]])?;
    assert!(writer.next_tensor().is_none());
    invalid(writer.begin_tensor(), "every tensor is already written");
    let file = writer.finish()?;
    let header = parse_header(&file)?;
    assert_eq!(header.alignment, 64);
    let data = &file[header.data_start..];
    assert_eq!(&data[..8], inputs.concat());
    assert_eq!(&data[8..64], &[0; 56]);
    assert_eq!(&data[64..68], halves.concat());
    assert_eq!(&data[68..], &[0; 60]);

    let mut missing = GgufWriter::new(Vec::new(), &md, tensors.clone())?;
    missing.write_tensor_slices(&[&inputs[0], &inputs[1]])?;
    invalid(missing.finish(), "tensor \"second\" and 0 more not written");

    let mut unfinished = GgufWriter::new(Vec::new(), &md, tensors.clone())?;
    unfinished.begin_tensor()?;
    unfinished.write_tensor_chunk(&inputs[0])?;
    invalid(unfinished.finish(), "chunked tensor was not ended before finish");

    let mut short = GgufWriter::new(Vec::new(), &md, tensors)?;
    short.begin_tensor()?;
    short.write_tensor_chunk(&inputs[0])?;
    invalid(short.end_tensor(), "4 bytes written, expected 8");
    invalid(short.finish(), "tensor \"first\" and 1 more not written");
    Ok(())
}

#[test]
fn gguf_reader_refuses_unaligned_directory_offsets_and_short_tensor_data() -> Result<()> {
    let (mut raw, _) = header_bytes(&[], &[spec("weight", GgmlType::F32, &[1])])?;
    let mut prefix = Vec::new();
    put_str(&mut prefix, "weight");
    let offset_field = 24 + prefix.len() + 4 + 8 + 4;
    raw.extend(1.25_f32.to_le_bytes());
    assert_eq!(parse_header(&raw)?.tensors[0].offset, 0);
    format_error(parse_header(&raw[..raw.len() - 1]), "outside the data section");
    raw[offset_field..offset_field + 8].copy_from_slice(&1_u64.to_le_bytes());
    format_error(parse_header(&raw), "not a multiple of the alignment 32");
    Ok(())
}

#[test]
fn gguf_export_through_symlink_preserves_prior_output_on_refusal_then_replaces_target() -> Result<()> {
    let dir = TmpPath::dir("gguf-write-boundaries", "replace");
    let src = dir.join("src.gguf");
    let dst = dir.join("dest.gguf");
    let link = dir.join("link.gguf");
    let value = 3.0_f32.to_le_bytes();
    let mut writer = GgufWriter::new(Vec::new(), &[], vec![spec("weight", GgmlType::F32, &[1])])?;
    writer.write_tensor(&value)?;
    let original = writer.finish()?;
    fs::write(&src, &original).unwrap();
    fs::write(&dst, b"previous").unwrap();
    fs::set_permissions(&dst, fs::Permissions::from_mode(0o640)).unwrap();
    symlink("dest.gguf", &link).unwrap();
    assert_eq!(check_output(&link)?, dst.canonicalize().unwrap());
    assert_eq!(fs::read(&dst).unwrap(), b"previous");
    invalid(check_output(&dir), "is a directory");
    let missing_parent = dir.join("missing").join("dest.gguf");
    assert!(matches!(check_output(&missing_parent), Err(Error::Io(_))));

    let input = Gguf::open(&src, Device::Cpu)?;
    invalid(
        export_gguf_ple_split(&input, &link, PleExportMode::PleOnly),
        "no PLE table tensors",
    );
    invalid(
        export_gguf_ple_split(&input, &src, PleExportMode::All),
        "one of the input files",
    );
    assert_eq!(fs::read(&dst).unwrap(), b"previous");
    assert_eq!(fs::read(&src).unwrap(), original);
    assert_eq!(fs::read_dir(&*dir).unwrap().count(), 3);
    assert_eq!(export_gguf_ple_split(&input, &link, PleExportMode::All)?, 1);
    assert_eq!(fs::read_link(&link).unwrap(), std::path::Path::new("dest.gguf"));
    assert_eq!(fs::metadata(&dst).unwrap().permissions().mode() & 0o777, 0o640);
    assert_eq!(Gguf::open(&dst, Device::Cpu)?.raw_bytes("weight")?, value);
    assert_eq!(fs::read(&src).unwrap(), original);
    assert_eq!(fs::read_dir(&*dir).unwrap().count(), 3);
    Ok(())
}

fn safetensors_image(header: &str, payload: &[u8]) -> Vec<u8> {
    let mut file = (header.len() as u64).to_le_bytes().to_vec();
    file.extend(header.as_bytes());
    file.extend(payload);
    file
}

#[test]
fn safetensors_loader_refuses_incomplete_headers_and_invalid_tensor_directory_entries() -> Result<()> {
    let path = TmpPath::new("gguf-write-boundaries", "bad.safetensors");
    let payload = 1.5_f32.to_le_bytes();
    let valid = r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let image = safetensors_image(valid, &payload);
    for (cut, why) in [
        (7, "8-byte header length"),
        (image.len() - 5, "header extends"),
        (image.len() - 1, "outside the data section"),
    ] {
        fs::write(&path, &image[..cut]).unwrap();
        format_error(SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096), why);
    }
    fs::write(&path, ((MAX_HEADER_BYTES + 1) as u64).to_le_bytes()).unwrap();
    format_error(
        SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096),
        "header of",
    );
    for (raw, diagnostic) in [
        (r#"{"w":{"dtype":"F32""#, "header: JSON error"),
        (
            r#"{"__metadata__":{"format":1},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            "is not a string",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4],"extra":0}}"#,
            "unknown field",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"v":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            "overlap",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#,
            "duplicate key",
        ),
        (
            r#"{"w":{"dtype":"F4","shape":[1],"data_offsets":[0,4]}}"#,
            "unknown dtype",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[-1,4]}}"#,
            "non-negative integers",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[3,2]}}"#,
            "outside the data section",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,4]}}"#,
            "span 4",
        ),
        (
            r#"{"w":{"dtype":"F32","shape":[9223372036854775808,2],"data_offsets":[0,4]}}"#,
            "size overflows",
        ),
    ] {
        fs::write(&path, safetensors_image(raw, &payload)).unwrap();
        format_error(
            SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096),
            diagnostic,
        );
    }
    fs::write(&path, image).unwrap();
    let st = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096)?;
    assert_eq!(st.get("w")?.to_bits()?, [1.5_f32.to_bits()]);
    Ok(())
}

#[test]
fn safetensors_unpadded_headers_preserve_f32_bits_and_known_raw_only_dtypes() -> Result<()> {
    let dir = TmpPath::dir("gguf-write-boundaries", "safetensors-layouts");
    let header = r#"{"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
    assert_ne!((8 + header.len()) % 8, 0);
    let expected = [0x8000_0000_u32, 0x7fc0_1234];
    let payload: Vec<_> = expected.into_iter().flat_map(u32::to_le_bytes).collect();
    let path = dir.join("unpadded.safetensors");
    fs::write(&path, safetensors_image(header, &payload)).unwrap();
    let st = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096)?;
    assert!(!st.is_mapped());
    let w = st.get("w")?;
    assert_eq!(w.dtype(), Dtype::F32);
    assert_eq!(w.shape(), [2]);
    assert_eq!(w.to_bits()?, expected);
    assert_eq!(st.raw_bytes("w")?, payload);

    let path = dir.join("raw-types.safetensors");
    let raw = 1_u64.to_le_bytes();
    let bytes = encode_raw_safetensors(
        &[("count", "U64", &[1], &raw), ("weight", "F32", &[2], &payload)],
        &[],
    )?;
    fs::write(&path, bytes).unwrap();
    let st = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, 4096)?;
    assert_eq!(st.names().collect::<Vec<_>>(), ["count", "weight"]);
    assert_eq!(st.raw_bytes("count")?, raw);
    assert!(matches!(st.get("count"), Err(Error::Unsupported(msg)) if msg.contains("dtype U64")));
    assert_eq!(st.get("weight")?.to_bits()?, expected);
    Ok(())
}
