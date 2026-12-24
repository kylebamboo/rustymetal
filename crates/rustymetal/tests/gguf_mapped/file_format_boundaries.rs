use crate::gguf_writer::{self, Md, T};
use crate::tmp_path::TmpPath;
use kernels::metal::PAGE_SIZE;
use rustymetal::gguf::{GgmlType, Gguf, parse_header};
use rustymetal::nn::Weights;
use rustymetal::safetensors::SafeTensors;
use rustymetal::{Device, Error, Result};
use std::fs;
use std::path::Path;

fn safetensors_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let padded = header.len().next_multiple_of(8);
    let mut bytes = (padded as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.resize(8 + padded, b' ');
    bytes.extend_from_slice(data);
    bytes
}

fn assert_format<T>(result: Result<T>, expected: &str) {
    let err = result.err().expect("malformed file was accepted");
    assert!(
        matches!(&err, Error::Format(msg) if msg.contains(expected)),
        "expected {expected:?}, got {err:?}"
    );
}

#[test]
fn safetensors_rejects_malformed_headers_and_extents() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx_format_boundaries", "weight.safetensors");
    let data = [0; 8];
    let cases = [
        (r#"{"a":}"#, "JSON error"),
        (
            r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}"#,
            "overlap",
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[5,9]}}"#,
            "outside the data section",
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}}"#,
            "outside the data section",
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[1,4]}}"#,
            "data_offsets span 3",
        ),
        (
            r#"{"a":{"dtype":"F128","shape":[0],"data_offsets":[0,0]}}"#,
            "unknown dtype",
        ),
        (
            r#"{"a":{"dtype":"F32","shape":[4611686018427387904,2],"data_offsets":[0,0]}}"#,
            "size overflows",
        ),
    ];
    for (header, expected) in cases {
        fs::write(&path, safetensors_bytes(header, &data)).unwrap();
        assert_format(
            SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE),
            expected,
        );
    }

    for (bytes, expected) in [
        (vec![], "empty file"),
        (
            7u64.to_le_bytes()[..7].to_vec(),
            "shorter than the 8-byte header length",
        ),
        (
            1u64.to_le_bytes().to_vec(),
            "header extends past the end of the file",
        ),
    ] {
        fs::write(&path, bytes).unwrap();
        assert_format(
            SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE),
            expected,
        );
    }
}

#[test]
fn safetensors_page_windows_stop_at_logical_eof() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx_format_boundaries", "window.safetensors");
    let header = r#"{"left":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"right":{"dtype":"F32","shape":[1],"data_offsets":[8,12]}}"#;
    let mut padded = header.to_owned();
    // Place one whole F32 on either side of the page boundary.
    // The header must be 8-byte aligned for mmap, so leave one F32 of padding on the left.
    let data_start = PAGE_SIZE - 8;
    padded.push_str(&" ".repeat(data_start - 8 - padded.len()));
    let mut data = vec![0; 4];
    let left = 1.25_f32;
    let right = -2.5_f32;
    data.extend_from_slice(&left.to_le_bytes());
    data.extend_from_slice(&right.to_le_bytes());
    let bytes = safetensors_bytes(&padded, &data);
    assert_eq!(bytes.len(), PAGE_SIZE + 4);
    fs::write(&path, &bytes).unwrap();
    {
        let mapped = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE).unwrap();
        let copied =
            SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE - 1).unwrap();
        assert!(mapped.is_mapped());
        assert!(!copied.is_mapped());
        for (name, value) in [("left", left), ("right", right)] {
            assert!(mapped.is_shared(name), "{name} fits in one page");
            assert!(!copied.is_shared(name), "subpage cap for {name}");
            assert_eq!(
                mapped.get(name).unwrap().to_bits().unwrap(),
                [value.to_bits()]
            );
            assert_eq!(
                copied.get(name).unwrap().to_bits().unwrap(),
                [value.to_bits()]
            );
        }
    }

    // Page rounding must not make a truncated tensor readable.
    fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
    assert_format(
        SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE),
        "outside the data section",
    );
}

#[test]
fn safetensors_copies_unaligned_tensors_and_refuses_unsupported_arrays() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx_format_boundaries", "unaligned.safetensors");
    let header = r#"{"byte":{"dtype":"I8","shape":[1],"data_offsets":[0,1]},"float":{"dtype":"F32","shape":[1],"data_offsets":[1,5]}}"#;
    let value = -1.25_f32;
    let mut data = vec![0xfa];
    data.extend(value.to_le_bytes());
    fs::write(&path, safetensors_bytes(header, &data)).unwrap();
    let st = SafeTensors::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE).unwrap();
    assert!(st.is_mapped());
    assert!(!st.is_shared("float"));
    assert_eq!(
        st.get("float").unwrap().to_bits().unwrap(),
        [value.to_bits()]
    );
    assert_eq!(st.raw_bytes("byte").unwrap(), [0xfa]);
    let err = st
        .get("byte")
        .expect_err("I8 was exposed as a supported array");
    assert!(matches!(err, Error::Unsupported(msg) if msg.contains("I8")));
}

fn write_f32_shard(path: &Path, name: &str, value: f32) {
    let header = format!(r#"{{"{name}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#);
    fs::write(path, safetensors_bytes(&header, &value.to_le_bytes())).unwrap();
}

#[test]
fn safetensors_index_validates_shards_and_tensor_names() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("rmx_format_boundaries", "fixtures");
    let model = root.join("model");
    fs::create_dir(&model).unwrap();
    let index = model.join("model.safetensors.index.json");
    let first = model.join("part-1.safetensors");
    let second = model.join("part-2.safetensors");
    let valid = r#"{"weight_map":{"a":"part-1.safetensors","b":"part-2.safetensors"}}"#;
    write_f32_shard(&first, "a", 1.5);
    fs::write(&index, valid).unwrap();
    let err = Weights::open_dir(&model, Device::Cpu)
        .err()
        .expect("incomplete index was accepted");
    assert!(matches!(err, Error::InvalidArgument(msg) if msg.contains("no .safetensors files")));

    write_f32_shard(&second, "b", -2.0);
    {
        let weights = Weights::open_dir(&model, Device::Cpu).unwrap();
        assert_eq!(
            weights.get("a").unwrap().to_bits().unwrap(),
            [1.5_f32.to_bits()]
        );
        assert_eq!(
            weights.get("b").unwrap().to_bits().unwrap(),
            [(-2.0_f32).to_bits()]
        );
    }
    write_f32_shard(&second, "a", -2.0);
    assert_format(
        Weights::open_dir(&model, Device::Cpu),
        "appears in more than one file",
    );
    write_f32_shard(&second, "b", -2.0);

    fs::write(
        &index,
        r#"{"weight_map":{"a":"part-1.safetensors","a":"part-2.safetensors"}}"#,
    )
    .unwrap();
    assert_format(
        Weights::open_dir(&model, Device::Cpu),
        r#"duplicate key "a""#,
    );

    write_f32_shard(&root.join("outside.safetensors"), "b", 9.0);
    fs::write(
        &index,
        r#"{"weight_map":{"a":"part-1.safetensors","b":"../outside.safetensors"}}"#,
    )
    .unwrap();
    assert_format(
        Weights::open_dir(&model, Device::Cpu),
        "forbidden path traversal",
    );

    fs::remove_file(&second).unwrap();
    fs::write(&index, valid).unwrap();
    write_f32_shard(&model.join("model.safetensors"), "b", 4.0);
    let weights = Weights::open_dir(&model, Device::Cpu).unwrap();
    assert!(
        !weights.contains("a"),
        "stale index must not mix a partial shard set into the fallback"
    );
    assert_eq!(
        weights.get("b").unwrap().to_bits().unwrap(),
        [4.0_f32.to_bits()]
    );
}

fn gguf_tensor(name: &str, dims: &[u64], value: f32) -> T {
    T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: dims.to_vec(),
        data: value.to_le_bytes().to_vec(),
    }
}

#[test]
fn gguf_rejects_byte_and_element_overflows_and_truncation() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = TmpPath::new("rmx_format_boundaries", "bad.gguf");
    let mut metadata = gguf_writer::build(&[("description", Md::Str("fixture".into()))], &[], 32);
    metadata.pop();
    let valid = gguf_writer::build(&[], &[gguf_tensor("w", &[1], 3.0)], 32);
    let tensor_info = &valid[..53]; // Cut halfway through the descriptor's 8-byte offset.
    let cases = [
        (
            gguf_writer::build(&[], &[gguf_tensor("w", &[u64::MAX], 3.0)], 32),
            "out of range",
        ),
        (
            gguf_writer::build(&[], &[gguf_tensor("w", &[1 << 32, 1 << 32], 3.0)], 32),
            "size overflows",
        ),
        (
            gguf_writer::build(&[], &[gguf_tensor("w", &[1 << 62], 3.0)], 32),
            "size overflows",
        ),
        (metadata, "value of \"description\""),
        (tensor_info.to_vec(), "tensor \"w\": needs 8 bytes"),
        (
            valid[..valid.len() - 1].to_vec(),
            "outside the data section",
        ),
    ];
    for (bytes, expected) in cases {
        assert_format(parse_header(&bytes), expected);
        fs::write(&path, bytes).unwrap();
        assert_format(
            Gguf::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE),
            expected,
        );
    }
    fs::write(&path, valid).unwrap();
    let gguf = Gguf::open_with_buffer_limit(&path, Device::Cpu, PAGE_SIZE).unwrap();
    assert_eq!(gguf.raw_bytes("w").unwrap(), 3.0_f32.to_le_bytes());
}

#[test]
fn gguf_split_counts_must_agree_before_payload_is_available() {
    let _guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let first = TmpPath::new("rmx_format_boundaries", "model-00001-of-00002.gguf");
    let second = first.with_file_name("model-00002-of-00002.gguf");
    let open = |path: &Path| Gguf::open_with_buffer_limit(path, Device::Cpu, PAGE_SIZE);
    for (index, count, expected) in [
        (Md::U64(0), Md::U64(0), "split.count must be positive"),
        (Md::U64(2), Md::U64(2), "split.no 2 >= split.count 2"),
        (Md::U64(u64::MAX), Md::U64(2), ">= split.count 2"),
        (
            Md::I64(-1),
            Md::U64(2),
            "split.no must be a non-negative integer",
        ),
        (
            Md::U64(0),
            Md::Str("2".into()),
            "split.count must be a non-negative integer",
        ),
    ] {
        fs::write(
            &first,
            gguf_writer::build(&[("split.no", index), ("split.count", count)], &[], 32),
        )
        .unwrap();
        assert_format(open(&first), expected);
    }

    let write_shard = |path: &Path, no, count, total, name, value| {
        let metadata = [
            ("split.no", Md::U64(no)),
            ("split.count", Md::U64(count)),
            ("split.tensors.count", Md::U64(total)),
        ];
        fs::write(
            path,
            gguf_writer::build(&metadata, &[gguf_tensor(name, &[1], value)], 32),
        )
        .unwrap();
    };
    write_shard(&first, 0, 2, 2, "left", 1.0);
    let err = open(&first)
        .err()
        .expect("missing GGUF sibling was accepted");
    assert!(matches!(err, Error::Io(msg) if msg.contains("missing GGUF split shard 2 of 2")));
    for (no, count, total, name, expected) in [
        (0, 2, 2, "right", "split.no 0 (expected 1)"),
        (1, 3, 2, "right", "split.count 3 (expected 2)"),
        (1, 2, 3, "right", "split.tensors.count 3 (expected 2)"),
        (1, 2, 2, "left", "duplicate tensor"),
    ] {
        write_shard(&second, no, count, total, name, 2.0);
        assert_format(open(&first), expected);
    }
    write_shard(&second, 1, 2, 2, "right", 2.0);
    let gguf = open(&first).unwrap();
    assert_eq!(gguf.shard_count(), 2);
    assert_eq!(gguf.raw_bytes("left").unwrap(), 1.0_f32.to_le_bytes());
    assert_eq!(gguf.raw_bytes("right").unwrap(), 2.0_f32.to_le_bytes());
}
