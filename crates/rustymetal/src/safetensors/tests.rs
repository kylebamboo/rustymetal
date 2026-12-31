use super::*;

fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut f = (header.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(header.as_bytes());
    f.extend_from_slice(data);
    f
}

#[test]
fn not_mapped_warning_names_the_file_and_says_copied() {
    assert_eq!(
        not_mapped_warning(Path::new("/models/x.safetensors")),
        "warning: /models/x.safetensors: safetensors weights are not mapped (unpadded header, no window fit, or --no-mmap); copied into anonymous memory instead of viewed zero-copy"
    );
}

#[test]
fn header_validation() {
    let ok = file(r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"b":{"dtype":"I64","shape":[],"data_offsets":[8,16]}}"#, &[0; 16]);
    let (start, t, m) = parse_header(&ok, ok.len()).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!((start, t.len(), m), (ok.len() - 16, 2, vec![("format".to_string(), "pt".to_string())]));
    let bad = [
        (r#"{"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}"#, "data_offsets span 8"),
        (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}"#, "outside the data section of 8 bytes"),
        (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[8,0]}}"#, "outside the data section of 8 bytes"),
        (r#"{"a":{"dtype":"Q4","shape":[2],"data_offsets":[0,8]}}"#, "unknown dtype \"Q4\""),
        (r#"{"a":{"dtype":"F32","shape":[2.0],"data_offsets":[0,8]}}"#, "shape entries must be non-negative integers"),
        (r#"{"a":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}"#, "shape entries must be non-negative integers"),
        (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0,8],"x":1}}"#, "unknown field \"x\""),
        (r#"{"a":{"dtype":"F32","shape":[2],"data_offsets":[0]}}"#, "data_offsets must have two entries"),
        (r#"{"a":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}}"#, "overlap"),
        (r#"{"__metadata__":{"k":1}}"#, "__metadata__.k is not a string"),
        (r#"[]"#, "header does not start with `{`"),
        (r#"{"a":{"dtype":"F32","shape":[18446744073709551615,2],"data_offsets":[0,8]}}"#, "size overflows"),
    ];
    for (h, want_err) in bad {
        let f = file(h, &[0; 8]);
        let err = parse_header(&f, f.len()).expect_err(&format!("accepted {h}"));
        assert!(err.contains(want_err), "header {h}: got {err:?}, expected substring {want_err:?}");
    }
    let mut long = file("{}", &[]);
    long[..8].copy_from_slice(&1000u64.to_le_bytes());
    let err_long = parse_header(&long, long.len()).expect_err("header past EOF");
    assert!(err_long.contains("header extends past the end of the file"), "got {err_long:?}");
    let err_short = parse_header(&[1, 2, 3], 3).expect_err("short file");
    assert!(err_short.contains("file shorter than the 8-byte header length"), "got {err_short:?}");
    // trailing spaces (padding) in the header are fine
    let padded = file("{}      ", &[]);
    assert!(parse_header(&padded, padded.len()).is_ok());
}

#[test]
fn data_offsets_wire_key_matches_safetensors_and_patched_export() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::finetune::export::{
        PatchOpts, PatchSource, PatchTensor, read_patched_source_tensor_dtype,
        save_patched_safetensors_with_metadata,
    };

    assert_eq!(keys::DATA_OFFSETS, "data_offsets");
    let src = crate::tmp_path::TmpPath::dir("rmx_data_offsets", "src");
    let shard = src.join("model.safetensors");
    let header = r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let padded = format!("{header:width$}", width = header.len().next_multiple_of(8));
    let zero = 0.0f32.to_le_bytes();
    let expected = file(&padded, &zero);
    let (_, tensors, _) = parse_header(&expected, expected.len())?;
    assert_eq!((tensors[0].begin, tensors[0].end), (0, 4));

    let array = Array::from_slice(&[0.0], &[1], Device::Cpu)?;
    save(&shard, &[("a", &array)], &[])?;
    assert_eq!(std::fs::read(&shard)?, expected);
    assert_eq!(encode_raw_safetensors(&[("a", "F32", &[1], &zero)], &[])?, expected);
    let rewritten = src.join("rewritten.safetensors");
    rewrite_file_streaming(&shard, &rewritten, &HashMap::new())?;
    assert_eq!(std::fs::read(&rewritten)?, expected);
    assert_eq!(read_patched_source_tensor_dtype(&src, "a")?.as_deref(), Some("F32"));

    let out = crate::tmp_path::TmpPath::new("rmx_data_offsets", "patched");
    let replacement = Array::from_slice(&[1.0], &[1], Device::Cpu)?;
    replacement.eval()?;
    save_patched_safetensors_with_metadata(
        &src,
        &out,
        &[PatchTensor { name: "a".into(), source: PatchSource::Whole(replacement) }],
        &PatchOpts::default(),
        &[("format", "pt")],
    )?;
    let header = r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let padded = format!("{header:width$}", width = header.len().next_multiple_of(8));
    let patched = std::fs::read(out.join("model.safetensors"))?;
    assert_eq!(patched, file(&padded, &1.0f32.to_le_bytes()));
    assert_eq!(read_patched_source_tensor_dtype(&out, "a")?.as_deref(), Some("F32"));

    let missing = file(r#"{"a":{"dtype":"F32","shape":[1]}}"#, &zero);
    assert_eq!(parse_header(&missing, missing.len()), Err("a: missing data_offsets".into()));
    std::fs::write(&shard, missing)?;
    assert_eq!(
        read_patched_source_tensor_dtype(&src, "a"),
        Err(Error::Format(format!("{}: a: missing data_offsets", shard.display())))
    );
    Ok(())
}

#[test]
fn multimodal_open_excluding_skips_vision_pages_and_no_mmap_reads_while_default_open_preserves_them() {
    use crate::alloc::fault::GPU_COUNTERS as SERIAL;
    use crate::filemap::{map_weight_files, set_map_weight_files};
    use kernels::metal::PAGE_SIZE;

    struct MapFilesGuard(bool);
    impl Drop for MapFilesGuard {
        fn drop(&mut self) {
            set_map_weight_files(self.0);
        }
    }

    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let p = crate::tmp_path::TmpPath::new("rmx_mm_barrier", "mm.safetensors");
    let n_text = PAGE_SIZE / 4; // 16 KiB of F32
    let n_vision = (3 * PAGE_SIZE) / 4; // 48 KiB (>= 2 * PAGE_SIZE) of F32
    let pre_vals: Vec<f32> = (0..n_text).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let vis_vals: Vec<f32> = (0..n_vision).map(|i| (i as f32) * -0.5 - 3.0).collect();
    let post_vals: Vec<f32> = (0..n_text).map(|i| (i as f32) * 0.125 + 7.0).collect();
    let a_pre = Array::from_slice(&pre_vals, &[n_text], Device::Cpu).unwrap();
    let a_vis = Array::from_slice(&vis_vals, &[n_vision], Device::Cpu).unwrap();
    let a_post = Array::from_slice(&post_vals, &[n_text], Device::Cpu).unwrap();
    save(
        &p,
        &[
            ("model.layers.0.pre.weight", &a_pre),
            ("vision_tower.weight", &a_vis),
            ("model.layers.0.post.weight", &a_post),
        ],
        &[],
    )
    .unwrap();

    // 1. Mmap mode (`open_excluding`): MTLBuffer windows exclude vision interior pages while
    //    text tensors remain shared views and load bit-identically.
    {
        let _g = MapFilesGuard(map_weight_files());
        set_map_weight_files(true);
        let st = SafeTensors::open_excluding(&p, Device::Gpu, is_skipped_multimodal_safetensor).unwrap();
        assert!(st.is_mapped());
        assert!(st.is_shared("model.layers.0.pre.weight"));
        assert!(st.is_shared("model.layers.0.post.weight"));
        assert!(!st.is_shared("vision_tower.weight"));
        let vis = st.info("vision_tower.weight").unwrap();
        let hole_lo = (st.data_start + vis.begin).div_ceil(PAGE_SIZE) * PAGE_SIZE;
        let hole_hi = ((st.data_start + vis.end) / PAGE_SIZE) * PAGE_SIZE;
        assert!(hole_hi > hole_lo, "expected >= 1 interior vision page");
        let wins = st.image.window_ranges();
        assert_eq!(wins.len(), 2, "vision barrier must split windows: {wins:?}");
        assert!(
            wins.iter().all(|&(off, len)| off + len <= hole_lo || off >= hole_hi),
            "MTLBuffer window overlapped vision interior pages [{hole_lo}, {hole_hi}): {wins:?}"
        );
        assert_eq!(st.get("model.layers.0.pre.weight").unwrap().to_bits().unwrap(), a_pre.to_bits().unwrap());
        assert_eq!(st.get("model.layers.0.post.weight").unwrap().to_bits().unwrap(), a_post.to_bits().unwrap());
        assert!(matches!(st.raw_bytes("vision_tower.weight"), Err(Error::Unsupported(_))));
        assert!(matches!(st.get("vision_tower.weight"), Err(Error::Unsupported(_))));
    }

    // 2. `--no-mmap` mode (`open_excluding`): vision bytes are left unread (`barriers_owned`
    //    is empty), text tensors load bit-identically, and reading skipped tensors fails closed.
    {
        let _g = MapFilesGuard(map_weight_files());
        set_map_weight_files(false);
        let st = SafeTensors::open_excluding(&p, Device::Cpu, is_skipped_multimodal_safetensor).unwrap();
        assert!(!st.is_mapped());
        assert_eq!(st.image.barriers_owned_len(), 0, "Skip barriers must not allocate barriers_owned");
        assert_eq!(st.get("model.layers.0.pre.weight").unwrap().to_bits().unwrap(), a_pre.to_bits().unwrap());
        assert_eq!(st.get("model.layers.0.post.weight").unwrap().to_bits().unwrap(), a_post.to_bits().unwrap());
        assert!(matches!(st.raw_bytes("vision_tower.weight"), Err(Error::Unsupported(_))));
        assert!(matches!(st.get("vision_tower.weight"), Err(Error::Unsupported(_))));
    }

    // 3. Default public `SafeTensors::open` still reads `vision_tower.weight` intact (protecting `hf_to_gguf`).
    {
        let _g = MapFilesGuard(map_weight_files());
        set_map_weight_files(true);
        let st = SafeTensors::open(&p, Device::Cpu).unwrap();
        assert_eq!(st.get("vision_tower.weight").unwrap().to_bits().unwrap(), a_vis.to_bits().unwrap());
    }

    // 4. `Weights::open_dir` skips 100%-multimodal indexed shards and refuses skipped mixed-shard
    //    tensors, while `Weights::open_dir_all` (used by finetune checkpoint export passthrough)
    //    preserves both 100%-multimodal shards and mixed-shard multimodal raw bytes bit-identically
    //    under both mmap and `--no-mmap`.
    let dir = crate::tmp_path::TmpPath::new("rmx_mm_weights_dir", "dir");
    std::fs::create_dir_all(&dir).unwrap();
    let mixed_shard = dir.join("model-00001-of-00002.safetensors");
    let mm_only_shard = dir.join("model-00002-of-00002.safetensors");
    let proj_vals: Vec<f32> = (0..4).map(|i| (i as f32) * 0.75 + 2.0).collect(); // 16 B (sub-page)
    let a_proj = Array::from_slice(&proj_vals, &[4], Device::Cpu).unwrap();
    let audio_vals: Vec<f32> = (0..n_text).map(|i| (i as f32) * -0.25 - 1.0).collect();
    let a_audio = Array::from_slice(&audio_vals, &[n_text], Device::Cpu).unwrap();
    save(
        &mixed_shard,
        &[
            ("model.layers.0.pre.weight", &a_pre),
            ("multi_modal_projector.bias", &a_proj),
            ("vision_tower.weight", &a_vis),
        ],
        &[],
    )
    .unwrap();
    save(&mm_only_shard, &[("audio_tower.weight", &a_audio)], &[]).unwrap();
    let idx = r#"{
        "weight_map": {
            "model.layers.0.pre.weight": "model-00001-of-00002.safetensors",
            "multi_modal_projector.bias": "model-00001-of-00002.safetensors",
            "vision_tower.weight": "model-00001-of-00002.safetensors",
            "audio_tower.weight": "model-00002-of-00002.safetensors"
        }
    }"#;
    std::fs::write(dir.join("model.safetensors.index.json"), idx).unwrap();

    let want_vis_bytes: Vec<u8> = a_vis.to_bits().unwrap().iter().flat_map(|b| b.to_le_bytes()).collect();
    let want_proj_bytes: Vec<u8> = a_proj.to_bits().unwrap().iter().flat_map(|b| b.to_le_bytes()).collect();
    let want_audio_bytes: Vec<u8> = a_audio.to_bits().unwrap().iter().flat_map(|b| b.to_le_bytes()).collect();

    for use_mmap in [true, false] {
        let _g = MapFilesGuard(map_weight_files());
        set_map_weight_files(use_mmap);

        let w = crate::nn::Weights::open_dir(&dir, Device::Cpu).unwrap();
        assert!(w.contains("model.layers.0.pre.weight"));
        assert!(!w.contains("audio_tower.weight"), "100%-multimodal shard must not be opened");
        assert_eq!(w.get("model.layers.0.pre.weight").unwrap().to_bits().unwrap(), a_pre.to_bits().unwrap());
        assert!(matches!(w.raw_file_bytes("vision_tower.weight"), Err(Error::Unsupported(_))));
        assert!(matches!(w.get("vision_tower.weight"), Err(Error::Unsupported(_))));
        assert!(matches!(w.raw_file_bytes("multi_modal_projector.bias"), Err(Error::Unsupported(_))));
        assert!(matches!(w.get("multi_modal_projector.bias"), Err(Error::Unsupported(_))));

        let w_all = crate::nn::Weights::open_dir_all(&dir, Device::Cpu).unwrap();
        assert!(w_all.contains("model.layers.0.pre.weight"));
        assert!(w_all.contains("multi_modal_projector.bias"));
        assert!(w_all.contains("vision_tower.weight"));
        assert!(w_all.contains("audio_tower.weight"));
        assert_eq!(w_all.raw_file_bytes("audio_tower.weight").unwrap(), want_audio_bytes);
        assert_eq!(w_all.raw_file_bytes("vision_tower.weight").unwrap(), want_vis_bytes);
        assert_eq!(w_all.raw_file_bytes("multi_modal_projector.bias").unwrap(), want_proj_bytes);
        assert_eq!(w_all.get("audio_tower.weight").unwrap().to_bits().unwrap(), a_audio.to_bits().unwrap());
        assert_eq!(w_all.get("vision_tower.weight").unwrap().to_bits().unwrap(), a_vis.to_bits().unwrap());
        assert_eq!(w_all.get("multi_modal_projector.bias").unwrap().to_bits().unwrap(), a_proj.to_bits().unwrap());
    }
}
