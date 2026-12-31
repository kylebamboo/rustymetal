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

#[test]
fn safetensors_streaming_sharded_safety() {
    const ENV: &str = "RUSTYMETAL_ST_ISOLATED";
    if std::env::var_os(ENV).is_none() {
        let exe = std::env::current_exe().expect("current_exe");
        let out = std::process::Command::new(exe)
            .env(ENV, "1")
            .args([
                "--exact",
                "safetensors::tests::safetensors_streaming_sharded_safety",
                "--nocapture",
            ])
            .output()
            .expect("spawn isolated safetensors test");
        let stderr = String::from_utf8_lossy(&out.stderr);
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success(),
            "isolated safetensors test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
        );
        assert!(
            stderr.contains("warn: safetensors write: found leftover partial file(s) in \""),
            "expected verbatim leftover partial warning on stderr, got:\n{stderr}"
        );
        assert!(
            stderr.contains(".model.safetensors.tmp.99999.0"),
            "expected leftover partial filename in stderr, got:\n{stderr}"
        );
    } else {
        run_safetensors_streaming_sharded_safety_child();
    }
}

fn run_safetensors_streaming_sharded_safety_child() {

    assert!(!crate::context_initialized(), "cold child must not have GPU context initialized");
    let m0 = crate::weight_file_mappings_created();

    let make_bytes = |len: usize, seed: u8| -> Vec<u8> {
        (0..len).map(|i| seed.wrapping_add((i.wrapping_mul(31) ^ (i >> 7)) as u8)).collect()
    };

    // 1. 3-shard roundtrip with multi-dtype (BF16, F16, F32, U8, I64, zero-len [0, 4]).
    let dir3 = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "roundtrip3");
    let specs3 = vec![
        RawTensorSpec { name: "z.bf16".into(), dtype: "BF16".into(), shape: vec![512, 600] }, // 614,400 B
        RawTensorSpec { name: "a.f16".into(), dtype: "F16".into(), shape: vec![512, 500] },   // 512,000 B (forces shard 2)
        RawTensorSpec { name: "m.f32".into(), dtype: "F32".into(), shape: vec![256, 600] },   // 614,400 B (forces shard 3)
        RawTensorSpec { name: "u.u8".into(), dtype: "U8".into(), shape: vec![1024] },
        RawTensorSpec { name: "i.i64".into(), dtype: "I64".into(), shape: vec![32] },
        RawTensorSpec { name: "e.empty".into(), dtype: "BF16".into(), shape: vec![0, 4] },
    ];
    let payloads3: Vec<Vec<u8>> = specs3
        .iter()
        .enumerate()
        .map(|(i, s)| make_bytes(s.nbytes().unwrap() as usize, (i as u8 + 1) * 17))
        .collect();
    let mut w3 = ShardedSafetensorsWriter::create(
        &*dir3,
        specs3.clone(),
        ShardedWriteOptions {
            max_shard_bytes: MIN_SHARD_BYTES,
            overwrite: false,
            metadata: vec![("format".into(), "pt".into())],
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(w3.shard_count(), 3);
    for (s, p) in specs3.iter().zip(&payloads3) {
        let exp = w3.begin_tensor(&s.name).unwrap();
        assert_eq!(exp, p.len() as u64);
        let mid = p.len() / 2;
        w3.write_chunk(&p[..mid]).unwrap();
        w3.write_chunk(&p[mid..]).unwrap();
        w3.end_tensor().unwrap();
    }
    let rep3 = w3.finish().unwrap();
    assert_eq!(rep3.shard_paths.len(), 3);
    let idx_path = rep3.index_path.as_ref().unwrap();
    let idx_json = json::parse_bytes(&std::fs::read(idx_path).unwrap()).unwrap();
    let want_total: u64 = payloads3.iter().map(|p| p.len() as u64).sum();
    assert_eq!(
        idx_json.get("metadata").and_then(|m| m.get("total_size")).and_then(Json::as_u64),
        Some(want_total)
    );
    let wm = idx_json.get("weight_map").and_then(Json::as_object).unwrap();
    let wm_keys: Vec<&str> = wm.iter().map(|(k, _)| k.as_str()).collect();
    let mut sorted_keys = wm_keys.clone();
    sorted_keys.sort();
    assert_eq!(wm_keys, sorted_keys, "weight_map keys must be sorted");

    let mut opened = HashMap::new();
    for sp in &rep3.shard_paths {
        let dst = DiskSafeTensors::open(sp).unwrap();
        assert_eq!(dst.data_start() % 8, 0, "padded header must align data_start to 8");
        assert_eq!(dst.metadata(), &[("format".to_string(), "pt".to_string())]);
        opened.insert(sp.file_name().unwrap().to_str().unwrap().to_string(), dst);
    }
    for (s, p) in specs3.iter().zip(&payloads3) {
        let shard_name = wm.iter().find(|(k, _)| k == &s.name).unwrap().1.as_str().unwrap();
        let st = &opened[shard_name];
        assert_eq!(st.raw_bytes(&s.name).unwrap(), *p);
        let mut streamed = Vec::new();
        st.visit_slabs(&s.name, 7919, &mut |chunk| {
            streamed.extend_from_slice(chunk);
            Ok(())
        })
        .unwrap();
        assert_eq!(streamed, *p);
    }

    // 2. Unpadded MLX shard (data_start % 8 == 3) read via DiskSafeTensors with zero mmap.
    let mlx_path = dir3.join("unpadded_mlx.safetensors");
    let mlx_hdr = r#"{"w1":{"dtype":"BF16","shape":[4,4],"data_offsets":[0,32]}}"#;
    assert_eq!((8 + mlx_hdr.len()) % 8, 3, "unpadded header must have data_start % 8 == 3");
    let mlx_data = make_bytes(32, 0x5a);
    std::fs::write(&mlx_path, file(mlx_hdr, &mlx_data)).unwrap();
    let mlx = DiskSafeTensors::open(&mlx_path).unwrap();
    assert_eq!(mlx.data_start() % 8, 3);
    assert_eq!(mlx.raw_bytes("w1").unwrap(), mlx_data);
    let mut sub = [0u8; 10];
    mlx.read_range_into("w1", 7, &mut sub).unwrap();
    assert_eq!(sub, mlx_data[7..17]);

    // 3. Verbatim refusal diagnostics (#1-#8, #11).
    let ref_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "refusals");
    let spec_ok = |n: &str| RawTensorSpec { name: n.into(), dtype: "BF16".into(), shape: vec![4] };
    assert_eq!(
        ShardedSafetensorsWriter::create(&*ref_dir, vec![spec_ok("__metadata__")], Default::default()).err(),
        Some(Error::InvalidArgument("safetensors write: reserved tensor name \"__metadata__\"".into()))
    );
    assert_eq!(
        ShardedSafetensorsWriter::create(&*ref_dir, vec![spec_ok("a"), spec_ok("a")], Default::default()).err(),
        Some(Error::InvalidArgument("safetensors write: duplicate tensor name \"a\"".into()))
    );
    assert_eq!(
        ShardedSafetensorsWriter::create(
            &*ref_dir,
            vec![RawTensorSpec { name: "a".into(), dtype: "Q4_K".into(), shape: vec![4] }],
            Default::default()
        )
        .err(),
        Some(Error::InvalidArgument("safetensors write: unknown dtype \"Q4_K\" for tensor \"a\"".into()))
    );
    for bad_max in [MIN_SHARD_BYTES - 1, MAX_SHARD_BYTES + 1] {
        assert_eq!(
            ShardedSafetensorsWriter::create(
                &*ref_dir,
                vec![spec_ok("a")],
                ShardedWriteOptions { max_shard_bytes: bad_max, ..Default::default() }
            )
            .err(),
            Some(Error::InvalidArgument(
                "safetensors write: --max-shard-bytes must be in [1048576, 68719476736]".into()
            ))
        );
    }

    // #5: symlink out_dir & symlink target even with overwrite = true.
    let sym_root = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "symlinks");
    let real_out = sym_root.join("real");
    std::fs::create_dir_all(&real_out).unwrap();
    let sym_dir = sym_root.join("link_dir");
    kernels::metal::sys::fs::create_symlink(&real_out, &sym_dir).unwrap();
    assert_eq!(
        ShardedSafetensorsWriter::create(&sym_dir, vec![spec_ok("a")], Default::default()).err(),
        Some(Error::InvalidArgument(format!(
            "safetensors write: REFUSED: symlink or unsafe output path \"{}\"",
            sym_dir.display()
        )))
    );
    let victim = sym_root.join("victim.bin");
    std::fs::write(&victim, b"keep").unwrap();
    let sym_target = real_out.join("model.safetensors");
    kernels::metal::sys::fs::create_symlink(&victim, &sym_target).unwrap();
    assert_eq!(
        ShardedSafetensorsWriter::create(
            &real_out,
            vec![spec_ok("a")],
            ShardedWriteOptions { overwrite: true, ..Default::default() }
        )
        .err(),
        Some(Error::InvalidArgument(format!(
            "safetensors write: REFUSED: symlink or unsafe output path \"{}\"",
            sym_target.display()
        )))
    );
    assert_eq!(std::fs::read(&victim).unwrap(), b"keep");

    // #6: input collision by path AND by FileId.
    let col_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "collision");
    let existing_model = col_dir.join("model.safetensors");
    std::fs::write(&existing_model, b"input-shard").unwrap();
    assert_eq!(
        ShardedSafetensorsWriter::create(
            &*col_dir,
            vec![spec_ok("a")],
            ShardedWriteOptions {
                overwrite: true,
                input_files: vec![existing_model.clone()],
                ..Default::default()
            }
        )
        .err(),
        Some(Error::InvalidArgument(format!(
            "safetensors write: output \"{}\" collides with input file",
            existing_model.display()
        )))
    );
    let fid = kernels::metal::sys::fs::path_file_id(&existing_model).unwrap();
    assert_eq!(
        ShardedSafetensorsWriter::create(
            &*col_dir,
            vec![spec_ok("a")],
            ShardedWriteOptions { overwrite: true, input_file_ids: vec![fid], ..Default::default() }
        )
        .err(),
        Some(Error::InvalidArgument(format!(
            "safetensors write: output \"{}\" collides with input file",
            existing_model.display()
        )))
    );

    // #7: existing model dir without overwrite.
    assert_eq!(
        ShardedSafetensorsWriter::create(&*dir3, vec![spec_ok("a")], Default::default()).err(),
        Some(Error::InvalidArgument(format!(
            "safetensors write: output dir \"{}\" already contains model safetensors (pass overwrite)",
            dir3.display()
        )))
    );

    // #8: short write & overshoot poison writer.
    let mismatch_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "mismatch");
    {
        let mut w = ShardedSafetensorsWriter::create(&*mismatch_dir, vec![spec_ok("a")], Default::default()).unwrap();
        w.begin_tensor("a").unwrap();
        w.write_chunk(&[1, 2, 3]).unwrap();
        assert_eq!(
            w.end_tensor().err(),
            Some(Error::InvalidArgument(
                "safetensors write: tensor \"a\" byte count mismatch (expected 8, wrote 3)".into()
            ))
        );
        assert!(w.finish().is_err());
    }
    {
        let mut w = ShardedSafetensorsWriter::create(&*mismatch_dir, vec![spec_ok("a")], Default::default()).unwrap();
        w.begin_tensor("a").unwrap();
        assert_eq!(
            w.write_chunk(&[0u8; 9]).err(),
            Some(Error::InvalidArgument(
                "safetensors write: tensor \"a\" byte count mismatch (expected 8, wrote 9)".into()
            ))
        );
        assert!(w.finish().is_err());
    }
    assert_eq!(std::fs::read_dir(&*mismatch_dir).unwrap().count(), 0, "aborted writes leave 0 tmp files");

    // #11: leftover partial warning (preserved, not deleted).
    let warn_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "leftover");
    let leftover = warn_dir.join(".model.safetensors.tmp.99999.0");
    std::fs::write(&leftover, b"partial-from-sigkill").unwrap();
    let mut ww = ShardedSafetensorsWriter::create(&*warn_dir, vec![spec_ok("a")], Default::default()).unwrap();
    ww.write_tensor("a", &[1u8; 8]).unwrap();
    ww.finish().unwrap();
    assert_eq!(std::fs::read(&leftover).unwrap(), b"partial-from-sigkill");

    // 4. Staged shard swap AND staged index swap (#9, prior output byte-for-byte unchanged).
    let swap_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "staged_swap");
    let orig_bytes = std::fs::read(dir3.join("model-00001-of-00003.safetensors")).unwrap();
    std::fs::write(swap_dir.join("model.safetensors"), &orig_bytes).unwrap();
    {
        let mut w = ShardedSafetensorsWriter::create(
            &*swap_dir,
            vec![spec_ok("a")],
            ShardedWriteOptions { overwrite: true, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("a", &[9u8; 8]).unwrap();
        let staged = w.staged_shard_paths()[0].clone();
        std::fs::remove_file(&staged).unwrap();
        std::fs::write(&staged, b"foreign").unwrap();
        assert_eq!(
            w.finish().err(),
            Some(Error::Io(format!(
                "safetensors write: staged file \"{}\" was replaced before commit; output unchanged",
                staged.display()
            )))
        );
        assert_eq!(std::fs::read(&staged).unwrap(), b"foreign", "foreign replacement must not be deleted");
        assert_eq!(std::fs::read(swap_dir.join("model.safetensors")).unwrap(), orig_bytes);
        std::fs::remove_file(&staged).unwrap();
    }
    // Staged index swap on 2-shard overwrite leaves prior model.safetensors untouched.
    {
        let s2 = vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w = ShardedSafetensorsWriter::create(
            &*swap_dir,
            s2,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite: true, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("x", &vec![1u8; 700_000]).unwrap();
        w.write_tensor("y", &vec![2u8; 700_000]).unwrap();
        let idx_tmp = w.stage_index_for_test().unwrap().unwrap();
        std::fs::remove_file(&idx_tmp).unwrap();
        std::fs::write(&idx_tmp, b"foreign-index").unwrap();
        assert_eq!(
            w.finish().err(),
            Some(Error::Io(format!(
                "safetensors write: staged file \"{}\" was replaced before commit; output unchanged",
                idx_tmp.display()
            )))
        );
        assert_eq!(std::fs::read(&idx_tmp).unwrap(), b"foreign-index");
        assert_eq!(std::fs::read(swap_dir.join("model.safetensors")).unwrap(), orig_bytes);
        assert!(!swap_dir.join("model-00001-of-00002.safetensors").exists());
    }

    // 5. Late-created target (overwrite = false) refused, late file intact, 0 tmp leftovers.
    let late_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "late_target");
    {
        let s2 = vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w = ShardedSafetensorsWriter::create(
            &*late_dir,
            s2,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite: false, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("x", &vec![3u8; 700_000]).unwrap();
        w.write_tensor("y", &vec![4u8; 700_000]).unwrap();
        std::fs::write(late_dir.join("model-00001-of-00002.safetensors"), b"late-peer").unwrap();
        assert_eq!(
            w.finish().err(),
            Some(Error::InvalidArgument(format!(
                "safetensors write: output dir \"{}\" already contains model safetensors (pass overwrite)",
                late_dir.display()
            )))
        );
        assert_eq!(std::fs::read(late_dir.join("model-00001-of-00002.safetensors")).unwrap(), b"late-peer");
        let entries: Vec<String> = std::fs::read_dir(&*late_dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(entries, vec!["model-00001-of-00002.safetensors"]);
    }

    // 6. Replaced prior index (overwrite = true) refused before any shard rename.
    let idx_race = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "idx_race");
    let write_2shard = |d: &Path, byte_a: u8, byte_b: u8, overwrite: bool| {
        let s2 = vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w = ShardedSafetensorsWriter::create(
            d,
            s2,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("x", &vec![byte_a; 700_000]).unwrap();
        w.write_tensor("y", &vec![byte_b; 700_000]).unwrap();
        w.finish().unwrap()
    };
    write_2shard(&idx_race, 0x11, 0x22, false);
    let gen_a_s1 = std::fs::read(idx_race.join("model-00001-of-00002.safetensors")).unwrap();
    let gen_a_s2 = std::fs::read(idx_race.join("model-00002-of-00002.safetensors")).unwrap();
    let gen_a_idx = std::fs::read(idx_race.join(hf_files::INDEX_FILE)).unwrap();
    {
        let s2 = vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w = ShardedSafetensorsWriter::create(
            &*idx_race,
            s2,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite: true, ..Default::default() },
        )
        .unwrap();
        w.write_tensor("x", &vec![0x33; 700_000]).unwrap();
        w.write_tensor("y", &vec![0x44; 700_000]).unwrap();
        // Replace prior index with a new inode.
        std::fs::remove_file(idx_race.join(hf_files::INDEX_FILE)).unwrap();
        std::fs::write(idx_race.join(hf_files::INDEX_FILE), b"{\"ext\":true}").unwrap();
        assert!(matches!(w.finish(), Err(Error::Io(_))));
        assert_eq!(std::fs::read(idx_race.join(hf_files::INDEX_FILE)).unwrap(), b"{\"ext\":true}");
        assert_eq!(std::fs::read(idx_race.join("model-00001-of-00002.safetensors")).unwrap(), gen_a_s1);
        assert_eq!(std::fs::read(idx_race.join("model-00002-of-00002.safetensors")).unwrap(), gen_a_s2);
    }

    // 7. Injected AfterBackupBeforePublish(1) on same-count 2 -> 2 overwrite: full rollback restores gen A!
    std::fs::write(idx_race.join(hf_files::INDEX_FILE), &gen_a_idx).unwrap();
    {
        let s2 = vec![
            RawTensorSpec { name: "x".into(), dtype: "U8".into(), shape: vec![700_000] },
            RawTensorSpec { name: "y".into(), dtype: "U8".into(), shape: vec![700_000] },
        ];
        let mut w = ShardedSafetensorsWriter::create(
            &*idx_race,
            s2,
            ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, overwrite: true, ..Default::default() },
        )
        .unwrap();
        w.set_fail_publish_at(publish::FailPublishAt::AfterBackupBeforePublish(
            "model-00002-of-00002.safetensors",
        ));
        w.write_tensor("x", &vec![0xaa; 700_000]).unwrap();
        w.write_tensor("y", &vec![0xbb; 700_000]).unwrap();
        assert!(matches!(w.finish(), Err(Error::Io(_))));
        assert_eq!(std::fs::read(idx_race.join("model-00001-of-00002.safetensors")).unwrap(), gen_a_s1);
        assert_eq!(std::fs::read(idx_race.join("model-00002-of-00002.safetensors")).unwrap(), gen_a_s2);
        assert_eq!(std::fs::read(idx_race.join(hf_files::INDEX_FILE)).unwrap(), gen_a_idx);
        let mut names: Vec<String> = std::fs::read_dir(&*idx_race)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(
            names,
            vec![
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
                "model.safetensors.index.json",
            ],
            "zero .tmp or .bak leftovers after rollback"
        );
    }

    // 7b. Public FileId re-export + injected metadata-EIO, index-sync-EIO, and 3->1 stale-index
    //     unlink/replacement fault tests.
    let _fid_reexport: super::FileId = fid;
    publish::run_publish_fault_tests();

    // 8. 3 -> 1 overwrite with externally replaced stale shard 3 & non-model file preserved.
    let shrink_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "shrink_3_to_1");
    std::fs::write(shrink_dir.join("model_custom.safetensors"), b"keep-custom").unwrap();
    let mut w_init = ShardedSafetensorsWriter::create(
        &*shrink_dir,
        specs3.clone(),
        ShardedWriteOptions { max_shard_bytes: MIN_SHARD_BYTES, ..Default::default() },
    )
    .unwrap();
    for (s, p) in specs3.iter().zip(&payloads3) {
        w_init.write_tensor(&s.name, p).unwrap();
    }
    w_init.finish().unwrap();
    {
        let mut w1 = ShardedSafetensorsWriter::create(
            &*shrink_dir,
            vec![spec_ok("single")],
            ShardedWriteOptions { overwrite: true, ..Default::default() },
        )
        .unwrap();
        w1.write_tensor("single", &[0x55; 8]).unwrap();
        // Externally replace stale shard 3 with a new inode before finish().
        let s3 = shrink_dir.join("model-00003-of-00003.safetensors");
        std::fs::remove_file(&s3).unwrap();
        std::fs::write(&s3, b"external-replacement").unwrap();
        let rep = w1.finish().unwrap();
        assert_eq!(rep.shard_paths, vec![shrink_dir.join("model.safetensors")]);
        assert!(rep.index_path.is_none());
        assert!(!shrink_dir.join(hf_files::INDEX_FILE).exists(), "stale index must be unlinked");
        assert!(!shrink_dir.join("model-00001-of-00003.safetensors").exists());
        assert!(!shrink_dir.join("model-00002-of-00003.safetensors").exists());
        assert_eq!(std::fs::read(&s3).unwrap(), b"external-replacement", "replaced stale shard must NOT be unlinked");
        assert_eq!(std::fs::read(shrink_dir.join("model_custom.safetensors")).unwrap(), b"keep-custom");
        let single = DiskSafeTensors::open(shrink_dir.join("model.safetensors")).unwrap();
        assert_eq!(single.raw_bytes("single").unwrap(), [0x55; 8]);
    }

    // 9. Interrupt, staging-create error, and panic unwind poison writer & clean up all .tmp files.
    let abort_dir = crate::tmp_path::TmpPath::dir("rmx_st_sharded", "abort");
    {
        let _scope = crate::gguf_write::InterruptScope::enter();
        let mut w = ShardedSafetensorsWriter::create(&*abort_dir, vec![spec_ok("a")], Default::default()).unwrap();
        w.begin_tensor("a").unwrap();
        crate::gguf_write::request_interrupt();
        assert_eq!(w.write_chunk(&[1, 2, 3, 4]).err(), Some(Error::Interrupted));
        crate::gguf_write::clear_interrupt();
        let poisoned = Some(Error::InvalidArgument(
            "safetensors write: writer is poisoned after a prior error".into(),
        ));
        assert_eq!(w.write_chunk(&[5, 6, 7, 8]).err(), poisoned);
        assert_eq!(w.finish().err(), poisoned);
    }
    assert_eq!(std::fs::read_dir(&*abort_dir).unwrap().count(), 0);
    {
        let gone_dir = abort_dir.join("vanished");
        let mut w = ShardedSafetensorsWriter::create(&gone_dir, vec![spec_ok("a")], Default::default()).unwrap();
        std::fs::remove_dir(&gone_dir).unwrap();
        assert!(matches!(w.begin_tensor("a"), Err(Error::Io(_))));
        std::fs::create_dir(&gone_dir).unwrap();
        assert!(matches!(w.begin_tensor("a"), Err(Error::InvalidArgument(_))));
        assert!(matches!(w.finish(), Err(Error::InvalidArgument(_))));
        assert_eq!(std::fs::read_dir(&gone_dir).unwrap().count(), 0);
        std::fs::remove_dir(&gone_dir).unwrap();
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut w = ShardedSafetensorsWriter::create(&*abort_dir, vec![spec_ok("a")], Default::default()).unwrap();
        w.begin_tensor("a").unwrap();
        w.write_chunk(&[1, 2, 3, 4]).unwrap();
        panic!("simulated crash");
    }));
    assert_eq!(std::fs::read_dir(&*abort_dir).unwrap().count(), 0);

    assert_eq!(crate::weight_file_mappings_created(), m0, "zero mmap mappings created");
    assert!(!crate::context_initialized(), "zero GPU/MTLDevice initialization");
}
