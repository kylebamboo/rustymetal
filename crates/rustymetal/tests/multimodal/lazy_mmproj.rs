use super::audio_encoder::build_tiny_eurobert;
use super::audio_fixture::{
    b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, default_audio_opts, encode_24bit_bmp,
    encode_f32_wav_16k, http_req, write_audio_gguf, write_tiny_vis_gguf,
};
use super::http_audio_apis::fixture::{CHAT, MESSAGES, RESPONSES, Server, config, request};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::serve::{ServeConfig, serve_encoder_with_vision, serve_with_listener};
use rustymetal::serve::media::{configure_vision, configure_vision_with_headroom};
use rustymetal::vision::media::{VisionResidency, VisionResidencySnapshot};
use rustymetal::{Device, Error, ExecMode, Result, audio, vision, weight_file_mappings_created};
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn io(error: std::io::Error) -> Error {
    Error::Io(error.to_string())
}

#[test]
fn lazy_mmproj_attach_is_unmapped_and_first_use_matches_eager() -> Result<()> {
    // Isolate the process-wide allocation counters from the other multimodal tests.
    const TEST: &str = "lazy_mmproj::lazy_mmproj_attach_is_unmapped_and_first_use_matches_eager";
    if std::env::var_os("RUSTYMETAL_LAZY_MMPROJ_TEST_CHILD").is_some() {
        check_lazy_mmproj_attach_bytes_and_parity()
    } else {
        let output = std::process::Command::new(std::env::current_exe().map_err(io)?)
            .env("RUSTYMETAL_LAZY_MMPROJ_TEST_CHILD", "1")
            .args(["--exact", TEST, "--nocapture"])
            .output()
            .map_err(io)?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed"),
            "{stdout}\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
}

fn check_lazy_mmproj_attach_bytes_and_parity() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "attach");
    let (vis, aud) = (dir.join("vision.gguf"), dir.join("audio.gguf"));
    write_tiny_vis_gguf(&vis, 16);
    write_audio_gguf(&aud, &default_audio_opts(), vec![]);
    let tok = build_chat_omni_tokenizer();
    let image_bytes = encode_24bit_bmp(24, 24);
    let image = rustymetal::image::decode(&image_bytes)?;
    let wav = encode_f32_wav_16k(3200, 0.125);
    let device = Device::Gpu;
    let mut host = build_tiny_causal(device, None);
    let expected_bytes = [&vis, &aud].map(|path| {
        Gguf::open_header_only(path, Device::Cpu)
            .unwrap()
            .tensors()
            .iter()
            .map(|tensor| tensor.nbytes as u64)
            .sum::<u64>()
    });
    let before = (
        weight_file_mappings_created(),
        rustymetal::alloc::live_bytes(),
    );
    for (path, bytes) in [&vis, &aud].into_iter().zip(expected_bytes) {
        for map_files in [false, true] {
            assert_eq!(
                rustymetal::preflight::estimate_weight_bytes_with(path, map_files)?,
                bytes
            );
        }
    }

    let vision_store = vision::attach(&mut host, &tok, &vis, ExecMode::Exact, (None, None))?;
    let store = audio::attach(&mut host, &tok, &aud, ExecMode::Exact)?;
    assert!(std::sync::Arc::ptr_eq(&vision_store, &store));
    let encoder =
        vision::load_store_for_encoder(&vis, device, ExecMode::Exact, (None, None), 16, &tok)?;
    let encoder =
        audio::load_store_for_encoder(Some(&encoder), &aud, device, ExecMode::Exact, 16, &tok)?;
    let audio_only = audio::attach_to_store(None, &aud, device, ExecMode::Exact, 16, &tok)?;
    for store in [&store, &encoder] {
        assert!(store.has_vision());
        assert!(store.config().is_some());
        assert!(!store.is_vision_loaded());
        assert_eq!(store.vision_resident_bytes(), 0);
        assert_eq!(
            store.plan(&image_bytes)?,
            store.prepare(&image_bytes)?.0.n_tokens
        );
    }
    for store in [&store, &encoder, &audio_only] {
        assert!(store.has_audio());
        assert_eq!(store.audio_layers(), Some(1));
        assert!(!store.is_audio_loaded());
        assert_eq!(store.audio_resident_bytes(), 0);
        assert_eq!(
            store.plan_audio(&wav)?,
            store.prepare_audio(&wav)?.0.n_tokens
        );
    }
    assert_eq!(
        (
            weight_file_mappings_created(),
            rustymetal::alloc::live_bytes()
        ),
        before
    );

    let eager_image = vision::VisionModel::load(&vis, device)?
        .encode(&image)?
        .embeds
        .to_bits()?;
    let eager_audio = audio::AudioModel::load(&aud, device)?
        .encode_wav(&wav)?
        .to_bits()?;
    let (mut pending, _) = store.prepare(&image_bytes)?;
    store.ensure(&mut pending)?;
    assert_eq!(pending.entry.unwrap().embeds.to_bits()?, eager_image);
    assert_eq!(encoder.encode_image(&image)?.embeds.to_bits()?, eager_image);
    assert!(store.is_vision_loaded() && store.vision_resident_bytes() > 0);
    assert!(!store.is_audio_loaded());

    let (mut pending, _) = store.prepare_audio(&wav)?;
    store.ensure_audio(&mut pending)?;
    assert_eq!(pending.entry.unwrap().embeds.to_bits()?, eager_audio);
    let pcm = audio::decode_wav_mono_16k(&wav)?;
    assert_eq!(audio_only.encode_audio_pcm(&pcm)?.to_bits()?, eager_audio);
    let mel = audio::mel::log_mel_16k(&pcm)?;
    assert_eq!(
        encoder
            .encode_audio_mel(&mel.data, mel.n_frames)?
            .to_bits()?,
        eager_audio
    );
    assert!(store.is_audio_loaded() && store.audio_resident_bytes() > 0);
    Ok(())
}

fn rewrite_metadata(source: &Path, dest: &Path, key: &str, replacement: &str) -> Result<()> {
    let gguf = Gguf::open(source, Device::Cpu)?;
    let mut meta = gguf.header().metadata.clone();
    meta.iter_mut().find(|(k, _)| k == key).unwrap().1 = Value::String(replacement.into());
    let specs = gguf
        .tensors()
        .iter()
        .map(|t| TensorSpec {
            name: t.name.clone(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
        .collect();
    let file = std::fs::File::create(dest).map_err(io)?;
    let mut writer = GgufWriter::new(file, &meta, specs)?;
    for tensor in gguf.tensors() {
        writer.write_tensor(&gguf.raw_bytes(&tensor.name)?)?;
    }
    writer.finish()?;
    Ok(())
}

#[test]
fn lazy_mmproj_attach_rejects_invalid_headers_before_mapping() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "invalid");
    let (vis, edited) = (dir.join("valid.gguf"), dir.join("invalid.gguf"));
    let tok = build_chat_omni_tokenizer();
    write_tiny_vis_gguf(&vis, 16);
    let mut host = build_tiny_causal(Device::Cpu, None);
    for (key, value) in [
        ("general.architecture", "qwen3"),
        ("clip.vision.projector_type", "invalid_vit"),
    ] {
        rewrite_metadata(&vis, &edited, key, value)?;
        let before = weight_file_mappings_created();
        let error = vision::attach(&mut host, &tok, &edited, ExecMode::Exact, (None, None))
            .err()
            .unwrap();
        match key {
            "general.architecture" => assert!(
                matches!(error, Error::Format(ref message) if message == "mmproj: general.architecture is \"qwen3\", expected \"clip\"")
            ),
            _ => assert!(
                matches!(error, Error::Unsupported(ref message) if message == "mmproj projector type \"invalid_vit\" is not supported (supported: qwen3vl_merger, gemma4v, muse-glimmer-1.5, pixtral, llama4)")
            ),
        }
        assert_eq!(weight_file_mappings_created(), before);
        assert!(host.media.is_none());
    }

    let before = weight_file_mappings_created();
    let err =
        vision::load_store_for_encoder(&vis, Device::Cpu, ExecMode::Exact, (None, None), 17, &tok)
            .err()
            .unwrap();
    assert!(
        matches!(err, Error::InvalidArgument(ref message) if message == "--mmproj: projector output width 16 != model hidden size 17")
    );
    let tok_no_media = rustymetal::tokenizer::Tokenizer::from_json(
        &rustymetal::json::parse(
            r#"{"model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[UNK]":0,"word":1}}}"#,
        )
        .map_err(|e| Error::Format(e.to_string()))?,
    )?;
    let err = vision::attach(
        &mut host,
        &tok_no_media,
        &vis,
        ExecMode::Exact,
        (None, None),
    )
    .err()
    .unwrap();
    assert!(
        matches!(err, Error::Format(ref message) if message == "--mmproj: the tokenizer has no <|vision_start|> token")
    );

    std::fs::copy(&vis, &edited).map_err(io)?;
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&edited)
        .map_err(io)?;
    file.set_len(file.metadata().map_err(io)?.len() - 64)
        .map_err(io)?;
    let err = vision::attach(&mut host, &tok, &edited, ExecMode::Exact, (None, None))
        .err()
        .unwrap();
    assert!(
        matches!(err, Error::Format(ref message) if message.contains("outside the data section"))
    );
    assert_eq!(weight_file_mappings_created(), before);
    assert!(host.media.is_none());
    Ok(())
}

#[test]
fn lazy_mmproj_materialization_can_retry_after_file_io_error() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "retry");
    let (vis, parked) = (dir.join("vision.gguf"), dir.join("parked.gguf"));
    write_tiny_vis_gguf(&vis, 16);
    let store = vision::load_store_for_encoder(
        &vis,
        Device::Cpu,
        ExecMode::Exact,
        (None, None),
        16,
        &build_chat_omni_tokenizer(),
    )?;
    let image = rustymetal::image::decode(&encode_24bit_bmp(24, 24))?;
    std::fs::rename(&vis, &parked).map_err(io)?;
    assert!(matches!(store.encode_image(&image), Err(Error::Io(_))));
    assert!(!store.is_vision_loaded());
    assert_eq!(store.vision_resident_bytes(), 0);
    std::fs::rename(&parked, &vis).map_err(io)?;
    let output = store.encode_image(&image)?;
    assert!(store.is_vision_loaded() && store.vision_resident_bytes() > 0);
    assert_eq!(
        output.embeds.to_bits()?,
        vision::VisionModel::load(&vis, Device::Cpu)?
            .encode(&image)?
            .embeds
            .to_bits()?
    );
    Ok(())
}

#[test]
fn lazy_mmproj_validates_sibling_tensor_bounds_before_mapping() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "split");
    let input = dir.join("vision.gguf");
    write_tiny_vis_gguf(&input, 16);
    let gguf = Gguf::open(&input, Device::Cpu)?;
    let len = gguf.tensors().len();
    let shards = [
        dir.join("vision-00001-of-00002.gguf"),
        dir.join("vision-00002-of-00002.gguf"),
    ];
    for (i, path) in shards.iter().enumerate() {
        let mut meta = if i == 0 {
            gguf.header().metadata.clone()
        } else {
            Vec::new()
        };
        meta.extend([
            ("split.no".into(), Value::U16(i as u16)),
            ("split.count".into(), Value::U16(2)),
            ("split.tensors.count".into(), Value::U64(len as u64)),
        ]);
        let tensors = if i == 0 {
            &gguf.tensors()[..len / 2]
        } else {
            &gguf.tensors()[len / 2..]
        };
        let specs = tensors
            .iter()
            .map(|t| TensorSpec {
                name: t.name.clone(),
                ty: t.ty,
                dims: t.dims.clone(),
            })
            .collect();
        let mut writer = GgufWriter::new(std::fs::File::create(path).map_err(io)?, &meta, specs)?;
        for tensor in tensors {
            writer.write_tensor(&gguf.raw_bytes(&tensor.name)?)?;
        }
        writer.finish()?;
    }
    let tok = build_chat_omni_tokenizer();
    let attach = || {
        vision::load_store_for_encoder(
            &shards[0],
            Device::Cpu,
            ExecMode::Exact,
            (None, None),
            16,
            &tok,
        )
    };
    let before = weight_file_mappings_created();
    assert!(attach()?.has_vision());
    assert_eq!(
        rustymetal::preflight::estimate_weight_bytes_with(&shards[0], true)?,
        gguf.tensors()
            .iter()
            .map(|tensor| tensor.nbytes as u64)
            .sum::<u64>()
    );
    let file = std::fs::OpenOptions::new()
        .write(true)
        .open(&shards[1])
        .map_err(io)?;
    file.set_len(file.metadata().map_err(io)?.len() - 64)
        .map_err(io)?;
    assert!(
        matches!(attach(), Err(Error::Format(message)) if message.contains("outside the data section"))
    );
    assert_eq!(weight_file_mappings_created(), before);
    Ok(())
}

#[test]
fn lazy_audio_attach_rejects_unsupported_activation_before_mapping() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "audio_invalid");
    let path = dir.join("audio.gguf");
    let tok = build_chat_omni_tokenizer();
    let mut host = build_tiny_causal(Device::Cpu, None);
    write_audio_gguf(
        &path,
        &default_audio_opts(),
        vec![("clip.use_silu".into(), Value::Bool(true))],
    );
    let before = weight_file_mappings_created();
    assert!(matches!(
        audio::attach(&mut host, &tok, &path, ExecMode::Exact),
        Err(Error::Unsupported(message)) if message == "mmproj: clip.use_silu=true is not supported for qwen2.5o"
    ));
    assert_eq!(weight_file_mappings_created(), before);
    assert!(host.media.is_none());
    Ok(())
}

#[test]
fn lazy_mmproj_rejects_configuration_drift_at_materialization() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "changed");
    let (vis, aud) = (dir.join("vision.gguf"), dir.join("audio.gguf"));
    let tok = build_chat_omni_tokenizer();
    let normal = default_audio_opts();
    write_tiny_vis_gguf(&vis, 16);
    write_audio_gguf(&aud, &normal, vec![]);
    let store =
        vision::load_store_for_encoder(&vis, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok)?;
    let store = audio::attach_to_store(Some(&store), &aud, Device::Cpu, ExecMode::Exact, 16, &tok)?;

    write_tiny_vis_gguf(&vis, 17);
    let mut changed_audio = default_audio_opts();
    changed_audio.proj_dim = 17;
    write_audio_gguf(&aud, &changed_audio, vec![]);
    let image = rustymetal::image::decode(&encode_24bit_bmp(24, 24))?;
    let mel = vec![0.25; 128 * 4];
    assert!(matches!(
        store.encode_image(&image),
        Err(Error::Format(message)) if message == "mmproj: vision configuration changed after attach"
    ));
    assert!(matches!(
        store.encode_audio_mel(&mel, 4),
        Err(Error::Format(message)) if message == "mmproj: audio configuration changed after attach"
    ));
    assert!(!store.is_vision_loaded() && !store.is_audio_loaded());

    write_tiny_vis_gguf(&vis, 16);
    write_audio_gguf(&aud, &normal, vec![]);
    assert_eq!(store.encode_image(&image)?.embeds.shape()[1], 16);
    assert_eq!(store.encode_audio_mel(&mel, 4)?.shape(), [1, 16]);
    Ok(())
}

#[test]
fn vision_ttl_keeps_pinned_rows_and_reloads_same_handle_at_zero_ulp() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "ttl");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let device = Device::Gpu;
    let store = vision::load_store_for_encoder(
        &path, device, ExecMode::Exact, (None, None), 16, &build_chat_omni_tokenizer(),
    )?;
    let ttl = Duration::from_secs(1);
    configure_vision(&store, VisionResidency::Lazy, ttl, device)?;
    assert_eq!(store.vision_residency(), VisionResidencySnapshot::default());
    let (mut pinned, _) = store.prepare(&encode_24bit_bmp(32, 24))?;
    store.ensure(&mut pinned)?;
    let bmp = encode_24bit_bmp(24, 24);
    let (mut pending, ids) = store.prepare(&bmp)?;
    store.ensure(&mut pending)?;
    let handle = pending.handle;
    let bits = pending.entry.take().unwrap().embeds.to_bits()?;
    drop(pending);
    let resident = store.vision_residency();
    assert!(resident.is_vision_loaded && resident.vision_resident_bytes > 0);
    assert_eq!((resident.vision_loads, resident.vision_evictions), (1, 0));
    assert_eq!(store.evict_idle_encoders(Instant::now()), 0);
    assert!(store.evict_idle_encoders(Instant::now() + ttl) > resident.vision_resident_bytes);
    assert_eq!(store.vision_residency(), VisionResidencySnapshot {
        vision_loads: 1,
        vision_evictions: 1,
        ..Default::default()
    });
    assert!(store.get(pinned.handle).is_ok());
    assert!(store.get(handle).is_err());
    let (mut reload, reload_ids) = store.prepare(&bmp)?;
    assert_eq!(reload.handle, handle);
    assert_eq!(reload_ids, ids);
    store.ensure(&mut reload)?;
    assert_eq!(reload.entry.unwrap().embeds.to_bits()?, bits);
    assert_eq!(store.vision_residency(), VisionResidencySnapshot {
        vision_loads: 2,
        vision_evictions: 1,
        ..resident
    });
    Ok(())
}

#[test]
fn vision_queue_lease_blocks_idle_eviction_until_encode_or_cancel() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "queue");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let store = vision::load_store_for_encoder(
        &path, Device::Cpu, ExecMode::Exact, (None, None), 16, &build_chat_omni_tokenizer(),
    )?;
    let ttl = Duration::from_secs(1);
    configure_vision(&store, VisionResidency::Lazy, ttl, Device::Cpu)?;
    let files = [encode_24bit_bmp(24, 24)];
    store.encode_image(&rustymetal::image::decode(&files[0])?)?;
    let (tx, rx) = mpsc::channel();
    // A request enters the same preparation path used by chat, then waits in the queue.
    std::thread::scope(|scope| {
        scope.spawn(|| tx.send(rustymetal::serve::media::prepare(&store, &files, 128).unwrap().images).unwrap());
    });
    assert_eq!(store.evict_idle_encoders(Instant::now() + ttl), 0);
    let mut queued = rx.recv().unwrap();
    store.ensure(&mut queued[0])?;
    assert_eq!(store.vision_residency().vision_loads, 1);
    // A second request is canceled while queued. The encoded first request still holds its rows.
    tx.send(rustymetal::serve::media::prepare(&store, &files, 128)?.images).unwrap();
    assert_eq!(store.evict_idle_encoders(Instant::now() + ttl), 0);
    drop(rx.recv().unwrap());
    assert!(store.evict_idle_encoders(Instant::now() + ttl) > 0);
    assert!(store.get(queued[0].handle).is_ok());
    Ok(())
}

#[test]
fn vision_eager_loads_at_startup_and_ttl_zero_keeps_both_modes_resident() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "eager");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    for residency in [VisionResidency::Eager, VisionResidency::Lazy] {
        let store = vision::load_store_for_encoder(
            &path, Device::Cpu, ExecMode::Exact, (None, None), 16, &build_chat_omni_tokenizer(),
        )?;
        configure_vision(&store, residency, Duration::ZERO, Device::Cpu)?;
        assert_eq!(store.is_vision_loaded(), residency == VisionResidency::Eager);
        let (mut pending, _) = store.prepare(&encode_24bit_bmp(24, 24))?;
        store.ensure(&mut pending)?;
        assert_eq!(store.evict_idle_encoders(Instant::now() + Duration::from_secs(3600)), 0);
        assert_eq!(store.vision_residency().vision_loads, 1);
    }
    Ok(())
}

fn start_vision_server(path: &Path, residency: VisionResidency, ttl: Duration) -> Result<Server> {
    let tok = build_chat_omni_tokenizer();
    let mut model = build_tiny_causal(Device::Cpu, Some(128));
    let store = vision::attach(&mut model, &tok, path, ExecMode::Exact, (None, None))?;
    configure_vision_with_headroom(&store, residency, ttl, || Some(0))?;
    let listener = TcpListener::bind("127.0.0.1:0").map_err(io)?;
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig { metrics: true, ..config(128) };
    let thread = std::thread::spawn(move || {
        serve_with_listener(listener, &model, &tok, cfg, Some(tx)).unwrap().1.unwrap();
    });
    let shutdown = rx.recv_timeout(Duration::from_secs(10)).unwrap();
    Ok(Server(shutdown.local_addr(), Box::new(move || shutdown.shutdown()), Some(thread)))
}

fn image_uri() -> String {
    format!("data:image/bmp;base64,{}", b64_bytes(&encode_24bit_bmp(24, 24)))
}

fn await_http_vision_eviction(server: &Server) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !http_req(server.0, "GET", "/metrics", "").1.contains("rustymetal:vision_evictions_total 1\n") {
        assert!(Instant::now() < deadline, "idle worker did not wake to evict");
        std::thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn vision_http_props_metrics_and_idle_wake_track_a_reload() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "telemetry");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let server = start_vision_server(&path, VisionResidency::Lazy, Duration::from_secs(1))?;
    let request = format!(r#"{{"input":[{{"type":"image_url","image_url":{{"url":"{}"}}}}]}}"#, image_uri());
    let assert_snapshot = |loaded, loads, evictions| {
        let (code, props) = http_req(server.0, "GET", "/props", "");
        assert_eq!(code, 200, "{props}");
        let props = rustymetal::json::parse(&props).unwrap();
        assert_eq!(props.get("is_vision_loaded").and_then(rustymetal::json::Json::as_bool), Some(loaded));
        assert_eq!(props.get("vision_loads").and_then(rustymetal::json::Json::as_u64), Some(loads));
        assert_eq!(props.get("vision_evictions").and_then(rustymetal::json::Json::as_u64), Some(evictions));
        let bytes = props.get("vision_resident_bytes").and_then(rustymetal::json::Json::as_u64).unwrap();
        assert_eq!(bytes > 0, loaded);
        let (code, metrics) = http_req(server.0, "GET", "/metrics", "");
        assert_eq!(code, 200, "{metrics}");
        for (name, value) in [
            ("vision_loaded", u64::from(loaded)), ("vision_resident_bytes", bytes),
            ("vision_loads_total", loads), ("vision_evictions_total", evictions),
        ] {
            assert!(metrics.lines().any(|line| line == format!("rustymetal:{name} {value}")), "{metrics}");
        }
    };
    assert_snapshot(false, 0, 0);
    let (code, body) = http_req(server.0, "POST", "/v1/embeddings", r#"{"input":"hello"}"#);
    assert_eq!(code, 200, "{body}");
    assert_snapshot(false, 0, 0);
    let (code, body) = http_req(server.0, "POST", "/v1/embeddings", &request);
    assert_eq!(code, 200, "{body}");
    assert_snapshot(true, 1, 0);
    await_http_vision_eviction(&server);
    assert_snapshot(false, 1, 1);
    let (code, body) = http_req(server.0, "POST", "/v1/embeddings", &request);
    assert_eq!(code, 200, "{body}");
    assert_snapshot(true, 2, 1);
    Ok(())
}

#[test]
fn vision_encoder_http_evicts_while_waiting_and_maps_unreserved_refusal() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "encoder-http");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let image_req = format!(r#"{{"input":[{{"image_url":"{}"}}]}}"#, image_uri());
    for (residency, expected) in [
        (VisionResidency::Lazy, 200),
        (VisionResidency::LazyUnreserved, 503),
    ] {
        let tok = build_chat_omni_tokenizer();
        let store = vision::load_store_for_encoder(&path, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok)?;
        configure_vision_with_headroom(&store, residency, Duration::from_secs(1), || Some(0))?;
        let listener = TcpListener::bind("127.0.0.1:0").map_err(io)?;
        let addr = listener.local_addr().map_err(io)?;
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = Arc::clone(&shutdown);
        let cfg = ServeConfig { alias: "tiny-encoder".into(), metrics: true, ..Default::default() };
        let thread = std::thread::spawn(move || {
            let model = rustymetal::encoder::EncoderModel::Bert(build_tiny_eurobert(Device::Cpu, 128));
            serve_encoder_with_vision(model, tok, cfg, Some(store), listener, worker_shutdown).unwrap();
        });
        let server = Server(addr, Box::new(move || shutdown.store(true, Ordering::Release)), Some(thread));
        let (status, body) = http_req(server.0, "POST", "/v1/embeddings", &image_req);
        assert_eq!(status, expected, "{body}");
        if expected == 200 {
            await_http_vision_eviction(&server);
            let (code, props) = http_req(server.0, "GET", "/props", "");
            assert_eq!(code, 200, "{props}");
            assert!(props.contains(r#""is_vision_loaded":false"#) && props.contains(r#""vision_evictions":1"#), "{props}");
        } else {
            let json = rustymetal::json::parse(&body).unwrap();
            assert_eq!(json.get("error").unwrap().get("type").unwrap().as_str(), Some("vision_projector_oom"));
            let (status, body) = http_req(server.0, "POST", "/api/embed", &image_req);
            assert_eq!(status, 503, "{body}");
            let json = rustymetal::json::parse(&body).unwrap();
            assert_eq!(json.get("error").unwrap().get("type").unwrap().as_str(), Some("vision_projector_oom"));
        }
    }
    Ok(())
}

#[test]
fn vision_unreserved_http_refuses_before_open_for_all_generation_wires() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "http-oom");
    let path = dir.join("vision.gguf");
    write_tiny_vis_gguf(&path, 16);
    let server = start_vision_server(&path, VisionResidency::LazyUnreserved, Duration::ZERO)?;
    // A projector open at this point would report I/O failure, not OOM.
    std::fs::remove_file(&path).map_err(io)?;
    let bmp = b64_bytes(&encode_24bit_bmp(24, 24));
    let uri = image_uri();
    let image = format!(r#"{{"type":"image_url","image_url":{{"url":"{uri}"}}}}"#);
    for stream in [false, true] {
        for (path, body) in [
            (CHAT, request(CHAT, &image, &format!(r#","stream":{stream}"#))),
            (RESPONSES, request(RESPONSES, &format!(r#"{{"type":"input_image","image_url":"{uri}"}}"#), &format!(r#","stream":{stream}"#))),
            (MESSAGES, request(MESSAGES, &format!(r#"{{"type":"image","source":{{"type":"base64","data":"{bmp}"}}}}"#), &format!(r#","stream":{stream}"#))),
            ("/api/chat", format!(r#"{{"stream":{stream},"messages":[{{"role":"user","content":"hello","images":["{bmp}"]}}]}}"#)),
            ("/api/generate", format!(r#"{{"stream":{stream},"prompt":"hello","images":["{bmp}"]}}"#)),
        ] {
            let (code, reply) = http_req(server.0, "POST", path, &body);
            assert_eq!(code, 503, "{path} stream={stream}: {reply}");
            let reply = rustymetal::json::parse(&reply).unwrap();
            let error = if path.starts_with("/api/") { &reply } else { reply.get("error").unwrap() };
            let message_key = if path.starts_with("/api/") { "error" } else { "message" };
            assert_eq!(error.get("type").unwrap().as_str(), Some("vision_projector_oom"), "{path}");
            let message = error.get(message_key).unwrap().as_str().unwrap();
            assert!(message.starts_with("mmproj: insufficient vision projector headroom (need ")
                && message.ends_with(" bytes, available 0)"), "{path}: {message}");
        }
    }
    let embed = format!(r#"{{"input":[{image}]}}"#);
    let (code, body) = http_req(server.0, "POST", "/v1/embeddings", &embed);
    assert_eq!(code, 503, "{body}");
    let error = rustymetal::json::parse(&body).unwrap();
    assert_eq!(error.get("error").unwrap().get("type").unwrap().as_str(), Some("vision_projector_oom"));
    let (_, props) = http_req(server.0, "GET", "/props", "");
    assert!(props.contains(r#""vision_loads":0"#) && props.contains(r#""is_vision_loaded":false"#));
    let (code, body) = http_req(server.0, "POST", "/v1/embeddings", r#"{"input":"hello"}"#);
    assert_eq!(code, 200, "{body}");
    Ok(())
}

#[test]
fn vision_http_lazy_io_error_is_500_even_for_streaming_and_retries() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "http-io");
    let path = dir.join("vision.gguf");
    let parked = dir.join("parked.gguf");
    write_tiny_vis_gguf(&path, 16);
    let server = start_vision_server(&path, VisionResidency::Lazy, Duration::ZERO)?;
    std::fs::rename(&path, &parked).map_err(io)?;
    let image = format!(r#"{{"type":"image_url","image_url":{{"url":"{}"}}}}"#, image_uri());
    let chat = request(CHAT, &image, r#","stream":true"#);
    let (code, reply) = http_req(server.0, "POST", CHAT, &chat);
    assert_eq!(code, 500, "{reply}");
    let error = rustymetal::json::parse(&reply).unwrap();
    let error = error.get("error").unwrap();
    assert_eq!(error.get("type").unwrap().as_str(), Some("server_error"));
    assert!(error.get("message").unwrap().as_str().unwrap().starts_with("I/O error: "));
    std::fs::rename(&parked, &path).map_err(io)?;
    let (code, body) = http_req(server.0, "POST", CHAT, &chat);
    assert_eq!(code, 200, "{body}");
    assert!(body.contains("chat.completion.chunk") && body.contains("[DONE]"), "{body}");
    Ok(())
}

#[test]
fn vision_cli_rejects_invalid_residency_ttl_and_eager_ttl_with_exit_two() -> Result<()> {
    for (args, message) in [
        (&["--vision-residency=warm"][..], r#"invalid argument: --vision-residency: expected lazy, lazy-unreserved, or eager, got "warm""#),
        (&["--vision-idle-ttl", "-1"][..], r#"invalid argument: --vision-idle-ttl: expected a non-negative integer in seconds, got "-1""#),
        (&["--vision-idle-ttl", "1", "--vision-residency", "eager"][..], "invalid argument: --vision-idle-ttl > 0 cannot be combined with --vision-residency eager"),
        (&["--vision-residency", "lazy", "-m", "one=/tmp/one.gguf"][..], "invalid argument: --vision-residency and --vision-idle-ttl require a standalone model"),
        (&["--vision-idle-ttl", "1", "--models-config", "unused.json"][..], "invalid argument: --vision-residency and --vision-idle-ttl require a standalone model"),
        (&["--vision-residency"][..], "--vision-residency needs a value"),
        (&["--vision-idle-ttl"][..], "--vision-idle-ttl needs a value"),
    ] {
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .arg("serve")
            .args(args)
            .output()
            .map_err(io)?;
        assert_eq!(result.status.code(), Some(2));
        assert_eq!(String::from_utf8_lossy(&result.stderr).lines().next(), Some(message));
    }
    let help = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["serve", "--help"]).output().map_err(io)?;
    assert!(help.status.success());
    let help = String::from_utf8_lossy(&help.stdout);
    assert!(help.contains("--vision-residency lazy|lazy-unreserved|eager"));
    assert!(help.contains("--vision-idle-ttl SECONDS"));
    Ok(())
}

#[test]
fn vision_cli_requires_vision_mmproj_before_model_load() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "cli-vision-required");
    let audio_path = dir.join("audio.gguf");
    let missing_model = dir.join("missing-host.gguf");
    write_audio_gguf(&audio_path, &default_audio_opts(), vec![]);
    let listener = TcpListener::bind("127.0.0.1:0").map_err(io)?;
    let port = listener.local_addr().map_err(io)?.port().to_string();
    for (flag, value) in [("--vision-residency", "lazy"), ("--vision-idle-ttl", "0")] {
        let expected = format!("invalid argument: {flag} requires a vision --mmproj");
        for args in [vec![flag.to_string(), value.to_string()], vec![format!("{flag}={value}")]] {
            for projector in [None, Some(&audio_path)] {
                let mut command = std::process::Command::new(env!("CARGO_BIN_EXE_rustymetal"));
                command.args(["serve", "--cpu", "--host", "127.0.0.1", "--port", &port]).args(&args);
                if let Some(projector) = projector {
                    command.arg("--mmproj").arg(projector);
                }
                let result = command.arg(&missing_model).output().map_err(io)?;
                let stderr = String::from_utf8_lossy(&result.stderr);
                assert_eq!(result.status.code(), Some(2), "{stderr}");
                assert_eq!(stderr.lines().next(), Some(expected.as_str()));
            }
        }
    }
    Ok(())
}

#[test]
fn vision_headroom_counts_widened_projector_weights() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "f16-headroom");
    let (source, path) = (dir.join("original.gguf"), dir.join("f16.gguf"));
    write_tiny_vis_gguf(&source, 16);
    let header = rustymetal::gguf::parse_header_from_file(&source)?;
    let specs = header.tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: GgmlType::F16, dims: t.dims.clone() }).collect();
    let mut writer = GgufWriter::new(std::fs::File::create(&path).map_err(io)?, &header.metadata, specs)?;
    for t in &header.tensors {
        writer.write_tensor(&vec![0; t.nbytes / 2])?;
    }
    writer.finish()?;
    let store = vision::load_store_for_encoder(
        &path, Device::Cpu, ExecMode::Exact, (None, None), 16, &build_chat_omni_tokenizer(),
    )?;
    let eager = vision::media::MediaStore::with_encoder(0, 0, vision::VisionModel::load(&path, Device::Cpu)?);
    let widened = store.vision_projector_bytes();
    assert_eq!(widened, eager.vision_resident_bytes());
    drop(eager);
    let raw = rustymetal::preflight::estimate_weight_bytes(&path)?;
    assert!(widened > raw + 1);
    let cache = vision::DEFAULT_MEDIA_BUDGET as u64;
    let available = cache + raw + (widened - raw) / 2;
    configure_vision_with_headroom(&store, VisionResidency::LazyUnreserved, Duration::ZERO, move || Some(available))?;
    std::fs::remove_file(&path).map_err(io)?;
    let image = rustymetal::image::decode(&encode_24bit_bmp(24, 24))?;
    assert_eq!(store.encode_image(&image).err(), Some(Error::ResourceExhausted(format!(
        "mmproj: insufficient vision projector headroom (need {} bytes, available {available})", cache + widened,
    ))));
    assert_eq!(store.vision_residency(), VisionResidencySnapshot::default());
    Ok(())
}

#[test]
fn vision_reservation_counts_combined_and_separate_modality_headers() -> Result<()> {
    let dir = TmpPath::dir("lazy_mmproj", "modality-reservation");
    let (vis, aud, combined) = (dir.join("vis.gguf"), dir.join("aud.gguf"), dir.join("combined.gguf"));
    write_tiny_vis_gguf(&vis, 16);
    write_audio_gguf(&aud, &default_audio_opts(), vec![]);
    let [v, a] = [&vis, &aud].map(|path| rustymetal::gguf::parse_header_from_file(path).unwrap());
    let mut metadata = v.metadata;
    metadata.extend(a.metadata.into_iter().filter(|(key, _)| key.starts_with("clip.audio.") || key == "clip.has_audio_encoder"));
    let tensors: Vec<_> = v.tensors.iter().chain(&a.tensors).collect();
    let specs = tensors.iter().map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() }).collect();
    let mut writer = GgufWriter::new(std::fs::File::create(&combined).map_err(io)?, &metadata, specs)?;
    for tensor in tensors {
        writer.write_tensor(&vec![0; tensor.nbytes])?;
    }
    writer.finish()?;
    let vision_bytes = v.tensors.iter().map(|t| t.nbytes as u64).sum::<u64>();
    let audio_bytes = a.tensors.iter().map(|t| t.nbytes as u64).sum::<u64>()
        + (audio::MAX_AUDIO_TOKENS_PER_CLIP * 16 * 4) as u64;
    let tok = build_chat_omni_tokenizer();
    for (vision_path, audio_path) in [(Some(&vis), &aud), (Some(&combined), &combined), (None, &aud)] {
        let vision = vision_path.map(|path| {
            vision::load_store_for_encoder(path, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok)
        }).transpose()?;
        let store = audio::attach_to_store(vision.as_ref(), audio_path, Device::Cpu, ExecMode::Exact, 16, &tok)?;
        assert!(!store.is_vision_loaded() && !store.is_audio_loaded());
        for mode in [VisionResidency::Lazy, VisionResidency::Eager] {
            let reserves_vision = vision_path.is_some();
            assert_eq!(store.projector_reservation(mode), (
                audio_bytes + if reserves_vision { vision_bytes } else { 0 }, 1 + usize::from(reserves_vision),
            ));
        }
        assert_eq!(store.projector_reservation(VisionResidency::LazyUnreserved), (audio_bytes, 1));
    }
    Ok(())
}
