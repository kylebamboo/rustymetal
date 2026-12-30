use super::audio_fixture::{
    build_chat_omni_tokenizer, build_tiny_causal, default_audio_opts, encode_24bit_bmp,
    encode_f32_wav_16k, write_audio_gguf, write_tiny_vis_gguf,
};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::{Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::{Device, Error, ExecMode, Result, audio, vision, weight_file_mappings_created};
use std::path::Path;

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
