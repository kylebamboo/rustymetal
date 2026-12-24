//! Request admission, WAV validation, and the shared media cache at the embedding boundary.

use super::audio_encoder::{
    AudioFixtureOpts, b64_bytes, build_omni_tokenizer, build_tiny_causal, build_tiny_eurobert,
    http_req, write_audio_gguf, write_tiny_causal_safetensors, write_tiny_vis_gguf,
};
use super::qwen4_vision::tiny_qwen4;
use crate::tmp_path::TmpPath;
use rustymetal::audio::{MAX_SAMPLES, MAX_WAV_BYTES, encode_pcm16_wav_16k};
use rustymetal::bert::Pooling;
use rustymetal::encoder::EncoderModel;
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, Value};
use rustymetal::json::{Json, parse};
use rustymetal::nn::LlamaModel;
use rustymetal::serve::{ServeConfig, serve_encoder_with_vision, serve_with_listener};
use rustymetal::vision::ImageEmbedding;
use rustymetal::vision::media::{AUDIO_BIT, MediaStore, NO_PROJECTOR, start_handle};
use rustymetal::{Array, Device, ExecMode};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};

const HIDDEN: usize = 16;
const CONTEXT: usize = 64;

fn write_projector(path: &Path) {
    write_audio_gguf(
        path,
        &AudioFixtureOpts {
            n_embd: HIDDEN,
            n_head: 2,
            n_ff: 32,
            proj_dim: HIDDEN,
            n_window: 100,
            stack_factor: 2,
            conv_ty: GgmlType::F32,
            lin_ty: GgmlType::F32,
            with_pos_embd: false,
            with_k_bias: false,
            mlp_proj: true,
            use_gelu_erf: true,
        },
        vec![],
    );
}

fn load_audio_store(path: &Path, existing: Option<&Arc<MediaStore>>) -> Arc<MediaStore> {
    rustymetal::audio::attach_to_store(
        existing,
        path,
        Device::Cpu,
        ExecMode::Exact,
        HIDDEN,
        &build_omni_tokenizer(),
    )
    .unwrap()
}

fn serve_config() -> ServeConfig {
    ServeConfig {
        ctx_size: CONTEXT,
        default_pooling: Some(Pooling::Last),
        ..Default::default()
    }
}

fn run_causal<T>(model: LlamaModel, request: impl FnOnce(SocketAddr) -> T) -> T {
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let (tx, rx) = mpsc::channel();
    let cfg = ServeConfig {
        slots: 0,
        embeddings_only: true,
        ..serve_config()
    };
    let thread = std::thread::spawn(move || {
        serve_with_listener(listener, &model, &build_omni_tokenizer(), cfg, Some(tx))
            .unwrap()
            .1
            .unwrap();
    });
    let handle = rx.recv().unwrap();
    let replies = request(handle.local_addr());
    handle.shutdown();
    thread.join().unwrap();
    replies
}

fn embeddings(addr: SocketAddr, body: &str) -> (u16, Json) {
    let (status, body) = http_req(addr, "POST", "/v1/embeddings", body);
    (status, parse(&body).unwrap())
}

fn audio_request(uri: &str) -> String {
    format!(r#"{{"add_special":false,"input":{{"audio_url":{{"url":"{uri}"}}}}}}"#)
}

fn assert_error((status, body): (u16, Json), kind: &str, message: &str) {
    assert_eq!(status, 400, "{body:?}");
    let err = body.get("error").unwrap();
    assert_eq!(
        err.get("type").and_then(Json::as_str),
        Some(kind),
        "{body:?}"
    );
    assert_eq!(
        err.get("message").and_then(Json::as_str),
        Some(message),
        "{body:?}"
    );
}

#[test]
fn causal_host_admission_precedes_position_metadata_and_wav_planning() {
    let dir = TmpPath::dir("embed-wav", "admission");
    let projector = dir.join("audio.gguf");
    write_projector(&projector);
    let wav = encode_pcm16_wav_16k(&[0.0; 1600]);
    let good = audio_request(&format!("data:audio/wav;base64,{}", b64_bytes(&wav)));
    let truncated = audio_request("data:audio/wav;base64,UklGRg==");

    let q4 = dir.join("qwen4.gguf");
    let md = vec![(
        "qwen4exp.rope.dimension_sections".into(),
        Value::Array(ArrayValue::U32(vec![3, 3, 2, 0])),
    )];
    tiny_qwen4::write(&q4, &md).unwrap();
    for max_pos in [None, Some(0)] {
        let mut model = Gguf::open(&q4, Device::Cpu).unwrap().load_model().unwrap();
        model.max_position_embeddings = max_pos;
        let reply = run_causal(model, |addr| embeddings(addr, &truncated));
        assert_error(
            reply,
            "invalid_request_error",
            "unsupported: hidden_from_embeds is only supported on standard Llama/Qwen decoder stacks in Slice 1",
        );
    }

    let mut missing = build_tiny_causal(Device::Cpu, None);
    missing.media = Some(load_audio_store(&projector, None));
    let reply = run_causal(missing, |addr| embeddings(addr, &truncated));
    assert_error(
        reply,
        "invalid_request_error",
        "multimodal causal embedding requires positive max_position_embeddings metadata",
    );

    let mut zero = build_tiny_causal(Device::Cpu, Some(0));
    zero.media = Some(load_audio_store(&projector, None));
    let reply = run_causal(zero, |addr| embeddings(addr, &good));
    assert_error(
        reply,
        "context_length_exceeded",
        "invalid argument: multimodal sequence length 4 exceeds max_position_embeddings 0",
    );
}

#[test]
fn cli_rejects_zero_positions_for_each_media_option_before_opening_paths() {
    let dir = TmpPath::dir("embed-wav", "cli");
    let audio = dir.join("audio.gguf");
    let vision = dir.join("vision.gguf");
    write_projector(&audio);
    write_tiny_vis_gguf(&vision, HIDDEN);
    let zero = dir.join("zero");
    let valid = dir.join("valid");
    write_tiny_causal_safetensors(&zero, Some(0));
    write_tiny_causal_safetensors(&valid, Some(CONTEXT));
    let missing = dir.join("missing-media");
    let run = |model: &Path, projector: &Path, flags: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        command
            .args(["embed", "--cpu", "--allow-mmproj-mismatch", "--mmproj"])
            .arg(projector);
        for flag in flags {
            command.arg(flag).arg(&missing);
        }
        let output = command.arg(model).output().unwrap();
        assert!(!output.status.success());
        assert!(
            output.stdout.is_empty(),
            "rejected media must not emit embeddings"
        );
        String::from_utf8(output.stderr).unwrap()
    };
    for (flag, projector) in [
        ("--audio", &audio),
        ("--image", &vision),
        ("--video-frames", &vision),
    ] {
        let err = run(&zero, projector, &[flag]);
        assert!(
            err.contains("max_position_embeddings 0 must be a positive integer"),
            "{flag}: {err}"
        );
        assert!(!err.contains("missing-media"), "{flag}: {err}");
        let err = run(&valid, projector, &[flag]);
        assert!(
            err.contains("missing-media") && err.contains("No such file"),
            "{flag}: {err}"
        );
    }
    let err = run(&zero, &audio, &["--audio", "--video-frames"]);
    assert!(
        err.contains(
            "pass either --image/--video-frames or --audio per embed invocation, not both"
        ),
        "{err}"
    );
}

#[test]
fn audio_http_refuses_bad_wavs_uris_and_missing_mixed_modality_projector() {
    let projector = TmpPath::new("embed-wav", "audio.gguf");
    write_projector(&projector);
    let mut wav = encode_pcm16_wav_16k(&[0.0; 1600]);
    let good_b64 = b64_bytes(&wav);
    wav.pop();
    let truncated = b64_bytes(&wav);
    let long = b64_bytes(&encode_pcm16_wav_16k(&vec![0.0; MAX_SAMPLES + 1]));
    let mixed = r#"{"input":[{"type":"audio_url","audio_url":"data:audio/wav;base64,UklGRg=="},{"type":"image_url","image_url":"data:image/bmp;base64,Qk0="}]}"#;
    let cases = [
        (audio_request(&format!("data:audio/wav;base64,{truncated}")), "malformed input: wav: truncated chunk".into()),
        (audio_request("data:audio/wav;base64,AAAA!"), "invalid argument: Invalid base64 value: invalid base64 character".into()),
        (audio_request("data:audio/wav;base64"), "invalid argument: Invalid uri-encoded base64 value".into()),
        (audio_request("data:audio/mpeg;base64,AAAA"), "invalid argument: unsupported audio URI format: data:audio/mpeg;base64 (expected data:audio/wav;base64,...)".into()),
        (
            audio_request(&format!("data:audio/wav;base64,{long}")),
            format!("invalid argument: audio: {} samples exceeds the limit ({MAX_SAMPLES} samples, 30 s at 16000 Hz)", MAX_SAMPLES + 1),
        ),
        (mixed.into(), NO_PROJECTOR.into()),
    ];
    let run = |addr| {
        let errors = cases
            .iter()
            .map(|(body, _)| embeddings(addr, body))
            .collect::<Vec<_>>();
        let canonical = embeddings(
            addr,
            &audio_request(&format!("data:audio/wav;base64,{good_b64}")),
        );
        let alias = embeddings(
            addr,
            &audio_request(&format!("data:audio/x-wav;base64,{good_b64}")),
        );
        (errors, canonical, alias)
    };

    let mut causal = build_tiny_causal(Device::Cpu, Some(CONTEXT));
    causal.media = Some(load_audio_store(&projector, None));
    let causal_replies = run_causal(causal, |addr| {
        // This valid WAV plus trailing bytes exceeds the decoded cap by one byte while staying
        // below the HTTP body cap and close enough to exercise the post-base64 size check.
        let mut oversized = encode_pcm16_wav_16k(&[0.0; 1600]);
        oversized.resize(MAX_WAV_BYTES + 1, 0);
        let reply = embeddings(
            addr,
            &audio_request(&format!("data:audio/wav;base64,{}", b64_bytes(&oversized))),
        );
        (reply, run(addr))
    });
    assert_error(
        causal_replies.0,
        "invalid_request_error",
        &format!(
            "invalid argument: audio: input size {} bytes exceeds limit ({MAX_WAV_BYTES} bytes)",
            MAX_WAV_BYTES + 1
        ),
    );

    let store = load_audio_store(&projector, None);
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let stop = Arc::clone(&shutdown);
    let thread = std::thread::spawn(move || {
        serve_encoder_with_vision(
            EncoderModel::Bert(build_tiny_eurobert(Device::Cpu, CONTEXT)),
            build_omni_tokenizer(),
            serve_config(),
            Some(store),
            listener,
            stop,
        )
        .unwrap();
    });
    let encoder_replies = run(addr);
    shutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    thread.join().unwrap();

    for (errors, (status, base), (alias_status, alias)) in [causal_replies.1, encoder_replies] {
        for (reply, (_, expected)) in errors.into_iter().zip(&cases) {
            assert_error(reply, "invalid_request_error", expected);
        }
        assert_eq!((status, alias_status), (200, 200), "{base:?} {alias:?}");
        let rows = base.get("data").unwrap().as_array().unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(
            rows[0].get("embedding").unwrap().as_array().unwrap().len(),
            HIDDEN
        );
        assert_eq!(
            base.get("data").unwrap().to_json(),
            alias.get("data").unwrap().to_json()
        );
    }
}

#[test]
fn audio_rows_share_lru_and_keep_handles_isolated_from_same_digest_vision_rows() {
    let projector = TmpPath::new("embed-wav", "audio.gguf");
    write_projector(&projector);
    let mut wav_b = encode_pcm16_wav_16k(&[0.0; 1600]);
    let wav_a = wav_b.clone();
    // The extra byte is outside the RIFF extent. It changes the cache key without changing PCM.
    wav_b.push(0);
    let tokens = 2;
    let store = Arc::new(MediaStore::new(11, 2 * tokens * HIDDEN * size_of::<f32>()));
    load_audio_store(&projector, Some(&store));
    let (mut a, a_ids) = store.prepare_audio(&wav_a).unwrap();
    let a_handle = a.handle;
    assert_eq!(a_ids.len(), tokens);
    assert_eq!(start_handle(a_ids[0]), Some(a_handle));
    assert_eq!(a_handle & AUDIO_BIT, AUDIO_BIT);
    store.ensure_audio(&mut a).unwrap();
    let expected = a.entry.as_ref().unwrap().embeds.to_bits().unwrap();

    let vision = || {
        Ok(ImageEmbedding {
            embeds: Array::from_slice(&[7.0f32; 2 * HIDDEN], &[tokens, HIDDEN], Device::Cpu)?,
            nx: tokens,
            ny: 1,
        })
    };
    let image = store.get_or_encode(a.key, vision).unwrap();
    let vision_handle = image.handle;
    assert_eq!(vision_handle & AUDIO_BIT, 0);
    assert_eq!(image.embeds.to_vec().unwrap(), vec![7.0; tokens * HIDDEN]);
    drop(image);

    let (mut b, b_ids) = store.prepare_audio(&wav_b).unwrap();
    let b_handle = b.handle;
    assert_ne!(a_handle, b_handle);
    store.ensure_audio(&mut b).unwrap();
    assert_eq!(store.len(), 2);
    assert!(
        store.get(vision_handle).is_err(),
        "audio insertion should evict unpinned vision"
    );
    assert!(Arc::ptr_eq(
        a.entry.as_ref().unwrap(),
        &store.get(a_handle).unwrap()
    ));
    drop(b);

    let key = a.key;
    drop(a);
    let (mut a_hit, _) = store.prepare_audio(&wav_a).unwrap();
    store.ensure_audio(&mut a_hit).unwrap();
    drop(a_hit);
    // A is now the more recently used audio row. Vision insertion evicts B, and must never
    // resolve the same digest to the audio entry.
    let image = store.get_or_encode(key, vision).unwrap();
    assert_eq!(image.handle, vision_handle);
    assert!(
        store.get(b_handle).is_err(),
        "older unpinned audio should be evicted"
    );
    assert_eq!(
        store.get(a_handle).unwrap().embeds.to_bits().unwrap(),
        expected
    );

    let (mut b_again, ids) = store.prepare_audio(&wav_b).unwrap();
    assert_eq!((b_again.handle, ids), (b_handle, b_ids));
    store.ensure_audio(&mut b_again).unwrap();
    assert_eq!(b_again.entry.unwrap().embeds.to_bits().unwrap(), expected);
    assert!(Arc::ptr_eq(&image, &store.get(vision_handle).unwrap()));
    assert_eq!(store.len(), 2);
}
