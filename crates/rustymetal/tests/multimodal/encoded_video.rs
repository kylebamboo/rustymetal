use crate::audio_encoder::{build_omni_tokenizer, write_tiny_causal_safetensors};
use crate::audio_fixture::{
    bits, build_tiny_causal, default_audio_opts, write_audio_gguf, write_tiny_vis_gguf,
};
use crate::tmp_path::TmpPath;
use rustymetal::embed::{self, EmbedOptions, EmbedPooling, MediaSpan};
use rustymetal::mmproj::Modality;
use rustymetal::video::EncodedVideo;
use rustymetal::vision::media::PendingImage;
use rustymetal::{Array, Device, ExecMode};
use std::path::Path;
use std::process::{Command, Output};

#[path = "../support/mjpeg_avi.rs"]
pub(super) mod fixture;

pub(super) const FIRST: &[u8] = include_bytes!("../fixtures/images/x_j_3x2_0.jpg");
pub(super) const SECOND: &[u8] = include_bytes!("../fixtures/images/x_j_3x2_1.jpg");

#[test]
fn encoded_video_rgb_order_and_exact_cpu_metal_cold_replay() {
    let dir = TmpPath::dir("encoded-video", "model");
    let proj = dir.join("vision.gguf");
    write_tiny_vis_gguf(&proj, 16);
    let tok = build_omni_tokenizer();
    let opts = EmbedOptions {
        pooling: EmbedPooling::Mean,
        dimensions: None,
        normalize: false,
    };
    let devices = if cfg!(target_os = "macos") {
        &[Device::Cpu, Device::Gpu][..]
    } else {
        &[Device::Cpu]
    };
    let subsampled = include_bytes!("../fixtures/images/j_420.jpg");
    let bytes = fixture::avi(67, 45, &[subsampled], &[]);
    let clip = EncodedVideo::parse(&bytes).unwrap();
    let expected = rustymetal::image::decode(subsampled).unwrap();
    clip.visit_frames(|i, rgb| {
        assert_eq!(i, 0);
        assert_eq!(rgb, expected);
        Ok(())
    })
    .unwrap();

    for &device in devices {
        let mut model = build_tiny_causal(device, Some(128));
        model.exec_mode = ExecMode::Exact;
        let store =
            rustymetal::vision::attach(&mut model, &tok, &proj, ExecMode::Exact, (None, None))
                .unwrap();
        let cold = rustymetal::vision::load_store_for_encoder(
            &proj,
            device,
            ExecMode::Exact,
            (None, None),
            16,
            &tok,
        )
        .unwrap();
        let project = |store: &rustymetal::vision::media::MediaStore,
                       mut pending: Vec<PendingImage>| {
            for p in &mut pending {
                store.ensure(p).unwrap();
            }
            let refs: Vec<&Array> = pending
                .iter()
                .map(|p| &p.entry.as_ref().unwrap().embeds)
                .collect();
            embed::concat_frame_embeds(&refs).unwrap()
        };
        let raw = tok
            .encode("hello <|vision_start|><|image_pad|><|vision_end|>", false)
            .unwrap();
        for samples in [&[FIRST][..], &[FIRST, SECOND]] {
            let bytes = fixture::avi(3, 2, samples, &[]);
            let clip = EncodedVideo::parse(&bytes).unwrap();
            let reference_pixels: Vec<_> = samples
                .iter()
                .map(|s| rustymetal::image::decode(s).unwrap())
                .collect();
            let mut visited = 0;
            clip.visit_frames(|i, rgb| {
                assert_eq!(i, visited);
                assert_eq!(rgb, reference_pixels[i]);
                visited += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(visited, samples.len());
            let n: usize = samples.iter().map(|s| store.plan(s).unwrap()).sum();
            assert_eq!(store.plan_encoded_video(&clip, 0).unwrap(), n);
            let (toks, locs) =
                embed::expand_vision_placeholders(&raw, store.marker_ids(), &[n], 128).unwrap();
            let (start, end) = locs[0];
            let readout = |embeds| {
                let span = [MediaSpan {
                    modality: Modality::Vision,
                    start,
                    end,
                    embeds,
                }];
                bits(&embed::embed_inputs_embeds(&model, &toks, &span, opts).unwrap())
            };

            let separate = samples
                .iter()
                .map(|s| store.prepare(s).unwrap().0)
                .collect::<Vec<_>>();
            let prepared = store.prepare_encoded_video(&clip, toks.len()).unwrap();
            for (avi, still) in prepared.iter().zip(&separate) {
                assert_eq!(
                    (avi.key, avi.handle, avi.n_tokens),
                    (still.key, still.handle, still.n_tokens)
                );
                assert_eq!(avi.image, still.image);
            }
            let cold_store = if samples.len() == 1 {
                rustymetal::vision::load_store_for_encoder(
                    &proj,
                    device,
                    ExecMode::Exact,
                    (None, None),
                    16,
                    &tok,
                )
                .unwrap()
            } else {
                cold.clone()
            };
            assert!(cold_store.is_empty());
            let expected = project(&store, separate);
            let warm_rows = project(&store, prepared);
            let cold_rows = project(
                &cold_store,
                cold_store.prepare_encoded_video(&clip, toks.len()).unwrap(),
            );
            assert_eq!(expected.shape()[0], n);
            assert_eq!(
                bits(&cold_rows.to_vec().unwrap()),
                bits(&expected.to_vec().unwrap())
            );
            assert_eq!(
                bits(&warm_rows.to_vec().unwrap()),
                bits(&expected.to_vec().unwrap())
            );
            assert_eq!(readout(&cold_rows), readout(&expected), "{device:?} cold");
            assert_eq!(readout(&warm_rows), readout(&expected), "{device:?} warm");
            if samples.len() == 2 {
                let reversed = project(
                    &store,
                    samples
                        .iter()
                        .rev()
                        .map(|s| store.prepare(s).unwrap().0)
                        .collect(),
                );
                assert_ne!(
                    bits(&expected.to_vec().unwrap()),
                    bits(&reversed.to_vec().unwrap()),
                    "distinct frame order"
                );
            }
        }
    }
}

fn cli(model: &Path, projector: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .args(["embed", "--cpu", "--json", "--mmproj"])
        .arg(projector)
        .args(args)
        .arg(model)
        .output()
        .unwrap()
}

#[test]
fn encoded_video_cli_equals_form_parity_and_header_only_refusals() {
    let dir = TmpPath::dir("encoded-video", "cli");
    let video = dir.join("clip.data"); // format detected from the handle, independent of its name
    let still1 = dir.join("first.jpg");
    let still2 = dir.join("second.jpg");
    std::fs::write(&video, fixture::avi(3, 2, &[FIRST, SECOND], &[])).unwrap();
    std::fs::write(&still1, FIRST).unwrap();
    std::fs::write(&still2, SECOND).unwrap();
    let proj = dir.join("vision.gguf");
    let wrong = dir.join("wrong.gguf");
    let audio = dir.join("audio.gguf");
    write_tiny_vis_gguf(&proj, 16);
    write_tiny_vis_gguf(&wrong, 32);
    write_audio_gguf(&audio, &default_audio_opts(), Vec::new());
    let model = dir.join("model");
    write_tiny_causal_safetensors(&model, Some(128));
    let encoded = video.to_str().unwrap();
    let stills = format!("{},{}", still1.display(), still2.display());
    let equals = format!("--video-frames={encoded}");
    let baseline = cli(&model, &proj, &["--video-frames", &stills]);
    assert!(baseline.status.success(), "{:?}", baseline);
    for args in [&["--video-frames", encoded][..], &[&equals]] {
        let result = cli(&model, &proj, args);
        assert!(result.status.success(), "{:?}", result);
        assert_eq!(result.stdout, baseline.stdout);
    }
    // A valid JPEG APP segment can contain the bytes of an MP4 box tag.
    let mut jpeg_with_app = b"\xff\xd8\xff\xefftyp".to_vec();
    jpeg_with_app.resize(4 + usize::from(u16::from_be_bytes(*b"ft")), 0);
    jpeg_with_app.extend_from_slice(&FIRST[2..]);
    std::fs::write(&still1, jpeg_with_app).unwrap();
    let with_app = cli(&model, &proj, &["--video-frames", &stills]);
    assert!(with_app.status.success(), "{with_app:?}");
    assert_eq!(with_app.stdout, baseline.stdout);
    let rejected = cli(&model, &proj, &["--image", encoded]);
    assert!(!rejected.status.success() && rejected.stdout.is_empty());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("image format"));

    let small = dir.join("small");
    write_tiny_causal_safetensors(&small, Some(4));
    std::fs::remove_file(small.join("model.safetensors")).unwrap();
    for (projector, expected) in [
        (&proj, "exceeds max_position_embeddings 4"),
        (&wrong, "vision projection_dim 32 != model hidden_size 16"),
        (
            &audio,
            "image input is not supported - hint: if this is unexpected, you may need to provide the mmproj",
        ),
    ] {
        let result = cli(&small, projector, &[&equals]);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success() && result.stdout.is_empty() && stderr.contains(expected),
            "{stderr}"
        );
    }
    for modifier in ["--image-min-tokens", "--image-max-tokens"] {
        let result = cli(&small, &audio, &[&equals, modifier, "4"]);
        let stderr = String::from_utf8_lossy(&result.stderr);
        assert!(
            !result.status.success()
                && result.stdout.is_empty()
                && stderr
                    .contains("--image-min-tokens / --image-max-tokens need a vision --mmproj"),
            "{stderr}"
        );
    }
    let encoder = dir.join("encoder");
    std::fs::create_dir(&encoder).unwrap();
    std::fs::copy(model.join("tokenizer.json"), encoder.join("tokenizer.json")).unwrap();
    std::fs::write(
        encoder.join("config.json"),
        r#"{
        "model_type":"bert","hidden_size":16,"num_hidden_layers":1,
        "num_attention_heads":2,"vocab_size":32,"max_position_embeddings":4
    }"#,
    )
    .unwrap();
    let result = cli(&encoder, &proj, &[&equals]);
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        !result.status.success()
            && result.stdout.is_empty()
            && stderr.contains("exceeds max_position_embeddings 4"),
        "{stderr}"
    );
}
