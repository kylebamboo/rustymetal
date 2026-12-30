use super::apng_fixture::{BLUE, GREEN, RED, fallback_apng, rgb_png};
use super::*;
use crate::audio_encoder::write_tiny_causal_safetensors;
use rustymetal::video::EncodedVideo;
use std::process::Command;

fn png_canvases() -> [Vec<u8>; 3] {
    let mut second = [GREEN; 6];
    second[1] = BLUE;
    [
        rgb_png(3, 2, &[RED; 6]),
        rgb_png(3, 2, &[GREEN; 6]),
        rgb_png(3, 2, &second),
    ]
}

fn uri(mime: &str, bytes: &[u8]) -> String {
    format!("data:image/{mime};base64,{}", b64_bytes(bytes))
}

fn input(uris: &[String]) -> String {
    format!(r#"{{"text":"hello","video_frames":{uris:?}}}"#)
}

#[test]
fn encoded_video_apng_http_exact_cpu_metal_matches_composited_pngs_and_cold_replay() {
    let dir = TmpPath::dir("encoded-video-apng", "http");
    let projector = dir.join("vision.gguf");
    write_tiny_vis_gguf(&projector, 16);
    let one = fallback_apng(1);
    let two = fallback_apng(2);
    let pngs = png_canvases().map(|bytes| uri("png", &bytes));
    let ordered = input(&pngs[1..]);
    let first = input(&pngs[1..2]);
    let still = input(&pngs[..1]);
    let one_explicit = input(&[uri("apng", &one)]);
    let one_png = input(&[uri("png", &one)]);
    let devices: &[_] = if cfg!(target_os = "macos") {
        &[Device::Cpu, Device::Gpu]
    } else {
        &[Device::Cpu]
    };
    let mut cpu = None;
    for &device in devices {
        let servers: [(&dyn Fn() -> Server, &[&str]); 3] = [
            (
                &|| Server::start(causal(device, Some(&projector)), serve_config(true)),
                &["/v1/embeddings", "/embeddings"],
            ),
            (
                &|| router(causal(device, Some(&projector)), true),
                &["/v1/embeddings", "/embeddings"],
            ),
            (
                &|| encoder(device, &projector),
                &["/v1/embeddings", "/embeddings", "/api/embed"],
            ),
        ];
        let mut all = Vec::new();
        for (start, paths) in servers {
            for &path in paths {
                let expected = {
                    let server = start();
                    let expected = embedding_bits(server.0, path, &ordered);
                    let first = embedding_bits(server.0, path, &first);
                    let still = embedding_bits(server.0, path, &still);
                    (expected, first, still)
                };
                for mime in ["png", "apng"] {
                    let inline = uri(mime, &two);
                    let shorthand = input(std::slice::from_ref(&inline));
                    let typed = format!(
                        r#"[{{"type":"text","text":"hello"}},{{"type":"video_frames","frames":[{{"url":"{inline}"}}]}}]"#
                    );
                    let server = start();
                    let actual = embedding_bits(server.0, path, &shorthand);
                    assert_eq!(actual, expected.0, "{device:?} {path} {mime} cold");
                    assert_eq!(embedding_bits(server.0, path, &typed), expected.0);
                    assert_eq!(embedding_bits(server.0, path, &one_png), expected.2);
                    assert_eq!(embedding_bits(server.0, path, &one_explicit), expected.1);
                    drop(server);
                    assert_eq!(
                        embedding_bits(start().0, path, &shorthand),
                        expected.0,
                        "{device:?} {path} {mime} cold replay"
                    );
                    all.push(actual);
                }
            }
        }
        if let Some(cpu) = &cpu {
            assert_eq!(&all, cpu, "Exact CPU and Metal embedding bits");
        } else {
            cpu = Some(all);
        }
    }
}

#[test]
fn encoded_video_apng_cache_domain_includes_frame_zero() {
    use rustymetal::sha256::sha256;

    let dir = TmpPath::dir("encoded-video-apng", "cache");
    let projector = dir.join("vision.gguf");
    write_tiny_vis_gguf(&projector, 16);
    let store = rustymetal::vision::load_store_for_encoder(
        &projector,
        Device::Cpu,
        ExecMode::Exact,
        (None, None),
        16,
        &build_chat_omni_tokenizer(),
    )
    .unwrap();
    let pngs = png_canvases();
    for count in [1, 2] {
        let bytes = fallback_apng(count);
        let clip = EncodedVideo::parse(&bytes).unwrap();
        let (still, ids) = store.prepare(&bytes).unwrap();
        assert_eq!(still.key, sha256(&bytes));
        assert_eq!(still.image, store.prepare(&pngs[0]).unwrap().0.image);
        let frames = store.prepare_encoded_video(&clip, 0).unwrap();
        assert_ne!(frames[0].key, still.key);
        assert_ne!(frames[0].handle, still.handle);
        assert_ne!(frames[0].image.pixels, still.image.pixels);
        for (i, frame) in frames.iter().enumerate() {
            assert_eq!(
                frame.key,
                sha256(
                    &[
                        b"rmx-apng-anim-frame-v1\0".as_slice(),
                        &still.key,
                        &(i as u32).to_le_bytes(),
                    ]
                    .concat()
                )
            );
            assert_eq!(frame.image, store.prepare(&pngs[i + 1]).unwrap().0.image);
        }
        assert_eq!(store.prepare(&bytes).unwrap().1, ids);
        for (before, after) in frames
            .iter()
            .zip(store.prepare_encoded_video(&clip, 0).unwrap())
        {
            assert_eq!(
                (before.key, before.handle, &before.image),
                (after.key, after.handle, &after.image)
            );
        }
    }
}

#[test]
fn encoded_video_apng_cli_exact_canvases_and_legacy_stills() {
    let dir = TmpPath::dir("encoded-video-apng", "cli");
    let projector = dir.join("vision.gguf");
    let model = dir.join("model");
    write_tiny_vis_gguf(&projector, 16);
    write_tiny_causal_safetensors(&model, Some(128));
    let [red, first, second] = png_canvases();
    for (name, data) in [
        ("clip.png", fallback_apng(2)),
        ("one.png", fallback_apng(1)),
        ("red.png", red),
        ("first.png", first),
        ("second.png", second),
    ] {
        std::fs::write(dir.join(name), data).unwrap();
    }
    let run = |device, args: &[&str]| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        command
            .current_dir(&*dir)
            .args(["embed", "--exact", "--json", "--mmproj", "vision.gguf"]);
        if device == Device::Cpu {
            command.arg("--cpu");
        }
        let out = command.args(args).arg(&model).output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let json = rustymetal::json::parse_bytes(&out.stdout).unwrap();
        json.as_array()
            .unwrap()
            .iter()
            .map(|row| {
                let bits: Vec<_> = row
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|number| {
                        let value = number.as_f64().unwrap() as f32;
                        assert!(value.is_finite());
                        value.to_bits()
                    })
                    .collect();
                assert_eq!(bits.len(), 16);
                bits
            })
            .collect::<Vec<_>>()
    };
    let devices: &[_] = if cfg!(target_os = "macos") {
        &[Device::Cpu, Device::Gpu]
    } else {
        &[Device::Cpu]
    };
    let mut cpu = None;
    for &device in devices {
        let expected = run(device, &["--video-frames", "first.png,second.png"]);
        assert_eq!(run(device, &["--video-frames", "clip.png"]), expected);
        assert_eq!(run(device, &["--video-frames=clip.png"]), expected);
        assert_eq!(
            run(device, &["--video-frames", "one.png,red.png"]),
            run(device, &["--video-frames=red.png,red.png"]),
        );
        assert_eq!(
            run(device, &["--image", "clip.png"]),
            run(device, &["--image", "red.png"])
        );
        if let Some(cpu) = &cpu {
            assert_eq!(&expected, cpu);
        } else {
            cpu = Some(expected);
        }
    }
}
