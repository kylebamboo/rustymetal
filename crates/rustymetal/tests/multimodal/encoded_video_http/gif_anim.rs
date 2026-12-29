use super::*;
use crate::audio_encoder::write_tiny_causal_safetensors;
use rustymetal::video::EncodedVideo;
use std::process::Command;

// Independent 3x2 truecolor PNGs with a red background and one green pixel in frame 1.
const FIRST_PNG: &[u8] =
    b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x03\
    \x00\x00\x00\x02\x08\x02\x00\x00\x00\x12\x16\xf1\x4d\x00\x00\x00\x10\x49\x44\x41\
    \x54\x78\x9c\x63\xd8\xa7\x6c\x04\x41\x0c\x70\x16\x00\x43\xd0\x06\x73\x89\x9f\x24\
    \x8a\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";
const SECOND_PNG: &[u8] =
    b"\x89\x50\x4e\x47\x0d\x0a\x1a\x0a\x00\x00\x00\x0d\x49\x48\x44\x52\x00\x00\x00\x03\
    \x00\x00\x00\x02\x08\x02\x00\x00\x00\x12\x16\xf1\x4d\x00\x00\x00\x15\x49\x44\x41\
    \x54\x78\x9c\x63\xd8\xa7\x6c\x24\x77\xc9\x06\x48\x32\x00\x31\x04\x01\x00\x44\x9d\
    \x06\x8c\x72\x73\x26\x12\x00\x00\x00\x00\x49\x45\x4e\x44\xae\x42\x60\x82";

#[test]
fn encoded_video_gif_http_exact_cpu_metal_matches_composited_pngs() {
    let dir = TmpPath::dir("encoded-video-gif", "http");
    let projector = dir.join("vision.gguf");
    write_tiny_vis_gguf(&projector, 16);
    let gif = gif_fixture::gif(3, 2, 2);
    let inline = format!("data:image/gif;base64,{}", b64_bytes(&gif));
    let pngs =
        [FIRST_PNG, SECOND_PNG].map(|bytes| format!("data:image/png;base64,{}", b64_bytes(bytes)));
    let reference = [FIRST_PNG, SECOND_PNG].map(|bytes| rustymetal::image::decode(bytes).unwrap());
    EncodedVideo::parse(&gif)
        .unwrap()
        .visit_frames(|i, frame| {
            assert_eq!(frame, reference[i]);
            Ok(())
        })
        .unwrap();
    let devices = if cfg!(target_os = "macos") {
        &[Device::Cpu, Device::Gpu][..]
    } else {
        &[Device::Cpu]
    };
    let shorthand = format!(r#"{{"text":"hello","video_frames":["{inline}"]}}"#);
    let ordered_pngs = format!(
        r#"{{"text":"hello","video_frames":["{}","{}"]}}"#,
        pngs[0], pngs[1]
    );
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
                let server = start();
                let actual = embedding_bits(server.0, path, &shorthand);
                let expected = embedding_bits(server.0, path, &ordered_pngs);
                assert_eq!(actual, expected, "{device:?} {path} cold GIF parity");
                for field in ["video_frames", "frames"] {
                    let typed = format!(
                        r#"[{{"type":"text","text":"hello"}},{{"type":"video_frames","{field}":[{{"url":"{inline}"}}]}}]"#
                    );
                    assert_eq!(
                        embedding_bits(server.0, path, &typed),
                        expected,
                        "{device:?} {path} warm {field}"
                    );
                }
                drop(server);
                // The replay must reproject the GIF frames in a fresh MediaStore.
                let replay = embedding_bits(start().0, path, &shorthand);
                assert_eq!(replay, actual, "{device:?} {path} cold GIF replay");
                assert_eq!(
                    replay, expected,
                    "{device:?} {path} cold replay PNG parity"
                );
                all.push(actual);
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
fn encoded_video_gif_cache_domain_includes_frame_zero_and_replay_is_stable() {
    use rustymetal::sha256::sha256;

    let dir = TmpPath::dir("encoded-video-gif", "cache");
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
    let bytes = gif_fixture::gif(3, 2, 2);
    let clip = EncodedVideo::parse(&bytes).unwrap();
    let (still, ids) = store.prepare(&bytes).unwrap();
    let frame_keys = store.prepare_encoded_video(&clip, 0).unwrap();
    assert_eq!(still.key, sha256(&bytes));
    assert_ne!(frame_keys[0].handle, still.handle);
    assert_ne!(frame_keys[1].handle, frame_keys[0].handle);
    assert_ne!(frame_keys[0].image.pixels, still.image.pixels);
    for (i, (frame, png)) in frame_keys.iter().zip([FIRST_PNG, SECOND_PNG]).enumerate() {
        let hash_input = [
            b"rmx-gif-anim-frame-v1\0".as_slice(),
            &still.key,
            &(i as u32).to_le_bytes(),
        ]
        .concat();
        assert_eq!(frame.key, sha256(&hash_input));
        assert_eq!(frame.image, store.prepare(png).unwrap().0.image);
    }
    assert_eq!(store.prepare(&bytes).unwrap().1, ids);
    let replay = store.prepare_encoded_video(&clip, 0).unwrap();
    for (before, after) in frame_keys.iter().zip(replay) {
        assert_eq!(
            (before.key, before.handle, &before.image),
            (after.key, after.handle, &after.image)
        );
    }
}

#[test]
fn encoded_video_gif_cli_exact_animation_and_legacy_stills() {
    let dir = TmpPath::dir("encoded-video-gif", "cli");
    let projector = dir.join("vision.gguf");
    let model = dir.join("model");
    write_tiny_vis_gguf(&projector, 16);
    write_tiny_causal_safetensors(&model, Some(128));
    let pairs = [
        ("clip.gif", gif_fixture::gif(3, 2, 2)),
        ("still.gif", gif_fixture::gif(3, 2, 1)),
        (
            "tail.gif",
            [gif_fixture::gif(3, 2, 1), vec![0x2c, 0x2c]].concat(),
        ),
        ("first.png", FIRST_PNG.to_vec()),
        ("second.png", SECOND_PNG.to_vec()),
    ];
    for (name, data) in pairs {
        std::fs::write(dir.join(name), data).unwrap();
    }
    let run = |args: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .current_dir(&*dir)
            .args([
                "embed",
                "--cpu",
                "--exact",
                "--json",
                "--mmproj",
                "vision.gguf",
            ])
            .args(args)
            .arg(&model)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        out.stdout
    };
    let pngs = run(&["--video-frames", "first.png,second.png"]);
    assert_eq!(run(&["--video-frames", "clip.gif"]), pngs);
    assert_eq!(run(&["--video-frames=clip.gif"]), pngs);
    let stills = run(&["--video-frames", "still.gif,still.gif"]);
    assert_eq!(run(&["--video-frames=still.gif,tail.gif"]), stills);
    assert_eq!(
        run(&["--image", "clip.gif"]),
        run(&["--image", "still.gif"])
    );

    let small = dir.join("small");
    write_tiny_causal_safetensors(&small, Some(3));
    std::fs::remove_file(small.join("model.safetensors")).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
        .current_dir(&*dir)
        .args([
            "embed",
            "--cpu",
            "--mmproj",
            "vision.gguf",
            "--video-frames=clip.gif",
        ])
        .arg(small)
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("exceeds max_position_embeddings 3"),
        "{stderr}"
    );
}
