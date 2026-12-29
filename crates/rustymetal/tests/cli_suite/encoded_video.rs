use crate::{MISSING, TmpPath, run_code};
use std::process::Command;

#[test]
fn encoded_video_refusals_precede_model_load_and_keep_embed_mutexes() {
    let dir = TmpPath::dir("encoded-video", "cli-matrix");
    let clip = dir.join("bad.data");
    std::fs::write(&clip, b"RIFF\xff\xff\xff\xffAVI ").unwrap();
    let path = clip.to_str().unwrap();
    let list = format!("--video-frames={path},extra.jpg");
    let equals = format!("--video-frames={path}");
    let base = ["embed", "--cpu", "--mmproj", MISSING, MISSING];
    let cases = [
        (
            &["--video-frames"][..],
            "--video-frames needs one or more paths",
        ),
        (
            &["--video-frames="][..],
            "--video-frames contains an empty frame path",
        ),
        (
            &["--video-frames", path][..],
            "video: malformed AVI container",
        ),
        (&[equals.as_str()][..], "video: malformed AVI container"),
        (
            &[list.as_str()][..],
            "video: encoded video cannot be combined with additional --video-frames entries",
        ),
        (
            &[&equals, "--image", path][..],
            "pass either --image or --video-frames per embed invocation, not both",
        ),
        (
            &[&equals, "--audio", path][..],
            "pass either --image/--video-frames or --audio per embed invocation, not both",
        ),
    ];
    for (extra, message) in cases {
        let (code, stdout, stderr) = run_code(&[&base[..], extra].concat());
        assert_ne!(code, Some(0));
        assert!(
            stdout.is_empty() && stderr.contains(message),
            "{extra:?}: {stderr}"
        );
    }
    let (_, _, err) = run_code(&["embed", MISSING, &equals]);
    assert!(err.contains("image input is not supported - hint: if this is unexpected, you may need to provide the mmproj"));
    let container = dir.join("mp4.data");
    std::fs::write(&container, b"\0\0\0\x18ftypmp42").unwrap();
    let (_, _, err) =
        run_code(&[&base[..], &["--video-frames", container.to_str().unwrap()]].concat());
    assert!(
        err.contains("video: expected AVI with one baseline MJPEG stream or GIF animation"),
        "{err}"
    );
    let fifo = dir.join("readerless.avi");
    assert!(
        Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .unwrap()
            .success()
    );
    let (_, _, err) = run_code(&[&base[..], &["--video-frames", fifo.to_str().unwrap()]].concat());
    assert!(
        err.contains("video: input must be a readable regular file"),
        "{err}"
    );
}

#[test]
fn encoded_video_gif_cli_commits_on_second_tag_and_refuses_mixed_entries() {
    let dir = TmpPath::dir("encoded-video", "gif-refusals");
    let still = dir.join("still.gif");
    let clip = dir.join("clip.data");
    let prefix =
        b"GIF89a\x01\0\x01\0\x80\0\0\0\0\0\xff\xff\xff\x2c\0\0\0\0\x01\0\x01\0\0\x02\x01\x28\0";
    std::fs::write(&still, [prefix.as_slice(), &[0x3b, 0x2c]].concat()).unwrap();
    std::fs::write(&clip, [prefix.as_slice(), &[0x2c]].concat()).unwrap();
    let clip = clip.to_str().unwrap();
    let still = still.to_str().unwrap();
    let equals = format!("--video-frames={clip}");
    let combined = format!("--video-frames={still},{clip}");
    let base = ["embed", "--cpu", "--mmproj", MISSING, MISSING];
    for (args, message) in [
        (
            &["--video-frames", clip][..],
            "video: malformed GIF container",
        ),
        (&[equals.as_str()][..], "video: malformed GIF container"),
        (
            &[combined.as_str()][..],
            "video: encoded video cannot be combined with additional --video-frames entries",
        ),
        (
            &["--video-frames", clip, "--video-frames", still][..],
            "video: encoded video cannot be combined with additional --video-frames entries",
        ),
    ] {
        let (code, stdout, stderr) = run_code(&[&base[..], args].concat());
        assert_eq!(code, Some(1), "{stderr}");
        assert!(stdout.is_empty(), "{stdout}");
        assert!(stderr.contains(message), "{stderr}");
    }
}

#[test]
fn encoded_video_flag_stays_outside_generation_and_serving() {
    let spellings = [
        &["--video-frames", "clip.avi"][..],
        &["--video-frames=clip.avi"][..],
    ];
    for command in ["generate", "serve"] {
        for flags in spellings {
            let (code, _, err) = run_code(&[&[command][..], flags].concat());
            assert_eq!(code, Some(2), "{err}");
            assert!(err.contains("unknown flag --video-frames"), "{err}");
        }
    }
    let dir = TmpPath::dir("encoded-video", "daemon");
    let gguf = dir.join("model.gguf");
    // The daemon dry run only needs to resolve the local model path.
    std::fs::write(&gguf, b"model path for dry run").unwrap();
    for flags in spellings {
        let output = Command::new(env!("CARGO_BIN_EXE_rustymetal"))
            .env("XDG_STATE_HOME", &*dir)
            .args(["daemon", "start"])
            .arg(&gguf)
            .args(["--dry-run", "--json", "--"])
            .args(flags)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        let plan = rustymetal::json::parse_bytes(&output.stdout).unwrap();
        let argv: Vec<_> = plan
            .get("args")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|arg| arg.as_str().unwrap())
            .collect();
        assert_eq!(argv[0], "serve");
        assert!(
            argv.windows(flags.len()).any(|window| window == flags),
            "{argv:?}"
        );
        let (code, _, err) = run_code(&argv);
        assert_eq!(code, Some(2), "{err}");
        assert!(err.contains("unknown flag --video-frames"), "{err}");
    }
    let (code, help, err) = run_code(&["embed", "--help"]);
    assert_eq!(code, Some(0), "{err}");
    assert!(
        help.contains("--video-frames PATH[,PATH...]") && help.contains("Repeat for more paths")
    );
    assert!(help.contains("--video-frames=PATH[,PATH...]"), "{help}");
    assert!(help.contains("MJPEG AVI or animated GIF"), "{help}");
}
