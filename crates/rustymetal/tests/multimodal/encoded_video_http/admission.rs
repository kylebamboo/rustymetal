//! Exercise the encoder HTTP handlers without a model or projector weights.

#[path = "gif_fixture.rs"]
mod gif_fixture;

use super::*;
use crate::serve::http_audio_exact::audio_fixture::b64_bytes;
use crate::serve::media::VIDEO_SLOT_ERROR;
use crate::video::lease::reserved_video_bytes;
use crate::video::tests::fixture::{avi, chunk};
use crate::vision::media::{MediaStore, NO_PROJECTOR};
use crate::vision::preprocess::{Filter, SizeRule};
use crate::vision::{ProjectorKind, VisionConfig};
use metal::test_alloc::heap_usage_with_size;
use std::io::Read;

const JPEG: &[u8] = include_bytes!("../../fixtures/images/x_j_3x2_0.jpg");
const MAX_ENCODED: usize = 16 * 1024 * 1024;
const AVI_URI: &str = "data:video/x-msvideo;base64,";
static LEASE_TEST_LOCK: Mutex<()> = Mutex::new(());

fn context() -> ConnCtx {
    let tok = Tokenizer::from_json(
        &crate::json::parse(
            r#"{
      "added_tokens":[
        {"id":3,"content":"<|vision_start|>","special":true},
        {"id":4,"content":"<|image_pad|>","special":true},
        {"id":5,"content":"<|vision_end|>","special":true}
      ],
      "model":{"type":"WordPiece","unk_token":"[UNK]","vocab":{"[UNK]":0,"hello":1,
        "<|vision_start|>":3,"<|image_pad|>":4,"<|vision_end|>":5}}
    }"#,
        )
        .unwrap(),
    )
    .unwrap();
    let kind = ProjectorKind::Qwen3Vl;
    let store = MediaStore::with_config(
        4,
        0,
        VisionConfig {
            kind,
            patch_size: 4,
            n_embd: 8,
            n_head: 2,
            n_ff: 16,
            n_layer: 1,
            eps: 1e-6,
            projection_dim: 16,
            mean: [0.5; 3],
            std: [0.5; 3],
            n_merge: 2,
            rope_theta: 10_000.0,
            size: SizeRule {
                align: 8,
                min_pixels: 64,
                max_pixels: 4096,
                round_half_even: true,
            },
            filter: Filter::Bicubic,
        },
    )
    .with_marker_ids(Some(3), Some(5));
    ConnCtx {
        tok,
        next_req: AtomicU64::new(1),
        alias: "test".into(),
        api_key: None,
        max_seq: 512,
        limits: EncoderLimits::for_config(&ServeConfig::default()),
        heads: 2,
        always_unfused: false,
        default_pooling: None,
        vision: Some(VisionFront {
            store: Arc::new(store),
            pad_id: 4,
            marker: kind.prompt_marker(),
        }),
        audio: None,
    }
}

fn refusal(ctx: &ConnCtx, path: &str, body: String, code: u16, kind: &str, message: &str) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
    let (mut server, _) = listener.accept().unwrap();
    let req = HttpRequest {
        method: "POST".into(),
        path: path.into(),
        query: String::new(),
        headers: Default::default(),
        body: body.into_bytes(),
    };
    let (tx, rx) = mpsc::channel();
    let forwarded = std::thread::scope(|scope| {
        let worker = scope.spawn(move || {
            let mut jobs = 0;
            for work in rx {
                jobs += 1;
                if let EncoderWork::Embed(job) = work {
                    let _ = job.tx.send(Ok(vec![vec![0.0]]));
                }
            }
            jobs
        });
        handle_encoder_work(&mut server, &req, &tx, ctx);
        drop(tx);
        worker.join().unwrap()
    });
    assert_eq!(forwarded, 0, "a refused request reached the model queue");
    drop(server);
    let mut response = String::new();
    client.read_to_string(&mut response).unwrap();
    let (headers, json) = response.split_once("\r\n\r\n").unwrap();
    assert!(
        headers.starts_with(&format!("HTTP/1.1 {code} ")),
        "{response}"
    );
    if code == 429 {
        assert!(
            headers
                .lines()
                .any(|line| line.eq_ignore_ascii_case("Retry-After: 1")),
            "{response}"
        );
    }
    let root = crate::json::parse(json).unwrap();
    let error = root.get("error").unwrap();
    assert_eq!(
        error.get("type").and_then(Json::as_str),
        Some(kind),
        "{response}"
    );
    assert_eq!(
        error.get("message").and_then(Json::as_str),
        Some(message),
        "{response}"
    );
}

fn avi_request(bytes: &[u8]) -> String {
    format!(
        r#"{{"input":{{"video_frames":["{AVI_URI}{}"]}}}}"#,
        b64_bytes(bytes)
    )
}

/// A one-component baseline JPEG with zero DC and AC for each 8x8 block.
fn gray_jpeg(w: u16, h: u16) -> Vec<u8> {
    fn segment(jpeg: &mut Vec<u8>, marker: u8, body: &[u8]) {
        jpeg.extend_from_slice(&[0xff, marker]);
        jpeg.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
        jpeg.extend_from_slice(body);
    }
    let mut jpeg = vec![0xff, 0xd8];
    let mut quant = [1; 65];
    quant[0] = 0;
    segment(&mut jpeg, 0xdb, &quant);
    let [hh, hl] = h.to_be_bytes();
    let [wh, wl] = w.to_be_bytes();
    segment(&mut jpeg, 0xc0, &[8, hh, hl, wh, wl, 1, 1, 0x11, 0]);
    let mut table = [0; 18];
    table[1] = 1;
    segment(&mut jpeg, 0xc4, &table);
    table[0] = 0x10;
    segment(&mut jpeg, 0xc4, &table);
    segment(&mut jpeg, 0xda, &[1, 1, 0, 0, 63, 0]);
    let bits = usize::from(w).div_ceil(8) * usize::from(h).div_ceil(8) * 2;
    jpeg.resize(jpeg.len() + bits / 8, 0);
    if !bits.is_multiple_of(8) {
        jpeg.push(((1u16 << (8 - bits % 8)) - 1) as u8);
    }
    jpeg.extend_from_slice(&[0xff, 0xd9]);
    jpeg
}

#[test]
fn encoded_video_http_header_boundaries_without_weights() {
    let _lock = LEASE_TEST_LOCK.lock().unwrap();
    let mut ctx = context();
    let request = |ctx: &ConnCtx, body, code, kind, message| {
        refusal(ctx, "/v1/embeddings", body, code, kind, message)
    };
    let invalid = "invalid_request_error";
    let oversized = "request_too_large";
    let base = avi(3, 2, &[JPEG], &[]);
    let exact = avi(
        3,
        2,
        &[JPEG],
        &chunk(b"JUNK", &vec![0; MAX_ENCODED - base.len() - 8]),
    );
    assert_eq!(exact.len(), MAX_ENCODED);
    ctx.limits.max_total_tokens = 1;
    request(
        &ctx,
        avi_request(&exact),
        413,
        oversized,
        "3 tokens exceed the limit of 1 per request",
    );
    let mut over = exact;
    over.push(0);
    let body = avi_request(&over);
    let (_, usage) = heap_usage_with_size(over.len(), || {
        request(
            &ctx,
            body,
            400,
            invalid,
            "video: encoded size exceeds 16777216 bytes",
        );
    });
    assert_eq!(usage.matching_allocations, 0);

    request(
        &ctx,
        avi_request(&avi(3, 2, &[JPEG; 32], &[])),
        413,
        oversized,
        "34 tokens exceed the limit of 1 per request",
    );
    request(
        &ctx,
        avi_request(&avi(3, 2, &[JPEG; 33], &[])),
        400,
        invalid,
        "video: frame count exceeds 32",
    );
    let body = format!(
        r#"{{"input":{{"video_frames":["{AVI_URI}{}","data:image/jpeg;base64,{}"]}}}}"#,
        b64_bytes(&avi(3, 2, &[JPEG; 32], &[])),
        b64_bytes(JPEG)
    );
    request(&ctx, body, 400, invalid, "video: frame count exceeds 32");

    let big = gray_jpeg(2048, 1024);
    let clip = avi(2048, 1024, &[big.as_slice(); 4], &[]);
    let body = avi_request(&clip);
    let (_, usage) = heap_usage_with_size(2048 * 1024 * 3, || {
        request(
            &ctx,
            body,
            413,
            oversized,
            "222 tokens exceed the limit of 1 per request",
        );
    });
    assert_eq!(
        usage.matching_allocations, 0,
        "batch budget must be checked before RGB allocation"
    );

    let one_pixel = gray_jpeg(1, 1);
    let body = format!(
        r#"{{"input":{{"video_frames":["{AVI_URI}{}","data:image/jpeg;base64,{}"]}}}}"#,
        b64_bytes(&clip),
        b64_bytes(&one_pixel)
    );
    request(
        &ctx,
        body,
        400,
        invalid,
        "video: total pixels exceed 8388608",
    );

    ctx.max_seq = 1;
    let body = avi_request(&clip);
    let (_, usage) = heap_usage_with_size(2048 * 1024 * 3, || {
        request(
            &ctx,
            body,
            400,
            "context_length_exceeded",
            "invalid argument: multimodal sequence length 222 exceeds max_position_embeddings 1",
        );
    });
    assert_eq!(
        usage.matching_allocations, 0,
        "context must be checked before RGB allocation"
    );
    assert_eq!(
        ctx.vision.as_ref().unwrap().store.reserve([0; 32]).unwrap(),
        0
    );
    let front = ctx.vision.as_mut().unwrap();
    let mut projector = front.store.config().unwrap().clone();
    projector.patch_size = 256;
    projector.size.align = 512;
    projector.size.min_pixels = 16_777_216;
    projector.size.max_pixels = 16_777_216;
    front.store =
        Arc::new(MediaStore::with_config(4, 0, projector).with_marker_ids(Some(3), Some(5)));
    request(
        &ctx,
        avi_request(&avi(3, 2, &[JPEG, JPEG], &[])),
        400,
        invalid,
        "video: preparation exceeds 67108864 bytes",
    );
    assert_eq!(reserved_video_bytes(), 0);
}

#[test]
fn encoded_video_http_refusals_lease_exhaustion_and_late_entropy_without_weights() {
    let _lock = LEASE_TEST_LOCK.lock().unwrap();
    let mut ctx = context();
    let invalid = "invalid_request_error";
    let base = avi(3, 2, &[JPEG], &[]);
    let b64 = b64_bytes(&base);
    let wrong_slot = format!(r#"{{"input":{{"image_url":"{AVI_URI}{b64}"}}}}"#);
    let magic = format!(
        r#"{{"input":{{"type":"input_image","input_image":"data:image/jpeg;base64,{b64}"}}}}"#
    );
    for path in ["/v1/embeddings", "/embeddings", "/api/embed"] {
        for body in [&wrong_slot, &magic] {
            refusal(&ctx, path, body.clone(), 400, invalid, VIDEO_SLOT_ERROR);
        }
    }
    for uri in [
        "data:video/mp4;base64,AAAA",
        "data:video/x-msvideo;base64,AAAA",
    ] {
        refusal(
            &ctx,
            "/api/embed",
            format!(r#"{{"input":{{"video_frames":["{uri}"]}}}}"#),
            400,
            invalid,
            "video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation",
        );
    }
    for (url, message) in [
        (
            "https://example.test/x.avi",
            "unsupported: remote image URLs are not supported: send the image as a data: URI (data:image/png;base64,...)",
        ),
        (
            "file:///tmp/x.avi",
            "unsupported: file:// image URLs are not supported: send the image as a data: URI",
        ),
    ] {
        refusal(
            &ctx,
            "/api/embed",
            format!(r#"{{"input":{{"video_frames":["{url}"]}}}}"#),
            400,
            invalid,
            message,
        );
    }
    let wrong_container = avi_request(b"RIFF\0\0\0\0AVI ");
    refusal(
        &ctx,
        "/api/embed",
        wrong_container,
        400,
        invalid,
        "video: malformed AVI container",
    );
    let multiple = format!(
        r#"{{"input":[{{"video_frames":["{AVI_URI}{b64}"]}},{{"video_frames":["{AVI_URI}{b64}"]}}]}}"#
    );
    refusal(
        &ctx,
        "/api/embed",
        multiple,
        400,
        invalid,
        "at most one encoded video clip is supported per request",
    );
    refusal(
        &ctx,
        "/api/embed",
        format!(r#"{{"input":{{"video_frames":["{AVI_URI}%"]}}}}"#),
        400,
        invalid,
        "Invalid base64 value: invalid base64 character",
    );

    let vision = ctx.vision.take();
    let body = avi_request(&base);
    let (_, usage) = heap_usage_with_size(base.len(), || {
        refusal(&ctx, "/api/embed", body, 400, invalid, NO_PROJECTOR)
    });
    assert_eq!(usage.matching_allocations, 0);
    ctx.vision = vision;

    let clean = gray_jpeg(512, 512);
    let mut corrupt = clean.clone();
    let eoi = corrupt.len() - 2;
    corrupt.remove(eoi - 1);
    let late = avi(512, 512, &[&clean, &corrupt], &[]);
    let body = format!(
        r#"{{"input":[{{"input_image":"data:image/jpeg;base64,{}"}},{{"video_frames":["{AVI_URI}{}"]}}]}}"#,
        b64_bytes(JPEG),
        b64_bytes(&late)
    );
    let (_, usage) = heap_usage_with_size(512 * 512 * 3, || {
        refusal(
            &ctx,
            "/api/embed",
            body,
            400,
            invalid,
            "video: malformed JPEG frame",
        );
    });
    assert_eq!(
        usage.matching_allocations, 0,
        "late entropy failed before either RGB decode"
    );
    assert_eq!(
        ctx.vision.as_ref().unwrap().store.reserve([0; 32]).unwrap(),
        0
    );
    assert_eq!(reserved_video_bytes(), 0);

    let request = crate::json::parse(&avi_request(&base)).unwrap();
    let held: Vec<_> = (0..4)
        .map(|_| {
            parse_embed_inputs_media_with_check(
                request.get("input"),
                &ctx.tok,
                ctx.max_seq,
                true,
                ctx.vision.as_ref(),
                None,
                |_| Ok(()),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(reserved_video_bytes(), 268_435_456);
    let body = avi_request(&base);
    let (_, usage) = heap_usage_with_size(base.len(), || {
        refusal(
            &ctx,
            "/api/embed",
            body,
            429,
            "rate_limit_error",
            "server video preparation budget is full",
        );
    });
    assert_eq!(
        usage.matching_allocations, 0,
        "lease exhaustion must precede base64 decoding"
    );
    drop(held);
    assert_eq!(reserved_video_bytes(), 0);
}

fn gif_uri(bytes: &[u8]) -> String {
    format!("data:image/gif;base64,{}", b64_bytes(bytes))
}

fn video_request(uri: &str) -> String {
    format!(r#"{{"input":{{"video_frames":["{uri}"]}}}}"#)
}

#[test]
fn encoded_video_gif_http_admission_mime_exclusivity_late_lzw_and_shared_lease() {
    let _lock = LEASE_TEST_LOCK.lock().unwrap();
    let mut ctx = context();
    let invalid = "invalid_request_error";
    let gif = gif_fixture::gif(512, 512, 2);
    let base64 = b64_bytes(&gif);
    let inline = gif_uri(&gif);
    let mut still = gif_fixture::gif(3, 2, 1);
    still.extend([0x2c, 0x2c]);
    let still_uri = gif_uri(&still);
    let avi = avi(3, 2, &[JPEG], &[]);
    let jpg = format!("data:image/jpeg;base64,{}", b64_bytes(JPEG));
    let avi = format!("{AVI_URI}{}", b64_bytes(&avi));

    for (input, message) in [
        (
            video_request(&format!("data:image/png;base64,{base64}")),
            "video: animated GIF must use data:image/gif;base64,... URI",
        ),
        (
            video_request(&format!("{AVI_URI}{base64}")),
            "video: animated GIF must use data:image/gif;base64,... URI",
        ),
        (
            video_request(&format!("{AVI_URI}{}", b64_bytes(&still))),
            "video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation",
        ),
        (
            video_request(&format!("{inline}%")),
            "Invalid base64 value: invalid base64 character",
        ),
        (
            video_request(&format!("data:video/gif;base64,{base64}")),
            "video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation",
        ),
        (
            format!(
                r#"{{"input":{{"type":"image_url","image_url":"data:video/gif;base64,{base64}"}}}}"#
            ),
            VIDEO_SLOT_ERROR,
        ),
        (
            format!(r#"{{"input":{{"video_frames":["{inline}","{jpg}"]}}}}"#),
            "video: encoded video must be the only entry in its video_frames part",
        ),
        (
            format!(
                r#"{{"input":[{{"type":"video_frames","frames":["{avi}"]}},{{"type":"video_frames","video_frames":["{inline}"]}}]}}"#
            ),
            "at most one encoded video clip is supported per request",
        ),
    ] {
        refusal(&ctx, "/v1/embeddings", input, 400, invalid, message);
    }
    let mut truncated = gif_fixture::gif(3, 2, 1);
    truncated.pop();
    truncated.push(0x2c);
    refusal(
        &ctx,
        "/v1/embeddings",
        video_request(&gif_uri(&truncated)),
        400,
        invalid,
        "video: malformed GIF container",
    );

    let mut late = gif.clone();
    let payload = late.len() - 3;
    late[payload] = 0; // Two literals and no EOI.
    let body = format!(
        r#"{{"input":[{{"input_image":"{jpg}"}},{{"video_frames":["{}"]}}]}}"#,
        gif_uri(&late)
    );
    let (_, heap) = heap_usage_with_size(512 * 512 * 3, || {
        refusal(
            &ctx,
            "/v1/embeddings",
            body,
            400,
            invalid,
            "video: malformed GIF LZW stream",
        );
    });
    assert_eq!(heap.matching_allocations, 0);
    assert_eq!(
        ctx.vision.as_ref().unwrap().store.reserve([0; 32]).unwrap(),
        0
    );
    assert_eq!(reserved_video_bytes(), 0);

    ctx.max_seq = 3;
    refusal(
        &ctx,
        "/v1/embeddings",
        video_request(&gif_uri(&gif_fixture::gif(3, 2, 2))),
        400,
        "context_length_exceeded",
        "invalid argument: multimodal sequence length 4 exceeds max_position_embeddings 3",
    );
    ctx.max_seq = 512;

    let hold = |uri| {
        let req = crate::json::parse(&video_request(uri)).unwrap();
        parse_embed_inputs_media_with_check(
            req.get("input"),
            &ctx.tok,
            ctx.max_seq,
            true,
            ctx.vision.as_ref(),
            None,
            |_| Ok(()),
        )
        .unwrap()
    };
    // Insert escaped whitespace into the borrowed GIF base64 payload.
    let spaced = format!(
        "data:image/gif;base64,{}\\n\\t{}",
        &base64[..7],
        &base64[7..]
    );
    let held = [hold(&spaced), hold(&avi), hold(&inline), hold(&avi)];
    assert_eq!(reserved_video_bytes(), 268_435_456);
    assert_eq!(hold(&still_uri)[0].spans[0].frames.len(), 1);
    // A padded clip gives the decoded buffer a distinct size from the small
    // allocations in the HTTP response path.
    let mut padded = gif.clone();
    let mut comment = vec![0x21, 0xfe];
    for _ in 0..113 {
        comment.push(251);
        comment.extend([0; 251]);
    }
    comment.push(0);
    padded.splice(padded.len() - 1..padded.len() - 1, comment);
    let body = video_request(&gif_uri(&padded));
    let (_, heap) = heap_usage_with_size(padded.len(), || {
        refusal(
            &ctx,
            "/v1/embeddings",
            body,
            429,
            "rate_limit_error",
            "server video preparation budget is full",
        );
    });
    assert_eq!(
        heap.matching_allocations, 0,
        "lease must precede the decoded byte buffer"
    );
    drop(held);
    assert_eq!(reserved_video_bytes(), 0);
    assert_eq!(hold(&inline)[0].spans[0].frames.len(), 2);
}

#[test]
fn encoded_video_gif_http_expanded_webp_and_standalone_image_caps() {
    let _lock = LEASE_TEST_LOCK.lock().unwrap();
    let ctx = context();
    let still_webp = include_bytes!("../../fixtures/images/webp/ll_photo_1x1.webp");
    let mut anmf = vec![0; 16]; // 1x1 rectangle at the origin.
    anmf.extend_from_slice(&still_webp[12..]);
    let mut webp = b"RIFF\0\0\0\0WEBP".to_vec();
    webp.extend(chunk(b"VP8X", &[0x02, 0, 0, 0, 0, 0, 0, 0, 0, 0]));
    webp.extend(chunk(b"ANIM", &[0; 6]));
    webp.extend(chunk(b"ANMF", &anmf));
    webp.extend(chunk(b"ANMF", &anmf));
    let riff_len = (webp.len() - 8) as u32;
    webp[4..8].copy_from_slice(&riff_len.to_le_bytes());
    assert_eq!(crate::image::info(&webp).unwrap().frame_count, 2);

    let webp = format!("data:image/webp;base64,{}", b64_bytes(&webp));
    let make = |frames| {
        format!(
            r#"{{"input":[{{"type":"video_frames","frames":["{webp}"]}},{{"type":"video_frames","frames":["{}"]}}]}}"#,
            gif_uri(&gif_fixture::gif(3, 2, frames))
        )
    };
    let exact = crate::json::parse(&make(30)).unwrap();
    let prepared = parse_embed_inputs_media_with_check(
        exact.get("input"),
        &ctx.tok,
        ctx.max_seq,
        true,
        ctx.vision.as_ref(),
        None,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(
        prepared[0]
            .spans
            .iter()
            .map(|span| span.frames.len())
            .sum::<usize>(),
        32
    );
    drop(prepared);
    refusal(
        &ctx,
        "/v1/embeddings",
        make(31),
        400,
        "invalid_request_error",
        "video: frame count exceeds 32",
    );

    let image = format!(
        r#"{{"type":"input_image","image_url":"{}"}}"#,
        gif_uri(&gif_fixture::gif(3, 2, 2))
    );
    let make_images = |count| {
        let mut parts = vec![image.clone(); count];
        parts.push(format!(
            r#"{{"type":"video_frames","frames":["{}"]}}"#,
            gif_uri(&gif_fixture::gif(3, 2, 2))
        ));
        format!(r#"{{"input":[{}]}}"#, parts.join(","))
    };
    let exact = crate::json::parse(&make_images(16)).unwrap();
    let prepared = parse_embed_inputs_media_with_check(
        exact.get("input"),
        &ctx.tok,
        ctx.max_seq,
        true,
        ctx.vision.as_ref(),
        None,
        |_| Ok(()),
    )
    .unwrap();
    assert_eq!(prepared[0].spans.len(), 17);
    assert!(
        prepared[0].spans[..16]
            .iter()
            .all(|span| span.frames.len() == 1)
    );
    drop(prepared);
    refusal(
        &ctx,
        "/v1/embeddings",
        make_images(17),
        400,
        "invalid_request_error",
        "17 images in one request (at most 16)",
    );
    assert_eq!(reserved_video_bytes(), 0);
}

#[path = "apng_admission.rs"]
mod apng;
