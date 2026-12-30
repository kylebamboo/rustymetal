use super::*;
use crate::video::UNSUPPORTED_FORMAT_ERROR;
use crate::video::tests::apng_fixture::{self, *};

fn uri(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", b64_bytes(bytes))
}

#[test]
fn encoded_video_apng_http_zero_weight_admission_and_shared_lease() {
    let _lock = LEASE_TEST_LOCK.lock().unwrap();
    let ctx = context();
    let invalid = "invalid_request_error";
    let two = fallback_apng(2);
    let animated = uri("image/png", &two);
    let apng = uri("image/apng", &two);
    let one = uri("image/png", &[fallback_apng(1), vec![0, 1]].concat());
    let static_png = rgb_png(3, 2, &[RED; 6]);
    let still = uri("image/png", &static_png);
    let parse = |request: &str| {
        let root = crate::json::parse(request).unwrap();
        parse_embed_inputs_media_with_check(
            root.get("input"),
            &ctx.tok,
            ctx.max_seq,
            true,
            ctx.vision.as_ref(),
            None,
            |_| Ok(()),
        )
        .unwrap()
    };
    let mixed = format!(r#"{{"input":{{"video_frames":["{one}","{still}"]}}}}"#);
    assert_eq!(parse(&mixed)[0].spans[0].frames.len(), 2);
    assert_eq!(reserved_video_bytes(), 0);
    let apng_one = uri("image/apng", &fallback_apng(1));
    assert_eq!(parse(&video_request(&apng_one))[0].spans[0].frames.len(), 1);
    let apng_as_still = format!(r#"{{"input":{{"input_image":"{animated}"}}}}"#);
    let png_as_still = format!(r#"{{"input":{{"input_image":"{still}"}}}}"#);
    assert_eq!(
        parse(&apng_as_still)[0].spans[0].frames[0].image,
        parse(&png_as_still)[0].spans[0].frames[0].image
    );

    for (body, want) in [
        (
            video_request(&uri("image/png", &two[..45])),
            "video: malformed APNG container",
        ),
        (
            video_request(&uri("image/apng", &static_png)),
            UNSUPPORTED_FORMAT_ERROR,
        ),
        (
            video_request(&uri("image/apng", JPEG)),
            UNSUPPORTED_FORMAT_ERROR,
        ),
        (
            video_request(&uri("image/apng", b"garbage")),
            UNSUPPORTED_FORMAT_ERROR,
        ),
        (
            video_request(&uri("image/apng", &fallback_apng(1)[..45])),
            "video: malformed APNG container",
        ),
        (
            video_request(&uri("video/x-msvideo", &two)),
            UNSUPPORTED_FORMAT_ERROR,
        ),
        (
            video_request(&uri("image/jpeg", &two)),
            "video: animated PNG must use data:image/png;base64,... or data:image/apng;base64,... URI",
        ),
        (
            video_request(&uri("video/apng", &two)),
            "video: animated PNG must use data:image/png;base64,... or data:image/apng;base64,... URI",
        ),
        (
            video_request(&uri("video/png", &static_png)),
            UNSUPPORTED_FORMAT_ERROR,
        ),
        (
            format!(r#"{{"input":{{"image_url":"{apng}"}}}}"#),
            VIDEO_SLOT_ERROR,
        ),
        (
            format!(r#"{{"input":{{"input_image":"{apng}"}}}}"#),
            VIDEO_SLOT_ERROR,
        ),
        (
            format!(r#"{{"input":{{"video_frames":["{animated}","{still}"]}}}}"#),
            "video: encoded video must be the only entry in its video_frames part",
        ),
        (
            format!(r#"{{"input":{{"video_frames":["{still}","{apng_one}"]}}}}"#),
            "video: encoded video must be the only entry in its video_frames part",
        ),
        (
            format!(
                r#"{{"input":[{{"video_frames":["{animated}"]}},{{"video_frames":["{apng}"]}}]}}"#
            ),
            "at most one encoded video clip is supported per request",
        ),
    ] {
        refusal(&ctx, "/v1/embeddings", body, 400, invalid, want);
    }

    // Use a fresh store to prove the rejected clip and its sibling reserve no handles.
    let ctx = context();
    let mut bad = header(512, 512, 8, 0, 0);
    animation(&mut bad, 2);
    let mut seq = 0;
    control(&mut bad, &mut seq, [512, 512, 0, 0], 0, 0);
    apng_fixture::chunk(&mut bad, b"IDAT", &zeroes(512 * 513));
    control(&mut bad, &mut seq, [512, 512, 0, 0], 0, 0);
    frame_data(&mut bad, &mut seq, &[0x78, 0x01, 0x07]);
    apng_fixture::chunk(&mut bad, b"IEND", &[]);
    let bad_uri = uri("image/png", &bad);
    let body =
        format!(r#"{{"input":[{{"input_image":"{still}"}},{{"video_frames":["{bad_uri}"]}}]}}"#);
    let (_, usage) = heap_usage_with_size(512 * 512 * 4, || {
        refusal(
            &ctx,
            "/v1/embeddings",
            body,
            400,
            invalid,
            "video: malformed APNG zlib stream",
        );
    });
    assert_eq!(usage.matching_allocations, 0);
    assert_eq!(
        ctx.vision.as_ref().unwrap().store.reserve([0; 32]).unwrap(),
        0
    );
    assert_eq!(reserved_video_bytes(), 0);

    let held = std::array::from_fn::<_, 4, _>(|i| {
        parse(&video_request(if i % 2 == 0 { &apng } else { &animated }))
    });
    assert_eq!(reserved_video_bytes(), 268_435_456);
    let mut padded = two.clone();
    let mut ancillary = Vec::new();
    apng_fixture::chunk(&mut ancillary, b"tEXt", &[0; 4097]);
    padded.splice(33..33, ancillary);
    for mime in ["image/apng", "image/png"] {
        let request = video_request(&uri(mime, &padded));
        let (_, usage) = heap_usage_with_size(padded.len(), || {
            refusal(
                &ctx,
                "/v1/embeddings",
                request,
                429,
                "rate_limit_error",
                "server video preparation budget is full",
            );
        });
        assert_eq!(usage.matching_allocations, 0);
    }
    drop(held);
    assert_eq!(reserved_video_bytes(), 0);
}
