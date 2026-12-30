use super::*;
use crate::image;
use crate::vision::media::MediaStore;
use crate::vision::preprocess::{Filter, SizeRule};
use crate::vision::{ProjectorKind, VisionConfig};
use metal::test_alloc::heap_usage;

mod apng;
mod gif;

#[path = "../../tests/support/apng.rs"]
pub(crate) mod apng_fixture;

#[path = "../../tests/support/mjpeg_avi.rs"]
pub(crate) mod fixture;
use fixture::{avi, chunk, put_u32};

const JPEG: &[u8] = include_bytes!("../../tests/fixtures/images/x_j_3x2_0.jpg");

fn error(bytes: &[u8]) -> String {
    EncodedVideo::parse(bytes)
        .expect_err("expected encoded video refusal")
        .to_string()
}

fn segment(jpeg: &mut Vec<u8>, marker: u8, bytes: &[u8]) {
    jpeg.extend_from_slice(&[0xff, marker]);
    jpeg.extend_from_slice(&((bytes.len() + 2) as u16).to_be_bytes());
    jpeg.extend_from_slice(bytes);
}

fn zero_jpeg(w: u16, h: u16, len: Option<usize>) -> Vec<u8> {
    let mut jpeg = vec![0xff, 0xd8];
    let mut q = [1; 65];
    q[0] = 0;
    segment(&mut jpeg, 0xdb, &q);
    let [hh, hl] = h.to_be_bytes();
    let [wh, wl] = w.to_be_bytes();
    segment(&mut jpeg, 0xc0, &[8, hh, hl, wh, wl, 1, 1, 0x11, 0]);
    let mut dc = [0; 18];
    dc[1] = 1;
    segment(&mut jpeg, 0xc4, &dc);
    dc[0] = 0x10;
    segment(&mut jpeg, 0xc4, &dc);
    let bits = usize::from(w).div_ceil(8) * usize::from(h).div_ceil(8) * 2;
    let tail = bits.div_ceil(8) + 12;
    if let Some(len) = len {
        let mut extra = len - jpeg.len() - tail;
        while extra > 0 {
            let mut n = extra.min(65537);
            if extra > n && extra - n < 4 {
                n -= 4;
            }
            segment(&mut jpeg, 0xef, &vec![0; n - 4]);
            extra -= n;
        }
    }
    segment(&mut jpeg, 0xda, &[1, 1, 0, 0, 63, 0]);
    jpeg.resize(jpeg.len() + bits.div_ceil(8), 0);
    if !bits.is_multiple_of(8) {
        *jpeg.last_mut().expect("scan byte") = ((1u16 << (8 - bits % 8)) - 1) as u8;
    }
    jpeg.extend_from_slice(&[0xff, 0xd9]);
    jpeg
}

#[test]
fn video_encoded_frame_and_chunk_cap_boundaries() -> Result<()> {
    let sample = zero_jpeg(1, 1, Some(MAX_SAMPLE));
    assert_eq!(sample.len(), MAX_SAMPLE);
    EncodedVideo::parse(&avi(1, 1, &[&sample], &[]))?.visit_frames(|_, frame| {
        assert_eq!(frame.pixels, [128; 3]);
        Ok(())
    })?;
    let over = zero_jpeg(1, 1, Some(MAX_SAMPLE + 1));
    assert!(error(&avi(1, 1, &[&over], &[])).ends_with("frame exceeds 4194304 encoded bytes"));

    let base = avi(3, 2, &[JPEG], &[]);
    let junk = chunk(b"JUNK", &vec![0; MAX_ENCODED - base.len() - 8]);
    let exact = avi(3, 2, &[JPEG], &junk);
    assert_eq!(exact.len(), MAX_ENCODED);
    EncodedVideo::parse(&exact)?;
    let mut over = exact;
    over.push(0);
    assert!(error(&over).ends_with("encoded size exceeds 16777216 bytes"));

    let junk = chunk(b"JUNK", &[]).repeat(MAX_CHUNKS - 7);
    EncodedVideo::parse(&avi(3, 2, &[JPEG], &junk))?;
    assert!(
        error(&avi(3, 2, &[JPEG], &[junk, chunk(b"JUNK", &[])].concat()))
            .ends_with("RIFF chunk count exceeds 1024")
    );
    Ok(())
}

#[test]
fn video_count_dimensions_total_and_padded_block_caps() -> Result<()> {
    assert_eq!(
        EncodedVideo::parse(&avi(3, 2, &[JPEG; MAX_FRAMES], &[]))?.frame_count(),
        32
    );
    assert!(error(&avi(3, 2, &[JPEG; MAX_FRAMES + 1], &[])).ends_with("frame count exceeds 32"));
    let sample = zero_jpeg(2048, 1024, None);
    let four = avi(2048, 1024, &[sample.as_slice(); 4], &[]);
    let clip = EncodedVideo::parse(&four)?;
    assert_eq!(clip.dimensions(), (2048, 1024));
    assert!(
        clip.decode_peak() >= 4 * MAX_FRAME_PIXELS && clip.decode_peak() < 5 * MAX_FRAME_PIXELS
    );
    assert!(error(&avi(2049, 1, &[&sample], &[])).ends_with("frame dimensions exceed limit"));
    assert!(error(&avi(2048, 1025, &[&sample], &[])).ends_with("frame dimensions exceed limit"));
    assert!(
        error(&avi(2048, 1024, &[sample.as_slice(); 5], &[]))
            .ends_with("total pixels exceed 8388608")
    );
    for (max, message) in [
        (MAX_FRAME_PIXELS, "pixel cap"),
        (MAX_TOTAL_PIXELS, "aggregate cap"),
    ] {
        limit(max, max, message)?;
        assert!(limit(max + 1, max, message).is_err());
    }
    let a = zero_jpeg(8, 1, None);
    let b = zero_jpeg(9, 1, None);
    let a = avi(8, 1, &[&a], &[]);
    let b = avi(9, 1, &[&b], &[]);
    assert_eq!(
        EncodedVideo::parse(&b)?.decode_peak() - EncodedVideo::parse(&a)?.decode_peak(),
        65
    );
    Ok(())
}

#[test]
fn video_malformed_avi_and_unsupported_codec_matrix() {
    for signature in [
        b"\0\0\0\x20ftyp".as_slice(),
        b"\x1a\x45\xdf\xa3",
    ] {
        assert_eq!(
            error(signature),
            "unsupported: video: expected AVI with one baseline MJPEG stream, GIF animation, or APNG animation"
        );
    }
    assert_eq!(
        error(b"RIFF\0\0\0\0AVIX"),
        "unsupported: video: expected AVI with one baseline MJPEG stream"
    );
    let clip = avi(3, 2, &[JPEG], &[]);
    let locate = |tag: &[u8]| {
        clip.windows(tag.len())
            .position(|s| s == tag)
            .expect("AVI chunk")
    };
    for fourcc in [
        b"H264", b"HEVC", b"AV01", b"MP4V", b"avc1", b"hvc1", b"XVID",
    ] {
        let mut data = clip.clone();
        let offset = locate(b"vids") + 4;
        data[offset..offset + 4].copy_from_slice(fourcc);
        assert!(error(&data).starts_with("unsupported:"));
    }
    let mut audio = clip.clone();
    audio[locate(b"vids")..locate(b"vids") + 4].copy_from_slice(b"auds");
    assert!(error(&audio).starts_with("unsupported:"));
    let mut multi = clip.clone();
    put_u32(&mut multi, locate(b"avih") + 8 + 24, 2);
    assert!(error(&multi).starts_with("unsupported:"));

    for (offset, n) in [
        (4, 12),
        (locate(b"avih") + 8 + 12, 0x20),
        (locate(b"strh") + 8 + 32, 2),
        (locate(b"strf") + 8 + 4, 4),
        (locate(b"movi") + 8, 0xffff_ffff),
    ] {
        let mut data = clip.clone();
        put_u32(&mut data, offset, n);
        assert_eq!(
            error(&data),
            "malformed input: video: malformed AVI container"
        );
    }
    for bad in [
        avi(3, 2, &[], &[]),
        avi(3, 2, &[JPEG], &chunk(b"LIST", b"rec ")),
        avi(3, 2, &[JPEG], &chunk(b"LIST", b"odml")),
        avi(3, 2, &[JPEG], &chunk(b"indx", &[])),
        avi(3, 2, &[JPEG], &chunk(b"idx1", &[0; 15])),
        [clip.clone(), clip.clone()].concat(),
    ] {
        assert!(error(&bad).ends_with("malformed AVI container"));
    }
    let mut pad = avi(3, 2, &[JPEG], &chunk(b"JUNK", &[1]));
    *pad.last_mut().expect("pad") = 1;
    assert!(error(&pad).ends_with("malformed AVI container"));
    EncodedVideo::parse(&avi(3, 2, &[JPEG], &chunk(b"idx1", &[0xff; 16])))
        .expect("index payload ignored");
}

fn store() -> MediaStore {
    MediaStore::with_config(
        7,
        0,
        VisionConfig {
            kind: ProjectorKind::Qwen3Vl,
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
}

#[test]
fn video_strict_jpeg_validates_last_sample_before_visitor_or_handles() -> Result<()> {
    let sample = zero_jpeg(513, 513, None);
    let eoi = sample.len() - 2;
    let sos = sample
        .windows(2)
        .position(|s| s == [0xff, 0xda])
        .expect("SOS");
    let sof = sample
        .windows(2)
        .position(|s| s == [0xff, 0xc0])
        .expect("SOF");
    let dht = sample
        .windows(2)
        .position(|s| s == [0xff, 0xc4])
        .expect("DHT");
    let mut progressive = sample.clone();
    progressive[sof + 1] = 0xc2;
    let mut invalid_symbol = sample.clone();
    invalid_symbol[dht + 21] = 12;
    let mut restart = sample[..sos].to_vec();
    segment(&mut restart, 0xdd, &[0, 1]);
    restart.extend_from_slice(&sample[sos..]);
    for bad in [
        invalid_symbol,
        restart,
        progressive,
        [&sample[..2], &sample[71..]].concat(), // remove DQT
        [&sample[..dht], &sample[sos..]].concat(),
        [&sample[..sos], &[0xff, 0xd9]].concat(),
        sample[..eoi].to_vec(),
    ] {
        assert!(error(&avi(513, 513, &[&sample, &bad], &[])).ends_with("malformed JPEG frame"));
    }
    let store = store();
    assert_eq!(store.reserve([11; 32])?, 0);
    assert_eq!(store.reserve([12; 32])?, 1);
    let mut illegal_run = sample.clone();
    illegal_run[dht + 43] = 0xf0;
    for bad in [
        illegal_run,
        [&sample[..eoi - 1], &sample[eoi..]].concat(), // early end
        [&sample[..eoi - 1], &[0], &sample[eoi..]].concat(), // zero pad bits
        [&sample[..eoi - 1], &[0xbf], &sample[eoi..]].concat(), // invalid Huffman prefix
        [&sample[..eoi], &[0x7f], &sample[eoi..]].concat(), // extra entropy
        [&sample[..eoi], &[0xff, 0xd0], &sample[eoi..]].concat(), // restart marker
        [sample.as_slice(), sample.as_slice()].concat(),
    ] {
        let bytes = avi(513, 513, &[&sample, &bad], &[]);
        let (refused, usage) = heap_usage(|| {
            matches!(
                EncodedVideo::parse(&bytes).and_then(|clip| store.prepare_encoded_video(&clip, 0)),
                Err(Error::Format(s)) if s == "video: malformed JPEG frame"
            )
        });
        assert!(refused);
        assert_eq!(usage.live_bytes, 0);
        assert!(
            usage.largest_allocation < 1024,
            "no image-sized allocation before entropy validation"
        );
        assert_eq!(store.reserve([11; 32])?, 0);
        assert_eq!(store.reserve([12; 32])?, 1);
    }
    assert_eq!(
        store.reserve([13; 32])?,
        2,
        "the preparation store consumed no handles"
    );
    Ok(())
}

#[test]
fn video_preparation_boundary_and_fallible_decode() -> Result<()> {
    let bytes = avi(3, 2, &[JPEG, JPEG], &[]);
    let clip = EncodedVideo::parse(&bytes)?;
    let slack = MAX_PREPARATION - bytes.len() - clip.decode_peak();
    clip.check_preparation(slack, 0)?;
    assert_eq!(
        clip.check_preparation(slack + 1, 0)
            .expect_err("over budget")
            .to_string(),
        "invalid argument: video: preparation exceeds 67108864 bytes"
    );
    let store = store();
    let (refused, usage) = heap_usage(|| {
        matches!(store.prepare_encoded_video(&clip, MAX_PREPARATION / 4), Err(Error::InvalidArgument(s))
            if s == "video: preparation exceeds 67108864 bytes")
    });
    assert!(refused);
    assert!(
        usage.largest_allocation < 128,
        "budget refusal before buffers"
    );
    assert_eq!(usage.live_bytes, 0);
    let mut successful = false;
    for i in 0..100 {
        let (result, usage) = heap_usage(|| {
            let owned = bytes.clone();
            let clip = EncodedVideo::parse(&owned)?;
            let store = self::store();
            match image::with_buffer_alloc_failure(i, || store.prepare_encoded_video(&clip, 8)) {
                Err(Error::Allocation { bytes }) => {
                    assert!(bytes > 0);
                    assert_eq!(
                        store.reserve([7; 32])?,
                        0,
                        "no consumed handles at allocation {i}"
                    );
                    Ok(false)
                }
                Ok(pending) => {
                    assert_eq!(pending.len(), 2);
                    assert_eq!(pending[0].handle, pending[1].handle);
                    assert_eq!(pending[0].image.pixels.capacity(), 8 * 8 * 3);
                    assert_eq!(store.reserve([7; 32])?, 1);
                    Ok(true)
                }
                Err(e) => Err(e),
            }
        });
        assert_eq!(usage.live_bytes, 0);
        assert!(usage.peak_bytes >= bytes.len() && usage.peak_bytes <= MAX_PREPARATION);
        if result? {
            successful = true;
            break;
        }
    }
    assert!(successful, "injection covered all preparation buffers");
    let (aborted, usage) = heap_usage(|| {
        let result = clip.visit_frames(|_, _| Err(Error::Internal("visitor stopped".into())));
        matches!(result, Err(Error::Internal(s)) if s == "visitor stopped")
    });
    assert!(aborted);
    assert_eq!(usage.live_bytes, 0);
    assert!(usage.peak_bytes <= clip.decode_peak());
    Ok(())
}

#[test]
fn video_large_clip_tracks_live_preparation_and_releases_buffers() -> Result<()> {
    let sample = zero_jpeg(1024, 512, None);
    let base = avi(1024, 512, &[sample.as_slice(); 16], &[]);
    let padding = chunk(b"JUNK", &vec![0; MAX_ENCODED - base.len() - 8]);
    let bytes = avi(1024, 512, &[sample.as_slice(); 16], &padding);
    let make_store = || -> Result<MediaStore> {
        let store = store();
        let mut cfg = store
            .config()
            .ok_or_else(|| Error::Internal("test projector".into()))?
            .clone();
        cfg.size = SizeRule {
            align: 16,
            min_pixels: 256,
            max_pixels: 1024 * 512,
            round_half_even: true,
        };
        Ok(MediaStore::with_config(7, 0, cfg).with_marker_ids(Some(4), Some(5)))
    };
    let (result, usage) = heap_usage(|| {
        let data = bytes.clone();
        let clip = EncodedVideo::parse(&data)?;
        let store = make_store()?;
        let n = store.plan_encoded_video(&clip, 0)?;
        let ids = image::try_filled(n, 7u32)?;
        let prepared = store.prepare_encoded_video(&clip, ids.len())?;
        assert_eq!(
            prepared
                .iter()
                .map(|frame| frame.image.pixels.capacity())
                .sum::<usize>(),
            MAX_TOTAL_PIXELS * 3
        );
        assert_eq!(prepared.len(), 16);
        Ok::<_, Error>(())
    });
    result?;
    assert_eq!(usage.live_bytes, 0);
    assert!(usage.peak_bytes >= MAX_ENCODED + MAX_TOTAL_PIXELS * 3);
    assert!(usage.peak_bytes <= MAX_PREPARATION);
    let store = make_store()?;
    let clip = EncodedVideo::parse(&bytes)?;
    let raw_len = (23 * (1 << 20) + 5 * (1 << 17)) / size_of::<u32>();
    let mut raw = image::try_filled(raw_len, 1u32)?;
    raw[..3].copy_from_slice(&[4, 7, 5]);
    let expanded_len = raw_len + store.plan_encoded_video(&clip, 0)? - 1;
    clip.check_live_buffers(
        (raw.capacity() + expanded_len) * size_of::<u32>()
            + size_of::<(crate::mmproj::Modality, usize, usize)>(),
    )?;
    let (refused, usage) = heap_usage(|| {
        matches!(
            crate::embed::expand_encoded_video_prompt(&store, &clip, raw, expanded_len),
            Err(Error::InvalidArgument(s)) if s == "video: preparation exceeds 67108864 bytes"
        )
    });
    assert!(
        refused,
        "the frame peak exceeds the limit even though ID expansion fits"
    );
    assert!(
        usage.largest_allocation < 128,
        "frame peak refusal precedes ID expansion"
    );
    assert_eq!(usage.live_bytes, 0);
    Ok(())
}

#[test]
fn video_prompt_expansion_checks_real_buffers_at_equality_and_one_byte_over() -> Result<()> {
    use crate::embed::expand_encoded_video_prompt;
    use crate::mmproj::Modality;

    let bytes = avi(3, 2, &[JPEG, JPEG], &[]);
    let store = store().with_marker_ids(Some(4), Some(5));
    let planned = store.plan_encoded_video(&EncodedVideo::parse(&bytes)?, 0)?;
    let extra_ids = planned - 1;
    let fixed = bytes.len() + extra_ids * size_of::<u32>() + size_of::<(Modality, usize, usize)>();
    let raw_len = (MAX_PREPARATION - fixed) / (2 * size_of::<u32>());
    let expanded_len = raw_len + extra_ids;
    let eq_capacity = MAX_PREPARATION
        - (raw_len + expanded_len) * size_of::<u32>()
        - size_of::<(Modality, usize, usize)>();
    let buffers = |capacity| -> Result<(Vec<u8>, Vec<u32>)> {
        let mut encoded = image::try_vec(capacity)?;
        encoded.extend_from_slice(&bytes);
        let mut raw = image::try_filled(raw_len, 1u32)?;
        raw[..3].copy_from_slice(&[4, store.marker_ids().1, 5]);
        assert_eq!(encoded.capacity(), capacity);
        assert_eq!(raw.capacity(), raw_len);
        Ok((encoded, raw))
    };
    let (accepted, usage) = heap_usage(|| -> Result<()> {
        let (encoded, raw) = buffers(eq_capacity)?;
        let clip = EncodedVideo::parse_buffer(&encoded)?;
        let (tokens, start, end) = expand_encoded_video_prompt(&store, &clip, raw, expanded_len)?;
        assert_eq!((tokens.len(), start, end), (expanded_len, 0, planned + 1));
        let prepared = store.prepare_encoded_video(&clip, tokens.capacity())?;
        assert_eq!(prepared.len(), 2);
        assert_eq!(prepared[0].handle, prepared[1].handle);
        Ok(())
    });
    accepted?;
    assert_eq!(usage.peak_bytes, MAX_PREPARATION);

    let (encoded, raw) = buffers(eq_capacity + 1)?;
    let clip = EncodedVideo::parse_buffer(&encoded)?;
    let (refused, usage) = heap_usage(|| {
        matches!(
            expand_encoded_video_prompt(&store, &clip, raw, expanded_len),
            Err(Error::InvalidArgument(s)) if s == "video: preparation exceeds 67108864 bytes"
        )
    });
    assert!(refused);
    assert!(
        usage.largest_allocation < 128,
        "no expanded IDs or pixel buffers on refusal"
    );
    assert_eq!(usage.live_bytes, 0);
    let (_, raw) = buffers(eq_capacity + 1)?;
    assert!(matches!(
        expand_encoded_video_prompt(&store, &clip, raw, expanded_len - 1),
        Err(Error::InvalidArgument(s)) if s == format!(
            "multimodal sequence length {expanded_len} exceeds max_position_embeddings {}", expanded_len - 1
        )
    ));
    Ok(())
}

#[test]
fn video_handle_reservation_budget_with_prepopulated_store() -> Result<()> {
    use crate::vision::media::{MAX_REMEMBERED_IMAGES, PendingImage};
    let bytes = avi(3, 2, &[JPEG], &[]);
    let store = store();
    let old_key = |i: usize| {
        let mut key = [0; 32];
        key[..size_of::<usize>()].copy_from_slice(&i.to_le_bytes());
        key
    };
    for i in 0..MAX_REMEMBERED_IMAGES {
        assert_eq!(store.reserve(old_key(i))?, i as u32);
    }
    let staged = size_of::<PendingImage>() + size_of::<&crate::Array>() + 8 * 8 * 3;
    let idle = (MAX_REMEMBERED_IMAGES + 1) * size_of::<(u64, (bool, [u8; 32]))>();
    let ids_at_limit = (MAX_PREPARATION - bytes.len() - staged - idle) / size_of::<u32>();
    let (refused, usage) = heap_usage(|| -> Result<bool> {
        let encoded = bytes.clone();
        let ids = image::try_filled(ids_at_limit + 1, 7u32)?;
        let clip = EncodedVideo::parse_buffer(&encoded)?;
        Ok(matches!(store.prepare_encoded_video(&clip, ids.capacity()),
            Err(Error::InvalidArgument(s)) if s == "video: preparation exceeds 67108864 bytes"))
    });
    assert!(refused?);
    assert!(usage.peak_bytes <= MAX_PREPARATION);
    assert_eq!(usage.live_bytes, 0);
    assert_eq!(
        store.reserve(old_key(0))?,
        0,
        "refusal did not evict an old handle"
    );
    assert_eq!(
        store.reserve(old_key(MAX_REMEMBERED_IMAGES - 1))?,
        MAX_REMEMBERED_IMAGES as u32 - 1
    );

    let (accepted, usage) = heap_usage(|| -> Result<()> {
        let encoded = bytes.clone();
        let clip = EncodedVideo::parse_buffer(&encoded)?;
        let ids = image::try_filled(ids_at_limit, 7u32)?;
        let pending = store.prepare_encoded_video(&clip, ids.capacity())?;
        assert_eq!(
            pending[0].handle, MAX_REMEMBERED_IMAGES as u32,
            "refusal used no handles"
        );
        Ok(())
    });
    accepted?;
    assert!(usage.peak_bytes >= MAX_PREPARATION - 128);
    assert!(usage.peak_bytes <= MAX_PREPARATION);
    assert_eq!(usage.live_bytes, 0);
    Ok(())
}
