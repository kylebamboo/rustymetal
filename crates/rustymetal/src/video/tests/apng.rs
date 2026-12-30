use super::apng_fixture::*;
use super::{
    EncodedVideo, Error, MAX_ENCODED, MAX_PREPARATION, MAX_SAMPLE, PNG_SIGNATURE, Result,
    UNSUPPORTED_FORMAT_ERROR, error, heap_usage, is_animated_png,
};

const MALFORMED: &str = "malformed input: video: malformed APNG container";
const ZLIB: &str = "malformed input: video: malformed APNG zlib stream";
const UNSUPPORTED: &str = "unsupported: video: unsupported APNG feature";

fn finish(png: &mut Vec<u8>) {
    chunk(png, b"IEND", &[]);
}

fn case_one(w: u32, h: u32, depth: u8, color: u8, stream: &[u8]) -> Vec<u8> {
    let mut png = header(w, h, depth, color, 0);
    animation(&mut png, 1);
    control(&mut png, &mut 0, [w, h, 0, 0], 0, 0);
    chunk(&mut png, b"IDAT", stream);
    finish(&mut png);
    png
}

fn expect_pixels(png: &[u8], expected: &[&[u8]]) -> Result<()> {
    let clip = EncodedVideo::parse(png)?;
    assert_eq!(clip.frame_count(), expected.len());
    clip.visit_frames(|i, frame| {
        assert_eq!((frame.width, frame.height), clip.dimensions());
        assert_eq!(frame.pixels, expected[i], "frame {i}");
        Ok(())
    })
}

#[test]
fn video_apng_t0_color_depth_matrix_and_filters() -> Result<()> {
    for (color, depth, samples, want) in [
        (0, 1, &[0x80][..], [255; 3]),
        (0, 2, &[0x80][..], [170; 3]),
        (0, 4, &[0xb0][..], [187; 3]),
        (0, 8, &[201][..], [201; 3]),
        (0, 16, &[31, 200][..], [31; 3]),
        (2, 8, &[10, 20, 30][..], [10, 20, 30]),
        (2, 16, &[10, 99, 20, 88, 30, 77][..], [10, 20, 30]),
        (3, 1, &[0x80][..], GREEN),
        (3, 2, &[0x40][..], GREEN),
        (3, 4, &[0x10][..], GREEN),
        (3, 8, &[1][..], GREEN),
        (4, 8, &[78, 0][..], [78; 3]),
        (4, 16, &[79, 255, 200, 255][..], [79; 3]),
        (6, 8, &[22, 32, 42, 1][..], [22, 32, 42]),
        (6, 16, &[25, 155, 35, 100, 45, 99, 0, 254][..], [25, 35, 45]),
    ] {
        let mut png = case_one(1, 1, depth, color, &stored(&[&[0], samples].concat()));
        if color == 3 {
            let mut palette = Vec::new();
            chunk(&mut palette, b"PLTE", &[RED, GREEN].concat());
            png.splice(33..33, palette);
        }
        expect_pixels(&png, &[&want])?;
    }
    // Each row ends up as [10, 20, 30]. The last three rows use a prior row.
    let filters = [
        0, 10, 20, 30, 1, 10, 10, 10, 2, 0, 0, 0, 3, 5, 5, 5, 4, 0, 0, 0,
    ];
    let expected = [10; 3]
        .into_iter()
        .chain([20; 3])
        .chain([30; 3])
        .collect::<Vec<_>>()
        .repeat(5);
    expect_pixels(&case_one(3, 5, 8, 0, &stored(&filters)), &[&expected])
}

#[test]
fn video_apng_t0_paeth_and_average_rounding() -> Result<()> {
    // Paeth picks left, upper-left, and up. Average floors odd sums and wraps bytes.
    let filtered = [
        [0, 10, 50, 10, 240],
        [4, 60, 20, 80, 17],
        [3, 232, 51, 56, 191],
    ];
    let expected = [10, 50, 10, 240, 70, 90, 130, 1, 11, 101, 171, 21].map(|gray| [gray; 3]);
    let png = case_one(4, 3, 8, 0, &stored(filtered.as_flattened()));
    expect_pixels(&png, &[expected.as_flattened()])
}

#[test]
fn video_apng_t0_raw_transparency_and_source_over() -> Result<()> {
    for (color, depth, key, background, foreground, want) in [
        (
            0,
            16,
            &[0x12, 0xaa][..],
            &[0x55, 0x55, 0x55, 0x55][..],
            &[0x12, 0xaa, 0x12, 0xab][..],
            [0x55, 0x55, 0x55, 0x12, 0x12, 0x12],
        ),
        (
            2,
            16,
            &[0x12, 0xaa, 0x13, 0xbb, 0x14, 0xcc][..],
            &[8, 1, 9, 1, 10, 1, 8, 1, 9, 1, 10, 1][..],
            &[
                0x12, 0xaa, 0x13, 0xbb, 0x14, 0xcc, 0x12, 0xaa, 0x13, 0xbb, 0x14, 0xcd,
            ][..],
            [8, 9, 10, 0x12, 0x13, 0x14],
        ),
        (
            3,
            2,
            &[255, 0, 128][..],
            &[0][..],
            &[0x60][..],
            [225, 30, 40, 127, 20, 140],
        ),
        (
            4,
            8,
            &[][..],
            &[30, 255, 30, 255][..],
            &[190, 0, 190, 128][..],
            [30, 30, 30, 110, 110, 110],
        ),
        (
            6,
            8,
            &[][..],
            &[200, 10, 40, 32, 200, 10, 40, 32][..],
            &[8, 90, 216, 0, 8, 90, 216, 32][..],
            [200, 10, 40, 98, 53, 134],
        ),
    ] {
        let mut png = header(2, 1, depth, color, 0);
        if color == 3 {
            chunk(&mut png, b"PLTE", &[RED, GREEN, BLUE].concat());
        }
        if !key.is_empty() {
            chunk(&mut png, b"tRNS", key);
        }
        animation(&mut png, 2);
        let mut seq = 0;
        control(&mut png, &mut seq, [2, 1, 0, 0], 0, 0);
        for byte in stored(&[&[0][..], background].concat()) {
            chunk(&mut png, b"IDAT", &[byte]);
        }
        control(&mut png, &mut seq, [2, 1, 0, 0], 0, 1);
        for byte in stored(&[&[0][..], foreground].concat()) {
            frame_data(&mut png, &mut seq, &[byte]);
            chunk(&mut png, b"tEXt", b"key\0value");
        }
        finish(&mut png);
        EncodedVideo::parse(&png)?.visit_frames(|i, frame| {
            if i == 1 {
                assert_eq!(frame.pixels, want, "color type {color}");
            }
            Ok(())
        })?;
    }
    let mut png = header(1, 1, 8, 6, 0);
    animation(&mut png, 3);
    let mut seq = 0;
    control(&mut png, &mut seq, [1, 1, 0, 0], 0, 0);
    chunk(&mut png, b"IDAT", &stored(&[0, 200, 10, 40, 32]));
    control(&mut png, &mut seq, [1, 1, 0, 0], 2, 0);
    frame_data(&mut png, &mut seq, &stored(&[0, 1, 2, 3, 255]));
    control(&mut png, &mut seq, [1, 1, 0, 0], 0, 1);
    frame_data(&mut png, &mut seq, &stored(&[0, 8, 90, 216, 32]));
    finish(&mut png);
    // OVER after PREVIOUS must use the restored destination alpha.
    expect_pixels(&png, &[&[200, 10, 40], &[1, 2, 3], &[98, 53, 134]])
}

#[test]
fn video_apng_t0_adam7_subrect_and_disposal() -> Result<()> {
    let mut png = header(4, 4, 8, 0, 1);
    animation(&mut png, 4);
    chunk(&mut png, b"IDAT", &[0]); // The Case 2 default is never inflated.
    chunk(&mut png, b"bKGD", &[0, 255]); // Disposal still clears to transparent black.
    let mut seq = 0;
    // Each pass uses Up. The second row in pass 6 reconstructs 8 from the previous 2.
    let subrect = [2, 1, 2, 3, 2, 7, 9, 2, 2, 2, 6, 2, 4, 5, 6];
    control(&mut png, &mut seq, [3, 3, 1, 1], 2, 0);
    frame_data(&mut png, &mut seq, &stored(&subrect));
    control(&mut png, &mut seq, [1, 1, 0, 0], 0, 0);
    frame_data(&mut png, &mut seq, &stored(&[0, 10]));
    control(&mut png, &mut seq, [2, 1, 0, 0], 2, 0);
    frame_data(&mut png, &mut seq, &stored(&[0, 11, 0, 12]));
    control(&mut png, &mut seq, [1, 1, 0, 1], 1, 0);
    frame_data(&mut png, &mut seq, &stored(&[0, 13]));
    finish(&mut png);
    let canvases = [
        [0, 0, 0, 0, 0, 1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9],
        [10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [11, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [10, 0, 0, 0, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    ]
    .map(|gray| gray.map(|g| [g; 3]));
    let expected = canvases.each_ref().map(|pixels| pixels.as_flattened());
    expect_pixels(&png, &expected)?;

    // Exercise BACKGROUND before a subsequent draw, with an opaque bKGD value present.
    let mut two = header(2, 1, 8, 0, 0);
    animation(&mut two, 2);
    chunk(&mut two, b"bKGD", &[0, 255]);
    let mut seq = 0;
    control(&mut two, &mut seq, [2, 1, 0, 0], 1, 0);
    chunk(&mut two, b"IDAT", &stored(&[0, 7, 8]));
    control(&mut two, &mut seq, [1, 1, 1, 0], 0, 0);
    frame_data(&mut two, &mut seq, &stored(&[0, 9]));
    finish(&mut two);
    expect_pixels(&two, &[&[7, 7, 7, 8, 8, 8], &[0, 0, 0, 9, 9, 9]])
}

#[test]
fn video_apng_dynamic_zlib_and_late_frame_errors() -> Result<()> {
    // Python zlib.compress: filter byte 0 plus 1000 repetitions of "abracadabra".
    let stream = b"\x78\x9c\xed\xc6\xb1\x11\x00\x20\x08\x04\x30\x57\x7d\x75\x02\xf6\x2f\x38\xb6\xa0\x48\x95\x9c\xdc\xca\xcb\x1f\x54\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\x55\xd7\xb6\x01\xb6\x49\xe9\x11";
    let samples: Vec<_> = b"abracadabra"
        .repeat(1000)
        .as_chunks::<8>()
        .0
        .iter()
        .flat_map(|p| [p[0], p[2], p[4]])
        .collect();
    expect_pixels(&case_one(1375, 1, 16, 6, stream), &[&samples])?;

    let good = stored(&[0, 1]);
    let bad_palette = stored(&[0, 2]);
    for (rect, payload, want) in [
        ([1, 1, u32::MAX, 0], good.as_slice(), MALFORMED),
        ([1, 1, 0, 0], &good[..good.len() - 1], ZLIB),
        ([1, 1, 0, 0], &bad_palette, ZLIB),
    ] {
        let mut png = header(1, 1, 8, 3, 0);
        animation(&mut png, 32);
        chunk(&mut png, b"PLTE", &[RED, GREEN].concat());
        chunk(&mut png, b"IDAT", &good);
        let mut seq = 0;
        for _ in 0..31 {
            control(&mut png, &mut seq, [1, 1, 0, 0], 0, 0);
            frame_data(&mut png, &mut seq, &good);
        }
        control(&mut png, &mut seq, rect, 0, 0);
        frame_data(&mut png, &mut seq, payload);
        finish(&mut png);
        assert_eq!(error(&png), want);
    }
    Ok(())
}

#[test]
fn video_apng_refusal_taxonomy_and_caps() -> Result<()> {
    let good = case_one(1, 1, 8, 0, &stored(&[0, 42]));
    let static_png = rgb_png(1, 1, &[GREEN]);
    assert_eq!(
        error(&static_png),
        format!("unsupported: {UNSUPPORTED_FORMAT_ERROR}")
    );
    assert_eq!(error(PNG_SIGNATURE), MALFORMED);
    for (at, value, want) in [
        (24, 3, UNSUPPORTED), // Unsupported depth.
        (26, 1, UNSUPPORTED), // PNG compression method.
        (27, 1, UNSUPPORTED), // PNG filter method.
        (28, 2, UNSUPPORTED), // PNG interlace method.
        (44, 0, MALFORMED),   // acTL declares no frames.
        (64, 1, MALFORMED),   // Sequence must begin at zero.
        (68, 0, MALFORMED),   // Empty frame width.
        (76, 1, MALFORMED),   // Case 1 frame offset.
        (85, 3, UNSUPPORTED), // Disposal.
        (86, 2, UNSUPPORTED), // Blend.
    ] {
        let mut png = good.clone();
        png[at] = value;
        assert_eq!(error(&png), want, "offset {at}");
    }
    let mut partial_case_one = header(2, 1, 8, 0, 0);
    animation(&mut partial_case_one, 1);
    control(&mut partial_case_one, &mut 0, [1, 1, 0, 0], 0, 0);
    assert_eq!(error(&partial_case_one), MALFORMED);
    let mut cgbi = Vec::new();
    chunk(&mut cgbi, b"CgBI", &[]);
    let mut apple = good.clone();
    apple.splice(8..8, cgbi);
    assert_eq!(error(&apple), UNSUPPORTED);
    let mut trailing = good.clone();
    trailing.push(0);
    assert_eq!(error(&trailing), MALFORMED);

    for payload in [
        vec![0x88, 0x1c],                    // CINFO > 7.
        vec![0x78, 0x00],                    // FCHECK.
        vec![0x78, 0x01, 0x07],              // Reserved block type.
        stored(&[5, 0]),                     // Invalid PNG row filter.
        stored(&[0]),                        // Truncated output.
        [stored(&[0, 0]), vec![0]].concat(), // Trailing data after Adler-32.
    ] {
        assert_eq!(error(&case_one(1, 1, 8, 0, &payload)), ZLIB);
    }
    assert_eq!(error(&case_one(1, 1, 8, 0, &[0x78, 0x20])), UNSUPPORTED);

    let mut padding = Vec::new();
    chunk(&mut padding, b"tEXt", &[]);
    let movie = fallback_apng(2);
    let mut exact = movie.clone();
    exact.splice(33..33, padding.repeat(8192 - 8));
    assert!(is_animated_png(exact.iter().copied()));
    EncodedVideo::parse(&exact)?;
    exact.splice(33..33, padding.clone());
    assert!(error(&exact).ends_with("APNG chunk count exceeds 8192"));
    let mut late_control = header(1, 1, 8, 0, 0);
    late_control.extend(padding.repeat(8191));
    animation(&mut late_control, 2);
    assert!(!is_animated_png(late_control.iter().copied()));
    assert!(error(&late_control).ends_with("APNG chunk count exceeds 8192"));
    for (w, h, n, want) in [
        (1, 1, 33, "frame count exceeds 32"),
        (2049, 1, 1, "frame dimensions exceed limit"),
        (2048, 1025, 1, "frame dimensions exceed limit"),
        (2048, 1024, 5, "total pixels exceed 8388608"),
    ] {
        let mut png = header(w, h, 8, 0, 0);
        animation(&mut png, n);
        assert!(error(&png).ends_with(want));
    }
    assert!(
        error(&case_one(1, 1, 8, 0, &vec![0; MAX_SAMPLE + 1]))
            .ends_with("frame exceeds 4194304 encoded bytes")
    );
    assert!(error(&vec![0; MAX_ENCODED + 1]).ends_with("encoded size exceeds 16777216 bytes"));

    let mut padded = Vec::with_capacity(MAX_PREPARATION - 7);
    padded.extend_from_slice(&good);
    EncodedVideo::parse_buffer(&padded)?;
    padded.reserve_exact(MAX_PREPARATION - 6 - padded.len());
    assert!(
        EncodedVideo::parse_buffer(&padded)
            .expect_err("preparation cap")
            .to_string()
            .ends_with("preparation exceeds 67108864 bytes")
    );
    Ok(())
}

fn large_clip(first: &[u8], later: &[(u32, &[u8])]) -> Vec<u8> {
    let mut png = header(2048, 1024, 16, 6, 0);
    animation(&mut png, 1 + later.len() as u32);
    let mut seq = 0;
    control(&mut png, &mut seq, [2048, 1024, 0, 0], 2, 0);
    chunk(&mut png, b"IDAT", first);
    for &(height, compressed) in later {
        control(&mut png, &mut seq, [2048, height, 0, 0], 2, 0);
        frame_data(&mut png, &mut seq, compressed);
    }
    finish(&mut png);
    png
}

#[test]
fn video_apng_budget_and_oom() -> Result<()> {
    use crate::image::with_buffer_alloc_failure;

    let need = 1024 * (1 + 2048 * 8);
    assert_eq!(need, 16_778_240);
    let stream = zeroes(need);
    let two = large_clip(&stream, &[(1024, &stream)]);
    let (probe, usage) = heap_usage(|| is_animated_png(two.iter().copied()));
    assert!(probe);
    assert_eq!((usage.peak_bytes, usage.live_bytes), (0, 0));
    let (clip, usage) = heap_usage(|| EncodedVideo::parse(&two));
    assert_eq!((usage.peak_bytes, usage.live_bytes), (0, 0));
    let clip = clip?;
    let (decoded, usage) = heap_usage(|| {
        clip.visit_frames(|_, rgb| {
            assert_eq!(rgb.pixels.len(), 2048 * 1024 * 3);
            Ok(())
        })
    });
    decoded?;
    assert_eq!((usage.peak_bytes, usage.live_bytes), (14_680_064, 0));

    // The interior PREVIOUS frame retains a 7 MiB snapshot alongside the 8 MiB canvas
    // and 6 MiB RGB output. The last frame releases the snapshot before output.
    let partial = zeroes(896 * (1 + 2048 * 8));
    let three = large_clip(&stream, &[(896, &partial), (1024, &stream)]);
    let (clip, usage) = heap_usage(|| EncodedVideo::parse(&three));
    assert_eq!((usage.peak_bytes, usage.live_bytes), (0, 0));
    let clip = clip?;
    let (decoded, usage) = heap_usage(|| clip.visit_frames(|_, _| Ok(())));
    decoded?;
    assert_eq!((usage.peak_bytes, usage.live_bytes), (22_020_096, 0));
    for n in 0..3 {
        let (result, usage) =
            heap_usage(|| with_buffer_alloc_failure(n, || clip.visit_frames(|_, _| Ok(()))));
        assert!(matches!(result, Err(Error::Allocation { .. })));
        assert_eq!(usage.live_bytes, 0);
    }
    let oversized = large_clip(&zeroes(need + 1), &[(1024, &stream)]);
    assert!(is_animated_png(oversized.iter().copied()));
    assert_eq!(error(&oversized), ZLIB);

    let one = case_one(1, 1, 8, 0, &stored(&[0, 9]));
    let clip = EncodedVideo::parse(&one)?;
    let (decoded, usage) = heap_usage(|| clip.visit_frames(|_, _| Ok(())));
    decoded?;
    assert_eq!((usage.peak_bytes, usage.live_bytes), (7, 0));
    Ok(())
}

#[test]
fn video_apng_container_chunk_order_and_probe_boundaries() -> Result<()> {
    let good = case_one(1, 1, 8, 0, &stored(&[0, 42]));
    let still = rgb_png(3, 2, &[RED; 6]);
    let mut late_control = still.clone();
    let mut actl = Vec::new();
    animation(&mut actl, 2);
    late_control.splice(still.len() - 12..still.len() - 12, actl.clone());
    assert!(!is_animated_png(late_control.iter().copied()));
    assert_eq!(error(&late_control), MALFORMED);
    assert_eq!(
        crate::image::decode(&late_control)?,
        crate::image::decode(&still)?
    );
    for bytes in [&good[..], &still, &good[..42]] {
        assert!(!is_animated_png(bytes.iter().copied()));
    }

    let mut missing_fdat = fallback_apng(2);
    let fdat = missing_fdat
        .windows(4)
        .rposition(|tag| tag == b"fdAT")
        .expect("last fdAT");
    let iend = missing_fdat.len() - 12;
    missing_fdat.drain(fdat - 4..iend);
    assert_eq!(error(&missing_fdat), MALFORMED);

    for (kind, body, at) in [
        (b"acTL", &[0, 0, 0, 1, 0, 0, 0, 0][..], 53),
        (b"IHDR", &good[16..29], 33),
        (b"PLTE", &[0, 0, 0][..], 33), // Palette forbidden for grayscale.
        (b"tRNS", &[0][..], 33),
        (b"tRNS", &[0, 0][..], good.len() - 12), // After IDAT.
        (b"IDAT", &[][..], good.len() - 12),
    ] {
        let mut insertion = Vec::new();
        if kind == b"IDAT" {
            chunk(&mut insertion, b"tEXt", b"separator\0between IDAT chunks");
        }
        chunk(&mut insertion, kind, body);
        let mut bytes = good.clone();
        bytes.splice(at..at, insertion);
        assert_eq!(error(&bytes), MALFORMED, "chunk {kind:?}");
    }

    let mut indexed = header(1, 1, 1, 3, 0);
    indexed.extend_from_slice(&good[33..]);
    assert_eq!(error(&indexed), MALFORMED, "indexed PNG requires PLTE");
    for palette in [&[0][..], &[0; 9]] {
        let mut bytes = indexed.clone();
        let mut plte = Vec::new();
        chunk(&mut plte, b"PLTE", palette);
        bytes.splice(33..33, plte);
        assert_eq!(error(&bytes), MALFORMED);
    }
    let mut plte = Vec::new();
    chunk(&mut plte, b"PLTE", &GREEN);
    indexed.splice(33..33, plte.clone());
    expect_pixels(&indexed, &[&GREEN])?;
    let mut duplicate = indexed.clone();
    duplicate.splice(33..33, plte);
    assert_eq!(error(&duplicate), MALFORMED);
    let mut trns = Vec::new();
    chunk(&mut trns, b"tRNS", &[0]);
    let mut before_palette = indexed.clone();
    before_palette.splice(33..33, trns.clone());
    assert_eq!(error(&before_palette), MALFORMED);
    indexed.splice(48..48, trns.repeat(2));
    assert_eq!(error(&indexed), MALFORMED);

    let mut iend_payload = good[..good.len() - 12].to_vec();
    chunk(&mut iend_payload, b"IEND", &[0]);
    assert_eq!(error(&iend_payload), MALFORMED);
    Ok(())
}
