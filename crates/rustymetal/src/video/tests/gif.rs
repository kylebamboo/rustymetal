use super::*;

const RED: [u8; 3] = [250, 30, 10];
const GREEN: [u8; 3] = [30, 250, 10];
const BLUE: [u8; 3] = [10, 30, 250];
const PALETTE: [u8; 12] = [250, 30, 10, 30, 250, 10, 10, 30, 250, 255, 255, 255];

fn screen(w: u16, h: u16, global: bool) -> Vec<u8> {
    let mut out = b"GIF89a".to_vec();
    out.extend(w.to_le_bytes());
    out.extend(h.to_le_bytes());
    out.extend([if global { 0x81 } else { 0 }, 0, 0]);
    if global {
        out.extend(PALETTE);
    }
    out
}

fn gce(packed: u8, index: u8) -> [u8; 8] {
    [0x21, 0xf9, 4, packed, 71, 10, index, 0]
}

fn pack(codes: impl IntoIterator<Item = (u16, u8)>) -> Vec<u8> {
    let (mut acc, mut bits) = (0u32, 0);
    let mut out = Vec::new();
    for (code, width) in codes {
        assert!(code < 1 << width);
        acc |= u32::from(code) << bits;
        bits += width;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
    if bits != 0 {
        out.push(acc as u8);
    }
    out
}

fn literals(indices: &[u8]) -> Vec<u8> {
    pack(
        indices
            .iter()
            .flat_map(|&i| [(4, 3), (u16::from(i), 3)])
            .chain([(5, 3)]),
    )
}

fn subblocks(out: &mut Vec<u8>, payload: &[u8], chunk: usize) {
    for part in payload.chunks(chunk) {
        out.push(part.len() as u8);
        out.extend(part);
    }
    out.push(0);
}

fn frame(rect: [u16; 4], flags: u8, local: &[u8], min: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0x2c];
    for field in rect {
        out.extend(field.to_le_bytes());
    }
    out.push(flags);
    out.extend(local);
    out.push(min);
    subblocks(&mut out, payload, 255);
    out
}

fn pixel(x: u16, y: u16, index: u8) -> Vec<u8> {
    frame([x, y, 1, 1], 0, &[], 2, &literals(&[index]))
}

fn complete(mut bytes: Vec<u8>, blocks: &[&[u8]]) -> Vec<u8> {
    for block in blocks {
        bytes.extend_from_slice(block);
    }
    bytes.push(0x3b);
    bytes
}

fn assert_gif_error(bytes: &[u8], message: &str) {
    match EncodedVideo::parse(bytes).expect_err("expected GIF refusal") {
        Error::Format(actual) | Error::Unsupported(actual) | Error::InvalidArgument(actual) => {
            assert_eq!(actual, message);
        }
        err => panic!("{err}"),
    }
}

#[test]
fn video_gif_probe_follows_extents_and_commits_at_truncated_second_tag() -> Result<()> {
    use crate::tmp_path::TmpPath;
    use std::io::Write;

    let fake_tags = [0x21, 0xfe, 3, 0x2c, 0x3b, 0x2c, 0];
    let still = complete(screen(1, 1, true), &[&fake_tags, &pixel(0, 0, 0)]);
    let stopped = [&still[..still.len() - 1], &[0x21, 0xfe, 5, 0x2c][..]].concat();
    let second = [&still[..still.len() - 1], &[0x2c][..]].concat();
    let tail = [&still[..], &[0x2c, 0x2c][..]].concat();
    for (bytes, expected) in [
        (&still, false),
        (&stopped, false),
        (&tail, false),
        (&second, true),
    ] {
        let (animated, usage) = heap_usage(|| is_animated_gif(bytes.iter().copied()));
        assert_eq!(animated, expected);
        assert_eq!(usage.peak_bytes, 0);
    }
    let dir = TmpPath::dir("gif-probe", "pinned");
    let path = dir.join("clip.gif");
    std::fs::write(&path, &tail).expect("write GIF");
    let FrameInput::Still(probed) = probe_frame_input(&path)? else {
        panic!("GIF trailer stops the probe");
    };
    let moved = dir.join("original");
    std::fs::rename(&path, &moved).expect("rename GIF");
    std::fs::write(&path, &second).expect("replace with truncated animation");
    std::fs::OpenOptions::new()
        .append(true)
        .open(&moved)
        .expect("append GIF")
        .write_all(b"extra")
        .expect("grow GIF");
    assert_eq!(probed.read()?, tail);
    let FrameInput::Encoded(encoded) = probe_frame_input(&path)? else {
        panic!("the second tag commits to encoded video");
    };
    assert_eq!(encoded, second);
    assert_gif_error(&encoded, "video: malformed GIF container");
    assert!(
        matches!(probe_frame_input_with_encoded(&path, false), Err(Error::InvalidArgument(s))
        if s == "video: encoded video cannot be combined with additional --video-frames entries")
    );
    Ok(())
}

#[test]
fn video_gif_disposal_background_transparency_and_interlace_are_byte_exact() -> Result<()> {
    let interlaced = frame(
        [2, 0, 1, 5],
        0xc0,
        &[10, 30, 250, 30, 250, 10],
        2,
        &literals(&[0, 1, 1, 0, 0]), // Physical row order: 0, 4, 2, 1, 3.
    );
    let movie = complete(
        screen(3, 5, true),
        &[
            &pixel(0, 0, 1), // Disposal 0: keep green.
            &gce(1 << 2, 0),
            &pixel(1, 0, 1), // Disposal 1: keep green.
            &gce(2 << 2, 0),
            &pixel(0, 0, 2), // Disposal 2: restore red at (0, 0).
            &gce(3 << 2 | 1, 3),
            &frame([0, 0, 2, 1], 0, &[], 2, &literals(&[3, 2])),
            &interlaced, // Disposal 3 restored (0, 0) red and (1, 0) green.
        ],
    );
    let expected = [
        [
            GREEN, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED,
        ],
        [
            GREEN, GREEN, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED,
        ],
        [
            BLUE, GREEN, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED,
        ],
        [
            RED, BLUE, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED, RED,
        ],
        [
            RED, GREEN, BLUE, RED, RED, BLUE, RED, RED, GREEN, RED, RED, BLUE, RED, RED, GREEN,
        ],
    ];
    EncodedVideo::parse(&movie)?.visit_frames(|i, rgb| {
        assert_eq!((rgb.width, rgb.height), (3, 5));
        assert_eq!(rgb.pixels, expected[i].as_flattened());
        Ok(())
    })?;

    let local = [30, 250, 10, 255, 255, 255];
    let solid = frame([1, 0, 1, 1], 0x80, &local, 2, &literals(&[0]));
    let transparent_oob = frame([0, 0, 1, 1], 0x80, &local, 2, &literals(&[3]));
    let no_global = complete(screen(2, 1, false), &[&solid, &gce(1, 3), &transparent_oob]);
    EncodedVideo::parse(&no_global)?.visit_frames(|_, rgb| {
        assert_eq!(rgb.pixels, [[0, 0, 0], GREEN].as_flattened());
        Ok(())
    })?;
    assert_gif_error(
        &complete(screen(2, 1, false), &[&transparent_oob]),
        "video: malformed GIF LZW stream",
    );
    Ok(())
}

#[test]
fn video_gif_strict_container_and_feature_refusals() -> Result<()> {
    let px = pixel(0, 0, 0);
    let mut v87 = screen(1, 1, true);
    v87[4] = b'7';
    EncodedVideo::parse(&complete(v87.clone(), &[&px]))?;
    let app = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00";
    let comment = b"\x21\xfe\x03tag\x00";
    EncodedVideo::parse(&complete(
        screen(1, 1, true),
        &[&gce(0, 0), app, comment, &px],
    ))?;
    let malformed = "video: malformed GIF container";
    for blocks in [
        vec![],
        vec![&gce(0, 0)[..], &gce(0, 0), &px],
        vec![&px, &gce(0, 0)],
        vec![&[0x21, 0xf9, 3, 0, 0, 0, 0, 0], &px],
        vec![&[0x21, 0xf9, 4, 0, 0, 0, 0, 1], &px],
        vec![&gce(0x20, 0), &px],
        vec![&[0x21, 0xff, 10], &px],
        vec![&px, &[0x21, 0xfe, 3, 1]],
        vec![&px, &[0x21, 0xff, 11, 1]],
        vec![&px, &[0x21, 0xfe, 0, 0x20]],
        vec![&px, &[0x3b]],
    ] {
        assert_gif_error(&complete(screen(1, 1, true), &blocks), malformed);
    }
    for (version, block) in [
        (v87, gce(0, 0).to_vec()),
        (screen(1, 1, true), gce(2, 0).to_vec()),
        (screen(1, 1, true), gce(4 << 2, 0).to_vec()),
        (screen(1, 1, true), vec![0x21, 0x01]),
        (screen(1, 1, true), vec![0x21, 0xed]),
    ] {
        assert_gif_error(
            &complete(version, &[&block, &px]),
            "video: unsupported GIF feature",
        );
    }
    let mut bad_bg = screen(1, 1, true);
    bad_bg[11] = 4;
    for bytes in [
        b"GIF89a".to_vec(),
        complete(bad_bg, &[&px]),
        complete(screen(0, 1, true), &[&px]),
        complete(screen(1, 1, false), &[&px]),
        complete(screen(1, 1, true), &[&pixel(1, 0, 0)]),
        complete(
            screen(1, 1, true),
            &[&frame([0, 0, 0, 1], 0, &[], 2, &literals(&[0]))],
        ),
        complete(
            screen(1, 1, true),
            &[&frame([0, 0, 1, 1], 0x08, &[], 2, &literals(&[0]))],
        ),
        complete(
            screen(1, 1, true),
            &[&[0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0x81, 1, 2, 3]],
        ),
        complete(
            screen(1, 1, true),
            &[&[0x2c, 0, 0, 0, 0, 1, 0, 1, 0, 0, 2, 0xff, 0]],
        ),
        [screen(1, 1, true), px.clone()].concat(),
    ] {
        assert_gif_error(&bytes, malformed);
    }
    Ok(())
}

#[test]
fn video_gif_lzw_exact_width_changes_kwkwk_deferred_clear_and_late_errors() -> Result<()> {
    // No initial clear, then 4090 dictionary insertions with literal zero. GIF
    // increases the code width after the 3rd, 11th, 27th, ... emitted literal.
    let mut codes = vec![(0, 3); 3];
    for width in 4..12 {
        codes.extend(std::iter::repeat_n((0, width), 1 << (width - 1)));
    }
    codes.extend(std::iter::repeat_n((0, 12), 2047));
    assert_eq!(codes.len(), 4090);
    codes.extend([
        (6, 12),
        (4095, 12),
        (0, 12),
        (4, 12),
        (2, 3),
        (6, 3),
        (5, 3),
    ]);
    let payload = pack(codes);
    // The final 12-bit dictionary entry is installed while emitting code 6, then
    // reused with a full table. After the reset, code 6 represents the blue pair.
    let mut row = frame([0, 0, 1366, 3], 0, &[], 2, &[]);
    row.pop();
    subblocks(&mut row, &payload, 1); // Every multi-byte code crosses a sub-block.
    let movie = complete(screen(1366, 3, true), &[&row]);
    let (clip, usage) = heap_usage(|| EncodedVideo::parse(&movie));
    assert_eq!(usage.peak_bytes, 0, "validation must not allocate");
    clip?.visit_frames(|_, rgb| {
        assert_eq!(rgb.pixels[..(4098 - 3) * 3], RED.repeat(4098 - 3));
        assert_eq!(rgb.pixels[(4098 - 3) * 3..], BLUE.repeat(3));
        Ok(())
    })?;

    for (min, payload) in [
        (1, vec![0]),
        (9, vec![0]),
        (2, pack([(5, 3)])),                 // Early EOI.
        (2, pack([(0, 3)])),                 // Missing EOI.
        (2, pack([(4, 3), (6, 3), (5, 3)])), // Nonliteral after reset.
        (2, pack([(0, 3), (7, 3), (5, 3)])), // Impossible forward reference.
        (2, pack([(0, 3), (6, 3), (5, 3)])), // Expansion overshoots.
        (2, pack([(0, 3), (4, 3), (5, 3)])), // Clear between the final pixel and EOI.
        (2, vec![0x28, 0]),                  // Full payload byte after EOI.
    ] {
        let late = frame([0, 0, 1, 1], 0, &[], min, &payload);
        assert_gif_error(
            &complete(screen(1, 1, true), &[&pixel(0, 0, 0), &late]),
            "video: malformed GIF LZW stream",
        );
    }
    let mut trailing_block = frame([0, 0, 1, 1], 0, &[], 2, &[0xe8]);
    trailing_block.splice(trailing_block.len() - 1.., [1, 0, 0]);
    assert_gif_error(
        &complete(screen(1, 1, true), &[&trailing_block]),
        "video: malformed GIF LZW stream",
    );
    for (min, payload) in [(2, vec![0xe8]), (8, pack([(0, 9), (257, 9)]))] {
        let pad = frame([0, 0, 1, 1], 0, &[], min, &payload);
        EncodedVideo::parse(&complete(screen(1, 1, true), &[&pad]))?;
    }
    Ok(())
}

#[test]
fn video_gif_encoded_block_sample_frame_pixel_and_preparation_boundaries() -> Result<()> {
    let px = pixel(0, 0, 0);
    let header = screen(1, 1, true);

    let mut blocks = [0x21, 0xfe, 0].repeat(1023);
    EncodedVideo::parse(&complete(header.clone(), &[&blocks, &px]))?;
    blocks.extend([0x21, 0xfe, 0]);
    assert_gif_error(
        &complete(header.clone(), &[&blocks, &px]),
        "video: GIF block count exceeds 1024",
    );

    let mut comment = vec![0x21, 0xfe];
    comment.extend([1, 0x2c].repeat(131_071));
    comment.push(0);
    EncodedVideo::parse(&complete(header.clone(), &[&comment, &px]))?;
    comment.splice(comment.len() - 1.., [1, 0, 0]);
    assert_gif_error(
        &complete(header.clone(), &[&comment, &px]),
        "video: GIF sub-block count exceeds 131072",
    );

    // Repeated Clear keeps all codes at three bits. Fit a single literal and
    // the required EOI at the end of the largest permitted payload.
    let mut payload =
        pack(std::iter::repeat_n((4, 3), MAX_SAMPLE * 8 / 3 - 2).chain([(0, 3), (5, 3)]));
    assert_eq!(payload.len(), MAX_SAMPLE);
    let at_limit = frame([0, 0, 1, 1], 0, &[], 2, &payload);
    EncodedVideo::parse(&complete(header.clone(), &[&at_limit]))?;
    payload.push(0);
    let over_limit = frame([0, 0, 1, 1], 0, &[], 2, &payload);
    assert_gif_error(
        &complete(header.clone(), &[&over_limit]),
        "video: frame exceeds 4194304 encoded bytes",
    );

    let mut comment = vec![0x21, 0xfe];
    let padding = MAX_ENCODED - header.len() - 2 - px.len() - comment.len();
    for i in 0..padding / 256 {
        assert_eq!(comment.len(), 2 + i * 256);
        comment.push(255);
        comment.extend([0; 255]);
    }
    let tail = padding % 256;
    assert!(tail > 1);
    comment.push((tail - 1) as u8);
    comment.resize(comment.len() + tail - 1, 0);
    comment.push(0);
    let mut exact = complete(header.clone(), &[&comment, &px]);
    assert_eq!(exact.len(), MAX_ENCODED);
    EncodedVideo::parse(&exact)?;
    exact.push(0);
    assert_gif_error(&exact, "video: encoded size exceeds 16777216 bytes");

    EncodedVideo::parse(&complete(header.clone(), &[px.as_slice(); MAX_FRAMES]))?;
    assert_gif_error(
        &complete(header, &[px.as_slice(); MAX_FRAMES + 1]),
        "video: frame count exceeds 32",
    );
    EncodedVideo::parse(&complete(screen(2048, 1024, true), &[px.as_slice(); 4]))?;
    assert_gif_error(
        &complete(screen(2048, 1024, true), &[px.as_slice(); 5]),
        "video: total pixels exceed 8388608",
    );
    for (w, h) in [(2049, 1), (2048, 1025)] {
        assert_gif_error(
            &complete(screen(w, h, true), &[&px]),
            "video: frame dimensions exceed limit",
        );
    }

    let mut bytes = Vec::with_capacity(4096);
    bytes.extend(complete(screen(8, 8, true), &[&gce(3 << 2, 0), &px, &px]));
    let clip = EncodedVideo::parse_buffer(&bytes)?;
    let retained = 8 * 8 * 3 + 3;
    let (visit, heap) = heap_usage(|| clip.visit_frames(|_, _| Ok(())));
    visit?;
    assert_eq!(heap.peak_bytes, retained + 8 * 8 * 3);
    assert_eq!(heap.live_bytes, 0);
    let slack = MAX_PREPARATION - bytes.capacity() - retained - clip.decode_peak();
    clip.check_preparation(slack, 0)?;
    assert!(
        matches!(clip.check_preparation(slack + 1, 0), Err(Error::InvalidArgument(s))
        if s == "video: preparation exceeds 67108864 bytes")
    );
    assert!(
        matches!(clip.check_preparation(slack, clip.decode_peak() + 1), Err(Error::InvalidArgument(s))
        if s == "video: preparation exceeds 67108864 bytes")
    );
    for i in 0..3 {
        let (result, usage) =
            heap_usage(|| image::with_buffer_alloc_failure(i, || clip.visit_frames(|_, _| Ok(()))));
        assert!(matches!(result, Err(Error::Allocation { bytes }) if bytes > 0));
        assert_eq!(usage.live_bytes, 0);
    }

    let single = complete(screen(8, 8, true), &[&gce(3 << 2, 0), &px]);
    let clip = EncodedVideo::parse(&single)?;
    let (visit, heap) = heap_usage(|| clip.visit_frames(|_, _| Ok(())));
    visit?;
    assert_eq!(heap.peak_bytes, retained);
    assert_eq!(heap.live_bytes, 0);
    Ok(())
}
