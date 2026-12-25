//! Small encoded inputs for public image admission and decoder error paths.

use rustymetal::Error;
use rustymetal::image::{self, MAX_DIM, MAX_PIXELS, RgbImage};

fn format_error<T: std::fmt::Debug>(result: rustymetal::Result<T>, want: &str) {
    assert!(
        matches!(&result, Err(Error::Format(message)) if message.contains(want)),
        "expected image format error containing {want:?}, got {result:?}"
    );
}

fn pixel_limit(bytes: &[u8], limit: usize) {
    let result = image::decode_with_limit(bytes, limit);
    assert!(
        matches!(&result, Err(Error::InvalidArgument(message)) if message.contains("exceeds the limit")),
        "expected image size refusal at {limit} pixels, got {result:?}"
    );
}

fn assert_rgb(image: RgbImage, width: u32, height: u32, rgb: &[u8]) {
    assert_eq!((image.width, image.height), (width, height));
    assert_eq!(image.pixels, rgb);
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    // The reference-compatible decoder ignores CRCs.
    out.extend_from_slice(&[0; 4]);
}

fn png_header(w: u32, h: u32, color_type: u8) -> Vec<u8> {
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = w.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    out
}

fn png(w: u32, h: u32, palette: Option<&[u8]>, zlib: &[u8]) -> Vec<u8> {
    let mut out = png_header(w, h, if palette.is_some() { 3 } else { 0 });
    if let Some(palette) = palette {
        png_chunk(&mut out, b"PLTE", palette);
    }
    png_chunk(&mut out, b"IDAT", zlib);
    png_chunk(&mut out, b"IEND", &[]);
    out
}

fn zlib_stored(data: &[u8]) -> Vec<u8> {
    let len = u16::try_from(data.len()).unwrap();
    let mut out = vec![0x78, 0x01, 0x01]; // zlib header, final uncompressed block
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(&(!len).to_le_bytes());
    out.extend_from_slice(data);
    let (a, b) = data.iter().fold((1u32, 0u32), |(a, b), &byte| {
        let a = (a + u32::from(byte)) % 65521;
        (a, (b + a) % 65521)
    });
    out.extend_from_slice(&((b << 16) | a).to_be_bytes());
    out
}

#[test]
fn png_admits_dimensions_before_reading_chunks_or_allocating_pixels() {
    let zero = png_header(0, 1, 0);
    format_error(image::dimensions(&zero), "zero image dimension");
    format_error(image::decode(&zero), "zero image dimension");

    let max_edge = MAX_DIM as u32;
    let exact_edge = png_header(max_edge, 1, 0);
    assert_eq!(image::dimensions(&exact_edge).unwrap(), (MAX_DIM, 1));
    format_error(image::decode(&exact_edge), "unexpected end of data");
    pixel_limit(&png_header(max_edge + 1, 1, 0), usize::MAX);
    pixel_limit(&png_header(u32::MAX, u32::MAX, 0), usize::MAX);

    let exact_pixels = png_header(8192, 4096, 0);
    assert_eq!(8192 * 4096, MAX_PIXELS);
    format_error(
        image::decode_with_limit(&exact_pixels, usize::MAX),
        "unexpected end of data",
    );
    pixel_limit(&png_header(8192, 4097, 0), usize::MAX);

    let mut duplicate = png_header(1, 1, 0);
    duplicate.extend_from_slice(&png_header(1, 1, 0)[8..]);
    format_error(image::decode(&duplicate), "bad PNG IHDR");

    let mut oversized_chunk = png_header(1, 1, 0);
    oversized_chunk.extend_from_slice(&u32::MAX.to_be_bytes());
    oversized_chunk.extend_from_slice(b"IDAT");
    format_error(image::decode(&oversized_chunk), "unexpected end of data");
}

#[test]
fn png_inflate_and_scanline_validation_use_the_declared_row_budget() {
    // A fixed Huffman zlib stream of 32 zero bytes, including a length/distance copy.
    const FIXED: &[u8] = &[120, 1, 99, 96, 192, 15, 0, 0, 32, 0, 1];
    let exact = png(31, 1, None, FIXED);
    assert_rgb(
        image::decode_with_limit(&exact, 31).unwrap(),
        31,
        1,
        &[0; 93],
    );
    pixel_limit(&exact, 30);
    format_error(
        image::decode(&png(30, 1, None, FIXED)),
        "decompressed data larger than expected",
    );
    format_error(
        image::decode(&png(32, 1, None, FIXED)),
        "PNG image data too short",
    );

    let stored = zlib_stored(&[0, 7, 9]);
    format_error(
        image::decode(&png(1, 1, None, &stored)),
        "decompressed data larger than expected",
    );
    let mut corrupt = stored;
    corrupt[5] ^= 1; // LEN and NLEN must complement each other.
    format_error(
        image::decode(&png(2, 1, None, &corrupt)),
        "stored block length check failed",
    );
    format_error(
        image::decode(&png(1, 1, None, &[0x78, 0x00])),
        "bad zlib header",
    );
    // Dynamic block with three one-bit code-length symbols.
    let invalid_codes = [0x78, 0x01, 0x05, 0x00, 0x92, 0x00];
    format_error(
        image::decode(&png(1, 1, None, &invalid_codes)),
        "deflate Huffman code over-subscribed",
    );

    let palette = [10, 20, 30, 40, 50, 60];
    let indexed = |filter, index| png(1, 1, Some(&palette), &zlib_stored(&[filter, index]));
    assert_rgb(image::decode(&indexed(0, 1)).unwrap(), 1, 1, &[40, 50, 60]);
    format_error(
        image::decode(&indexed(0, 2)),
        "PNG palette index out of range",
    );
    format_error(image::decode(&indexed(5, 1)), "bad PNG filter type");
    format_error(
        image::decode(&png(1, 1, Some(&palette[..5]), &zlib_stored(&[0, 0]))),
        "bad PNG palette",
    );
}

fn jpeg_segment(marker: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = vec![0xff, 0xd8, 0xff, marker];
    out.extend_from_slice(&(payload.len() as u16 + 2).to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn jpeg_rejects_invalid_tables_and_early_frame_sizes() {
    let mut dht = [0; 20];
    dht[1] = 3; // Three symbols cannot have one-bit codes.
    dht[17..].copy_from_slice(&[0, 1, 2]);
    format_error(
        image::decode(&jpeg_segment(0xc4, &dht)),
        "bad JPEG Huffman code lengths",
    );
    dht[0] = 0x20;
    format_error(
        image::decode(&jpeg_segment(0xc4, &dht)),
        "bad JPEG DHT class / id",
    );
    format_error(image::decode(&jpeg_segment(0xdb, &[0x04])), "bad JPEG DQT");
    format_error(
        image::decode(&jpeg_segment(0xdb, &[0, 1])),
        "unexpected end of data",
    );
    format_error(
        image::decode(&[0xff, 0xd8, 0xff, 0xdb, 0, 1]),
        "bad JPEG segment length",
    );

    // SOF0 segment begins with sample precision, height and width.
    format_error(
        image::decode(&jpeg_segment(0xc0, &[8, 0, 1, 0, 0])),
        "zero image dimension",
    );
    pixel_limit(
        &jpeg_segment(0xc0, &[8, 0xff, 0xff, 0xff, 0xff]),
        usize::MAX,
    );
}

fn gif(index: u8, x: u8) -> Vec<u8> {
    let mut out = b"GIF89a\x01\0\x01\0\x80\0\0".to_vec();
    out.extend_from_slice(&[10, 20, 30, 40, 50, 60]); // Global table, two RGB entries.
    out.extend_from_slice(&[0x2c, x, 0, 0, 0, 1, 0, 1, 0, 0]); // 1 x 1 frame.
    let codes = 4u16 | (u16::from(index) << 3) | (5 << 6); // Clear, literal, end.
    out.extend_from_slice(&[2, 2]); // Min code size, sub-block length.
    out.extend_from_slice(&codes.to_le_bytes());
    out.extend_from_slice(&[0, 0x3b]);
    out
}

fn bmp(index: u8) -> Vec<u8> {
    let mut out = vec![0u8; 66]; // File header, BITMAPINFOHEADER, two BGRA entries, padded row.
    out[..2].copy_from_slice(b"BM");
    out[2..6].copy_from_slice(&66u32.to_le_bytes());
    out[10..14].copy_from_slice(&62u32.to_le_bytes());
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&1i32.to_le_bytes());
    out[22..26].copy_from_slice(&(-1i32).to_le_bytes()); // Top-down one-row image.
    out[26..30].copy_from_slice(&[1, 0, 8, 0]);
    out[46..50].copy_from_slice(&2u32.to_le_bytes());
    out[54..62].copy_from_slice(&[30, 20, 10, 0, 60, 50, 40, 0]);
    out[62] = index;
    out
}

#[test]
fn gif_and_bmp_bound_frame_rows_and_palette_access() {
    let good_gif = gif(1, 0);
    assert_rgb(image::decode(&good_gif).unwrap(), 1, 1, &[40, 50, 60]);
    pixel_limit(&good_gif, 0);
    // The GIF decoder's guarded lookup leaves the pixel black for an absent entry.
    assert_rgb(image::decode(&gif(2, 0)).unwrap(), 1, 1, &[0, 0, 0]);
    format_error(image::decode(&gif(1, 1)), "GIF frame outside the canvas");
    format_error(
        image::decode(&good_gif[..good_gif.len() - 3]),
        "unexpected end of data",
    );
    let mut zero_gif = good_gif;
    zero_gif[6..8].fill(0);
    format_error(image::decode(&zero_gif), "zero image dimension");

    let good_bmp = bmp(1);
    assert_rgb(image::decode(&good_bmp).unwrap(), 1, 1, &[40, 50, 60]);
    pixel_limit(&good_bmp, 0);
    format_error(image::decode(&bmp(2)), "BMP palette index out of range");
    format_error(
        image::decode(&good_bmp[..good_bmp.len() - 1]),
        "unexpected end of data",
    );
    let mut huge_bmp = good_bmp;
    huge_bmp[22..26].copy_from_slice(&i32::MIN.to_le_bytes());
    pixel_limit(&huge_bmp, usize::MAX);
}

#[test]
fn webp_dimensions_and_decode_agree_on_bad_container_and_frame_headers() {
    let lossy = include_bytes!("../fixtures/images/webp/ly_q75_67x45.webp");
    let lossless = include_bytes!("../fixtures/images/webp/ll_photo_67x45.webp");
    let both_fail = |bytes: &[u8], message| {
        format_error(image::dimensions(bytes), message);
        format_error(image::decode(bytes), message);
    };
    for (bytes, fourcc) in [(lossy.as_slice(), b"VP8 "), (lossless.as_slice(), b"VP8L")] {
        assert_eq!(&bytes[12..16], fourcc);
        assert_eq!(image::dimensions(bytes).unwrap(), (67, 45));
        pixel_limit(bytes, 67 * 45 - 1);
        let mut bad_riff = bytes.to_vec();
        bad_riff[4..8].copy_from_slice(&11u32.to_le_bytes());
        both_fail(&bad_riff, "bad WebP RIFF size");
        let mut bad_chunk = bytes.to_vec();
        bad_chunk[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
        both_fail(&bad_chunk, "truncated WebP chunk");
    }

    let mut bad_lossy = lossy.to_vec();
    bad_lossy[20] = (bad_lossy[20] & !0x0e) | 0x08;
    both_fail(&bad_lossy, "bad WebP lossy profile");
    let mut zero_lossy = lossy.to_vec();
    zero_lossy[26..28].fill(0);
    both_fail(&zero_lossy, "bad WebP lossy frame size");

    let mut bad_lossless = lossless.to_vec();
    bad_lossless[24] |= 0x20;
    both_fail(&bad_lossless, "bad WebP lossless signature");
    let mut huge_lossless = lossless.to_vec();
    huge_lossless[21..25].copy_from_slice(&0x0fff_ffffu32.to_le_bytes());
    assert_eq!(image::dimensions(&huge_lossless).unwrap(), (16_384, 16_384));
    pixel_limit(&huge_lossless, usize::MAX);
}
