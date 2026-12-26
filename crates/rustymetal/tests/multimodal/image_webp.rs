//! WebP decoding (docs/VISION.md §2): lossless and lossy fixtures decode to exactly libwebp's
//! RGB bytes (hashes in `fixtures/images/webp/expected.txt`, measured with `dwebp -nodither`),
//! the container is validated (canvas / size checks, unknown chunks skipped),
//! the pixel limit is checked before allocation, and corrupt input is an error, never a panic.

use reference::rng::Rng;
use rustymetal::image::{self, Format};
use rustymetal::Error;
use std::path::PathBuf;

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images/webp")
}

fn fnv1a64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x0100_0000_01b3))
}

fn expected() -> Vec<(String, u32, u32, u64)> {
    let txt = std::fs::read_to_string(dir().join("expected.txt")).unwrap_or_default();
    txt.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .filter_map(|l| {
            let f: Vec<&str> = l.split_whitespace().collect();
            Some((f[0].to_string(), f[1].parse().ok()?, f[2].parse().ok()?, u64::from_str_radix(f[3], 16).ok()?))
        })
        .collect()
}

fn read(name: &str) -> Vec<u8> {
    std::fs::read(dir().join(name)).unwrap_or_default()
}

/// A RIFF/WEBP file made of `(fourcc, payload)` chunks (payloads padded to even size).
fn riff(chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut body = b"WEBP".to_vec();
    for (id, d) in chunks {
        body.extend_from_slice(*id);
        body.extend_from_slice(&(d.len() as u32).to_le_bytes());
        body.extend_from_slice(d);
        if d.len() % 2 == 1 {
            body.push(0);
        }
    }
    let mut out = b"RIFF".to_vec();
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    out
}

/// The payload of the first `VP8 ` / `VP8L` chunk of a simple-format file.
fn payload(file: &[u8]) -> (bool, Vec<u8>) {
    let n = u32::from_le_bytes([file[16], file[17], file[18], file[19]]) as usize;
    (&file[12..16] == b"VP8L", file[20..20 + n].to_vec())
}

fn vp8x(flags: u8, w: usize, h: usize) -> Vec<u8> {
    let mut d = vec![flags, 0, 0, 0];
    d.extend_from_slice(&((w - 1) as u32).to_le_bytes()[..3]);
    d.extend_from_slice(&((h - 1) as u32).to_le_bytes()[..3]);
    d
}

#[test]
fn fixtures_match_libwebp_pixels() {
    let exp = expected();
    assert!(exp.len() >= 30, "fixture manifest missing ({} entries)", exp.len());
    let mut bad = Vec::new();
    for (name, w, h, hash) in &exp {
        let bytes = read(name);
        assert_eq!(image::detect(&bytes), Format::WebP, "{name}");
        match image::decode(&bytes) {
            Ok(im) if im.width == *w && im.height == *h && fnv1a64(&im.pixels) == *hash => {}
            Ok(im) => bad.push(format!("{name}: got {}x{} {:016x}, want {w}x{h} {hash:016x}", im.width, im.height, fnv1a64(&im.pixels))),
            Err(e) => bad.push(format!("{name}: {e}")),
        }
        assert_eq!(image::dimensions(&bytes).ok(), Some((*w as usize, *h as usize)), "{name}");
    }
    assert!(bad.is_empty(), "{} of {} fixtures differ from libwebp:\n{}", bad.len(), exp.len(), bad.join("\n"));
}

#[test]
fn extended_static_container_is_parsed() {
    let plain = read("ll_photo_67x45.webp");
    let (lossless, data) = payload(&plain);
    assert!(lossless);
    let want = image::decode(&plain).expect("plain file decodes");
    // VP8X with an ICC profile and an unknown chunk before the image: same pixels
    let wrapped = riff(&[(b"VP8X", vp8x(0x30, 67, 45)), (b"ICCP", vec![1, 2, 3]), (b"ZZZZ", vec![9; 4]), (b"VP8L", data.clone())]);
    assert_eq!(image::decode(&wrapped).expect("wrapped file decodes"), want);
    // a canvas that differs from the image is corrupt
    let bad_canvas = riff(&[(b"VP8X", vp8x(0, 68, 45)), (b"VP8L", data.clone())]);
    assert!(matches!(image::decode(&bad_canvas), Err(Error::Format(_))));
    // a RIFF size beyond the file is tolerated while the image chunk is intact
    let mut long = plain.clone();
    long[4..8].copy_from_slice(&(plain.len() as u32 + 100).to_le_bytes());
    assert_eq!(image::decode(&long).expect("oversized RIFF size is clamped"), want);
    // a file without image data, a short header
    // and a non-key frame reports the same error from dimensions() as from decode()
    let (_, mut lossy) = payload(&read("ly_q75_67x45.webp"));
    lossy[0] |= 1;
    let f = riff(&[(b"VP8 ", lossy)]);
    assert!(matches!(image::dimensions(&f), Err(Error::Unsupported(_))));
    assert!(matches!(image::decode(&f), Err(Error::Unsupported(_))));
    assert!(matches!(image::decode(&riff(&[(b"EXIF", vec![0; 8])])), Err(Error::Format(_))));
    assert!(matches!(image::decode(b"RIFF\x04\0\0\0WEBP"), Err(Error::Format(_))));
}

#[test]
fn size_limit_is_checked_before_allocation() {
    let f = read("ll_photo_67x45.webp");
    assert!(image::decode_with_limit(&f, 3015).is_ok());
    assert!(matches!(image::decode_with_limit(&f, 3014), Err(Error::InvalidArgument(_))));
    // a lossless header claiming 16384 x 16384 fails on the limit, not on memory
    let mut bomb = payload(&f).1;
    let ver = (bomb[4] as u32 & 0xe0) << 24;
    bomb[1..5].copy_from_slice(&((16383u32 | (16383 << 14)) | ver).to_le_bytes());
    assert!(matches!(image::decode(&riff(&[(b"VP8L", bomb)])), Err(Error::InvalidArgument(_))));
    // so does a lossy key-frame header claiming 16383 x 16383
    let mut lossy = vec![0x10, 0, 0, 0x9d, 0x01, 0x2a, 0xff, 0x3f, 0xff, 0x3f];
    lossy.extend_from_slice(&[0; 32]);
    assert!(matches!(image::decode(&riff(&[(b"VP8 ", lossy)])), Err(Error::InvalidArgument(_))));
}

/// LSB-first bit writer for hand-made VP8L streams.
struct BitW {
    bytes: Vec<u8>,
    n: usize,
}

impl BitW {
    fn put(&mut self, v: u32, bits: usize) {
        for i in 0..bits {
            if self.n.is_multiple_of(8) {
                self.bytes.push(0);
            }
            if (v >> i) & 1 == 1 {
                let last = self.bytes.len() - 1;
                self.bytes[last] |= 1 << (self.n % 8);
            }
            self.n += 1;
        }
    }
    /// A simple one-symbol prefix code (a zero-bit code).
    fn one_symbol(&mut self, sym: u32) {
        self.put(1, 1);
        self.put(0, 1);
        if sym < 2 {
            self.put(0, 1);
            self.put(sym, 1);
        } else {
            self.put(1, 1);
            self.put(sym, 8);
        }
    }
}

/// A 64x64 lossless file whose meta image names prefix group 65535, so the stream carries 65 536
/// groups of five codes each (about 160 KB) but uses only one: the decoder must validate the
/// unused ones cheaply instead of building about 8 KB of tables for each of them.
#[test]
fn many_prefix_groups_cost_in_proportion_to_their_use() {
    let mut w = BitW { bytes: vec![0x2f], n: 8 };
    w.put(63, 14);
    w.put(63, 14);
    w.put(0, 4); // alpha hint, version
    w.put(0, 1); // no transform
    w.put(0, 1); // no colour cache
    w.put(1, 1); // meta prefix image
    w.put(0, 3); // 4-pixel tiles: a 16 x 16 meta image
    w.put(0, 1); // meta image: no colour cache
    for sym in [255, 255, 0, 0, 0] {
        w.one_symbol(sym); // every meta pixel is red 0xff, green 0xff: group 65535
    }
    for _ in 0..65536 * 5 {
        w.one_symbol(0);
    }
    let file = riff(&[(b"VP8L", w.bytes)]);
    assert!(file.len() > 150_000, "{}", file.len());
    let t = std::time::Instant::now();
    let im = image::decode(&file).expect("a valid file with many unused groups decodes");
    assert_eq!((im.width, im.height), (64, 64));
    assert!(im.pixels.iter().all(|&b| b == 0));
    let took = t.elapsed();
    assert!(took.as_secs_f64() < 0.25, "decoding took {took:?} (about 8 ms expected, 480 ms with per-group tables)");
    // and the same file truncated inside the group list is refused, also quickly
    let t = std::time::Instant::now();
    assert!(image::decode(&file[..file.len() / 2]).is_err());
    assert!(t.elapsed().as_secs_f64() < 2.0);
}

#[test]
fn every_truncation_of_a_fixture_is_an_error() {
    for name in ["ll_photo_67x45.webp", "ll_pal16_35x12.webp", "ll_alpha_67x45.webp", "ly_q75_67x45.webp", "vpx_4parts_64x96.webp", "ly_alpha_67x45.webp"] {
        let good = read(name);
        for cut in (0..good.len()).step_by(7) {
            assert!(image::decode(&good[..cut]).is_err(), "{name} cut at {cut}");
        }
        // with the RIFF size patched to match, the bitstream itself is short
        for cut in (21..good.len()).step_by(13) {
            let mut b = good[..cut].to_vec();
            b[4..8].copy_from_slice(&((cut - 8) as u32).to_le_bytes());
            b[16..20].copy_from_slice(&((cut - 20) as u32).to_le_bytes());
            assert!(image::decode(&b).is_err(), "{name} bitstream cut at {cut}");
        }
    }
}

#[test]
fn lossy_frames_other_than_displayable_key_frames_are_refused() {
    let good = read("ly_q75_67x45.webp");
    let (lossless, data) = payload(&good);
    assert!(!lossless);
    let wrap = |d: Vec<u8>| riff(&[(b"VP8 ", d)]);
    let mut inter = data.clone();
    inter[0] |= 1; // inter frame
    assert!(matches!(image::decode(&wrap(inter)), Err(Error::Unsupported(_)) | Err(Error::Format(_))));
    let mut hidden = data.clone();
    hidden[0] &= !0x10; // show_frame = 0
    assert!(matches!(image::decode(&wrap(hidden)), Err(Error::Unsupported(_))));
    let mut code = data.clone();
    code[3] ^= 0xff; // start code
    assert!(matches!(image::decode(&wrap(code)), Err(Error::Format(_))));
    // a partition length beyond the data
    let mut long = data;
    long[0..3].copy_from_slice(&[0x10 | 0xe0, 0xff, 0xff]);
    assert!(matches!(image::decode(&wrap(long)), Err(Error::Format(_))));
}

#[test]
fn alpha_chunks_are_skipped_not_decoded() {
    let f = read("ly_alpha_67x45.webp");
    let want = image::decode(&f).expect("fixture decodes");
    let pos = f.windows(4).position(|w| w == b"ALPH").expect("fixture has an ALPH chunk");
    let n = u32::from_le_bytes([f[pos + 4], f[pos + 5], f[pos + 6], f[pos + 7]]) as usize;
    let mut g = f.clone();
    g[pos + 8..pos + 8 + n].fill(0xa5);
    assert_eq!(image::decode(&g).expect("garbage alpha is ignored"), want);
}

/// Random corruption of every fixture: each result is Ok or Err, nothing panics, and the pixel
/// limit keeps corrupted headers from allocating large images.
#[test]
fn random_corruptions_never_panic() {
    let mut r = Rng::new(2027);
    let mut errs = 0usize;
    let mut total = 0usize;
    for (name, ..) in expected() {
        let good = read(&name);
        assert!(!good.is_empty(), "{name}");
        for i in 0..400 {
            let mut b = good.clone();
            for _ in 0..1 + (r.next_u32() % 4) {
                let at = 20 + (r.next_u32() as usize) % (b.len() - 20);
                match i % 3 {
                    0 => b[at] = r.next_u32() as u8,
                    1 if at + 2 <= b.len() => b[at..at + 2].copy_from_slice(&(r.next_u32() as u16).to_be_bytes()),
                    _ => b[at] ^= 1 << (r.next_u32() % 8),
                }
            }
            total += 1;
            errs += image::decode_with_limit(&b, 1 << 18).is_err() as usize;
        }
    }
    assert!(errs > total / 20, "{errs} of {total} corrupted inputs were rejected");
}

fn solid_stream(w: usize, h: usize, [r, g, b, a]: [u8; 4]) -> Vec<u8> {
    let mut bits = BitW { bytes: vec![0x2f], n: 8 };
    bits.put((w - 1) as u32, 14);
    bits.put((h - 1) as u32, 14);
    bits.put(u32::from(a < 255), 4);
    bits.put(0, 3); // no transform, cache, or meta image
    for sym in [g, r, b, a, 0] {
        bits.one_symbol(u32::from(sym));
    }
    bits.bytes
}

fn anmf(x: usize, y: usize, w: usize, h: usize, flags: u8, chunks: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut d = Vec::new();
    for v in [x / 2, y / 2, w - 1, h - 1, 100] {
        d.extend_from_slice(&(v as u32).to_le_bytes()[..3]);
    }
    d.push(flags);
    d.extend_from_slice(&riff(chunks)[12..]);
    d
}

fn animation(w: usize, h: usize, bgra: [u8; 4], frames: Vec<Vec<u8>>) -> Vec<u8> {
    let mut chunks = vec![(b"VP8X", vp8x(0x12, w, h)), (b"ANIM", [bgra.as_slice(), &[0, 0]].concat())];
    chunks.extend(frames.into_iter().map(|frame| (b"ANMF", frame)));
    riff(&chunks)
}

fn three_frames(w: usize, h: usize) -> (Vec<u8>, Vec<Vec<u8>>) {
    let right = w / 2;
    let file = animation(w, h, [30, 20, 10, 64], vec![
        anmf(0, 0, right, h, 1, &[(b"VP8L", solid_stream(right, h, [200, 100, 0, 128]))]),
        anmf(right, 0, right, h, 2, &[(b"VP8L", solid_stream(right, h, [20, 240, 110, 0]))]),
        anmf(0, 0, w, h, 0, &[(b"VP8L", solid_stream(w, h, [50, 60, 70, 128]))]),
    ]);
    let row = |left: [u8; 3], right_rgb: [u8; 3]| [left.repeat(right), right_rgb.repeat(right)].concat().repeat(h);
    // For sa=128 and da=64, the exact weights are 32640 and 8128. Frame 1 clears
    // its left rectangle after emission, and frame 2 keeps its overwritten transparent RGB.
    let expected = vec![
        row([162, 84, 6], [10, 20, 30]),
        row([10, 20, 30], [20, 240, 110]),
        row([42, 52, 62], [50, 60, 70]),
    ];
    (file, expected)
}

#[test]
fn animated_webp_composites_disposes_and_uses_first_frame_for_single_image() {
    let (file, expected) = three_frames(4, 2);
    assert_eq!(image::info(&file).unwrap(), image::ImageInfo { width: 4, height: 2, frame_count: 3, animated: true });
    assert_eq!(image::dimensions(&file).unwrap(), (4, 2));
    let frames = image::decode_frames(&file).unwrap();
    assert_eq!(frames.len(), expected.len());
    for (frame, pixels) in frames.iter().zip(expected) {
        assert_eq!((frame.width, frame.height), (4, 2));
        assert_eq!(frame.pixels, pixels);
    }
    assert_eq!(image::decode(&file).unwrap(), frames[0]);
    assert_eq!(image::decode_with_limit(&file, 8).unwrap(), frames[0]);
    assert!(matches!(image::decode_with_limit(&file, 7), Err(Error::InvalidArgument(_))));
    let vp8l = riff(&[(b"VP8L", solid_stream(2, 2, [100, 30, 40, 255]))]);
    assert_eq!(image::info(&vp8l).unwrap(), image::ImageInfo { width: 2, height: 2, frame_count: 1, animated: false });
    assert_eq!(image::decode_frames(&vp8l).unwrap(), vec![image::decode(&vp8l).unwrap()]);

    let key = anmf(0, 0, 2, 2, 0, &[(b"VP8L", solid_stream(2, 2, [1, 2, 3, 0]))]);
    let long = animation(2, 2, [30, 20, 10, 255], vec![key; 33]);
    assert_eq!(image::info(&long).unwrap().frame_count, 33);
    assert_eq!(image::decode(&long).unwrap().pixels, [10, 20, 30].repeat(4));
}

#[test]
fn animated_webp_lossy_alpha_raw_and_lossless_filters() {
    let static_file = read("ly_noise_17x16.webp");
    let rgb = image::decode(&static_file).unwrap().pixels;
    let data = payload(&static_file).1;
    let (w, h) = (17, 16);
    // Each residual is 1: horizontal advances by x+y, vertical by x+y, and
    // gradient accumulates one residual per pixel in the rectangle above and to the left.
    let alpha = solid_stream(w, h, [0, 1, 0, 255]).split_off(5);
    for filter in 0..=3u8 {
        for compression in 0..=1 {
            let mut alph = vec![(filter << 2) | compression];
            if compression == 0 {
                alph.extend(vec![1; w * h]);
                // Distinguish horizontal from vertical on interior pixels and exercise wrapping.
                alph[1 + w + 1] = 254;
            } else {
                alph.extend_from_slice(&alpha);
            }
            let frame = anmf(0, 0, w, h, 0, &[(b"ALPH", alph), (b"VP8 ", data.clone())]);
            let file = animation(w, h, [0, 0, 0, 255], vec![frame]);
            let pixels = image::decode_frames(&file).unwrap().remove(0).pixels;
            for (x, y) in [(0, 0), (3, 0), (0, 3), (1, 1), (2, 1), (1, 2), (2, 2)] {
                let a = match (filter, compression, x, y) {
                    (0, 0, 1, 1) => 254,
                    (0, _, _, _) => 1,
                    (1 | 2, 0, 1, 1) => 0, // 254 + 2 wraps
                    (1, 0, 2, 1) | (2, 0, 1, 2) => 1,
                    (1 | 2, _, _, _) => x + y + 1,
                    (3, 0, 1, 1) => 1, // 254 + 3 wraps
                    (3, 0, 2, 1) | (3, 0, 1, 2) => 3,
                    (3, 0, 2, 2) => 6,
                    _ => (x + 1) * (y + 1),
                };
                let i = 3 * (y * w + x);
                for c in i..i + 3 {
                    assert_eq!(pixels[c], ((usize::from(rgb[c]) * a + 127) / 255) as u8,
                        "compression={compression} filter={filter} ({x},{y})");
                }
            }
        }
    }
    let opaque = anmf(0, 0, w, h, 0, &[(b"VP8 ", data)]);
    assert_eq!(image::decode(&animation(w, h, [3, 2, 1, 50], vec![opaque])).unwrap().pixels, rgb);
}

fn assert_format(result: rustymetal::Result<impl std::fmt::Debug>, message: &str) {
    assert!(matches!(result, Err(Error::Format(ref e)) if e == message), "{result:?}");
}

fn assert_argument(result: rustymetal::Result<impl std::fmt::Debug>, message: &str) {
    assert!(matches!(result, Err(Error::InvalidArgument(ref e)) if e == message), "{result:?}");
}

#[test]
fn animated_webp_container_and_bounds_refusals() {
    let key = solid_stream(2, 2, [1, 2, 3, 255]);
    let frame = anmf(0, 0, 2, 2, 0, &[(b"VP8L", key.clone())]);
    let x = (b"VP8X", vp8x(2, 2, 2));
    let anim = (b"ANIM", vec![0; 6]);
    let f = (b"ANMF", frame.clone());
    for (chunks, msg) in [
        (vec![(b"VP8X", vec![0; 9]), anim.clone(), f.clone()], "bad WebP VP8X chunk"),
        (vec![x.clone(), x.clone(), anim.clone(), f.clone()], "bad WebP VP8X chunk"),
        (vec![x.clone(), (b"ANIM", vec![0; 5]), f.clone()], "bad WebP ANIM chunk"),
        (vec![x.clone(), anim.clone(), anim.clone(), f.clone()], "bad WebP ANIM chunk"),
        (vec![x.clone(), f.clone(), anim.clone()], "bad WebP ANIM chunk"),
        (vec![x.clone(), anim.clone()], "WebP animation has no frames"),
        (vec![anim.clone(), f.clone()], "WebP animation chunk without VP8X animation flag"),
        (vec![(b"VP8X", vp8x(0, 2, 2)), anim.clone(), f.clone()], "WebP animation chunk without VP8X animation flag"),
        (vec![x.clone(), anim.clone(), f.clone(), (b"VP8L", key.clone())], "bad WebP ANMF chunk"),
        (vec![x.clone(), anim.clone(), (b"ANMF", vec![0; 15])], "bad WebP ANMF chunk"),
    ] {
        assert_format(image::decode_frames(&riff(&chunks)), &format!("image: {msg}"));
    }

    for x in [2, 0x7fffff * 2] {
        let oob = anmf(x, 0, 2, 2, 0, &[(b"VP8L", key.clone())]);
        assert_format(image::dimensions(&animation(2, 2, [0; 4], vec![oob])), "image: WebP frame outside the canvas");
    }
    for subchunks in [
        vec![(b"ANMF", frame.clone())],
        vec![(b"VP8L", key.clone()), (b"VP8L", key.clone())],
        vec![],
        vec![(b"JUNK", vec![]); 65],
    ] {
        let bad = anmf(0, 0, 2, 2, 0, &subchunks);
        assert_format(image::info(&animation(2, 2, [0; 4], vec![bad])), "image: bad WebP ANMF chunk");
    }
    let mismatch = anmf(0, 0, 1, 2, 0, &[(b"VP8L", key)]);
    assert_format(image::info(&animation(2, 2, [0; 4], vec![mismatch])), "image: WebP frame size differs from ANMF header");
    let mut truncated = frame.clone();
    truncated.pop();
    assert_format(image::info(&animation(2, 2, [0; 4], vec![truncated])), "image: bad WebP ANMF chunk");
    let mut junk = vec![x, anim, f];
    junk.extend(vec![(b"JUNK", vec![]); 4097 - 3]);
    assert_format(image::info(&riff(&junk)), "image: WebP exceeds chunk limit (4096)");
}

#[test]
fn animated_webp_pixel_and_frame_limits_precede_decode() {
    let placeholder = anmf(0, 0, 1, 1, 0, &[(b"VP8L", solid_stream(1, 1, [0; 4])[..5].to_vec())]);
    let bomb = |w, h, n| animation(w, h, [0; 4], vec![placeholder.clone(); n]);
    assert_argument(image::decode_frames_with_limits(&[], 0, 0, 0), "image: max_frames must be at least 1");
    assert_argument(image::decode_frames(&bomb(16_384, 16_384, 1)),
        "animated WebP 16384x16384 x 1 frames (268435456 pixels) exceeds the limit (33554432 pixels)");
    assert_argument(image::decode_frames(&bomb(4096, 4096, 32)),
        "animated WebP 4096x4096 x 32 frames (536870912 pixels) exceeds the limit (33554432 pixels)");
    assert_argument(image::decode_frames_with_limits(&bomb(1, 1, 33), usize::MAX, usize::MAX, usize::MAX),
        "animated WebP has 33 frames (at most 32)");
    let (file, _) = three_frames(4, 2);
    assert_argument(image::decode_frames_with_limits(&file, 2, 8, 24), "animated WebP has 3 frames (at most 2)");
    assert_argument(image::decode_frames_with_limits(&file, 3, 7, 24),
        "animated WebP 4x2 x 3 frames (8 pixels) exceeds the limit (7 pixels)");
    assert_argument(image::decode_frames_with_limits(&file, 3, 8, 23),
        "animated WebP 4x2 x 3 frames (24 pixels) exceeds the limit (23 pixels)");
    assert_eq!(image::decode_frames_with_limits(&file, 3, 8, 24).unwrap().len(), 3);
}

#[test]
fn animated_webp_alpha_refusals_and_corruptions() {
    let vp8 = payload(&read("ly_1x1.webp")).1;
    let wrap = |alpha: Vec<u8>| animation(1, 1, [0; 4],
        vec![anmf(0, 0, 1, 1, 0, &[(b"ALPH", alpha), (b"VP8 ", vp8.clone())])]);
    assert_format(image::info(&wrap(vec![])), "image: bad WebP ALPH chunk");
    assert_format(image::info(&wrap(vec![0])), "image: truncated WebP ALPH data");
    assert_format(image::decode_frames(&wrap(vec![1, 0])), "image: truncated WebP ALPH data");
    assert!(matches!(image::info(&wrap(vec![2, 0])), Err(Error::Unsupported(ref e))
        if e == "animated WebP ALPH compression method is not supported"));
    let (good, _) = three_frames(4, 2);
    for end in 0..good.len() {
        assert!(image::decode_frames(&good[..end]).is_err(), "truncation at {end}");
    }
    let mut rng = Rng::new(413);
    let mut errors = 0;
    for _ in 0..400 {
        let mut corrupt = good.clone();
        let offset = rng.next_u32() as usize % corrupt.len();
        corrupt[offset] ^= 1 << (rng.next_u32() % 8);
        errors += usize::from(image::decode_frames_with_limits(&corrupt, 3, 8, 24).is_err());
    }
    assert!(errors > 100, "{errors} rejected corruptions");
}

fn webp_uri(bytes: &[u8]) -> String {
    format!("data:image/webp;base64,{}", super::audio_encoder::b64_bytes(bytes))
}

fn bmp_uri(pixels: &[u8]) -> String {
    let mut bmp = super::s2_round1_fixes::truncated_bmp_header(16, 16);
    // Top-down 16x16, row width 48 bytes (no padding).
    let file_size = (54 + pixels.len()) as u32;
    bmp[2..6].copy_from_slice(&file_size.to_le_bytes());
    bmp[22..26].copy_from_slice(&(-16i32).to_le_bytes());
    for rgb in pixels.as_chunks::<3>().0 {
        bmp.extend_from_slice(&[rgb[2], rgb[1], rgb[0]]);
    }
    format!("data:image/bmp;base64,{}", super::audio_encoder::b64_bytes(&bmp))
}

#[test]
fn animated_webp_exact_video_embeddings_cpu_gpu() {
    use super::audio_encoder::build_tiny_eurobert;
    use super::s2_round1_fixes::{build_vision_tokenizer, write_qwen_vit_gguf};
    use crate::tmp_path::TmpPath;
    use rustymetal::bert::Pooling;
    use rustymetal::json::parse;
    use rustymetal::serve::embed_parse::{as_media_spans, materialize_span_arrays, parse_embed_inputs};
    use rustymetal::serve::engine::VisionFront;
    use rustymetal::vision::{VisionModel, media::MediaStore};
    use rustymetal::{Device, ExecMode};
    use std::sync::Arc;

    let dir = TmpPath::dir("animated_webp", "exact");
    let vis_path = dir.join("vision.gguf");
    write_qwen_vit_gguf(&vis_path, (16, 2, 32, 4, 4, 16), false, 0.9);
    let (file, expected) = three_frames(16, 16);
    let references: Vec<_> = expected.iter().map(|rgb| format!("\"{}\"", bmp_uri(rgb))).collect();
    let independent = parse(&format!(r#"{{"video_frames":[{}]}}"#, references.join(","))).unwrap();
    let animated = parse(&format!(r#"{{"video_frames":["{}"]}}"#, webp_uri(&file))).unwrap();
    let tok = build_vision_tokenizer();
    let mut device_results = Vec::new();
    for device in [Device::Cpu, Device::Gpu] {
        let mut projector = VisionModel::load(&vis_path, device).unwrap();
        projector.set_exec_mode(ExecMode::Exact);
        let store = Arc::new(MediaStore::with_encoder(11, 1 << 20, projector).with_marker_ids(Some(10), Some(12)));
        let front = VisionFront { store: Arc::clone(&store), marker: "<|vision_start|><|image_pad|><|vision_end|>".into(), pad_id: 11 };
        let mut a = parse_embed_inputs(Some(&animated), &tok, 64, true, Some(&front)).unwrap().remove(0);
        let mut b = parse_embed_inputs(Some(&independent), &tok, 64, true, Some(&front)).unwrap().remove(0);
        assert_eq!(a.tokens, b.tokens);
        assert_eq!(a.spans[0].frames.len(), 3);
        assert_eq!(b.spans[0].frames.len(), 3);
        let a_rows = materialize_span_arrays(&store, &mut a.spans).unwrap();
        let b_rows = materialize_span_arrays(&store, &mut b.spans).unwrap();
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let rows = bits(a_rows[0].3.to_vec().unwrap());
        assert_eq!(rows, bits(b_rows[0].3.to_vec().unwrap()), "{device:?} projector rows");
        let mut model = build_tiny_eurobert(device, 64);
        model.exec_mode = ExecMode::Exact;
        let embed = |spans: &[rustymetal::embed::MediaSpan<'_>]| bits(model.embed_inputs_embeds(&a.tokens, spans, Some(Pooling::Last), None, true).unwrap().to_vec().unwrap());
        let embedding = embed(&as_media_spans(&a_rows));
        assert_eq!(embedding, embed(&as_media_spans(&b_rows)), "{device:?} final embedding");
        device_results.push((rows, embedding));
    }
    assert_eq!(device_results[0], device_results[1], "Exact CPU and GPU must match at 0 ULP");
}

#[test]
fn animated_webp_cache_keys_and_http_embedding_preflight() {
    use super::audio_encoder::{build_tiny_eurobert, http_req};
    use super::s2_round1_fixes::{build_vision_tokenizer, parse_first_openai_embedding, write_qwen_vit_gguf};
    use crate::tmp_path::TmpPath;
    use rustymetal::bert::Pooling;
    use rustymetal::encoder::EncoderModel;
    use rustymetal::serve::{EncoderLimits, ServeConfig, serve_encoder_with_limits_and_vision};
    use rustymetal::sha256::sha256;
    use rustymetal::{Device, ExecMode, vision};
    use std::net::{TcpListener, TcpStream};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    let dir = TmpPath::dir("animated_webp", "http");
    let vis_path = dir.join("vision.gguf");
    write_qwen_vit_gguf(&vis_path, (16, 2, 32, 4, 4, 16), false, 0.9);
    let tok = build_vision_tokenizer();
    let store = vision::load_store_for_encoder(&vis_path, Device::Cpu, ExecMode::Exact, (None, None), 16, &tok).unwrap();
    let (file, reference) = three_frames(16, 16);
    let (first, ids) = store.prepare(&file).unwrap();
    let file_key = sha256(&file);
    assert_eq!(first.key, file_key);
    let prepared = store.prepare_frames(&file, 3).unwrap();
    assert_eq!(ids, prepared[0].1);
    assert_eq!((prepared[0].0.key, prepared[0].0.handle), (file_key, first.handle));
    for i in 1..=2u32 {
        let key = sha256(&[b"rmx-webp-frame-v1\0".as_slice(), &file_key, &i.to_le_bytes()].concat());
        assert_eq!(prepared[i as usize].0.key, key);
        assert_ne!(prepared[i as usize].0.handle, first.handle);
        assert_eq!(prepared[i as usize].0.handle, store.reserve(key).unwrap());
    }
    assert_ne!(prepared[1].0.handle, prepared[2].0.handle);

    let mut model = build_tiny_eurobert(Device::Cpu, 64);
    model.exec_mode = ExecMode::Exact;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = Arc::new(AtomicBool::new(false));
    let sd = Arc::clone(&shutdown);
    let cfg = ServeConfig { alias: "webp-frames".into(), default_pooling: Some(Pooling::Last), ..ServeConfig::default() };
    let limits = EncoderLimits { max_total_tokens: 32, ..EncoderLimits::for_config(&cfg) };
    let handle = std::thread::spawn(move || {
        serve_encoder_with_limits_and_vision(EncoderModel::Bert(model), tok, cfg, Some(store), listener, sd, limits).unwrap();
    });

    let request = |body: &str| http_req(addr, "POST", "/v1/embeddings", body);
    let video = |uri| format!(r#"{{"input":{{"video_frames":["{uri}"]}}}}"#);
    let (code, body) = request(&video(webp_uri(&file)));
    assert_eq!(code, 200, "{body}");
    let single: Vec<_> = reference.iter().map(|rgb| format!("\"{}\"", bmp_uri(rgb))).collect();
    let (code, expected) = request(&format!(r#"{{"input":{{"video_frames":[{}]}}}}"#, single.join(",")));
    assert_eq!(code, 200, "{expected}");
    let bits = |b: &str| parse_first_openai_embedding(b).into_iter().map(f32::to_bits).collect::<Vec<_>>();
    assert_eq!(bits(&body), bits(&expected));
    let single_image = |uri| format!(r#"{{"input":{{"image_url":"{uri}"}}}}"#);
    let (code, body) = request(&single_image(webp_uri(&file)));
    assert_eq!(code, 200, "{body}");
    let (code, expected) = request(&single_image(bmp_uri(&reference[0])));
    assert_eq!(code, 200, "{expected}");
    assert_eq!(bits(&body), bits(&expected));

    // A valid VP8L header with no entropy stream proves the refusals happen before pixel decode.
    let key = anmf(0, 0, 16, 16, 0, &[(b"VP8L", solid_stream(16, 16, [1, 2, 3, 255])[..5].to_vec())]);
    let broken = |n| webp_uri(&animation(16, 16, [0; 4], vec![key.clone(); n]));
    assert_eq!(request(&video(broken(1))).0, 400, "a missing VP8L entropy stream must fail during decode");
    let (code, body) = request(&video(broken(33)));
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("video input has 33 frames (at most 32)"), "{body}");
    let combined = format!(r#"{{"input":{{"video_frames":["{}"],"image_url":"{}"}}}}"#, broken(32), webp_uri(&file));
    let (code, body) = request(&combined);
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("33 media frames in one request (at most 32)"), "{body}");
    let (code, body) = request(&video(broken(17)));
    assert_eq!(code, 400, "{body}");
    assert!(body.contains("context_length_exceeded") && body.contains("exceeds max_position_embeddings 64"), "{body}");
    let (code, body) = request(&video(broken(9)));
    assert_eq!(code, 413, "{body}");
    assert!(body.contains("request_too_large") && body.contains("tokens exceed the limit of 32 per request"), "{body}");

    shutdown.store(true, Ordering::Release);
    let _ = TcpStream::connect(addr);
    handle.join().unwrap();
}

#[test]
fn animated_webp_libwebp_alpha_fixture_matches_rgb_hashes() {
    // Reproduce webpmux's 69x45 canvas from two uses of ly_alpha_67x45.webp.
    // Expected hashes use dwebp -nodither -pam on the extracted frame and the
    // locked integer compositing rule with an opaque (10, 20, 30) background.
    let original = read("ly_alpha_67x45.webp");
    let mut data = &original[12..];
    let mut chunks = Vec::new();
    while data.len() >= 8 {
        let id = <&[u8; 4]>::try_from(&data[..4]).unwrap();
        let size = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        if matches!(id, b"ALPH" | b"VP8 ") {
            chunks.push((id, data[8..8 + size].to_vec()));
        }
        data = &data[8 + size + (size & 1)..];
    }
    assert_eq!(chunks.iter().map(|(id, _)| *id).collect::<Vec<_>>(), [b"ALPH", b"VP8 "]);
    let file = animation(69, 45, [30, 20, 10, 255], vec![
        anmf(0, 0, 67, 45, 0, &chunks),
        anmf(2, 0, 67, 45, 3, &chunks),
    ]);
    let frames = image::decode_frames(&file).unwrap();
    assert_eq!(frames.iter().map(|f| fnv1a64(&f.pixels)).collect::<Vec<_>>(),
        [0x5141_3861_60d3_6a5b, 0xa36d_ff94_f236_f163]);
}
