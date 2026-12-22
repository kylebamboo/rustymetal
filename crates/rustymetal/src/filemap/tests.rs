//! Unit tests of `filemap`: prefix header reading, window planning, PLE barriers, and 0-tensor shards.

use super::*;

/// A metadata-only open of a file that cannot be mapped reads a growing prefix until the header parses, not the file.
#[test]
fn header_prefix_open_reads_only_what_the_header_needs() {
    let path = std::env::temp_dir().join(format!("rustymetal-prefix-{}.bin", std::process::id()));
    let len = 12usize << 20;
    let mut bytes = vec![0u8; len];
    bytes[..4].copy_from_slice(b"HEAD");
    bytes[(2 << 20)..(2 << 20) + 4].copy_from_slice(b"END!"); // the header ends at 2 MiB + 4
    std::fs::write(&path, &bytes).unwrap();
    let mut file = std::fs::File::open(&path).unwrap();
    let parse = |p: &[u8], total: usize| -> std::result::Result<(usize, usize), String> {
        assert_eq!(total, len);
        if p.len() >= (2 << 20) + 4 && &p[(2 << 20)..(2 << 20) + 4] == b"END!" {
            Ok(((2 << 20) + 4, p.len()))
        } else {
            Err("truncated".into())
        }
    };
    let (img, seen) = FileImage::open_prefix(&path, &mut file, &parse).unwrap();
    std::fs::remove_file(&path).ok();
    assert!(seen < len, "read {seen} of {len} bytes");
    assert!(!img.is_mapped());
    // a file whose header never parses is read up to its end, then refused
    let mut file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
    assert!(FileImage::open_prefix(Path::new("x"), &mut file, &|_: &[u8], _| Err::<(usize, ()), _>("bad".to_string())).is_err());
}

/// A BF16 tensor past 8 GiB (second ~8 GiB window) keeps a buffer-local `u32` element offset.
#[test]
fn view_at_keeps_bfloat16_elements_in_u32_past_8_gib() {
    let page = PAGE_SIZE;
    let storage = Arc::new(Storage::from_host_mem(HostMem::zeroed(page).unwrap()).unwrap());
    let cap = window_cap(usize::MAX);
    assert!(cap <= (u32::MAX as usize) * 2, "window cap must keep esize=2 indices in u32: {cap}");
    // Metadata only: two ~8 GiB windows so the locate logic is exercised without allocating them.
    let window = |origin: usize| Window { storage: storage.clone(), origin, len: cap };
    let img = FileImage {
        backing: Backing::Shared {
            windows: vec![window(0), window(cap)],
            data_start: 0,
            ro: ReadOnlyBytes::Owned(Vec::new().into_boxed_slice()),
            raw_data_start: 0,
        },
        mapped: true,
        mmap_fallback: false,
        barriers_owned: Vec::new(),
    };
    let begin = cap + (1usize << 30); // past 8 GiB in the file, local offset 1 GiB
    assert!(begin > 8usize << 30, "begin must sit past 8 GiB");
    assert!(img.view_at(begin, begin + 4, 2).is_some(), "a BF16 range past 8 GiB is viewed in place");
    assert!(img.view_at(begin, begin + 4, 4).is_some(), "a u32 range past 8 GiB is viewed in place");
    // At the far end of a capped window the last BF16 element index is still u32::MAX; one past it copies.
    let mut img1 = img;
    if let Backing::Shared { windows, .. } = &mut img1.backing {
        windows.truncate(1);
        windows[0].len = (u32::MAX as usize) * 2;
    }
    assert!(img1.view_at(0, (u32::MAX as usize) * 2, 2).is_some(), "last u32 BF16 element is in range");
    assert!(img1.view_at(0, (u32::MAX as usize) * 2 + 2, 2).is_none(), "past u32 BF16 elements copies");
    // A single window no longer spans a 9 GiB offset (which would put BF16 past u32 indexing).
    assert!(img1.view_at(9usize << 30, (9usize << 30) + 4, 2).is_none(), "a 9 GiB offset is not inside the capped window");
}

/// Windows stay page-aligned and inside the cap. A span that fits is not cut; a span longer
/// than the cap is not contained; a leading hole is not a window.
#[test]
fn windows_do_not_cut_a_span_that_fits() {
    let page = PAGE_SIZE;
    let cap = window_cap(usize::MAX);
    assert!(cap.is_multiple_of(page) && cap <= (u32::MAX as usize) * 2 && cap <= 1 << 33);
    assert!(cap > (1 << 33) - 2 * page, "the cap is just under 8 GiB, got {cap}");
    assert_eq!(window_cap(page - 1), 0);
    assert_eq!(window_cap(page + 10), page);
    let max = 2 * page;
    let file_len = 4 * page;
    let span = (page + 10, 3 * page - 10); // crosses the naive cut at 2 pages, fits in 2
    let w = plan_windows(file_len, max, &[span]);
    assert!(w.iter().all(|&(off, len)| off.is_multiple_of(page) && len.is_multiple_of(page) && len <= window_cap(max) && len > 0));
    assert!(w.iter().any(|&(off, len)| off <= span.0 && span.1 <= off + len), "span cut: {w:?}");
    assert!(w.iter().all(|&(off, _)| off > 0), "the leading hole is not a window: {w:?}");
    let big = (0, 3 * page);
    let cut = plan_windows(file_len, max, &[big]);
    assert!(cut.iter().all(|&(off, len)| !(off <= big.0 && big.1 <= off + len)), "oversized span was contained: {cut:?}");
    assert!(cut.is_empty(), "a span longer than the cap must not allocate a window: {cut:?}");
    // the earlier span ends on the page where the later one starts: both still fit
    let a = (10, page + 100);
    let b = (page + 200, 3 * page - 10);
    let both = plan_windows(file_len, max, &[a, b]);
    let holds = |s: (usize, usize)| both.iter().any(|&(off, len)| off <= s.0 && s.1 <= off + len);
    assert!(holds(a) && holds(b), "a shared page cut a span: {both:?}");
}

/// An oversized single-tensor span plans no window (read via `slice`); fitting neighbors still get windows.
#[test]
fn a_span_longer_than_the_cap_plans_no_window() {
    let page = PAGE_SIZE;
    let max = 2 * page;
    let cap = window_cap(max);
    assert_eq!(cap, 2 * page);
    let file_len = 8 * page;
    // one page over the cap (3 pages aligned), the only span in the file: empty `Vec`
    assert_eq!(plan_windows(file_len, max, &[(0, 3 * page - 1)]), Vec::<(usize, usize)>::new());
    assert_eq!(plan_windows(file_len, max, &[(page, 4 * page)]), Vec::<(usize, usize)>::new());
    // exactly the cap still fits (a window of its own)
    let fits = plan_windows(file_len, max, &[(page + 1, 3 * page)]);
    assert!(fits.iter().any(|&(off, len)| off <= page + 1 && 3 * page <= off + len), "{fits:?}");
    // an oversized span does not keep a fitting one from its window, nor add one of its own
    let w = plan_windows(file_len, max, &[(0, 3 * page), (5 * page, 6 * page)]);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].0 <= 5 * page && 6 * page <= w[0].0 + w[0].1, "{w:?}");
}

#[test]
fn window_barriers_exclude_ple_pages_and_keep_neighbor_views() {
    let page = PAGE_SIZE;
    let file_len = 10 * page;
    let pre = (256, page + 512);
    let ple = (page + 512, 7 * page + 128);
    let post = (7 * page + 128, 9 * page);
    let w = plan_windows_with_barriers(file_len, usize::MAX, &[pre, post], &[ple]);
    assert_eq!(w.len(), 2, "barrier must split Metal windows around PLE: {w:?}");
    assert!(w[0].0 <= pre.0 && pre.1 <= w[0].0 + w[0].1, "pre span view lost: {w:?}");
    assert!(w[1].0 <= post.0 && post.1 <= w[1].0 + w[1].1, "post span view lost: {w:?}");
    let (hole_lo, hole_hi) = (2 * page, 7 * page);
    assert!(
        w.iter().all(|&(off, len)| off + len <= hole_lo || off >= hole_hi),
        "Metal window overlapped PLE interior pages [{hole_lo}, {hole_hi}): {w:?}"
    );
    assert!(plan_windows_with_barriers(file_len, usize::MAX, &[], &[ple]).is_empty());
}

#[test]
fn unmapped_barriers_preserve_slices_and_reject_partial_overlap() {
    let path = std::env::temp_dir().join(format!("rustymetal-unmapped-ple-{}.bin", std::process::id()));
    let (ds, pre_b, post_b) = (64usize, vec![0xA5u8; 128], vec![0x3Eu8; 128]);
    let ple_b: Vec<u8> = (0..256).map(|i| (i as u8 ^ 0x5C) | 1).collect();
    let mut raw = vec![0x11u8; ds];
    raw.extend_from_slice(&pre_b);
    raw.extend_from_slice(&ple_b);
    raw.extend_from_slice(&post_b);
    std::fs::write(&path, &raw).unwrap();
    for fallback in [false, true] {
        let mut f = std::fs::File::open(&path).unwrap();
        let (img, ()) = FileImage::open_unmapped(&path, &mut f, usize::MAX, fallback, &|_, _| {
            Ok((ds, (), vec![(0, 128), (384, 512)], vec![(128, 384)]))
        })
        .unwrap();
        assert!(!img.is_mapped());
        assert_eq!((img.slice(0, 128).unwrap(), img.slice(384, 512).unwrap()), (pre_b.as_slice(), post_b.as_slice()));
        assert_eq!((img.slice(128, 384).unwrap(), img.slice(160, 224).unwrap()), (ple_b.as_slice(), &ple_b[32..96]));
        assert_eq!(img.bytes(128, 384).unwrap(), ple_b);
        let (PleSource::Owned(a), fb1) = img.ple_source(128, 384).unwrap() else { panic!("expected Owned") };
        let (PleSource::Owned(b), fb2) = img.ple_source(128, 384).unwrap() else { panic!("expected Owned") };
        assert!(fb1 == fallback && fb2 == fallback && Arc::ptr_eq(&a, &b) && &**a == ple_b.as_slice());
        assert_eq!(img.slice(128, 384).unwrap(), ple_b.as_slice());
        for (lo, hi) in [(64, 129), (0, 384), (383, 400), (128, 512), (64, 448), (200, 160)] {
            assert!(img.slice(lo, hi).is_err(), "expected error on [{lo}, {hi})");
        }
    }
    std::fs::remove_file(&path).ok();
}

/// A 0-tensor metadata-only shard whose `data_start` is not 8-byte aligned (`shift != 0`, e.g.
/// `5,782,365 % 8 == 5` on DeepSeek-V4.1 Shard 1) allocates zero Metal windows, avoids copying
/// the file into an anonymous buffer, and preserves `is_mapped() == true`.
#[test]
fn zero_tensor_unaligned_shard_stays_mapped_with_zero_windows() {
    let path = std::env::temp_dir().join(format!("rustymetal-0tensor-shard1-{}.bin", std::process::id()));
    // 517 bytes (`517 % 8 == 5` -> `shift == 3`, matching 5,782,365 % 8 == 5)
    let raw: Vec<u8> = (0..517).map(|i| (i * 37 + 11) as u8).collect();
    std::fs::write(&path, &raw).unwrap();
    let before = map_weight_files();
    set_map_weight_files(true);
    let res = FileImage::open_with_barriers(&path, usize::MAX, false, |bytes, total| {
        assert_eq!(bytes.len(), total);
        Ok((total, (), Vec::new(), Vec::new()))
    });
    set_map_weight_files(before);
    std::fs::remove_file(&path).ok();
    let (img, ()) = res.unwrap();
    assert!(img.is_mapped(), "0-tensor mapped shard must report is_mapped() == true");
    match &img.backing {
        Backing::Shared { windows, data_start, raw_data_start, ro: ReadOnlyBytes::Mapped(_) } => {
            assert!(windows.is_empty(), "0-tensor shard must allocate 0 Metal windows");
            assert_eq!((*data_start, *raw_data_start), (517, 517));
        }
        _ => panic!("expected zero-window mapped Backing::Shared"),
    }
}
