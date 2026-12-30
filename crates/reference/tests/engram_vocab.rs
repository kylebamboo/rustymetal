use reference::engram_vocab::{
    CompressedTokenMap, SPACE_SENTINEL, UNICODE_VERSION, canonical_engram_key,
    is_mark_nonspacing_mn, is_unicode_whitespace, lowercase_15_1_char, normalize_engram_text,
    normalize_nfkd_15_1, validate_prebaked_token_map,
};

#[test]
fn engram_norm_case_space_accent_fullwidth_collapse() {
    for text in [" The", "the", "THE"] {
        assert_eq!(normalize_engram_text(text), "the");
    }
    for text in [" café", "CAFE", "ＣＡＦＥ", "cafe\u{0301}"] {
        assert_eq!(normalize_engram_text(text), "cafe");
    }
    assert_eq!(normalize_engram_text("A\t\r\n  B"), "a b");
    assert_eq!(normalize_engram_text("A\u{00A0}\u{3000}B"), "a b");
    assert_eq!(normalize_engram_text("ﬃ ㌀ ㈱"), "ffi アハート (株)");
}

#[test]
fn engram_norm_pure_whitespace_sentinel_vs_empty() {
    assert_eq!(SPACE_SENTINEL, '\u{E000}');
    for text in [" ", "  ", "\n", "\t", " \t\r\n ", "\u{E000}"] {
        assert_eq!(canonical_engram_key(text, text), " ");
    }
    assert_eq!(canonical_engram_key("", ""), "");
    assert_eq!(normalize_engram_text("\u{2028}"), "");
    assert_eq!(canonical_engram_key("raw", "\u{2028}"), "\u{2028}");
    assert_eq!(
        normalize_engram_text("\u{2028} \u{E000}a\u{E000} \u{0085}"),
        " a "
    );
    assert!(!is_unicode_whitespace('\u{001C}'));
}

#[test]
fn engram_norm_partial_utf8_fffd_bypass() {
    assert_eq!(canonical_engram_key("ä", "\u{FFFD}"), "ä");
    assert_eq!(canonical_engram_key("å", "\u{FFFD}"), "å");
    assert_eq!(canonical_engram_key("RAW", "foo\u{FFFD}"), "RAW");
}

#[test]
fn engram_norm_combining_marks_indic_mc_hangul_greek_turkish() {
    assert_eq!(UNICODE_VERSION, "15.1.0");
    assert!(is_mark_nonspacing_mn('\u{0301}'));
    for mark in ["\u{0301}", "\u{0308}"] {
        assert_eq!(normalize_engram_text(mark), "");
        assert_eq!(canonical_engram_key("raw", mark), mark);
    }
    assert!(!is_mark_nonspacing_mn('\u{093E}'));
    assert_eq!(normalize_engram_text("का"), "का");
    assert_eq!(normalize_engram_text("क"), "क");
    assert_eq!(normalize_nfkd_15_1("한글가"), "한글가");
    assert_eq!(
        normalize_nfkd_15_1("\u{0308}\u{0301}\u{0323}A\u{0315}\u{0300}"),
        "\u{0323}\u{0308}\u{0301}A\u{0300}\u{0315}"
    );
    assert_eq!(normalize_engram_text("Σ ΟΣ"), "σ οσ");
    assert_eq!(normalize_engram_text("İ I i"), "i i i");
    let mut lower = String::new();
    lowercase_15_1_char('İ', &mut lower);
    assert_eq!(lower, "i\u{0307}");
    assert_eq!(
        normalize_engram_text("\u{1C89}\u{10D4E}"),
        "\u{1C89}\u{10D4E}"
    );
}

#[test]
fn engram_validate_prebaked_and_dead_token_ids() -> Result<(), String> {
    let map = validate_prebaked_token_map(&[0, -1, 1], 3, 3, Some(0))?;
    assert_eq!(map.compressed_vocab_size(), 3);
    assert_eq!(map.lookup(1), Some(-1));
    assert_eq!(map.lookup(3), None);
    assert_eq!(map.table_arc().as_ref(), &[0, -1, 1]);
    assert_eq!(
        map.to_le_bytes(),
        [0, 0, 0, 0, 255, 255, 255, 255, 1, 0, 0, 0]
    );
    for id in [-2, i32::MIN, 3] {
        assert!(validate_prebaked_token_map(&[0, id], 2, 3, Some(0)).is_err());
    }
    for (raw_size, compressed_size, pad) in [
        (0, 3, None),
        (3, 3, None),
        (2, 0, None),
        (2, i32::MAX as usize + 1, None),
        (2, 3, Some(1)),
        (2, 3, Some(2)),
    ] {
        assert!(validate_prebaked_token_map(&[0, -1], raw_size, compressed_size, pad).is_err());
    }

    let masked = map.with_dead_token_ids(&[2], 0)?;
    assert_eq!(masked.table(), &[0, -1, -1]);
    assert_eq!(masked.compressed_vocab_size(), 3);
    assert_eq!(map.table(), &[0, -1, 1]);
    for (ids, pad) in [(&[0u32][..], 0), (&[3][..], 0), (&[][..], 1), (&[][..], 3)] {
        assert!(map.with_dead_token_ids(ids, pad).is_err());
    }
    Ok(())
}

#[test]
fn engram_interning_order_holes_and_retained_key_budget() -> Result<(), String> {
    let entries = [
        Some(("B", "B")),
        None,
        Some((" raw ", "b")),
        Some(("", "")),
        Some(("A", "a")),
        None,
    ];
    let map = CompressedTokenMap::from_decoded_entries(&entries)?;
    assert_eq!(map.table(), &[0, -1, 0, 1, 2, -1]);
    assert_eq!(map.raw_vocab_size(), 6);
    assert_eq!(map.compressed_vocab_size(), 3);
    assert_eq!(
        CompressedTokenMap::from_decoded_entries_with_key_budget(&entries, 2),
        Ok(map)
    );
    assert_eq!(
        CompressedTokenMap::from_decoded_entries_with_key_budget(&entries, 1),
        Err("Engram retained-key byte budget exceeded".into())
    );
    let bypass = [Some(("é", "\u{FFFD}"))];
    assert!(CompressedTokenMap::from_decoded_entries_with_key_budget(&bypass, 2).is_ok());
    assert!(CompressedTokenMap::from_decoded_entries_with_key_budget(&bypass, 1).is_err());
    assert!(CompressedTokenMap::from_decoded_entries(&[]).is_err());
    assert!(CompressedTokenMap::from_decoded_entries(&[None]).is_err());
    Ok(())
}
