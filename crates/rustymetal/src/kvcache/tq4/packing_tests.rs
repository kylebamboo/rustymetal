use reference::tq4::{CodeWidth, BLOCK, QS_WORDS_PER_BLOCK};

#[test]
fn tq4_code_width_golden_words_and_roundtrip() {
    let inputs: [u32; BLOCK] = std::array::from_fn(|i| i as u32);
    let cases: [(CodeWidth, &[u32]); 3] = [
        (CodeWidth::Two, &[0xe4e4_e4e4; 4]),
        (
            CodeWidth::Three,
            &[
                0x88fa_c688,
                0xc688_fac6,
                0xfac6_88fa,
                0x88fa_c688,
                0xc688_fac6,
                0xfac6_88fa,
            ],
        ),
        (
            CodeWidth::Four,
            &[
                0x7654_3210,
                0xfedc_ba98,
                0x7654_3210,
                0xfedc_ba98,
                0x7654_3210,
                0xfedc_ba98,
                0x7654_3210,
                0xfedc_ba98,
            ],
        ),
    ];
    for (width, expected) in cases {
        let packed = width.pack(&inputs);
        assert_eq!(width.words(), expected.len());
        assert_eq!(&packed[..width.words()], expected);
        assert_eq!(
            &packed[width.words()..],
            &([0; QS_WORDS_PER_BLOCK])[width.words()..]
        );
        let mask = (1 << width as usize) - 1;
        assert_eq!(width.unpack(&packed), inputs.map(|code| code & mask));
    }

    let mut boundary_codes = [0; BLOCK];
    boundary_codes[10] = 7;
    boundary_codes[21] = 7;
    let packed = CodeWidth::Three.pack(&boundary_codes);
    assert_eq!(packed, [0xc000_0000, 0x8000_0001, 3, 0, 0, 0, 0, 0]);
    assert_eq!(CodeWidth::Three.unpack(&packed), boundary_codes);
}
