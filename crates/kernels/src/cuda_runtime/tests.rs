use super::{Route, check_sm, embedded, embedded_from, missing_image, registry, source};
use crate::{KvTq4Params, MatmulParams};
use metal::Error;
use metal::cuda::PtxCacheKey;
use std::collections::BTreeSet;

fn payload(err: Error) -> String {
    match err {
        Error::Unsupported(message) => message,
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn exact_sm_floor_refusals() {
    assert!(check_sm((8, 0), false).is_ok());
    assert!(check_sm((12, 0), true).is_ok());
    assert_eq!(
        payload(check_sm((7, 5), false).unwrap_err()),
        "CUDA Exact requires SM80 or newer"
    );
    assert_eq!(
        payload(check_sm((7, 5), true).unwrap_err()),
        "CUDA T2 requires SM 8.0+ (got sm_75)"
    );
}

#[test]
fn missing_domain_and_unknown_symbol_fail_closed() {
    assert_eq!(
        payload(embedded("missing_test_domain").unwrap_err()),
        "CUDA Exact embedded kernel image is missing: missing_test_domain"
    );
    assert_eq!(
        payload(registry::owner("t1_matmul_f32").unwrap_err()),
        "CUDA Exact kernel is unavailable: t1_matmul_f32"
    );
    assert_eq!(
        payload(registry::owner("seg_matmul_f32").unwrap_err()),
        "CUDA Exact kernel is unavailable: seg_matmul_f32"
    );
    assert_eq!(
        registry::DOMAINS[registry::owner("cuda_gguf_seg_matmul_f32").unwrap()],
        "gguf"
    );
}

#[test]
fn embedded_route_precedes_msl_and_nvrtc() {
    use crate::cuda_embed::{EmbeddedCudaDomain, EmbeddedCudaTier};
    let fast = EmbeddedCudaDomain {
        name: "elementwise",
        tier: EmbeddedCudaTier::FastT1,
        bytes: b"fast",
        sha256_hex: "fast",
    };
    let exact = EmbeddedCudaDomain {
        tier: EmbeddedCudaTier::ExactT2,
        bytes: b"exact",
        sha256_hex: "exact",
        ..fast
    };
    assert_eq!(
        embedded_from(&[fast, exact], "elementwise").unwrap().bytes,
        b"exact"
    );
    assert_eq!(
        payload(embedded_from(&[fast], "elementwise").unwrap_err()),
        payload(missing_image("elementwise"))
    );
    assert!(!Route::Default.is_explicit());
    assert!(!Route::Default.compile_source(false));
    assert!(Route::Default.compile_source(true));
    assert!(!Route::Embedded.compile_source(true));
    assert!(!Route::PtxJit.compile_source(true));
    assert!(Route::Nvrtc.compile_source(false));
    assert_eq!(registry::owner("add_strided_f16").unwrap(), registry::CORE);
    assert_eq!(
        registry::DOMAINS[registry::owner("probe_fma3").unwrap()],
        "probe"
    );
    for domain in registry::DOMAINS {
        match embedded(domain) {
            Ok(image) => assert_eq!(image.tier, crate::cuda_embed::EmbeddedCudaTier::ExactT2),
            Err(err) => assert_eq!(payload(err), payload(missing_image(domain))),
        }
    }
}

#[test]
fn nvrtc_is_explicit_and_keys_track_provenance() {
    let baseline = source::flattened("gguf", "").unwrap();
    let get_key = |source: &str, sm, version| {
        let options = source::options(sm);
        PtxCacheKey::compute(
            source,
            &options.to_args(),
            &options.arch_target(),
            version,
            options.artifact_kind(),
        )
        .digest_hex()
    };
    let original = get_key(&baseline, (8, 0), (12, 8));
    let mut distinct = BTreeSet::from([original.clone()]);
    for variant in 1..=crate::FOLD_MUTANTS {
        let mutant =
            source::flattened("gguf", &format!("#define RX_{} {variant}\n", "MUTANT")).unwrap();
        assert!(distinct.insert(get_key(&mutant, (8, 0), (12, 8))));
    }
    assert_ne!(get_key(&baseline, (8, 6), (12, 8)), original);
    assert_ne!(get_key(&baseline, (8, 0), (13, 0)), original);
    assert_eq!(source::digest(b"source").len(), 64);
}

#[test]
fn cuda_inventory_respects_size_and_source_policy() {
    let mut symbols = BTreeSet::new();
    let mut includes = BTreeSet::new();
    assert_eq!(registry::DOMAINS.len(), registry::INVENTORY.len());
    assert_eq!(
        source::INVENTORY
            .iter()
            .filter(|(file, _)| file.ends_with(".cu"))
            .count(),
        registry::DOMAINS.len()
    );
    for (i, domain) in registry::DOMAINS.iter().enumerate() {
        let flat = source::flattened(domain, "").unwrap();
        assert!(
            !flat
                .lines()
                .any(|line| line.trim_start().starts_with("#include"))
        );
        for symbol in registry::INVENTORY[i] {
            assert!(symbols.insert(symbol), "{symbol}");
            assert_eq!(registry::owner(symbol).unwrap(), i);
        }
        for line in flat.lines().filter(|line| line.starts_with("#line ")) {
            includes.insert(line.split('"').nth(1).unwrap().to_owned());
        }
    }
    for (name, code) in source::INVENTORY {
        assert!(includes.contains(*name), "{name}");
        assert!(
            code.len() <= 36_000 && code.lines().count() <= 750,
            "{name}"
        );
        assert!(code.lines().all(|line| line.len() <= 2_000), "{name}");
        assert!(
            !code.contains("__fmaf_ieee_rn") && !code.contains("cvt.rn.bf16.f32"),
            "{name}"
        );
        assert!(
            !code
                .lines()
                .any(|line| line.trim_start().starts_with("#include <")),
            "{name}"
        );
    }

    for text in [
        "#include <stdint.h>",
        "#include \"no_such_header.cuh\"",
        "#include \"../other.cuh\"",
    ] {
        assert!(
            source::append(
                "fixture.cu",
                &[("fixture.cu", text)],
                &mut Vec::new(),
                &mut String::new()
            )
            .is_err()
        );
    }
}

#[test]
fn prelude_flags_types_and_slot_contract() {
    assert_eq!(
        source::options((8, 0)).to_args(),
        [
            "--gpu-architecture=compute_80",
            "--fmad=false",
            "--ftz=true",
            "--prec-div=true",
            "--prec-sqrt=true",
            "--std=c++17",
            "-DRX_CUDA_EXACT=1",
        ]
    );
    let code = source::flattened("kv_tq4", "").unwrap();
    assert!(code.contains("using i8 = signed char;") && code.contains("using i64 = long long;"));
    assert!(code.contains("sizeof(RxKvTq4Params) == 120"));
    assert!(code.contains("__shfl_xor_sync(hmask, t, 1, 16)"));
    assert!(!code.contains("reinterpret_cast"));
    let gguf = source::flattened("gguf_moe", "").unwrap();
    assert!(
        gguf.split_whitespace()
            .collect::<String>()
            .replace('\\', "")
            .contains("T::bits*out,RxGatherParamsp,constvoid*,constu32*scratch")
    );
    assert!(gguf.contains(concat!("#define RX_", "MUTANT 0")));
}

#[test]
fn serialized_matmul_and_tq4_echo_offsets() {
    let matmul = MatmulParams {
        a_off: -37,
        b_off: 68,
        m: 17,
        batch: 81,
        ..MatmulParams::default()
    }
    .to_bytes();
    assert_eq!(matmul.len(), 80);
    assert_eq!(&matmul[24..32], &(-37i64).to_ne_bytes());
    assert_eq!(&matmul[56..64], &68i64.to_ne_bytes());
    assert_eq!(&matmul[64..68], &17u32.to_ne_bytes());
    assert_eq!(&matmul[76..80], &81u32.to_ne_bytes());
    let tq4 = KvTq4Params {
        b: 22,
        group: 16,
        scale: -0.0,
        _pad: 0xdead_beef,
        ..KvTq4Params::default()
    }
    .to_bytes();
    assert_eq!(tq4.len(), 120);
    assert_eq!(&tq4[32..36], &22u32.to_ne_bytes());
    assert_eq!(&tq4[108..112], &16u32.to_ne_bytes());
    assert_eq!(&tq4[112..116], &(-0.0f32).to_ne_bytes());
    assert_eq!(&tq4[116..120], &0xdead_beefu32.to_ne_bytes());
}
