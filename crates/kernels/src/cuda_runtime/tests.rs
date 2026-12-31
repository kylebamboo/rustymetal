use super::{
    Route, check_sm, registry,
    route::{Manifest, load_domain},
    source,
};
use crate::cuda_embed::{DEFAULT_ARCHS, EmbeddedCudaDomain, EmbeddedCudaTier};
use crate::tmp_path::TmpPath;
use crate::{KvTq4Params, MatmulParams};
use metal::Error;
use metal::cuda::PtxCacheKey;
use std::collections::BTreeSet;
use std::fs;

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
    assert!(check_sm((8, -1), true).is_err());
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
        payload(
            load_domain::<()>(
                Route::Default,
                Manifest {
                    domains: &[],
                    native_sms: &[],
                    nvrtc_only: false,
                },
                "missing_test_domain",
                (8, 0),
                |_| panic!("missing domain must stop before image load"),
                |_| panic!("missing domain must not trigger NVRTC"),
            )
            .unwrap_err(),
        ),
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
    let entries = [fast, exact];
    assert!(!Route::Default.is_explicit());
    let domain = "elementwise";
    let log = "CUDA module rejected: original driver log";
    // A T1 manifest entry must never satisfy the T2 lookup.
    for (route, stub, domains, broken, calls, value) in [
        (Route::Default, false, &entries[..], false, (1, 0), "exact"),
        (
            Route::Default,
            false,
            &entries[..1],
            false,
            (0, 0),
            "missing",
        ),
        (
            Route::Default,
            false,
            &entries[..],
            true,
            (1, 0),
            "load error",
        ),
        (Route::Nvrtc, false, &entries[..], false, (0, 1), "source"),
        (Route::Default, true, &[][..], false, (0, 1), "source"),
        (Route::Embedded, true, &[][..], false, (0, 0), "missing"),
        (Route::PtxJit, true, &[][..], false, (0, 0), "missing"),
        (
            Route::PtxJit,
            false,
            &entries[..],
            true,
            (1, 0),
            "load error",
        ),
    ] {
        let (mut loads, mut compiles) = (0, 0);
        let result = load_domain(
            route,
            Manifest {
                domains,
                native_sms: &["sm_80"],
                nvrtc_only: stub,
            },
            domain,
            (8, 0),
            |image| {
                loads += 1;
                assert_eq!(image.bytes, b"exact");
                if broken {
                    Err(Error::Internal(log.into()))
                } else {
                    Ok("exact")
                }
            },
            |name| {
                compiles += 1;
                assert_eq!(name, domain);
                Ok("source")
            },
        );
        assert_eq!((loads, compiles), calls, "{value}");
        match value {
            "missing" => assert_eq!(
                payload(result.unwrap_err()),
                "CUDA Exact embedded kernel image is missing: elementwise"
            ),
            "load error" => {
                assert!(matches!(result, Err(Error::Internal(detail)) if detail == log))
            }
            _ => assert_eq!(result.unwrap(), value),
        }
    }
    assert!(matches!(
        load_domain::<()>(
            Route::Nvrtc,
            Manifest { domains: &entries, native_sms: &["sm_80"], nvrtc_only: false },
            domain,
            (8, 0),
            |_| panic!("explicit NVRTC must not load an embedded image"),
            |_| Err(Error::Internal("original NVRTC log".into())),
        ),
        Err(Error::Internal(detail)) if detail == "original NVRTC log"
    ));
    assert_eq!(registry::owner("add_strided_f16").unwrap(), registry::CORE);
    assert_eq!(
        registry::DOMAINS[registry::owner("probe_fma3").unwrap()],
        "probe"
    );
}

#[test]
fn default_manifest_refuses_explicit_embedded_sm100_before_load() -> std::io::Result<()> {
    let dir = TmpPath::dir("rmx-fpcheck-route", "baseline");
    let baseline = dir.join("CUDA-sm100-embedded-12080.txt");
    let absent = dir.join("absent");
    let previous = b"previous certified baseline\n";
    fs::write(&baseline, previous)?;

    let domain = registry::DOMAINS[registry::CORE];
    let native_sms: Vec<_> = DEFAULT_ARCHS.split(',').collect();
    let manifest = Manifest {
        domains: &[EmbeddedCudaDomain {
            name: domain,
            tier: EmbeddedCudaTier::ExactT2,
            bytes: b"exact",
            sha256_hex: "exact",
        }],
        native_sms: &native_sms,
        nvrtc_only: false,
    };

    for (route, sm, expected) in [
        (Route::Embedded, (10, 0), (0, 0)),
        (Route::Embedded, (8, 0), (1, 0)),
        (Route::Default, (10, 0), (1, 0)),
        (Route::PtxJit, (10, 0), (1, 0)),
    ] {
        let (mut loads, mut compiles) = (0, 0);
        let result = load_domain(
            route,
            manifest,
            domain,
            sm,
            |_| {
                loads += 1;
                Ok(())
            },
            |_| {
                compiles += 1;
                Ok(())
            },
        );
        assert_eq!((loads, compiles), expected);
        if matches!(route, Route::Embedded) && sm == (10, 0) {
            assert_eq!(
                payload(result.unwrap_err()),
                "CUDA baseline requires an exact sm_100 CUBIN in the manifest. Rebuild with RUSTYMETAL_CUDA_ARCHS including sm_100."
            );
            assert_eq!(fs::read(&baseline)?, previous);
            assert!(!absent.try_exists()?);
            assert_eq!(fs::read_dir(&*dir)?.count(), 1);
        } else {
            result.unwrap();
        }
    }
    Ok(())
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
                &mut Vec::new(),
                &mut String::new()
            )
            .is_err()
        );
    }
}

#[test]
fn cuda_source_rejects_include_cycles() {
    let result = source::append(
        "a.cuh",
        &[
            ("a.cuh", "#include \"b.cuh\""),
            ("b.cuh", "#include \"a.cuh\""),
        ],
        &mut Vec::new(),
        &mut Vec::new(),
        &mut String::new(),
    );
    assert!(matches!(
        result,
        Err(Error::Internal(detail)) if detail == "CUDA source include cycle: a.cuh"
    ));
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
fn cuda_tq4_decode_flattens_both_limited_grid_axes() {
    use metal::MTLSize;

    for extent in [65_535, 65_536] {
        for (tk, heads) in [(extent, 1), (1, extent)] {
            let p = KvTq4Params {
                b: heads,
                hkv: 1,
                tk,
                d: 64,
                ..KvTq4Params::default()
            };
            let (threads, group) = p.decode_launch(true).unwrap();
            assert_eq!(threads, MTLSize::x(extent as usize * 64));
            assert_eq!(group, MTLSize::x(256));
            assert_eq!(
                threads.width.div_ceil(group.width),
                (extent as usize).div_ceil(4)
            );
            assert_eq!(
                p.decode_launch(false).unwrap(),
                (
                    MTLSize::new(64, tk as usize, heads as usize),
                    MTLSize::x(64)
                ),
            );
        }
    }
    let too_large = KvTq4Params {
        b: u32::MAX,
        hkv: u32::MAX,
        d: 64,
        tk: 2,
        ..KvTq4Params::default()
    };
    assert_eq!(
        payload(too_large.decode_launch(true).unwrap_err()),
        "kv_tq4 decode extent overflow"
    );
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
