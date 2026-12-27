use super::*;
use crate::{Array, Device, Error};
use reference::flash_attention::{SEGMENT, flash_row_segments};
use reference::{fp::CANONICAL_NAN_F32, linalg::dot_chain};
use std::time::{Duration, Instant};

const KINDS: [Kind; 2] = [Kind::Default, Kind::Flash];
const DTYPES: [Dtype; 3] = [Dtype::F32, Dtype::F16, Dtype::BF16];

fn params([b, h, hkv, tq, tk, d]: [u32; 6]) -> AttnParams {
    AttnParams {
        b,
        h,
        hkv,
        tq,
        tk,
        d,
        scale: 0.34375,
        ..Default::default()
    }
}

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * seed % 251) as f32 - 125.0) * 0.0157)
        .collect()
}

fn round(values: &mut [f32], dt: Dtype) {
    for x in values {
        *x = dt.load(dt.store(*x));
    }
}

fn cpu_array(values: &[f32], shape: &[usize], dt: Dtype) -> Array {
    if dt == Dtype::F32 {
        Array::from_slice(values, shape, Device::Cpu).unwrap()
    } else {
        let bits: Vec<_> = values.iter().map(|&x| dt.store(x) as u16).collect();
        Array::from_bits16(&bits, shape, dt, Device::Cpu).unwrap()
    }
}

fn kv_view(values: &[f32], p: &AttnParams, dt: Dtype) -> Array {
    let (b, hkv, tk, d) = (p.b as usize, p.hkv as usize, p.tk as usize, p.d as usize);
    if tk == 0 {
        return cpu_array(values, &[b, hkv, tk, d], dt);
    }
    let mut padded = vec![f32::INFINITY; b * hkv * (tk + 3) * d];
    for head in 0..b * hkv {
        let start = (head * (tk + 3) + 1) * d;
        padded[start..start + tk * d].copy_from_slice(&values[head * tk * d..(head + 1) * tk * d]);
    }
    let view = cpu_array(&padded, &[b, hkv, tk + 3, d], dt)
        .try_slice(2, 1, 1 + tk)
        .unwrap();
    assert_eq!(view.offset() % 2, 1);
    assert_eq!(view.strides()[1], ((tk + 3) * d) as isize);
    view
}

fn serial_oracle(p: &AttnParams, rows: &Rows<'_>) -> Vec<u32> {
    let [q, k, v] = rows.qkv;
    let kv_width = rows.spec.tk * rows.spec.d;
    let mut out = Vec::new();
    let mut q_rows = q.chunks_exact(rows.spec.d);
    for b in 0..p.b as usize {
        for kv in 0..p.hkv as usize {
            let start = (b * p.hkv as usize + kv) * kv_width;
            let (k, v) = (&k[start..start + kv_width], &v[start..start + kv_width]);
            for _ in 0..p.h / p.hkv {
                for i in 0..p.tq as usize {
                    let q = q_rows.next().unwrap();
                    let row = match rows.kind {
                        Kind::Default => attention_row(&rows.spec, q, k, v, i),
                        Kind::Flash => flash_attention_row(&rows.spec, q, k, v, i),
                    };
                    out.extend(row.into_iter().map(|x| rows.spec.dt.store(x)));
                }
            }
        }
    }
    assert!(q_rows.next().is_none());
    out
}

/// Passes explicit lane counts through the actual scheduler, including for small fixtures.
fn compare_lanes(rows: &Rows<'_>, expected: &[u32]) {
    for lanes in [1, 2, 3, 8] {
        let lanes = lanes.min(rows.len);
        let mut launches = 0;
        let got = rows.run_with(lanes, || {
            launches += 1;
            true
        });
        assert_eq!(
            got, expected,
            "{:?}, {:?}, {lanes} lanes",
            rows.kind, rows.spec
        );
        assert_eq!(launches, lanes - 1);
    }
    assert_eq!(
        rows.run_with(3.min(rows.len), || true),
        expected,
        "repeat run"
    );
}

fn parity_case(p: AttnParams, mask: AttnMask, dt: Dtype, kv_dt: Dtype) {
    let (b, h, hkv, tq, tk, d) = (
        p.b as usize,
        p.h as usize,
        p.hkv as usize,
        p.tq as usize,
        p.tk as usize,
        p.d as usize,
    );
    let mut q = values(b * h * tq * d, 17);
    let mut k = values(b * hkv * tk * d, 71);
    let mut v = values(b * hkv * tk * d, 53);
    round(&mut q, dt);
    round(&mut k, kv_dt);
    round(&mut v, kv_dt);
    let qa = cpu_array(&q, &[b, h, tq, d], dt);
    let ka = kv_view(&k, &p, kv_dt);
    let va = kv_view(&v, &p, kv_dt);

    for kind in KINDS {
        let public = match kind {
            Kind::Default => Array::try_attention(&qa, &ka, &va, p.scale, mask),
            Kind::Flash => Array::try_flash_attention(&qa, &ka, &va, p.scale, mask),
        };
        if matches!(
            (kind, mask),
            (Kind::Flash, AttnMask::BidirectionalWindow { .. })
        ) {
            assert!(
                matches!(public, Err(Error::Unsupported(message)) if message ==
                "flash attention does not implement AttnMask::BidirectionalWindow (use the default attention)")
            );
            continue;
        }
        let mut rounded = p;
        rounded.scale = dt.load(dt.store(p.scale));
        let rows = Rows::new(&rounded, mask, dt, [&q, &k, &v], kind);
        let oracle = serial_oracle(&p, &rows);
        compare_lanes(&rows, &oracle);
        assert_eq!(public.unwrap().to_bits().unwrap(), oracle);
        if tk == 0 {
            let empty = match kind {
                Kind::Default => 0,
                Kind::Flash => dt.store(f32::NAN),
            };
            assert!(oracle.iter().all(|&x| x == empty));
        }
    }
}

#[test]
fn attention_worker_counts_and_chunk_boundaries_are_bit_identical() {
    let masks = [
        AttnMask::None,
        AttnMask::Causal {
            offset: 23,
            window: 0,
        },
        AttnMask::Causal {
            offset: 126,
            window: 7,
        },
        AttnMask::Causal {
            offset: 400,
            window: 7,
        },
        AttnMask::BidirectionalWindow { half_window: 2 },
    ];
    for (case, tk) in [0, 31, 32, 33, 127, 128, 129, 255, 256, 257]
        .into_iter()
        .enumerate()
    {
        parity_case(
            params([2, 6, 2, 5, tk, 7]),
            masks[case % masks.len()],
            Dtype::F32,
            Dtype::F32,
        );
    }
    for (dt, kv_dt) in [
        (Dtype::F32, Dtype::F32),
        (Dtype::F16, Dtype::F16),
        (Dtype::BF16, Dtype::BF16),
        (Dtype::F32, Dtype::F16),
        (Dtype::F32, Dtype::BF16),
    ] {
        for mask in masks {
            parity_case(params([2, 6, 2, 5, 129, 7]), mask, dt, kv_dt);
        }
        parity_case(params([1, 8, 1, 1, 257, 7]), masks[2], dt, kv_dt);
    }
    parity_case(
        params([1, 8, 1, 1, 513, 64 + 1]),
        AttnMask::None,
        Dtype::F32,
        Dtype::BF16,
    );
}

#[test]
fn attention_row_index_and_masked_arithmetic_witnesses() {
    // Three lanes split these five queries as 2/2/1. A chunk-local query 0 would pick key 0.
    let p = params([1, 1, 1, 5, 5, 1]);
    let q = [1.0; 5];
    let k = [0.0; 5];
    let v = [10.0f32, 11.0, 12.0, 13.0, 14.0];
    for kind in KINDS {
        let rows = Rows::new(
            &p,
            AttnMask::Causal {
                offset: 0,
                window: 1,
            },
            Dtype::F32,
            [&q, &k, &v],
            kind,
        );
        compare_lanes(&rows, &v.map(f32::to_bits));
        assert_ne!(rows.stored_row(0).next(), rows.stored_row(2).next());
    }

    // Masked +Inf in K poisons default scores. Masked NaN/-Inf in V poison its value chain,
    // even when the masked scores themselves are finite before adding the mask.
    let p = params([1, 4, 1, 1, 3, 1]);
    let q = [1.0; 4];
    let nan = f32::from_bits(0xffc0_1234);
    for (k, v) in [
        ([0.0, f32::INFINITY, 0.0], [2.0, 3.0, 4.0]),
        ([0.0; 3], [2.0, nan, f32::NEG_INFINITY]),
    ] {
        let mask = AttnMask::Causal {
            offset: 0,
            window: 0,
        };
        let default = Rows::new(&p, mask, Dtype::F32, [&q, &k, &v], Kind::Default);
        let flash = Rows::new(&p, mask, Dtype::F32, [&q, &k, &v], Kind::Flash);
        compare_lanes(&default, &[CANONICAL_NAN_F32; 4]);
        compare_lanes(&flash, &[2.0f32.to_bits(); 4]);
        for kind in KINDS {
            for mask in [
                AttnMask::None,
                AttnMask::Causal {
                    offset: 9,
                    window: 1,
                },
            ] {
                let rows = Rows::new(&p, mask, Dtype::F32, [&q, &k, &v], kind);
                compare_lanes(&rows, &[CANONICAL_NAN_F32; 4]);
            }
        }
    }
}

#[test]
fn attention_signed_zero_subnormal_and_flash_segment_order_witnesses() {
    let p = params([1, 4, 1, 1, 2, 2]);
    let q = [0.5; 8];
    let k = [0.25; 4];
    let v = [
        2f32.powi(-119),
        -0.0,
        -(2f32.powi(-119) + f32::MIN_POSITIVE),
        f32::from_bits(1),
    ];
    // The second value FMA rounds to -2^-127 before FTZ, preserving its negative sign.
    let rows = Rows::new(&p, AttnMask::None, Dtype::F32, [&q, &k, &v], Kind::Default);
    compare_lanes(
        &rows,
        &[
            0x8000_0000,
            0,
            0x8000_0000,
            0,
            0x8000_0000,
            0,
            0x8000_0000,
            0,
        ],
    );

    let p = params([1, 8, 1, 1, 1, 1]);
    let q = [0.0; 8];
    let k = [0.0];
    let v = [Dtype::F16.load(1)];
    for kind in KINDS {
        let rows = Rows::new(&p, AttnMask::None, Dtype::F16, [&q, &k, &v], kind);
        compare_lanes(&rows, &[1; 8]);
    }

    // With equal scores the three ordered segment numerators are 1e20, -1e20, and 1.
    let tk = 2 * SEGMENT + 1;
    let p = params([1, 8, 1, 1, tk as u32, 1]);
    let k = vec![0.0; tk];
    let mut v = vec![0.0; tk];
    (v[0], v[SEGMENT], v[2 * SEGMENT]) = (1e20, -1e20, 1.0);
    let rows = Rows::new(&p, AttnMask::None, Dtype::F32, [&q, &k, &v], Kind::Flash);
    let expected = reference::ops::div(1.0, tk as f32).to_bits();
    compare_lanes(&rows, &[expected; 8]);
    let reversed = flash_row_segments(
        Dtype::F32,
        p.scale,
        false,
        tk,
        [2, 1, 0],
        &[0.0],
        |j| &k[j..j + 1],
        |j| &v[j..j + 1],
        |_| true,
    );
    assert_eq!(reversed[0].to_bits(), 0);
}

#[test]
fn attention_scheduler_thresholds_and_spawn_failure_fallback() {
    for (shape, expected) in [
        ([1, 1, 1, 2, 1023, 64], 1), // below cutoff
        ([1, 1, 1, 2, 1024, 64], 2), // exactly at cutoff
        ([1, 1, 1, 3, 1025, 64], 3), // above cutoff
        ([1, 1, 1, 2, 2048, 64], 2), // row limit
        ([1, 8, 1, 2, 2048, 64], 8), // hard lane cap
        ([1, 1, 1, 0, 4096, 64], 1),
        ([1, 1, 1, 1, 4096, 64], 1),
        ([1, 1, 1, 2, 1024, 0], 1),
        ([1, 1, 1, 2, 0, 64], 1),
    ] {
        let p = params(shape);
        let (rows, d, kv) = (
            (p.b * p.h * p.tq) as usize,
            p.d as usize,
            (p.b * p.hkv * p.tk * p.d) as usize,
        );
        let q = vec![0.25; rows * d];
        let k = vec![0.5; kv];
        let v = vec![0.75; kv];
        let rows = Rows::new(&p, AttnMask::None, Dtype::F32, [&q, &k, &v], Kind::Default);
        let lanes = rows.lanes(|| {
            assert_ne!(expected, 1, "ineligible work must skip the host CPU probe");
            32
        });
        assert_eq!(lanes, expected);
        assert_eq!(rows.lanes(|| 1), 1);
        let mut launches = 0;
        let got = rows.run_with(lanes, || {
            launches += 1;
            true
        });
        assert_eq!(launches, lanes - 1);
        assert_eq!(
            got,
            rows.run_with(1, || panic!("serial path tried to spawn"))
        );
    }

    let p = params([1, 1, 1, 2, 1024, 64]);
    for (mask, expected) in [
        (AttnMask::None, 2),
        (
            AttnMask::Causal {
                offset: 1013,
                window: 0,
            },
            1,
        ),
        (
            AttnMask::Causal {
                offset: 1014,
                window: 0,
            },
            2,
        ),
        (
            AttnMask::Causal {
                offset: u32::MAX - 2,
                window: 1015,
            },
            1,
        ),
        (
            AttnMask::Causal {
                offset: 1024,
                window: 1016,
            },
            2,
        ),
    ] {
        let rows = Rows::new(&p, mask, Dtype::F32, [&[], &[], &[]], Kind::Flash);
        assert_eq!(
            rows.lanes(|| {
                assert_ne!(expected, 1);
                8
            }),
            expected
        );
    }

    let p = params([1, 1, 1, 7, 101, 7]);
    let q = values(7 * 7, 17);
    let k = values(101 * 7, 71);
    let v = values(101 * 7, 53);
    for kind in KINDS {
        let rows = Rows::new(
            &p,
            AttnMask::Causal {
                offset: 89,
                window: 7,
            },
            Dtype::F32,
            [&q, &k, &v],
            kind,
        );
        let serial = rows.run_with(1, || panic!("serial path tried to spawn"));
        for successful_spawns in [0, 1] {
            let mut attempts = 0;
            let got = rows.run_with(3, || {
                attempts += 1;
                attempts <= successful_spawns
            });
            assert_eq!(attempts, successful_spawns + 1);
            assert_eq!(
                got, serial,
                "{kind:?}, {successful_spawns} successful spawns"
            );
        }
    }
}

#[test]
fn attention_worker_panic_propagates_even_if_a_later_spawn_fails() {
    let p = params([1, 1, 1, 3, 1, 1]);
    // Deliberately short gathered Q. Only the already-started worker reads beyond it.
    let rows = Rows::new(
        &p,
        AttnMask::None,
        Dtype::F32,
        [&[0.0], &[1.0], &[1.0]],
        Kind::Default,
    );
    let panic = std::panic::catch_unwind(|| {
        let mut attempts = 0;
        rows.try_parallel(3, || {
            attempts += 1;
            attempts == 1
        })
    });
    assert!(panic.is_err());
}

#[test]
fn dense_matmul_worker_counts_and_serial_oracle_are_bit_identical() {
    for dt in DTYPES {
        for (batch, m, n, k) in [
            (3, 2, 19, 7),
            (3, 3, 65, 257),
            (1, 1, 512, 256),
            (3, 0, 9, 5),
            (3, 4, 0, 7),
            (3, 5, 7, 0),
        ] {
            // Slice the left operand at a nonzero offset and broadcast the transposed right.
            let mut a = values(batch * m * (k + 2), 71);
            let mut bt = values(n * k, 53);
            let has_witness = m > 0 && n >= 2 && k >= 3;
            if has_witness {
                let large = if dt == Dtype::F16 { 2048.0 } else { 1e8 };
                a[1..4].copy_from_slice(&[large, 1.0, -large]);
                a[4..k + 1].fill(0.0);
                bt[..k].fill(0.0);
                bt[..3].fill(1.0);
                bt[k - 1] = -0.0;
                bt[k] = f32::NEG_INFINITY;
                bt[k + 1] = f32::INFINITY;
                bt[k + 2] = f32::from_bits(0x8000_0001);
                bt[n * k - 1] = f32::from_bits(0xffc0_1234);
            }
            round(&mut a, dt);
            round(&mut bt, dt);
            let aa = cpu_array(&a, &[batch, m, k + 2], dt)
                .try_slice(-1, 1, k + 1)
                .unwrap();
            let bb = cpu_array(&bt, &[n, k], dt).try_transpose(&[1, 0]).unwrap();
            let got = aa.try_matmul(&bb).unwrap().to_bits().unwrap();
            let mut oracle = Vec::new();
            for row in 0..batch * m {
                for col in 0..n {
                    oracle.push(dt.store(dot_chain(
                        k,
                        |j| a[row * (k + 2) + 1 + j],
                        |j| bt[col * k + j],
                    )));
                }
            }
            assert_eq!(got, oracle, "{dt:?} batch={batch} M={m} N={n} K={k}");
            if has_witness {
                assert_eq!(got[0], dt.store(if dt == Dtype::F16 { 1.0 } else { 0.0 }));
                assert_eq!(got[n - 1], dt.store(f32::NAN));
            }
        }
    }
}

#[test]
#[ignore = "CPU scheduling crossover measurement for an otherwise idle host"]
fn cpu_reference_parallel_crossover() {
    fn median(times: &mut [Duration]) -> Duration {
        times.sort_unstable();
        times[times.len() / 2]
    }

    let cases = [
        ("below", [1, 1, 1, 2, 1023, 64], AttnMask::None),
        ("cutoff", [1, 1, 1, 2, 1024, 64], AttnMask::None),
        ("above", [1, 1, 1, 2, 1025, 64], AttnMask::None),
        (
            "decode",
            [1, 8, 2, 1, 2048, 64],
            AttnMask::Causal {
                offset: 2047,
                window: 0,
            },
        ),
        (
            "prefill",
            [1, 8, 2, 32, 1024, 64],
            AttnMask::Causal {
                offset: 992,
                window: 0,
            },
        ),
        (
            "narrow",
            [1, 8, 2, 32, 1024, 64],
            AttnMask::Causal {
                offset: 992,
                window: 7,
            },
        ),
        (
            "fully-masked",
            [1, 8, 2, 32, 1024, 64],
            AttnMask::Causal {
                offset: 2048,
                window: 7,
            },
        ),
    ];
    let host_lanes = available_lanes();
    for (label, [b, h, hkv, tq, tk, d], mask) in cases {
        let p = params([b, h, hkv, tq, tk, d]);
        let q = values((b * h * tq * d) as usize, 17);
        let k = values((b * hkv * tk * d) as usize, 71);
        let v = values(k.len(), 53);
        for kind in KINDS {
            let rows = Rows::new(&p, mask, Dtype::F32, [&q, &k, &v], kind);
            let automatic = rows.lanes(|| host_lanes);
            let expected = rows.run_with(1, || true);
            // Force parallel candidates even below the provisional threshold.
            let mut candidates = [1, 2, 3, 4, 8, automatic].to_vec();
            candidates.retain(|&lanes| lanes <= rows.len.min(host_lanes));
            candidates.sort_unstable();
            candidates.dedup();
            let mut times: [_; 7] = std::array::from_fn(|_| vec![Duration::ZERO; candidates.len()]);
            for (rep, sample) in times.iter_mut().enumerate() {
                for step in 0..candidates.len() {
                    let j = (step + rep) % candidates.len();
                    let lanes = candidates[j];
                    let start = Instant::now();
                    let actual = if lanes == 1 {
                        rows.run_with(1, || true)
                    } else {
                        rows.try_parallel(lanes, || true).unwrap()
                    };
                    sample[j] = start.elapsed();
                    assert_eq!(actual, expected);
                }
            }
            for (j, lanes) in candidates.into_iter().enumerate() {
                let mut samples = times.each_ref().map(|sample| sample[j]);
                println!(
                    "{kind:?} {label} automatic={automatic} lanes={lanes} workers={} median_us={}",
                    lanes - 1,
                    median(&mut samples).as_micros()
                );
            }
        }
    }
}
