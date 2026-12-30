#![allow(clippy::unwrap_used, clippy::expect_used)] // example
//! GPU time of one attention call, default (exact) vs opt-in flash, at decode and prefill
//! shapes. Variants interleaved in every repetition (the GPU may be shared): min / median.
//! `cargo run --release -p rustymetal --example bench_flash -- [heads] [kv-heads] [reps] [--depth=8192,32768] [--d=128] [--tq=4] [--flash-only] [--fast] [--q8] [--f32]`
//! `--depth`: instead of the default shapes, a 2048-token prefill chunk (Tq 2048) at each cache
//! depth (Tk = depth + 2048, causal offset = depth), as a chunked long-context prefill runs it.
//! `BENCH_HASH=1`: also print a hash of each shape's flash output bits (a reschedule must keep it).
use reference::rng::Rng;
use rustymetal::kvcache::KvQuant;
use rustymetal::{Array, AttnMask, Device, Dtype, alloc::gpu_seconds};

const USAGE: &str = "usage: bench_flash [heads=32] [kv-heads=8] [reps=50] [--depth=8192,32768] [--d=128] [--tq=N] [--dtype=f32|bf16|f16] [--kv-dtype=f32|bf16|f16|all] [--flash-only] [--fast] [--q8] [--f32] [-h|--help]
--q8 requires --fast --flash-only, matching Q and KV input dtypes, D of 64, 128, 256, or 512, and --tq=1..15.
Example: bench_flash --q8 --fast --flash-only --d=512 --dtype=bf16 --tq=1 --depth=31";

#[derive(Debug, PartialEq, Eq)]
enum CliExit {
    Help(&'static str),
    UsageError(&'static str),
}

struct Options {
    h: usize,
    hkv: usize,
    reps: usize,
    fast: bool,
    q8: bool,
    flash_only: bool,
    dt: Dtype,
    kv_dtypes: Vec<Dtype>,
    shapes: Vec<(usize, usize)>,
    d: usize,
}

fn parse_args(all: &[String]) -> Result<Options, CliExit> {
    if all.iter().any(|a| a.starts_with("--q8=")) {
        return Err(CliExit::UsageError("--q8 does not take a value"));
    }
    if all.iter().any(|a| a == "-h" || a == "--help") {
        return Err(CliExit::Help(USAGE));
    }
    let mut tq_opt: Option<usize> = None;
    let mut args: Vec<usize> = Vec::new();
    let mut idx = 0;
    while idx < all.len() {
        if let Some(x) = all[idx].strip_prefix("--tq=") {
            let v: usize = x.parse().unwrap_or_else(|_| panic!("--tq= takes a positive integer, got {x:?}"));
            assert!(v >= 1, "--tq= must be >= 1");
            tq_opt = Some(v);
        } else if all[idx] == "--tq" {
            idx += 1;
            let x = all.get(idx).unwrap_or_else(|| panic!("--tq requires a positive integer"));
            let v: usize = x.parse().unwrap_or_else(|_| panic!("--tq takes a positive integer, got {x:?}"));
            assert!(v >= 1, "--tq must be >= 1");
            tq_opt = Some(v);
        } else if let Ok(v) = all[idx].parse::<usize>() {
            args.push(v);
        }
        idx += 1;
    }
    let (h, hkv, reps) = (args.first().copied().unwrap_or(32), args.get(1).copied().unwrap_or(8), args.get(2).copied().unwrap_or(50));
    let fast = all.iter().any(|a| a == "--fast"); // the Fast-tier T1 kernels (Prim::FastFlashAttention)
    let q8 = all.iter().any(|a| a == "--q8");
    let flash_only = all.iter().any(|a| a == "--flash-only");
    let dt = match all.iter().find_map(|a| a.strip_prefix("--dtype=")) {
        Some("f32") => Dtype::F32,
        Some("f16") => Dtype::F16,
        Some("bf16") => Dtype::BF16,
        Some(x) => panic!("--dtype=f32|bf16|f16, got {x:?}"),
        None if all.iter().any(|a| a == "--f32") => Dtype::F32,
        None => Dtype::BF16,
    };
    let kv_dtypes: Vec<Dtype> = match all.iter().find_map(|a| a.strip_prefix("--kv-dtype=")) {
        Some("all") => vec![Dtype::F32, Dtype::BF16, Dtype::F16],
        Some("f32") => vec![Dtype::F32],
        Some("bf16") => vec![Dtype::BF16],
        Some("f16") => vec![Dtype::F16],
        Some(x) => panic!("--kv-dtype=f32|bf16|f16|all, got {x:?}"),
        None => vec![dt],
    };
    let shapes: Vec<(usize, usize)> = match all.iter().find_map(|a| a.strip_prefix("--depth=")) {
        Some(ds) => {
            let tq = tq_opt.unwrap_or(2048);
            let depths: Vec<usize> = ds.split(',').map(|x| x.parse().unwrap_or_else(|_| panic!("--depth= takes comma-separated integers, got {x:?}"))).collect();
            depths.into_iter().map(|dep| (tq, dep + tq)).collect()
        }
        None => match tq_opt {
            Some(tq) => vec![(tq, 64.max(tq)), (tq, 512.max(tq)), (tq, 2048.max(tq)), (tq, 8192.max(tq)), (tq, 32768.max(tq))],
            None => vec![(1, 64), (1, 512), (1, 2048), (1, 8192), (1, 32768), (512, 512), (2048, 2048)],
        },
    };
    let d: usize = all.iter().find_map(|a| a.strip_prefix("--d=")).map_or(128, |x| x.parse().unwrap_or_else(|_| panic!("--d= takes the head dim, got {x:?}")));
    if q8 {
        if !(fast && flash_only) {
            return Err(CliExit::UsageError("--q8 requires --fast --flash-only"));
        }
        if kv_dtypes != [dt] {
            return Err(CliExit::UsageError("--q8 requires matching Q and KV input dtypes"));
        }
        if !matches!(d, 64 | 128 | 256 | 512) {
            return Err(CliExit::UsageError("--q8 requires --d=64, 128, 256, or 512"));
        }
        if shapes.iter().any(|&(tq, _)| tq > 15) {
            return Err(CliExit::UsageError("--q8 requires Tq <= 15 (set --tq)"));
        }
    }
    Ok(Options { h, hkv, reps, fast, q8, flash_only, dt, kv_dtypes, shapes, d })
}

fn usage_error(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(2);
}

fn main() {
    let all: Vec<String> = std::env::args().skip(1).collect();
    let Options { h, hkv, reps, fast, q8, flash_only, dt, kv_dtypes, shapes, d } = match parse_args(&all) {
        Ok(options) => options,
        Err(CliExit::Help(usage)) => {
            println!("{usage}");
            return;
        }
        Err(CliExit::UsageError(message)) => usage_error(message),
    };
    let flash_label = if q8 { "fast_flash_q8" } else if fast { "fast_flash" } else { "flash" };
    for kv_dt in kv_dtypes {
        let mut r = Rng::new(1);
        println!("H {h}, Hkv {hkv}, D {d}, Q {dt:?}, KV {kv_dt:?}; GPU microseconds (min / median over {reps})");
        for &(tq, tk) in &shapes {
            let mut mk = |s: &[usize], target_dt: Dtype| {
                let n: usize = s.iter().product();
                let v: Vec<f32> = (0..n).map(|_| r.uniform(-2.0, 2.0)).collect();
                Array::from_slice(&v, s, Device::Gpu).unwrap().astype(target_dt).contiguous()
            };
            let (q, k, v) = (mk(&[1, h, tq, d], dt), mk(&[1, hkv, tk, d], kv_dt), mk(&[1, hkv, tk, d], kv_dt));
            let (fast_k, fast_v) = if q8 {
                (k.try_kv_quantize(KvQuant::Q8).unwrap(), v.try_kv_quantize(KvQuant::Q8).unwrap())
            } else {
                (k.clone(), v.clone())
            };
            rustymetal::eval(&[&q, &fast_k, &fast_v]).unwrap();
            let mask = AttnMask::Causal { offset: (tk - tq) as u32, window: 0 };
            let scale = 1.0 / (d as f32).sqrt();
            let flash = || {
                if q8 {
                    Array::try_fast_flash_attention_q8(&q, &fast_k, &fast_v, scale, mask).unwrap()
                } else if fast {
                    Array::try_fast_flash_attention(&q, &fast_k, &fast_v, scale, mask).unwrap()
                } else {
                    Array::flash_attention(&q, &fast_k, &fast_v, scale, mask)
                }
            };
            let runs: [&dyn Fn() -> Array; 2] = [&|| Array::attention(&q, &k, &v, scale, mask), &flash];
            let mut t = [vec![], vec![]];
            for rep in 0..reps + 2 {
                for (i, run) in runs.iter().enumerate() {
                    if flash_only && i == 0 {
                        continue;
                    }
                    let y = run();
                    let g0 = gpu_seconds();
                    y.eval().unwrap();
                    if rep == 0 && i == 1 && std::env::var_os("BENCH_HASH").is_some() {
                        let g1 = gpu_seconds();
                        let h = y.to_bits().unwrap().iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3));
                        println!("  {flash_label} bits hash Tq {tq} Tk {tk}: {h:016x} ({:.0} us)", (g1 - g0) * 1e6);
                    }
                    if rep >= 2 {
                        t[i].push((gpu_seconds() - g0) * 1e6);
                    }
                }
            }
            let s = |v: &mut Vec<f64>| {
                if v.is_empty() {
                    return "       -".to_string();
                }
                v.sort_by(f64::total_cmp);
                format!("{:8.1} / {:8.1}", v[0], v[v.len() / 2])
            };
            // causal FLOPs of the chunk: 4 D per visible (row, key) pair
            let pairs = (0..tq).map(|i| (tk - tq + i + 1) as f64).sum::<f64>() * h as f64;
            let tflops = |v: &[f64]| v.first().map_or(0.0, |&us| 4.0 * d as f64 * pairs / (us * 1e-6) / 1e12);
            println!("Tq {tq:5} Tk {tk:6}: exact {}   {flash_label} {}   ({:.2} / {:.2} TFLOP/s at min)", s(&mut t[0]), s(&mut t[1]), tflops(&t[0]), tflops(&t[1]));
            if q8 && !t[1].is_empty() {
                println!("Tq {tq:5} Tk {tk:6}: {flash_label} p95 {:.1} us", t[1][(95 * t[1].len()).div_ceil(100) - 1]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CliExit, Options, parse_args};

    fn parse(args: &str) -> Result<Options, CliExit> {
        parse_args(&args.split_whitespace().map(str::to_owned).collect::<Vec<_>>())
    }

    #[test]
    fn bench_flash_q8_help_lists_requirements() {
        let Err(CliExit::Help(help)) = parse("--help") else {
            panic!("expected help");
        };
        assert!(help.contains("--q8 requires --fast --flash-only, matching Q and KV input dtypes"));
        assert!(help.contains("D of 64, 128, 256, or 512, and --tq=1..15"));
        let (_, example) = help.split_once("Example: bench_flash ").unwrap();
        let options = parse(example).unwrap();
        assert!(options.q8 && options.fast && options.flash_only);
        assert_eq!(options.d, 512);
        assert_eq!(options.shapes, vec![(1, 32)]);
    }

    #[test]
    fn bench_flash_q8_refuses_invalid_combinations() {
        for (args, error) in [
            ("--q8 --fast", "--q8 requires --fast --flash-only"),
            (
                "--q8 --fast --flash-only --dtype=f32 --kv-dtype=bf16",
                "--q8 requires matching Q and KV input dtypes",
            ),
            ("--q8 --fast --flash-only --d=32", "--q8 requires --d=64, 128, 256, or 512"),
            ("--q8 --fast --flash-only --tq=16", "--q8 requires Tq <= 15 (set --tq)"),
        ] {
            assert_eq!(parse(args).err(), Some(CliExit::UsageError(error)), "{args}");
        }
    }

    #[test]
    fn bench_flash_q8_rejects_attached_value() {
        for args in ["--q8=true", "--q8=", "--q8 --q8=false"] {
            assert_eq!(parse(args).err(), Some(CliExit::UsageError("--q8 does not take a value")));
        }
    }
}
