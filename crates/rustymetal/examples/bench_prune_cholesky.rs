//! Empirical benchmark harness for T0 `PackedTileCholesky` factorization and hoisted multi-RHS
//! `solve_rhs_rows_in_place_with_rblk_t0` (`docs/FP_CONTRACT_PRUNE.md` §5.3).
//!
//! Separates `[MEASURED]` wall-clock / GFLOP/s timings (over `--repeats N`, default `3`) from
//! `[MODELED]` analytical DRAM byte-traffic estimates (assuming packed `L` exceeds cache; not a
//! hardware PMC / `powermetrics` counter):
//! - `modeled_L_DRAM = 2 * ceil(n_rhs / rblk) * L_bytes`: `1` forward TRSM sweep + `1` backward
//!   TRSM sweep of all `num_tiles` packed lower-triangle `L` tiles per `R_BLK` row block.
//! - `modeled_RHS_DRAM = 4 * n_rhs * n * 8`: `1` read + `1` write in forward TRSM + `1` read + `1`
//!   write in backward TRSM over in-place `[n_rhs, n]` `f64`.
//!
//! When `--n` and `--rhs` have equal length (e.g. Qwen3.5-4B `7424,2560` and Gemma-4-31B-it
//! `17152,5376`), pairs them 1-to-1 unless `--cartesian` is passed; unequal lengths run the
//! Cartesian grid.
//!
//! Example (`rmx-profiler` post-land run):
//! ```text
//! cargo run --release --example bench_prune_cholesky -- \
//!   --n 7424,17152 --rhs 2560,5376 --rblk 1,16,32 --threads 1,20
//! ```

use reference::ops::sqrt_f64;
use rustymetal::prune_ridge::{MAX_R_BLK, NB, PackedTileCholesky};
use rustymetal::{Error, Result};
use std::time::Instant;

const USAGE: &str = "usage: bench_prune_cholesky [--n N1,N2,...] [--rhs M1,M2,...] [--rblk R1,R2,...] [--threads T1,T2,...] [--repeats N] [--cartesian]";

fn parse_csv_usize(raw: &str, flag: &str) -> Result<Vec<usize>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim();
        if s.is_empty() {
            continue;
        }
        let v = s
            .parse::<usize>()
            .ok()
            .filter(|&n| n >= 1)
            .ok_or_else(|| Error::InvalidArgument(format!("invalid {flag} entry {s:?}")))?;
        out.push(v);
    }
    if out.is_empty() {
        return Err(Error::InvalidArgument(format!("{flag} requires at least one integer >= 1")));
    }
    Ok(out)
}

fn fnv1a_bits_tiles(chol: &PackedTileCholesky) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for tile in chol.raw_tiles() {
        for &v in tile {
            for b in v.to_bits().to_le_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    h
}

fn fnv1a_bits_slice(vals: &[f64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn clone_packed(src: &PackedTileCholesky) -> PackedTileCholesky {
    let n = src.dim();
    let nt = n.div_ceil(NB);
    let mut dst = PackedTileCholesky::new_zeroed(n);
    for bj in 0..nt {
        for bi in bj..nt {
            *dst.tile_mut(bi, bj) = *src.tile(bi, bj);
        }
    }
    dst
}

fn build_spd_gram(n: usize) -> PackedTileCholesky {
    let mut chol = PackedTileCholesky::new_zeroed(n);
    let nt = n.div_ceil(NB);
    let diag_base = (n as f64) * 0.5 + 4.0;
    for bj in 0..nt {
        let jb = (n - bj * NB).min(NB);
        for bi in bj..nt {
            let ib = (n - bi * NB).min(NB);
            let tile = chol.tile_mut(bi, bj);
            for r in 0..ib {
                let i = bi * NB + r;
                let c_end = if bi == bj { r + 1 } else { jb };
                for c in 0..c_end {
                    let j = bj * NB + c;
                    if i == j {
                        let wave = (((i.wrapping_mul(131)) & 255) as f64) * (1.0 / 256.0);
                        tile[r * NB + c] = diag_base + wave;
                    } else {
                        let mix = ((i.wrapping_mul(17) ^ j.wrapping_mul(31)) & 63) as f64;
                        let signed = (mix - 31.5) * (1.0 / 256.0);
                        let decay = 1.0 / ((i - j) as f64 + 4.0);
                        tile[r * NB + c] = signed * decay;
                    }
                }
            }
        }
    }
    chol
}

fn build_rhs(n_rhs: usize, n: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(n_rhs * n);
    for r in 0..n_rhs {
        for c in 0..n {
            let h = (r.wrapping_mul(7919) ^ c.wrapping_mul(104_729)) & 1023;
            out.push(((h as f64) - 511.5) * (1.0 / 512.0));
        }
    }
    out
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("{USAGE}");
        return Ok(());
    }

    let mut ns = vec![7424usize, 17152];
    let mut rhss = vec![2560usize, 5376];
    let mut rblks = vec![1usize, 16, 32];
    let mut threads = vec![1usize, 20];
    let mut repeats = 3usize;
    let mut cartesian = false;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        if arg == "--cartesian" {
            cartesian = true;
            continue;
        }
        let (flag, val) = match arg.split_once('=') {
            Some((f, v)) => (f, v),
            None => {
                let Some(v) = it.next() else {
                    eprintln!("{USAGE}");
                    std::process::exit(2);
                };
                (arg.as_str(), v.as_str())
            }
        };
        match flag {
            "--n" => ns = parse_csv_usize(val, "--n")?,
            "--rhs" => rhss = parse_csv_usize(val, "--rhs")?,
            "--rblk" => {
                rblks = parse_csv_usize(val, "--rblk")?;
                if let Some(&bad) = rblks.iter().find(|&&r| r > MAX_R_BLK) {
                    return Err(Error::InvalidArgument(format!(
                        "--rblk {bad} exceeds MAX_R_BLK ({MAX_R_BLK})"
                    )));
                }
            }
            "--threads" => threads = parse_csv_usize(val, "--threads")?,
            "--repeats" => {
                repeats = val
                    .parse::<usize>()
                    .ok()
                    .filter(|&n| n >= 1)
                    .ok_or_else(|| Error::InvalidArgument(format!("invalid --repeats {val:?}")))?;
            }
            _ => {
                eprintln!("{USAGE}");
                std::process::exit(2);
            }
        }
    }

    let paired_1to1 = !cartesian && ns.len() == rhss.len();
    let pairs: Vec<(usize, usize)> = if paired_1to1 {
        ns.iter().copied().zip(rhss.iter().copied()).collect()
    } else {
        let mut v = Vec::with_capacity(ns.len() * rhss.len());
        for &n in &ns {
            for &m in &rhss {
                v.push((n, m));
            }
        }
        v
    };

    println!(
        "bench_prune_cholesky: NB={NB}, mode={}, pairs={pairs:?}, rblk={rblks:?}, threads={threads:?}, repeats={repeats}",
        if paired_1to1 { "paired-1to1" } else { "cartesian" },
    );
    println!(
        "note: wall_ms & GFLOP/s are [MEASURED] (peak_GFLOP/s from min_ms, mean_GFLOP/s from mean_ms); modeled_L_DRAM = 2 * ceil(n_rhs / rblk) * L_bytes (1 fwd + 1 bwd L sweep/block) & modeled_RHS_DRAM = 4 * RHS_bytes are [MODELED] analytical formulas, not hardware counters"
    );

    for (n, n_rhs) in pairs {
        let base_gram = build_spd_gram(n);
        let base_rhs = build_rhs(n_rhs, n);
        let num_tiles = base_gram.raw_tiles().len();
        let l_bytes = (num_tiles * NB * NB * 8) as f64;
        let rhs_bytes = (n_rhs * n * 8) as f64;
        println!(
            "\n=== Geometry n={n} (nt={}, tiles={num_tiles}, L={:.2} MiB / {:.3} GB) | rhs={n_rhs} (RHS={:.2} MiB / {:.3} GB, L+RHS={:.2} MiB / {:.3} GB) ===",
            n.div_ceil(NB),
            l_bytes / (1024.0 * 1024.0),
            l_bytes / 1e9,
            rhs_bytes / (1024.0 * 1024.0),
            rhs_bytes / 1e9,
            (l_bytes + rhs_bytes) / (1024.0 * 1024.0),
            (l_bytes + rhs_bytes) / 1e9,
        );

        let mut factored_ref: Option<(PackedTileCholesky, u64)> = None;
        let potrf_flops = (n as f64).powi(3) / 3.0;
        for &th in &threads {
            let mut min_secs = f64::INFINITY;
            let mut sum_secs = 0.0_f64;
            let mut last_h = 0_u64;
            for rep in 0..repeats {
                let mut chol = clone_packed(&base_gram);
                let t0 = Instant::now();
                chol.factorize_t0(th, sqrt_f64)
                    .map_err(|e| Error::Internal(format!("factorize_t0 failed: {e}")))?;
                let secs = t0.elapsed().as_secs_f64();
                min_secs = min_secs.min(secs);
                sum_secs += secs;
                let h = fnv1a_bits_tiles(&chol);
                last_h = h;
                if let Some((_, ref_h)) = &factored_ref {
                    if h != *ref_h {
                        return Err(Error::Internal(format!(
                            "0-ULP L hash mismatch at (threads={th}, rep={rep}): got {h:#018x}, expected {ref_h:#018x}"
                        )));
                    }
                } else {
                    factored_ref = Some((chol, h));
                }
            }
            let mean_secs = sum_secs / (repeats as f64);
            println!(
                "  factorize_t0: threads={th:>2} (reps={repeats}) | [MEASURED] min={:>8.2} ms mean={:>8.2} ms | peak={:>6.2} GFLOP/s mean={:>6.2} GFLOP/s | L_fnv64={last_h:#018x}",
                min_secs * 1e3,
                mean_secs * 1e3,
                potrf_flops / min_secs / 1e9,
                potrf_flops / mean_secs / 1e9,
            );
        }

        let (chol, _) =
            factored_ref.ok_or_else(|| Error::Internal("missing factored reference".into()))?;
        let mut solve_ref: Option<(Vec<f64>, u64)> = None;
        let trsm_flops = 2.0 * (n_rhs as f64) * (n as f64).powi(2);
        let modeled_rhs_dram_gb = 4.0 * rhs_bytes / 1e9;
        for &rblk in &rblks {
            let row_blocks = n_rhs.div_ceil(rblk);
            let modeled_l_dram_gb = 2.0 * (row_blocks as f64) * l_bytes / 1e9;
            for &th in &threads {
                let mut min_secs = f64::INFINITY;
                let mut sum_secs = 0.0_f64;
                let mut last_h = 0_u64;
                for rep in 0..repeats {
                    let mut x = base_rhs.clone();
                    let t0 = Instant::now();
                    chol.solve_rhs_rows_in_place_with_rblk_t0(&mut x, n_rhs, th, rblk)
                        .map_err(|e| Error::Internal(format!("solve failed: {e}")))?;
                    let secs = t0.elapsed().as_secs_f64();
                    min_secs = min_secs.min(secs);
                    sum_secs += secs;
                    let h = fnv1a_bits_slice(&x);
                    last_h = h;
                    if let Some((ref ref_x, ref_h)) = solve_ref {
                        if h != ref_h {
                            return Err(Error::Internal(format!(
                                "0-ULP X hash mismatch at (rblk={rblk}, threads={th}, rep={rep}): got {h:#018x}, expected {ref_h:#018x}"
                            )));
                        }
                        if rep == 0 {
                            for (idx, (&a, &b)) in ref_x.iter().zip(x.iter()).enumerate() {
                                if a.to_bits() != b.to_bits() {
                                    return Err(Error::Internal(format!(
                                        "0-ULP X bit mismatch at idx={idx} (rblk={rblk}, threads={th})"
                                    )));
                                }
                            }
                        }
                    } else {
                        solve_ref = Some((x, h));
                    }
                }
                let mean_secs = sum_secs / (repeats as f64);
                println!(
                    "  solve_trsm_t0: rblk={rblk:>2} threads={th:>2} (reps={repeats}) | [MEASURED] min={:>8.2} ms mean={:>8.2} ms | peak={:>6.2} GFLOP/s mean={:>6.2} GFLOP/s | [MODELED] modeled_L_DRAM={:>7.2} GB modeled_RHS_DRAM={:>6.2} GB | X_fnv64={last_h:#018x}",
                    min_secs * 1e3,
                    mean_secs * 1e3,
                    trsm_flops / min_secs / 1e9,
                    trsm_flops / mean_secs / 1e9,
                    modeled_l_dram_gb,
                    modeled_rhs_dram_gb,
                );
            }
        }
    }
    Ok(())
}
