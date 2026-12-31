//! Compare the two detached Exact PRIME scorer routes on the same generated completion.

#[path = "bench_prime_prefill/fixture.rs"]
mod fixture;

use rustymetal::alloc;
use rustymetal::dpo::rl::prime::score_triplet_for_verification;
use rustymetal::{Device, Error, Result};
use std::time::Instant;

fn main() -> Result<()> {
    let mut width = 1024;
    let mut group = 1;
    let mut steps = 1;
    let mut compare = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--compare-sequential" => compare = true,
            "--width" => width = positive(&mut args)?,
            "--group" => group = positive(&mut args)?,
            "--steps" => steps = positive(&mut args)?,
            _ => return Err(usage()),
        }
    }
    if group != 1 || !(2..=2048).contains(&width) || !compare {
        return Err(usage());
    }
    let mut model = fixture::model(Device::Gpu)?;
    let policy = fixture::adapter(&model, 2, "q_proj,v_proj,gate_proj,up_proj", 17)?;
    let prm = fixture::adapter(&model, 3, "k_proj,o_proj,down_proj", 61)?;
    policy.install_into(&mut model)?;
    let tokens: Vec<_> = (0..=width).map(|row| (row * 29) % 80).collect();
    let start = (width / 2) as usize;
    let mut score = |generation, order| {
        score_triplet_for_verification(&mut model, &prm, &tokens, start, generation, order)
    };

    // Compile and warm both graphs before measuring, and check the same packed rows.
    for warmup in 0..2 {
        let sequential = score(warmup, None)?;
        let batch = score(warmup, Some([0, 1, 2]))?;
        check_bits(&sequential, &batch)?;
    }
    alloc::set_timeline(true);
    for generation in 0..steps {
        let mut sequential = None;
        let mut batch = None;
        for run_batch in [generation % 2 != 0, generation % 2 == 0] {
            alloc::reset_peak();
            let _ = alloc::timeline();
            let wall = Instant::now();
            let result = score(generation, run_batch.then_some([0, 1, 2]))?;
            let wall_ms = wall.elapsed().as_secs_f64() * 1000.0;
            let (_, records) = alloc::timeline();
            let gpu_ms = records
                .iter()
                .map(|record| record.times.gpu_end - record.times.gpu_start)
                .sum::<f64>()
                * 1000.0;
            let route = if run_batch { "triplet" } else { "sequential_3" };
            println!(
                "step={generation} route={route} scorer_gpu_ms={gpu_ms:.3} scorer_wall_ms={wall_ms:.3} alloc_peak_bytes={} host_staging_peak_bytes={}",
                alloc::peak_bytes(),
                alloc::peak_host_staging_bytes(),
            );
            if run_batch {
                batch = Some(result);
            } else {
                sequential = Some(result);
            }
        }
        check_bits(&sequential.ok_or_else(usage)?, &batch.ok_or_else(usage)?)?;
    }
    Ok(())
}

fn check_bits(sequential: &[Vec<f32>; 3], batched: &[Vec<f32>; 3]) -> Result<()> {
    if sequential.iter().zip(batched).any(|(a, b)| {
        a.len() != b.len() || a.iter().zip(b).any(|(a, b)| a.to_bits() != b.to_bits())
    }) {
        return Err(Error::Internal(
            "PRIME scorer Exact bit parity failed".into(),
        ));
    }
    Ok(())
}

fn positive(args: &mut impl Iterator<Item = String>) -> Result<u32> {
    args.next()
        .and_then(|s| s.parse().ok())
        .filter(|&n| n > 0)
        .ok_or_else(usage)
}

fn usage() -> Error {
    Error::InvalidArgument(
        "bench_prime_prefill --width 1024 --group 1 --steps 1 --compare-sequential".into(),
    )
}
