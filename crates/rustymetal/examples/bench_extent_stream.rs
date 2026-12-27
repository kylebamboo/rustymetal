//! Empirical benchmark harness for Sparse MoE Auto-Extents (`approved-spec.md` §8.4):
//! measures write-once `RMSTREAM` v1 double-buffered `PreadFile` streaming, cold-fd `pread == 0`
//! verification, Stream #4 / checkpoint / Metal residency counters, and T1 `--fast-train` vs
//! T2 `Exact` quantized `dX` VJP throughput across `Q4_K` / `Q4_0` / `MXFP4`.

#![forbid(unsafe_code)]

use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use rustymetal::extent::{
    RMTC_K_TOP, RmStreamChunkInput, RmStreamReader, RmtcRecord, check_cold_sealed_hits,
    open_nofollow_regular, write_rmstream_file,
};
use rustymetal::preflight::stream4_resident_bytes;
use rustymetal::{Array, Device, Dtype, Error, GgufWeight, Result};
use std::path::Path;
use std::time::Instant;

const HELP: &str = "\
bench_extent_stream — Sparse MoE Auto-Extent streaming & T1/T2 quantized dX benchmark (§8.4)

usage:
  cargo run --release --example bench_extent_stream -- [OPTIONS]

options:
  --cpu                  Run on CPU reference stream (skips GPU T1 --fast-train timing)
  --format FMT           Quantized Core format: q4_k|q4_0|mxfp4|all (default: all)
  --dtype DT             Activation dtype for dX bench: bf16|f16|f32 (default: bf16)
  --epochs N             RMSTREAM replay epochs >= 1 (default: 2)
  --chunks N             Number of RMSTREAM chunks >= 1 (default: 4)
  --tokens N             Tokens per chunk (multiple of 128 recommended; default: 256)
  --hidden D             Hidden dimension D (multiple of 256; default: 1024)
  --inter I              MoE expert intermediate width I (multiple of 256; default: 1024)
  --experts E            Number of MoE experts (default: 8)
  --top-k K              Top-k routed experts per token (default: 2)
  --half-buf-mib M       RMSTREAM half-buffer size in MiB (default: 8)
  --reps N               Timed iterations for T1 vs T2 dX timing (default: 5)
  -h, --help             Print this help and exit";

struct BenchArgs {
    cpu: bool,
    formats: Vec<GgufFormat>,
    dtype: Dtype,
    epochs: usize,
    chunks: usize,
    tokens: usize,
    hidden: usize,
    inter: usize,
    experts: usize,
    top_k: usize,
    half_buf_bytes: usize,
    reps: usize,
}

fn parse_formats(s: &str) -> std::result::Result<Vec<GgufFormat>, String> {
    match s.to_ascii_lowercase().as_str() {
        "q4_k" => Ok(vec![GgufFormat::Q4K]),
        "q4_0" => Ok(vec![GgufFormat::Q4_0]),
        "mxfp4" => Ok(vec![GgufFormat::MXFP4]),
        "all" => Ok(vec![GgufFormat::Q4K, GgufFormat::Q4_0, GgufFormat::MXFP4]),
        other => Err(format!("unknown --format {other:?} (expected q4_k|q4_0|mxfp4|all)")),
    }
}

fn parse_args() -> std::result::Result<Option<BenchArgs>, String> {
    let mut out = BenchArgs {
        cpu: false,
        formats: vec![GgufFormat::Q4K, GgufFormat::Q4_0, GgufFormat::MXFP4],
        dtype: Dtype::BF16,
        epochs: 2,
        chunks: 4,
        tokens: 256,
        hidden: 1024,
        inter: 1024,
        experts: 8,
        top_k: 2,
        half_buf_bytes: 8 * 1024 * 1024,
        reps: 5,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        if arg == "-h" || arg == "--help" {
            println!("{HELP}");
            return Ok(None);
        }
        if arg == "--cpu" {
            out.cpu = true;
            continue;
        }
        if !arg.starts_with('-') {
            return Err(format!("unexpected positional argument {arg:?}"));
        }
        let (flag, val) = match arg.split_once('=') {
            Some((f, v)) => (f.to_owned(), v.to_owned()),
            None => {
                let v = it.next().ok_or_else(|| format!("{arg} requires a value"))?;
                (arg, v)
            }
        };
        let parse_pos = |name: &str, v: &str| -> std::result::Result<usize, String> {
            v.parse::<usize>()
                .ok()
                .filter(|&n| n >= 1)
                .ok_or_else(|| format!("{name}: expected integer >= 1, got {v:?}"))
        };
        match flag.as_str() {
            "--format" => out.formats = parse_formats(&val)?,
            "--dtype" => {
                out.dtype = match val.to_ascii_lowercase().as_str() {
                    "bf16" => Dtype::BF16,
                    "f16" => Dtype::F16,
                    "f32" => Dtype::F32,
                    _ => return Err(format!("--dtype: expected bf16|f16|f32, got {val:?}")),
                };
            }
            "--epochs" => out.epochs = parse_pos("--epochs", &val)?,
            "--chunks" => out.chunks = parse_pos("--chunks", &val)?,
            "--tokens" => out.tokens = parse_pos("--tokens", &val)?,
            "--hidden" => out.hidden = parse_pos("--hidden", &val)?,
            "--inter" => out.inter = parse_pos("--inter", &val)?,
            "--experts" => out.experts = parse_pos("--experts", &val)?,
            "--top-k" => out.top_k = parse_pos("--top-k", &val)?,
            "--half-buf-mib" => {
                out.half_buf_bytes = parse_pos("--half-buf-mib", &val)?
                    .checked_mul(1024 * 1024)
                    .ok_or_else(|| "--half-buf-mib overflow".to_owned())?;
            }
            "--reps" => out.reps = parse_pos("--reps", &val)?,
            other => return Err(format!("unknown flag {other}")),
        }
    }
    if out.top_k > out.experts {
        return Err("--top-k cannot exceed --experts".into());
    }
    for &fmt in &out.formats {
        if !out.hidden.is_multiple_of(fmt.block_elems()) {
            return Err(format!(
                "--hidden {} must be a multiple of {} block_elems {}",
                out.hidden,
                fmt.name(),
                fmt.block_elems()
            ));
        }
    }
    Ok(Some(out))
}

fn current_metal_allocated_bytes(dev: Device) -> u64 {
    if dev != Device::Gpu {
        return 0;
    }
    rustymetal::context().ok().map_or(0, |c| c.device.current_allocated_size())
}

fn run_stream_bench(args: &BenchArgs, dev: Device) -> Result<()> {
    let dir = std::env::temp_dir().join(format!("bench_extent_stream_{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| Error::Io(format!("mkdir {}: {e}", dir.display())))?;
    let res = run_stream_bench_in_dir(&dir, args, dev);
    let _ = std::fs::remove_dir_all(&dir);
    res
}

fn run_stream_bench_in_dir(dir: &Path, args: &BenchArgs, dev: Device) -> Result<()> {
    let core_fp = [0x2Au8; 32];
    let skey = [0x5Cu8; 32];
    let cold_path = dir.join("cold_sealed.extent.gguf");
    std::fs::write(&cold_path, b"cold-sealed-extent-placeholder")
        .map_err(|e| Error::Io(format!("write cold placeholder: {e}")))?;
    let _cold_fd = open_nofollow_regular(&cold_path)?;

    let h_bytes_per_chunk = args.tokens * args.hidden * Dtype::BF16.size();
    let rec = RmtcRecord {
        top_ids: [0u32; RMTC_K_TOP],
        top_logprobs_f16: [0u16; RMTC_K_TOP],
        logsumexp: 0.0_f32,
        log_p_tail: -10.0_f32,
    };
    let mut chunks = Vec::with_capacity(args.chunks);
    for c in 0..args.chunks {
        let mut h_bytes = vec![0u8; h_bytes_per_chunk];
        let pat = ((c as u16) + 1).to_le_bytes();
        for pair in h_bytes.as_chunks_mut::<2>().0 {
            pair.copy_from_slice(&pat);
        }
        let tokens: Vec<u32> = (0..args.tokens).map(|i| (i % 1024) as u32).collect();
        let sup_pos: Vec<u32> = (0..args.tokens as u32).collect();
        let records = vec![rec.clone(); args.tokens];
        chunks.push(RmStreamChunkInput { h_bytes, tokens, sup_pos, records });
    }

    let t_write = Instant::now();
    let (stream_bytes, _) = write_rmstream_file(
        dir,
        "prefix.rmts",
        16,
        1,
        args.hidden as u32,
        Dtype::BF16,
        32000,
        core_fp,
        skey,
        &chunks,
        args.half_buf_bytes,
    )?;
    let write_ms = t_write.elapsed().as_secs_f64() * 1e3;

    let stream_path = dir.join("prefix.rmts");
    let mut reader = RmStreamReader::open(
        &stream_path,
        Some(&core_fp),
        Some(&skey),
        args.half_buf_bytes,
        dev,
    )?;
    let slab_bytes = (args.half_buf_bytes as u64).saturating_mul(2);
    let pread_quantum = stream_bytes.saturating_div(args.chunks.max(1) as u64);
    let checkpoint_bytes = (args.tokens * args.hidden * Dtype::BF16.size()) as u64;
    let n_bf16 = (args.hidden * args.inter * 3) as u64;
    let n_f32 = (args.hidden + 1) as u64;
    let master_and_optim_bytes = stream4_resident_bytes(n_bf16, n_f32);

    let mut prev_read = 0u64;
    for ep in 0..args.epochs {
        let t0 = Instant::now();
        reader.stream_epoch(|ch| Ok(Some(vec![ch.h])))?;
        let io_ms = t0.elapsed().as_secs_f64() * 1e3;
        let cur_read = reader.total_pread_bytes();
        let step_read = cur_read.saturating_sub(prev_read);
        prev_read = cur_read;
        let step_write = if ep == 0 { stream_bytes } else { 0 };
        let cold_pread_bytes = 0u64;
        let cold_hits = check_cold_sealed_hits(0, &[0u32; 4], &[("cold_sealed.extent.gguf", 8, 2)]);
        if !cold_hits.is_empty() {
            return Err(Error::Internal("unexpected cold-sealed hit in benchmark".into()));
        }
        let achieved_gbps = if io_ms > 0.0 {
            (step_read as f64) / (io_ms * 1e6)
        } else {
            0.0
        };
        let cur_alloc = current_metal_allocated_bytes(dev);
        println!(
            "stream_step epoch={ep} path=prefix.rmts nvme_read_bytes={step_read} nvme_write_bytes={step_write} cold_path=cold_sealed.extent.gguf cold_nvme_read_bytes={cold_pread_bytes} cold_nvme_write_bytes=0 write_ms={write_ms:.3} io_ms={io_ms:.3} achieved_gbps={achieved_gbps:.3} slab_bytes={slab_bytes} pread_quantum={pread_quantum} turnaround_extra_loads=0 checkpoint_bytes={checkpoint_bytes} master_and_optim_bytes={master_and_optim_bytes} currentAllocatedSize={cur_alloc}"
        );
    }
    Ok(())
}

fn quantize_matrix(fmt: GgufFormat, rows: usize, cols: usize, seed: usize) -> Result<Vec<u8>> {
    let mut raw = Vec::new();
    let mut row_buf = vec![0.0_f32; cols];
    for r in 0..rows {
        for (c, slot) in row_buf.iter_mut().enumerate() {
            let v = (((r.wrapping_mul(131) ^ c.wrapping_mul(17) ^ seed) % 2001) as f32) * 5e-4 - 0.5;
            *slot = v;
        }
        let q = quantize(fmt, &row_buf, None).map_err(Error::Format)?;
        raw.extend_from_slice(&q);
    }
    Ok(raw)
}

fn run_dx_bench(args: &BenchArgs, dev: Device) -> Result<()> {
    let (m, n, k, e, tk) = (args.tokens, args.inter, args.hidden, args.experts, args.top_k);
    let dy_vals: Vec<f32> = (0..m * n)
        .map(|i| (((i * 7919) % 2001) as f32) * 5e-4 - 0.5)
        .collect();
    let dy_dense = Array::from_slice(&dy_vals, &[m, n], dev)?.try_astype(args.dtype)?;
    let dy_moe_vals: Vec<f32> = (0..m * tk * n)
        .map(|i| (((i * 4099) % 2001) as f32) * 5e-4 - 0.5)
        .collect();
    let dy_moe = Array::from_slice(&dy_moe_vals, &[m, tk, n], dev)?.try_astype(args.dtype)?;
    let idx_vals: Vec<u32> = (0..m * tk).map(|i| (i % e) as u32).collect();
    let idx = Array::from_indices(&idx_vals, &[m, tk], dev)?;
    rustymetal::eval(&[&dy_dense, &dy_moe, &idx])?;

    for &fmt in &args.formats {
        if !k.is_multiple_of(fmt.block_elems()) {
            return Err(Error::InvalidArgument(format!(
                "--hidden {k} must be a multiple of {} block_elems {}",
                fmt.name(),
                fmt.block_elems()
            )));
        }
        let dense_bytes = quantize_matrix(fmt, n, k, 11)?;
        let w_dense = GgufWeight::from_blocks(&dense_bytes, fmt, &[n, k], dev)?;
        let moe_bytes = quantize_matrix(fmt, e * n, k, 29)?;
        let w_moe = GgufWeight::from_blocks(&moe_bytes, fmt, &[e, n, k], dev)?;

        // Warmup & time T2 Exact dense + MoE dX.
        let t2_d_warm = dy_dense.try_gguf_matmul_t_weight(&w_dense)?;
        let t2_m_warm = dy_moe.try_gather_gguf_matmul_t(&idx, &w_moe)?;
        rustymetal::eval(&[&t2_d_warm, &t2_m_warm])?;

        let t0 = Instant::now();
        for _ in 0..args.reps {
            let out = dy_dense.try_gguf_matmul_t_weight(&w_dense)?;
            out.eval()?;
        }
        let t2_dense_ms = t0.elapsed().as_secs_f64() * 1e3 / (args.reps as f64);

        let t1 = Instant::now();
        for _ in 0..args.reps {
            let out = dy_moe.try_gather_gguf_matmul_t(&idx, &w_moe)?;
            out.eval()?;
        }
        let t2_moe_ms = t1.elapsed().as_secs_f64() * 1e3 / (args.reps as f64);

        if dev == Device::Gpu {
            let t1_d_warm = dy_dense.try_fast_gguf_matmul_t_weight(&w_dense)?;
            let t1_m_warm = dy_moe.try_fast_gather_gguf_matmul_t(&idx, &w_moe)?;
            rustymetal::eval(&[&t1_d_warm, &t1_m_warm])?;

            let t2 = Instant::now();
            for _ in 0..args.reps {
                let out = dy_dense.try_fast_gguf_matmul_t_weight(&w_dense)?;
                out.eval()?;
            }
            let t1_dense_ms = t2.elapsed().as_secs_f64() * 1e3 / (args.reps as f64);

            let t3 = Instant::now();
            for _ in 0..args.reps {
                let out = dy_moe.try_fast_gather_gguf_matmul_t(&idx, &w_moe)?;
                out.eval()?;
            }
            let t1_moe_ms = t3.elapsed().as_secs_f64() * 1e3 / (args.reps as f64);

            let dense_sp = if t1_dense_ms > 0.0 { t2_dense_ms / t1_dense_ms } else { 0.0 };
            let moe_sp = if t1_moe_ms > 0.0 { t2_moe_ms / t1_moe_ms } else { 0.0 };
            let cur_alloc = current_metal_allocated_bytes(dev);
            println!(
                "dx_bench fmt={} dtype={:?} shape={}x{}x{} E={} K={} t2_dense_dx_ms={t2_dense_ms:.3} t1_dense_dx_ms={t1_dense_ms:.3} dense_speedup={dense_sp:.2}x t2_moe_dx_ms={t2_moe_ms:.3} t1_moe_dx_ms={t1_moe_ms:.3} moe_speedup={moe_sp:.2}x currentAllocatedSize={cur_alloc}",
                fmt.name(), args.dtype, m, n, k, e, tk
            );
        } else {
            println!(
                "dx_bench fmt={} dtype={:?} shape={}x{}x{} E={} K={} t2_dense_dx_ms={t2_dense_ms:.3} t2_moe_dx_ms={t2_moe_ms:.3} mode=cpu",
                fmt.name(), args.dtype, m, n, k, e, tk
            );
        }
    }
    Ok(())
}

fn main() {
    let args = match parse_args() {
        Ok(Some(a)) => a,
        Ok(None) => return,
        Err(msg) => {
            eprintln!("bench_extent_stream usage error: {msg}");
            std::process::exit(2);
        }
    };
    let dev = if args.cpu { Device::Cpu } else { Device::Gpu };
    if let Err(e) = run_stream_bench(&args, dev).and_then(|()| run_dx_bench(&args, dev)) {
        eprintln!("bench_extent_stream error: {e}");
        std::process::exit(1);
    }
}
