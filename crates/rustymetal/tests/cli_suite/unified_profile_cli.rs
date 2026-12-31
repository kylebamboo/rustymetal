//! End-to-end CLI tests for Slice 2 unified checkpoint profile integration across
//! `serve`, `generate`, and `bench`:
//! - `--kv-sparse-delta` validation & flag parsing,
//! - strict zero-disk-I/O silent bypass under `--no-tune-profile` / `--no-autotune` / `--exact` / `--t2` / `--cpu`
//!   (with a POSIX FIFO sentinel at `XDG_CACHE_HOME/rustymetal/profiles`),
//! - `--recalibrate` forced atomic overwrite and cache-hit summary output across `generate`, `serve`, `bench`.

use crate::{TmpPath, assert_refused, serve_listening_details, write_tiny_model};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn isolated_cmd(root: &Path, cache_home: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
    cmd.env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_CACHE_HOME", cache_home)
        .env("XDG_STATE_HOME", root.join("state"))
        .env("NO_COLOR", "1");
    cmd
}

fn write_hd64_tiny_model(dir: &Path) {
    use rustymetal::{Array, Device, Dtype, safetensors};
    write_tiny_model(dir);
    let (v, d, hd) = (64usize, 64usize, 64usize);
    fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":{hd},"intermediate_size":128,"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":true,"rope_theta":10000.0}}"#
        ),
    )
    .unwrap();
    let mut tensors = Vec::new();
    for (name, shape, norm) in [
        ("model.embed_tokens.weight", vec![v, d], false),
        ("model.layers.0.self_attn.q_proj.weight", vec![hd, d], false),
        ("model.layers.0.self_attn.k_proj.weight", vec![hd, d], false),
        ("model.layers.0.self_attn.v_proj.weight", vec![hd, d], false),
        ("model.layers.0.self_attn.o_proj.weight", vec![d, hd], false),
        ("model.layers.0.mlp.gate_proj.weight", vec![128, d], false),
        ("model.layers.0.mlp.up_proj.weight", vec![128, d], false),
        ("model.layers.0.mlp.down_proj.weight", vec![d, 128], false),
        ("model.layers.0.input_layernorm.weight", vec![d], true),
        ("model.layers.0.post_attention_layernorm.weight", vec![d], true),
        ("model.norm.weight", vec![d], true),
    ] {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = if norm { vec![1.0; n] } else { vec![0.01; n] };
        let arr = Array::from_slice(&vals, &shape, Device::Cpu)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        tensors.push((name.to_string(), arr));
    }
    let refs: Vec<(&str, &Array)> = tensors.iter().map(|(n, a)| (n.as_str(), a)).collect();
    safetensors::save(dir.join("model.safetensors"), &refs, &[]).unwrap();
}

#[test]
fn cli_kv_sparse_delta_validation_across_serve_generate_and_bench() {
    for (argv, needle) in [
        (&["serve", "--kv-sparse-delta", "off", "/tmp/missing.gguf"][..], "--kv-sparse-delta requires --kv-sparse-top-k"),
        (&["serve", "--kv-sparse-top-k", "2", "--kv-sparse-delta", "nope", "/tmp/missing.gguf"][..], "--kv-sparse-delta: expected off, diag, or phase-smooth"),
        (&["generate", "--kv-sparse-delta=off", "/tmp/missing.gguf", "hi"][..], "--kv-sparse-delta requires --kv-sparse-top-k"),
        (&["generate", "--kv-sparse-top-k=2", "--kv-sparse-delta=nope", "/tmp/missing.gguf", "hi"][..], "--kv-sparse-delta: expected off, diag, or phase-smooth"),
        (&["bench", "--kv-sparse-delta", "off", "/tmp/missing.gguf"][..], "--kv-sparse-delta requires --kv-sparse-top-k"),
        (&["bench", "--kv-sparse-top-k", "2", "--kv-sparse-delta", "nope", "/tmp/missing.gguf"][..], "--kv-sparse-delta: expected off, diag, or phase-smooth"),
    ] {
        assert_refused(argv, needle);
    }
}

#[test]
fn cli_escape_hatches_bypass_profiles_with_zero_disk_io_on_fifo_sentinel() {
    let root = TmpPath::dir("rmx_unified_cli", "fifo-bypass");
    let model = root.join("model");
    write_tiny_model(&model);
    let cache = root.join("cache");
    let rm_cache = cache.join("rustymetal");
    fs::create_dir_all(&rm_cache).unwrap();
    let fifo = rm_cache.join("profiles");
    let status = Command::new("/usr/bin/mkfifo").arg(&fifo).status().unwrap();
    assert!(status.success(), "mkfifo failed");

    // 1. `generate` with every escape hatch (even combined with `--recalibrate` and `--autotune`)
    //    never opens the FIFO sentinel and emits no `profile:` line.
    for extra in [
        &["--no-autotune", "--recalibrate"][..],
        &["--no-tune-profile", "--autotune"][..],
        &["--exact", "--recalibrate"][..],
        &["--t2", "--recalibrate"][..],
        &["--cpu", "--recalibrate"][..],
    ] {
        let out = isolated_cmd(&root, &cache)
            .args(["generate", "--raw"])
            .args(extra)
            .arg(&model)
            .args(["hi", "1"])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "generate {extra:?} failed: {stderr}");
        assert!(!stderr.contains("profile: hit") && !stderr.contains("profile: calibrated"), "{extra:?}: {stderr}");
    }

    // 2. `bench` with every escape hatch (even combined with `--recalibrate`) never touches disk.
    for extra in [
        &["--no-autotune", "--recalibrate"][..],
        &["--no-tune-profile", "--autotune"][..],
        &["--exact", "--recalibrate"][..],
        &["--t2", "--recalibrate"][..],
        &["--cpu", "--recalibrate"][..],
    ] {
        let out = isolated_cmd(&root, &cache)
            .args(["bench", "--pp", "4", "--steps", "1", "--ctx", "64"])
            .args(extra)
            .arg(&model)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "bench {extra:?} failed: {stderr}");
        assert!(!stderr.contains("profile: hit") && !stderr.contains("profile: calibrated"), "{extra:?}: {stderr}");
    }

    // 3. `serve --no-autotune --recalibrate` never opens the FIFO sentinel and emits no `profile:` line.
    let serve_log = root.join("serve_fifo_bypass.log");
    let mut child = isolated_cmd(&root, &cache)
        .args([
            "serve", "--host", "127.0.0.1", "--port", "0", "--ctx-size", "128",
            "--no-autotune", "--recalibrate",
        ])
        .arg(&model)
        .stdout(Stdio::null())
        .stderr(fs::File::create(&serve_log).unwrap())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut listening = false;
    while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
        if serve_listening_details(&fs::read_to_string(&serve_log).unwrap()).is_some() {
            listening = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    let err_s = fs::read_to_string(&serve_log).unwrap();
    assert!(listening, "serve --no-autotune --recalibrate did not reach listening state: {err_s}");
    assert!(
        !err_s.contains("profile: hit") && !err_s.contains("profile: calibrated"),
        "serve FIFO bypass emitted unexpected profile line: {err_s}"
    );
}

#[cfg(target_os = "macos")]
#[test]
fn cli_unified_profile_calibrate_hit_recalibrate_and_override_across_generate_serve_bench() {
    let root = TmpPath::dir("rmx_unified_cli", "e2e");
    let model = root.join("model");
    let cache = root.join("cache");
    write_hd64_tiny_model(&model);

    // 1. `generate --recalibrate` calibrates and writes `$XDG_CACHE_HOME/rustymetal/profiles/<fp>.json`.
    let out1 = isolated_cmd(&root, &cache)
        .args(["generate", "--raw", "--recalibrate"])
        .arg(&model)
        .args(["hi", "1"])
        .output()
        .unwrap();
    let err1 = String::from_utf8_lossy(&out1.stderr);
    assert!(out1.status.success(), "generate --recalibrate failed: {err1}");
    assert!(
        err1.lines().any(|l| l.starts_with("profile: calibrated in ") && l.contains(" ms -> saved ")),
        "expected calibration summary line: {err1}"
    );
    let profiles_dir = cache.join("rustymetal/profiles");
    let entries: Vec<_> = fs::read_dir(&profiles_dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    assert_eq!(entries.len(), 1, "expected 1 cached profile in {profiles_dir:?}: {entries:?}");
    let profile_file = &entries[0];
    let ino1 = fs::metadata(profile_file).unwrap().ino();

    // 2. Subsequent `generate` hits the cached profile and emits `profile: hit ...`.
    let out2 = isolated_cmd(&root, &cache)
        .args(["generate", "--raw"])
        .arg(&model)
        .args(["hi", "1"])
        .output()
        .unwrap();
    let err2 = String::from_utf8_lossy(&out2.stderr);
    assert!(out2.status.success(), "generate hit failed: {err2}");
    assert!(err2.lines().any(|l| l.starts_with("profile: hit ")), "expected hit line: {err2}");
    assert_eq!(fs::metadata(profile_file).unwrap().ino(), ino1);

    // 3. `generate --recalibrate` forces fresh calibration and atomically replaces the file inode.
    let out3 = isolated_cmd(&root, &cache)
        .args(["generate", "--raw", "--recalibrate"])
        .arg(&model)
        .args(["hi", "1"])
        .output()
        .unwrap();
    let err3 = String::from_utf8_lossy(&out3.stderr);
    assert!(out3.status.success(), "generate 2nd --recalibrate failed: {err3}");
    assert!(err3.lines().any(|l| l.starts_with("profile: calibrated in ")), "{err3}");
    let ino3 = fs::metadata(profile_file).unwrap().ino();
    assert_ne!(ino3, ino1, "--recalibrate must atomically replace profile inode");

    // 4. `bench` hits the cached profile and respects explicit `--kv-quant none` override.
    let out_b = isolated_cmd(&root, &cache)
        .args(["bench", "--pp", "4", "--steps", "1", "--ctx", "64", "--kv-quant", "none", "--json"])
        .arg(&model)
        .output()
        .unwrap();
    let err_b = String::from_utf8_lossy(&out_b.stderr);
    let stdout_b = String::from_utf8_lossy(&out_b.stdout);
    assert!(out_b.status.success(), "bench hit failed: {err_b}");
    assert!(err_b.lines().any(|l| l.starts_with("profile: hit ")), "expected bench hit line: {err_b}");
    assert!(stdout_b.contains(r#""kv_quant":"none""#), "explicit --kv-quant none must override cached profile: {stdout_b}");

    // 5. `serve` hits the cached profile and respects explicit CLI overrides (`--kv-quant none --attn exact --slots 1`).
    let log = root.join("serve.log");
    let mut child = isolated_cmd(&root, &cache)
        .args([
            "serve", "--host", "127.0.0.1", "--port", "0", "--ctx-size", "128",
            "--kv-quant", "none", "--attn", "exact", "--slots", "1",
        ])
        .arg(&model)
        .stdout(Stdio::null())
        .stderr(fs::File::create(&log).unwrap())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(20);
    while Instant::now() < deadline && child.try_wait().unwrap().is_none() {
        if serve_listening_details(&fs::read_to_string(&log).unwrap()).is_some() {
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    let _ = child.kill();
    let _ = child.wait();
    let err_s = fs::read_to_string(&log).unwrap();
    assert!(err_s.lines().any(|l| l.starts_with("profile: hit ")), "expected serve hit line: {err_s}");
    assert!(
        serve_listening_details(&err_s).is_some_and(|details| details.contains("slots=1,")),
        "expected a complete listening line with explicit --slots 1: {err_s}"
    );
}

use crate::cli::tune::runner::tests::qwen4_fixture as qwen4_mtp_fixture;

#[test]
fn generate_carries_unified_mtp_depth_to_decode_and_applies_zero_with_explicit_tq4() {
    use rustymetal::preflight::autotune::{
        CheckpointProfileIdentity, TunedServeKnobs, UnifiedProfile, UnifiedProfileMode,
        UnifiedProfileStore, compute_checkpoint_fingerprint,
    };
    use rustymetal::{Device, ExecMode};
    let root = TmpPath::dir("unified-generate-mtp", "workspace");
    let model = root.join("model.gguf");
    let cache = root.join("cache");
    qwen4_mtp_fixture::write_qwen4_mtp_gguf(&model).unwrap();

    let run = |opts: &[&str]| {
        isolated_cmd(&root, &cache).arg("generate").args(opts).arg(&model).args(["hello", "12"])
            .output().unwrap()
    };
    let default = run(&[]);
    let stderr = String::from_utf8_lossy(&default.stderr);
    assert!(default.status.success(), "{stderr}");
    assert!(!stderr.contains("accepted "), "{stderr}");

    let identity = CheckpointProfileIdentity::current(&rustymetal::preflight::probe());
    let fingerprint = compute_checkpoint_fingerprint(&model, &identity).unwrap();
    let store = UnifiedProfileStore::new(cache.join("rustymetal/profiles"), fingerprint, identity);
    let save = |depth| {
        UnifiedProfileStore::resolve(
            UnifiedProfileMode { device: Device::Gpu, exec_mode: ExecMode::Fast, no_tune_profile: false, recalibrate: true },
            || Ok(store.clone()),
            || Ok(UnifiedProfile {
                serve_knobs: TunedServeKnobs { spec_k: Some(depth), ..Default::default() },
                ..Default::default()
            }),
        ).unwrap();
    };
    save(2);
    let cached = run(&[]);
    let stderr = String::from_utf8_lossy(&cached.stderr);
    assert!(cached.status.success(), "{stderr}");
    assert!(stderr.contains("generate: applied cached spec_k=2"), "{stderr}");
    assert!(stderr.contains("MTP accepted "), "{stderr}");

    save(0);
    let cached_zero = run(&["--kv-quant", "tq4"]);
    let stderr = String::from_utf8_lossy(&cached_zero.stderr);
    assert!(stderr.contains("generate: applied cached spec_k=0"), "{stderr}");
    assert!(!stderr.contains("MTP accepted "), "{stderr}");
    if !cached_zero.status.success() {
        assert!(stderr.contains("does not support sliding-window or quantised KV cache modes"), "{stderr}");
    }
}
