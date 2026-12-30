//! Zero-dependency cross-binary parallel test runner for `make check` (`std` only).
//!
//! Standard `cargo test` compiles in parallel but runs the ~90 workspace test executables
//! serially one process at a time, leaving most of a 28-core machine idle on 1-6 test binaries
//! and single-test stragglers. `run_tests` invokes `cargo test <args> --no-run --message-format=json`,
//! orders heavy suites first (LPT), and executes independent test binaries concurrently across a
//! work-stealing pool.

use std::collections::HashSet;
use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Child, ChildStderr, ChildStdout, Command, ExitCode, ExitStatus, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(unix)]
use std::os::unix::process::CommandExt;

const TEARDOWN_GRACE: Duration = Duration::from_millis(200);
const TEARDOWN_KILL_WAIT: Duration = Duration::from_millis(500);
const TEARDOWN_POLL: Duration = Duration::from_millis(10);
const WAIT_POLL_INIT_MS: u64 = 2;
const WAIT_POLL_MAX_MS: u64 = 15;

struct TestBin {
    name: String,
    exe: String,
    weight: u32,
}

/// Extract the unescaped string value of `"key":"..."` from a single-line Cargo JSON record.
fn json_str_field(line: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let start = line.find(&pat)? + pat.len();
    let bytes = line.as_bytes();
    let mut out = String::new();
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => return Some(out),
            b'\\' if i + 1 < bytes.len() => {
                i += 1;
                match bytes[i] {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    other => out.push(other as char),
                }
            }
            c => out.push(c as char),
        }
        i += 1;
    }
    None
}

fn lpt_weight(name: &str) -> u32 {
    match name {
        "lora" | "serve_tools_and_spec" | "train_suite" => 100,
        "rustymetal" | "serve" | "wsp_core" | "inkling2" => 95,
        "kernels" | "fp_probe" | "alloc_counters" | "memory_budgets" | "kvcache" | "offload" => 90,
        "gguf_quant" | "fast_t1_gguf" | "fast_t1_profiled" | "fast_t1_moe" | "abi" => 85,
        "linear_attention" | "attention_fast" | "attention_cfg" | "gemma4" | "gemma4_fast" => 80,
        "gguf_moe" | "inkling2_long_ctx" | "models_misc" | "lora_extra" | "lora_resume" => 75,
        "cli_suite" | "tools_and_templates" | "multimodal" | "encoders_suite" | "prune" | "steer" => 70,
        "gguf" | "gguf_mapped" | "hf_convert" | "quant_layouts" | "quantize_suite" => 65,
        "deepseek2" | "glm5" | "kimi_linear" | "lfm2" | "moe_suite" | "nemochonk" | "nemotron_h" => 60,
        "serve_router" | "wsp_inkling2" | "wsp_session_and_probes" | "qmm_mutants" => 55,
        _ => 10,
    }
}

fn collect_test_binaries(cargo_args: &[String]) -> Result<Vec<TestBin>, String> {
    let cargo = std::env::var("CARGO").unwrap_or_else(|_| "cargo".into());
    let mut cmd = Command::new(cargo);
    cmd.arg("test");
    for a in cargo_args {
        if a != "-q" && a != "--quiet" {
            cmd.arg(a);
        }
    }
    cmd.args(["--no-run", "--message-format=json"]);
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());
    let mut child = cmd.spawn().map_err(|e| format!("failed to spawn cargo test --no-run: {e}"))?;
    let stdout = child.stdout.take().ok_or_else(|| "missing cargo stdout pipe".to_string())?;

    let mut seen = HashSet::new();
    let mut bins = Vec::new();
    for line_res in BufReader::new(stdout).lines() {
        let line = line_res.map_err(|e| format!("failed reading cargo json output: {e}"))?;
        if json_str_field(&line, "reason").as_deref() != Some("compiler-artifact") {
            continue;
        }
        let is_test_harness = line
            .find("\"profile\":{")
            .and_then(|p| {
                let rest = &line[p..];
                let end = rest.find('}')?;
                Some(rest[..=end].contains("\"test\":true"))
            })
            .unwrap_or(false);
        if !is_test_harness {
            continue;
        }
        let Some(exe) = json_str_field(&line, "executable") else {
            continue;
        };
        if exe.is_empty() || !seen.insert(exe.clone()) {
            continue;
        }
        let name = json_str_field(&line, "name").unwrap_or_else(|| exe.clone());
        let weight = lpt_weight(&name);
        bins.push(TestBin { name, exe, weight });
    }
    let status = child.wait().map_err(|e| format!("failed waiting on cargo test --no-run: {e}"))?;
    if !status.success() {
        return Err(format!("cargo test --no-run exited with {status}"));
    }
    bins.sort_by(|a, b| b.weight.cmp(&a.weight).then_with(|| a.name.cmp(&b.name)));
    Ok(bins)
}

struct ProcessGroupChild {
    child: Option<Child>,
    pgid: u32,
    group_torn_down: bool,
}

enum WaitOutcome {
    Exited(ExitStatus),
    Aborted,
}

enum RunOutcome {
    Exited {
        status: ExitStatus,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    Aborted,
}

#[cfg(unix)]
fn kill_bin() -> &'static str {
    if std::path::Path::new("/bin/kill").is_file() {
        "/bin/kill"
    } else if std::path::Path::new("/usr/bin/kill").is_file() {
        "/usr/bin/kill"
    } else {
        "kill"
    }
}

#[cfg(unix)]
fn signal_pgid(pgid: u32, sig: &str) -> bool {
    // Never pass 0 (caller's pgrp), -1 (all user processes), or our own PID to `kill`.
    if pgid <= 1 || pgid == std::process::id() {
        return false;
    }
    let target = format!("-{pgid}");
    Command::new(kill_bin())
        .args(["-s", sig, "--", &target])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(not(unix))]
fn signal_pgid(_pgid: u32, _sig: &str) -> bool {
    false
}

#[cfg(unix)]
fn pgid_exists(pgid: u32) -> bool {
    if pgid <= 1 || pgid == std::process::id() {
        return false;
    }
    let target = format!("-{pgid}");
    Command::new(kill_bin())
        .args(["-0", "--", &target])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

#[cfg(not(unix))]
fn pgid_exists(_pgid: u32) -> bool {
    false
}

#[cfg(unix)]
fn wait_pgid_gone(pgid: u32, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while pgid_exists(pgid) && Instant::now() < deadline {
        std::thread::sleep(TEARDOWN_POLL);
    }
}

impl ProcessGroupChild {
    fn spawn(cmd: &mut Command) -> std::io::Result<Self> {
        cmd.stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        let child = cmd.spawn()?;
        let pgid = child.id();
        Ok(Self {
            child: Some(child),
            pgid,
            group_torn_down: false,
        })
    }

    #[cfg(test)]
    fn pgid(&self) -> u32 {
        self.pgid
    }

    fn take_stdout(&mut self) -> Option<ChildStdout> {
        self.child.as_mut().and_then(|c| c.stdout.take())
    }

    fn take_stderr(&mut self) -> Option<ChildStderr> {
        self.child.as_mut().and_then(|c| c.stderr.take())
    }

    fn wait_or_abort(&mut self, abort: &AtomicBool) -> std::io::Result<WaitOutcome> {
        let mut poll_ms = WAIT_POLL_INIT_MS;
        loop {
            if let Some(child) = self.child.as_mut()
                && let Some(status) = child.try_wait()?
            {
                self.child = None;
                self.teardown_all();
                return Ok(WaitOutcome::Exited(status));
            }
            if abort.load(Ordering::Acquire) {
                self.teardown_all();
                return Ok(WaitOutcome::Aborted);
            }
            std::thread::sleep(Duration::from_millis(poll_ms));
            poll_ms = (poll_ms * 2).min(WAIT_POLL_MAX_MS);
        }
    }

    fn teardown_all(&mut self) {
        if self.group_torn_down && self.child.is_none() {
            return;
        }
        #[cfg(not(unix))]
        {
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            self.group_torn_down = true;
            return;
        }
        #[cfg(unix)]
        {
            let deadline = Instant::now() + TEARDOWN_GRACE;

            // Wake any SIGSTOP'd members first so SIGTERM is delivered instead of queued while
            // processes stay stranded in T/T+. If the group is already empty (ESRCH), avoid
            // spawning further teardown commands on the common clean-exit path.
            let group_alive = !self.group_torn_down && signal_pgid(self.pgid, "CONT");
            if group_alive {
                let _ = signal_pgid(self.pgid, "TERM");
            }

            loop {
                if let Some(child) = self.child.as_mut()
                    && matches!(child.try_wait(), Ok(Some(_)))
                {
                    self.child = None;
                }
                if self.child.is_none() && (!group_alive || !pgid_exists(self.pgid)) {
                    self.group_torn_down = true;
                    return;
                }
                if !group_alive || Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(TEARDOWN_POLL);
            }

            // Grace window elapsed (or SIGCONT/SIGTERM could not be delivered): escalate to
            // SIGKILL + SIGCONT on the entire process group and reap the direct child.
            if !self.group_torn_down {
                let _ = signal_pgid(self.pgid, "KILL");
                let _ = signal_pgid(self.pgid, "CONT");
            }
            if let Some(mut child) = self.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            if !self.group_torn_down {
                if pgid_exists(self.pgid) {
                    let _ = signal_pgid(self.pgid, "KILL");
                    let _ = signal_pgid(self.pgid, "CONT");
                    wait_pgid_gone(self.pgid, TEARDOWN_KILL_WAIT);
                }
                self.group_torn_down = true;
            }
        }
    }
}

impl Drop for ProcessGroupChild {
    fn drop(&mut self) {
        self.teardown_all();
    }
}

fn read_pipe<R: Read>(pipe: Option<R>) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Some(mut r) = pipe {
        let _ = r.read_to_end(&mut buf);
    }
    buf
}

fn run_command_in_pgid(cmd: &mut Command, abort: &AtomicBool) -> std::io::Result<RunOutcome> {
    let mut pg_child = ProcessGroupChild::spawn(cmd)?;
    let stdout_pipe = pg_child.take_stdout();
    let stderr_pipe = pg_child.take_stderr();

    let (wait_res, stdout, stderr) = std::thread::scope(|s| {
        let mut pg_child = pg_child;
        let out_handle = s.spawn(move || read_pipe(stdout_pipe));
        let err_handle = s.spawn(move || read_pipe(stderr_pipe));

        // `pg_child` is owned inside the scope closure so it is always torn down and dropped
        // before `std::thread::scope` joins the pipe-reader threads (preventing EOF hangs on
        // lingering grandchildren even during unwind).
        let res = pg_child.wait_or_abort(abort);
        drop(pg_child);

        let stdout = out_handle.join().unwrap_or_default();
        let stderr = err_handle.join().unwrap_or_default();
        (res, stdout, stderr)
    });

    match wait_res? {
        WaitOutcome::Exited(status) => Ok(RunOutcome::Exited { status, stdout, stderr }),
        WaitOutcome::Aborted => Ok(RunOutcome::Aborted),
    }
}

fn format_summary(
    bins: usize,
    workers: usize,
    per_bin_threads: &str,
    run_secs: f64,
    total_secs: f64,
) -> String {
    format!(
        "  ok: {bins} test binaries ({workers}x parallel, --test-threads={per_bin_threads}) in {run_secs:.2}s (total {total_secs:.2}s)"
    )
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let t0 = Instant::now();
    let bins = match collect_test_binaries(&args) {
        Ok(b) => b,
        Err(e) => {
            let _ = writeln!(std::io::stderr(), "run_tests: {e}");
            return ExitCode::FAILURE;
        }
    };
    if bins.is_empty() {
        return ExitCode::SUCCESS;
    }

    let ncpu = std::thread::available_parallelism().map_or(4, |n| n.get());
    let workers = (ncpu / 3).clamp(2, 8).min(bins.len());
    let per_bin_threads = (ncpu / workers).clamp(2, 6).to_string();

    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let failures: Mutex<Vec<(String, String, String)>> = Mutex::new(Vec::new());

    let run_t0 = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                loop {
                    if failed.load(Ordering::Acquire) {
                        break;
                    }
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    let Some(tb) = bins.get(idx) else {
                        break;
                    };
                    let mut cmd = Command::new(&tb.exe);
                    cmd.args(["-q", "--test-threads", &per_bin_threads]);
                    match run_command_in_pgid(&mut cmd, &failed) {
                        Ok(RunOutcome::Exited { status, .. }) if status.success() => {}
                        Ok(RunOutcome::Exited { stdout, stderr, .. }) => {
                            failed.store(true, Ordering::Release);
                            let so = String::from_utf8_lossy(&stdout).into_owned();
                            let se = String::from_utf8_lossy(&stderr).into_owned();
                            if let Ok(mut g) = failures.lock() {
                                g.push((tb.name.clone(), tb.exe.clone(), format!("{so}{se}")));
                            }
                        }
                        Ok(RunOutcome::Aborted) => {
                            break;
                        }
                        Err(e) => {
                            failed.store(true, Ordering::Release);
                            if let Ok(mut g) = failures.lock() {
                                g.push((tb.name.clone(), tb.exe.clone(), format!("spawn error: {e}")));
                            }
                        }
                    }
                }
            });
        }
    });

    if let Ok(g) = failures.lock()
        && !g.is_empty()
    {
        for (name, exe, log) in g.iter() {
            let _ = writeln!(std::io::stderr(), "\n=== FAILED: {name} ({exe}) ===\n{log}");
        }
        return ExitCode::FAILURE;
    }

    let summary = format_summary(
        bins.len(),
        workers,
        &per_bin_threads,
        run_t0.elapsed().as_secs_f64(),
        t0.elapsed().as_secs_f64(),
    );
    let _ = writeln!(std::io::stderr(), "{summary}");
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summary_format_matches_pinned_contract() {
        let s = format_summary(12, 4, "6", 1.234, 4.567);
        assert_eq!(s, "  ok: 12 test binaries (4x parallel, --test-threads=6) in 1.23s (total 4.57s)");
    }

    #[cfg(unix)]
    mod unix {
        use super::*;
        use std::fs;
        use std::path::PathBuf;
        use std::sync::atomic::AtomicU64;

        static NEXT_TMP: AtomicU64 = AtomicU64::new(0);

        struct TempFile(PathBuf);

        impl TempFile {
            fn new(label: &str) -> Self {
                let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir()
                    .join(format!("rustmlx_run_tests_{label}_{}_{id}", std::process::id()));
                let _ = fs::remove_file(&path);
                Self(path)
            }
        }

        impl Drop for TempFile {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        fn pid_alive(pid: u32) -> bool {
            Command::new(kill_bin())
                .args(["-0", &pid.to_string()])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success())
        }

        fn parse_u32(text: &str, ctx: &str) -> u32 {
            match text.trim().parse::<u32>() {
                Ok(v) => v,
                Err(e) => panic!("{ctx}: failed to parse `{text}` as u32: {e}"),
            }
        }

        fn wait_for_file_pid(path: &PathBuf, timeout: Duration) -> u32 {
            let deadline = Instant::now() + timeout;
            loop {
                if let Ok(contents) = fs::read_to_string(path)
                    && contents.ends_with('\n')
                    && !contents.trim().is_empty()
                {
                    return parse_u32(&contents, "temp pid file");
                }
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for pid file `{}`",
                    path.display()
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }

        #[test]
        fn signal_pgid_rejects_zero_one_and_self_pid() {
            assert!(!signal_pgid(0, "0"));
            assert!(!signal_pgid(1, "0"));
            assert!(!signal_pgid(std::process::id(), "0"));
            assert!(!pgid_exists(0));
            assert!(!pgid_exists(1));
            assert!(!pgid_exists(std::process::id()));
        }

        #[test]
        fn child_runs_in_own_process_group() {
            let abort = AtomicBool::new(false);
            let mut cmd = Command::new("/bin/sh");
            cmd.args(["-c", "printf '%s %s\\n' \"$$\" \"$(ps -o pgid= -p $$)\""]);
            let outcome = match run_command_in_pgid(&mut cmd, &abort) {
                Ok(o) => o,
                Err(e) => panic!("run_command_in_pgid failed: {e}"),
            };
            let RunOutcome::Exited { status, stdout, .. } = outcome else {
                panic!("expected Exited outcome");
            };
            assert!(status.success(), "child failed: {status}");
            let out = String::from_utf8_lossy(&stdout);
            let mut parts = out.split_whitespace();
            let child_pid = match parts.next() {
                Some(p) => parse_u32(p, "child pid"),
                None => panic!("missing child pid in `{out}`"),
            };
            let child_pgid = match parts.next() {
                Some(p) => parse_u32(p, "child pgid"),
                None => panic!("missing child pgid in `{out}`"),
            };
            assert_eq!(child_pid, child_pgid, "child must be leader of its own process group");
            assert_ne!(child_pgid, std::process::id(), "child pgid must differ from runner pid");
        }

        #[test]
        fn completion_tears_down_orphaned_and_sigstopped_grandchild() {
            let abort = AtomicBool::new(false);
            let mut cmd = Command::new("/bin/sh");
            cmd.args([
                "-c",
                "sleep 30 & gc=$!; /bin/kill -s STOP \"$gc\"; printf '%s\\n' \"$gc\"; exit 0",
            ]);
            let outcome = match run_command_in_pgid(&mut cmd, &abort) {
                Ok(o) => o,
                Err(e) => panic!("run_command_in_pgid failed: {e}"),
            };
            let RunOutcome::Exited { status, stdout, .. } = outcome else {
                panic!("expected Exited outcome");
            };
            assert!(status.success(), "child failed: {status}");
            let gc_pid = parse_u32(&String::from_utf8_lossy(&stdout), "grandchild pid");
            assert!(!pid_alive(gc_pid), "SIGSTOP'd grandchild {gc_pid} survived completion teardown");
        }

        #[test]
        fn completion_escalates_sigkill_for_sigterm_ignoring_stopped_grandchild() {
            let ready = TempFile::new("sigterm_ign_ready");
            let abort = AtomicBool::new(false);
            let mut cmd = Command::new("/bin/sh");
            cmd.args([
                "-c",
                "/bin/sh -c 'trap \"\" TERM; printf \"%s\\n\" \"$$\" > \"$1\"; exec sleep 30' _ \"$1\" & \
                 gc=$!; \
                 while [ ! -s \"$1\" ]; do sleep 0.01; done; \
                 /bin/kill -s STOP \"$gc\"; \
                 printf '%s\\n' \"$gc\"; \
                 exit 0",
                "_",
                &ready.0.to_string_lossy(),
            ]);
            let outcome = match run_command_in_pgid(&mut cmd, &abort) {
                Ok(o) => o,
                Err(e) => panic!("run_command_in_pgid failed: {e}"),
            };
            let RunOutcome::Exited { status, stdout, .. } = outcome else {
                panic!("expected Exited outcome");
            };
            assert!(status.success(), "child failed: {status}");
            let gc_pid = parse_u32(&String::from_utf8_lossy(&stdout), "sigterm-ignoring grandchild pid");
            assert!(
                !pid_alive(gc_pid),
                "SIGTERM-ignoring SIGSTOP'd grandchild {gc_pid} survived SIGKILL escalation"
            );
        }

        #[test]
        fn fail_fast_abort_tears_down_child_and_stopped_grandchild() {
            let ready = TempFile::new("abort_ready");
            let stopped = TempFile::new("abort_stopped");
            let abort = AtomicBool::new(false);
            let mut cmd = Command::new("/bin/sh");
            cmd.args([
                "-c",
                "/bin/sh -c 'printf \"%s\\n\" \"$$\" > \"$1\"; exec sleep 30' _ \"$1\" & \
                 gc=$!; \
                 while [ ! -s \"$1\" ]; do sleep 0.01; done; \
                 /bin/kill -s STOP \"$gc\"; \
                 printf '%s\\n' \"$gc\" > \"$2\"; \
                 exec sleep 30",
                "_",
                &ready.0.to_string_lossy(),
                &stopped.0.to_string_lossy(),
            ]);

            let (outcome, gc_pid) = std::thread::scope(|s| {
                let trigger = s.spawn(|| {
                    let gc = wait_for_file_pid(&stopped.0, Duration::from_secs(5));
                    assert!(pid_alive(gc), "grandchild {gc} should be alive before abort");
                    abort.store(true, Ordering::Release);
                    gc
                });
                let res = run_command_in_pgid(&mut cmd, &abort);
                let gc = match trigger.join() {
                    Ok(pid) => pid,
                    Err(_) => panic!("abort trigger thread panicked"),
                };
                (res, gc)
            });

            let outcome = match outcome {
                Ok(o) => o,
                Err(e) => panic!("run_command_in_pgid failed: {e}"),
            };
            assert!(matches!(outcome, RunOutcome::Aborted), "expected Aborted outcome");
            assert!(!pid_alive(gc_pid), "grandchild {gc_pid} survived fail-fast abort");
        }

        #[test]
        fn drop_tears_down_live_child_and_stopped_grandchild() {
            let ready = TempFile::new("drop_ready");
            let mut cmd = Command::new("/bin/sh");
            cmd.args([
                "-c",
                "/bin/sh -c 'printf \"%s\\n\" \"$$\" > \"$1\"; exec sleep 30' _ \"$1\" & \
                 gc=$!; \
                 while [ ! -s \"$1\" ]; do sleep 0.01; done; \
                 /bin/kill -s STOP \"$gc\"; \
                 printf '%s\\n' \"$gc\"; \
                 exec sleep 30",
                "_",
                &ready.0.to_string_lossy(),
            ]);
            let mut pg_child = match ProcessGroupChild::spawn(&mut cmd) {
                Ok(c) => c,
                Err(e) => panic!("ProcessGroupChild::spawn failed: {e}"),
            };
            let child_pgid = pg_child.pgid();
            let Some(stdout) = pg_child.take_stdout() else {
                panic!("expected piped stdout");
            };
            let mut line = String::new();
            if let Err(e) = BufReader::new(stdout).read_line(&mut line) {
                panic!("failed reading grandchild pid from stdout: {e}");
            }
            let gc_pid = parse_u32(&line, "drop grandchild pid");
            assert!(pid_alive(child_pgid), "child {child_pgid} should be alive before drop");
            assert!(pid_alive(gc_pid), "grandchild {gc_pid} should be alive before drop");

            drop(pg_child);

            assert!(!pid_alive(child_pgid), "child {child_pgid} survived ProcessGroupChild::drop");
            assert!(!pid_alive(gc_pid), "grandchild {gc_pid} survived ProcessGroupChild::drop");
            assert!(!pgid_exists(child_pgid), "pgid {child_pgid} still exists after drop");
        }
    }
}
