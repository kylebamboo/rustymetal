#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `train-preflight` verification: pure `Facts`/`Need` verdict rules (exact integer thresholds,
//! wired-limit fallback, peer processes, `--cpu`, EPERM pin, override/preflight-only formats),
//! header-only `estimate_weight_bytes`, backward-aware `estimate_memory_for` (checkpointing,
//! DPO 2x, chunked logits, pool cap, weight multiplier), and `PeakMemTracer` over one DPO step.

#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use reference::rng::Rng;
use rustymetal::dpo::{DpoConfig, DpoTrainer, PreferenceBatch, PreferencePair};
use rustymetal::lora::{
    LOSS_CHUNK_ROWS, LoraAdapter, LoraConfig, TrainShape, TrainingMemorySpec,
    attn_vjp_scratch_bytes, checkpoint_boundary_bytes, estimate_memory, estimate_memory_for,
    layer_live_tape_bytes, single_side_exact_activation_bytes,
};
use rustymetal::nn::{Config, LlamaModel, TrainingCheckpointSchedule, Weights};
use rustymetal::preflight::{
    EPERM_NOTE, Facts, GpuProcess, Level, Need, PeakMemTrace, PeakMemTracer, assess, estimate_weight_bytes,
    multiplier_for, override_line, probe_cpu, render, render_preflight_only, run_with_facts, weight_multiplier,
};
use rustymetal::{Array, Device, Dtype, Error, alloc, json, safetensors};
use std::collections::HashMap;
use std::sync::Mutex;
use tmp_path::TmpPath;

static SERIAL: Mutex<()> = Mutex::new(());
const GIB: u64 = 1 << 30;
const RAM_96_GIB: u64 = 103_079_215_104;
const EPERM_EXPECTED: &str =
    "preflight: note: peer-process memory scan unavailable (EPERM); check other GPU processes manually (e.g. llama-server, ollama)";
const REDUCE_LINE: &str = "  reduce footprint: --low-mem (caps the idle Metal buffer pool at 256 MiB; does not shrink weights or activations), --checkpoint-every 1, --batch 1 --accum 8, lower --rank, shorter sequences\n";

fn need_bytes(base: u64, trainable: u64, activation: u64, pool: u64) -> Need {
    Need { base_weight_bytes: base, trainable_state_bytes: trainable, activation_bytes: activation, pool_bytes: pool }
}

fn need(total_gib: u64) -> Need {
    need_bytes(total_gib * GIB, 0, 0, 0)
}

fn facts_of(rec_gib: u64, wired_mb: Option<u64>, ram_gib: Option<u64>, recl_gib: Option<u64>) -> Facts {
    Facts {
        gpu: "Test GPU".to_string(),
        recommended_working_set: rec_gib * GIB,
        physical_memory: ram_gib.map(|g| g * GIB),
        wired_limit_mb: wired_mb,
        wired_limit_bytes: wired_mb.filter(|&mb| mb > 0).map(|mb| mb << 20),
        reclaimable_bytes: recl_gib.map(|g| g * GIB),
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    }
}

/// A 96 GiB Apple silicon host with the default 64 GiB working set and no `iogpu` sysctl override.
fn mac96() -> Facts {
    Facts {
        gpu: "Apple M3 Ultra".to_string(),
        recommended_working_set: 64 * GIB,
        physical_memory: Some(RAM_96_GIB),
        wired_limit_mb: None,
        wired_limit_bytes: None,
        reclaimable_bytes: None,
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    }
}

fn cpu_facts(ram_gib: u64) -> Facts {
    Facts {
        gpu: "cpu".to_string(),
        recommended_working_set: 0,
        physical_memory: Some(ram_gib * GIB),
        wired_limit_mb: None,
        wired_limit_bytes: None,
        reclaimable_bytes: None,
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: true,
    }
}

#[test]
fn effective_wired_limit_prefers_positive_sysctl_and_falls_back_to_recommended() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(mac96().effective_wired_limit(), Some(64 * GIB));
    let zero = Facts { wired_limit_mb: Some(0), ..mac96() };
    assert_eq!(zero.effective_wired_limit(), Some(64 * GIB), "wired_limit_mb == 0 is the kernel default");
    let raised = Facts { wired_limit_mb: Some(86016), wired_limit_bytes: Some(84 * GIB), ..mac96() };
    assert_eq!(raised.effective_wired_limit(), Some(84 * GIB));
    // wired_limit_bytes absent: derived from wired_limit_mb << 20
    let derived = Facts { wired_limit_mb: Some(86016), wired_limit_bytes: None, ..mac96() };
    assert_eq!(derived.effective_wired_limit(), Some(86016 << 20));
    assert_eq!(Facts { cpu: true, wired_limit_mb: Some(86016), ..mac96() }.effective_wired_limit(), None);
    assert_eq!(Facts::default().effective_wired_limit(), None);
    // Effective wired limit + gpu_rss_bytes
    let procs = Facts {
        gpu_processes: vec![
            GpuProcess { pid: 1, name: "a".into(), rss_bytes: 2 * GIB },
            GpuProcess { pid: 2, name: "b".into(), rss_bytes: 3 * GIB },
        ],
        ..mac96()
    };
    assert_eq!(procs.gpu_rss_bytes(), 5 * GIB);
}

#[test]
fn refuse_over_wired_limit_renders_exact_96gib_mac_block_and_override_line() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let r = assess(&need(66), &mac96());
    assert_eq!(r.level, Level::Refuse);
    assert_eq!(r.reasons, vec!["peak 66.0 GiB exceeds the effective Metal wired limit 64.0 GiB"]);
    let expected = concat!(
        "preflight: estimated peak 66.0 GiB = weights 66.0 + trainable/AdamW 0.0 + activations/logits 0.0 + pool 0.0 GiB\n",
        "  limits: recommendedMaxWorkingSetSize 64.0 GiB; iogpu.wired_limit_mb unset (effective 64.0 GiB); RAM 96.0 GiB; vm_stat reclaimable unknown\n",
        "preflight: REFUSED: peak 66.0 GiB exceeds the effective Metal wired limit 64.0 GiB\n",
        "  fix: raise the wired limit to 84 GiB, leaving 12 GiB for macOS: sudo sysctl iogpu.wired_limit_mb=86016\n",
        "  reduce footprint: --low-mem (caps the idle Metal buffer pool at 256 MiB; does not shrink weights or activations), --checkpoint-every 1, --batch 1 --accum 8, lower --rank, shorter sequences\n",
        "  override: pass --skip-preflight to continue anyway\n",
    );
    assert_eq!(render(&r), expected);
    assert!(render(&r).contains("sudo sysctl iogpu.wired_limit_mb=86016"));
    assert!(render(&r).contains("--low-mem"));
    let ov = override_line(&r);
    assert!(ov.starts_with("preflight: --skip-preflight overrides refusal (peak 66.0 GiB > limit 64.0 GiB); continuing\n"));
    assert!(ov.contains("sudo sysctl iogpu.wired_limit_mb=86016"));
    assert!(ov.contains("--low-mem"));
    assert!(!ov.contains(EPERM_NOTE));
}

#[test]
fn raised_84gib_wired_limit_resolves_refusal_and_warns_above_eighty_percent() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let raised = Facts { wired_limit_mb: Some(86016), wired_limit_bytes: Some(84 * GIB), ..mac96() };
    // 52 GiB (26B-A4B) fits comfortably under 84 GiB wired / 64 GiB rec WS -> Pass, silent.
    let pass = assess(&need(52), &raised);
    assert_eq!(pass.level, Level::Pass, "{pass:?}");
    assert_eq!(render(&pass), "");
    // 57 GiB is under 0.90 * 64 = 57.6 GiB -> still Pass.
    assert_eq!(assess(&need(57), &raised).level, Level::Pass);
    // 60 GiB (Muse-Glimmer-30B) > 0.90 * 64 = 57.6 -> Warn (90% recommendedMaxWorkingSetSize).
    let w60 = assess(&need(60), &raised);
    assert_eq!(w60.level, Level::Warn);
    assert_eq!(w60.reasons, vec!["peak 60.0 GiB is above 90% of recommendedMaxWorkingSetSize 64.0 GiB"]);
    let warn_text = render(&w60);
    assert!(warn_text.contains("preflight: WARNING: peak 60.0 GiB is above 90% of recommendedMaxWorkingSetSize 64.0 GiB; continuing\n"));
    assert!(warn_text.contains(REDUCE_LINE));
    assert!(!warn_text.contains("override:") && !warn_text.contains("sysctl iogpu.wired_limit_mb=86016"));
    // 66 GiB is above rec WS but inside 84 GiB wired -> Warn (not Refuse), no sysctl fix line needed.
    let w66 = assess(&need(66), &raised);
    assert_eq!(w66.level, Level::Warn);
    assert!(!render(&w66).contains("fix:"));
}

#[test]
fn wired_limit_zero_uses_recommended_limits_line_and_verdicts() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let zero = Facts { wired_limit_mb: Some(0), wired_limit_bytes: None, ..mac96() };
    let r = assess(&need(66), &zero);
    assert_eq!(r.level, Level::Refuse);
    assert_eq!(r.reasons, vec!["peak 66.0 GiB exceeds the effective Metal wired limit 64.0 GiB"]);
    let text = render(&r);
    assert!(text.contains("  limits: recommendedMaxWorkingSetSize 64.0 GiB; iogpu.wired_limit_mb 0 (kernel default) (effective 64.0 GiB); RAM 96.0 GiB; vm_stat reclaimable unknown\n"), "{text}");
    let p = assess(&need(20), &zero);
    assert_eq!(p.level, Level::Pass);
    assert_eq!(render(&p), "");
}

#[test]
fn warn_render_block_is_exact_with_four_term_header() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let f = Facts { reclaimable_bytes: None, ..mac96() };
    // total = 52 + 1 + 2 + 0.5 = 55.5 GiB > 0.80 * 64 = 51.2, <= 0.90 * 64 = 57.6
    let nd = need_bytes(52 * GIB, GIB, 2 * GIB, 512 << 20);
    assert_eq!(nd.total(), (55 * GIB) + (GIB / 2));
    let r = assess(&nd, &f);
    assert_eq!(r.level, Level::Warn);
    assert_eq!(r.reasons, vec!["peak 55.5 GiB is above 80% of the effective wired limit 64.0 GiB"]);
    let expected = concat!(
        "preflight: estimated peak 55.5 GiB = weights 52.0 + trainable/AdamW 1.0 + activations/logits 2.0 + pool 0.5 GiB\n",
        "  limits: recommendedMaxWorkingSetSize 64.0 GiB; iogpu.wired_limit_mb unset (effective 64.0 GiB); RAM 96.0 GiB; vm_stat reclaimable unknown\n",
        "preflight: WARNING: peak 55.5 GiB is above 80% of the effective wired limit 64.0 GiB; continuing\n",
        "  reduce footprint: --low-mem (caps the idle Metal buffer pool at 256 MiB; does not shrink weights or activations), --checkpoint-every 1, --batch 1 --accum 8, lower --rank, shorter sequences\n",
    );
    assert_eq!(render(&r), expected);
    assert!(!render(&r).contains("override:"));
    // preflight-only PASS prints header + limits + PASS line.
    let pass = assess(&need(20), &f);
    let po = render_preflight_only(&pass);
    assert_eq!(
        po,
        concat!(
            "preflight: estimated peak 20.0 GiB = weights 20.0 + trainable/AdamW 0.0 + activations/logits 0.0 + pool 0.0 GiB\n",
            "  limits: recommendedMaxWorkingSetSize 64.0 GiB; iogpu.wired_limit_mb unset (effective 64.0 GiB); RAM 96.0 GiB; vm_stat reclaimable unknown\n",
            "preflight: PASS: peak 20.0 GiB fits within the checked limits\n",
        )
    );
}

#[test]
fn threshold_boundaries_are_strict_and_exact_in_integer_arithmetic() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 90% recommendedMaxWorkingSetSize (wired much larger so 80%-wired does not mask it)
    let rec = facts_of(100, Some(1000 * 1024), Some(2000), None);
    assert_eq!(assess(&need(90), &rec).level, Level::Pass);
    let over90 = assess(&need_bytes(90 * GIB + 1, 0, 0, 0), &rec);
    assert_eq!(over90.level, Level::Warn);
    assert!(over90.reasons.iter().any(|s| s.contains("above 90% of recommendedMaxWorkingSetSize 100.0 GiB")));
    // 80% effective wired limit
    let wired = facts_of(0, Some(100 * 1024), Some(1000), None);
    assert_eq!(assess(&need(80), &wired).level, Level::Pass);
    let over80 = assess(&need_bytes(80 * GIB + 1, 0, 0, 0), &wired);
    assert_eq!(over80.level, Level::Warn);
    assert_eq!(over80.reasons, vec!["peak 80.0 GiB is above 80% of the effective wired limit 100.0 GiB"]);
    // 90% reclaimable
    let recl = facts_of(0, Some(1000 * 1024), Some(1000), Some(100));
    assert_eq!(assess(&need(90), &recl).level, Level::Pass);
    let over_recl = assess(&need_bytes(90 * GIB + 1, 0, 0, 0), &recl);
    assert_eq!(over_recl.level, Level::Warn);
    assert_eq!(over_recl.reasons, vec!["peak 90.0 GiB is above 90% of reclaimable memory 100.0 GiB"]);
    // 85% physical RAM
    let ram = facts_of(0, Some(1000 * 1024), Some(100), None);
    assert_eq!(assess(&need(85), &ram).level, Level::Pass);
    let over_ram = assess(&need_bytes(85 * GIB + 1, 0, 0, 0), &ram);
    assert_eq!(over_ram.level, Level::Warn);
    assert_eq!(over_ram.reasons, vec!["peak 85.0 GiB is above 85% of physical RAM 100.0 GiB"]);
    // Refuse boundaries: need == limit does not refuse; need == limit + 1 does.
    assert_eq!(assess(&need(100), &wired).level, Level::Warn);
    let r_wired = assess(&need_bytes(100 * GIB + 1, 0, 0, 0), &wired);
    assert_eq!(r_wired.level, Level::Refuse);
    assert_eq!(r_wired.reasons, vec!["peak 100.0 GiB exceeds the effective Metal wired limit 100.0 GiB"]);
    let big_wired_ram = facts_of(0, Some(10_000 * 1024), Some(100), None);
    assert_eq!(assess(&need(100), &big_wired_ram).level, Level::Warn);
    let r_ram = assess(&need_bytes(100 * GIB + 1, 0, 0, 0), &big_wired_ram);
    assert_eq!(r_ram.level, Level::Refuse);
    assert_eq!(r_ram.reasons, vec!["peak 100.0 GiB exceeds physical RAM 100.0 GiB"]);
}

#[test]
fn all_probes_missing_passes_fail_open() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pass = assess(&need(50), &Facts::default());
    assert_eq!(pass.level, Level::Pass);
    assert_eq!(render(&pass), "");
    assert!(render_preflight_only(&pass).contains("preflight: PASS: peak 50.0 GiB"));
    // A small reclaimable reading is the only warning source when limits are unknown.
    let tight = Facts { reclaimable_bytes: Some(10 * GIB), recommended_working_set: 0, ..Facts::default() };
    let w = assess(&need(20), &tight);
    assert_eq!(w.level, Level::Warn);
    assert_eq!(w.reasons, vec!["peak 20.0 GiB is above 90% of reclaimable memory 10.0 GiB"]);
    assert_eq!(assess(&need(9), &tight).level, Level::Pass);
}

#[test]
fn peer_hog_llama_server_warns_with_sorted_process_line() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // One single warning source: need + RSS > wired (80% wired = 51.2 GiB >= 50 GiB, RAM huge).
    let f = Facts {
        gpu_processes: vec![
            GpuProcess { pid: 999, name: "ollama".into(), rss_bytes: 9 * GIB },
            GpuProcess { pid: 4123, name: "llama-server".into(), rss_bytes: 5_476_083_302 },
        ],
        ..facts_of(0, Some(64 * 1024), Some(200), None)
    };
    assert_eq!(f.gpu_rss_bytes(), 15_139_759_718);
    let r = assess(&need(50), &f);
    assert_eq!(r.level, Level::Warn);
    assert_eq!(
        r.reasons,
        vec!["peak 50.0 GiB plus other GPU processes 14.1 GiB exceeds the effective wired limit 64.0 GiB"]
    );
    let line = "  also: quit GPU-heavy processes (llama-server 5.1 GiB, pid 4123, ollama 9.0 GiB, pid 999)\n";
    assert!(render(&r).contains(line), "{}", render(&r));
    assert_eq!(r.guidance.matches("  also:").count(), 1);
    assert!(r.guidance.find("llama-server").unwrap() < r.guidance.find("ollama").unwrap());
    // Zero-RSS peer entries are not listed as hogs.
    let quiet = Facts {
        gpu_processes: vec![GpuProcess { pid: 7, name: "ollama".into(), rss_bytes: 0 }],
        ..facts_of(0, Some(64 * 1024), Some(200), None)
    };
    assert_eq!(assess(&need(45), &quiet).level, Level::Pass);
    assert!(!assess(&need(45), &quiet).guidance.contains("also:"));
}

#[test]
fn low_mem_pool_cap_reduces_need_and_flips_warn_to_pass() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let raised = Facts { wired_limit_mb: Some(86016), wired_limit_bytes: Some(84 * GIB), ..mac96() };
    let pool_default = need_bytes(55 * GIB, 0, 0, 4 * GIB);
    let pool_low_mem = need_bytes(55 * GIB, 0, 0, 256 << 20);
    assert_eq!(pool_default.total(), 59 * GIB);
    assert_eq!(pool_low_mem.total(), 55 * GIB + (256 << 20));
    assert_eq!(assess(&pool_default, &raised).level, Level::Warn); // 59 > 0.90 * 64 = 57.6
    assert_eq!(assess(&pool_low_mem, &raised).level, Level::Pass); // 55.25 <= 57.6
    assert!(render(&assess(&pool_default, &raised)).contains("pool 4.0 GiB"));
    assert!(render(&assess(&pool_default, &raised)).contains("preflight: WARNING:"));
    // Saturating total.
    assert_eq!(Need { base_weight_bytes: u64::MAX, trainable_state_bytes: 1, activation_bytes: 1, pool_bytes: 1 }.total(), u64::MAX);
}

#[test]
fn cpu_mode_skips_metal_wired_checks_and_checks_host_limits() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let f = cpu_facts(16);
    assert_eq!(f.effective_wired_limit(), None);
    let pass = assess(&need(8), &f);
    assert_eq!(pass.level, Level::Pass);
    assert_eq!(render(&pass), "");
    let warn = assess(&need(14), &f);
    assert_eq!(warn.level, Level::Warn);
    assert_eq!(warn.reasons, vec!["peak 14.0 GiB is above 85% of physical RAM 16.0 GiB"]);
    let warn_text = render(&warn);
    assert!(warn_text.contains("  limits: cpu mode (Metal wired checks skipped); RAM 16.0 GiB; vm_stat reclaimable unknown\n"), "{warn_text}");
    assert!(!warn_text.contains("recommendedMaxWorkingSetSize") && !warn_text.contains("fix:"));
    assert!(warn_text.contains(REDUCE_LINE));
    let refuse = assess(&need(20), &f);
    assert_eq!(refuse.level, Level::Refuse);
    assert_eq!(refuse.reasons, vec!["peak 20.0 GiB exceeds physical RAM 16.0 GiB"]);
    let refuse_text = render(&refuse);
    assert!(refuse_text.contains("preflight: REFUSED: peak 20.0 GiB exceeds physical RAM 16.0 GiB\n"));
    assert!(!refuse_text.contains("exceeds the effective Metal wired limit") && !refuse_text.contains("fix:"));
    assert!(refuse_text.contains("  override: pass --skip-preflight to continue anyway\n"));
    // probe_cpu() never reports a Metal wired limit.
    let live = probe_cpu();
    assert!(live.cpu && live.wired_limit_mb.is_none() && live.wired_limit_bytes.is_none());
    assert!(live.gpu_processes.is_empty() && !live.peer_scan_restricted && live.effective_wired_limit().is_none());
    assert_eq!(live.gpu, "cpu");
}

#[test]
fn refuse_over_physical_ram_states_cannot_fit_at_max_safe_wired_limit() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 16 GiB RAM + 20 GiB need: cannot fit even at the 14 GiB safe wired limit.
    let f = facts_of(32, Some(32 * 1024), Some(16), None);
    let r = assess(&need(20), &f);
    assert_eq!(r.level, Level::Refuse);
    assert_eq!(r.reasons, vec!["peak 20.0 GiB exceeds physical RAM 16.0 GiB"]);
    let fix = "  fix: peak 20.0 GiB cannot fit even at the maximum safe wired limit (14 GiB, iogpu.wired_limit_mb=14336)\n";
    let text = render(&r);
    assert!(text.contains(fix), "{text}");
    assert!(!text.contains("raise the wired limit") && !text.contains("sudo sysctl"));
    assert!(text.contains(REDUCE_LINE) && text.contains("  override: pass --skip-preflight to continue anyway\n"));
}

#[test]
fn restricted_peer_scan_emits_exact_eperm_note_on_warn_refuse_and_preflight_only_not_on_pass() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(EPERM_NOTE, EPERM_EXPECTED);
    let restricted = Facts { peer_scan_restricted: true, ..mac96() };
    // Pass: render is byte-empty (silent even when the scan was refused).
    let pass = assess(&need(20), &restricted);
    assert_eq!(pass.level, Level::Pass);
    assert_eq!(render(&pass), "");
    // Warn: note is the final line of the block.
    let warn = assess(&need(55), &restricted);
    assert_eq!(warn.level, Level::Warn);
    let warn_text = render(&warn);
    assert!(warn_text.ends_with(&format!("{EPERM_EXPECTED}\n")), "{warn_text}");
    assert_eq!(warn_text.matches("preflight: note:").count(), 1);
    // Refuse: note follows the override line.
    let refuse = assess(&need(66), &restricted);
    assert_eq!(refuse.level, Level::Refuse);
    let refuse_text = render(&refuse);
    assert!(refuse_text.ends_with(&format!("{EPERM_EXPECTED}\n")), "{refuse_text}");
    assert!(refuse_text.find("override:").unwrap() < refuse_text.find("preflight: note:").unwrap());
    // --preflight-only always prints the note (Pass and Warn).
    assert!(render_preflight_only(&pass).ends_with(&format!("{EPERM_EXPECTED}\n")));
    assert!(render_preflight_only(&warn).ends_with(&format!("{EPERM_EXPECTED}\n")));
    // --skip-preflight override line carries the note too; without EPERM it is absent.
    assert!(override_line(&refuse).ends_with(&format!("{EPERM_EXPECTED}\n")));
    assert!(!render(&assess(&need(55), &mac96())).contains("EPERM"));
    assert!(!override_line(&assess(&need(66), &mac96())).contains("EPERM"));
}

#[test]
fn run_with_facts_contract_for_pass_warn_refuse_skip_and_preflight_only() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let pass_need = need(20);
    let warn_need = need(55);
    let refuse_need = need(66);
    let f = mac96();
    assert!(run_with_facts(&pass_need, &f, false, false).is_ok());
    assert!(run_with_facts(&warn_need, &f, false, false).is_ok());
    let err = run_with_facts(&refuse_need, &f, false, false).unwrap_err();
    match &err {
        Error::Unsupported(msg) => {
            assert_eq!(msg, "preflight: REFUSED: peak 66.0 GiB exceeds the effective Metal wired limit 64.0 GiB");
        }
        other => panic!("expected Error::Unsupported, got {other:?}"),
    }
    assert!(run_with_facts(&refuse_need, &f, true, false).is_ok(), "--skip-preflight overrides refusal");
    // --preflight-only: 0 on Pass/Warn, Refuse error unless --skip-preflight.
    assert!(run_with_facts(&pass_need, &f, false, true).is_ok());
    assert!(run_with_facts(&warn_need, &f, false, true).is_ok());
    assert!(matches!(run_with_facts(&refuse_need, &f, false, true), Err(Error::Unsupported(_))));
    assert!(run_with_facts(&refuse_need, &f, true, true).is_ok());
    // Restricted Warn stays non-fatal.
    let restricted = Facts { peer_scan_restricted: true, ..mac96() };
    assert!(run_with_facts(&warn_need, &restricted, false, false).is_ok());
}

#[test]
fn weight_multiplier_rules_for_no_mmap_and_page_size() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // Valid VM page sizes: 4 KiB (Linux x86_64/aarch64), 16 KiB (Apple silicon), 64 KiB (Grace Linux).
    assert_eq!(multiplier_for(true, Some(4096)), 1);
    assert_eq!(multiplier_for(true, Some(16384)), 1);
    assert_eq!(multiplier_for(true, Some(65536)), 1);
    // Unknown or unsupported page sizes, and `--no-mmap`, retain the 2x fallback multiplier.
    assert_eq!(multiplier_for(true, None), 2);
    assert_eq!(multiplier_for(true, Some(0)), 2);
    assert_eq!(multiplier_for(true, Some(3000)), 2);
    assert_eq!(multiplier_for(false, Some(4096)), 2);
    assert_eq!(multiplier_for(false, Some(16384)), 2);
    assert_eq!(multiplier_for(false, Some(65536)), 2);
    assert_eq!(multiplier_for(false, None), 2);
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let before = rustymetal::map_weight_files();
    rustymetal::set_map_weight_files(false);
    assert_eq!(weight_multiplier(), 2, "--no-mmap doubles the resident weight estimate");
    rustymetal::set_map_weight_files(true);
    let on_host = weight_multiplier();
    assert_eq!(on_host, 1, "supported host page size must report 1x weight multiplier");
    rustymetal::set_map_weight_files(before);
}

fn tiny_model(layers: usize, dev: Device) -> LlamaModel {
    let (v, d, inter) = (64usize, 32usize, 64usize);
    let cfg_json = format!(
        r#"{{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":{layers},"num_attention_heads":2,"num_key_value_heads":2,"head_dim":16,"intermediate_size":{inter},"vocab_size":{v},"rms_norm_eps":1e-6,"tie_word_embeddings":false,"rope_theta":10000.0}}"#
    );
    let cfg = Config::from_json(&json::parse(&cfg_json).unwrap()).unwrap();
    let mut r = Rng::new(7);
    let mut arrays = HashMap::new();
    let mut put = |name: String, shape: &[usize], scale: f32, center: f32| {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|_| center + r.uniform(-scale, scale)).collect();
        arrays.insert(name, Array::from_slice(&vals, shape, dev).unwrap().astype(Dtype::BF16));
    };
    put("model.embed_tokens.weight".into(), &[v, d], 0.3, 0.0);
    for i in 0..layers {
        let p = format!("model.layers.{i}");
        for n in ["q_proj", "k_proj", "v_proj", "o_proj"] {
            put(format!("{p}.self_attn.{n}.weight"), &[d, d], 0.2, 0.0);
        }
        put(format!("{p}.self_attn.q_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.self_attn.k_norm.weight"), &[16], 0.1, 1.0);
        put(format!("{p}.input_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.post_attention_layernorm.weight"), &[d], 0.1, 1.0);
        put(format!("{p}.mlp.gate_proj.weight"), &[inter, d], 0.2, 0.0);
        put(format!("{p}.mlp.up_proj.weight"), &[inter, d], 0.2, 0.0);
        put(format!("{p}.mlp.down_proj.weight"), &[d, inter], 0.2, 0.0);
    }
    put("model.norm.weight".into(), &[d], 0.1, 1.0);
    put("lm_head.weight".into(), &[v, d], 0.3, 0.0);
    LlamaModel::from_weights(cfg, &Weights::from_arrays(arrays), dev).unwrap()
}

#[test]
fn estimate_memory_for_activation_checkpoint_logits_and_adamw_terms() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let m = tiny_model(3, Device::Cpu);
    let cfg = LoraConfig::all_linear();
    // Proven-Exact 3-layer BF16 Qwen3 (act_dt=2, batch=2, seq=8 -> tokens=16, hidden=32,
    // intermediate=64, 2 Q heads, 2 KV heads, head_dim=16):
    //   layer_live_tape_bytes = 16*2*(32*8 + 32*4 + 32*4) + 16*2*(64*6 + 32*4) = 32_768
    //   checkpoint_boundary_bytes = 2 * 2 * 8 * 32 * 4 = 4_096 (F32 carry)
    //   attn_vjp_scratch_bytes (1 tile of 8x8 <= 256 rows) = 3_072 + 128 + 2_048 + 4_096 + 4_096 + 3_072 = 16_512
    let shape = TrainShape { seq_len: 8, batch: 2, is_dpo: false };
    let spec = TrainingMemorySpec::from_model(&m).unwrap();
    let per_layer = layer_live_tape_bytes(&spec.layers[0], spec.hidden_size, 2, 8, 2);
    let boundary = checkpoint_boundary_bytes(spec.hidden_size, 2, 8, 2);
    let vjp_scratch = attn_vjp_scratch_bytes(&spec.layers[0], 2, 8, 2);
    assert_eq!(per_layer, 32_768);
    assert_eq!(boundary, 4_096);
    assert_eq!(vjp_scratch, 16_512);
    let est0 = estimate_memory_for(&m, &cfg, 0, shape).unwrap();
    let est1 = estimate_memory_for(&m, &cfg, 1, shape).unwrap();
    let est2 = estimate_memory_for(&m, &cfg, 2, shape).unwrap();
    let est3 = estimate_memory_for(&m, &cfg, 3, shape).unwrap();
    let est4 = estimate_memory_for(&m, &cfg, 4, shape).unwrap();
    assert_eq!(est0.activation_bytes, 3 * per_layer + vjp_scratch);
    assert_eq!(est0.activation_bytes, 114_816);
    assert_eq!(
        est0.activation_bytes,
        single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Interval(0), 2, 8)
    );
    assert_eq!(est1.activation_bytes, 3 * boundary + per_layer + vjp_scratch);
    assert_eq!(est1.activation_bytes, 61_568);
    assert_eq!(
        est1.activation_bytes,
        single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Interval(1), 2, 8)
    );
    assert_eq!(est2.activation_bytes, 2 * boundary + 2 * per_layer + vjp_scratch);
    assert_eq!(est2.activation_bytes, 90_240);
    assert_eq!(
        est2.activation_bytes,
        single_side_exact_activation_bytes(&spec, &TrainingCheckpointSchedule::Interval(2), 2, 8)
    );
    assert!(est1.activation_bytes < est2.activation_bytes && est2.activation_bytes < est0.activation_bytes);
    assert_eq!(est3.activation_bytes, boundary + 3 * per_layer + vjp_scratch);
    assert_eq!(est3.activation_bytes, 118_912);
    assert_eq!(
        est4.activation_bytes, est3.activation_bytes,
        "Interval(4) on 3 layers wraps all 3 layers in 1 checkpoint chunk (1 boundary + 3 live layers)"
    );
    assert_eq!(est4.activation_bytes, est0.activation_bytes + boundary);
    let dpo0 = estimate_memory_for(&m, &cfg, 0, TrainShape { is_dpo: true, ..shape }).unwrap();
    assert_eq!(
        dpo0.activation_bytes,
        2 * est0.activation_bytes,
        "uncheckpointed DPO holds chosen+rejected graphs live jointly"
    );
    let dpo1 = estimate_memory_for(&m, &cfg, 1, TrainShape { is_dpo: true, ..shape }).unwrap();
    let n = est0.total_trainable_elements as u64;
    assert_eq!(
        dpo1.activation_bytes,
        est1.activation_bytes + 4 * n,
        "checkpointed proven-Exact DPO runs sequential backward (1 side + retained first-side F32 grads)"
    );
    assert!(dpo1.activation_bytes < 2 * est1.activation_bytes);
    // Chunked logits: 5 * LOSS_CHUNK_ROWS * vocab * 4; single-chunk 128k vocab = 128 MiB x 5.
    assert_eq!(LOSS_CHUNK_ROWS, 128);
    assert_eq!(128 * 262_144 * 4, 128 << 20);
    assert_eq!(5 * 128 * 262_144 * 4, 5 * (128 << 20));
    assert_eq!(est0.logit_bytes, 128 * 64 * 20);
    assert_eq!(est0.logit_bytes, 163_840);
    // AdamW state: 20 * trainable params (12 f32 master/m/v + 8 f32 grad/accum).
    assert_eq!(est0.master_and_optim_bytes, 12 * n);
    assert_eq!(est0.grad_and_accum_bytes, 8 * n);
    assert_eq!(est0.master_and_optim_bytes + est0.grad_and_accum_bytes, 20 * n);
    // Pool, multiplier, resident weights and total.
    assert_eq!(est0.pool_bytes, alloc::max_cached_bytes() as u64);
    assert_eq!(est0.weight_multiplier, weight_multiplier());
    assert_eq!(est0.resident_base_weight_bytes, est0.base_weight_bytes * est0.weight_multiplier);
    assert_eq!(
        est0.total_peak_bytes(),
        est0.resident_base_weight_bytes
            + est0.master_and_optim_bytes
            + est0.grad_and_accum_bytes
            + est0.activation_bytes
            + est0.logit_bytes
            + est0.pool_bytes
    );
    // estimate_memory delegates with TrainShape::default() (seq 4096, batch 1, LoRA).
    let def = estimate_memory_for(&m, &cfg, 0, TrainShape::default()).unwrap();
    assert_eq!(estimate_memory(&m, &cfg, 0).unwrap(), def);
    // --low-mem caps the pool at 256 MiB and --no-mmap doubles resident weights.
    let before_pool = alloc::max_cached_bytes();
    let before_map = rustymetal::map_weight_files();
    alloc::set_max_cached_bytes(256 << 20);
    rustymetal::set_map_weight_files(false);
    let low = estimate_memory_for(&m, &cfg, 1, shape).unwrap();
    assert_eq!(low.pool_bytes, 256 << 20);
    assert_eq!(low.weight_multiplier, 2);
    assert_eq!(low.resident_base_weight_bytes, low.base_weight_bytes * 2);
    assert_eq!(low.total_peak_bytes(), est1.total_peak_bytes() - est1.pool_bytes + (256 << 20) + est1.resident_base_weight_bytes);
    alloc::set_max_cached_bytes(before_pool);
    rustymetal::set_map_weight_files(before_map);
}

#[test]
fn estimate_weight_bytes_reads_safetensors_headers_index_gguf_and_fallbacks() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let root = TmpPath::dir("preflight-weight-bytes", "root");
    let a = Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu).unwrap(); // 16 bytes
    let b = Array::from_slice(&[2.0f32; 8], &[8], Device::Cpu).unwrap(); // 32 bytes
    let z = Array::from_slice(&[3.0f32; 2], &[2], Device::Cpu).unwrap(); // 8 bytes

    // Plain directory: sorted *.safetensors shards, header data spans summed.
    let plain = root.join("plain");
    std::fs::create_dir_all(&plain).unwrap();
    safetensors::save(plain.join("model-00001.safetensors"), &[("a", &a)], &[]).unwrap();
    safetensors::save(plain.join("model-00002.safetensors"), &[("b", &b)], &[]).unwrap();
    assert_eq!(estimate_weight_bytes(&plain).unwrap(), 48);
    // Single safetensors file: its header spans.
    assert_eq!(estimate_weight_bytes(&plain.join("model-00001.safetensors")).unwrap(), 16);

    // Indexed directory: only shards named in weight_map count (extra file ignored, duplicates once).
    let indexed = root.join("indexed");
    std::fs::create_dir_all(&indexed).unwrap();
    safetensors::save(indexed.join("s1.safetensors"), &[("a", &a)], &[]).unwrap();
    safetensors::save(indexed.join("s2.safetensors"), &[("b", &b)], &[]).unwrap();
    safetensors::save(indexed.join("extra.safetensors"), &[("z", &z)], &[]).unwrap();
    std::fs::write(
        indexed.join("model.safetensors.index.json"),
        r#"{"metadata":{},"weight_map":{"a":"s1.safetensors","a2":"s1.safetensors","b":"s2.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(estimate_weight_bytes(&indexed).unwrap(), 48);

    // Invalid header (zero header length): falls back to the file size.
    let bad_dir = root.join("bad");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(bad_dir.join("model.safetensors"), vec![0u8; 100]).unwrap();
    assert_eq!(estimate_weight_bytes(&bad_dir).unwrap(), 100);
    assert_eq!(estimate_weight_bytes(&bad_dir.join("model.safetensors")).unwrap(), 100);

    // Directory without safetensors shards: Err naming the directory.
    let empty = TmpPath::dir("preflight-weight-empty", "model");
    match estimate_weight_bytes(&empty).unwrap_err() {
        Error::Io(msg) => {
            assert!(msg.starts_with(&empty.display().to_string()), "{msg}");
            assert!(msg.contains("no safetensors shards found"), "{msg}");
        }
        other => panic!("expected Io error, got {other:?}"),
    }

    // Single GGUF: file size.
    let one = root.join("tiny.gguf");
    std::fs::write(&one, vec![0u8; 100]).unwrap();
    assert_eq!(estimate_weight_bytes(&one).unwrap(), 100);

    // Split GGUF: the first shard sums every `-0000i-of-0000N.gguf` sibling.
    let split = root.join("split");
    std::fs::create_dir_all(&split).unwrap();
    std::fs::write(split.join("m-00001-of-00003.gguf"), vec![0u8; 10]).unwrap();
    std::fs::write(split.join("m-00002-of-00003.gguf"), vec![0u8; 20]).unwrap();
    std::fs::write(split.join("m-00003-of-00003.gguf"), vec![0u8; 30]).unwrap();
    assert_eq!(estimate_weight_bytes(&split.join("m-00001-of-00003.gguf")).unwrap(), 60);

    // Missing path: Err naming the path.
    let missing = root.join("nope.gguf");
    match estimate_weight_bytes(&missing).unwrap_err() {
        Error::Io(msg) => assert!(msg.starts_with(&missing.display().to_string()), "{msg}"),
        other => panic!("expected Io error, got {other:?}"),
    }
}

#[test]
fn peak_mem_trace_summary_line_is_exact() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let t = PeakMemTrace { peak_metal_alloc_bytes: 12 * GIB, peak_wired_bytes: 20 * GIB, min_avail_bytes: 38 * GIB, samples: 7 };
    assert_eq!(
        t.summary_line(),
        "preflight: peak-mem trace: peak metal alloc 12.0 GiB, peak wired 20.0 GiB, min reclaimable 38.0 GiB, 7 samples"
    );
}

#[test]
fn peak_mem_tracer_samples_over_one_dpo_step() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = tiny_model(2, Device::Gpu);
    LoraAdapter::new(&m, LoraConfig { r: 4, alpha: 8.0, seed: 23, ..LoraConfig::all_linear() })
        .unwrap()
        .install_into(&mut m)
        .unwrap();
    let pair = PreferencePair::new(2, vec![1, 5, 9, 13, 17], vec![1, 5, 21, 25, 29, 3, 7]).unwrap();
    let batch = PreferenceBatch::new(vec![pair], 0).unwrap();
    let mut tr = DpoTrainer::new(&m, DpoConfig::dpo(0.25), 5e-3, 0.0).unwrap();
    let tracer = PeakMemTracer::start();
    tr.step_batch(&mut m, &batch).unwrap();
    let trace = tracer.finish();
    assert!(trace.samples >= 2, "immediate + final samples: {}", trace.samples);
    assert!(trace.peak_metal_alloc_bytes > 0, "Metal allocation must be observed: {trace:?}");
    assert!(trace.peak_wired_bytes > 0, "vm_statistics wired bytes must be observed: {trace:?}");
    assert!(trace.min_avail_bytes > 0 && trace.min_avail_bytes < u64::MAX, "{trace:?}");
    let summary = trace.summary_line();
    assert!(summary.starts_with("preflight: peak-mem trace: peak metal alloc "), "{summary}");
    assert!(summary.ends_with(&format!(" {} samples", trace.samples)), "{summary}");
    // A 2-layer tiny model stays far below the host's effective wired ceiling.
    let facts = rustymetal::preflight::probe();
    if let Some(limit) = facts.effective_wired_limit() {
        assert!(trace.peak_metal_alloc_bytes < limit, "{trace:?} vs limit {limit}");
    }
    // Dropping a running tracer stops and joins cleanly (no hang, no panic).
    let idle = PeakMemTracer::start();
    let snap = idle.snapshot();
    assert!(snap.min_avail_bytes != u64::MAX);
    drop(idle);
}

#[test]
fn gguf_repacked_weight_bytes_inflates_iq1_iq2xxs_and_excludes_mapped_ple() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    use rustymetal::gguf::{GgmlType, Value};
    use rustymetal::gguf_write::{GgufWriter, TensorSpec};
    use rustymetal::preflight::{estimate_weight_bytes_with, estimate_weight_split};

    let dir = TmpPath::dir("preflight-gguf-repack", "shards");
    let s1 = dir.join("ds41-00001-of-00003.gguf");
    let s2 = dir.join("ds41-00002-of-00003.gguf");
    let s3 = dir.join("ds41-00003-of-00003.gguf");

    let write_shard = |path: &std::path::Path, no: u16, specs: Vec<(TensorSpec, Vec<u8>)>| {
        let md = vec![
            ("general.architecture".into(), Value::String("llama".into())),
            ("split.no".into(), Value::U16(no)),
            ("split.count".into(), Value::U16(3)),
            ("split.tensors.count".into(), Value::U32(7)),
        ];
        let dir_specs: Vec<TensorSpec> = specs.iter().map(|(s, _)| s.clone()).collect();
        let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &md, dir_specs).unwrap();
        for (_, bytes) in &specs {
            w.write_tensor(bytes).unwrap();
        }
        w.finish().unwrap();
    };
    let ts = |name: &str, ty: GgmlType, dims: &[usize]| -> (TensorSpec, Vec<u8>) {
        let spec = TensorSpec { name: name.into(), ty, dims: dims.to_vec() };
        let n = spec.nbytes().unwrap();
        (spec, vec![0u8; n])
    };

    // Shard 1: 0 tensors (metadata only).
    write_shard(&s1, 0, Vec::new());
    // Shard 2: two 256-weight blocks each of IQ1_S (`50 -> 66 B/blk`), IQ1_M (`56 -> 66 B/blk`),
    // IQ2_XXS (`66 -> 72 B/blk`), plus Q4_K (`144 -> 144 B/blk`) and F32 (`64 B`).
    write_shard(
        &s2,
        1,
        vec![
            ts("blk.0.ffn_gate_exps.weight", GgmlType::IQ1_S, &[256, 2]),
            ts("blk.0.ffn_up_exps.weight", GgmlType::IQ1_M, &[256, 2]),
            ts("blk.0.ffn_down_exps.weight", GgmlType::IQ2_XXS, &[256, 2]),
            ts("blk.0.attn_q.weight", GgmlType::Q4_K, &[256, 1]),
            ts("output_norm.weight", GgmlType::F32, &[16]),
        ],
    );
    // Shard 3: host-only Engram PLE table (`per_layer_token_embd.weight`: `8 * 18 = 144 B` raw)
    // and companion `per_layer_token_embd.scale` (`4 B`, also excluded from Metal weights).
    write_shard(
        &s3,
        2,
        vec![
            ts("per_layer_token_embd.weight", GgmlType::IQ4_NL, &[64, 4]),
            ts("per_layer_token_embd.scale", GgmlType::F32, &[1]),
        ],
    );

    let want_repacked_metal: u64 = 2 * 66 + 2 * 66 + 2 * 72 + 144 + 64;
    let raw_non_ple: u64 = 2 * 50 + 2 * 56 + 2 * 66 + 144 + 64;
    assert_eq!(want_repacked_metal - raw_non_ple, 32 + 20 + 12, "IQ1_S/IQ1_M/IQ2_XXS repack inflation");
    assert_eq!(estimate_weight_split(&s1, true).unwrap(), (want_repacked_metal, 0));
    assert_eq!(estimate_weight_split(&s1, false).unwrap(), (want_repacked_metal, 144));
    assert_eq!(estimate_weight_bytes_with(&s1, true).unwrap(), want_repacked_metal);
    assert_eq!(estimate_weight_bytes_with(&s1, false).unwrap(), want_repacked_metal + 144);
}
