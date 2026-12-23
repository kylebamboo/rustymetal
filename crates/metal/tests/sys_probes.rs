#![cfg(target_os = "macos")]
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! OS & Metal probe sanity checks: `sys::sysctl_u64`, `sys::vm_statistics`, `sys::peer_memory_hogs`
//! (never panics, excludes self, deterministic order) and `Device::current_allocated_size`.

use metal::{Device, ResourceOptions, sys};

#[test]
fn sysctl_u64_matches_physical_memory_and_reads_integer_sysctls() {
    assert_eq!(sys::sysctl_u64(c"hw.memsize"), sys::physical_memory());
    assert!(sys::sysctl_u64(c"hw.memsize").unwrap() > 0);
    let page = sys::sysctl_u64(c"hw.pagesize").unwrap();
    assert_eq!(Some(page as usize), sys::vm_page_size());
    assert_eq!(sys::sysctl_u64(c"rustymetal.nonexistent.sysctl"), None);
}

#[test]
fn vm_statistics_reports_wired_and_reclaimable_bytes() {
    let s = sys::vm_statistics().expect("host_statistics64(HOST_VM_INFO64)");
    assert_eq!(sys::vm_page_size(), Some(s.page_size as usize));
    assert!(s.wired_bytes > 0, "wired_bytes must be non-zero on a running Mac: {s:?}");
    assert!(s.active_bytes > 0 || s.inactive_bytes > 0, "expected active/inactive pages: {s:?}");
    let reclaimable = s.free_bytes.saturating_add(s.inactive_bytes).saturating_add(s.speculative_bytes).saturating_add(s.purgeable_bytes);
    assert_eq!(s.available_bytes(), reclaimable);
    #[cfg(target_arch = "aarch64")]
    assert_eq!(s.page_size, 16384);
}

#[test]
fn peer_memory_hogs_excludes_self_and_is_sorted() {
    let me = i32::try_from(std::process::id()).unwrap();
    for min_rss in [0u64, 1 << 30, u64::MAX] {
        match sys::peer_memory_hogs(min_rss) {
            sys::PeerProbe::Restricted => {}
            sys::PeerProbe::Ok(procs) => {
                assert!(procs.iter().all(|p| p.pid > 0 && p.pid != me), "self pid {me} must be excluded: {procs:?}");
                let mut sorted = procs.clone();
                sorted.sort_by(|a, b| (a.name.as_str(), a.pid).cmp(&(b.name.as_str(), b.pid)));
                assert_eq!(procs, sorted, "peer_memory_hogs must sort by (name, pid)");
                if min_rss == u64::MAX {
                    let known = [
                        "llama-server", "llama-cli", "llama_runner", "ollama", "mlx_lm", "lmstudio", "vllm",
                        "rustymetal", "python3",
                    ];
                    assert!(
                        procs.iter().all(|p| {
                            let n = p.name.to_ascii_lowercase();
                            known.iter().any(|k| n.contains(k))
                        }),
                        "min_rss=u64::MAX should keep only known GPU-heavy names: {procs:?}"
                    );
                }
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn device_current_allocated_size_grows_with_a_live_buffer() {
    let dev = Device::system_default().expect("macOS host must expose a Metal device");
    let before = dev.current_allocated_size();
    let buf = dev.new_buffer(16 << 20, ResourceOptions::SHARED).unwrap();
    let during = dev.current_allocated_size();
    assert!(
        during >= before + (8 << 20),
        "currentAllocatedSize should grow for a 16 MiB buffer: {before} -> {during}"
    );
    drop(buf);
    assert!(dev.current_allocated_size() > 0);
}
