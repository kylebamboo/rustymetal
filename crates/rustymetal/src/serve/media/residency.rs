//! Startup residency configuration, live admission checks, and wire-level vision telemetry.

use crate::preflight::Facts;
use crate::serve::engine::VisionFront;
use crate::vision::media::{MediaStore, VisionResidency, VisionResidencySnapshot};
use crate::{Device, Error, Result};
use std::time::Duration;

const VISION_HEADROOM_ERROR: &str = "mmproj: insufficient vision projector headroom";

/// Apply residency at standalone server startup. The unreserved policy checks the projector
/// estimate and image cache together, immediately before opening any projector weights.
pub fn configure_vision(
    store: &MediaStore, residency: VisionResidency, idle_ttl: Duration, device: Device,
) -> Result<()> {
    configure_vision_with_headroom(store, residency, idle_ttl, move || {
        let (facts, allocated) = match device {
            Device::Gpu => (
                crate::preflight::probe(),
                kernels::metal::Device::system_default().ok().map(|d| d.current_allocated_size()),
            ),
            Device::Cpu => (crate::preflight::probe_cpu(), None),
        };
        available_vision_headroom(&facts, allocated)
    })
}

/// Configure serving with a caller-provided live headroom probe.
#[doc(hidden)]
pub fn configure_vision_with_headroom(
    store: &MediaStore, residency: VisionResidency, idle_ttl: Duration,
    headroom: impl Fn() -> Option<u64> + Send + Sync + 'static,
) -> Result<()> {
    let needed = store.vision_projector_bytes().saturating_add(store.budget_bytes() as u64);
    store.configure_vision(residency, idle_ttl, move || {
        if residency == VisionResidency::LazyUnreserved {
            check_vision_headroom(headroom(), needed)?;
        }
        Ok(())
    }, crate::alloc::clear_cache)
}

fn available_vision_headroom(facts: &Facts, allocated: Option<u64>) -> Option<u64> {
    if facts.cpu {
        facts.reclaimable_bytes
    } else {
        let limit = crate::serve::usable_memory(facts.physical_memory, facts.effective_wired_limit());
        limit.zip(allocated).map(|(limit, current)| {
            let room = limit.saturating_sub(current);
            facts.reclaimable_bytes.map_or(room, |bytes| bytes.min(room))
        })
    }
}

fn check_vision_headroom(available: Option<u64>, needed: u64) -> Result<()> {
    if available.is_some_and(|bytes| bytes >= needed) {
        return Ok(());
    }
    let available = available.map_or_else(|| "unknown".to_string(), |bytes| bytes.to_string());
    Err(Error::ResourceExhausted(format!("{VISION_HEADROOM_ERROR} (need {needed} bytes, available {available})")))
}

pub(in crate::serve) fn vision_snapshot(vision: Option<&VisionFront>) -> VisionResidencySnapshot {
    vision.map_or_else(Default::default, |v| v.store.vision_residency())
}

/// Shared residency fields for the encoder and causal `/props` responses.
pub(in crate::serve) fn vision_props(vision: Option<&VisionFront>) -> String {
    let v = vision_snapshot(vision);
    format!(
        "\"is_vision_loaded\":{},\"vision_resident_bytes\":{},\"vision_loads\":{},\"vision_evictions\":{}",
        v.is_vision_loaded, v.vision_resident_bytes, v.vision_loads, v.vision_evictions,
    )
}

pub(in crate::serve) fn vision_worker_error(error: Error) -> (u16, String) {
    match error {
        Error::ResourceExhausted(message) => (503, message),
        Error::InvalidArgument(_) | Error::Unsupported(_) => (400, error.to_string()),
        _ => (500, error.to_string()),
    }
}

pub(in crate::serve) fn vision_error_type(code: u16, message: &str, fallback: &'static str) -> &'static str {
    // The existing worker reply carries a status and message. Other 503s (such as
    // shutdown) retain their protocol's usual error type.
    if code == 503 && message.starts_with(VISION_HEADROOM_ERROR) {
        "vision_projector_oom"
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::{Error, Facts, available_vision_headroom, check_vision_headroom};

    #[test]
    fn vision_headroom_checks_live_wired_and_host_limits() {
        let facts = Facts {
            wired_limit_bytes: Some(96),
            reclaimable_bytes: Some(40),
            ..Default::default()
        };
        assert_eq!(check_vision_headroom(available_vision_headroom(&facts, Some(65)), 32), Err(Error::ResourceExhausted(
            "mmproj: insufficient vision projector headroom (need 32 bytes, available 31)".into(),
        )));
        assert_eq!(check_vision_headroom(available_vision_headroom(&facts, Some(10)), 41), Err(Error::ResourceExhausted(
            "mmproj: insufficient vision projector headroom (need 41 bytes, available 40)".into(),
        )));
        assert_eq!(check_vision_headroom(available_vision_headroom(&Facts::default(), None), 32), Err(Error::ResourceExhausted(
            "mmproj: insufficient vision projector headroom (need 32 bytes, available unknown)".into(),
        )));
        assert_eq!(check_vision_headroom(available_vision_headroom(&facts, Some(64)), 32), Ok(()));
        let cpu = Facts { cpu: true, ..facts };
        assert_eq!(check_vision_headroom(available_vision_headroom(&cpu, None), 40), Ok(()));
        assert!(matches!(check_vision_headroom(available_vision_headroom(&cpu, None), 41), Err(Error::ResourceExhausted(_))));
    }
}
