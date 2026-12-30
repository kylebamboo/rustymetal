//! Admission leases and idle residency for a media store's vision projector.

use super::{LazyVisionSlot, MediaStore, NO_PROJECTOR, VisionResidencySnapshot};
use super::super::lazy::VisionLease;
use crate::{Error, Result};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// How a server admits and loads its vision projector.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VisionResidency {
    /// Reserve projector and image-cache space at startup and load on first encode.
    #[default]
    Lazy,
    /// Check available memory immediately before loading instead of reserving it at startup.
    LazyUnreserved,
    /// Materialize the projector during startup and keep it resident.
    Eager,
}

impl VisionResidency {
    pub fn validate_idle_ttl(self, idle_ttl: Duration) -> Result<()> {
        if self == Self::Eager && !idle_ttl.is_zero() {
            return Err(Error::InvalidArgument("--vision-idle-ttl > 0 cannot be combined with --vision-residency eager".into()));
        }
        Ok(())
    }
}

pub(super) struct VisionPolicy {
    idle_ttl: Duration,
    before_load: Box<dyn Fn() -> Result<()> + Send + Sync>,
    clear_cache: fn(),
}

#[derive(Default)]
pub(super) struct VisionAdmissions {
    // Serializes the zero-lease check and eviction with new admissions. Tracking the end
    // of the request's encoding here also accounts for cache hits.
    last_finished: Mutex<Option<Instant>>,
    active_vision_leases: AtomicUsize,
}

pub(in crate::vision) struct VisionRequestLease(Arc<VisionAdmissions>);

impl VisionRequestLease {
    pub(super) fn mark_encoded(&self) {
        let mut last_finished = self.0.last_finished.lock().unwrap_or_else(PoisonError::into_inner);
        *last_finished = Some(Instant::now());
    }
}

impl Drop for VisionRequestLease {
    fn drop(&mut self) {
        let _admission = self.0.last_finished.lock().unwrap_or_else(PoisonError::into_inner);
        self.0.active_vision_leases.fetch_sub(1, Ordering::Relaxed);
    }
}

impl MediaStore {
    /// Logical vision tensor bytes calculated from the validated header at attachment.
    pub fn vision_projector_bytes(&self) -> u64 {
        self.encoder.as_ref().map_or(0, |slot| slot.weight_bytes)
    }

    /// Startup reservation as (projector weight bytes, number of media-cache budgets).
    /// Count the tensors each modality uses, including when both use one GGUF file.
    pub fn projector_reservation(&self, residency: VisionResidency) -> (u64, usize) {
        let vision = self.encoder.as_ref().map(|slot| slot.weight_bytes);
        let audio = self.audio.get().map(super::super::lazy::AudioSlot::weight_bytes);
        projector_reservation(vision, audio, residency)
    }

    pub fn is_vision_loaded(&self) -> bool {
        self.encoder.as_ref().is_some_and(LazyVisionSlot::is_loaded)
    }

    /// Logical bytes of the loaded projector tensors, excluding cached image rows.
    pub fn vision_resident_bytes(&self) -> u64 {
        self.encoder.as_ref().map_or(0, LazyVisionSlot::resident_bytes)
    }

    pub fn vision_residency(&self) -> VisionResidencySnapshot {
        self.encoder.as_ref().map_or_else(VisionResidencySnapshot::default, LazyVisionSlot::vision_residency)
    }

    /// Configure the projector at startup. Run `before_load` immediately before each lazy load.
    pub(crate) fn configure_vision(
        &self, residency: VisionResidency, idle_ttl: Duration,
        before_load: impl Fn() -> Result<()> + Send + Sync + 'static,
        clear_cache: fn(),
    ) -> Result<()> {
        residency.validate_idle_ttl(idle_ttl)?;
        if self.vision_policy.get().is_some() {
            return Err(Error::InvalidArgument("mmproj: vision residency is already configured".into()));
        }
        if residency == VisionResidency::Eager {
            self.acquire_vision()?;
        }
        self.vision_policy.set(VisionPolicy { idle_ttl, before_load: Box::new(before_load), clear_cache })
            .map_err(|_| Error::InvalidArgument("mmproj: vision residency is already configured".into()))
    }

    pub(crate) fn budget_bytes(&self) -> usize {
        self.budget
    }

    pub(super) fn acquire_vision(&self) -> Result<VisionLease<'_>> {
        let slot = self.encoder.as_ref().ok_or_else(|| Error::Unsupported(NO_PROJECTOR.into()))?;
        slot.acquire_with(|| self.vision_policy.get().map_or(Ok(()), |policy| (policy.before_load)()))
    }

    pub(in crate::vision) fn lease_vision_request(&self) -> Option<VisionRequestLease> {
        self.encoder.as_ref()?;
        let _admission = self.vision_admissions.last_finished.lock().unwrap_or_else(PoisonError::into_inner);
        self.vision_admissions.active_vision_leases.fetch_add(1, Ordering::Relaxed);
        Some(VisionRequestLease(Arc::clone(&self.vision_admissions)))
    }

    pub(crate) fn vision_idle_poll_interval(&self) -> Option<Duration> {
        let ttl = self.vision_policy.get()?.idle_ttl;
        (!ttl.is_zero()).then(|| ttl.min(Duration::from_secs(1)))
    }

    /// Unload an idle vision projector and drop cached media rows that no request holds.
    /// The handle table stays intact so a re-encoded image can reuse its KV prefix.
    pub fn evict_idle_encoders(&self, now: Instant) -> u64 {
        let (Some(policy), Some(slot)) = (self.vision_policy.get(), self.encoder.as_ref()) else { return 0 };
        if policy.idle_ttl.is_zero() || self.vision_admissions.active_vision_leases.load(Ordering::Relaxed) != 0 {
            return 0;
        }
        let last_finished = self.vision_admissions.last_finished.lock().unwrap_or_else(PoisonError::into_inner);
        if self.vision_admissions.active_vision_leases.load(Ordering::Relaxed) != 0
            || last_finished.is_some_and(|at| now.saturating_duration_since(at) < policy.idle_ttl)
        {
            return 0;
        }
        let Ok(mut inner) = self.lock() else { return 0 };
        let Some(projector_bytes) = slot.evict_idle(now, policy.idle_ttl) else { return 0 };
        let mut row_bytes = 0usize;
        inner.entries.retain(|_, (entry, _)| {
            if Arc::strong_count(entry) > 1 {
                return true;
            }
            row_bytes += entry.embeds.size() * 4;
            false
        });
        inner.bytes = inner.bytes.saturating_sub(row_bytes);
        drop(inner);
        let freed = projector_bytes.saturating_add(row_bytes as u64);
        if freed > 0 {
            (policy.clear_cache)();
        }
        freed
    }
}

fn projector_reservation(vision: Option<u64>, audio: Option<u64>, residency: VisionResidency) -> (u64, usize) {
    let vision = vision.filter(|_| residency != VisionResidency::LazyUnreserved);
    let weights = vision.unwrap_or(0).saturating_add(audio.unwrap_or(0));
    (weights, usize::from(vision.is_some()) + usize::from(audio.is_some()))
}

#[cfg(test)]
#[test]
fn vision_projector_reservation_preserves_audio_and_cache_policy() {
    for mode in [VisionResidency::Lazy, VisionResidency::Eager] {
        assert_eq!(projector_reservation(Some(120), Some(60), mode), (180, 2));
        assert_eq!(projector_reservation(Some(120), None, mode), (120, 1));
        assert_eq!(projector_reservation(None, Some(60), mode), (60, 1));
    }
    let mode = VisionResidency::LazyUnreserved;
    assert_eq!(projector_reservation(Some(120), Some(60), mode), (60, 1));
    assert_eq!(projector_reservation(Some(120), None, mode), (0, 0));
    assert_eq!(projector_reservation(None, Some(60), mode), (60, 1));
}
