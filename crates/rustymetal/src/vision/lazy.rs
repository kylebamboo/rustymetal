//! Header-validated projector attachment and single-flight materialization.

use super::media::AudioBackend;
use super::{VisionConfig, VisionModel};
use crate::{Array, Device, Error, ExecMode, Result};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

pub(super) struct LazyVisionSpec {
    path: PathBuf,
    device: Device,
    exec: ExecMode,
    limits: (Option<usize>, Option<usize>),
    pub(super) config: VisionConfig,
    pub(super) llama4_separators: Option<Array>,
}

impl LazyVisionSpec {
    pub(super) fn new(
        path: &Path,
        device: Device,
        exec: ExecMode,
        limits: (Option<usize>, Option<usize>),
        config: VisionConfig,
    ) -> Self {
        Self {
            path: path.to_owned(),
            device,
            exec,
            limits,
            config,
            llama4_separators: None,
        }
    }

    fn load(&self) -> Result<(VisionModel, u64)> {
        let mut model = VisionModel::load(&self.path, self.device)?;
        model.set_exec_mode(self.exec);
        model.set_token_limits(self.limits.0, self.limits.1)?;

        // Compare float metadata by bits so an unchanged header is accepted even if the
        // encoder validates its normalization constants during preprocessing.
        let mut config = model.config.clone();
        let stats_match = config.mean.map(f32::to_bits) == self.config.mean.map(f32::to_bits)
            && config.std.map(f32::to_bits) == self.config.std.map(f32::to_bits);
        config.mean = [0.0; 3];
        config.std = [0.0; 3];
        let mut expected = self.config.clone();
        expected.mean = [0.0; 3];
        expected.std = [0.0; 3];
        if !stats_match || config != expected {
            return Err(Error::Format(
                "mmproj: vision configuration changed after attach".into(),
            ));
        }
        model.set_llama4_separators(self.llama4_separators.clone());
        let bytes = model.resident_bytes;
        Ok((model, bytes))
    }

    pub(super) fn into_slot(self) -> LazyVisionSlot {
        LazySlot::new(move || self.load())
    }
}

type AudioEncoder = Box<dyn AudioBackend>;
pub(super) type LazyVisionSlot = LazySlot<VisionModel>;
type LazyAudioSlot = LazySlot<AudioEncoder>;
pub(super) type VisionLease<'a> = Lease<'a, VisionModel>;
pub(super) type AudioLease<'a> = Lease<'a, AudioEncoder>;

type PlanWav = dyn Fn(&[u8]) -> Result<usize> + Send + Sync;

pub(crate) struct AudioPreparation {
    pub(crate) plan: Box<PlanWav>,
    pub(crate) decode: fn(&[u8]) -> Result<Vec<f32>>,
}

pub(crate) struct AudioSlot {
    encoder: LazyAudioSlot,
    pub(super) markers: (Option<u32>, u32, Option<u32>),
    pub(super) prompt_marker: String,
    pub(super) pad_str: &'static str,
    pub(super) n_layer: usize,
    // Lazy backends can prepare inputs before materialization. Eager backends use their
    // existing planning and decoding methods under the encoder lock.
    preparation: Option<AudioPreparation>,
}

impl AudioSlot {
    pub(crate) fn lazy(
        markers: (Option<u32>, u32, Option<u32>),
        prompt_marker: String,
        pad_str: &'static str,
        n_layer: usize,
        preparation: AudioPreparation,
        load: impl Fn() -> Result<(AudioEncoder, u64)> + Send + Sync + 'static,
    ) -> Self {
        Self {
            encoder: LazySlot::new(load),
            markers,
            prompt_marker,
            pad_str,
            n_layer,
            preparation: Some(preparation),
        }
    }

    pub(super) fn eager(backend: AudioEncoder, markers: (Option<u32>, u32, Option<u32>)) -> Self {
        let prompt_marker = backend.prompt_marker();
        let pad_str = backend.pad_str();
        let n_layer = backend.n_layer();
        let encoder = LazySlot::loaded(backend, 0);
        Self {
            encoder,
            markers,
            prompt_marker,
            pad_str,
            n_layer,
            preparation: None,
        }
    }

    pub(super) fn acquire(&self) -> Result<AudioLease<'_>> {
        self.encoder.acquire()
    }

    pub(super) fn is_loaded(&self) -> bool {
        self.encoder.is_loaded()
    }
    pub(super) fn resident_bytes(&self) -> u64 {
        self.encoder.resident_bytes()
    }

    pub(super) fn plan_wav(&self, bytes: &[u8]) -> Result<usize> {
        if let Some(preparation) = &self.preparation {
            return (preparation.plan)(bytes);
        }
        let lease = self.acquire()?;
        let encoder = lease
            .lock()
            .map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
        encoder.plan_wav(bytes)
    }

    pub(super) fn prepare_wav(&self, bytes: &[u8]) -> Result<(usize, Vec<f32>)> {
        if let Some(preparation) = &self.preparation {
            return Ok(((preparation.plan)(bytes)?, (preparation.decode)(bytes)?));
        }
        let lease = self.acquire()?;
        let encoder = lease
            .lock()
            .map_err(|_| Error::Internal("audio encoder lock poisoned".into()))?;
        Ok((encoder.plan_wav(bytes)?, encoder.decode_wav(bytes)?))
    }
}

type Loader<T> = dyn Fn() -> Result<(T, u64)> + Send + Sync;

pub(super) struct LazySlot<T> {
    load: Option<Box<Loader<T>>>,
    state: Mutex<State<T>>,
    ready: Condvar,
}

enum State<T> {
    Unloaded,
    Loading,
    Loaded {
        model: Arc<Mutex<T>>,
        resident_bytes: u64,
        last_used: Instant,
        in_flight: usize,
    },
}

impl<T> LazySlot<T> {
    fn new(load: impl Fn() -> Result<(T, u64)> + Send + Sync + 'static) -> Self {
        Self {
            load: Some(Box::new(load)),
            state: Mutex::new(State::Unloaded),
            ready: Condvar::new(),
        }
    }

    pub(super) fn loaded(model: T, resident_bytes: u64) -> Self {
        let state = State::Loaded {
            model: Arc::new(Mutex::new(model)),
            resident_bytes,
            last_used: Instant::now(),
            in_flight: 0,
        };
        Self {
            load: None,
            state: Mutex::new(state),
            ready: Condvar::new(),
        }
    }

    fn state(&self) -> MutexGuard<'_, State<T>> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(super) fn is_loaded(&self) -> bool {
        matches!(*self.state(), State::Loaded { .. })
    }

    pub(super) fn resident_bytes(&self) -> u64 {
        match *self.state() {
            State::Loaded { resident_bytes, .. } => resident_bytes,
            _ => 0,
        }
    }

    pub(super) fn acquire(&self) -> Result<Lease<'_, T>> {
        let mut state = self.state();
        loop {
            match &mut *state {
                State::Loaded {
                    model,
                    last_used,
                    in_flight,
                    ..
                } => {
                    *in_flight += 1;
                    *last_used = Instant::now();
                    return Ok(Lease {
                        slot: self,
                        model: Arc::clone(model),
                    });
                }
                State::Loading => {
                    state = self
                        .ready
                        .wait(state)
                        .unwrap_or_else(PoisonError::into_inner)
                }
                State::Unloaded => {
                    let load = self
                        .load
                        .as_ref()
                        .ok_or_else(|| Error::Internal("projector loader unavailable".into()))?;
                    *state = State::Loading;
                    drop(state);
                    let guard = Loading(self);
                    let (model, resident_bytes) = load()?;
                    let model = Arc::new(Mutex::new(model));
                    *self.state() = State::Loaded {
                        model: Arc::clone(&model),
                        resident_bytes,
                        last_used: Instant::now(),
                        in_flight: 1,
                    };
                    drop(guard);
                    return Ok(Lease { slot: self, model });
                }
            }
        }
    }
}

/// Reset a failed or unwinding load before waking the next waiter. Loading never holds the state lock.
struct Loading<'a, T>(&'a LazySlot<T>);

impl<T> Drop for Loading<'_, T> {
    fn drop(&mut self) {
        let mut state = self.0.state();
        if matches!(*state, State::Loading) {
            *state = State::Unloaded;
        }
        self.0.ready.notify_all();
    }
}

pub(super) struct Lease<'a, T> {
    slot: &'a LazySlot<T>,
    model: Arc<Mutex<T>>,
}

impl<T> Deref for Lease<'_, T> {
    type Target = Mutex<T>;
    fn deref(&self) -> &Self::Target {
        &self.model
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        if let State::Loaded {
            in_flight,
            last_used,
            ..
        } = &mut *self.slot.state()
        {
            *in_flight -= 1;
            *last_used = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests;
