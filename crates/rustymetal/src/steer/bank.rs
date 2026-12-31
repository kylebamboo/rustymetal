//! Validated orthogonal subspace banks and scoped readout selection.

use crate::json::Json;
use crate::nn::LlamaModel;
use crate::sha256::Sha256;
use crate::{Array, Error, Result};
#[cfg(test)]
use crate::Device;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

mod snapshot;
pub use snapshot::BankSnapshot;

pub const SUBSPACE_BANK_FORMAT: &str = "rmx-subspace-bank-v1";
pub const MAX_ACTIVE_SUBSPACES: usize = 8;

pub const GGUF_NOTE: &str = "note: subspace bank: GGUF checkpoint has no safetensors W0 digest; verified target shapes against loaded model";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookPoint {
    ReadoutPreNorm,
    ReadoutPostNorm,
    TrunkLayers,
}

struct BankEntry {
    name: String,
    layers: Vec<usize>,
    bases: Vec<Array>,
}

/// Immutable basis tensors loaded onto the model's device.
pub struct SubspaceBank {
    digest: [u8; 32],
    hook: HookPoint,
    entries: BTreeMap<u32, BankEntry>,
}

impl SubspaceBank {
    /// Take a single non-mapped snapshot of the bank, then validate its identity and every basis.
    pub fn load(model: &LlamaModel, model_path: Option<&Path>, path: &Path) -> Result<Self> {
        let model_dir = model
            .source_dir
            .as_deref()
            .or_else(|| model_path.filter(|p| p.is_dir()));
        let expected_w0 = if let Some(identity) = model.w0_identity() {
            Some(identity.w0_sha256.clone())
        } else {
            model_dir
                .map(|dir| model.subspace_checkpoint_digest(dir))
                .transpose()?
        };
        let gguf = model_path.is_some_and(|p| {
            p.extension()
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        });
        if expected_w0.is_none() && !gguf {
            return Err(Error::InvalidArgument(
                "subspace bank: model checkpoint identity is unavailable".into(),
            ));
        }
        let bank = BankSnapshot::open(path, expected_w0.as_deref(), model.config.hidden_size, model.config.num_layers)?
            .materialize(model.device)?;
        if expected_w0.is_none() {
            eprintln!("{GGUF_NOTE}");
        }
        Ok(bank)
    }

    #[cfg(test)]
    fn from_snapshot(raw: &[u8], expected_w0: Option<&str>, width: usize, layers: usize, device: Device) -> Result<Self> {
        BankSnapshot::parse(raw.to_vec(), expected_w0, width, layers)?.materialize(device)
    }

    pub fn hook(&self) -> HookPoint { self.hook }

    pub fn digest(&self) -> [u8; 32] { self.digest }

    pub fn layer_bases(&self, id: u32) -> impl Iterator<Item = (usize, &Array)> {
        self.entries.get(&id).into_iter().flat_map(|entry| entry.layers.iter().copied().zip(&entry.bases))
    }

    /// Resolve and validate a selection, in canonical ascending ID order.
    pub fn select(&self, entries: &[(u32, f32)]) -> Result<SubspaceOverlay> {
        if entries.len() > MAX_ACTIVE_SUBSPACES {
            return Err(invalid("subspace.entries supports at most 8 entries"));
        }
        let mut entries = entries.to_vec();
        entries.sort_unstable_by_key(|&(id, _)| id);
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(invalid("subspace.entries contains a duplicate id"));
        }
        let mut projections = Vec::new();
        let mut kv_hash = Sha256::new();
        kv_hash.update(b"rmx.subspace_kv.v1\0");
        kv_hash.update(&self.digest);
        kv_hash.update(b"trunk_layers");
        for (id, alpha) in entries {
            validate_alpha(f64::from(alpha))?;
            let entry = self
                .entries
                .get(&id)
                .ok_or_else(|| invalid("subspace entry has an unknown id"))?;
            if alpha == 0.0 {
                continue;
            }
            projections.push((alpha, entry.bases.clone()));
            if self.hook == HookPoint::TrunkLayers {
                kv_hash.update_u32_le(id);
                kv_hash.update_u32_le(alpha.to_bits());
            }
        }
        if projections.is_empty() {
            return Ok(SubspaceOverlay::default());
        }
        let kv_modifier_hash = if self.hook == HookPoint::TrunkLayers {
            kv_hash.finalize()
        } else {
            [0; 32]
        };
        Ok(SubspaceOverlay(Some(Arc::new(Selection {
            hook: self.hook,
            projections,
            kv_modifier_hash,
        }))))
    }

    pub fn resolve_id(&self, id: Option<u32>, name: Option<&str>) -> Result<u32> {
        match (id, name) {
            (Some(id), Some(name)) => {
                let entry = self
                    .entries
                    .get(&id)
                    .ok_or_else(|| invalid("subspace entry has an unknown id"))?;
                if entry.name != name {
                    return Err(invalid("subspace entry id and name do not match"));
                }
                Ok(id)
            }
            (Some(id), None) if self.entries.contains_key(&id) => Ok(id),
            (Some(_), None) => Err(invalid("subspace entry has an unknown id")),
            (None, Some(name)) => self
                .entries
                .iter()
                .find_map(|(&id, entry)| (entry.name == name).then_some(id))
                .ok_or_else(|| invalid("subspace entry has an unknown name")),
            (None, None) => Err(invalid("subspace entry requires id or name")),
        }
    }
}

fn json_u32(value: &Json) -> Option<u32> {
    value.as_u64().and_then(|n| u32::try_from(n).ok())
}

pub(crate) fn validate_alpha(alpha: f64) -> Result<()> {
    if !alpha.is_finite() || alpha.abs() > 4.0 {
        return Err(invalid(
            "subspace entry alpha must be finite and within [-4, 4]",
        ));
    }
    Ok(())
}

fn bank_format_error(message: impl std::fmt::Display) -> Error {
    Error::Format(format!("subspace bank: {message}"))
}

fn invalid(message: impl Into<String>) -> Error {
    Error::InvalidArgument(message.into())
}

struct Selection {
    hook: HookPoint,
    projections: Vec<(f32, Vec<Array>)>,
    kv_modifier_hash: [u8; 32],
}

/// Canonical active projections for one request. A zero-strength selection is the default OFF value.
#[derive(Clone, Default)]
pub struct SubspaceOverlay(Option<Arc<Selection>>);

impl SubspaceOverlay {
    pub fn is_off(&self) -> bool {
        self.0.is_none()
    }

    pub fn kv_modifier_hash(&self) -> [u8; 32] {
        self.0.as_ref().map_or([0; 32], |s| s.kv_modifier_hash)
    }

    pub fn override_readout(&self) -> Result<SubspaceOverlayGuard> {
        self.check_readout()?;
        Ok(SubspaceOverlayGuard::install(ReadoutScope::Single(
            self.clone(),
        )))
    }

    fn check_readout(&self) -> Result<()> {
        if self
            .0
            .as_ref()
            .is_some_and(|s| s.hook == HookPoint::TrunkLayers)
        {
            return Err(Error::Unsupported(
                "subspace: trunk execution is not supported".into(),
            ));
        }
        Ok(())
    }

    fn applies_at(&self, point: HookPoint) -> bool {
        self.0.as_ref().is_some_and(|s| s.hook == point)
    }

    fn apply(&self, hidden: &Array, point: HookPoint) -> Result<Array> {
        let Some(active) = self.0.as_ref().filter(|s| s.hook == point) else {
            return Ok(hidden.clone());
        };
        let mut hidden = hidden.clone();
        for (alpha, bases) in &active.projections {
            let [basis] = bases.as_slice() else {
                return Err(Error::Internal(
                    "subspace: readout requires one basis per entry".into(),
                ));
            };
            hidden = super::project_out_subspace(&hidden, basis, *alpha)?;
        }
        Ok(hidden)
    }
}

enum ReadoutScope {
    Single(SubspaceOverlay),
    Rows(Rc<[(usize, SubspaceOverlay)]>),
}

thread_local! {
    static READOUT: RefCell<ReadoutScope> = const {
        RefCell::new(ReadoutScope::Single(SubspaceOverlay(None)))
    };
}

/// Bind a shared trunk batch's final readout rows in slot order. Each entry gives the
/// number of emitted logit rows for that slot, after last-token-only selection.
pub fn override_readout_rows(slots: &[(usize, SubspaceOverlay)]) -> Result<SubspaceOverlayGuard> {
    if slots.iter().all(|(_, overlay)| overlay.is_off()) {
        return SubspaceOverlay::default().override_readout();
    }
    let mut rows = 0usize;
    for (count, overlay) in slots {
        overlay.check_readout()?;
        rows = rows
            .checked_add(*count)
            .ok_or_else(|| invalid("subspace readout row count overflow"))?;
    }
    if rows == 0 {
        return Err(invalid("subspace readout needs at least one row"));
    }
    Ok(SubspaceOverlayGuard::install(ReadoutScope::Rows(Rc::from(
        slots,
    ))))
}

/// Restores the previous selection when the forward scope exits, including on unwind.
#[must_use]
pub struct SubspaceOverlayGuard {
    previous: Option<ReadoutScope>,
}

impl SubspaceOverlayGuard {
    fn install(overlay: ReadoutScope) -> Self {
        Self {
            previous: Some(READOUT.with(|current| current.replace(overlay))),
        }
    }
}

impl Drop for SubspaceOverlayGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            READOUT.with(|current| current.replace(previous));
        }
    }
}

pub(crate) fn readout_applies_at(point: HookPoint) -> bool {
    READOUT.with(|current| match &*current.borrow() {
        ReadoutScope::Single(overlay) => overlay.applies_at(point),
        ReadoutScope::Rows(slots) => slots
            .iter()
            .any(|(n, overlay)| *n > 0 && overlay.applies_at(point)),
    })
}

/// Re-index the row scope for a draft head that reads a subset of the original batch.
pub(crate) fn gather_readout_rows(
    indices: impl IntoIterator<Item = usize>,
) -> Result<Option<SubspaceOverlayGuard>> {
    let rows = READOUT.with(|current| {
        let current = current.borrow();
        let ReadoutScope::Rows(slots) = &*current else {
            return Ok(None);
        };
        let mut rows = Vec::new();
        for index in indices {
            let mut index = index;
            let mut selection = None;
            for (n, overlay) in slots.iter() {
                if index < *n {
                    selection = Some(overlay.clone());
                    break;
                }
                index -= *n;
            }
            let overlay =
                selection.ok_or_else(|| invalid("subspace readout row index out of range"))?;
            rows.push((1, overlay));
        }
        Ok::<_, Error>(Some(rows))
    })?;
    rows.as_deref().map(override_readout_rows).transpose()
}

/// Restrict a caller's row scope to a contiguous slot or chunk without expanding spans.
pub(crate) fn slice_readout_rows(
    range: std::ops::Range<usize>,
) -> Result<Option<SubspaceOverlayGuard>> {
    let rows = READOUT.with(|current| {
        let current = current.borrow();
        let ReadoutScope::Rows(slots) = &*current else {
            return Ok(None);
        };
        let mut start = 0;
        let mut rows = Vec::new();
        for (count, overlay) in slots.iter() {
            let end = start + count;
            let overlap = end.min(range.end).saturating_sub(start.max(range.start));
            if overlap > 0 {
                rows.push((overlap, overlay.clone()));
            }
            if end >= range.end {
                return Ok(Some(rows));
            }
            start = end;
        }
        Err(invalid("subspace readout row index out of range"))
    })?;
    rows.as_deref().map(override_readout_rows).transpose()
}

pub(crate) fn apply_readout(hidden: &Array, point: HookPoint) -> Result<Array> {
    READOUT.with(|current| match &*current.borrow() {
        ReadoutScope::Single(overlay) => overlay.apply(hidden, point),
        ReadoutScope::Rows(slots) => {
            if !slots
                .iter()
                .any(|(n, overlay)| *n > 0 && overlay.applies_at(point))
            {
                return Ok(hidden.clone());
            }
            let rows: usize = slots.iter().map(|(n, _)| *n).sum();
            if !matches!(hidden.shape(), [n, _] if *n == rows) {
                return Err(invalid("subspace readout scope does not match output rows"));
            }
            let mut out = hidden.clone();
            let mut start = 0;
            for (n, overlay) in slots.iter() {
                if *n > 0 && overlay.applies_at(point) {
                    let sub = hidden.try_slice(0, start, start + n)?;
                    let projected = overlay.apply(&sub, point)?;
                    out = Array::try_write_slice(&out, &projected, 0, start)?;
                }
                start += n;
            }
            Ok(out)
        }
    })
}

impl LlamaModel {
    pub(crate) fn norm_hidden_for_readout(&self, x: &Array) -> Result<Array> {
        let x = apply_readout(x, HookPoint::ReadoutPreNorm)?;
        apply_readout(
            &self.norm_hidden_for_logits(&x)?,
            HookPoint::ReadoutPostNorm,
        )
    }

    pub(crate) fn gather_draft_readout_rows(
        indices: &[usize],
    ) -> Result<Option<SubspaceOverlayGuard>> {
        gather_readout_rows(indices.iter().copied())
    }

    /// Draft heads carry the base residual into the next depth. Build a separate readout
    /// input so a pre-norm selection stays outside the carried residual and its KV.
    pub(crate) fn draft_readout_input(
        raw: &Array,
        normalized: &Array,
        normalize: impl FnOnce(&Array) -> Result<Array>,
    ) -> Result<Array> {
        if readout_applies_at(HookPoint::ReadoutPreNorm) {
            let projected = normalize(&apply_readout(raw, HookPoint::ReadoutPreNorm)?)?;
            apply_readout(&projected, HookPoint::ReadoutPostNorm)
        } else {
            apply_readout(normalized, HookPoint::ReadoutPostNorm)
        }
    }
}

#[cfg(test)]
pub(crate) fn test_bank(width: usize, device: Device, hook: HookPoint) -> SubspaceBank {
    let mut axis = vec![0.0f32; width];
    axis[0] = 1.0;
    let first = Array::from_slice(&axis, &[width, 1], device).unwrap();
    axis[0] = 0.0;
    axis[1] = 1.0;
    let second = Array::from_slice(&axis, &[width, 1], device).unwrap();
    SubspaceBank {
        digest: [5; 32],
        hook,
        entries: BTreeMap::from([
            (
                1,
                BankEntry {
                    name: "first".into(),
                    layers: vec![],
                    bases: vec![first],
                },
            ),
            (
                2,
                BankEntry {
                    name: "second".into(),
                    layers: vec![],
                    bases: vec![second],
                },
            ),
        ]),
    }
}

#[cfg(test)]
mod tests;
