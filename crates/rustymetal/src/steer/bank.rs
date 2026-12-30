//! Validated orthogonal subspace banks and scoped readout selection.

use crate::json::{self, Json};
use crate::nn::LlamaModel;
use crate::sha256::{Sha256, sha256};
use crate::{Array, Device, Error, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

pub const SUBSPACE_BANK_FORMAT: &str = "rmx-subspace-bank-v1";
pub const MAX_ACTIVE_SUBSPACES: usize = 8;

const GGUF_NOTE: &str = "note: subspace bank: GGUF checkpoint has no safetensors W0 digest; verified target shapes against loaded model";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HookPoint {
    ReadoutPreNorm,
    ReadoutPostNorm,
    TrunkLayers,
}

struct BankEntry {
    name: String,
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
        let raw = read_snapshot(path)?;
        let bank = Self::from_snapshot(
            &raw,
            expected_w0.as_deref(),
            model.config.hidden_size,
            model.config.num_layers,
            model.device,
        )?;
        if expected_w0.is_none() {
            eprintln!("{GGUF_NOTE}");
        }
        Ok(bank)
    }

    fn from_snapshot(
        raw: &[u8],
        expected_w0: Option<&str>,
        width: usize,
        layers: usize,
        device: Device,
    ) -> Result<Self> {
        let (data_start, tensors, meta) =
            crate::safetensors::parse_header(raw, raw.len()).map_err(bank_format_error)?;
        let metadata = |key: &str| {
            meta.iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .ok_or_else(|| bank_format_error(format!("missing {key}")))
        };
        if metadata("rustymetal.format")? != SUBSPACE_BANK_FORMAT {
            return Err(bank_format_error(
                "expected rustymetal.format rmx-subspace-bank-v1",
            ));
        }
        let actual_w0 = metadata("w0_sha256")?;
        if actual_w0.len() != 64
            || !actual_w0
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
        {
            return Err(bank_format_error(
                "w0_sha256 must be 64 lowercase hexadecimal digits",
            ));
        }
        if expected_w0.is_some_and(|expected| actual_w0 != expected) {
            return Err(Error::InvalidArgument(
                "subspace bank: W0Identity mismatch".into(),
            ));
        }
        if metadata("hidden_size")?.parse::<usize>().ok() != Some(width) || width == 0 {
            return Err(bank_format_error("hidden_size mismatch"));
        }
        let hook = match metadata("hook_point")? {
            "readout_pre_norm" => HookPoint::ReadoutPreNorm,
            "readout_post_norm" => HookPoint::ReadoutPostNorm,
            "trunk_layers" => HookPoint::TrunkLayers,
            _ => return Err(bank_format_error("unknown hook_point")),
        };
        let manifest = json::parse_bytes(metadata("subspaces")?.as_bytes())?;
        let manifest = manifest
            .as_array()
            .filter(|entries| !entries.is_empty())
            .ok_or_else(|| bank_format_error("subspaces must be a non-empty array"))?;
        let mut tensors: BTreeMap<_, _> = tensors.iter().map(|t| (t.name.as_str(), t)).collect();
        let mut entries = BTreeMap::new();
        let mut names = BTreeSet::new();
        for item in manifest {
            let id = item
                .get("id")
                .and_then(json_u32)
                .ok_or_else(|| bank_format_error("invalid subspace id"))?;
            let name = item
                .get("name")
                .and_then(Json::as_str)
                .filter(|name| !name.is_empty())
                .ok_or_else(|| bank_format_error("invalid subspace name"))?;
            if entries.contains_key(&id) || !names.insert(name) {
                return Err(bank_format_error("duplicate subspace id or name"));
            }
            let rank = item
                .get("rank")
                .and_then(Json::as_u64)
                .and_then(|r| usize::try_from(r).ok())
                .filter(|r| (1..=width).contains(r))
                .ok_or_else(|| bank_format_error("invalid subspace rank"))?;
            let target_layers = item
                .get("layers")
                .and_then(Json::as_array)
                .ok_or_else(|| bank_format_error("subspace layers must be an array"))?;
            if !item
                .get("ortho_err_f64")
                .and_then(Json::as_f64)
                .is_some_and(|err| err.is_finite() && err >= 0.0)
            {
                return Err(bank_format_error("invalid ortho_err_f64"));
            }
            let tensor_names = if hook == HookPoint::TrunkLayers {
                let mut seen = BTreeSet::new();
                if target_layers.is_empty() {
                    return Err(bank_format_error(
                        "trunk subspace must target at least one layer",
                    ));
                }
                target_layers
                    .iter()
                    .map(|layer| {
                        let layer = layer
                            .as_u64()
                            .and_then(|i| usize::try_from(i).ok())
                            .filter(|i| *i < layers && seen.insert(*i))
                            .ok_or_else(|| bank_format_error("invalid or duplicate trunk layer"))?;
                        Ok(format!("subspace.{id}.layer.{layer}.U"))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                if !target_layers.is_empty() {
                    return Err(bank_format_error("readout subspace layers must be empty"));
                }
                vec![format!("subspace.{id}.readout.U")]
            };
            let mut bases = Vec::with_capacity(tensor_names.len());
            for tensor_name in tensor_names {
                let t = tensors
                    .remove(tensor_name.as_str())
                    .ok_or_else(|| bank_format_error(format!("missing tensor {tensor_name}")))?;
                if t.shape != [width, rank] {
                    return Err(bank_format_error(format!(
                        "{tensor_name} must have shape [{width}, {rank}]"
                    )));
                }
                let bytes = &raw[data_start + t.begin..data_start + t.end];
                let values: Vec<f32> = match t.dtype.as_str() {
                    "F32" => bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f32::from_le_bytes(b))
                        .collect(),
                    "BF16" => bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                        .collect(),
                    _ => {
                        return Err(bank_format_error(format!(
                            "{tensor_name} must have dtype F32 or BF16"
                        )));
                    }
                };
                let host = Array::from_slice(&values, &[width, rank], Device::Cpu)?;
                super::validate_basis_host(&host)?;
                let basis = if device == Device::Cpu {
                    host
                } else {
                    Array::from_slice(&values, &[width, rank], device)?
                };
                bases.push(basis);
            }
            entries.insert(
                id,
                BankEntry {
                    name: name.to_owned(),
                    bases,
                },
            );
        }
        if let Some((name, _)) = tensors.first_key_value() {
            return Err(bank_format_error(format!("unexpected tensor {name}")));
        }
        Ok(Self {
            digest: sha256(raw),
            hook,
            entries,
        })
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

    pub(crate) fn resolve_id(&self, id: Option<u32>, name: Option<&str>) -> Result<u32> {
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
            (Some(id), None) => Ok(id),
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

fn read_snapshot(path: &Path) -> Result<Vec<u8>> {
    let io_error = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let file = crate::filemap::open_file_nonblocking(path).map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(invalid(format!(
            "{}: expected a regular subspace bank file",
            path.display()
        )));
    }
    let mut bytes = Vec::new();
    bytes
        .try_reserve(
            usize::try_from(metadata.len())
                .map_err(|_| bank_format_error("file length overflow"))?,
        )
        .map_err(|e| {
            Error::Io(format!(
                "{}: cannot allocate subspace bank bytes: {e}",
                path.display()
            ))
        })?;
    file.take(metadata.len().saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(io_error)?;
    if bytes.len() as u64 != metadata.len() {
        return Err(bank_format_error("file length changed during bank read"));
    }
    Ok(bytes)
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
                    bases: vec![first],
                },
            ),
            (
                2,
                BankEntry {
                    name: "second".into(),
                    bases: vec![second],
                },
            ),
        ]),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W0: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";

    fn snapshot(dtype: &str, coefficient: f32) -> Vec<u8> {
        let bits = coefficient.to_bits();
        let data = if dtype == "BF16" {
            [(bits >> 16) as u16, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes)
                .collect::<Vec<_>>()
        } else {
            [bits, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        let header = format!(
            r#"{{"__metadata__":{{"rustymetal.format":"{SUBSPACE_BANK_FORMAT}","w0_sha256":"{W0}","hidden_size":"2","hook_point":"readout_pre_norm","subspaces":"[{{\"id\":1,\"name\":\"first\",\"rank\":1,\"layers\":[],\"ortho_err_f64\":0}}]"}},"subspace.1.readout.U":{{"dtype":"{dtype}","shape":[2,1],"data_offsets":[0,{}]}}}}"#,
            data.len()
        );
        (header.len() as u64)
            .to_le_bytes()
            .into_iter()
            .chain(header.bytes())
            .chain(data)
            .collect()
    }

    #[test]
    fn subspace_bank_checks_snapshot_w0_shape_and_f64_orthonormality() -> Result<()> {
        for dtype in ["F32", "BF16"] {
            let raw = snapshot(dtype, 1.0);
            let bank = SubspaceBank::from_snapshot(&raw, Some(W0), 2, 1, Device::Cpu)?;
            assert_eq!(bank.digest, sha256(&raw));
            assert_eq!(bank.entries[&1].bases[0].dtype(), crate::Dtype::F32);
            assert_eq!(bank.entries[&1].bases[0].to_bits()?, [1.0f32.to_bits(), 0]);
            assert!(matches!(
                SubspaceBank::from_snapshot(&raw, Some("wrong"), 2, 1, Device::Cpu),
                Err(Error::InvalidArgument(msg)) if msg == "subspace bank: W0Identity mismatch"
            ));
            assert!(matches!(
                SubspaceBank::from_snapshot(&raw, Some(W0), 3, 1, Device::Cpu),
                Err(Error::Format(msg)) if msg == "subspace bank: hidden_size mismatch"
            ));
            for bad in [0.5, f32::NAN] {
                assert!(
                    SubspaceBank::from_snapshot(&snapshot(dtype, bad), Some(W0), 2, 1, Device::Cpu)
                        .is_err()
                );
            }
        }
        for (coefficient, accepted) in [(1.000_004, true), (1.000_006, false)] {
            let bank = SubspaceBank::from_snapshot(
                &snapshot("F32", coefficient),
                Some(W0),
                2,
                1,
                Device::Cpu,
            );
            assert_eq!(
                bank.is_ok(),
                accepted,
                "F64 Gram residual around ortho_tol_f32(1)"
            );
        }
        Ok(())
    }

    #[test]
    fn subspace_overlay_off_zero_nodes_and_guard_restores_on_unwind() -> Result<()> {
        let bank = test_bank(2, Device::Cpu, HookPoint::ReadoutPreNorm);
        let active = bank.select(&[(1, 1.0)])?;
        let zero = bank.select(&[(1, 0.0), (2, -0.0)])?;
        let x = Array::from_slice(&[-0.0, f32::from_bits(1), 1.0, 2.0], &[2, 2], Device::Cpu)?;
        let want_active = super::super::project_out_subspace(&x, &bank.entries[&1].bases[0], 1.0)?;
        let _active = active.override_readout()?;
        assert_eq!(
            apply_readout(&x, HookPoint::ReadoutPreNorm)?.to_bits()?,
            want_active.to_bits()?
        );
        assert!(
            std::panic::catch_unwind(|| {
                let _zero = zero.override_readout().unwrap();
                let y = apply_readout(&x, HookPoint::ReadoutPreNorm).unwrap();
                assert_eq!(x.ptr_id(), y.ptr_id(), "zero-strength readout added a node");
                assert_eq!(x.to_bits().unwrap(), y.to_bits().unwrap());
                panic!("unwind the request");
            })
            .is_err()
        );
        assert_eq!(
            apply_readout(&x, HookPoint::ReadoutPreNorm)?.to_bits()?,
            want_active.to_bits()?
        );
        assert_eq!(active.kv_modifier_hash(), [0; 32]);
        assert_eq!(zero.kv_modifier_hash(), [0; 32]);
        Ok(())
    }

    #[test]
    fn trunk_modifier_hash_is_canonical_and_execution_is_refused() -> Result<()> {
        let bank = test_bank(2, Device::Cpu, HookPoint::TrunkLayers);
        let a = bank.select(&[(1, 1.0), (2, 2.0)])?;
        let b = bank.select(&[(2, 2.0), (1, 1.0)])?;
        assert_ne!(a.kv_modifier_hash(), [0; 32]);
        assert_eq!(a.kv_modifier_hash(), b.kv_modifier_hash());
        assert_eq!(
            bank.select(&[(1, -0.0), (2, 2.0)])?.kv_modifier_hash(),
            bank.select(&[(2, 2.0)])?.kv_modifier_hash()
        );
        assert_ne!(
            a.kv_modifier_hash(),
            bank.select(&[(1, 1.0), (2, -2.0)])?.kv_modifier_hash()
        );
        assert!(
            matches!(a.override_readout(), Err(Error::Unsupported(msg)) if msg == "subspace: trunk execution is not supported")
        );
        Ok(())
    }
}
