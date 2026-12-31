//! Bounded host representation of a bank, independent of model and device allocation.

use super::{
    BankEntry, HookPoint, SUBSPACE_BANK_FORMAT, SubspaceBank, bank_format_error, invalid, json_u32,
};
use crate::json::{self, Json};
use crate::sha256::sha256;
use crate::{Array, Device, Error, Result};
use kernels::metal::sys::fs::{FileId, file_id};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::Path;

struct BasisSpan {
    begin: usize,
    end: usize,
    bf16: bool,
}

struct SnapshotEntry {
    name: String,
    layers: Vec<usize>,
    rank: usize,
    bases: Vec<BasisSpan>,
}

/// Header-validated bank and its owned bounded file bytes.
pub struct BankSnapshot {
    raw: Vec<u8>,
    file_id: Option<FileId>,
    digest: [u8; 32],
    hook: HookPoint,
    width: usize,
    entries: BTreeMap<u32, SnapshotEntry>,
}

impl BankSnapshot {
    pub fn open(
        path: &Path,
        expected_w0: Option<&str>,
        width: usize,
        layers: usize,
    ) -> Result<Self> {
        let (bytes, id) = read_snapshot(path)?;
        let mut snapshot = Self::parse(bytes, expected_w0, width, layers)?;
        snapshot.file_id = Some(id);
        Ok(snapshot)
    }

    /// Identity of the opened file, when the snapshot came from disk.
    pub fn file_id(&self) -> Option<FileId> {
        self.file_id
    }

    pub fn hook(&self) -> HookPoint {
        self.hook
    }

    pub fn byte_len(&self) -> usize {
        self.raw.len()
    }

    pub fn resolve_id(&self, id: Option<u32>) -> Result<u32> {
        match id {
            Some(id) if self.entries.contains_key(&id) => Ok(id),
            Some(id) => Err(invalid(format!(
                "--null-basis-id {id} is not present in the bank"
            ))),
            None if self.entries.len() == 1 => self
                .entries
                .first_key_value()
                .map(|(&id, _)| id)
                .ok_or_else(|| bank_format_error("missing entry")),
            None => Err(invalid(
                "--null-basis-id is required when the bank has more than one entry",
            )),
        }
    }

    pub fn layer_ranks(&self, id: u32) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.entries.get(&id).into_iter().flat_map(|entry| {
            entry
                .layers
                .iter()
                .copied()
                .map(|layer| (layer, entry.rank))
        })
    }

    pub fn layer_bases(&self, id: u32) -> impl Iterator<Item = (usize, Vec<f32>)> + '_ {
        self.entries.get(&id).into_iter().flat_map(|entry| {
            entry
                .layers
                .iter()
                .copied()
                .zip(entry.bases.iter().map(|span| self.values(span)))
        })
    }

    fn values(&self, span: &BasisSpan) -> Vec<f32> {
        let bytes = &self.raw[span.begin..span.end];
        if span.bf16 {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect()
        } else {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect()
        }
    }

    pub(super) fn materialize(self, device: Device) -> Result<SubspaceBank> {
        let mut entries = BTreeMap::new();
        for (&id, entry) in &self.entries {
            let mut bases = Vec::with_capacity(entry.bases.len());
            for span in &entry.bases {
                let values = self.values(span);
                let shape = [self.width, entry.rank];
                let host = Array::from_slice(&values, &shape, Device::Cpu)?;
                super::super::validate_basis_host(&host)?;
                bases.push(if device == Device::Cpu {
                    host
                } else {
                    Array::from_slice(&values, &shape, device)?
                });
            }
            entries.insert(
                id,
                BankEntry {
                    name: entry.name.clone(),
                    layers: entry.layers.clone(),
                    bases,
                },
            );
        }
        Ok(SubspaceBank {
            digest: self.digest,
            hook: self.hook,
            entries,
        })
    }

    pub(super) fn parse(
        raw: Vec<u8>,
        expected_w0: Option<&str>,
        width: usize,
        layers: usize,
    ) -> Result<Self> {
        let (data_start, tensors, meta) =
            crate::safetensors::parse_header(&raw, raw.len()).map_err(bank_format_error)?;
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
            let target_layers = if hook == HookPoint::TrunkLayers {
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
                        Ok(layer)
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                if !target_layers.is_empty() {
                    return Err(bank_format_error("readout subspace layers must be empty"));
                }
                Vec::new()
            };
            let tensor_names = if hook == HookPoint::TrunkLayers {
                target_layers
                    .iter()
                    .map(|layer| format!("subspace.{id}.layer.{layer}.U"))
                    .collect()
            } else {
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
                let bf16 = match t.dtype.as_str() {
                    "F32" => false,
                    "BF16" => true,
                    _ => {
                        return Err(bank_format_error(format!(
                            "{tensor_name} must have dtype F32 or BF16"
                        )));
                    }
                };
                bases.push(BasisSpan {
                    begin: data_start + t.begin,
                    end: data_start + t.end,
                    bf16,
                });
            }
            entries.insert(
                id,
                SnapshotEntry {
                    name: name.to_owned(),
                    layers: target_layers,
                    rank,
                    bases,
                },
            );
        }
        if let Some((name, _)) = tensors.first_key_value() {
            return Err(bank_format_error(format!("unexpected tensor {name}")));
        }
        Ok(Self {
            digest: sha256(&raw),
            file_id: None,
            raw,
            hook,
            width,
            entries,
        })
    }
}

fn read_snapshot(path: &Path) -> Result<(Vec<u8>, FileId)> {
    const MAX_BANK_BYTES: u64 = 256 * 1024 * 1024;

    let io_error = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let file = crate::filemap::open_file_nonblocking(path).map_err(io_error)?;
    let metadata = file.metadata().map_err(io_error)?;
    if !metadata.is_file() {
        return Err(invalid(format!(
            "{}: expected a regular subspace bank file",
            path.display()
        )));
    }
    if metadata.len() > MAX_BANK_BYTES {
        return Err(bank_format_error("file exceeds 256 MiB"));
    }
    let id = file_id(&file).map_err(io_error)?;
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
    Ok((bytes, id))
}
