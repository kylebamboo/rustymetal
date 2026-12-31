//! Exact NB-LoRA A masters and the independently authenticated sidecar.

use super::fs::{StagedGuard, open_safe_regular_file};
use super::TrainerState;
use crate::json::Json;
use crate::lora::null_basis::NullBasisSpec;
use crate::lora::{LoraAdapter, Module, NB_LORA_STATE_FILE, PEFT_PREFIX, WEIGHTS_FILE};
use crate::nn::LlamaModel;
use crate::safetensors::{MAX_HEADER_BYTES, parse_header, parse_header_from_fd};
use crate::sha256::Sha256;
use crate::{Array, Device, Error, Result};
use kernels::metal::sys::fs::{file_id, path_file_id_nofollow};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

const FORMAT: &str = "rustymetal.nb-lora-state";
const VERSION: &str = "1";
const A_SUFFIX: &str = ".lora_A.weight";

pub const NB_RESUME_BANK_REQUIRED: &str = "NB-LoRA --resume requires --null-basis <bank>";
pub const NB_RESUME_LEGACY: &str =
    "--null-basis cannot be enabled when resuming a checkpoint saved without NB-LoRA";
pub const DPO_NB_RESUME: &str =
    "--resume does not support NB-LoRA checkpoints; use the folded adapter with --init-adapter";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NbCheckpointState {
    pub basis_sha256: String,
    pub state_sha256: String,
}

impl NbCheckpointState {
    pub(super) fn to_json_value(&self) -> Json {
        Json::Object(vec![
            (
                "basis_sha256".into(),
                Json::String(self.basis_sha256.clone()),
            ),
            (
                "state_sha256".into(),
                Json::String(self.state_sha256.clone()),
            ),
        ])
    }

    pub(super) fn from_json(value: &Json) -> Result<Self> {
        let fields = value
            .as_object()
            .filter(|v| v.len() == 2)
            .ok_or_else(|| invalid("nb_lora must contain exactly basis_sha256 and state_sha256"))?;
        let digest = |key: &str| {
            fields
                .iter()
                .find(|(name, _)| name == key)
                .and_then(|(_, v)| v.as_str())
                .filter(|v| {
                    v.len() == 64
                        && v.bytes()
                            .all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
                })
                .map(str::to_owned)
                .ok_or_else(|| invalid(format!("nb_lora.{key} must be 64 lowercase hex digits")))
        };
        Ok(Self {
            basis_sha256: digest("basis_sha256")?,
            state_sha256: digest("state_sha256")?,
        })
    }
}

fn invalid(reason: impl std::fmt::Display) -> Error {
    Error::Format(format!("invalid NB-LoRA checkpoint: {reason}"))
}

pub(super) fn stage(
    dir: &Path,
    checkpoint_id: &str,
    basis: &str,
    param_names: &[String],
    params: &[Array],
) -> Result<(StagedGuard, String)> {
    let names: Vec<_> = param_names
        .iter()
        .filter(|name| name.ends_with(A_SUFFIX))
        .map(|name| format!("nb.{name}"))
        .collect();
    let refs: Vec<_> = names
        .iter()
        .zip(
            param_names
                .iter()
                .zip(params)
                .filter(|(name, _)| name.ends_with(A_SUFFIX)),
        )
        .map(|(name, (_, a))| (name.as_str(), a))
        .collect();
    for &(name, a) in &refs {
        crate::lora::io::validate_finite_f32(a, name)?;
    }
    let count = names.len().to_string();
    let mut staged = StagedGuard::create(dir, NB_LORA_STATE_FILE)?;
    let state_sha256 =
        staged.write_safetensors_and_sync(&refs, &metadata(checkpoint_id, basis, &count))?;
    Ok((staged, state_sha256))
}

fn metadata<'a>(id: &'a str, basis: &'a str, count: &'a str) -> [(&'static str, &'a str); 5] {
    [
        ("format", FORMAT),
        ("version", VERSION),
        ("checkpoint_id", id),
        ("basis_sha256", basis),
        ("tensor_count", count),
    ]
}

pub(super) fn check_basis(state: &TrainerState, basis: Option<&NullBasisSpec>) -> Result<()> {
    check_extensions(state)?;
    match (&state.nb_lora, basis) {
        (Some(_), None) => Err(Error::InvalidArgument(NB_RESUME_BANK_REQUIRED.into())),
        (None, Some(_)) => Err(Error::InvalidArgument(NB_RESUME_LEGACY.into())),
        (Some(saved), Some(current)) if saved.basis_sha256 != current.digest() => {
            Err(Error::InvalidArgument(format!(
                "NB-LoRA basis mismatch (checkpoint {}, current {}); pass the matching --null-basis or use --init-adapter without --null-basis",
                saved.basis_sha256,
                current.digest()
            )))
        }
        _ => Ok(()),
    }
}

pub(super) fn incompatible_extension(ema: bool, preference: bool) -> Option<&'static str> {
    if ema {
        Some("NB-LoRA cannot be combined with Tail-EMA")
    } else if preference {
        Some("NB-LoRA cannot be combined with preference_objective")
    } else {
        None
    }
}

pub(super) fn check_extensions(state: &TrainerState) -> Result<()> {
    if state.nb_lora.is_some() && state.riemannion.is_some() {
        return Err(invalid("NB-LoRA cannot be combined with riemannion"));
    }
    if state.nb_lora.is_some()
        && let Some(reason) =
            incompatible_extension(state.ema.is_some(), state.preference_objective.is_some())
    {
        return Err(invalid(reason));
    }
    Ok(())
}

/// Validate the NB manifest binding and sidecar before mapping base-model weights.
pub fn verify_nb_checkpoint(
    dir: &Path,
    state: &TrainerState,
    basis: Option<&NullBasisSpec>,
) -> Result<()> {
    check_extensions(state)?;
    if state.nb_lora.is_none() || basis.is_some() {
        check_basis(state, basis)?;
    }
    if let Some(nb) = &state.nb_lora {
        super::fs::ensure_safe_existing_dir(dir).map_err(invalid)?;
        if state.verify_checkpoint_id().is_err() {
            return Err(invalid("checkpoint_id mismatch"));
        }
        read_sidecar(dir, state, nb, None)?;
    }
    Ok(())
}

fn read_sidecar(
    dir: &Path,
    state: &TrainerState,
    nb: &NbCheckpointState,
    device: Option<Device>,
) -> Result<BTreeMap<String, Array>> {
    let path = dir.join(NB_LORA_STATE_FILE);
    let mut file = open_safe_regular_file(&path).map_err(invalid)?;
    let io = |e: std::io::Error| invalid(format!("{}: {e}", path.display()));
    let id = file_id(&file).map_err(io)?;
    if path_file_id_nofollow(&path).map_err(io)? != id {
        return Err(invalid("sidecar was replaced during open"));
    }
    let total = usize::try_from(file.metadata().map_err(io)?.len()).map_err(invalid)?;
    let mut expected = BTreeMap::new();
    let mut payload = 0usize;
    for p in state.params.iter().filter(|p| p.name.ends_with(A_SUFFIX)) {
        let [r, k] = p.shape.as_slice() else {
            return Err(invalid("A master must have two dimensions"));
        };
        if p.dtype != "F32" || p.saved_storage_dtype.is_some() || *r == 0 || *k == 0 {
            return Err(invalid("A master must be a nonempty F32 tensor"));
        }
        let bytes = r
            .checked_mul(*k)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| invalid("A master size overflows"))?;
        payload = payload
            .checked_add(bytes)
            .ok_or_else(|| invalid("payload size overflows"))?;
        if expected
            .insert(format!("nb.{}", p.name), &p.shape)
            .is_some()
        {
            return Err(invalid("duplicate A master name"));
        }
    }
    if expected.is_empty() {
        return Err(invalid("no A masters declared"));
    }

    let mut n = [0; 8];
    file.read_exact(&mut n).map_err(io)?;
    let header_len = usize::try_from(u64::from_le_bytes(n)).map_err(invalid)?;
    if header_len > MAX_HEADER_BYTES
        || 8usize
            .checked_add(header_len)
            .and_then(|h| h.checked_add(payload))
            != Some(total)
    {
        return Err(invalid("sidecar length does not match declared A masters"));
    }
    let mut header = vec![0; 8 + header_len];
    header[..8].copy_from_slice(&n);
    file.read_exact(&mut header[8..]).map_err(io)?;
    let (_, mut tensors, meta) = parse_header(&header, total).map_err(invalid)?;
    if meta.len() != 5
        || metadata(
            &state.checkpoint_id,
            &nb.basis_sha256,
            &expected.len().to_string(),
        )
        .iter()
        .any(|&(key, value)| !meta.iter().any(|(k, v)| k == key && v == value))
    {
        return Err(invalid("sidecar metadata mismatch"));
    }
    if tensors.len() != expected.len() {
        return Err(invalid("sidecar tensor count mismatch"));
    }
    tensors.sort_unstable_by_key(|t| t.begin);
    let mut offset = 0;
    for t in &tensors {
        if t.dtype != "F32"
            || expected
                .get(t.name.as_str())
                .is_none_or(|shape| **shape != t.shape)
            || t.begin != offset
        {
            return Err(invalid(format!("invalid sidecar tensor {}", t.name)));
        }
        offset = t.end;
    }
    if offset != payload {
        return Err(invalid("sidecar does not cover its data section"));
    }
    let mut hash = Sha256::new();
    hash.update(&header);
    let mut arrays = BTreeMap::new();
    let mut chunk = vec![0; 64 * 1024];
    for t in tensors {
        let bytes = t.end - t.begin;
        let mut values = Vec::new();
        if device.is_some() {
            values.try_reserve_exact(bytes / 4).map_err(invalid)?;
        }
        let mut remaining = bytes;
        while remaining != 0 {
            let take = remaining.min(chunk.len());
            let chunk = &mut chunk[..take];
            file.read_exact(chunk).map_err(io)?;
            hash.update(chunk);
            for &word in chunk.as_chunks::<4>().0 {
                let value = f32::from_le_bytes(word);
                if !value.is_finite() {
                    return Err(invalid(format!("non-finite sidecar tensor {}", t.name)));
                }
                if device.is_some() {
                    values.push(value);
                }
            }
            remaining -= take;
        }
        if let Some(device) = device {
            arrays.insert(t.name, Array::from_slice(&values, &t.shape, device)?);
        }
    }
    if file.read(&mut n[..1]).map_err(io)? != 0 || path_file_id_nofollow(&path).map_err(io)? != id {
        return Err(invalid("sidecar changed during read"));
    }
    if hash.finalize_hex() != nb.state_sha256 {
        return Err(invalid("sidecar SHA-256 mismatch"));
    }
    Ok(arrays)
}

pub(super) fn restore(
    dir: &Path,
    state: &TrainerState,
    basis: &NullBasisSpec,
    model: &LlamaModel,
    adapter: &mut LoraAdapter,
) -> Result<()> {
    check_extensions(state)?;
    if adapter.is_ia3() || adapter.config.use_dora || !adapter.saved.is_empty() {
        return Err(invalid("unexpected NB-LoRA adapter configuration"));
    }
    let nb = state
        .nb_lora
        .as_ref()
        .ok_or_else(|| invalid("missing NB-LoRA binding"))?;
    let mut masters = read_sidecar(dir, state, nb, Some(model.device))?;
    let bases = basis.materialize(model, &adapter.config)?;
    for (layer, slots) in adapter.layers.iter_mut().enumerate() {
        for module in Module::ALL {
            let Some(slot) = slots[module.index()].as_mut() else {
                continue;
            };
            let name = format!(
                "nb.{PEFT_PREFIX}{}{A_SUFFIX}",
                module.path_in(&adapter.prefix, layer)
            );
            let a = masters
                .remove(&name)
                .ok_or_else(|| invalid(format!("missing {name}")))?;
            let ns = bases
                .get(&layer)
                .ok_or_else(|| invalid(format!("missing basis for layer {layer}")))?;
            slot.null_basis = Some(ns.clone());
            if slot.folded_a(&a)?.to_bits()? != slot.a.to_bits()? {
                return Err(invalid(format!("folded A bit mismatch for {name}")));
            }
            slot.a = a;
        }
    }
    if !masters.is_empty() {
        return Err(invalid("unexpected A masters"));
    }
    adapter.nb_basis_sha256 = Some(nb.basis_sha256.clone());
    adapter.check_lora_layers(model)
}

/// Read validated folded adapter headers ahead of base-model mapping.
pub fn read_nb_peft_headers(
    dir: &Path,
    state: &TrainerState,
) -> Result<(crate::lora::LoraConfig, Vec<crate::safetensors::TensorInfo>)> {
    use super::fs::{MAX_JSON_BYTES, read_capped_regular_file};
    let config = read_capped_regular_file(&dir.join(crate::lora::CONFIG_FILE), MAX_JSON_BYTES)
        .map_err(invalid)?;
    if crate::sha256::sha256_hex(&config) != state.adapter_config_sha256 {
        return Err(invalid("adapter_config.json SHA-256 mismatch"));
    }
    let config =
        crate::lora::LoraConfig::from_json(&crate::json::parse_bytes(&config).map_err(invalid)?)
            .map_err(invalid)?;
    let path = dir.join(WEIGHTS_FILE);
    let mut fd = open_safe_regular_file(&path).map_err(invalid)?;
    let (_, tensors, _) = parse_header_from_fd(&mut fd, &path).map_err(invalid)?;
    Ok((config, tensors))
}
