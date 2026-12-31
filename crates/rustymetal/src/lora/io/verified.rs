//! Verify a plain PEFT adapter before loading the base or allocating its factors.

use super::{dense_factor_shapes, expected_modules, parse_name};
use crate::json;
use crate::lora::checkpoint::{MAX_JSON_BYTES, open_bounded_checkpoint_file};
use crate::lora::{CONFIG_FILE, LoraAdapter, LoraConfig, Targets, WEIGHTS_FILE};
use crate::nn::{Config, LlamaModel};
use crate::safetensors::{TensorInfo, parse_header, read_encoded_header};
use crate::sha256::{STREAM_CHUNK_BYTES, Sha256, sha256, sha256_hex};
use crate::{Array, Device, Dtype, Error, Result};
use kernels::metal::sys::fs::{FileStamp, file_stamp};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub(crate) struct VerifiedPeft {
    config: LoraConfig,
    config_file: Input,
    weights: Input,
    data_start: usize,
    header_sha: [u8; 32],
    tensors: Vec<TensorInfo>,
    config_sha: String,
    weights_sha: String,
}

struct Input {
    path: PathBuf,
    file: File,
    stamp: FileStamp,
}

impl Input {
    fn open(path: PathBuf) -> Result<Self> {
        let file = open_bounded_checkpoint_file(&path)?;
        let stamp = file_stamp(&file).map_err(read_error)?;
        let input = Self { path, file, stamp };
        input.recheck()?;
        Ok(input)
    }

    fn recheck(&self) -> Result<()> {
        let live = open_bounded_checkpoint_file(&self.path)?;
        if file_stamp(&live).map_err(read_error)? != self.stamp
            || file_stamp(&self.file).map_err(read_error)? != self.stamp
        {
            return Err(changed());
        }
        Ok(())
    }
}

impl VerifiedPeft {
    pub(crate) fn open(dir: &Path, config_sha: &str, weights_sha: &str) -> Result<Self> {
        let mut config_file = Input::open(dir.join(CONFIG_FILE))?;
        let mut bytes = Vec::new();
        (&mut config_file.file)
            .take(MAX_JSON_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(read_error)?;
        if bytes.len() > MAX_JSON_BYTES || sha256_hex(&bytes) != config_sha {
            return Err(changed());
        }
        config_file.recheck()?;
        let config = LoraConfig::from_json(&json::parse_bytes(&bytes)?)?;
        if config.use_dora
            || config.dora_skip_normed
            || !config.modules_to_save.is_empty()
            || config.routed_experts.is_some()
            || matches!(&config.target_modules, Targets::Modules(targets)
                if targets.iter().any(|target| target.to_ascii_lowercase().contains("expert")))
        {
            return Err(changed());
        }

        let mut weights = Input::open(dir.join(WEIGHTS_FILE))?;
        let (header, len) = read_encoded_header(&mut weights.file, &weights.path)?;
        let (data_start, mut tensors, _) = parse_header(&header, len).map_err(Error::Format)?;
        let header_sha = sha256(&header);
        tensors.sort_unstable_by_key(|tensor| tensor.begin);
        let mut hash = Sha256::new();
        hash.update(&header);
        let remaining = weights
            .stamp
            .len
            .checked_sub(data_start as u64)
            .ok_or_else(changed)?;
        let bytes = hash
            .update_reader(&mut (&mut weights.file).take(remaining.saturating_add(1)))
            .map_err(read_error)?;
        if bytes != remaining || hash.finalize_hex() != weights_sha {
            return Err(changed());
        }
        weights.recheck()?;
        Ok(Self {
            config,
            config_file,
            weights,
            data_start,
            header_sha,
            tensors,
            config_sha: config_sha.into(),
            weights_sha: weights_sha.into(),
        })
    }

    pub(crate) fn validate_inventory(&self, base: &Config) -> Result<()> {
        self.config.validate(base)?;
        let mut seen = HashSet::new();
        for tensor in &self.tensors {
            let (layer, module, part, packed) =
                parse_name(&tensor.name, base.num_layers).ok_or_else(changed)?;
            if packed
                || !module.exists(base, layer)
                || !self.config.targets_at(base, layer, module)
                || !tensor.rustymetal_dtype().is_some_and(Dtype::is_float)
                || !seen.insert((layer, module.index(), part))
            {
                return Err(changed());
            }
            let (rank, _) = self.config.rank_alpha_at(base, layer, module);
            let shapes = dense_factor_shapes(rank, module.dims_at(base, layer));
            if shapes.get(part).is_none_or(|want| tensor.shape != *want)
                || tensor
                    .shape
                    .iter()
                    .try_fold(1u32, |count, &dim| {
                        count.checked_mul(u32::try_from(dim).ok()?)
                    })
                    .is_none()
            {
                return Err(changed());
            }
        }
        for layer in 0..base.num_layers {
            for module in expected_modules(&self.config, base, layer) {
                if !(0..2).all(|part| seen.contains(&(layer, module.index(), part))) {
                    return Err(changed());
                }
            }
        }
        Ok(())
    }

    /// F32 elements retained and largest host staging allocation, including metadata and one
    /// temporary decoded factor. Header parsing happens before this estimate is used.
    pub(crate) fn max_rank(&self) -> usize {
        self.config
            .rank_pattern
            .iter()
            .map(|(_, rank)| *rank)
            .fold(self.config.r, usize::max)
    }

    pub(crate) fn memory(&self) -> Option<(u64, u64, u64)> {
        let factors = self.tensors.iter().try_fold(0u64, |sum, tensor| {
            let dtype = tensor.rustymetal_dtype()?;
            sum.checked_add(((tensor.end - tensor.begin) / dtype.size()) as u64)
        })?;
        let largest = self
            .tensors
            .iter()
            .map(|tensor| {
                let dtype = tensor.rustymetal_dtype()?;
                Some(((tensor.end - tensor.begin) / dtype.size()) as u64)
            })
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
            .unwrap_or(0)
            .checked_mul(4)?;
        Some((
            factors,
            largest,
            largest
                .checked_mul(2)?
                .max(self.data_start as u64)
                .checked_add(STREAM_CHUNK_BYTES as u64)?,
        ))
    }

    pub(crate) fn load(&mut self, model: &LlamaModel) -> Result<LoraAdapter> {
        model.check_adapters_supported()?;
        self.validate_inventory(&model.adapter_config())?;
        self.config_file.recheck()?;
        self.weights.recheck()?;
        self.config_file.file.rewind().map_err(read_error)?;
        let mut hash = Sha256::new();
        if hash
            .update_reader(&mut (&mut self.config_file.file).take(MAX_JSON_BYTES as u64 + 1))
            .map_err(read_error)?
            != self.config_file.stamp.len
            || hash.finalize_hex() != self.config_sha
        {
            return Err(changed());
        }
        // Hash the actual bytes used to build each owned leaf, plus all gaps and the entire header.
        let mut factors = HashMap::new();
        self.weights
            .file
            .seek(SeekFrom::Start(0))
            .map_err(read_error)?;
        let mut hash = Sha256::new();
        let mut header = vec![0; self.data_start];
        self.weights
            .file
            .read_exact(&mut header)
            .map_err(read_error)?;
        if sha256(&header) != self.header_sha {
            return Err(changed());
        }
        hash.update(&header);
        drop(header);
        let mut scratch = vec![0; STREAM_CHUNK_BYTES];
        let mut pos = self.data_start as u64;
        for tensor in &self.tensors {
            let begin = (self.data_start + tensor.begin) as u64;
            let end = (self.data_start + tensor.end) as u64;
            hash_gap(&mut self.weights.file, &mut hash, &mut scratch, begin - pos)?;
            let mut bytes = vec![0; tensor.end - tensor.begin];
            self.weights
                .file
                .read_exact(&mut bytes)
                .map_err(read_error)?;
            hash.update(&bytes);
            let factor = owned_factor(tensor, &bytes, model.device)?;
            factors.insert(tensor.name.clone(), factor);
            pos = end;
        }
        hash_gap(
            &mut self.weights.file,
            &mut hash,
            &mut scratch,
            self.weights.stamp.len - pos,
        )?;
        if hash.finalize_hex() != self.weights_sha {
            return Err(changed());
        }
        self.config_file.recheck()?;
        self.weights.recheck()?;
        let names = factors.keys().cloned().collect();
        LoraAdapter::load_factors(self.config.clone(), model, false, || {
            Ok((names, move |name: &str| {
                factors.remove(name).ok_or_else(changed)
            }))
        })
    }
}

fn hash_gap(file: &mut File, hash: &mut Sha256, scratch: &mut [u8], mut len: u64) -> Result<()> {
    while len > 0 {
        let count = len.min(scratch.len() as u64) as usize;
        let bytes = &mut scratch[..count];
        file.read_exact(bytes).map_err(read_error)?;
        hash.update(bytes);
        len -= count as u64;
    }
    Ok(())
}

fn owned_factor(tensor: &TensorInfo, bytes: &[u8], device: Device) -> Result<Array> {
    match tensor.rustymetal_dtype() {
        Some(Dtype::F32) => {
            let values: Vec<_> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|bits| f32::from_le_bytes(*bits))
                .collect();
            Array::from_slice(&values, &tensor.shape, device)
        }
        Some(dtype @ (Dtype::F16 | Dtype::BF16)) => {
            let values: Vec<_> = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bits| u16::from_le_bytes(*bits))
                .collect();
            Array::from_bits16(&values, &tensor.shape, dtype, device)
        }
        _ => Err(changed()),
    }
}

fn read_error(err: std::io::Error) -> Error {
    Error::Io(err.to_string())
}

fn changed() -> Error {
    Error::Format("verified PEFT input changed or has invalid factors".into())
}
