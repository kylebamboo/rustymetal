//! Pre-map provenance verification and retained PRM inputs.

use super::{FrozenPrm, PrimeError, PrmBudget};
use crate::lora::checkpoint::{
    MAX_JSON_BYTES, PrmIdentity, open_bounded_checkpoint_file, peek_trainer_state_metadata,
};
use crate::lora::train_probe::rollout_header::{RolloutHeader, visit_model_inputs};
use crate::lora::{TRAINER_STATE_FILE, VerifiedPeft};
use crate::nn::{Config, LlamaModel};
use crate::{Error, Result};
use crate::{filemap, gguf};
use kernels::metal::sys::fs::{
    FileId, FileStamp, file_id, file_stamp, open_dir_nofollow, path_file_id_nofollow,
};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Metadata-only admission result. The frozen factors are read from the retained input at load.
pub struct PrmInput {
    dir: PathBuf,
    dir_fd: File,
    dir_id: FileId,
    state: FileStamp,
    checkpoint_id: String,
    peft: VerifiedPeft,
    identity: PrmIdentity,
    model: ModelInputs,
}

impl PrmInput {
    pub fn refuse_split_model(path: &Path) -> Result<()> {
        if is_gguf(path) {
            let mut fd = open_model_file(path)?;
            let (header, _) = gguf::parse_header_from_open_file(&mut fd, path)?;
            if gguf::is_split_model(path, &header)? {
                return Err(PrimeError::SplitGguf.into());
            }
        }
        Ok(())
    }

    pub fn open(dir: &Path, model: &Path, beta: f32, saved: Option<&PrmIdentity>) -> Result<Self> {
        Self::open_with_model_check(dir, model, beta, saved, || Ok(()))
    }

    /// Check model geometry from the same verified inventory before streaming its payload.
    pub fn open_with_model_check(
        dir: &Path,
        model: &Path,
        beta: f32,
        saved: Option<&PrmIdentity>,
        check_model: impl FnOnce() -> Result<()>,
    ) -> Result<Self> {
        if !beta.is_normal() || beta <= 0.0 {
            return Err(PrimeError::InvalidBeta.into());
        }
        let dir: PathBuf = dir.components().collect();
        let dir_fd = open_dir_nofollow(&dir).map_err(|_| PrimeError::AdapterDirectory)?;
        let dir_id = file_id(&dir_fd).map_err(|_| PrimeError::AdapterDirectory)?;
        let dir = std::fs::canonicalize(&dir).map_err(|_| PrimeError::AdapterDirectory)?;
        if path_file_id_nofollow(&dir).ok() != Some(dir_id) {
            return Err(PrimeError::AdapterDirectory.into());
        }
        let state_path = dir.join(TRAINER_STATE_FILE);
        let state = stamp(&state_path).map_err(|_| PrimeError::Provenance)?;
        let provenance = peek_trainer_state_metadata(&dir).map_err(|_| PrimeError::Provenance)?;
        if stamp(&state_path).ok() != Some(state)
            || provenance.peft_type != "LORA"
            || provenance.peft_experts
            || provenance.nb_lora.is_some()
            || provenance.wsp_patch_digest.is_some()
        {
            return Err(PrimeError::Provenance.into());
        }
        let peft = VerifiedPeft::open(
            &dir,
            &provenance.adapter_config_sha256,
            &provenance.adapter_model_sha256,
        )
        .map_err(|_| PrimeError::Contents)?;
        let identity = PrmIdentity::new(
            provenance.adapter_config_sha256,
            provenance.adapter_model_sha256,
            beta,
        )?;
        if saved.is_some_and(|expected| expected != &identity) {
            return Err(PrimeError::ResumeIdentity.into());
        }
        let model = ModelInputs::open(model, check_model)?;
        let declared = (provenance.base_model_sha256, provenance.tokenizer_sha256);
        if model.digests != declared && model.native_gguf.as_ref() != Some(&declared) {
            return Err(PrimeError::BaseIdentity.into());
        }
        let input = Self {
            dir,
            dir_fd,
            dir_id,
            state,
            checkpoint_id: provenance.checkpoint_id,
            peft,
            identity,
            model,
        };
        input.recheck_provenance()?;
        Ok(input)
    }

    pub fn identity(&self) -> &PrmIdentity {
        &self.identity
    }

    pub fn model_digests(&self) -> &(String, String) {
        &self.model.digests
    }

    pub fn with_model_inputs<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.model.with_inputs(f)
    }

    pub fn inspect(
        &self,
        header: &RolloutHeader,
        width: usize,
        completion_tokens: usize,
        policy_rank: usize,
    ) -> Result<PrmBudget> {
        let config = if is_gguf(&self.model.path) {
            dense_gguf_config(header)?
        } else {
            self.with_model_inputs(|| {
                let bytes = filemap::read_model_input_bounded(
                    &self.model.path.join("config.json"),
                    MAX_JSON_BYTES as u64,
                )
                .map_err(|_| PrimeError::BaseIdentity)?;
                Config::from_json(&crate::json::parse_bytes(&bytes)?)
            })?
        };
        self.peft
            .validate_inventory(&config)
            .map_err(|_| PrimeError::Contents)?;
        self.model.recheck()?;
        PrmBudget::for_header(
            &self.peft,
            &header.memory,
            width,
            completion_tokens,
            policy_rank,
        )
    }

    pub fn load(mut self, model: &LlamaModel, skip_memory: bool) -> Result<FrozenPrm> {
        self.recheck_provenance()?;
        self.model.recheck()?;
        let adapter = self.peft.load(model).map_err(|error| match error {
            Error::Allocation { .. } | Error::CommandBuffer { .. } | Error::NoDevice => error,
            _ => PrimeError::Contents.into(),
        })?;
        self.model.recheck()?;
        self.recheck_provenance()?;
        Ok(FrozenPrm::new(adapter, self.identity, skip_memory))
    }

    fn recheck_provenance(&self) -> Result<()> {
        let path = self.dir.join(TRAINER_STATE_FILE);
        if file_id(&self.dir_fd).ok() != Some(self.dir_id)
            || path_file_id_nofollow(&self.dir).ok() != Some(self.dir_id)
            || stamp(&path).ok() != Some(self.state)
        {
            return Err(PrimeError::Provenance.into());
        }
        let actual = peek_trainer_state_metadata(&self.dir).map_err(|_| PrimeError::Provenance)?;
        if actual.checkpoint_id != self.checkpoint_id || stamp(&path).ok() != Some(self.state) {
            return Err(PrimeError::Provenance.into());
        }
        Ok(())
    }
}

struct ModelInputs {
    path: PathBuf,
    files: filemap::InputStamps,
    digests: (String, String),
    native_gguf: Option<(String, String)>,
}

impl ModelInputs {
    fn open(path: &Path, check_model: impl FnOnce() -> Result<()>) -> Result<Self> {
        PrmInput::refuse_split_model(path)?;
        let files = Self::inventory(path)?;
        let checked = filemap::with_verified_inputs(&files, check_model);
        if Self::inventory(path)? != files {
            return Err(PrimeError::BaseIdentity.into());
        }
        checked.map_err(model_input_error)?;
        let (digests, native_gguf) = if is_gguf(path) {
            let mut file =
                filemap::with_verified_inputs(&files, || filemap::open_model_input(path))
                    .map_err(|_| PrimeError::BaseIdentity)?;
            let len = file.metadata().map_err(|_| PrimeError::BaseIdentity)?.len();
            let mut hash = crate::sha256::Sha256::new();
            if hash
                .update_reader(&mut (&mut file).take(len.saturating_add(1)))
                .map_err(|_| PrimeError::BaseIdentity)?
                != len
            {
                return Err(PrimeError::BaseIdentity.into());
            }
            let digest = hash.finalize();
            let rl = crate::lora::train_probe::rollout_header::single_gguf_checkpoint_digests(
                len, &digest,
            );
            let native = crate::dpo::ref_cache::single_gguf_model_digests(len, &digest);
            (rl, Some(native))
        } else {
            (
                filemap::with_verified_inputs(&files, || {
                    crate::dpo::ref_cache::strict_model_and_tokenizer_sha256(path)
                })
                .map_err(model_input_error)?,
                None,
            )
        };
        let input = Self {
            path: path.into(),
            files,
            digests,
            native_gguf,
        };
        input.recheck()?;
        Ok(input)
    }

    fn inventory(path: &Path) -> Result<filemap::InputStamps> {
        let mut inventory = filemap::InputStamps::new();
        visit_model_inputs(path, |file| {
            let value = match std::fs::symlink_metadata(file) {
                Ok(_) => Some(stamp(file)?),
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
                Err(_) => return Err(PrimeError::BaseIdentity.into()),
            };
            inventory.insert(file.into(), value);
            Ok(())
        })
        .map_err(model_input_error)?;
        Ok(inventory)
    }

    fn with_inputs<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.recheck()?;
        let result = filemap::with_verified_inputs(&self.files, f);
        self.recheck()?;
        result.map_err(model_input_error)
    }

    fn recheck(&self) -> Result<()> {
        PrmInput::refuse_split_model(&self.path)?;
        if Self::inventory(&self.path)? != self.files {
            return Err(PrimeError::BaseIdentity.into());
        }
        Ok(())
    }
}

fn stamp(path: &Path) -> Result<FileStamp> {
    let file = open_model_file(path)?;
    let stamp = file_stamp(&file).map_err(|_| PrimeError::BaseIdentity)?;
    if path_file_id_nofollow(path).ok() != Some(stamp.id) {
        return Err(PrimeError::BaseIdentity.into());
    }
    Ok(stamp)
}

fn open_model_file(path: &Path) -> Result<File> {
    open_bounded_checkpoint_file(path).map_err(|_| PrimeError::BaseIdentity.into())
}

fn model_input_error(error: Error) -> Error {
    match &error {
        Error::Io(message) | Error::Format(message)
            if message.ends_with(filemap::INPUT_CHANGED)
                || message.contains(": file size changed during hashing") =>
        {
            PrimeError::BaseIdentity.into()
        }
        _ => error,
    }
}

fn is_gguf(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

// Rollout admission admits only uniform dense, default-RoPE GGUF decoders.
// The PEFT config validator only uses the projection geometry here.
fn dense_gguf_config(header: &RolloutHeader) -> Result<Config> {
    let memory = &header.memory;
    let layer = memory.layers.first().ok_or(PrimeError::Contents)?;
    if memory.layers.iter().any(|l| {
        (
            l.head_dim,
            l.num_heads,
            l.num_kv_heads,
            l.dense_intermediate,
        ) != (
            layer.head_dim,
            layer.num_heads,
            layer.num_kv_heads,
            layer.dense_intermediate,
        )
    }) {
        return Err(PrimeError::Contents.into());
    }
    Ok(Config {
        hidden_size: memory.hidden_size,
        num_layers: memory.layers.len(),
        num_heads: layer.num_heads,
        num_kv_heads: layer.num_kv_heads,
        head_dim: layer.head_dim,
        intermediate_size: layer.dense_intermediate,
        vocab_size: header.vocab,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: None,
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    })
}
