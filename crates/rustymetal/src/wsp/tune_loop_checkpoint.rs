//! Checkpoint inputs retained from scoring through publication.

use super::atomic_io::read_bounded_file;
use super::identity::{MAX_W0_CONFIG_BYTES, MAX_W0_INDEX_BYTES};
use super::lowrank_mount::{hash_open_file, stream_file_sha256_bytes};
use super::stream_ring::{ShardCatalog, discover_shard_filenames_from_snapshot, same_file_stamp};
use crate::{Error, Result};
use kernels::metal::sys::fs::{FileStamp, file_stamp};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub(super) const CONFIG: &str = "config.json";
pub(super) const INDEX: &str = "model.safetensors.index.json";
pub(super) const TOKENIZER: &str = "tokenizer.json";

pub(super) struct ScoredCheckpoint {
    pub catalog: Arc<ShardCatalog>,
    pub config: Vec<u8>,
    pub index: Option<Vec<u8>>,
    pub tokenizer: File,
    pub tokenizer_digest: String,
    tokenizer_initial: FileStamp,
}

fn index_snapshot(source: &Path) -> Result<Option<Vec<u8>>> {
    let path = source.join(INDEX);
    match path.symlink_metadata() {
        Ok(_) => read_bounded_file(&path, MAX_W0_INDEX_BYTES).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(Error::Io(format!("{}: {e}", path.display()))),
    }
}

fn checkpoint_changed() -> Error {
    Error::InvalidArgument("wsp tune-loop: checkpoint changed during evaluation or export".into())
}

impl ScoredCheckpoint {
    pub(super) fn open(source: &Path, config: Vec<u8>) -> Result<Self> {
        let index = index_snapshot(source)?;
        let shards = discover_shard_filenames_from_snapshot(source, index.as_deref())?;
        let paths = shards
            .iter()
            .map(|name| source.join(name))
            .collect::<Vec<_>>();
        let catalog = Arc::new(ShardCatalog::open_paths(&paths)?);
        let path = source.join(TOKENIZER);
        let io = |e| Error::Io(format!("{}: {e}", path.display()));
        let tokenizer = crate::filemap::open_file_nonblocking(&path).map_err(io)?;
        if !tokenizer.metadata().map_err(io)?.is_file() {
            return Err(Error::InvalidArgument(format!(
                "wsp lowrank-edit: {} is not a regular file",
                path.display()
            )));
        }
        let tokenizer_initial = file_stamp(&tokenizer).map_err(io)?;
        let tokenizer_digest = crate::sha256::format_hex(&hash_open_file(&tokenizer, &path)?);
        let checkpoint = Self {
            catalog,
            config,
            index,
            tokenizer,
            tokenizer_digest,
            tokenizer_initial,
        };
        checkpoint.verify_descriptors(source)?;
        Ok(checkpoint)
    }

    pub(super) fn verify_descriptors(&self, source: &Path) -> Result<()> {
        self.catalog.verify_open_shards_unchanged()?;
        let current = file_stamp(&self.tokenizer)
            .map_err(|e| Error::Io(format!("{}: {e}", source.join(TOKENIZER).display())))?;
        if !same_file_stamp(&current, &self.tokenizer_initial) {
            return Err(checkpoint_changed());
        }
        Ok(())
    }

    pub(super) fn verify_paths(&self, source: &Path) -> Result<()> {
        self.catalog.verify_paths_unchanged()?;
        if read_bounded_file(&source.join(CONFIG), MAX_W0_CONFIG_BYTES)? != self.config
            || index_snapshot(source)? != self.index
            || crate::sha256::format_hex(&stream_file_sha256_bytes(&source.join(TOKENIZER))?)
                != self.tokenizer_digest
        {
            return Err(checkpoint_changed());
        }
        Ok(())
    }
}
