use super::HostEmbedTable;
use super::keys::EMBED_NAME;
use super::open_plan::{UNAVAILABLE, supported_embed};
use super::{GgmlType, Gguf};
use crate::nn::{Embedding, Linear};
use crate::offload::OffloadWeightFormat;
use crate::{Error, Result};

pub(super) fn load_embedding(
    host: Option<HostEmbedTable>,
    f32_out: bool,
    resident: impl FnOnce() -> Result<Linear>,
) -> Result<Embedding> {
    match host {
        Some(table) => Ok(Embedding::host(table, f32_out)),
        None => Ok(Embedding::device(resident()?, f32_out)),
    }
}

impl Gguf {
    pub(super) fn host_embedding(
        &self,
        force: bool,
        rows: usize,
        cols: usize,
    ) -> Result<Option<HostEmbedTable>> {
        if !(force || self.embed_barrier_active) {
            return Ok(None);
        }
        let (embed, image) = self.lookup(EMBED_NAME)?;
        let (entry, path, offset) = self.tensor_file_offset(EMBED_NAME)?;
        if self.info("output.weight").is_none() {
            return Err(Error::InvalidArgument(super::open_plan::TIED.into()));
        }
        let (_, head_path, head_offset) = self.tensor_file_offset("output.weight")?;
        if path == head_path && offset == head_offset {
            return Err(Error::InvalidArgument(super::open_plan::TIED.into()));
        }
        if !supported_embed(embed) || entry.shape() != [rows, cols] {
            return Err(Error::InvalidArgument(UNAVAILABLE.into()));
        }
        let format = OffloadWeightFormat::from_ggml_type(embed.ty)
            .ok_or_else(|| Error::InvalidArgument(UNAVAILABLE.into()))?;
        let scales = if embed.ty == GgmlType::NVFP4 {
            self.tensor_scale(EMBED_NAME, rows, 1)?
        } else {
            Vec::new()
        };
        let (source, fallback) = image.ple_source(embed.offset, embed.offset + embed.nbytes)?;
        if !self.embed_barrier_active {
            eprintln!(
                "warning: {}: token_embd.weight was opened without a host barrier; reopen via Gguf::open_with_options to reclaim Metal window residency",
                path.display(),
            );
        }
        if fallback {
            eprintln!(
                "warning: {}: token_embd.weight mmap unavailable; reading {} bytes into host memory",
                path.display(),
                embed.nbytes,
            );
        }
        HostEmbedTable::new(source, rows, cols, format, scales).map(Some)
    }
}
