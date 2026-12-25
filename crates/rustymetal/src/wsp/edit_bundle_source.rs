//! Input planning shared by path-based patching and scored-descriptor export.

use super::io::{
    config_num_layers, config_weight_block_size, discover_shards_and_map, index_shards_and_map,
    read_config_num_layers, read_config_weight_block_size, stage_sidecar_file,
};
use super::staging::{stage_fd_cow_or_copy, stage_file_cow_or_copy};
use crate::json;
use crate::safetensors::{TensorInfo, parse_header_from_file};
use crate::wsp::tune_loop_checkpoint::{CONFIG, INDEX, ScoredCheckpoint, TOKENIZER};
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

pub(super) struct PatchSource<'a> {
    dir: &'a Path,
    scored: Option<&'a ScoredCheckpoint>,
    shard_names: Vec<String>,
    scored_ids: HashMap<String, usize>,
    pub weight_map: HashMap<String, String>,
    pub num_layers: Option<usize>,
    pub weight_block_size: Option<(usize, usize)>,
    headers: HashMap<String, (usize, HashMap<String, TensorInfo>)>,
}

type StagingFiles = (BTreeMap<String, PathBuf>, Vec<(String, PathBuf)>);

impl<'a> PatchSource<'a> {
    pub(super) fn open(dir: &'a Path, scored: Option<&'a ScoredCheckpoint>) -> Result<Self> {
        let mut scored_ids = HashMap::new();
        let (shard_names, weight_map, num_layers, weight_block_size) = if let Some(scored) = scored
        {
            let catalog = &scored.catalog;
            let mut names = Vec::with_capacity(catalog.shard_count());
            for i in 0..catalog.shard_count() {
                let name = catalog
                    .shard_path(i)
                    .and_then(Path::file_name)
                    .and_then(|n| n.to_str())
                    .ok_or_else(|| {
                        Error::Internal("wsp tune-loop: missing catalog shard name".into())
                    })?;
                scored_ids.insert(name.to_owned(), i);
                names.push(name.to_owned());
            }
            let weight_map = if let Some(index) = &scored.index {
                let (_, map) = index_shards_and_map(&json::parse_bytes(index)?, &dir.join(INDEX))?;
                for (tensor, shard) in &map {
                    if !catalog
                        .get(tensor)
                        .is_some_and(|t| names[t.shard_idx] == *shard)
                    {
                        return Err(Error::Format(format!(
                            "wsp tune-loop: index shard {shard:?} disagrees with the scored location for {tensor:?}"
                        )));
                    }
                }
                map
            } else {
                catalog
                    .names()
                    .filter_map(|n| {
                        catalog
                            .get(n)
                            .map(|t| (n.to_owned(), names[t.shard_idx].clone()))
                    })
                    .collect()
            };
            let config = json::parse_bytes(&scored.config)?;
            (
                names,
                weight_map,
                config_num_layers(&config),
                config_weight_block_size(&config, &dir.join(CONFIG))?,
            )
        } else {
            let (names, map) = discover_shards_and_map(dir)?;
            (
                names,
                map,
                read_config_num_layers(dir),
                read_config_weight_block_size(dir)?,
            )
        };
        Ok(Self {
            dir,
            scored,
            shard_names,
            scored_ids,
            weight_map,
            num_layers,
            weight_block_size,
            headers: HashMap::new(),
        })
    }

    pub(super) fn tensor(
        &mut self,
        shard: &str,
        name: &str,
    ) -> Result<Option<(usize, TensorInfo)>> {
        if let Some(scored) = self.scored {
            return Ok(scored.catalog.get(name).map(|t| {
                // Catalog construction checked that this is the header start plus info.begin.
                (
                    (t.file_offset - t.info.begin as u64) as usize,
                    t.info.clone(),
                )
            }));
        }
        if !self.headers.contains_key(shard) {
            let path = self.dir.join(shard);
            let p = std::fs::canonicalize(&path)
                .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
            let (ds, tensors, _) = parse_header_from_file(&p)?;
            self.headers.insert(
                shard.to_owned(),
                (
                    ds,
                    tensors.into_iter().map(|t| (t.name.clone(), t)).collect(),
                ),
            );
        }
        let (ds, tensors) = &self.headers[shard];
        Ok(tensors.get(name).cloned().map(|t| (*ds, t)))
    }

    pub(super) fn staging_files(&self, resolved_out: &Path) -> Result<StagingFiles> {
        let resolve = |p: &Path, kind: &str, name: &str| {
            let cs =
                std::fs::canonicalize(p).map_err(|e| Error::Io(format!("{}: {e}", p.display())))?;
            if cs.starts_with(resolved_out) {
                return Err(Error::InvalidArgument(format!(
                    "refusing in-place checkpoint overwrite: {kind} {name:?} resolves inside out_dir"
                )));
            }
            Ok(cs)
        };
        let mut shards = BTreeMap::new();
        for shard in &self.shard_names {
            let path = self.dir.join(shard);
            let input = if self.scored.is_some() {
                path
            } else {
                resolve(&path, "shard", shard.as_str())?
            };
            shards.insert(shard.clone(), input);
        }
        let mut aux = Vec::new();
        for entry in self
            .dir
            .read_dir()
            .map_err(|e| Error::Io(format!("{}: {e}", self.dir.display())))?
        {
            let entry = entry.map_err(|e| Error::Io(format!("{}: {e}", self.dir.display())))?;
            let fname = entry.file_name();
            let Some(name) = fname.to_str() else { continue };
            if name.starts_with('.')
                || shards.contains_key(name)
                || (self.scored.is_some() && matches!(name, CONFIG | INDEX | TOKENIZER))
            {
                continue;
            }
            let p = entry.path();
            if p.metadata().is_ok_and(|md| md.is_file()) {
                aux.push((name.to_owned(), resolve(&p, "file", name)?));
            }
        }
        aux.sort_by(|a, b| a.0.cmp(&b.0));
        Ok((shards, aux))
    }

    pub(super) fn stage_shard(
        &self,
        path: &Path,
        stage: (&Path, &File),
        name: &str,
        writable: bool,
        force_copy: bool,
        buf: &mut [u8],
    ) -> Result<PathBuf> {
        if let Some(scored) = self.scored {
            let file = scored.catalog.shard_file(self.scored_ids[name]);
            stage_fd_cow_or_copy(file, path, stage, name, writable, force_copy, buf)
        } else {
            stage_file_cow_or_copy(path, stage.0, stage.1, name, writable, force_copy, buf)
        }
    }

    pub(super) fn stage_aux(
        &self,
        aux: &[(String, PathBuf)],
        stage: (&Path, &File),
        force_copy: bool,
        buf: &mut [u8],
    ) -> Result<BTreeSet<String>> {
        let mut staged = BTreeSet::new();
        for (name, path) in aux {
            stage_file_cow_or_copy(path, stage.0, stage.1, name, false, force_copy, buf)?;
            staged.insert(name.clone());
        }
        if let Some(scored) = self.scored {
            stage_sidecar_file(stage.0, CONFIG, &scored.config, false)?;
            staged.insert(CONFIG.into());
            if let Some(index) = &scored.index {
                stage_sidecar_file(stage.0, INDEX, index, false)?;
                staged.insert(INDEX.into());
            }
            stage_fd_cow_or_copy(
                &scored.tokenizer,
                &self.dir.join(TOKENIZER),
                stage,
                TOKENIZER,
                false,
                force_copy,
                buf,
            )?;
            staged.insert(TOKENIZER.into());
        }
        Ok(staged)
    }
}
