//! Streaming sharded safetensors writer ([`ShardedSafetensorsWriter`], zero GPU / zero `mmap`).
//!
//! Packs ordered [`RawTensorSpec`] entries greedily into `1..=99_999` shards bounded by
//! `max_shard_bytes` (`[1 MiB, 64 GiB]`), writes 8-byte space-padded JSON headers through a
//! `4 MiB` `BufWriter` with `O(1)` open file descriptors, and commits atomically via
//! `model.safetensors.index.json` last (for `N >= 2`) or `model.safetensors` (for `N == 1`).

use super::hf_files::INDEX_FILE;
use super::publish::publish_with_journal_rollback;
#[cfg(test)]
use super::publish::FailPublishAt;
use super::writer::{
    DEFAULT_MAX_SHARD_BYTES, MAX_SHARD_BYTES, MAX_SHARDS, MIN_SHARD_BYTES, RawTensorSpec,
    SINGLE_SHARD_FILE, StagedFile, WRITE_BUF_BYTES, build_padded_header, check_interrupt,
    collect_input_identities, create_staged_file, scan_output_dir, validate_output_dir,
    validate_specs,
};
use crate::json::Json;
use crate::{Error, Result};
use kernels::metal::sys::fs::{self, FileId};
use std::collections::{BTreeMap, HashSet};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

/// Options for [`ShardedSafetensorsWriter::create`].
#[derive(Clone, Debug)]
pub struct ShardedWriteOptions {
    /// Maximum payload bytes per shard (`[1 MiB, 64 GiB]`, default `5 GiB`).
    pub max_shard_bytes: u64,
    /// Allow overwriting existing `model*.safetensors` / `model.safetensors.index.json` files.
    pub overwrite: bool,
    /// Optional `__metadata__` string pairs written to every shard header.
    pub metadata: Vec<(String, String)>,
    /// Input file paths that output files must never collide with.
    pub input_files: Vec<PathBuf>,
    /// Additional open input `FileId`s that output files must never collide with.
    pub input_file_ids: Vec<FileId>,
}

impl Default for ShardedWriteOptions {
    fn default() -> Self {
        Self {
            max_shard_bytes: DEFAULT_MAX_SHARD_BYTES,
            overwrite: false,
            metadata: Vec::new(),
            input_files: Vec::new(),
            input_file_ids: Vec::new(),
        }
    }
}

/// Summary returned by [`ShardedSafetensorsWriter::finish`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShardedWriteReport {
    /// Committed shard paths in shard order (`model.safetensors` or `model-00001-of-...`).
    pub shard_paths: Vec<PathBuf>,
    /// Committed `model.safetensors.index.json` path when `shard_paths.len() >= 2`.
    pub index_path: Option<PathBuf>,
    /// Total raw tensor payload bytes written across all shards.
    pub total_tensor_bytes: u64,
    /// Number of tensors written.
    pub tensor_count: usize,
}

struct ShardPlan {
    final_name: String,
    header_bytes: Vec<u8>,
    tensor_indices: Vec<usize>,
}

struct ActiveTensor {
    name: String,
    expected: u64,
    written: u64,
}

struct ActiveShardWriter {
    shard_idx: usize,
    writer: BufWriter<File>,
    remaining_tensors: usize,
}

/// Streaming, zero-GPU, crash-safe sharded safetensors writer.
pub struct ShardedSafetensorsWriter {
    out_dir: PathBuf,
    overwrite: bool,
    specs: Vec<RawTensorSpec>,
    sizes: Vec<u64>,
    total_tensor_bytes: u64,
    shards: Vec<ShardPlan>,
    tensor_shard: Vec<usize>,
    staged_shards: Vec<StagedFile>,
    staged_index: Option<StagedFile>,
    existing_owned: BTreeMap<String, (PathBuf, FileId)>,
    input_ids: HashSet<FileId>,
    input_canon: HashSet<PathBuf>,
    active_writer: Option<ActiveShardWriter>,
    active_tensor: Option<ActiveTensor>,
    next_tensor: usize,
    poisoned: bool,
    #[cfg(test)]
    fail_publish_at: Option<FailPublishAt>,
}

fn plan_shards(
    specs: &[RawTensorSpec],
    sizes: &[u64],
    max_shard_bytes: u64,
    metadata: &[(String, String)],
) -> Result<(Vec<ShardPlan>, Vec<usize>)> {
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cur: Vec<usize> = Vec::new();
    let mut cur_bytes = 0u64;
    for (i, &sz) in sizes.iter().enumerate() {
        if !cur.is_empty() && cur_bytes.saturating_add(sz) > max_shard_bytes {
            groups.push(cur);
            cur = Vec::new();
            cur_bytes = 0;
        }
        cur.push(i);
        cur_bytes = cur_bytes.saturating_add(sz);
    }
    if !cur.is_empty() {
        groups.push(cur);
    }
    let n = groups.len();
    if n > MAX_SHARDS {
        return Err(Error::InvalidArgument(format!(
            "safetensors write: shard count {n} exceeds maximum {MAX_SHARDS}"
        )));
    }
    let mut plans = Vec::with_capacity(n);
    let mut tensor_shard = vec![0usize; specs.len()];
    for (si, idxs) in groups.into_iter().enumerate() {
        let final_name = if n == 1 {
            SINGLE_SHARD_FILE.to_string()
        } else {
            format!("model-{:05}-of-{n:05}.safetensors", si + 1)
        };
        let header_bytes = build_padded_header(specs, sizes, &idxs, metadata)?;
        for &ti in &idxs {
            tensor_shard[ti] = si;
        }
        plans.push(ShardPlan {
            final_name,
            header_bytes,
            tensor_indices: idxs,
        });
    }
    Ok((plans, tensor_shard))
}

fn build_index_json(
    specs: &[RawTensorSpec],
    shards: &[ShardPlan],
    total_tensor_bytes: u64,
) -> Vec<u8> {
    let mut weight_map: BTreeMap<&str, &str> = BTreeMap::new();
    for shard in shards {
        for &ti in &shard.tensor_indices {
            weight_map.insert(specs[ti].name.as_str(), shard.final_name.as_str());
        }
    }
    let wm_entries: Vec<(String, Json)> = weight_map
        .into_iter()
        .map(|(k, v)| (k.to_string(), Json::String(v.to_string())))
        .collect();
    let meta = vec![("total_size".to_string(), Json::from_u64(total_tensor_bytes))];
    let root = vec![
        ("metadata".to_string(), Json::Object(meta)),
        ("weight_map".to_string(), Json::Object(wm_entries)),
    ];
    Json::Object(root).to_json().into_bytes()
}

impl ShardedSafetensorsWriter {
    /// Validate all pre-write invariants and prepare a streaming sharded writer in `out_dir`.
    /// No files are created until [`Self::begin_tensor`] writes the first shard.
    pub fn create(
        out_dir: impl AsRef<Path>,
        specs: Vec<RawTensorSpec>,
        opts: ShardedWriteOptions,
    ) -> Result<Self> {
        let out_dir = out_dir.as_ref().to_path_buf();
        if opts.max_shard_bytes < MIN_SHARD_BYTES || opts.max_shard_bytes > MAX_SHARD_BYTES {
            return Err(Error::InvalidArgument(format!(
                "safetensors write: --max-shard-bytes must be in [{MIN_SHARD_BYTES}, {MAX_SHARD_BYTES}]"
            )));
        }
        let (sizes, total_tensor_bytes) = validate_specs(&specs)?;
        let (shards, tensor_shard) =
            plan_shards(&specs, &sizes, opts.max_shard_bytes, &opts.metadata)?;

        let _dir_fd = validate_output_dir(&out_dir, true)?;
        let mut planned_targets: HashSet<String> =
            shards.iter().map(|s| s.final_name.clone()).collect();
        if shards.len() >= 2 {
            planned_targets.insert(INDEX_FILE.to_string());
        }
        let (input_ids, input_canon) =
            collect_input_identities(&opts.input_files, &opts.input_file_ids);
        let existing_owned = scan_output_dir(
            &out_dir,
            &planned_targets,
            &input_ids,
            &input_canon,
            opts.overwrite,
            true,
        )?;
        check_interrupt()?;

        Ok(Self {
            out_dir,
            overwrite: opts.overwrite,
            specs,
            sizes,
            total_tensor_bytes,
            shards,
            tensor_shard,
            staged_shards: Vec::new(),
            staged_index: None,
            existing_owned,
            input_ids,
            input_canon,
            active_writer: None,
            active_tensor: None,
            next_tensor: 0,
            poisoned: false,
            #[cfg(test)]
            fail_publish_at: None,
        })
    }

    /// Number of planned shards (`1` for single-file `model.safetensors`, `>= 2` for indexed shards).
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    /// Planned final shard filenames in order.
    pub fn planned_shard_names(&self) -> Vec<&str> {
        self.shards.iter().map(|s| s.final_name.as_str()).collect()
    }

    #[cfg(test)]
    pub(crate) fn set_fail_publish_at(&mut self, hook: FailPublishAt) {
        self.fail_publish_at = Some(hook);
    }

    #[cfg(test)]
    pub(crate) fn staged_shard_paths(&self) -> Vec<PathBuf> {
        self.staged_shards.iter().map(|s| s.tmp_path.clone()).collect()
    }

    #[cfg(test)]
    pub(crate) fn stage_index_for_test(&mut self) -> Result<Option<PathBuf>> {
        if self.staged_index.is_none() {
            self.stage_index_file()?;
        }
        Ok(self.staged_index.as_ref().map(|s| s.tmp_path.clone()))
    }

    fn check_ready(&mut self) -> Result<()> {
        if self.poisoned {
            return Err(Error::InvalidArgument(
                "safetensors write: writer is poisoned after a prior error".into(),
            ));
        }
        if let Err(e) = check_interrupt() {
            self.poisoned = true;
            return Err(e);
        }
        Ok(())
    }

    fn ensure_shard_open(&mut self, shard_idx: usize) -> Result<()> {
        if self.active_writer.as_ref().is_some_and(|w| w.shard_idx == shard_idx) {
            return Ok(());
        }
        let plan = &self.shards[shard_idx];
        let (staged, file) = match create_staged_file(&self.out_dir, &plan.final_name) {
            Ok(v) => v,
            Err(e) => {
                self.poisoned = true;
                return Err(e);
            }
        };
        let tmp_path = staged.tmp_path.clone();
        self.staged_shards.push(staged);
        let mut writer = BufWriter::with_capacity(WRITE_BUF_BYTES, file);
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", tmp_path.display()));
        if let Err(e) = writer
            .write_all(&(plan.header_bytes.len() as u64).to_le_bytes())
            .and_then(|()| writer.write_all(&plan.header_bytes))
            .map_err(io)
        {
            self.poisoned = true;
            return Err(e);
        }
        self.active_writer = Some(ActiveShardWriter {
            shard_idx,
            writer,
            remaining_tensors: plan.tensor_indices.len(),
        });
        Ok(())
    }

    fn close_active_shard(&mut self) -> Result<()> {
        let Some(mut active) = self.active_writer.take() else {
            return Ok(());
        };
        let staged = &mut self.staged_shards[active.shard_idx];
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", staged.tmp_path.display()));
        if let Err(e) = active.writer.flush().map_err(io) {
            self.poisoned = true;
            return Err(e);
        }
        if let Err(e) = active.writer.get_ref().sync_all().map_err(io) {
            self.poisoned = true;
            return Err(e);
        }
        match fs::file_id(active.writer.get_ref()).map_err(io) {
            Ok(id) => staged.file_id = id,
            Err(e) => {
                self.poisoned = true;
                return Err(e);
            }
        }
        drop(active.writer);
        Ok(())
    }

    /// Begin streaming the next planned tensor `name`. Returns its exact expected byte count.
    pub fn begin_tensor(&mut self, name: &str) -> Result<u64> {
        self.check_ready()?;
        if self.active_tensor.is_some() {
            self.poisoned = true;
            return Err(Error::InvalidArgument(
                "safetensors write: previous tensor was not ended before begin_tensor".into(),
            ));
        }
        let Some(spec) = self.specs.get(self.next_tensor) else {
            self.poisoned = true;
            return Err(Error::InvalidArgument(
                "safetensors write: all planned tensors have already been written".into(),
            ));
        };
        if spec.name != name {
            self.poisoned = true;
            return Err(Error::InvalidArgument(format!(
                "safetensors write: expected next tensor \"{}\", got \"{name}\"",
                spec.name
            )));
        }
        let shard_idx = self.tensor_shard[self.next_tensor];
        let expected = self.sizes[self.next_tensor];
        self.ensure_shard_open(shard_idx)?;
        self.active_tensor = Some(ActiveTensor {
            name: name.to_string(),
            expected,
            written: 0,
        });
        Ok(expected)
    }

    /// Write the next raw byte chunk of the active tensor.
    pub fn write_chunk(&mut self, bytes: &[u8]) -> Result<()> {
        self.check_ready()?;
        let Some(active) = self.active_tensor.as_mut() else {
            self.poisoned = true;
            return Err(Error::InvalidArgument(
                "safetensors write: write_chunk called without active begin_tensor".into(),
            ));
        };
        let next_written = active
            .written
            .checked_add(bytes.len() as u64)
            .ok_or_else(|| {
                self.poisoned = true;
                Error::InvalidArgument(format!(
                    "safetensors write: tensor \"{}\" byte count overflows u64",
                    active.name
                ))
            })?;
        if next_written > active.expected {
            let err = Error::InvalidArgument(format!(
                "safetensors write: tensor \"{}\" byte count mismatch (expected {}, wrote {next_written})",
                active.name, active.expected
            ));
            self.poisoned = true;
            return Err(err);
        }
        if !bytes.is_empty() {
            let Some(sw) = self.active_writer.as_mut() else {
                self.poisoned = true;
                return Err(Error::Internal(
                    "safetensors write: missing active shard writer".into(),
                ));
            };
            let tmp_path = &self.staged_shards[sw.shard_idx].tmp_path;
            if let Err(e) = sw
                .writer
                .write_all(bytes)
                .map_err(|e| Error::Io(format!("{}: {e}", tmp_path.display())))
            {
                self.poisoned = true;
                return Err(e);
            }
            active.written = next_written;
        }
        Ok(())
    }

    /// Finish the active tensor, verifying exact byte count and flushing/syncing a completed shard.
    pub fn end_tensor(&mut self) -> Result<()> {
        self.check_ready()?;
        let Some(active) = self.active_tensor.take() else {
            self.poisoned = true;
            return Err(Error::InvalidArgument(
                "safetensors write: end_tensor called without active begin_tensor".into(),
            ));
        };
        if active.written != active.expected {
            self.poisoned = true;
            return Err(Error::InvalidArgument(format!(
                "safetensors write: tensor \"{}\" byte count mismatch (expected {}, wrote {})",
                active.name, active.expected, active.written
            )));
        }
        self.next_tensor += 1;
        let close_now = if let Some(sw) = self.active_writer.as_mut() {
            sw.remaining_tensors = sw.remaining_tensors.saturating_sub(1);
            sw.remaining_tensors == 0
        } else {
            false
        };
        if close_now {
            self.close_active_shard()?;
        }
        Ok(())
    }

    /// Convenience helper: stream a complete tensor payload in one call.
    pub fn write_tensor(&mut self, name: &str, bytes: &[u8]) -> Result<()> {
        self.begin_tensor(name)?;
        self.write_chunk(bytes)?;
        self.end_tensor()
    }

    fn stage_index_file(&mut self) -> Result<()> {
        if self.shards.len() < 2 {
            return Ok(());
        }
        let json_bytes = build_index_json(&self.specs, &self.shards, self.total_tensor_bytes);
        let (mut staged, file) = match create_staged_file(&self.out_dir, INDEX_FILE) {
            Ok(v) => v,
            Err(e) => {
                self.poisoned = true;
                return Err(e);
            }
        };
        let io = |e: std::io::Error| Error::Io(format!("{}: {e}", staged.tmp_path.display()));
        let mut w = BufWriter::new(file);
        if let Err(e) = w
            .write_all(&json_bytes)
            .and_then(|()| w.flush())
            .and_then(|()| w.get_ref().sync_all())
            .map_err(io)
        {
            self.staged_index = Some(staged);
            self.poisoned = true;
            return Err(e);
        }
        match fs::file_id(w.get_ref()).map_err(io) {
            Ok(id) => staged.file_id = id,
            Err(e) => {
                self.staged_index = Some(staged);
                self.poisoned = true;
                return Err(e);
            }
        }
        drop(w);
        self.staged_index = Some(staged);
        Ok(())
    }

    /// Verify all tensors are written, stage & sync the index (if `N >= 2`), revalidate all
    /// identities, and atomically publish shards + index.
    pub fn finish(mut self) -> Result<ShardedWriteReport> {
        self.check_ready()?;
        if self.active_tensor.is_some() {
            self.poisoned = true;
            return Err(Error::InvalidArgument(
                "safetensors write: active tensor was not ended before finish".into(),
            ));
        }
        if self.next_tensor != self.specs.len() {
            self.poisoned = true;
            return Err(Error::InvalidArgument(format!(
                "safetensors write: only {} of {} planned tensors written before finish",
                self.next_tensor,
                self.specs.len()
            )));
        }
        if self.active_writer.is_some() {
            self.close_active_shard()?;
        }
        if self.staged_shards.len() != self.shards.len() {
            self.poisoned = true;
            return Err(Error::Internal(
                "safetensors write: staged shard count mismatch".into(),
            ));
        }

        // Stage & sync index BEFORE any shard rename so pre-commit identity checks cover everything.
        if self.staged_index.is_none() {
            self.stage_index_file()?;
        }

        #[cfg(test)]
        let fail_at = self.fail_publish_at;

        publish_with_journal_rollback(
            &self.out_dir,
            &mut self.staged_shards,
            &mut self.staged_index,
            &self.existing_owned,
            &self.input_ids,
            &self.input_canon,
            self.overwrite,
            #[cfg(test)]
            fail_at,
        )?;

        let shard_paths = self
            .shards
            .iter()
            .map(|s| self.out_dir.join(&s.final_name))
            .collect();
        let index_path = (self.shards.len() >= 2).then(|| self.out_dir.join(INDEX_FILE));
        Ok(ShardedWriteReport {
            shard_paths,
            index_path,
            total_tensor_bytes: self.total_tensor_bytes,
            tensor_count: self.specs.len(),
        })
    }
}

impl Drop for ShardedSafetensorsWriter {
    fn drop(&mut self) {
        // Close any open handle first so Windows unlinks cleanly.
        let _ = self.active_writer.take();
        for s in self.staged_shards.iter().chain(self.staged_index.iter()) {
            if !s.active {
                continue;
            }
            if fs::path_file_id_nofollow(&s.tmp_path).ok() == Some(s.file_id) {
                let _ = std::fs::remove_file(&s.tmp_path);
            }
        }
    }
}
