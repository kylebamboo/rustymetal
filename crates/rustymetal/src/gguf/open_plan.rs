//! A validated split tensor directory and the placement used before binding weights.

use super::keys::{ARCHITECTURE, EMBED_NAME};
use super::{Arch, Gguf, GgufLoadOptions, Header, TensorInfo, Value, header_usize, parse, split};
use crate::filemap::{FileImage, OpenBarrier, format_err, open_file_nonblocking};
use crate::moe_store::gguf_load::{PlanningFacts, gguf_open_placement, planning_facts, resident_tensor_bytes};
use crate::offload::{OffloadOptions, OffloadRung, OffloadWeightFormat};
use crate::{Device, Error, Result};
use kernels::metal::sys::fs::{FileStamp, file_stamp};
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) const TIED: &str =
    "--offload-embed requires untied GGUF embeddings (separate output.weight)";
pub(crate) const UNAVAILABLE: &str =
    "--offload-embed is unavailable for this model or embedding type";
pub const EMBED_REQUIRES_GGUF: &str = "--offload-embed requires a GGUF decoder model";

pub(crate) fn is_mtp_tensor(name: &str, physical_layers: usize, block_count: usize) -> bool {
    name.starts_with("mtp.")
        || name.starts_with("nextn.")
        || name
            .strip_prefix("blk.")
            .and_then(|s| s.split_once('.'))
            .and_then(|(block, _)| block.parse::<usize>().ok())
            .is_some_and(|block| (physical_layers..block_count).contains(&block))
}

#[derive(Debug, Clone, Copy)]
enum EmbedEligibility {
    Untied,
    Tied,
    Unsupported,
}

impl EmbedEligibility {
    fn check(self) -> Result<()> {
        match self {
            Self::Untied => Ok(()),
            Self::Tied => Err(Error::InvalidArgument(TIED.into())),
            Self::Unsupported => Err(Error::InvalidArgument(UNAVAILABLE.into())),
        }
    }
}

#[derive(Debug)]
struct Shard {
    path: PathBuf,
    stamp: FileStamp,
    data_start: usize,
    tensors: std::ops::Range<usize>,
}

fn open_file(path: &Path) -> Result<(File, FileStamp)> {
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let file = open_file_nonblocking(path).map_err(io)?;
    let meta = file.metadata().map_err(io)?;
    if !meta.is_file() {
        return Err(format_err(path, "expected a regular GGUF file"));
    }
    let stamp = file_stamp(&file).map_err(io)?;
    Ok((file, stamp))
}

fn read_shard(path: &Path) -> Result<(Header, FileStamp)> {
    let (mut file, stamp) = open_file(path)?;
    let (header, _) = split::read_header_directory(&mut file, path, split::MAX_GGUF_HEADER_BYTES)?;
    let after = file_stamp(&file)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if stamp != after {
        return Err(format_err(path, "GGUF changed during header validation"));
    }
    Ok((header, stamp))
}

/// Structurally validated primary descriptors for metadata-only model discovery.
#[doc(hidden)]
pub struct GgufPrimaryHeader {
    path: PathBuf,
    header: Header,
    stamp: FileStamp,
}

impl GgufPrimaryHeader {
    pub fn read(path: &Path) -> Result<Self> {
        let (header, stamp) = read_shard(path)?;
        Ok(Self {
            path: path.to_owned(),
            header,
            stamp,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn into_open_plan(self, offload: &OffloadOptions) -> Result<GgufHeaderPlan> {
        GgufHeaderPlan::from_primary(self, offload)
    }
}

#[derive(Debug)]
struct Directory {
    header: Header,
    embed_eligibility: EmbedEligibility,
    external_ple_bytes: Option<u64>,
    shards: Vec<Shard>,
    tensor_shard: Vec<usize>,
    physical_layers: usize,
    block_count: usize,
}

/// GGUF headers validated before any weight mapping or device initialization.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct GgufHeaderPlan(Arc<Directory>);

#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct GgufPlacement {
    pub load: GgufLoadOptions,
    pub offload_embed: bool,
    pub metal_weight_bytes: u64,
    pub(crate) kv_reserve_bytes: Option<u64>,
    pub(crate) budget_override_bytes: Option<u64>,
    pub(crate) moe: Option<Arc<crate::moe_store::gguf_load::PlannedMoeOffload>>,
}

fn embed_eligibility(primary: &Header, shards: &[(Header, FileStamp, PathBuf)]) -> EmbedEligibility {
    let find = |name: &str| {
        shards.iter().enumerate().find_map(|(idx, (h, _, _))| {
            h.tensors.iter().find(|t| t.name == name).map(|t| (idx, t))
        })
    };
    let Some((embed_shard, embed)) = find(EMBED_NAME) else {
        return EmbedEligibility::Unsupported;
    };
    let Some((head_shard, head)) = find("output.weight") else {
        return EmbedEligibility::Tied;
    };
    if (head_shard, head.offset) == (embed_shard, embed.offset) {
        return EmbedEligibility::Tied;
    }
    let arch = primary
        .get(ARCHITECTURE)
        .and_then(Value::as_str)
        .unwrap_or_default();
    if Arch::check_supported(arch).is_err()
        || !supported_embed(embed)
        || embed.shape() != head.shape()
        || head.nbytes == 0
    {
        return EmbedEligibility::Unsupported;
    }
    EmbedEligibility::Untied
}

pub(super) fn supported_embed(tensor: &TensorInfo) -> bool {
    matches!(tensor.shape().as_slice(), &[rows, cols] if rows != 0 && cols != 0)
        && matches!(
            OffloadWeightFormat::from_ggml_type(tensor.ty),
            Some(
                OffloadWeightFormat::Dense(
                    crate::Dtype::F16 | crate::Dtype::BF16 | crate::Dtype::F32
                ) | OffloadWeightFormat::Gguf(_)
            )
        )
}

impl GgufHeaderPlan {
    pub(crate) fn inspect(path: &Path) -> Result<Self> {
        Self::read(path, &OffloadOptions::default())
    }

    /// Zero-mmap header inspection and default placement for `path` using caller `facts`.
    pub(crate) fn inspect_default_placement(
        path: &Path,
        device: Device,
        facts: &PlanningFacts,
    ) -> Result<(Self, GgufPlacement)> {
        let offload = OffloadOptions::default();
        let plan = Self::read(path, &offload)?;
        let placement = plan.placement_with_mtp_for_facts(
            device,
            GgufLoadOptions::default(),
            &offload,
            None,
            None,
            None,
            false,
            facts,
        )?;
        Ok((plan, placement))
    }

    /// Zero-mmap header inspection with forced all-resident placement (`OffloadMode::None`,
    /// `offload_embed = false`) for detached SAC GGUF billing, matching real SAC GGUF loaders
    /// that keep untied embeddings resident.
    pub(crate) fn inspect_resident_placement(
        path: &Path,
        device: Device,
        facts: &PlanningFacts,
    ) -> Result<(Self, GgufPlacement)> {
        let offload = OffloadOptions {
            mode: crate::offload::OffloadMode::None,
            ..OffloadOptions::default()
        };
        let plan = Self::read(path, &offload)?;
        let placement = plan.placement_with_mtp_for_facts(
            device,
            GgufLoadOptions::default(),
            &offload,
            None,
            None,
            None,
            false,
            facts,
        )?;
        Ok((plan, placement))
    }

    /// Scan all descriptors before checking eligibility or validating payload extents.
    pub fn read(path: &Path, offload: &OffloadOptions) -> Result<Self> {
        if offload.offload_embed && !is_gguf(path) {
            return Err(Error::InvalidArgument(EMBED_REQUIRES_GGUF.into()));
        }
        GgufPrimaryHeader::read(path)?.into_open_plan(offload)
    }

    fn from_primary(primary: GgufPrimaryHeader, offload: &OffloadOptions) -> Result<Self> {
        let GgufPrimaryHeader {
            path,
            header: primary,
            stamp,
        } = primary;
        let path = path.as_path();
        let (count, mut total) = split::primary_split_meta(path, &primary)?;
        let count = count.unwrap_or(1);
        if count > split::MAX_PRECHECK_SPLIT_SHARDS {
            return Err(format_err(path, "GGUF split.count exceeds 1024"));
        }
        let external_ple = !offload.ple_shards().is_empty();
        let (overrides, external_ple_bytes) = if external_ple {
            let (names, bytes) = crate::ple_store::read_ple_override_names(offload)?;
            (Some(names), Some(bytes))
        } else {
            (None, None)
        };
        let mut headers = vec![(primary, stamp, path.to_owned())];
        let mut missing = None;
        let mut skipped = 0;
        let mut names = std::collections::HashSet::new();
        let mut name_bytes = 0;
        for t in &headers[0].0.tensors {
            split::insert_split_name(&mut names, &mut name_bytes, t.name.clone())?;
        }
        if count > 1 {
            for (i, shard) in split::split_siblings(path, count)? {
                if !shard.exists() {
                    if overrides.is_some() {
                        missing = missing.or(Some(i + 1));
                        continue;
                    }
                    return Err(split::missing_shard(&shard, i, count));
                }
                let (mut header, stamp) = read_shard(&shard)?;
                split::validate_sibling_split_meta(&shard, &header, i, count, &mut total)?;
                for t in &header.tensors {
                    split::insert_split_name(&mut names, &mut name_bytes, t.name.clone())?;
                }
                if let Some(ov) = &overrides
                    && !header.tensors.is_empty()
                    && header.tensors.iter().all(|t| {
                        crate::ple_store::ple_only_tensor_table_id(&t.name)
                            .is_some_and(|id| ov.contains_key(&id))
                    })
                {
                    parse::validate_payload(&mut header, stamp.len as usize)
                        .map_err(|m| format_err(&shard, m))?;
                    skipped += header.tensors.len();
                    continue;
                }
                header.metadata.clear();
                headers.push((header, stamp, shard));
            }
        }
        let eligibility = embed_eligibility(&headers[0].0, &headers);
        if let (Some(missing), Some(ov)) = (missing, overrides) {
            let known: Vec<_> = headers
                .iter()
                .flat_map(|(h, _, _)| h.tensors.iter().cloned())
                .collect();
            crate::ple_store::validate_absent_ple_split_names(
                missing,
                count,
                total.map(|n| n.saturating_sub(skipped)),
                &known,
                ov.values().map(|(name, scale)| (name.as_str(), *scale)),
            )?;
        } else {
            split::check_split_total(total, names.len(), count)?;
        }
        if offload.offload_embed {
            eligibility.check()?;
        }
        for (header, stamp, shard) in &mut headers {
            parse::validate_payload(header, stamp.len as usize)
                .map_err(|m| format_err(shard, m))?;
        }
        let (arch, block_count, mtp_count) = {
            let primary = &headers[0].0;
            let arch = primary
                .get(ARCHITECTURE)
                .and_then(Value::as_str)
                .unwrap_or_default();
            (
                arch,
                header_usize(primary, &format!("{arch}.block_count"))?.unwrap_or(0),
                header_usize(primary, &format!("{arch}.nextn_predict_layers"))?.unwrap_or(0),
            )
        };
        let physical_layers = block_count
            .checked_sub(mtp_count)
            .filter(|&n| mtp_count == 0 || n > 0)
            .ok_or_else(|| {
                format_err(
                    path,
                    format!("{arch}.block_count must exceed nextn_predict_layers"),
                )
            })?;
        let mut header = Header {
            metadata: std::mem::take(&mut headers[0].0.metadata),
            tensors: Vec::new(),
            ..headers[0].0.clone()
        };
        let mut shards = Vec::with_capacity(headers.len());
        let mut tensor_shard = Vec::new();
        for (mut shard, stamp, path) in headers {
            let first = header.tensors.len();
            tensor_shard.resize(first + shard.tensors.len(), shards.len());
            header.tensors.append(&mut shard.tensors);
            shards.push(Shard {
                path,
                stamp,
                data_start: shard.data_start,
                tensors: first..header.tensors.len(),
            });
        }
        Ok(Self(Arc::new(Directory {
            header,
            embed_eligibility: eligibility,
            external_ple_bytes,
            shards,
            tensor_shard,
            physical_layers,
            block_count,
        })))
    }

    pub fn header(&self) -> &Header {
        &self.0.header
    }

    pub(crate) fn ple_table_bytes(&self) -> u64 {
        self.0.external_ple_bytes.unwrap_or_else(|| super::model::inline_ple_table_bytes(self.header().tensors.iter()))
    }

    pub fn path(&self) -> &Path {
        &self.0.shards[0].path
    }

    pub(crate) fn fingerprint_shards(
        &self,
    ) -> impl Iterator<Item = (&Path, u64, usize, &[TensorInfo])> {
        self.0.shards.iter().map(|s| {
            (
                s.path.as_path(),
                s.stamp.len,
                s.data_start,
                &self.header().tensors[s.tensors.clone()],
            )
        })
    }

    pub fn untied_embed_bytes(&self) -> u64 {
        let (Some(embed), Some(head)) = (
            self.header().tensors.iter().find(|t| t.name == EMBED_NAME),
            self.header()
                .tensors
                .iter()
                .find(|t| t.name == "output.weight"),
        ) else {
            return 0;
        };
        let arch = self
            .header()
            .get(ARCHITECTURE)
            .and_then(Value::as_str)
            .unwrap_or_default();
        if Arch::check_supported(arch).is_ok()
            && supported_embed(embed)
            && embed.shape() == head.shape()
            && head.nbytes != 0
        {
            resident_tensor_bytes(embed)
        } else {
            0
        }
    }

    pub(crate) fn embed_file_bytes(&self) -> u64 {
        self.header().tensors.iter().find(|t| t.name == EMBED_NAME).map_or(0, |t| t.nbytes as u64)
    }

    pub(crate) fn is_mtp(&self, name: &str) -> bool {
        is_mtp_tensor(name, self.0.physical_layers, self.0.block_count)
    }

    fn gguf(&self, device: Device, placement: &GgufPlacement, images: Vec<FileImage>) -> Gguf {
        let header = self.header().clone();
        let by_key = header
            .metadata
            .iter()
            .enumerate()
            .map(|(i, (k, _))| (k.clone(), i))
            .collect();
        let by_name: HashMap<_, _> = header
            .tensors
            .iter()
            .enumerate()
            .map(|(i, t)| (t.name.clone(), i))
            .collect();
        Gguf {
            header,
            images,
            shard_files: self
                .0
                .shards
                .iter()
                .map(|s| (s.path.clone(), s.data_start))
                .collect(),
            tensor_shard: self.0.tensor_shard.clone(),
            by_key,
            by_name,
            device,
            mtp_skipped: placement.load.skip_mtp,
            embed_barrier_active: placement.offload_embed,
            physical_layers: self.0.physical_layers,
            block_count: self.0.block_count,
        }
    }

    pub(crate) fn open(
        &self,
        device: Device,
        placement: &GgufPlacement,
        max: usize,
    ) -> Result<Gguf> {
        if placement.offload_embed {
            self.0.embed_eligibility.check()?;
        }
        let mut images = Vec::with_capacity(self.0.shards.len());
        for shard in &self.0.shards {
            let (mut file, stamp) = open_file(&shard.path)?;
            if shard.stamp != stamp {
                return Err(format_err(
                    &shard.path,
                    "GGUF changed after header validation",
                ));
            }
            let mut spans = Vec::new();
            let mut barriers = Vec::new();
            for t in &self.header().tensors[shard.tensors.clone()] {
                let (b, e) = (t.offset, t.offset + t.nbytes);
                if placement.load.skip_mtp && self.is_mtp(&t.name) {
                    barriers.push(OpenBarrier::skip(b, e));
                } else if (placement.offload_embed && t.name == EMBED_NAME)
                    || crate::ple_store::is_ple_table_tensor_name(&t.name)
                {
                    barriers.push(OpenBarrier::host_table(b, e));
                } else {
                    spans.push((b, e));
                }
            }
            let image = FileImage::open_prepared(
                &shard.path,
                &mut file,
                max,
                stamp.len as usize,
                shard.data_start,
                &spans,
                &barriers,
            )?;
            images.push(image);
        }
        let g = self.gguf(device, placement, images);
        if crate::filemap::prefetch_weight_files() {
            g.prefetch_weights();
        }
        Ok(g)
    }
}

pub(crate) fn is_gguf(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

impl Gguf {
    /// Open a GGUF after selecting host embedding placement and inline MTP fences.
    pub fn open_with_options(
        path: impl AsRef<Path>,
        device: Device,
        load: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        budget_override_bytes: Option<u64>,
    ) -> Result<Self> {
        let plan = GgufHeaderPlan::read(path.as_ref(), offload)?;
        let placement = plan.placement(
            device,
            load,
            offload,
            kv_reserve_bytes,
            budget_override_bytes,
        )?;
        Self::open_planned(&plan, device, &placement)
    }

    #[doc(hidden)]
    pub fn open_planned(
        plan: &GgufHeaderPlan,
        device: Device,
        placement: &GgufPlacement,
    ) -> Result<Self> {
        let max = crate::context()?.device.max_buffer_length();
        plan.open(device, placement, max)
    }

    /// Load an image using the same options and reservation that selected its placement.
    #[doc(hidden)]
    pub fn load_planned_model(
        &self,
        placement: &GgufPlacement,
        offload: &OffloadOptions,
    ) -> Result<crate::nn::LlamaModel> {
        self.load_model_with_placement(
            placement.load,
            offload,
            placement.kv_reserve_bytes,
            placement.budget_override_bytes,
            placement.moe.as_deref(),
        )
    }

    /// File-relative device window offsets and lengths, indexed by opened shard.
    #[doc(hidden)]
    pub fn weight_window_ranges(&self) -> Vec<Vec<(usize, usize)>> {
        self.images.iter().map(FileImage::window_ranges).collect()
    }

    /// Whether this image excludes all bundled MTP ranges.
    pub fn mtp_skipped(&self) -> bool {
        self.mtp_skipped
    }

    /// Whether the token embedding has a host-only file barrier.
    pub fn embed_barrier_active(&self) -> bool {
        self.embed_barrier_active
    }
}

impl GgufHeaderPlan {
    pub(crate) fn metadata_view(&self, device: Device) -> Gguf {
        let placement = GgufPlacement {
            load: GgufLoadOptions::default(),
            offload_embed: false,
            metal_weight_bytes: 0,
            kv_reserve_bytes: None,
            budget_override_bytes: None,
            moe: None,
        };
        self.gguf(device, &placement, Vec::new())
    }

    /// Inspect the training load plan before mapping any weights, requiring fully resident layers.
    #[doc(hidden)]
    pub fn read_resident_training(
        path: &Path,
        device: Device,
        offload: &OffloadOptions,
    ) -> Result<Option<(Self, GgufPlacement)>> {
        if offload.mode.requires_streaming() || offload.offload_embed {
            return Ok(None);
        }
        let plan = Self::read(path, offload)?;
        let placement = plan.placement(device, GgufLoadOptions::default(), offload, None, None)?;
        let meta = plan.metadata_view(device).model_config()?;
        let nonresident = placement.offload_embed
            || placement.moe.as_ref().is_some_and(|m| m.rung != OffloadRung::AllResident)
            || (meta.qwen4.as_ref().is_some_and(|q| q.ple.is_some())
                && plan.qwen4_resident_ple_bytes(&placement) == 0);
        Ok((!nonresident).then_some((plan, placement)))
    }

    /// Resolve placement from headers and the working-set budget before building file windows.
    pub fn placement(
        &self,
        device: Device,
        load: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        budget_override_bytes: Option<u64>,
    ) -> Result<GgufPlacement> {
        self.placement_with_mtp(
            device,
            load,
            offload,
            kv_reserve_bytes,
            budget_override_bytes,
            false,
        )
    }

    /// Like placement, with automatic MTP suppression on SSD rungs for a default speculative depth.
    #[allow(clippy::too_many_arguments)]
    pub fn placement_with_mtp(
        &self,
        device: Device,
        load: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        budget_override_bytes: Option<u64>,
        default_mtp: bool,
    ) -> Result<GgufPlacement> {
        self.placement_with_mtp_for_facts(device, load, offload, kv_reserve_bytes, None, budget_override_bytes, default_mtp, &planning_facts(device))
            .map_err(Into::into)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn placement_with_mtp_for_facts(
        &self,
        device: Device,
        mut load: GgufLoadOptions,
        offload: &OffloadOptions,
        kv_reserve_bytes: Option<u64>,
        kv_bytes_skip_mtp: Option<u64>,
        budget_override_bytes: Option<u64>,
        default_mtp: bool,
        facts: &PlanningFacts,
    ) -> std::result::Result<GgufPlacement, crate::moe_store::gguf_load::MoePlanningError> {
        let can_latch = default_mtp && !load.skip_mtp && self.has_bundled_mtp();
        if can_latch && matches!(offload.mode, crate::offload::OffloadMode::Moe | crate::offload::OffloadMode::Layer) {
            load.skip_mtp = true;
        }
        let place = |load: GgufLoadOptions| {
            let reserve = kv_bytes_skip_mtp.filter(|_| load.skip_mtp).or(kv_reserve_bytes);
            gguf_open_placement(self, device, load, offload, reserve, budget_override_bytes, facts)
        };
        let first = place(load);
        let retry = match &first {
            Ok((_, rung)) => matches!(rung, OffloadRung::HybridMoePool | OffloadRung::SequentialLayerDoubleBuffer),
            Err(error) => error.is_partition_budget_failure(),
        };
        if can_latch && !load.skip_mtp && offload.mode == crate::offload::OffloadMode::Auto && retry {
            load.skip_mtp = true;
            return place(load).map(|(placement, _)| placement);
        }
        first.map(|(placement, _)| placement)
    }

    pub fn has_bundled_mtp(&self) -> bool {
        self.header().tensors.iter().any(|t| self.is_mtp(&t.name))
    }

    /// Whether this validated GGUF header describes a Qwen4 (`qwen4exp`) architecture.
    /// Propagates decoder metadata configuration errors from the zero-mmap header view.
    pub fn is_qwen4(&self) -> Result<bool> {
        Ok(self.metadata_view(Device::Cpu).model_config()?.qwen4.is_some())
    }

    /// Resident Qwen4 PLE table weight bytes (mapped or host-owned, excluding any 4-byte
    /// optional `.scale` tensor) counted by loaded Phase B (`lora/merge/inspect.rs`) for
    /// `placement`. Returns `0` for non-Qwen4 models, Qwen4 without PLE, or streamed PLE
    /// (`engram_cache_bytes > 0 || weight_bytes > MAX_RESIDENT_PLE_BYTES`).
    pub fn qwen4_resident_ple_bytes(&self, placement: &GgufPlacement) -> u64 {
        let has_q4_ple = self
            .metadata_view(Device::Cpu)
            .model_config()
            .is_ok_and(|mc| mc.qwen4.as_ref().is_some_and(|q| q.ple.is_some()));
        if !has_q4_ple {
            return 0;
        }
        let weight_bytes = self.0.external_ple_bytes.unwrap_or_else(|| {
            self.header()
                .tensors
                .iter()
                .find(|t| t.name == "per_layer_token_embd.weight")
                .map_or(0, |t| t.nbytes as u64)
        });
        let engram_cache_bytes = placement.moe.as_ref().map_or(0, |m| m.engram_cache_bytes);
        if weight_bytes == 0
            || engram_cache_bytes > 0
            || weight_bytes > crate::ple_store::MAX_RESIDENT_PLE_BYTES
        {
            0
        } else {
            weight_bytes
        }
    }
}
