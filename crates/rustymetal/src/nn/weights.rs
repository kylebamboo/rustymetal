use crate::json::{self, Json};
use crate::safetensors::SafeTensors;
use crate::{Array, Device, Error, GgufWeight, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// All tensors of a model directory (one or more safetensors files).
pub struct Weights {
    files: Vec<SafeTensors>,
    index: HashMap<String, usize>,
    arrays: HashMap<String, Array>,
    /// GGUF block-quantised weights (Q8_0, Q4_K, Q6_K) by name.
    gguf: HashMap<String, GgufWeight>,
    /// NVMe SSD offloaded MoE expert handles by name (`--offload moe|layer|auto`).
    offloaded: HashMap<String, crate::moe_store::OffloadedExpert>,
}

impl Weights {
    /// Which files: those named by `model.safetensors.index.json` (its `weight_map`) if it
    /// exists and every file it names exists (published indexes can be stale); else
    /// `model.safetensors`; else every `model*.safetensors` (as mlx-lm). Other files
    /// (adapters, consolidated copies) are never mixed in.
    pub(crate) fn discover_shards(dir: &Path) -> Result<(Option<Json>, Vec<PathBuf>)> {
        let index_path = dir.join("model.safetensors.index.json");
        let mut from_index = None;
        if index_path.exists() {
            let text = std::fs::read(&index_path).map_err(|e| Error::Io(format!("{}: {e}", index_path.display())))?;
            let j = json::parse_bytes(&text)?;
            let map = j.get("weight_map").and_then(Json::as_object).ok_or_else(|| Error::Format("index without weight_map".into()))?;
            let mut names: Vec<&str> = map.iter().map(|(_, f)| f.as_str().ok_or_else(|| Error::Format("weight_map value".into()))).collect::<Result<_>>()?;
            names.sort_unstable();
            names.dedup();
            if let Some(bad) = names.iter().find(|n| n.contains("..") || n.contains('/') || n.contains('\\') || n.starts_with('.')) {
                return Err(Error::Format(format!("weight_map file name {bad:?} contains forbidden path traversal")));
            }
            let paths: Vec<_> = names.into_iter().map(|n| dir.join(n)).collect();
            if paths.iter().all(|p| p.exists()) {
                from_index = Some((j, paths));
            }
        }
        let (index, mut paths) = match from_index {
            Some((index, paths)) => (Some(index), paths),
            None if dir.join("model.safetensors").exists() => (None, vec![dir.join("model.safetensors")]),
            None => (None, std::fs::read_dir(dir)
                .map_err(|e| Error::Io(format!("{}: {e}", dir.display())))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                    n.starts_with("model") && n.ends_with(".safetensors")
                })
                .collect()),
        };
        paths.sort();
        if paths.is_empty() {
            return Err(Error::InvalidArgument(format!("no .safetensors files in {}", dir.display())));
        }
        Ok((index, paths))
    }

    /// Open the weight shards selected for this model directory, skipping indexed shards whose
    /// tensors are 100% skipped multimodal towers (`is_skipped_multimodal_safetensor`).
    pub fn open_dir(dir: &Path, device: Device) -> Result<Weights> {
        let (index, mut paths) = Self::discover_shards(dir)?;
        if let Some(ref idx) = index
            && let Some(map) = idx.get("weight_map").and_then(Json::as_object)
        {
            let mut needed: std::collections::HashSet<&str> = std::collections::HashSet::new();
            for (tensor_name, shard_val) in map {
                if !crate::safetensors::is_skipped_multimodal_safetensor(tensor_name)
                    && let Some(shard) = shard_val.as_str()
                {
                    needed.insert(shard);
                }
            }
            paths.retain(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|name| needed.contains(name))
            });
        }
        Self::open_shards(&paths, device)
    }

    /// Open every weight shard discovered in `dir` via [`SafeTensors::open`] without excluding
    /// multimodal shards or tensors (used by checkpoint export passthrough).
    pub(crate) fn open_dir_all(dir: &Path, device: Device) -> Result<Weights> {
        let (_, paths) = Self::discover_shards(dir)?;
        Self::open_shards_with(&paths, device, |p, dev| SafeTensors::open(p, dev))
    }

    pub(crate) fn open_shards(paths: &[PathBuf], device: Device) -> Result<Weights> {
        Self::open_shards_with(paths, device, |p, dev| {
            SafeTensors::open_excluding(p, dev, crate::safetensors::is_skipped_multimodal_safetensor)
        })
    }

    fn open_shards_with(
        paths: &[PathBuf],
        device: Device,
        open_one: impl Fn(&Path, Device) -> Result<SafeTensors>,
    ) -> Result<Weights> {
        let mut files = vec![];
        let mut index = HashMap::new();
        for p in paths {
            let st = open_one(p, device)?;
            for name in st.names() {
                if index.insert(name.to_string(), files.len()).is_some() {
                    return Err(Error::Format(format!("tensor {name:?} appears in more than one file")));
                }
            }
            files.push(st);
        }
        Ok(Weights { files, index, arrays: HashMap::new(), gguf: HashMap::new(), offloaded: HashMap::new() })
    }

    /// Weights given as arrays by name (e.g. a GGUF file's tensors under Hugging Face names).
    pub fn from_arrays(arrays: HashMap<String, Array>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf: HashMap::new(), offloaded: HashMap::new() }
    }

    /// Arrays plus GGUF block-quantised weights, by name.
    pub fn from_parts(arrays: HashMap<String, Array>, gguf: HashMap<String, GgufWeight>) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf, offloaded: HashMap::new() }
    }

    /// Arrays, GGUF block-quantised weights, and NVMe SSD offloaded MoE expert handles, by name.
    pub fn from_parts_with_offload(
        arrays: HashMap<String, Array>,
        gguf: HashMap<String, GgufWeight>,
        offloaded: HashMap<String, crate::moe_store::OffloadedExpert>,
    ) -> Weights {
        Weights { files: vec![], index: HashMap::new(), arrays, gguf, offloaded }
    }

    /// An NVMe SSD offloaded MoE expert handle by name, if `name` is offloaded.
    pub fn offloaded(&self, name: &str) -> Option<&crate::moe_store::OffloadedExpert> {
        self.offloaded.get(name)
    }

    /// A GGUF block-quantised weight by name, if `name` is one.
    pub fn gguf(&self, name: &str) -> Option<&GgufWeight> {
        self.gguf.get(name)
    }

    /// Drop the in-memory arrays and GGUF weights whose names start with `prefix` (file-backed
    /// safetensors entries stay: they are views of a mapped window).
    pub(crate) fn release_prefix(&mut self, prefix: &str) {
        self.arrays.retain(|k, _| !k.starts_with(prefix));
        self.gguf.retain(|k, _| !k.starts_with(prefix));
        self.offloaded.retain(|k, _| !k.starts_with(prefix));
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
            || self.arrays.contains_key(name)
            || self.gguf.contains_key(name)
            || self.offloaded.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<Array> {
        if let Some(a) = self.arrays.get(name) {
            return Ok(a.clone());
        }
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing tensor {name:?}")))?;
        self.files[f].get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.index
            .keys()
            .chain(self.arrays.keys())
            .chain(self.gguf.keys())
            .chain(self.offloaded.keys())
            .map(String::as_str)
    }

    /// Header metadata for a file-backed safetensors entry (`None` for in-memory or GGUF weights).
    pub(crate) fn file_entry(&self, name: &str) -> Option<&crate::safetensors::TensorInfo> {
        let &f = self.index.get(name)?;
        self.files[f].info(name)
    }

    /// Raw little-endian bytes of a file-backed safetensors entry (any safetensors dtype or rank).
    pub(crate) fn raw_file_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing safetensors entry {name:?}")))?;
        self.files[f].raw_bytes(name)
    }

    /// Zero-copy read-only byte slice of a file-backed safetensors entry (any safetensors dtype or rank).
    pub(crate) fn raw_file_slice(&self, name: &str) -> Result<&[u8]> {
        let &f = self.index.get(name).ok_or_else(|| Error::Format(format!("missing safetensors entry {name:?}")))?;
        self.files[f].raw_slice(name)
    }

    /// Drop resident file pages of `name`'s raw bytes after repacking/dequantizing.
    pub(crate) fn release_tensor_bytes(&self, name: &str) {
        if let Some(&f) = self.index.get(name) {
            self.files[f].release_tensor_bytes(name);
        }
    }

    /// Total bytes released across all opened safetensors shards via [`release_tensor_bytes`].
    pub fn released_bytes(&self) -> usize {
        self.files.iter().map(SafeTensors::released_bytes).sum()
    }

    /// Backing file location `(info, path, image)` for host-only safetensors tables (`PleTable`).
    pub(crate) fn file_location(&self, name: &str) -> Option<(&crate::safetensors::TensorInfo, &Path, &crate::filemap::FileImage)> {
        let &f = self.index.get(name)?;
        self.files[f].ple_location(name)
    }
}
