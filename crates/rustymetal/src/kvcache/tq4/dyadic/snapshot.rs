//! Snapshot save/restore and dyadic summary sidecar persistence for fast decode-tail ablations.
//!
//! Hidden from the stable public API: intended for `examples/kv_quality` offline studies.

use super::attention::Rows;
use super::moments::{DyadicSummaryNode, Moments};
use super::routing::SignSketchTable;
use super::{DyadicLayerState, DyadicRope};
use crate::kvcache::persist::{StateReader, StateWriter};
use crate::kvcache::{KvCache, KvPlane};
use crate::{Device, Error, Result};
use reference::tq4::SEAL_ROWS;
use std::fs::File;
use std::io::{BufReader, BufWriter};
use std::path::Path;

const SNAPSHOT_MAGIC: &[u8; 8] = b"RMXKVSN1";
const SUMMARY_MAGIC: &[u8; 8] = b"RMXDYSM1";

fn io_err(what: &str, path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{what} {}: {e}", path.display()))
}

fn read_f32s<R: std::io::Read>(r: &mut StateReader<R>, expected: usize, what: &str) -> Result<Vec<f32>> {
    let n = r.usize()?;
    if n != expected {
        return Err(Error::Format(format!("dyadic summary {what}: expected {expected} floats, got {n}")));
    }
    let mut raw = vec![0u8; n * 4];
    r.fill(&mut raw)?;
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

fn write_f32s<W: std::io::Write>(w: &mut StateWriter<W>, xs: &[f32]) -> Result<()> {
    w.usize(xs.len())?;
    let mut raw = Vec::with_capacity(xs.len() * 4);
    for &x in xs {
        raw.extend_from_slice(&x.to_le_bytes());
    }
    w.bytes(&raw)
}

impl KvCache {
    /// Save the evaluated KV cache state (including `SealedTq4` and `SwaRing` planes) to `path`.
    #[doc(hidden)]
    pub fn save_snapshot_file(&self, path: &Path) -> Result<u64> {
        let f = File::create(path).map_err(|e| io_err("create KV snapshot", path, e))?;
        let mut w = StateWriter::new(BufWriter::new(f));
        w.bytes(SNAPSHOT_MAGIC)?;
        w.u32(self.config().state_version())?;
        self.write_state(&mut w)?;
        let (_, written) = w.finish()?;
        Ok(written)
    }

    /// Restore a KV cache state saved by [`Self::save_snapshot_file`].
    #[doc(hidden)]
    pub fn load_snapshot_file(&mut self, path: &Path, device: Device) -> Result<()> {
        let f = File::open(path).map_err(|e| io_err("open KV snapshot", path, e))?;
        let mut r = StateReader::new(BufReader::new(f));
        let mut magic = [0u8; 8];
        r.fill(&mut magic)?;
        if &magic != SNAPSHOT_MAGIC {
            return Err(Error::Format(format!(
                "invalid KV snapshot magic in {}",
                path.display()
            )));
        }
        let version = r.u32()?;
        let _ = self.read_state_versioned_with_legacy(version, &mut r, device, None, None, None)?;
        r.finish()?;
        Ok(())
    }

    /// Synchronize dyadic summary forests and sketches for all committed sealed donor layers.
    ///
    /// Returns the total number of sealed blocks across synced donor layers.
    #[doc(hidden)]
    pub fn sync_dyadic_summaries(&self) -> Result<usize> {
        let Some(cfg) = self.config().dyadic_sparse else {
            return Ok(0);
        };
        let Some(cache) = self.dyadic.as_ref() else {
            return Ok(0);
        };
        let mut runtime = cache.runtime.lock().unwrap_or_else(|p| p.into_inner());
        let mut total_blocks = 0usize;
        for donor in 0..self.num_layers() {
            let Some((k @ KvPlane::Sealed(kp), v @ KvPlane::Sealed(_))) = self.planes(donor) else {
                continue;
            };
            if kp.sealed_len == 0 || kp.rotary_half.is_some() {
                continue;
            }
            let layer = crate::kvcache::tq4::u32_of(donor, "kv_source_layer")?;
            let blocks = kp.sealed_len / SEAL_ROWS;
            let state = match runtime.donors.entry(donor) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let heads = kp.sinks.shape()[1];
                    let rope = DyadicRope::try_new(cache.dim, cache.frequencies.clone(), false)?;
                    e.insert(DyadicLayerState::try_new(cfg, layer, heads, rope)?)
                }
            };
            let rows = Rows::new(state, k, v, self.len(), Device::Gpu)?;
            state.sync(&rows, blocks, false)?;
            total_blocks += blocks;
        }
        Ok(total_blocks)
    }

    /// Save synced dyadic sketches and summary forest nodes to a compact sidecar file.
    #[doc(hidden)]
    pub fn save_dyadic_summaries_file(&self, path: &Path) -> Result<u64> {
        let Some(cache) = self.dyadic.as_ref() else {
            return Err(Error::InvalidArgument("save_dyadic_summaries_file requires dyadic cache".into()));
        };
        let runtime = cache.runtime.lock().unwrap_or_else(|p| p.into_inner());
        let mut keys: Vec<usize> = runtime.donors.keys().copied().collect();
        keys.sort_unstable();
        let f = File::create(path).map_err(|e| io_err("create dyadic summaries", path, e))?;
        let mut w = StateWriter::new(BufWriter::new(f));
        w.bytes(SUMMARY_MAGIC)?;
        w.usize(cache.dim)?;
        w.usize(keys.len())?;
        for donor in keys {
            let state = &runtime.donors[&donor];
            let heads = state.sketches.heads();
            let blocks = state.sketches.blocks();
            w.usize(donor)?;
            w.usize(heads)?;
            w.usize(blocks)?;
            for h in 0..heads {
                w.u32s(state.sketches.head_words(h))?;
            }
            w.usize(state.nodes.len())?;
            for node in &state.nodes {
                w.usize(node.start)?;
                w.usize(node.blocks)?;
                w.usize(node.heads.len())?;
                for m in &node.heads {
                    w.usize(m.mass)?;
                    w.u32(m.position.to_bits())?;
                    write_f32s(&mut w, &m.key)?;
                    write_f32s(&mut w, &m.value)?;
                    write_f32s(&mut w, &m.key_m2)?;
                }
            }
        }
        let (_, written) = w.finish()?;
        Ok(written)
    }

    /// Load synced dyadic sketches and summary forest nodes from a sidecar file (`--reuse-summaries`).
    ///
    /// Keeps the cache's active [`super::DyadicSparseConfig`] (`top_k`, `delta_mode`, `tau_mass`)
    /// so one saved summary sidecar serves all sparse replay variants.
    #[doc(hidden)]
    pub fn load_dyadic_summaries_file(&self, path: &Path) -> Result<usize> {
        let Some(cfg) = self.config().dyadic_sparse else {
            return Err(Error::InvalidArgument("load_dyadic_summaries_file requires dyadic_sparse config".into()));
        };
        let Some(cache) = self.dyadic.as_ref() else {
            return Err(Error::InvalidArgument("load_dyadic_summaries_file requires dyadic cache".into()));
        };
        let f = File::open(path).map_err(|e| io_err("open dyadic summaries", path, e))?;
        let mut r = StateReader::new(BufReader::new(f));
        let mut magic = [0u8; 8];
        r.fill(&mut magic)?;
        if &magic != SUMMARY_MAGIC {
            return Err(Error::Format(format!(
                "invalid dyadic summary magic in {}",
                path.display()
            )));
        }
        let dim = r.usize()?;
        if dim != cache.dim {
            return Err(Error::InvalidArgument(format!(
                "dyadic summary dim mismatch: file {dim}, model {}",
                cache.dim
            )));
        }
        let donor_count = r.usize()?;
        let mut runtime = cache.runtime.lock().unwrap_or_else(|p| p.into_inner());
        runtime.donors.clear();
        runtime.shared_routes.clear();
        let mut total_blocks = 0usize;
        for _ in 0..donor_count {
            let donor = r.usize()?;
            let heads = r.usize()?;
            let blocks = r.usize()?;
            let mut per_head = Vec::with_capacity(heads);
            for _ in 0..heads {
                per_head.push(r.u32s()?);
            }
            let sketches = SignSketchTable::from_head_words(heads, dim, blocks, &per_head)?;
            let node_count = r.usize()?;
            let mut nodes = Vec::with_capacity(node_count);
            for _ in 0..node_count {
                let start = r.usize()?;
                let nblocks = r.usize()?;
                let mheads = r.usize()?;
                if mheads != heads {
                    return Err(Error::Format(format!(
                        "dyadic summary node head mismatch: expected {heads}, got {mheads}"
                    )));
                }
                let mut mlist = Vec::with_capacity(mheads);
                for _ in 0..mheads {
                    let mass = r.usize()?;
                    let position = f32::from_bits(r.u32()?);
                    let key = read_f32s(&mut r, dim, "key")?;
                    let value = read_f32s(&mut r, dim, "value")?;
                    let key_m2 = read_f32s(&mut r, dim, "key_m2")?;
                    mlist.push(Moments { mass, position, key, value, key_m2 });
                }
                nodes.push(DyadicSummaryNode { start, blocks: nblocks, heads: mlist });
            }
            let layer = crate::kvcache::tq4::u32_of(donor, "kv_source_layer")?;
            let rope = DyadicRope::try_new(cache.dim, cache.frequencies.clone(), false)?;
            let mut state = DyadicLayerState::try_new(cfg, layer, heads, rope)?;
            state.sketches = sketches;
            state.nodes = nodes;
            runtime.donors.insert(donor, state);
            total_blocks += blocks;
        }
        r.finish()?;
        Ok(total_blocks)
    }
}
