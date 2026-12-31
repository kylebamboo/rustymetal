use super::super::{ArrayValue, Gguf, Value, config::md_err};
use super::config::Meta;
use crate::deepseek41::engram::{Engram, EngramHash};
use crate::ple::PleTable;
use crate::{Error, Result};
use reference::ngram::{
    DEEPSEEK41_NGRAM_VOCAB_BASE, checked_prefix_offsets, consecutive_primes_after,
    deepseek41_layer_multipliers,
};

pub(super) struct LoadedEngram {
    pub engram: Engram,
    pub layers: Vec<usize>,
    pub width: usize,
}

fn resolve_hash_metadata(
    meta: &Meta<'_>,
    layers: &[u64],
    ngram: usize,
    cols: usize,
    map: &[i32],
) -> Result<(Vec<u64>, Vec<u64>, Vec<u64>)> {
    let has_mult = meta.value("ple.layer_multipliers").is_some();
    let has_off = meta.value("ple.head_offsets").is_some();
    let has_primes = meta.value("ple.head_vocab_sizes").is_some();
    match (has_mult, has_off, has_primes) {
        (true, true, true) => {
            let mult = meta.int_array("ple.layer_multipliers")?;
            let offsets = meta.int_array("ple.head_offsets")?;
            let primes = meta.int_array("ple.head_vocab_sizes")?;
            if layers.len().checked_mul(ngram) != Some(mult.len())
                || layers.len().checked_mul(cols) != Some(offsets.len())
                || offsets.len() != primes.len()
            {
                return Err(md_err("deepseek41 inconsistent engram metadata lengths"));
            }
            Ok((mult, offsets, primes))
        }
        (false, false, false) => {
            let compressed_vocab = map
                .iter()
                .copied()
                .filter(|&v| v >= 0)
                .max()
                .and_then(|m| (m as u64).checked_add(1))
                .ok_or_else(|| md_err("deepseek41.engram.token_map has no live entries"))?;
            let total_heads = layers
                .len()
                .checked_mul(cols)
                .ok_or_else(|| md_err("deepseek41 engram head count overflow"))?;
            let primes = consecutive_primes_after(DEEPSEEK41_NGRAM_VOCAB_BASE, total_heads)
                .map_err(md_err)?;
            let (offsets, _) = checked_prefix_offsets(&primes, 0).map_err(md_err)?;
            let mult_len = layers
                .len()
                .checked_mul(ngram)
                .ok_or_else(|| md_err("deepseek41 engram multiplier count overflow"))?;
            let mut mult = Vec::new();
            mult.try_reserve_exact(mult_len)
                .map_err(|e| md_err(format!("deepseek41 engram multiplier allocation failed: {e}")))?;
            for &layer_id in layers {
                let lm = deepseek41_layer_multipliers(layer_id, ngram, compressed_vocab)
                    .map_err(md_err)?;
                mult.extend_from_slice(&lm);
            }
            Ok((mult, offsets, primes))
        }
        _ => Err(md_err("deepseek41 inconsistent engram metadata lengths")),
    }
}

pub(super) fn load(gguf: &Gguf, vocab: usize, blocks: usize) -> Result<Option<LoadedEngram>> {
    let meta = Meta(gguf);
    if meta.value("ple.layers").is_none() {
        return Ok(None);
    }
    let layers = meta.int_array("ple.layers")?;
    if layers.is_empty() {
        return Ok(None);
    }
    let mut last = None;
    for (idx, &l) in layers.iter().enumerate() {
        if l >= blocks as u64 || last.is_some_and(|prev| l <= prev) {
            return Err(md_err(format!(
                "deepseek41.ple.layers[{idx}] = {l} out of range or not strictly ascending for {blocks} layers"
            )));
        }
        last = Some(l);
    }
    let map = meta
        .value("engram.token_map")
        .and_then(Value::as_array)
        .and_then(ArrayValue::as_i32s)
        .ok_or_else(|| {
            md_err("missing deepseek41.engram.token_map; refusing to guess a Unicode normalisation")
        })?;
    if map.len() != vocab {
        return Err(md_err(format!(
            "deepseek41.engram.token_map length {} != vocab_size {vocab}",
            map.len()
        )));
    }
    let id = meta
        .usize("engram.pad_token_id")?
        .ok_or_else(|| md_err("missing deepseek41.engram.pad_token_id"))?;
    let pad = map.get(id).copied().filter(|&x| x >= 0).ok_or_else(|| {
        md_err(format!(
            "deepseek41.engram.pad_token_id {id} out of range or maps to dead token"
        ))
    })? as u64;
    let ngram = meta.positive("ple.ngram_size")?;
    let heads = meta.positive("ple.heads_per_ngram")?;
    let dim = meta.positive("embedding_length_per_layer_input")?;
    let cols = (ngram - 1)
        .checked_mul(heads)
        .filter(|&x| x > 0)
        .ok_or_else(|| md_err("deepseek41 invalid engram n-gram geometry"))?;
    let width = cols
        .checked_mul(dim)
        .ok_or_else(|| md_err("deepseek41 engram input width overflow"))?;
    let (mult, offsets, primes) = resolve_hash_metadata(&meta, &layers, ngram, cols, map)?;

    let table_name = "per_layer_token_embd.weight";
    let (ti, image) = gguf.lookup(table_name)?;
    let dims = &ti.dims;
    let min_rows = offsets
        .iter()
        .zip(&primes)
        .try_fold(0u64, |max, (&off, &vs)| off.checked_add(vs).map(|end| max.max(end)))
        .ok_or_else(|| md_err("deepseek41 engram table row range overflows"))?;
    let rows = match dims.as_slice() {
        &[d, r] if d == dim => r,
        _ => {
            return Err(Error::Format(format!(
                "per_layer_token_embd.weight has ggml dims {dims:?}, need [{dim}, >= {min_rows}]"
            )));
        }
    };
    let buckets: Vec<_> = offsets.into_iter().zip(primes).collect();
    for (h, &(off, vs)) in buckets.iter().enumerate() {
        if vs < 2 || off.checked_add(vs).is_none_or(|end| end > rows as u64) {
            return Err(md_err(format!(
                "deepseek41 engram head {h} range ({off}, +{vs}) invalid or exceeds table rows {rows}"
            )));
        }
    }
    let (_, path, _) = gguf.tensor_file_offset(table_name)?;
    let scale = if gguf.info("per_layer_token_embd.scale").is_some() {
        let a = gguf.array("per_layer_token_embd.scale")?;
        let v = a.to_vec()?;
        match v.as_slice() {
            &[v] if v.is_finite() && v > 0.0 => Some(v),
            _ => {
                return Err(Error::Format(
                    "deepseek41: non-finite weight \"per_layer_token_embd.scale\"".into(),
                ));
            }
        }
    } else {
        None
    };
    let table = PleTable::from_file_image(path, image, ti.offset, rows, dim, ti.ty, scale, false)?;
    let hashes = mult
        .chunks_exact(ngram)
        .zip(buckets.chunks_exact(cols))
        .map(|(m, b)| EngramHash {
            multipliers: m.to_vec(),
            buckets: b.to_vec(),
        })
        .collect();
    let engram = Engram::new(table, map.to_vec(), id, pad, ngram, heads, hashes)?;
    Ok(Some(LoadedEngram {
        engram,
        layers: layers.into_iter().map(|i| i as usize).collect(),
        width,
    }))
}
