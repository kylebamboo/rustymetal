//! Progressive zero-copy atomic GGUF and Hugging Face Safetensors writers for `prune width-ridge`.

use super::reap::parse_blk_prefix;
use super::safetensors_stream::{
    StreamMixedEntry, StreamPayloadSource, StreamReader, check_not_input_file, copy_atomic_file,
    write_atomic_bytes, write_safetensors_mixed_shard,
};
use super::strip_vision::{
    NewDirGuard, create_new_output_dir, format_json_pretty, format_pruned_index, scan_sidecars,
};
use super::width_ridge_inspect::{
    CONFIG_FILE, CheckpointSpec, ContainerKind, parse_text_layer_tail,
};
use crate::gguf::{ArrayValue, Gguf, Value};
use crate::gguf_write::{GgufWriter, ReplacingFile, TensorSpec, check_interrupt, check_output};
use crate::hf_to_gguf::TensorHook;
use crate::json::Json;
use crate::{Device, Error, Result};
use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

const INDEX_FILE: &str = "model.safetensors.index.json";

/// Solved payload for one dense MLP layer (`down_bytes` encoded via `Dtype::store` in native file dtype).
pub(super) struct PrunedLayerPayload {
    pub keep_s: Vec<usize>,
    pub old_d_ff: usize,
    pub new_d_ff: usize,
    pub down_bytes: Vec<u8>,
    pub down_bias_bytes: Option<Vec<u8>>,
}

pub(super) struct WriterStats {
    pub sliced_tensors: usize,
    pub copied_tensors: usize,
    pub streamed_bytes: u64,
    pub released_bytes: u64,
}

fn replace_gguf_ff_value(orig: &Value, new_val: usize) -> Result<Value> {
    let bad =
        || Error::Format(format!("width-ridge: cannot encode {new_val} in metadata tag {orig:?}"));
    Ok(match orig {
        Value::U8(_) => Value::U8(u8::try_from(new_val).map_err(|_| bad())?),
        Value::I8(_) => Value::I8(i8::try_from(new_val).map_err(|_| bad())?),
        Value::U16(_) => Value::U16(u16::try_from(new_val).map_err(|_| bad())?),
        Value::I16(_) => Value::I16(i16::try_from(new_val).map_err(|_| bad())?),
        Value::U32(_) => Value::U32(u32::try_from(new_val).map_err(|_| bad())?),
        Value::I32(_) => Value::I32(i32::try_from(new_val).map_err(|_| bad())?),
        Value::U64(_) => Value::U64(new_val as u64),
        Value::I64(_) => Value::I64(i64::try_from(new_val).map_err(|_| bad())?),
        Value::Array(arr) => {
            let next = match arr {
                ArrayValue::U32(v) => {
                    let nv = u32::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::U32(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                ArrayValue::I32(v) => {
                    let nv = i32::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::I32(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                ArrayValue::U64(v) => ArrayValue::U64(
                    v.iter().map(|&x| if x == 0 { 0 } else { new_val as u64 }).collect(),
                ),
                ArrayValue::I64(v) => {
                    let nv = i64::try_from(new_val).map_err(|_| bad())?;
                    ArrayValue::I64(v.iter().map(|&x| if x == 0 { 0 } else { nv }).collect())
                }
                _ => return Err(bad()),
            };
            Value::Array(next)
        }
        _ => return Err(bad()),
    })
}

enum GgufWidthAction {
    CopyVerbatim,
    SliceRows { layer: usize, fused_two: bool, row_bytes: usize },
    WriteDown { layer: usize },
    WriteDownBias { layer: usize },
}

pub(super) struct GgufPlan {
    g: Gguf,
    output: PathBuf,
    canonical_inputs: Vec<PathBuf>,
    out_meta: Vec<(String, Value)>,
    out_specs: Vec<TensorSpec>,
    actions: Vec<GgufWidthAction>,
    layer_tensor_needs: HashMap<usize, usize>,
    on_tensor: Option<TensorHook>,
}

pub(super) struct GgufActiveWriter {
    plan: GgufPlan,
    writer: GgufWriter<BufWriter<File>>,
    pending_payloads: HashMap<usize, PrunedLayerPayload>,
    cursor: usize,
    sliced_tensors: usize,
    copied_tensors: usize,
    streamed_bytes: u64,
}

impl GgufActiveWriter {
    fn drain_ready(&mut self) -> Result<()> {
        while self.cursor < self.plan.actions.len() {
            let ready = match &self.plan.actions[self.cursor] {
                GgufWidthAction::CopyVerbatim => true,
                GgufWidthAction::SliceRows { layer, .. }
                | GgufWidthAction::WriteDown { layer }
                | GgufWidthAction::WriteDownBias { layer } => self.pending_payloads.contains_key(layer),
            };
            if !ready {
                break;
            }
            check_interrupt()?;
            if let Some(hook) = &self.plan.on_tensor {
                (hook.0)(self.cursor);
                check_interrupt()?;
            }
            let t = &self.plan.g.tensors()[self.cursor];
            let mut finished_layer = None;

            match &self.plan.actions[self.cursor] {
                GgufWidthAction::CopyVerbatim => {
                    self.writer.write_tensor(
                        self.plan.g.tensor_slice(&t.name, t.offset, t.offset + t.nbytes)?,
                    )?;
                    self.streamed_bytes += t.nbytes as u64;
                    self.copied_tensors += 1;
                }
                GgufWidthAction::SliceRows { layer, fused_two, row_bytes } => {
                    let p = self.pending_payloads.get(layer).ok_or_else(|| {
                        Error::Internal(format!("width-ridge: missing payload for layer {layer}"))
                    })?;
                    let cap = p.keep_s.len() * (1 + usize::from(*fused_two));
                    let mut refs: Vec<&[u8]> = Vec::with_capacity(cap);
                    for &k in &p.keep_s {
                        let lo = t.offset + k * (*row_bytes);
                        refs.push(self.plan.g.tensor_slice(&t.name, lo, lo + (*row_bytes))?);
                    }
                    if *fused_two {
                        for &k in &p.keep_s {
                            let lo = t.offset + (p.old_d_ff + k) * (*row_bytes);
                            refs.push(self.plan.g.tensor_slice(&t.name, lo, lo + (*row_bytes))?);
                        }
                    }
                    self.writer.write_tensor_slices(&refs)?;
                    self.streamed_bytes += (refs.len() * (*row_bytes)) as u64;
                    self.sliced_tensors += 1;
                    finished_layer = Some(*layer);
                }
                GgufWidthAction::WriteDown { layer } => {
                    let p = self.pending_payloads.get(layer).ok_or_else(|| {
                        Error::Internal(format!("width-ridge: missing payload for layer {layer}"))
                    })?;
                    self.writer.write_tensor(&p.down_bytes)?;
                    self.streamed_bytes += p.down_bytes.len() as u64;
                    self.sliced_tensors += 1;
                    finished_layer = Some(*layer);
                }
                GgufWidthAction::WriteDownBias { layer } => {
                    let p = self.pending_payloads.get(layer).ok_or_else(|| {
                        Error::Internal(format!("width-ridge: missing payload for layer {layer}"))
                    })?;
                    let bias_bytes = p.down_bias_bytes.as_deref().ok_or_else(|| {
                        Error::Internal(format!("width-ridge: missing down_bias payload for layer {layer}"))
                    })?;
                    self.writer.write_tensor(bias_bytes)?;
                    self.streamed_bytes += bias_bytes.len() as u64;
                    self.sliced_tensors += 1;
                    finished_layer = Some(*layer);
                }
            }
            let _ = self.plan.g.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes);
            if let Some(l) = finished_layer
                && let Some(rem) = self.plan.layer_tensor_needs.get_mut(&l)
            {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.pending_payloads.remove(&l);
                }
            }
            self.cursor += 1;
        }
        Ok(())
    }
}

pub(super) struct HfStreamState {
    input: PathBuf,
    output: PathBuf,
    decoder_prefix: String,
    shard_names: Vec<String>,
    shard_needed_layers: Vec<BTreeSet<usize>>,
    shard_written: Vec<bool>,
    layer_shard_refs: HashMap<usize, usize>,
    pending_payloads: HashMap<usize, PrunedLayerPayload>,
    orig_index: Option<Json>,
    root_cfg: Json,
    new_d_ff: usize,
    canonical_inputs: Vec<PathBuf>,
    sidecars: Vec<(String, PathBuf)>,
    dir_created: bool,
    weight_map_entries: Vec<(String, String)>,
    on_tensor: Option<TensorHook>,
    tensor_cursor: usize,
    sliced_tensors: usize,
    copied_tensors: usize,
    streamed_bytes: u64,
    released_bytes: u64,
}

impl Drop for HfStreamState {
    fn drop(&mut self) {
        if self.dir_created {
            let _ = std::fs::remove_dir_all(&self.output);
        }
    }
}

fn rewrite_hf_intermediate_size(cfg: &Json, old_d_ff: usize, new_d_ff: usize) -> Json {
    let has_tc = cfg.get("text_config").and_then(Json::as_object).is_some();
    let patch_fields = |fields: &[(String, Json)], unconditional: bool| -> Vec<(String, Json)> {
        fields
            .iter()
            .map(|(k, v)| {
                if k == "intermediate_size"
                    && let Some(cur) = v.as_u64()
                    && (unconditional || cur == old_d_ff as u64)
                {
                    (k.clone(), Json::from_u64(new_d_ff as u64))
                } else {
                    (k.clone(), v.clone())
                }
            })
            .collect()
    };
    let Some(root_fields) = cfg.as_object() else {
        return cfg.clone();
    };
    let mut patched = patch_fields(root_fields, !has_tc);
    for (k, v) in &mut patched {
        if k == "text_config"
            && let Some(tc_fields) = v.as_object()
        {
            *v = Json::Object(patch_fields(tc_fields, true));
        }
    }
    Json::Object(patched)
}

pub(super) enum PreparedWriter {
    Gguf(Box<GgufPlan>),
    Hf(Box<HfStreamState>),
}

pub(super) enum CheckpointWriter {
    Gguf(Box<GgufActiveWriter>),
    Hf(Box<HfStreamState>),
}

impl PreparedWriter {
    pub fn prepare(
        input: &Path,
        output: &Path,
        spec: &CheckpointSpec,
        new_d_ff: usize,
        extra_canonical: &[PathBuf],
        on_tensor: Option<TensorHook>,
    ) -> Result<Self> {
        match &spec.kind {
            ContainerKind::Gguf { arch } => {
                check_output(output)?;
                let g = Gguf::open_with_buffer_limit(input, Device::Cpu, 0)?;
                let mut canonical_inputs = extra_canonical.to_vec();
                for sp in g.shard_paths() {
                    if let Ok(cp) = std::fs::canonicalize(sp)
                        && !canonical_inputs.contains(&cp)
                    {
                        canonical_inputs.push(cp);
                    }
                }
                if let Ok(canon_out) = std::fs::canonicalize(output) {
                    check_not_input_file(&canon_out, &canonical_inputs, output)?;
                }

                let mut out_specs = Vec::with_capacity(g.tensors().len());
                let mut actions = Vec::with_capacity(g.tensors().len());
                let mut layer_tensor_needs: HashMap<usize, usize> = HashMap::new();

                for t in g.tensors() {
                    let act = if let Some((b, tail)) = parse_blk_prefix(&t.name)
                        && spec.dense_layers.contains_key(&b)
                    {
                        match tail {
                            "ffn_gate.weight" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: vec![t.dims[0], new_d_ff],
                                });
                                GgufWidthAction::SliceRows {
                                    layer: b,
                                    fused_two: false,
                                    row_bytes: t.nbytes / spec.old_d_ff,
                                }
                            }
                            "ffn_up.weight" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                let fused = t.dims[1] == 2 * spec.old_d_ff;
                                let new_rows = if fused { 2 * new_d_ff } else { new_d_ff };
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: vec![t.dims[0], new_rows],
                                });
                                GgufWidthAction::SliceRows {
                                    layer: b,
                                    fused_two: fused,
                                    row_bytes: t.nbytes / t.dims[1],
                                }
                            }
                            "ffn_gate.bias" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: vec![new_d_ff],
                                });
                                GgufWidthAction::SliceRows {
                                    layer: b,
                                    fused_two: false,
                                    row_bytes: t.nbytes / spec.old_d_ff,
                                }
                            }
                            "ffn_up.bias" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                let fused = t.dims[0] == 2 * spec.old_d_ff;
                                let new_rows = if fused { 2 * new_d_ff } else { new_d_ff };
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: vec![new_rows],
                                });
                                GgufWidthAction::SliceRows {
                                    layer: b,
                                    fused_two: fused,
                                    row_bytes: t.nbytes / t.dims[0],
                                }
                            }
                            "ffn_down.weight" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: vec![new_d_ff, t.dims[1]],
                                });
                                GgufWidthAction::WriteDown { layer: b }
                            }
                            "ffn_down.bias" => {
                                *layer_tensor_needs.entry(b).or_insert(0) += 1;
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: t.dims.clone(),
                                });
                                GgufWidthAction::WriteDownBias { layer: b }
                            }
                            _ => {
                                out_specs.push(TensorSpec {
                                    name: t.name.clone(),
                                    ty: t.ty,
                                    dims: t.dims.clone(),
                                });
                                GgufWidthAction::CopyVerbatim
                            }
                        }
                    } else {
                        out_specs.push(TensorSpec {
                            name: t.name.clone(),
                            ty: t.ty,
                            dims: t.dims.clone(),
                        });
                        GgufWidthAction::CopyVerbatim
                    };
                    actions.push(act);
                }

                let ff_key = format!("{arch}.feed_forward_length");
                let mut out_meta = Vec::with_capacity(g.header().metadata.len());
                for (k, v) in &g.header().metadata {
                    if k == &ff_key {
                        out_meta.push((k.clone(), replace_gguf_ff_value(v, new_d_ff)?));
                    } else if !matches!(
                        k.as_str(),
                        "split.no" | "split.count" | "split.tensors.count"
                    ) {
                        out_meta.push((k.clone(), v.clone()));
                    }
                }

                Ok(PreparedWriter::Gguf(Box::new(GgufPlan {
                    g,
                    output: output.to_path_buf(),
                    canonical_inputs,
                    out_meta,
                    out_specs,
                    actions,
                    layer_tensor_needs,
                    on_tensor,
                })))
            }
            ContainerKind::HfDir { decoder_prefix, shard_names, orig_index, root_cfg } => {
                if input == output
                    || (std::fs::canonicalize(input)
                        .ok()
                        .zip(std::fs::canonicalize(output).ok())
                        .is_some_and(|(a, b)| a == b))
                {
                    return Err(Error::InvalidArgument(format!(
                        "width-ridge: output {} is the input directory",
                        output.display()
                    )));
                }
                if std::fs::symlink_metadata(output).is_ok() {
                    return Err(Error::InvalidArgument(format!(
                        "width-ridge: output {} already exists",
                        output.display()
                    )));
                }
                let mut canonical_inputs = extra_canonical.to_vec();
                let sidecars = scan_sidecars(input, &mut canonical_inputs)?;

                let mut shard_needed_layers = Vec::with_capacity(shard_names.len());
                let mut layer_shard_refs: HashMap<usize, usize> = HashMap::new();
                for shard_name in shard_names {
                    let reader = StreamReader::open(input.join(shard_name))?;
                    let mut needed = BTreeSet::new();
                    for t in reader.tensors() {
                        if let Some((b, tail)) = parse_text_layer_tail(&t.name, decoder_prefix)
                            && spec.dense_layers.contains_key(&b)
                            && matches!(
                                tail,
                                "mlp.gate_proj.weight"
                                    | "mlp.up_proj.weight"
                                    | "mlp.gate_up_proj.weight"
                                    | "mlp.down_proj.weight"
                                    | "mlp.gate_proj.bias"
                                    | "mlp.up_proj.bias"
                                    | "mlp.gate_up_proj.bias"
                                    | "mlp.down_proj.bias"
                            )
                        {
                            needed.insert(b);
                        }
                    }
                    for &b in &needed {
                        *layer_shard_refs.entry(b).or_insert(0) += 1;
                    }
                    shard_needed_layers.push(needed);
                }

                Ok(PreparedWriter::Hf(Box::new(HfStreamState {
                    input: input.to_path_buf(),
                    output: output.to_path_buf(),
                    decoder_prefix: decoder_prefix.clone(),
                    shard_names: shard_names.clone(),
                    shard_needed_layers,
                    shard_written: vec![false; shard_names.len()],
                    layer_shard_refs,
                    pending_payloads: HashMap::new(),
                    orig_index: orig_index.clone(),
                    root_cfg: root_cfg.clone(),
                    new_d_ff,
                    canonical_inputs,
                    sidecars,
                    dir_created: false,
                    weight_map_entries: Vec::new(),
                    on_tensor,
                    tensor_cursor: 0,
                    sliced_tensors: 0,
                    copied_tensors: 0,
                    streamed_bytes: 0,
                    released_bytes: 0,
                })))
            }
        }
    }

    pub fn execute<F>(self, run: F) -> Result<WriterStats>
    where
        F: FnOnce(&mut CheckpointWriter) -> Result<()>,
    {
        match self {
            PreparedWriter::Gguf(plan) => {
                let rf = ReplacingFile::create(&plan.output)?;
                check_not_input_file(rf.target(), &plan.canonical_inputs, &plan.output)?;
                let out_display = plan.output.clone();
                rf.finish(|file| {
                    let buf = BufWriter::with_capacity(1 << 20, file);
                    let writer = GgufWriter::new(buf, &plan.out_meta, plan.out_specs.clone())?;
                    let mut cw = CheckpointWriter::Gguf(Box::new(GgufActiveWriter {
                        plan: *plan,
                        writer,
                        pending_payloads: HashMap::new(),
                        cursor: 0,
                        sliced_tensors: 0,
                        copied_tensors: 0,
                        streamed_bytes: 0,
                    }));
                    run(&mut cw)?;
                    let CheckpointWriter::Gguf(mut st) = cw else {
                        return Err(Error::Internal("expected GGUF writer".into()));
                    };
                    st.drain_ready()?;
                    if st.cursor != st.plan.actions.len() {
                        return Err(Error::Internal(format!(
                            "width-ridge: GGUF writer stopped at tensor {}/{}",
                            st.cursor,
                            st.plan.actions.len()
                        )));
                    }
                    let mut buf = st.writer.finish()?;
                    buf.flush()
                        .map_err(|e| Error::Io(format!("{}: {e}", out_display.display())))?;
                    Ok(WriterStats {
                        sliced_tensors: st.sliced_tensors,
                        copied_tensors: st.copied_tensors,
                        streamed_bytes: st.streamed_bytes,
                        released_bytes: st.plan.g.released_bytes() as u64,
                    })
                })
            }
            PreparedWriter::Hf(st) => {
                let mut cw = CheckpointWriter::Hf(st);
                run(&mut cw)?;
                let CheckpointWriter::Hf(mut st) = cw else {
                    return Err(Error::Internal("expected HF writer".into()));
                };
                CheckpointWriter::flush_ready_hf_shards(&mut st, true)?;
                if !st.dir_created {
                    create_new_output_dir(&st.output, "width-ridge")?;
                    st.dir_created = true;
                }
                let _guard = NewDirGuard { dir: &st.output, armed: false };
                for (fname, src) in &st.sidecars {
                    copy_atomic_file(src, &st.output.join(fname), &st.canonical_inputs)?;
                }
                if let Some(orig_idx) = &st.orig_index {
                    st.weight_map_entries.sort_by(|a, b| a.0.cmp(&b.0));
                    let mut idx_text =
                        format_pruned_index(orig_idx, &st.weight_map_entries, st.streamed_bytes);
                    idx_text.push('\n');
                    write_atomic_bytes(
                        &st.output.join(INDEX_FILE),
                        idx_text.as_bytes(),
                        &st.canonical_inputs,
                    )?;
                }
                let old_ff = st
                    .root_cfg
                    .get("text_config")
                    .unwrap_or(&st.root_cfg)
                    .get("intermediate_size")
                    .and_then(Json::as_u64)
                    .unwrap_or(0) as usize;
                let out_cfg = rewrite_hf_intermediate_size(&st.root_cfg, old_ff, st.new_d_ff);
                let mut cfg_text = format_json_pretty(&out_cfg);
                cfg_text.push('\n');
                write_atomic_bytes(
                    &st.output.join(CONFIG_FILE),
                    cfg_text.as_bytes(),
                    &st.canonical_inputs,
                )?;
                st.dir_created = false;
                Ok(WriterStats {
                    sliced_tensors: st.sliced_tensors,
                    copied_tensors: st.copied_tensors,
                    streamed_bytes: st.streamed_bytes,
                    released_bytes: st.released_bytes,
                })
            }
        }
    }
}

impl CheckpointWriter {
    pub fn on_layer_solved(&mut self, layer: usize, payload: PrunedLayerPayload) -> Result<()> {
        match self {
            CheckpointWriter::Gguf(st) => {
                st.pending_payloads.insert(layer, payload);
                st.drain_ready()
            }
            CheckpointWriter::Hf(st) => {
                st.pending_payloads.insert(layer, payload);
                Self::flush_ready_hf_shards(st, false)
            }
        }
    }

    fn flush_ready_hf_shards(st: &mut HfStreamState, flush_all: bool) -> Result<()> {
        for s_idx in 0..st.shard_names.len() {
            if st.shard_written[s_idx] {
                continue;
            }
            let needed = &st.shard_needed_layers[s_idx];
            if !flush_all && needed.is_empty() {
                continue;
            }
            if !needed.iter().all(|b| st.pending_payloads.contains_key(b)) {
                continue;
            }
            if !st.dir_created {
                create_new_output_dir(&st.output, "width-ridge")?;
                st.dir_created = true;
            }
            let shard_name = st.shard_names[s_idx].clone();
            let reader = StreamReader::open(st.input.join(&shard_name))?;
            let mut entries: Vec<StreamMixedEntry<'_>> = Vec::with_capacity(reader.tensors().len());

            for t in reader.tensors() {
                if st.orig_index.is_some() {
                    st.weight_map_entries.push((t.name.clone(), shard_name.clone()));
                }
                let matched = parse_text_layer_tail(&t.name, &st.decoder_prefix)
                    .and_then(|(b, tail)| st.pending_payloads.get(&b).map(|p| (b, tail, p)));
                if let Some((_b, tail, p)) = matched {
                    match tail {
                        "mlp.gate_proj.weight"
                        | "mlp.up_proj.weight"
                        | "mlp.gate_proj.bias"
                        | "mlp.up_proj.bias" => {
                            let row_bytes = t.byte_len() / p.old_d_ff;
                            let spans = p
                                .keep_s
                                .iter()
                                .map(|&k| (t.begin + k * row_bytes, t.begin + (k + 1) * row_bytes))
                                .collect();
                            let mut sh = t.shape.clone();
                            sh[0] = p.new_d_ff;
                            st.sliced_tensors += 1;
                            entries.push(StreamMixedEntry {
                                out_name: t.name.clone(),
                                dtype: t.dtype.clone(),
                                shape: sh,
                                source: StreamPayloadSource::ReaderSpans { reader: &reader, spans },
                            });
                            continue;
                        }
                        "mlp.gate_up_proj.weight" | "mlp.gate_up_proj.bias" => {
                            let row_bytes = t.byte_len() / (2 * p.old_d_ff);
                            let mut spans = Vec::with_capacity(2 * p.keep_s.len());
                            for &k in &p.keep_s {
                                spans.push((t.begin + k * row_bytes, t.begin + (k + 1) * row_bytes));
                            }
                            for &k in &p.keep_s {
                                let r = p.old_d_ff + k;
                                spans.push((t.begin + r * row_bytes, t.begin + (r + 1) * row_bytes));
                            }
                            let mut sh = t.shape.clone();
                            sh[0] = 2 * p.new_d_ff;
                            st.sliced_tensors += 1;
                            entries.push(StreamMixedEntry {
                                out_name: t.name.clone(),
                                dtype: t.dtype.clone(),
                                shape: sh,
                                source: StreamPayloadSource::ReaderSpans { reader: &reader, spans },
                            });
                            continue;
                        }
                        "mlp.down_proj.weight" => {
                            let mut sh = t.shape.clone();
                            sh[1] = p.new_d_ff;
                            st.sliced_tensors += 1;
                            reader.release(t.begin, t.end);
                            entries.push(StreamMixedEntry {
                                out_name: t.name.clone(),
                                dtype: t.dtype.clone(),
                                shape: sh,
                                source: StreamPayloadSource::OwnedBytes(&p.down_bytes),
                            });
                            continue;
                        }
                        "mlp.down_proj.bias" => {
                            if let Some(ref bias_bytes) = p.down_bias_bytes {
                                st.sliced_tensors += 1;
                                reader.release(t.begin, t.end);
                                entries.push(StreamMixedEntry {
                                    out_name: t.name.clone(),
                                    dtype: t.dtype.clone(),
                                    shape: t.shape.clone(),
                                    source: StreamPayloadSource::OwnedBytes(bias_bytes),
                                });
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
                st.copied_tensors += 1;
                entries.push(StreamMixedEntry {
                    out_name: t.name.clone(),
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    source: StreamPayloadSource::ReaderSpans {
                        reader: &reader,
                        spans: vec![(t.begin, t.end)],
                    },
                });
            }

            st.streamed_bytes += write_safetensors_mixed_shard(
                &st.output.join(&shard_name),
                reader.metadata(),
                &entries,
                &st.canonical_inputs,
                st.on_tensor.as_ref(),
                &mut st.tensor_cursor,
            )?;
            st.released_bytes += reader.released_bytes() as u64;
            st.shard_written[s_idx] = true;

            for &b in &st.shard_needed_layers[s_idx] {
                if let Some(rem) = st.layer_shard_refs.get_mut(&b) {
                    *rem = rem.saturating_sub(1);
                    if *rem == 0 {
                        st.pending_payloads.remove(&b);
                    }
                }
            }
        }
        Ok(())
    }
}
