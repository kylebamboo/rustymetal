//! Checkpoint discovery and streaming publication for gate folding.

use super::fold_gates::Architecture;
use super::reap::parse_blk_prefix;
use super::safetensors_stream::{
    StreamMixedEntry, StreamPayloadSource, StreamReader, check_not_input_file, copy_atomic_file,
    write_atomic_bytes, write_safetensors_mixed_shard,
};
use super::strip_vision::{NewDirGuard, format_json_pretty, format_pruned_index, scan_sidecars};
use super::width_ridge_inspect::parse_text_layer_tail;
use crate::gguf::{ArrayValue, GgmlType, Gguf, Value};
use crate::gguf_write::{GgufWriter, ReplacingFile, TensorSpec, check_interrupt, check_output};
use crate::json::{self, Json};
use crate::nn::{Linear, LlamaModel, Weights};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Dtype, Error, Result};
use reference::fp::{f32_to_bf16, f32_to_f16};
use std::collections::BTreeMap;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

const COMMAND: &str = "prune fold-gates";
const CONFIG: &str = "config.json";
const INDEX: &str = "model.safetensors.index.json";

pub(super) struct Checkpoint<'a> {
    input: &'a Path,
    arch: Architecture,
    device: Device,
    gguf: Option<Gguf>,
    hf_shards: Vec<PathBuf>,
    hf_index: Option<Json>,
    inputs: Vec<PathBuf>,
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

fn canonical(path: &Path) -> Result<PathBuf> {
    std::fs::canonicalize(path).map_err(|e| io(path, e))
}

impl<'a> Checkpoint<'a> {
    pub fn open(
        input: &'a Path,
        output: Option<&Path>,
        calib: &Path,
        device: Device,
    ) -> Result<Self> {
        let root = canonical(input)?;
        let mut inputs = vec![root];
        if let Some(output) = output
            && let Ok(resolved) = std::fs::canonicalize(output)
        {
            check_not_input_file(&resolved, &inputs, output)?;
        }
        let (gguf, arch, hf_index, hf_shards) = if input.is_dir() {
            let path = input.join(CONFIG);
            let cfg = json::parse_bytes(&std::fs::read(&path).map_err(|e| io(&path, e))?)?;
            let tag = cfg
                .get("text_config")
                .and_then(|c| c.get("model_type"))
                .or_else(|| cfg.get("model_type"))
                .and_then(Json::as_str);
            let arch = Architecture::parse(tag, false)?;
            let (index, shards) = Weights::discover_shards(input)?;
            for shard in &shards {
                inputs.push(canonical(shard)?);
            }
            (None, arch, index, shards)
        } else {
            let header = Gguf::open_external_header(input)?;
            let arch = Architecture::parse(
                header.get("general.architecture").and_then(Value::as_str),
                true,
            )?;
            for path in header.shard_paths() {
                inputs.push(canonical(path)?);
            }
            (Some(header), arch, None, Vec::new())
        };
        inputs.push(canonical(calib)?);
        if let Some(output) = output {
            if let Ok(resolved) = std::fs::canonicalize(output) {
                check_not_input_file(&resolved, &inputs, output)?;
            }
            if gguf.is_some() {
                check_not_input_file(&check_output(output)?, &inputs, output)?;
            } else {
                check_hf_destination(output)?;
            }
        }
        let gguf = gguf.map(|_| Gguf::open(input, device)).transpose()?;
        Ok(Self {
            input,
            arch,
            device,
            gguf,
            hf_shards,
            hf_index,
            inputs,
        })
    }

    pub fn arch(&self) -> Architecture {
        self.arch
    }

    pub fn load(&self) -> Result<(LlamaModel, Tokenizer)> {
        match &self.gguf {
            Some(g) => Ok((g.load_model()?, Tokenizer::from_gguf(g)?)),
            None => {
                let weights = Weights::open_shards(&self.hf_shards, self.device)?;
                Ok((
                    LlamaModel::load_with_weights(self.input, &weights, self.device)?,
                    Tokenizer::from_file(self.input.join("tokenizer.json"))?,
                ))
            }
        }
    }

    /// Source weights, serialized dtype, reloaded dtype, and unchanged output bias.
    pub fn output_weight(
        &self,
        model: &LlamaModel,
        layer: usize,
        projection: &Linear,
    ) -> Result<(Array, Dtype, Dtype, Option<Array>)> {
        let dt = if let Some(g) = &self.gguf {
            g.info("token_embd.weight")
                .and_then(|t| t.ty.dtype())
                .unwrap_or(Dtype::F32)
        } else {
            model.activation_dtype()
        };
        match projection {
            Linear::Dense { w, bias } => {
                if let Some(g) = &self.gguf {
                    let raw = g.array(&format!("blk.{layer}.attn_output.weight"))?;
                    return Ok((raw.clone(), raw.dtype(), w.dtype(), bias.clone()));
                }
                Ok((w.clone(), w.dtype(), w.dtype(), bias.clone()))
            }
            Linear::Gguf { w, bias } => {
                Ok((w.try_dequantize(Dtype::F32)?, Dtype::F32, dt, bias.clone()))
            }
            Linear::Quantized {
                wq,
                scales,
                biases,
                group,
                bits,
                bias,
            } => Ok((
                Array::try_dequantize(wq, scales, biases, *group, *bits)?.try_astype(Dtype::F32)?,
                dt,
                dt,
                bias.clone(),
            )),
        }
    }

    pub fn write(&self, output: &Path, model: &LlamaModel, edits: &[(usize, Array)]) -> Result<()> {
        let edits: BTreeMap<_, _> = edits.iter().map(|(layer, w)| (*layer, w)).collect();
        match &self.gguf {
            Some(g) => write_gguf(g, output, &self.inputs, model.layers.len(), &edits),
            None => write_hf(self, output, model, &edits),
        }
    }
}

fn ggml_dtype(dt: Dtype) -> Result<GgmlType> {
    match dt {
        Dtype::F32 => Ok(GgmlType::F32),
        Dtype::BF16 => Ok(GgmlType::BF16),
        Dtype::F16 => Ok(GgmlType::F16),
        _ => Err(Error::Format(format!(
            "{COMMAND}: invalid output projection dtype {dt:?}"
        ))),
    }
}

fn encode(weight: &Array) -> Result<Vec<u8>> {
    let vals = weight.to_vec()?;
    Ok(match ggml_dtype(weight.dtype())? {
        GgmlType::F32 => vals.into_iter().flat_map(f32::to_le_bytes).collect(),
        GgmlType::F16 => vals
            .into_iter()
            .flat_map(|v| f32_to_f16(v).to_le_bytes())
            .collect(),
        GgmlType::BF16 => vals
            .into_iter()
            .flat_map(|v| f32_to_bf16(v).to_le_bytes())
            .collect(),
        _ => {
            return Err(Error::Internal(format!(
                "{COMMAND}: invalid float encoding"
            )));
        }
    })
}

fn write_gguf(
    g: &Gguf,
    output: &Path,
    inputs: &[PathBuf],
    layers: usize,
    edits: &BTreeMap<usize, &Array>,
) -> Result<()> {
    let mut tensors = Vec::new();
    let mut specs = Vec::new();
    for t in g.tensors() {
        let edit =
            parse_blk_prefix(&t.name).and_then(|(i, tail)| edits.get(&i).map(|w| (tail, *w)));
        if matches!(
            edit,
            Some((
                "attn_gate.weight"
                    | "attn_gate.bias"
                    | "attn_gate.scale"
                    | "attn_gate.input_scale"
                    | "attn_output.scale"
                    | "attn_output.input_scale",
                _
            ))
        ) {
            continue;
        }
        let replacement = edit
            .filter(|(tail, _)| *tail == "attn_output.weight")
            .map(|(_, w)| w);
        let ty = replacement
            .map(|w| ggml_dtype(w.dtype()))
            .transpose()?
            .unwrap_or(t.ty);
        specs.push(TensorSpec {
            name: t.name.clone(),
            ty,
            dims: t.dims.clone(),
        });
        tensors.push((t, replacement));
    }
    let mut metadata: Vec<_> = g
        .header()
        .metadata
        .iter()
        .filter(|(name, _)| {
            !matches!(
                name.as_str(),
                "split.no" | "split.count" | "split.tensors.count"
            )
        })
        .cloned()
        .collect();
    if !edits.is_empty() {
        let arch = g
            .get("general.architecture")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Format(format!("{COMMAND}: missing GGUF architecture")))?;
        let key = format!("{arch}.attention.attn_gate_folded");
        let mut flags = g
            .get(&key)
            .and_then(Value::as_array)
            .and_then(ArrayValue::as_bools)
            .map_or_else(|| vec![false; layers], <[bool]>::to_vec);
        for &layer in edits.keys() {
            flags[layer] = true;
        }
        metadata.retain(|(name, _)| name != &key);
        metadata.push((key, Value::Array(ArrayValue::Bool(flags))));
    }
    let file = ReplacingFile::create(output)?;
    check_not_input_file(file.target(), inputs, output)?;
    file.finish(|f| {
        let mut writer = GgufWriter::new(BufWriter::with_capacity(1 << 20, f), &metadata, specs)?;
        for (t, replacement) in tensors {
            check_interrupt()?;
            if let Some(w) = replacement {
                writer.write_tensor(&encode(w)?)?;
            } else {
                writer.write_tensor(g.tensor_slice(&t.name, t.offset, t.offset + t.nbytes)?)?;
            }
            g.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes)?;
        }
        writer.finish()?.flush().map_err(|e| io(output, e))?;
        Ok(())
    })
}

fn check_hf_destination(path: &Path) -> Result<()> {
    match std::fs::symlink_metadata(path) {
        Ok(_) => Err(Error::InvalidArgument(format!(
            "{COMMAND}: output {} already exists",
            path.display()
        ))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(io(path, e)),
    }
}

fn create_stage(output: &Path) -> Result<PathBuf> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| io(parent, e))?;
    loop {
        let name = format!(
            ".rx-fold-gates-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let stage = parent.join(name);
        match std::fs::create_dir(&stage) {
            Ok(()) => return Ok(stage),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(io(&stage, e)),
        }
    }
}

fn write_hf(
    checkpoint: &Checkpoint<'_>,
    output: &Path,
    model: &LlamaModel,
    edits: &BTreeMap<usize, &Array>,
) -> Result<()> {
    let mut inputs = checkpoint.inputs.clone();
    let sidecars = scan_sidecars(checkpoint.input, &mut inputs)?;
    check_hf_destination(output)?;
    let stage = create_stage(output)?;
    let mut guard = NewDirGuard {
        dir: &stage,
        armed: true,
    };
    let mut weight_map = Vec::new();
    let mut total = 0;
    let mut cursor = 0;

    for path in &checkpoint.hf_shards {
        let shard = path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                Error::Format(format!("{COMMAND}: invalid shard path {}", path.display()))
            })?;
        let reader = StreamReader::open(path)?;
        let encoded = reader
            .tensors()
            .iter()
            .filter_map(|t| {
                let (layer, tail) = parse_text_layer_tail(&t.name, &model.decoder_prefix)?;
                (tail == "self_attn.o_proj.weight")
                    .then_some(edits.get(&layer))
                    .flatten()
                    .map(|w| encode(w).map(|bytes| (t.name.as_str(), bytes)))
            })
            .collect::<Result<BTreeMap<_, _>>>()?;
        let mut entries = Vec::new();
        for t in reader.tensors() {
            let edit = parse_text_layer_tail(&t.name, &model.decoder_prefix)
                .and_then(|(i, tail)| edits.get(&i).map(|w| (tail, *w)));
            let mut shape = t.shape.clone();
            let mut dtype = t.dtype.clone();
            let mut spans = vec![(t.begin, t.end)];
            let source = match edit {
                Some(("self_attn.o_proj.scales" | "self_attn.o_proj.biases", _)) => continue,
                Some(("self_attn.o_proj.weight", w)) => {
                    shape = w.shape().to_vec();
                    dtype = ggml_dtype(w.dtype())?.name();
                    StreamPayloadSource::OwnedBytes(&encoded[t.name.as_str()])
                }
                other => {
                    if matches!(
                        other,
                        Some((
                            "self_attn.q_proj.weight"
                                | "self_attn.q_proj.bias"
                                | "self_attn.q_proj.scales"
                                | "self_attn.q_proj.biases",
                            _
                        ))
                    ) {
                        let (h, hd) = (model.config.num_heads, model.config.head_dim);
                        if shape.first() != Some(&(2 * h * hd)) {
                            return Err(Error::Format(format!(
                                "{COMMAND}: {} has unexpected query/gate shape {shape:?}",
                                t.name
                            )));
                        }
                        let row_bytes = t.byte_len() / shape[0];
                        spans = (0..h)
                            .map(|head| {
                                let lo = t.begin + 2 * head * hd * row_bytes;
                                (lo, lo + hd * row_bytes)
                            })
                            .collect();
                        shape[0] /= 2;
                    }
                    StreamPayloadSource::ReaderSpans {
                        reader: &reader,
                        spans,
                    }
                }
            };
            weight_map.push((t.name.clone(), shard.to_string()));
            entries.push(StreamMixedEntry {
                out_name: t.name.clone(),
                dtype,
                shape,
                source,
            });
        }
        if !entries.is_empty() {
            total += write_safetensors_mixed_shard(
                &stage.join(shard),
                reader.metadata(),
                &entries,
                &inputs,
                None,
                &mut cursor,
            )?;
        }
    }
    for (name, source) in sidecars {
        if !checkpoint.hf_shards.contains(&source) {
            copy_atomic_file(&source, &stage.join(name), &inputs)?;
        }
    }
    write_hf_config(checkpoint, &stage, model, edits, &inputs)?;
    weight_map.sort_by(|(a, _), (b, _)| a.cmp(b));
    let index = format_pruned_index(
        checkpoint.hf_index.as_ref().unwrap_or(&Json::Null),
        &weight_map,
        total,
    );
    write_atomic_bytes(&stage.join(INDEX), index.as_bytes(), &inputs)?;
    check_interrupt()?;
    check_hf_destination(output)?;
    std::fs::rename(&stage, output).map_err(|e| io(output, e))?;
    guard.armed = false;
    Ok(())
}

fn write_hf_config(
    checkpoint: &Checkpoint<'_>,
    stage: &Path,
    model: &LlamaModel,
    edits: &BTreeMap<usize, &Array>,
    inputs: &[PathBuf],
) -> Result<()> {
    let src = checkpoint.input.join(CONFIG);
    let dst = stage.join(CONFIG);
    if edits.is_empty() {
        return copy_atomic_file(&src, &dst, inputs);
    }
    let mut cfg = json::parse_bytes(&std::fs::read(&src).map_err(|e| io(&src, e))?)?;
    let Json::Object(ref mut root) = cfg else {
        return Err(Error::Format(format!("{COMMAND}: expected config object")));
    };
    let text = root
        .iter()
        .position(|(name, value)| name == "text_config" && matches!(value, Json::Object(_)));
    let fields = match text.map(|i| &mut root[i].1) {
        Some(Json::Object(fields)) => fields,
        _ => root,
    };
    let mut folded = model
        .config
        .hybrid
        .as_ref()
        .and_then(|h| h.attn_gate_folded.clone())
        .unwrap_or_else(|| vec![false; model.layers.len()]);
    for &i in edits.keys() {
        folded[i] = true;
    }
    fields.retain(|(name, _)| name != "attn_gate_folded");
    fields.push((
        "attn_gate_folded".into(),
        Json::Array(folded.into_iter().map(Json::Bool).collect()),
    ));
    write_atomic_bytes(&dst, format_json_pretty(&cfg).as_bytes(), inputs)
}
