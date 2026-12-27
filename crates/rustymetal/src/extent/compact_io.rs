//! Validation, header-only Core geometry, T0 scores JSON I/O, raw-byte `--no-heal` slicing,
//! and atomic `ReplacingFile` + `O_NOFOLLOW` GGUF v3 output for [`super::compact`].

use super::compact::ExtentCompactOptions;
use super::format::{
    ANCHOR_PROBE_COUNT, EXTENT_ALIGNMENT, EXTENT_SCHEMA_VERSION, ExtentMetadata, ExtentTensorKind,
    ExtentTensorPayload, MAX_ANCHOR_PROBES_BYTES, MAX_INDEX_CARD_BYTES, ParsedExtentHeader,
    ParsedExtentTensor, inspect_extent_gguf,
};
use super::{
    core_fingerprint_sha256, is_valid_extent_id, open_nofollow_regular, read_exact_at_file,
    unsafe_path_err, verify_no_symlink_dir,
};
use crate::gguf::{self, ArrayValue, GgmlType, Value};
use crate::gguf_write::{
    GgufWriter, InterruptScope, ReplacingFile, TensorSpec, check_interrupt, check_output,
};
use crate::json::{self, Json};
use crate::moe::MAX_EXPERTS;
use crate::nn::LlamaModel;
use crate::{Error, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};

pub(super) struct ValidatedInput {
    pub path: PathBuf,
    pub header: ParsedExtentHeader,
}

pub(super) struct LayerPlan {
    pub layer: u32,
    pub n_group: usize,
    pub e_old: usize,
    pub keep_m: usize,
    pub sources: Vec<(usize, usize, usize)>,
    pub d_model: usize,
    pub has_router_bias: bool,
    pub has_down_scale: bool,
    pub has_exp_probs_b: bool,
    pub expert_roles: Vec<(ExtentTensorKind, &'static str, GgmlType, usize, usize)>,
}

impl LayerPlan {
    pub(super) fn resolve_candidate(&self, c: usize) -> Result<(usize, usize)> {
        for &(in_idx, start, de) in &self.sources {
            if c >= start && c < start + de {
                return Ok((in_idx, c - start));
            }
        }
        Err(Error::Internal(format!(
            "extent compact: candidate index {c} out of range for layer {} (e_old={})",
            self.layer, self.e_old
        )))
    }
}

pub(super) struct CompactPlan {
    pub core_fp: String,
    pub core_arch: String,
    pub core_compat: String,
    pub inputs: Vec<ValidatedInput>,
    pub layers: Vec<LayerPlan>,
    pub canonical_inputs: Vec<PathBuf>,
}

struct CoreGeom {
    per_layer_e_core: BTreeMap<u32, usize>,
    per_layer_n_group: BTreeMap<u32, usize>,
    default_e_core: usize,
    default_n_group: usize,
}

impl CoreGeom {
    fn e_core(&self, layer: u32) -> usize {
        self.per_layer_e_core.get(&layer).copied().unwrap_or(self.default_e_core)
    }

    fn n_group(&self, layer: u32) -> usize {
        self.per_layer_n_group.get(&layer).copied().unwrap_or(self.default_n_group).max(1)
    }
}

fn inspect_core_geom_header_only(core_path: &Path) -> Result<CoreGeom> {
    let meta = std::fs::metadata(core_path)
        .map_err(|e| Error::Io(format!("extent compact core {}: {e}", core_path.display())))?;
    if meta.is_file() {
        let mut f = open_nofollow_regular(core_path)?;
        let (hdr, _) = gguf::parse_header_from_open_file(&mut f, core_path)?;
        let get = |k: &str| hdr.metadata.iter().find(|(kk, _)| kk == k).map(|(_, v)| v);
        let arch = get("general.architecture").and_then(Value::as_str).ok_or_else(|| {
            Error::Format(format!("extent compact: missing general.architecture in {}", core_path.display()))
        })?;
        let as_usize = |k: &str| get(k).and_then(Value::as_u64).and_then(|u| usize::try_from(u).ok());
        return Ok(CoreGeom {
            per_layer_e_core: BTreeMap::new(),
            per_layer_n_group: BTreeMap::new(),
            default_e_core: as_usize(&format!("{arch}.expert_count")).unwrap_or(0),
            default_n_group: as_usize(&format!("{arch}.expert_group_count")).unwrap_or(1).max(1),
        });
    }
    if meta.is_dir() {
        let cfg_p = core_path.join("config.json");
        let mut f = open_nofollow_regular(&cfg_p)?;
        let mut text = String::new();
        f.read_to_string(&mut text)
            .map_err(|e| Error::Io(format!("extent compact config {}: {e}", cfg_p.display())))?;
        let root = json::parse(&text)?;
        let tc = root.get("text_config").unwrap_or(&root);
        let u_get = |k: &str| {
            tc.get(k).or_else(|| root.get(k)).and_then(Json::as_u64).and_then(|u| usize::try_from(u).ok())
        };
        let default_e_core = u_get("num_experts")
            .or_else(|| u_get("n_routed_experts"))
            .or_else(|| u_get("num_local_experts"))
            .unwrap_or(0);
        return Ok(CoreGeom {
            per_layer_e_core: BTreeMap::new(),
            per_layer_n_group: BTreeMap::new(),
            default_e_core,
            default_n_group: u_get("n_group").unwrap_or(1).max(1),
        });
    }
    Err(Error::InvalidArgument(format!(
        "extent compact: core path {} must be a regular file or directory",
        core_path.display()
    )))
}

fn inspect_core_geom_from_model(model: &mut LlamaModel, layers: &BTreeSet<u32>) -> Result<CoreGeom> {
    let mut per_layer_e_core = BTreeMap::new();
    let mut per_layer_n_group = BTreeMap::new();
    for &l in layers {
        let Some(view) = model.sparse_moe_layer_mut(l as usize) else {
            return Err(Error::InvalidArgument(format!("extent: REFUSED: layer {l} is not a sparse MoE layer")));
        };
        per_layer_e_core.insert(l, view.num_experts());
        per_layer_n_group.insert(l, view.n_group.max(1));
    }
    Ok(CoreGeom { per_layer_e_core, per_layer_n_group, default_e_core: 0, default_n_group: 1 })
}

fn check_output_hygiene(output_path: &Path, canonical_inputs: &[PathBuf]) -> Result<()> {
    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    verify_no_symlink_dir(parent)?;
    if let Ok(sm) = std::fs::symlink_metadata(output_path)
        && (sm.file_type().is_symlink() || !sm.file_type().is_file())
    {
        return Err(unsafe_path_err(output_path));
    }
    let resolved = check_output(output_path)?;
    if canonical_inputs.contains(&resolved) {
        return Err(Error::InvalidArgument(format!(
            "extent compact: --output {} cannot overwrite an input file",
            output_path.display()
        )));
    }
    Ok(())
}

fn expert_role_label(kind: ExtentTensorKind) -> Option<&'static str> {
    match kind {
        ExtentTensorKind::GateExps => Some("gate"),
        ExtentTensorKind::UpExps => Some("up"),
        ExtentTensorKind::DownExps => Some("down"),
        ExtentTensorKind::GateUpExps => Some("gate_up"),
        _ => None,
    }
}

pub(super) fn find_tensor(
    header: &ParsedExtentHeader,
    layer: u32,
    kind: ExtentTensorKind,
) -> Option<&ParsedExtentTensor> {
    header.tensors.iter().find(|t| t.layer == layer && t.kind == kind)
}

pub(super) fn prepare_compact_plan(
    core_model_path: &Path,
    input_paths: &[PathBuf],
    output_path: &Path,
    opts: &ExtentCompactOptions,
    model_opt: Option<&mut LlamaModel>,
    verify_core_fp: bool,
) -> Result<CompactPlan> {
    if input_paths.is_empty() {
        return Err(Error::InvalidArgument(
            "extent compact: requires at least one --extent or --extent-dir".into(),
        ));
    }
    if !is_valid_extent_id(&opts.extent_id) {
        return Err(Error::InvalidArgument(format!(
            "extent compact: invalid extent_id {:?} (expected [a-z0-9_-]{{1,64}})",
            opts.extent_id
        )));
    }
    if let Some(ref ic) = opts.index_card
        && ic.len() > MAX_INDEX_CARD_BYTES
    {
        return Err(Error::InvalidArgument(format!(
            "extent compact: --index-card exceeds {MAX_INDEX_CARD_BYTES} bytes (got {})",
            ic.len()
        )));
    }
    if !opts.anchor_probes.is_empty() {
        if opts.anchor_probes.len() != ANCHOR_PROBE_COUNT {
            return Err(Error::InvalidArgument(format!(
                "extent compact: expected {ANCHOR_PROBE_COUNT} anchor probes, got {}",
                opts.anchor_probes.len()
            )));
        }
        let pb: usize = opts.anchor_probes.iter().map(String::len).sum();
        if pb > MAX_ANCHOR_PROBES_BYTES {
            return Err(Error::InvalidArgument(format!(
                "extent compact: anchor probes total {pb} B exceeds {MAX_ANCHOR_PROBES_BYTES} B"
            )));
        }
    }

    let mut canonical_inputs = Vec::with_capacity(input_paths.len() + 1);
    if let Ok(cp) = std::fs::canonicalize(core_model_path) {
        canonical_inputs.push(cp);
    }
    let mut inputs: Vec<ValidatedInput> = Vec::with_capacity(input_paths.len());
    let mut seen_ids: BTreeMap<String, String> = BTreeMap::new();
    let mut all_layers: BTreeSet<u32> = BTreeSet::new();
    for p in input_paths {
        let header = inspect_extent_gguf(p)?;
        let label = p.display().to_string();
        if let Some(prev) = seen_ids.insert(header.meta.id.clone(), label.clone()) {
            return Err(Error::InvalidArgument(format!(
                "extent: REFUSED: duplicate extent.id '{}' from '{prev}' and '{label}'",
                header.meta.id
            )));
        }
        if let Some(first) = inputs.first() {
            if header.meta.core_arch != first.header.meta.core_arch {
                return Err(Error::Format(format!(
                    "extent compact: core_arch mismatch ({} vs {})",
                    first.header.meta.core_arch, header.meta.core_arch
                )));
            }
            if header.meta.core_compat_sha256 != first.header.meta.core_compat_sha256 {
                return Err(Error::Format(format!(
                    "extent compact: core_compat_sha256 mismatch for '{}'",
                    header.meta.id
                )));
            }
        }
        all_layers.extend(&header.meta.target_layers);
        if let Ok(cp) = std::fs::canonicalize(p) {
            canonical_inputs.push(cp);
        }
        inputs.push(ValidatedInput { path: p.clone(), header });
    }
    check_output_hygiene(output_path, &canonical_inputs)?;

    let core_fp = if verify_core_fp {
        let fp = core_fingerprint_sha256(core_model_path)?;
        for inp in &inputs {
            if inp.header.meta.core_fingerprint_sha256 != fp {
                return Err(Error::InvalidArgument(format!(
                    "extent: REFUSED: core fingerprint mismatch for '{}' (expected {}, core {fp})",
                    inp.header.meta.id, inp.header.meta.core_fingerprint_sha256
                )));
            }
        }
        fp
    } else {
        inputs[0].header.meta.core_fingerprint_sha256.clone()
    };

    let geom = match model_opt {
        Some(m) => inspect_core_geom_from_model(m, &all_layers)?,
        None => inspect_core_geom_header_only(core_model_path)?,
    };

    let mut layers = Vec::with_capacity(all_layers.len());
    for &layer in &all_layers {
        let (e_core, n_group) = (geom.e_core(layer), geom.n_group(layer));
        let mut sources = Vec::new();
        let mut e_old = 0usize;
        for (in_idx, inp) in inputs.iter().enumerate() {
            if let Some(pos) = inp.header.meta.target_layers.iter().position(|&l| l == layer) {
                let de = inp.header.meta.experts_added_per_layer[pos] as usize;
                sources.push((in_idx, e_old, de));
                e_old = e_old.saturating_add(de);
            }
        }
        let e_tot = e_core.saturating_add(e_old);
        if e_tot > MAX_EXPERTS || e_tot > usize::from(u16::MAX) {
            return Err(Error::Unsupported(format!(
                "extent compact: total virtual experts {e_tot} > MAX_EXPERTS ({MAX_EXPERTS})"
            )));
        }
        let keep_m = opts.keep_experts_per_layer.get(&layer).copied().unwrap_or(opts.keep_experts);
        if keep_m == 0 || keep_m >= e_old {
            return Err(Error::InvalidArgument(format!(
                "extent compact: target experts {keep_m} at layer {layer} must satisfy 1 <= M < E_old ({e_old})"
            )));
        }
        if n_group > 1 {
            if !e_old.is_multiple_of(n_group) {
                return Err(Error::Unsupported(format!(
                    "extent: REFUSED: added experts {e_old} not divisible by v3_routing n_group={n_group} at layer {layer}"
                )));
            }
            if !keep_m.is_multiple_of(n_group) {
                return Err(Error::Unsupported(format!(
                    "extent: REFUSED: added experts {keep_m} not divisible by v3_routing n_group={n_group} at layer {layer}"
                )));
            }
        }

        let (mut d_model, mut has_router_bias) = (None::<usize>, false);
        let (mut has_down_scale, mut has_exp_probs_b) = (None::<bool>, None::<bool>);
        let mut role_spec: BTreeMap<ExtentTensorKind, (GgmlType, usize, usize)> = BTreeMap::new();
        let mut topo_ref: Option<BTreeSet<ExtentTensorKind>> = None;

        for &(in_idx, _, de) in &sources {
            let h = &inputs[in_idx].header;
            let by_kind: BTreeMap<ExtentTensorKind, &ParsedExtentTensor> =
                h.tensors.iter().filter(|t| t.layer == layer).map(|t| (t.kind, t)).collect();
            let rw = by_kind
                .get(&ExtentTensorKind::RouterWeight)
                .ok_or_else(|| Error::Format(format!("extent compact: missing router weight at blk.{layer}")))?;
            if let Some(prev) = d_model && prev != rw.dims[0] {
                return Err(Error::Format(format!("extent compact: hidden_size mismatch ({prev} vs {}) at blk.{layer}", rw.dims[0])));
            }
            d_model = Some(rw.dims[0]);
            has_router_bias |= by_kind.contains_key(&ExtentTensorKind::RouterBias);
            let ds_now = by_kind.contains_key(&ExtentTensorKind::DownExpsScale);
            if let Some(prev) = has_down_scale && prev != ds_now {
                return Err(Error::Format(format!("extent compact: inconsistent ffn_down_exps.extent.scale at blk.{layer}")));
            }
            has_down_scale = Some(ds_now);
            let epb_now = by_kind.contains_key(&ExtentTensorKind::ExpProbsBias);
            if let Some(prev) = has_exp_probs_b && prev != epb_now {
                return Err(Error::Format(format!("extent compact: inconsistent exp_probs_b.extent.bias at blk.{layer}")));
            }
            has_exp_probs_b = Some(epb_now);

            let mut cur_topo = BTreeSet::new();
            for (&kind, &t) in &by_kind {
                let Some(role_label) = expert_role_label(kind) else { continue };
                if t.ty == GgmlType::NVFP4 {
                    return Err(Error::Unsupported(
                        "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
                    ));
                }
                cur_topo.insert(kind);
                let (k_in, n_out) = (t.dims[0], t.dims[1]);
                if !t.nbytes.is_multiple_of(de) {
                    return Err(Error::Format(format!("extent compact: tensor {:?} bytes {} not divisible by {de}", t.name, t.nbytes)));
                }
                if let Some(&(prev_ty, prev_k, prev_n)) = role_spec.get(&kind) {
                    if prev_ty != t.ty {
                        return Err(Error::InvalidArgument(if opts.heal {
                            format!("extent compact: mixed-quant compaction unsupported ({} vs {} at blk.{layer}.{role_label})", prev_ty.name(), t.ty.name())
                        } else {
                            format!("extent compact: --no-heal needs matching GgmlType ({} vs {} at blk.{layer}.{role_label})", prev_ty.name(), t.ty.name())
                        }));
                    }
                    if prev_k != k_in || prev_n != n_out {
                        return Err(Error::Format(format!("extent compact: shape mismatch ([{prev_k},{prev_n}] vs [{k_in},{n_out}]) at blk.{layer}.{role_label}")));
                    }
                } else {
                    role_spec.insert(kind, (t.ty, k_in, n_out));
                }
            }
            if let Some(ref prev_topo) = topo_ref {
                if *prev_topo != cur_topo {
                    return Err(Error::Format(format!("extent compact: inconsistent expert topology at blk.{layer}")));
                }
            } else {
                topo_ref = Some(cur_topo);
            }
        }

        let mut expert_roles = Vec::new();
        for kind in [
            ExtentTensorKind::GateExps,
            ExtentTensorKind::UpExps,
            ExtentTensorKind::GateUpExps,
            ExtentTensorKind::DownExps,
        ] {
            if let (Some(&(ty, k_in, n_out)), Some(label)) = (role_spec.get(&kind), expert_role_label(kind)) {
                expert_roles.push((kind, label, ty, k_in, n_out));
            }
        }

        layers.push(LayerPlan {
            layer,
            n_group,
            e_old,
            keep_m,
            sources,
            d_model: d_model.unwrap_or(0),
            has_router_bias,
            has_down_scale: has_down_scale.unwrap_or(false),
            has_exp_probs_b: has_exp_probs_b.unwrap_or(false),
            expert_roles,
        });
    }

    let core_arch = inputs[0].header.meta.core_arch.clone();
    let core_compat = inputs[0].header.meta.core_compat_sha256.clone();
    Ok(CompactPlan { core_fp, core_arch, core_compat, inputs, layers, canonical_inputs })
}

pub(super) fn build_compacted_metadata(
    plan: &CompactPlan,
    opts: &ExtentCompactOptions,
    quant_policy: String,
    imatrix_used: bool,
) -> ExtentMetadata {
    let target_layers: Vec<u32> = plan.layers.iter().map(|lp| lp.layer).collect();
    let experts_added_per_layer: Vec<u32> = plan.layers.iter().map(|lp| lp.keep_m as u32).collect();
    let (mut doc_sha256s, mut seen_docs) = (Vec::new(), BTreeSet::new());
    for inp in &plan.inputs {
        for d in &inp.header.meta.doc_sha256s {
            if seen_docs.insert(d.as_str()) {
                doc_sha256s.push(d.clone());
            }
        }
    }
    let index_card = match opts.index_card {
        Some(ref s) => s.clone(),
        None => {
            let joined = plan
                .inputs
                .iter()
                .map(|i| i.header.meta.index_card.as_str())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join("\n");
            let mut end = joined.len().min(MAX_INDEX_CARD_BYTES);
            while end > 0 && !joined.is_char_boundary(end) {
                end -= 1;
            }
            joined[..end].to_owned()
        }
    };
    let anchor_probes = if opts.anchor_probes.is_empty() {
        plan.inputs[0].header.meta.anchor_probes.clone()
    } else {
        opts.anchor_probes.clone()
    };
    let exam_score_at_seal = plan
        .inputs
        .iter()
        .map(|i| i.header.meta.exam_score_at_seal)
        .fold(1.0_f32, f32::min)
        .clamp(0.0, 1.0);
    ExtentMetadata {
        schema_version: EXTENT_SCHEMA_VERSION,
        id: opts.extent_id.clone(),
        core_arch: plan.core_arch.clone(),
        core_fingerprint_sha256: plan.core_fp.clone(),
        core_compat_sha256: plan.core_compat.clone(),
        target_layers,
        experts_added_per_layer,
        doc_count: doc_sha256s.len() as u32,
        doc_sha256s,
        index_card,
        anchor_probes,
        exam_score_at_seal,
        quant_policy,
        imatrix_used,
        compacted_from: Some(plan.inputs.iter().map(|i| i.header.meta.id.clone()).collect()),
    }
}

/// Write compacted `.extent.gguf` atomically via `GgufWriter::new` (`general.alignment = 256`,
/// NEVER `new_padded`), `O_NOFOLLOW` symlink checks, [`ReplacingFile`], and file + dir `sync_all`.
pub(super) fn write_compacted_extent_gguf(
    output_path: &Path,
    meta: &ExtentMetadata,
    tensors: &[ExtentTensorPayload],
    canonical_inputs: &[PathBuf],
) -> Result<String> {
    check_output_hygiene(output_path, canonical_inputs)?;
    let _scope = InterruptScope::enter();
    check_interrupt()?;

    let mut specs = Vec::with_capacity(tensors.len());
    for t in tensors {
        if t.ty == GgmlType::NVFP4 {
            return Err(Error::Unsupported(
                "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
            ));
        }
        let spec = TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() };
        let want = spec.nbytes()?;
        if t.bytes.len() != want {
            return Err(Error::Format(format!(
                "extent compact: tensor {:?} byte len {} != expected {want}",
                t.name,
                t.bytes.len()
            )));
        }
        if t.ty == GgmlType::F32
            && t.bytes.as_chunks::<4>().0.iter().any(|c| !f32::from_le_bytes(*c).is_finite())
        {
            return Err(Error::Format(format!(
                "extent compact: F32 tensor {:?} contains non-finite value",
                t.name
            )));
        }
        specs.push(spec);
    }

    let mut kv: Vec<(String, Value)> = vec![
        ("general.type".into(), Value::String("adapter".into())),
        ("adapter.type".into(), Value::String("moe_extent".into())),
        ("general.alignment".into(), Value::U32(EXTENT_ALIGNMENT)),
        ("general.quantization_version".into(), Value::U32(2)),
        ("extent.schema_version".into(), Value::U32(meta.schema_version)),
        ("extent.id".into(), Value::String(meta.id.clone())),
        ("extent.core_arch".into(), Value::String(meta.core_arch.clone())),
        ("extent.core_fingerprint_sha256".into(), Value::String(meta.core_fingerprint_sha256.clone())),
        ("extent.core_compat_sha256".into(), Value::String(meta.core_compat_sha256.clone())),
        ("extent.target_layers".into(), Value::Array(ArrayValue::U32(meta.target_layers.clone()))),
        ("extent.experts_added_per_layer".into(), Value::Array(ArrayValue::U32(meta.experts_added_per_layer.clone()))),
        ("extent.doc_count".into(), Value::U32(meta.doc_count)),
        ("extent.doc_sha256s".into(), Value::Array(ArrayValue::String(meta.doc_sha256s.clone()))),
        ("extent.index_card".into(), Value::String(meta.index_card.clone())),
        ("extent.anchor_probes".into(), Value::Array(ArrayValue::String(meta.anchor_probes.clone()))),
        ("extent.exam_score_at_seal".into(), Value::F32(meta.exam_score_at_seal)),
        ("extent.quant_policy".into(), Value::String(meta.quant_policy.clone())),
        ("extent.imatrix_used".into(), Value::Bool(meta.imatrix_used)),
    ];
    if let Some(ref cf) = meta.compacted_from {
        kv.push(("extent.compacted_from".into(), Value::Array(ArrayValue::String(cf.clone()))));
    }

    let mut buf = Vec::new();
    let mut writer = GgufWriter::new(&mut buf, &kv, specs)?;
    for t in tensors {
        check_interrupt()?;
        writer.write_tensor(&t.bytes)?;
    }
    writer.finish()?;

    let parent = output_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let rf = ReplacingFile::create(output_path)?;
    rf.finish(|mut f| {
        f.write_all(&buf).map_err(|e| Error::Io(format!("extent compact write {}: {e}", output_path.display())))?;
        f.sync_all().map_err(|e| Error::Io(format!("extent compact fsync {}: {e}", output_path.display())))?;
        Ok(())
    })?;
    let dir_fd = File::open(parent).map_err(|e| Error::Io(format!("extent compact open dir {}: {e}", parent.display())))?;
    dir_fd.sync_all().map_err(|e| Error::Io(format!("extent compact dir fsync {}: {e}", parent.display())))?;
    Ok(crate::sha256::format_hex(&crate::sha256::sha256(&buf)))
}

pub(super) fn slice_raw_bytes_no_heal(
    plan: &CompactPlan,
    kept_per_layer: &BTreeMap<u32, Vec<usize>>,
    output_path: &Path,
    opts: &ExtentCompactOptions,
) -> Result<String> {
    let mut files: Vec<File> = plan
        .inputs
        .iter()
        .map(|inp| open_nofollow_regular(&inp.path))
        .collect::<Result<_>>()?;
    let mut payloads = Vec::new();

    for lp in &plan.layers {
        let kept = kept_per_layer.get(&lp.layer).ok_or_else(|| {
            Error::Internal(format!("extent compact: missing kept indices for layer {}", lp.layer))
        })?;
        let m = kept.len();
        let copy_span = |files: &mut [File], kind: ExtentTensorKind, stride: usize, zero_if_missing: bool| -> Result<Vec<u8>> {
            let mut out = Vec::with_capacity(m.saturating_mul(stride));
            let mut tmp = vec![0u8; stride];
            for &c in kept {
                let (in_idx, local_e) = lp.resolve_candidate(c)?;
                let inp = &plan.inputs[in_idx];
                match find_tensor(&inp.header, lp.layer, kind) {
                    Some(t) => {
                        let off = t.file_offset + (local_e as u64) * (stride as u64);
                        read_exact_at_file(&mut files[in_idx], off, &mut tmp, &inp.path)?;
                        out.extend_from_slice(&tmp);
                    }
                    None if zero_if_missing => out.extend(std::iter::repeat_n(0u8, stride)),
                    None => {
                        return Err(Error::Format(format!(
                            "extent compact: missing {:?} in {} at blk.{}",
                            kind, inp.path.display(), lp.layer
                        )));
                    }
                }
            }
            Ok(out)
        };

        payloads.push(ExtentTensorPayload {
            name: ExtentTensorKind::RouterWeight.tensor_name(lp.layer),
            ty: GgmlType::F32,
            dims: vec![lp.d_model, m],
            bytes: copy_span(&mut files, ExtentTensorKind::RouterWeight, lp.d_model * 4, false)?,
        });
        if lp.has_router_bias {
            payloads.push(ExtentTensorPayload {
                name: ExtentTensorKind::RouterBias.tensor_name(lp.layer),
                ty: GgmlType::F32,
                dims: vec![m],
                bytes: copy_span(&mut files, ExtentTensorKind::RouterBias, 4, true)?,
            });
        }
        if lp.has_down_scale {
            payloads.push(ExtentTensorPayload {
                name: ExtentTensorKind::DownExpsScale.tensor_name(lp.layer),
                ty: GgmlType::F32,
                dims: vec![m],
                bytes: copy_span(&mut files, ExtentTensorKind::DownExpsScale, 4, false)?,
            });
        }
        if lp.has_exp_probs_b {
            payloads.push(ExtentTensorPayload {
                name: ExtentTensorKind::ExpProbsBias.tensor_name(lp.layer),
                ty: GgmlType::F32,
                dims: vec![m],
                bytes: copy_span(&mut files, ExtentTensorKind::ExpProbsBias, 4, false)?,
            });
        }
        for &(kind, _, ty, k_in, n_out) in &lp.expert_roles {
            let stride = TensorSpec { name: String::new(), ty, dims: vec![k_in, n_out, 1] }.nbytes()?;
            payloads.push(ExtentTensorPayload {
                name: kind.tensor_name(lp.layer),
                ty,
                dims: vec![k_in, n_out, m],
                bytes: copy_span(&mut files, kind, stride, false)?,
            });
        }
    }
    drop(files);

    let first_qp = &plan.inputs[0].header.meta.quant_policy;
    let qp = if plan.inputs.iter().all(|i| &i.header.meta.quant_policy == first_qp) {
        first_qp.clone()
    } else {
        "raw_slice".into()
    };
    let meta = build_compacted_metadata(plan, opts, qp, false);
    write_compacted_extent_gguf(output_path, &meta, &payloads, &plan.canonical_inputs)
}
