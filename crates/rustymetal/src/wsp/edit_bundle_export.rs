//! Header-only, zero-GPU portable adapter export (`rustymetal wsp export`):
//! converts `edits.json` (v2/v3), `session_state.json` (v1), or `edit.safetensors` bundles into:
//! - `peft`: `adapter_model.safetensors` + `adapter_config.json` (`vLLM`, `SGLang`, `MLX`, PEFT, `rustymetal serve --lora`)
//! - `gguf-lora`: `llama.cpp`-compatible LoRA `.gguf` (`GgufWriter`)
//! - `edit-safetensors`: `layer<N>.<module>.{P,Q}` low-rank bundle (`F32` or `BF16`)

#[path = "edit_bundle_export_headers.rs"]
mod headers;
#[path = "edit_bundle_export_ops.rs"]
mod ops_extract;
#[path = "edit_bundle_export_pullback.rs"]
mod pullback;

use super::io::{check_distinct_dirs, resolve_path_no_create};
use super::{
    EditBundleEntry, EditRegionScale, ExportDtype, parse_edit_bundle_safetensors,
    save_edit_bundle_safetensors_with_dtype_and_inputs,
};
use crate::gguf::{GgmlType, Value};
use crate::gguf_write::{GgufWriter, TensorSpec};
use crate::json::{self, Json};
use crate::safetensors::encode_raw_safetensors;
use crate::wsp::atomic_io::{
    MAX_WSP_JSON_BYTES, check_write_destination, read_bounded_utf8, write_atomic_file,
};
use crate::wsp::report::{ParsedReplayOp, parse_edits_json_v2};
use crate::wsp::session::DEFAULT_COLLINEARITY_FLOOR;
use crate::wsp::state::{ParsedSessionState, SESSION_JSON_FORMAT};
use crate::{Error, Result};
use headers::open_base_headers;
use ops_extract::ops_to_scaled_entries;
use reference::fp::{bf16_to_f32, f32_to_bf16};
use std::path::{Path, PathBuf};

/// Portable adapter output format for `rustymetal wsp export`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExportFormat {
    /// PEFT directory (`adapter_model.safetensors` + `adapter_config.json`).
    Peft,
    /// `llama.cpp`-compatible LoRA `.gguf` file.
    GgufLora,
    /// `edit.safetensors` (`layer<N>.<module>.{P,Q}`) bundle file.
    EditSafetensors,
}

impl ExportFormat {
    pub fn parse_cli(raw: &str) -> Result<Self> {
        match raw {
            "peft" => Ok(ExportFormat::Peft),
            "gguf-lora" => Ok(ExportFormat::GgufLora),
            "edit-safetensors" => Ok(ExportFormat::EditSafetensors),
            other => Err(Error::InvalidArgument(format!(
                "--format must be peft, gguf-lora, or edit-safetensors, got {other:?}"
            ))),
        }
    }

    pub const fn cli_name(self) -> &'static str {
        match self {
            ExportFormat::Peft => "peft",
            ExportFormat::GgufLora => "gguf-lora",
            ExportFormat::EditSafetensors => "edit-safetensors",
        }
    }
}

/// Options controlling [`export_edits_to_adapter`].
#[derive(Clone, Debug, PartialEq)]
pub struct ExportEditsOpts {
    pub format: ExportFormat,
    pub dtype: ExportDtype,
    pub region_scale: EditRegionScale,
    /// Include MTP layers (`layer >= num_hidden_layers`) when present (default: `false`).
    pub include_mtp: bool,
}

impl Default for ExportEditsOpts {
    fn default() -> Self {
        Self {
            format: ExportFormat::Peft,
            dtype: ExportDtype::F32,
            region_scale: EditRegionScale::default(),
            include_mtp: false,
        }
    }
}

/// Summary returned by [`export_edits_to_adapter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportSummary {
    pub format: ExportFormat,
    pub dtype: ExportDtype,
    pub tensors_exported: usize,
    pub max_rank: usize,
    pub out_path: PathBuf,
}

fn is_session_json(root: &Json) -> bool {
    root.get("format").and_then(Json::as_str) == Some(SESSION_JSON_FORMAT)
        || (root.get("w0_identity").is_some()
            && root.get("schema_version").and_then(Json::as_u64).is_some())
}

fn encode_f64_slice(vals: &[f64], dtype: ExportDtype, label: &str) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(vals.len() * if dtype == ExportDtype::F32 { 4 } else { 2 });
    for &v in vals {
        let vf = v as f32;
        if !v.is_finite() || !vf.is_finite() {
            return Err(Error::InvalidArgument(format!("wsp export: non-finite value in {label}")));
        }
        match dtype {
            ExportDtype::F32 => bytes.extend_from_slice(&vf.to_le_bytes()),
            ExportDtype::Bf16 => {
                let bits = f32_to_bf16(vf);
                if !bf16_to_f32(bits).is_finite() {
                    return Err(Error::InvalidArgument(format!(
                        "wsp export: non-finite BF16 value in {label}"
                    )));
                }
                bytes.extend_from_slice(&bits.to_le_bytes());
            }
        }
    }
    Ok(bytes)
}

fn transpose_q_to_lora_a(q_f64: &[f64], in_features: usize, rank: usize) -> Vec<f64> {
    let mut a = vec![0.0_f64; rank * in_features];
    for j in 0..in_features {
        for r in 0..rank {
            a[r * in_features + j] = q_f64[j * rank + r];
        }
    }
    a
}

fn write_peft_export(
    out_dir: &Path,
    entries: &[EditBundleEntry],
    dtype: ExportDtype,
    decoder_prefix: &str,
    shared_plural: bool,
    active_inputs: &[&Path],
) -> Result<()> {
    std::fs::create_dir_all(out_dir)
        .map_err(|e| Error::Io(format!("{}: {e}", out_dir.display())))?;
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(entries.len() * 2);
    let mut targets: Vec<String> = Vec::with_capacity(entries.len());
    let mut rank_pattern: Vec<(String, usize)> = Vec::new();
    let mut alpha_pattern: Vec<(String, f64)> = Vec::new();
    let r0 = entries[0].rank;

    for e in entries {
        let mod_path = format!(
            "{decoder_prefix}layers.{}.{}",
            e.layer,
            e.module.peft_module_name(shared_plural)
        );
        let a_vals = transpose_q_to_lora_a(&e.q_f64, e.in_features, e.rank);
        let a_bytes = encode_f64_slice(&a_vals, dtype, &format!("{mod_path}.lora_A"))?;
        let b_bytes = encode_f64_slice(&e.p_f64, dtype, &format!("{mod_path}.lora_B"))?;
        owned.push((
            format!("base_model.model.{mod_path}.lora_A.weight"),
            vec![e.rank, e.in_features],
            a_bytes,
        ));
        owned.push((
            format!("base_model.model.{mod_path}.lora_B.weight"),
            vec![e.out_features, e.rank],
            b_bytes,
        ));
        if e.rank != r0 {
            rank_pattern.push((mod_path.clone(), e.rank));
            alpha_pattern.push((mod_path.clone(), e.rank as f64));
        }
        targets.push(mod_path);
    }

    let st_dt = dtype.safetensors_dtype();
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, s, b)| (n.as_str(), st_dt, s.as_slice(), b.as_slice()))
        .collect();
    let st_bytes = encode_raw_safetensors(&refs, &[("format", "pt")])?;
    write_atomic_file(
        &out_dir.join("adapter_model.safetensors"),
        "peft-st",
        &st_bytes,
        active_inputs,
    )?;

    let str_ = |s: &str| Json::String(s.to_string());
    let mut fields: Vec<(String, Json)> = vec![
        (
            "alpha_pattern".into(),
            Json::Object(
                alpha_pattern
                    .into_iter()
                    .map(|(k, v)| (k, Json::from_f64(v).unwrap_or(Json::Null)))
                    .collect(),
            ),
        ),
        ("base_model_name_or_path".into(), Json::Null),
        ("bias".into(), str_("none")),
        ("fan_in_fan_out".into(), Json::Bool(false)),
        ("inference_mode".into(), Json::Bool(true)),
        ("init_lora_weights".into(), Json::Bool(true)),
        ("layers_pattern".into(), Json::Null),
        ("layers_to_transform".into(), Json::Null),
        ("lora_alpha".into(), Json::from_f64(r0 as f64).unwrap_or(Json::Null)),
        ("lora_dropout".into(), Json::from_u64(0)),
        ("modules_to_save".into(), Json::Null),
        ("peft_type".into(), str_("LORA")),
        ("r".into(), Json::from_u64(r0 as u64)),
        (
            "rank_pattern".into(),
            Json::Object(
                rank_pattern
                    .into_iter()
                    .map(|(k, v)| (k, Json::from_u64(v as u64)))
                    .collect(),
            ),
        ),
        ("revision".into(), Json::Null),
        ("target_modules".into(), Json::Array(targets.into_iter().map(|t| str_(&t)).collect())),
        ("task_type".into(), str_("CAUSAL_LM")),
        ("use_dora".into(), Json::Bool(false)),
        ("use_rslora".into(), Json::Bool(false)),
    ];
    fields.sort_by(|a, b| a.0.cmp(&b.0));
    let mut cfg = String::from("{\n");
    for (i, (k, v)) in fields.iter().enumerate() {
        cfg.push_str("  ");
        json::write_string(k, &mut cfg);
        cfg.push_str(": ");
        cfg.push_str(&v.to_json());
        cfg.push_str(if i + 1 < fields.len() { ",\n" } else { "\n" });
    }
    cfg.push_str("}\n");
    write_atomic_file(
        &out_dir.join("adapter_config.json"),
        "peft-cfg",
        cfg.as_bytes(),
        active_inputs,
    )
}

fn write_gguf_lora_export(
    out_file: &Path,
    entries: &[EditBundleEntry],
    dtype: ExportDtype,
    gguf_arch: &str,
    active_inputs: &[&Path],
) -> Result<()> {
    let max_r = entries.iter().map(|e| e.rank).max().unwrap_or(1);
    let alpha_f64 = max_r as f64;
    let metadata = vec![
        ("general.type".to_string(), Value::String("adapter".to_string())),
        ("general.architecture".to_string(), Value::String(gguf_arch.to_string())),
        ("adapter.type".to_string(), Value::String("lora".to_string())),
        ("adapter.lora.alpha".to_string(), Value::F32(alpha_f64 as f32)),
    ];
    let ggml_ty = match dtype {
        ExportDtype::F32 => GgmlType::F32,
        ExportDtype::Bf16 => GgmlType::BF16,
    };
    let mut specs = Vec::with_capacity(entries.len() * 2);
    let mut payloads = Vec::with_capacity(entries.len() * 2);

    for e in entries {
        let stem = format!("blk.{}.{}.weight", e.layer, e.module.gguf_lora_name());
        let a_vals = transpose_q_to_lora_a(&e.q_f64, e.in_features, e.rank);
        let a_bytes = encode_f64_slice(&a_vals, dtype, &format!("{stem}.lora_a"))?;
        let b_scale = (e.rank as f64) / alpha_f64;
        let b_vals: Vec<f64> = if (b_scale - 1.0).abs() == 0.0 {
            e.p_f64.clone()
        } else {
            e.p_f64.iter().map(|&v| v * b_scale).collect()
        };
        let b_bytes = encode_f64_slice(&b_vals, dtype, &format!("{stem}.lora_b"))?;

        specs.push(TensorSpec {
            name: format!("{stem}.lora_a"),
            ty: ggml_ty,
            dims: vec![e.in_features, e.rank],
        });
        payloads.push(a_bytes);
        specs.push(TensorSpec {
            name: format!("{stem}.lora_b"),
            ty: ggml_ty,
            dims: vec![e.rank, e.out_features],
        });
        payloads.push(b_bytes);
    }

    let mut w = GgufWriter::new(Vec::new(), &metadata, specs)?;
    for p in &payloads {
        w.write_tensor(p)?;
    }
    let buf = w.finish()?;
    write_atomic_file(out_file, "gguf-lora", &buf, active_inputs)
}

fn check_export_destination(
    model_path: &Path,
    edits_path: &Path,
    out_path: &Path,
    format: ExportFormat,
) -> Result<()> {
    let resolved_out = resolve_path_no_create(out_path)?;
    if model_path.is_dir() {
        let canon_model = std::fs::canonicalize(model_path)
            .map_err(|e| Error::Io(format!("{}: {e}", model_path.display())))?;
        if resolved_out == canon_model || resolved_out.starts_with(&canon_model) {
            return Err(Error::InvalidArgument(format!(
                "refusing in-place checkpoint overwrite: out ({}) resolves inside --model ({})",
                out_path.display(),
                model_path.display()
            )));
        }
    }
    match format {
        ExportFormat::Peft => {
            if model_path.is_dir() {
                let _ = check_distinct_dirs(model_path, out_path)?;
            }
            match std::fs::symlink_metadata(out_path) {
                Ok(md) => {
                    if md.file_type().is_symlink() || !md.file_type().is_dir() {
                        return Err(Error::InvalidArgument(format!(
                            "refusing to write PEFT export to symlink or non-directory path: {}",
                            out_path.display()
                        )));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(Error::Io(format!("{}: {e}", out_path.display()))),
            }
            let active = [model_path, edits_path];
            check_write_destination(&out_path.join("adapter_model.safetensors"), &active)?;
            check_write_destination(&out_path.join("adapter_config.json"), &active)?;
        }
        ExportFormat::GgufLora | ExportFormat::EditSafetensors => {
            check_write_destination(out_path, &[model_path, edits_path])?;
        }
    }
    Ok(())
}

/// Header-only, zero-GPU portable adapter export (`peft`, `gguf-lora`, or `edit-safetensors`) from
/// `edits.json`, `session_state.json`, or `edit.safetensors`.
pub fn export_edits_to_adapter(
    model_path: &Path,
    edits_path: &Path,
    out_path: &Path,
    opts: &ExportEditsOpts,
) -> Result<ExportSummary> {
    opts.region_scale.validate()?;
    check_export_destination(model_path, edits_path, out_path, opts.format)?;
    let mut headers = open_base_headers(model_path)?;
    let mut eff_scale = opts.region_scale.clone();
    if eff_scale.loop_layers.is_none() {
        eff_scale.loop_layers = headers.loop_layers();
    }

    let is_st = edits_path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("safetensors"));
    let entries: Vec<EditBundleEntry> = if is_st {
        let bundle = parse_edit_bundle_safetensors(edits_path)?;
        let num_layers = headers.num_hidden_layers();
        let mut out = Vec::new();
        for mut e in bundle.entries {
            if num_layers.is_some_and(|n| e.layer >= n) && !opts.include_mtp {
                continue;
            }
            let gain = eff_scale.scale_for_layer(e.layer, num_layers)?;
            if gain == 0.0 {
                continue;
            }
            for x in &mut e.p_f64 {
                *x *= gain;
            }
            out.push(e);
        }
        out
    } else {
        let raw = read_bounded_utf8(edits_path, MAX_WSP_JSON_BYTES)?;
        let root = json::parse(&raw)?;
        let (ops, collinearity_floor): (Vec<ParsedReplayOp>, f64) = if is_session_json(&root) {
            let parsed = ParsedSessionState::parse_json(&root)?;
            (parsed.ops, parsed.collinearity_floor)
        } else {
            (parse_edits_json_v2(&raw)?, DEFAULT_COLLINEARITY_FLOOR)
        };
        ops_to_scaled_entries(&ops, &mut headers, &eff_scale, opts.include_mtp, collinearity_floor)?
    };

    if entries.is_empty() {
        return Err(Error::InvalidArgument(
            "wsp export: no active spine edits to export (check --include-mtp or --scale)".into(),
        ));
    }

    let active_inputs = [model_path, edits_path];
    match opts.format {
        ExportFormat::Peft => write_peft_export(
            out_path,
            &entries,
            opts.dtype,
            headers.decoder_prefix(),
            headers.shared_plural(),
            &[edits_path],
        )?,
        ExportFormat::GgufLora => write_gguf_lora_export(
            out_path,
            &entries,
            opts.dtype,
            headers.gguf_arch(),
            &active_inputs,
        )?,
        ExportFormat::EditSafetensors => save_edit_bundle_safetensors_with_dtype_and_inputs(
            out_path,
            &entries,
            opts.dtype,
            &[("source", "rustymetal-wsp-export")],
            &active_inputs,
        )?,
    }

    let max_rank = entries.iter().map(|e| e.rank).max().unwrap_or(0);
    Ok(ExportSummary {
        format: opts.format,
        dtype: opts.dtype,
        tensors_exported: entries.len(),
        max_rank,
        out_path: out_path.to_path_buf(),
    })
}
