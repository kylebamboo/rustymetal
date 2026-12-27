//! `extent seal`: local staging-only `ScatterAddRows` `imatrix` under `ExecMode::Exact`,
//! `--quant auto | bf16 | q8_0 | q4_k | q6_k | ...`, `NVFP4`/decode-only refusal,
//! `--allow-unexamined` gate, and atomic `.extent.gguf` v1 serialization via `GgufWriter::new`
//! (`approved-spec.md` §§3.1–3.2, 5, 6, 8.1; `docs/FP_CONTRACT_EXTENT.md` §6).

use super::compat::fold_router_rotation_only_f32;
use super::format::{
    EXTENT_SCHEMA_VERSION, ExtentMetadata, ExtentTensorKind, ExtentTensorPayload, write_extent_gguf,
};
use super::forward::{OpenLayerParams, forward_with_extent_overlay};
use super::receipt::SealReceipt;
use super::staging::StagingDir;
use super::study::{StagingAuxMeta, ensure_exact_mode, load_open_weights_safetensors};
use super::{core_fingerprint_sha256, open_nofollow_regular};
use crate::gguf::{self, GgmlType};
use crate::nn::LlamaModel;
use crate::tokenizer::Tokenizer;
use crate::{Array, BinaryOp, Dtype, Error, Result};
use reference::gguf::GgufFormat;
use reference::gguf_quant::quantize;
use std::collections::BTreeMap;
use std::path::Path;

/// Quantization policy for `extent seal`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SealQuantPolicy {
    Auto,
    Fixed(GgmlType),
}

impl SealQuantPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        if s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        let ty = parse_seal_ggml_type(s)?;
        if ty == GgmlType::NVFP4 {
            return Err(Error::Unsupported(
                "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
            ));
        }
        Ok(Self::Fixed(ty))
    }

    pub fn label(&self) -> String {
        match self {
            Self::Auto => "auto".into(),
            Self::Fixed(ty) => ty.name().to_owned(),
        }
    }
}

fn parse_seal_ggml_type(s: &str) -> Result<GgmlType> {
    let lower = s.to_ascii_lowercase();
    match lower.as_str() {
        "f32" => Ok(GgmlType::F32),
        "f16" => Ok(GgmlType::F16),
        "bf16" => Ok(GgmlType::BF16),
        "q8_0" => Ok(GgmlType::Q8_0),
        "q4_0" => Ok(GgmlType::Q4_0),
        "q4_1" => Ok(GgmlType::Q4_1),
        "q5_0" => Ok(GgmlType::Q5_0),
        "q5_1" => Ok(GgmlType::Q5_1),
        "q2_k" => Ok(GgmlType::Q2_K),
        "q3_k" => Ok(GgmlType::Q3_K),
        "q4_k" | "q4_k_m" => Ok(GgmlType::Q4_K),
        "q5_k" => Ok(GgmlType::Q5_K),
        "q6_k" => Ok(GgmlType::Q6_K),
        "iq4_nl" => Ok(GgmlType::IQ4_NL),
        "iq4_xs" => Ok(GgmlType::IQ4_XS),
        "mxfp4" => Ok(GgmlType::MXFP4),
        "nvfp4" => Ok(GgmlType::NVFP4),
        "q1_0" => Ok(GgmlType::Q1_0),
        "q2_0" => Ok(GgmlType::Q2_0),
        "ptq1_0" => Ok(GgmlType::PTQ1_0),
        other => Err(Error::InvalidArgument(format!("unknown seal --quant type {other:?}"))),
    }
}

fn ggml_type_to_encodable_format(ty: GgmlType) -> Option<GgufFormat> {
    match ty {
        GgmlType::Q8_0 => Some(GgufFormat::Q8_0),
        GgmlType::Q4_0 => Some(GgufFormat::Q4_0),
        GgmlType::Q4_1 => Some(GgufFormat::Q4_1),
        GgmlType::Q5_0 => Some(GgufFormat::Q5_0),
        GgmlType::Q5_1 => Some(GgufFormat::Q5_1),
        GgmlType::Q2_K => Some(GgufFormat::Q2K),
        GgmlType::Q3_K => Some(GgufFormat::Q3K),
        GgmlType::Q4_K => Some(GgufFormat::Q4K),
        GgmlType::Q5_K => Some(GgufFormat::Q5K),
        GgmlType::Q6_K => Some(GgufFormat::Q6K),
        GgmlType::IQ4_NL => Some(GgufFormat::IQ4NL),
        GgmlType::IQ4_XS => Some(GgufFormat::IQ4XS),
        GgmlType::MXFP4 => Some(GgufFormat::MXFP4),
        GgmlType::Q1_0 => Some(GgufFormat::Q1_0),
        GgmlType::Q2_0 => Some(GgufFormat::Q2_0),
        GgmlType::PTQ1_0 => Some(GgufFormat::PTQ1_0),
        _ => None,
    }
}

/// Whether `ty` uses importance-matrix weights during quantization (`Q8_0`/`MXFP4`/`BF16` ignore them).
pub fn seal_type_uses_imatrix(ty: GgmlType) -> bool {
    !matches!(ty, GgmlType::Q8_0 | GgmlType::MXFP4 | GgmlType::BF16 | GgmlType::F16 | GgmlType::F32)
}

/// Inspect per-`(layer, role)` `GgmlType` of a Core GGUF checkpoint (`--quant auto`).
fn core_gguf_role_types(path: &Path) -> Result<BTreeMap<(u32, &'static str), GgmlType>> {
    let mut map = BTreeMap::new();
    let meta = std::fs::metadata(path)
        .map_err(|e| Error::Io(format!("extent seal core {}: {e}", path.display())))?;
    if !meta.is_file() {
        return Ok(map);
    }
    let mut f = open_nofollow_regular(path)?;
    let (hdr, _) = gguf::parse_header_from_open_file(&mut f, path)?;
    for t in &hdr.tensors {
        let Some(rest) = t.name.strip_prefix("blk.") else { continue };
        let Some((l_str, suffix)) = rest.split_once('.') else { continue };
        let Ok(layer) = l_str.parse::<u32>() else { continue };
        match suffix {
            "ffn_gate_exps.weight" => { map.insert((layer, "gate"), t.ty); }
            "ffn_up_exps.weight" => { map.insert((layer, "up"), t.ty); }
            "ffn_gate_up_exps.weight" => {
                map.insert((layer, "gate"), t.ty);
                map.insert((layer, "up"), t.ty);
            }
            "ffn_down_exps.weight" => { map.insert((layer, "down"), t.ty); }
            _ => {}
        }
    }
    Ok(map)
}

/// Local staging-only importance matrix stats for one `(layer, role)`:
/// `in_sum2[e * K + c]` and `counts[e]` for open experts `e in 0..ΔE`.
#[derive(Clone, Debug)]
pub struct LocalImatrixStats {
    pub delta_e: usize,
    pub cols: usize,
    pub in_sum2: Vec<f32>,
    pub counts: Vec<u64>,
}

/// Collect local staging-only `in_sum2 [ΔE, K]` + `counts [ΔE]` under `ExecMode::Exact` via
/// `Array::try_scatter_add_rows` + `reference::ops::add`, bypassing full `ImatrixCollector`
/// Qwen4/Gemma 4 PLE refusals (`approved-spec.md` §3.2).
pub fn collect_local_staging_imatrix(
    model: &LlamaModel,
    open_layers: &BTreeMap<usize, OpenLayerParams>,
    calib_token_seqs: &[Vec<u32>],
) -> Result<BTreeMap<(usize, &'static str), LocalImatrixStats>> {
    ensure_exact_mode(model, "seal")?;
    let mut stats: BTreeMap<(usize, &'static str), LocalImatrixStats> = BTreeMap::new();
    for (&l, op) in open_layers {
        let d = op.gate.shape()[2];
        let inter = op.down.shape()[2];
        stats.insert(
            (l, "gate_up"),
            LocalImatrixStats { delta_e: op.delta_e, cols: d, in_sum2: vec![0.0_f32; op.delta_e * d], counts: vec![0; op.delta_e] },
        );
        stats.insert(
            (l, "down"),
            LocalImatrixStats { delta_e: op.delta_e, cols: inter, in_sum2: vec![0.0_f32; op.delta_e * inter], counts: vec![0; op.delta_e] },
        );
    }

    let dev = model.device;
    for toks in calib_token_seqs {
        if toks.is_empty() {
            continue;
        }
        let (_h, _caps, taps) = forward_with_extent_overlay(model, toks, None, open_layers, &[], true)?;
        for tap in taps {
            crate::eval(&[&tap.idx, &tap.h_in, &tap.act_in])?;
            let idx_raw = tap.idx.to_bits()?;
            let m = idx_raw.len();
            let mut local_idx = Vec::with_capacity(m);
            let mut hit_counts = vec![0u64; tap.delta_e];
            for &id in &idx_raw {
                let u = id as usize;
                if u >= tap.e_core && u < tap.e_core + tap.delta_e {
                    let le = u - tap.e_core;
                    local_idx.push(le as u32);
                    hit_counts[le] += 1;
                } else {
                    local_idx.push(u32::MAX); // skipped by scatter_add_rows
                }
            }
            let loc_arr = Array::from_indices(&local_idx, &[m], dev)?;

            for (role, x_arr) in [("gate_up", &tap.h_in), ("down", &tap.act_in)] {
                let k = x_arr.shape()[2];
                let x_f32 = x_arr.try_astype(Dtype::F32)?.try_reshape(&[m, k])?;
                let x2 = x_f32.try_binary(&x_f32, BinaryOp::Mul)?;
                let base = Array::scalar(0.0, dev)?.try_broadcast_to(&[tap.delta_e, k])?;
                let sum2_arr = Array::try_scatter_add_rows(&base, &loc_arr, &x2)?;
                crate::eval(&[&sum2_arr])?;
                let delta_sum2 = sum2_arr.to_vec()?;
                if let Some(st) = stats.get_mut(&(tap.layer, role)) {
                    for (acc, &v) in st.in_sum2.iter_mut().zip(&delta_sum2) {
                        *acc = reference::ops::add(*acc, v);
                    }
                    for (c, &hc) in st.counts.iter_mut().zip(&hit_counts) {
                        *c = c.saturating_add(hc);
                    }
                }
            }
        }
    }
    Ok(stats)
}

/// Options for `extent seal`.
#[derive(Clone, Debug)]
pub struct ExtentSealOptions {
    pub quant: SealQuantPolicy,
    pub use_imatrix: bool,
    pub allow_unexamined: bool,
    pub target_core_path: Option<std::path::PathBuf>,
    /// Optional per-layer orthogonal `[D, D]` alignment `R_l` folded into `W_router_extent`
    /// alone (`s_l = 1.0`, never scaling by `s_l > 1`; `approved-spec.md` §8.1 `b1aa8b41`).
    pub router_rotation_by_layer: BTreeMap<usize, Vec<f32>>,
}

impl Default for ExtentSealOptions {
    fn default() -> Self {
        Self {
            quant: SealQuantPolicy::Auto,
            use_imatrix: false,
            allow_unexamined: false,
            target_core_path: None,
            router_rotation_by_layer: BTreeMap::new(),
        }
    }
}

/// Seal a `.extent.open/` staging directory into an atomic `.extent.gguf` v1 sidecar using
/// `GgufWriter::new` (`general.alignment = 256`, NEVER `new_padded`) (`approved-spec.md` §3.1–3.2, §6).
pub fn seal_extent_workspace(
    model: &LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    workspace_dir: &Path,
    output_path: &Path,
    opts: &ExtentSealOptions,
) -> Result<(SealReceipt, Vec<String>)> {
    let (staging, recovered) = StagingDir::open_exclusive(workspace_dir)?;
    let mut warnings = Vec::new();
    if let Some(msg) = recovered {
        warnings.push(msg);
    }
    let m = &staging.manifest;
    let core_fp = core_fingerprint_sha256(core_model_path)?;
    if m.core_fingerprint_sha256 != core_fp {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: core fingerprint mismatch for '{}' (expected {}, core {core_fp})",
            m.extent_id, m.core_fingerprint_sha256
        )));
    }
    if !opts.allow_unexamined && !(m.exam_passed && m.exam_step_seq == Some(m.step_seq)) {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: workspace {} has no passing exam for step_seq {} (pass --allow-unexamined)",
            m.extent_id, m.step_seq
        )));
    }
    let target_core = opts.target_core_path.as_deref().unwrap_or(core_model_path);
    let target_core_fp = if opts.target_core_path.is_some() {
        core_fingerprint_sha256(target_core)?
    } else {
        core_fp
    };
    let core_role_types = core_gguf_role_types(target_core)?;

    let weights_path = workspace_dir.join(&m.weights_file);
    let open_layers = load_open_weights_safetensors(&weights_path, m, model.device)?;
    let aux = StagingAuxMeta::load(workspace_dir)?;

    let imatrix_stats = if opts.use_imatrix {
        let seqs: Vec<Vec<u32>> = aux
            .anchor_probes
            .iter()
            .map(|p| -> Result<Vec<u32>> {
                let mut t = tokenizer.encode(p, true)?;
                if t.is_empty() { t.push(0); }
                Ok(t)
            })
            .collect::<Result<Vec<_>>>()?;
        Some(collect_local_staging_imatrix(model, &open_layers, &seqs)?)
    } else {
        None
    };

    for &rot_layer in opts.router_rotation_by_layer.keys() {
        if !m.target_layers.iter().any(|&l| l as usize == rot_layer) {
            return Err(Error::InvalidArgument(format!(
                "extent seal: router_rotation_by_layer contains layer {rot_layer} outside target_layers {:?}",
                m.target_layers
            )));
        }
    }

    let mut payloads: Vec<ExtentTensorPayload> = Vec::new();
    let mut warned_zero_hits = std::collections::BTreeSet::new();

    for (&l_u32, &de_u32) in m.target_layers.iter().zip(&m.experts_added_per_layer) {
        let (l, delta_e) = (l_u32 as usize, de_u32 as usize);
        let op = open_layers.get(&l).ok_or_else(|| Error::Internal(format!("missing layer {l}")))?;
        let d = op.router_w.shape()[1];
        let inter = op.up.shape()[1];

        // Control tensors (F32 only; ggml innermost-first `ne`).
        let rw_sealed = if let Some(rot) = opts.router_rotation_by_layer.get(&l) {
            fold_router_rotation_only_f32(&op.router_w, rot)?
        } else {
            op.router_w.clone()
        };
        payloads.push(f32_payload(ExtentTensorKind::RouterWeight.tensor_name(l_u32), vec![d, delta_e], &rw_sealed)?);
        payloads.push(f32_payload(ExtentTensorKind::RouterBias.tensor_name(l_u32), vec![delta_e], &op.router_b)?);
        if let Some(ref sc) = op.down_exps_scale {
            payloads.push(f32_payload(ExtentTensorKind::DownExpsScale.tensor_name(l_u32), vec![delta_e], sc)?);
        }
        if let Some(ref epb) = op.exp_probs_b {
            payloads.push(f32_payload(ExtentTensorKind::ExpProbsBias.tensor_name(l_u32), vec![delta_e], epb)?);
        }

        // Expert weights (ggml innermost-first `ne`: `[K, N, ΔE]`).
        for (kind, role_label, im_role, arr, k_in, n_out) in [
            (ExtentTensorKind::GateExps, "gate", "gate_up", &op.gate, d, inter),
            (ExtentTensorKind::UpExps, "up", "gate_up", &op.up, d, inter),
            (ExtentTensorKind::DownExps, "down", "down", &op.down, inter, d),
        ] {
            let target_ty = match opts.quant {
                SealQuantPolicy::Auto => core_role_types
                    .get(&(l_u32, role_label))
                    .copied()
                    .unwrap_or(GgmlType::BF16),
                SealQuantPolicy::Fixed(ty) => ty,
            };
            if target_ty == GgmlType::NVFP4 {
                return Err(Error::Unsupported(
                    "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)".into(),
                ));
            }
            let can_encode = matches!(target_ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
                || ggml_type_to_encodable_format(target_ty).is_some();
            if !can_encode {
                return Err(Error::Unsupported(format!(
                    "extent: REFUSED: seal --quant auto cannot encode {} at blk.{l_u32}.{role_label}; pass --quant",
                    target_ty.name()
                )));
            }
            if !k_in.is_multiple_of(target_ty.block_size()) {
                return Err(Error::Format(format!(
                    "extent: REFUSED: seal --quant auto cannot encode {} at blk.{l_u32}.{role_label}; pass --quant",
                    target_ty.name()
                )));
            }
            let bytes = encode_expert_tensor(
                arr,
                delta_e,
                n_out,
                k_in,
                target_ty,
                imatrix_stats.as_ref().and_then(|s| s.get(&(l, im_role))),
                l_u32,
                &mut warned_zero_hits,
                &mut warnings,
            )?;
            payloads.push(ExtentTensorPayload {
                name: kind.tensor_name(l_u32),
                ty: target_ty,
                dims: vec![k_in, n_out, delta_e],
                bytes,
            });
        }
    }

    let exam_score_at_seal = m.exam_score.unwrap_or(0.0).clamp(0.0, 1.0);
    let meta = ExtentMetadata {
        schema_version: EXTENT_SCHEMA_VERSION,
        id: m.extent_id.clone(),
        core_arch: m.core_arch.clone(),
        core_fingerprint_sha256: target_core_fp,
        core_compat_sha256: m.core_compat_sha256.clone(),
        target_layers: m.target_layers.clone(),
        experts_added_per_layer: m.experts_added_per_layer.clone(),
        doc_count: m.doc_sha256s.len() as u32,
        doc_sha256s: m.doc_sha256s.clone(),
        index_card: aux.index_card,
        anchor_probes: aux.anchor_probes,
        exam_score_at_seal,
        quant_policy: opts.quant.label(),
        imatrix_used: opts.use_imatrix,
        compacted_from: None,
    };

    let output_sha256 = write_extent_gguf(output_path, &meta, &payloads)?;
    let bytes = std::fs::metadata(output_path)
        .map_err(|e| Error::Io(format!("extent seal stat {}: {e}", output_path.display())))?
        .len();

    Ok((
        SealReceipt {
            extent_id: m.extent_id.clone(),
            output: output_path.display().to_string(),
            output_sha256,
            quant: opts.quant.label(),
            doc_count: m.doc_sha256s.len() as u32,
            exam_score_at_seal,
            bytes,
        },
        warnings,
    ))
}

fn f32_payload(name: String, dims: Vec<usize>, arr: &Array) -> Result<ExtentTensorPayload> {
    let vals = arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    Ok(ExtentTensorPayload { name, ty: GgmlType::F32, dims, bytes })
}

#[allow(clippy::too_many_arguments)]
fn encode_expert_tensor(
    arr: &Array,
    delta_e: usize,
    n_out: usize,
    k_in: usize,
    ty: GgmlType,
    im: Option<&LocalImatrixStats>,
    layer_u32: u32,
    warned: &mut std::collections::BTreeSet<(u32, usize)>,
    warnings: &mut Vec<String>,
) -> Result<Vec<u8>> {
    match ty {
        GgmlType::BF16 => {
            let bits = arr.try_astype(Dtype::BF16)?.try_contiguous()?.to_bits()?;
            let mut out = Vec::with_capacity(bits.len() * 2);
            for w in bits {
                out.extend_from_slice(&(w as u16).to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::F16 => {
            let bits = arr.try_astype(Dtype::F16)?.try_contiguous()?.to_bits()?;
            let mut out = Vec::with_capacity(bits.len() * 2);
            for w in bits {
                out.extend_from_slice(&(w as u16).to_le_bytes());
            }
            Ok(out)
        }
        GgmlType::F32 => {
            let vals = arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
            let mut out = Vec::with_capacity(vals.len() * 4);
            for f in vals {
                out.extend_from_slice(&f.to_le_bytes());
            }
            Ok(out)
        }
        other => {
            let fmt = ggml_type_to_encodable_format(other).ok_or_else(|| {
                Error::Unsupported(format!(
                    "extent: REFUSED: seal --quant auto cannot encode {} at blk.{layer_u32}.weight; pass --quant",
                    other.name()
                ))
            })?;
            let vals = arr.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
            let mut out = Vec::new();
            let use_w = seal_type_uses_imatrix(other);
            for e in 0..delta_e {
                let mut col_w: Option<Vec<f32>> = None;
                if use_w && let Some(st) = im {
                    let cnt = st.counts[e];
                    if cnt == 0 {
                        if warned.insert((layer_u32, e)) {
                            warnings.push(format!(
                                "extent seal: warning: blk.{layer_u32} expert {e} 0 hits; unit imatrix 1.0"
                            ));
                        }
                        col_w = Some(vec![1.0_f32; k_in]);
                    } else {
                        let base = e * k_in;
                        let inv = 1.0_f32 / (cnt as f32);
                        col_w = Some(
                            st.in_sum2[base..base + k_in]
                                .iter()
                                .map(|&s| {
                                    let m = s * inv;
                                    if m.is_finite() && m > 0.0 { m } else { 1.0_f32 }
                                })
                                .collect(),
                        );
                    }
                }
                for r in 0..n_out {
                    let row0 = (e * n_out + r) * k_in;
                    let row = &vals[row0..row0 + k_in];
                    let qbytes = quantize(fmt, row, col_w.as_deref()).map_err(Error::Format)?;
                    out.extend_from_slice(&qbytes);
                }
            }
            Ok(out)
        }
    }
}
