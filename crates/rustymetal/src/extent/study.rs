//! `extent init`, `extent cache-teacher`, safetensors staging I/O, and default anchor probes
//! (`approved-spec.md` §§1, 3.3, 5, 6; `docs/FP_CONTRACT_EXTENT.md` §5).

use super::format::{ANCHOR_PROBE_COUNT, ExtentTensorKind, MAX_INDEX_CARD_BYTES};
use super::forward::{OpenLayerParams, check_gemma4_yoco_boundary, forward_with_extent_overlay};
use super::receipt::{CacheTeacherReceipt, InitReceipt};
use super::rmtc::{
    RMTC_FLAG_EXACT, RMTC_K_TOP, RmtcHeader, build_rmtc_records_from_logits, parse_sha256_bytes,
    write_rmtc_file,
};
use super::staging::{
    STAGING_SCHEMA, StagingDir, StagingManifest, atomic_write_file, check_duplicate_doc_sha256,
};
use super::{
    CoreCompatMeta, core_compat_sha256, core_fingerprint_sha256, doc_sha256, is_valid_extent_id,
    open_nofollow_regular, unsafe_path_err,
};
use crate::json::{self, Json, json_quote};
use crate::moe::Experts;
use crate::nn::{ArchId, LlamaModel};
use crate::safetensors::{SafeTensors, encode_raw_safetensors};
use crate::tokenizer::Tokenizer;
use crate::{Array, Device, Dtype, Error, ExecMode, MatmulImpl, Result};
use kernels::metal::sys::FileLock;
use reference::rng::Rng;
use reference::rope::ln_f64;
use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

/// Default 16 deterministic anchor probe strings (`ANCHOR_PROBE_COUNT = 16`).
pub const DEFAULT_ANCHOR_PROBES: [&str; ANCHOR_PROBE_COUNT] = [
    "The capital of France is Paris.",
    "Water freezes at zero degrees Celsius.",
    "In mathematics, the square root of 16 is 4.",
    "The Earth orbits the Sun once every year.",
    "A triangle has three sides and three angles.",
    "Oxygen is essential for human respiration.",
    "Rust ensures memory safety without a garbage collector.",
    "Binary search runs in logarithmic time.",
    "Gravity pulls objects toward the center of the Earth.",
    "The speed of light in vacuum is constant.",
    "Photosynthesis converts sunlight into chemical energy.",
    "Prime numbers are divisible only by one and themselves.",
    "A byte consists of eight binary bits.",
    "The Pacific Ocean is the largest ocean on Earth.",
    "DNA carries genetic instructions for living organisms.",
    "An algorithm is a finite sequence of well-defined steps.",
];

/// Require `ExecMode::Exact` and `MatmulImpl::Exact` (exit `2` pinned string).
pub fn ensure_exact_mode(model: &LlamaModel, cmd: &str) -> Result<()> {
    if model.exec_mode != ExecMode::Exact || model.matmul_impl != MatmulImpl::Exact {
        return Err(Error::InvalidArgument(format!(
            "extent {cmd} requires ExecMode::Exact (T2)"
        )));
    }
    Ok(())
}

/// Exact median helper (`docs/FP_CONTRACT_EXTENT.md` §5): refuses empty or non-finite input,
/// sorts via `f32::total_cmp`, picks middle on odd length, and uses single `f32((f64(a)+f64(b))/2)`
/// on even length.
pub fn median_f32_t0(vals: &[f32], non_finite_err: &str) -> Result<f32> {
    if vals.is_empty() || vals.iter().any(|v| !v.is_finite()) {
        return Err(Error::InvalidArgument(non_finite_err.into()));
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(f32::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        Ok(sorted[n / 2])
    } else {
        let a = f64::from(sorted[n / 2 - 1]);
        let b = f64::from(sorted[n / 2]);
        Ok(((a + b) / 2.0) as f32)
    }
}

/// Compute LFM2 open router initial bias `z0` from the minimum k-th selection score across probes
/// (`docs/FP_CONTRACT_EXTENT.md` §5).
pub fn lfm2_open_router_bias_z0(boundary_kth_score: f32) -> Result<f32> {
    if !boundary_kth_score.is_finite() {
        return Err(Error::InvalidArgument(
            "extent init: non-finite core selection score".into(),
        ));
    }
    let target = reference::ops::sub(boundary_kth_score, 0.0625_f32);
    if target <= 0.0 {
        return Ok(-8.0_f32);
    }
    let max_t = 1.0_f64 - (1.0_f64 / 4096.0_f64);
    let t = f64::from(target).min(max_t);
    let z0 = (ln_f64(t) - ln_f64(1.0_f64 - t)) as f32;
    if !z0.is_finite() {
        return Err(Error::InvalidArgument(
            "extent init: non-finite LFM2 router bias z0".into(),
        ));
    }
    Ok(z0)
}

/// Canonical `extent.core_arch` tag for Slice 1 training (`Gemma 4` & `LFM2` BF16 Cores).
pub fn extent_core_arch_tag(model: &LlamaModel) -> Result<&'static str> {
    match model.arch_id() {
        ArchId::Gemma4 => Ok("gemma4"),
        ArchId::Lfm2 => Ok("lfm2moe"),
        ArchId::NemotronH => Err(Error::Unsupported(
            "extent: REFUSED: Slice 1 training supports BF16 Gemma 4 and LFM2 Cores only (arch=nemotron_h_moe)".into(),
        )),
        other => Err(Error::Unsupported(format!(
            "extent: REFUSED: --extent applies only to sparse MoE decoder models (arch={})",
            other.canonical_label()
        ))),
    }
}

/// Verify BF16 Core expert weights at every target layer (Slice 1 lock).
pub fn verify_bf16_core_layers(model: &mut LlamaModel, target_layers: &[u32]) -> Result<()> {
    for &l_u32 in target_layers {
        let l = l_u32 as usize;
        let view = model.sparse_moe_layer_mut(l).ok_or_else(|| {
            Error::InvalidArgument(format!(
                "extent init: layer {l} has no router (refusing extent on a dense block)"
            ))
        })?;
        for ex in [view.up, view.down] {
            match ex {
                Experts::Dense { w } if w.dtype() == Dtype::BF16 => {}
                other => {
                    let fmt = crate::moe::split::experts_format_label(other);
                    return Err(Error::Unsupported(format!(
                        "extent: REFUSED: Slice 1 training requires BF16 Core weights (layer {l} is {fmt})"
                    )));
                }
            }
        }
        if let Some(g) = view.gate {
            match g {
                Experts::Dense { w } if w.dtype() == Dtype::BF16 => {}
                other => {
                    let fmt = crate::moe::split::experts_format_label(other);
                    return Err(Error::Unsupported(format!(
                        "extent: REFUSED: Slice 1 training requires BF16 Core weights (layer {l} is {fmt})"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Build quant-invariant [`CoreCompatMeta`] for `extent.core_compat_sha256`.
pub fn build_core_compat_meta(model: &LlamaModel, tok_sha256: &str) -> Result<CoreCompatMeta> {
    let arch = extent_core_arch_tag(model)?.to_owned();
    let (num_experts, top_k) = model.moe_geometry();
    let (num_layers, expert_inter, num_kv_shared, is_swa_bits, ple_dim, routing_kind) =
        if let Some(g4) = model.gemma4.as_deref() {
            (
                model.layers.len(),
                g4.config.expert_intermediate_size,
                g4.config.num_kv_shared_layers,
                g4.config.is_swa.iter().map(|&b| u8::from(b)).collect(),
                g4.config.hidden_size_per_layer_input,
                "softmax_norm".to_owned(),
            )
        } else if let Some(nh) = model.nemotron_h.as_deref() {
            let nl = if nh.config.lfm2.is_some() { nh.layers.len() / 2 } else { nh.layers.len() };
            let inter = nh.config.ff.iter().copied().max().unwrap_or(model.config.intermediate_size);
            (nl, inter, 0, Vec::new(), 0, "sigmoid_v3".to_owned())
        } else {
            (model.layers.len(), model.config.intermediate_size, 0, Vec::new(), 0, "softmax".to_owned())
        };
    Ok(CoreCompatMeta {
        arch,
        num_layers,
        hidden_size: model.config.hidden_size,
        expert_intermediate_size: expert_inter,
        num_experts,
        top_k,
        vocab_size: model.config.vocab_size,
        topology: "split".to_owned(),
        routing_kind,
        n_group: 1,
        num_kv_shared_layers: num_kv_shared,
        is_swa_bits,
        hc_mult: 1,
        ple_dim,
        tokenizer_sha256: tok_sha256.to_owned(),
    })
}

/// Serialize open layer weights (`BF16` experts + `F32` router/scale/bias) into an 8B-padded
/// safetensors byte buffer.
pub fn encode_open_weights_safetensors(
    layers: &BTreeMap<usize, OpenLayerParams>,
) -> Result<(Vec<u8>, String)> {
    let mut owned: Vec<(String, String, Vec<usize>, Vec<u8>)> = Vec::new();
    for (&l, op) in layers {
        let lu = l as u32;
        let push_f32 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, a: &Array| -> Result<()> {
            let v = a.try_astype(Dtype::F32)?.try_contiguous()?.to_vec()?;
            let mut bytes = Vec::with_capacity(v.len() * 4);
            for f in v {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            out.push((name, "F32".into(), a.shape().to_vec(), bytes));
            Ok(())
        };
        let push_bf16 = |out: &mut Vec<(String, String, Vec<usize>, Vec<u8>)>, name: String, a: &Array| -> Result<()> {
            let b = a.try_astype(Dtype::BF16)?.try_contiguous()?.to_bits()?;
            let mut bytes = Vec::with_capacity(b.len() * 2);
            for w in b {
                bytes.extend_from_slice(&(w as u16).to_le_bytes());
            }
            out.push((name, "BF16".into(), a.shape().to_vec(), bytes));
            Ok(())
        };
        push_f32(&mut owned, ExtentTensorKind::RouterWeight.tensor_name(lu), &op.router_w)?;
        push_f32(&mut owned, ExtentTensorKind::RouterBias.tensor_name(lu), &op.router_b)?;
        if let Some(ref sc) = op.down_exps_scale {
            push_f32(&mut owned, ExtentTensorKind::DownExpsScale.tensor_name(lu), sc)?;
        }
        if let Some(ref epb) = op.exp_probs_b {
            push_f32(&mut owned, ExtentTensorKind::ExpProbsBias.tensor_name(lu), epb)?;
        }
        push_bf16(&mut owned, ExtentTensorKind::GateExps.tensor_name(lu), &op.gate)?;
        push_bf16(&mut owned, ExtentTensorKind::UpExps.tensor_name(lu), &op.up)?;
        push_bf16(&mut owned, ExtentTensorKind::DownExps.tensor_name(lu), &op.down)?;
    }
    let refs: Vec<(&str, &str, &[usize], &[u8])> = owned
        .iter()
        .map(|(n, dt, sh, b)| (n.as_str(), dt.as_str(), sh.as_slice(), b.as_slice()))
        .collect();
    let bytes = encode_raw_safetensors(&refs, &[])?;
    let sha = crate::sha256::format_hex(&crate::sha256::sha256(&bytes));
    Ok((bytes, sha))
}

/// Load [`OpenLayerParams`] back from a staging `weights.gen-<N>.safetensors` file.
pub fn load_open_weights_safetensors(
    weights_path: &Path,
    manifest: &StagingManifest,
    device: Device,
) -> Result<BTreeMap<usize, OpenLayerParams>> {
    let st = match device {
        Device::Cpu => SafeTensors::open_with_buffer_limit(weights_path, device, 1 << 30)?,
        Device::Gpu => SafeTensors::open(weights_path, device)?,
    };
    let mut out = BTreeMap::new();
    for (&l_u32, &de_u32) in manifest.target_layers.iter().zip(&manifest.experts_added_per_layer) {
        let (l, delta_e) = (l_u32 as usize, de_u32 as usize);
        let req = |k: ExtentTensorKind| -> Result<Array> {
            let name = k.tensor_name(l_u32);
            st.get(&name)?.try_copy()
        };
        let opt = |k: ExtentTensorKind| -> Result<Option<Array>> {
            let name = k.tensor_name(l_u32);
            if st.info(&name).is_some() {
                Ok(Some(st.get(&name)?.try_copy()?))
            } else {
                Ok(None)
            }
        };
        let router_w = req(ExtentTensorKind::RouterWeight)?;
        let router_b = req(ExtentTensorKind::RouterBias)?;
        let down_exps_scale = opt(ExtentTensorKind::DownExpsScale)?;
        let exp_probs_b = opt(ExtentTensorKind::ExpProbsBias)?;
        let gate = req(ExtentTensorKind::GateExps)?;
        let up = req(ExtentTensorKind::UpExps)?;
        let down = req(ExtentTensorKind::DownExps)?;
        let mut to_eval: Vec<&Array> = vec![&router_w, &router_b, &gate, &up, &down];
        if let Some(ref sc) = down_exps_scale { to_eval.push(sc); }
        if let Some(ref eb) = exp_probs_b { to_eval.push(eb); }
        crate::eval(&to_eval)?;
        out.insert(l, OpenLayerParams { layer: l, delta_e, router_w, router_b, down_exps_scale, exp_probs_b, gate, up, down });
    }
    Ok(out)
}

/// Auxiliary staging metadata persisted alongside `manifest.json` (`anchors.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StagingAuxMeta {
    pub anchor_probes: Vec<String>,
    pub index_card: String,
    pub doc_id_to_sha256: BTreeMap<String, String>,
}

impl StagingAuxMeta {
    pub fn to_json(&self) -> String {
        let probes: Vec<String> = self.anchor_probes.iter().map(|s| json_quote(s)).collect();
        let docs: Vec<String> = self
            .doc_id_to_sha256
            .iter()
            .map(|(k, v)| format!("{}:{}", json_quote(k), json_quote(v)))
            .collect();
        format!(
            "{{\"anchor_probes\":[{}],\"index_card\":{},\"doc_id_to_sha256\":{{{}}}}}",
            probes.join(","),
            json_quote(&self.index_card),
            docs.join(","),
        )
    }

    pub fn load(dir: &Path) -> Result<Self> {
        let p = dir.join("anchors.json");
        let mut f = open_nofollow_regular(&p)?;
        let mut text = String::new();
        f.read_to_string(&mut text)
            .map_err(|e| Error::Io(format!("extent: {}: {e}", p.display())))?;
        let root = json::parse(&text)
            .map_err(|e| Error::Format(format!("extent: invalid anchors.json: {e}")))?;
        let anchor_probes = root
            .get("anchor_probes")
            .and_then(Json::as_array)
            .ok_or_else(|| Error::Format("anchors.json missing anchor_probes".into()))?
            .iter()
            .map(|v| v.as_str().map(str::to_owned).ok_or_else(|| Error::Format("non-string anchor probe".into())))
            .collect::<Result<Vec<_>>>()?;
        let index_card = root.get("index_card").and_then(Json::as_str).unwrap_or("").to_owned();
        let mut doc_id_to_sha256 = BTreeMap::new();
        if let Some(obj) = root.get("doc_id_to_sha256").and_then(Json::as_object) {
            for (k, v) in obj {
                if let Some(s) = v.as_str() {
                    doc_id_to_sha256.insert(k.clone(), s.to_owned());
                }
            }
        }
        Ok(Self { anchor_probes, index_card, doc_id_to_sha256 })
    }
}

/// Options for `extent init`.
#[derive(Clone, Debug)]
pub struct ExtentInitOptions {
    pub extent_id: String,
    pub layers: Vec<u32>,
    pub experts_per_layer: u32,
    pub seal_at_docs: u32,
    pub anchor_probes: Vec<String>,
    pub index_card: String,
    pub no_prefix_cache: bool,
    pub seed: u64,
}

/// Initialize a new `.extent.open/` staging workspace with step-0 anchor routing verification
/// (`approved-spec.md` §§1, 3.3, 5, 6; `docs/FP_CONTRACT_EXTENT.md` §5).
pub fn init_extent_workspace(
    model: &mut LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    workspace_dir: &Path,
    opts: &ExtentInitOptions,
) -> Result<InitReceipt> {
    ensure_exact_mode(model, "init")?;
    if !is_valid_extent_id(&opts.extent_id) {
        return Err(Error::InvalidArgument(format!(
            "extent init: invalid extent_id {:?} (expected [a-z0-9_-]{{1,64}})",
            opts.extent_id
        )));
    }
    if opts.layers.is_empty() || opts.experts_per_layer == 0 {
        return Err(Error::InvalidArgument("extent init: layers and experts_per_layer must be non-empty".into()));
    }
    if opts.index_card.len() > MAX_INDEX_CARD_BYTES {
        return Err(Error::InvalidArgument(format!(
            "extent init: --index-card exceeds {MAX_INDEX_CARD_BYTES} bytes (got {})",
            opts.index_card.len()
        )));
    }
    let mut target_layers = opts.layers.clone();
    target_layers.sort_unstable();
    target_layers.dedup();
    let l_start = target_layers[0] as usize;
    let l_end = *target_layers.last().unwrap_or(&0);
    let core_arch = extent_core_arch_tag(model)?.to_owned();
    verify_bf16_core_layers(model, &target_layers)?;
    check_gemma4_yoco_boundary(model, l_start, opts.no_prefix_cache)?;

    let probes: Vec<String> = if opts.anchor_probes.is_empty() {
        DEFAULT_ANCHOR_PROBES.iter().map(|s| (*s).to_owned()).collect()
    } else if opts.anchor_probes.len() == ANCHOR_PROBE_COUNT {
        opts.anchor_probes.clone()
    } else {
        return Err(Error::InvalidArgument(format!(
            "extent init: expected {ANCHOR_PROBE_COUNT} anchor probes, got {}",
            opts.anchor_probes.len()
        )));
    };

    // Tokenize the 16 anchor probes (at least 1 token each).
    let mut probe_tokens: Vec<Vec<u32>> = Vec::with_capacity(ANCHOR_PROBE_COUNT);
    for p in &probes {
        let mut toks = tokenizer.encode(p, true)?;
        if toks.is_empty() {
            toks.push(0);
        }
        probe_tokens.push(toks);
    }

    // Collect Core-only routing statistics across the 16 anchor probes.
    let target_usize: Vec<usize> = target_layers.iter().map(|&l| l as usize).collect();
    let empty_overlay = BTreeMap::new();
    let mut core_logits_by_layer: BTreeMap<usize, Vec<f32>> = BTreeMap::new();
    let mut core_idx_by_layer: BTreeMap<usize, Vec<u32>> = BTreeMap::new();
    let mut layer_e_core: BTreeMap<usize, usize> = BTreeMap::new();
    let mut layer_top_k: BTreeMap<usize, usize> = BTreeMap::new();
    for toks in &probe_tokens {
        let (_h, caps, _) = forward_with_extent_overlay(model, toks, None, &empty_overlay, &target_usize, false)?;
        for cap in caps {
            crate::eval(&[&cap.raw_logits_f32, &cap.idx])?;
            core_logits_by_layer.entry(cap.layer).or_default().extend(cap.raw_logits_f32.to_vec()?);
            core_idx_by_layer.entry(cap.layer).or_default().extend(cap.idx.to_bits()?);
            layer_e_core.insert(cap.layer, cap.e_core);
            layer_top_k.insert(cap.layer, cap.top_k);
        }
    }

    let dev = model.device;
    let delta_e = opts.experts_per_layer as usize;
    let mut rng = Rng::new(opts.seed);
    let mut open_layers = BTreeMap::new();

    for &l in &target_usize {
        let view = model.sparse_moe_layer_mut(l).ok_or_else(|| {
            Error::InvalidArgument(format!("extent init: layer {l} has no router (refusing extent on a dense block)"))
        })?;
        let e_core = view.num_experts();
        let d = view.hidden_size();
        let (inter, _) = view.up.dims();
        let e_tot = e_core.checked_add(delta_e).ok_or_else(|| Error::InvalidArgument("expert overflow".into()))?;
        if e_tot > crate::moe::MAX_EXPERTS || e_tot > usize::from(u16::MAX) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: virtual expert count {e_tot} exceeds MAX_EXPERTS ({}) at layer {l}",
                crate::moe::MAX_EXPERTS
            )));
        }
        if view.n_group > 1 && !delta_e.is_multiple_of(view.n_group) {
            return Err(Error::Unsupported(format!(
                "extent: REFUSED: added experts {delta_e} not divisible by v3_routing n_group={} at layer {l}",
                view.n_group
            )));
        }
        let top_k = *layer_top_k
            .get(&l)
            .ok_or_else(|| Error::Internal(format!("extent init: missing top_k capture for layer {l}")))?;
        let logits_all = core_logits_by_layer
            .get(&l)
            .ok_or_else(|| Error::Internal(format!("extent init: missing logits capture for layer {l}")))?;
        let idx_all = core_idx_by_layer
            .get(&l)
            .ok_or_else(|| Error::Internal(format!("extent init: missing index capture for layer {l}")))?;
        let n_tok = logits_all.len() / e_core;

        if top_k >= e_core {
            return Err(Error::InvalidArgument(
                "extent init: top-k covers every core expert; no non-selected anchor logit".into(),
            ));
        }
        let (bias_val, down_scale_opt, epb_opt) = if core_arch == "gemma4" {
            let mut non_selected = Vec::with_capacity(n_tok * (e_core - top_k));
            for row in 0..n_tok {
                let sel = &idx_all[row * top_k..(row + 1) * top_k];
                let row_l = &logits_all[row * e_core..(row + 1) * e_core];
                for (e, &v) in row_l.iter().enumerate() {
                    if !sel.contains(&(e as u32)) {
                        non_selected.push(v);
                    }
                }
            }
            let med = median_f32_t0(&non_selected, "extent init: non-finite core router logit")?;
            let b_val = reference::ops::sub(med, 2.5_f32);
            let sc_opt = if let Some(Some(cs)) = view.down_exps_scale.as_deref() {
                let cs_vec = cs.try_astype(Dtype::F32)?.to_vec()?;
                let med_sc = median_f32_t0(&cs_vec, "extent init: down_exps_scale median input is non-finite")?;
                Some(Array::from_slice(&vec![med_sc; delta_e], &[delta_e], dev)?)
            } else {
                None
            };
            (b_val, sc_opt, None)
        } else {
            // LFM2 (`route_v3`): boundary = min_{16 probes}(k-th selection score of sigmoid(z) + exp_probs_b).
            let epb_core = match view.exp_probs_b_opt.as_deref().and_then(|o| o.as_ref()) {
                Some(eb) => eb.try_astype(Dtype::F32)?.to_vec()?,
                None => vec![0.0_f32; e_core],
            };
            let mut min_kth = f32::INFINITY;
            let mut row_scores = vec![0.0_f32; e_core];
            for row in 0..n_tok {
                let row_l = &logits_all[row * e_core..(row + 1) * e_core];
                for e in 0..e_core {
                    if !row_l[e].is_finite() || !epb_core[e].is_finite() {
                        return Err(Error::InvalidArgument(
                            "extent init: non-finite core router logit".into(),
                        ));
                    }
                    let s = reference::ops::div(
                        1.0_f32,
                        reference::ops::add(1.0_f32, reference::math::exp_f32(-row_l[e])),
                    );
                    row_scores[e] = reference::ops::add(s, epb_core[e]);
                }
                row_scores.sort_by(|a, b| b.total_cmp(a));
                let kth = row_scores[top_k - 1];
                if kth < min_kth {
                    min_kth = kth;
                }
            }
            let z0 = lfm2_open_router_bias_z0(min_kth)?;
            let epb_ext = Array::from_slice(&vec![0.0_f32; delta_e], &[delta_e], dev)?;
            (z0, None, Some(epb_ext))
        };

        let router_w = Array::from_slice(&vec![0.0_f32; delta_e * d], &[delta_e, d], dev)?;
        let router_b = Array::from_slice(&vec![bias_val; delta_e], &[delta_e], dev)?;
        let scale = reference::ops::div(0.02_f32, reference::ops::sqrt(d as f32));
        let g_init: Vec<f32> = (0..delta_e * inter * d).map(|_| rng.uniform(-scale, scale)).collect();
        let u_init: Vec<f32> = (0..delta_e * inter * d).map(|_| rng.uniform(-scale, scale)).collect();
        let gate = Array::from_slice(&g_init, &[delta_e, inter, d], dev)?.try_astype(Dtype::BF16)?;
        let up = Array::from_slice(&u_init, &[delta_e, inter, d], dev)?.try_astype(Dtype::BF16)?;
        let down = Array::from_slice(&vec![0.0_f32; delta_e * d * inter], &[delta_e, d, inter], dev)?
            .try_astype(Dtype::BF16)?;
        crate::eval(&[&router_w, &router_b, &gate, &up, &down])?;
        open_layers.insert(l, OpenLayerParams {
            layer: l, delta_e, router_w, router_b,
            down_exps_scale: down_scale_opt, exp_probs_b: epb_opt,
            gate, up, down,
        });
    }

    // Step-0 anchor routing invariant: routed `idx` across all 16 probes must match Core-only 0-ULP.
    let mut probe_offset_by_layer: BTreeMap<usize, usize> = BTreeMap::new();
    for toks in &probe_tokens {
        let (_h, caps, _) = forward_with_extent_overlay(model, toks, None, &open_layers, &target_usize, false)?;
        for cap in caps {
            crate::eval(&[&cap.idx])?;
            let got = cap.idx.to_bits()?;
            let off = probe_offset_by_layer.entry(cap.layer).or_insert(0);
            let want_all = core_idx_by_layer
                .get(&cap.layer)
                .ok_or_else(|| Error::Internal(format!("extent init: missing core_idx for layer {}", cap.layer)))?;
            let want = want_all
                .get(*off..*off + got.len())
                .ok_or_else(|| Error::Internal(format!("extent init: core_idx length mismatch at layer {}", cap.layer)))?;
            *off += got.len();
            if got.iter().any(|&e| (e as usize) >= cap.e_core) || got != want {
                return Err(Error::InvalidArgument(
                    "extent init: step-0 anchor routing selected an extent expert".into(),
                ));
            }
        }
    }

    // Create workspace directory safely (refusing symlinks) and lock exclusively.
    if let Ok(sm) = std::fs::symlink_metadata(workspace_dir)
        && sm.file_type().is_symlink()
    {
        return Err(unsafe_path_err(workspace_dir));
    }
    std::fs::create_dir_all(workspace_dir)
        .map_err(|e| Error::Io(format!("extent init mkdir {}: {e}", workspace_dir.display())))?;
    for sub in ["teacher_cache", "prefix_stream", "rollback"] {
        std::fs::create_dir_all(workspace_dir.join(sub))
            .map_err(|e| Error::Io(format!("extent init mkdir {sub}: {e}")))?;
    }
    let _lock = FileLock::try_lock_exclusive(&workspace_dir.join(".lock")).map_err(|e| {
        if e.kind() == std::io::ErrorKind::WouldBlock {
            Error::Io(format!(
                "extent: REFUSED: staging directory '{}' is locked by another process",
                workspace_dir.display()
            ))
        } else {
            Error::Io(format!("extent init lock: {e}"))
        }
    })?;

    let (w_bytes, w_sha) = encode_open_weights_safetensors(&open_layers)?;
    let w_name = "weights.gen-0.safetensors".to_owned();
    atomic_write_file(workspace_dir, &w_name, &w_bytes)?;

    let core_fp = core_fingerprint_sha256(core_model_path)?;
    let tok_sha = crate::sha256::format_hex(&crate::sha256::sha256(
        format!("vocab={}", model.config.vocab_size).as_bytes(),
    ));
    let compat_sha = core_compat_sha256(&build_core_compat_meta(model, &tok_sha)?);
    let experts_per_layer_vec = vec![opts.experts_per_layer; target_layers.len()];
    let manifest = StagingManifest {
        schema: STAGING_SCHEMA.to_owned(),
        extent_id: opts.extent_id.clone(),
        core_arch: core_arch.clone(),
        core_fingerprint_sha256: core_fp.clone(),
        core_compat_sha256: compat_sha,
        target_layers: target_layers.clone(),
        experts_added_per_layer: experts_per_layer_vec,
        generation: 0,
        step_seq: 0,
        weights_file: w_name,
        weights_sha256: w_sha,
        optim_file: None,
        optim_sha256: None,
        doc_sha256s: Vec::new(),
        seal_at_docs: opts.seal_at_docs,
        exam_step_seq: None,
        exam_passed: false,
        exam_score: None,
    };
    let aux = StagingAuxMeta {
        anchor_probes: probes,
        index_card: opts.index_card.clone(),
        doc_id_to_sha256: BTreeMap::new(),
    };
    atomic_write_file(workspace_dir, "anchors.json", aux.to_json().as_bytes())?;
    atomic_write_file(workspace_dir, "manifest.json", manifest.to_json().as_bytes())?;

    Ok(InitReceipt {
        extent_id: opts.extent_id.clone(),
        workspace: workspace_dir.display().to_string(),
        core_arch,
        core_fingerprint_sha256: core_fp,
        layers: [target_layers[0], l_end],
        experts_per_layer: opts.experts_per_layer,
        seal_at_docs: opts.seal_at_docs,
    })
}

/// Run `extent cache-teacher` under `ExecMode::Exact`, writing `.extent.open/teacher_cache/<sha>.rmtc`.
#[allow(clippy::too_many_arguments)]
pub fn cache_teacher_doc(
    model: &LlamaModel,
    core_model_path: &Path,
    tokenizer: &Tokenizer,
    workspace_dir: &Path,
    doc_id: &str,
    raw_utf8: &str,
    max_ctx: Option<usize>,
    mounted_doc_hashes: &[(&str, &str)],
) -> Result<CacheTeacherReceipt> {
    ensure_exact_mode(model, "cache-teacher")?;
    let (staging, _recovered) = StagingDir::open_exclusive(workspace_dir)?;
    let core_fp = core_fingerprint_sha256(core_model_path)?;
    if staging.manifest.core_fingerprint_sha256 != core_fp {
        return Err(Error::InvalidArgument(format!(
            "extent: REFUSED: core fingerprint mismatch for '{}' (expected {}, core {core_fp})",
            staging.manifest.extent_id, staging.manifest.core_fingerprint_sha256
        )));
    }
    let d_sha = doc_sha256(raw_utf8);
    let aux_existing = StagingAuxMeta::load(workspace_dir)?;
    let mut existing: Vec<(&str, &str)> = staging
        .manifest
        .doc_sha256s
        .iter()
        .map(|h| (h.as_str(), staging.manifest.extent_id.as_str()))
        .collect();
    for (cached_id, cached_sha) in &aux_existing.doc_id_to_sha256 {
        existing.push((cached_sha.as_str(), cached_id.as_str()));
    }
    existing.extend_from_slice(mounted_doc_hashes);
    check_duplicate_doc_sha256(&d_sha, &existing)?;

    let mut tokens = tokenizer.encode(raw_utf8, true)?;
    if let Some(limit) = max_ctx {
        tokens.truncate(limit);
    }
    if tokens.len() < 2 {
        return Err(Error::InvalidArgument(
            "extent cache-teacher: document needs at least 2 tokens".into(),
        ));
    }
    let sup_pos: Vec<u32> = (0..(tokens.len() - 1) as u32).collect();
    let hidden = model.hidden_states(&tokens[..tokens.len() - 1])?;
    let h_norm = model.norm_hidden_for_logits(&hidden)?;
    let n_sup = sup_pos.len();
    let vocab_size = model.head_linear().out_features() as u32;
    let mut records = Vec::with_capacity(n_sup);
    let chunk_rows = super::loss::LOSS_CHUNK_ROWS;
    for lo in (0..n_sup).step_by(chunk_rows) {
        let hi = (lo + chunk_rows).min(n_sup);
        let hc = h_norm.try_slice(0, lo, hi)?;
        let logits = model
            .head_post()
            .apply(&model.head_linear().forward(&hc)?)?
            .try_astype(Dtype::F32)?;
        records.extend(build_rmtc_records_from_logits(&logits, vocab_size)?);
    }

    let tok_sha_hex = crate::sha256::format_hex(&crate::sha256::sha256(
        format!("vocab={}", model.config.vocab_size).as_bytes(),
    ));
    let header = RmtcHeader {
        vocab_size,
        flags: RMTC_FLAG_EXACT,
        seq_len: tokens.len() as u64,
        sup_len: sup_pos.len() as u64,
        core_fp: parse_sha256_bytes(&core_fp)?,
        doc_sha256: parse_sha256_bytes(&d_sha)?,
        tok_sha256: parse_sha256_bytes(&tok_sha_hex)?,
    };
    let cache_dir = workspace_dir.join("teacher_cache");
    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| Error::Io(format!("extent cache-teacher mkdir: {e}")))?;
    let rel_name = format!("{d_sha}.rmtc");
    let (cache_bytes, _) = write_rmtc_file(&cache_dir, &rel_name, &header, &tokens, &sup_pos, &records)?;

    let mut aux = StagingAuxMeta::load(workspace_dir)?;
    aux.doc_id_to_sha256.insert(doc_id.to_owned(), d_sha.clone());
    atomic_write_file(workspace_dir, "anchors.json", aux.to_json().as_bytes())?;
    let _ = staging.manifest.extent_id.as_str();

    Ok(CacheTeacherReceipt {
        extent_id: staging.manifest.extent_id.clone(),
        doc_id: doc_id.to_owned(),
        doc_sha256: d_sha,
        tokens: tokens.len(),
        top_k: RMTC_K_TOP,
        cache_bytes,
    })
}
