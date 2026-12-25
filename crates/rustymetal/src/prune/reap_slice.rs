//! Raw-byte MoE checkpoint slicing (`docs/FP_CONTRACT_PRUNE.md` §4).
//! GGUF validates tensor actions before replacing the output and preserves metadata tags,
//! alignment and MTP depth. HF streams kept spans, renumbers individual experts in order,
//! and commits shards, sidecars, the index and config in that order.

use super::reap::{
    ReapArtifact, ReapCriterion, ReapModelSpec, ReapSelectionPlan, gguf_usize_or_first,
    is_gguf_routed_moe_tail, is_gguf_split_expert_stem, parse_blk_prefix,
};
use super::safetensors_stream::{
    StreamReader, StreamSlicedEntry, StreamTensorInfo, check_not_input_file, copy_atomic_file, write_atomic_bytes,
    write_safetensors_sliced_shard,
};
use super::strip_vision::{
    NewDirGuard, create_new_output_dir, discover_shards_for, format_json_pretty,
    format_pruned_index, scan_sidecars,
};
use crate::gguf::{GgmlType, Gguf, TensorInfo, Value};
use crate::gguf_write::{
    GgufWriter, InterruptScope, ReplacingFile, TensorSpec, check_interrupt, check_output,
};
use crate::hf_to_gguf::TensorHook;
use crate::json::{self, Json};
use crate::{Device, Error, Result};
use std::collections::HashSet;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

/// Canonical `W2.1` stderr warning emitted on successful `reap-slice` completion.
pub const IMATRIX_INVALIDATION_WARNING: &str = "prune: warning: structural pruning invalidates pre-prune imatrix files; regenerate imatrix on the pruned model before quantizing";

mod nemochonk;
use nemochonk::replace_gguf_uint;

const CONFIG_FILE: &str = "config.json";
const INDEX_FILE: &str = "model.safetensors.index.json";

/// Options for [`reap_slice_path`].
#[derive(Clone, Debug)]
pub struct ReapSliceOptions {
    pub keep_experts: usize,
    pub criterion: ReapCriterion,
    pub top_k: Option<usize>,
    pub allow_unnormalized_softmax: bool,
    pub on_tensor: Option<TensorHook>,
}

fn check_unnormalized_softmax(unnorm: bool, allow: bool) -> Result<()> {
    if !unnorm { return Ok(()); }
    if !allow { return Err(Error::Unsupported("reap-slice: unnormalized softmax router (norm_topk_prob == false) would inflate surviving expert weights after pruning; pass --allow-unnormalized-softmax to override".into())); }
    eprintln!("reap-slice: WARNING: slicing unnormalized softmax router (norm_topk_prob == false) under --allow-unnormalized-softmax; surviving expert weights will be inflated after pruning");
    Ok(())
}

fn is_gguf_unnormalized_softmax(g: &Gguf, arch: &str) -> Result<bool> {
    let k = |s: &str| format!("{arch}.{s}");
    if matches!(g.get(&k("expert_gating_func")).and_then(gguf_usize_or_first), Some(2 | 3))
        || (g.get(&k("expert_gating_func")).is_none() && matches!(arch, "llama4" | "gpt-oss" | "gpt_oss" | "minicpm5_moe" | "minicpm5moe" | "nemotron_h" | "nemotron_h_moe" | "lfm2moe" | "nemochonk" | "inkling2" | "inkling2_loop" | "kimi-linear"))
    { return Ok(false); }
    let norm = match g.get(&k("expert_weights_norm")) {
        Some(v) => v.as_bool().ok_or_else(|| Error::Format(format!("reap-slice: {} must be a bool", k("expert_weights_norm"))))?,
        None => matches!(arch, "llama" | "qwen3moe" | "qwen35moe" | "qwen4exp" | "inkling2" | "inkling2_loop" | "kimi-linear" | "minicpm5_moe" | "gemma4"),
    };
    Ok(!norm)
}

fn is_hf_unnormalized_softmax(tc: &Json, mt: &str) -> Result<bool> {
    if tc.get("scoring_func").and_then(Json::as_str) == Some("sigmoid") || tc.get("moe_router_activation_func").and_then(Json::as_str) == Some("sigmoid") || mt.starts_with("llama4")
        || matches!(mt, "gpt_oss" | "gpt-oss" | "nemotron_h" | "nemotron_h_moe" | "lfm2_moe" | "lfm2moe" | "nemochonk" | "nemotron_shortcut" | "inkling2" | "inkling2_text" | "inkling2_loop" | "inkling2_loop_text" | "kimi_linear" | "kimi-linear" | "minicpm5_moe")
    { return Ok(false); }
    let norm = match tc.get("norm_topk_prob").filter(|v| !v.is_null()) {
        Some(v) => v.as_bool().ok_or_else(|| Error::Format("reap-slice: config.json norm_topk_prob must be a boolean".into()))?,
        None => mt.starts_with("qwen3_vl_moe") || mt.starts_with("qwen3_5_moe") || matches!(mt, "mixtral" | "gemma4" | "gemma4_text" | "qwen4" | "qwen4exp"),
    };
    Ok(!norm)
}

/// Summary returned by [`reap_slice_path`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReapSliceReport {
    pub old_experts: usize,
    pub kept_experts: usize,
    pub eff_top_k: usize,
    pub moe_blocks_sliced: usize,
    pub sliced_tensors: usize,
    pub copied_tensors: usize,
    pub dropped_tensors: usize,
    pub streamed_bytes: u64,
    pub released_bytes: u64,
}

enum GgufTensorAction {
    CopyVerbatim,
    Slice { block: usize, new_dims: Vec<usize>, chunk_bytes: usize },
}

/// Refuse expert-axis slicing of a shared-expert tensor (`E2.11`).
pub fn refuse_shared_expert_slice<T>(name: &str) -> Result<T> {
    Err(Error::Unsupported(format!(
        "reap-slice: refusing to slice shared-expert tensor {name:?}"
    )))
}

fn classify_gguf_tensor(
    g: &Gguf, t: &TensorInfo, spec: &ReapModelSpec, keep_experts: usize, nemochonk: bool,
) -> Result<GgufTensorAction> {
    let Some((b, tail)) = parse_blk_prefix(&t.name) else {
        return Ok(GgufTensorAction::CopyVerbatim);
    };
    if nemochonk && b >= spec.block_count {
        return Ok(GgufTensorAction::CopyVerbatim);
    }
    let tn = tail.strip_prefix("nextn.").unwrap_or(tail);
    if tn.contains("_shexp") {
        if tn.contains("_exps") || t.dims.len() >= 3 {
            return refuse_shared_expert_slice(&t.name);
        }
        return Ok(GgufTensorAction::CopyVerbatim);
    }
    if tn == "ffn_gate_inp.scale" || tn.starts_with("ffn_latent_") {
        return Ok(GgufTensorAction::CopyVerbatim);
    }

    let is_3d_w = matches!(
        tn,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight" | "ffn_gate_up_exps.weight"
    );
    let is_2d_b = matches!(
        tn,
        "ffn_gate_exps.bias" | "ffn_up_exps.bias" | "ffn_down_exps.bias" | "ffn_gate_up_exps.bias"
    );
    let is_2d_rw = tn == "ffn_gate_inp.weight";
    let is_1d = matches!(
        tn,
        "ffn_gate_inp.bias" | "exp_probs_b" | "exp_probs_b.bias" | "exp_probs_b_vl" | "ffn_down_exps.scale"
    );
    let mentions_expert = is_3d_w || is_2d_b || is_2d_rw || is_1d
        || tn.contains("_exps") || tn.starts_with("ffn_gate_inp.") || tn.starts_with("exp_probs_b")
        || is_gguf_split_expert_stem(tn);
    if !mentions_expert {
        return Ok(GgufTensorAction::CopyVerbatim);
    }

    // E2.12: NVFP4 weight with `.scale` / `.input_scale` companion (including Gemma 4 `ffn_down_exps`).
    if t.ty == GgmlType::NVFP4 {
        let stem = t.name.strip_suffix(".weight").unwrap_or(&t.name);
        if g.info(&format!("{stem}.scale")).is_some() || g.info(&format!("{stem}.input_scale")).is_some() {
            return Err(Error::Unsupported(format!(
                "reap-slice: {:?} is NVFP4 with a .scale companion (ambiguous); no GEMM-free slicing path",
                t.name
            )));
        }
    }
    if let Some(stem) = t.name.strip_suffix(".scale").or_else(|| t.name.strip_suffix(".input_scale"))
        && g.info(&format!("{stem}.weight")).is_some_and(|wt| wt.ty == GgmlType::NVFP4)
    {
        return Err(Error::Unsupported(format!(
            "reap-slice: {:?} is NVFP4 with a .scale companion (ambiguous); no GEMM-free slicing path",
            format!("{stem}.weight")
        )));
    }

    let e = spec.expert_count;
    let bad = || {
        Error::Unsupported(format!(
            "reap-slice: unrecognized expert tensor {:?} (dims={:?}, type={}); refusing to copy unsliced",
            t.name, t.dims, t.ty.name()
        ))
    };
    if !spec.block_is_moe.get(b).copied().unwrap_or(false) || e == 0 || !t.nbytes.is_multiple_of(e) {
        return Err(bad());
    }
    let chunk_bytes = t.nbytes / e;
    let new_dims = if is_3d_w && t.dims.len() == 3 && t.dims[2] == e {
        vec![t.dims[0], t.dims[1], keep_experts]
    } else if (is_2d_b || is_2d_rw) && t.dims.len() == 2 && t.dims[1] == e {
        vec![t.dims[0], keep_experts]
    } else if is_1d && t.dims.len() == 1 && t.dims[0] == e {
        vec![keep_experts]
    } else {
        return Err(bad());
    };
    Ok(GgufTensorAction::Slice { block: b, new_dims, chunk_bytes })
}

fn discover_gguf_spec(g: &Gguf) -> Result<(String, ReapModelSpec)> {
    let arch = g
        .get("general.architecture")
        .and_then(Value::as_str)
        .ok_or_else(|| Error::Format("reap-slice: GGUF missing general.architecture".into()))?
        .to_string();
    let k = |s: &str| format!("{arch}.{s}");
    let mtp = if arch == "nemochonk" {
        g.get(&k("nextn_predict_layers")).and_then(gguf_usize_or_first).unwrap_or(0)
    } else { 0 };
    let block_count = g.get(&k("block_count")).and_then(gguf_usize_or_first).and_then(|n| n.checked_sub(mtp)).filter(|&n| n > 0)
        .ok_or_else(|| Error::Format(format!("reap-slice: GGUF missing {}", k("block_count"))))?;
    let expert_count = g.get(&k("expert_count")).and_then(gguf_usize_or_first).filter(|&e| e > 0)
        .ok_or_else(|| Error::Unsupported("reap-slice: GGUF model has no MoE experts".into()))?;
    let expert_used_count = g.get(&k("expert_used_count")).and_then(gguf_usize_or_first).filter(|&u| u > 0)
        .ok_or_else(|| Error::Format(format!("reap-slice: GGUF missing {}", k("expert_used_count"))))?;
    let n_group = g.get(&k("expert_group_count")).and_then(gguf_usize_or_first).unwrap_or(1).max(1);
    let topk_group = g.get(&k("expert_group_used_count")).and_then(gguf_usize_or_first).unwrap_or(1).max(1);
    let supports_grouped_selection = matches!(
        arch.as_str(),
        "deepseek2" | "kimi_k2" | "mistral4" | "glm_moe_dsa" | "glm4_moe_lite" | "glm5next" | "glm5-next" | "kimi-linear"
    );

    let mut block_is_moe = vec![false; block_count];
    let mut is_nemotron_h_latent = false;
    for t in g.tensors() {
        if let Some((b, tail)) = parse_blk_prefix(&t.name)
            && b < block_count
        {
            let tn = tail.strip_prefix("nextn.").unwrap_or(tail);
            if is_gguf_routed_moe_tail(tn) {
                block_is_moe[b] = true;
            }
            if matches!(arch.as_str(), "nemotron_h" | "nemotron_h_moe" | "nemochonk") && tn.starts_with("ffn_latent_") {
                is_nemotron_h_latent = true;
            }
        }
    }

    Ok((
        arch.clone(),
        ReapModelSpec {
            block_count,
            expert_count,
            expert_used_count,
            block_is_moe,
            n_group,
            topk_group,
            supports_grouped_selection,
            is_gemma4: arch == "gemma4",
            is_inkling2_loop: arch == "inkling2_loop",
            is_nemotron_h_latent,
        },
    ))
}

fn slice_gguf_file(
    input: &Path, reap: &ReapArtifact, output: &Path, opts: &ReapSliceOptions, extra_canonical: &[PathBuf],
) -> Result<ReapSliceReport> {
    let _scope = InterruptScope::enter();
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

    let (arch, spec) = discover_gguf_spec(&g)?;
    let nemochonk = arch == "nemochonk";
    check_unnormalized_softmax(is_gguf_unnormalized_softmax(&g, &arch)?, opts.allow_unnormalized_softmax)?;
    let plan = reap.select_experts(&spec, opts.keep_experts, opts.top_k, opts.criterion)?;

    let mut actions = Vec::with_capacity(g.tensors().len());
    let mut out_specs = Vec::with_capacity(g.tensors().len());
    for t in g.tensors() {
        let act = classify_gguf_tensor(&g, t, &spec, plan.keep_experts, nemochonk)?;
        let dims = match &act {
            GgufTensorAction::CopyVerbatim => t.dims.clone(),
            GgufTensorAction::Slice { new_dims, .. } => new_dims.clone(),
        };
        out_specs.push(TensorSpec { name: t.name.clone(), ty: t.ty, dims });
        actions.push(act);
    }

    let (exp_key, used_key, eff_ff_key) = (
        format!("{arch}.expert_count"),
        format!("{arch}.expert_used_count"),
        format!("{arch}.expert_feed_forward_length"),
    );
    let mut out_meta = Vec::with_capacity(g.header().metadata.len() + 2);
    let mtp_key = "nemochonk.mtp.expert_count";
    let mtp_experts = if nemochonk { nemochonk::nemochonk_mtp_experts(&g, spec.block_count, spec.expert_count)? } else { None };
    for (k, v) in &g.header().metadata {
        if k == &exp_key {
            out_meta.push((k.clone(), replace_gguf_uint(v, plan.keep_experts)?));
        } else if k == &used_key {
            out_meta.push((k.clone(), replace_gguf_uint(v, plan.eff_top_k)?));
        } else if !(k == mtp_key && mtp_experts.is_some()) && !matches!(k.as_str(), "split.no" | "split.count" | "split.tensors.count") {
            out_meta.push((k.clone(), v.clone()));
        }
    }
    if let Some(n) = mtp_experts {
        out_meta.push((mtp_key.into(), replace_gguf_uint(&Value::U32(0), n)?));
    }
    if plan.eff_top_k != spec.expert_used_count
        && arch != "llama"
        && g.get(&eff_ff_key).is_none()
        && let Some(ff) = g.get(&format!("{arch}.feed_forward_length")).and_then(gguf_usize_or_first)
        && spec.expert_used_count > 0
        && let Ok(exp_ff) = u32::try_from(ff / spec.expert_used_count)
        && exp_ff > 0
    {
        out_meta.push((eff_ff_key, Value::U32(exp_ff)));
    }

    let out_file = ReplacingFile::create(output)?;
    check_not_input_file(out_file.target(), &canonical_inputs, output)?;

    let (mut sliced_tensors, mut copied_tensors, mut streamed_bytes) = (0usize, 0usize, 0u64);
    let mut slice_refs: Vec<&[u8]> = Vec::with_capacity(plan.keep_experts);

    out_file.finish(|file| {
        let buf = BufWriter::with_capacity(1 << 20, file);
        let mut writer = GgufWriter::new(buf, &out_meta, out_specs)?;
        for (cursor, (t, act)) in g.tensors().iter().zip(&actions).enumerate() {
            check_interrupt()?;
            if let Some(hook) = &opts.on_tensor {
                (hook.0)(cursor);
                check_interrupt()?;
            }
            match act {
                GgufTensorAction::CopyVerbatim => {
                    writer.write_tensor(g.tensor_slice(&t.name, t.offset, t.offset + t.nbytes)?)?;
                    streamed_bytes += t.nbytes as u64;
                    copied_tensors += 1;
                }
                GgufTensorAction::Slice { block, chunk_bytes, .. } => {
                    let keep = plan.keep_per_block[*block].as_ref().ok_or_else(|| {
                        Error::Internal(format!("reap-slice: missing keep list for block {block}"))
                    })?;
                    slice_refs.clear();
                    for &e in keep {
                        let lo = t.offset + e * (*chunk_bytes);
                        slice_refs.push(g.tensor_slice(&t.name, lo, lo + (*chunk_bytes))?);
                    }
                    writer.write_tensor_slices(&slice_refs)?;
                    slice_refs.clear();
                    streamed_bytes += (keep.len() * (*chunk_bytes)) as u64;
                    sliced_tensors += 1;
                }
            }
            let _ = g.release_tensor_bytes(&t.name, t.offset, t.offset + t.nbytes);
        }
        let _ = writer.finish()?;
        Ok(())
    })?;

    Ok(ReapSliceReport {
        old_experts: spec.expert_count,
        kept_experts: plan.keep_experts,
        eff_top_k: plan.eff_top_k,
        moe_blocks_sliced: spec.block_is_moe.iter().filter(|&&m| m).count(),
        sliced_tensors,
        copied_tensors,
        dropped_tensors: 0,
        streamed_bytes,
        released_bytes: g.released_bytes() as u64,
    })
}

enum HfTensorPlan {
    Drop,
    Keep {
        out_name: String,
        dtype: String,
        shape: Vec<usize>,
        spans: Vec<(usize, usize)>,
        sliced: bool,
    },
}

struct HfPlannedEntry {
    out_name: String,
    dtype: String,
    shape: Vec<usize>,
    spans: Vec<(usize, usize)>,
}

struct HfShardPlan {
    shard_name: String,
    entries: Vec<HfPlannedEntry>,
}

fn parse_hf_layer_tail(name: &str) -> Option<(String, usize, &str)> {
    let pos = name.find("layers.")?;
    if pos > 0 && !name[..pos].ends_with('.') {
        return None;
    }
    let prefix = &name[..pos + "layers.".len()];
    let (b_str, tail) = name[pos + "layers.".len()..].split_once('.')?;
    let b = b_str.parse::<usize>().ok().filter(|&i| b_str == i.to_string())?;
    Some((prefix.to_string(), b, tail))
}

fn classify_hf_tensor(
    t: &StreamTensorInfo, spec: &ReapModelSpec, plan: &ReapSelectionPlan, nc_layers: Option<&[usize]>,
) -> Result<HfTensorPlan> {
    let (name, dtype, shape, begin, end) = (t.name.as_str(), t.dtype.as_str(), t.shape.as_slice(), t.begin, t.end);
    let keep_same = || {
        Ok(HfTensorPlan::Keep {
            out_name: name.to_string(),
            dtype: dtype.to_string(),
            shape: shape.to_vec(),
            spans: vec![(begin, end)],
            sliced: false,
        })
    };
    let Some((layer_pfx, b, tail)) = parse_hf_layer_tail(name) else {
        return keep_same();
    };
    let block = if let Some(layers) = nc_layers {
        let Some(&i) = layers.get(b) else { return keep_same() };
        i
    } else { b };
    if tail.starts_with("mlp.shared_expert.")
        || tail.starts_with("mlp.shared_experts.")
        || tail.starts_with("mlp.shared_expert_gate.") || (nc_layers.is_some() && tail.starts_with("shared_experts."))
    {
        return if shape.len() >= 3 { refuse_shared_expert_slice(name) } else { keep_same() };
    }
    if tail == "router.scale" {
        return keep_same();
    }

    let bad = || {
        Error::Unsupported(format!(
            "reap-slice: unrecognized expert tensor {name:?} (dims={shape:?}, type={dtype}); refusing to copy unsliced"
        ))
    };

    for mod_pfx in ["mlp.experts.", "block_sparse_moe.experts.", "experts."] {
        if (mod_pfx != "experts." || nc_layers.is_some())
            && let Some(after_exp) = tail.strip_prefix(mod_pfx)
            && !after_exp.starts_with("gate_up_proj")
            && !after_exp.starts_with("down_proj")
        {
            let Some((e_str, proj_rest)) = after_exp.split_once('.') else { return Err(bad()) };
            let Some(e_id) = e_str.parse::<usize>().ok().filter(|&i| e_str == i.to_string() && i < spec.expert_count) else {
                return Err(bad());
            };
            let valid_proj = matches!(
                proj_rest,
                "gate_proj.weight" | "up_proj.weight" | "down_proj.weight"
                    | "gate_proj.scales" | "up_proj.scales" | "down_proj.scales"
                    | "gate_proj.biases" | "up_proj.biases" | "down_proj.biases"
                    | "w1.weight" | "w2.weight" | "w3.weight"
                    | "w1.scales" | "w2.scales" | "w3.scales"
                    | "w1.biases" | "w2.biases" | "w3.biases"
            );
            let nc_scale = nc_layers.is_some() && matches!(proj_rest, "w1.qscale_weight" | "w2.qscale_weight");
            if !(valid_proj && shape.len() == 2 || nc_scale) || !spec.block_is_moe.get(block).copied().unwrap_or(false) {
                return Err(bad());
            }
            let keep = plan.keep_per_block.get(block).and_then(Option::as_ref).ok_or_else(|| Error::Internal(format!("missing keep list for block {b}")))?;
            return match keep.binary_search(&e_id) {
                Ok(new_idx) => Ok(HfTensorPlan::Keep {
                    out_name: format!("{layer_pfx}{b}.{mod_pfx}{new_idx}.{proj_rest}"),
                    dtype: dtype.to_string(),
                    shape: shape.to_vec(),
                    spans: vec![(begin, end)],
                    sliced: new_idx != e_id || keep.len() != spec.expert_count,
                }),
                Err(_) => Ok(HfTensorPlan::Drop),
            };
        }
    }

    let is_3d = matches!(
        tail,
        "mlp.experts.gate_up_proj" | "mlp.experts.gate_up_proj.weight"
            | "mlp.experts.down_proj" | "mlp.experts.down_proj.weight"
            | "block_sparse_moe.experts.gate_up_proj" | "block_sparse_moe.experts.gate_up_proj.weight"
            | "block_sparse_moe.experts.down_proj" | "block_sparse_moe.experts.down_proj.weight"
            | "experts.gate_up_proj" | "experts.gate_up_proj.weight"
            | "experts.down_proj" | "experts.down_proj.weight"
            | "mlp.switch_mlp.gate_proj.weight" | "mlp.switch_mlp.up_proj.weight" | "mlp.switch_mlp.down_proj.weight"
            | "mlp.switch_mlp.gate_proj.scales" | "mlp.switch_mlp.up_proj.scales" | "mlp.switch_mlp.down_proj.scales"
            | "mlp.switch_mlp.gate_proj.biases" | "mlp.switch_mlp.up_proj.biases" | "mlp.switch_mlp.down_proj.biases"
            | "block_sparse_moe.switch_mlp.gate_proj.weight" | "block_sparse_moe.switch_mlp.up_proj.weight" | "block_sparse_moe.switch_mlp.down_proj.weight"
            | "block_sparse_moe.switch_mlp.gate_proj.scales" | "block_sparse_moe.switch_mlp.up_proj.scales" | "block_sparse_moe.switch_mlp.down_proj.scales"
            | "block_sparse_moe.switch_mlp.gate_proj.biases" | "block_sparse_moe.switch_mlp.up_proj.biases" | "block_sparse_moe.switch_mlp.down_proj.biases"
    );
    let is_2d = (nc_layers.is_some() && tail == "gate.weight") || matches!(
        tail,
        "mlp.gate.weight" | "mlp.gate.scales" | "mlp.gate.biases"
            | "block_sparse_moe.gate.weight" | "block_sparse_moe.gate.scales" | "block_sparse_moe.gate.biases"
            | "router.proj.weight"
    );
    let is_1d = matches!(
        tail,
        "mlp.gate.bias" | "mlp.gate.e_score_correction_bias" | "mlp.exp_probs_b" | "mlp.exp_probs_b.bias"
            | "exp_probs_b" | "exp_probs_b.bias" | "router.per_expert_scale" | "router_biases"
            | "router_biases.bias" | "mlp.router_biases" | "mlp.router_biases.bias"
            | "feed_forward.router_biases" | "feed_forward.router_biases.bias"
    );
    let mentions_moe = is_3d || is_2d || is_1d
        || tail.contains("experts.") || tail.contains("switch_mlp.") || tail.starts_with("router.")
        || tail.starts_with("mlp.gate.") || tail.starts_with("block_sparse_moe.gate.")
        || tail.contains("router_bias") || tail.contains("exp_probs_b");
    if !mentions_moe {
        return keep_same();
    }

    let (e_tot, total_bytes) = (spec.expert_count, end - begin);
    let rank_ok = (is_3d && shape.len() == 3) || (is_2d && shape.len() == 2) || (is_1d && shape.len() == 1);
    if !rank_ok || !spec.block_is_moe.get(block).copied().unwrap_or(false) || e_tot == 0 || shape.first().copied() != Some(e_tot) || !total_bytes.is_multiple_of(e_tot) {
        return Err(bad());
    }
    let keep = plan.keep_per_block.get(block).and_then(Option::as_ref).ok_or_else(|| Error::Internal(format!("missing keep list for block {b}")))?;
    let row_bytes = total_bytes / e_tot;
    let spans = keep.iter().map(|&e| (begin + e * row_bytes, begin + (e + 1) * row_bytes)).collect();
    let mut new_shape = shape.to_vec();
    new_shape[0] = plan.keep_experts;
    Ok(HfTensorPlan::Keep {
        out_name: name.to_string(),
        dtype: dtype.to_string(),
        shape: new_shape,
        spans,
        sliced: true,
    })
}

fn rewrite_hf_config_counts(cfg: &Json, keep_experts: usize, eff_top_k: usize, old_top_k: usize, nemochonk: bool) -> Json {
    let patch_obj = |fields: &[(String, Json)]| -> Vec<(String, Json)> {
        let has_experts = fields.iter().any(|(k, v)| matches!(k.as_str(), "num_experts" | "n_routed_experts" | "num_local_experts") && v.as_u64().is_some());
        let has_topk = fields.iter().any(|(k, v)| matches!(k.as_str(), "num_experts_per_tok" | "top_k_experts") && v.as_u64().is_some());
        let mut out: Vec<(String, Json)> = fields
            .iter()
            .map(|(k, v)| match k.as_str() {
                "num_experts" | "n_routed_experts" | "num_local_experts" if v.as_u64().is_some() => {
                    (k.clone(), Json::from_u64(keep_experts as u64))
                }
                "num_experts_per_tok" | "top_k_experts" if v.as_u64().is_some() => {
                    (k.clone(), Json::from_u64(eff_top_k as u64))
                }
                _ => (k.clone(), v.clone()),
            })
            .collect();
        if eff_top_k != old_top_k && has_experts && !has_topk {
            out.push(("num_experts_per_tok".to_string(), Json::from_u64(eff_top_k as u64)));
        }
        out
    };
    let Some(root_fields) = cfg.as_object() else { return cfg.clone() };
    let mut patched = patch_obj(root_fields);
    if nemochonk { nemochonk::patch_nested_moe(&mut patched, patch_obj); }
    for (k, v) in &mut patched {
        if k == "text_config" && let Some(tc_fields) = v.as_object() {
            let mut tc = patch_obj(tc_fields);
            if nemochonk { nemochonk::patch_nested_moe(&mut tc, patch_obj); }
            *v = Json::Object(tc);
        }
    }
    Json::Object(patched)
}

fn slice_hf_dir(
    input: &Path, reap: &ReapArtifact, output: &Path, opts: &ReapSliceOptions, extra_canonical: &[PathBuf],
) -> Result<ReapSliceReport> {
    let _scope = InterruptScope::enter();
    if input == output
        || (std::fs::canonicalize(input).ok().zip(std::fs::canonicalize(output).ok()).is_some_and(|(a, b)| a == b))
    {
        return Err(Error::InvalidArgument(format!("reap-slice: output {} is the input directory", output.display())));
    }
    if std::fs::symlink_metadata(output).is_ok() {
        return Err(Error::InvalidArgument(format!("reap-slice: output {} already exists", output.display())));
    }

    let cfg_path = input.join(CONFIG_FILE);
    let cfg_bytes = std::fs::read(&cfg_path).map_err(|e| Error::Io(format!("{}: {e}", cfg_path.display())))?;
    let root_cfg = json::parse_bytes(&cfg_bytes)?;
    let tc = root_cfg.get("text_config").unwrap_or(&root_cfg);
    let mt = tc.get("model_type").or_else(|| root_cfg.get("model_type")).and_then(Json::as_str).unwrap_or("");
    let nemochonk = matches!(mt, "nemochonk" | "nemotron_shortcut");
    let moe = if nemochonk { tc.get("moe").unwrap_or(tc) } else { tc };
    let int = |k: &str| moe.get(k).and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let declared_layers = tc.get("num_hidden_layers").and_then(Json::as_u64).and_then(|v| usize::try_from(v).ok());
    let (mixer_count, nc_layers) = if nemochonk { nemochonk::hf_layers(tc, declared_layers)? } else { (0, None) };
    let block_count = nc_layers.as_ref().map(|_| mixer_count).or(declared_layers).filter(|&n| n > 0)
        .ok_or_else(|| Error::Format("reap-slice: config.json missing num_hidden_layers".into()))?;
    let expert_count = int("num_experts").or_else(|| int("n_routed_experts")).or_else(|| int("num_local_experts"))
        .filter(|&e| e > 0)
        .ok_or_else(|| Error::Unsupported("reap-slice: config.json has no MoE experts".into()))?;
    let expert_used_count = int("num_experts_per_tok").or_else(|| int("top_k_experts")).or_else(|| (mt == "mixtral").then_some(2))
        .filter(|&k| k > 0)
        .ok_or_else(|| Error::Format("reap-slice: config.json missing num_experts_per_tok".into()))?;
    let n_group = int("n_group").unwrap_or(1).max(1);
    let topk_group = int("topk_group").unwrap_or(1).max(1);
    let supports_grouped_selection = matches!(
        mt,
        "deepseek2" | "deepseek_v3" | "kimi_k2" | "mistral4" | "glm_moe_dsa" | "glm4_moe_lite" | "glm5next" | "glm5-next" | "kimi-linear"
    );

    let (orig_index, shard_names) = discover_shards_for(input, "reap-slice")?;
    let mut block_is_moe = vec![false; block_count];
    let mut nc_latent = false;
    let mut mtp_experts = None;
    let mut has_mtp = false;
    for shard_name in &shard_names {
        let reader = StreamReader::open(input.join(shard_name))?;
        for t in reader.tensors() {
            let Some((_, b, tail)) = parse_hf_layer_tail(&t.name) else { continue };
            let block = match &nc_layers {
                Some(layers) => layers.get(b).copied(),
                None => Some(b).filter(|&b| b < block_count),
            };
            if let Some(block) = block {
                block_is_moe[block] |= tail == "mlp.gate.weight" || tail == "block_sparse_moe.gate.weight"
                    || tail == "router.proj.weight" || tail.contains("experts.") || tail.contains("switch_mlp.")
                    || (nemochonk && tail == "gate.weight");
                nc_latent |= nemochonk && tail.starts_with("routed_expert_");
            } else if nemochonk {
                has_mtp = true;
                if matches!(tail, "gate.weight" | "mlp.gate.weight" | "router.proj.weight")
                    && let [n, _] = t.shape[..]
                {
                    mtp_experts = Some(n);
                }
            }
        }
    }
    let spec = ReapModelSpec {
        block_count,
        expert_count,
        expert_used_count,
        block_is_moe,
        n_group,
        topk_group,
        supports_grouped_selection,
        is_gemma4: matches!(mt, "gemma4" | "gemma4_text"),
        is_inkling2_loop: mt == "inkling2_loop",
        is_nemotron_h_latent: nc_latent,
    };
    check_unnormalized_softmax(is_hf_unnormalized_softmax(tc, mt)?, opts.allow_unnormalized_softmax)?;
    let plan = reap.select_experts(&spec, opts.keep_experts, opts.top_k, opts.criterion)?;

    let mut shard_plans = Vec::with_capacity(shard_names.len());
    let mut weight_map_entries = Vec::new();
    let mut seen_out = HashSet::new();
    let (mut sliced_tensors, mut copied_tensors, mut dropped_tensors) = (0usize, 0usize, 0usize);

    for shard_name in &shard_names {
        let reader = StreamReader::open(input.join(shard_name))?;
        let mut entries = Vec::new();
        for t in reader.tensors() {
            match classify_hf_tensor(t, &spec, &plan, nc_layers.as_deref())? {
                HfTensorPlan::Drop => dropped_tensors += 1,
                HfTensorPlan::Keep { out_name, dtype, shape, spans, sliced } => {
                    if !seen_out.insert(out_name.clone()) {
                        return Err(Error::Format(format!(
                            "reap-slice: duplicate output tensor {out_name:?} after expert renumbering"
                        )));
                    }
                    if orig_index.is_some() {
                        weight_map_entries.push((out_name.clone(), shard_name.clone()));
                    }
                    if sliced { sliced_tensors += 1 } else { copied_tensors += 1 }
                    entries.push(HfPlannedEntry { out_name, dtype, shape, spans });
                }
            }
        }
        if !entries.is_empty() {
            shard_plans.push(HfShardPlan { shard_name: shard_name.clone(), entries });
        }
    }

    let mut canonical_inputs = extra_canonical.to_vec();
    let sidecars = scan_sidecars(input, &mut canonical_inputs)?;

    create_new_output_dir(output, "reap-slice")?;
    let mut dir_guard = NewDirGuard { dir: output, armed: true };

    let (mut streamed_bytes, mut released_bytes, mut tensor_cursor) = (0u64, 0u64, 0usize);
    for sp in &shard_plans {
        let reader = StreamReader::open(input.join(&sp.shard_name))?;
        let slice_entries: Vec<StreamSlicedEntry<'_>> = sp
            .entries
            .iter()
            .map(|e| StreamSlicedEntry {
                out_name: e.out_name.clone(),
                dtype: e.dtype.clone(),
                shape: e.shape.clone(),
                reader: &reader,
                spans: e.spans.clone(),
            })
            .collect();
        streamed_bytes += write_safetensors_sliced_shard(
            &output.join(&sp.shard_name),
            reader.metadata(),
            &slice_entries,
            &canonical_inputs,
            opts.on_tensor.as_ref(),
            &mut tensor_cursor,
        )?;
        released_bytes += reader.released_bytes() as u64;
    }
    for (fname, src) in &sidecars {
        copy_atomic_file(src, &output.join(fname), &canonical_inputs)?;
    }
    if let Some(orig_idx) = &orig_index {
        weight_map_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let mut idx_text = format_pruned_index(orig_idx, &weight_map_entries, streamed_bytes);
        idx_text.push('\n');
        write_atomic_bytes(&output.join(INDEX_FILE), idx_text.as_bytes(), &canonical_inputs)?;
    }
    let mut out_cfg = rewrite_hf_config_counts(&root_cfg, plan.keep_experts, plan.eff_top_k, spec.expert_used_count, nemochonk);
    if has_mtp && let Json::Object(fields) = &mut out_cfg
        && !fields.iter().any(|(k, _)| k == "nemochonk.mtp.expert_count")
    {
        fields.push(("nemochonk.mtp.expert_count".into(), Json::from_u64(mtp_experts.unwrap_or(expert_count) as u64)));
    }
    let mut cfg_text = format_json_pretty(&out_cfg);
    cfg_text.push('\n');
    write_atomic_bytes(&output.join(CONFIG_FILE), cfg_text.as_bytes(), &canonical_inputs)?;

    dir_guard.armed = false;
    Ok(ReapSliceReport {
        old_experts: spec.expert_count,
        kept_experts: plan.keep_experts,
        eff_top_k: plan.eff_top_k,
        moe_blocks_sliced: spec.block_is_moe.iter().filter(|&&m| m).count(),
        sliced_tensors,
        copied_tensors,
        dropped_tensors,
        streamed_bytes,
        released_bytes,
    })
}

/// Slice a `.gguf` file or Hugging Face Safetensors directory using a `rustymetal.reap/1` file on
/// disk (`E2.1–E2.12`, `E2.14`, `E2.16`).
pub fn reap_slice_path(
    input: &Path, reap_path: &Path, output: &Path, opts: &ReapSliceOptions,
) -> Result<ReapSliceReport> {
    let reap = ReapArtifact::from_file(reap_path)?;
    let mut extra_canon = Vec::new();
    if let Ok(c) = std::fs::canonicalize(reap_path) {
        extra_canon.push(c);
    }
    if input.is_file() {
        slice_gguf_file(input, &reap, output, opts, &extra_canon)
    } else if input.is_dir() {
        slice_hf_dir(input, &reap, output, opts, &extra_canon)
    } else {
        Err(Error::Io(format!("{}: no such GGUF file or HF directory", input.display())))
    }
}
