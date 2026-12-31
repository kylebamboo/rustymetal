//! Whole-row RoPE un-permutation, lockstep NVFP4 `.scale` reordering, and 3D MoE stack/split
//! streaming planner (`<= 64 MiB` slabs) for reverse GGUF -> HF/MLX synthesis.

use super::{resolve_admitted_arch, validate_no_rope_freqs};
use crate::gguf::{Arch, GgmlType, Header, TensorInfo, Value, hf_name_for};
use crate::{Error, Result};

/// Streaming slab budget (`64 MiB`), matching `gguf_write::SLAB_BUDGET_BYTES`.
pub const MOE_EXPERT_SLAB_BUDGET_BYTES: usize = 64 * 1024 * 1024;

/// Target MoE expert layout when exporting 3-D GGUF expert tensors to safetensors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MoeExportLayout {
    /// Stacked 3-D `[E, out, in]` tensors under `mlp.switch_mlp.{gate,up,down}_proj.weight`.
    StackedSwitchMlp,
    /// Per-expert 2-D `[out, in]` tensors (`mlp.experts.{e}.{gate,up,down}_proj.weight`, or
    /// Mixtral `block_sparse_moe.experts.{e}.{w1,w3,w2}.weight`).
    SplitPerExpert,
}

/// Transform applied to raw tensor rows while streaming from GGUF to HF/MLX safetensors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HfTensorTransform {
    Copy,
    /// Whole-row interleaved -> split-half RoPE un-permutation on `Llama | Nanbeige` Q/K tensors.
    RopeUnpermute { heads: usize, head_dim: usize },
    /// Reshape GGUF 1-D `[D]` `ffn_gate_inp_shexp` into HF 2-D `[1, D]` `shared_expert_gate`.
    Reshape1DtoRow,
}

/// Sliced NVFP4 second-level `.scale` representation for one split expert.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum Nvfp4ScaleSlice<'a> {
    Broadcast(f32),
    PerExpert(f32),
    PerRow(&'a [f32]),
}

/// Planned NVFP4 companion `.scale` handling attached to a [`PlannedHfTensor`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlannedNvfp4Scale {
    /// Whole tensor scale (scalar or per-row, unchanged row order).
    Copy { scale_name: String },
    /// Lockstep whole-row RoPE un-permutation with Q/K weight (`len == 1` invariant, `len == rows` permuted).
    LockstepRopeUnpermute { scale_name: String, heads: usize, head_dim: usize },
    /// Sliced scale for one split expert `expert_idx` (`len == 1`, `len == E`, or `len == E * out`).
    ExpertSlice { scale_name: String, experts: usize, out_rows: usize, expert_idx: usize },
}

/// Contiguous row slab within `MOE_EXPERT_SLAB_BUDGET_BYTES`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SlabRange {
    pub row_start: usize,
    pub row_count: usize,
    pub byte_offset: usize,
    pub byte_len: usize,
}

/// One planned GGUF -> HF/MLX tensor emission (or per-expert slice) with bounded slabs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedHfTensor {
    pub gguf_name: String,
    pub hf_name: String,
    pub ty: GgmlType,
    pub hf_shape: Vec<usize>,
    pub transform: HfTensorTransform,
    /// When splitting a 3-D expert stack or stacking split experts, the expert index `0..E`.
    pub expert_index: Option<usize>,
    /// Source row offset inside `gguf_name` where this planned tensor's rows begin.
    pub src_row_offset: usize,
    pub row_bytes: usize,
    pub slabs: Vec<SlabRange>,
    pub nvfp4_scale: Option<PlannedNvfp4Scale>,
}

fn parse_blk_tensor(name: &str) -> Option<(usize, &str)> {
    let rest = name.strip_prefix("blk.")?;
    let (l_str, tail) = rest.split_once('.')?;
    let layer = l_str.parse::<usize>().ok().filter(|&i| l_str == i.to_string())?;
    Some((layer, tail))
}

/// Return `Some(heads)` ONLY when `arch` is `Arch::Llama | Arch::Nanbeige` AND `name` is
/// `blk.{i}.attn_q.{weight,bias}` (`num_heads`) or `blk.{i}.attn_k.{weight,bias}` (`num_kv_heads`).
pub fn rope_unpermute_heads(
    arch: Arch,
    name: &str,
    num_heads: usize,
    num_kv_heads: usize,
) -> Option<usize> {
    if !matches!(arch, Arch::Llama | Arch::Nanbeige) {
        return None;
    }
    let (_, tail) = parse_blk_tensor(name)?;
    match tail {
        "attn_q.weight" | "attn_q.bias" => Some(num_heads),
        "attn_k.weight" | "attn_k.bias" => Some(num_kv_heads),
        _ => None,
    }
}

fn rope_shape_err(name: &str, rows: usize, heads: usize, head_dim: usize) -> Error {
    Error::Format(format!(
        "gguf hf-synth: cannot un-permute {name:?} ({rows} rows vs {heads}x{head_dim})"
    ))
}

fn scale_len_err(name: &str, n: usize, lead: usize, rows: usize) -> Error {
    Error::Format(format!(
        "gguf hf-synth: invalid NVFP4 scale {name:?} (len={n}, expected 1, {lead}, or {rows})"
    ))
}

/// Whole-row RoPE un-permutation (`src = h*hd + 2*i + j -> dst = h*hd + j*(hd/2) + i`) on raw
/// tensor rows (`0-ULP`, zero dequantization, exact byte copy for any `GgmlType` or 1-D bias).
pub fn unpermute_raw_rows_checked(
    name: &str,
    raw: &[u8],
    row_bytes: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<u8>> {
    let rows = if row_bytes > 0 && raw.len().is_multiple_of(row_bytes) {
        raw.len() / row_bytes
    } else {
        return Err(rope_shape_err(name, 0, heads, head_dim));
    };
    if head_dim == 0
        || !head_dim.is_multiple_of(2)
        || heads == 0
        || heads.checked_mul(head_dim) != Some(rows)
        || rows.checked_mul(row_bytes) != Some(raw.len())
    {
        return Err(rope_shape_err(name, rows, heads, head_dim));
    }
    let half = head_dim / 2;
    let mut out = vec![0u8; raw.len()];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let src = h * head_dim + 2 * i + j;
                let dst = h * head_dim + j * half + i;
                out[dst * row_bytes..(dst + 1) * row_bytes]
                    .copy_from_slice(&raw[src * row_bytes..(src + 1) * row_bytes]);
            }
        }
    }
    Ok(out)
}

/// Validate an NVFP4 second-level `.scale` tensor (`F32`, length in `{1, lead, rows}`, every
/// value finite and strictly `> 0.0`).
pub fn validate_nvfp4_scales(
    name: &str,
    ty: GgmlType,
    scales: &[f32],
    lead: usize,
    rows: usize,
) -> Result<()> {
    let n = scales.len();
    if ty != GgmlType::F32 || !(n == 1 || n == lead || n == rows) {
        return Err(scale_len_err(name, n, lead, rows));
    }
    for &v in scales {
        if !v.is_finite() || v <= 0.0 {
            return Err(Error::Format(format!(
                "gguf hf-synth: invalid NVFP4 scale {name:?} (len={n}, expected 1, {lead}, or {rows}): non-finite or <= 0 value ({v})"
            )));
        }
    }
    Ok(())
}

/// Lockstep `0-ULP` bit-exact un-permutation of an NVFP4 `F32` `.scale` vector accompanying an
/// un-permuted Q/K tensor (`len == 1` is invariant; `len == heads * head_dim` uses the exact same
/// `src -> dst` row permutation via `f32::to_bits` / `f32::from_bits`).
pub fn unpermute_f32_scale(
    name: &str,
    ty: GgmlType,
    scales: &[f32],
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let rows = heads
        .checked_mul(head_dim)
        .filter(|&r| r > 0 && head_dim > 0 && head_dim.is_multiple_of(2) && heads > 0)
        .ok_or_else(|| rope_shape_err(name, scales.len(), heads, head_dim))?;
    validate_nvfp4_scales(name, ty, scales, rows, rows)?;
    if scales.len() == 1 {
        return Ok(vec![f32::from_bits(scales[0].to_bits())]);
    }
    let half = head_dim / 2;
    let mut out = vec![0u32; rows];
    for h in 0..heads {
        for i in 0..half {
            for j in 0..2 {
                let src = h * head_dim + 2 * i + j;
                let dst = h * head_dim + j * half + i;
                out[dst] = scales[src].to_bits();
            }
        }
    }
    Ok(out.into_iter().map(f32::from_bits).collect())
}

/// Un-permute raw Q/K block rows and its companion `F32` NVFP4 `.scale` in exact lockstep (`0-ULP`).
#[allow(clippy::too_many_arguments)]
pub fn unpermute_raw_rows_and_scale(
    weight_name: &str,
    raw: &[u8],
    row_bytes: usize,
    scale_name: &str,
    scale_ty: GgmlType,
    scales: &[f32],
    heads: usize,
    head_dim: usize,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let rows_out = unpermute_raw_rows_checked(weight_name, raw, row_bytes, heads, head_dim)?;
    let scales_out = unpermute_f32_scale(scale_name, scale_ty, scales, heads, head_dim)?;
    Ok((rows_out, scales_out))
}

/// Slice a 3-D MoE NVFP4 `.scale` tensor (`len == 1`, `len == experts`, or `len == experts * out_rows`)
/// for expert `expert_idx`, refusing all other lengths, dtypes, and non-finite / `<= 0` values.
pub fn slice_nvfp4_expert_scale<'a>(
    name: &str,
    ty: GgmlType,
    scales: &'a [f32],
    experts: usize,
    out_rows: usize,
    expert_idx: usize,
) -> Result<Nvfp4ScaleSlice<'a>> {
    let total_rows = experts
        .checked_mul(out_rows)
        .filter(|&r| r > 0 && experts > 0)
        .ok_or_else(|| scale_len_err(name, scales.len(), experts, 0))?;
    validate_nvfp4_scales(name, ty, scales, experts, total_rows)?;
    if expert_idx >= experts {
        return Err(Error::InvalidArgument(format!(
            "gguf hf-synth: expert index {expert_idx} out of range for {experts} experts on {name:?}"
        )));
    }
    if scales.len() == 1 {
        Ok(Nvfp4ScaleSlice::Broadcast(scales[0]))
    } else if scales.len() == experts {
        Ok(Nvfp4ScaleSlice::PerExpert(scales[expert_idx]))
    } else {
        let start = expert_idx * out_rows;
        Ok(Nvfp4ScaleSlice::PerRow(&scales[start..start + out_rows]))
    }
}

/// Plan contiguous row slabs bounded by [`MOE_EXPERT_SLAB_BUDGET_BYTES`] (`64 MiB`), aligned to
/// `align_rows` (e.g., `head_dim` for streaming RoPE un-permutation or `1` for row-wise copies).
pub fn plan_moe_expert_slabs(
    name: &str,
    total_rows: usize,
    row_bytes: usize,
    align_rows: usize,
) -> Result<Vec<SlabRange>> {
    if total_rows == 0 || row_bytes == 0 {
        return Err(Error::Format(format!(
            "gguf hf-synth: tensor {name:?} has empty row geometry ({total_rows}x{row_bytes}B)"
        )));
    }
    let align = align_rows.max(1);
    if !total_rows.is_multiple_of(align) {
        return Err(Error::Format(format!(
            "gguf hf-synth: tensor {name:?} row count {total_rows} is not a multiple of alignment {align}"
        )));
    }
    let min_unit = align.checked_mul(row_bytes).ok_or_else(|| {
        Error::Unsupported(format!(
            "gguf hf-synth: tensor {name:?} slab unit overflows 64 MiB budget"
        ))
    })?;
    if min_unit > MOE_EXPERT_SLAB_BUDGET_BYTES {
        return Err(Error::Unsupported(format!(
            "gguf hf-synth: tensor {name:?} minimum slab ({min_unit} bytes) exceeds 64 MiB slab budget"
        )));
    }
    let fit_rows = (MOE_EXPERT_SLAB_BUDGET_BYTES / row_bytes) / align * align;
    let slab_rows = fit_rows.max(align).min(total_rows);
    let mut slabs = Vec::with_capacity(total_rows.div_ceil(slab_rows));
    let mut row = 0;
    while row < total_rows {
        let count = (total_rows - row).min(slab_rows);
        let byte_offset = row.checked_mul(row_bytes).ok_or_else(|| {
            Error::Format(format!("gguf hf-synth: byte offset overflow on {name:?}"))
        })?;
        let byte_len = count.checked_mul(row_bytes).ok_or_else(|| {
            Error::Format(format!("gguf hf-synth: byte length overflow on {name:?}"))
        })?;
        slabs.push(SlabRange { row_start: row, row_count: count, byte_offset, byte_len });
        row += count;
    }
    Ok(slabs)
}

fn header_info<'a>(header: &'a Header, name: &str) -> Option<&'a TensorInfo> {
    header.tensors.iter().find(|t| t.name == name)
}

fn is_nvfp4_companion_scale(header: &Header, name: &str) -> bool {
    let Some(base) = crate::gguf::nvfp4_scale_base(name) else {
        return false;
    };
    header_info(header, &format!("{base}.weight")).is_some_and(|t| t.ty == GgmlType::NVFP4)
}

fn validate_nvfp4_scale_header(
    header: &Header,
    weight_name: &str,
    lead: usize,
    rows: usize,
) -> Result<String> {
    let base = weight_name.strip_suffix(".weight").unwrap_or(weight_name);
    let scale_name = format!("{base}.scale");
    let Some(st) = header_info(header, &scale_name) else {
        return Err(scale_len_err(&scale_name, 0, lead, rows));
    };
    let n: usize = st.dims.iter().product();
    if st.ty != GgmlType::F32 || !(n == 1 || n == lead || n == rows) {
        return Err(scale_len_err(&scale_name, n, lead, rows));
    }
    Ok(scale_name)
}

fn header_u64(header: &Header, key: &str) -> Result<Option<usize>> {
    header.get_usize(key)
}

fn tensor_rows_and_row_bytes(t: &TensorInfo) -> (usize, usize) {
    let shape = t.shape();
    if shape.len() <= 1 {
        let elems = shape.first().copied().unwrap_or(0);
        (elems, t.ty.type_size())
    } else {
        let rows: usize = shape[..shape.len() - 1].iter().product();
        (rows, t.row_bytes())
    }
}

fn parse_legacy_split_expert(name: &str, layers: usize) -> Option<(usize, &'static str, usize)> {
    let (layer, tail) = parse_blk_tensor(name)?;
    if layer >= layers {
        return None;
    }
    let (part, rest) = tail.split_once('.')?;
    let proj = match part {
        "ffn_gate" => "gate_proj",
        "ffn_up" => "up_proj",
        "ffn_down" => "down_proj",
        _ => return None,
    };
    let (e_str, suffix) = rest.split_once('.')?;
    if suffix != "weight" {
        return None;
    }
    let e = e_str.parse::<usize>().ok().filter(|&idx| e_str == idx.to_string())?;
    Some((layer, proj, e))
}

fn mixtral_proj_name(proj: &str) -> &'static str {
    match proj {
        "gate_proj" => "w1",
        "up_proj" => "w3",
        _ => "w2",
    }
}

fn map_extra_hf_name(arch: Arch, name: &str, layers: usize) -> Option<String> {
    if arch.is_lfm2() {
        if name == "token_embd_norm.weight" {
            return Some("model.embedding_norm.weight".into());
        }
        if let Some((i, tail)) = parse_blk_tensor(name)
            && i < layers
        {
            return match tail {
                "shortconv.conv.weight" => Some(format!("model.layers.{i}.conv.conv.weight")),
                "shortconv.in_proj.weight" => Some(format!("model.layers.{i}.conv.in_proj.weight")),
                "shortconv.out_proj.weight" => Some(format!("model.layers.{i}.conv.out_proj.weight")),
                "ffn_gate_inp.weight" => Some(format!("model.layers.{i}.feed_forward.gate.weight")),
                "exp_probs_b.bias" => Some(format!("model.layers.{i}.feed_forward.expert_bias")),
                _ => None,
            };
        }
    }
    if arch == Arch::DeepSeek2
        && let Some((i, tail)) = parse_blk_tensor(name)
        && i < layers
    {
        return match tail {
            "attn_q_a.weight" => Some(format!("model.layers.{i}.self_attn.q_a_proj.weight")),
            "attn_q_a_norm.weight" => Some(format!("model.layers.{i}.self_attn.q_a_layernorm.weight")),
            "attn_q_b.weight" => Some(format!("model.layers.{i}.self_attn.q_b_proj.weight")),
            "attn_kv_a_mqa.weight" => Some(format!("model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight")),
            "attn_kv_a_norm.weight" => Some(format!("model.layers.{i}.self_attn.kv_a_layernorm.weight")),
            "attn_kv_b.weight" => Some(format!("model.layers.{i}.self_attn.kv_b_proj.weight")),
            "attn_k_b.weight" => Some(format!("model.layers.{i}.self_attn.k_b_proj.weight")),
            "attn_v_b.weight" => Some(format!("model.layers.{i}.self_attn.v_b_proj.weight")),
            "ffn_gate_inp.weight" => Some(format!("model.layers.{i}.mlp.gate.weight")),
            "exp_probs_b.bias" => Some(format!("model.layers.{i}.mlp.gate.e_score_correction_bias")),
            "ffn_gate_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.gate_proj.weight")),
            "ffn_up_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.up_proj.weight")),
            "ffn_down_shexp.weight" => Some(format!("model.layers.{i}.mlp.shared_experts.down_proj.weight")),
            _ => None,
        };
    }
    if arch == Arch::Gemma4 {
        match name {
            "per_layer_token_embd.weight" => return Some("model.language_model.embed_tokens_per_layer.weight".into()),
            "per_layer_model_proj.weight" => return Some("model.language_model.per_layer_model_projection.weight".into()),
            "per_layer_proj_norm.weight" => return Some("model.language_model.per_layer_projection_norm.weight".into()),
            _ => {}
        }
        if let Some((i, tail)) = parse_blk_tensor(name)
            && i < layers
        {
            return match tail {
                "post_attention_norm.weight" => Some(format!("model.layers.{i}.post_attention_layernorm.weight")),
                "ffn_norm.weight" => Some(format!("model.layers.{i}.pre_feedforward_layernorm.weight")),
                "post_ffw_norm.weight" => Some(format!("model.layers.{i}.post_feedforward_layernorm.weight")),
                "layer_output_scale.weight" => Some(format!("model.layers.{i}.layer_scalar")),
                "inp_gate.weight" => Some(format!("model.layers.{i}.per_layer_input_gate.weight")),
                "proj.weight" => Some(format!("model.layers.{i}.per_layer_projection.weight")),
                "post_norm.weight" => Some(format!("model.layers.{i}.post_per_layer_input_norm.weight")),
                _ => None,
            };
        }
    }
    None
}

/// Plan every GGUF tensor's HF/MLX destination name, shape, transform, companion NVFP4 `.scale`
/// action, and `<= 64 MiB` streaming slabs directly from `&Header` (zero `mmap`, zero GPU).
pub fn plan_gguf_to_hf_tensors(
    header: &Header,
    layout: MoeExportLayout,
) -> Result<Vec<PlannedHfTensor>> {
    let (raw_arch, arch) = resolve_admitted_arch(header)?;
    validate_no_rope_freqs(header)?;

    let k = |s: &str| format!("{raw_arch}.{s}");
    let mtp = header_u64(header, &k("nextn_predict_layers"))?.unwrap_or(0);
    let block_count = header_u64(header, &k("block_count"))?
        .ok_or_else(|| Error::Format(format!("GGUF metadata: missing {}", k("block_count"))))?;
    let layers = block_count
        .checked_sub(mtp)
        .filter(|&l| l > 0)
        .ok_or_else(|| Error::Format("GGUF metadata: block_count must exceed nextn_predict_layers".into()))?;
    let hidden = header_u64(header, &k("embedding_length"))?
        .filter(|&v| v > 0)
        .ok_or_else(|| Error::Format(format!("GGUF metadata: missing {}", k("embedding_length"))))?;
    let num_heads = match header.get(&k("attention.head_count")) {
        Some(Value::Array(a)) => (0..a.len())
            .filter_map(|i| a.u64_at(i).and_then(|v| usize::try_from(v).ok()))
            .find(|&v| v > 0)
            .ok_or_else(|| Error::Format(format!("GGUF metadata: invalid {}", k("attention.head_count"))))?,
        _ => header_u64(header, &k("attention.head_count"))?
            .filter(|&v| v > 0)
            .ok_or_else(|| Error::Format(format!("GGUF metadata: missing {}", k("attention.head_count"))))?,
    };
    let num_kv_heads = match header.get(&k("attention.head_count_kv")) {
        None => num_heads,
        Some(Value::Array(a)) => (0..a.len())
            .filter_map(|i| a.u64_at(i).and_then(|v| usize::try_from(v).ok()))
            .find(|&v| v > 0)
            .unwrap_or(num_heads),
        Some(_) => header_u64(header, &k("attention.head_count_kv"))?.unwrap_or(num_heads),
    };
    let head_dim = header_u64(header, &k("attention.key_length"))?
        .unwrap_or(hidden / num_heads.max(1));
    let expert_count = header_u64(header, &k("expert_count"))?.unwrap_or(0);
    let is_mixtral = arch == Arch::Llama && expert_count > 0;

    let mut plan = Vec::with_capacity(header.tensors.len());
    for t in &header.tensors {
        if is_nvfp4_companion_scale(header, &t.name) {
            continue;
        }
        // Skip MTP layers beyond the decoder trunk.
        if let Some((l, _)) = parse_blk_tensor(&t.name)
            && l >= layers
        {
            continue;
        }
        let shape = t.shape();

        // 1. Packed 3-D MoE experts: `blk.{i}.ffn_{gate,up,down}_exps.weight`.
        if let Some((layer, tail)) = parse_blk_tensor(&t.name)
            && let Some(proj) = match tail {
                "ffn_gate_exps.weight" => Some("gate_proj"),
                "ffn_up_exps.weight" => Some("up_proj"),
                "ffn_down_exps.weight" => Some("down_proj"),
                _ => None,
            }
        {
            let &[e, out_dim, in_dim] = shape.as_slice() else {
                return Err(Error::Format(format!(
                    "gguf hf-synth: expected 3-D expert tensor for {:?}, got {shape:?}",
                    t.name
                )));
            };
            let row_bytes = t.row_bytes();
            let total_rows = e
                .checked_mul(out_dim)
                .ok_or_else(|| Error::Format(format!("gguf hf-synth: expert rows overflow on {:?}", t.name)))?;
            let scale_name = if t.ty == GgmlType::NVFP4 {
                Some(validate_nvfp4_scale_header(header, &t.name, e, total_rows)?)
            } else {
                None
            };
            match layout {
                MoeExportLayout::StackedSwitchMlp => {
                    let hf_name = format!("model.layers.{layer}.mlp.switch_mlp.{proj}.weight");
                    let slabs = plan_moe_expert_slabs(&t.name, total_rows, row_bytes, 1)?;
                    plan.push(PlannedHfTensor {
                        gguf_name: t.name.clone(),
                        hf_name,
                        ty: t.ty,
                        hf_shape: vec![e, out_dim, in_dim],
                        transform: HfTensorTransform::Copy,
                        expert_index: None,
                        src_row_offset: 0,
                        row_bytes,
                        slabs,
                        nvfp4_scale: scale_name.map(|s| PlannedNvfp4Scale::Copy { scale_name: s }),
                    });
                }
                MoeExportLayout::SplitPerExpert => {
                    for ex in 0..e {
                        let hf_name = if is_mixtral {
                            let w = mixtral_proj_name(proj);
                            format!("model.layers.{layer}.block_sparse_moe.experts.{ex}.{w}.weight")
                        } else {
                            format!("model.layers.{layer}.mlp.experts.{ex}.{proj}.weight")
                        };
                        let slabs = plan_moe_expert_slabs(&t.name, out_dim, row_bytes, 1)?;
                        let nvfp4_scale = scale_name.as_ref().map(|s| {
                            PlannedNvfp4Scale::ExpertSlice {
                                scale_name: s.clone(),
                                experts: e,
                                out_rows: out_dim,
                                expert_idx: ex,
                            }
                        });
                        plan.push(PlannedHfTensor {
                            gguf_name: t.name.clone(),
                            hf_name,
                            ty: t.ty,
                            hf_shape: vec![out_dim, in_dim],
                            transform: HfTensorTransform::Copy,
                            expert_index: Some(ex),
                            src_row_offset: ex * out_dim,
                            row_bytes,
                            slabs,
                            nvfp4_scale,
                        });
                    }
                }
            }
            continue;
        }

        // 2. Legacy split per-expert GGUF tensors (`blk.{i}.ffn_{gate,up,down}.{e}.weight`).
        if let Some((layer, proj, ex)) = parse_legacy_split_expert(&t.name, layers) {
            let &[out_dim, in_dim] = shape.as_slice() else {
                return Err(Error::Format(format!(
                    "gguf hf-synth: expected 2-D split expert tensor for {:?}, got {shape:?}",
                    t.name
                )));
            };
            let row_bytes = t.row_bytes();
            let slabs = plan_moe_expert_slabs(&t.name, out_dim, row_bytes, 1)?;
            let scale_name = if t.ty == GgmlType::NVFP4 {
                Some(validate_nvfp4_scale_header(header, &t.name, out_dim, out_dim)?)
            } else {
                None
            };
            let hf_name = match layout {
                MoeExportLayout::StackedSwitchMlp => {
                    format!("model.layers.{layer}.mlp.switch_mlp.{proj}.weight")
                }
                MoeExportLayout::SplitPerExpert if is_mixtral => {
                    let w = mixtral_proj_name(proj);
                    format!("model.layers.{layer}.block_sparse_moe.experts.{ex}.{w}.weight")
                }
                MoeExportLayout::SplitPerExpert => {
                    format!("model.layers.{layer}.mlp.experts.{ex}.{proj}.weight")
                }
            };
            plan.push(PlannedHfTensor {
                gguf_name: t.name.clone(),
                hf_name,
                ty: t.ty,
                hf_shape: vec![out_dim, in_dim],
                transform: HfTensorTransform::Copy,
                expert_index: Some(ex),
                src_row_offset: 0,
                row_bytes,
                slabs,
                nvfp4_scale: scale_name.map(|s| PlannedNvfp4Scale::Copy { scale_name: s }),
            });
            continue;
        }

        // 3. Mixtral router name when exporting SplitPerExpert (`block_sparse_moe.gate.weight`).
        let hf_name = if is_mixtral
            && layout == MoeExportLayout::SplitPerExpert
            && let Some((layer, "ffn_gate_inp.weight")) = parse_blk_tensor(&t.name)
        {
            format!("model.layers.{layer}.block_sparse_moe.gate.weight")
        } else {
            map_extra_hf_name(arch, &t.name, layers)
                .or_else(|| hf_name_for(arch, &t.name, layers))
                .ok_or_else(|| {
                    Error::Unsupported(format!(
                        "gguf hf-synth: tensor {:?} has no HF counterpart for {raw_arch:?}",
                        t.name
                    ))
                })?
        };

        let (rows, row_bytes) = tensor_rows_and_row_bytes(t);
        let (hf_shape, transform, align_rows) = if t.name.ends_with(".ffn_gate_inp_shexp.weight")
            && shape.len() == 1
        {
            (vec![1, shape[0]], HfTensorTransform::Reshape1DtoRow, 1)
        } else if let Some(heads) = rope_unpermute_heads(arch, &t.name, num_heads, num_kv_heads) {
            if head_dim == 0
                || !head_dim.is_multiple_of(2)
                || heads == 0
                || heads.checked_mul(head_dim) != Some(rows)
            {
                return Err(rope_shape_err(&t.name, rows, heads, head_dim));
            }
            (shape.clone(), HfTensorTransform::RopeUnpermute { heads, head_dim }, head_dim)
        } else {
            (shape.clone(), HfTensorTransform::Copy, 1)
        };

        let nvfp4_scale = if t.ty == GgmlType::NVFP4 {
            let lead = shape.first().copied().unwrap_or(0);
            let scale_name = validate_nvfp4_scale_header(header, &t.name, lead, rows)?;
            Some(match transform {
                HfTensorTransform::RopeUnpermute { heads, head_dim } => {
                    PlannedNvfp4Scale::LockstepRopeUnpermute { scale_name, heads, head_dim }
                }
                _ => PlannedNvfp4Scale::Copy { scale_name },
            })
        } else {
            None
        };

        let slabs = plan_moe_expert_slabs(&t.name, rows, row_bytes, align_rows)?;
        plan.push(PlannedHfTensor {
            gguf_name: t.name.clone(),
            hf_name,
            ty: t.ty,
            hf_shape,
            transform,
            expert_index: None,
            src_row_offset: 0,
            row_bytes,
            slabs,
            nvfp4_scale,
        });
    }

    Ok(plan)
}
