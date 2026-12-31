//! Pure metadata helpers for Sushi STQ tensor naming, `__pad__.*` filtering, routed MoE
//! group validation, Mistral-5 `pair1_meta` parsing, and standalone `orig_shape` normalization.

use super::{STQ_HAD_DIM, StqTileOrder};
use crate::transcode::TranscodeError;

/// 16 KiB shard alignment page for `pair_major` STQ shards (`layout.page = 16384`).
pub const STQ_PAGE_BYTES: usize = 16_384;
/// Maximum number of routed STQ rate groups (`g0..g31`).
pub const STQ_MAX_GROUPS: usize = 32;
/// Complete 9-bit role mask for one routed STQ group (`3` projections × `{trellis|trellis_pm, suh, svh}`).
const STQ_COMPLETE_ROUTED_GROUP_MASK: u16 = (1u16 << 9) - 1;

/// Strict `16 KiB` padding tensor filter (`docs/FP_CONTRACT_STQ.md` §2).
///
/// Returns `Ok(true)` ONLY for `__pad__.*` tensors with `dtype == "U8"`, rank `1`, and length in
/// `1..16384`. Refuses any `__pad__.*` lookalike with `InvalidStqTensorLayout`, and returns
/// `Ok(false)` for ordinary tensor names.
pub fn is_stq_pad_tensor(name: &str, dtype: &str, shape: &[usize]) -> Result<bool, TranscodeError> {
    if !name.starts_with("__pad__.") {
        return Ok(false);
    }
    if dtype == "U8" && shape.len() == 1 && (1..STQ_PAGE_BYTES).contains(&shape[0]) {
        Ok(true)
    } else {
        Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "malformed STQ pad tensor `{name}` (dtype={dtype}, shape={shape:?})"
        )))
    }
}

/// Component role suffix of an STQ tensor triplet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqTensorRole {
    Trellis,
    TrellisPm,
    Suh,
    Svh,
}

impl StqTensorRole {
    fn parse(leaf: &str) -> Option<Self> {
        match leaf {
            "trellis" => Some(Self::Trellis),
            "trellis_pm" => Some(Self::TrellisPm),
            "suh" => Some(Self::Suh),
            "svh" => Some(Self::Svh),
            _ => None,
        }
    }

    const fn part_bit(self) -> usize {
        match self {
            Self::Trellis | Self::TrellisPm => 0,
            Self::Suh => 1,
            Self::Svh => 2,
        }
    }
}

/// Routed MoE projection role under `mlp.switch_mlp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqRoutedProj {
    Gate,
    Up,
    Down,
}

impl StqRoutedProj {
    fn parse(seg: &str) -> Option<Self> {
        match seg {
            "gate_proj" => Some(Self::Gate),
            "up_proj" => Some(Self::Up),
            "down_proj" => Some(Self::Down),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }
}

/// Mistral-5 STQ PAIR1 expert projection role (`w1` / `w2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqMistral5Proj {
    W1,
    W2,
}

/// Classified STQ tensor key (allocation-free borrowed view).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StqTensorKind<'a> {
    RoutedMoe {
        prefix: &'a str,
        layer: usize,
        is_mtp: bool,
        proj: StqRoutedProj,
        group: Option<u8>,
        role: StqTensorRole,
    },
    Mistral5Group {
        prefix: &'a str,
        group: u8,
        proj: StqMistral5Proj,
        role: StqTensorRole,
    },
    Mistral5Pair1Meta {
        prefix: &'a str,
    },
    DenseOrStandalone {
        base: &'a str,
        role: StqTensorRole,
    },
}

fn parse_canonical_u8_group(seg: &str) -> Result<u8, TranscodeError> {
    let Some(digits) = seg.strip_prefix('g') else {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "invalid STQ group token `{seg}`"
        )));
    };
    if digits.is_empty()
        || (digits.len() > 1 && digits.starts_with('0'))
        || !digits.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "non-canonical STQ group token `{seg}`"
        )));
    }
    let idx: usize = digits.parse().map_err(|_| {
        TranscodeError::invalid_stq_tensor_layout(format!("STQ group index overflow `{seg}`"))
    })?;
    if idx >= STQ_MAX_GROUPS {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ group `{seg}` exceeds max {STQ_MAX_GROUPS}"
        )));
    }
    Ok(idx as u8)
}

fn parse_canonical_usize(seg: &str) -> Option<usize> {
    if seg.is_empty()
        || (seg.len() > 1 && seg.starts_with('0'))
        || !seg.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    seg.parse().ok()
}

fn parse_routed_prefix(before_switch: &str) -> Option<(&str, usize, bool)> {
    if let Some(rest) = before_switch.strip_prefix("mtp.")
        && let Some(layer) = parse_canonical_usize(rest)
    {
        return Some(("mtp", layer, true));
    }
    let (head, layer_str) = before_switch.rsplit_once(".layers.")?;
    let layer = parse_canonical_usize(layer_str)?;
    let is_mtp = head == "mtp" || head.ends_with(".mtp");
    Some((head, layer, is_mtp))
}

fn try_classify_mistral5<'a>(name: &'a str) -> Result<Option<StqTensorKind<'a>>, TranscodeError> {
    if name == "experts.pair1_meta" {
        return Ok(Some(StqTensorKind::Mistral5Pair1Meta { prefix: "" }));
    }
    if let Some(prefix) = name.strip_suffix(".experts.pair1_meta")
        && !prefix.is_empty()
    {
        return Ok(Some(StqTensorKind::Mistral5Pair1Meta { prefix }));
    }
    let Some((before_role, role_str)) = name.rsplit_once('.') else {
        return Ok(None);
    };
    let Some((before_proj, proj_str)) = before_role.rsplit_once('.') else {
        return Ok(None);
    };
    let proj = match proj_str {
        "w1" => StqMistral5Proj::W1,
        "w2" => StqMistral5Proj::W2,
        _ => return Ok(None),
    };
    let (prefix, g_seg) = match before_proj.rsplit_once('.') {
        Some((p, g)) => (p, g),
        None => ("", before_proj),
    };
    if !g_seg.starts_with('g') || g_seg.len() < 2 || !g_seg.as_bytes()[1].is_ascii_digit() {
        return Ok(None);
    }
    let group = parse_canonical_u8_group(g_seg)?;
    let role = StqTensorRole::parse(role_str).ok_or_else(|| {
        TranscodeError::invalid_stq_tensor_layout(format!("invalid Mistral-5 STQ role in `{name}`"))
    })?;
    if role == StqTensorRole::Trellis {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "Mistral-5 STQ requires .trellis_pm, got `{name}`"
        )));
    }
    Ok(Some(StqTensorKind::Mistral5Group { prefix, group, proj, role }))
}

/// Classify an STQ tensor key into routed MoE, Mistral-5, or dense/standalone without allocating.
///
/// Returns `Ok(None)` for ordinary non-STQ tensor names. Rejects malformed STQ routed/Mistral-5
/// names (non-canonical `.g01`, `g32`, invalid role suffix, or `__pad__.*`) with
/// `InvalidStqTensorLayout`.
pub fn classify_stq_tensor_name(name: &str) -> Result<Option<StqTensorKind<'_>>, TranscodeError> {
    if name.starts_with("__pad__.") {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "pad tensor `{name}` must be filtered via is_stq_pad_tensor"
        )));
    }
    if let Some((before_switch, tail)) = name.split_once(".mlp.switch_mlp.") {
        let Some((prefix, layer, is_mtp)) = parse_routed_prefix(before_switch) else {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "invalid routed STQ layer prefix in `{name}`"
            )));
        };
        let mut parts = tail.split('.');
        let proj_str = parts.next().unwrap_or("");
        let proj = StqRoutedProj::parse(proj_str).ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout(format!("invalid routed STQ proj in `{name}`"))
        })?;
        let second = parts.next().ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout(format!("truncated routed STQ name `{name}`"))
        })?;
        let (group, role_str) = if second.starts_with('g') {
            let g = parse_canonical_u8_group(second)?;
            let r = parts.next().ok_or_else(|| {
                TranscodeError::invalid_stq_tensor_layout(format!("missing STQ role in `{name}`"))
            })?;
            (Some(g), r)
        } else {
            (None, second)
        };
        if parts.next().is_some() {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "unexpected trailing segment in routed STQ name `{name}`"
            )));
        }
        let role = StqTensorRole::parse(role_str).ok_or_else(|| {
            TranscodeError::invalid_stq_tensor_layout(format!("invalid routed STQ role in `{name}`"))
        })?;
        return Ok(Some(StqTensorKind::RoutedMoe { prefix, layer, is_mtp, proj, group, role }));
    }
    if let Some(m5) = try_classify_mistral5(name)? {
        return Ok(Some(m5));
    }
    if let Some((base, role_str)) = name.rsplit_once('.')
        && !base.is_empty()
        && !base.ends_with('.')
        && let Some(role) = StqTensorRole::parse(role_str)
    {
        return Ok(Some(StqTensorKind::DenseOrStandalone { base, role }));
    }
    Ok(None)
}

/// Supplied tensor header entry for pure layer-level STQ validation.
#[derive(Clone, Copy, Debug)]
pub struct StqLayerEntry<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
}

/// Summary of one validated routed MoE STQ layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StqRoutedLayerSummary {
    pub grouped: bool,
    pub group_count: usize,
    pub tile_order: StqTileOrder,
    pub group_experts: [usize; STQ_MAX_GROUPS],
}

/// Validate a routed MoE layer's STQ entries (canonical contiguous `g0..`, no mixed grouping or
/// tile order, no duplicates/orphans, matching per-group `E`, and `U16`/`F16` dtypes).
pub fn validate_routed_moe_layer_entries(
    entries: &[StqLayerEntry<'_>],
) -> Result<StqRoutedLayerSummary, TranscodeError> {
    if entries.is_empty() {
        return Err(TranscodeError::invalid_stq_tensor_layout("empty routed STQ layer"));
    }
    let mut layer_identity: Option<(&str, &str, usize, bool)> = None;
    let mut grouped: Option<bool> = None;
    let mut tile_order: Option<StqTileOrder> = None;
    let mut group_masks = [0u16; STQ_MAX_GROUPS];
    let mut group_experts = [0usize; STQ_MAX_GROUPS];
    let mut max_group = 0usize;

    for e in entries {
        let Some(StqTensorKind::RoutedMoe { prefix, layer, is_mtp, proj, group, role }) =
            classify_stq_tensor_name(e.name)?
        else {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "non-routed STQ tensor `{}` in routed MoE layer",
                e.name
            )));
        };
        let Some((stem, _)) = e.name.split_once(".mlp.switch_mlp.") else {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "missing routed STQ stem in `{}`",
                e.name
            )));
        };
        let current_identity = (stem, prefix, layer, is_mtp);
        if let Some(prev_identity) = layer_identity
            && prev_identity != current_identity
        {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "mixed routed STQ layer stems `{}` and `{stem}`",
                prev_identity.0
            )));
        }
        layer_identity = Some(current_identity);
        let is_grouped = group.is_some();
        if let Some(g_prev) = grouped
            && g_prev != is_grouped
        {
            return Err(TranscodeError::invalid_stq_tensor_layout(
                "mixed grouped and ungrouped STQ routed tensors",
            ));
        }
        grouped = Some(is_grouped);
        let expected_dtype = match role {
            StqTensorRole::Trellis | StqTensorRole::TrellisPm => "U16",
            StqTensorRole::Suh | StqTensorRole::Svh => "F16",
        };
        if e.dtype != expected_dtype {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "STQ tensor `{}` expected dtype {expected_dtype}, got {}",
                e.name, e.dtype
            )));
        }
        if matches!(role, StqTensorRole::Trellis | StqTensorRole::TrellisPm) {
            let order = if role == StqTensorRole::TrellisPm {
                StqTileOrder::PairMajor
            } else {
                StqTileOrder::Pack
            };
            if let Some(prev) = tile_order
                && prev != order
            {
                return Err(TranscodeError::invalid_stq_tensor_layout(
                    "mixed Pack (.trellis) and PairMajor (.trellis_pm) in routed STQ layer",
                ));
            }
            tile_order = Some(order);
        }
        let expected_rank = match role {
            StqTensorRole::Trellis => 4,
            StqTensorRole::TrellisPm => 5,
            StqTensorRole::Suh | StqTensorRole::Svh => 2,
        };
        if e.shape.len() != expected_rank || e.shape[0] == 0 {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "invalid routed STQ shape {:?} for `{}`",
                e.shape, e.name
            )));
        }
        let gi = usize::from(group.unwrap_or(0));
        if group_experts[gi] != 0 && group_experts[gi] != e.shape[0] {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "mismatched expert count in group g{gi}: {} vs {}",
                group_experts[gi], e.shape[0]
            )));
        }
        group_experts[gi] = e.shape[0];
        let bit = 1u16 << (proj.index() * 3 + role.part_bit());
        if (group_masks[gi] & bit) != 0 {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "duplicate STQ tensor role `{}`",
                e.name
            )));
        }
        group_masks[gi] |= bit;
        if gi + 1 > max_group {
            max_group = gi + 1;
        }
    }
    let Some(order) = tile_order else {
        return Err(TranscodeError::invalid_stq_tensor_layout("routed STQ layer missing trellis"));
    };
    for (gi, &mask) in group_masks.iter().enumerate().take(max_group) {
        if mask != STQ_COMPLETE_ROUTED_GROUP_MASK {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "incomplete or gapped routed STQ group g{gi} (mask={mask:#05x})"
            )));
        }
    }
    Ok(StqRoutedLayerSummary {
        grouped: grouped.unwrap_or(false),
        group_count: max_group,
        tile_order: order,
        group_experts,
    })
}

/// Parsed Mistral-5 `experts.pair1_meta` row (`U32 [G, 4]` or legacy `[G, 3]`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mistral5GroupMeta {
    pub count: u32,
    pub padded_h: u32,
    pub n1: u32,
    pub n2: u32,
}

/// Parse Mistral-5 `experts.pair1_meta` LE `U32 [G, 4]` (`[count, padded_H, n1, n2]`) or legacy
/// `[G, 3]` (`n2 = n1`).
pub fn parse_mistral5_pair1_meta(
    dtype: &str,
    shape: &[usize],
    bytes: &[u8],
) -> Result<Vec<Mistral5GroupMeta>, TranscodeError> {
    if dtype != "U32" || shape.len() != 2 || !(1..=STQ_MAX_GROUPS).contains(&shape[0]) {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "invalid Mistral-5 pair1_meta header (dtype={dtype}, shape={shape:?})"
        )));
    }
    let cols = shape[1];
    if cols != 3 && cols != 4 {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "Mistral-5 pair1_meta expects 3 or 4 columns, got {cols}"
        )));
    }
    let g = shape[0];
    let expected_bytes = g
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| TranscodeError::invalid_stq_tensor_layout("pair1_meta byte overflow"))?;
    if bytes.len() != expected_bytes {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "Mistral-5 pair1_meta bytes {} != expected {expected_bytes}",
            bytes.len()
        )));
    }
    let mut out = Vec::with_capacity(g);
    let words = bytes.as_chunks::<4>().0;
    for row_idx in 0..g {
        let base = row_idx * cols;
        let count = u32::from_le_bytes(words[base]);
        let padded_h = u32::from_le_bytes(words[base + 1]);
        let n1 = u32::from_le_bytes(words[base + 2]);
        let n2 = if cols == 4 { u32::from_le_bytes(words[base + 3]) } else { n1 };
        let valid_n = |n: u32| (n & 1) == 0 && (24..=64).contains(&n);
        if count == 0
            || padded_h == 0
            || !padded_h.is_multiple_of(STQ_HAD_DIM as u32)
            || !valid_n(n1)
            || !valid_n(n2)
        {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "invalid Mistral-5 pair1_meta row {row_idx}: count={count}, padded_h={padded_h}, n1={n1}, n2={n2}"
            )));
        }
        out.push(Mistral5GroupMeta { count, padded_h, n1, n2 });
    }
    Ok(out)
}

/// Normalize standalone `orig_shape` (`[d0, d1]` or `[E, d0, d1]`) into `(experts, orig_in, orig_out)`.
///
/// Leaves any leading expert axis `E` in place; final pair `(d0, d1)` maps to
/// `(orig_out, orig_in) = (d0, d1)` when `transposed == true`, and `(d1, d0)` when `false`.
pub fn normalize_standalone_orig_shape(
    orig_shape: &[usize],
    pad_in: usize,
    pad_out: usize,
    transposed: bool,
) -> Result<(usize, usize, usize), TranscodeError> {
    if pad_in == 0
        || pad_out == 0
        || !pad_in.is_multiple_of(STQ_HAD_DIM)
        || !pad_out.is_multiple_of(STQ_HAD_DIM)
    {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "STQ padded dims ({pad_in}, {pad_out}) must be nonzero multiples of {STQ_HAD_DIM}"
        )));
    }
    let (experts, d0, d1) = match *orig_shape {
        [d0, d1] => (1, d0, d1),
        [e, d0, d1] => (e, d0, d1),
        _ => {
            return Err(TranscodeError::invalid_stq_tensor_layout(format!(
                "standalone STQ orig_shape must have rank 2 or 3, got {orig_shape:?}"
            )));
        }
    };
    if experts == 0 || d0 == 0 || d1 == 0 {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "standalone STQ orig_shape dims must be nonzero: {orig_shape:?}"
        )));
    }
    let (orig_out, orig_in) = if transposed { (d0, d1) } else { (d1, d0) };
    if orig_in > pad_in || orig_out > pad_out {
        return Err(TranscodeError::invalid_stq_tensor_layout(format!(
            "standalone STQ orig ({orig_in}, {orig_out}) exceeds padded ({pad_in}, {pad_out})"
        )));
    }
    Ok((experts, orig_in, orig_out))
}
