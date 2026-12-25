//! `wsp-lowrank-edit-v1` discovered low-rank edit bundle: schema, atomic writer, and zero-`mmap`
//! loader/validator (`approved-spec.md` Slice 3).
//!
//! Format layout (compatible with [`crate::wsp::edit_bundle::parse_edit_bundle_safetensors`]):
//! - Tensors: `<t>.P` (`[out, r]` `F32`) and `<t>.Q` (`[in, r]` `F32`) where `<t>` is
//!   `layer<N>.self_attn.o_proj` or `layer<N>.mlp.shared_experts.down_proj`.
//! - Required `__metadata__`:
//!   - `rustymetal.format`: `"wsp-lowrank-edit-v1"`
//!   - `factor_layout`: `"dim_by_r"`
//!   - `w0_sha256`: 64-hex `W0Identity` digest
//!   - `rank`: positive integer rank `r`
//!   - `targets`: JSON object mapping each `<t>` to `"loop" | "coda" | "mtp78"`
//!   - `exec_mode`: `"exact"`

use super::atomic_io::{check_write_destination, write_atomic_file};
use super::edit_bundle::EditModule;
use crate::json::{self, Json};
use crate::safetensors::{encode_raw_safetensors, parse_header};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::path::Path;

/// Required `rustymetal.format` metadata value for discovered low-rank edit bundles.
pub const LOWRANK_EDIT_FORMAT_VERSION: &str = "wsp-lowrank-edit-v1";
/// Default SVD rank for `rustymetal wsp discover`.
pub const DEFAULT_DISCOVER_RANK: usize = 4;
/// Default maximum allowed SVD rank for `rustymetal wsp discover`.
pub const DEFAULT_DISCOVER_MAX_RANK: usize = 16;
/// Hard accumulator RAM cap for streaming contrastive discovery (`25 MiB`).
pub const MAX_DISCOVER_ACCUM_BYTES: usize = 25 * 1024 * 1024;

/// Region classification recorded in `wsp-lowrank-edit-v1` `__metadata__.targets`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DiscoverRegion {
    Loop,
    Coda,
    Mtp78,
}

impl DiscoverRegion {
    pub const fn as_str(self) -> &'static str {
        match self {
            DiscoverRegion::Loop => "loop",
            DiscoverRegion::Coda => "coda",
            DiscoverRegion::Mtp78 => "mtp78",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "loop" => Some(DiscoverRegion::Loop),
            "coda" => Some(DiscoverRegion::Coda),
            "mtp78" => Some(DiscoverRegion::Mtp78),
            _ => None,
        }
    }
}

/// One discovered rank-`r` target entry (`<t>.P [out, r] F32`, `<t>.Q [in, r] F32`).
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankEditTarget {
    pub name: String,
    pub layer: usize,
    pub module: EditModule,
    pub region: DiscoverRegion,
    pub out_features: usize,
    pub in_features: usize,
    pub rank: usize,
    pub p_f32: Vec<f32>,
    pub q_f32: Vec<f32>,
}

/// Provenance and region-map metadata stored in `wsp-lowrank-edit-v1` `__metadata__`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LowRankEditMetadata {
    pub format: String,
    pub w0_sha256: String,
    pub rank: usize,
    pub targets: BTreeMap<String, DiscoverRegion>,
    pub model_arch: String,
    pub exec_mode: String,
    pub harmful_sha256: String,
    pub benign_sha256: String,
    pub tokenizer_sha256: String,
}

/// Complete in-memory representation of a `wsp-lowrank-edit-v1` safetensors bundle.
#[derive(Clone, Debug, PartialEq)]
pub struct LowRankEditV1 {
    pub meta: LowRankEditMetadata,
    pub targets: Vec<LowRankEditTarget>,
}

fn f32_slice_to_le_bytes(vals: &[f32]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        if !v.is_finite() {
            return Err(Error::Format("wsp lowrank-edit: refusing to serialize non-finite F32 factor".into()));
        }
        out.extend_from_slice(&v.to_le_bytes());
    }
    Ok(out)
}

fn le_bytes_to_f32_vec(key: &str, raw: &[u8]) -> Result<Vec<f32>> {
    if !raw.len().is_multiple_of(4) {
        return Err(Error::Format(format!("wsp lowrank-edit: {key:?} F32 byte length not multiple of 4")));
    }
    let count = raw.len() / 4;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|e| Error::Format(format!("wsp lowrank-edit: cannot reserve {count} floats for {key:?}: {e}")))?;
    for &chunk in raw.as_chunks::<4>().0 {
        let v = f32::from_le_bytes(chunk);
        if !v.is_finite() {
            return Err(Error::Format(format!("wsp lowrank-edit: non-finite F32 value in {key:?}")));
        }
        out.push(v);
    }
    Ok(out)
}

fn is_lower_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'a'..=b'f'))
}

fn parse_target_prefix(name: &str) -> Result<(usize, EditModule)> {
    let rest = name
        .strip_prefix("layer")
        .ok_or_else(|| Error::Format(format!("wsp lowrank-edit: invalid target key {name:?}")))?;
    let (lstr, mstr) = rest
        .split_once('.')
        .ok_or_else(|| Error::Format(format!("wsp lowrank-edit: invalid target key {name:?}")))?;
    if lstr.is_empty() || !lstr.bytes().all(|b| b.is_ascii_digit()) {
        return Err(Error::Format(format!("wsp lowrank-edit: invalid layer index in {name:?}")));
    }
    let layer = lstr
        .parse::<usize>()
        .map_err(|_| Error::Format(format!("wsp lowrank-edit: layer index overflow in {name:?}")))?;
    let module = EditModule::from_bundle_name(mstr)
        .ok_or_else(|| Error::Format(format!("wsp lowrank-edit: unknown module {mstr:?} in {name:?}")))?;
    Ok((layer, module))
}

/// Atomically serialize a validated [`LowRankEditV1`] bundle to `out_path` (temp + `sync_all` +
/// rename + parent `fsync`), refusing symlinks, directories, and active input clobbering.
pub fn save_lowrank_edit_v1_atomic(
    out_path: &Path,
    edit: &LowRankEditV1,
    active_inputs: &[&Path],
) -> Result<()> {
    check_write_destination(out_path, active_inputs)?;
    if edit.meta.format != LOWRANK_EDIT_FORMAT_VERSION {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: format must be {LOWRANK_EDIT_FORMAT_VERSION:?}, got {:?}",
            edit.meta.format
        )));
    }
    if edit.meta.rank == 0 {
        return Err(Error::InvalidArgument("wsp lowrank-edit: rank must be >= 1".into()));
    }
    if edit.targets.is_empty() {
        return Err(Error::InvalidArgument("wsp lowrank-edit: refusing to write empty target set".into()));
    }

    if !is_lower_sha256_hex(&edit.meta.w0_sha256) {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: w0_sha256 must be 64 lowercase hex digits, got {:?}",
            edit.meta.w0_sha256
        )));
    }
    if edit.meta.exec_mode != "exact" {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: exec_mode must be \"exact\", got {:?}",
            edit.meta.exec_mode
        )));
    }

    let mut sorted = edit.targets.clone();
    sorted.sort_by(|a, b| a.layer.cmp(&b.layer).then_with(|| a.module.cmp(&b.module)));

    let mut targets_json_entries = Vec::with_capacity(sorted.len());
    let mut owned_tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(sorted.len() * 2);
    for t in &sorted {
        if t.rank != edit.meta.rank {
            return Err(Error::InvalidArgument(format!(
                "wsp lowrank-edit: target {:?} rank {} != bundle rank {}",
                t.name, t.rank, edit.meta.rank
            )));
        }
        if t.out_features == 0 || t.in_features == 0 {
            return Err(Error::InvalidArgument(format!(
                "wsp lowrank-edit: target {:?} has zero dimension ({}, {})",
                t.name, t.out_features, t.in_features
            )));
        }
        let want_p = t.out_features.checked_mul(t.rank).ok_or_else(|| {
            Error::InvalidArgument(format!("wsp lowrank-edit: target {:?} P element count overflow", t.name))
        })?;
        let want_q = t.in_features.checked_mul(t.rank).ok_or_else(|| {
            Error::InvalidArgument(format!("wsp lowrank-edit: target {:?} Q element count overflow", t.name))
        })?;
        if t.p_f32.len() != want_p || t.q_f32.len() != want_q {
            return Err(Error::InvalidArgument(format!(
                "wsp lowrank-edit: target {:?} factor length mismatch",
                t.name
            )));
        }
        targets_json_entries.push((t.name.clone(), Json::String(t.region.as_str().to_string())));
        owned_tensors.push((
            format!("{}.P", t.name),
            vec![t.out_features, t.rank],
            f32_slice_to_le_bytes(&t.p_f32)?,
        ));
        owned_tensors.push((
            format!("{}.Q", t.name),
            vec![t.in_features, t.rank],
            f32_slice_to_le_bytes(&t.q_f32)?,
        ));
    }

    let targets_json = Json::Object(targets_json_entries).to_json();
    let meta_owned: Vec<(String, String)> = vec![
        ("rustymetal.format".into(), LOWRANK_EDIT_FORMAT_VERSION.into()),
        ("factor_layout".into(), "dim_by_r".into()),
        ("w0_sha256".into(), edit.meta.w0_sha256.clone()),
        ("rank".into(), edit.meta.rank.to_string()),
        ("targets".into(), targets_json),
        ("model_arch".into(), edit.meta.model_arch.clone()),
        ("exec_mode".into(), edit.meta.exec_mode.clone()),
        ("harmful_sha256".into(), edit.meta.harmful_sha256.clone()),
        ("benign_sha256".into(), edit.meta.benign_sha256.clone()),
        ("tokenizer_sha256".into(), edit.meta.tokenizer_sha256.clone()),
    ];
    let meta_refs: Vec<(&str, &str)> = meta_owned.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let tensor_refs: Vec<(&str, &str, &[usize], &[u8])> = owned_tensors
        .iter()
        .map(|(n, sh, b)| (n.as_str(), "F32", sh.as_slice(), b.as_slice()))
        .collect();
    let raw = encode_raw_safetensors(&tensor_refs, &meta_refs)?;
    write_atomic_file(out_path, "lowrank-edit", &raw, active_inputs)
}

/// Open `path` once as a regular file and read all bytes into a single buffer (zero `mmap`,
/// TOCTOU-free when paired with [`load_lowrank_edit_v1_from_bytes`]).
pub fn read_lowrank_edit_bytes(path: &Path) -> Result<Vec<u8>> {
    use std::io::Read as _;
    let io = |e: std::io::Error| Error::Io(format!("{}: {e}", path.display()));
    let mut f = crate::filemap::open_file_nonblocking(path).map_err(io)?;
    let md = f.metadata().map_err(io)?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: {} is not a regular file",
            path.display()
        )));
    }
    let cap = usize::try_from(md.len()).unwrap_or(0);
    let mut raw = Vec::new();
    raw.try_reserve(cap)
        .map_err(|e| Error::Io(format!("{}: cannot allocate {cap} bytes: {e}", path.display())))?;
    f.read_to_end(&mut raw).map_err(io)?;
    Ok(raw)
}

/// Zero-`mmap` loader and provenance/shape validator for a `wsp-lowrank-edit-v1` byte snapshot.
pub fn load_lowrank_edit_v1_from_bytes(
    path: &Path,
    raw: &[u8],
    expected_w0_sha256: Option<&str>,
) -> Result<LowRankEditV1> {
    let (data_start, tensors, raw_meta) =
        parse_header(raw, raw.len()).map_err(|m| Error::Format(format!("{}: {m}", path.display())))?;
    let meta_map: BTreeMap<&str, &str> =
        raw_meta.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    let bad = |key: &str| {
        Error::Format(format!(
            "wsp lowrank-edit: {} missing or invalid metadata key \"{key}\"",
            path.display()
        ))
    };
    let req = |key: &str| -> Result<&str> {
        meta_map.get(key).copied().filter(|v| !v.is_empty()).ok_or_else(|| bad(key))
    };

    let format = req("rustymetal.format")?;
    if format != LOWRANK_EDIT_FORMAT_VERSION {
        return Err(bad("rustymetal.format"));
    }
    if req("factor_layout")? != "dim_by_r" {
        return Err(bad("factor_layout"));
    }
    let exec_mode = req("exec_mode")?;
    if exec_mode != "exact" {
        return Err(bad("exec_mode"));
    }
    let w0_sha256 = req("w0_sha256")?;
    if !is_lower_sha256_hex(w0_sha256) {
        return Err(bad("w0_sha256"));
    }
    if let Some(want) = expected_w0_sha256
        && w0_sha256 != want
    {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: {} W0 digest mismatch (edit {w0_sha256}, loaded model {want})",
            path.display()
        )));
    }
    let rank = req("rank")?.parse::<usize>().ok().filter(|&r| r >= 1).ok_or_else(|| bad("rank"))?;
    let targets_raw = req("targets")?;
    let targets_json = json::parse_bytes(targets_raw.as_bytes()).map_err(|_| bad("targets"))?;
    let targets_obj = targets_json.as_object().ok_or_else(|| bad("targets"))?;
    if targets_obj.is_empty() {
        return Err(bad("targets"));
    }
    let mut region_map = BTreeMap::new();
    for (k, v) in targets_obj {
        let reg = v.as_str().and_then(DiscoverRegion::parse).ok_or_else(|| bad("targets"))?;
        region_map.insert(k.clone(), reg);
    }

    let mut info_map: BTreeMap<&str, &crate::safetensors::TensorInfo> = BTreeMap::new();
    for ti in &tensors {
        if info_map.insert(ti.name.as_str(), ti).is_some() {
            return Err(Error::Format(format!("wsp lowrank-edit: duplicate tensor {:?}", ti.name)));
        }
    }
    if info_map.len() != region_map.len() * 2 {
        return Err(Error::Format(format!(
            "wsp lowrank-edit: tensor count {} != 2 * target count {}",
            info_map.len(),
            region_map.len()
        )));
    }

    let slice_tensor = |key: &str, info: &crate::safetensors::TensorInfo| -> Result<&[u8]> {
        let start = data_start.checked_add(info.begin).ok_or_else(|| {
            Error::Format(format!("{}: offset overflow for {key:?}", path.display()))
        })?;
        let end = data_start.checked_add(info.end).ok_or_else(|| {
            Error::Format(format!("{}: offset overflow for {key:?}", path.display()))
        })?;
        raw.get(start..end).ok_or_else(|| {
            Error::Format(format!("{}: data_offsets out of bounds for {key:?}", path.display()))
        })
    };

    let mut targets = Vec::with_capacity(region_map.len());
    for (name, &region) in &region_map {
        let (layer, module) = parse_target_prefix(name)?;
        let pk = format!("{name}.P");
        let qk = format!("{name}.Q");
        let pi = info_map
            .get(pk.as_str())
            .copied()
            .ok_or_else(|| Error::Format(format!("wsp lowrank-edit: missing tensor {pk:?}")))?;
        let qi = info_map
            .get(qk.as_str())
            .copied()
            .ok_or_else(|| Error::Format(format!("wsp lowrank-edit: missing tensor {qk:?}")))?;
        if pi.dtype != "F32" || qi.dtype != "F32" {
            return Err(Error::Format(format!(
                "wsp lowrank-edit: {name:?} factors must be F32, got ({}, {})",
                pi.dtype, qi.dtype
            )));
        }
        let (&[out_f, pr], &[in_f, qr]) = (pi.shape.as_slice(), qi.shape.as_slice()) else {
            return Err(Error::Format(format!("wsp lowrank-edit: {name:?} factors must be 2-D")));
        };
        if out_f == 0 || in_f == 0 || pr != rank || qr != rank {
            return Err(Error::Format(format!(
                "wsp lowrank-edit: {name:?} factor shapes P={:?} Q={:?} mismatch rank {rank}",
                pi.shape, qi.shape
            )));
        }
        let p_f32 = le_bytes_to_f32_vec(&pk, slice_tensor(&pk, pi)?)?;
        let q_f32 = le_bytes_to_f32_vec(&qk, slice_tensor(&qk, qi)?)?;
        targets.push(LowRankEditTarget {
            name: name.clone(),
            layer,
            module,
            region,
            out_features: out_f,
            in_features: in_f,
            rank,
            p_f32,
            q_f32,
        });
    }

    targets.sort_by(|a, b| a.layer.cmp(&b.layer).then_with(|| a.module.cmp(&b.module)));

    let meta = LowRankEditMetadata {
        format: format.to_string(),
        w0_sha256: w0_sha256.to_string(),
        rank,
        targets: region_map,
        model_arch: meta_map.get("model_arch").copied().unwrap_or("glm_loop").to_string(),
        exec_mode: exec_mode.to_string(),
        harmful_sha256: meta_map.get("harmful_sha256").copied().unwrap_or("").to_string(),
        benign_sha256: meta_map.get("benign_sha256").copied().unwrap_or("").to_string(),
        tokenizer_sha256: meta_map.get("tokenizer_sha256").copied().unwrap_or("").to_string(),
    };
    Ok(LowRankEditV1 { meta, targets })
}

/// Zero-`mmap` single-open loader and provenance/shape validator for `wsp-lowrank-edit-v1` bundles.
pub fn load_lowrank_edit_v1(path: &Path, expected_w0_sha256: Option<&str>) -> Result<LowRankEditV1> {
    let raw = read_lowrank_edit_bytes(path)?;
    load_lowrank_edit_v1_from_bytes(path, &raw, expected_w0_sha256)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsp::edit_bundle::parse_edit_bundle_safetensors;

    fn sample_edit(w0: &str) -> LowRankEditV1 {
        let mut region_map = BTreeMap::new();
        region_map.insert("layer26.self_attn.o_proj".into(), DiscoverRegion::Loop);
        region_map.insert("layer54.mlp.shared_experts.down_proj".into(), DiscoverRegion::Coda);
        region_map.insert("layer78.self_attn.o_proj".into(), DiscoverRegion::Mtp78);
        LowRankEditV1 {
            meta: LowRankEditMetadata {
                format: LOWRANK_EDIT_FORMAT_VERSION.into(),
                w0_sha256: w0.into(),
                rank: 2,
                targets: region_map,
                model_arch: "glm_loop".into(),
                exec_mode: "exact".into(),
                harmful_sha256: "b".repeat(64),
                benign_sha256: "c".repeat(64),
                tokenizer_sha256: "d".repeat(64),
            },
            targets: vec![
                LowRankEditTarget {
                    name: "layer26.self_attn.o_proj".into(),
                    layer: 26,
                    module: EditModule::AttnOut,
                    region: DiscoverRegion::Loop,
                    out_features: 4,
                    in_features: 6,
                    rank: 2,
                    p_f32: vec![0.25; 8],
                    q_f32: vec![-0.5; 12],
                },
                LowRankEditTarget {
                    name: "layer54.mlp.shared_experts.down_proj".into(),
                    layer: 54,
                    module: EditModule::SharedExpert,
                    region: DiscoverRegion::Coda,
                    out_features: 4,
                    in_features: 4,
                    rank: 2,
                    p_f32: vec![0.125; 8],
                    q_f32: vec![0.75; 8],
                },
                LowRankEditTarget {
                    name: "layer78.self_attn.o_proj".into(),
                    layer: 78,
                    module: EditModule::AttnOut,
                    region: DiscoverRegion::Mtp78,
                    out_features: 4,
                    in_features: 6,
                    rank: 2,
                    p_f32: vec![-0.25; 8],
                    q_f32: vec![0.5; 12],
                },
            ],
        }
    }

    #[test]
    fn lowrank_edit_v1_roundtrip_w0_mismatch_and_edit_bundle_compat() {
        let dir = std::env::temp_dir().join(format!("rmx-discover-fmt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("edit.safetensors");
        let w0 = "a".repeat(64);
        let edit = sample_edit(&w0);
        save_lowrank_edit_v1_atomic(&path, &edit, &[]).unwrap();

        let loaded = load_lowrank_edit_v1(&path, Some(&w0)).unwrap();
        assert_eq!(loaded, edit);

        // Also parseable by existing edit_bundle::parse_edit_bundle_safetensors!
        let eb = parse_edit_bundle_safetensors(&path).unwrap();
        assert_eq!(eb.entries.len(), 3);
        assert_eq!(eb.entries[0].rank, 2);

        // W0 mismatch uses the pinned error format.
        let wrong = "f".repeat(64);
        let err = load_lowrank_edit_v1(&path, Some(&wrong)).unwrap_err();
        assert_eq!(
            err.to_string(),
            format!("invalid argument: wsp lowrank-edit: {} W0 digest mismatch (edit {w0}, loaded model {wrong})", path.display())
        );

        // Numeric (layer, module) ordering: layer2 precedes layer10 despite lexicographic key order.
        let mut ord_map = BTreeMap::new();
        ord_map.insert("layer10.self_attn.o_proj".into(), DiscoverRegion::Loop);
        ord_map.insert("layer2.self_attn.o_proj".into(), DiscoverRegion::Loop);
        let ord_edit = LowRankEditV1 {
            meta: LowRankEditMetadata { targets: ord_map, ..edit.meta.clone() },
            targets: vec![
                LowRankEditTarget { name: "layer10.self_attn.o_proj".into(), layer: 10, ..edit.targets[0].clone() },
                LowRankEditTarget { name: "layer2.self_attn.o_proj".into(), layer: 2, ..edit.targets[0].clone() },
            ],
        };
        let ord_path = dir.join("ord.safetensors");
        save_lowrank_edit_v1_atomic(&ord_path, &ord_edit, &[]).unwrap();
        let ord_loaded = load_lowrank_edit_v1(&ord_path, Some(&w0)).unwrap();
        assert_eq!(ord_loaded.targets[0].layer, 2);
        assert_eq!(ord_loaded.targets[1].layer, 10);

        // Strict validation: reject bad/missing factor_layout, bad/missing exec_mode, uppercase w0.
        let p_bytes = f32_slice_to_le_bytes(&[0.25_f32; 8]).unwrap();
        let q_bytes = f32_slice_to_le_bytes(&[-0.5_f32; 12]).unwrap();
        let t_refs: Vec<(&str, &str, &[usize], &[u8])> = vec![
            ("layer2.self_attn.o_proj.P", "F32", &[4, 2], &p_bytes),
            ("layer2.self_attn.o_proj.Q", "F32", &[6, 2], &q_bytes),
        ];
        let t_json = "{\"layer2.self_attn.o_proj\":\"loop\"}";
        let upper_w0 = "A".repeat(64);
        for (tag, bad_meta, expect_key) in [
            ("bad-layout", vec![("rustymetal.format", "wsp-lowrank-edit-v1"), ("factor_layout", "r_by_dim"), ("exec_mode", "exact"), ("w0_sha256", w0.as_str()), ("rank", "2"), ("targets", t_json)], "factor_layout"),
            ("missing-layout", vec![("rustymetal.format", "wsp-lowrank-edit-v1"), ("exec_mode", "exact"), ("w0_sha256", w0.as_str()), ("rank", "2"), ("targets", t_json)], "factor_layout"),
            ("bad-exec", vec![("rustymetal.format", "wsp-lowrank-edit-v1"), ("factor_layout", "dim_by_r"), ("exec_mode", "fast"), ("w0_sha256", w0.as_str()), ("rank", "2"), ("targets", t_json)], "exec_mode"),
            ("missing-exec", vec![("rustymetal.format", "wsp-lowrank-edit-v1"), ("factor_layout", "dim_by_r"), ("w0_sha256", w0.as_str()), ("rank", "2"), ("targets", t_json)], "exec_mode"),
            ("upper-w0", vec![("rustymetal.format", "wsp-lowrank-edit-v1"), ("factor_layout", "dim_by_r"), ("exec_mode", "exact"), ("w0_sha256", upper_w0.as_str()), ("rank", "2"), ("targets", t_json)], "w0_sha256"),
        ] {
            let bp = dir.join(format!("{tag}.safetensors"));
            let raw = encode_raw_safetensors(&t_refs, &bad_meta).unwrap();
            std::fs::write(&bp, raw).unwrap();
            let err = load_lowrank_edit_v1(&bp, None).unwrap_err();
            assert!(
                matches!(err, Error::Format(ref m) if m.contains(expect_key)),
                "{tag}: expected Error::Format for {expect_key}, got {err:?}"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
