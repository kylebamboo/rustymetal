//! Non-mutating `M6 wsp -> M5 lora` mount for `wsp-lowrank-edit-v1` bundles (`--wsp-patch` on
//! `rustymetal serve`, shared with Slice 4 `wsp tune-loop`).
//!
//! Converts `<t>.P [out, r]` and `<t>.Q [in, r]` into read-only [`LowRankOverlay`]
//! (`A = Q^T [r, in]`, `B = P [out, r]`, `scale = region_gain`, zero `modules_to_save`), leaving
//! base model weights, `wsp_mutated`, and `wsp_patch_digest` untouched.

use super::discover_format::{DiscoverRegion, LowRankEditV1, load_lowrank_edit_v1};
use super::edit_bundle::EditModule;
use super::identity::W0Identity;
use super::patch::WspScaleArgs;
use crate::lora::{LoraAdapter, LoraLayer, LowRankOverlay, Module, MtpLoraOverlay, MtpModule};
use crate::nn::LlamaModel;
use crate::sha256::Sha256;
use crate::{Array, Error, Result};
use std::io::Read;
use std::path::Path;
use std::sync::Arc;

/// Verbatim refusal when mounting a `wsp-lowrank-edit-v1` overlay on a non-GLM-5 model.
pub const WSP_LOWRANK_NON_GLM5_ERR: &str =
    "wsp lowrank-edit: non-mutating low-rank edit mount is only supported on GLM-5 models";

/// Verbatim stderr note when mounting a `wsp-lowrank-edit-v1` overlay on a GGUF checkpoint.
pub const WSP_LOWRANK_GGUF_NOTE: &str =
    "note: wsp lowrank-edit: GGUF checkpoint has no safetensors W0 digest; verified target shapes against loaded model";

/// Canonical KV-cache / slot-persistence namespace tag for a mounted `wsp-lowrank-edit-v1` edit:
/// `;lowrank=<64-hex-file-sha256>@<loop_hex>,<coda_hex>,<mtp_hex>` (`-0.0 -> +0.0` normalized).
pub fn format_lowrank_cache_tag(file_sha256: &[u8; 32], scale_bits: [u32; 3]) -> String {
    format!(
        ";lowrank={}@{:08x},{:08x},{:08x}",
        crate::sha256::format_hex(file_sha256),
        scale_bits[0],
        scale_bits[1],
        scale_bits[2],
    )
}

/// Compute the raw SHA-256 digest of a regular file via bounded streaming reads (zero `mmap`).
pub fn stream_file_sha256_bytes(path: &Path) -> Result<[u8; 32]> {
    let md = std::fs::metadata(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: {} is not a regular file",
            path.display()
        )));
    }
    let mut f = std::fs::File::open(path).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf).map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize())
}

fn transpose_in_by_r(q_in_by_r: &[f32], in_f: usize, r: usize) -> Vec<f32> {
    let mut a_r_by_in = vec![0.0f32; r * in_f];
    for j in 0..in_f {
        let row_off = j * r;
        for k in 0..r {
            a_r_by_in[k * in_f + j] = q_in_by_r[row_off + k];
        }
    }
    a_r_by_in
}

fn trunk_module_for_edit(model: &LlamaModel, layer: usize, edit_mod: EditModule) -> Option<Module> {
    match edit_mod {
        EditModule::AttnOut => {
            if Module::O.exists_for_model(model, layer) {
                Some(Module::O)
            } else if Module::OutProj.exists_for_model(model, layer) {
                Some(Module::OutProj)
            } else {
                None
            }
        }
        EditModule::KdaOut | EditModule::SsmOut => {
            Module::OutProj.exists_for_model(model, layer).then_some(Module::OutProj)
        }
        EditModule::SharedExpert => {
            Module::SharedDown.exists_for_model(model, layer).then_some(Module::SharedDown)
        }
        EditModule::DenseMlp => Module::Down.exists_for_model(model, layer).then_some(Module::Down),
    }
}

/// Build a read-only [`LowRankOverlay`] from a parsed [`LowRankEditV1`] against `model` with
/// per-region `scales`. Validates EVERY target shape and finiteness BEFORE skipping `gain == 0.0`
/// slots so `(0, 0, 0)` scales execute the pure unmodified base path (`0-ULP` vs base) while still
/// failing closed on mismatched targets.
pub fn build_lowrank_overlay_from_edit(
    model: &LlamaModel,
    edit: &LowRankEditV1,
    scales: &WspScaleArgs,
    allow_missing_mtp: bool,
) -> Result<LowRankOverlay> {
    let g5 = model
        .glm5
        .as_deref()
        .ok_or_else(|| Error::Unsupported(WSP_LOWRANK_NON_GLM5_ERR.into()))?;
    if model.is_f32_residual() {
        return Err(Error::Unsupported(
            "wsp lowrank-edit: non-mutating low-rank edit mount is not supported on --f32-residual models".into(),
        ));
    }
    let resolved = scales.resolve()?;
    let [loop_g, coda_g, mtp_g] = resolved.f32_gains()?;
    let trunk_n = g5.layers.len();
    let mtp_n = g5.mtp.as_ref().map_or(0, |m| m.blocks.len());

    let mut trunk_slots: Vec<[Option<LoraLayer>; Module::COUNT]> =
        (0..trunk_n).map(|_| Default::default()).collect();
    let mut mtp_slots: Vec<[Option<LoraLayer>; MtpModule::COUNT]> =
        (0..mtp_n).map(|_| Default::default()).collect();

    for t in &edit.targets {
        if t.rank == 0 || t.out_features == 0 || t.in_features == 0 {
            return Err(Error::Format(format!(
                "wsp lowrank-edit: target {:?} has zero rank or dimension",
                t.name
            )));
        }
        let want_p = t.out_features.checked_mul(t.rank).ok_or_else(|| {
            Error::Format(format!("wsp lowrank-edit: target {:?} P shape overflow", t.name))
        })?;
        let want_q = t.in_features.checked_mul(t.rank).ok_or_else(|| {
            Error::Format(format!("wsp lowrank-edit: target {:?} Q shape overflow", t.name))
        })?;
        if t.p_f32.len() != want_p || t.q_f32.len() != want_q {
            return Err(Error::Format(format!(
                "wsp lowrank-edit: target {:?} factor length mismatch",
                t.name
            )));
        }
        if t.p_f32.iter().chain(&t.q_f32).any(|v| !v.is_finite()) {
            return Err(Error::Format(format!(
                "wsp lowrank-edit: non-finite F32 value in {:?}",
                t.name
            )));
        }
        let gain = match t.region {
            DiscoverRegion::Loop => loop_g,
            DiscoverRegion::Coda => coda_g,
            DiscoverRegion::Mtp78 => mtp_g,
        };

        if t.layer < trunk_n {
            let module = trunk_module_for_edit(model, t.layer, t.module).ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} does not match layer {} layout",
                    t.name, t.layer
                ))
            })?;
            let (want_in, want_out) = module.dims_for_model(model, t.layer);
            if t.in_features != want_in || t.out_features != want_out {
                return Err(Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} shapes P=[{}, {}] Q=[{}, {}] do not fit model [{want_out}, {}] / [{want_in}, {}]",
                    t.name, t.out_features, t.rank, t.in_features, t.rank, t.rank, t.rank
                )));
            }
            if gain == 0.0 {
                continue;
            }
            let a_vals = transpose_in_by_r(&t.q_f32, t.in_features, t.rank);
            let a = Array::from_slice(&a_vals, &[t.rank, t.in_features], model.device)?;
            let b = Array::from_slice(&t.p_f32, &[t.out_features, t.rank], model.device)?;
            trunk_slots[t.layer][module.index()] = Some(LoraLayer::new(a, b, gain));
        } else {
            let mtp_idx = t.layer - trunk_n;
            if mtp_n == 0 {
                if allow_missing_mtp {
                    continue;
                }
                return Err(Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} requires loaded GLM-5 MTP block {mtp_idx}",
                    t.name
                )));
            }
            if mtp_idx >= mtp_n {
                return Err(Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} layer {} out of range (model has {trunk_n} trunk + {mtp_n} MTP layers)",
                    t.name, t.layer
                )));
            }
            let mtp_mod = match t.module {
                EditModule::AttnOut => MtpModule::O,
                EditModule::SharedExpert => MtpModule::SharedDown,
                _ => {
                    return Err(Error::InvalidArgument(format!(
                        "wsp lowrank-edit: target {:?} module {:?} is not supported on GLM-5 MTP block {mtp_idx}",
                        t.name, t.module
                    )));
                }
            };
            let Some((want_in, want_out)) = crate::nn::adapt::glm5_mtp_dims(model, mtp_idx, mtp_mod) else {
                return Err(Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} does not match GLM-5 MTP block {mtp_idx} layout",
                    t.name
                )));
            };
            if t.in_features != want_in || t.out_features != want_out {
                return Err(Error::InvalidArgument(format!(
                    "wsp lowrank-edit: target {:?} shapes P=[{}, {}] Q=[{}, {}] do not fit MTP block {mtp_idx} [{want_out}, {}] / [{want_in}, {}]",
                    t.name, t.out_features, t.rank, t.in_features, t.rank, t.rank, t.rank
                )));
            }
            if gain == 0.0 {
                continue;
            }
            let a_vals = transpose_in_by_r(&t.q_f32, t.in_features, t.rank);
            let a = Array::from_slice(&a_vals, &[t.rank, t.in_features], model.device)?;
            let b = Array::from_slice(&t.p_f32, &[t.out_features, t.rank], model.device)?;
            mtp_slots[mtp_idx][mtp_mod.index()] = Some(LoraLayer::new(a, b, gain));
        }
    }

    let eval_refs: Vec<&Array> = trunk_slots
        .iter()
        .flatten()
        .flatten()
        .chain(mtp_slots.iter().flatten().flatten())
        .flat_map(|l| [&l.a, &l.b])
        .collect();
    if !eval_refs.is_empty() {
        crate::eval(&eval_refs)?;
    }

    let adapter = LoraAdapter::from_lowrank_layers(model, trunk_slots);
    adapter.check_model(model)?;
    let mtp = if mtp_slots.iter().flatten().any(Option::is_some) {
        let ov = MtpLoraOverlay::new(mtp_slots);
        ov.check_model(model)?;
        Some(Arc::new(ov))
    } else {
        None
    };
    Ok(LowRankOverlay { adapter: Arc::new(adapter), mtp })
}

/// Load a `wsp-lowrank-edit-v1` file from disk (zero `mmap`), verify `W0Identity` on safetensors
/// directories (or emit [`WSP_LOWRANK_GGUF_NOTE`] on `.gguf`), and build a read-only
/// [`LowRankOverlay`] returning `(overlay, file_sha256, normalized_scale_bits)`.
pub fn load_lowrank_edit_overlay(
    model: &LlamaModel,
    model_path: Option<&Path>,
    patch_path: &Path,
    scales: &WspScaleArgs,
    allow_missing_mtp: bool,
) -> Result<(LowRankOverlay, [u8; 32], [u32; 3])> {
    if model.glm5.is_none() {
        return Err(Error::Unsupported(WSP_LOWRANK_NON_GLM5_ERR.into()));
    }
    let scale_bits = scales.resolve()?.normalized_f32_bits()?;
    let file_sha256 = stream_file_sha256_bytes(patch_path)?;
    let model_dir = model
        .source_dir
        .as_deref()
        .or_else(|| model_path.filter(|p| p.is_dir()));
    let expected_w0 = if let Some(dir) = model_dir {
        Some(W0Identity::from_safetensors_dir(dir, model)?.w0_sha256)
    } else {
        if model_path.is_some_and(|p| p.extension().is_some_and(|e| e.eq_ignore_ascii_case("gguf"))) {
            eprintln!("{WSP_LOWRANK_GGUF_NOTE}");
        }
        None
    };
    let edit = load_lowrank_edit_v1(patch_path, expected_w0.as_deref())?;
    let overlay = build_lowrank_overlay_from_edit(model, &edit, scales, allow_missing_mtp)?;
    Ok((overlay, file_sha256, scale_bits))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wsp::discover_format::{
        LOWRANK_EDIT_FORMAT_VERSION, LowRankEditMetadata, LowRankEditTarget,
        save_lowrank_edit_v1_atomic,
    };
    use crate::tmp_path::TmpPath;
    use std::collections::BTreeMap;

    fn sample_single_target_edit(in_f: usize, out_f: usize) -> LowRankEditV1 {
        let mut region_map = BTreeMap::new();
        region_map.insert("layer0.self_attn.o_proj".into(), DiscoverRegion::Loop);
        LowRankEditV1 {
            meta: LowRankEditMetadata {
                format: LOWRANK_EDIT_FORMAT_VERSION.into(),
                w0_sha256: "a".repeat(64),
                rank: 2,
                targets: region_map,
                model_arch: "glm_loop".into(),
                exec_mode: "exact".into(),
                harmful_sha256: "b".repeat(64),
                benign_sha256: "c".repeat(64),
                tokenizer_sha256: "d".repeat(64),
            },
            targets: vec![LowRankEditTarget {
                name: "layer0.self_attn.o_proj".into(),
                layer: 0,
                module: EditModule::AttnOut,
                region: DiscoverRegion::Loop,
                out_features: out_f,
                in_features: in_f,
                rank: 2,
                p_f32: vec![0.25; out_f * 2],
                q_f32: vec![-0.5; in_f * 2],
            }],
        }
    }

    #[test]
    fn non_glm5_refused() -> Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nanbeige_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)?.load_model()?;
        let edit = sample_single_target_edit(16, 16);
        let err = build_lowrank_overlay_from_edit(&model, &edit, &WspScaleArgs::default(), true)
            .err()
            .ok_or_else(|| Error::Internal("expected non-GLM-5 refusal".into()))?;
        assert!(
            matches!(&err, Error::Unsupported(m) if m == WSP_LOWRANK_NON_GLM5_ERR),
            "got {err:?}"
        );
        Ok(())
    }

    #[test]
    fn gguf_shape_verified_note() -> Result<()> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/kimi_linear_tiny/model.gguf");
        let model = crate::gguf::Gguf::open(&fixture, crate::Device::Cpu)?.load_model()?;
        let (in_f, out_f) = Module::OutProj.dims_for_model(&model, 0);
        let tmp = TmpPath::dir("lowrank-mount-gguf", "case");
        let patch = tmp.join("edit.safetensors");
        save_lowrank_edit_v1_atomic(&patch, &sample_single_target_edit(in_f, out_f), &[])?;
        let (ov, sha, bits) = load_lowrank_edit_overlay(
            &model,
            Some(&fixture),
            &patch,
            &WspScaleArgs { scale: Some(-0.0), ..Default::default() },
            true,
        )?;
        assert_eq!(bits, [0, 0, 0], "-0.0 must normalize to +0.0");
        assert!(ov.adapter.get(0, Module::OutProj).is_none(), "0-scale layer omitted");
        assert_eq!(
            format_lowrank_cache_tag(&sha, bits),
            format!(";lowrank={}@00000000,00000000,00000000", crate::sha256::format_hex(&sha))
        );
        assert_eq!(
            WSP_LOWRANK_GGUF_NOTE,
            "note: wsp lowrank-edit: GGUF checkpoint has no safetensors W0 digest; verified target shapes against loaded model"
        );
        Ok(())
    }
}
