//! Bounded edit input and physical layer validation for streamed loop tuning.

use super::discover_format::{DiscoverRegion, load_lowrank_edit_v1_from_bytes};
use super::discover_pass::build_layer_plan;
use super::edit_bundle::io::config_weight_block_size;
use super::edit_bundle::targets::candidate_weight_names;
use super::prelude::PreludeModelSpec;
use super::prelude_glm5::{GlmLoopPreludeCfg, validate_moe_layer_catalog};
use super::tune_loop::TuneLoopOpts;
use super::tune_loop_quant::Format;
use super::{EditBundle, EditBundleEntry, EditModule, LayerLoadPlan, ShardCatalog};
use crate::json::Json;
use crate::{Error, Result};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::Path;

const EDIT_LIMIT: u64 = 256 * 1024 * 1024;

pub(super) struct Target {
    pub(super) name: String,
    pub(super) format: Format,
    pub(super) region: DiscoverRegion,
    pub(super) active: bool,
}

impl Target {
    pub(super) fn gain(&self, [loop_scale, coda_scale, mtp_scale]: [f32; 3]) -> f32 {
        match self.region {
            DiscoverRegion::Loop => loop_scale,
            DiscoverRegion::Coda => coda_scale,
            DiscoverRegion::Mtp78 => mtp_scale,
        }
    }
}

fn read_bundle(path: &Path) -> Result<Vec<u8>> {
    let io = |e| Error::Io(format!("{}: {e}", path.display()));
    let mut file = crate::filemap::open_file_nonblocking(path).map_err(io)?;
    let md = file.metadata().map_err(io)?;
    if !md.is_file() {
        return Err(Error::InvalidArgument(format!(
            "wsp lowrank-edit: {} is not a regular file",
            path.display()
        )));
    }
    let over = || {
        Error::InvalidArgument(format!(
            "wsp tune-loop: {} exceeds byte budget {EDIT_LIMIT}",
            path.display()
        ))
    };
    if md.len() > EDIT_LIMIT {
        return Err(over());
    }
    let mut raw = Vec::new();
    raw.try_reserve_exact(md.len() as usize)
        .map_err(|e| Error::Io(format!("{}: {e}", path.display())))?;
    raw.resize(md.len() as usize, 0);
    file.read_exact(&mut raw).map_err(io)?;
    if file.read(&mut [0]).map_err(io)? != 0 {
        if md.len() == EDIT_LIMIT || file.metadata().map_err(io)?.len() > EDIT_LIMIT {
            return Err(over());
        }
        return Err(Error::Io(format!(
            "{}: edit bundle grew during read",
            path.display()
        )));
    }
    Ok(raw)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_edits(
    catalog: &ShardCatalog,
    prefix: &str,
    root: &Json,
    cfg: &GlmLoopPreludeCfg,
    spec: &PreludeModelSpec,
    mtp: bool,
    opts: &TuneLoopOpts,
    tokenizer: &str,
) -> Result<(Vec<Target>, EditBundle)> {
    let raw = read_bundle(&opts.edits_path)?;
    let edit = load_lowrank_edit_v1_from_bytes(&opts.edits_path, &raw, Some(&spec.w0_sha256))?;
    drop(raw);
    if edit.meta.model_arch != spec.model_arch {
        return Err(Error::InvalidArgument(
            "wsp lowrank-edit: model_arch mismatch".into(),
        ));
    }
    if edit.meta.tokenizer_sha256 != tokenizer {
        return Err(Error::InvalidArgument(
            "wsp tune-loop: tokenizer digest mismatch (--edits)".into(),
        ));
    }
    if edit.meta.rank > reference::mxfp8::MAX_FEEDBACK_RANK {
        return Err(Error::InvalidArgument(
            "wsp lowrank-edit: rank exceeds export feedback limit".into(),
        ));
    }
    let block = config_weight_block_size(root, &opts.model_dir.join("config.json"))?;
    let mut targets = Vec::with_capacity(edit.targets.len());
    let mut entries = Vec::with_capacity(edit.targets.len());
    let mut seen = BTreeSet::new();
    for t in edit.targets {
        let region = match t.layer {
            i if (cfg.loop_start..cfg.loop_end).contains(&i) => Some(DiscoverRegion::Loop),
            i if (cfg.loop_end..spec.num_layers).contains(&i) => Some(DiscoverRegion::Coda),
            i if i == spec.num_layers && mtp => Some(DiscoverRegion::Mtp78),
            _ => None,
        };
        if region != Some(t.region)
            || !matches!(t.module, EditModule::AttnOut | EditModule::SharedExpert)
        {
            return Err(Error::InvalidArgument(format!(
                "wsp lowrank-edit: illegal target or region for {:?}",
                t.name
            )));
        }
        let name = format!("{prefix}layers.{}.{}.weight", t.layer, t.module.hf_name());
        let bad = || {
            Error::InvalidArgument(format!(
                "wsp lowrank-edit: missing, aliased or incompatible target {name:?}"
            ))
        };
        let tensor = catalog.get(&name).ok_or_else(bad)?;
        if !seen.insert((t.layer, t.module))
            || candidate_weight_names(t.layer, t.module)
                .iter()
                .filter(|n| catalog.contains(n))
                .count()
                != 1
            || tensor.info.shape != [t.out_features, t.in_features]
            || (t.module == EditModule::SharedExpert
                && !(cfg.n_experts > 0
                    && (t.layer == spec.num_layers || t.layer >= cfg.first_dense)
                    && catalog.contains(&format!("{prefix}layers.{}.mlp.gate.weight", t.layer))))
        {
            return Err(bad());
        }
        match t.module {
            EditModule::AttnOut => {
                if t.out_features != cfg.hidden
                    || Some(t.in_features) != cfg.mla.num_heads.checked_mul(cfg.mla.v_head_dim)
                {
                    return Err(bad());
                }
            }
            EditModule::SharedExpert => {
                let base = format!("{prefix}layers.{}.mlp.shared_experts", t.layer);
                if t.out_features != cfg.hidden
                    || !["gate_proj", "up_proj"].iter().all(|proj| {
                        catalog
                            .get(&format!("{base}.{proj}.weight"))
                            .is_some_and(|w| w.info.shape == [t.in_features, cfg.hidden])
                    })
                {
                    return Err(bad());
                }
            }
            _ => return Err(bad()),
        }
        let format = Format::validate(catalog, &name, [t.out_features, t.in_features], block)?;
        let active = t.p_f32.iter().any(|&p| p != 0.0) && t.q_f32.iter().any(|&q| q != 0.0);
        targets.push(Target {
            name,
            format,
            region: t.region,
            active,
        });
        entries.push(EditBundleEntry {
            layer: t.layer,
            module: t.module,
            out_features: t.out_features,
            in_features: t.in_features,
            rank: t.rank,
            p_f64: t.p_f32.into_iter().map(f64::from).collect(),
            q_f64: t.q_f32.into_iter().map(f64::from).collect(),
        });
    }
    let bundle = EditBundle {
        entries,
        metadata: vec![("w0_sha256".into(), spec.w0_sha256.clone())],
    };
    Ok((targets, bundle))
}

pub(super) fn plan(
    catalog: &ShardCatalog,
    cfg: &GlmLoopPreludeCfg,
    prefix: &str,
    layer: usize,
    is_mtp: bool,
) -> Result<LayerLoadPlan> {
    let (names, plan) = build_layer_plan(catalog, prefix, layer)?;
    let lp = format!("{prefix}layers.{layer}.");
    if cfg.n_experts > 0
        && if is_mtp {
            catalog.contains(&format!("{lp}mlp.gate.weight"))
        } else {
            layer >= cfg.first_dense
        }
    {
        validate_moe_layer_catalog(catalog, &lp, &names, cfg.n_experts, cfg.hidden)?;
    }
    Ok(plan)
}

pub(super) fn validate_mtp(
    catalog: &ShardCatalog,
    cfg: &GlmLoopPreludeCfg,
    prefix: &str,
) -> Result<()> {
    let d = cfg.hidden;
    let twice = d
        .checked_mul(2)
        .ok_or_else(|| Error::Format("wsp tune-loop: MTP hidden size overflow".into()))?;
    for (suffix, dims) in [
        ("enorm.weight", vec![d]),
        ("hnorm.weight", vec![d]),
        ("eh_proj.weight", vec![d, twice]),
        ("input_layernorm.weight", vec![d]),
        ("post_attention_layernorm.weight", vec![d]),
    ] {
        let name = format!("{prefix}.{suffix}");
        if !catalog
            .get(&name)
            .is_some_and(|w| w.info.shape == dims && w.info.rustymetal_dtype().is_some())
        {
            return Err(Error::Format(format!(
                "wsp tune-loop: missing or incompatible MTP tensor {name:?}"
            )));
        }
    }
    let mut required = vec![
        "self_attn.o_proj.weight",
        "self_attn.kv_a_proj_with_mqa.weight",
        "self_attn.kv_a_layernorm.weight",
        "self_attn.kv_b_proj.weight",
    ];
    if cfg.mla.q_lora_rank.is_some() {
        required.extend([
            "self_attn.q_a_proj.weight",
            "self_attn.q_a_layernorm.weight",
            "self_attn.q_b_proj.weight",
        ]);
    } else {
        required.push("self_attn.q_proj.weight");
    }
    if !catalog.contains(&format!("{prefix}.mlp.gate.weight")) {
        required.extend([
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ]);
    }
    for suffix in required {
        let name = format!("{prefix}.{suffix}");
        if !catalog.contains(&name) {
            return Err(Error::Format(format!(
                "wsp tune-loop: missing MTP tensor {name:?}"
            )));
        }
    }
    Ok(())
}
