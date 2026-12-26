//! Single-model `serve` extent mounting, `PersistConfig.model_id` cache invalidation, and
//! `GET /props` serialization (`approved-spec.md` §5).

use crate::extent::{ExtentCliArgs, MountedExtentSummary, MountedExtents, mount_extents_onto_model};
use crate::nn::LlamaModel;
use crate::serve::ServeConfig;
use crate::serve::chat::json_quote;
use crate::Result;
use std::path::Path;

/// Fold `;extents=<sha256_16>` into `PersistConfig.model_id` whenever extents or staging are mounted,
/// isolating `DiskPromptCache` and slot save/restore automatically via `slot_store::model_fingerprint`.
pub fn fold_extent_identity(model_id: &mut String, summary: Option<&MountedExtentSummary>) {
    let Some(s) = summary else { return };
    if s.extents.is_empty() && !s.staging_mounted {
        return;
    }
    let tag = format!(";{}", s.fingerprint_tag);
    if !model_id.contains(&tag) {
        model_id.push_str(&tag);
    }
}

/// Format `,"extents":[...],"staging_mounted":<bool>` for `GET /props` when extents or staging
/// are mounted; empty string when nothing is mounted (preserving byte-exact `/props` otherwise).
pub fn format_props_extent_suffix(summary: Option<&MountedExtentSummary>) -> String {
    let Some(s) = summary else {
        return String::new();
    };
    if s.extents.is_empty() && !s.staging_mounted {
        return String::new();
    }
    let items: Vec<String> = s
        .extents
        .iter()
        .map(|e| {
            let layers = e
                .layers
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let experts = e
                .experts_per_layer
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{{\"id\":{},\"sha256\":{},\"layers\":[{layers}],\"experts_per_layer\":[{experts}],\"doc_count\":{}}}",
                json_quote(&e.id),
                json_quote(&e.sha256),
                e.doc_count
            )
        })
        .collect();
    format!(
        ",\"extents\":[{}],\"staging_mounted\":{}",
        items.join(","),
        s.staging_mounted
    )
}

/// Mount CLI extents onto `model` for single-model `serve`, emit warnings/infos to `stderr`,
/// and populate `cfg.mounted_extents`. Keep the returned [`MountedExtents`] alive for the
/// lifetime of the server so `--mount-staging` retains its `LOCK_SH` advisory lock.
pub fn attach_extents_to_serve(
    model: &mut LlamaModel,
    core_path: &Path,
    args: &ExtentCliArgs,
    cfg: &mut ServeConfig,
    core_fds: u64,
) -> Result<Option<MountedExtents>> {
    if args.is_empty() {
        return Ok(None);
    }
    let mounted = mount_extents_onto_model(model, core_path, args, core_fds, None)?;
    for w in &mounted.warnings {
        eprintln!("{w}");
    }
    for info in &mounted.infos {
        eprintln!("{info}");
    }
    if !mounted.summary.extents.is_empty() || mounted.summary.staging_mounted {
        cfg.mounted_extents = Some(mounted.summary.clone());
    }
    Ok(Some(mounted))
}
