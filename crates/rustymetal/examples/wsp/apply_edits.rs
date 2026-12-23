//! Deterministic `rustymetal wsp apply-edits` subcommand: replays ordered `ops[]` from a
//! `schema_version: 2` `edits.json` onto a freshly loaded safetensors checkpoint or mixed-float
//! `.gguf` file via [`WeightEditSession`] (exact `f32::from_bits` operands) and exports either a
//! standalone patched safetensors checkpoint (`save_patched_safetensors`) or an APFS CoW
//! float-patched `.gguf` (`save_patched_gguf_cow`).

use super::ApplyEditsArgs;
use super::common::{is_gguf_path, load_wsp_model};
use rustymetal::finetune::export::check_patched_export_dirs;
use rustymetal::finetune::{PatchOpts, save_patched_safetensors_with_metadata};
use rustymetal::wsp::report::{
    collect_patched_tensors, parse_edits_json_v2, replay_edits_json,
};
use rustymetal::wsp::save_patched_gguf_cow;
use rustymetal::{Error, Result};

pub fn run(args: &ApplyEditsArgs) -> Result<()> {
    if args.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    // Validate `edits.json` schema v2 and `ops[]` syntax before touching large model shards.
    let edits_text = std::fs::read_to_string(&args.edits)
        .map_err(|e| Error::Io(format!("{}: {e}", args.edits.display())))?;
    let _ = parse_edits_json_v2(&edits_text)?;

    if is_gguf_path(&args.model) {
        let (mut model, _) = load_wsp_model(&args.model, args.device, false)?;
        let session = replay_edits_json(&mut model, None, &edits_text)?;
        if args.low_mem {
            rustymetal::alloc::clear_cache();
        }
        let _ = save_patched_gguf_cow(&args.model, &args.out, &model, &session)?;
        println!("{}", args.out.display());
        return Ok(());
    }

    if !args.model.is_dir() {
        return Err(Error::InvalidArgument(format!(
            "{} is not a model directory",
            args.model.display()
        )));
    }
    let _ = check_patched_export_dirs(&args.model, &args.out)?;
    let (mut model, _) = load_wsp_model(&args.model, args.device, false)?;
    let session = replay_edits_json(&mut model, Some(&args.model), &edits_text)?;
    if args.low_mem {
        rustymetal::alloc::clear_cache();
    }
    let patches = collect_patched_tensors(&model, &args.model, &session)?;
    let digest_hex = rustymetal::sha256::format_hex(&session.ops_digest());
    let extra: Vec<(&str, &str)> = if session.edit_count() > 0 {
        vec![(rustymetal::wsp::WSP_EXPORT_METADATA_KEY, digest_hex.as_str())]
    } else {
        Vec::new()
    };
    save_patched_safetensors_with_metadata(
        &args.model,
        &args.out,
        &patches,
        &PatchOpts { copy_shards: args.copy_shards },
        &extra,
    )?;
    println!("{}", args.out.display());
    Ok(())
}
