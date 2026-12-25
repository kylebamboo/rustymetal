use super::{SynthGemma4Opts, TmpPath, write_synth_gemma4_gguf};
use rustymetal::Device;

#[path = "../support/sidecar.rs"]
mod sidecar;

#[test]
fn sidecar_gemma4_softcap_q8_export_reload_and_greedy_parity() -> rustymetal::Result<()> {
    let tmp = TmpPath::dir("rustymetal_gemma4", "sidecar");
    let path = tmp.join("gemma4.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    sidecar::train_and_verify(
        &path,
        &tmp.join("draft"),
        rustymetal::hf_to_gguf::OutputQuant::Q8,
        &[2, 5, 3, 6, 4, 8],
    )
}

#[test]
fn sidecar_artifact_refuses_each_incompatible_target_field() -> rustymetal::Result<()> {
    use rustymetal::gguf::Gguf;
    use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
    use rustymetal::mtp::sidecar::{SidecarDraftHead, train::TrainOptions};
    use rustymetal::nn::draft_checkpoint::DraftField;
    use rustymetal::tokenizer::Tokenizer;
    let tmp = TmpPath::dir("rustymetal_gemma4", "sidecar-metadata");
    let path = tmp.join("gemma4.gguf");
    write_synth_gemma4_gguf(&path, &SynthGemma4Opts::default());
    let gg = Gguf::open(&path, Device::Cpu)?;
    let model = gg.load_model()?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let mut checkpoint = rustymetal::lora::train_draft_head(
        &model,
        rustymetal::mtp::pruned_head_tokenizer_sha256(&tok),
        &[vec![2, 5, 3, 6]],
        TrainOptions {
            steps: 1,
            top_k: 2,
            shortlist_k: 8,
            ..Default::default()
        },
    )?;
    for (key, wrong) in [
        ("target_arch", DraftField::Text("different_arch".into())),
        (
            "target_hidden_size",
            DraftField::Size(model.config.hidden_size + 1),
        ),
        (
            "vocab_size_unpadded",
            DraftField::Size(model.config.vocab_size + 1),
        ),
        ("tokenizer_sha256", DraftField::Text("0".repeat(64))),
    ] {
        let field = checkpoint
            .fields
            .iter()
            .position(|(name, _)| *name == key)
            .unwrap();
        let original = std::mem::replace(&mut checkpoint.fields[field].1, wrong);
        let artifact = tmp.join(key);
        save_draft_head(&artifact, &checkpoint, OutputQuant::Bf16)?;
        checkpoint.fields[field].1 = original;
        match SidecarDraftHead::load(&artifact, &model, &tok, None, None) {
            Ok(_) => panic!("{key} mismatch was accepted"),
            Err(e) => assert_eq!(
                e,
                rustymetal::Error::InvalidArgument(format!("draft head: {key} mismatch"))
            ),
        }
    }
    assert!(!SidecarDraftHead::recognizes(&path)?);
    Ok(())
}
