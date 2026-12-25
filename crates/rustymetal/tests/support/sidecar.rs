use rustymetal::gguf::Gguf;
use rustymetal::hf_to_gguf::{OutputQuant, save_draft_head};
use rustymetal::mtp::sidecar::SidecarDraftHead;
use rustymetal::mtp::sidecar::train::TrainOptions;
use rustymetal::nn::LlamaModel;
use rustymetal::random::{Key, SamplerChainParams, SamplerState};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, ExecMode, Result};
use std::path::Path;

pub fn train_and_verify(path: &Path, out: &Path, quant: OutputQuant, prompt: &[u32]) -> Result<()> {
    let gg = Gguf::open(path, Device::Cpu)?;
    let tok = Tokenizer::from_gguf(&gg)?;
    let mut target = gg.load_model()?;
    target.exec_mode = ExecMode::Exact;
    let checkpoint = rustymetal::lora::train_draft_head(
        &target,
        rustymetal::mtp::pruned_head_tokenizer_sha256(&tok),
        &[prompt.to_vec()],
        TrainOptions {
            steps: 2,
            top_k: 8,
            shortlist_k: 8,
            ..Default::default()
        },
    )?;
    save_draft_head(out, &checkpoint, quant)?;
    let head = SidecarDraftHead::load(out, &target, &tok, None, None)?;
    verify(&head, &target, prompt)
}

pub fn verify(head: &SidecarDraftHead, target: &LlamaModel, prompt: &[u32]) -> Result<()> {
    let params = SamplerChainParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut sampler = SamplerState::new(&params, Default::default(), prompt);
    let mut plain = target.new_cache();
    let expected = target.generate_with_sampler_in(
        &mut plain,
        prompt,
        12,
        &[],
        &params,
        &mut sampler,
        Key::new(42),
        |_| {},
    )?;
    let mut sampler = SamplerState::new(&params, Default::default(), prompt);
    let mut cache = target.new_cache();
    let (actual, _, drafted) = rustymetal::mtp::sidecar::generate(
        head,
        target,
        &mut cache,
        prompt,
        12,
        &[],
        &params,
        &mut sampler,
        42,
        4,
        0.0,
        0.0,
        131072,
        |_| {},
    )?;
    assert!(drafted > 0);
    assert_eq!(actual, expected);
    Ok(())
}
