//! The standalone Qwen4 generator should honor the requested MTP backoff threshold.

use super::model_file;
use rustymetal::gguf::Gguf;
use rustymetal::mtp::MTP_REPROBE_INTERVAL;
use rustymetal::qwen4::Qwen4MtpState;
use rustymetal::random::{DryBreakers, Key, SamplerChainParams, SamplerState};
use rustymetal::{Device, Error};

#[test]
fn qwen4_generation_backs_off_at_the_requested_acceptance_threshold() -> rustymetal::Result<()> {
    let path = model_file();
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let head = model.mtp_head().expect("fixture must load its MTP head");
    let prompt = [97, 98, 99, 100];
    let params = SamplerChainParams::default();
    let run = |threshold| {
        let mut cache = model.new_cache();
        let mut state = head.new_state(*cache.config())?;
        let mut sampler = SamplerState::new(&params, DryBreakers::default(), &prompt);
        head.generate_with_sampler_min_accept_in(
            &model,
            &mut cache,
            &mut state,
            &prompt,
            44,
            &[],
            &params,
            &mut sampler,
            Key::new(17),
            1,
            threshold,
            &mut |_| {},
        )
    };
    let (low_tokens, accepted, low_proposed) = run(0.0)?;
    let (high_tokens, _, high_proposed) = run(1.0)?;
    assert_eq!(low_tokens.len(), 44);
    assert_eq!(
        high_tokens, low_tokens,
        "draft policy must preserve target tokens"
    );
    assert!(
        low_proposed > 16 && accepted < 16,
        "fixture must draft past warmup with a rejection in the first 16 verifies: {accepted}/{low_proposed}",
    );
    assert!(
        high_proposed < low_proposed,
        "acceptance threshold 1.0 should back off after warmup: proposed {high_proposed} vs {low_proposed} at 0.0",
    );
    Ok(())
}

#[test]
fn qwen4_head_rejects_invalid_acceptance_thresholds_before_early_returns() -> rustymetal::Result<()>
{
    let path = model_file();
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let head = model.qwen4.as_ref().unwrap().mtp.as_ref().unwrap();
    let prompt = [97, 98, 99, 100];
    let params = SamplerChainParams::default();
    let mut cache = model.new_cache();
    let mut state = Qwen4MtpState::new(*cache.config());
    let mut sampler = SamplerState::new(&params, DryBreakers::default(), &prompt);
    for threshold in [-0.1, 1.1, f32::NAN] {
        for (max_new, draft_k) in [(0, 1), (4, 0)] {
            let result = head.generate_with_sampler_min_accept_in(
                &model,
                &mut cache,
                &mut state,
                &prompt,
                max_new,
                &[],
                &params,
                &mut sampler,
                Key::new(17),
                draft_k,
                threshold,
                |_| panic!("invalid threshold must not emit tokens"),
            );
            assert!(
                matches!(
                    result,
                    Err(Error::InvalidArgument(ref message))
                        if message == "--mtp-min-accept must be in [0, 1]"
                ),
                "unexpected result for threshold {threshold:?}: {result:?}"
            );
            assert!(cache.is_empty() && state.is_empty());
        }
    }
    Ok(())
}

#[test]
fn qwen4_generation_reprobes_periodically_and_matches_plain_decode() -> rustymetal::Result<()> {
    let path = model_file();
    let model = Gguf::open(&path, Device::Cpu)?.load_model()?;
    let head = model.qwen4.as_ref().unwrap().mtp.as_ref().unwrap();
    let prompt = [97, 98, 99, 100];
    let params = SamplerChainParams::default();
    let key = Key::new(17);
    let run = |max_new, threshold| {
        let mut cache = model.new_cache();
        let mut state = Qwen4MtpState::new(*cache.config());
        let mut sampler = SamplerState::new(&params, DryBreakers::default(), &prompt);
        head.generate_with_sampler_min_accept_in(
            &model,
            &mut cache,
            &mut state,
            &prompt,
            max_new,
            &[],
            &params,
            &mut sampler,
            key,
            1,
            threshold,
            |_| {},
        )
    };
    // The 44-token run covers warmup and ends before the first one-token reprobe.
    // Each additional interval must allow exactly one new proposal.
    let first = 44;
    let second = first + MTP_REPROBE_INTERVAL;
    let third = second + MTP_REPROBE_INTERVAL;
    let (_, _, warmup_proposed) = run(first, 1.0)?;
    let (_, _, one_reprobe_proposed) = run(second, 1.0)?;
    let (high_tokens, _, two_reprobes_proposed) = run(third, 1.0)?;
    assert_eq!(warmup_proposed, 16);
    assert_eq!(one_reprobe_proposed, warmup_proposed + 1);
    assert_eq!(two_reprobes_proposed, one_reprobe_proposed + 1);
    let (low_tokens, _, _) = run(third, 0.0)?;
    let plain = model.generate_with_sampler_in(
        &mut model.new_cache(),
        &prompt,
        third,
        &[],
        &params,
        &mut SamplerState::new(&params, DryBreakers::default(), &prompt),
        key,
        |_| {},
    )?;
    assert_eq!(plain.len(), third);
    assert_eq!(high_tokens, plain);
    assert_eq!(low_tokens, plain);
    Ok(())
}
