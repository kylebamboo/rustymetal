use super::tests::tiny_test_model;
use crate::kvcache::KvCacheConfig;
use crate::steer::{PositionTarget, ResidualSteer};
use crate::{Array, Device, Error, Result};

#[test]
fn subspace_off_bypass_zero_ulp_solo_and_mixed_batch() -> Result<()> {
    use crate::steer::bank::{HookPoint, override_readout_rows, test_bank};

    for device in [Device::Cpu, Device::Gpu] {
        let mut model = tiny_test_model(device)?;
        model.exec_mode = crate::ExecMode::Exact;
        let prompt = [3, 7, 13];
        let cfg = KvCacheConfig {
            store_dtype: Some(crate::Dtype::F32),
            ..Default::default()
        };
        let mut basis = vec![0.0; model.config.hidden_size];
        basis[0] = 1.0;
        let basis = Array::from_slice(&basis, &[model.config.hidden_size, 1], device)?;
        for point in [HookPoint::ReadoutPreNorm, HookPoint::ReadoutPostNorm] {
            let bank = test_bank(model.config.hidden_size, device, point);
            let on = bank.select(&[(1, 1.0)])?;
            let off = bank.select(&[(1, -0.0)])?;
            let mut cold = model.new_cache_with(cfg)?;
            let unbanked = model.forward(&prompt, &mut cold, true)?.to_bits()?;
            let off_solo = {
                let _off = off.override_readout()?;
                model
                    .forward(&prompt, &mut model.new_cache_with(cfg)?, true)?
                    .to_bits()?
            };
            assert_eq!(off_solo, unbanked);
            let hidden = model.hidden_states(&prompt)?.try_slice(0, 2, 3)?;
            let expected = if point == HookPoint::ReadoutPreNorm {
                model.norm_hidden_for_logits(&crate::steer::project_out_subspace(
                    &hidden, &basis, 1.0,
                )?)?
            } else {
                crate::steer::project_out_subspace(
                    &model.norm_hidden_for_logits(&hidden)?,
                    &basis,
                    1.0,
                )?
            };
            let expected = model
                .try_head_linear()?
                .forward_with(&expected, model.effective_matmul())?
                .to_bits()?;
            assert_ne!(expected, unbanked);

            let mut cache0 = model.new_cache_with(cfg)?;
            let mut cache1 = model.new_cache_with(cfg)?;
            for cache in [&mut cache0, &mut cache1] {
                let logits = model.forward(&prompt[..2], cache, true)?;
                cache.eval_arrays(&[&logits])?;
            }
            let _batch = override_readout_rows(&[(1, off), (1, on)])?;
            let mixed = model.forward_batch_decode(&[13, 13], &mut [&mut cache0, &mut cache1])?;
            assert_eq!(mixed.try_slice(0, 0, 1)?.to_bits()?, unbanked);
            assert_eq!(mixed.try_slice(0, 1, 2)?.to_bits()?, expected);
        }
    }
    Ok(())
}

#[test]
fn subspace_chunked_all_logits_match_single_slot_schedule() -> Result<()> {
    use crate::steer::bank::{HookPoint, SubspaceOverlay, override_readout_rows, test_bank};

    let mut model = tiny_test_model(Device::Cpu)?;
    model.exec_mode = crate::ExecMode::Exact;
    let direction = Array::from_slice(&[0.25f32; 16], &[16], model.device)?;
    model.steer = Some(ResidualSteer::add_direction(
        0,
        PositionTarget::All,
        direction,
        0.5,
    )?);
    assert!(!model.supports_batch_decode());
    let cfg = KvCacheConfig {
        prefill_chunk: Some(1),
        store_dtype: Some(crate::Dtype::F32),
        ..Default::default()
    };
    let bank = test_bank(
        model.config.hidden_size,
        model.device,
        HookPoint::ReadoutPreNorm,
    );
    let on = bank.select(&[(1, 0.75)])?;
    let off = SubspaceOverlay::default();
    let prompt = [3, 7, 13];
    let off_prompt = [9, 11];
    let solo = |tokens: &[u32], overlay: &SubspaceOverlay, last_only| -> Result<Vec<u32>> {
        let _readout = overlay.override_readout()?;
        model
            .forward(tokens, &mut model.new_cache_with(cfg)?, last_only)?
            .to_bits()
    };
    let expected_on = solo(&prompt, &on, false)?;
    let expected_off = solo(&off_prompt, &off, false)?;
    assert_ne!(expected_on, solo(&prompt, &off, false)?);

    let mut single_cache = model.new_cache_with(cfg)?;
    {
        let _readout = override_readout_rows(&[(1, on.clone())])?;
        let mismatched = model.forward_batch_tokens(&[&prompt], &mut [&mut single_cache], false);
        assert!(
            matches!(mismatched, Err(Error::InvalidArgument(message)) if message == "subspace readout row index out of range")
        );
        assert!(single_cache.is_empty());
    }
    {
        let _readout = override_readout_rows(&[(prompt.len(), on.clone())])?;
        let one = model.forward_batch_tokens(&[&prompt], &mut [&mut single_cache], false)?;
        assert_eq!(one.to_bits()?, expected_on);
    }

    let mut on_cache = model.new_cache_with(cfg)?;
    let mut off_cache = model.new_cache_with(cfg)?;
    let expected_last = solo(&prompt, &on, true)?;
    let tokens: [&[u32]; 2] = [&prompt, &off_prompt];
    {
        let _readout =
            override_readout_rows(&[(prompt.len(), on.clone()), (off_prompt.len(), off.clone())])?;
        let mixed =
            model.forward_batch_tokens(&tokens, &mut [&mut on_cache, &mut off_cache], false)?;
        assert_eq!(
            mixed.to_bits()?,
            [expected_on, expected_off.clone()].concat()
        );
    }
    {
        let _readout = override_readout_rows(&[(1, on), (off_prompt.len(), off)])?;
        let mixed = model.forward_batch_tokens_selected(
            &tokens,
            &mut [
                &mut model.new_cache_with(cfg)?,
                &mut model.new_cache_with(cfg)?,
            ],
            false,
            &[false, true],
        )?;
        assert_eq!(mixed.to_bits()?, [expected_last, expected_off].concat());
    }
    Ok(())
}
