use super::{tests::tiny_test_model, *};
use crate::Device;

#[cfg(target_os = "macos")]
#[test]
fn mixed_lora_bank_contiguous_and_paged_match_partitioned() -> Result<()> {
    use crate::kvcache::PagedKvPool;
    use crate::lora::{LoraAdapter, LoraBankStep, LoraLayer, LoraMoeBank, Module, override_adapter, override_lora_bank};
    use crate::{Dtype, ExecMode};
    use kernels::step_control::{MODALITY_ALL, StepControlBlock};
    use std::sync::Arc;

    let mut model = tiny_test_model(Device::Gpu)?;
    model.exec_mode = ExecMode::Fast;
    let make_adapter = |rank: usize, gain: f32| -> Result<Arc<LoraAdapter>> {
        let a = Array::from_slice(&vec![0.06371; rank * 16], &[rank, 16], Device::Gpu)?;
        let b = Array::from_slice(&vec![gain; rank * 16], &[16, rank], Device::Gpu)?;
        let mut layer = core::array::from_fn(|_| None);
        layer[Module::V.index()] = Some(LoraLayer::new(a.clone(), b.clone(), 0.375));
        layer[Module::Down.index()] = Some(LoraLayer::new(
            Array::try_concatenate(&[&a, &a], 1)?, b, 0.375,
        ));
        Ok(Arc::new(LoraAdapter::from_lowrank_layers(&model, vec![layer])))
    };
    let first = make_adapter(2, 0.07531)?;
    let second = make_adapter(1, -0.05971)?;
    let mixed = Arc::new(LoraAdapter::scaled_sum(&[(&first, 0.5), (&second, 0.5)])?);
    let partitions = [None, Some(Arc::clone(&first)), Some(Arc::clone(&second)), Some(mixed)];
    let tokens: [&[u32]; 4] = [&[5], &[7], &[9], &[11]];
    let new_pool = || PagedKvPool::new(1, 8, 2, 16, 8, Dtype::F32, Device::Gpu);
    let mut contiguous_reference = Vec::new();
    let mut paged_reference = Vec::new();
    let mut partitioned_pool = new_pool()?;
    for (adapter, tokens) in partitions.into_iter().zip(tokens) {
        let _adapter = override_adapter(adapter);
        let mut cache = model.new_cache();
        contiguous_reference.extend(
            model.forward_batch_tokens_selected(&[tokens], &mut [&mut cache], false, &[false])?.to_vec()?,
        );
        let mut seq = partitioned_pool.new_seq();
        let logits = model.forward_batch_tokens_paged(
            &mut partitioned_pool, &mut [&mut seq], &[tokens], &[false],
        )?;
        paged_reference.extend(logits[0].to_vec()?);
    }
    let mut step = StepControlBlock::new(4, 0)?;
    step.head_modality_mask[..2].fill(MODALITY_ALL);
    step.slots[1].set_lora_heads(&[(0, 1.0)])?;
    step.slots[2].set_lora_heads(&[(1, 1.0)])?;
    step.slots[3].set_lora_heads(&[(0, 0.5), (1, 0.5)])?;

    const LOGIT_TOL: f32 = 1e-5;
    for (dtype, relative_tolerance) in [(Dtype::F32, LOGIT_TOL), (Dtype::BF16, 1e-2)] {
        let bank = Arc::new(LoraMoeBank::pack(&[&first, &second], dtype, Device::Gpu)?);
        let _bank = override_lora_bank(&model, LoraBankStep::new(bank, step, Device::Gpu)?);
        let mut caches: Vec<_> = (0..4).map(|_| model.new_cache()).collect();
        let mut cache_refs: Vec<_> = caches.iter_mut().collect();
        let contiguous = model.forward_batch_tokens_selected(&tokens, &mut cache_refs, false, &[false; 4])?;
        let mut pool = new_pool()?;
        let mut seqs: Vec<_> = (0..4).map(|_| pool.new_seq()).collect();
        let mut seq_refs: Vec<_> = seqs.iter_mut().collect();
        let paged = model.forward_batch_tokens_paged(&mut pool, &mut seq_refs, &tokens, &[false; 4])?;
        let paged_refs: Vec<_> = paged.iter().collect();
        let paged = Array::try_concatenate(&paged_refs, 0)?;
        for (bridge, logits, reference) in [
            ("contiguous", contiguous, &contiguous_reference),
            ("paged", paged, &paged_reference),
        ] {
            let values = logits.to_vec()?;
            let magnitude = reference::check::max_abs_diff(reference, &vec![0.0; reference.len()]);
            assert!(magnitude > 0.0);
            let error = reference::check::max_abs_diff(&values, reference);
            assert!(
                error / magnitude <= relative_tolerance,
                "{bridge} {dtype:?}: relative logit error {}, per-slot max absolute errors {:?}",
                error / magnitude,
                values.as_chunks::<96>().0.iter().zip(reference.as_chunks::<96>().0)
                    .map(|(got, want)| reference::check::max_abs_diff(got, want)).collect::<Vec<_>>()
            );
            if dtype == Dtype::F32 {
                reference::check::assert_max_diff_le(&values, reference, LOGIT_TOL, bridge);
            }
        }
    }
    Ok(())
}


#[test]
fn packed_bank_refuses_dora_ia3_and_saved_modules() -> Result<()> {
    use crate::lora::{Ia3Config, LoraAdapter, LoraConfig, LoraMoeBank};
    use crate::Dtype;

    let model = tiny_test_model(Device::Cpu)?;
    let dora = LoraAdapter::new(&model, LoraConfig { use_dora: true, ..LoraConfig::default() })?;
    let ia3 = LoraAdapter::new_ia3(&model, Ia3Config::default())?;
    let saved = LoraAdapter::new(&model, LoraConfig {
        modules_to_save: vec!["lm_head".into()],
        ..LoraConfig::default()
    })?;
    for adapter in [&dora, &ia3, &saved] {
        assert!(matches!(
            LoraMoeBank::pack(&[adapter], Dtype::F32, Device::Cpu),
            Err(Error::Unsupported(msg)) if msg == "LoRA bank: DoRA, IA3 and modules_to_save are unsupported"
        ));
    }
    Ok(())
}
