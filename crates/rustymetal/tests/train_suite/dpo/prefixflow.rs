//! Shared verification for the Exact DPO PrefixFlow family cases.

#[allow(dead_code)] // The allocation and unit suites also use the default Qwen3 constructor.
#[path = "../../support/dpo_prefixflow_fixture.rs"]
mod prefixflow_fixture;

pub(super) use prefixflow_fixture::LAYERS;
use rustymetal::dpo::{
    DpoConfig, DpoPrefixFlowEvent, DpoPrefixFlowMode, DpoStepStats, DpoTrainer, RefPolicyMode,
    policy_pair_nll_sums,
};
use rustymetal::nn::{Linear, LlamaModel, TrainingCheckpointSchedule};
use rustymetal::{Array, Device, Dtype};

pub(super) fn check_prefixflow_parity(
    model_type: &str,
    prompt: usize,
    rejected_completion_len: usize,
    schedule: TrainingCheckpointSchedule,
    suffix_layers: [usize; 2],
) {
    use DpoPrefixFlowEvent::*;

    let _telemetry_guard = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    // The final token is a label. A one-token completion needs only the prompt's tail row.
    let batch =
        prefixflow_fixture::batch(prompt, prompt, prompt + rejected_completion_len - 1).unwrap();
    for dev in [
        Device::Cpu,
        #[cfg(target_os = "macos")]
        Device::Gpu,
    ] {
        let build_arm = || {
            let (mut model, family) =
                prefixflow_fixture::model_with_family(dev, model_type, 0.0, &[]).unwrap();
            assert_eq!(family, model_type);
            assert_eq!(model.lm_head.is_none(), family == "llama");
            if family == "qwen2" {
                let d = model.config.hidden_size;
                let zero = Array::from_slice(&vec![0.0; d], &[1, d], dev)
                    .unwrap()
                    .astype(Dtype::BF16);
                for layer in &model.layers {
                    let qkv = layer.attn().unwrap().qkv.forward(&zero).unwrap();
                    assert_eq!(qkv.len(), 3);
                    for (projection, (low, high)) in
                        qkv.iter().zip([(0.13, 0.23), (-0.25, -0.15), (0.08, 0.18)])
                    {
                        assert!(
                            projection
                                .to_vec()
                                .unwrap()
                                .iter()
                                .all(|x| (low..=high).contains(x)),
                            "{dev:?}: Qwen2 zero-input projection must expose its {low}..={high} bias"
                        );
                    }
                }
            }
            model.apply_checkpoint_schedule(schedule.clone()).unwrap();
            let trainer = DpoTrainer::new(&model, DpoConfig::dpo(0.37), 1e-3, 0.01).unwrap();
            (model, family, trainer)
        };
        let (mut stock, _, mut stock_trainer) = build_arm();
        let (mut candidate, family, mut candidate_trainer) = build_arm();
        let adapter_bits =
            |model: &LlamaModel| prefixflow_bits(model.adapter.as_ref().unwrap().params().iter());
        let embedding_bits = |model: &LlamaModel| {
            let Linear::Dense { w, .. } = model.embed.linear() else {
                panic!("{model_type}: expected a dense token embedding");
            };
            w.to_bits().unwrap()
        };
        let mut previous_adapter = adapter_bits(&stock);
        let frozen_embedding = embedding_bits(&stock);
        assert_eq!(
            adapter_bits(&candidate),
            previous_adapter,
            "{dev:?}: initial adapter"
        );
        assert_eq!(
            embedding_bits(&candidate),
            frozen_embedding,
            "{dev:?}: initial embedding"
        );
        assert_eq!(
            prefixflow_bits(stock_trainer.optimizer().state()),
            prefixflow_bits(candidate_trainer.optimizer().state())
        );

        let mut stock_events = Vec::new();
        let stock_stats = stock_trainer
            .step_batch_prefixflow_probe(
                &mut stock,
                &batch,
                None,
                DpoPrefixFlowMode::Stock,
                &mut |e| stock_events.push(e),
            )
            .unwrap();
        let [
            PolicyForwardStart,
            PolicyForwardDone {
                nll_bits,
                prefix_captures: 0,
                prefix_layers: 0,
                suffix_layers: [0, 0],
            },
            BackwardStart,
            ChosenBackwardDone,
            BackwardDone,
            UpdateDone,
        ] = stock_events.as_slice()
        else {
            panic!("{family} {dev:?}: unexpected stock events {stock_events:?}");
        };
        // Distinct sums make swapping or duplicating the two tail scores observable.
        assert_ne!(
            nll_bits[0], nll_bits[1],
            "{family} {dev:?}: policy sums must differ"
        );

        let mut candidate_events = Vec::new();
        let candidate_stats = candidate_trainer
            .step_batch_prefixflow_probe(
                &mut candidate,
                &batch,
                None,
                DpoPrefixFlowMode::Candidate { model_type: Some(&family), expected_bits: *nll_bits },
                &mut |e| candidate_events.push(e),
            )
            .unwrap_or_else(|err| panic!("{family} {dev:?}: {err}, stock NLL bits {nll_bits:?}, events {candidate_events:?}"));
        assert_eq!(
            candidate_events,
            [
                PolicyForwardStart,
                PolicyForwardDone {
                    nll_bits: *nll_bits,
                    prefix_captures: 1,
                    prefix_layers: prefixflow_fixture::LAYERS,
                    suffix_layers,
                },
                PrefixReleased { all_released: true },
                BackwardStart,
                ChosenBackwardDone,
                BackwardDone,
                UpdateDone,
            ],
            "{family} {dev:?}: diagnostic capture, scores and teardown",
        );

        for step in 1..=2 {
            let (stock_stats, candidate_stats) = if step == 1 {
                (stock_stats, candidate_stats)
            } else {
                let ordinary_nll_bits = |model: &mut LlamaModel| {
                    let (chosen, rejected) =
                        policy_pair_nll_sums(model, &batch, RefPolicyMode::AttachedInitAdapter)
                            .unwrap();
                    [chosen.to_bits().unwrap(), rejected.to_bits().unwrap()]
                };
                assert_eq!(
                    ordinary_nll_bits(&mut candidate),
                    ordinary_nll_bits(&mut stock),
                    "{family} {dev:?}: ordinary NLLs"
                );
                (
                    stock_trainer.step_batch(&mut stock, &batch).unwrap(),
                    candidate_trainer
                        .step_batch(&mut candidate, &batch)
                        .unwrap(),
                )
            };
            let context = format!("{family} {dev:?} step {step}");
            assert_eq!(
                prefixflow_stats_bits(candidate_stats),
                prefixflow_stats_bits(stock_stats),
                "{context}: step statistics"
            );
            assert!(
                stock_stats.grad_norm > 0.0,
                "{context}: expected a nonzero gradient"
            );
            let updated_adapter = adapter_bits(&stock);
            assert_ne!(
                updated_adapter, previous_adapter,
                "{context}: stock adapter did not update"
            );
            assert_eq!(
                adapter_bits(&candidate),
                updated_adapter,
                "{context}: adapter parameters"
            );
            assert_eq!(
                prefixflow_bits(candidate_trainer.optimizer().state()),
                prefixflow_bits(stock_trainer.optimizer().state()),
                "{context}: AdamW moments"
            );
            for (model, trainer) in [(&stock, &stock_trainer), (&candidate, &candidate_trainer)] {
                assert_eq!(trainer.optimizer().steps(), step, "{context}: optimizer step");
                assert_eq!(trainer.dropout_step(), step, "{context}: trainer step");
                assert_eq!(
                    model.training_checkpoint_schedule(),
                    schedule,
                    "{context}: checkpoint schedule"
                );
                assert_eq!(
                    embedding_bits(model),
                    frozen_embedding,
                    "{context}: frozen token embedding"
                );
            }
            previous_adapter = updated_adapter;
        }
    }
}

fn prefixflow_bits<'a>(arrays: impl IntoIterator<Item = &'a Array>) -> Vec<Vec<u32>> {
    arrays
        .into_iter()
        .map(|array| array.to_bits().unwrap())
        .collect()
}

fn prefixflow_stats_bits(stats: DpoStepStats) -> ([u32; 8], [usize; 2]) {
    (
        [
            stats.loss,
            stats.grad_norm,
            stats.chosen_reward,
            stats.rejected_reward,
            stats.margin,
            stats.reward_acc,
            stats.max_lora_frob,
            stats.max_lora_rms_frob,
        ]
        .map(f32::to_bits),
        [stats.pairs, stats.clamped_lora_modules],
    )
}
