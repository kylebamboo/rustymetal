use super::{ModelKind, alloc_guard, build_model, install_nonzero};
use rustymetal::dpo::DpoProbeShape;
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, RiemannionMemory, ScheduleTrainShape,
    estimate_memory_for_schedule_with_optimizer,
};
use rustymetal::nn::TrainingCheckpointSchedule;
use rustymetal::{Array, Device};

#[test]
fn riemannion_sft_dpo_probe_and_cached_budget_boundaries() {
    use rustymetal::lora::train_probe::{
        PhaseBAnchorSample, PhaseBFloorModel, ProbeBudget, ProbeLiveTelemetry, TrainProfileV1,
        build_phase_c_finalists, revalidate_cached_profile, run_phase_b_anchors,
        training_probe_need,
    };
    use rustymetal::preflight::{Facts, assess};
    let _guard = alloc_guard();
    let mut model = build_model(ModelKind::DenseBf16, Device::Cpu, 52);
    install_nonzero(&mut model, false);
    let ad = model.adapter.as_ref().unwrap();
    let params = ad.params();
    let r = RiemannionMemory::from_shapes(params.iter().map(Array::shape), false).unwrap();
    let ema = EmaMemoryFootprint::from_adapter(ad, false);
    let facts = Facts {
        wired_limit_bytes: Some(u64::MAX),
        ..Default::default()
    };
    let snap = ProbeLiveTelemetry {
        swap_used_bytes: Some(0),
        ..Default::default()
    };
    let padding: u64 = params
        .iter()
        .map(|p| {
            let page = kernels::metal::PAGE_SIZE as u64;
            let bytes = p.size() as u64 * 4;
            bytes.div_ceil(page) * page - bytes
        })
        .sum();
    let reserve = r.elements * 8
        + 3 * padding
        + r.staging_and_workspace_bytes
        + r.workspace_padding_bytes()
        + ema.update_scratch_bytes;
    assert_eq!(r.nonresident_update_reserve(Some(ema)), reserve);

    for (cmd, shape) in [
        ("lora-train", None),
        (
            "dpo-train",
            Some(DpoProbeShape {
                chosen_width: 16,
                rejected_width: 8,
                needs_online_ref: true,
            }),
        ),
    ] {
        let mask = vec![true; model.config.num_layers];
        let need = |mask: &[bool]| {
            let mode = shape.map_or(DpoMemoryMode::None, |dpo| dpo.memory_mode(&model, 16, mask));
            training_probe_need(&model, &ad.config, 1, 16, mask, mode, Some(ema), Some(r))
        };
        let (_, transient) = need(&mask).unwrap();
        let dpo = if shape.is_some() {
            DpoMemoryMode::Sequential {
                chosen_seq_len: 16,
                rejected_seq_len: 8,
                retained_grad_bytes: 0,
                needs_online_ref: true,
            }
        } else {
            DpoMemoryMode::None
        };
        let est = estimate_memory_for_schedule_with_optimizer(
            &model,
            &ad.config,
            &TrainingCheckpointSchedule::Mask(mask.clone()),
            ScheduleTrainShape {
                seq_len: 16,
                batch: 1,
                dpo,
            },
            Some(ema),
            Some(r),
        )
        .unwrap();
        assert_eq!(
            transient,
            est.activation_bytes + est.logit_bytes,
            "{cmd}: gamma denominator"
        );
        let cap = (transient + reserve).div_ceil(94) * 100;
        // Pad the synthetic static baseline so the projected peak lands exactly at 94%.
        let baseline = cap / 100 * 94 - transient - reserve;
        let snap = ProbeLiveTelemetry {
            alloc_live_bytes: baseline,
            ..snap
        };
        for limit in [cap, cap - 1] {
            let budget = ProbeBudget::initialize(cmd, &facts, snap, Some(limit)).unwrap();
            let mut anchor_budget = budget;
            let anchor = run_phase_b_anchors(
                cmd,
                1,
                16,
                &mut anchor_budget,
                Some(limit),
                reserve,
                || (facts.clone(), snap),
                |_| need(&mask),
                |_, _| Ok(snap),
            );
            assert_eq!(anchor.is_ok(), limit == cap, "{cmd}: anchor");

            let mut floor = PhaseBFloorModel::from_samples(
                vec![PhaseBAnchorSample {
                    ckpt_layers: mask.len(),
                    probe_width: 16,
                    analytical_transient_bytes: transient,
                    measured_delta_bytes: transient,
                    step_peak_bytes: baseline + transient,
                }],
                baseline,
            );
            floor.nonresident_update_reserve = reserve;
            let finalists = build_phase_c_finalists(
                1,
                16,
                Some(1),
                &budget,
                &floor,
                &facts,
                |_| true,
                |_, _| need(&mask),
            )
            .unwrap();
            assert_eq!(!finalists.is_empty(), limit == cap, "{cmd}: finalist");

            let profile = TrainProfileV1 {
                profile_key: "0".repeat(64),
                num_layers: mask.len(),
                batch: 1,
                ckpt_mask: mask.clone(),
                measured_static_bytes: baseline,
                measured_step_peak_bytes: baseline,
                calibrated_ms: 1,
                forward_rows_per_ms: 1.0,
            };
            let reval = revalidate_cached_profile(
                &profile,
                &profile.profile_key,
                mask.len(),
                Some(1),
                &budget,
                |_| Ok(mask.clone()),
                |_| true,
                |_, m| {
                    let (need, transient) = need(m)?;
                    Ok((assess(&need, &facts).level, Some((transient, reserve))))
                },
            );
            if limit == cap {
                assert_eq!(reval, Ok(()), "{cmd}: cache");
            } else {
                assert_eq!(
                    reval.as_ref().map_err(String::as_str),
                    Err(
                        "current static + cached or analytical transient + update reserve exceeds 94% of live budget"
                    ),
                    "{cmd}: cache"
                );
            }
        }
    }
}
