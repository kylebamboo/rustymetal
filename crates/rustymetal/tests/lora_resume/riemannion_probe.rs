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
        recommended_working_set: 48 << 30,
        physical_memory: Some(64 << 30),
        wired_limit_bytes: Some(48 << 30),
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
    let reserve_without_ema =
        r.elements * 8 + 2 * padding + r.staging_and_workspace_bytes + r.workspace_padding_bytes();
    let ema_reserve = ema.update_scratch_bytes + padding;
    let reserve = reserve_without_ema + ema_reserve;
    assert_eq!(r.nonresident_update_reserve(Some(ema)), reserve);
    assert_eq!(r.nonresident_update_reserve(None), reserve_without_ema);

    let anchor_width = 16;
    let full_width = 32;
    for (cmd, shape) in [
        ("lora-train", None),
        (
            "dpo-train",
            Some(DpoProbeShape {
                chosen_width: full_width,
                rejected_width: 8,
                needs_online_ref: true,
            }),
        ),
    ] {
        let mask = vec![true; model.config.num_layers];
        let need = |width, mask: &[bool], ema| {
            let mode = shape.map_or(DpoMemoryMode::None, |dpo| {
                dpo.memory_mode(&model, width, mask)
            });
            training_probe_need(&model, &ad.config, 1, width, mask, mode, ema, Some(r))
        };
        let (_, transient) = need(anchor_width, &mask, Some(ema)).unwrap();
        let dpo = if shape.is_some() {
            DpoMemoryMode::Sequential {
                chosen_seq_len: anchor_width,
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
                seq_len: anchor_width,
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
                anchor_width,
                &mut anchor_budget,
                Some(limit),
                reserve,
                || (facts.clone(), snap),
                |_| need(anchor_width, &mask, Some(ema)),
                |_, _| Ok(snap),
            );
            assert_eq!(anchor.is_ok(), limit == cap, "{cmd}: anchor");

            let mut floor = PhaseBFloorModel::from_samples(
                vec![PhaseBAnchorSample {
                    ckpt_layers: mask.len(),
                    probe_width: anchor_width,
                    analytical_transient_bytes: transient,
                    measured_delta_bytes: transient,
                    step_peak_bytes: baseline + transient,
                }],
                baseline,
            );
            floor.nonresident_update_reserve = reserve;
            let finalists = build_phase_c_finalists(
                1,
                anchor_width,
                Some(1),
                &budget,
                &floor,
                &facts,
                |_| true,
                |_, _| need(anchor_width, &mask, Some(ema)),
            )
            .unwrap();
            assert_eq!(!finalists.is_empty(), limit == cap, "{cmd}: finalist");
        }

        let cached_static = 2 << 20;
        let live_metal = 3 << 20;
        let live_alloc = 4 << 20;
        for (cached_delta, transient_floor) in [(0, transient), (2 * transient, 2 * transient)] {
            let profile = TrainProfileV1 {
                profile_key: "0".repeat(64),
                num_layers: mask.len(),
                batch: 1,
                ckpt_mask: mask.clone(),
                measured_static_bytes: cached_static,
                measured_step_peak_bytes: cached_static + cached_delta,
                calibrated_ms: 1,
                forward_rows_per_ms: 1.0,
            };
            let cap = (live_alloc + transient_floor + reserve).div_ceil(94) * 100;
            let projected_peak = cap / 100 * 94;
            // Pad the live allocator baseline so the projection lands exactly at 94%.
            let live = ProbeLiveTelemetry {
                alloc_live_bytes: projected_peak - transient_floor - reserve,
                metal_allocated_bytes: live_metal,
                ..snap
            };

            for limit in [cap, cap - 1] {
                let budget = ProbeBudget::initialize(cmd, &facts, live, Some(limit)).unwrap();
                assert_eq!(
                    budget.check_live_limits(ProbeLiveTelemetry {
                        alloc_step_peak_bytes: projected_peak,
                        ..live
                    }),
                    Ok(()),
                    "{cmd}: projected peak still fits the 95% live limit at budget {limit}"
                );
                let reval = revalidate_cached_profile(
                    &profile,
                    &profile.profile_key,
                    mask.len(),
                    Some(1),
                    &budget,
                    |_| Ok(mask.clone()),
                    |_| true,
                    |_, m| {
                        let (need, transient) = need(anchor_width, m, Some(ema))?;
                        Ok((assess(&need, &facts).level, Some((transient, reserve))))
                    },
                );
                let expected = if limit == cap {
                    Ok(())
                } else {
                    Err(String::from(
                        "current static + cached or analytical transient + update reserve exceeds 94% of live budget",
                    ))
                };
                assert_eq!(
                    reval, expected,
                    "{cmd}: cached delta {cached_delta} at budget {limit}"
                );
            }
        }

        let (_, full_transient) = need(full_width, &mask, Some(ema)).unwrap();
        assert!(
            full_transient > transient,
            "{cmd}: wider candidate must exceed the anchor floor"
        );
        let static_snap = ProbeLiveTelemetry {
            alloc_live_bytes: live_alloc,
            metal_allocated_bytes: live_metal,
            ..snap
        };
        let budget = ProbeBudget::initialize(cmd, &facts, static_snap, None).unwrap();
        for (ema, expected_reserve) in [(Some(ema), reserve), (None, reserve_without_ema)] {
            let (_, anchor_transient) = need(anchor_width, &mask, ema).unwrap();
            let (_, candidate_transient) = need(full_width, &mask, ema).unwrap();
            assert_eq!(
                anchor_transient, transient,
                "{cmd}: EMA must leave the anchor transient unchanged"
            );
            assert_eq!(
                candidate_transient, full_transient,
                "{cmd}: EMA must leave the wider transient unchanged"
            );
            let mut floor = PhaseBFloorModel::from_samples(
                vec![PhaseBAnchorSample {
                    ckpt_layers: mask.len(),
                    probe_width: anchor_width,
                    analytical_transient_bytes: anchor_transient,
                    measured_delta_bytes: 2 * anchor_transient,
                    step_peak_bytes: live_alloc + 2 * anchor_transient,
                }],
                live_alloc,
            );
            floor.nonresident_update_reserve = r.nonresident_update_reserve(ema);
            assert_eq!(
                floor.gamma_heap.to_bits(),
                2.0_f64.to_bits(),
                "{cmd}: heap scale"
            );
            let finalists = build_phase_c_finalists(
                mask.len(),
                full_width,
                Some(1),
                &budget,
                &floor,
                &facts,
                |_| true,
                |_, ckpt_layers| {
                    let candidate_mask: Vec<_> = (0..mask.len()).map(|i| i < ckpt_layers).collect();
                    need(full_width, &candidate_mask, ema)
                },
            )
            .unwrap();
            let finalist = finalists
                .iter()
                .find(|c| c.ckpt_layers == mask.len())
                .unwrap();
            assert_eq!(
                finalist.predicted_peak_bytes,
                live_alloc + 2 * full_transient + expected_reserve,
                "{cmd}: wider candidate with EMA enabled = {} must scale only the transient",
                ema.is_some()
            );
        }
    }
}
