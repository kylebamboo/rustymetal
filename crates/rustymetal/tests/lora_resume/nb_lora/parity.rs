use super::*;
use crate::{assert_zero_ulp, capture_result, make_examples, run_steps};
use rustymetal::lora::{TrainShape, estimate_memory_for};

#[test]
fn cpu_gpu_replay_resume_and_folded_export() {
    let _lock = crate::alloc_guard();
    let examples = make_examples(4);
    for mode in [NullBasisMode::Complement, NullBasisMode::Direct] {
        let case = Case::new(mode);
        let schedule0 = TrainingCheckpointSchedule::Interval(0);
        let (mut cpu, mut trainer) = case.setup(Device::Cpu, schedule0);
        let meta0 = meta(
            &cpu,
            0,
            SavedTrainPlan::Interval {
                checkpoint_every: 0,
            },
        );
        let mut cursor = 0;
        let stats = run_steps(
            &mut cpu,
            &mut trainer,
            meta0.schedule,
            &examples,
            1,
            2,
            0,
            0,
            4,
            &mut cursor,
        );
        assert_eq!(cursor, 8);
        let expected = capture_result(&cpu, &trainer, stats);
        let ad = cpu.adapter.as_ref().unwrap();
        let basis = ad.get(0, Module::Q).unwrap().null_basis().unwrap();
        let k = if mode == NullBasisMode::Direct { 8 } else { 28 };
        assert_eq!(basis.shape(), &[D, k]);
        assert_eq!(
            basis.to_bits().unwrap(),
            ad.get(0, Module::Up)
                .unwrap()
                .null_basis()
                .unwrap()
                .to_bits()
                .unwrap()
        );
        let est = estimate_memory_for(
            &cpu,
            &ad.config,
            0,
            TrainShape {
                seq_len: 8,
                batch: 1,
                is_dpo: false,
            },
        )
        .unwrap();
        assert_eq!(est.null_basis_bytes, (2 * D * k * 4) as u64);
        assert_eq!(est.lora_param_elements, 10 * 4 * (D + k));
        let (fresh, _) = case.setup(Device::Cpu, TrainingCheckpointSchedule::Interval(0));
        assert_eq!(
            basis.to_bits().unwrap(),
            fresh
                .adapter
                .as_ref()
                .unwrap()
                .get(0, Module::Q)
                .unwrap()
                .null_basis()
                .unwrap()
                .to_bits()
                .unwrap()
        );
        if mode == NullBasisMode::Complement {
            check_leakage(ad, case.p);
        }
        check_folded(&case, &cpu, &case.root.join("peft"));
        let modes = [
            TrainingCheckpointSchedule::Interval(1),
            TrainingCheckpointSchedule::Mask(vec![true, false]),
            TrainingCheckpointSchedule::Sac,
        ];
        for schedule in modes {
            let (mut model, mut trainer) = case.setup(Device::Cpu, schedule.clone());
            let mut cursor = 0;
            let stats = run_steps(
                &mut model,
                &mut trainer,
                meta0.schedule,
                &examples,
                1,
                2,
                0,
                0,
                4,
                &mut cursor,
            );
            assert_zero_ulp(
                "replay",
                &expected,
                &capture_result(&model, &trainer, stats),
            );
        }
        #[cfg(target_os = "macos")]
        let devices = [Device::Cpu, Device::Gpu];
        #[cfg(not(target_os = "macos"))]
        let devices = [Device::Cpu];
        for device in devices {
            let (mut first, mut trainer) =
                case.setup(device, TrainingCheckpointSchedule::Interval(1));
            let mut cursor = 0;
            let mut stats = run_steps(
                &mut first,
                &mut trainer,
                meta0.schedule,
                &examples,
                1,
                2,
                0,
                0,
                2,
                &mut cursor,
            );
            let mid = meta(
                &first,
                cursor,
                SavedTrainPlan::Interval {
                    checkpoint_every: 1,
                },
            );
            let dir = case.root.join("split");
            trainer.save_checkpoint(&dir, &first, &mid).unwrap();
            let mut second = case.model(device, TrainingCheckpointSchedule::Interval(0));
            let basis = case.basis(&second, &config());
            let restored =
                LoraTrainer::from_null_basis_checkpoint(&dir, &mut second, &expect(&mid), &basis)
                    .unwrap();
            assert_eq!(restored.next_example_idx, 4);
            assert_eq!(restored.trainer.dropout_step(), 2);
            let mut trainer = restored.trainer;
            stats.extend(run_steps(
                &mut second,
                &mut trainer,
                restored.schedule,
                &examples,
                1,
                2,
                0,
                2,
                4,
                &mut cursor,
            ));
            assert_zero_ulp(
                "CPU/GPU and split/replay",
                &expected,
                &capture_result(&second, &trainer, stats),
            );
        }
    }
}

fn check_leakage(adapter: &LoraAdapter, p: usize) {
    let u = columns(p, false);
    for layer in 0..2 {
        for module in [Module::Q, Module::K, Module::V, Module::Gate, Module::Up] {
            let l = adapter.get(layer, module).unwrap();
            let ns = l.null_basis().unwrap();
            let k = ns.shape()[1];
            let basis = ns.to_vec().unwrap();
            for a in 0..p {
                assert!(
                    (0..k).any(|col| {
                        let terms = || (0..D).map(|row| u[row * p + a] * basis[row * k + col]);
                        terms().any(|v| v > 0.05) && terms().any(|v| v < -0.05)
                    }),
                    "layer {layer} {module:?}: missing protected/complement cancellation in column {a}"
                );
            }

            let fold =
                l.a.try_matmul(&ns.try_t().unwrap())
                    .unwrap()
                    .to_vec()
                    .unwrap();
            let a_norm =
                l.a.to_vec()
                    .unwrap()
                    .iter()
                    .map(|&a| f64::from(a).powi(2))
                    .sum::<f64>()
                    .sqrt();
            let mut leak_sq = 0.0;
            for j in 0..l.rank() {
                for a in 0..p {
                    let dot: f64 = (0..D)
                        .map(|i| f64::from(u[i * p + a]) * f64::from(fold[j * D + i]))
                        .sum();
                    leak_sq += dot * dot;
                }
            }
            let bound = super::oracle::leakage_bound(a_norm, l.rank(), k, p);
            assert!(
                leak_sq.sqrt() <= bound,
                "layer {layer} {module:?}: leakage {}",
                leak_sq.sqrt()
            );
        }
    }
}
