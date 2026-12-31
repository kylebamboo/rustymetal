#![allow(clippy::unwrap_used)] // test code

#[path = "../../support/nb_lora_fixture.rs"]
mod fixture;
mod admission;
mod oracle;
mod parity;
mod persistence;

use crate::TmpPath;
use fixture::{D, TARGETS, columns, w0, write_bank, write_model};
use rustymetal::dpo::chat::ChatDelimiters;
use rustymetal::lora::checkpoint::{
    ResumeExpectations, SavedTrainPlan, TrainerCheckpointMeta, dataset_sha256,
    in_memory_model_sha256,
};
use rustymetal::lora::null_basis::{NullBasisMode, NullBasisPlan, NullBasisSpec};
use rustymetal::lora::{LoraAdapter, LoraConfig, LoraTrainer, Module};
use rustymetal::nn::{LlamaModel, TrainingCheckpointSchedule};
use rustymetal::optim::{LrSchedule, LrScheduleKind};
use rustymetal::steer::bank::BankSnapshot;
use rustymetal::{Device, Dtype};
use std::path::{Path, PathBuf};

struct Case {
    root: TmpPath,
    model: PathBuf,
    bank: PathBuf,
    mode: NullBasisMode,
    p: usize,
}

impl Case {
    fn new(mode: NullBasisMode) -> Self {
        let root = TmpPath::dir("nb_lora", "fixture");
        let model = root.join("model");
        let bank = root.join("bank.safetensors");
        let p = if mode == NullBasisMode::Direct { 8 } else { 4 };
        write_model(&model, true);
        write_bank(
            &bank,
            &w0(&model),
            &[(0, &[0, 1])],
            p,
            &columns(p, false),
            Dtype::F32,
        );
        Self {
            root,
            model,
            bank,
            mode,
            p,
        }
    }

    fn basis(&self, model: &LlamaModel, cfg: &LoraConfig) -> NullBasisSpec {
        let bank = BankSnapshot::open(&self.bank, Some(&w0(&self.model)), D, 2).unwrap();
        let plan = NullBasisPlan::from_model(model, cfg, &bank, 0, self.mode).unwrap();
        NullBasisSpec::derive(plan, &bank, 0).unwrap()
    }

    fn model(&self, device: Device, schedule: TrainingCheckpointSchedule) -> LlamaModel {
        let mut model = LlamaModel::load(&self.model, device).unwrap();
        model.apply_checkpoint_schedule(schedule).unwrap();
        model
    }

    fn setup(
        &self,
        device: Device,
        schedule: TrainingCheckpointSchedule,
    ) -> (LlamaModel, LoraTrainer) {
        let mut model = self.model(device, schedule);
        let cfg = config();
        let basis = self.basis(&model, &cfg);
        LoraAdapter::new_null_basis(&model, cfg, &basis)
            .unwrap()
            .install_into(&mut model)
            .unwrap();
        let trainer = LoraTrainer::new(&model, 1e-3, 0.0).unwrap();
        (model, trainer)
    }
}

fn config() -> LoraConfig {
    LoraConfig {
        r: 4,
        alpha: 8.0,
        dropout: 0.1,
        seed: 7,
        target_modules: LoraConfig::parse_targets(TARGETS).unwrap(),
        ..LoraConfig::default()
    }
}

fn meta(model: &LlamaModel, next: usize, plan: SavedTrainPlan) -> TrainerCheckpointMeta {
    let examples = crate::make_examples(4);
    let (base_model_sha256, tokenizer_sha256) = in_memory_model_sha256(model).unwrap();
    TrainerCheckpointMeta {
        base_model_sha256,
        tokenizer_sha256,
        dataset_sha256: dataset_sha256(&examples, true, false, 0, ChatDelimiters::raw()),
        uses_external_data: false,
        raw_mode: true,
        no_append_eos: false,
        peft_experts: false,
        batch: 1,
        accum: 2,
        next_example_idx: next,
        dataset_len: examples.len(),
        schedule: LrSchedule::new(LrScheduleKind::Constant, 1e-3, 0.0, 0, 4).unwrap(),
        train_plan: Some(plan),
    }
}

fn expect(meta: &TrainerCheckpointMeta) -> ResumeExpectations {
    ResumeExpectations::new(
        meta.base_model_sha256.clone(),
        meta.tokenizer_sha256.clone(),
        meta.dataset_sha256.clone(),
        meta.dataset_len,
    )
}

fn bits(model: &LlamaModel) -> Vec<u32> {
    model
        .forward(&[1, 2, 4, 8], &mut model.new_cache(), false)
        .unwrap()
        .to_bits()
        .unwrap()
}

fn check_folded(case: &Case, model: &LlamaModel, dir: &Path) {
    use rustymetal::lora::save_merged_checkpoint;
    let live = model.adapter.as_ref().unwrap();
    live.save(dir).unwrap();
    let mut reloaded = case.model(model.device, TrainingCheckpointSchedule::Interval(0));
    LoraAdapter::load_into(dir, &mut reloaded).unwrap();
    assert_eq!(bits(model), bits(&reloaded), "live and folded PEFT, 0 ULP");
    let merged_dir = case.root.join("merged");
    save_merged_checkpoint(
        &mut case.model(model.device, TrainingCheckpointSchedule::Interval(0)),
        live,
        &case.model,
        &merged_dir,
        None,
    )
    .unwrap();
    let merged = LlamaModel::load(&merged_dir, model.device).unwrap();
    LoraAdapter::merge_attached(&mut reloaded, None).unwrap();
    let base_bits = |model: &LlamaModel| {
        rustymetal::lora::base_arrays(model)
            .iter()
            .map(|weight| weight.to_bits().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        base_bits(&merged),
        base_bits(&reloaded),
        "all merged weights, 0 ULP"
    );
    assert_eq!(
        bits(&merged),
        bits(&reloaded),
        "direct merged and reloaded PEFT merged, 0 ULP"
    );
}
