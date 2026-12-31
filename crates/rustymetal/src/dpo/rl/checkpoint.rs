//! Cohort-boundary save and resume through the shared LoRA checkpoint store.

use super::{RlTrainer, invalid, rollout};
use crate::lora::checkpoint::{
    ERR_RL_OBJECTIVE_MISMATCH, ResumeExpectations, RlObjective, SaveReason, TrainerCheckpointMeta,
    TrainerState, load_with_rl_objective, peek_trainer_state, peek_trainer_state_metadata,
    save_trainer_checkpoint_parts,
};
use crate::nn::LlamaModel;
use crate::optim::{LrSchedule, TrainerOptimizer};
use crate::{Error, Result};
use std::path::Path;

pub struct LoadedRlCheckpoint {
    pub trainer: RlTrainer,
    pub schedule: LrSchedule,
    pub state: TrainerState,
}

pub fn peek_rl_checkpoint(dir: &Path, metadata_only: bool) -> Result<TrainerState> {
    let state = if metadata_only {
        peek_trainer_state_metadata(dir)
    } else {
        peek_trainer_state(dir, true)
    }
    .map_err(|e| match e {
        Error::Format(message) if message.contains("rl_objective") => {
            invalid(ERR_RL_OBJECTIVE_MISMATCH)
        }
        other => other,
    })?;
    if state.rl_objective.is_none() {
        return Err(invalid(ERR_RL_OBJECTIVE_MISMATCH));
    }
    Ok(state)
}

impl RlTrainer {
    pub fn save_checkpoint(
        &self,
        dir: &Path,
        model: &LlamaModel,
        meta: &TrainerCheckpointMeta,
        reason: SaveReason,
        objective: &RlObjective,
    ) -> Result<()> {
        if objective.config() != &self.config || meta.next_example_idx != self.next_example_idx {
            return Err(invalid(ERR_RL_OBJECTIVE_MISMATCH));
        }
        if self.prm_identity.as_ref() != objective.prm() {
            return Err(super::prime::PrimeError::ResumeIdentity.into());
        }
        rollout::check_model(model, &self.config)?;
        save_trainer_checkpoint_parts(
            dir,
            model,
            &TrainerOptimizer::AdamW(self.optimizer.clone()),
            self.loraplus_ratio,
            self.completed_steps(),
            None,
            meta,
            Some(reason),
            None,
            Some(objective),
            None::<fn(&[&Path]) -> Result<()>>,
        )
    }

    pub fn from_checkpoint(
        dir: &Path,
        model: &mut LlamaModel,
        expect: &ResumeExpectations,
        objective: &RlObjective,
    ) -> Result<LoadedRlCheckpoint> {
        rollout::check_base_model(model, objective.config())?;
        let state = load_with_rl_objective(dir, model, expect, objective)?;
        let (opt, loraplus_ratio, _, _) = state.trainer.into_parts();
        let TrainerOptimizer::AdamW(optimizer) = opt else {
            return Err(Error::Internal(
                "validated RL optimizer is not AdamW".into(),
            ));
        };
        Ok(LoadedRlCheckpoint {
            trainer: RlTrainer {
                optimizer,
                config: objective.config().clone(),
                next_example_idx: state.next_example_idx,
                loraplus_ratio,
                prm: None,
                prm_identity: objective.prm().cloned(),
            },
            schedule: state.schedule,
            state: state.state,
        })
    }
}

#[test]
fn cohort_resume_and_isolation() -> Result<()> {
    use crate::dpo::chat::ChatDelimiters;
    use crate::dpo::rl::{RlConfig, RlPrompt, parse_rl_prompts, rl_dataset_sha256};
    use crate::tokenizer::Tokenizer;

    let tokenizer = Tokenizer::from_json(&crate::json::parse(
        r#"{"version":"1.0","model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false},"added_tokens":[]}"#,
    )?)?;
    let config = RlConfig {
        rollout_max_tokens: 4,
        ..RlConfig::default()
    };
    let raw = ChatDelimiters::raw();
    let default = parse_rl_prompts(
        "{\"prompt\":\"a\"}\n{\"prompt\":\"b\"}",
        &tokenizer,
        raw,
        &config,
        8,
    )?;
    let same = parse_rl_prompts(
        "{\"prompt\":\"a\",\"prompt_id\":\"row_1\"}\n{\"prompt\":\"b\"}",
        &tokenizer,
        raw,
        &config,
        8,
    )?;
    assert_eq!(default, same);
    let original = rl_dataset_sha256(&default, raw);
    let mut altered: Vec<RlPrompt> = default;
    altered[0].id = "different".into();
    assert_ne!(original, rl_dataset_sha256(&altered, raw));
    altered[0].id = "row_1".into();
    altered.reverse();
    assert_ne!(original, rl_dataset_sha256(&altered, raw));

    let objective = RlObjective::new(config, "a".repeat(64))?;
    assert!(objective.check_cursor(4, 8, 2).is_ok());
    assert!(objective.check_cursor(4, 8, 8).is_ok());
    for (step, total, cursor) in [(3, 8, 2), (4, 9, 2), (4, 8, 1), (4, 8, 9), (0, 8, 1)] {
        assert!(objective.check_cursor(step, total, cursor).is_err());
    }
    Ok(())
}
