use super::{MISMATCH, read_jsonl, refuses, success};
use crate::MISSING;
use rustymetal::json::Json;
use rustymetal::lora::checkpoint::{
    PreferenceObjective, RolloutSchedule, SavedTrainPlan, peek_trainer_state_metadata,
};
use std::path::Path;

pub(super) fn check(work: &Path, model: &str, data: &str) {
    let first = work.join("fast_first");
    let second = work.join("fast_second");
    let telemetry = work.join("fast.jsonl");
    let a = first.to_str().unwrap();
    let b = second.to_str().unwrap();
    let path = telemetry.to_str().unwrap();
    success(&[
        "dpo-train",
        "--loss=vfdpo",
        "--sac",
        "--rollout-temp=0.75",
        "--rollout-max-tokens=2",
        "--steps=2",
        "--max-steps-this-run=1",
        "--raw",
        "--skip-preflight",
        "--data",
        data,
        "--telemetry-jsonl",
        path,
        "--out",
        a,
        model,
    ]);

    let state = peek_trainer_state_metadata(&first).unwrap();
    assert!(matches!(state.train_plan, Some(SavedTrainPlan::Sac)));
    let Some(PreferenceObjective::Vfdpo { rollout, .. }) = state.preference_objective.as_ref()
    else {
        panic!("expected a bound Fast rollout");
    };
    assert_eq!(rollout.schedule, RolloutSchedule::Fast);
    assert!(
        rollout
            .fast_schedule_id
            .as_ref()
            .is_some_and(|id| id.starts_with("metal|"))
    );
    let resume = [
        "dpo-train",
        "--resume",
        a,
        "--out",
        b,
        "--data",
        data,
        "--raw",
        "--skip-preflight",
        "--telemetry-jsonl",
        path,
    ];
    for explicit in ["--cpu", "--exact-rollouts"] {
        refuses(&[&resume[..], &[explicit, MISSING]].concat(), MISMATCH);
        assert!(!second.exists());
    }
    success(&[&resume[..], &[model]].concat());
    let last = peek_trainer_state_metadata(&second).unwrap();
    assert_eq!(last.preference_objective, state.preference_objective);
    assert_eq!(last.train_plan, state.train_plan);
    assert_eq!(last.completed_steps, 2);

    let events = read_jsonl(&telemetry);
    let updates = events
        .iter()
        .filter(|e| e.get("event").and_then(Json::as_str) == Some("opt_step"))
        .collect::<Vec<_>>();
    assert_eq!(updates.len(), 2);
    for event in updates {
        assert_eq!(event.get("T").and_then(Json::as_f64), Some(0.75));
        assert_eq!(
            event.get("schedule").and_then(Json::as_str),
            Some("fast-native-kv-v1")
        );
        assert!(
            event
                .get("N")
                .and_then(Json::as_u64)
                .is_some_and(|n| (1..=2).contains(&n))
        );
        for key in ["kl_t1_t2_est", "p99_abs_logp_drift"] {
            assert!(
                event
                    .get(key)
                    .and_then(Json::as_f64)
                    .is_some_and(f64::is_finite)
            );
        }
    }
}
