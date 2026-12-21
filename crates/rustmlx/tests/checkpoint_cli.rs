#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! `--checkpoint-every N` resolution (`docs/FP_CONTRACT_GRAD_CHECKPOINT.md` §6) in both training
//! CLIs: an explicit `--checkpoint-every N` (including `0`) always wins; otherwise
//! `--grad-checkpoint` or `--low-mem` auto-sets `1`; otherwise `0` (off).

#[path = "../examples/dpo_train.rs"]
mod dpo_train;
#[path = "../examples/lora_train.rs"]
mod lora_train;

#[test]
fn checkpoint_every_resolution_explicit_wins_then_flags_then_off() {
    for resolve in [lora_train::resolve_checkpoint_every, dpo_train::resolve_checkpoint_every] {
        // default: off
        assert_eq!(resolve(None, false, false), 0);
        // --grad-checkpoint and --low-mem each auto-set 1
        assert_eq!(resolve(None, true, false), 1);
        assert_eq!(resolve(None, false, true), 1);
        assert_eq!(resolve(None, true, true), 1);
        // an explicit N always wins, including 0 (explicitly disabling the flag default)
        assert_eq!(resolve(Some(0), true, false), 0);
        assert_eq!(resolve(Some(0), false, true), 0);
        assert_eq!(resolve(Some(0), true, true), 0);
        assert_eq!(resolve(Some(2), true, true), 2);
        assert_eq!(resolve(Some(3), false, false), 3);
    }
}
