use super::*;

#[test]
fn centered_kl_matches_shifted_t0_and_refuses_invalid_logits() {
    let baseline = [3.25, 1.75, -2.0, -1000.0];
    let edited = [71.5, 68.0, 67.0, -930.0];
    let expected = reference::kl::kl_divergence_logits_t0_shifted(&baseline, &edited)
        .unwrap_or_else(|e| panic!("T0 calculation: {e}"));
    let measured =
        centered_kl(&baseline, &edited).unwrap_or_else(|e| panic!("calibration KL: {e}"));
    assert_eq!(measured.to_bits(), expected.to_bits());
    assert_eq!(
        centered_kl(&baseline, &baseline)
            .unwrap_or_else(|e| panic!("identical KL: {e}"))
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        centered_kl(&[1.0e30; 4], &[0.0; 4])
            .unwrap_or_else(|e| panic!("shifted KL: {e}"))
            .to_bits(),
        0.0_f64.to_bits()
    );
    assert!(centered_kl(&[], &[]).is_err());
    assert!(centered_kl(&[0.0], &[0.0, 1.0]).is_err());
    assert!(centered_kl(&[f32::NAN], &[0.0]).is_err());
    assert!(centered_kl(&[0.0], &[f32::INFINITY]).is_err());
}

#[test]
fn kv_probe_gates_mean_and_single_step_spikes_inclusively() {
    assert!(
        ProbeKl {
            mean: KL_MEAN_MAX,
            max: KL_STEP_MAX
        }
        .accepted()
    );
    assert!(
        !ProbeKl {
            mean: KL_MEAN_MAX.next_up(),
            max: KL_STEP_MAX
        }
        .accepted()
    );
    assert!(
        !ProbeKl {
            mean: KL_MEAN_MAX,
            max: KL_STEP_MAX.next_up()
        }
        .accepted()
    );
    assert_eq!(PREFILL, 192);
    assert_eq!(STEPS, 16);
}
