#[path = "../../examples/bench_prime_prefill/fixture.rs"]
mod fixture;

use rustymetal::dpo::rl::prime::score_triplet_for_verification;
use rustymetal::lora::{self, LoraAdapter, target_log_probs};
use rustymetal::nn::LlamaModel;
use rustymetal::{AttnImpl, Device, ExecMode, MatmulImpl, Result};
use std::sync::Arc;

fn bits(scores: [Vec<f32>; 3]) -> [Vec<u32>; 3] {
    scores.map(|row| row.into_iter().map(f32::to_bits).collect())
}

fn stock(
    base: &LlamaModel,
    policy: &LoraAdapter,
    prm: &LoraAdapter,
    ids: &[u32],
    start: usize,
) -> Result<[Vec<u32>; 3]> {
    let mut outputs = [Vec::new(), Vec::new(), Vec::new()];
    for (adapter, out) in [Some(policy), Some(prm), None]
        .into_iter()
        .zip(&mut outputs)
    {
        let _active = lora::override_adapter(adapter.map(|a| Arc::new(a.clone())));
        let hidden =
            base.hidden_states(&ids[..ids.len() - 1])?
                .try_slice(0, start - 1, ids.len() - 1)?;
        let (logp, _) = target_log_probs(base, &hidden, &ids[start..], false)?;
        *out = logp.to_bits()?;
    }
    Ok(outputs)
}

fn device_trial(device: Device) -> Result<Vec<[Vec<u32>; 3]>> {
    let mut model = fixture::model(device)?;
    let stock_base = fixture::model(device)?;
    let prm = fixture::adapter(&model, 3, "k_proj,o_proj,down_proj", 61)?;
    model.exec_mode = ExecMode::Fast;
    model.matmul_impl = MatmulImpl::Fast;
    model.attn_impl = AttnImpl::Flash;
    model.checkpoint_every = 1;
    let mut observed = Vec::new();
    for (generation, width, start) in [(1, 65, 23), (2, 153, 5)] {
        let policy = fixture::adapter(
            &model,
            2,
            "q_proj,v_proj,gate_proj,up_proj",
            u64::from(generation),
        )?;
        policy.clone().install_into(&mut model)?;
        let ids: Vec<u32> = (0..=width).map(|row| ((row * 29) % 80) as u32).collect();
        let expected = stock(&stock_base, &policy, &prm, &ids, start)?;
        let sequential = bits(score_triplet_for_verification(
            &mut model, &prm, &ids, start, generation, None,
        )?);
        assert_eq!(sequential, expected, "independent Exact at width {width}");
        for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
            let batched = bits(score_triplet_for_verification(
                &mut model,
                &prm,
                &ids,
                start,
                generation,
                Some(order),
            )?);
            assert_eq!(
                batched, expected,
                "device {device:?}, width {width}, role order {order:?}"
            );
        }
        assert_ne!(expected[0], expected[2]);
        assert_ne!(expected[1], expected[2]);
        assert_eq!(model.exec_mode, ExecMode::Fast);
        assert_eq!(model.matmul_impl, MatmulImpl::Fast);
        assert_eq!(model.attn_impl, AttnImpl::Flash);
        assert_eq!(model.checkpoint_every, 1);
        let error = score_triplet_for_verification(
            &mut model,
            &prm,
            &ids,
            start,
            generation,
            Some([0, 0, 2]),
        );
        assert!(
            matches!(error, Err(rustymetal::Error::InvalidArgument(msg)) if msg == "invalid sequence adapter bank")
        );
        assert_eq!(model.exec_mode, ExecMode::Fast);
        observed.push(sequential);
    }
    Ok(observed)
}

#[test]
fn exact_triplet_bits() -> Result<()> {
    let cpu = device_trial(Device::Cpu)?;
    #[cfg(target_os = "macos")]
    assert_eq!(device_trial(Device::Gpu)?, cpu, "CPU/Metal T2 bit parity");
    #[cfg(not(target_os = "macos"))]
    assert_eq!(cpu.len(), 2);
    Ok(())
}
