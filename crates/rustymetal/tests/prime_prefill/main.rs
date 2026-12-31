#[path = "../../examples/bench_prime_prefill/fixture.rs"]
mod fixture;
#[path = "../support/prime_gguf.rs"]
mod prime_gguf;

use reference::ops;
use rustymetal::dpo::rl::prime::{score_triplet_for_verification, visit_triplet_for_verification};
use rustymetal::lora::{self, LoraAdapter, Module, target_log_probs};
use rustymetal::nn::LlamaModel;
use rustymetal::{Array, AttnImpl, BinaryOp, Device, ExecMode, MatmulImpl, Result};
use std::sync::Arc;

const POLICY: &str = "q_proj,v_proj,gate_proj,up_proj";
const PRM: &str = "k_proj,o_proj,down_proj";
const BETA: f32 = 0.17;

type Roles<T> = [Vec<T>; 3];

#[derive(Debug, PartialEq, Eq)]
struct Proof {
    layers: Vec<Roles<u32>>,
    logp: Roles<u32>,
    rewards: Vec<u32>,
}

fn bits(scores: Roles<f32>) -> Roles<u32> {
    scores.map(|row| row.into_iter().map(f32::to_bits).collect())
}

fn stock(
    base: &mut LlamaModel,
    policy: &LoraAdapter,
    prm: &LoraAdapter,
    ids: &[u32],
    start: usize,
) -> Result<Proof> {
    let mut logp = [Vec::new(), Vec::new(), Vec::new()];
    let mut layers = vec![[Vec::new(), Vec::new(), Vec::new()]; base.layers.len()];
    let mut blocks = std::mem::take(&mut base.layers).into_iter();
    let mut probabilities = [Vec::new(), Vec::new(), Vec::new()];
    for (layer, outputs) in layers.iter_mut().enumerate() {
        base.layers.extend(blocks.next());
        let n = layer + 1;
        base.config.num_layers = n;
        for (role, source) in [Some(policy), Some(prm), None].into_iter().enumerate() {
            let adapter = source.map(|source| {
                let slots = (0..n)
                    .map(|block| Module::ALL.map(|module| source.get(block, module).cloned()))
                    .collect();
                Arc::new(LoraAdapter::from_lowrank_layers(base, slots))
            });
            let _active = lora::override_adapter(adapter);
            let hidden = base.hidden_states(&ids[..ids.len() - 1])?;
            outputs[role] = hidden.to_bits()?;
            if n == policy.num_layers() {
                let selected = hidden.try_slice(0, start - 1, ids.len() - 1)?;
                let (scores, _) = target_log_probs(base, &selected, &ids[start..], false)?;
                logp[role] = scores.to_bits()?;
                probabilities[role] = scores.to_vec()?;
            }
        }
    }
    let rewards = probabilities[1]
        .iter()
        .zip(&probabilities[2])
        .map(|(&prm, &base)| ops::mul(BETA, ops::sub(prm, base)).to_bits())
        .collect();
    Ok(Proof {
        layers,
        logp,
        rewards,
    })
}

fn check(
    model: &mut LlamaModel,
    stock_base: &mut LlamaModel,
    prm: &LoraAdapter,
    ids: &[u32],
    start: usize,
    generation: u32,
) -> Result<Proof> {
    let policy = model
        .adapter
        .as_ref()
        .ok_or_else(|| rustymetal::Error::Internal("fixture lost its policy adapter".into()))?;
    let expected = stock(stock_base, policy, prm, ids, start)?;
    let sequential = bits(score_triplet_for_verification(
        model, prm, ids, start, generation, None,
    )?);
    assert_eq!(
        sequential,
        expected.logp,
        "sequential logp, width {}",
        ids.len() - 1
    );
    assert_eq!(
        bits(score_triplet_for_verification(
            model,
            prm,
            ids,
            start,
            generation,
            Some([0, 1, 2])
        )?),
        expected.logp,
        "unobserved triplet logp",
    );
    let width = ids.len() - 1;
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let mut layers = Vec::new();
        let [p, r, b] = visit_triplet_for_verification(
            model,
            prm,
            ids,
            start,
            generation,
            Some(order),
            |hidden, offsets| {
                let mut roles = [Vec::new(), Vec::new(), Vec::new()];
                for (role, offset) in roles.iter_mut().zip(offsets) {
                    let row = offset / width;
                    *role = hidden.try_slice(0, row, row + 1)?.to_bits()?;
                }
                layers.push(roles);
                Ok(())
            },
        )?;
        let rewards: Vec<_> = r
            .iter()
            .zip(&b)
            .map(|(&prm, &base)| {
                let delta = ops::sub(prm, base);
                ops::mul(BETA, delta).to_bits()
            })
            .collect();
        let actual = Proof {
            layers,
            logp: bits([p, r, b]),
            rewards,
        };
        assert_eq!(
            actual, expected,
            "device {:?}, width {width}, role order {order:?}",
            model.device
        );
    }
    assert_ne!(expected.logp[0], expected.logp[2]);
    assert_ne!(expected.logp[1], expected.logp[2]);
    assert!(expected.rewards.iter().any(|&reward| reward != 0));
    assert_eq!(model.exec_mode, ExecMode::Fast);
    assert_eq!(model.matmul_impl, MatmulImpl::Fast);
    assert_eq!(model.attn_impl, AttnImpl::Flash);
    assert_eq!(model.checkpoint_every, 1);
    Ok(expected)
}

fn exercise(
    mut model: LlamaModel,
    mut stock_base: LlamaModel,
    cases: &[(Vec<u32>, usize)],
) -> Result<Vec<Proof>> {
    let prm = fixture::adapter(&model, 3, PRM, 61)?;
    let policy = fixture::adapter(&model, 2, POLICY, 17)?;
    policy.install_into(&mut model)?;
    model.exec_mode = ExecMode::Fast;
    model.matmul_impl = MatmulImpl::Fast;
    model.attn_impl = AttnImpl::Flash;
    model.checkpoint_every = 1;
    let mut observed = Vec::new();
    for (ids, start) in cases {
        observed.push(check(&mut model, &mut stock_base, &prm, ids, *start, 1)?);
    }
    let (ids, start) = &cases[0];
    let before = &observed[0];
    let error = score_triplet_for_verification(&mut model, &prm, ids, *start, 1, Some([0, 0, 2]));
    assert!(
        matches!(error, Err(rustymetal::Error::InvalidArgument(msg)) if msg == "invalid sequence adapter bank")
    );
    let bad_slots = (0..model.layers.len())
        .map(|layer| {
            Module::ALL.map(|module| {
                (module == Module::Q)
                    .then(|| prm.get(layer, Module::K))
                    .flatten()
                    .cloned()
            })
        })
        .collect();
    let bad_head = LoraAdapter::from_lowrank_layers(&model, bad_slots);
    let error =
        score_triplet_for_verification(&mut model, &bad_head, ids, *start, 1, Some([0, 1, 2]));
    assert!(
        matches!(error, Err(rustymetal::Error::InvalidArgument(msg)) if msg == "invalid sequence adapter bank")
    );
    model.config.sliding_window = Some(16);
    let error = score_triplet_for_verification(&mut model, &prm, ids, *start, 1, None);
    assert!(
        matches!(error, Err(rustymetal::Error::InvalidArgument(msg)) if msg == "invalid sequence adapter bank")
    );
    model.config.sliding_window = None;

    let device = model.device;
    let policy = model
        .adapter
        .as_mut()
        .ok_or_else(|| rustymetal::Error::Internal("fixture lost its policy adapter".into()))?;
    let index = policy
        .param_names()
        .iter()
        .position(|name| name.ends_with(".v_proj.lora_B.weight"))
        .ok_or_else(|| rustymetal::Error::Internal("fixture policy has no value factor".into()))?;
    let mut leaves = policy.params();
    leaves[index] = leaves[index].try_binary(&Array::scalar(0.5, device)?, BinaryOp::Add)?;
    policy.set_params(leaves)?;
    let after = check(&mut model, &mut stock_base, &prm, ids, *start, 2)?;
    assert_ne!(
        after.logp[0], before.logp[0],
        "same-input policy leaf update"
    );
    assert_eq!(&after.logp[1..], &before.logp[1..]);
    for (earlier, later) in before.layers.iter().zip(&after.layers) {
        assert_eq!(&earlier[1..], &later[1..]);
    }
    assert_eq!(after.rewards, before.rewards);
    observed.push(after);
    Ok(observed)
}

fn device_trial(device: Device, gguf: &std::path::Path) -> Result<Vec<Proof>> {
    let dense = [(65, 23), (153, 5)].map(|(width, start)| {
        let ids = (0..=width).map(|row| ((row * 29) % 80) as u32).collect();
        (ids, start)
    });
    let mut observed = exercise(fixture::model(device)?, fixture::model(device)?, &dense)?;
    let open = || rustymetal::gguf::Gguf::open(gguf, device)?.load_model();
    let header = rustymetal::gguf::parse_header_from_file(gguf)?;
    assert_eq!(
        header.get_usize("tokenizer.ggml.eos_token_id")?,
        Some(prime_gguf::EOS as usize)
    );
    assert_eq!(
        header.get_usize("tokenizer.ggml.padding_token_id")?,
        Some(prime_gguf::PAD as usize)
    );
    assert!(
        header
            .tensors
            .iter()
            .any(|tensor| tensor.ty == rustymetal::gguf::GgmlType::Q8_0)
    );
    // Width 6 crosses the 16-row Exact cutoff on the triplet trunk (18 rows).
    // Width 17 retains every target, crossing it in the selected head too.
    let quant = [(1, 1), (6, 5), (17, 1)].map(|(width, start)| {
        let ids = (0..width)
            .map(|pos| {
                if pos != 0 && pos + 1 == width {
                    prime_gguf::PAD
                } else {
                    pos
                }
            })
            .chain([prime_gguf::EOS])
            .collect();
        (ids, start)
    });
    observed.extend(exercise(open()?, open()?, &quant)?);
    Ok(observed)
}

#[test]
fn exact_triplet_bits() -> Result<()> {
    let path = std::env::temp_dir().join(format!("prime-prefill-{}.gguf", std::process::id()));
    prime_gguf::write(&path)?;
    let run = || {
        let cpu = device_trial(Device::Cpu, &path)?;
        #[cfg(target_os = "macos")]
        assert_eq!(
            device_trial(Device::Gpu, &path)?,
            cpu,
            "CPU/Metal T2 bit parity"
        );
        assert_eq!(cpu.len(), 7);
        Ok(())
    };
    let result = run();
    std::fs::remove_file(path).map_err(|err| rustymetal::Error::Io(err.to_string()))?;
    result
}
