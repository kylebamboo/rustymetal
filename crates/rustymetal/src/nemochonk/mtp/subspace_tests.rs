use super::tests::tiny_nemochonk_model;
use super::{
    Array, DraftLogitsMode, Dtype, Linear, NemoChonkMoe, NemoChonkMqaLayer, NemoChonkMtpHead,
    PrunedDraftHead, Result, RmsNorm,
};
use crate::Device;

#[test]
fn subspace_nemochonk_full_pruned_and_skip_draft_readout_at_zero_ulp() -> Result<()> {
    use crate::bert::LayerNorm;
    use crate::moe::Experts;
    use crate::nemochonk::{DEFAULT_RELU_CLAMP, NemoChonkDsaIndexer};
    use crate::nn::{Embedding, Projections};
    use crate::steer::bank::{HookPoint, override_readout_rows, test_bank};
    use crate::steer::project_out_subspace;

    let mut model = tiny_nemochonk_model()?;
    let d = model.config.hidden_size;
    let zeros = |shape: &[usize]| {
        Array::from_slice(&vec![0.0f32; shape.iter().product()], shape, Device::Cpu)
    };
    let zeros_bf16 = |shape: &[usize]| zeros(shape)?.try_astype(Dtype::BF16);
    let linear = |out, input| -> Result<Linear> {
        Ok(Linear::Dense {
            w: zeros_bf16(&[out, input])?,
            bias: None,
        })
    };
    model.embed = Embedding::device(
        Linear::Dense {
            w: zeros(&[2, d])?.try_astype(Dtype::BF16)?,
            bias: None,
        },
        false,
    );
    let mut weights = vec![0.0f32; 2 * d];
    weights[0] = 1.0;
    weights[d + 1] = 1.0;
    model.lm_head = Some(Linear::Dense {
        w: Array::from_slice(&weights, &[2, d], Device::Cpu)?.try_astype(Dtype::BF16)?,
        bias: None,
    });
    let shared_norm = model.norm.clone();
    let raw = Array::from_slice(
        &[1.25f32, 2.0, -0.5, 0.75, -2.0, 0.0, 0.5, 0.25],
        &[d],
        Device::Cpu,
    )?;
    let head = NemoChonkMtpHead {
        enorm: shared_norm.clone(),
        hnorm: shared_norm.clone(),
        eh_proj: Linear::Dense {
            w: zeros_bf16(&[d, 2 * d])?,
            bias: Some(raw.clone()),
        },
        attn_norm: shared_norm.clone(),
        mqa: Box::new(NemoChonkMqaLayer {
            qkv: Projections::Separate(vec![linear(8, d)?, linear(4, d)?, linear(4, d)?]),
            wo: linear(d, 8)?,
            indexer: NemoChonkDsaIndexer {
                q_input_norm: LayerNorm {
                    weight: shared_norm.weight.clone(),
                    bias: zeros(&[d])?,
                    eps: 1e-5,
                },
                k_norm: LayerNorm {
                    weight: Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu)?,
                    bias: zeros(&[4])?,
                    eps: 1e-5,
                },
                wq_b: linear(8, d)?,
                wk: linear(4, d)?,
                weights_proj: linear(2, d)?,
                num_heads: 2,
                head_dim: 4,
                top_k: 4,
            },
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
        }),
        ffn_norm: shared_norm.clone(),
        ffn_pre_exp_norm: None,
        moe: Box::new(NemoChonkMoe {
            router: Linear::Dense {
                w: zeros(&[2, d])?,
                bias: None,
            },
            exp_probs_b: zeros(&[2])?,
            latent_down: linear(4, d)?,
            latent_up: linear(d, 4)?,
            routed_norm: RmsNorm::new(Array::from_slice(&[1.0f32; 4], &[4], Device::Cpu)?, 1e-5),
            up: Experts::Dense {
                w: zeros_bf16(&[2, 4, 4])?,
            },
            down: Experts::Dense {
                w: zeros_bf16(&[2, 4, 4])?,
            },
            shared_up: linear(4, d)?,
            shared_down: linear(d, 4)?,
            top_k: 1,
            norm_topk_prob: true,
            scale: 1.0,
            relu_clamp: DEFAULT_RELU_CLAMP,
        }),
        shared_head_norm: shared_norm.clone(),
        from_sidecar: false,
    };
    let prev = zeros(&[1, 1, d])?;
    let raw = raw.try_reshape(&[1, d])?;
    let base = shared_norm.forward(&raw)?;
    let carry_bits = base.to_bits()?;
    let mut axis = vec![0.0f32; d];
    axis[0] = 1.0;
    let basis = Array::from_slice(&axis, &[d, 1], Device::Cpu)?;
    let pruned = PrunedDraftHead::from_linear(model.try_head_linear()?, 256, &[1, 0])?;
    for unemb_fp32 in [true, false] {
        model
            .nemochonk
            .as_mut()
            .unwrap()
            .config
            .unemb_logits_in_fp32 = unemb_fp32;
        let (_, off) = head.forward_step(&model, &prev, &[0], None, true)?;
        for hook in [HookPoint::ReadoutPreNorm, HookPoint::ReadoutPostNorm] {
            let overlay = test_bank(d, Device::Cpu, hook).select(&[(1, 0.75)])?;
            let projected = match hook {
                HookPoint::ReadoutPreNorm => {
                    shared_norm.forward(&project_out_subspace(&raw, &basis, 0.75)?)?
                }
                _ => project_out_subspace(&base, &basis, 0.75)?,
            };
            let input = if unemb_fp32 {
                projected
            } else {
                projected.try_astype(Dtype::BF16)?
            };
            let expected = model.try_head_linear()?.forward(&input)?;
            assert_ne!(expected.to_bits()?, off.as_ref().unwrap().to_bits()?);
            {
                let _overlay = overlay.override_readout()?;
                let (carry, full) = head.forward_step(&model, &prev, &[0], None, true)?;
                assert_eq!(carry.to_bits()?, carry_bits);
                assert_eq!(full.unwrap().to_bits()?, expected.to_bits()?);
                let (carry, shortlist) = head.forward_step_with_head(
                    &model,
                    &prev,
                    &[0],
                    None,
                    DraftLogitsMode::Pruned(&pruned),
                )?;
                assert_eq!(carry.to_bits()?, carry_bits);
                assert_eq!(
                    shortlist.unwrap().to_bits()?,
                    pruned
                        .forward_with(&input, model.effective_matmul())?
                        .to_bits()?
                );
            }
            // A two-row scope would fail on this one-row draft if Skip tried to read it.
            let _overlay = override_readout_rows(&[(2, overlay)])?;
            let (carry, skipped) = head.forward_step(&model, &prev, &[0], None, false)?;
            assert_eq!(carry.to_bits()?, carry_bits);
            assert!(skipped.is_none());
        }
    }
    Ok(())
}
