use super::*;
use crate::Device;
use reference::linalg::dot_chain;
use reference::norm::{rms_norm_row, softmax_row};
use reference::ops::{add, mul};

#[test]
fn deepseek41_ratio_two_odd_chunk_511_plus_513_and_reference() -> Result<()> {
    let identity = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let inputs: Vec<f32> = (0..4096).map(|i| mul((i % 15) as f32, 0.125)).collect();
    let config = Config {
        hidden_size: 4,
        num_layers: 1,
        num_heads: 1,
        num_kv_heads: 1,
        head_dim: 4,
        intermediate_size: 4,
        vocab_size: 8,
        rms_norm_eps: 1e-5,
        rope_theta: 10000.0,
        rope_scaling: crate::rope::Scaling::None,
        tie_word_embeddings: None,
        quantization: None,
        moe: None,
        hybrid: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
        sliding_window: None,
    };
    let topology = Topology {
        window: 128,
        rope_dim: 2,
        compressed_base: 40000.0,
        compressed_scaling: crate::rope::Scaling::None,
        index_heads: 1,
        index_dim: 4,
        index_top_k: 128,
        candidate: None,
        hc: 2,
        hc_iters: 3,
        hc_eps: 1e-6,
        layers: Vec::new(),
        image_id: None,
    };
    let mut cpu = None;
    for dev in [Device::Cpu, Device::Gpu] {
        let linear = Linear::Dense {
            w: Array::from_slice(&identity, &[4, 4], dev)?,
            bias: None,
        };
        let norm = RmsNorm {
            weight: Array::from_slice(&[1.0; 4], &[4], dev)?,
            eps: config.rms_norm_eps,
            zc_raw: None,
        };
        let cmp = Compressor {
            value: linear.clone(),
            gate: Some(linear.clone()),
            norm: norm.clone(),
            index_k: linear,
            index_norm: norm,
        };
        let input = Array::from_slice(&inputs, &[1024, 4], dev)?;
        let span = |offset, tokens| Span {
            offset,
            tokens,
            config: &config,
            topology: &topology,
            device: dev,
            mm: MatmulImpl::Exact,
        };

        let mut one = LayerState::default();
        cmp.append(&input, &span(0, 1024), 2, &mut one)?;
        let all = one
            .compressed
            .ok_or_else(|| Error::Internal("missing compressed rows".into()))?
            .to_bits()?;
        let mut two = LayerState::default();
        cmp.append(&input.try_slice(0, 0, 511)?, &span(0, 511), 2, &mut two)?;
        assert_eq!(two.compressed.as_ref().map(|v| v.shape()[0]), Some(255));
        assert!(two.pending.is_some());
        cmp.append(&input.try_slice(0, 511, 1024)?, &span(511, 513), 2, &mut two)?;
        assert!(two.pending.is_none());
        assert_eq!(
            two.compressed
                .ok_or_else(|| Error::Internal("missing chunked rows".into()))?
                .to_bits()?,
            all
        );

        let lifted: Vec<f32> = (0..4)
            .map(|i| {
                let a = inputs[i];
                let b = inputs[4 + i];
                let w = softmax_row(&[a, b]);
                add(mul(a, w[0]), mul(b, w[1]))
            })
            .collect();
        let expected: Vec<u32> = rms_norm_row(&lifted, &[1.0; 4], config.rms_norm_eps)
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(all[..4], expected);
        if let Some(ref bits) = cpu {
            assert_eq!(&all, bits);
        } else {
            cpu = Some(all);
        }
    }
    Ok(())
}

#[test]
fn deepseek41_candidate_newest_pin_restricts_and_orders_rows() -> Result<()> {
    for dev in [Device::Cpu, Device::Gpu] {
        let scores = Array::from_slice(&[100.0, 200.0, 300.0, 400.0, -1.0, -2.0, -3.0], &[7], dev)?;
        let blocks = candidate_blocks(
            &scores,
            Candidate {
                source: 0,
                block: 3,
                top_k: 2,
            },
            7,
        )?;
        assert_eq!(blocks.to_bits()?, [1, 2]);
        assert_eq!(select(&scores, 2, Some((&blocks, 3)))?.to_bits()?, [3, 4]);
        assert_eq!(select(&scores, 2, None)?.to_bits()?, [2, 3]);
    }
    Ok(())
}

#[test]
fn deepseek41_vo_rope_and_sink_union_matches_reference() -> Result<()> {
    let q = [1.0, 2.0, -1.0, 3.0];
    let keys = [0.0, 1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0];
    let expected = {
        let score = |row: usize| mul(0.5, dot_chain(4, |k| q[k], |k| keys[4 * row + k]));
        let probs = softmax_row(&[score(0), score(1), 8.0]);
        // The arrays below use cos=0 and sin=1, so inverse NeoX maps (u,v) -> (v,-u).
        let x: Vec<f32> = (0..4)
            .map(|col| dot_chain(2, |k| probs[k], |k| keys[4 * k + col]))
            .collect();
        [x[0], x[1], x[3], -x[2]].map(f32::to_bits)
    };
    for dev in [Device::Cpu, Device::Gpu] {
        let q = Array::from_slice(&q, &[1, 4], dev)?;
        let kv = Array::from_slice(&keys, &[2, 4], dev)?;
        let sin = Array::from_slice(&[1.0], &[1, 1], dev)?;
        let cos = Array::from_slice(&[0.0], &[1, 1], dev)?;
        let out = attend(
            &q,
            &kv,
            &Array::from_slice(&[8.0], &[1, 1], dev)?,
            &Array::scalar(0.5, dev)?,
        )?;
        assert_eq!(rotate(&out, &cos, &sin.try_neg()?, 2)?.to_bits()?, expected);
    }
    Ok(())
}
