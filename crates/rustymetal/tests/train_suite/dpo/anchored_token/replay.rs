//! Literal chunk backward oracles for packed scoring and a side-isolated APO fixture.

use super::{
    Array, D, Device, Dtype, Linear, V, bits, build_pref_model, literal_scores, target_log_probs,
    vjp,
};
use rustymetal::BinaryOp;
use rustymetal::dpo::{DpoConfig, PreferenceBatch, PreferencePair, preference_batch_loss};
use rustymetal::grad::value_and_grad;
use rustymetal::nn::{LlamaModel, Weights};

pub(super) fn large_tie_and_edges(dev: Device) -> Vec<Vec<u32>> {
    let mut model = build_pref_model(false, dev);
    model.norm.weight = model.norm.weight.try_astype(Dtype::F32).unwrap();
    let h = Array::from_slice(&[0.0; D * 4], &[4, D], dev).unwrap();
    let w = Array::from_slice(
        &(0..D * 2)
            .map(|i| (i % 13) as f32 * 0.125)
            .collect::<Vec<_>>(),
        &[2, D],
        dev,
    )
    .unwrap();
    let mut all = Vec::new();
    for (bias, expected) in [
        (
            [16_777_216.0; 2],
            Some((
                (-reference::math::log_f32(2.0)).to_bits(),
                16_777_216.0f32.to_bits(),
            )),
        ),
        (
            [-0.0, f32::from_bits(1)],
            Some((
                (-reference::math::log_f32(2.0)).to_bits(),
                reference::math::log_f32(2.0).to_bits(),
            )),
        ),
        (
            [-f32::INFINITY; 2],
            Some((
                reference::fp::CANONICAL_NAN_F32,
                f32::NEG_INFINITY.to_bits(),
            )),
        ),
        ([0.0, f32::INFINITY], None),
        ([0.0, f32::from_bits(0x7f88_0000)], None),
    ] {
        model.lm_head = Some(Linear::Dense {
            w: w.clone(),
            bias: Some(Array::from_slice(&bias, &[2], dev).unwrap()),
        });
        let ids = [0, 1, 0, 1];
        let [p, lse, dh] = literal_chunk_hidden_vjp(&model, &h, &ids);
        if let Some((p_bits, lse_bits)) = expected {
            assert_eq!(p, vec![p_bits; ids.len()]);
            assert_eq!(lse, vec![lse_bits; ids.len()]);
        }
        all.extend([p, lse, dh]);
    }
    all
}

pub(super) fn dense_active_head(
    dev: Device,
    weight_dtype: Dtype,
    bias_dtype: Dtype,
) -> Vec<Vec<u32>> {
    let mut model = build_pref_model(false, dev);
    model.norm.weight = model.norm.weight.try_astype(Dtype::F32).unwrap();
    let w = Array::from_slice(
        &(0..V * D)
            .map(|i| (i % 9) as f32 / 32.0)
            .collect::<Vec<_>>(),
        &[V, D],
        dev,
    )
    .unwrap();
    let bias = Array::from_slice(
        &(0..V).map(|i| (i % 5) as f32 / 8.0).collect::<Vec<_>>(),
        &[V],
        dev,
    )
    .unwrap();
    let w = w.try_astype(weight_dtype).unwrap();
    let bias = bias.try_astype(bias_dtype).unwrap();
    let wide_w = w.try_astype(Dtype::F32).unwrap();
    let wide_b = bias.try_astype(Dtype::F32).unwrap();
    let h = Array::from_slice(
        &(0..5 * D)
            .map(|i| (i % 7) as f32 / 16.0)
            .collect::<Vec<_>>(),
        &[5, D],
        dev,
    )
    .unwrap();
    let ids = [0, 1, 4, 8, 2];
    let seed = Array::from_slice(&[0.25, -0.5, 0.125, 1.0, -0.75], &[5], dev).unwrap();
    model.lm_head = Some(Linear::Dense {
        w: w.clone(),
        bias: Some(bias.clone()),
    });
    let (_, actual) = vjp(
        |p| {
            let (logp, lse) = target_log_probs(&model, &p[0], &ids, true)?;
            Ok(vec![logp, lse.unwrap()])
        },
        &[h.clone(), w.clone(), bias.clone()],
        &[seed.clone(), seed.try_neg().unwrap()],
    )
    .unwrap();

    let mut dh = Vec::new();
    let mut projection = None::<[Array; 2]>;
    for (lo, hi) in [(0, 3), (3, 5)] {
        let idx = Array::from_indices(&ids[lo..hi], &[hi - lo], dev).unwrap();
        let seed = seed.try_slice(0, lo, hi).unwrap();
        let (_, g) = vjp(
            |p| {
                let nh = model
                    .norm
                    .forward(&p[0])?
                    .try_astype(weight_dtype)?
                    .try_astype(Dtype::F32)?;
                let logits = nh
                    .try_matmul(&p[1].try_t()?)?
                    .try_binary(&p[2], BinaryOp::Add)?;
                literal_scores(&logits, &idx, true, true)
            },
            &[
                h.try_slice(0, lo, hi).unwrap(),
                wide_w.clone(),
                wide_b.clone(),
            ],
            &[seed.clone(), seed.try_neg().unwrap()],
        )
        .unwrap();
        dh.push(g[0].clone());
        projection = Some(match projection {
            None => [g[1].clone(), g[2].clone()],
            Some([dw, db]) => [
                dw.try_binary(&g[1], BinaryOp::Add).unwrap(),
                db.try_binary(&g[2], BinaryOp::Add).unwrap(),
            ],
        });
    }
    let [dw, db] = projection.unwrap();
    let dw = dw.try_astype(weight_dtype).unwrap();
    let db = db.try_astype(bias_dtype).unwrap();
    let dx = Array::try_concatenate(&dh.iter().collect::<Vec<_>>(), 0).unwrap();
    let expected: Vec<_> = [&dx, &dw, &db].into_iter().map(bits).collect();
    assert_eq!(actual.iter().map(bits).collect::<Vec<_>>(), expected);
    expected
}

// Replay slices both cotangents and the input at exactly the production chunk boundaries.
fn literal_chunk_hidden_vjp(model: &LlamaModel, h: &Array, ids: &[u32; 4]) -> [Vec<u32>; 3] {
    let dev = model.device;
    let seeds = [
        Array::from_slice(&[0.25, -0.5, 0.125, -0.75], &[4], dev).unwrap(),
        Array::from_slice(&[0.125, -0.125, 0.25, 0.75], &[4], dev).unwrap(),
    ];
    let (actual, hidden_grad) = vjp(
        |p| {
            let (logp, lse) = target_log_probs(model, &p[0], ids, true)?;
            Ok(vec![logp, lse.unwrap()])
        },
        std::slice::from_ref(h),
        &seeds,
    )
    .unwrap();
    let mut literal: [Vec<u32>; 3] = std::array::from_fn(|_| Vec::new());
    for (lo, hi) in [(0, 3), (3, 4)] {
        let idx = Array::from_indices(&ids[lo..hi], &[hi - lo], dev).unwrap();
        let chunk_seeds = seeds
            .each_ref()
            .map(|seed| seed.try_slice(0, lo, hi).unwrap());
        let (chunk_scores, chunk_grad) = vjp(
            |p| {
                let logits = model.logits_from_hidden(&p[0])?.try_astype(Dtype::F32)?;
                literal_scores(&logits, &idx, true, true)
            },
            &[h.try_slice(0, lo, hi).unwrap()],
            &chunk_seeds,
        )
        .unwrap();
        for (all, chunk) in literal
            .iter_mut()
            .zip(chunk_scores.iter().chain(&chunk_grad))
        {
            all.extend(bits(chunk));
        }
    }
    assert_eq!(bits(&actual[0]), literal[0]);
    assert_eq!(bits(&actual[1]), literal[1]);
    assert_eq!(bits(&hidden_grad[0]), literal[2]);
    literal
}

pub(super) fn mixed_projection(dev: Device) -> Vec<Vec<u32>> {
    let mut model = build_pref_model(false, dev);
    let Some(Linear::Dense { w, .. }) = model.lm_head.take() else {
        panic!("expected dense head fixture");
    };
    let norm = model.norm.weight.clone();
    let h = Array::from_slice(
        &(0..4 * D)
            .map(|i| (i % 11) as f32 * 0.1 - 0.4)
            .collect::<Vec<_>>(),
        &[4, D],
        dev,
    )
    .unwrap();
    let bias = Array::from_slice(
        &(0..V).map(|i| (i % 7) as f32 * 0.031).collect::<Vec<_>>(),
        &[V],
        dev,
    )
    .unwrap();
    let mut result = Vec::new();
    for dt in [Dtype::BF16, Dtype::F16] {
        model.norm.weight = norm.try_astype(Dtype::F32).unwrap();
        let w = w.try_astype(dt).unwrap();
        model.lm_head = Some(Linear::Dense {
            w: w.clone(),
            bias: None,
        });
        result.extend(literal_chunk_hidden_vjp(&model, &h, &[1, 2, 3, 4]));
        // Independently test bias cast with matching hidden/projection dtypes and a narrow output.
        model.norm.weight = norm.try_astype(dt).unwrap();
        model.lm_head = Some(Linear::Dense {
            w,
            bias: Some(bias.clone()),
        });
        result.extend(literal_chunk_hidden_vjp(
            &model,
            &h.try_astype(dt).unwrap(),
            &[1, 2, 3, 4],
        ));
    }
    result
}

pub(super) fn apo_anchor_slopes(dev: Device) -> Vec<Vec<u32>> {
    let mut cfg = build_pref_model(false, dev).config;
    cfg.num_layers = 0;
    cfg.vocab_size = 5;
    cfg.rms_norm_eps = 0.0;
    let mut embed = [0.0; 5 * D];
    // The two first completion tokens and the shared prompt have disjoint feature supports.
    for (id, start) in [(0, 0), (1, 8), (4, 16)] {
        embed[id * D + start..id * D + start + 8].fill(1.0);
    }
    let w = Array::from_slice(&[0.0; 2 * D], &[2, D], dev).unwrap();
    let weights = Weights::from_arrays(
        [
            (
                "model.embed_tokens.weight".into(),
                Array::from_slice(&embed, &[5, D], dev).unwrap(),
            ),
            (
                "model.norm.weight".into(),
                Array::from_slice(&[1.0; D], &[D], dev).unwrap(),
            ),
            ("lm_head.weight".into(), w.clone()),
        ]
        .into_iter()
        .collect(),
    );
    let model = LlamaModel::from_weights(cfg, &weights, dev).unwrap();
    let batch =
        PreferenceBatch::single(PreferencePair::new(1, vec![4, 0, 0], vec![4, 1, 0]).unwrap())
            .unwrap();
    let nll = reference::ops::mul(2.0, reference::math::log_f32(2.0));
    let nll = Array::from_slice(&[nll], &[1], dev).unwrap();
    let (loss, grad) = value_and_grad(
        |_| {
            preference_batch_loss(
                &model,
                &batch,
                &DpoConfig::apo_down(1.0),
                Some((&nll, &nll)),
            )
        },
        &[w],
    )
    .unwrap();
    // Each private head coordinate changes only its side's final logp, with unit derivative:
    // the normalized hidden value is 2 and the target logp derivative at tied logits is 0.5.
    let slopes = bits(&grad[0]);
    assert_eq!(bits(&loss), [0]);
    assert_eq!(slopes[0], 0.0f32.to_bits(), "chosen logp slope");
    assert_eq!(slopes[8], 0.25f32.to_bits(), "rejected logp slope");
    vec![bits(&loss), slopes]
}
