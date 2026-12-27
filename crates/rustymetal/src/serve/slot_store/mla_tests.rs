use crate::{Array, Device, Dtype};
use crate::glm5::model::{Glm5KdaBlock, Glm5Layer, Glm5LayerKind, Glm5Mixer, KdaQkv};
use crate::glm5::mtp::tests::{det_arr, tiny_glm54_model_with_kpool};
use crate::nn::{Linear, RmsNorm};

fn tiny_classic_mla_with_recurrence(dev: Device) -> LlamaModel {
    let mut model = tiny_glm54_model_with_kpool(dev, false, 1);
    let g5 = model.glm5.as_mut().unwrap();
    let Glm5Mixer::Dsa(mla) = &mut g5.layers[0].mixer else { unreachable!() };
    mla.indexer = None;
    mla.share_group = None;

    let d = model.config.hidden_size;
    let lin = |seed, out, inp| Linear::Dense { w: det_arr(seed, &[out, inp], 0.2, 0.0, dev), bias: None };
    let norm = |seed, dim| RmsNorm { weight: det_arr(seed, &[dim], 0.1, 1.0, dev), eps: 1e-5, zc_raw: None };
    let kda = Glm5KdaBlock {
        qkv: KdaQkv::Fused(lin(201, 12, d)),
        conv_weight: det_arr(202, &[12, 2], 0.2, 0.3, dev),
        f_a: lin(203, 4, d),
        f_b: lin(204, 4, 4),
        a_log: det_arr(205, &[1], 0.2, 0.0, dev),
        a_negated: false,
        dt_bias: None,
        beta_proj: lin(206, 1, d),
        g_a: lin(207, 4, d),
        g_b: None,
        out_norm: norm(208, 4),
        o_proj: lin(209, d, 4),
        hk: 1, hv: 1, dk: 4, dv: 4, conv_kernel: 2,
    };
    g5.layers.push(Glm5Layer {
        input_norm: norm(210, d),
        mixer: Glm5Mixer::Kda(Box::new(kda)),
        attn_mhc: None,
        post_attn_norm: norm(211, d),
        mlp: g5.layers[0].mlp.clone(),
        ffn_mhc: None,
    });
    g5.config.layer_types.push(Glm5LayerKind::Kda);
    model.config.num_layers += 1;
    model
}

fn mla_prefix(cache: &KvCache) -> Result<Array> {
    cache.mla_store(0).expect("MLA fixture has a latent prefix").try_slice(2, 0, cache.len())
}

#[test]
fn chunked_forward_failure_restores_original_f32_mla_prefix() -> Result<()> {
    let cfg = KvCacheConfig { prefill_chunk: Some(2), ..Default::default() };
    for dev in [Device::Cpu, Device::Gpu] {
        let model = tiny_classic_mla_with_recurrence(dev);
        let mut legacy = model.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F32), ..cfg })?;
        model.forward(&[1, 3], &mut legacy, true)?.eval()?;
        let mut cache = model.new_cache_with(cfg)?;
        cache.import_shared_prefix(&legacy.export_shared_prefix()?)?;
        drop(legacy); // The outer checkpoint is responsible for preserving the old store.
        let prefix = mla_prefix(&cache)?;
        let f32_bits = prefix.to_bits()?;
        let bf16 = prefix.try_astype(Dtype::BF16)?;
        let bf16_bits = bf16.to_bits()?;
        assert_ne!(f32_bits, bf16.try_astype(Dtype::F32)?.to_bits()?);
        drop(bf16);
        drop(prefix);

        let err = model.forward(&[5, 7, 32], &mut cache, true).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(msg) if msg == "token id 32 >= vocabulary size 32"));
        assert_eq!(cache.len(), 2);
        assert_eq!(mla_prefix(&cache)?.dtype(), Dtype::F32);
        assert_eq!(mla_prefix(&cache)?.to_bits()?, f32_bits);

        model.forward(&[5, 7, 9], &mut cache, true)?.eval()?;
        assert_eq!(cache.len(), 5);
        let prefix = mla_prefix(&cache)?.try_slice(2, 0, 2)?;
        assert_eq!(prefix.dtype(), Dtype::BF16);
        assert_eq!(prefix.to_bits()?, bf16_bits);
    }
    Ok(())
}

#[test]
fn chunked_forward_rejects_mismatched_f16_mla_prefix() -> Result<()> {
    let cfg = KvCacheConfig { prefill_chunk: Some(2), ..Default::default() };
    for dev in [Device::Cpu, Device::Gpu] {
        let model = tiny_classic_mla_with_recurrence(dev);
        let mut f16 = model.new_cache_with(KvCacheConfig { store_dtype: Some(Dtype::F16), ..cfg })?;
        model.forward(&[1, 3], &mut f16, true)?.eval()?;
        let mut cache = model.new_cache_with(cfg)?;
        cache.import_shared_prefix(&f16.export_shared_prefix()?)?;
        drop(f16);
        let prefix = mla_prefix(&cache)?;
        assert_eq!(prefix.dtype(), Dtype::F16);
        let bits = prefix.to_bits()?;
        assert_ne!(bits, prefix.try_astype(Dtype::BF16)?.try_astype(Dtype::F16)?.to_bits()?);
        drop(prefix);

        let err = model.forward(&[5, 7, 9], &mut cache, true).unwrap_err();
        assert!(matches!(err, Error::InvalidArgument(msg)
            if msg == "mla_append: existing latent store dtype F16 does not match append dtype BF16"));
        assert_eq!(cache.len(), 2);
        let prefix = mla_prefix(&cache)?;
        assert_eq!(prefix.dtype(), Dtype::F16);
        assert_eq!(prefix.to_bits()?, bits);
    }
    Ok(())
}

#[test]
fn legacy_classic_mla_default_restore_matches_bf16_replay() -> Result<()> {
    let cfg = KvCacheConfig { prefill_chunk: Some(2), ..Default::default() };
    let f32_cfg = KvCacheConfig { store_dtype: Some(Dtype::F32), ..cfg };
    let tokens = [1, 3, 5, 7, 9];
    for dev in [Device::Cpu, Device::Gpu] {
        let model = tiny_classic_mla_with_recurrence(dev);
        let prefill = |cfg| -> Result<KvCache> {
            let mut cache = model.new_cache_with(cfg)?;
            for chunk in tokens.chunks(2) {
                model.forward(chunk, &mut cache, true)?.eval()?;
            }
            Ok(cache)
        };
        let state_bits = |cache: &KvCache| -> Result<_> {
            let state = cache.linear_state(1).expect("fixture's second layer is recurrent");
            Ok((mla_prefix(cache)?.to_bits()?, state.conv.to_bits()?, state.s.to_bits()?))
        };
        let legacy = prefill(f32_cfg)?;
        let mut fresh = prefill(cfg)?;
        let (_, _, old_recurrent) = state_bits(&legacy)?;
        let (_, _, fresh_recurrent) = state_bits(&fresh)?;
        assert_ne!(old_recurrent, fresh_recurrent);

        let mtp_head = model.glm5.as_ref().unwrap().mtp.as_ref().unwrap();
        let mtp = MtpState::Glm5(mtp_head.new_state(f32_cfg));
        let carry = det_arr(212, &[1, 1, model.config.hidden_size], 0.2, 0.0, dev);
        for (saved_cfg, replay) in [(cfg, true), (f32_cfg, false)] {
            let fp = model_fingerprint(&model, &saved_cfg, "synth-mla")?;
            let (bytes, _) = encode_state(Vec::new(), "slot", &fp, &tokens, &legacy, Some((&mtp, Some(&carry))))?;
            let (mut saved, _) = decode_state(bytes.as_slice(), &fp, &model, saved_cfg, Some(f32_cfg))?;
            assert_eq!(saved.tokens, tokens);
            assert_eq!(saved.mtp.is_none(), replay);
            if replay {
                assert_eq!(mla_prefix(&saved.cache)?.dtype(), Dtype::BF16);
                assert_eq!(state_bits(&saved.cache)?, state_bits(&fresh)?);
                let actual = model.forward(&[11], &mut saved.cache, true)?.to_bits()?;
                let expected = model.forward(&[11], &mut fresh, true)?.to_bits()?;
                assert_eq!(actual, expected);
                assert_eq!(state_bits(&saved.cache)?, state_bits(&fresh)?);
            } else {
                assert_eq!(mla_prefix(&saved.cache)?.dtype(), Dtype::F32);
                assert_eq!(state_bits(&saved.cache)?, state_bits(&legacy)?);
            }
        }
    }
    Ok(())
}
