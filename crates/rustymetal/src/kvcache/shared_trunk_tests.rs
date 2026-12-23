use super::*;
use crate::alloc::{self, fault};
use crate::nn::{Config, LlamaModel, Weights};
use crate::serve::radix::RadixPrefixCache;
use crate::{Device, Dtype, ExecMode};
use reference::rng::Rng;
use std::collections::{HashMap, HashSet};

fn tiny_f16_gqa_model(layers: usize, head_dim: usize, h: usize, hkv: usize, dev: Device) -> LlamaModel {
    let (v, d, f) = (64, h * head_dim, h * head_dim);
    let mut r = Rng::new(0x003a_0513);
    let mut w = HashMap::new();
    let mut add = |name: String, shape: &[usize], scale: f32, center: f32| {
        let vals: Vec<f32> = (0..shape.iter().product()).map(|_| center + r.uniform(-scale, scale)).collect();
        w.insert(name, Array::from_slice(&vals, shape, dev).unwrap().try_astype(Dtype::F16).unwrap());
    };
    add("model.embed_tokens.weight".into(), &[v, d], 0.25, 0.0);
    add("model.norm.weight".into(), &[d], 0.0, 1.0);
    for i in 0..layers {
        add(format!("model.layers.{i}.input_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.post_attention_layernorm.weight"), &[d], 0.0, 1.0);
        add(format!("model.layers.{i}.self_attn.q_proj.weight"), &[h * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.k_proj.weight"), &[hkv * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.v_proj.weight"), &[hkv * head_dim, d], 0.12, 0.0);
        add(format!("model.layers.{i}.self_attn.o_proj.weight"), &[d, h * head_dim], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.gate_proj.weight"), &[f, d], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.up_proj.weight"), &[f, d], 0.12, 0.0);
        add(format!("model.layers.{i}.mlp.down_proj.weight"), &[d, f], 0.12, 0.0);
    }
    let cfg = Config {
        vocab_size: v,
        hidden_size: d,
        num_layers: layers,
        num_heads: h,
        num_kv_heads: hkv,
        head_dim,
        intermediate_size: f,
        rms_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        rope_scaling: Default::default(),
        tie_word_embeddings: Some(true),
        quantization: None,
        sliding_window: None,
        hybrid: None,
        moe: None,
        language_model_prefix: false,
        layer_attn: None,
        attn_temp_scale: None,
    };
    LlamaModel::from_weights(cfg, &Weights::from_arrays(w), dev).unwrap()
}

#[test]
fn shared_trunk_release_exclusive_skip_and_alloc_fault_rollback() {
    let dev = Device::Gpu;
    let mut model = tiny_f16_gqa_model(2, 64, 4, 2, dev);
    model.exec_mode = ExecMode::Exact;
    let prefix: Vec<u32> = (0..140u32).map(|i| (i * 7 + 3) % 60).collect();

    let mut base = model.new_cache();
    model.forward(&prefix, &mut base, true).unwrap().eval().unwrap();
    let shared = base.export_shared_prefix().unwrap();

    // 1. Insert into RadixPrefixCache, fork into slot cache, confirm release_exclusive skips shared trunk
    //    and trunk bits remain immutable across sibling appends.
    let mut radix = RadixPrefixCache::new_with_limits(8, Some(8), Some(256 * 1024 * 1024));
    radix.insert(prefix.clone(), shared.clone(), None, 1, &Default::default());
    let mut slot = model.new_cache();
    slot.import_shared_prefix(&shared).unwrap();
    assert!(slot.has_shared_trunk());
    assert_eq!(slot.shared_trunk_len(), prefix.len());
    let trunk_bits_before = slot.shared_trunk_layer_bits_for_test(0).unwrap().unwrap();
    assert!(
        !radix.release_exclusive_stateless_entry(&prefix, &slot),
        "release_exclusive_stateless_entry MUST skip caches carrying SharedKvTrunk"
    );

    // Reference next logits (unshared contiguous).
    let next_toks = [11u32, 17, 23];
    let mut ref_cache = model.new_cache();
    model.forward(&prefix, &mut ref_cache, true).unwrap().eval().unwrap();
    let want_bits = model.forward(&next_toks, &mut ref_cache, true).unwrap().to_bits().unwrap();

    // 2. Inject alloc::fault during forward on shared-trunk slot -> rollback must restore
    //    (shared_trunk, trunk_len, len) cleanly so subsequent Exact forward is 0-ULP!
    struct ClearFault;
    impl Drop for ClearFault {
        fn drop(&mut self) {
            fault::clear();
        }
    }
    let mut hit_err = false;
    for n in 1..=80usize {
        let mut probe = model.new_cache();
        probe.import_shared_prefix(&shared).unwrap();
        let res = {
            let _g = ClearFault;
            fault::fail_after(n);
            model.forward(&next_toks, &mut probe, true).and_then(|a| {
                a.eval()?;
                Ok(a)
            })
        };
        if res.is_err() {
            hit_err = true;
            assert!(probe.has_shared_trunk(), "fault #{n}: rollback must preserve shared_trunk");
            assert_eq!(probe.shared_trunk_len(), prefix.len(), "fault #{n}: rollback must preserve trunk_len");
            assert_eq!(probe.len(), prefix.len(), "fault #{n}: rollback must restore len");
            let after_bits = model.forward(&next_toks, &mut probe, true).unwrap().to_bits().unwrap();
            assert_eq!(after_bits, want_bits, "fault #{n}: post-rollback Exact forward must be 0-ULP");
            break;
        }
    }
    assert!(hit_err, "alloc::fault must trigger at least one rollback on shared-trunk forward");

    // 2b. Mid-update alloc::fault on an ALREADY-POPULATED private tail (prefix + 3 tail tokens ->
    //     fault on the next 3 tokens -> rollback preserves trunk + existing 3 tail tokens and yields
    //     0-ULP Exact logits on retry). Also verify `deep_clone_for_tests` preserves `[trunk, tail]`.
    let tail2_toks = [31u32, 37, 43];
    let want_tail2_bits = model.forward(&tail2_toks, &mut ref_cache, true).unwrap().to_bits().unwrap();
    let mut hit_tail_err = false;
    for n in 1..=80usize {
        let mut probe = model.new_cache();
        probe.import_shared_prefix(&shared).unwrap();
        model.forward(&next_toks, &mut probe, true).unwrap().eval().unwrap();
        assert_eq!(probe.len(), prefix.len() + next_toks.len());
        let res = {
            let _g = ClearFault;
            fault::fail_after(n);
            model.forward(&tail2_toks, &mut probe, true).and_then(|a| {
                a.eval()?;
                Ok(a)
            })
        };
        if res.is_err() {
            hit_tail_err = true;
            assert!(probe.has_shared_trunk(), "tail fault #{n}: rollback must preserve shared_trunk");
            assert_eq!(probe.shared_trunk_len(), prefix.len(), "tail fault #{n}: rollback must preserve trunk_len");
            assert_eq!(
                probe.len(),
                prefix.len() + next_toks.len(),
                "tail fault #{n}: rollback must restore pre-step len"
            );
            let after_bits = model.forward(&tail2_toks, &mut probe, true).unwrap().to_bits().unwrap();
            assert_eq!(after_bits, want_tail2_bits, "tail fault #{n}: post-rollback Exact forward must be 0-ULP");
            break;
        }
    }
    assert!(hit_tail_err, "alloc::fault must trigger rollback on populated private tail");

    // 3. Sibling appends leave trunk bits 100% immutable, `deep_clone_for_tests` preserves `[trunk, tail]`,
    //    and unique bytes stay deduplicated.
    let got_bits = model.forward(&next_toks, &mut slot, true).unwrap().to_bits().unwrap();
    assert_eq!(got_bits, want_bits);
    assert_eq!(slot.shared_trunk_layer_bits_for_test(0).unwrap().unwrap(), trunk_bits_before);
    let mut cloned = slot.deep_clone_for_tests().unwrap();
    assert_eq!(cloned.len(), slot.len());
    let cloned_tail2_bits = model.forward(&tail2_toks, &mut cloned, true).unwrap().to_bits().unwrap();
    assert_eq!(cloned_tail2_bits, want_tail2_bits, "deep_clone_for_tests must preserve [trunk, tail]");
    drop(cloned);
    let mut seen = HashSet::new();
    let u1 = slot.add_unique_bytes(&mut seen);
    assert!(u1 > 0);
    drop(slot);
    drop(radix);
    drop(shared);
    drop(base);
    drop(ref_cache);
    alloc::clear_cache();
}
