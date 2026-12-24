use super::*;
use reference::check::{assert_max_diff_le, max_finite_f32};
use rustymetal::kvcache::{KvCache, swa_ring_rows};
use rustymetal::ExecMode;

fn prefill(model: &LlamaModel, cfg: KvCacheConfig, prefix: &[u32]) -> KvCache {
    let mut cache = model.new_cache_with(cfg).unwrap();
    for chunk in prefix.chunks(256) {
        model.forward(chunk, &mut cache, true).unwrap().eval().unwrap();
    }
    cache
}

#[test]
fn muse_swa_wrapped_gated_decode_mq_prefill_and_normalized_hidden() {
    let p = TmpPath::new("rustymetal_muse", "swa_wrap.gguf");
    write_synth_muse_gguf(&p, &SynthMuseOpts { quant_q8: false, weight_bf16: true, head_dim: 64, ..Default::default() });
    let mut model = Gguf::open(&p, Device::Gpu).unwrap().load_model().unwrap();
    let cfg = KvCacheConfig { prefill_chunk: Some(256), ..Default::default() };
    let ring = swa_ring_rows(3, cfg.prefill_chunk);
    let prefix: Vec<_> = (0..=2 * ring).map(|i| ((i * 7 + i / 67) % 58) as u32).collect();
    for mode in [ExecMode::Exact, ExecMode::Fast] {
        model.exec_mode = mode;
        let mut wrap = prefill(&model, cfg, &prefix);
        let mut flat = prefill(&model, KvCacheConfig { prefill_chunk: Some(4096), ..cfg }, &prefix);
        assert_eq!(wrap.stores(0).unwrap().0.shape()[2], ring);
        assert!(wrap.stores(3).unwrap().0.shape()[2] >= prefix.len());
        for t in [1, 5, 15, 16, 32] {
            let toks = &prefix[..t];
            let a = model.forward(toks, &mut wrap, false).unwrap();
            let b = model.forward(toks, &mut flat, false).unwrap();
            if mode == ExecMode::Exact {
                assert_eq!(a.to_bits().unwrap(), b.to_bits().unwrap(), "Tq={t}");
            } else {
                let want = b.to_vec().unwrap();
                let peak = max_finite_f32(want.iter().map(|v| v.abs()));
                assert_max_diff_le(&a.to_vec().unwrap(), &want, 0.05 * peak, "Muse SWA ring");
            }
        }
    }
    model.exec_mode = ExecMode::Exact;
    let mut cache = model.new_cache_with(KvCacheConfig { store_dtype: Some(model.activation_dtype()), ..cfg }).unwrap();
    cache.set_mtp_capture(true);
    let toks = &prefix[..16];
    model.forward(toks, &mut cache, true).unwrap().eval().unwrap();
    let captured = cache.take_mtp_hidden().unwrap();
    let want = model.norm.forward(&model.hidden_states(toks).unwrap()).unwrap();
    assert_eq!(captured.to_bits().unwrap(), want.to_bits().unwrap());
}
