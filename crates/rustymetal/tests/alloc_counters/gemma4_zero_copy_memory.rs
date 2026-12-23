#![allow(clippy::unwrap_used, clippy::expect_used)] // test code
//! Multi-shard BF16 Gemma 4 safetensors residency under `--low-mem` (256 MiB pool):
//! `docs/FP_CONTRACT_GEMMA4.md` §5 Invariant 4. A synthetic 2-shard checkpoint (dense + 4E MoE)
//! loads with `weight_bytes_split().0 == 0` (all BF16 weights mapped, none copied), zero shard
//! heap copies in the allocator's owned counter, and releases everything on drop.
//!
//! Its own test binary: these assertions read the process-wide allocator counters, which other
//! tests running in parallel threads would disturb; the test takes `SERIAL`.

#[path = "../support/gemma4_safetensors.rs"]
mod g4st;
#[allow(unused_imports)]
pub(crate) use crate::tmp_path;

use rustymetal::moe::Experts;
use rustymetal::nn::{FeedForward, LlamaModel, Projections};
use rustymetal::{Array, Device, Dtype, alloc};
use tmp_path::TmpPath;

static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Restores the previous allocator cache cap (the `--low-mem` flag is a 256 MiB pool).
struct CapGuard(usize);

impl Drop for CapGuard {
    fn drop(&mut self) {
        alloc::clear_cache();
        alloc::set_max_cached_bytes(self.0);
    }
}

fn arr_bits(a: &Array) -> Vec<u32> {
    a.to_bits().unwrap()
}

fn ex_w(e: &Experts) -> Array {
    match e {
        Experts::Dense { w } => w.clone(),
        _ => panic!("expected dense experts"),
    }
}

#[test]
fn low_mem_multi_shard_bf16_gemma4_loads_with_zero_owned_weight_bytes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = SERIAL.lock().unwrap();
    let tmp = TmpPath::dir("rustymetal_gemma4_mem", "lowmem");
    g4st::write_checkpoint(&tmp);
    // Fixture byte totals before the baseline snapshot (`tensors()` allocates CPU arrays).
    let want_mapped = g4st::expected_mapped_bytes();
    let raw = g4st::raw_weight_bytes();
    assert_eq!(want_mapped, g4st::TENSOR_COUNT * g4st::PAGE_BUCKET);
    assert!(raw > 0 && raw <= want_mapped);
    alloc::clear_cache();
    let (owned0, mapped0, live0) = (alloc::owned_bytes(), alloc::mapped_bytes(), alloc::live_bytes());
    let prev = alloc::max_cached_bytes();
    let _cap = CapGuard(prev);
    alloc::set_max_cached_bytes(256 << 20);

    let mut per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.activation_dtype(), Dtype::BF16, "{dev:?}");
        assert!(m.is_dense_float(), "{dev:?}");
        assert_eq!(m.weight_kind_summary(), "bf16 dense", "{dev:?}");
        // owned == 0: every BF16 weight (and the F32 scale/router tensors) is a mapped view
        assert_eq!(m.weight_bytes_split(), (0, want_mapped), "{dev:?}");
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: shard bytes copied into anonymous memory");
        let mapped_delta = alloc::mapped_bytes() - mapped0;
        assert!(mapped_delta >= raw as isize, "{dev:?}: mapped delta {mapped_delta} < raw {raw}");
        for i in 0..g4st::L {
            let attn = m.layers[i].attn().unwrap();
            match &attn.qkv {
                Projections::Separate(ls) => {
                    assert_eq!(ls.len(), if i == 0 { 3 } else { 2 }, "{dev:?} layer {i} qkv");
                }
                _ => panic!("layer {i} qkv is not Separate ({dev:?})"),
            }
            match &m.layers[i].mlp {
                FeedForward::Dense(mlp) => match &mlp.gate_up {
                    Projections::Separate(ls) => assert_eq!(ls.len(), 2, "{dev:?} layer {i} gate_up"),
                    _ => panic!("layer {i} gate_up is not Separate ({dev:?})"),
                },
                _ => panic!("layer {i} FFN is not dense ({dev:?})"),
            }
            let moe = m.gemma4.as_ref().unwrap().layers[i].moe.as_ref().unwrap();
            let gate = ex_w(&moe.gate_exps);
            let up = ex_w(&moe.up_exps);
            let down = ex_w(&moe.down_exps);
            assert_eq!(gate.shape(), &[g4st::E, g4st::I_MOE, g4st::D]);
            assert_eq!(gate.strides(), &[2 * (g4st::I_MOE * g4st::D) as isize, g4st::D as isize, 1], "{dev:?} layer {i}");
            assert_eq!(up.strides(), gate.strides(), "{dev:?} layer {i}");
            assert_eq!(up.offset(), gate.offset() + g4st::I_MOE * g4st::D, "{dev:?} layer {i}");
            assert_eq!(down.shape(), &[g4st::E, g4st::D, g4st::I_MOE]);
            assert_eq!(down.strides(), &[(g4st::D * g4st::I_MOE) as isize, g4st::I_MOE as isize, 1], "{dev:?} layer {i}");
        }
        let logits = m.logits_from_hidden(&m.hidden_states(&g4st::TOKENS).unwrap()).unwrap();
        per_dev.push(arr_bits(&logits));
        drop(logits);
        drop(m);
        alloc::clear_cache();
        assert_eq!(alloc::live_bytes(), live0, "{dev:?}: live bytes not restored");
        assert_eq!(alloc::mapped_bytes(), mapped0, "{dev:?}: mapped windows held after drop");
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: owned bytes held after drop");
    }
    assert_eq!(per_dev[0], per_dev[1], "low-mem Gemma 4 logits GPU != CPU");
}

#[test]
fn low_mem_multi_shard_bf16_gemma4_ple_kvshare_window_barrier_and_zero_owned_bytes() {
    let _telemetry_guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let _g = SERIAL.lock().unwrap();
    let tmp = TmpPath::dir("rustymetal_gemma4_mem", "ple_barrier");
    std::fs::create_dir_all(&tmp).unwrap();
    let (d, h, hkv, hd_swa, hd_glo, f_base, v, v_ple, d_ple, n_layers, shared) =
        (32usize, 4usize, 2usize, 8usize, 16usize, 32usize, 64usize, 512usize, 64usize, 4usize, 2usize);
    let total_ple = n_layers * d_ple;
    let ple_raw_bytes = v_ple * total_ple * 2; // 262_144 B = 16 * 16_384 B pages
    assert!(ple_raw_bytes >= 16 * g4st::PAGE_BUCKET);
    let cfg = format!(
        r#"{{
  "architectures": ["Gemma4ForConditionalGeneration"],
  "model_type": "gemma4",
  "text_config": {{
    "model_type": "gemma4_text",
    "hidden_size": {d}, "num_hidden_layers": {n_layers}, "num_attention_heads": {h},
    "num_key_value_heads": {hkv}, "head_dim": {hd_swa}, "global_head_dim": {hd_glo},
    "num_global_key_value_heads": null, "attention_k_eq_v": false,
    "intermediate_size": {f_base}, "enable_moe_block": false, "vocab_size": {v},
    "hidden_size_per_layer_input": {d_ple}, "vocab_size_per_layer_input": {v_ple},
    "num_kv_shared_layers": {shared}, "use_double_wide_mlp": true,
    "rms_norm_eps": 1e-06, "sliding_window": 4, "tie_word_embeddings": true,
    "hidden_activation": "gelu_pytorch_tanh", "final_logit_softcapping": 30.0,
    "layer_types": ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
  }}
}}"#
    );
    std::fs::write(tmp.join("config.json"), cfg).unwrap();

    let p = g4st::PREFIX;
    let mut seed = 8800u64;
    let mut mk = |shape: &[usize], scale: f32, center: f32, dt: Dtype| -> Array {
        seed += 1;
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n).map(|k| center + (((seed.wrapping_add(k as u64 * 13) >> 8) % 200) as f32 - 100.0) * scale).collect();
        let a = Array::from_slice(&vals, shape, Device::Cpu).unwrap();
        if dt == Dtype::F32 { a } else { a.try_astype(dt).unwrap() }
    };
    let mut s1: Vec<(String, Array)> = Vec::new();
    let mut s2: Vec<(String, Array)> = Vec::new();
    // Shard 1 sandwiches the 256 KiB host-only PLE table between GPU-mapped tensors so
    // `filemap::plan_windows_with_barriers` must split around its interior pages.
    s1.push((format!("{p}embed_tokens.weight"), mk(&[v, d], 0.003, 0.0, Dtype::BF16)));
    s1.push((format!("{p}embed_tokens_per_layer.weight"), mk(&[v_ple, total_ple], 0.002, 0.0, Dtype::BF16)));
    s1.push((format!("{p}per_layer_model_projection.weight"), mk(&[total_ple, d], 0.003, 0.0, Dtype::BF16)));
    s1.push((format!("{p}per_layer_projection_norm.weight"), mk(&[d_ple], 0.001, 1.0, Dtype::BF16)));

    for i in 0..n_layers {
        let dst = if i < 2 { &mut s1 } else { &mut s2 };
        let l = format!("{p}layers.{i}");
        let hd = if i % 2 == 0 { hd_swa } else { hd_glo };
        let fi = if i < 2 { f_base } else { 2 * f_base };
        dst.push((format!("{l}.self_attn.q_proj.weight"), mk(&[h * hd, d], 0.003, 0.0, Dtype::BF16)));
        if i < 2 {
            dst.push((format!("{l}.self_attn.k_proj.weight"), mk(&[hkv * hd, d], 0.003, 0.0, Dtype::BF16)));
            dst.push((format!("{l}.self_attn.v_proj.weight"), mk(&[hkv * hd, d], 0.003, 0.0, Dtype::BF16)));
            dst.push((format!("{l}.self_attn.k_norm.weight"), mk(&[hd], 0.001, 1.0, Dtype::BF16)));
        }
        dst.push((format!("{l}.self_attn.o_proj.weight"), mk(&[d, h * hd], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.self_attn.q_norm.weight"), mk(&[hd], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.input_layernorm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.post_attention_layernorm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.pre_feedforward_layernorm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.post_feedforward_layernorm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.mlp.gate_proj.weight"), mk(&[fi, d], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.mlp.up_proj.weight"), mk(&[fi, d], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.mlp.down_proj.weight"), mk(&[d, fi], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.per_layer_input_gate.weight"), mk(&[d_ple, d], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.per_layer_projection.weight"), mk(&[d, d_ple], 0.003, 0.0, Dtype::BF16)));
        dst.push((format!("{l}.post_per_layer_input_norm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));
        dst.push((format!("{l}.layer_scalar"), mk(&[1], 0.0, 0.9, Dtype::F32)));
    }
    s2.push((format!("{p}norm.weight"), mk(&[d], 0.001, 1.0, Dtype::BF16)));

    let (f1, f2) = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors");
    let save = |file: &str, ts: &[(String, Array)]| {
        let refs: Vec<(&str, &Array)> = ts.iter().map(|(n, a)| (n.as_str(), a)).collect();
        rustymetal::safetensors::save(tmp.join(file), &refs, &[("format", "pt")]).unwrap();
    };
    save(f1, &s1);
    save(f2, &s2);
    let mut wmap: Vec<String> = s1.iter().map(|(n, _)| format!("\"{n}\":\"{f1}\"")).collect();
    wmap.extend(s2.iter().map(|(n, _)| format!("\"{n}\":\"{f2}\"")));
    std::fs::write(tmp.join("model.safetensors.index.json"), format!("{{\"weight_map\":{{{}}}}}", wmap.join(","))).unwrap();
    let len1 = std::fs::metadata(tmp.join(f1)).unwrap().len() as usize;
    let len2 = std::fs::metadata(tmp.join(f2)).unwrap().len() as usize;
    let unbarred_mapped_bytes = g4st::bucket(len1) + g4st::bucket(len2);
    drop(s1);
    drop(s2);

    alloc::clear_cache();
    let (owned0, mapped0, live0) = (alloc::owned_bytes(), alloc::mapped_bytes(), alloc::live_bytes());
    let prev = alloc::max_cached_bytes();
    let _cap = CapGuard(prev);
    alloc::set_max_cached_bytes(256 << 20);

    let mut per_dev: Vec<Vec<u32>> = Vec::new();
    for dev in [Device::Gpu, Device::Cpu] {
        let m = LlamaModel::load(&tmp, dev).unwrap();
        assert_eq!(m.cache_layers(), 2);
        assert_eq!(m.host_only_ple_owned_bytes(), 0);
        let (owned_w, mapped_w) = m.weight_bytes_split();
        assert_eq!(owned_w, 0, "{dev:?}: PLE/KV-shared BF16 weights copied into owned RAM");
        assert!(mapped_w > 0);
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: anonymous shard allocation");
        let mapped_delta = (alloc::mapped_bytes() - mapped0) as usize;
        // Window barrier proof: interior pages of the 256 KiB PLE table (>= 14 * 16 KiB = 224 KiB)
        // must NOT be mapped into Metal `Storage::from_mapped_file` windows!
        assert!(
            mapped_delta + (ple_raw_bytes - 2 * g4st::PAGE_BUCKET) <= unbarred_mapped_bytes,
            "{dev:?}: Metal mapped_delta {mapped_delta} failed to exclude PLE barrier ({ple_raw_bytes} B of {unbarred_mapped_bytes} B)"
        );
        let ple = m.gemma4.as_ref().unwrap().ple.as_ref().unwrap();
        assert!(ple.table.is_mapped());
        assert_eq!(ple.table.mapped_bytes(), ple_raw_bytes);
        assert_eq!(ple.table.host_owned_bytes(), 0);

        let logits = m.logits_from_hidden(&m.hidden_states(&g4st::TOKENS).unwrap()).unwrap();
        per_dev.push(arr_bits(&logits));
        drop(logits);
        drop(m);
        alloc::clear_cache();
        assert_eq!(alloc::live_bytes(), live0, "{dev:?}: live bytes not restored");
        assert_eq!(alloc::mapped_bytes(), mapped0, "{dev:?}: mapped windows held after drop");
        assert_eq!(alloc::owned_bytes(), owned0, "{dev:?}: owned bytes held after drop");
    }
    assert_eq!(per_dev[0], per_dev[1], "low-mem PLE/KV-share Gemma 4 logits GPU != CPU");

    // `--no-mmap`: `SafeTensors::raw_bytes` / `get` and `LlamaModel::load` on the PLE barrier shard
    // must read the exact non-zero PLE bytes (never zeroed hole bytes) and match mapped 0-ULP.
    struct MapGuard;
    impl Drop for MapGuard {
        fn drop(&mut self) {
            rustymetal::set_map_weight_files(true);
        }
    }
    let ple_key = "model.language_model.embed_tokens_per_layer.weight";
    let mapped_st = rustymetal::safetensors::SafeTensors::open(tmp.join(f1), Device::Cpu).unwrap();
    let want_ple_raw = mapped_st.raw_bytes(ple_key).unwrap();
    let want_ple_bits = mapped_st.get(ple_key).unwrap().to_bits().unwrap();
    assert!(want_ple_raw.iter().any(|&b| b != 0));
    drop(mapped_st);
    let _mg = MapGuard;
    rustymetal::set_map_weight_files(false);
    let unmapped_st = rustymetal::safetensors::SafeTensors::open(tmp.join(f1), Device::Cpu).unwrap();
    assert!(!unmapped_st.is_mapped());
    assert_eq!(unmapped_st.raw_bytes(ple_key).unwrap(), want_ple_raw);
    assert_eq!(unmapped_st.get(ple_key).unwrap().to_bits().unwrap(), want_ple_bits);
    drop(unmapped_st);
    let m_nommap = LlamaModel::load(&tmp, Device::Gpu).unwrap();
    assert_eq!(m_nommap.host_only_ple_owned_bytes(), ple_raw_bytes);
    let nommap_logits = m_nommap.logits_from_hidden(&m_nommap.hidden_states(&g4st::TOKENS).unwrap()).unwrap();
    assert_eq!(arr_bits(&nommap_logits), per_dev[0], "--no-mmap PLE/KV-share logits != mapped");
}
