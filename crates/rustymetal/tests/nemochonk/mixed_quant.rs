//! Text-only NemoChonk fixture with MXFP4 routed up and Q2_K routed down weights.

use crate::{TinyNcSpec, build_tiny_nemochonk_gguf, tmp_path::TmpPath};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_quantize::{QuantType, QuantizeOptions, quantize};
use rustymetal::moe::Experts;
use rustymetal::nemochonk::NemoChonkFfn;
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::autotune::{KvChoice, ModelByteInventory};
use rustymetal::{Device, Dtype, GgufFormat};
use std::path::Path;

const TOKENS: &[u32] = &[1, 5, 12, 3, 9, 20, 7];

fn mixed_fixture() -> TmpPath {
    // The up input width must hold an MXFP4 block, and the down input width a Q2_K block.
    let spec = TinyNcSpec {
        latent: 32,
        ff_exp: 256,
        gdp_dv: 16,
        include_mtp: false,
        ..TinyNcSpec::default()
    };
    let bytes = build_tiny_nemochonk_gguf(
        &spec,
        &[("tokenizer.ggml.model", Value::String("gpt2".into()))],
        |_, _| {},
        &[],
    );
    let source = TmpPath::new("nemochonk-mixed-source", "model.gguf");
    let output = TmpPath::new("nemochonk-mixed", "model.gguf");
    std::fs::write(&source, bytes).unwrap();
    // A zero Metal buffer limit keeps the fixture build independent of GPU availability.
    let source = Gguf::open_with_buffer_limit(&source, Device::Cpu, 0).unwrap();
    let mut options = QuantizeOptions::default();
    options
        .overrides
        .push_tensor_type(r"ffn_down_exps\.weight$=q2_k")
        .unwrap();
    quantize(&source, &output, QuantType::MXFP4MoE, &options).unwrap();
    output
}

fn load_mixed(path: &Path, device: Device) -> LlamaModel {
    let model = Gguf::open(path, device).unwrap().load_model().unwrap();
    let nc = model.nemochonk.as_ref().unwrap();
    assert!(nc.mtp.is_none());
    for i in [2, 4] {
        let Some(NemoChonkFfn::Moe { moe, .. }) = &nc.layers[i].ffn else {
            panic!("expected routed experts in layer {i}");
        };
        for (name, experts, format) in [
            ("up", &moe.up, GgufFormat::MXFP4),
            ("down", &moe.down, GgufFormat::Q2K),
        ] {
            let Experts::Gguf { w } = experts else {
                panic!("expected packed {name} experts in layer {i}");
            };
            assert_eq!(w.format(), format);
        }
    }
    model
}

/// Return each token's logits across a multi-token prefill and incremental sparse decode.
fn mixed_logits(model: &LlamaModel) -> Vec<u32> {
    let logits = model
        .forward(TOKENS, &mut model.new_cache(), false)
        .unwrap();
    assert_eq!(logits.dtype(), Dtype::F32);
    assert_eq!(logits.shape(), [TOKENS.len(), model.config.vocab_size]);
    assert!(
        logits
            .to_vec()
            .unwrap()
            .iter()
            .all(|value| value.is_finite())
    );
    let bits = logits.to_bits().unwrap();

    // The four-token prefill fits the DSA selection limit. The subsequent decode crosses it.
    let mut cache = model.new_cache();
    let mut stepped = model
        .forward(&TOKENS[..4], &mut cache, false)
        .unwrap()
        .to_bits()
        .unwrap();
    for &token in &TOKENS[4..] {
        stepped.extend(
            model
                .forward(&[token], &mut cache, true)
                .unwrap()
                .to_bits()
                .unwrap(),
        );
    }
    assert_eq!(
        stepped, bits,
        "mixed routed experts must match full and incremental Exact execution"
    );
    bits
}

#[test]
fn mixed_quant_nemochonk_header_inventory() {
    let path = mixed_fixture();
    let gguf = Gguf::open_with_buffer_limit(&path, Device::Cpu, 0).unwrap();
    for i in [2, 4] {
        assert_eq!(
            gguf.info(&format!("blk.{i}.ffn_up_exps.weight"))
                .unwrap()
                .ty,
            GgmlType::MXFP4
        );
        assert_eq!(
            gguf.info(&format!("blk.{i}.ffn_down_exps.weight"))
                .unwrap()
                .ty,
            GgmlType::Q2_K
        );
    }
    let inventory = ModelByteInventory::from_path(&path).unwrap();
    assert_eq!(inventory.model_arch, "nemochonk");
    assert_eq!(inventory.num_layers, 5);
    assert_eq!(inventory.num_hybrid_layers, 3);
    assert!(!inventory.has_mtp);

    // Each of the two MQA layers retains a 16-wide 16-bit K and V row and a shared 8-wide FP32
    // index row. A 257-token context grows the 256-row reservation to 512 rows per slot.
    assert_eq!(inventory.global_f16_kv_bpt, 2 * 2 * 16 * 2);
    assert_eq!(inventory.dsa_index_bpt, 2 * 8 * 4);
    assert_eq!(
        inventory.kv_residency_bytes(257, 2, KvChoice::F16, 64),
        512 * (2 * 2 * 16 * 2 + 2 * 8 * 4) * 2
    );
    // Three GDP layers each keep a FP32 state matrix and three rows of 16-bit convolution state.
    assert_eq!(
        inventory.hybrid_state_bytes_per_slot_snapshot,
        3 * (2 * 16 * 16 * 4 + 3 * 2 * (16 + 3 * (16 + 16)) * 2)
    );
    // The inventory accounts for the repacked scale plane in each MXFP4 expert block.
    assert_eq!(
        inventory.regions[0].routed_expert_pool_bytes,
        2 * 8 * (256 * 18 + 32 * 84)
    );
}

#[test]
fn mixed_quant_nemochonk_preload_budget_matches_model_cache() {
    use rustymetal::kvcache::{KvCacheConfig, KvUse};
    use rustymetal::serve::{ServeConfig, admission::NemoChonkAdmission};

    let path = mixed_fixture();
    let cfg = ServeConfig {
        ctx_size: 128_000,
        prefill_chunk: 512,
        slots: 2,
        kv_config: KvCacheConfig { prefill_chunk: Some(512), ..Default::default() },
        ..Default::default()
    };
    let load = rustymetal::gguf::GgufLoadOptions { skip_mtp: true, ..Default::default() };
    let plan = NemoChonkAdmission::from_path(&path, Device::Gpu, &cfg, load).unwrap().unwrap();
    let required = plan.weights + plan.runtime_bytes(cfg.slots);
    assert!(plan.check(cfg.slots, required).is_ok());
    let error = plan.check(cfg.slots, required - 1).unwrap_err().to_string();
    assert!(error.contains("raw KV and recurrent state") && error.contains("workspace"));
    assert!(plan.check(usize::MAX, u64::MAX).is_err(), "overflow must fail closed");

    let emb_cfg = ServeConfig { embeddings_only: true, ..cfg.clone() };
    let emb_plan = NemoChonkAdmission::from_path(&path, Device::Gpu, &emb_cfg, load).unwrap().unwrap();
    assert_eq!((emb_plan.kv_per_slot, emb_plan.workspace), (0, 0));

    // A non-NemoChonk split shard 1 with a missing shard 2 must return Ok(None) without
    // attempting to open sibling shards.
    let split_path = std::env::temp_dir().join(format!(
        "rmx-non-nemochonk-split-{}-00001-of-00002.gguf",
        std::process::id()
    ));
    let split_md = vec![
        ("general.architecture".into(), Value::String("llama".into())),
        ("split.no".into(), Value::U16(0)),
        ("split.count".into(), Value::U16(2)),
    ];
    rustymetal::gguf_write::GgufWriter::new(std::fs::File::create(&split_path).unwrap(), &split_md, vec![])
        .unwrap()
        .finish()
        .unwrap();
    let res = NemoChonkAdmission::from_path(&split_path, Device::Gpu, &cfg, load);
    let _ = std::fs::remove_file(&split_path);
    assert!(res.unwrap().is_none(), "non-NemoChonk split GGUF must skip sibling shard opens");

    let model = load_mixed(&path, Device::Gpu);
    let est = model.kv_estimate(cfg.prefill_chunk, cfg.ctx_size, &cfg.kv_config, KvUse::MultiTurn);
    assert_eq!(plan.kv_per_slot, est.bytes as u64);
    assert!(
        plan.workspace >= est.peak_bytes.saturating_sub(est.bytes) as u64,
        "planned workspace {} B for loaded estimate {est:?}", plan.workspace,
    );
}

#[test]
fn mixed_quant_nemochonk_exact_metal_parity() {
    let path = mixed_fixture();
    // The quantized model loader checks Metal buffer limits even for CPU weights.
    let mut model = load_mixed(&path, Device::Cpu);
    let packed = mixed_logits(&model);
    let metal = mixed_logits(&load_mixed(&path, Device::Gpu));
    assert_eq!(
        metal, packed,
        "mixed NemoChonk Exact GPU vs CPU must be 0-ULP"
    );

    for block in &mut model.nemochonk.as_mut().unwrap().layers {
        if let Some(NemoChonkFfn::Moe { moe, .. }) = &mut block.ffn {
            for experts in [&mut moe.up, &mut moe.down] {
                let Experts::Gguf { w } = experts else {
                    unreachable!()
                };
                *experts = Experts::Dense {
                    w: w.try_dequantize(Dtype::F32).unwrap(),
                };
            }
        }
    }
    assert_eq!(
        packed,
        mixed_logits(&model),
        "packed routed experts must match their dense FP32 twin"
    );
}
