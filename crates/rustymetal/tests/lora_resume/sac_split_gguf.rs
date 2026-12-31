use crate::{TmpPath, alloc_guard};
use rustymetal::gguf::{GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::lora::train_probe::{
    detached_fresh_ema_need, headers::inspect_train_header, run_detached_fresh_plan_preflight,
};
use rustymetal::lora::{
    DpoMemoryMode, EmaMemoryFootprint, SacLayerRootWidths, ScheduleTrainShape, TrainingMemorySpec,
    estimate_exact_activations_and_logits,
};
use rustymetal::nn::{ERR_SAC_UNSUPPORTED_MODEL, TrainingCheckpointSchedule};
use rustymetal::preflight::{Facts, Need};
use rustymetal::{Device, Error, Result, weight_file_mappings_created};
use std::path::{Path, PathBuf};

const SHAPE: ScheduleTrainShape = ScheduleTrainShape {
    batch: 1,
    seq_len: 32,
    dpo: DpoMemoryMode::None,
};
const FIXED_BASE_BYTES: u64 = 1 << 20;

enum SplitLayout {
    Regular,
    AttentionGate,
    MetadataOnlyPrimary,
}

fn write_split_qwen3(
    dir: &Path,
    embedding_shard: usize,
    embedding_type: GgmlType,
    layout: SplitLayout,
) -> PathBuf {
    let mut shards = [Vec::new(), Vec::new()];
    let mut add = |shard: usize, name: String, ty, dims| {
        shards[shard].push(TensorSpec { name, ty, dims });
    };
    let bf16 = GgmlType::BF16;
    add(
        embedding_shard,
        "token_embd.weight".into(),
        embedding_type,
        vec![64, 64],
    );
    add(0, "output_norm.weight".into(), bf16, vec![64]);
    for layer in 0..2 {
        let qkv_type = [bf16, GgmlType::F32][layer];
        for (part, ty, dims) in [
            ("attn_norm", bf16, vec![64]),
            ("attn_q", qkv_type, vec![64, 128]),
            ("attn_k", qkv_type, vec![64, 64]),
            ("attn_v", qkv_type, vec![64, 64]),
            ("attn_q_norm", bf16, vec![32]),
            ("attn_k_norm", bf16, vec![32]),
            ("attn_output", bf16, vec![128, 64]),
            ("ffn_norm", bf16, vec![64]),
            ("ffn_gate", bf16, vec![64, 128]),
            ("ffn_up", bf16, vec![64, 128]),
            ("ffn_down", bf16, vec![128, 64]),
        ] {
            add(layer, format!("blk.{layer}.{part}.weight"), ty, dims);
        }
    }
    match layout {
        SplitLayout::Regular => {}
        SplitLayout::AttentionGate => {
            add(1, "blk.1.attn_gate.weight".into(), bf16, vec![64, 128]);
        }
        SplitLayout::MetadataOnlyPrimary => {
            let [primary, sibling] = &mut shards;
            sibling.append(primary);
        }
    }
    let total = shards.iter().map(Vec::len).sum::<usize>();
    for (shard, specs) in shards.into_iter().enumerate() {
        let mut metadata = vec![
            ("split.no".into(), Value::U16(shard as u16)),
            ("split.tensors.count".into(), Value::U32(total as u32)),
        ];
        if shard != 0 || !matches!(layout, SplitLayout::MetadataOnlyPrimary) {
            metadata.push(("split.count".into(), Value::U16(2)));
        }
        if shard == 0 {
            metadata.extend([
                ("general.architecture".into(), Value::String("qwen3".into())),
                ("qwen3.block_count".into(), Value::U32(2)),
                ("qwen3.context_length".into(), Value::U32(64)),
                ("qwen3.embedding_length".into(), Value::U32(64)),
                ("qwen3.feed_forward_length".into(), Value::U32(128)),
                ("qwen3.attention.head_count".into(), Value::U32(4)),
                ("qwen3.attention.head_count_kv".into(), Value::U32(2)),
                ("qwen3.attention.key_length".into(), Value::U32(32)),
                (
                    "qwen3.attention.layer_norm_rms_epsilon".into(),
                    Value::F32(1e-6),
                ),
                ("qwen3.vocab_size".into(), Value::U32(64)),
            ]);
        }
        let sizes = specs
            .iter()
            .map(|spec| spec.nbytes().unwrap())
            .collect::<Vec<_>>();
        let file = std::fs::File::create(dir.join(format!("qwen3-{:05}-of-00002.gguf", shard + 1)))
            .unwrap();
        let mut writer = GgufWriter::new(file, &metadata, specs).unwrap();
        for size in sizes {
            writer.write_tensor(&vec![0; size]).unwrap();
        }
        writer.finish().unwrap();
    }
    dir.join("qwen3-00001-of-00002.gguf")
}

fn assert_detached_matches_load(path: &Path, act_dt: usize) -> Need {
    let maps = weight_file_mappings_created();
    let detached = inspect_train_header(path, false)
        .unwrap()
        .memory_spec
        .unwrap();
    let need = detached_fresh_ema_need(
        path,
        Device::Cpu,
        Some(FIXED_BASE_BYTES),
        false,
        EmaMemoryFootprint::default(),
        &TrainingCheckpointSchedule::Sac,
        SHAPE.batch,
        false,
        false,
        (SHAPE.seq_len, SHAPE.seq_len),
        None,
    )
    .unwrap();
    assert_eq!(
        weight_file_mappings_created(),
        maps,
        "GGUF SAC inspection mapped weights"
    );

    let model = Gguf::open(path, Device::Cpu).unwrap().load_model().unwrap();
    let loaded = TrainingMemorySpec::from_model(&model).unwrap();
    assert_eq!(
        detached, loaded,
        "split GGUF detached spec must match default load"
    );
    assert_eq!(detached.activation_dtype_bytes, act_dt);
    assert_eq!(
        detached.sac_root_widths,
        [SacLayerRootWidths::uniform(act_dt); 2]
    );
    let (activations, logits) =
        estimate_exact_activations_and_logits(&loaded, &TrainingCheckpointSchedule::Sac, SHAPE);
    assert_eq!(need.activation_bytes, activations + logits);
    need
}

fn preflight_with_budget(path: &Path, budget: u64) -> Result<()> {
    let facts = Facts {
        gpu: "injected".into(),
        recommended_working_set: budget,
        physical_memory: None,
        wired_limit_mb: None,
        wired_limit_bytes: Some(budget),
        reclaimable_bytes: None,
        gpu_processes: Vec::new(),
        peer_scan_restricted: false,
        cpu: false,
    };
    run_detached_fresh_plan_preflight(
        path,
        Device::Cpu,
        Some(FIXED_BASE_BYTES),
        false,
        0,
        None,
        &TrainingCheckpointSchedule::Sac,
        SHAPE.batch,
        false,
        false,
        (SHAPE.seq_len, SHAPE.seq_len),
        &facts,
        false,
    )
}

#[test]
fn sac_split_gguf_detached_matches_loaded_projection_widths() {
    let _guard = alloc_guard();
    let dir = TmpPath::dir("sac-split-gguf", "mixed");
    let path = write_split_qwen3(&dir, 0, GgmlType::BF16, SplitLayout::Regular);
    let need = assert_detached_matches_load(&path, 2);
    assert_eq!(need.activation_bytes, 526_336);

    let uniform_total = need.total();
    // The old stored-width calculation overbilled F32 Q/K/V by 12,288 bytes.
    let midpoint = uniform_total + 12_288 / 2;
    let maps = weight_file_mappings_created();
    preflight_with_budget(&path, midpoint).unwrap();
    let err = preflight_with_budget(&path, uniform_total - 1).unwrap_err();
    assert!(
        matches!(err, Error::Unsupported(ref reason) if reason.contains("exceeds the effective Metal wired limit")),
        "expected refusal one byte below {uniform_total}, got {err:?}"
    );
    assert_eq!(
        weight_file_mappings_created(),
        maps,
        "detached admission mapped weights"
    );
}

#[test]
fn sac_split_gguf_uses_bf16_embedding_from_second_shard() {
    let _guard = alloc_guard();
    let dir = TmpPath::dir("sac-split-gguf", "later-embedding");
    let path = write_split_qwen3(&dir, 1, GgmlType::BF16, SplitLayout::Regular);
    assert_detached_matches_load(&path, 2);
}

#[test]
fn sac_split_gguf_quantized_embedding_uses_f32_activations() {
    let _guard = alloc_guard();
    let dir = TmpPath::dir("sac-split-gguf", "q8-embedding");
    let path = write_split_qwen3(&dir, 0, GgmlType::Q8_0, SplitLayout::Regular);
    assert_detached_matches_load(&path, 4);
}

#[test]
fn sac_split_gguf_infers_split_count_for_metadata_only_primary() {
    let _guard = alloc_guard();
    let dir = TmpPath::dir("sac-split-gguf", "metadata-only-primary");
    let path = write_split_qwen3(&dir, 1, GgmlType::BF16, SplitLayout::MetadataOnlyPrimary);
    assert_detached_matches_load(&path, 2);
}

#[test]
fn sac_split_gguf_refuses_attention_gate_in_second_shard() {
    let _guard = alloc_guard();
    let dir = TmpPath::dir("sac-split-gguf", "gate");
    let path = write_split_qwen3(&dir, 0, GgmlType::BF16, SplitLayout::AttentionGate);
    let maps = weight_file_mappings_created();
    let err = preflight_with_budget(&path, 64 << 30).unwrap_err();
    assert!(matches!(err, Error::Unsupported(ref reason) if reason == ERR_SAC_UNSUPPORTED_MODEL));
    assert_eq!(weight_file_mappings_created(), maps);
}

#[test]
fn sac_split_gguf_missing_sibling_uses_primary_tensor_header() {
    let _guard = alloc_guard();
    for (embedding_shard, act_dt) in [(0, 2), (1, 4)] {
        let dir = TmpPath::dir("sac-split-gguf", "missing-sibling");
        let path = write_split_qwen3(&dir, embedding_shard, GgmlType::BF16, SplitLayout::Regular);
        std::fs::remove_file(dir.join("qwen3-00002-of-00002.gguf")).unwrap();
        let maps = weight_file_mappings_created();
        let spec = inspect_train_header(&path, false)
            .unwrap()
            .memory_spec
            .unwrap();
        assert_eq!(spec.activation_dtype_bytes, act_dt);
        assert_eq!(
            spec.sac_root_widths,
            [SacLayerRootWidths::uniform(act_dt); 2]
        );
        assert_eq!(weight_file_mappings_created(), maps);
    }
}
