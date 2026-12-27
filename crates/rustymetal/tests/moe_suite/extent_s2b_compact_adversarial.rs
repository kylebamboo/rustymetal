use crate::extent_s1b_e2e::write_synth_lfm2_gguf;
use crate::extent_s2b_compact::write_synth_extent;
use crate::moe_synth::tmp_path::TmpPath;
use rustymetal::extent::{
    CompactLayerStats, EXTENT_RECEIPT_SCHEMA, ExtentCompactOptions, ExtentTensorKind,
    compact_extents, compact_extents_no_heal_raw, core_fingerprint_sha256,
    encode_compact_scores_json, inspect_extent_gguf, parse_compact_scores_json,
    precheck_compact_headers,
};
use rustymetal::gguf::{self, GgmlType, Gguf, Value};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::json::{self, Json};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Device, ExecMode, MatmulImpl};
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const LAYER: u32 = 2;
const NVFP4_REFUSAL: &str =
    "extent: REFUSED: NVFP4 unsupported (no .scale writer / Gemma 4 scale collision)";
const SENTINEL: &[u8] = b"existing output\x00\xff";

fn scores(wsum: &[f64]) -> BTreeMap<u32, CompactLayerStats> {
    BTreeMap::from([(
        LAYER,
        CompactLayerStats {
            token_passes: 8,
            fire: vec![1; wsum.len()],
            wsum: wsum.to_vec(),
        },
    )])
}

fn compact_opts(keep_experts: usize, wsum: &[f64]) -> ExtentCompactOptions {
    ExtentCompactOptions {
        extent_id: "compacted".into(),
        keep_experts,
        precomputed_scores: Some(scores(wsum)),
        ..Default::default()
    }
}

struct Fixture {
    dir: TmpPath,
    core: PathBuf,
}

impl Fixture {
    fn new(label: &str) -> Self {
        let dir = TmpPath::dir("extent_s2b_adversarial", label);
        let core = dir.join("core.gguf");
        write_synth_lfm2_gguf(&core, GgmlType::BF16, 2);
        Self { dir, core }
    }

    fn extent(&self, id: &str, count: u32, seed: u64, bias: f32) -> PathBuf {
        let path = self.dir.join(format!("{id}.extent.gguf"));
        write_synth_extent(
            &path,
            id,
            "lfm2moe",
            &core_fingerprint_sha256(&self.core).unwrap(),
            &[LAYER],
            count,
            GgmlType::BF16,
            seed,
            id,
            bias,
        );
        path
    }

    fn cli(
        &self,
        inputs: &[PathBuf],
        output: &Path,
        opts: &ExtentCompactOptions,
        flags: &[&str],
    ) -> Output {
        let score_file = self.dir.join("scores.json");
        fs::write(
            &score_file,
            encode_compact_scores_json(opts.precomputed_scores.as_ref().unwrap()).unwrap(),
        )
        .unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_rustymetal"));
        cmd.args(["extent", "compact", "--cpu", "-m"])
            .arg(&self.core)
            .arg("--scores")
            .arg(score_file)
            .arg("--id")
            .arg(&opts.extent_id)
            .arg("--keep-experts")
            .arg(opts.keep_experts.to_string())
            .arg("--output")
            .arg(output);
        for input in inputs {
            cmd.arg("--extent").arg(input);
        }
        cmd.args(flags).output().unwrap()
    }
}

type Tensor = (TensorSpec, Vec<u8>);

fn read_parts(path: &Path) -> (Vec<(String, Value)>, Vec<Tensor>) {
    let bytes = fs::read(path).unwrap();
    let header = gguf::parse_header(&bytes).unwrap();
    let tensors = header
        .tensors
        .into_iter()
        .map(|t| {
            let start = header.data_start + t.offset;
            (
                TensorSpec {
                    name: t.name,
                    ty: t.ty,
                    dims: t.dims,
                },
                bytes[start..start + t.nbytes].to_vec(),
            )
        })
        .collect();
    (header.metadata, tensors)
}

fn write_parts(path: &Path, metadata: &[(String, Value)], tensors: &[Tensor]) {
    let specs = tensors.iter().map(|(spec, _)| spec.clone()).collect();
    let mut writer = GgufWriter::new(fs::File::create(path).unwrap(), metadata, specs).unwrap();
    for (_, bytes) in tensors {
        writer.write_tensor(bytes).unwrap();
    }
    writer.finish().unwrap();
}

fn tensor(tensors: &[Tensor], kind: ExtentTensorKind) -> &Tensor {
    tensors
        .iter()
        .find(|(spec, _)| spec.name == kind.tensor_name(LAYER))
        .unwrap()
}

fn fuse_extent(src: &Path, dst: &Path) {
    use ExtentTensorKind::{GateExps, GateUpExps, UpExps};
    let (metadata, mut tensors) = read_parts(src);
    let (gate, gate_bytes) = tensor(&tensors, GateExps);
    let (_, up_bytes) = tensor(&tensors, UpExps);
    let [input, inter, count] = gate.dims.as_slice() else {
        panic!("expected three-dimensional GateExps");
    };
    let expert_bytes = gate_bytes.len() / count;
    let mut fused = Vec::with_capacity(gate_bytes.len() + up_bytes.len());
    for (gate, up) in gate_bytes
        .chunks_exact(expert_bytes)
        .zip(up_bytes.chunks_exact(expert_bytes))
    {
        fused.extend_from_slice(gate);
        fused.extend_from_slice(up);
    }
    let spec = TensorSpec {
        name: GateUpExps.tensor_name(LAYER),
        ty: gate.ty,
        dims: vec![*input, 2 * inter, *count],
    };
    tensors.retain(|(s, _)| {
        s.name != GateExps.tensor_name(LAYER) && s.name != UpExps.tensor_name(LAYER)
    });
    tensors.push((spec, fused));
    write_parts(dst, &metadata, &tensors);
}

fn receipt(result: &Output, exit_code: u64) -> Json {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(exit_code as i32), "{stderr}");
    let stdout = std::str::from_utf8(&result.stdout).unwrap();
    assert_eq!(stdout.lines().count(), 1, "{stdout:?}");
    let receipt = json::parse(stdout.trim()).unwrap();
    assert_eq!(
        receipt.get("schema").and_then(Json::as_str),
        Some(EXTENT_RECEIPT_SCHEMA)
    );
    assert_eq!(
        receipt.get("exit_code").and_then(Json::as_u64),
        Some(exit_code)
    );
    assert_eq!(
        receipt.get("rolled_back").and_then(Json::as_bool),
        Some(exit_code == 30)
    );
    receipt
}

fn assert_refusal(result: &Output, diagnostic: &str) {
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert_eq!(result.status.code(), Some(1), "{stderr}");
    assert!(result.stdout.is_empty(), "{:?}", result.stdout);
    assert!(
        stderr.contains(diagnostic),
        "expected {diagnostic:?}, got {stderr:?}"
    );
}

#[test]
fn fused_gate_up_slices_expert_spans_and_heals_like_split_weights() {
    use ExtentTensorKind::{GateExps, GateUpExps, UpExps};
    let fixture = Fixture::new("fused");
    let split = [
        fixture.extent("left", 2, 31, -3.0),
        fixture.extent("right", 2, 47, -3.0),
    ];
    let fused = [
        fixture.dir.join("left_fused.gguf"),
        fixture.dir.join("right_fused.gguf"),
    ];
    for (src, dst) in split.iter().zip(&fused) {
        fuse_extent(src, dst);
    }
    let opts = compact_opts(2, &[0.1, 9.0, 7.0, 0.2]);
    let raw = fixture.dir.join("raw.gguf");
    let outcome = compact_extents_no_heal_raw(&fixture.core, &fused, &raw, &opts).unwrap();
    assert_eq!(outcome.kept_per_layer[&LAYER], [1, 2]);
    let (_, raw_tensors) = read_parts(&raw);
    let (spec, bytes) = tensor(&raw_tensors, GateUpExps);
    assert_eq!(spec.dims, [32, 64, 2]);
    assert_eq!(spec.ty, GgmlType::BF16);
    let (_, left) = read_parts(&fused[0]);
    let (_, right) = read_parts(&fused[1]);
    let half = bytes.len() / 2;
    assert_eq!(&bytes[..half], &tensor(&left, GateUpExps).1[half..]);
    assert_eq!(&bytes[half..], &tensor(&right, GateUpExps).1[..half]);

    let split_healed = fixture.dir.join("split_healed.gguf");
    let fused_healed = fixture.dir.join("fused_healed.gguf");
    let flags = ["--heal", "--quant", "q8_0", "--imatrix"];
    let split_receipt = receipt(&fixture.cli(&split, &split_healed, &opts, &flags), 0);
    let fused_receipt = receipt(&fixture.cli(&fused, &fused_healed, &opts, &flags), 0);
    for guard in ["guard_kl", "guard_router_tv"] {
        assert_eq!(
            split_receipt
                .get(guard)
                .and_then(Json::as_f64)
                .unwrap()
                .to_bits(),
            fused_receipt
                .get(guard)
                .and_then(Json::as_f64)
                .unwrap()
                .to_bits(),
            "{guard} differed after fused healing",
        );
    }
    let expected_fused = fixture.dir.join("expected_fused.gguf");
    fuse_extent(&split_healed, &expected_fused);
    let (_, expected) = read_parts(&expected_fused);
    let (_, actual) = read_parts(&fused_healed);
    let (spec, bytes) = tensor(&actual, GateUpExps);
    assert_eq!(spec.ty, GgmlType::Q8_0);
    assert_eq!(spec.dims, [32, 64, 2]);
    assert_eq!(bytes, &tensor(&expected, GateUpExps).1);
    assert!(
        !actual.iter().any(
            |(s, _)| [GateExps.tensor_name(LAYER), UpExps.tensor_name(LAYER)].contains(&s.name)
        )
    );
    assert!(
        inspect_extent_gguf(&fused_healed)
            .unwrap()
            .meta
            .imatrix_used
    );
}

#[test]
fn scores_refuse_corrupt_truncated_duplicate_and_non_finite_json() {
    let dir = TmpPath::dir("extent_s2b_adversarial", "scores");
    let path = dir.join("scores.json");
    let valid = encode_compact_scores_json(&scores(&[1.25, 2.5])).unwrap();
    fs::write(&path, &valid).unwrap();
    assert_eq!(
        parse_compact_scores_json(&path).unwrap(),
        scores(&[1.25, 2.5])
    );
    let text = std::str::from_utf8(&valid).unwrap();
    let duplicate = text.replacen("\"2\":{", "\"2\":{},\"2\":{", 1);
    let overflow = text.replacen("1.25", "1e400", 1);
    let malformed_count = text.replacen("\"token_passes\":8", "\"token_passes\":\"8\"", 1);
    let mut invalid_utf8 = valid.clone();
    invalid_utf8[1] = 0xff;
    for (case, bytes, diagnostic) in [
        (
            "truncation",
            &valid[..valid.len() - 3],
            "extent compact scores",
        ),
        ("non-UTF-8", invalid_utf8.as_slice(), "UTF-8"),
        ("duplicate key", duplicate.as_bytes(), "duplicate key \"2\""),
        (
            "overflow",
            overflow.as_bytes(),
            "non-finite wsum at layer 2",
        ),
        (
            "wrong count type",
            malformed_count.as_bytes(),
            "layer 2 missing token_passes",
        ),
    ] {
        fs::write(&path, bytes).unwrap();
        let err = parse_compact_scores_json(&path)
            .expect_err(case)
            .to_string();
        assert!(err.contains(diagnostic), "{case}: {err}");
    }

    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = encode_compact_scores_json(&scores(&[value, 1.0])).unwrap_err();
        assert!(err.to_string().contains("at layer 2 expert 0"), "{err}");
    }
}

#[test]
fn compaction_enforces_group_budgets_across_extent_boundaries() {
    let mut fixture = Fixture::new("group_budget");
    let (mut metadata, tensors) = read_parts(&fixture.core);
    metadata.push(("lfm2moe.expert_group_count".into(), Value::U32(4)));
    let core = fixture.dir.join("grouped.gguf");
    write_parts(&core, &metadata, &tensors);
    fixture.core = core;
    let a = fixture.extent("a", 2, 11, -1.0);
    let b = fixture.extent("b", 10, 29, -1.0);
    let output = fixture.dir.join("grouped.extent.gguf");
    // Groups span global candidates 0..3, 3..6, 6..9, 9..12. The first group crosses a sidecar boundary.
    let wsum = [
        1.0, 99.0, 100.0, 60.0, 60.0, 4.0, 1.0, 2.0, 0.0, 4.0, 6.0, 5.0,
    ];
    let inputs = [a.clone(), b];
    for (keep, want) in [(4, vec![2, 3, 7, 10]), (8, vec![1, 2, 3, 4, 6, 7, 10, 11])] {
        let opts = compact_opts(keep, &wsum);
        let comp = compact_extents_no_heal_raw(&fixture.core, &inputs, &output, &opts).unwrap();
        assert_eq!(comp.kept_per_layer[&LAYER], want);
        assert_eq!(
            inspect_extent_gguf(&output)
                .unwrap()
                .meta
                .experts_added_per_layer,
            [keep as u32]
        );
    }
    let before = fs::read(&output).unwrap();
    let uneven = fixture.extent("uneven", 9, 43, -1.0);
    for (inputs, keep, count) in [(inputs, 5, 5), ([a, uneven], 4, 11)] {
        let err = compact_extents_no_heal_raw(
            &fixture.core,
            &inputs,
            &output,
            &compact_opts(keep, &wsum),
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(&format!(
                "added experts {count} not divisible by v3_routing n_group=4 at layer 2"
            )),
            "{err}",
        );
        assert_eq!(fs::read(&output).unwrap(), before);
    }
}

#[test]
fn compaction_rechecks_paths_after_preflight() {
    let fixture = Fixture::new("paths");
    let original = fixture.extent("input", 2, 11, -1.0);
    let original_bytes = fs::read(&original).unwrap();
    let opts = compact_opts(1, &[1.0, 2.0]);
    let parent = fixture.dir.join("publish");
    let moved_parent = fixture.dir.join("old_publish");
    fs::create_dir(&parent).unwrap();
    let input = fixture.dir.join("out.gguf");
    fs::copy(&original, &input).unwrap();
    let output = parent.join("out.gguf");
    let inputs = [input.clone()];
    let preflight = || precheck_compact_headers(&fixture.core, &inputs, &output, &opts).unwrap();
    let reject = |path: &Path, diagnostic: &str| {
        let err = compact_extents_no_heal_raw(&fixture.core, &inputs, path, &opts).unwrap_err();
        assert!(err.to_string().contains(diagnostic), "{err}");
        assert_eq!(fs::read(&original).unwrap(), original_bytes);
        assert_eq!(fs::read(&input).unwrap(), original_bytes);
    };

    preflight();
    fs::remove_file(&input).unwrap();
    symlink(&original, &input).unwrap();
    reject(&output, "unsafe path or symlink");
    fs::remove_file(&input).unwrap();
    fs::copy(&original, &input).unwrap();

    preflight();
    symlink(&input, &output).unwrap();
    reject(&output, "unsafe path or symlink");
    fs::remove_file(&output).unwrap();

    preflight();
    fs::rename(&parent, &moved_parent).unwrap();
    // The new parent would turn the previously separate output into the input path.
    symlink(&fixture.dir, &parent).unwrap();
    reject(&output, "unsafe path or symlink");
    fs::remove_file(&parent).unwrap();
    fs::rename(&moved_parent, &parent).unwrap();

    reject(
        &parent.join("../out.gguf"),
        "cannot overwrite an input file",
    );
    assert_eq!(fs::read_dir(&parent).unwrap().count(), 0);
}

#[test]
fn nvfp4_extent_input_refuses_before_publishing() {
    let fixture = Fixture::new("nvfp4_input");
    let good = fixture.extent("base", 2, 11, -1.0);
    let (metadata, mut tensors) = read_parts(&good);
    let down = ExtentTensorKind::DownExps.tensor_name(LAYER);
    let (spec, bytes) = tensors.iter_mut().find(|(s, _)| s.name == down).unwrap();
    spec.ty = GgmlType::NVFP4;
    spec.dims[0] = GgmlType::NVFP4.block_size();
    *bytes = vec![0; spec.nbytes().unwrap()];
    let input = fixture.dir.join("nvfp4.gguf");
    write_parts(&input, &metadata, &tensors);
    let output = fixture.dir.join("out.gguf");
    fs::write(&output, SENTINEL).unwrap();
    let opts = compact_opts(1, &[1.0, 2.0]);
    for flags in [&[][..], &["--heal", "--quant", "auto"][..]] {
        assert_refusal(
            &fixture.cli(std::slice::from_ref(&input), &output, &opts, flags),
            NVFP4_REFUSAL,
        );
        assert_eq!(fs::read(&output).unwrap(), SENTINEL);
    }
}

#[test]
fn cli_exit30_preserves_a_preexisting_output() {
    let fixture = Fixture::new("rollback");
    let inputs = [
        fixture.extent("hot_a", 2, 51, 6.0),
        fixture.extent("hot_b", 2, 59, 6.0),
    ];
    let output = fixture.dir.join("out.gguf");
    fs::write(&output, SENTINEL).unwrap();
    let opts = compact_opts(2, &[1.0, 9.0, 7.0, 2.0]);
    let result = fixture.cli(
        &inputs,
        &output,
        &opts,
        &[
            "--heal",
            "--max-kl",
            "0",
            "--max-ppl-rel",
            "0",
            "--max-router-tv",
            "0",
            "--min-router-jaccard",
            "1",
        ],
    );
    let rollback = receipt(&result, 30);
    assert!(
        !rollback
            .get("breached_guards")
            .and_then(Json::as_array)
            .unwrap()
            .is_empty()
    );
    assert!(
        String::from_utf8_lossy(&result.stderr)
            .contains("extent: ROLLED BACK compact (exit 30): breached [")
    );
    assert_eq!(fs::read(&output).unwrap(), SENTINEL);
}

fn widen_experts(tensors: &mut [Tensor], width: usize) {
    for (spec, bytes) in tensors {
        if spec.name.contains("ffn_gate_exps.") || spec.name.contains("ffn_up_exps.") {
            spec.dims[1] = width;
        } else if spec.name.contains("ffn_down_exps.") {
            spec.dims[0] = width;
        } else {
            continue;
        }
        bytes.resize(spec.nbytes().unwrap(), 0);
    }
}

#[test]
fn heal_auto_refuses_quant_types_outside_the_compaction_encoder() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut fixture = Fixture::new("heal_auto");
    let base_core = fixture.core.clone();
    let output = fixture.dir.join("out.gguf");
    fs::write(&output, SENTINEL).unwrap();
    let mut opts = compact_opts(1, &[1.0, 2.0]);
    opts.heal = true;
    opts.use_imatrix = false;
    opts.calib_texts = vec!["tiny compaction probe".into()];
    let calib = fixture.dir.join("calib.txt");
    fs::write(&calib, &opts.calib_texts[0]).unwrap();
    for ty in [
        GgmlType::NVFP4,
        GgmlType::IQ1_S,
        GgmlType::IQ1_M,
        GgmlType::IQ2_XXS,
        GgmlType::IQ2_XS,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::TQ1_0,
        GgmlType::TQ2_0,
    ] {
        // The down projection has a block-aligned input dimension even though the
        // model's hidden size is only 32. The packed Core block payload is all zero.
        let width = ty.block_size();
        let (mut metadata, mut tensors) = read_parts(&base_core);
        let (_, inter) = metadata
            .iter_mut()
            .find(|(k, _)| k == "lfm2moe.expert_feed_forward_length")
            .unwrap();
        *inter = Value::U32(width as u32);
        widen_experts(&mut tensors, width);
        let (spec, bytes) = tensors
            .iter_mut()
            .find(|(s, _)| s.name == "blk.2.ffn_down_exps.weight")
            .unwrap();
        // LFM2's loader cannot consume an NVFP4 expert scale. For the library
        // case use an already-loaded Core with the same widened geometry and
        // zero down weights; the supplied GGUF still selects NVFP4 for sealing.
        let model = if ty == GgmlType::NVFP4 {
            *bytes = vec![0; spec.nbytes().unwrap()];
            let dense = fixture.dir.join("dense_core.gguf");
            write_parts(&dense, &metadata, &tensors);
            let g = Gguf::open(&dense, Device::Cpu).unwrap();
            let tokenizer = Tokenizer::from_gguf(&g).unwrap();
            let mut model = g.load_model().unwrap();
            model.exec_mode = ExecMode::Exact;
            model.matmul_impl = MatmulImpl::Exact;
            Some((model, tokenizer))
        } else {
            None
        };
        let (spec, bytes) = tensors
            .iter_mut()
            .find(|(s, _)| s.name == "blk.2.ffn_down_exps.weight")
            .unwrap();
        spec.ty = ty;
        *bytes = vec![0; spec.nbytes().unwrap()];
        if ty == GgmlType::NVFP4 {
            tensors.push((
                TensorSpec {
                    name: "blk.2.ffn_down_exps.scale".into(),
                    ty: GgmlType::F32,
                    dims: vec![1],
                },
                1.0_f32.to_le_bytes().to_vec(),
            ));
        }
        let core = fixture.dir.join("quant_core.gguf");
        write_parts(&core, &metadata, &tensors);
        fixture.core = core;
        let base_extent = fixture.extent("candidate", 2, 11, -3.0);
        let (metadata, mut tensors) = read_parts(&base_extent);
        widen_experts(&mut tensors, width);
        let input = fixture.dir.join("aligned.extent.gguf");
        write_parts(&input, &metadata, &tensors);
        if let Some((mut model, tokenizer)) = model {
            let err = compact_extents(
                &mut model,
                &fixture.core,
                &tokenizer,
                &[input],
                &output,
                &opts,
            )
            .unwrap_err();
            assert!(err.to_string().contains(NVFP4_REFUSAL), "{err}");
        } else {
            let expect = format!(
                "extent: REFUSED: seal --quant auto cannot encode {} at blk.2.down; pass --quant",
                ty.name()
            );
            assert_refusal(
                &fixture.cli(
                    &[input],
                    &output,
                    &opts,
                    &[
                        "--heal",
                        "--quant",
                        "auto",
                        "--no-imatrix",
                        "--calib",
                        calib.to_str().unwrap(),
                    ],
                ),
                &expect,
            );
        }
        assert_eq!(fs::read(&output).unwrap(), SENTINEL, "{}", ty.name());
    }
}
