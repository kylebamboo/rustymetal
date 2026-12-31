//! NVFP4 refusal, slab boundary, atomic replacement and dequantization tests.

use reference::gguf::{GgufFormat, apply_nvfp4_scales, dequant_f32, repack};
use reference::gguf_quant::nvfp4_slice_scale;
use rustymetal::gguf::{GgmlType, Gguf, TensorInfo, Value};
use rustymetal::gguf_quantize::{
    PlanOverrides, QuantImatrix, QuantSource, QuantType, QuantizeOptions, quantize, quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::{Array, Device, Dtype, Error, GgufWeight, Result};
use std::cell::Cell;
use std::path::PathBuf;

use crate::tmp_path::TmpPath;

const WEIGHT: &str = "blk.0.attn_q.weight";
const IMATRIX_REFUSAL: &str = "quantize: --imatrix is not supported with --type nvfp4 (NVFP4 does not use importance weights; pass --imatrix only with a weighted --tensor-type/--output-tensor-type override)";

struct Source {
    md: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    data: Vec<Vec<f32>>,
    visits: Cell<usize>,
    stop_at: Option<usize>,
}

impl Source {
    fn new(arch: &str) -> Self {
        let mut md = vec![
            ("general.architecture".into(), Value::String(arch.into())),
            ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        ];
        for name in [
            "block_count",
            "context_length",
            "embedding_length",
            "attention.head_count",
        ] {
            md.push((format!("{arch}.{name}"), Value::U32(1)));
        }
        Self {
            md,
            tensors: vec![],
            data: vec![],
            visits: Cell::new(0),
            stop_at: None,
        }
    }

    fn add(&mut self, name: &str, dims: &[usize], values: Vec<f32>) {
        self.tensors.push(TensorInfo {
            name: name.into(),
            ty: GgmlType::F32,
            dims: dims.into(),
            offset: 0,
            nbytes: dims.iter().product::<usize>() * 4,
        });
        self.data.push(values);
    }

    fn save(&self, path: &std::path::Path) {
        let specs = self
            .tensors
            .iter()
            .map(|t| TensorSpec {
                name: t.name.clone(),
                ty: t.ty,
                dims: t.dims.clone(),
            })
            .collect();
        let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &self.md, specs).unwrap();
        for i in 0..self.tensors.len() {
            w.write_tensor(&self.tensor_bytes(i).unwrap()).unwrap();
        }
        w.finish().unwrap();
    }
}

impl QuantSource for Source {
    fn metadata(&self) -> &[(String, Value)] {
        &self.md
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn input_files(&self) -> Vec<PathBuf> {
        vec![]
    }
    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        Ok(self.data[i].iter().flat_map(|x| x.to_le_bytes()).collect())
    }
    fn visit_tensor_slabs(
        &self,
        i: usize,
        slab_rows: usize,
        visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let pass = self.visits.get() + 1;
        self.visits.set(pass);
        let k = self.tensors[i].dims[0];
        assert!(slab_rows > 0 && slab_rows * k * 24 <= 1536 * 1024 * 1024);
        assert_eq!(self.data[i].len() * 4, self.tensors[i].nbytes);
        for (j, slab) in self.data[i].chunks(slab_rows.min(2) * k).enumerate() {
            if self.stop_at == Some(pass) && j == 1 {
                rustymetal::gguf_write::request_interrupt();
            }
            let bytes: Vec<_> = slab.iter().flat_map(|v| v.to_le_bytes()).collect();
            visit(&bytes)?;
        }
        Ok(())
    }
}

fn explicit(rule: &str) -> QuantizeOptions {
    let mut overrides = PlanOverrides::default();
    overrides.push_tensor_type(rule).unwrap();
    QuantizeOptions {
        overrides,
        ..Default::default()
    }
}

#[test]
fn nvfp4_refuses_loader_sites_collisions_and_invalid_shapes_before_reading() {
    let out = TmpPath::new("nvfp4-plan", "gguf");
    std::fs::write(&out, b"previous output").unwrap();
    for (arch, name, dims, collision, want) in [
        ("llama", WEIGHT, vec![64, 2, 2, 2], false,
         format!("quantize NVFP4: tensor {WEIGHT:?} has unsupported shape [64, 2, 2, 2] (expected 2-D or 3-D with non-zero dims)")),
        ("llama", WEIGHT, vec![64, 0, 2], false,
         format!("quantize NVFP4: tensor {WEIGHT:?} has unsupported shape [64, 0, 2] (expected 2-D or 3-D with non-zero dims)")),
        ("llama", "badweight", vec![64, 2], false,
         "quantize NVFP4: tensor \"badweight\" must end with \".weight\" to emit companion \".scale\"".into()),
        ("llama", WEIGHT, vec![64, 2], true,
         format!("quantize NVFP4: tensor {WEIGHT:?} collides with existing \"blk.0.attn_q.scale\" (override with --tensor-type {WEIGHT}=q8_0)")),
        ("llama", WEIGHT, vec![67_108_928, 2], false,
         format!("quantize: row of 574620196 bytes exceeds 64 MiB slab budget for \"{WEIGHT}\"")),
        ("llama", WEIGHT, vec![67_108_928, 2, 2], false,
         format!("quantize: row of 574620196 bytes exceeds 64 MiB slab budget for \"{WEIGHT}\"")),
    ] {
        let mut src = Source::new(arch);
        src.add(name, &dims, vec![]);
        if collision {
            src.add("blk.0.attn_q.scale", &[1], vec![1.0]);
        }
        assert_eq!(quantize(&src, &out, QuantType::NVFP4, &QuantizeOptions::default()).unwrap_err(),
            Error::Unsupported(want));
        assert_eq!(src.visits.get(), 0);
        assert_eq!(std::fs::read(&out).unwrap(), b"previous output");
    }
    for (arch, name) in [
        ("qwen3moe", "blk.0.ffn_gate.0.weight"),
        ("qwen3moe", "blk.0.ffn_up.1.weight"),
        ("qwen3moe", "blk.0.ffn_down.2.weight"),
        ("minicpm5_moe", WEIGHT),
        ("minicpm5_moe", "blk.0.attn_gate.weight"),
        ("deepseek2", "blk.0.ffn_gate_up_exps.weight"),
        ("kimi_k2", "blk.0.ffn_gate_up_exps.weight"),
        ("glm4_moe_lite", "blk.0.ffn_gate_up_exps.weight"),
        ("glm_moe_dsa", "blk.0.ffn_gate_up_exps.weight"),
        ("gemma4", "blk.0.ffn_gate_up_exps.weight"),
        ("gemma4", "blk.0.ffn_down_exps.weight"),
    ] {
        let mut src = Source::new(arch);
        let dims: &[usize] = if name.contains("_exps") {
            &[64, 2, 2]
        } else {
            &[64, 2]
        };
        src.add(name, dims, vec![]);
        assert_eq!(
            quantize(&src, &out, QuantType::NVFP4, &QuantizeOptions::default()).unwrap_err(),
            Error::Unsupported(format!(
                "quantize NVFP4: tensor {name:?} on arch {arch:?} is refused by loader (refuse_tensor_scale; override with --tensor-type {name}=q8_0)"
            ))
        );
        assert_eq!(src.visits.get(), 0);
    }
    let mut src = Source::new("llama");
    src.add(WEIGHT, &[64, 2], vec![0.5; 128]);
    src.add("blk.0.attn_q.scale", &[1], vec![1.0]);
    let report = quantize(&src, &out, QuantType::NVFP4, &explicit("attn_q=q8_0")).unwrap();
    assert_eq!(report.len(), 2);
    assert!(
        report
            .iter()
            .any(|r| r.name == WEIGHT && r.to == GgmlType::Q8_0)
    );
}

#[test]
fn nvfp4_default_unaligned_k_falls_back_but_explicit_overrides_refuse() {
    for (name, flag) in [
        (WEIGHT, "regex"),
        ("output.weight", "output"),
        ("token_embd.weight", "embedding"),
        ("token_embd.weight", "output"),
    ] {
        let mut src = Source::new("llama");
        src.add(name, &[96, 4], vec![1.0; 96 * 4]);
        let opts = match flag {
            "regex" => explicit("attn_q=nvfp4"),
            "output" => QuantizeOptions {
                overrides: PlanOverrides {
                    output_tensor_type: Some(GgmlType::NVFP4),
                    ..Default::default()
                },
                ..Default::default()
            },
            _ => QuantizeOptions {
                overrides: PlanOverrides {
                    token_embedding_type: Some(GgmlType::NVFP4),
                    ..Default::default()
                },
                ..Default::default()
            },
        };
        let out = TmpPath::new("nvfp4-unaligned", "gguf");
        assert_eq!(
            quantize(&src, &out, QuantType::NVFP4, &opts).unwrap_err(),
            Error::InvalidArgument(format!(
                "quantize NVFP4: tensor {name:?} inner dimension K=96 is not a positive multiple of 64"
            ))
        );
        assert_eq!(src.visits.get(), 0);
        if name == WEIGHT {
            let report =
                quantize(&src, &out, QuantType::NVFP4, &QuantizeOptions::default()).unwrap();
            assert_eq!(report.len(), 1);
            assert_eq!(report[0].to, GgmlType::F16);
        }
    }
    let mut src = Source::new("llama");
    src.add(WEIGHT, &[0, 4], vec![]);
    let out = TmpPath::new("nvfp4-zero-k", "gguf");
    assert_eq!(
        quantize(&src, &out, QuantType::NVFP4, &explicit("attn_q=nvfp4")).unwrap_err(),
        Error::InvalidArgument(format!(
            "quantize NVFP4: tensor {WEIGHT:?} inner dimension K=0 is not a positive multiple of 64"
        ))
    );
}

#[test]
fn nvfp4_mixed_imatrix_and_ple_filter_preserve_scale_pairing() {
    let mut src = Source::new("qwen3moe");
    let experts = "blk.0.ffn_up_exps.weight";
    src.add(WEIGHT, &[256, 3], vec![0.25; 768]);
    src.add(experts, &[256, 3, 2], vec![0.5; 1536]);
    src.add("per_layer_token_embd.weight", &[256, 3], vec![0.5; 768]);
    src.add("engram.token_embd.weight", &[256, 3], vec![0.5; 768]);
    let out = TmpPath::new("nvfp4-mixed", "gguf");
    let imatrix = QuantImatrix {
        file_name: "weights.gguf".into(),
        imatrix: Imatrix {
            format: ImatrixFormat::Gguf,
            datasets: vec![],
            chunk_count: 1,
            chunk_size: 1,
            entries: [
                (
                    WEIGHT.into(),
                    ImatrixEntry {
                        in_sum2: vec![1.0; 256],
                        counts: vec![1],
                        in_sum: None,
                    },
                ),
                (
                    experts.into(),
                    ImatrixEntry {
                        in_sum2: vec![1.0; 512],
                        counts: vec![1, 1],
                        in_sum: None,
                    },
                ),
            ]
            .into(),
        },
    };
    let opts = QuantizeOptions {
        imatrix: Some(imatrix.clone()),
        ..Default::default()
    };
    assert_eq!(
        quantize(&src, &out, QuantType::NVFP4, &opts).unwrap_err(),
        Error::InvalidArgument(IMATRIX_REFUSAL.into())
    );
    assert_eq!(src.visits.get(), 0);
    for (qt, rule) in [
        (QuantType::NVFP4, "attn_q=q4_k"),
        (QuantType::Q4KM, "_exps=nvfp4"),
    ] {
        let mut opts = explicit(rule);
        opts.imatrix = Some(imatrix.clone());
        let report = quantize(&src, &out, qt, &opts).unwrap();
        assert!(report.iter().any(|r| r.name == WEIGHT && r.imatrix));
        assert!(
            report
                .iter()
                .any(|r| r.name == experts && r.to == GgmlType::NVFP4 && !r.imatrix)
        );
    }
    for mode in [PleExportMode::NoPle, PleExportMode::PleOnly] {
        let opts = QuantizeOptions {
            ple_export: mode,
            ..explicit("token_embd=nvfp4")
        };
        let report = quantize(&src, &out, QuantType::NVFP4, &opts).unwrap();
        for base in ["per_layer_token_embd", "engram.token_embd"] {
            for suffix in [".scale", ".weight"] {
                assert_eq!(
                    report.iter().any(|r| r.name == format!("{base}{suffix}")),
                    mode == PleExportMode::PleOnly
                );
            }
        }
    }
    let mut filtered = Source::new("llama");
    filtered.add("per_layer_token_embd.weight", &[96, 3], vec![1.0; 96 * 3]);
    filtered.add(WEIGHT, &[64, 3], vec![1.0; 64 * 3]);
    let opts = QuantizeOptions {
        ple_export: PleExportMode::NoPle,
        ..explicit("token_embd=nvfp4")
    };
    let report = quantize(&filtered, &out, QuantType::NVFP4, &opts).unwrap();
    assert_eq!(report.len(), 2);
    assert!(report.iter().all(|r| r.name.starts_with("blk.0.attn_q.")));
}

#[test]
fn nvfp4_streams_both_passes_and_dequantizes_zero_tiny_and_max_experts() {
    let dir = TmpPath::dir("nvfp4-streaming", "files");
    let mut src = Source::new("qwen3moe");
    let name = "blk.0.ffn_up_exps.weight";
    let mut values = vec![-0.0; 64 * 3];
    values.extend(vec![42.0 * f32::MIN_POSITIVE; 64 * 3]);
    values.extend(vec![f32::MAX; 64 * 3]);
    let dense: Vec<_> = (0..64 * 9).map(|i| (i % 29) as f32 / 29.0 - 0.5).collect();
    values.extend_from_slice(&dense[..64 * 3]);
    src.add(name, &[64, 3, 4], values);
    src.add(WEIGHT, &[64, 9], dense);
    let input = dir.join("dense.gguf");
    src.save(&input);
    let output = dir.join("disk.gguf");
    let report = quantize_gguf(
        &input,
        &output,
        QuantType::NVFP4,
        &QuantizeOptions {
            threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let streamed = dir.join("streamed.gguf");
    let opts = QuantizeOptions {
        threads: 4,
        ..Default::default()
    };
    assert_eq!(
        quantize(&src, &streamed, QuantType::NVFP4, &opts).unwrap(),
        report
    );
    assert_eq!(src.visits.get(), 4);
    assert_eq!(
        std::fs::read(&output).unwrap(),
        std::fs::read(&streamed).unwrap()
    );
    let g = Gguf::open(&output, Device::Cpu).unwrap();
    assert_eq!(g.get("general.file_type").unwrap().as_u64(), Some(39));
    let scale = "blk.0.ffn_up_exps.scale";
    assert_eq!(g.info(scale).unwrap().dims, [4]);
    let i = g.tensors().iter().position(|t| t.name == scale).unwrap();
    assert_eq!(g.tensors()[i + 1].name, name);
    let scales = g.array(scale).unwrap().to_vec().unwrap();
    assert_eq!(
        scales,
        [
            1.0,
            f32::MIN_POSITIVE,
            nvfp4_slice_scale(f32::MAX),
            nvfp4_slice_scale(0.5)
        ]
    );

    let format = GgufFormat::NVFP4;
    let raw = g.raw_bytes(name).unwrap();
    assert_eq!(raw[..3 * 36], [0; 3 * 36]);
    let per_row: Vec<_> = scales.iter().flat_map(|&s| [s; 3]).collect();
    let mut planes = repack(format, &raw, 12, 64).unwrap();
    apply_nvfp4_scales(&mut planes.meta, 12, 64, &per_row).unwrap();
    let want: Vec<_> = (0..12)
        .flat_map(|r| (0..64).map(move |k| (r, k)))
        .map(|(r, k)| dequant_f32(format, &planes, 64, r, k).to_bits())
        .collect();
    for dev in [Device::Cpu, Device::Gpu] {
        let weight =
            GgufWeight::from_blocks_scaled(&raw, format, &[4, 3, 64], dev, &scales).unwrap();
        assert_eq!(
            weight
                .try_dequantize(Dtype::F32)
                .unwrap()
                .to_bits()
                .unwrap(),
            want
        );
    }
    let expert = |dev, fast| {
        let weight =
            GgufWeight::from_blocks_scaled(&raw, format, &[4, 3, 64], dev, &scales).unwrap();
        let mut basis = [0.0f32; 64];
        basis[0] = 1.0;
        if fast {
            let x = Array::from_slice(&basis, &[1, 1, 64], dev).unwrap();
            let id = Array::from_indices(&[3], &[1, 1], dev).unwrap();
            x.try_fast_gather_gguf_matmul(&id, &weight).unwrap()
        } else {
            let x = Array::from_slice(&basis.repeat(4), &[1, 4, 64], dev).unwrap();
            let ids = Array::from_indices(&[0, 1, 2, 3], &[1, 4], dev).unwrap();
            x.try_gather_gguf_matmul(&ids, &weight).unwrap()
        }
    };
    let exact_gpu = expert(Device::Gpu, false);
    let exact_cpu = expert(Device::Cpu, false);
    assert_eq!(exact_gpu.to_bits().unwrap(), exact_cpu.to_bits().unwrap());
    let fast = expert(Device::Gpu, true);
    assert_eq!(
        fast.to_bits().unwrap(),
        expert(Device::Gpu, true).to_bits().unwrap()
    );
    let exact: Vec<f32> = exact_cpu.to_vec().unwrap();
    let fast: Vec<f32> = fast.to_vec().unwrap();
    assert_eq!(fast.len(), 3);
    for (a, &b) in fast.into_iter().zip(&exact[9..]) {
        assert!(a.is_finite() && b.is_finite() && (a - b).abs() <= 1e-4 * b.abs().max(1.0));
    }

    let raw = g.raw_bytes(WEIGHT).unwrap();
    let scale: Vec<f32> = g.array("blk.0.attn_q.scale").unwrap().to_vec().unwrap();
    let gpu = GgufWeight::from_blocks_scaled(&raw, format, &[9, 64], Device::Gpu, &scale).unwrap();
    let cpu = GgufWeight::from_blocks_scaled(&raw, format, &[9, 64], Device::Cpu, &scale).unwrap();
    assert_eq!(
        gpu.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap(),
        cpu.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap(),
    );
    let input: Vec<_> = (0..64).map(|i| (i % 17) as f32 / 17.0 - 0.5).collect();
    for (dtype, tol) in [(Dtype::F32, 5e-4), (Dtype::F16, 3e-3), (Dtype::BF16, 2e-2)] {
        let x = |dev| {
            Array::from_slice(&input, &[1, 64], dev)
                .unwrap()
                .try_astype(dtype)
                .unwrap()
        };
        let xg = x(Device::Gpu);
        let exact = x(Device::Cpu).try_gguf_matmul(&cpu).unwrap();
        assert_eq!(
            xg.try_gguf_matmul(&gpu).unwrap().to_bits().unwrap(),
            exact.to_bits().unwrap()
        );
        let fast = || xg.try_fast_gguf_matmul(&gpu).unwrap();
        let first = fast();
        assert_eq!(first.to_bits().unwrap(), fast().to_bits().unwrap());
        let want: Vec<f32> = exact.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        let got: Vec<f32> = first.try_astype(Dtype::F32).unwrap().to_vec().unwrap();
        assert_eq!(got.len(), want.len());
        for (a, b) in got.into_iter().zip(want) {
            assert!(
                a.is_finite() && b.is_finite() && (a - b).abs() <= tol * b.abs().max(1.0),
                "{dtype:?} qmv: got {a}, expected {b}, tolerance {tol}"
            );
        }
    }
}

#[test]
fn nvfp4_non_finite_reports_global_index_and_keeps_existing_file() {
    let dir = TmpPath::dir("nvfp4-non-finite", "files");
    let output = dir.join("output.gguf");
    std::fs::write(&output, b"previous output").unwrap();
    let mut src = Source::new("llama");
    let mut values = vec![1.0; 64 * 4];
    values[193] = f32::NEG_INFINITY;
    src.add(WEIGHT, &[64, 4], values);
    assert_eq!(
        quantize(&src, &output, QuantType::NVFP4, &QuantizeOptions::default()).unwrap_err(),
        Error::Format(format!(
            "quantize NVFP4: tensor {WEIGHT:?} has non-finite value -inf at element 193"
        ))
    );
    assert_eq!(src.visits.get(), 1);
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
    assert_eq!(std::fs::read(&output).unwrap(), b"previous output");
}

#[test]
fn nvfp4_interrupt_both_passes_is_atomic_and_disk_uses_zero_owned_bytes() {
    const CHILD: &str = "RUSTYMETAL_NVFP4_INTERRUPT_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "nvfp4::nvfp4_interrupt_both_passes_is_atomic_and_disk_uses_zero_owned_bytes",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stdout)
        );
    } else {
        check_interrupt_atomicity();
    }
}

fn check_interrupt_atomicity() {
    let dir = TmpPath::dir("nvfp4-interrupt", "files");
    let output = dir.join("output.gguf");
    std::fs::write(&output, b"previous output").unwrap();
    let mut src = Source::new("llama");
    src.add(WEIGHT, &[64, 4], vec![1.0; 256]);
    let opts = QuantizeOptions::default();
    for pass in [1, 2] {
        src.visits.set(0);
        src.stop_at = Some(pass);
        assert_eq!(
            quantize(&src, &output, QuantType::NVFP4, &opts).unwrap_err(),
            Error::Interrupted
        );
        assert_eq!(src.visits.get(), pass);
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(std::fs::read(&output).unwrap(), b"previous output");
    }
    let input = dir.join("source.gguf");
    src.save(&input);
    quantize_gguf(&input, &output, QuantType::NVFP4, &opts).unwrap();
    assert_eq!(rustymetal::alloc::peak_owned_bytes(), 0);
}
