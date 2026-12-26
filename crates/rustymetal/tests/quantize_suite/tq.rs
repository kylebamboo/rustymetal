//! TQ1_0 / TQ2_0 pre-write refusal, fallback, promotion, PLE, 0-ULP dequant/matmul, and zero-owned-bytes tests.

use reference::gguf::{GgufFormat, dequant_f32, repack};
use rustymetal::gguf::{GgmlType, Gguf, TensorInfo, Value};
use rustymetal::gguf_quantize::{
    PlanOverrides, QuantImatrix, QuantSource, QuantType, QuantizeOptions, plan, quantize, quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, PleExportMode, TensorSpec};
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::{Array, Device, Dtype, Error, GgufWeight, Result};
use std::cell::Cell;
use std::path::PathBuf;

use crate::tmp_path::TmpPath;

const WEIGHT: &str = "blk.0.attn_q.weight";

struct Source {
    md: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    data: Vec<Vec<f32>>,
    visits: Cell<usize>,
}

impl Source {
    fn new(arch: &str) -> Self {
        let mut md = vec![
            ("general.architecture".into(), Value::String(arch.into())),
            ("tokenizer.ggml.model".into(), Value::String("llama".into())),
        ];
        for name in ["block_count", "context_length", "embedding_length", "attention.head_count"] {
            md.push((format!("{arch}.{name}"), Value::U32(1)));
        }
        Self { md, tensors: vec![], data: vec![], visits: Cell::new(0) }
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
            .map(|t| TensorSpec { name: t.name.clone(), ty: t.ty, dims: t.dims.clone() })
            .collect();
        let mut w = GgufWriter::new(std::fs::File::create(path).unwrap(), &self.md, specs).unwrap();
        for i in 0..self.tensors.len() {
            w.write_tensor(&self.tensor_bytes(i).unwrap()).unwrap();
        }
        w.finish().unwrap();
    }
}

impl QuantSource for Source {
    fn metadata(&self) -> &[(String, Value)] { &self.md }
    fn tensors(&self) -> &[TensorInfo] { &self.tensors }
    fn input_files(&self) -> Vec<PathBuf> { vec![] }
    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        Ok(self.data[i].iter().flat_map(|x| x.to_le_bytes()).collect())
    }
    fn visit_tensor_slabs(
        &self, i: usize, slab_rows: usize, visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        self.visits.set(self.visits.get() + 1);
        let k = self.tensors[i].dims[0];
        assert!(slab_rows > 0 && slab_rows * k * 24 <= 1536 * 1024 * 1024);
        for slab in self.data[i].chunks(slab_rows.min(2) * k) {
            let bytes: Vec<_> = slab.iter().flat_map(|v| v.to_le_bytes()).collect();
            visit(&bytes)?;
        }
        Ok(())
    }
}

fn explicit(rule: &str) -> QuantizeOptions {
    let mut overrides = PlanOverrides::default();
    overrides.push_tensor_type(rule).unwrap();
    QuantizeOptions { overrides, ..Default::default() }
}

#[test]
fn tq_prewrite_imatrix_overrides_fallback_promotion_and_ple() {
    let experts = "blk.0.ffn_up_exps.weight";
    let imatrix = QuantImatrix {
        file_name: "weights.gguf".into(),
        imatrix: Imatrix {
            format: ImatrixFormat::Gguf,
            datasets: vec![],
            chunk_count: 1,
            chunk_size: 1,
            entries: [
                (WEIGHT.into(), ImatrixEntry { in_sum2: vec![1.0; 256], counts: vec![1], in_sum: None }),
                (experts.into(), ImatrixEntry { in_sum2: vec![1.0; 512], counts: vec![1, 1], in_sum: None }),
            ]
            .into(),
        },
    };

    for (qt, ty, cli, label) in [
        (QuantType::TQ1_0, GgmlType::TQ1_0, "tq1_0", "TQ1_0"),
        (QuantType::TQ2_0, GgmlType::TQ2_0, "tq2_0", "TQ2_0"),
    ] {
        // 1. Pure --imatrix refusal pre-write (0 reads, existing output preserved) + mixed imatrix accept.
        let mut src = Source::new("qwen3moe");
        src.add(WEIGHT, &[256, 3], vec![0.25; 768]);
        src.add(experts, &[256, 3, 2], vec![0.5; 1536]);
        src.add("per_layer_token_embd.weight", &[256, 3], vec![0.5; 768]);
        let out = TmpPath::new("tq-imatrix", "gguf");
        std::fs::write(&out, b"previous output").unwrap();
        let pure_im = QuantizeOptions { imatrix: Some(imatrix.clone()), ..Default::default() };
        assert_eq!(
            quantize(&src, &out, qt, &pure_im).unwrap_err(),
            Error::InvalidArgument(format!(
                "quantize: --imatrix is not supported with --type {cli} ({label} does not use importance weights; pass --imatrix only with a weighted --tensor-type/--output-tensor-type override)"
            )),
        );
        assert_eq!(src.visits.get(), 0);
        assert_eq!(std::fs::read(&out).unwrap(), b"previous output");

        for (run_qt, rule) in [(qt, "attn_q=q4_k".to_string()), (QuantType::Q4KM, format!("_exps={cli}"))] {
            let mut opts = explicit(&rule);
            opts.imatrix = Some(imatrix.clone());
            let report = quantize(&src, &out, run_qt, &opts).unwrap();
            assert!(report.iter().any(|r| r.name == WEIGHT && r.imatrix));
            assert!(report.iter().any(|r| r.name == experts && r.to == ty && !r.imatrix));
        }

        // 2. --no-ple and --ple-only filtering (0 companion .scale tensors).
        for mode in [PleExportMode::NoPle, PleExportMode::PleOnly] {
            let opts = QuantizeOptions { ple_export: mode, ..Default::default() };
            let report = quantize(&src, &out, qt, &opts).unwrap();
            assert!(!report.iter().any(|r| r.name.ends_with(".scale")));
            assert_eq!(
                report.iter().any(|r| r.name == "per_layer_token_embd.weight" && r.to == ty),
                mode == PleExportMode::PleOnly,
            );
        }

        // 3. Explicit K=128 and K=0 overrides refuse pre-write across all 5 override sites vs default F16 fallback.
        for k in [128usize, 0] {
            for (name, kind) in [
                (WEIGHT, "regex-same"),
                (WEIGHT, "regex-other"),
                ("output.weight", "untied-output"),
                ("token_embd.weight", "tied-output"),
                ("token_embd.weight", "embedding"),
                ("per_layer_token_embd.weight", "ple-regex"),
                ("per_layer_token_embd.weight", "ple-embd"),
            ] {
                let mut u = Source::new("llama");
                u.add(name, &[k, 4], vec![1.0; k * 4]);
                let (run_qt, opts) = match kind {
                    "regex-same" => (qt, explicit(&format!("attn_q={cli}"))),
                    "regex-other" => (QuantType::Q8_0, explicit(&format!("attn_q={cli}"))),
                    "untied-output" | "tied-output" => (
                        qt,
                        QuantizeOptions {
                            overrides: PlanOverrides { output_tensor_type: Some(ty), ..Default::default() },
                            ..Default::default()
                        },
                    ),
                    "embedding" => (
                        qt,
                        QuantizeOptions {
                            overrides: PlanOverrides { token_embedding_type: Some(ty), ..Default::default() },
                            ..Default::default()
                        },
                    ),
                    "ple-regex" => (
                        qt,
                        QuantizeOptions { ple_export: PleExportMode::PleOnly, ..explicit(&format!("per_layer={cli}")) },
                    ),
                    _ => (
                        qt,
                        QuantizeOptions {
                            ple_export: PleExportMode::PleOnly,
                            overrides: PlanOverrides { token_embedding_type: Some(ty), ..Default::default() },
                            ..Default::default()
                        },
                    ),
                };
                std::fs::write(&out, b"previous output").unwrap();
                assert_eq!(
                    quantize(&u, &out, run_qt, &opts).unwrap_err(),
                    Error::InvalidArgument(format!(
                        "quantize {label}: tensor {name:?} inner dimension K={k} is not a positive multiple of 256"
                    )),
                    "{label} {kind} K={k}",
                );
                assert_eq!(u.visits.get(), 0, "{label} {kind} K={k} must refuse pre-write");
                assert_eq!(std::fs::read(&out).unwrap(), b"previous output");
            }
        }
        let mut unaligned = Source::new("llama");
        unaligned.add(WEIGHT, &[128, 4], vec![1.0; 128 * 4]);
        let fb = quantize(&unaligned, &out, qt, &QuantizeOptions::default()).unwrap();
        assert_eq!(fb.len(), 1);
        assert_eq!(fb[0].to, GgmlType::F16);

        // 4. Promotion rules: untied output & tied token_embd -> Q6_K (K%256==0) else Q8_0; untied token_embd -> qt.base().
        let mut untied = Source::new("llama");
        untied.add("token_embd.weight", &[256, 4], vec![0.5; 1024]);
        untied.add(WEIGHT, &[256, 4], vec![0.5; 1024]);
        untied.add("output.weight", &[256, 4], vec![0.5; 1024]);
        assert_eq!(plan(&untied, qt).unwrap(), [ty, ty, GgmlType::Q6_K]);

        let mut tied = Source::new("llama");
        tied.add("token_embd.weight", &[256, 4], vec![0.5; 1024]);
        tied.add(WEIGHT, &[256, 4], vec![0.5; 1024]);
        assert_eq!(plan(&tied, qt).unwrap(), [GgmlType::Q6_K, ty]);

        let mut tied_small = Source::new("llama");
        tied_small.add("token_embd.weight", &[128, 4], vec![0.5; 512]);
        assert_eq!(plan(&tied_small, qt).unwrap(), [GgmlType::Q8_0]);

        // 5. Non-finite input fails atomically without replacing existing output.
        let dir = TmpPath::dir("tq-nonfinite", "files");
        let nf_out = dir.join("out.gguf");
        std::fs::write(&nf_out, b"previous output").unwrap();
        let mut nf = Source::new("llama");
        let mut vals = vec![0.5; 256 * 2];
        vals[300] = f32::INFINITY;
        nf.add(WEIGHT, &[256, 2], vals);
        let err = quantize(&nf, &nf_out, qt, &QuantizeOptions::default()).unwrap_err();
        assert!(matches!(&err, Error::InvalidArgument(s) if s.contains("not finite") && s.contains("index 44")), "{err:?}");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1);
        assert_eq!(std::fs::read(&nf_out).unwrap(), b"previous output");
    }
}

#[test]
fn tq_dequantize_and_matmul_0ulp_gpu_cpu_ref_and_cross_format_parity() {
    let dir = TmpPath::dir("tq-0ulp", "files");
    let mut src = Source::new("qwen3moe");
    let exps = "blk.0.ffn_up_exps.weight";
    let mut exp_vals = vec![-0.0f32; 256 * 3];
    exp_vals.extend(vec![f32::from_bits(0x0020_0000); 256 * 3]);
    exp_vals.extend((0..256 * 3).map(|i| match i % 3 { 0 => 1.5, 1 => -1.5, _ => 0.0 }));
    let dense: Vec<f32> = (0..256 * 5).map(|i| ((i * 37) % 29) as f32 / 14.0 - 1.0).collect();
    exp_vals.extend_from_slice(&dense[..256 * 3]);
    src.add(exps, &[256, 3, 4], exp_vals);
    src.add(WEIGHT, &[256, 5], dense);
    let input = dir.join("dense.gguf");
    src.save(&input);

    let mut prev_dense_mm: Option<Vec<u32>> = None;
    let mut prev_moe_mm: Option<Vec<u32>> = None;

    for (qt, fmt, ftype) in [
        (QuantType::TQ1_0, GgufFormat::TQ1_0, 36u64),
        (QuantType::TQ2_0, GgufFormat::TQ2_0, 37u64),
    ] {
        let disk = dir.join(format!("{qt:?}-disk.gguf"));
        let streamed = dir.join(format!("{qt:?}-stream.gguf"));
        let r1 = quantize_gguf(&input, &disk, qt, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
        let r4 = quantize(&src, &streamed, qt, &QuantizeOptions { threads: 4, ..Default::default() }).unwrap();
        assert_eq!(r1, r4);
        assert_eq!(std::fs::read(&disk).unwrap(), std::fs::read(&streamed).unwrap());

        let g = Gguf::open(&disk, Device::Cpu).unwrap();
        assert_eq!(g.get("general.file_type").and_then(|v| v.as_u64()), Some(ftype));

        // 3-D MoE 0-ULP GPU == CPU == reference::gguf::dequant_f32 + gather matmul.
        let raw_e = g.raw_bytes(exps).unwrap();
        let planes = repack(fmt, &raw_e, 12, 256).unwrap();
        let want: Vec<u32> = (0..12)
            .flat_map(|r| (0..256).map(move |k| (r, k)))
            .map(|(r, k)| dequant_f32(fmt, &planes, 256, r, k).to_bits())
            .collect();
        for dev in [Device::Cpu, Device::Gpu] {
            let w = GgufWeight::from_blocks(&raw_e, fmt, &[4, 3, 256], dev).unwrap();
            assert_eq!(w.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap(), want);
        }
        let moe_mm = |dev| {
            let w = GgufWeight::from_blocks(&raw_e, fmt, &[4, 3, 256], dev).unwrap();
            let x_vals: Vec<f32> = (0..4 * 256).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
            let x = Array::from_slice(&x_vals, &[1, 4, 256], dev).unwrap();
            let ids = Array::from_indices(&[0, 1, 2, 3], &[1, 4], dev).unwrap();
            x.try_gather_gguf_matmul(&ids, &w).unwrap().to_bits().unwrap()
        };
        let moe_gpu = moe_mm(Device::Gpu);
        assert_eq!(moe_gpu, moe_mm(Device::Cpu));
        if let Some(prev) = &prev_moe_mm {
            assert_eq!(&moe_gpu, prev, "TQ1_0 == TQ2_0 MoE gather matmul");
        } else {
            prev_moe_mm = Some(moe_gpu);
        }

        // Dense 2-D 0-ULP GPU == CPU == reference::gguf::dequant_f32 + F32/F16/BF16 matmul.
        let raw_d = g.raw_bytes(WEIGHT).unwrap();
        let planes_d = repack(fmt, &raw_d, 5, 256).unwrap();
        let want_d: Vec<u32> = (0..5)
            .flat_map(|r| (0..256).map(move |k| (r, k)))
            .map(|(r, k)| dequant_f32(fmt, &planes_d, 256, r, k).to_bits())
            .collect();
        let wg = GgufWeight::from_blocks(&raw_d, fmt, &[5, 256], Device::Gpu).unwrap();
        let wc = GgufWeight::from_blocks(&raw_d, fmt, &[5, 256], Device::Cpu).unwrap();
        assert_eq!(wg.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap(), want_d);
        assert_eq!(wc.try_dequantize(Dtype::F32).unwrap().to_bits().unwrap(), want_d);

        let inp: Vec<f32> = (0..256).map(|i| (i % 17) as f32 / 17.0 - 0.5).collect();
        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let xg = Array::from_slice(&inp, &[1, 256], Device::Gpu).unwrap().try_astype(dtype).unwrap();
            let xc = Array::from_slice(&inp, &[1, 256], Device::Cpu).unwrap().try_astype(dtype).unwrap();
            let yg = xg.try_gguf_matmul(&wg).unwrap().to_bits().unwrap();
            let yc = xc.try_gguf_matmul(&wc).unwrap().to_bits().unwrap();
            assert_eq!(yg, yc, "{qt:?} {dtype:?} GPU == CPU");
            if dtype == Dtype::F32 {
                if let Some(prev) = &prev_dense_mm {
                    assert_eq!(&yg, prev, "TQ1_0 == TQ2_0 dense matmul");
                } else {
                    prev_dense_mm = Some(yg);
                }
            }
        }
    }
}

#[test]
fn tq_disk_quantize_uses_zero_owned_bytes() {
    const CHILD: &str = "RUSTYMETAL_TQ_ZERO_OWNED_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tq::tq_disk_quantize_uses_zero_owned_bytes"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stdout));
    } else {
        let dir = TmpPath::dir("tq-zero-owned", "files");
        let mut src = Source::new("llama");
        src.add(WEIGHT, &[256, 4], vec![0.5; 1024]);
        let input = dir.join("source.gguf");
        src.save(&input);
        for qt in [QuantType::TQ1_0, QuantType::TQ2_0] {
            let out = dir.join(format!("{qt:?}.gguf"));
            quantize_gguf(&input, &out, qt, &QuantizeOptions::default()).unwrap();
        }
        assert_eq!(rustymetal::alloc::peak_owned_bytes(), 0);
    }
}
