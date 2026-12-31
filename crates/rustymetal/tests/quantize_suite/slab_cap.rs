//! Cold-start RSS, zero-`mmap`, zero-GPU, wide-row, exact `64 MiB` boundary, and decoupled HF
//! head-budget verification for universal `<= 64 MiB` slabbing (`convert-s1`).
#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use rustymetal::gguf::{GgmlType, TensorInfo, Value};
use rustymetal::gguf_quantize::{
    HfSource, QuantImatrix, QuantSource, QuantType, QuantizeOptions, quantize, quantize_gguf,
};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::hf_to_gguf::ConvertOptions;
use rustymetal::imatrix::{Imatrix, ImatrixEntry, ImatrixFormat};
use rustymetal::safetensors::{
    DiskSafeTensors, RawTensorSpec, ShardedSafetensorsWriter, ShardedWriteOptions,
};
use rustymetal::{Error, Result};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::path::{Path, PathBuf};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
}

fn minimal_gguf_meta(arch: &str, embd: u32, heads: u32) -> Vec<(String, Value)> {
    vec![
        ("general.architecture".into(), Value::String(arch.into())),
        (format!("{arch}.block_count"), Value::U32(1)),
        (format!("{arch}.context_length"), Value::U32(64)),
        (format!("{arch}.embedding_length"), Value::U32(embd)),
        (format!("{arch}.attention.head_count"), Value::U32(heads)),
        ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
    ]
}

fn fill_bf16_pattern(buf: &mut [u8], seed: u32) {
    for (i, slot) in buf.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = (((i as u32).wrapping_mul(1103515245).wrapping_add(seed) >> 16) as i32 % 1024 - 512)
            as f32
            * 0.00390625;
        *slot = reference::fp::f32_to_bf16(v).to_le_bytes();
    }
}

fn write_streamed_gguf(
    path: &Path,
    md: &[(String, Value)],
    specs: Vec<TensorSpec>,
    seed: u32,
) {
    let f = File::create(path).unwrap();
    let mut w = GgufWriter::new(BufWriter::with_capacity(4 << 20, f), md, specs.clone()).unwrap();
    let mut slab = vec![0u8; 4 << 20];
    fill_bf16_pattern(&mut slab, seed);
    for (ti, _sp) in specs.iter().enumerate() {
        let nbytes = w.begin_tensor().unwrap();
        let mut rem = nbytes;
        while rem > 0 {
            let take = rem.min(slab.len());
            if ti % 2 == 1 && take >= 2 {
                slab[0] ^= 0x01;
            }
            w.write_tensor_chunk(&slab[..take]).unwrap();
            rem -= take;
        }
        w.end_tensor().unwrap();
    }
    w.finish().unwrap();
}

/// Stream-build a minimal Llama HF directory with explicit BF16 weights (zero `Array`, zero GPU).
fn write_streamed_llama_hf_dir(
    dir: &Path,
    hidden: usize,
    heads: usize,
    kv_heads: usize,
    hd: usize,
    ff: usize,
    unpadded_mlx_extra: bool,
) {
    let vocab = 704usize;
    let cfg = format!(
        r#"{{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "vocab_size": {vocab},
  "hidden_size": {hidden},
  "intermediate_size": {ff},
  "num_hidden_layers": 1,
  "num_attention_heads": {heads},
  "num_key_value_heads": {kv_heads},
  "head_dim": {hd},
  "max_position_embeddings": 128,
  "rms_norm_eps": 1e-5,
  "rope_theta": 10000.0,
  "tie_word_embeddings": true
}}"#
    );
    std::fs::write(dir.join("config.json"), cfg).unwrap();
    std::fs::copy(fixtures().join("tokenizer_llama3.json"), dir.join("tokenizer.json")).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        r#"{"tokenizer_class":"PreTrainedTokenizerFast","bos_token":"<|begin_of_text|>","eos_token":"<|eot_id|>","clean_up_tokenization_spaces":true}"#,
    )
    .unwrap();

    let q_rows = heads * hd;
    let kv_rows = kv_heads * hd;
    let specs = vec![
        RawTensorSpec { name: "model.embed_tokens.weight".into(), dtype: "BF16".into(), shape: vec![vocab, hidden] },
        RawTensorSpec { name: "model.norm.weight".into(), dtype: "BF16".into(), shape: vec![hidden] },
        RawTensorSpec { name: "model.layers.0.input_layernorm.weight".into(), dtype: "BF16".into(), shape: vec![hidden] },
        RawTensorSpec { name: "model.layers.0.post_attention_layernorm.weight".into(), dtype: "BF16".into(), shape: vec![hidden] },
        RawTensorSpec { name: "model.layers.0.self_attn.q_proj.weight".into(), dtype: "BF16".into(), shape: vec![q_rows, hidden] },
        RawTensorSpec { name: "model.layers.0.self_attn.k_proj.weight".into(), dtype: "BF16".into(), shape: vec![kv_rows, hidden] },
        RawTensorSpec { name: "model.layers.0.self_attn.v_proj.weight".into(), dtype: "BF16".into(), shape: vec![kv_rows, hidden] },
        RawTensorSpec { name: "model.layers.0.self_attn.o_proj.weight".into(), dtype: "BF16".into(), shape: vec![hidden, q_rows] },
        RawTensorSpec { name: "model.layers.0.mlp.gate_proj.weight".into(), dtype: "BF16".into(), shape: vec![ff, hidden] },
        RawTensorSpec { name: "model.layers.0.mlp.up_proj.weight".into(), dtype: "BF16".into(), shape: vec![ff, hidden] },
        RawTensorSpec { name: "model.layers.0.mlp.down_proj.weight".into(), dtype: "BF16".into(), shape: vec![hidden, ff] },
    ];
    let mut writer = ShardedSafetensorsWriter::create(dir, specs.clone(), ShardedWriteOptions::default()).unwrap();
    let mut slab = vec![0u8; 4 << 20];
    fill_bf16_pattern(&mut slab, 42);
    for sp in &specs {
        let mut rem = writer.begin_tensor(&sp.name).unwrap() as usize;
        while rem > 0 {
            let take = rem.min(slab.len());
            writer.write_chunk(&slab[..take]).unwrap();
            rem -= take;
        }
        writer.end_tensor().unwrap();
    }
    writer.finish().unwrap();

    if unpadded_mlx_extra {
        // Rewrite shard with an odd (data_start % 8 == 3) unpadded header to prove zero-mmap MLX path.
        let p = dir.join("model.safetensors");
        let st = DiskSafeTensors::open(&p).unwrap();
        let mut entries = Vec::new();
        let mut off = 0usize;
        for t in st.tensors() {
            let n = t.end - t.begin;
            entries.push(format!(
                "\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{},{}]}}",
                t.name,
                t.dtype,
                t.shape,
                off,
                off + n
            ));
            off += n;
        }
        let mut hdr = format!("{{{}}}", entries.join(","));
        while (8 + hdr.len()) % 8 != 3 {
            hdr.push(' ');
        }
        let unpadded = dir.join("model.unpadded.tmp");
        let mut f = BufWriter::with_capacity(4 << 20, File::create(&unpadded).unwrap());
        use std::io::Write as _;
        f.write_all(&(hdr.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr.as_bytes()).unwrap();
        for t in st.tensors() {
            st.visit_slabs(&t.name, 4 << 20, &mut |chunk| {
                f.write_all(chunk).map_err(|e| Error::Io(e.to_string()))
            })
            .unwrap();
        }
        f.flush().unwrap();
        drop(f);
        drop(st);
        std::fs::rename(&unpadded, &p).unwrap();
        assert_eq!(DiskSafeTensors::open(&p).unwrap().data_start() % 8, 3);
    }
}

/// Streaming synthetic `QuantSource` for testing wide-row and exact `64 MiB` boundary acceptance
/// without writing huge files to disk, recording exact `slab_rows`, emitted bytes, and (when
/// `measure_heap` is enabled on single-thread runs) observed live heap peak via `TestAllocator`.
struct WideRowSource {
    md: Vec<(String, Value)>,
    tensors: Vec<TensorInfo>,
    last_slab_rows: Cell<usize>,
    max_emitted_raw: Cell<usize>,
    measure_heap: bool,
    max_observed_live: Cell<usize>,
}

impl WideRowSource {
    fn new(name: &str, ty: GgmlType, dims: Vec<usize>) -> Self {
        Self::with_heap_probe(name, ty, dims, false)
    }

    fn with_heap_probe(name: &str, ty: GgmlType, dims: Vec<usize>, measure_heap: bool) -> Self {
        let nbytes = TensorSpec { name: name.into(), ty, dims: dims.clone() }.nbytes().unwrap();
        let md = minimal_gguf_meta("llama", 256, 4);
        let tensors = vec![TensorInfo { name: name.into(), ty, dims, offset: 0, nbytes }];
        Self {
            md,
            tensors,
            last_slab_rows: Cell::new(0),
            max_emitted_raw: Cell::new(0),
            measure_heap,
            max_observed_live: Cell::new(0),
        }
    }
}

impl QuantSource for WideRowSource {
    fn metadata(&self) -> &[(String, Value)] {
        &self.md
    }
    fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }
    fn tensor_bytes(&self, i: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.visit_tensor_slabs(i, usize::MAX, &mut |s| {
            out.extend_from_slice(s);
            Ok(())
        })?;
        Ok(out)
    }
    fn visit_tensor_slabs(
        &self,
        i: usize,
        slab_rows: usize,
        visit: &mut dyn FnMut(&[u8]) -> Result<()>,
    ) -> Result<()> {
        let t = &self.tensors[i];
        let rb = t.row_bytes().max(1);
        let total_rows = t.nbytes / rb;
        let step = slab_rows.clamp(1, total_rows.max(1));
        self.last_slab_rows.set(step);
        let mut buf = vec![0u8; step * rb];
        fill_bf16_pattern(&mut buf, 123);
        let mut done = 0;
        while done < total_rows {
            let n = step.min(total_rows - done);
            self.max_emitted_raw.set(self.max_emitted_raw.get().max(n * rb));
            if self.measure_heap {
                let (res, usage) = metal::test_alloc::heap_usage(|| visit(&buf[..n * rb]));
                res?;
                self.max_observed_live
                    .set(self.max_observed_live.get().max(buf.len() + usage.peak_bytes));
            } else {
                visit(&buf[..n * rb])?;
            }
            done += n;
        }
        Ok(())
    }
    fn input_files(&self) -> Vec<PathBuf> {
        Vec::new()
    }
}

#[cfg(target_os = "macos")]
#[test]
fn parallel_q4k_slab_payload() {
    use crate::slab_alloc_trace::{self, RAW_ROW_BYTES, WIDTH};

    struct TracedSource(WideRowSource);

    impl QuantSource for TracedSource {
        fn metadata(&self) -> &[(String, Value)] {
            self.0.metadata()
        }

        fn tensors(&self) -> &[TensorInfo] {
            self.0.tensors()
        }

        fn tensor_bytes(&self, _: usize) -> Result<Vec<u8>> {
            panic!("parallel slab case must stream tensor rows");
        }

        fn visit_tensor_slabs(
            &self,
            i: usize,
            slab_rows: usize,
            visit: &mut dyn FnMut(&[u8]) -> Result<()>,
        ) -> Result<()> {
            assert_eq!(slab_rows, 4, "converter must plan a four-row slab");
            let rows = self.tensors()[i].dims[1];
            eprintln!("slab-trace input");
            let mut raw = vec![0; slab_rows * RAW_ROW_BYTES];
            for first in (0..rows).step_by(slab_rows) {
                let count = (rows - first).min(slab_rows);
                let chunk = &mut raw[..count * RAW_ROW_BYTES];
                // Give the tail different data so re-emitting row zero cannot pass parity.
                fill_bf16_pattern(chunk, 123 + first as u32 * 65_537);
                eprintln!("slab-trace visit {count}");
                let result = visit(chunk);
                eprintln!("slab-trace returned");
                result?;
            }
            drop(raw);
            eprintln!("slab-trace released");
            Ok(())
        }

        fn input_files(&self) -> Vec<PathBuf> {
            Vec::new()
        }
    }

    slab_alloc_trace::isolated(|rows| {
        let source = TracedSource(WideRowSource::new(
            "blk.0.attn_v.weight",
            GgmlType::BF16,
            vec![WIDTH, rows],
        ));
        let work = TmpPath::dir("rmx_slab_cap", "parallel");
        let parallel = work.join("parallel.gguf");
        let serial = work.join("serial.gguf");
        for (threads, path) in [(4, &parallel), (1, &serial)] {
            let opts = QuantizeOptions { threads, ..Default::default() };
            let report = quantize(&source, path, QuantType::Q4K, &opts).unwrap();
            assert_eq!(report[0].to, GgmlType::Q4_K);
        }
        let parallel = std::fs::read(parallel).unwrap();
        let serial = std::fs::read(serial).unwrap();
        assert!(parallel == serial, "{rows}-row parallel and serial GGUF files differ");
        assert!(!rustymetal::context_initialized(), "allocation trace must stay on the CPU");
    });
}

#[test]
fn slab_cap_2d_and_3d_rss() {
    const ENV: &str = "RUSTYMETAL_SLAB_CAP_ISOLATED";
    match std::env::var(ENV).ok().as_deref() {
        None => {
            let exe = std::env::current_exe().expect("current_exe");
            for mode in ["rss", "boundaries"] {
                let out = std::process::Command::new(&exe)
                    .env(ENV, mode)
                    .args(["--exact", "slab_cap::slab_cap_2d_and_3d_rss", "--nocapture"])
                    .output()
                    .expect("spawn isolated slab_cap child");
                let stderr = String::from_utf8_lossy(&out.stderr);
                let stdout = String::from_utf8_lossy(&out.stdout);
                assert!(
                    out.status.success(),
                    "isolated slab_cap_2d_and_3d_rss ({mode}) failed:\nstdout:\n{stdout}\nstderr:\n{stderr}"
                );
            }
        }
        Some("rss") => run_rss_300m_stage(),
        Some("boundaries") => run_wide_and_head_boundaries_stage(),
        Some(other) => panic!("unexpected {ENV}={other}"),
    }
}

fn run_rss_300m_stage() {
    assert!(!rustymetal::context_initialized(), "cold child must not have GPU context initialized");
    let m0 = rustymetal::weight_file_mappings_created();
    let fp0 = metal::host::self_vm_footprint().expect("self_vm_footprint");
    let mut peak_sampled = fp0.phys_footprint;
    let mut sample_fp = || {
        if let Some(fp) = metal::host::self_vm_footprint() {
            peak_sampled = peak_sampled.max(fp.phys_footprint);
        }
    };

    let work = TmpPath::dir("rmx_slab_cap", "rss_300m");

    // 1. 300+ MiB 2-D + 3-D single GGUF -> Q4_K (stream-built, zero Array).
    let gguf_300 = work.join("in_300m.gguf");
    let specs_300 = vec![
        TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 128] },
        TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 20480] }, // 160 MiB 2-D
        TensorSpec { name: "blk.0.ffn_gate_exps.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 2560, 8] }, // 160 MiB 3-D
    ];
    write_streamed_gguf(&gguf_300, &minimal_gguf_meta("llama", 4096, 32), specs_300, 7);
    sample_fp();
    let out_q4k = work.join("out_q4k.gguf");
    let opts = QuantizeOptions { threads: 4, ..Default::default() };
    quantize_gguf(&gguf_300, &out_q4k, QuantType::Q4K, &opts).unwrap();
    sample_fp();
    std::fs::remove_file(&gguf_300).unwrap();
    std::fs::remove_file(&out_q4k).unwrap();

    // 2. 2-shard split GGUF (zero-mmap DiskGguf::open) -> NVFP4.
    let split1 = work.join("split-00001-of-00002.gguf");
    let split2 = work.join("split-00002-of-00002.gguf");
    let mut md1 = minimal_gguf_meta("llama", 4096, 32);
    md1.push(("split.no".into(), Value::U16(0)));
    md1.push(("split.count".into(), Value::U16(2)));
    md1.push(("split.tensors.count".into(), Value::I32(3)));
    let md2 = vec![
        ("split.no".into(), Value::U16(1)),
        ("split.count".into(), Value::U16(2)),
        ("split.tensors.count".into(), Value::I32(3)),
    ];
    write_streamed_gguf(
        &split1,
        &md1,
        vec![
            TensorSpec { name: "token_embd.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 64] },
            TensorSpec { name: "blk.0.attn_q.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 4096] },
        ],
        11,
    );
    write_streamed_gguf(
        &split2,
        &md2,
        vec![TensorSpec { name: "blk.0.ffn_up_exps.weight".into(), ty: GgmlType::BF16, dims: vec![4096, 512, 4] }],
        13,
    );
    let out_nv = work.join("out_nvfp4.gguf");
    quantize_gguf(&split1, &out_nv, QuantType::NVFP4, &opts).unwrap();
    sample_fp();
    std::fs::remove_file(&split1).unwrap();
    std::fs::remove_file(&split2).unwrap();
    std::fs::remove_file(&out_nv).unwrap();

    // 3. HF dir with full-sized 64 MiB BF16 Llama Q/K slab (heads=4, hd=2048, cols=4096) + unpadded MLX header.
    let hf_dir = work.join("hf_llama_64m");
    std::fs::create_dir_all(&hf_dir).unwrap();
    write_streamed_llama_hf_dir(&hf_dir, 4096, 4, 2, 2048, 256, true);
    let llama_opts = ConvertOptions {
        pre_tokenizer: Some("llama-bpe".into()),
        ..ConvertOptions::new(GgmlType::BF16)
    };
    let hf_src = HfSource::open(&hf_dir, &llama_opts).unwrap();
    let out_hf = work.join("out_hf_q4k.gguf");
    quantize(&hf_src, &out_hf, QuantType::Q4K, &opts).unwrap();
    sample_fp();
    drop(hf_src);
    std::fs::remove_dir_all(&hf_dir).unwrap();
    std::fs::remove_file(&out_hf).unwrap();

    assert_rss_and_isolation(fp0, peak_sampled, m0, 128 * 1024 * 1024);
}

fn run_wide_and_head_boundaries_stage() {
    assert!(!rustymetal::context_initialized(), "cold child must not have GPU context initialized");
    let m0 = rustymetal::weight_file_mappings_created();
    let fp0 = metal::host::self_vm_footprint().expect("self_vm_footprint");
    let mut peak_sampled = fp0.phys_footprint;
    let mut sample_fp = || {
        if let Some(fp) = metal::host::self_vm_footprint() {
            peak_sampled = peak_sampled.max(fp.phys_footprint);
        }
    };
    let work = TmpPath::dir("rmx_slab_cap", "boundaries");
    let opts = QuantizeOptions { threads: 4, ..Default::default() };
    let llama_opts = ConvertOptions {
        pre_tokenizer: Some("llama-bpe".into()),
        ..ConvertOptions::new(GgmlType::BF16)
    };

    // 4. Legal wide-row boundary: k = 6,291,456 BF16 -> Q4_K (row_budget = 39.375 MiB),
    //    both unweighted AND imatrix-weighted with threads = 4!
    let k_wide = 6_291_456usize;
    let wide_src = WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_wide, 2]);
    let out_wide = work.join("out_wide.gguf");
    let rep_w0 = quantize(&wide_src, &out_wide, QuantType::Q4K, &opts).unwrap();
    assert_eq!(rep_w0[0].to, GgmlType::Q4_K);
    sample_fp();
    let mut entries = BTreeMap::new();
    entries.insert(
        "blk.0.attn_v.weight".to_string(),
        ImatrixEntry { in_sum2: vec![1.25f32; k_wide], counts: vec![1], in_sum: None },
    );
    let im = QuantImatrix {
        file_name: "wide.imatrix".into(),
        imatrix: Imatrix {
            format: ImatrixFormat::Gguf,
            entries,
            datasets: vec![],
            chunk_count: 1,
            chunk_size: 0,
        },
    };
    let rep_w1 = quantize(
        &wide_src,
        &out_wide,
        QuantType::Q4K,
        &QuantizeOptions { threads: 4, imatrix: Some(im), ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_w1[0].to, GgmlType::Q4_K);
    assert!(rep_w1[0].imatrix);
    sample_fp();
    std::fs::remove_file(&out_wide).unwrap();

    // 5. Exact 64 MiB limit acceptance vs first oversized unit (Round 3/3 checklist #2) with REAL
    //    observed heap allocation accounting via `metal::test_alloc::TestAllocator`:
    let out_lim = work.join("out_lim.gguf");
    //    (a) COLD BF16 -> IQ3_S FIRST (before warming any tables in this cold subprocess):
    //        k = 10,437,120 -> 2*k + 4*k + (k/256)*110 = 67,107,420 B (1,444 B headroom < IQ3_S table).
    //        `quantize()` MUST warm `IQ3_S` tables before staging any slab so observed live heap
    //        inside `visit` equals 67,107,420 <= 64 MiB!
    let k_fit_iq3s = 10_437_120usize;
    let k_over_iq3s = 10_437_376usize; // 67,109,066 > 67,108,864
    let iq3s_src = WideRowSource::with_heap_probe(
        "blk.0.attn_v.weight",
        GgmlType::BF16,
        vec![k_fit_iq3s, 2],
        true,
    );
    let rep_iq3s = quantize(
        &iq3s_src,
        &out_lim,
        QuantType::IQ3SPure,
        &QuantizeOptions { threads: 1, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_iq3s[0].to, GgmlType::IQ3_S);
    assert_eq!(iq3s_src.last_slab_rows.get(), 1);
    assert_eq!(iq3s_src.max_observed_live.get(), 67_107_420, "cold IQ3_S must warm tables before live slab");
    assert!(iq3s_src.max_observed_live.get() <= 64 * 1024 * 1024);
    assert_eq!(
        quantize(
            &WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_over_iq3s, 2]),
            &out_lim,
            QuantType::IQ3SPure,
            &QuantizeOptions { threads: 1, ..Default::default() },
        )
        .unwrap_err(),
        Error::Unsupported(
            "quantize: row of 67109066 bytes exceeds 64 MiB slab budget for \"blk.0.attn_v.weight\"".into()
        )
    );

    //    (b) Zero per-call heap allocations in `quantize_row_into` across ALL 26 `GgufFormat`s
    //        (including Q4_K, Q8_0, IQ3_S) after `warm_tables`, directly measured via `requested_bytes`.
    let probe_row: Vec<f32> = (0..4096).map(|i| ((i % 97) as f32 - 48.0) * 0.02).collect();
    let probe_w: Vec<f32> = (0..4096).map(|i| 0.5 + (i % 17) as f32 * 0.05).collect();
    for fmt in reference::gguf::GgufFormat::ALL {
        reference::gguf_quant::warm_tables(fmt);
        let mut out_buf = vec![0u8; fmt.raw_len(1, probe_row.len()).unwrap()];
        let (res_w, req_w) = metal::test_alloc::requested_bytes(|| {
            reference::gguf_quant::quantize_row_into(fmt, &probe_row, Some(&probe_w), &mut out_buf)
        });
        res_w.unwrap();
        assert_eq!(req_w, 0, "{fmt:?} weighted quantize_row_into allocated {req_w} B after warm_tables");
        if !matches!(
            fmt,
            reference::gguf::GgufFormat::IQ2XXS
                | reference::gguf::GgufFormat::IQ2XS
                | reference::gguf::GgufFormat::IQ1S
        ) {
            let (res_p, req_p) = metal::test_alloc::requested_bytes(|| {
                reference::gguf_quant::quantize_row_into(fmt, &probe_row, None, &mut out_buf)
            });
            res_p.unwrap();
            assert_eq!(req_p, 0, "{fmt:?} plain quantize_row_into allocated {req_p} B after warm_tables");
        }
    }

    //    (c) BF16 -> Q4_K: last fitting multiple of 256 (`k = 10,225,920`, `67,107,600 B`, 1,264 B headroom)
    //        with observed `TestAllocator::heap_usage` live peak <= 64 MiB + 4-row `threads=4` vs `threads=1`.
    let k_fit_q4k = 10_225_920usize; // 2*k + 4*k + (k/256)*144 = 67,107,600 <= 67,108,864
    let k_over_q4k = 10_226_176usize; // 67,109,280 > 67,108,864
    let fit_src = WideRowSource::with_heap_probe(
        "blk.0.attn_v.weight",
        GgmlType::BF16,
        vec![k_fit_q4k, 2],
        true,
    );
    let rep_fit = quantize(
        &fit_src,
        &out_lim,
        QuantType::Q4K,
        &QuantizeOptions { threads: 1, ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_fit[0].to, GgmlType::Q4_K);
    assert_eq!(fit_src.last_slab_rows.get(), 1, "Q4_K boundary must stream 1 row/slab");
    assert_eq!(fit_src.max_observed_live.get(), 67_107_600);
    assert!(fit_src.max_observed_live.get() <= 64 * 1024 * 1024);
    //        4-row `k = 2,556,416` (multiple of 256) BF16 -> Q4_K (`67,105,920 B`, 2,944 B headroom
    //        in a single 4-row slab) hitting the spawned worker branch (`threads = 4`), byte-identical to `threads = 1`.
    let k_4row = 2_556_416usize; // 4 * (2*k + 4*k + (k/256)*144) = 67,105,920 <= 67,108,864
    let out_4r_t1 = work.join("out_4r_t1.gguf");
    let out_4r_t4 = work.join("out_4r_t4.gguf");
    let src_4r_t1 = WideRowSource::with_heap_probe(
        "blk.0.attn_v.weight",
        GgmlType::BF16,
        vec![k_4row, 4],
        true,
    );
    let rep_4r_t1 = quantize(&src_4r_t1, &out_4r_t1, QuantType::Q4K, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
    assert_eq!(rep_4r_t1[0].to, GgmlType::Q4_K);
    assert_eq!(src_4r_t1.last_slab_rows.get(), 4);
    assert_eq!(src_4r_t1.max_observed_live.get(), 67_105_920);
    let src_4r_t4 = WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_4row, 4]);
    let rep_4r_t4 = quantize(&src_4r_t4, &out_4r_t4, QuantType::Q4K, &QuantizeOptions { threads: 4, ..Default::default() }).unwrap();
    assert_eq!(rep_4r_t4[0].to, GgmlType::Q4_K);
    assert_eq!(src_4r_t4.last_slab_rows.get(), 4);
    assert_eq!(
        std::fs::read(&out_4r_t4).unwrap(),
        std::fs::read(&out_4r_t1).unwrap(),
        "4-row Q4_K threads=4 must be byte-identical to threads=1"
    );
    std::fs::remove_file(&out_4r_t1).unwrap();
    std::fs::remove_file(&out_4r_t4).unwrap();
    sample_fp();
    assert_eq!(
        quantize(
            &WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_over_q4k, 2]),
            &out_lim,
            QuantType::Q4K,
            &QuantizeOptions { threads: 1, ..Default::default() },
        )
        .unwrap_err(),
        Error::Unsupported(
            "quantize: row of 67109280 bytes exceeds 64 MiB slab budget for \"blk.0.attn_v.weight\"".into()
        )
    );
    //    (d) BF16 -> Q8_0: last fitting multiple of 32 (`k = 9,502,112`, `67,108,666 B`, 198 B headroom).
    let k_fit_q8 = 9_502_112usize; // 2*k + 4*k + (k/32)*34 = 67,108,666 <= 67,108,864 (198 B headroom)
    let k_over_q8 = 9_502_144usize; // 67,108,892 > 67,108,864
    let q8_src = WideRowSource::with_heap_probe(
        "blk.0.attn_v.weight",
        GgmlType::BF16,
        vec![k_fit_q8, 2],
        true,
    );
    let rep_q8 = quantize(&q8_src, &out_lim, QuantType::Q8_0, &QuantizeOptions { threads: 1, ..Default::default() }).unwrap();
    assert_eq!(rep_q8[0].to, GgmlType::Q8_0);
    assert_eq!(q8_src.last_slab_rows.get(), 1);
    assert_eq!(q8_src.max_observed_live.get(), 67_108_666);
    assert!(q8_src.max_observed_live.get() <= 64 * 1024 * 1024);
    assert_eq!(
        quantize(
            &WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_over_q8, 2]),
            &out_lim,
            QuantType::Q8_0,
            &QuantizeOptions { threads: 1, ..Default::default() },
        )
        .unwrap_err(),
        Error::Unsupported(
            "quantize: row of 67108892 bytes exceeds 64 MiB slab budget for \"blk.0.attn_v.weight\"".into()
        )
    );
    //    (e) Exact 64 MiB equality (0 B headroom): BF16 -> F16 via override (`2k + 4k + 2k = 8k`).
    let k_exact_64m = 8_388_608usize; // 8 * 8,388,608 = 67,108,864 == 64 MiB exact!
    let k_over_64m = 8_388_864usize; // 8 * 8,388,864 = 67,110,912 > 64 MiB
    let mut ov = rustymetal::gguf_quantize::PlanOverrides::default();
    ov.tensor_types.push((
        rustymetal::gguf_quantize::Regex::new("blk\\.0\\.attn_v\\.weight").unwrap(),
        GgmlType::F16,
    ));
    let eq_src = WideRowSource::with_heap_probe(
        "blk.0.attn_v.weight",
        GgmlType::BF16,
        vec![k_exact_64m, 2],
        true,
    );
    let rep_eq = quantize(
        &eq_src,
        &out_lim,
        QuantType::Q4KM,
        &QuantizeOptions { threads: 1, overrides: ov.clone(), ..Default::default() },
    )
    .unwrap();
    assert_eq!(rep_eq[0].to, GgmlType::F16);
    assert_eq!(eq_src.max_observed_live.get(), 64 * 1024 * 1024);
    assert_eq!(
        quantize(
            &WideRowSource::new("blk.0.attn_v.weight", GgmlType::BF16, vec![k_over_64m, 2]),
            &out_lim,
            QuantType::Q4KM,
            &QuantizeOptions { threads: 1, overrides: ov, ..Default::default() },
        )
        .unwrap_err(),
        Error::Unsupported(
            "quantize: row of 67110912 bytes exceeds 64 MiB slab budget for \"blk.0.attn_v.weight\"".into()
        )
    );
    std::fs::remove_file(&out_lim).unwrap();

    // 6. Decoupled HF Head-Budget Tests (explicit ConvertOptions::new(GgmlType::BF16)):
    //    Fixture A: heads = 1, hd = 16_384, cols = 1024 (32 MiB head -> Q4_K quantize refuses 110100480,
    //               while public QuantSource::visit_tensor_slabs succeeds at exact 64 MiB equality!).
    let fix_a = work.join("hf_head_a");
    std::fs::create_dir_all(&fix_a).unwrap();
    write_streamed_llama_hf_dir(&fix_a, 1024, 1, 1, 16_384, 256, false);
    let src_a = HfSource::open(&fix_a, &llama_opts).unwrap();
    let out_a = work.join("out_a.gguf");
    let mut ov_q = rustymetal::gguf_quantize::PlanOverrides::default();
    ov_q.tensor_types.push((
        rustymetal::gguf_quantize::Regex::new("blk\\.0\\.attn_k\\.weight").unwrap(),
        GgmlType::BF16,
    ));
    assert_eq!(
        quantize(
            &src_a,
            &out_a,
            QuantType::Q4KM,
            &QuantizeOptions { threads: 4, overrides: ov_q, ..Default::default() },
        )
        .unwrap_err(),
        Error::Unsupported(
            "quantize: row of 110100480 bytes exceeds 64 MiB slab budget for \"blk.0.attn_q.weight\"".into()
        )
    );
    let q_idx_a = src_a.tensors().iter().position(|t| t.name == "blk.0.attn_q.weight").unwrap();
    let mut visited_a = 0usize;
    src_a
        .visit_tensor_slabs(q_idx_a, 16_384, &mut |slab| {
            visited_a += slab.len();
            Ok(())
        })
        .unwrap();
    assert_eq!(visited_a, 16_384 * 1024 * 2);
    drop(src_a);
    std::fs::remove_dir_all(&fix_a).unwrap();

    //    Fixture B: heads = 1, hd = 16_386, cols = 1024 -> producer refuses 67117056 verbatim!
    let fix_b = work.join("hf_head_b");
    std::fs::create_dir_all(&fix_b).unwrap();
    write_streamed_llama_hf_dir(&fix_b, 1024, 1, 1, 16_386, 256, false);
    let src_b = HfSource::open(&fix_b, &llama_opts).unwrap();
    let q_idx_b = src_b.tensors().iter().position(|t| t.name == "blk.0.attn_q.weight").unwrap();
    assert_eq!(
        src_b.visit_tensor_slabs(q_idx_b, 16_386, &mut |_| Ok(())).unwrap_err(),
        Error::Unsupported(
            "quantize: row of 67117056 bytes exceeds 64 MiB slab budget for \"blk.0.attn_q.weight\"".into()
        )
    );
    drop(src_b);
    std::fs::remove_dir_all(&fix_b).unwrap();

    // Boundaries stage holds a 24 MiB synthetic Imatrix + 64 MiB boundary rows; cap stays well under 512 MiB.
    sample_fp();
    assert_rss_and_isolation(fp0, peak_sampled, m0, 256 * 1024 * 1024);
}

fn assert_rss_and_isolation(
    fp0: metal::host::TaskVmFootprint,
    peak_sampled: u64,
    m0: u64,
    max_delta: u64,
) {
    let fp_end = metal::host::self_vm_footprint().expect("self_vm_footprint");
    let sampled_delta = peak_sampled.saturating_sub(fp0.phys_footprint);
    let peak_delta = fp_end
        .peak_phys_footprint
        .unwrap_or(peak_sampled)
        .saturating_sub(fp0.peak_phys_footprint.unwrap_or(fp0.phys_footprint));
    assert!(
        sampled_delta < max_delta,
        "sampled phys_footprint delta {sampled_delta} exceeded {max_delta}"
    );
    assert!(
        peak_delta < max_delta,
        "peak_phys_footprint delta {peak_delta} exceeded {max_delta}"
    );
    assert_eq!(
        rustymetal::weight_file_mappings_created(),
        m0,
        "zero weight file mmap mappings allowed"
    );
    assert!(
        !rustymetal::context_initialized(),
        "zero GPU/MTLDevice initialization allowed"
    );
}
