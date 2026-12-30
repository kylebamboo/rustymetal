use crate::gguf_writer::{Md, T, TmpPath, build, tmp};
use kernels::metal::{HOSTMEM_MAPPED_LIVE, PAGE_SIZE};
use rustymetal::gguf::{GgmlType, Gguf, GgufHeaderPlan, GgufLoadOptions};
use rustymetal::offload::{OffloadMode, OffloadOptions};
use rustymetal::preflight::autotune::ModelByteInventory;
use rustymetal::{Device, Error, Result, alloc};
use std::{fs, path::PathBuf, sync::atomic::Ordering, time::Instant};

const WIDTH: usize = 256;

fn tags(vocab: usize, mtp: bool) -> Vec<(&'static str, Md)> {
    vec![
        ("general.architecture", Md::Str("qwen3".into())),
        ("qwen3.block_count", Md::U32(if mtp { 2 } else { 1 })),
        ("qwen3.nextn_predict_layers", Md::U32(u32::from(mtp))),
        ("qwen3.context_length", Md::U32(256)),
        ("qwen3.vocab_size", Md::U32(vocab as u32)),
        ("qwen3.embedding_length", Md::U32(WIDTH as u32)),
        ("qwen3.feed_forward_length", Md::U32(WIDTH as u32)),
        ("qwen3.attention.head_count", Md::U32(4)),
        ("qwen3.attention.head_count_kv", Md::U32(4)),
        ("qwen3.attention.layer_norm_rms_epsilon", Md::F32(1e-6)),
    ]
}

fn tensor(name: &str, ty: GgmlType, cols: usize, rows: usize, data: Vec<u8>) -> T {
    T {
        name: name.into(),
        ty,
        dims: vec![cols as u64, rows as u64],
        data,
    }
}

fn norm(name: &str, cols: usize) -> T {
    T {
        name: name.into(),
        ty: GgmlType::F32,
        dims: vec![cols as u64],
        data: 1.0f32.to_le_bytes().repeat(cols),
    }
}

fn q4(name: &str, rows: usize) -> T {
    let mut block = [0x53u8; 144];
    block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
    block[2..4].copy_from_slice(&0x1700u16.to_le_bytes());
    tensor(name, GgmlType::Q4_K, WIDTH, rows, block.repeat(rows))
}

fn lexicon(ty: GgmlType, vocab: usize) -> Vec<T> {
    let vals: Vec<f32> = (0..vocab * WIDTH)
        .map(|n| ((n * 11 % 79) as f32 - 39.0) / 256.0)
        .collect();
    let raw = match ty {
        GgmlType::F32 => vals.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        GgmlType::F16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::F16.store(v) as u16).to_le_bytes())
            .collect(),
        GgmlType::BF16 => vals
            .iter()
            .flat_map(|&v| (reference::dtype::Dtype::BF16.store(v) as u16).to_le_bytes())
            .collect(),
        _ => rustymetal::gguf_quantize::encode(ty, &vals, WIDTH, 1, None).unwrap(),
    };
    let mut tables = vec![tensor("token_embd.weight", ty, WIDTH, vocab, raw)];
    if ty == GgmlType::NVFP4 {
        tables.push(T {
            name: "token_embd.scale".into(),
            ty: GgmlType::F32,
            dims: vec![vocab as u64],
            data: (0..vocab)
                .flat_map(|i| (0.25 + i as f32 / 32.0).to_le_bytes())
                .collect(),
        });
    }
    tables
}

fn fixture(dir: &TmpPath, ty: GgmlType, vocab: usize, mtp: bool, split: bool) -> PathBuf {
    let mut md = tags(vocab, mtp);
    let mut tensors = lexicon(ty, vocab);
    for name in [
        "attn_q",
        "attn_k",
        "attn_v",
        "attn_output",
        "ffn_gate",
        "ffn_up",
        "ffn_down",
    ] {
        tensors.push(q4(&format!("blk.0.{name}.weight"), WIDTH));
    }
    for (name, cols) in [
        ("attn_norm", WIDTH),
        ("ffn_norm", WIDTH),
        ("attn_q_norm", 64),
        ("attn_k_norm", 64),
    ] {
        tensors.push(norm(&format!("blk.0.{name}.weight"), cols));
    }
    if mtp {
        for i in 0..15 {
            tensors.push(norm(&format!("blk.1.norm{i}.weight"), WIDTH + i));
        }
        let mut block = [12u8; 34];
        block[..2].copy_from_slice(&0x1800u16.to_le_bytes());
        for i in 0..3 {
            tensors.push(tensor(
                &format!("blk.1.mtp{i}.weight"),
                GgmlType::Q8_0,
                WIDTH,
                5140,
                block.repeat(5140 * 8),
            ));
        }
    }
    tensors.push(norm("output_norm.weight", WIDTH));
    let head = q4("output.weight", vocab);
    if split {
        md.extend([
            ("split.no", Md::U32(0)),
            ("split.count", Md::U32(2)),
            ("split.tensors.count", Md::U32(tensors.len() as u32 + 1)),
        ]);
        let first = dir.join("model-00001-of-00002.gguf");
        fs::write(&first, build(&md, &tensors, 32)).unwrap();
        let tail = [("split.no", Md::U32(1)), ("split.count", Md::U32(2))];
        fs::write(
            dir.join("model-00002-of-00002.gguf"),
            build(&tail, &[head], 32),
        )
        .unwrap();
        first
    } else {
        let path = dir.join("model.gguf");
        tensors.push(head);
        fs::write(&path, build(&md, &tensors, 32)).unwrap();
        path
    }
}

fn force_host() -> OffloadOptions {
    OffloadOptions {
        offload_embed: true,
        ..Default::default()
    }
}

#[test]
fn gguf_host_embed_and_mtp_fence_reclaim_windows_with_bit_exact_logits() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let gpu = &rustymetal::context()?.device;
    let load = GgufLoadOptions {
        skip_mtp: true,
        f32_residual: false,
    };
    for split in [false, true] {
        let dir = TmpPath::dir("host-embed-fence", "weights");
        let path = fixture(&dir, GgmlType::BF16, 8192, true, split);
        let plan = GgufHeaderPlan::read(&path, &force_host())?;
        let now = Instant::now();
        let _ = GgufHeaderPlan::read(&path, &force_host())?;
        assert!(
            now.elapsed().as_millis() < 5,
            "warm header scan took {:?}",
            now.elapsed()
        );
        let inventory = ModelByteInventory::from_gguf_plan(&plan)?;
        let fenced = inventory.effective_resident_bytes(true, true);
        let reclaimed = inventory.resident_weight_bytes - fenced;
        assert!(reclaimed >= 8 << 20);
        alloc::clear_cache();
        let live0 = alloc::live_bytes();
        let (want, resident_metal, resident_weights) = {
            let g = Gguf::open(&path, Device::Gpu)?;
            let model = g.load_model_with(load)?;
            drop(g);
            let want = model
                .forward(&[3, 2, 7], &mut model.new_cache(), false)?
                .to_bits()?;
            alloc::clear_cache();
            (want, gpu.current_allocated_size(), model.weight_bytes())
        };
        alloc::clear_cache();
        let started = Instant::now();
        let g = Gguf::open_with_options(&path, Device::Gpu, load, &force_host(), None, None)?;
        assert!(g.mtp_skipped() && g.embed_barrier_active());
        let header = g.header();
        let ranges = g.weight_window_ranges();
        for t in header
            .tensors
            .iter()
            .filter(|t| t.name == "token_embd.weight" || t.name.starts_with("blk.1."))
        {
            let lo = (header.data_start + t.offset).div_ceil(PAGE_SIZE) * PAGE_SIZE;
            let hi = (header.data_start + t.offset + t.nbytes) / PAGE_SIZE * PAGE_SIZE;
            if lo < hi {
                assert!(
                    ranges[0]
                        .iter()
                        .all(|&(off, len)| off + len <= lo || hi <= off)
                );
            }
        }
        let model = g.load_model_with_offload(load, &force_host())?;
        drop(g);
        assert!(
            started.elapsed().as_millis() < 50,
            "warm open and load took {:?}",
            started.elapsed()
        );
        assert!((alloc::mapped_bytes() as u64) <= fenced + 4 * PAGE_SIZE as u64);
        assert_eq!(
            model
                .forward(&[3, 2, 7], &mut model.new_cache(), false)?
                .to_bits()?,
            want
        );
        alloc::clear_cache();
        assert!(
            resident_metal.saturating_sub(gpu.current_allocated_size())
                >= reclaimed - 4 * PAGE_SIZE as u64
        );
        // Qwen3's body never instantiated the synthetic trailing blocks as an MTP head.
        assert!(resident_weights - model.weight_bytes() >= (4 << 20) - 4 * PAGE_SIZE);
        drop(model);
        alloc::clear_cache();
        assert_eq!(alloc::live_bytes(), live0);
        assert_eq!(alloc::mapped_bytes(), 0);
        assert_eq!(HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst), 0);
        assert_eq!(rustymetal::live_nodes(), 0);
    }
    Ok(())
}

#[test]
fn host_embed_gather_exact_bits_across_formats_and_batch_sizes() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for ty in [
        GgmlType::BF16,
        GgmlType::F16,
        GgmlType::F32,
        GgmlType::Q8_0,
        GgmlType::Q2_K,
        GgmlType::Q3_K,
        GgmlType::NVFP4,
    ] {
        let dir = TmpPath::dir("host-embed-gather", "weights");
        let path = fixture(&dir, ty, 32, false, false);
        for device in [Device::Cpu, Device::Gpu] {
            for f32_residual in [false, true] {
                let load = GgufLoadOptions {
                    skip_mtp: true,
                    f32_residual,
                };
                let resident = Gguf::open(&path, device)?.load_model_with(load)?;
                let planned =
                    Gguf::open_with_options(&path, device, load, &force_host(), None, None)?;
                let host = planned.load_model_with_offload(load, &force_host())?;
                drop(planned);
                let before = rustymetal::weight_file_mappings_created();
                for n in [0, 1, 5, 20] {
                    let ids: Vec<u32> = (0..n).map(|i| (i * 7 + 5) % 13).collect();
                    let want = resident.embed.forward(&ids, device)?;
                    let got = host.embed.forward(&ids, device)?;
                    assert_eq!(got.shape(), &[n as usize, WIDTH]);
                    assert_eq!(got.dtype(), want.dtype());
                    assert_eq!(
                        got.to_bits()?,
                        want.to_bits()?,
                        "{ty:?} {device:?} T={n} f32_residual={f32_residual}"
                    );
                }
                assert_eq!(rustymetal::weight_file_mappings_created(), before);
                assert!(
                    matches!(host.embed.forward(&[32], device), Err(Error::InvalidArgument(msg))
                    if msg == "token id 32 >= vocabulary size 32")
                );
            }
        }
    }
    Ok(())
}

#[test]
fn gguf_open_barriers_keep_owned_embed_and_skip_reads() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    struct MapRestore(bool);
    impl Drop for MapRestore {
        fn drop(&mut self) {
            rustymetal::set_map_weight_files(self.0);
        }
    }
    let _restore = MapRestore(rustymetal::map_weight_files());
    rustymetal::set_map_weight_files(false);
    let dir = TmpPath::dir("host-embed-owned", "weights");
    let path = fixture(&dir, GgmlType::BF16, 32, true, true);
    let load = GgufLoadOptions {
        skip_mtp: true,
        f32_residual: false,
    };
    let force = OffloadOptions {
        mode: OffloadMode::None,
        ..force_host()
    };
    let gpu = &rustymetal::context()?.device;
    let before = gpu.current_allocated_size();
    let g = Gguf::open_with_options(&path, Device::Gpu, load, &force, None, None)?;
    assert!(g.weight_window_ranges().iter().all(Vec::is_empty));
    assert_eq!(gpu.current_allocated_size(), before);
    assert!(matches!(g.raw_bytes("blk.1.norm0.weight"),
        Err(Error::Unsupported(s)) if s.starts_with("cannot read skipped byte range [")));
    assert!(matches!(g.load_model(), Err(Error::InvalidArgument(s))
        if s == "gguf: cannot load MTP weights from a Gguf opened with skip_mtp=true (reopen without skip_mtp)"));
    let model = g.load_model_with_offload(load, &force)?;
    assert_eq!(model.host_only_embed_owned_bytes(), 32 * WIDTH * 2);
    assert_eq!(model.embed.forward(&[1], Device::Gpu)?.shape(), &[1, WIDTH]);
    Ok(())
}

#[test]
fn host_embed_rejects_invalid_table_and_tokens() -> Result<()> {
    let path = tmp("fp8-table.gguf");
    let table = tensor(
        "token_embd.weight",
        GgmlType::F8_E4M3,
        WIDTH,
        4,
        vec![0; WIDTH * 4],
    );
    fs::write(
        &path,
        build(&tags(4, false), &[table, q4("output.weight", 4)], 32),
    )
    .unwrap();
    assert!(matches!(GgufHeaderPlan::read(&path, &force_host()),
        Err(Error::InvalidArgument(s)) if s == "--offload-embed is unavailable for this model or embedding type"));
    Ok(())
}

#[path = "../serve/qwen4_mtp_fixture.rs"]
mod qwen4_mtp_fixture;

#[test]
fn gguf_host_embed_fence_drops_real_qwen4_inline_head() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let path = tmp("qwen4-host-embed.gguf");
    qwen4_mtp_fixture::write_qwen4_mtp_gguf(&path);
    // The optional shared gate populates a process-wide fused-router cache.
    // Keep this fixture isolated from the suite's zero-live-node checks.
    let bytes = {
        use rustymetal::gguf_write::{GgufWriter, TensorSpec};
        let source = Gguf::open(&path, Device::Gpu)?;
        let specs: Vec<_> = source
            .tensors()
            .iter()
            .filter(|t| !t.name.ends_with(".ffn_gate_inp_shexp.weight"))
            .map(|t| TensorSpec {
                name: t.name.clone(),
                ty: t.ty,
                dims: t.dims.clone(),
            })
            .collect();
        let mut writer = GgufWriter::new(Vec::new(), &source.header().metadata, specs.clone())?;
        for spec in specs {
            writer.write_tensor(&source.raw_bytes(&spec.name)?)?;
        }
        writer.finish()?
    };
    fs::write(&path, bytes).unwrap();
    let on = Gguf::open(&path, Device::Gpu)?.load_model()?;
    assert!(on.mtp_head().is_some());
    let load = GgufLoadOptions {
        skip_mtp: true,
        f32_residual: false,
    };
    let g = Gguf::open_with_options(&path, Device::Gpu, load, &force_host(), None, None)?;
    let off = g.load_model_with_offload(load, &force_host())?;
    drop(g);
    assert!(off.mtp_head().is_none());
    assert!(off.embed.is_host_offloaded());
    assert!(off.weight_bytes() < on.weight_bytes());
    let prompt = [17, 2, 41, 97];
    assert_eq!(
        on.forward(&prompt, &mut on.new_cache(), false)?.to_bits()?,
        off.forward(&prompt, &mut off.new_cache(), false)?
            .to_bits()?
    );
    Ok(())
}

#[test]
fn host_embed_edit_paths_fail_closed() -> Result<()> {
    let _lock = crate::TELEMETRY_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dir = TmpPath::dir("host-embed-edit", "weights");
    let path = fixture(&dir, GgmlType::BF16, 32, false, false);
    let load = GgufLoadOptions {
        skip_mtp: true,
        f32_residual: false,
    };
    let g = Gguf::open_with_options(&path, Device::Cpu, load, &force_host(), None, None)?;
    let model = g.load_model_with_offload(load, &force_host())?;
    let before = model.embed.forward(&[1], Device::Cpu)?.to_bits()?;
    let export = dir.join("export");
    assert!(
        matches!(rustymetal::finetune::save_safetensors(&model, &export), Err(Error::Unsupported(msg))
        if msg == "full fine-tuning requires a resident dense float embed_tokens weight (disable --offload-embed)")
    );
    assert!(!export.exists());
    let mut cfg = rustymetal::abliterate::ExciseConfig::dense_default(1);
    cfg.include_embed = true;
    assert!(
        matches!(rustymetal::abliterate::check_excise_supported(&model, &cfg), Err(Error::Unsupported(msg))
        if msg == "excise_model --include-embed requires resident dense embed_tokens (disable --offload-embed)")
    );
    let mut model = model;
    let adapter =
        rustymetal::lora::LoraAdapter::new(&model, rustymetal::lora::LoraConfig::default())?;
    assert!(
        matches!(adapter.merge_into(&mut model, None), Err(Error::Unsupported(msg))
        if msg == "LoRA merge_into does not support host-offloaded embed_tokens (disable --offload-embed)")
    );
    assert!(!model.is_dense_float());
    assert_eq!(before, model.embed.forward(&[1], Device::Cpu)?.to_bits()?);
    Ok(())
}
