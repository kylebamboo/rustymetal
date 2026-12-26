#![forbid(unsafe_code)]

use std::{fs::OpenOptions, path::Path, sync::Mutex, sync::atomic::Ordering};

use rustymetal::{
    Device, Error, Result, alloc,
    gguf::{self, GgmlType, Gguf, Value},
    gguf_write,
    kvcache::{
        KvCacheConfig, checkpoints_taken,
        rewind::{
            RestoreRejectReason, TurnCheckpoint, capture_turn_checkpoint, compute_arch_fingerprint,
            hash_tokens, kv_quant_tag, restore_checkpoint_into_cache,
        },
    },
    live_nodes,
};

#[path = "support/deepseek41.rs"]
mod fixture;
#[path = "support/tmp_path.rs"]
mod tmp_path;

// The leak assertions sample process-wide counters after each case.
static STORAGE_LOCK: Mutex<()> = Mutex::new(());

fn assert_no_storage(case: &str) {
    alloc::clear_cache();
    let (nodes, buffers, host) = live_storage();
    assert_eq!(nodes, 0, "{case}: live nodes");
    assert_eq!(buffers, 0, "{case}: live buffers");
    assert_eq!(alloc::cached_bytes(), 0, "{case}: pooled bytes");
    assert_eq!(host, 0, "{case}: live host memory");
}

fn live_storage() -> (isize, isize, isize) {
    (
        live_nodes(),
        alloc::live_buffers(),
        kernels::metal::HOSTMEM_LIVE.load(Ordering::SeqCst),
    )
}

#[test]
fn deepseek41_loaded_models_are_exact_for_half_dtypes_and_release_all_storage() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = fixture::fixture("deepseek41-leaks", None, |_| {})?;
    for device in [Device::Gpu, Device::Cpu] {
        let model = gguf::Gguf::open(&*path, device)?.load_model()?;
        let mut cache = model.new_cache();
        model.forward(&[1, 2, 3], &mut cache, false)?.eval()?;
        model.forward(&[4, 5], &mut cache, true)?.eval()?;
        assert!(cache.bytes() > 0);
    }

    for ty in [gguf::GgmlType::F16, gguf::GgmlType::BF16] {
        let path = fixture::fixture_dtype("deepseek41-half", ty, None, |_| {})?;
        let cpu = gguf::Gguf::open(&*path, Device::Cpu)?.load_model()?;
        let gpu = gguf::Gguf::open(&*path, Device::Gpu)?.load_model()?;
        assert_eq!(cpu.activation_dtype(), gpu.activation_dtype());
        assert_eq!(ty.dtype(), Some(gpu.activation_dtype()));
        assert_eq!(
            cpu.forward(&[1, 2, 3], &mut cpu.new_cache(), false)?
                .to_bits()?,
            gpu.forward(&[1, 2, 3], &mut gpu.new_cache(), false)?
                .to_bits()?,
        );
    }
    assert_no_storage("successful load and decode");
    Ok(())
}

fn assert_load_refused(path: &Path, expected: Error) -> Result<()> {
    for device in [Device::Cpu, Device::Gpu] {
        let error = Gguf::open(path, device)?.load_model().err();
        assert_eq!(error.as_ref(), Some(&expected), "{device:?} load");
        assert_no_storage(&format!("{device:?} load refused with {expected}"));
    }
    Ok(())
}

#[test]
fn deepseek41_loader_releases_partial_models_on_late_tensor_errors() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let group = "blk.39.attn_output_a.weight";
    let sink = "blk.39.attn_sinks.weight";
    let path = fixture::fixture("deepseek41-missing-group", Some(group), |_| {})?;
    assert_load_refused(
        &path,
        Error::Format(format!(
            "deepseek41: missing required GGUF tensor {group:?}"
        )),
    )?;

    let (meta, tensors) = fixture::fixture_parts(GgmlType::F32, 4, 4, 2, None);
    // The malformed shape contains the same number of values as the valid tensor.
    for (name, ty, dims, error) in [
        (
            group,
            GgmlType::F32,
            &[4, 1, 4][..],
            Error::Format(format!(
                "deepseek41: tensor {group:?} has ggml dims [4, 1, 4], expected [4, 2, 2] or [4, 4]"
            )),
        ),
        (
            group,
            GgmlType::I8,
            &[4, 2, 2],
            Error::Unsupported(format!("deepseek41: unsupported tensor type for {group:?}")),
        ),
        (
            sink,
            GgmlType::F32,
            &[1],
            Error::Format(format!(
                "deepseek41: tensor {sink:?} has ggml dims [1], expected [2]"
            )),
        ),
    ] {
        let mut changed = tensors.clone();
        let spec = changed
            .iter_mut()
            .find(|t| t.name == name)
            .expect("fixture tensor");
        spec.ty = ty;
        spec.dims = dims.to_vec();
        let path = fixture::write_fixture("deepseek41-bad-tensor", &meta, changed, |t| {
            (t.name == name && t.ty == GgmlType::I8).then(|| vec![0; 16])
        })?;
        assert_load_refused(&path, error)?;
    }

    let path = fixture::write_fixture("deepseek41-nonfinite-sink", &meta, tensors, |t| {
        (t.name == sink).then(|| [0.0f32, f32::INFINITY].map(f32::to_le_bytes).concat())
    })?;
    assert_load_refused(
        &path,
        Error::Format(format!("deepseek41: non-finite weight {sink:?}")),
    )
}

#[test]
fn deepseek41_loader_refuses_one_byte_missing_from_group_payload() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let group = "blk.39.attn_output_a.weight";
    let (meta, mut tensors) = fixture::fixture_parts(GgmlType::F32, 4, 4, 2, None);
    let index = tensors
        .iter()
        .position(|t| t.name == group)
        .expect("fixture group");
    let spec = tensors.remove(index);
    tensors.push(spec);
    let path = fixture::write_fixture("deepseek41-short-group", &meta, tensors, |_| None)?;
    // The final tensor is 64 bytes (a multiple of the writer's 32-byte alignment).
    // Truncate before opening the fixture so no mapping exists when its file shrinks.
    let io = |e: std::io::Error| Error::Io(e.to_string());
    let file = OpenOptions::new().write(true).open(&*path).map_err(io)?;
    file.set_len(file.metadata().map_err(io)?.len() - 1)
        .map_err(io)?;
    drop(file);

    for device in [Device::Cpu, Device::Gpu] {
        let error = Gguf::open(&*path, device).err();
        assert!(
            matches!(&error, Some(Error::Format(msg))
                if msg.contains(group) && msg.contains("outside the data section")),
            "{device:?} must refuse a truncated {group}, got {error:?}",
        );
        assert_no_storage("truncated group payload");
    }
    Ok(())
}

#[test]
fn deepseek41_loader_refuses_out_of_range_attention_and_hyper_connection_metadata() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (key, value, message) in [
        (
            "hyper_connection.count",
            0,
            "deepseek41: invalid hc_mult=0 (expected 1..=16)",
        ),
        (
            "hyper_connection.count",
            17,
            "deepseek41: invalid hc_mult=17 (expected 1..=16)",
        ),
        (
            "hyper_connection.sinkhorn_iterations",
            0,
            "deepseek41: invalid mhc.sinkhorn_iters=0 (expected 1..=64)",
        ),
        (
            "hyper_connection.sinkhorn_iterations",
            65,
            "deepseek41: invalid mhc.sinkhorn_iters=65 (expected 1..=64)",
        ),
        (
            "attention.key_length",
            641,
            "deepseek41: latent dim 641 > 640",
        ),
        (
            "attention.head_count_kv",
            2,
            "GGUF metadata: deepseek41 requires one KV head",
        ),
        (
            "attention.head_count",
            3,
            "GGUF metadata: deepseek41 invalid attention or hyper-connection geometry",
        ),
    ] {
        let path = fixture::fixture("deepseek41-bad-meta", None, |meta| {
            let key = format!("deepseek41.{key}");
            let (_, field) = meta
                .iter_mut()
                .find(|(name, _)| *name == key)
                .expect("fixture metadata");
            *field = Value::U32(value);
        })?;
        assert_load_refused(&path, Error::Format(message.into()))?;
    }
    Ok(())
}

#[test]
fn deepseek41_cache_checkpoint_rollback_rewind_and_reset_are_exact() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = fixture::fixture("deepseek41-cache-boundaries", None, |_| {})?;
    let prefix = [1, 2, 3];
    let tail = [4, 5, 6];
    let alternate = [0, 5, 2];
    let mut device_logits = Vec::new();
    for device in [Device::Cpu, Device::Gpu] {
        {
            let model = Gguf::open(&*path, device)?.load_model()?;
            let mut cache = model.new_cache_with(KvCacheConfig {
                prefill_chunk: Some(1),
                ..Default::default()
            })?;
            let empty = cache.export_shared_prefix_for_test()?;
            let prefill = model.forward(&prefix, &mut cache, false)?.to_bits()?;
            assert_eq!(prefill.len(), prefix.len() * 8);
            // Three tokens leave a pending ratio-two row and nonempty Engram history.
            let checkpoint = cache.export_shared_prefix_for_test()?;
            let bytes = cache.bytes();
            assert!(bytes > 0);

            // The first chunk completes the pending row. Refusal in the second must undo it.
            alloc::clear_cache();
            let before = live_storage();
            let checkpoints = checkpoints_taken();
            let error = model.forward(&[tail[0], 7], &mut cache, false).err();
            assert_eq!(
                error,
                Some(Error::Unsupported(
                    "deepseek41: image_token_id 7 encountered in text-only mode (multimodal input is not supported)".into()
                )),
            );
            assert_eq!(
                checkpoints_taken() - checkpoints,
                1,
                "{device:?} chunked call"
            );
            assert_eq!((cache.len(), cache.bytes()), (prefix.len(), bytes));

            let fp = compute_arch_fingerprint(&model, cache.config());
            let tag = kv_quant_tag(cache.config());
            assert_eq!(
                capture_turn_checkpoint(&cache, &prefix, None, fp, tag).err(),
                Some(Error::Unsupported(
                    "deepseek41: turn rewind checkpointing unsupported (Slice 1)".into()
                )),
            );
            let layers = model.cache_layers();
            // An empty turn checkpoint has compatible dimensions and tags but no CSA2 or Engram state.
            let turn = TurnCheckpoint {
                arch_fingerprint: fp,
                kv_quant_tag: tag,
                layer_count: layers,
                layer_mask: 0,
                token_len: 0,
                mm_pos: Default::default(),
                first_media_pos: None,
                prefix_hash: hash_tokens(&[]),
                tokens: Default::default(),
                host_bytes: 0,
                linear: vec![None; layers],
                qwen4_ple_conv: vec![None; layers],
                qwen4_prev_tokens: Vec::new(),
                inkling2_conv: vec![None; layers],
                mtp_last_hc: None,
            };
            assert_eq!(
                restore_checkpoint_into_cache(&mut cache, &turn, fp, tag, device).err(),
                Some(RestoreRejectReason::PartialLayerOrShapeMismatch),
            );
            assert_eq!(
                cache.truncate_stateless(0),
                Err(Error::Unsupported(
                    "truncate_stateless requires a pure-attention cache without recurrent state"
                        .into()
                )),
            );
            assert_eq!((cache.len(), cache.bytes()), (prefix.len(), bytes));
            alloc::clear_cache();
            assert_eq!(
                live_storage(),
                before,
                "{device:?} live nodes, buffers and host allocations after errors"
            );

            let mut decoded = Vec::new();
            for (i, token) in tail.into_iter().enumerate() {
                decoded.extend(model.forward(&[token], &mut cache, true)?.to_bits()?);
                assert_eq!(cache.len(), prefix.len() + i + 1);
            }
            let full = model
                .forward(&[prefix, tail].concat(), &mut model.new_cache(), false)?
                .to_bits()?;
            assert_eq!(
                [prefill.as_slice(), decoded.as_slice()].concat(),
                full,
                "{device:?} after rollback"
            );

            // The tail crosses the four-token SWA window. Restore its earlier exact boundary.
            cache.import_shared_prefix_for_test(&checkpoint)?;
            assert_eq!((cache.len(), cache.bytes()), (prefix.len(), bytes));
            let branched = model.forward(&alternate, &mut cache, false)?.to_bits()?;
            assert_eq!(cache.len(), prefix.len() + alternate.len());

            cache.import_shared_prefix_for_test(&empty)?;
            assert_eq!((cache.len(), cache.bytes()), (0, 0));
            let replay = model
                .forward(&[prefix, alternate].concat(), &mut cache, false)?
                .to_bits()?;
            let fresh = model
                .forward(&[prefix, alternate].concat(), &mut model.new_cache(), false)?
                .to_bits()?;
            assert_eq!(replay, fresh, "{device:?} after reset");
            assert_eq!(
                [prefill, branched].concat(),
                fresh,
                "{device:?} after rewind"
            );
            device_logits.push([full, replay].concat());
        }
        assert_no_storage(&format!("{device:?} cache lifecycle"));
    }
    assert_eq!(
        device_logits[0], device_logits[1],
        "CPU/Metal cache logits (0 ULP)"
    );
    Ok(())
}

#[test]
fn deepseek41_fast_prefill_and_decode_greedy_gap_and_exact_bits() -> Result<()> {
    fn greedy_logprob(row: [u32; 8]) -> (usize, f64) {
        let row = row.map(f32::from_bits);
        assert!(row.iter().all(|x| x.is_finite()), "{row:?}");
        let (id, &logit) = row.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap_or_else(|| panic!("empty vocabulary"));
        let mass: f64 = row.iter().map(|&x| (f64::from(x) - f64::from(logit)).exp()).sum();
        (id, -mass.ln())
    }

    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (meta, tensors) = fixture::fixture_parts(GgmlType::F32, 32, 32, 16, None);
    let path = fixture::write_fixture("deepseek41-fast-greedy", &meta, tensors, |_| None)?;
    let cpu = Gguf::open(&*path, Device::Cpu)?.load_model()?;
    let exact = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    let mut fast = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    fast.exec_mode = rustymetal::ExecMode::Fast;
    let run = |model: &rustymetal::nn::LlamaModel| -> Result<Vec<u32>> {
        let mut cache = model.new_cache();
        let tokens: Vec<u32> = (0..16).map(|i| (i * 3 + 2) % 7).collect();
        let mut bits = model.forward(&tokens, &mut cache, false)?.to_bits()?;
        for tok in [1, 4, 6] {
            bits.extend(model.forward(&[tok], &mut cache, true)?.to_bits()?);
        }
        Ok(bits)
    };
    let t2 = run(&exact)?;
    assert_eq!(t2, run(&cpu)?, "T2 exact CPU/Metal");
    let t1 = run(&fast)?;
    assert_eq!(t1, run(&fast)?, "T0 Fast repeat");
    assert_eq!(t1.len(), 19 * 8);
    assert_eq!(t1.len(), t2.len());
    for (i, (&a, &b)) in t1.as_chunks::<8>().0.iter().zip(t2.as_chunks::<8>().0).enumerate() {
        let (fast_id, fast_lp) = greedy_logprob(a);
        let (exact_id, exact_lp) = greedy_logprob(b);
        assert_eq!(fast_id, exact_id, "token {i}");
        assert!((fast_lp - exact_lp).abs() <= 0.025, "token {i}: {fast_lp} vs {exact_lp}");
    }
    Ok(())
}

#[test]
fn deepseek41_fast_decode_straddles_csa2_split_threshold() -> Result<()> {
    let _serial = STORAGE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (mut meta, tensors) = fixture::fixture_parts(GgmlType::F32, 40, 33, 16, None);
    let window = meta
        .iter_mut()
        .find(|(key, _)| key == "deepseek41.attention.sliding_window")
        .unwrap_or_else(|| panic!("fixture must specify a sliding window"));
    // Two sparse picks extend the configured 31 raw slots to 33. The first
    // attention layer remains below the 32-slot split threshold.
    window.1 = Value::U32(31);
    let path = fixture::write_fixture("deepseek41-fast-split", &meta, tensors, |_| None)?;
    let exact = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    let mut fast = Gguf::open(&*path, Device::Gpu)?.load_model()?;
    fast.exec_mode = rustymetal::ExecMode::Fast;
    let run = |model: &rustymetal::nn::LlamaModel| -> Result<Vec<Vec<f32>>> {
        let mut cache = model.new_cache();
        let tokens: Vec<u32> = (0..33).map(|i| (i * 3 + 2) % 7).collect();
        let mut logits = vec![model.forward(&tokens, &mut cache, false)?.to_vec()?];
        for tok in [5, 1, 6] {
            logits.push(model.forward(&[tok], &mut cache, true)?.to_vec()?);
        }
        Ok(logits)
    };
    let expected = run(&exact)?;
    let actual = run(&fast)?;
    let repeat = run(&fast)?;
    for (step, ((want, got), repeated)) in expected.iter().zip(&actual).zip(&repeat).enumerate() {
        let count = if step == 0 { 33 * 8 } else { 8 };
        assert_eq!(got.len(), count);
        assert_eq!(want.len(), count);
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            repeated.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            "Fast repeat at step {step}"
        );
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert!(
                (a - b).abs() <= 0.025,
                "step {step}, logit {i}: Fast {a}, Exact {b}"
            );
        }
    }
    Ok(())
}
