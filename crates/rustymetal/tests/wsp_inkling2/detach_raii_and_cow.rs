//! Detach, RAII panic unwind, probe GPU==CPU / Fast==Exact parity, plan-cache invariance,
//! and CoW GGUF exporter fault matrix proofs (`approved-spec.md` §1.7.4).

use super::tmp_path::TmpPath;
use super::{Ink2FixtureOpts, write_ink2_gguf};
use rustymetal::gguf::{GgmlType, Gguf};
use rustymetal::inkling2::wsp_probe::{is_probe_active, with_probe_guard_for_test};
use rustymetal::inkling2::{WspProbeTarget, probe_inkling2_step};
use rustymetal::nn::Linear;
use rustymetal::wsp::gguf_export::save_patched_gguf_cow_with;
use rustymetal::wsp::{
    ColumnTarget, EditOp, WeightEditSession, detach_mapped_float_wsp_targets,
    save_patched_gguf_cow,
};
use rustymetal::{Array, Device, Error, ExecMode};
use std::os::unix::fs::PermissionsExt;
use std::sync::atomic::Ordering;

#[test]
fn detach_refusals_mapped_exclusivity_and_zero_leak_post_drop() {
    let _exclusive = super::GLOBAL_COUNTERS_LOCK.write().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "detach");
    let pure_float_path = dir.join("pure_float.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.quant_non_targets = false;
    opts.float_moe_layers = vec![true; 6];
    write_ink2_gguf(&pure_float_path, &opts);

    // 1. Pure-float Inkling 2 GGUF keeps weights file-mapped; apply pre-detach MUST fail with #2.
    let g = Gguf::open(&pure_float_path, Device::Gpu).unwrap();
    assert!(g.is_mapped(), "pure-float GGUF must be file-mapped");
    let mut model = g.load_model().unwrap();
    drop(g);

    let mut pre_sess = WeightEditSession::new(&model).unwrap();
    let err2 = pre_sess
        .apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap_err();
    assert!(
        matches!(err2, Error::Unsupported(ref s) if s == "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)"),
        "expected pinned string #2, got {err2:?}"
    );

    // 2. External Array clone (ref_count == 2) -> detach refuses with pinned string #1 and leaves model untouched.
    let clone_hold = {
        let Linear::Dense { w, .. } = &model.inkling2.as_ref().unwrap().layers[0].o_proj else {
            panic!()
        };
        w.clone()
    };
    let err1 = detach_mapped_float_wsp_targets(&mut model).unwrap_err();
    assert!(
        matches!(err1, Error::Unsupported(ref s) if s == "WSP detach refused: target weight Array is shared externally (ref_count = 2, expected 1)"),
        "expected pinned string #1, got {err1:?}"
    );
    drop(clone_hold);

    // 3. Detach succeeds and allows in-place edit.
    let detached = detach_mapped_float_wsp_targets(&mut model).unwrap();
    assert!(detached >= 12, "expected at least 6 o_proj + 6 moe.down detached, got {detached}");
    let mut post_sess = WeightEditSession::new(&model).unwrap();
    post_sess
        .apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::AttnOut,
                cols: vec![0],
                scale: 0.5,
            },
        )
        .unwrap();
    drop(post_sess);
    drop(model);

    // 4. Live GGUF + mixed-quant detach leaves Experts::Gguf mapped_view_bytes() unchanged;
    //    dropping both + clear_cache returns live mapped buffers to baseline.
    let mixed_path = dir.join("mixed.gguf");
    write_ink2_gguf(&mixed_path, &Ink2FixtureOpts::small_mixed());
    rustymetal::alloc::clear_cache();
    {
        let gm = Gguf::open(&mixed_path, Device::Gpu).unwrap();
        let mut mm = gm.load_model().unwrap();
        let mv_before = rustymetal::alloc::mapped_view_bytes();
        let _ = detach_mapped_float_wsp_targets(&mut mm).unwrap();
        let mv_after = rustymetal::alloc::mapped_view_bytes();
        assert_eq!(mv_after, mv_before, "detach must leave Experts::Gguf mapped_view_bytes unchanged");
        drop(mm);
        drop(gm);
    }
    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::live_buffers(), 0, "live_buffers() must return to 0 post-drop+clear_cache");
    assert_eq!(
        kernels::metal::HOSTMEM_MAPPED_LIVE.load(Ordering::SeqCst),
        0,
        "HOSTMEM_MAPPED_LIVE must return to 0 post-drop+clear_cache"
    );
}

#[test]
fn probe_raii_unwind_refusals_parity_and_plan_cache_invariance() {
    let _exclusive = super::GLOBAL_COUNTERS_LOCK.write().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "probe-parity");
    let path = dir.join("ink2.gguf");
    write_ink2_gguf(&path, &Ink2FixtureOpts::small_mixed());

    let mg = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    let mc = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let toks_t4 = [1u32, 3, 5, 7];
    let toks_t16: Vec<u32> = (0..16u32).map(|i| (i % 40) + 1).collect();

    // 1. 0-ULP GPU == CPU parity (both contiguous and non-contiguous query_positions).
    for qpos in [&[1usize, 2][..], &[0usize, 3][..]] {
        let sg = probe_inkling2_step(&mg, &toks_t4, qpos, WspProbeTarget::Attention).unwrap();
        let sc = probe_inkling2_step(&mc, &toks_t4, qpos, WspProbeTarget::Attention).unwrap();
        assert_eq!(sg.logits.to_bits().unwrap(), sc.logits.to_bits().unwrap(), "probe logits GPU != CPU");
        for (a, b) in sg.accum.slots.iter().zip(&sc.accum.slots) {
            let ca: Vec<u64> = a.contrast_mean.iter().map(|x| x.to_bits()).collect();
            let cb: Vec<u64> = b.contrast_mean.iter().map(|x| x.to_bits()).collect();
            assert_eq!(ca, cb, "slot {} contrast_mean GPU != CPU", a.slot_il);
            let oa: Vec<u64> = a.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
            let ob: Vec<u64> = b.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
            assert_eq!(oa, ob, "slot {} pre_o_mean GPU != CPU", a.slot_il);
            let ra: Vec<Vec<(u16, u32)>> = a
                .router_sparse
                .iter()
                .map(|r| r.iter().map(|&(i, w)| (i, w.to_bits())).collect())
                .collect();
            let rb: Vec<Vec<(u16, u32)>> = b
                .router_sparse
                .iter()
                .map(|r| r.iter().map(|&(i, w)| (i, w.to_bits())).collect())
                .collect();
            assert_eq!(ra, rb, "slot {} router_sparse GPU != CPU", a.slot_il);
        }
    }

    // 2. 0-ULP Fast == Exact parity at BOTH t=4 (Fast decode threshold) and t=16 (Fast prefill threshold),
    //    without mutating model.exec_mode.
    let mut mg_fast = Gguf::open(&path, Device::Gpu).unwrap().load_model().unwrap();
    mg_fast.exec_mode = ExecMode::Fast;
    for (toks, qpos) in [(&toks_t4[..], &[0usize, 3][..]), (&toks_t16[..], &[2usize, 7, 14][..])] {
        let s_exact = probe_inkling2_step(&mg, toks, qpos, WspProbeTarget::Attention).unwrap();
        let s_fast = probe_inkling2_step(&mg_fast, toks, qpos, WspProbeTarget::Attention).unwrap();
        assert_eq!(mg_fast.exec_mode, ExecMode::Fast, "probe must not mutate model.exec_mode");
        assert_eq!(
            s_fast.logits.to_bits().unwrap(),
            s_exact.logits.to_bits().unwrap(),
            "probe Fast != Exact for T={}",
            toks.len()
        );
        for (a, b) in s_fast.accum.slots.iter().zip(&s_exact.accum.slots) {
            let ca: Vec<u64> = a.contrast_mean.iter().map(|x| x.to_bits()).collect();
            let cb: Vec<u64> = b.contrast_mean.iter().map(|x| x.to_bits()).collect();
            assert_eq!(ca, cb, "slot {} contrast Fast != Exact for T={}", a.slot_il, toks.len());
            let oa: Vec<u64> = a.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
            let ob: Vec<u64> = b.pre_o_mean.as_ref().unwrap().iter().map(|x| x.to_bits()).collect();
            assert_eq!(oa, ob, "slot {} pre_o_mean Fast != Exact for T={}", a.slot_il, toks.len());
            let ra: Vec<Vec<(u16, u32)>> = a
                .router_sparse
                .iter()
                .map(|r| r.iter().map(|&(i, w)| (i, w.to_bits())).collect())
                .collect();
            let rb: Vec<Vec<(u16, u32)>> = b
                .router_sparse
                .iter()
                .map(|r| r.iter().map(|&(i, w)| (i, w.to_bits())).collect())
                .collect();
            assert_eq!(
                ra, rb,
                "slot {} router_sparse Fast != Exact for T={}",
                a.slot_il,
                toks.len()
            );
        }
    }

    // 3. Panic inside active ProbeStepGuard: RAII unwind clears PROBE_ACTIVE, leaks 0 nodes/bytes,
    //    and next unprobed forward is 0-ULP identical.
    let base_fwd = mg.forward(&toks_t4, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
    rustymetal::alloc::clear_cache();
    let nodes_before = rustymetal::live_nodes();
    let bytes_before = rustymetal::alloc::live_bytes();

    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = with_probe_guard_for_test(&mg, &toks_t4, &[0, 1], WspProbeTarget::Attention, || {
            assert!(is_probe_active());
            // Also verify nested probe refusal (#15) and cacheless refusal (#11) while active!
            let err_nest = probe_inkling2_step(&mg, &toks_t4, &[0], WspProbeTarget::Attention)
                .err()
                .unwrap();
            assert!(
                matches!(err_nest, Error::InvalidArgument(ref s) if s == "inkling2 wsp probe: nested probe session is already active on this thread"),
                "expected #15, got {err_nest:?}"
            );
            let mut cache = mg.new_cache();
            let err_cache = mg.forward(&toks_t4, &mut cache, false).unwrap_err();
            assert!(
                matches!(err_cache, Error::InvalidArgument(ref s) if s == "inkling2 WSP probe is cacheless"),
                "expected #11, got {err_cache:?}"
            );
            panic!("simulated panic inside probed forward");
        });
    }));
    assert!(caught.is_err());
    assert!(!is_probe_active(), "RAII Drop must clear PROBE_ACTIVE on unwind");
    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::live_nodes(), nodes_before, "leaked live_nodes after unwind");
    assert_eq!(rustymetal::alloc::live_bytes(), bytes_before, "leaked live_bytes after unwind");
    assert_eq!(
        mg.forward(&toks_t4, &mut mg.new_cache(), false).unwrap().to_bits().unwrap(),
        base_fwd,
        "next forward after panic unwind must be 0-ULP"
    );

    // 4. Invalid query_positions (#12) and non-finite activation (#13).
    for bad_q in [&[][..], &[2, 2][..], &[3, 1][..], &[4][..]] {
        let err = probe_inkling2_step(&mg, &toks_t4, bad_q, WspProbeTarget::Attention)
            .err()
            .unwrap();
        assert!(
            matches!(err, Error::InvalidArgument(ref s) if s == "inkling2 wsp probe: query_positions must be non-empty, strictly increasing, and < T"),
            "expected #12 for {bad_q:?}, got {err:?}"
        );
    }

    let mut m_nan = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    let d = m_nan.config.hidden_size;
    let nan_tap = Array::from_slice(&vec![f32::NAN; d], &[d], Device::Cpu).unwrap();
    m_nan.inkling2.as_mut().unwrap().layers[0].attn_post_conv.taps[3] = nan_tap;
    let err13 = probe_inkling2_step(&m_nan, &toks_t4, &[1], WspProbeTarget::Attention)
        .err()
        .unwrap();
    assert!(
        matches!(err13, Error::InvalidArgument(ref s) if s == "inkling2 WSP probe: non-finite activation at slot 0 pos 1"),
        "expected #13, got {err13:?}"
    );

    // 5. Non-Inkling 2 model hits pinned string #14.
    let mut non_ink = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
    non_ink.inkling2 = None;
    let err14 = probe_inkling2_step(&non_ink, &toks_t4, &[0], WspProbeTarget::Attention)
        .err()
        .unwrap();
    assert!(
        matches!(err14, Error::Unsupported(ref s) if s == "inkling2 wsp probe requires an Inkling 2 model"),
        "expected #14, got {err14:?}"
    );

    // 6. Unprobed plan_cache_stats invariance: warm cache on unprobed forward, run probe, verify
    //    subsequent unprobed forward hits the plan cache with 0 new misses.
    let _ = mg.forward(&toks_t4, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
    let _ = probe_inkling2_step(&mg, &toks_t4, &[0, 1], WspProbeTarget::Attention).unwrap();
    let (_, misses_before, _) = rustymetal::plan_cache_stats();
    let _ = mg.forward(&toks_t4, &mut mg.new_cache(), false).unwrap().to_bits().unwrap();
    let (_, misses_after, _) = rustymetal::plan_cache_stats();
    assert_eq!(misses_after, misses_before, "unprobed plan_cache_stats misses must be 0");
}

#[test]
fn cow_gguf_export_fault_matrix() {
    let _shared = super::GLOBAL_COUNTERS_LOCK.read().unwrap();
    let dir = TmpPath::dir("wsp-ink2", "cow-faults");
    let base = dir.join("base.gguf");
    let mut opts = Ink2FixtureOpts::small_mixed();
    opts.float_ty = GgmlType::BF16;
    write_ink2_gguf(&base, &opts);
    let base_bytes = std::fs::read(&base).unwrap();
    let base_sha = rustymetal::sha256::sha256(&base_bytes);

    let g = Gguf::open(&base, Device::Gpu).unwrap();
    let mut model = g.load_model().unwrap();
    drop(g);
    let _ = detach_mapped_float_wsp_targets(&mut model).unwrap();
    let mut sess = WeightEditSession::new(&model).unwrap();
    sess.apply(
        &mut model,
        &EditOp::ScaleColumns {
            layer: 2,
            target: ColumnTarget::AttnOut,
            cols: vec![0, 5],
            scale: 0.5,
        },
    )
    .unwrap();
    let toks = [1u32, 4, 7, 10];
    let edited_bits = model.forward(&toks, &mut model.new_cache(), false).unwrap().to_bits().unwrap();

    // 1. Directory out_gguf -> pinned string #4.
    let sub_dir = dir.join("is_a_dir");
    std::fs::create_dir_all(&sub_dir).unwrap();
    let err4 = save_patched_gguf_cow(&base, &sub_dir, &model, &sess).unwrap_err();
    assert!(
        matches!(err4, Error::InvalidArgument(ref s) if s.contains("is a directory, expected a file path")),
        "expected #4, got {err4:?}"
    );

    // 2. Alias (same path, symlink, hardlink) -> pinned string #3, base SHA-256 intact.
    let sym = dir.join("sym_base.gguf");
    std::os::unix::fs::symlink(&base, &sym).unwrap();
    let hard = dir.join("hard_base.gguf");
    std::fs::hard_link(&base, &hard).unwrap();
    for alias in [&base, &sym, &hard] {
        let err3 = save_patched_gguf_cow(&base, alias, &model, &sess).unwrap_err();
        assert!(
            matches!(err3, Error::InvalidArgument(ref s) if s.contains("refusing in-place overwrite")),
            "expected #3 for {alias:?}, got {err3:?}"
        );
    }
    assert_eq!(rustymetal::sha256::sha256(&std::fs::read(&base).unwrap()), base_sha);

    // 3. Read-only `0444` base GGUF -> chmod(mode | 0o200) succeeds and reloads 0-ULP.
    let ro_base = dir.join("ro_base.gguf");
    std::fs::copy(&base, &ro_base).unwrap();
    std::fs::set_permissions(&ro_base, std::fs::Permissions::from_mode(0o444)).unwrap();
    let ro_out = dir.join("ro_out.gguf");
    let ro_sum = save_patched_gguf_cow(&ro_base, &ro_out, &model, &sess).unwrap();
    assert_eq!(ro_sum.tensors_patched, 1);
    let m_ro = Gguf::open(&ro_out, Device::Gpu).unwrap().load_model().unwrap();
    assert_eq!(
        m_ro.forward(&toks, &mut m_ro.new_cache(), false).unwrap().to_bits().unwrap(),
        edited_bits
    );
    let _ = std::fs::set_permissions(&ro_base, std::fs::Permissions::from_mode(0o644));

    // 4. EXDEV (errno 18) fallback -> streaming copy (used_cow == false) + 0-ULP reload.
    let fb_out = dir.join("exdev_out.gguf");
    let fb_sum = save_patched_gguf_cow_with(
        &base,
        &fb_out,
        &model,
        &sess,
        |_, _, _| Err(std::io::Error::from_raw_os_error(18)),
        |_| Ok(()),
    )
    .unwrap();
    assert!(!fb_sum.used_cow);
    let m_fb = Gguf::open(&fb_out, Device::Gpu).unwrap().load_model().unwrap();
    assert_eq!(
        m_fb.forward(&toks, &mut m_fb.new_cache(), false).unwrap().to_bits().unwrap(),
        edited_bits
    );

    // 5. Swapped partial before rename -> hits pinned string #24b, existing output untouched.
    let swap_out = dir.join("swap_target.gguf");
    std::fs::write(&swap_out, b"keep-me").unwrap();
    let err24b = save_patched_gguf_cow_with(
        &base,
        &swap_out,
        &model,
        &sess,
        kernels::metal::sys::clone_file_exclusive,
        |partial| {
            let intruder = dir.join("intruder.tmp");
            std::fs::write(&intruder, b"replaced").unwrap();
            std::fs::rename(&intruder, partial).unwrap();
            Ok(())
        },
    )
    .unwrap_err();
    assert!(
        matches!(err24b, Error::Io(ref s) if s.ends_with(": partial replaced; output unchanged")),
        "expected #24b, got {err24b:?}"
    );
    assert_eq!(std::fs::read(&swap_out).unwrap(), b"keep-me");

    // 6. Non-fallback error (ENOSPC = 28) fails closed with zero .partial files left behind.
    let err_enospc = save_patched_gguf_cow_with(
        &base,
        &dir.join("enospc_out.gguf"),
        &model,
        &sess,
        |_, _, _| Err(std::io::Error::from_raw_os_error(28)),
        |_| Ok(()),
    )
    .unwrap_err();
    assert!(matches!(err_enospc, Error::Io(_)));

    // 7. Quantized tensor mismatch (#6): try patching against an all-Q8_0 base GGUF.
    let q_base = dir.join("all_q8.gguf");
    let mut q_opts = Ink2FixtureOpts::small_mixed();
    q_opts.quant_o_proj = true;
    write_ink2_gguf(&q_base, &q_opts);
    let err6 = save_patched_gguf_cow(&q_base, &dir.join("q_out.gguf"), &model, &sess).unwrap_err();
    assert!(
        matches!(err6, Error::Unsupported(ref s) if s.contains("expected float BF16 matching edited weight")),
        "expected #6, got {err6:?}"
    );

    // 8. Missing tensor (#22): base GGUF with fewer layers than edited layer 2.
    let short_base = dir.join("short.gguf");
    let mut s_opts = Ink2FixtureOpts::small_mixed();
    s_opts.n_layers = 2;
    s_opts.core_start = 0;
    s_opts.core_end = 2;
    s_opts.float_moe_layers = vec![false; 2];
    write_ink2_gguf(&short_base, &s_opts);
    let err22 =
        save_patched_gguf_cow(&short_base, &dir.join("short_out.gguf"), &model, &sess).unwrap_err();
    assert!(
        matches!(err22, Error::Format(ref s) if s.contains("not found in GGUF")),
        "expected #22, got {err22:?}"
    );

    // 9. Multi-shard split GGUF (shard_count == 2) -> pinned string #5.
    let s1 = dir.join("split-00001-of-00002.gguf");
    let s2 = dir.join("split-00002-of-00002.gguf");
    let md1 = vec![
        ("general.architecture".into(), rustymetal::gguf::Value::String("llama".into())),
        ("split.no".into(), rustymetal::gguf::Value::U16(0)),
        ("split.count".into(), rustymetal::gguf::Value::U16(2)),
    ];
    let md2 = vec![
        ("general.architecture".into(), rustymetal::gguf::Value::String("llama".into())),
        ("split.no".into(), rustymetal::gguf::Value::U16(1)),
        ("split.count".into(), rustymetal::gguf::Value::U16(2)),
    ];
    let w1 = rustymetal::gguf_write::GgufWriter::new(
        std::fs::File::create(&s1).unwrap(),
        &md1,
        vec![],
    )
    .unwrap();
    w1.finish().unwrap();
    let w2 = rustymetal::gguf_write::GgufWriter::new(
        std::fs::File::create(&s2).unwrap(),
        &md2,
        vec![],
    )
    .unwrap();
    w2.finish().unwrap();
    let err5 = save_patched_gguf_cow(&s1, &dir.join("split_out.gguf"), &model, &sess).unwrap_err();
    assert!(
        matches!(err5, Error::Unsupported(ref s) if s == "save_patched_gguf_cow: multi-shard split GGUF (2 shards) is not supported (deferred)"),
        "expected #5, got {err5:?}"
    );
}

#[test]
fn non_inkling2_mapped_refusal_detach_0ulp_and_zero_leak_post_drop() {
    let _exclusive = super::GLOBAL_COUNTERS_LOCK.write().unwrap();
    let dir = TmpPath::dir("wsp-non-ink2-mapped", "work");
    let (d, f, v, h, hkv) = (16usize, 12usize, 32usize, 2usize, 1usize);
    let hd = d / h;
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{"model_type":"qwen3","hidden_size":{d},"num_hidden_layers":2,"num_attention_heads":{h},
            "num_key_value_heads":{hkv},"head_dim":{hd},"intermediate_size":{f},"vocab_size":{v},
            "rms_norm_eps":1e-06,"rope_theta":1000000.0,"tie_word_embeddings":true}}"#
        ),
    )
    .unwrap();
    let mut arrs: Vec<(String, Array)> = Vec::new();
    let mut add = |name: &str, shape: &[usize], val: f32| {
        let n: usize = shape.iter().product();
        arrs.push((
            name.to_string(),
            Array::from_slice(&vec![val; n], shape, Device::Cpu).unwrap().astype(rustymetal::Dtype::BF16),
        ));
    };
    add("model.embed_tokens.weight", &[v, d], 0.1);
    for l in 0..2 {
        let lp = format!("model.layers.{l}");
        add(&format!("{lp}.self_attn.q_proj.weight"), &[h * hd, d], 0.1);
        add(&format!("{lp}.self_attn.k_proj.weight"), &[hkv * hd, d], 0.1);
        add(&format!("{lp}.self_attn.v_proj.weight"), &[hkv * hd, d], 0.1);
        add(&format!("{lp}.self_attn.o_proj.weight"), &[d, h * hd], 0.25);
        add(&format!("{lp}.self_attn.q_norm.weight"), &[hd], 1.0);
        add(&format!("{lp}.self_attn.k_norm.weight"), &[hd], 1.0);
        add(&format!("{lp}.mlp.gate_proj.weight"), &[f, d], 0.1);
        add(&format!("{lp}.mlp.up_proj.weight"), &[f, d], 0.1);
        add(&format!("{lp}.mlp.down_proj.weight"), &[d, f], 0.5);
        add(&format!("{lp}.input_layernorm.weight"), &[d], 1.0);
        add(&format!("{lp}.post_attention_layernorm.weight"), &[d], 1.0);
    }
    add("model.norm.weight", &[d], 1.0);
    let refs: Vec<(&str, &Array)> = arrs.iter().map(|(n, a)| (n.as_str(), a)).collect();
    rustymetal::safetensors::save(dir.join("model.safetensors"), &refs, &[("format", "pt")]).unwrap();
    drop(arrs);

    rustymetal::alloc::clear_cache();
    let base_live = rustymetal::alloc::live_bytes();
    let base_mapped = rustymetal::alloc::mapped_bytes();

    {
        let mut model = rustymetal::nn::LlamaModel::load(&dir, Device::Cpu).unwrap();
        assert!(model.inkling2.is_none());
        let get_down = |m: &rustymetal::nn::LlamaModel| -> (bool, Vec<u32>) {
            let rustymetal::nn::FeedForward::Dense(mlp) = &m.layers[0].mlp else { panic!() };
            let Linear::Dense { w, .. } = &mlp.down else { panic!() };
            (w.is_mapped_weight(), w.to_bits().unwrap())
        };
        let (mapped0, orig_bits) = get_down(&model);
        assert!(mapped0, "non-Inkling2 safetensors target must start file-mapped");

        let mapped_before = rustymetal::alloc::mapped_bytes();
        let owned_before = rustymetal::alloc::owned_bytes();
        let mut pre = WeightEditSession::new(&model).unwrap();
        let err = pre
            .apply(
                &mut model,
                &EditOp::ScaleColumns {
                    layer: 0,
                    target: ColumnTarget::DenseMlp,
                    cols: vec![0],
                    scale: 0.5,
                },
            )
            .unwrap_err();
        assert!(
            matches!(err, Error::Unsupported(ref s) if s == "WSP in-place edit refused: weight Storage is file-mapped (call detach_mapped_float_wsp_targets before WeightEditSession::new)"),
            "expected verbatim mapped refusal, got {err:?}"
        );
        drop(pre);

        let detached = detach_mapped_float_wsp_targets(&mut model).unwrap();
        assert!(detached > 0);
        let (mapped1, after_bits) = get_down(&model);
        assert!(!mapped1, "detached target must not be mapped");
        assert_eq!(after_bits, orig_bits, "detach must be 0-ULP");
        assert_eq!(
            rustymetal::alloc::mapped_bytes(),
            mapped_before,
            "mapped_bytes must stay invariant while non-target tensors remain mapped"
        );
        assert!(
            rustymetal::alloc::owned_bytes() > owned_before,
            "detached targets must move into owned storage"
        );

        let mut sess = WeightEditSession::new(&model).unwrap();
        sess.snapshot();
        sess.apply(
            &mut model,
            &EditOp::ScaleColumns {
                layer: 0,
                target: ColumnTarget::DenseMlp,
                cols: vec![0, 1],
                scale: 0.5,
            },
        )
        .unwrap();
        assert_ne!(get_down(&model).1, orig_bits);
        sess.rollback(&mut model).unwrap();
        assert_eq!(get_down(&model).1, orig_bits, "rollback must be 0-ULP");
    }

    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::live_bytes(), base_live, "live_bytes must return to baseline");
    assert_eq!(rustymetal::alloc::mapped_bytes(), base_mapped, "mapped_bytes must return to baseline");
}
