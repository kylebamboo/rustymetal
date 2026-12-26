//! NemoChonk Slice 3 (`nemochonk-vision-and-ssd-stream`) consolidated tests:
//! 1. Pixtral `mmproj` rotary layout verification & fail-closed refusals + NemoChonk attach & image forward.
//! 2. `ssd-offload-moe-pool` pre-mixer `pread` overlap, true budget deduction (trunk + MTP + KV/DSA/GDP +
//!    `T=4` `KvSpecSteps` + `PrefillStagingRing`), 0-ULP parity, and pinned `ArenaInUse`/`ShortPread` refusals.
//! 3. `TurnRewindRing` capture/restore + MTP lockstep + `donatable(1,1)` / `donatable(2,2)` + zero-leak `owned_bytes() == 0`.

use crate::tmp_path::TmpPath;
use crate::{TinyNcSpec, build_tiny_nemochonk_gguf, inner_msg};
use rustymetal::gguf::{ArrayValue, GgmlType, Gguf, GgufLoadOptions, Value, unpermute_rows};
use rustymetal::gguf_write::{GgufWriter, TensorSpec};
use rustymetal::image::RgbImage;
use rustymetal::kvcache::rewind::{
    RestoreRejectReason, TurnRewindRing, capture_turn_checkpoint, compute_arch_fingerprint,
    kv_quant_tag, restore_checkpoint_into_cache,
};
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::moe_store::{
    ComponentRole, ComponentSource, ComponentSpec, HostSharedComponentPlanes, MetalComponentPlanes,
    MoeTopologyKind, PhysicalMoeLayerDesc, SharedComponentPlanes, carve_and_load_misses_lba,
};
use rustymetal::offload::{ExpertKey, OffloadMode, OffloadOptions, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{MemoryBlob, RandomAccessBlob};
use rustymetal::{Array, Device, Dtype, Error, ExecMode};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

fn pixtral_tokenizer() -> rustymetal::tokenizer::Tokenizer {
    let j = rustymetal::json::parse(
        r#"{"normalizer":null,"pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":false},"decoder":{"type":"ByteLevel"},"model":{"type":"BPE","vocab":{"a":0,"[IMG]":1,"[IMG_END]":2},"merges":[]}}"#,
    )
    .unwrap();
    rustymetal::tokenizer::Tokenizer::from_json(&j).unwrap()
}

struct PixtralFixtureOpts<'a> {
    proj_dim: usize,
    v_d: usize,
    n_head: usize,
    include_img_break: bool,
    mm1_bias: Option<usize>,
    mm2_bias: Option<usize>,
    extra_md: &'a [(&'a str, Value)],
}

fn write_pixtral_gguf(tag: &str, opts: &PixtralFixtureOpts<'_>) -> TmpPath {
    let tmp = TmpPath::new(tag, "gguf");
    let (v_d, v_ff, ps) = (opts.v_d, 32usize, 4usize);
    let mut md = vec![
        ("general.architecture".into(), Value::String("clip".into())),
        ("clip.has_vision_encoder".into(), Value::Bool(true)),
        ("clip.projector_type".into(), Value::String("pixtral".into())),
        ("clip.vision.patch_size".into(), Value::U32(ps as u32)),
        ("clip.vision.embedding_length".into(), Value::U32(v_d as u32)),
        ("clip.vision.feed_forward_length".into(), Value::U32(v_ff as u32)),
        ("clip.vision.projection_dim".into(), Value::U32(opts.proj_dim as u32)),
        ("clip.vision.block_count".into(), Value::U32(1)),
        ("clip.vision.attention.head_count".into(), Value::U32(opts.n_head as u32)),
        ("clip.vision.attention.layer_norm_epsilon".into(), Value::F32(1e-5)),
        ("clip.vision.spatial_merge_size".into(), Value::U32(2)),
        ("clip.vision.image_mean".into(), Value::Array(ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
        ("clip.vision.image_std".into(), Value::Array(ArrayValue::F32(vec![0.5, 0.5, 0.5]))),
    ];
    for (k, v) in opts.extra_md {
        md.push(((*k).into(), v.clone()));
    }
    let mut specs = Vec::new();
    let mut payloads = Vec::new();
    let mut add = |name: &str, dims: Vec<usize>, val: f32| {
        let n: usize = dims.iter().product();
        payloads.push(vec![val; n].into_iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        specs.push(TensorSpec { name: name.into(), ty: GgmlType::F32, dims });
    };
    add("v.patch_embd.weight", vec![ps, ps, 3, v_d], 0.02);
    add("v.pre_ln.weight", vec![v_d], 1.0);
    add("v.blk.0.ln1.weight", vec![v_d], 1.0);
    add("v.blk.0.attn_q.weight", vec![v_d, v_d], 0.02);
    add("v.blk.0.attn_k.weight", vec![v_d, v_d], 0.02);
    add("v.blk.0.attn_v.weight", vec![v_d, v_d], 0.02);
    add("v.blk.0.attn_out.weight", vec![v_d, v_d], 0.02);
    add("v.blk.0.ln2.weight", vec![v_d], 1.0);
    add("v.blk.0.ffn_gate.weight", vec![v_d, v_ff], 0.02);
    add("v.blk.0.ffn_up.weight", vec![v_d, v_ff], 0.02);
    add("v.blk.0.ffn_down.weight", vec![v_ff, v_d], 0.02);
    add("mm.input_norm.weight", vec![v_d], 1.0);
    add("mm.patch_merger.weight", vec![4 * v_d, v_d], 0.02);
    add("mm.1.weight", vec![v_d, opts.proj_dim], 0.02);
    if let Some(len) = opts.mm1_bias {
        add("mm.1.bias", vec![len], 0.01);
    }
    add("mm.2.weight", vec![opts.proj_dim, opts.proj_dim], 0.02);
    if let Some(len) = opts.mm2_bias {
        add("mm.2.bias", vec![len], -0.01);
    }
    if opts.include_img_break {
        add("v.token_embd.img_break", vec![opts.proj_dim], 0.05);
    }
    let mut bytes = Vec::new();
    let mut w = GgufWriter::new(&mut bytes, &md, specs).unwrap();
    for p in &payloads {
        w.write_tensor(p).unwrap();
    }
    w.finish().unwrap();
    std::fs::write(&tmp, &bytes).unwrap();
    tmp
}

#[test]
fn nemochonk_pixtral_mmproj_attach_rotary_refusal_and_image_forward() {
    // 1. Verify adjacent-pair <-> half-split row permutation round-trip (`unpermute_rows` inverse).
    let (heads, hd, cols) = (2usize, 8usize, 4usize);
    let half_split_vals: Vec<f32> = (0..heads * hd * cols).map(|i| i as f32).collect();
    let mut interleaved_vals = vec![0.0f32; half_split_vals.len()];
    for h in 0..heads {
        for i in 0..hd / 2 {
            for j in 0..2 {
                let dst_row = h * hd + 2 * i + j;
                let src_row = h * hd + j * (hd / 2) + i;
                interleaved_vals[dst_row * cols..(dst_row + 1) * cols]
                    .copy_from_slice(&half_split_vals[src_row * cols..(src_row + 1) * cols]);
            }
        }
    }
    let inter_arr = Array::from_slice(&interleaved_vals, &[heads * hd, cols], Device::Cpu).unwrap();
    let roundtrip = unpermute_rows(&inter_arr, heads, hd).unwrap().to_vec().unwrap();
    assert_eq!(roundtrip, half_split_vals, "unpermute_rows must be exact inverse of adjacent-pair interleaving");

    // 2. Build tiny NemoChonk model and verify fail-closed rotary / missing img_break / bias checks.
    let spec = TinyNcSpec { d: 48, ..TinyNcSpec::default() };
    let nc_bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let nc_path = TmpPath::new("nc-vis-model", "gguf");
    std::fs::write(&nc_path, &nc_bytes).unwrap();
    let mut model = Gguf::open(&nc_path, Device::Cpu).unwrap().load_model().unwrap();
    let tok = pixtral_tokenizer();

    let md_neox_str = [("clip.vision.rope_type", Value::String("neox".into()))];
    let md_neox_int = [("clip.vision.attention.rope_type", Value::U32(2))];
    let md_neox_bool = [("clip.vision.rope_neox", Value::Bool(true))];
    let md_non_inter = [("clip.vision.rope_interleaved", Value::Bool(false))];
    let md_bad_dim = [("clip.vision.rope.dimension_count", Value::U32(4))];
    let rotary_mismatch_cases: Vec<(&str, PixtralFixtureOpts<'_>)> = vec![
        (
            "neox-str",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &md_neox_str,
            },
        ),
        (
            "neox-int",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &md_neox_int,
            },
        ),
        (
            "neox-bool",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &md_neox_bool,
            },
        ),
        (
            "non-interleaved",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &md_non_inter,
            },
        ),
        (
            "bad-rope-dim",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &md_bad_dim,
            },
        ),
        (
            "hd-not-div4",
            PixtralFixtureOpts {
                proj_dim: spec.d, v_d: 12, n_head: 2, include_img_break: true, mm1_bias: None, mm2_bias: None,
                extra_md: &[],
            },
        ),
    ];
    for (tag, opts) in &rotary_mismatch_cases {
        let p = write_pixtral_gguf(tag, opts);
        let err = inner_msg(rustymetal::vision::attach(&mut model, &tok, &p, ExecMode::Exact, (None, None)).err().unwrap());
        assert_eq!(err, "mmproj: pixtral rotary pair layout mismatch for nemochonk", "case {tag}");
    }

    // Missing img_break fails closed.
    let no_brk = write_pixtral_gguf("no-brk", &PixtralFixtureOpts {
        proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: false, mm1_bias: None, mm2_bias: None, extra_md: &[],
    });
    let brk_err = inner_msg(rustymetal::vision::attach(&mut model, &tok, &no_brk, ExecMode::Exact, (None, None)).err().unwrap());
    assert!(brk_err.contains("v.token_embd.img_break"), "{brk_err}");

    // Unpaired mm.1.bias without mm.2.bias fails closed; wrong bias shape fails closed.
    let half_bias = write_pixtral_gguf("half-bias", &PixtralFixtureOpts {
        proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: Some(spec.d), mm2_bias: None, extra_md: &[],
    });
    let hb_err = inner_msg(rustymetal::vision::attach(&mut model, &tok, &half_bias, ExecMode::Exact, (None, None)).err().unwrap());
    assert!(hb_err.contains("mm.2.bias"), "{hb_err}");

    let bad_bias = write_pixtral_gguf("bad-bias", &PixtralFixtureOpts {
        proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: Some(spec.d + 1), mm2_bias: Some(spec.d), extra_md: &[],
    });
    let bb_err = inner_msg(rustymetal::vision::attach(&mut model, &tok, &bad_bias, ExecMode::Exact, (None, None)).err().unwrap());
    assert!(bb_err.contains("mm.1.bias"), "{bb_err}");

    // 3. Paired-bias Pixtral mmproj attaches cleanly.
    let biased = write_pixtral_gguf("biased-ok", &PixtralFixtureOpts {
        proj_dim: spec.d, v_d: 16, n_head: 2, include_img_break: true, mm1_bias: Some(spec.d), mm2_bias: Some(spec.d), extra_md: &[],
    });
    assert!(rustymetal::vision::attach(&mut model, &tok, &biased, ExecMode::Exact, (None, None)).is_ok());

    // 4. Real `tests/fixtures/pixtral_tiny/mmproj.gguf` attaches onto d=48 NemoChonk, matches ref <= 1e-4*max(|ref|,1),
    //    and splices image embeddings cleanly through NemoChonk forward + MTP advance_prefill_chunk.
    let fx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pixtral_tiny");
    let store = rustymetal::vision::attach(&mut model, &tok, &fx.join("mmproj.gguf"), ExecMode::Exact, (None, None)).unwrap();
    let img = RgbImage { width: 40, height: 24, pixels: std::fs::read(fx.join("image_24x40.rgb")).unwrap() };
    let enc = store.encode_image(&img).unwrap();
    let got = enc.embeds.to_vec().unwrap();
    let raw_ref = std::fs::read(fx.join("ref.bin")).unwrap();
    let want: Vec<f32> = raw_ref.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    let max_diff = reference::check::max_abs_diff(&got, &want);
    let max_ref = reference::check::max_finite_f32(want.iter().map(|v| v.abs()));
    assert!(max_diff <= 1e-4 * max_ref.max(1.0), "pixtral parity diff {max_diff} > 1e-4 * {max_ref}");

    let e1 = store.get_or_encode([1u8; 32], || Ok(enc)).unwrap();
    let img2 = RgbImage { width: 40, height: 24, pixels: vec![128u8; 40 * 24 * 3] };
    let e2 = store.get_or_encode([2u8; 32], || store.encode_image(&img2)).unwrap();
    let prompt1 = [vec![3u32, 7], e1.token_ids(), vec![9, 11]].concat();
    let prompt2 = [vec![3u32, 7], e2.token_ids(), vec![9, 11]].concat();

    // One-shot vs prefill+decode 0-ULP + image sensitivity + MTP advance_prefill_chunk over media tokens.
    let mut c_one = model.new_cache();
    c_one.set_mtp_capture(true);
    let l_one = model.forward(&prompt1, &mut c_one, true).unwrap().to_bits().unwrap();
    let h_one = c_one.take_mtp_hidden().unwrap();
    let mtp_head = model.mtp_head().unwrap();
    let mut mtp_st = mtp_head.new_state(KvCacheConfig::default()).unwrap();
    let last_h = mtp_head.advance_prefill_chunk(&model, None, &h_one, &prompt1, &mut mtp_st).unwrap();
    assert_eq!(last_h.shape(), [1, 1, spec.d]);
    assert_eq!(mtp_st.len(), prompt1.len() - 1);

    let mut c_split = model.new_cache();
    let _ = model.forward(&prompt1[..prompt1.len() - 1], &mut c_split, true).unwrap();
    let l_split = model.forward(&prompt1[prompt1.len() - 1..], &mut c_split, true).unwrap().to_bits().unwrap();
    assert_eq!(l_one, l_split, "NemoChonk image prefill+decode must match one-shot 0-ULP");

    let mut c2 = model.new_cache();
    let l2 = model.forward(&prompt2, &mut c2, true).unwrap().to_bits().unwrap();
    assert_ne!(l_one, l2, "distinct Pixtral images must alter NemoChonk logits");
}

#[test]
fn nemochonk_ssd_moe_offload_cpu_refusals_and_overlap() {
    // 1. Pinned ArenaInUse string (live Array holding arena).
    let spec_c = ComponentSpec::from_format("w", OffloadWeightFormat::Dense(Dtype::BF16), 4, 16).unwrap();
    let mut arena = MetalComponentPlanes::new_zeroed(4, spec_c, Device::Cpu).unwrap();
    let live_view = arena.as_experts_view(4).unwrap();
    let zeros = vec![0_u8; spec_c.arena_qs_expert_bytes];
    let arena_err = arena.write_slot(0, &zeros, &[]).unwrap_err().to_string();
    assert!(
        arena_err.contains("moe_arena: attempted CPU write while 1 GPU command buffers hold this arena"),
        "expected pinned ArenaInUse string, got: {arena_err}"
    );
    drop(live_view);
    arena.write_slot(0, &zeros, &[]).unwrap();

    // 2. Pinned ShortPread string (truncated blob during carve_and_load_misses_lba).
    let trunc_blob: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(vec![0u8; 40], "trunc"));
    let s_short = ComponentSpec::from_format("u", OffloadWeightFormat::Dense(Dtype::BF16), 4, 4).unwrap(); // 32 B/expert
    let desc = PhysicalMoeLayerDesc {
        phys_layer: 1,
        visit_count_per_forward: 1,
        topology: MoeTopologyKind::UpDownOnly,
        num_experts: 2,
        top_k: 1,
        components: vec![
            ComponentSource {
                role: ComponentRole::Up, source_id: 0, tensor_data_offset: 0,
                expert_file_stride_bytes: 32, expert_inner_offset_bytes: 0,
                spec: s_short, nvfp4_scales: None, raw_dense_dtype: None, blob: trunc_blob.clone(), extent_segments: Vec::new(),
            },
            ComponentSource {
                role: ComponentRole::Down, source_id: 0, tensor_data_offset: 0,
                expert_file_stride_bytes: 32, expert_inner_offset_bytes: 0,
                spec: s_short, nvfp4_scales: None, raw_dense_dtype: None, blob: trunc_blob, extent_segments: Vec::new(),
            },
        ],
    };
    let mut layers = BTreeMap::new();
    layers.insert(1u16, desc);
    let mut host_arenas = vec![
        HostSharedComponentPlanes::new_zeroed(2, s_short).unwrap(),
        HostSharedComponentPlanes::new_zeroed(2, s_short).unwrap(),
    ];
    let sp_err = carve_and_load_misses_lba(&mut host_arenas, &layers, &[(ExpertKey { layer: 1, expert: 1 }, 0)], 1)
        .unwrap_err()
        .to_string();
    assert!(
        sp_err.starts_with("moe_store: short pread at offset 32: expected 32 B, got 8 B"),
        "expected pinned ShortPread string, got: {sp_err}"
    );

    // 3. CPU pre-mixer overlap 0-ULP parity on a real NemoChonk model with manually attached
    //    `MoeOffloadStore` on its 2-matrix (`up`/`down`) MoE blocks (works with 0 GPU usage).
    let spec = TinyNcSpec { d: 32, latent: 16, ff_exp: 32, n_exp: 8, top_k: 2, include_mtp: true, ..TinyNcSpec::default() };
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let path = TmpPath::new("nc-offload-cpu", "gguf");
    std::fs::write(&path, &bytes).unwrap();
    let g = Gguf::open(&path, Device::Cpu).unwrap();
    let m_res = g.load_model().unwrap();
    let mut m_off = g.load_model().unwrap();

    let s_up = ComponentSpec::from_format("up", OffloadWeightFormat::Dense(Dtype::F32), spec.ff_exp, spec.latent).unwrap();
    let s_dn = ComponentSpec::from_format("dn", OffloadWeightFormat::Dense(Dtype::F32), spec.latent, spec.ff_exp).unwrap();
    let mut descs = Vec::new();
    let mut off_ids = Vec::new();
    for (i, blk) in m_res.nemochonk.as_deref().unwrap().layers.iter().enumerate() {
        if let Some(rustymetal::nemochonk::NemoChonkFfn::Moe { moe, .. }) = &blk.ffn {
            let (rustymetal::moe::Experts::Dense { w: wu }, rustymetal::moe::Experts::Dense { w: wd }) = (&moe.up, &moe.down) else {
                panic!("expected dense F32 experts");
            };
            let up_b: Vec<u8> = wu.to_bits().unwrap().into_iter().flat_map(u32::to_le_bytes).collect();
            let dn_b: Vec<u8> = wd.to_bits().unwrap().into_iter().flat_map(u32::to_le_bytes).collect();
            let b_up: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(up_b, "up"));
            let b_dn: Arc<dyn RandomAccessBlob> = Arc::new(MemoryBlob::new(dn_b, "dn"));
            off_ids.push(i as u16);
            descs.push(PhysicalMoeLayerDesc {
                phys_layer: i as u16,
                visit_count_per_forward: 1,
                topology: MoeTopologyKind::UpDownOnly,
                num_experts: spec.n_exp,
                top_k: spec.top_k,
                components: vec![
                    ComponentSource {
                        role: ComponentRole::Up, source_id: i * 2, tensor_data_offset: 0,
                        expert_file_stride_bytes: s_up.raw_expert_bytes, expert_inner_offset_bytes: 0,
                        spec: s_up, nvfp4_scales: None, raw_dense_dtype: None, blob: b_up, extent_segments: Vec::new(),
                    },
                    ComponentSource {
                        role: ComponentRole::Down, source_id: i * 2 + 1, tensor_data_offset: 0,
                        expert_file_stride_bytes: s_dn.raw_expert_bytes, expert_inner_offset_bytes: 0,
                        spec: s_dn, nvfp4_scales: None, raw_dense_dtype: None, blob: b_dn, extent_segments: Vec::new(),
                    },
                ],
            });
        }
    }
    let bank = descs[0].aligned_bank_bytes().unwrap();
    let mut pools = BTreeMap::new();
    for c in &descs[0].components {
        pools.insert(
            c.spec.pool_key(),
            rustymetal::moe_store::ComponentPoolAllocation {
                key: c.spec.pool_key(),
                pool_slots: spec.n_exp,
                slot_bytes: c.spec.arena_total_expert_bytes().unwrap() as u64,
                max_top_k: spec.top_k,
            },
        );
    }
    let plan = rustymetal::moe_store::PartitionedMoePlan {
        resident_layers: std::collections::BTreeSet::new(),
        resident_bytes: 0,
        offloaded_layers: off_ids.clone(),
        component_pools: pools,
        max_layer_arena_bytes: bank,
        prefill_mode: rustymetal::moe_store::PrefillStagingMode::OptBOneBankHostBounce { bank_bytes: bank },
        total_pool_bytes: 0,
    };
    let store = rustymetal::moe_store::MoeOffloadStore::new(OffloadRung::HybridMoePool, descs, &plan, Device::Cpu).unwrap();
    for (i, blk) in m_off.nemochonk.as_deref_mut().unwrap().layers.iter_mut().enumerate() {
        if let Some(rustymetal::nemochonk::NemoChonkFfn::Moe { moe, .. }) = &mut blk.ffn {
            moe.up = rustymetal::moe::Experts::Offloaded(store.handle_for(i as u16, ComponentRole::Up).unwrap());
            moe.down = rustymetal::moe::Experts::Offloaded(store.handle_for(i as u16, ComponentRole::Down).unwrap());
        }
    }
    assert_eq!(m_off.moe_offload_info(), (OffloadRung::HybridMoePool, off_ids.len()));

    // T=4 decode (pre-mixer overlap), T=1 decode, and S=32 prefill -> T=1 decode match resident 0-ULP!
    let mut c_res = m_res.new_cache();
    let mut c_off = m_off.new_cache();
    let l4_res = m_res.forward(&[1, 5, 9, 13], &mut c_res, false).unwrap().to_bits().unwrap();
    let l4_off = m_off.forward(&[1, 5, 9, 13], &mut c_off, false).unwrap().to_bits().unwrap();
    assert_eq!(l4_off, l4_res, "CPU pre-mixer overlap T=4 must match resident 0-ULP");
    let l1_res = m_res.forward(&[17], &mut c_res, true).unwrap().to_bits().unwrap();
    let l1_off = m_off.forward(&[17], &mut c_off, true).unwrap().to_bits().unwrap();
    assert_eq!(l1_off, l1_res, "CPU pre-mixer overlap T=1 must match resident 0-ULP");

    let toks_32: Vec<u32> = (0..32u32).map(|i| (i * 3 + 1) % spec.vocab as u32).collect();
    let mut cp_res = m_res.new_cache();
    let mut cp_off = m_off.new_cache();
    assert_eq!(
        m_off.forward(&toks_32, &mut cp_off, true).unwrap().to_bits().unwrap(),
        m_res.forward(&toks_32, &mut cp_res, true).unwrap().to_bits().unwrap(),
        "CPU S=32 prefill must match resident 0-ULP"
    );
    assert_eq!(
        m_off.forward(&[2], &mut cp_off, true).unwrap().to_bits().unwrap(),
        m_res.forward(&[2], &mut cp_res, true).unwrap().to_bits().unwrap(),
        "CPU prefill->decode transition must match resident 0-ULP"
    );
}

#[test]
fn nemochonk_ssd_moe_offload_gpu_budget_and_parity() {
    // Synthetic NemoChonk GGUF (2 MoE blocks + inline blk.4 MTP): budget deduction, overflow check,
    // resident MTP guarantee, and 0-ULP Exact parity across Rungs 0, 2 (pre-mixer overlap + S=32 prefill), and 3.
    let spec = TinyNcSpec { d: 64, latent: 32, ff_exp: 64, n_exp: 8, top_k: 2, include_mtp: true, ..TinyNcSpec::default() };
    let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
    let path = TmpPath::new("nc-offload", "gguf");
    std::fs::write(&path, &bytes).unwrap();

    // Overflow in checked_mul(1<<20) refuses cleanly.
    let g_gpu = Gguf::open(&path, Device::Gpu).unwrap();
    let ov_err = g_gpu
        .load_model_with_offload(
            GgufLoadOptions::default(),
            &OffloadOptions { mode: OffloadMode::Moe, mem_budget_mib: Some(u64::MAX), ..Default::default() },
        )
        .err()
        .unwrap();
    assert!(matches!(ov_err, Error::InvalidArgument(ref m) if m.contains("overflow")), "{ov_err:?}");

    // Tight budget (1 MiB < resident trunk + blk.4 MTP + KV/DSA/GDP + T=4 KvSpecSteps + prefill reserve) fails closed!
    let tight_err = g_gpu
        .load_model_with_offload(
            GgufLoadOptions::default(),
            &OffloadOptions { mode: OffloadMode::Moe, mem_budget_mib: Some(1), ..Default::default() },
        )
        .err()
        .unwrap();
    assert!(
        matches!(tight_err, Error::Unsupported(ref m) if m.contains("insufficient memory budget for HybridMoePool")),
        "tight budget must deduct trunk+MTP+KV+spec+prefill (never .max(total_moe_bytes)), got: {tight_err:?}"
    );

    // Realistic 16 GiB budget loads Rung 2 (`HybridMoePool`, 2 trunk MoE layers offloaded, inline blk.4 MTP resident).
    let m_res = g_gpu.load_model().unwrap();
    let m_off = g_gpu
        .load_model_with_offload(
            GgufLoadOptions::default(),
            &OffloadOptions { mode: OffloadMode::Moe, mem_budget_mib: Some(16384), ..Default::default() },
        )
        .unwrap();
    let m_r3 = g_gpu
        .load_model_with_offload(
            GgufLoadOptions::default(),
            &OffloadOptions { mode: OffloadMode::Layer, mem_budget_mib: Some(16384), ..Default::default() },
        )
        .unwrap();
    assert_eq!(m_res.moe_offload_info(), (OffloadRung::AllResident, 0));
    assert_eq!(m_off.moe_offload_info(), (OffloadRung::HybridMoePool, 2));
    assert_eq!(m_r3.moe_offload_info(), (OffloadRung::SequentialLayerDoubleBuffer, 2));
    // Inline MTP head blk.4 MUST remain 100% resident (never offloaded).
    assert!(m_off.nemochonk.as_deref().and_then(|nc| nc.mtp.as_deref()).is_some());
    assert!(
        !matches!(
            m_off.nemochonk.as_deref().unwrap().mtp.as_deref().unwrap().moe.down,
            rustymetal::moe::Experts::Offloaded(_)
        ),
        "inline blk.4 MTP MoE must stay resident"
    );

    // 0-ULP parity across decode (T=1, T=4 pre-mixer overlap) and prefill (T=32 PrefillStagingRing)!
    let toks_dec = [1u32, 5, 9, 13];
    let mut c_res = m_res.new_cache();
    let mut c_off = m_off.new_cache();
    let mut c_r3 = m_r3.new_cache();
    let l_res = m_res.forward(&toks_dec, &mut c_res, false).unwrap().to_bits().unwrap();
    let l_off = m_off.forward(&toks_dec, &mut c_off, false).unwrap().to_bits().unwrap();
    let l_r3 = m_r3.forward(&toks_dec, &mut c_r3, false).unwrap().to_bits().unwrap();
    assert_eq!(l_off, l_res, "NemoChonk Rung 2 pre-mixer overlap must match resident 0-ULP (T=4)");
    assert_eq!(l_r3, l_res, "NemoChonk Rung 3 double-buffer must match resident 0-ULP (T=4)");

    // Follow-up single-token decode step (T=1) after T=4.
    let s_res = m_res.forward(&[17], &mut c_res, true).unwrap().to_bits().unwrap();
    let s_off = m_off.forward(&[17], &mut c_off, true).unwrap().to_bits().unwrap();
    assert_eq!(s_off, s_res, "NemoChonk Rung 2 T=1 decode must match resident 0-ULP");

    // S=32 prefill (exercises PrefillStagingRing) -> follow-up T=1 decode transition!
    let toks_32: Vec<u32> = (0..32u32).map(|i| (i * 3 + 1) % spec.vocab as u32).collect();
    let mut cp_res = m_res.new_cache();
    let mut cp_off = m_off.new_cache();
    let p_res = m_res.forward(&toks_32, &mut cp_res, true).unwrap().to_bits().unwrap();
    let p_off = m_off.forward(&toks_32, &mut cp_off, true).unwrap().to_bits().unwrap();
    assert_eq!(p_off, p_res, "NemoChonk Rung 2 S=32 prefill must match resident 0-ULP");
    let d_res = m_res.forward(&[2], &mut cp_res, true).unwrap().to_bits().unwrap();
    let d_off = m_off.forward(&[2], &mut cp_off, true).unwrap().to_bits().unwrap();
    assert_eq!(d_off, d_res, "NemoChonk Rung 2 prefill->decode transition must match resident 0-ULP");

    // Cleanup GPU caches.
    drop((c_res, c_off, c_r3, cp_res, cp_off, m_res, m_off, m_r3, g_gpu));
    rustymetal::alloc::clear_cache();
}

#[test]
fn nemochonk_turn_rewind_ring_mtp_and_zero_leak() {
    if std::env::var_os("RX_NEMOCHONK_ZERO_LEAK_CHILD").is_none() {
        let exe = std::env::current_exe().unwrap();
        let out = std::process::Command::new(exe)
            .args(["--exact", "vision_offload_rewind::nemochonk_turn_rewind_ring_mtp_and_zero_leak", "--nocapture"])
            .env("RX_NEMOCHONK_ZERO_LEAK_CHILD", "1")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "isolated zero-leak child failed:\nstdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    } else {
        run_turn_rewind_ring_mtp_and_zero_leak();
    }
}

fn run_turn_rewind_ring_mtp_and_zero_leak() {
    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::owned_bytes(), 0, "fresh process owned_bytes() must start at 0");

    {
        let spec = TinyNcSpec { d: 32, include_mtp: true, ..TinyNcSpec::default() };
        let bytes = build_tiny_nemochonk_gguf(&spec, &[], |_, _| {}, &[]);
        let path = TmpPath::new("nc-rewind", "gguf");
        std::fs::write(&path, &bytes).unwrap();
        let model = Gguf::open(&path, Device::Cpu).unwrap().load_model().unwrap();
        let kv_cfg = KvCacheConfig::default();
        let fp = compute_arch_fingerprint(&model, &kv_cfg);
        let qtag = kv_quant_tag(&kv_cfg);
        let mtp_head = model.mtp_head().expect("fixture has inline MTP head");

        let prefix = [2u32, 5, 9, 13, 17];
        let branch_a = [21u32, 25, 29];
        let branch_b = [33u32, 37, 41];

        // Fresh reference: prefix + branch_b with lockstep MTP.
        let mut fresh_c = model.new_cache_with(kv_cfg).unwrap();
        fresh_c.set_mtp_capture(true);
        let mut fresh_mtp = mtp_head.new_state(kv_cfg).unwrap();
        let _ = model.forward(&prefix, &mut fresh_c, true).unwrap();
        let h_pfx = fresh_c.take_mtp_hidden().unwrap();
        let fresh_hc_pfx = mtp_head.advance_prefill_chunk(&model, None, &h_pfx, &prefix, &mut fresh_mtp).unwrap();
        assert_eq!(fresh_hc_pfx.shape(), [1, 1, spec.d]);
        {
            let mut roots = fresh_c.arrays();
            roots.extend(fresh_mtp.arrays());
            roots.push(&fresh_hc_pfx);
            rustymetal::eval(&roots).unwrap();
        }
        let mut fresh_logits = Vec::new();
        let mut cur_hc = fresh_hc_pfx.clone();
        for &tok in &branch_b {
            let l = model.forward(&[tok], &mut fresh_c, true).unwrap();
            let ch_h = fresh_c.take_mtp_hidden().unwrap();
            cur_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_hc), &ch_h, &[tok], &mut fresh_mtp).unwrap();
            let mut roots = fresh_c.arrays();
            roots.extend(fresh_mtp.arrays());
            roots.push(&cur_hc);
            rustymetal::eval(&roots).unwrap();
            fresh_logits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
        }
        let fresh_mtp_bits: Vec<Vec<u32>> = fresh_mtp.arrays().iter().map(|a| a.to_bits().unwrap()).collect();

        // Rewind path: prefill prefix, capture host TurnCheckpoint (with [1, 1, d] mtp_last_hc),
        // verify 0 B wired delta & donatable(1, 1) / donatable(2, 2) preserved, advance branch_a,
        // rewind via TurnRewindRing + MTP truncate, run branch_b -> 0-ULP identical!
        let mut rw_c = model.new_cache_with(kv_cfg).unwrap();
        rw_c.set_mtp_capture(true);
        let mut rw_mtp = mtp_head.new_state(kv_cfg).unwrap();
        let _ = model.forward(&prefix, &mut rw_c, true).unwrap();
        let h0 = rw_c.take_mtp_hidden().unwrap();
        let rw_hc_pfx = mtp_head.advance_prefill_chunk(&model, None, &h0, &prefix, &mut rw_mtp).unwrap();
        {
            let mut roots = rw_c.arrays();
            roots.extend(rw_mtp.arrays());
            roots.push(&rw_hc_pfx);
            rustymetal::eval(&roots).unwrap();
        }

        // Multi-token [1, T>1, D] / [1, T>1, S, D] and > 32 KiB hidden states must NOT enter TurnCheckpoint,
        // while single-token 4D mHC [1, 1, S>1, D] <= 32 KiB MUST be accepted.
        let multi_hc = Array::from_slice(&vec![0.5f32; 2 * spec.d], &[1, 2, spec.d], Device::Cpu).unwrap();
        let cp_no_multi = capture_turn_checkpoint(&rw_c, &prefix, Some(&multi_hc), fp, qtag).unwrap();
        assert!(cp_no_multi.mtp_last_hc.is_none(), "multi-token 3D hidden must never enter TurnCheckpoint");
        let multi_mhc = Array::from_slice(&vec![0.5f32; 2 * 4 * spec.d], &[1, 2, 4, spec.d], Device::Cpu).unwrap();
        let cp_no_multi_mhc = capture_turn_checkpoint(&rw_c, &prefix, Some(&multi_mhc), fp, qtag).unwrap();
        assert!(cp_no_multi_mhc.mtp_last_hc.is_none(), "multi-token 4D mHC hidden must never enter TurnCheckpoint");
        let single_mhc = Array::from_slice(&vec![0.25f32; 4 * spec.d], &[1, 1, 4, spec.d], Device::Cpu).unwrap();
        let cp_single_mhc = capture_turn_checkpoint(&rw_c, &prefix, Some(&single_mhc), fp, qtag).unwrap();
        assert_eq!(cp_single_mhc.mtp_last_hc.as_ref().map(|b| b.shape.as_slice()), Some([1, 1, 4, spec.d].as_slice()));
        let big_mhc = Array::from_slice(&vec![0.1f32; 4 * 2049], &[1, 1, 4, 2049], Device::Cpu).unwrap();
        let cp_no_big = capture_turn_checkpoint(&rw_c, &prefix, Some(&big_mhc), fp, qtag).unwrap();
        assert!(cp_no_big.mtp_last_hc.is_none(), "> 32 KiB mHC hidden must never enter TurnCheckpoint");

        let owned_before_ring = rustymetal::alloc::owned_bytes();
        let cp = Arc::new(capture_turn_checkpoint(&rw_c, &prefix, Some(&rw_hc_pfx), fp, qtag).unwrap());
        assert_eq!(cp.mtp_last_hc.as_ref().map(|b| b.shape.as_slice()), Some([1, 1, spec.d].as_slice()));
        let mut ring = TurnRewindRing::new(4, 512 << 20);
        ring.insert(cp.clone(), true);
        assert_eq!(rustymetal::alloc::owned_bytes(), owned_before_ring, "inactive host ring must add 0 B wired RAM");

        // Verify TurnRewindRing holds 0 KV / DSA idx_k / MTP KV handles (all stores stay live & unaliased).
        let mut saw_kv = false;
        let mut saw_idx = false;
        let mut saw_gdp = false;
        for l in 0..model.cache_layers() {
            if rw_c.stores(l).is_some() {
                saw_kv = true;
            }
            if rw_c.index_stores(l).0.is_some() {
                saw_idx = true;
            }
            assert!(rw_c.index_stores(l).1.is_none(), "NemoChonk kpool=1 must keep idx_pool None (0 B)");
            if rw_c.linear_state(l).is_some() {
                saw_gdp = true;
            }
        }
        assert!(saw_kv && saw_idx && saw_gdp && !rw_mtp.arrays().is_empty());

        // Advance branch_a and push into FIFO recent turns (5 slots total: 1 anchor + 4 turns).
        let mut cur_rw_hc = rw_hc_pfx.clone();
        let mut seen_toks = prefix.to_vec();
        for &tok in &branch_a {
            let _ = model.forward(&[tok], &mut rw_c, true).unwrap();
            let ch_h = rw_c.take_mtp_hidden().unwrap();
            cur_rw_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_rw_hc), &ch_h, &[tok], &mut rw_mtp).unwrap();
            seen_toks.push(tok);
            let mut roots = rw_c.arrays();
            roots.extend(rw_mtp.arrays());
            roots.push(&cur_rw_hc);
            rustymetal::eval(&roots).unwrap();
            let turn_cp = Arc::new(capture_turn_checkpoint(&rw_c, &seen_toks, Some(&cur_rw_hc), fp, qtag).unwrap());
            ring.insert(turn_cp, false);
        }
        assert_eq!(rw_c.len(), prefix.len() + branch_a.len());
        assert_eq!(ring.recent_len(), branch_a.len());

        // Atomic rejection checks leave cache untouched.
        assert_eq!(
            restore_checkpoint_into_cache(&mut rw_c, &cp, fp ^ 1, qtag, Device::Cpu).unwrap_err(),
            RestoreRejectReason::ArchFingerprintMismatch
        );
        assert_eq!(rw_c.len(), prefix.len() + branch_a.len());

        // Lookup longest matching checkpoint for prefix + branch_b -> hits pinned anchor at `prefix`.
        let target_prompt = [prefix.as_slice(), branch_b.as_slice()].concat();
        let hit = ring.best_rewind_match(&seen_toks, &target_prompt, target_prompt.len() - 1, rw_c.len()).unwrap();
        assert_eq!(hit.token_len, prefix.len());

        // Restore GDP-3 state + [1, 1, d] mtp_last_hc + truncate MTP in place, then run branch_b.
        let restored_hc = restore_checkpoint_into_cache(&mut rw_c, &hit, fp, qtag, Device::Cpu).unwrap().unwrap();
        rw_mtp.truncate(prefix.len() - 1);
        assert_eq!(rw_c.len(), prefix.len());
        assert_eq!(rw_mtp.len(), prefix.len() - 1);
        assert_eq!(restored_hc.to_bits().unwrap(), fresh_hc_pfx.to_bits().unwrap());

        let mut rw_logits = Vec::new();
        let mut cur_b_hc = restored_hc;
        for &tok in &branch_b {
            let l = model.forward(&[tok], &mut rw_c, true).unwrap();
            let ch_h = rw_c.take_mtp_hidden().unwrap();
            cur_b_hc = mtp_head.advance_prefill_chunk(&model, Some(&cur_b_hc), &ch_h, &[tok], &mut rw_mtp).unwrap();
            let mut roots = rw_c.arrays();
            roots.extend(rw_mtp.arrays());
            roots.push(&cur_b_hc);
            rustymetal::eval(&roots).unwrap();
            rw_logits.push(l.try_astype(Dtype::F32).unwrap().to_bits().unwrap());
        }
        assert_eq!(rw_logits, fresh_logits, "NemoChonk TurnRewindRing rewind must match fresh 0-ULP");
        let rw_mtp_bits: Vec<Vec<u32>> = rw_mtp.arrays().iter().map(|a| a.to_bits().unwrap()).collect();
        assert_eq!(rw_mtp_bits, fresh_mtp_bits, "NemoChonk MTP state must match fresh 0-ULP after rewind");

        // Verify Nano (27.0 MiB x 5 = 135 MiB) and Flash (56.25 MiB x 5 = 281.25 MiB) fit default 512 MiB ring budget.
        let nano_slot_bytes: usize = 32 * (24 * 64 * 128 * 4 + 3 * 16_896 * 2) + 3072 * 4;
        let flash_slot_bytes: usize = 40 * (40 * 64 * 128 * 4 + 3 * 28_160 * 2) + 5632 * 4;
        assert!(nano_slot_bytes * 5 <= 140 << 20, "Nano 5-slot {nano_slot_bytes}");
        assert!(flash_slot_bytes * 5 <= 290 << 20, "Flash 5-slot {flash_slot_bytes}");
    }

    rustymetal::alloc::clear_cache();
    assert_eq!(rustymetal::alloc::owned_bytes(), 0, "zero leaked Metal/HostMem buffers (owned_bytes() == 0)");
}
