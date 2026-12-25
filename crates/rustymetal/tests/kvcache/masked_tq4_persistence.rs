use super::persist_and_trunk_boundaries::{
    TAG_SEALED, complete, field, layout, read_u64, run_router, saved, sealed_arrays,
    skip_wire_array, slot, tokenizer, wire_version,
};
use super::shrink::{dense_model_with_dtype, hybrid_qwen35_model};
use super::turn_rewind_ring::models_exact::write_lfm2_gguf;
use crate::tmp_path::TmpPath;
use rustymetal::gguf::Gguf;
use rustymetal::json::Json;
use rustymetal::kvcache::{KvCacheConfig, KvQuant};
use rustymetal::nemotron_h::{NemotronHConfig, NemotronHExtra, NhBlock, NhKind, NhMixer};
use rustymetal::nn::{ArchId, LlamaModel, Mixer};
use rustymetal::serve::{ModelEntryConfig, PersistConfig, PreloadedModel, ServeConfig};
use rustymetal::{Device, Dtype, ExecMode};
use std::fs;
use std::net::SocketAddr;
use std::ops::Range;
use std::path::Path;

fn nemotron_faf() -> LlamaModel {
    let mut model = dense_model_with_dtype(1, 1, 1, 64, 64, Device::Cpu, Dtype::F32);
    let block = model.layers.pop().unwrap();
    let Mixer::Attention(attention) = block.mixer else {
        panic!("expected attention")
    };
    let ff = || NhBlock {
        norm: block.post_attn_norm.clone(),
        mixer: NhMixer::Mlp {
            up: attention.o.clone(),
            down: attention.o.clone(),
        },
    };
    let first = ff();
    let last = ff();
    model.config.num_layers = 3;
    model.nemotron_h = Some(Box::new(NemotronHExtra {
        config: NemotronHConfig {
            mamba: None,
            lfm2: None,
            kinds: vec![NhKind::Mlp, NhKind::Attention, NhKind::Mlp],
            ff: vec![64, 0, 64],
            num_experts: 0,
            num_experts_per_tok: 0,
            norm_topk_prob: false,
            routed_scale: 1.0,
        },
        layers: vec![
            first,
            NhBlock {
                norm: block.input_norm,
                mixer: NhMixer::Attention(attention),
            },
            last,
        ],
    }));
    model
}

fn entry(model: LlamaModel, dir: &Path, quant: KvQuant, protect: bool) -> PreloadedModel {
    let config = ServeConfig {
        slots: 1,
        ctx_size: 128,
        prefill_chunk: 64,
        kv_config: KvCacheConfig {
            quant: Some(quant),
            tq4_protect_boundaries: protect,
            ..Default::default()
        },
        persist: PersistConfig {
            slot_save_path: Some(dir.to_path_buf()),
            ..Default::default()
        },
        ..Default::default()
    };
    let mut cfg = ModelEntryConfig::from_serve("alpha", None, config);
    cfg.device = Device::Cpu;
    cfg.exec_mode = ExecMode::Exact;
    PreloadedModel {
        cfg,
        model,
        draft: None,
        tok: tokenizer(),
    }
}

struct KvWire {
    fingerprint: Range<usize>,
    layers: Vec<[Range<usize>; 2]>,
}

fn locate_plane(bytes: &[u8], at: &mut usize) -> Range<usize> {
    let start = *at;
    let arrays = bytes[*at] as usize;
    assert!(arrays <= 2, "v2 plane uses 0, 1, or 2 arrays");
    *at += 1;
    for _ in 0..arrays {
        skip_wire_array(bytes, at);
    }
    start..*at
}

fn wire_layout_v2(bytes: &[u8]) -> KvWire {
    assert_eq!(wire_version(bytes), 2);
    let mut at = 12;
    assert_eq!(&bytes[field(bytes, &mut at)], b"slot");
    let fingerprint = field(bytes, &mut at);
    let tokens = read_u64(bytes, &mut at);
    at += 4 * tokens;
    assert_eq!(read_u64(bytes, &mut at), 1);
    assert_eq!(&bytes[field(bytes, &mut at)], b"kv");
    assert_eq!(read_u64(bytes, &mut at), tokens);
    let count = read_u64(bytes, &mut at);
    let layers = (0..count)
        .map(|_| [locate_plane(bytes, &mut at), locate_plane(bytes, &mut at)])
        .collect();
    KvWire { fingerprint, layers }
}

// KV files store a little-endian word-mix checksum after the section payload.
fn fix_checksum(bytes: &mut [u8]) {
    let (data, tail) = bytes.split_at_mut(bytes.len() - 8);
    let mix = |h: u64, w: u64| (h ^ w).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(29) ^ 0xff51_afd7_ed55_8ccd;
    let (words, rest) = data.as_chunks::<8>();
    let hash = words
        .iter()
        .fold(0x9e37_79b9_7f4a_7c15, |h, &w| mix(h, u64::from_le_bytes(w)));
    let mut word = [0; 8];
    word[..rest.len()].copy_from_slice(rest);
    let checksum = mix(mix(hash, u64::from_le_bytes(word)), data.len() as u64);
    tail.copy_from_slice(&checksum.to_le_bytes());
}

fn reject_and_compare(addr: SocketAddr, dir: &Path, invalid: &[u8], live: &[u8], diagnostic: &str) {
    fs::write(dir.join("invalid.bin"), invalid).unwrap();
    let (status, reply) = slot(addr, "restore", "invalid.bin");
    let msg = reply
        .get("error")
        .and_then(|err| err.get("message"))
        .and_then(Json::as_str);
    assert_eq!(status, 400, "expected {diagnostic:?}, got {reply:?}");
    assert!(
        msg.is_some_and(|msg| msg.contains(diagnostic)),
        "expected {diagnostic:?}, got {reply:?}"
    );
    assert!(
        saved(addr, dir, "after.bin", 4) == live,
        "failed restore changed serialized live state"
    );
}

#[test]
fn hybrid_masked_tq4_refuses_missing_planes_before_legacy_replay() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let lfm_file = TmpPath::new("rmx_masked_tq4", "hybrid.gguf");
    write_lfm2_gguf(&lfm_file, "CACA", 64);

    for (arch, mask) in [(ArchId::NemotronH, &[1usize][..]), (ArchId::Lfm2, &[2, 6][..])] {
        let model = || match arch {
            ArchId::NemotronH => nemotron_faf(),
            ArchId::Lfm2 => Gguf::open(&lfm_file, Device::Cpu).unwrap().load_model().unwrap(),
            _ => unreachable!(),
        };
        for quant in [KvQuant::Tq4, KvQuant::TqK8V4] {
            let dir = TmpPath::dir("rmx_masked_tq4", "slots");
            let old = model();
            assert_eq!(old.arch_id(), arch);
            let protected = KvCacheConfig {
                quant: Some(quant),
                tq4_protect_boundaries: true,
                ..Default::default()
            };
            assert_eq!(
                old.new_cache_with(protected).unwrap().tq4_boundary(),
                (mask[0], *mask.last().unwrap())
            );

            // The old endpoints were non-attention blocks. An unprotected cache therefore
            // produces exactly the old attention plane kinds with the same model and tokens.
            let mut legacy = run_router(vec![entry(old, &dir, quant, false)], |addr| {
                complete(addr, "t1 t2 t3 t4 t5 t6");
                saved(addr, &dir, "legacy-raw.bin", 6)
            });

            run_router(vec![entry(model(), &dir, quant, true)], |addr| {
                complete(addr, "t1 t2 t3 t4 t5 t6");
                let current = saved(addr, &dir, "current.bin", 6);
                let current_wire = wire_layout_v2(&current);
                let legacy_wire = wire_layout_v2(&legacy);
                assert_eq!(legacy_wire.layers.len(), current_wire.layers.len());
                for (i, (cur, old)) in current_wire.layers.iter().zip(&legacy_wire.layers).enumerate() {
                    let current_tags = cur.each_ref().map(|r| current[r.start]);
                    let old_tags = old.each_ref().map(|r| legacy[r.start]);
                    if mask.contains(&i) {
                        assert_eq!(current_tags, [1, 1], "{arch:?} layer {i} must be protected");
                        let legacy_k = if quant == KvQuant::Tq4 { 2 } else { 1 };
                        assert_eq!(old_tags, [legacy_k, 2]);
                    } else {
                        assert_eq!(current_tags, [0, 0]);
                        assert_eq!(old_tags, [0, 0]);
                    }
                }
                legacy.splice(
                    legacy_wire.fingerprint,
                    current[current_wire.fingerprint].iter().copied(),
                );
                fix_checksum(&mut legacy);
                let legacy_wire = wire_layout_v2(&legacy);
                fs::write(dir.join("legacy.bin"), &legacy).unwrap();

                complete(addr, "t7 t8 t9 t10");
                let live = saved(addr, &dir, "live.bin", 4);
                for (source, layers) in [(&current, &current_wire.layers), (&legacy, &legacy_wire.layers)] {
                    for &i in mask {
                        let mut malformed = source.to_vec();
                        let [k, v] = &layers[i];
                        malformed.splice(k.start..v.end, [0, 0]);
                        fix_checksum(&mut malformed);
                        let diagnostic = format!("tq4 layer {i} plane mismatch");
                        reject_and_compare(addr, &dir, &malformed, &live, &diagnostic);
                        reject_and_compare(addr, &dir, &malformed[..k.start + 2], &live, &diagnostic);
                    }
                }

                if mask.len() == 2 {
                    let [k, v] = &legacy_wire.layers[mask[0]];
                    let [cur_k, cur_v] = &current_wire.layers[mask[0]];
                    let mut mixed = current.clone();
                    mixed.splice(cur_k.start..cur_v.end, legacy[k.start..v.end].iter().copied());
                    fix_checksum(&mut mixed);
                    reject_and_compare(addr, &dir, &mixed, &live, "plane mismatch");
                }

                for name in ["current.bin", "legacy.bin"] {
                    let (status, reply) = slot(addr, "restore", name);
                    assert_eq!(status, 200, "{arch:?} {quant:?} {name}: {reply:?}");
                    assert_eq!(reply.get("n_restored").and_then(Json::as_u64), Some(6));
                    let restored = saved(addr, &dir, "restored.bin", 6);
                    assert!(
                        restored == current,
                        "{arch:?} {quant:?} {name}: restored cache bytes differ"
                    );
                }
            });
        }
    }
}

#[test]
fn qwen35_hybrid_tq4_restores_recurrence_and_refuses_wrong_plane_tags() {
    let _guard = crate::TELEMETRY_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (quant, version) in [(KvQuant::Tq4, 3), (KvQuant::TqK8V4, 2)] {
        let dir = TmpPath::dir("rmx_masked_tq4", "qwen35");
        let model = hybrid_qwen35_model(Device::Cpu);
        assert_eq!(model.arch_id(), ArchId::Qwen35Hybrid);
        let protected = KvCacheConfig {
            quant: Some(quant),
            tq4_protect_boundaries: true,
            ..Default::default()
        };
        assert_eq!(model.new_cache_with(protected).unwrap().tq4_boundary(), (1, 1));
        run_router(vec![entry(model, &dir, quant, true)], |addr| {
            complete(addr, "t1 t2 t3 t4 t5 t6");
            let current = saved(addr, &dir, "current.bin", 6);
            assert_eq!(wire_version(&current), version);
            let (tag, bad_tag, diagnostic) = if version == 3 {
                let first = layout(&current).first_tag;
                assert_eq!(&current[first..first + 2], &[0, TAG_SEALED]);
                sealed_arrays(&current, first + 1);
                (first + 1, 1, "sealed layer has a non-sealed plane")
            } else {
                let wire = wire_layout_v2(&current);
                assert_eq!(wire.layers[0].each_ref().map(|r| current[r.start]), [0, 0]);
                assert_eq!(wire.layers[1].each_ref().map(|r| current[r.start]), [1, 1]);
                (wire.layers[1][1].start, 0xfe, "unknown plane tag 254 at layer 1")
            };
            let mut bad = current.clone();
            bad[tag] = bad_tag;
            fix_checksum(&mut bad);

            complete(addr, "t7 t8 t9 t10");
            let live = saved(addr, &dir, "live.bin", 4);
            reject_and_compare(addr, &dir, &bad, &live, diagnostic);
            assert_eq!(slot(addr, "restore", "current.bin").0, 200);
            assert!(saved(addr, &dir, "restored.bin", 6) == current);
        });
    }
}
