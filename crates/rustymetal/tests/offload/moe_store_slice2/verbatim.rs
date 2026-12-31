//! Direct verbatim reads and a minimal decode pool for slot reuse tests.

use super::{TmpFile, fill_pattern, make_layer_desc};
use rustymetal::moe_store::repack::load_expert_into_slices;
use rustymetal::moe_store::{
    ComponentPoolAllocation, ComponentRole, ComponentSpec, MoeArchKind, MoeOffloadStore, MoeStoreError,
    MoeTopologyKind, PartitionedMoePlan, PrefillStagingMode, use_fused_gate_up_arena,
};
use rustymetal::offload::{ExpertKey, OffloadRung, OffloadWeightFormat};
use rustymetal::ple_store::{PreadFile, RandomAccessBlob};
use rustymetal::{Array, Device, GgufFormat};
use std::collections::BTreeMap;
use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

pub(in super::super) fn single_component_decode_store(
    spec: ComponentSpec,
    blob: Arc<dyn RandomAccessBlob>,
    num_experts: usize,
    top_k: usize,
    pool_slots: usize,
    device: Device,
) -> Arc<MoeOffloadStore> {
    let layer = make_layer_desc(
        0,
        MoeTopologyKind::UpDownOnly,
        num_experts,
        top_k,
        vec![(ComponentRole::Down, spec, blob, 0, 0)],
    );
    let key = spec.pool_key();
    let slot_bytes = spec.arena_total_expert_bytes().unwrap() as u64;
    let plan = PartitionedMoePlan {
        resident_layers: Default::default(),
        resident_bytes: 0,
        offloaded_layers: vec![0],
        component_pools: BTreeMap::from([(
            key,
            ComponentPoolAllocation {
                key,
                pool_slots,
                slot_bytes,
                max_top_k: top_k,
            },
        )]),
        max_layer_arena_bytes: 0,
        prefill_mode: PrefillStagingMode::OptATwoGpuBanks { bank_bytes: 0 },
        total_pool_bytes: slot_bytes * pool_slots as u64,
    };
    MoeOffloadStore::new(OffloadRung::HybridMoePool, vec![layer], &plan, device).unwrap()
}

pub(super) fn check_short_pread_and_retry() {
    for (gfmt, bytes) in [(GgufFormat::Q2K, 252), (GgufFormat::Q3K, 330)] {
        let fmt = OffloadWeightFormat::Gguf(gfmt);
        let spec = ComponentSpec::from_format("w", fmt, 3, 256).unwrap();
        assert_eq!(
            (spec.raw_expert_bytes, spec.arena_qs_expert_bytes),
            (bytes, bytes)
        );
        let raw: Vec<_> = [0x11, 0x35, 0x59, 0x7d]
            .into_iter()
            .flat_map(|seed| fill_pattern(bytes, seed))
            .collect();
        let mut truncated = raw[..3 * bytes].to_vec();
        truncated.extend(fill_pattern(bytes - 1, 0xa1));
        let file = TmpFile::write(gfmt.name(), &truncated);
        let blob: Arc<dyn RandomAccessBlob> = Arc::new(PreadFile::open(&file.0, 0, 0).unwrap());
        let layer = make_layer_desc(
            0,
            MoeTopologyKind::UpDownOnly,
            4,
            1,
            vec![(ComponentRole::Down, spec, Arc::clone(&blob), 0, 0)],
        );
        let store = single_component_decode_store(spec, blob, 4, 1, 3, Device::Cpu);
        let component = &layer.components[0];
        let mut direct_slots = raw[..3 * bytes].to_vec();
        let mut scratch = Vec::new();
        let check_neighbors = |slots: &[u8]| {
            assert_eq!(slots[..bytes], raw[..bytes], "{gfmt:?}: left sentinel");
            assert_eq!(
                slots[2 * bytes..],
                raw[2 * bytes..3 * bytes],
                "{gfmt:?}: right sentinel"
            );
        };

        let err = load_expert_into_slices(
            0,
            3,
            0,
            component,
            &mut scratch,
            &mut direct_slots[bytes..2 * bytes],
            &mut [],
        )
        .unwrap_err();
        assert!(
            matches!(err, MoeStoreError::ShortPread { offset, expected, got, .. }
                if offset == (3 * bytes) as u64 && expected == bytes && got == (bytes - 1) as u64),
            "{gfmt:?}: expected a one-byte short read, got {err:?}"
        );
        assert!(
            scratch.is_empty(),
            "{gfmt:?}: failed pread used repack scratch"
        );
        check_neighbors(&direct_slots);

        let words_per_slot = bytes / gfmt.qs_dtype().size();
        let check_pool =
            |route: &[u32], expected_slots: [Option<usize>; 3]| {
                let idx = Array::from_indices(route, &[route.len(), 1], Device::Cpu).unwrap();
                store.eval_layer(0, &idx, &[], |views, _, _, _| {
                let bits = views[0].arrays()[0].to_bits()?;
                for (slot, expert) in expected_slots.into_iter().enumerate() {
                    if let Some(expert) = expert {
                        let raw_slot = &raw[expert * bytes..(expert + 1) * bytes];
                        let expected: Vec<_> = match gfmt {
                            GgufFormat::Q2K => raw_slot.as_chunks::<4>().0.iter()
                                .map(|&word| u32::from_le_bytes(word)).collect(),
                            GgufFormat::Q3K => raw_slot.as_chunks::<2>().0.iter()
                                .map(|&word| u32::from(u16::from_le_bytes(word))).collect(),
                            _ => unreachable!(),
                        };
                        let start = slot * words_per_slot;
                        assert_eq!(
                            &bits[start..start + words_per_slot], expected.as_slice(),
                            "{gfmt:?}: slot {slot} must retain the bytes for expert {expert}"
                        );
                    }
                }
                Ok(idx.clone())
            })
            .unwrap();
            };
        check_pool(&[0, 1, 2], [Some(0), Some(1), Some(2)]);

        let retry_idx = Array::from_indices(&[0, 3, 2], &[3, 1], Device::Cpu).unwrap();
        let err = store
            .eval_layer(0, &retry_idx, &[], |_, _, _, _| {
                panic!("{gfmt:?}: incomplete expert reached dispatch");
            })
            .unwrap_err();
        let diagnostic = format!(
            "moe_store: short pread at offset {}: expected {bytes} B, got {} B",
            3 * bytes,
            bytes - 1
        );
        assert!(
            matches!(&err, rustymetal::Error::Io(msg) if msg.starts_with(&diagnostic)),
            "{gfmt:?}: expected public I/O failure for the short read, got {err:?}"
        );
        let key = |expert| ExpertKey { layer: 0, expert };
        let snapshot = store.directory_snapshot();
        let pool = &snapshot[&spec.pool_key()];
        assert_eq!(
            pool.index,
            BTreeMap::from([(key(0), 0), (key(2), 2)]),
            "{gfmt:?}"
        );
        assert_eq!(pool.slots[1].0, None, "{gfmt:?}: failed slot must be free");
        check_pool(&[0, 2], [Some(0), None, Some(2)]);

        // Replace the short payload with distinct bytes so a retry that preserves the
        // partially read prefix cannot pass. Keep both readers on the same open file.
        let mut writer = std::fs::OpenOptions::new()
            .write(true)
            .open(&file.0)
            .unwrap();
        writer.seek(SeekFrom::Start((3 * bytes) as u64)).unwrap();
        writer.write_all(&raw[3 * bytes..]).unwrap();
        drop(writer);
        load_expert_into_slices(
            0,
            3,
            0,
            component,
            &mut scratch,
            &mut direct_slots[bytes..2 * bytes],
            &mut [],
        )
        .unwrap();
        assert!(scratch.is_empty(), "{gfmt:?}: retry used repack scratch");
        assert_eq!(
            direct_slots[bytes..2 * bytes],
            raw[3 * bytes..],
            "{gfmt:?}: replaced slot"
        );
        check_neighbors(&direct_slots);
        check_pool(&[0, 3, 2], [Some(0), Some(3), Some(2)]);
        assert_eq!(
            store.directory_snapshot()[&spec.pool_key()].index[&key(3)],
            1,
            "{gfmt:?}"
        );
    }
}

#[test]
fn gguf_offload_preads_verbatim_into_the_qs_arena() {
    for (gfmt, cols, bytes) in [(GgufFormat::Q1_0, 128, 54), (GgufFormat::Q2K, 256, 252), (GgufFormat::Q3K, 256, 330)] {
        let fmt = OffloadWeightFormat::Gguf(gfmt);
        let spec = ComponentSpec::from_format("w", fmt, 3, cols).unwrap();
        assert!(fmt.is_verbatim_single_plane(), "{gfmt:?}");
        assert_eq!((spec.raw_expert_bytes, spec.arena_qs_expert_bytes, spec.arena_meta_expert_bytes), (bytes, bytes, 0));
        let raw = fill_pattern(3 * bytes, 0x61);
        let file = TmpFile::write(gfmt.name(), &raw);
        let blob = Arc::new(PreadFile::open(&file.0, 0, 0).unwrap());
        let layer = make_layer_desc(0, MoeTopologyKind::SplitGateUpDown, 3, 1, vec![
            (ComponentRole::Down, spec, blob, 0, 0),
        ]);
        let mut qs = vec![0; bytes];
        let mut scratch = Vec::new();
        load_expert_into_slices(0, 1, 0, &layer.components[0], &mut scratch, &mut qs, &mut []).unwrap();
        assert_eq!(qs, raw[bytes..2 * bytes], "{gfmt:?}");
        assert!(scratch.is_empty(), "{gfmt:?} must pread straight into the arena");
    }
    for arch in [MoeArchKind::Gemma4, MoeArchKind::DeepSeek2] {
        assert!(use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q2K), 1, 256));
        assert!(use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q3K), 2, 256));
        assert!(!use_fused_gate_up_arena(arch, OffloadWeightFormat::Gguf(GgufFormat::Q3K), 1, 256));
    }
}
