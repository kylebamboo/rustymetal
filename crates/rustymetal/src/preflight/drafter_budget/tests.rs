#![allow(clippy::unwrap_used, clippy::expect_used)]

use super::*;
use crate::preflight::autotune::{ModelByteInventory, RegionWeightBytes};

fn inv_with(base: u64, mtp: u64, has_mtp: bool, sidecar: u64) -> ModelByteInventory {
    ModelByteInventory {
        resident_weight_bytes: base.saturating_add(mtp),
        has_mtp,
        mtp_region: (mtp > 0).then_some(RegionWeightBytes {
            cycles: 3,
            dense_bytes: mtp,
            routed_expert_pool_bytes: 0,
            n_experts: 8,
            top_k: 2,
        }),
        draft_head_region: (sidecar > 0).then_some(RegionWeightBytes {
            cycles: 1,
            dense_bytes: sidecar,
            ..Default::default()
        }),
        ..ModelByteInventory::default()
    }
}

#[test]
fn preflight_check_header_safety_vram_squeeze_boundaries() {
    // Exact boundary matrix: base=100, inline=8, non_weight=20 -> base+non_weight=120, total=128.
    let inv = inv_with(100, 8, true, 500);
    assert_eq!(inv.mtp_weight_bytes(), 8, "sidecar and cycles must not inflate mtp_weight_bytes");

    // safe == 120: base + non_weight == safe < total -> FIRES.
    let hit = check_vram_squeeze(&inv, 20, 120, 0).expect("must fire at base+nw == safe < total");
    assert_eq!(hit.mtp_weight_bytes, 8);
    assert_eq!(hit.save_bytes, 8);
    assert_eq!(hit.safe_bytes, 120);

    // safe == 119: base + non_weight > safe -> SILENT (base alone overflows).
    assert_eq!(check_vram_squeeze(&inv, 20, 119, 0), None);

    // safe == 128: total == safe -> SILENT (fits at equality).
    assert_eq!(check_vram_squeeze(&inv, 20, 128, 0), None);

    // safe == 127: 1 byte over safe -> FIRES.
    assert!(check_vram_squeeze(&inv, 20, 127, 0).is_some());

    // Aux-only overflow with nonzero inline weight: safe == 128, aux == 1 -> FIRES.
    let aux_hit = check_vram_squeeze(&inv, 20, 128, 1).expect("aux=1 pushes total above safe=128");
    assert_eq!(aux_hit.save_bytes, 9);

    // has_mtp = false, absent mtp_region, zero-byte mtp_region -> all SILENT.
    assert_eq!(check_vram_squeeze(&inv_with(100, 8, false, 0), 20, 120, 0), None);
    assert_eq!(check_vram_squeeze(&inv_with(100, 0, true, 500), 20, 120, 64), None);
    let mut zero_region = inv_with(100, 0, true, 0);
    zero_region.mtp_region = Some(RegionWeightBytes::default());
    assert_eq!(check_vram_squeeze(&zero_region, 20, 120, 64), None);

    // u64::MAX arithmetic boundaries (zero wrap, zero panic).
    let max_fit = inv_with(u64::MAX - 200, 100, true, 0);
    assert_eq!(check_vram_squeeze(&max_fit, 100, u64::MAX, 0), None, "exact u64::MAX equality fits");
    let max_aux = check_vram_squeeze(&max_fit, 100, u64::MAX, 1).expect("u64::MAX + 1 aux overflows");
    assert_eq!(max_aux.save_bytes, 101);

    let max_base_overflow = inv_with(u64::MAX - 50, 50, true, 0);
    assert_eq!(
        check_vram_squeeze(&max_base_overflow, 51, u64::MAX, 0),
        None,
        "base + non_weight > u64::MAX must stay silent"
    );

    let max_mtp_overflow = inv_with(u64::MAX - 10, 10, true, 0);
    let over = check_vram_squeeze(&max_mtp_overflow, 10, u64::MAX, u64::MAX)
        .expect("mathematical sum > u64::MAX with fitting base must fire");
    assert_eq!(over.save_bytes, u64::MAX, "synthetic savings overflow clamps to u64::MAX");

    // Sub-MiB weight + aux crossing 1 MiB together catches separate MiB rounding.
    let sub_mib = inv_with(10 << 20, 700_000, true, 0);
    let adv = check_vram_squeeze(&sub_mib, 1 << 20, 11 << 20, 400_000)
        .expect("700_000 + 400_000 > 0 headroom");
    assert_eq!(adv.mtp_mib, 0);
    assert_eq!(adv.safe_mib, 11);
    assert_eq!(adv.save_bytes, 1_100_000);
    assert_eq!(adv.save_mib, 1, "divide once after summing weight + aux");

    // Verbatim message rendering for sparse (<dfly2-path>) vs non-sparse (<dflash2-path>).
    let big = inv_with(12 << 30, 512 << 20, true, 0);
    let adv2 = check_vram_squeeze(&big, 1 << 30, 13 << 30, 64 << 20).unwrap();
    assert_eq!(
        adv2.format_message(DrafterTargetKind::from_arch(Some("deepseek41"), true)),
        "E_DRAFTER_VRAM_SQUEEZE: inline MTP (512 MiB) > safe VRAM (13312 MiB); use --no-mtp (-576 MiB) or --no-mtp --draft-head <dfly2-path>"
    );
    assert_eq!(
        adv2.format_message(DrafterTargetKind::from_arch(Some("glm5next"), false)),
        "E_DRAFTER_VRAM_SQUEEZE: inline MTP (512 MiB) > safe VRAM (13312 MiB); use --no-mtp (-576 MiB) or --no-mtp --draft-head <dfly2-path>"
    );
    assert_eq!(
        adv2.format_message(DrafterTargetKind::from_arch(Some("qwen3"), false)),
        "E_DRAFTER_VRAM_SQUEEZE: inline MTP (512 MiB) > safe VRAM (13312 MiB); use --no-mtp (-576 MiB) or --no-mtp --draft-head <dflash2-path>"
    );
}
