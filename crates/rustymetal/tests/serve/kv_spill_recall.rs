//! Verification tests for multi-head scale-free Lagrangian dual LRU recall,
//! packed deferred ranking, step-barrier retention, and fail-closed GPU route validation
//! (`docs/fp-contract/kvcache.md`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use reference::ops::{add, mul, sub};
use reference::rng::Rng;
use rustymetal::Error;
use rustymetal::kvcache::lru_dual::{
    DEFAULT_BETA, DEFAULT_COLD_ADMISSION_CAP, DEFAULT_ETA, DEFAULT_KAPPA, DEFAULT_PI_INIT,
    DELTA_PI_MAX, DualLruConfig, LayerDualLru, PI_MAX, PagePinTable, max_safe_lambda, scale_free_z,
};

#[test]
fn kv_spill_multihead_5sigma_needle_recall_and_no_pi_lockout() {
    assert_eq!(PI_MAX.to_bits(), 3.5f32.to_bits());
    assert_eq!(DELTA_PI_MAX.to_bits(), 2.0f32.to_bits());

    let (n_pages, c_gpu, top_k, kappa) = (239usize, 60usize, 32usize, DEFAULT_KAPPA);
    let page_ids: Vec<u32> = (0..n_pages as u32).collect();

    for dim in [64usize, 80, 128, 256, 512] {
        let safe_lam = max_safe_lambda(dim);
        let lam_max = add(DEFAULT_BETA, PI_MAX);
        assert!(
            lam_max < safe_lam,
            "d={dim}: lambda_max {lam_max} must stay strictly below max_safe_lambda {safe_lam}"
        );

        for hkv in [1usize, 4, 8] {
            let cfg = DualLruConfig {
                gpu_pages: c_gpu,
                kappa,
                beta: DEFAULT_BETA,
                eta: DEFAULT_ETA,
                pi_max: PI_MAX,
                deterministic: true,
            };
            let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
            for &pid in &page_ids[..c_gpu] {
                lru.insert_resident(pid);
            }

            // Start directly at pi == PI_MAX (worst-case penalty): +5 sigma and 0-Hamming cold
            // needles must STILL pass through immediately on step 0 with 100% recall.
            lru.set_pi(PI_MAX);
            assert_eq!(lru.pi().to_bits(), PI_MAX.to_bits());

            let mut rng = Rng::new(5050 + (dim * 17 + hkv) as u64);
            let d_half = (dim / 2) as i32;
            let (mut hits, mut total) = (0usize, 0usize);
            for step in 0..32usize {
                let needle_blk = c_gpu + ((step * 13 + 7) % (n_pages - c_gpu));
                let needle_head = step % hkv;
                let z_per_head: Vec<Vec<f32>> = (0..hkv)
                    .map(|h| {
                        (0..n_pages)
                            .map(|b| {
                                if h == needle_head && b == needle_blk {
                                    // Alternate between exact +5.0 sigma above resident median and 0-Hamming.
                                    let dist = if step % 2 == 0 {
                                        0u32
                                    } else {
                                        let target = ((dim as f32) - 5.25 * (dim as f32).sqrt()) * 0.5;
                                        target.max(0.0) as u32
                                    };
                                    scale_free_z(dim, dist)
                                } else {
                                    // Typical background resident/cold blocks around z in [-0.5, +0.5].
                                    let jitter = (rng.next_u64() % 3) as i32 - 1;
                                    let dist = (d_half + jitter).clamp(0, dim as i32) as u32;
                                    scale_free_z(dim, dist)
                                }
                            })
                            .collect()
                    })
                    .collect();
                let z_refs: Vec<&[f32]> = z_per_head.iter().map(Vec::as_slice).collect();
                let dec = lru.select_step_multihead(&page_ids, &z_refs, top_k).unwrap();
                assert_eq!(dec.selected.len(), dec.selected_votes.len());
                assert!(dec.cold_faults.len() <= c_gpu);
                assert!(dec.deferred_prefetch.len() <= kappa.min(c_gpu).saturating_sub(dec.cold_faults.len()));
                total += 1;
                if dec.selected.contains(&(needle_blk as u32)) {
                    hits += 1;
                }
                let mut committed = dec.cold_faults.clone();
                committed.extend_from_slice(&dec.deferred_prefetch);
                lru.commit_step_barrier(&page_ids, &dec, &committed);
            }
            assert_eq!(hits, total, "d={dim}, hkv={hkv}: +5 sigma recall {hits}/{total} < 100%");
        }
    }

    // The cap bounds price feedback while the uncapped union remains observable.
    let lru_clamp = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 4, kappa: 2, beta: DEFAULT_BETA, eta: DEFAULT_ETA, pi_max: PI_MAX, deterministic: true },
        PagePinTable::default(),
    ).try_with_pi_init(0.0).unwrap();
    let small_pages: Vec<u32> = (0..32).collect();
    // 16 distinct cold blocks selected across 4 heads -> M_union = 16, cold_faults capped to gpu_pages = 4.
    let sel_gpu: Vec<u32> = (0..16).collect();
    let def_gpu = vec![u32::MAX; 8];
    let dec = lru_clamp.decision_from_gpu(&small_pages, 4, &sel_gpu, &def_gpu).unwrap();
    assert_eq!(dec.misses, 16, "misses must record uncapped physical union M_union");
    assert_eq!(dec.cold_faults.len(), 4, "admitted cold_faults must cap to gpu_pages");
    assert!(dec.deferred_prefetch.is_empty(), "no deferred budget remains when cold_faults == gpu_pages");
    let expected_raw = mul(DEFAULT_ETA, sub(4.0, 2.0));
    let cap = mul(DEFAULT_ETA, 2.0).max(DELTA_PI_MAX);
    let expected_pi = add(0.0, expected_raw.clamp(-cap, cap)).clamp(0.0, PI_MAX);
    assert_eq!(dec.lambda_used.to_bits(), 0x3e19_999a);
    assert_eq!(dec.next_pi.to_bits(), expected_pi.to_bits());
    assert_eq!(dec.next_pi.to_bits(), 0x3f00_0000);

    // Verify negative clamp symmetry with large eta/kappa (cap = max(eta * kappa, DELTA_PI_MAX)).
    let mut lru_decay = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 4, kappa: 2, beta: DEFAULT_BETA, eta: 2.0, pi_max: PI_MAX, deterministic: true },
        PagePinTable::default(),
    );
    for &p in &small_pages[..4] {
        lru_decay.insert_resident(p);
    }
    lru_decay.set_pi(PI_MAX);
    let dec_zero = lru_decay.decision_from_gpu(&small_pages, 1, &[0, 1], &[u32::MAX; 2]).unwrap();
    assert_eq!(dec_zero.misses, 0);
    // raw_delta = 2.0 * (0 - 2) = -4.0; cap = max(2.0 * 2.0, 2.0) = 4.0 -> clamp(-4.0, -4.0, 4.0) = -4.0 -> 0.0.
    assert_eq!(dec_zero.next_pi.to_bits(), 0.0f32.to_bits());
}

#[test]
fn kv_spill_barrier_never_instantly_evicts_deferred_or_cold_needle() {
    // 1. Live canary shape: H_kv = 8, top_k = 32, C_gpu = 60, kappa = 2, N = 239.
    // All 60 resident pages are selected across 8 heads (|R_t ∩ B_t| == C_gpu = 60),
    // and two high-agree cold needles (d35 = block 80, d65 = block 155) arrive as packed deferred prefetches.
    let (hkv, top_k, c_gpu, kappa, n_pages) = (8usize, 32usize, 60usize, 2usize, 239usize);
    let page_ids: Vec<u32> = (0..n_pages as u32).collect();
    let cfg = DualLruConfig {
        gpu_pages: c_gpu,
        kappa,
        beta: DEFAULT_BETA,
        eta: DEFAULT_ETA,
        pi_max: PI_MAX,
        deterministic: true,
    };
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    // Insert resident pages in non-monotonic logical order so low-ID block 10 is NEWER (higher prior_lru_pos)
    // than high-ID block 200 (older, prior_lru_pos = 0).
    let mut res_init: Vec<u32> = Vec::with_capacity(c_gpu);
    res_init.push(200); // oldest LRU (pos 0)
    res_init.push(201); // second oldest LRU (pos 1)
    for b in 20..76u32 {
        res_init.push(b);
    }
    res_init.push(10); // low logical ID d10, newer LRU (pos 58)
    res_init.push(11); // low logical ID d11, newest LRU (pos 59)
    assert_eq!(res_init.len(), c_gpu);
    for &pid in &res_init {
        lru.insert_resident(pid);
    }

    // Build [H_kv, top_k] selected covering ALL 60 resident pages.
    // Give blocks 200 & 201 only 1 vote each (and oldest prior_lru_pos), and give block 10 1 vote
    // (same votes as 200/201, but much higher prior_lru_pos -> must NOT suffer low-ID bias!).
    let mut selected_logical = Vec::with_capacity(hkv * top_k);
    for h in 0..hkv {
        let mut head_sel = Vec::with_capacity(top_k);
        if h == 0 {
            head_sel.push(200);
            head_sel.push(201);
            head_sel.push(10);
            head_sel.push(11);
        }
        let mut cursor = (h * 7) % 56;
        while head_sel.len() < top_k {
            let b = res_init[2 + cursor];
            if !head_sel.contains(&b) {
                head_sel.push(b);
            }
            cursor = (cursor + 1) % 56;
        }
        selected_logical.extend_from_slice(&head_sel);
    }

    // Packed deferred candidates across 8 heads:
    // - low logical ID filler blocks 0, 1 with low agree=20 across many heads
    // - d35 needle (block 80) with agree=110 on 1 head
    // - d65 needle (block 155) with agree=125 on 1 head
    let pack = |agree: u32, logical: u32| (agree << 16) | (logical & 0xffff);
    let mut deferred_packed = vec![u32::MAX; hkv * kappa];
    for h in 0..hkv {
        deferred_packed[h * kappa] = pack(20, 0);
        deferred_packed[h * kappa + 1] = pack(20, 1);
    }
    deferred_packed[2 * kappa] = pack(110, 80); // rank 2 (d35)
    deferred_packed[5 * kappa] = pack(125, 155); // rank 1 (d65)

    let dec = lru.decision_from_gpu(&page_ids, hkv, &selected_logical, &deferred_packed).unwrap();
    assert_eq!(dec.selected.len(), c_gpu);
    assert!(dec.cold_faults.is_empty());
    assert_eq!(
        dec.deferred_prefetch,
        vec![155, 80],
        "deferred_prefetch must rank descending by (max_agree, votes, logical)"
    );

    let evicted = lru.commit_step_barrier(&page_ids, &dec, &dec.deferred_prefetch);
    assert_eq!(evicted, vec![200, 201], "oldest low-vote resident pages must be evicted, not d10 or deferred needles");
    assert!(lru.is_resident(10), "newer low-ID block d10 must not suffer ascending-ID eviction bias");
    assert!(lru.is_resident(80), "rank-2 deferred needle d35 must survive barrier");
    assert!(lru.is_resident(155), "rank-1 deferred needle d65 must survive barrier");
    assert_eq!(lru.resident_pages()[c_gpu - 2..], [80, 155], "rank-1 deferred must sit at MRU tail");

    // 2. Tight capacity case: gpu_pages = 2, kappa = 2 with 1 cold needle + 1 deferred candidate.
    let mut lru_tight = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 2, kappa: 2, deterministic: true, ..DualLruConfig::default() },
        PagePinTable::default(),
    );
    let tight_pages = [100u32, 101, 102, 103, 104];
    lru_tight.insert_resident(100);
    lru_tight.insert_resident(101);
    // Head 0 selects resident 0 (page 100) + cold needle 2 (page 102); head 1 selects resident 1 + cold needle 2.
    let dec_tight = lru_tight
        .decision_from_gpu(&tight_pages, 2, &[0, 2, 1, 2], &[pack(90, 3), pack(80, 4), u32::MAX, u32::MAX])
        .unwrap();
    assert_eq!(dec_tight.cold_faults, vec![102]);
    assert_eq!(dec_tight.deferred_prefetch, vec![103], "one deferred read fits after one cold fault");
    let ev_tight = lru_tight.commit_step_barrier(&tight_pages, &dec_tight, &[102, 103]);
    assert_eq!(ev_tight, vec![100, 101]);
    assert_eq!(lru_tight.resident_pages(), &[102, 103], "both cold needle and rank-1 deferred must survive");

    // 3. Cold faults == gpu_pages: cold_faults capped to 2, deferred empty, both cold faults survive
    // ordered ascending by (sel_votes, logical).
    let mut lru_full_cold = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 2, kappa: 2, deterministic: true, ..DualLruConfig::default() },
        PagePinTable::default(),
    );
    lru_full_cold.insert_resident(100);
    lru_full_cold.insert_resident(101);
    // 3 cold blocks: logical 2 (2 votes), logical 3 (1 vote), logical 4 (1 vote) -> top 2 are (2 votes, 2) and (1 vote, 4).
    let dec_fc = lru_full_cold
        .decision_from_gpu(&tight_pages, 2, &[2, 3, 2, 4], &[pack(120, 3), u32::MAX, u32::MAX, u32::MAX])
        .unwrap();
    assert_eq!(dec_fc.misses, 3, "uncapped M_union must remain 3");
    assert_eq!(dec_fc.cold_faults, vec![102, 104], "ranked by Reverse((head_votes, logical)) capped to gpu_pages=2");
    assert!(dec_fc.deferred_prefetch.is_empty());
    let ev_fc = lru_full_cold.commit_step_barrier(&tight_pages, &dec_fc, &[102, 104]);
    assert_eq!(ev_fc, vec![100, 101]);
    assert_eq!(lru_full_cold.resident_pages(), &[104, 102], "higher-vote cold fault 102 sits at MRU");

    // 4. Non-deterministic mode: remaining committed_prefetch sits last at MRU tail, no ghost residency.
    let mut lru_nd = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 2, kappa: 2, deterministic: false, ..DualLruConfig::default() },
        PagePinTable::default(),
    );
    lru_nd.insert_resident(100);
    lru_nd.insert_resident(101);
    let dec_nd = lru_nd
        .decision_from_gpu(&tight_pages, 1, &[0, 2], &[pack(95, 3), u32::MAX])
        .unwrap();
    let ev_nd = lru_nd.commit_step_barrier(&tight_pages, &dec_nd, &[103, 102]);
    assert_eq!(ev_nd, vec![101, 100]);
    assert_eq!(lru_nd.resident_pages(), &[102, 103]);
}

#[test]
fn kv_spill_decision_from_gpu_fail_closed_validation() {
    let mut lru = LayerDualLru::new(
        0,
        DualLruConfig { gpu_pages: 4, kappa: 2, ..DualLruConfig::default() },
        PagePinTable::default(),
    );
    let pages = [10u32, 11, 12, 13, 14];

    // 1. hkv == 0
    let err = lru.decision_from_gpu(&pages, 0, &[0], &[1]).unwrap_err();
    assert!(matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: hkv must be >= 1"), "{err}");

    // 2. selected_logical length not a multiple of hkv
    let err = lru.decision_from_gpu(&pages, 4, &[0, 1, 2, 3, 4], &[1, 2, 3, 4]).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: selected_logical length must be a multiple of hkv"),
        "{err}"
    );

    // 3. deferred_packed length not a multiple of hkv
    let err = lru.decision_from_gpu(&pages, 4, &[0, 1, 2, 3], &[1, 2, 3]).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: deferred_packed length must be a multiple of hkv"),
        "{err}"
    );

    // 4. blocks exceed 16-bit logical ID packing limit (65536) — both decision_from_gpu and select_step_multihead
    let huge_pages: Vec<u32> = (0..65537u32).collect();
    let err = lru.decision_from_gpu(&huge_pages, 1, &[0], &[1]).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: blocks exceed 16-bit logical ID packing limit (65536)"),
        "{err}"
    );
    let huge_z = vec![0.0f32; 65537];
    let err = lru.select_step_multihead(&huge_pages, &[&huge_z], 1).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: blocks exceed 16-bit logical ID packing limit (65536)"),
        "{err}"
    );

    // 5. z_scores_per_head empty (plus length mismatch check)
    let err = lru.select_step_multihead(&pages, &[], 2).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: z_scores_per_head must be non-empty"),
        "{err}"
    );
    let err = lru.select_step_multihead(&pages, &[&[0.0, 1.0]], 2).unwrap_err();
    assert!(
        matches!(err, Error::InvalidArgument(ref m) if m == "dual LRU: page_ids and z_scores length mismatch"),
        "{err}"
    );

    // Sentinel (0xffffffffu), bit-31 set (0x8000_0001u, 0x8020_0002u), and OOB logical IDs are ignored deterministically.
    let pack = |agree: u32, logical: u32| (agree << 16) | (logical & 0xffff);
    let selected = [0, 999, 0, u32::MAX];
    let deferred = [
        u32::MAX,
        0x8000_0001,
        pack(99, 200), // OOB logical 200 >= 5
        pack(40, 2),   // page 12, agree=40, votes=1
        0x80ff_0003,   // bit 31 set -> ignored
        pack(40, 3),   // page 13, agree=40, votes=1
        pack(40, 2),   // page 12 gets a second vote and outranks page 13
        pack(80, 4),   // page 14 wins rank 1 by max_agree
    ];
    let dec = lru.decision_from_gpu(&pages, 2, &selected, &deferred).unwrap();
    assert_eq!(dec.selected, vec![0]);
    assert_eq!(dec.selected_votes, vec![2]);
    assert_eq!(dec.cold_faults, vec![10]);
    assert_eq!(dec.deferred_prefetch, vec![14]);
    let all_cold = lru.decision_from_gpu(&pages, 2, &[0, 1, 0, 1], &deferred).unwrap();
    assert_eq!(all_cold.cold_faults.len(), 2);
    assert!(all_cold.deferred_prefetch.is_empty());
    lru.insert_resident(10);
    let all_resident = lru.decision_from_gpu(&pages, 2, &selected, &deferred).unwrap();
    assert!(all_resident.cold_faults.is_empty());
    assert_eq!(all_resident.deferred_prefetch, vec![14, 12]);

    // Empty page_ids or empty selected_logical returns empty DualStepDecision with unchanged pi.
    let mut lru_pi = lru.clone();
    lru_pi.set_pi(1.75);
    let empty_a = lru_pi.decision_from_gpu(&[], 2, &[], &[]).unwrap();
    assert!(empty_a.selected.is_empty() && empty_a.deferred_prefetch.is_empty());
    assert_eq!(empty_a.next_pi.to_bits(), 1.75f32.to_bits());
    let empty_b = lru_pi.decision_from_gpu(&pages, 2, &[], &[u32::MAX; 4]).unwrap();
    assert!(empty_b.selected.is_empty() && empty_b.deferred_prefetch.is_empty());
    assert_eq!(empty_b.next_pi.to_bits(), 1.75f32.to_bits());
}

/// Sample isotropic Hamming distances for four query heads per KV head.
fn isotropic_scores(rng: &mut Rng, dim: usize, pages: usize) -> Vec<f32> {
    (0..pages)
        .map(|_| {
            let best = (0..4)
                .map(|_| {
                    (0..dim.div_ceil(64))
                        .map(|word| {
                            let bits = (dim - word * 64).min(64);
                            (rng.next_u64() >> (64 - bits)).count_ones()
                        })
                        .sum()
                })
                .min()
                .unwrap_or(dim as u32);
            scale_free_z(dim, best)
        })
        .collect()
}

#[test]
fn kv_spill_zero_price_capped_step1_preserves_attention_needles() -> rustymetal::Result<()> {
    let (pages, capacity, top_k) = (239, 60, 32);
    let page_ids: Vec<u32> = (0..pages as u32).collect();
    let cfg = DualLruConfig {
        gpu_pages: capacity,
        ..DualLruConfig::default()
    };
    let mut cold = LayerDualLru::new(0, cfg, PagePinTable::default());
    for &pid in &page_ids[..capacity] {
        cold.insert_resident(pid);
    }
    let warm = cold.clone().try_with_pi_init(1.75)?;
    let slice3 = cold.clone().try_with_pi_init(2.0)?;
    let mut needles = 0;
    for dim in [64, 80, 128, 256, 512] {
        for hkv in [1, 4, 8] {
            let mut rng = Rng::new(5050 + (dim * 17 + hkv) as u64);
            let mut scores: Vec<_> = (0..hkv)
                .map(|_| isotropic_scores(&mut rng, dim, pages))
                .collect();
            let refs: Vec<_> = scores.iter().map(Vec::as_slice).collect();
            let warm_step = warm.select_step_multihead(&page_ids, &refs, top_k)?;
            assert_eq!(warm_step.lambda_used.to_bits(), 0x3ff3_3333);
            let max_faults = if dim == 128 && hkv == 8 { 11 } else { 14 };
            assert!(
                warm_step.misses <= max_faults,
                "d={dim}, hkv={hkv}: warm misses {}",
                warm_step.misses
            );
            let slice3_step = slice3.select_step_multihead(&page_ids, &refs, top_k)?;
            assert!(
                slice3_step.misses <= 10,
                "d={dim}, hkv={hkv}: Slice 3 control misses {}",
                slice3_step.misses
            );
            let cold_step = cold.select_step_multihead(&page_ids, &refs, top_k)?;
            assert_eq!(cold_step.lambda_used.to_bits(), 0x3e19_999a);
            assert_eq!(cold_step.cold_faults.len(), (cold_step.misses as usize).min(5));
            if hkv == 8 {
                assert!(
                    cold_step.misses > 50,
                    "d={dim}: cold-start misses {}",
                    cold_step.misses
                );
            }
            for head in 0..hkv {
                let needle = capacity + head;
                let original = scores[head][needle];
                for sigma in [3.5, 5.0] {
                    scores[head][needle] = sigma;
                    let refs: Vec<_> = scores.iter().map(Vec::as_slice).collect();
                    let decision = cold.select_step_multihead(&page_ids, &refs, top_k)?;
                    assert!(
                        decision.selected.contains(&(needle as u32)),
                        "d={dim}, hkv={hkv}, head={head}: missed +{sigma} sigma needle"
                    );
                    needles += 1;
                }
                scores[head][needle] = original;
            }
        }
    }
    assert_eq!(needles, 130);
    Ok(())
}

#[test]
fn kv_spill_warm_start_admits_near_cutoff_cold_page() -> rustymetal::Result<()> {
    let cfg = DualLruConfig {
        gpu_pages: 5,
        kappa: 2,
        ..DualLruConfig::default()
    };
    let pages = [0, 1, 2, 3, 4, 5];
    let scores = [0.0, 0.0, 2.0, 3.0, 4.0, 1.0];
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    lru.insert_resident(0);
    lru.insert_resident(1);

    // Packed GPU candidates use d=64: z=2 and z=1 correspond to agree=41 and 37.
    let old_packed = [(41 << 16) | 2, (37 << 16) | 5];
    let new_packed = [(37 << 16) | 5, u32::MAX];
    for (route, selected, packed, faults) in [
        (
            lru.clone().try_with_pi_init(2.0)?,
            [0, 1, 3, 4],
            old_packed,
            &[4, 3][..],
        ),
        (
            lru.clone().try_with_pi_init(1.75)?,
            [1, 2, 3, 4],
            new_packed,
            &[4, 3, 2][..],
        ),
        (lru, [2, 3, 4, 5], [u32::MAX; 2], &[5, 4, 3, 2][..]),
    ] {
        let cpu = route.select_step(&pages, &scores, 4)?;
        let gpu = route.decision_from_gpu(&pages, 1, &selected, &packed)?;
        assert_eq!(cpu.selected, selected);
        assert_eq!(cpu.cold_faults, faults);
        assert_eq!(cpu.misses as usize, faults.len());
        assert!(cpu.deferred_prefetch.is_empty());
        assert_eq!(cpu, gpu);
        assert_eq!(cpu.lambda_used.to_bits(), gpu.lambda_used.to_bits());
        assert_eq!(cpu.next_pi.to_bits(), gpu.next_pi.to_bits());
    }

    // With one deferred slot available at the old price, page 2 is eligible.
    let mut old = LayerDualLru::new(0, DualLruConfig { kappa: 3, ..cfg }, PagePinTable::default())
        .try_with_pi_init(2.0)?;
    old.insert_resident(0);
    old.insert_resident(1);
    let cpu = old.select_step(&pages, &scores, 4)?;
    let gpu = old.decision_from_gpu(&pages, 1, &[0, 1, 3, 4], &old_packed)?;
    assert_eq!(cpu.deferred_prefetch, [2]);
    assert_eq!(gpu.deferred_prefetch, cpu.deferred_prefetch);
    Ok(())
}

#[test]
fn kv_spill_deferred_budget_caps_total_page_ins_without_pi_ratchet() -> rustymetal::Result<()> {
    let cfg = DualLruConfig {
        gpu_pages: 4,
        ..DualLruConfig::default()
    };
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    lru.set_pi(1.75);
    let pages = [0, 1, 2, 3, 4, 5, 6, 7];
    for &pid in &pages[..3] {
        lru.insert_resident(pid);
    }
    for (faults, deferred, next_pi) in [
        (0, &[7, 6][..], 1.25f32),
        (1, &[7][..], 1.5),
        (2, &[][..], 1.75),
        (3, &[][..], 2.0),
    ] {
        let mut scores = [0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 1.0, 1.0];
        scores[3..3 + faults].fill(4.0);
        let selected = &pages[faults..3 + faults];
        let packed = [(65 << 16) | 7, (65 << 16) | 6];
        let cpu = lru.select_step(&pages, &scores, 3)?;
        let gpu = lru.decision_from_gpu(&pages, 1, selected, &packed)?;
        for decision in [cpu, gpu] {
            assert_eq!(decision.misses as usize, faults);
            assert_eq!(decision.cold_faults.len(), faults);
            assert_eq!(decision.deferred_prefetch, deferred);
            assert_eq!(decision.next_pi.to_bits(), next_pi.to_bits());
        }
    }

    let (pages, capacity, top_k, hkv) = (239, 60, 32, 8);
    let page_ids: Vec<u32> = (0..pages as u32).collect();
    let cfg = DualLruConfig {
        gpu_pages: capacity,
        ..DualLruConfig::default()
    };
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    for &pid in &page_ids[..capacity] {
        lru.insert_resident(pid);
    }
    // Queries share a topic across heads, with two moving needles outside that topic.
    // Measure steady state after each topic has had time to populate the resident set.
    let mut rng = Rng::new(9001);
    let (topic_steps, warmup) = (96, 32);
    let admission_cap = cfg.gpu_pages.min(cfg.kappa.max(DEFAULT_COLD_ADMISSION_CAP));
    let mut samples = 0usize;
    let (mut admitted_cold, mut misses, mut page_ins) = (0usize, 0u32, 0usize);
    for step in 0..6 * topic_steps {
        let topic = (step / topic_steps % 3) * 79;
        let first_needle = 40 + (2 * step) % (pages - 41);
        let scores: Vec<_> = (0..hkv)
            .map(|head| {
                (0..pages)
                    .map(|page| {
                        let offset = (page + pages - topic) % pages;
                        let distance = if head < 2 && offset == first_needle + head {
                            32
                        } else if offset < 40 {
                            49 + (rng.next_u64() % 5) as u32
                        } else {
                            62 + (rng.next_u64() % 5) as u32
                        };
                        scale_free_z(128, distance)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let refs: Vec<_> = scores.iter().map(Vec::as_slice).collect();
        let decision = lru.select_step_multihead(&page_ids, &refs, top_k)?;
        let admitted: Vec<_> = decision
            .cold_faults
            .iter()
            .chain(&decision.deferred_prefetch)
            .copied()
            .collect();
        assert!(
            decision.cold_faults.len() <= admission_cap,
            "step {step}: cold_faults {} > admission_cap {admission_cap}",
            decision.cold_faults.len()
        );
        assert!(
            admitted.len() <= admission_cap,
            "step {step}: admitted {} > admission_cap {admission_cap}",
            admitted.len()
        );
        lru.commit_step_barrier(&page_ids, &decision, &admitted);
        if step % topic_steps >= warmup {
            samples += 1;
            admitted_cold += decision.cold_faults.len();
            misses += decision.misses;
            page_ins += admitted.len();
        }
    }
    let mean_admitted_cold = admitted_cold as f64 / samples as f64;
    let mean_misses = f64::from(misses) / samples as f64;
    let mean_page_ins = page_ins as f64 / samples as f64;
    assert!(
        mean_admitted_cold <= cfg.kappa as f64 + 0.15,
        "mean M_admitted: {mean_admitted_cold:.4}"
    );
    assert!(
        mean_page_ins <= cfg.kappa as f64 + 0.15,
        "mean page-ins: {mean_page_ins:.4}"
    );
    assert!(
        mean_misses <= cfg.kappa as f64 + 0.25,
        "mean M_union: {mean_misses:.4}"
    );
    Ok(())
}

#[test]
fn kv_spill_try_with_pi_init_fail_closed_validation() -> rustymetal::Result<()> {
    assert_eq!(DEFAULT_PI_INIT.to_bits(), 0x0000_0000);
    assert_eq!(DEFAULT_COLD_ADMISSION_CAP, 5);
    let cfg = DualLruConfig::default();
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    assert_eq!(lru.pi().to_bits(), DEFAULT_PI_INIT.to_bits());
    assert_eq!(lru.lambda().to_bits(), 0x3e19_999a);
    lru.set_pi(2.0);
    lru.reset_pi();
    assert_eq!(lru.pi().to_bits(), DEFAULT_PI_INIT.to_bits());

    for invalid in [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.01,
        add(cfg.pi_max, 0.01),
    ] {
        assert!(
            matches!(lru.clone().try_with_pi_init(invalid), Err(Error::InvalidArgument(message))
            if message == "dual LRU: pi_init must be finite and in [0, pi_max]"),
            "pi_init={invalid}"
        );
    }
    for price in [0.0, 1.25, cfg.pi_max] {
        let mut custom = lru.clone().try_with_pi_init(price)?;
        assert_eq!(custom.pi().to_bits(), price.to_bits());
        custom.set_pi(0.5);
        custom.reset_pi();
        assert_eq!(custom.pi().to_bits(), price.to_bits());
    }
    for pi_max in [0.0f32, 1.5] {
        let mut clamped =
            LayerDualLru::new(0, DualLruConfig { pi_max, ..cfg }, PagePinTable::default());
        assert_eq!(clamped.pi().to_bits(), 0x0000_0000);
        clamped.set_pi(2.0);
        clamped.reset_pi();
        assert_eq!(clamped.pi().to_bits(), 0x0000_0000);
    }
    Ok(())
}

#[test]
fn kv_spill_zero_price_feedback_uses_capped_admissions() -> rustymetal::Result<()> {
    let lru = LayerDualLru::new(0, DualLruConfig::default(), PagePinTable::default());
    let pages: Vec<u32> = (0..11).collect();
    for (misses, bits) in [
        (0usize, 0x0000_0000u32),
        (1, 0x0000_0000),
        (2, 0x0000_0000),
        (3, 0x3e80_0000),
        (4, 0x3f00_0000),
        (5, 0x3f40_0000),
        (6, 0x3f40_0000),
        (11, 0x3f40_0000),
    ] {
        let mut scores = vec![0.0f32; pages.len()];
        scores[..misses].fill(4.0);
        let cpu = lru.select_step(&pages, &scores, misses)?;
        let gpu = lru.decision_from_gpu(&pages, 1, &pages[..misses], &[])?;
        assert_eq!(cpu, gpu, "misses={misses}");
        assert_eq!(gpu.misses as usize, misses);
        assert_eq!(gpu.cold_faults.len(), misses.min(DEFAULT_COLD_ADMISSION_CAP));
        assert_eq!(cpu.lambda_used.to_bits(), 0x3e19_999a, "misses={misses}");
        assert_eq!(gpu.lambda_used.to_bits(), 0x3e19_999a, "misses={misses}");
        assert_eq!(cpu.next_pi.to_bits(), bits, "misses={misses}");
        assert_eq!(gpu.next_pi.to_bits(), bits, "misses={misses}");
    }
    // Nonempty all-resident route uses the update, while empty route leaves pi unchanged.
    let mut resident = lru.clone().try_with_pi_init(1.0)?;
    resident.insert_resident(0);
    let cpu_res = resident.select_step(&pages, &[4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1)?;
    let gpu_res = resident.decision_from_gpu(&pages, 1, &[0], &[])?;
    assert_eq!(cpu_res, gpu_res);
    assert_eq!(gpu_res.misses, 0);
    assert_eq!(gpu_res.lambda_used.to_bits(), add(DEFAULT_BETA, 1.0).to_bits());
    assert_eq!(gpu_res.next_pi.to_bits(), 0x3f00_0000);
    let empty_gpu = resident.decision_from_gpu(&pages, 1, &[], &[])?;
    assert_eq!(empty_gpu.lambda_used.to_bits(), add(DEFAULT_BETA, 1.0).to_bits());
    assert_eq!(empty_gpu.next_pi.to_bits(), 0x3f80_0000);
    Ok(())
}

#[test]
fn kv_spill_cold_admission_cap_preserves_selection_and_vote_order() -> rustymetal::Result<()> {
    let pages = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    let selected = [0, 1, 2, 3, 4, 5, 0, 1, 2, 6, 7, 8];
    let head0 = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    let head1 = [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0];
    for (gpu_pages, kappa, faults, expected_pi_bits) in [
        (60, 2, &[2, 1, 8, 7, 6][..], 0x3f40_0000u32),
        (3, 2, &[2, 1, 8][..], 0x3e80_0000u32),
        (60, 7, &[2, 1, 8, 7, 6, 5, 4][..], 0x0000_0000u32),
        (6, 7, &[2, 1, 8, 7, 6, 5][..], 0x0000_0000u32),
    ] {
        let cfg = DualLruConfig { gpu_pages, kappa, ..DualLruConfig::default() };
        let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
        lru.insert_resident(0);
        let cpu = lru.select_step_multihead(&pages, &[&head0, &head1], 6)?;
        let gpu = lru.decision_from_gpu(&pages, 2, &selected, &[(50 << 16) | 3, u32::MAX])?;
        assert_eq!(cpu, gpu);
        assert_eq!(gpu.selected, pages);
        assert_eq!(gpu.selected_votes, [2, 2, 2, 1, 1, 1, 1, 1, 1]);
        assert_eq!(gpu.cold_faults, faults);
        assert_eq!(gpu.misses, 8);
        assert!(gpu.deferred_prefetch.is_empty());
        assert_eq!(cpu.lambda_used.to_bits(), 0x3e19_999a);
        assert_eq!(gpu.lambda_used.to_bits(), cpu.lambda_used.to_bits());
        assert_eq!(cpu.next_pi.to_bits(), expected_pi_bits);
        assert_eq!(gpu.next_pi.to_bits(), expected_pi_bits);
        // Only the successful upload is eligible, even if a capped-out page appears in the commit list.
        lru.commit_step_barrier(&pages, &gpu, &[2, 3]);
        assert_eq!(lru.resident_pages(), &[0, 2]);
    }
    // Verify decay uses pure M_admitted < kappa (-0.25) even when uncapped U > kappa at positive pi.
    let cfg = DualLruConfig { gpu_pages: 6, kappa: 7, ..DualLruConfig::default() };
    let mut decay = LayerDualLru::new(0, cfg, PagePinTable::default()).try_with_pi_init(1.0)?;
    decay.insert_resident(0);
    let cpu = decay.select_step_multihead(&pages, &[&head0, &head1], 6)?;
    let gpu = decay.decision_from_gpu(&pages, 2, &selected, &[(50 << 16) | 3, u32::MAX])?;
    assert_eq!(cpu, gpu);
    assert_eq!(gpu.misses, 8);
    assert_eq!(gpu.cold_faults, &[2, 1, 8, 7, 6, 5][..]);
    assert_eq!(cpu.lambda_used.to_bits(), add(DEFAULT_BETA, 1.0).to_bits());
    assert_eq!(gpu.lambda_used.to_bits(), cpu.lambda_used.to_bits());
    assert_eq!(cpu.next_pi.to_bits(), 0x3f40_0000);
    assert_eq!(gpu.next_pi.to_bits(), 0x3f40_0000);
    Ok(())
}

#[test]
fn kv_spill_admission_deduplicates_physical_aliases_and_logical_votes() -> rustymetal::Result<()> {
    let pages = [10, 11, 11, 12, 13, 13];
    let cfg = DualLruConfig { kappa: 3, ..DualLruConfig::default() };
    let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
    lru.insert_resident(10);
    let selected = [0, 1, 1, 2, 0, 1, 3, 3];
    let pack = |logical: u32| (50 << 16) | logical;
    let decision = lru.decision_from_gpu(&pages, 2, &selected, &[pack(2), pack(4), pack(5), pack(3)])?;
    assert_eq!(decision.selected, [0, 1, 2, 3]);
    assert_eq!(decision.selected_votes, [2, 2, 1, 1]);
    assert_eq!(decision.cold_faults, [11, 12]);
    assert_eq!(decision.misses, 2);
    assert_eq!(decision.deferred_prefetch, [13]);
    lru.commit_step_barrier(&pages, &decision, &[12]);
    assert_eq!(lru.resident_pages(), &[10, 12]);
    Ok(())
}
