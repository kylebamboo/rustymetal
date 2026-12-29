//! Wave 4 verification tests for tiered KV page spilling, scale-free Lagrangian dual LRU,
//! zero-re-rotation `SealedTq4 -> TqK4V2` transcoding, COW abort safety, and `X-RustyMetal-Kv-Spill`
//! HTTP / Prometheus / `ResponseStore` telemetry (`docs/fp-contract/kvcache.md`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use reference::fp::{CANONICAL_NAN_F16, f16_to_f32, f32_to_f16};
use reference::ops::{add, div, mul};
use reference::rng::Rng;
use reference::tq4::{BLOCK, CodeWidth, QS_WORDS_PER_BLOCK, encode_block, lut_c, sign_mask};
use rustymetal::kvcache::lru_dual::{DEFAULT_BETA, DEFAULT_ETA, DEFAULT_KAPPA, DualLruConfig, LayerDualLru, PI_MAX, PagePinTable, SeqDualLru, scale_free_z};
use rustymetal::kvcache::{DyadicSparseConfig, KvCacheConfig, KvQuant, PagedKvPool, SlotQkv};
use rustymetal::serve::spill_arena::{KvSpillConfig, RequestSpillState, SealedPagePayload, SpillArena, SpillTelemetry, transcode_v4_to_v2};
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::Duration;

fn synthetic_page(rng: &mut Rng, heads: usize, head_dim: usize, is_keqv_shared: bool) -> SealedPagePayload {
    let groups = head_dim / BLOCK;
    let blocks = heads * 64 * groups;
    let mut k_plane = vec![0u8; heads * 36 * head_dim];
    for b in &mut k_plane { *b = (rng.next_u64() & 0xff) as u8; }
    let mut v_qs = Vec::with_capacity(blocks * QS_WORDS_PER_BLOCK);
    let mut v_meta = Vec::with_capacity(blocks);
    let mask = sign_mask(0, 0, 0, true).unwrap();
    for _ in 0..blocks {
        let mut x = [0.0f32; BLOCK];
        for v in &mut x { *v = rng.uniform(-1.5, 1.5); }
        let (qs, m) = encode_block(&x, mask);
        v_qs.extend_from_slice(&qs);
        v_meta.push(m);
    }
    let v_mean: Vec<u16> = (0..heads * head_dim).map(|_| f32_to_f16(rng.uniform(-0.5, 0.5))).collect();
    SealedPagePayload { k_plane, v_qs, v_meta, v_mean, v_width: CodeWidth::Four, head_dim, heads, is_keqv_shared }
}

fn gpu_rand_f16(rng: &mut Rng, shape: &[usize]) -> Array {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.uniform(-0.35, 0.35)).collect();
    Array::from_slice(&data, shape, Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap()
}

fn run_128_step_gpu_trace(jitter_us: u64, dir: &std::path::Path) -> (Vec<Vec<u32>>, Vec<u32>, Vec<Vec<u32>>) {
    let capacity = 8;
    let cfg = KvSpillConfig {
        spill_dir: Some(dir.to_path_buf()),
        gpu_pages: Some(capacity),
        kappa: DEFAULT_KAPPA,
        deterministic: true,
        transcode_v2b: true,
        explicit: true,
    };
    let arena = SpillArena::new(&cfg).unwrap();
    arena.set_test_jitter_us(jitter_us);
    let lru_cfg = DualLruConfig { gpu_pages: capacity, kappa: DEFAULT_KAPPA, beta: DEFAULT_BETA, eta: DEFAULT_ETA, pi_max: PI_MAX, deterministic: true };
    let mut seq_lru = SeqDualLru::new(1, lru_cfg).unwrap();
    let mut rng = Rng::new(2026);
    let mut pool = PagedKvPool::new_with_config(1, 24, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::SealedTq4), false).unwrap();
    pool.set_on_block_free(arena.invalidation_hook());
    let mut seq = pool.new_seq();
    let pre_q = gpu_rand_f16(&mut rng, &[1, 1, 1040, 64]);
    let pre_k = gpu_rand_f16(&mut rng, &[1, 1, 1040, 64]);
    let pre_v = gpu_rand_f16(&mut rng, &[1, 1, 1040, 64]);
    {
        let mut seqs = [&mut seq];
        let mut tx = pool.begin_batch_append(&mut seqs, &[1040]).unwrap();
        let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &pre_q, k: &pre_k, v: &pre_v }], 0.125, AttnImpl::Exact, ExecMode::Fast).unwrap();
        tx.commit_with_roots(&[&o[0]]).unwrap();
    }
    let page_ids: Vec<u32> = seq.blocks()[..16].to_vec();
    for &pid in &page_ids {
        let evicted = seq_lru.layer_mut(0).unwrap().insert_resident(pid);
        for ev in evicted {
            let raw = pool.extract_sealed_page(0, ev).unwrap();
            arena.spill_page(0, ev, pool.block_generation(ev), &raw.into()).unwrap();
        }
    }
    assert!(arena.live_bytes() > 0 && arena.slab_count() >= 1);

    let (mut attn_bits, mut pi_bits, mut res_hist) = (Vec::with_capacity(128), Vec::with_capacity(128), Vec::with_capacity(128));
    let mut previous = None;
    for step in 0..128u64 {
        if let Some(dec) = previous.take() {
            let staged_pref = arena.await_step_barrier(step - 1);
            assert!(staged_pref.iter().all(|p| pool.block_generation(p.page_id) == p.generation));
            let uploads: Vec<_> = staged_pref.iter().map(|p| (p.layer, p.page_id, p.v_width, p.payload.as_slice())).collect();
            assert_eq!(pool.upload_sealed_pages(&uploads).unwrap(), vec![true; uploads.len()]);
            let pref_ids: Vec<_> = staged_pref.iter().map(|p| p.page_id).collect();
            let evicted = seq_lru.layer_mut(0).unwrap().commit_step_barrier(&page_ids, &dec, &pref_ids);
            for ev in evicted {
                let generation = pool.block_generation(ev);
                if !arena.has_page(0, ev, generation) {
                    let raw = pool.extract_sealed_page(0, ev).unwrap();
                    arena.spill_page(0, ev, generation, &raw.into()).unwrap();
                }
            }
        }
        let topic = ((step / 43) * 5) as usize % 9;
        let z_scores: Vec<f32> = (0..16).map(|b| {
            let dist = if (topic..topic + 8).contains(&b) { 8 + (b % 3) as u32 } else { 26 + ((b + step as usize) % 7) as u32 };
            scale_free_z(64, dist)
        }).collect();
        let dec = seq_lru.layer(0).unwrap().select_step(&page_ids, &z_scores, 8).unwrap();
        if step == 0 {
            assert_eq!((dec.misses, dec.cold_faults.len()), (8, 5), "the initial topic must bind the cap");
        }
        let reqs: Vec<_> = dec.cold_faults.iter().chain(&dec.deferred_prefetch).map(|&pid| (0usize, pid, pool.block_generation(pid))).collect();
        assert!(reqs.len() <= 5);
        let q1 = gpu_rand_f16(&mut rng, &[1, 1, 1, 64]);
        let k1 = gpu_rand_f16(&mut rng, &[1, 1, 1, 64]);
        let v1 = gpu_rand_f16(&mut rng, &[1, 1, 1, 64]);
        let mut fork = seq.fork_prefix(1040).unwrap();
        let step_bits = {
            let mut seqs = [&mut fork];
            let mut tx = pool.begin_batch_append(&mut seqs, &[1]).unwrap();
            let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &q1, k: &k1, v: &v1 }], 0.125, AttnImpl::Exact, ExecMode::Fast).unwrap();
            tx.commit_with_roots(&[&o[0]]).unwrap();
            o[0].to_bits().unwrap()
        };
        drop(fork);
        arena.dispatch_prefetch(step, reqs);
        previous = Some(dec);
        attn_bits.push(step_bits);
        pi_bits.push(seq_lru.layer(0).unwrap().pi().to_bits());
        res_hist.push(seq_lru.layer(0).unwrap().resident_pages().to_vec());
    }
    drop(seq);
    assert!(arena.await_step_barrier(127).is_empty(), "stale uploads after release");
    assert!(page_ids.iter().all(|&pid| !seq_lru.pins().is_pinned(0, pid)));
    assert_eq!(arena.live_bytes(), 0);
    assert_eq!(arena.slab_count(), 0);
    drop(arena);
    assert_eq!(std::fs::read_dir(dir).unwrap().count(), 0);
    (attn_bits, pi_bits, res_hist)
}

#[test]
fn kv_spill_determinism_0ulp_under_3ms_jitter_128_steps() {
    let dir_a = TmpPath::dir("kv-spill-det-a", "slabs");
    let dir_b = TmpPath::dir("kv-spill-det-b", "slabs");
    let (logits_0, pi_0, res_0) = run_128_step_gpu_trace(0, &dir_a);
    let (logits_j, pi_j, res_j) = run_128_step_gpu_trace(3000, &dir_b);
    assert_eq!(pi_0.first().copied(), Some(0x0000_0000));
    assert_eq!(logits_0, logits_j, "GPU paged-sealed attention outputs diverged under 0..3 ms synthetic jitter");
    assert_eq!(pi_0, pi_j, "pi trajectory diverged under 0..3 ms synthetic jitter");
    assert_eq!(res_0, res_j, "residency set R diverged under 0..3 ms synthetic jitter");
}

#[test]
fn kv_spill_budget_convergence_and_5sigma_needle_recall() {
    let (n_pages, c_gpu, top_k, kappa) = (512usize, 128usize, 32usize, DEFAULT_KAPPA);
    let page_ids: Vec<u32> = (0..n_pages as u32).collect();
    for dim in [64usize, 80, 128, 256, 512] {
        let cfg = DualLruConfig { gpu_pages: c_gpu, kappa, beta: DEFAULT_BETA, eta: DEFAULT_ETA, pi_max: PI_MAX, deterministic: true };
        let mut lru = LayerDualLru::new(0, cfg, PagePinTable::default());
        for &pid in &page_ids[..c_gpu] { lru.insert_resident(pid); }
        let mut rng = Rng::new(9001 + dim as u64);
        let mut steady_misses = Vec::new();
        let (mut needle_hits, mut needle_total) = (0usize, 0usize);
        for step in 0..240usize {
            let topic_base = match step / 80 { 0 => 0, 1 => 180, _ => 340 };
            let needle_blk = (topic_base + 77 + step) % n_pages;
            let mut z_scores = Vec::with_capacity(n_pages);
            for b in 0..n_pages {
                let d_half = (dim / 2) as i32;
                let base_dist = if (topic_base..topic_base + 40).contains(&b) {
                    (d_half - ((dim as f32).sqrt() * 1.2) as i32).max(1) as u32
                } else {
                    (d_half + ((rng.next_u64() % 5) as i32 - 2)).clamp(0, dim as i32) as u32
                };
                let dist = if b == needle_blk {
                    let target = ((dim as f32) - 5.5 * (dim as f32).sqrt()) * 0.5;
                    target.max(0.0) as u32
                } else { base_dist };
                z_scores.push(scale_free_z(dim, dist));
            }
            let dec = lru.select_step(&page_ids, &z_scores, top_k).unwrap();
            let mut committed = dec.cold_faults.clone();
            committed.extend_from_slice(&dec.deferred_prefetch);
            lru.commit_step_barrier(&page_ids, &dec, &committed);
            if (step % 80) >= 30 { steady_misses.push(dec.misses as f64); }
            needle_total += 1;
            if dec.selected.contains(&(needle_blk as u32)) { needle_hits += 1; }
        }
        let avg_page_ins = steady_misses.iter().sum::<f64>() / steady_misses.len() as f64;
        assert!(avg_page_ins <= kappa as f64 + 0.15, "d={dim}: avg_page_ins {avg_page_ins:.3} > {:.2}", kappa as f64 + 0.15);
        assert!(needle_total > 0 && needle_hits == needle_total, "d={dim}: needle recall {needle_hits}/{needle_total} < 100%");
    }
}

#[test]
fn kv_spill_cow_abort_safety_generation_isolation_and_slab_reclaim() {
    let dir = TmpPath::dir("kv-spill-cow-abort", "slabs");
    let cfg = KvSpillConfig { spill_dir: Some(dir.to_path_buf()), gpu_pages: Some(4), kappa: 2, deterministic: true, transcode_v2b: true, explicit: true };
    let mut rng = Rng::new(404);
    let payload = synthetic_page(&mut rng, 8, 128, false);
    {
        let arena = SpillArena::with_slab_capacity(&cfg, 1024 * 1024).unwrap();
        arena.set_test_jitter_us(2000);
        for pid in 0..40u32 {
            let (vw, bytes, tr) = arena.spill_page(0, pid, 1, &payload).unwrap();
            assert_eq!(vw, CodeWidth::Two);
            assert_eq!(bytes, 56 * 128 * 8);
            assert!(tr);
        }
        assert!(arena.slab_count() >= 2, "expected multi-slab spill, got {}", arena.slab_count());

        // Cross-slot shared PagePinTable protects COW-shared pages across sibling SeqDualLru slots.
        let pins = PagePinTable::default();
        let slot_a = SeqDualLru::new_with_pins(1, DualLruConfig { gpu_pages: 2, ..DualLruConfig::default() }, pins.clone()).unwrap();
        let mut slot_b = SeqDualLru::new_with_pins(1, DualLruConfig { gpu_pages: 2, ..DualLruConfig::default() }, pins.clone()).unwrap();
        let g0 = slot_a.pins().pin(0, 0);
        let g1 = slot_a.pins().pin(0, 1);
        slot_b.layer_mut(0).unwrap().insert_resident(0);
        slot_b.layer_mut(0).unwrap().insert_resident(1);
        let evicted = slot_b.layer_mut(0).unwrap().insert_resident(2);
        assert!(!evicted.contains(&0) && !evicted.contains(&1), "slot B must never evict COW page pinned by slot A");
        drop((g0, g1));
        assert!(!pins.is_pinned(0, 0) && !pins.is_pinned(0, 1));

        // Ghost-residency check: commit_step_barrier must NOT admit failed deferred OR failed cold-fault pages.
        let mut lru_det = LayerDualLru::new(0, DualLruConfig { gpu_pages: 2, kappa: 2, deterministic: true, ..DualLruConfig::default() }, pins.clone());
        lru_det.insert_resident(0);
        let dec = lru_det.select_step(&[0, 1, 2], &[2.0, 2.0, 5.0], 2).unwrap();
        assert!(dec.cold_faults.contains(&2), "expected cold fault on page 2");
        lru_det.commit_step_barrier(&[0, 1, 2], &dec, &[]);
        assert!(!lru_det.is_resident(2), "failed cold-fault page 2 must not become ghost-resident");
        for &p in &dec.deferred_prefetch {
            assert!(!lru_det.is_resident(p), "failed/invalidated deferred page {p} must not become ghost-resident");
        }

        // Dispatch prefetches for 40 pages, then abort 20..40 mid-prefetch.
        arena.dispatch_prefetch(1, (0..40u32).map(|p| (0, p, 1)).collect());
        for aborted_pid in 20..40u32 {
            let next_gen = arena.invalidate_page(aborted_pid);
            assert_eq!(next_gen, 2);
            assert!(arena.read_page(0, aborted_pid, 1).is_none());
        }
        let staged = arena.await_step_barrier(1);
        for p in &staged { assert!(p.page_id < 20, "aborted page {} leaked past barrier", p.page_id); }
        assert!(arena.read_page(0, 0, 1).is_some());
        assert!(arena.spill_page(0, 20, 1, &payload).is_err());

        // Emptying ALL remaining entries must immediately reclaim even the active slab (0 FD/file leak).
        for pid in 0..20u32 { arena.invalidate_page(pid); }
        assert_eq!(arena.slab_count(), 0, "emptied active slab must be reclaimed immediately");
        assert_eq!(arena.live_bytes(), 0);
    }
    let remaining: Vec<_> = std::fs::read_dir(&*dir).unwrap().flatten().collect();
    assert!(remaining.is_empty(), "expected 0 slab files after drop, found {remaining:?}");

    // Non-deterministic mode drains retired steps without leaking completed_steps.
    let nd_cfg = KvSpillConfig { spill_dir: None, gpu_pages: Some(2), kappa: 2, deterministic: false, transcode_v2b: true, explicit: true };
    let nd_arena = SpillArena::new(&nd_cfg).unwrap();
    nd_arena.set_test_jitter_us(500);
    nd_arena.spill_page(0, 0, 0, &payload).unwrap();
    for s in 1..=10u64 {
        nd_arena.dispatch_prefetch(s, vec![(0, 0, 0)]);
        let _ = nd_arena.await_step_barrier(s);
    }
}

#[test]
fn kv_spill_transcode_v4_to_v2_semantics_and_keqv_gate() {
    let mut rng = Rng::new(1337);
    let thresh = f32::from_bits(0x3df9_de36);
    let c2_pos = [f32::from_bits(0x3d67_7c23), f32::from_bits(0x3e3f_ff2d)];
    for (heads, dim) in [(8usize, 128usize), (1, 256), (1, 512), (2, 64)] {
        let mut page = synthetic_page(&mut rng, heads, dim, false);
        assert_eq!(page.byte_len(), heads * 72 * dim);
        // Special / boundary blocks: +0.0, -0.0, CANONICAL_NAN, +Inf, -Inf, F16 overflow, F16 underflow.
        page.v_meta[0] = 0x0000;
        page.v_meta[1] = 0x8000;
        page.v_meta[2] = CANONICAL_NAN_F16;
        page.v_meta[3] = 0x7c00; // +Inf
        page.v_meta[4] = 0xfc00; // -Inf
        // Block 5: max finite F16 (0x7bff = 65504.0) with all codes4 = 15 (|c4| > c2_pos[1]) -> sigma2 > 65504 -> overflow -> CANONICAL_NAN_F16.
        page.v_meta[5] = 0x7bff;
        for w in &mut page.v_qs[5 * QS_WORDS_PER_BLOCK..6 * QS_WORDS_PER_BLOCK] { *w = 0xffff_ffff; }
        // Block 6: smallest subnormal F16 (0x0001) with all codes4 = 8 (small |c4| < c2_pos[0]) -> sigma2 underflows to 0 -> 0x0000.
        page.v_meta[6] = 0x0001;
        for w in &mut page.v_qs[6 * QS_WORDS_PER_BLOCK..7 * QS_WORDS_PER_BLOCK] { *w = 0x8888_8888; }

        let cold = transcode_v4_to_v2(&page).unwrap();
        assert_eq!(cold.v_width, CodeWidth::Two);
        assert_eq!(cold.byte_len(), heads * 56 * dim, "exact 72*D -> 56*D byte savings failed for H={heads}, D={dim}");
        assert_eq!(cold.k_plane, page.k_plane, "0-ULP K-plane parity violated");
        assert_eq!(cold.v_mean, page.v_mean, "v_mean must remain untouched");
        for b in [0usize, 1, 6] {
            assert_eq!(cold.v_meta[b], 0x0000, "block {b} must canonicalize to 0x0000");
            assert_eq!(&cold.v_qs[b * 4..(b + 1) * 4], &[0u32; 4]);
        }
        for b in [2usize, 3, 4, 5] {
            assert_eq!(cold.v_meta[b], CANONICAL_NAN_F16, "block {b} must canonicalize to CANONICAL_NAN_F16");
            assert_eq!(&cold.v_qs[b * 4..(b + 1) * 4], &[0u32; 4]);
        }
        // Bit-exact normal-block reference check on block 7.
        let mut w4 = [0u32; QS_WORDS_PER_BLOCK];
        w4.copy_from_slice(&page.v_qs[7 * QS_WORDS_PER_BLOCK..8 * QS_WORDS_PER_BLOCK]);
        let codes4 = CodeWidth::Four.unpack(&w4);
        let (mut codes2, mut num, mut den) = ([0u32; 64], 0.0f32, 0.0f32);
        for i in 0..64 {
            let c4 = lut_c(codes4[i] as usize);
            let bin = usize::from(c4.abs() >= thresh);
            let q2 = if c4 < 0.0 { (1 - bin) as u32 } else { (2 + bin) as u32 };
            codes2[i] = q2;
            let c2 = if q2 >= 2 { c2_pos[q2 as usize - 2] } else { -c2_pos[1 - q2 as usize] };
            num = add(num, mul(c4, c2));
            den = add(den, mul(c2, c2));
        }
        let exp_sigma2 = f32_to_f16(mul(f16_to_f32(page.v_meta[7]), div(num, den)));
        assert_eq!(cold.v_meta[7], exp_sigma2, "bit-exact sigma2 mismatch on normal block");
        assert_eq!(&cold.v_qs[7 * 4..8 * 4], &CodeWidth::Two.pack(&codes2)[..4]);

        // Gemma-4 k_eq_v shared-plane page and non-Four pages must pass through unchanged.
        let mut keqv = page.clone();
        keqv.is_keqv_shared = true;
        assert_eq!(transcode_v4_to_v2(&keqv).unwrap(), keqv);
        assert_eq!(transcode_v4_to_v2(&cold).unwrap(), cold);
        let mut k3 = page.clone();
        k3.v_width = CodeWidth::Three;
        assert_eq!(transcode_v4_to_v2(&k3).unwrap(), k3);

        // Short v_qs must return Err rather than panic.
        let mut bad = page.clone();
        bad.v_qs.pop();
        assert!(transcode_v4_to_v2(&bad).is_err());
    }
    // Verify real PagedSeq allocation + drop increments BlockAllocator generation (0 -> 1).
    let mut pool = PagedKvPool::new(1, 4, 1, 64, 64, Dtype::F16, Device::Cpu).unwrap();
    assert_eq!(pool.block_generation(0), 0);
    {
        let mut seq = pool.new_seq();
        let k = Array::from_slice(&vec![0.1f32; 64], &[1, 1, 1, 64], Device::Cpu).unwrap().try_astype(Dtype::F16).unwrap();
        let mut tx = pool.begin_append(&mut seq, 1).unwrap();
        tx.write_layer(0, &k, &k).unwrap();
        tx.commit().unwrap();
        assert_eq!(seq.blocks()[0], 0);
        assert_eq!(pool.block_generation(0), 0);
    }
    assert_eq!(pool.block_generation(0), 1, "dropping PagedSeq must increment freed block generation");
}

fn http_raw(port: u16, req: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(15))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn kv_spill_http_header_metrics_and_response_store_escalated_exact() {
    let st = RequestSpillState::default();
    st.record(SpillTelemetry { reason: "kv_spill", mass: 0.25, churn: 2, top_k: 32, total_blocks: 128 });
    assert_eq!(st.header().as_deref(), Some("kv_spill;mass=0.250000;churn=2;top_k=32;total_blocks=128"));

    let model = Arc::new(crate::agentic::build_tiny_model(Device::Cpu));
    let tok = Arc::new(crate::agentic::build_agentic_tokenizer());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut cfg = ServeConfig {
        slots: 1, ctx_size: 128, prefill_chunk: 128, metrics: true, kv_config: KvCacheConfig::default(), ..ServeConfig::default()
    };
    cfg.persist.context_shift = true;
    let (m2, t2) = (Arc::clone(&model), Arc::clone(&tok));
    let (tx, rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || { let _ = serve_with_listener(listener, &m2, &t2, cfg, Some(tx)); });
    let handle = rx.recv_timeout(Duration::from_secs(10)).unwrap();

    // Non-bool kv_spill_escalate_exact must return HTTP 400.
    let bad_body = r#"{"model":"rustymetal","input":"hi","kv_spill_escalate_exact":"yes"}"#;
    let bad_resp = http_raw(port, &format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{bad_body}", bad_body.len()));
    assert!(bad_resp.starts_with("HTTP/1.1 400"), "non-bool kv_spill_escalate_exact must return 400: {bad_resp}");

    // Turn 1 -> Turn 2 with escalated_exact: true.
    let body1 = r#"{"model":"rustymetal","input":"hello world","max_output_tokens":2,"stream":false}"#;
    let resp1 = http_raw(port, &format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body1}", body1.len()));
    assert!(resp1.starts_with("HTTP/1.1 200 OK"), "{resp1}");
    let parsed1 = rustymetal::json::parse(resp1.split("\r\n\r\n").nth(1).unwrap()).unwrap();
    let resp_id = parsed1.get("id").and_then(rustymetal::json::Json::as_str).unwrap().to_string();

    let body2 = format!(r#"{{"model":"rustymetal","previous_response_id":"{resp_id}","input":"follow up","max_output_tokens":2,"stream":false,"kv_spill_escalate_exact":true}}"#);
    let resp2 = http_raw(port, &format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body2}", body2.len()));
    assert!(resp2.starts_with("HTTP/1.1 200 OK"), "{resp2}");
    assert!(resp2.contains("X-RustyMetal-Kv-Spill: escalated_exact;mass="), "{resp2}");
    assert!(resp2.contains("Access-Control-Expose-Headers:") && resp2.contains("X-RustyMetal-Kv-Spill"));

    // /v1/completions emits X-RustyMetal-Kv-Spill on ctx_shift (prompt > ctx_size=128).
    let long_prompt = "hello ".repeat(80);
    let cmpl_body = format!(r#"{{"model":"rustymetal","prompt":"{long_prompt}","max_tokens":1,"stream":false}}"#);
    let cmpl_resp = http_raw(port, &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{cmpl_body}", cmpl_body.len()));
    assert!(cmpl_resp.starts_with("HTTP/1.1 200 OK"), "{cmpl_resp}");
    assert!(cmpl_resp.contains("X-RustyMetal-Kv-Spill: ctx_shift;mass="), "/v1/completions must emit X-RustyMetal-Kv-Spill: {cmpl_resp}");

    let metrics = http_raw(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics.contains("rustymetal:kv_spill_events_total 2\n"), "{metrics}");
    assert!(metrics.contains("rustymetal:kv_spill_escalated_exact_total 1\n"), "{metrics}");

    handle.shutdown();
    let _ = server.join();
}

#[cfg(target_os = "macos")]
#[test]
fn kv_spill_live_paged_serve_writes_slabs_and_emits_headers() {
    run_live_spill_checks(false);
}

#[cfg(target_os = "macos")]
#[test]
fn kv_spill_skips_redundant_respills_for_immutable_pages() {
    run_live_spill_checks(true);
}

#[cfg(target_os = "macos")]
#[path = "kv_spill_continue.rs"]
mod continue_turn;

#[cfg(target_os = "macos")]
fn start_live_spill_server(
    spill_dir: &std::path::Path,
    sparse_routing: bool,
) -> (u16, rustymetal::serve::ShutdownHandle, std::thread::JoinHandle<()>) {
    let mut model = crate::paged_kv::build_model(Device::Gpu);
    model.exec_mode = ExecMode::Fast;
    model.attn_impl = AttnImpl::Exact;
    let model = Arc::new(model);
    let tok = Arc::new(crate::paged_kv::build_tokenizer());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut cfg = ServeConfig {
        slots: 1,
        ctx_size: 512,
        prefill_chunk: 512,
        metrics: true,
        paged_kv: true,
        kv_config: KvCacheConfig {
            quant: Some(KvQuant::SealedTq4),
            store_dtype: Some(Dtype::BF16),
            dyadic_sparse: sparse_routing.then(|| DyadicSparseConfig::new(2)),
            ..KvCacheConfig::default()
        },
        ..ServeConfig::default()
    };
    cfg.persist.kv_spill = KvSpillConfig {
        spill_dir: Some(spill_dir.to_path_buf()),
        gpu_pages: Some(2),
        kappa: 2,
        deterministic: true,
        transcode_v2b: true,
        explicit: true,
    };
    let (m2, t2) = (Arc::clone(&model), Arc::clone(&tok));
    let (tx, rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || { let _ = serve_with_listener(listener, &m2, &t2, cfg, Some(tx)); });
    let handle = rx.recv_timeout(Duration::from_secs(15)).unwrap();
    (port, handle, server)
}

#[cfg(target_os = "macos")]
fn run_live_spill_checks(redundancy_only: bool) {
    let spill_dir = TmpPath::dir("kv-spill-live-serve", "slabs");
    let (port, handle, server) = start_live_spill_server(&spill_dir, !redundancy_only);

    if redundancy_only {
        let prompt = "alpha beta gamma delta ".repeat(12);
        let request = |max_tokens| {
            let body = format!(r#"{{"prompt":"{prompt}","max_tokens":{max_tokens}}}"#);
            http_raw(port, &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()))
        };
        let snapshot = || {
            let metrics = http_raw(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
            let count = |name| metrics.lines().find_map(|l| l.strip_prefix(name)).unwrap().trim().parse::<u64>().unwrap();
            (count("rustymetal:kv_spill_page_outs_total "), count("rustymetal:kv_spill_page_ins_total "),
                std::fs::read_dir(&*spill_dir).unwrap().count())
        };
        // Warm both the initial cold pages and the initially resident pages, so
        // the following request can turn over the same immutable pages.
        assert!(request(8).contains("X-RustyMetal-Kv-Spill: kv_spill;"));
        let before = snapshot();
        assert!(before.0 > 0 && before.1 > 0 && before.2 > 0);
        assert!(request(8).contains("HTTP/1.1 200 OK"));
        let after = snapshot();
        assert!(after.1 > before.1);
        assert_eq!((after.0, after.2), (before.0, before.2), "immutable pages were spilled again");
        handle.shutdown();
        server.join().unwrap();
        return;
    }

    // Byte-level tokenizer: 320 ASCII chars -> 320+ tokens -> >= 4 sealed pages > gpu_pages=2.
    let long_text = "alpha beta gamma delta ".repeat(14);

    // 1. max_tokens=1 JSON request: prefill spill must emit X-RustyMetal-Kv-Spill and write real slabs.
    let body_pre = format!(r#"{{"model":"rustymetal","messages":[{{"role":"user","content":"{long_text}"}}],"max_tokens":1,"stream":false}}"#);
    let resp_pre = http_raw(port, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_pre}", body_pre.len()));
    assert!(resp_pre.starts_with("HTTP/1.1 200 OK"), "{resp_pre}");
    assert!(resp_pre.contains("X-RustyMetal-Kv-Spill: kv_spill;"), "max_tokens=1 prefill spill missing header:\n{resp_pre}");

    // 2. SSE streaming request with 4 decode tokens: delayed SSE headers must include X-RustyMetal-Kv-Spill!
    let body_sse = format!(r#"{{"model":"rustymetal","messages":[{{"role":"user","content":"{long_text}"}}],"max_tokens":4,"stream":true}}"#);
    let resp_sse = http_raw(port, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_sse}", body_sse.len()));
    assert!(resp_sse.starts_with("HTTP/1.1 200 OK"), "{resp_sse}");
    assert!(resp_sse.contains("X-RustyMetal-Kv-Spill: kv_spill;"), "SSE spill missing header:\n{resp_sse}");

    // 3. /v1/completions streaming request under live spill.
    let body_cmpl = format!(r#"{{"model":"rustymetal","prompt":"{long_text}","max_tokens":3,"stream":true}}"#);
    let resp_cmpl = http_raw(port, &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body_cmpl}", body_cmpl.len()));
    assert!(resp_cmpl.starts_with("HTTP/1.1 200 OK"), "{resp_cmpl}");
    assert!(resp_cmpl.contains("X-RustyMetal-Kv-Spill: kv_spill;"), "/v1/completions SSE missing header:\n{resp_cmpl}");

    // 4. Verify real Prometheus counters and real on-disk NVMe slabs!
    let metrics = http_raw(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    let parse_metric = |name: &str| -> u64 {
        metrics.lines().find_map(|l| l.strip_prefix(&format!("{name} "))).and_then(|v| v.trim().parse().ok()).unwrap_or(0)
    };
    assert!(parse_metric("rustymetal:kv_spill_page_outs_total") > 0, "expected real page_outs > 0:\n{metrics}");
    assert!(parse_metric("rustymetal:kv_spill_page_ins_total") > 0, "expected real page_ins > 0:\n{metrics}");
    assert!(parse_metric("rustymetal:kv_spill_transcoded_v2b_total") > 0, "expected real transcoded_v2b > 0:\n{metrics}");
    assert!(parse_metric("rustymetal:kv_spill_bytes") > 0, "expected real kv_spill_bytes > 0:\n{metrics}");
    let slabs_now: Vec<_> = std::fs::read_dir(&*spill_dir).unwrap().flatten().collect();
    assert!(!slabs_now.is_empty(), "expected real NVMe slab file(s) in spill_dir");

    // 5. /v1/responses turn-boundary escalated_exact on live paged GPU server (bypasses sparse/spilled KV).
    let r_body1 = format!(r#"{{"model":"rustymetal","input":"{long_text}","max_output_tokens":2,"stream":false}}"#);
    let r_resp1 = http_raw(port, &format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{r_body1}", r_body1.len()));
    assert!(r_resp1.starts_with("HTTP/1.1 200 OK"), "{r_resp1}");
    let r_id = rustymetal::json::parse(r_resp1.split("\r\n\r\n").nth(1).unwrap()).unwrap()
        .get("id").and_then(rustymetal::json::Json::as_str).unwrap().to_string();
    let r_body2 = format!(r#"{{"model":"rustymetal","previous_response_id":"{r_id}","input":"verify","max_output_tokens":2,"stream":false,"kv_spill_escalate_exact":true}}"#);
    let r_resp2 = http_raw(port, &format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{r_body2}", r_body2.len()));
    assert!(r_resp2.starts_with("HTTP/1.1 200 OK"), "{r_resp2}");
    assert!(r_resp2.contains("X-RustyMetal-Kv-Spill: escalated_exact;"), "paged escalated_exact missing header:\n{r_resp2}");

    handle.shutdown();
    let _ = server.join();
    let slabs_after: Vec<_> = std::fs::read_dir(&*spill_dir).unwrap().flatten().collect();
    assert!(slabs_after.is_empty(), "expected 0 slab files after shutdown, found {slabs_after:?}");
}

#[cfg(target_os = "macos")]
#[test]
fn kv_spill_post_truncate_and_release_never_poisons_reallocated_gen_plus_one() {
    // Part 1: Direct GPU SealedTq4 pool + SpillArena + SeqDualLru truncate -> retain_pages -> reallocate at g+1.
    let dir = TmpPath::dir("kv-spill-trunc-gen1", "slabs");
    let cfg = KvSpillConfig {
        spill_dir: Some(dir.to_path_buf()),
        gpu_pages: Some(2),
        kappa: 2,
        deterministic: true,
        transcode_v2b: true,
        explicit: true,
    };
    let arena = SpillArena::new(&cfg).unwrap();
    let mut pool = PagedKvPool::new_with_config(1, 8, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::SealedTq4), false).unwrap();
    pool.set_on_block_free(arena.invalidation_hook());
    let lru_cfg = DualLruConfig { gpu_pages: 2, kappa: 2, ..DualLruConfig::default() };
    let mut slot_a = SeqDualLru::new(1, lru_cfg).unwrap();

    // Request A seals 4 pages (16 + 4*64 = 272 tokens) with positive values.
    let mut seq_a = pool.new_seq();
    let pos_a = Array::from_slice(&vec![0.4f32; 272 * 64], &[1, 1, 272, 64], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    {
        let mut seqs = [&mut seq_a];
        let mut tx = pool.begin_batch_append(&mut seqs, &[272]).unwrap();
        let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &pos_a, k: &pos_a, v: &pos_a }], 0.125, AttnImpl::Exact, ExecMode::Fast).unwrap();
        tx.commit_with_roots(&[&o[0]]).unwrap();
    }
    let a_pages: Vec<u32> = seq_a.blocks()[..4].to_vec();
    for &pid in &a_pages {
        for ev in slot_a.layer_mut(0).unwrap().insert_resident(pid) {
            let raw = pool.extract_sealed_page(0, ev).unwrap();
            arena.spill_page(0, ev, pool.block_generation(ev), &raw.into()).unwrap();
        }
    }
    let (p2, p3) = (a_pages[2], a_pages[3]);
    assert!(slot_a.layer(0).unwrap().is_resident(p2) && slot_a.layer(0).unwrap().is_resident(p3));
    assert_eq!(pool.block_generation(p2), 0);

    // Truncate Request A to 2 sealed pages (144 tokens): frees p2 & p3 (bumps gen 0 -> 1) and prunes LRU.
    seq_a.truncate(144).unwrap();
    let live_a = &seq_a.blocks()[..2];
    slot_a.retain_pages(live_a);
    assert_eq!(pool.block_generation(p2), 1);
    assert_eq!(pool.block_generation(p3), 1);
    assert!(!slot_a.layer(0).unwrap().is_resident(p2) && !slot_a.layer(0).unwrap().is_resident(p3));

    // Subsequent inserts/evictions on slot_a must NEVER spill freed p2/p3 under post-free gen=1.
    for &pid in live_a {
        let evicted = slot_a.layer_mut(0).unwrap().insert_resident(pid);
        assert!(!evicted.contains(&p2) && !evicted.contains(&p3));
    }
    assert!(!arena.has_page(0, p2, 1) && !arena.has_page(0, p3, 1));

    // Request B reallocates freed physical block(s) at gen=1 and seals distinct negative KV data.
    let mut seq_b = pool.new_seq();
    let neg_b = Array::from_slice(&vec![-0.4f32; 272 * 64], &[1, 1, 272, 64], Device::Gpu).unwrap().try_astype(Dtype::F16).unwrap();
    {
        let mut seqs = [&mut seq_b];
        let mut tx = pool.begin_batch_append(&mut seqs, &[272]).unwrap();
        let o = tx.write_and_attend_layer(0, &[SlotQkv { q: &neg_b, k: &neg_b, v: &neg_b }], 0.125, AttnImpl::Exact, ExecMode::Fast).unwrap();
        tx.commit_with_roots(&[&o[0]]).unwrap();
    }
    let reused_pid = seq_b.blocks().iter().copied().find(|&p| p == p2 || p == p3).expect("expected Request B to reallocate a freed block");
    assert_eq!(pool.block_generation(reused_pid), 1);
    assert!(!arena.has_page(0, reused_pid, 1), "SpillArena was poisoned at gen=1 by stale Request A page {reused_pid}");
    assert!(arena.read_page(0, reused_pid, 1).is_none());
    drop((seq_a, seq_b));

    // Part 2: Live serve_with_listener reproducing restore_paged_prefix truncate & release -> reallocate at g+1.
    let run_server = |spill_path: &std::path::Path, requests: &[String]| -> Vec<String> {
        let mut model = crate::paged_kv::build_model(Device::Gpu);
        model.exec_mode = ExecMode::Fast;
        model.attn_impl = AttnImpl::Exact;
        let model = Arc::new(model);
        let tok = Arc::new(crate::paged_kv::build_tokenizer());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let mut scfg = ServeConfig {
            slots: 1,
            ctx_size: 512,
            prefill_chunk: 512,
            paged_kv: true,
            kv_config: KvCacheConfig {
                quant: Some(KvQuant::SealedTq4),
                store_dtype: Some(Dtype::BF16),
                dyadic_sparse: Some(DyadicSparseConfig::new(2)),
                ..KvCacheConfig::default()
            },
            ..ServeConfig::default()
        };
        scfg.persist.kv_spill = KvSpillConfig {
            spill_dir: Some(spill_path.to_path_buf()),
            gpu_pages: Some(2),
            kappa: 2,
            deterministic: true,
            transcode_v2b: true,
            explicit: true,
        };
        let (m2, t2) = (Arc::clone(&model), Arc::clone(&tok));
        let (tx, rx) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || { let _ = serve_with_listener(listener, &m2, &t2, scfg, Some(tx)); });
        let handle = rx.recv_timeout(Duration::from_secs(15)).unwrap();
        let mut texts = Vec::with_capacity(requests.len());
        for prompt in requests {
            let body = format!(r#"{{"model":"rustymetal","prompt":"{prompt}","max_tokens":4,"temperature":0.0,"stream":false}}"#);
            let resp = http_raw(port, &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
            assert!(resp.starts_with("HTTP/1.1 200 OK"), "{resp}");
            let json = rustymetal::json::parse(resp.split("\r\n\r\n").nth(1).unwrap()).unwrap();
            let text = json.get("choices").and_then(|c| c.as_array()).and_then(|a| a.first())
                .and_then(|c| c.get("text")).and_then(rustymetal::json::Json::as_str).unwrap().to_string();
            texts.push(text);
        }
        handle.shutdown();
        let _ = server.join();
        texts
    };

    let shared_prefix = "shared prefix block ".repeat(8); // 160 chars (> 2 sealed pages)
    let req_a = format!("{shared_prefix}{}", "AAAA alpha one two ".repeat(10));
    let req_b = format!("{shared_prefix}{}", "ZZZZ omega nine ten ".repeat(10));
    let req_c = "completely disjoint prompt ".repeat(12);

    let dir_clean = TmpPath::dir("kv-spill-trunc-clean", "slabs");
    let clean_b = run_server(&dir_clean, std::slice::from_ref(&req_b))[0].clone();

    // Server 2: req_a (fills + spills) -> req_b (truncates shared prefix & reallocates at gen+1)
    //        -> req_c (releases slot) -> req_b (reallocates at gen+2). Both req_b runs must match clean_b!
    let dir_reuse = TmpPath::dir("kv-spill-trunc-reuse", "slabs");
    let outs = run_server(&dir_reuse, &[req_a, req_b.clone(), req_c, req_b]);
    assert_eq!(outs[1], clean_b, "post-truncate Request B diverged from clean run (stale Request A spill faulted in)");
    assert_eq!(outs[3], clean_b, "post-release Request B diverged from clean run (stale payload faulted in)");
}

#[cfg(unix)]
mod arena_boundaries;
#[cfg(target_os = "macos")]
mod live_sweep;

#[test]
fn kv_spill_bounded_open_fds_under_stock_ulimit() {
    let dir = TmpPath::dir("spill-fd-cap", "slabs");
    let cfg = KvSpillConfig { spill_dir: Some(dir.to_path_buf()), transcode_v2b: false, ..KvSpillConfig::default() };
    let arena = SpillArena::with_slab_capacity(&cfg, 8192).unwrap();
    let mut rng = Rng::new(26);
    let pages: Vec<_> = (0..48).map(|pid| {
        let page = synthetic_page(&mut rng, 1, 64, false);
        arena.spill_page(0, pid, 0, &page).unwrap();
        assert!(arena.open_fd_count() <= 32);
        page.serialize()
    }).collect();
    let oversized = synthetic_page(&mut rng, 2, 64, false);
    let error = arena.spill_page(0, 48, 0, &oversized).unwrap_err();
    assert!(matches!(error, rustymetal::Error::InvalidArgument(ref msg) if msg == "kv spill record exceeds slab file capacity"));
    assert_eq!(arena.slab_count(), 48);
    for (pid, expected) in pages.iter().enumerate().rev().cycle().take(96) {
        assert_eq!(&arena.read_page(0, pid as u32, 0).unwrap().payload, expected);
        assert!(arena.open_fd_count() <= 32);
    }
    // A slot can arrive at its barrier before another slot with an older queued step.
    arena.dispatch_slot_prefetch(0, 1, vec![(0, 0, 0)]);
    arena.dispatch_slot_prefetch(1, 2, vec![(0, 47, 0)]);
    assert_eq!(arena.await_slot_step_barrier(1, 2)[0].payload, pages[47]);
    assert_eq!(arena.await_slot_step_barrier(0, 1)[0].payload, pages[0]);
}

#[test]
fn kv_spill_truncate_stateless_resets_pi() {
    let mut rt = rustymetal::serve::spill_arena::PagedSpillRuntime::new(1, 2, KvSpillConfig::default()).unwrap();
    for layer in 0..2 {
        let lru = rt.slots[0].layer_mut(layer).unwrap();
        assert_eq!(lru.pi().to_bits(), 0x0000_0000);
        lru.insert_resident(5);
        lru.insert_resident(7);
        lru.set_pi(12.0);
    }
    rt.truncate_stateless(0, &[5]);
    for layer in 0..2 {
        let lru = rt.slots[0].layer(layer).unwrap();
        assert_eq!(lru.pi().to_bits(), 0x0000_0000);
        assert_eq!(lru.resident_pages(), &[5]);
    }
}

#[test]
fn kv_spill_batched_extract_and_upload_matches_single_0ulp() {
    let pool = || PagedKvPool::new_with_config(2, 4, 1, 64, 64, Dtype::F16, Device::Gpu, Some(KvQuant::SealedTq4), false).unwrap();
    let (mut singles, mut batch) = (pool(), pool());
    let mut rng = Rng::new(77);
    let page4 = synthetic_page(&mut rng, 1, 64, false);
    let page2 = transcode_v4_to_v2(&synthetic_page(&mut rng, 1, 64, false)).unwrap();
    let (bytes4, bytes2) = (page4.serialize(), page2.serialize());
    let jobs = [(1, 2, CodeWidth::Two, bytes2.as_slice()), (0, 1, CodeWidth::Four, bytes4.as_slice()),
        (1, 0, CodeWidth::Four, bytes4.as_slice()), (1, 3, CodeWidth::Four, &[][..])];
    for &(layer, pid, width, bytes) in &jobs[..3] {
        singles.upload_sealed_page(layer, pid, width, bytes).unwrap();
    }
    assert_eq!(batch.upload_sealed_pages(&jobs).unwrap(), [true, true, true, false]);
    let reqs = [(1, 2), (0, 1), (1, 0)];
    let raw = batch.extract_sealed_pages(&reqs).unwrap();
    for ((&(l, p), page), expected) in reqs.iter().zip(raw).zip([&page2, &page4, &page4]) {
        assert_eq!(page, singles.extract_sealed_page(l, p).unwrap());
        assert_eq!(&SealedPagePayload::from(page), expected);
    }
}

#[cfg(target_os = "macos")]
#[path = "../cli_suite/tiny_model.rs"]
#[allow(dead_code)]
mod tiny_model;

#[cfg(target_os = "macos")]
#[test]
fn kv_spill_sigterm_graceful_shutdown_unlinks_all_slabs() {
    use std::process::{Child, Command, Stdio};
    use std::time::Instant;

    struct Server(Child);
    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    let dir = TmpPath::dir("spill-sigterm", "run");
    let (model, slabs) = (dir.join("model"), dir.join("slabs"));
    tiny_model::write_tiny_model_with_head_dim(&model, 64);
    let port = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
    let mut child = Server(Command::new("sh").args(["-c", "ulimit -n 256; exec \"$@\"", "serve-test"])
        .arg(env!("CARGO_BIN_EXE_rustymetal")).arg("serve").arg(&model)
        .args(["--paged-kv", "--kv-quant", "tq4", "--attn", "exact", "--slots", "1", "--ctx-size", "512",
            "--kv-gpu-pages", "1", "--port", &port.to_string(), "--kv-spill-dir"])
        .arg(&slabs).stdout(Stdio::null()).spawn().unwrap());
    let deadline = Instant::now() + Duration::from_secs(20);
    while TcpStream::connect(("127.0.0.1", port)).is_err()
        || !http_raw(port, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n").starts_with("HTTP/1.1 200 OK")
    {
        assert!(child.0.try_wait().unwrap().is_none() && Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(20));
    }
    let body = format!(r#"{{"prompt":"{}","max_tokens":1}}"#, "abcd".repeat(80));
    let resp = http_raw(port, &format!("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len()));
    assert!(resp.contains("X-RustyMetal-Kv-Spill: kv_spill;"), "{resp}");
    assert!(std::fs::read_dir(&slabs).unwrap().next().is_some());
    assert!(Command::new("kill").args(["-TERM", &child.0.id().to_string()]).status().unwrap().success());
    let deadline = Instant::now() + Duration::from_secs(10);
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() { break status; }
        assert!(Instant::now() < deadline, "server did not exit after SIGTERM");
        std::thread::sleep(Duration::from_millis(20));
    };
    assert!(status.success(), "{status}");
    assert!(std::fs::read_dir(&slabs).unwrap().next().is_none());
}
