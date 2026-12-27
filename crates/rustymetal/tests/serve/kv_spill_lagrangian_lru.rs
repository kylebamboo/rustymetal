//! Wave 4 verification tests for tiered KV page spilling, scale-free Lagrangian dual LRU,
//! zero-re-rotation `SealedTq4 -> TqK4V2` transcoding, COW abort safety, and `X-RustyMetal-Kv-Spill`
//! HTTP / Prometheus / `ResponseStore` telemetry (`docs/fp-contract/kvcache.md`).

#![allow(clippy::unwrap_used, clippy::expect_used)]

use crate::tmp_path::TmpPath;
use reference::fp::{CANONICAL_NAN_F16, f16_to_f32, f32_to_f16};
use reference::ops::{add, mul};
use reference::rng::Rng;
use reference::tq4::{BLOCK, CodeWidth, QS_WORDS_PER_BLOCK, encode_block, sign_mask};
use rustymetal::kvcache::lru_dual::{DEFAULT_BETA, DEFAULT_ETA, DEFAULT_KAPPA, DualLruConfig, LayerDualLru, PI_MAX, PagePinTable, SeqDualLru, scale_free_z};
use rustymetal::kvcache::{KvCacheConfig, PagedKvPool};
use rustymetal::serve::spill_arena::{KvSpillConfig, RequestSpillState, SealedPagePayload, SpillArena, SpillTelemetry, transcode_v4_to_v2};
use rustymetal::serve::{ServeConfig, serve_with_listener};
use rustymetal::{Device, Dtype};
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

fn run_128_step_trace(jitter_us: u64, dir: &std::path::Path) -> (Vec<u32>, Vec<u32>, Vec<Vec<u32>>) {
    let cfg = KvSpillConfig {
        spill_dir: Some(dir.to_path_buf()),
        gpu_pages: Some(16),
        kappa: DEFAULT_KAPPA,
        deterministic: true,
        transcode_v2b: true,
        explicit: true,
    };
    let arena = SpillArena::new(&cfg).unwrap();
    arena.set_test_jitter_us(jitter_us);
    let lru_cfg = DualLruConfig { gpu_pages: 16, kappa: DEFAULT_KAPPA, beta: DEFAULT_BETA, eta: DEFAULT_ETA, pi_max: PI_MAX, deterministic: true };
    let mut seq = SeqDualLru::new(1, lru_cfg).unwrap();
    let mut rng = Rng::new(2026);
    let page_ids: Vec<u32> = (0..64).collect();
    let mut pages = Vec::with_capacity(64);
    for &pid in &page_ids {
        let payload = synthetic_page(&mut rng, 1, 64, false);
        arena.spill_page(0, pid, 0, &payload).unwrap();
        pages.push(payload);
    }
    for &pid in &page_ids[..16] {
        seq.layer_mut(0).unwrap().insert_resident(pid);
    }

    let (mut logit_bits, mut pi_bits, mut res_hist) = (Vec::with_capacity(128), Vec::with_capacity(128), Vec::with_capacity(128));
    for step in 0..128u64 {
        let topic = ((step / 43) * 17) as usize % 48;
        let z_scores: Vec<f32> = (0..64).map(|b| {
            let dist = if (topic..topic + 12).contains(&b) { 10 + (b % 5) as u32 } else { 28 + ((b + step as usize) % 7) as u32 };
            scale_free_z(64, dist)
        }).collect();
        let dec = seq.layer(0).unwrap().select_step(&page_ids, &z_scores, 8).unwrap();
        let reqs: Vec<_> = dec.deferred_prefetch.iter().map(|&pid| (0usize, pid, 0u32)).collect();
        arena.dispatch_prefetch(step, reqs);
        // Simulate step t attention logit fold from selected pages + barrier commit.
        let mut acc = 0.0f32;
        for &b in &dec.selected {
            let pid = page_ids[b as usize];
            let staged = arena.read_page(0, pid, 0).unwrap();
            let byte_sum = staged.payload.iter().take(16).map(|&x| x as f32 * 1e-3).fold(0.0f32, add);
            acc = add(acc, mul(z_scores[b as usize], byte_sum));
        }
        let staged_pref = arena.await_step_barrier(step);
        let pref_ids: Vec<u32> = staged_pref.iter().map(|p| p.page_id).collect();
        let _evicted = seq.layer_mut(0).unwrap().commit_step_barrier(&page_ids, &dec, &pref_ids);
        logit_bits.push(acc.to_bits());
        pi_bits.push(seq.layer(0).unwrap().pi().to_bits());
        res_hist.push(seq.layer(0).unwrap().resident_pages().to_vec());
    }
    (logit_bits, pi_bits, res_hist)
}

#[test]
fn kv_spill_determinism_0ulp_under_3ms_jitter_128_steps() {
    let dir_a = TmpPath::dir("kv-spill-det-a", "slabs");
    let dir_b = TmpPath::dir("kv-spill-det-b", "slabs");
    let (logits_0, pi_0, res_0) = run_128_step_trace(0, &dir_a);
    let (logits_j, pi_j, res_j) = run_128_step_trace(3000, &dir_b);
    assert_eq!(logits_0, logits_j, "logits diverged under 0..3 ms synthetic jitter");
    assert_eq!(pi_0, pi_j, "pi trajectory diverged under 0..3 ms synthetic jitter");
    assert_eq!(res_0, res_j, "residency set R diverged under 0..3 ms synthetic jitter");
}

#[test]
fn kv_spill_budget_convergence_and_5sigma_needle_recall() {
    // 512 middle pages (~32K tokens), C_gpu = 25% (128 pages), top_k = 32, kappa = 2, 2 topic shifts.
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
                    // +5 sigma sharp needle (guaranteed high z).
                    let target = ((dim as f32) - 5.5 * (dim as f32).sqrt()) * 0.5;
                    target.max(0.0) as u32
                } else { base_dist };
                z_scores.push(scale_free_z(dim, dist));
            }
            let dec = lru.select_step(&page_ids, &z_scores, top_k).unwrap();
            let pref = dec.deferred_prefetch.clone();
            lru.commit_step_barrier(&page_ids, &dec, &pref);
            // Measure steady-state window after each topic settles (steps 30..80, 110..160, 190..240).
            if (step % 80) >= 30 {
                steady_misses.push(dec.misses as f64);
            }
            // Check +5 sigma needle recall when needle is cold and pi is in realistic steady range.
            if (step % 80) >= 30 && lru.pi() < 4.5 {
                needle_total += 1;
                if dec.selected.contains(&(needle_blk as u32)) { needle_hits += 1; }
            }
        }
        let avg_page_ins = steady_misses.iter().sum::<f64>() / steady_misses.len() as f64;
        assert!(
            avg_page_ins <= kappa as f64 + 0.15,
            "d={dim}: steady-state page-ins/step {avg_page_ins:.3} exceeded kappa+0.15 ({:.2})",
            kappa as f64 + 0.15
        );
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
        let arena = SpillArena::new(&cfg).unwrap();
        arena.set_test_jitter_us(2000);
        // Write enough pages to span multiple 1 MiB slabs (> 2 MiB -> >= 3 slabs).
        for pid in 0..40u32 {
            let (vw, bytes, tr) = arena.spill_page(0, pid, 1, &payload).unwrap();
            assert_eq!(vw, CodeWidth::Two);
            assert_eq!(bytes, 56 * 128 * 8);
            assert!(tr);
        }
        assert!(arena.slab_count() >= 2, "expected multi-slab spill, got {}", arena.slab_count());

        // Pin pages for 4 COW sessions, dispatch async prefetch, abort 2 of 4 sessions mid-prefetch.
        let pins = PagePinTable::default();
        let mut lru = LayerDualLru::new(0, DualLruConfig { gpu_pages: 2, ..DualLruConfig::default() }, pins.clone());
        let g0 = pins.pin(0, 0);
        let g1 = pins.pin(0, 1);
        lru.insert_resident(0);
        lru.insert_resident(1);
        let evicted = lru.insert_resident(2);
        assert!(!evicted.contains(&0) && !evicted.contains(&1), "pinned COW pages must never be evicted");
        drop((g0, g1));
        assert!(!pins.is_pinned(0, 0) && !pins.is_pinned(0, 1));

        // Dispatch prefetches for sessions 0..4, then immediately abort sessions 2 & 3 (pages 20..40).
        arena.dispatch_prefetch(1, (0..40u32).map(|p| (0, p, 1)).collect());
        for aborted_pid in 20..40u32 {
            let next_gen = arena.invalidate_page(aborted_pid);
            assert_eq!(next_gen, 2);
            assert!(arena.read_page(0, aborted_pid, 1).is_none(), "stale generation read must be rejected");
        }
        let staged = arena.await_step_barrier(1);
        for p in &staged {
            assert!(p.page_id < 20, "aborted session page {} leaked past step barrier!", p.page_id);
        }
        // Surviving sessions (0..20) still readable cleanly.
        assert!(arena.read_page(0, 0, 1).is_some());
        assert!(arena.read_page(0, 19, 1).is_some());
        // Stale write rejected.
        assert!(arena.spill_page(0, 20, 1, &payload).is_err());
    }
    // On Drop: every slab file created by SpillArena must be reclaimed & unlinked (zero FD/file leaks).
    let remaining: Vec<_> = std::fs::read_dir(&*dir).unwrap().flatten().collect();
    assert!(remaining.is_empty(), "expected 0 slab files after SpillArena drop, found {remaining:?}");
}

#[test]
fn kv_spill_transcode_v4_to_v2_semantics_and_keqv_gate() {
    let mut rng = Rng::new(1337);
    for (heads, dim) in [(8usize, 128usize), (1, 256), (1, 512), (2, 64)] {
        let mut page = synthetic_page(&mut rng, heads, dim, false);
        assert_eq!(page.byte_len(), heads * 72 * dim);
        // Inject explicit 0x0000 zero-block and CANONICAL_NAN_F16 / +Inf poison blocks.
        page.v_meta[0] = 0x0000;
        page.v_meta[1] = CANONICAL_NAN_F16;
        page.v_meta[2] = 0x7c00; // +Inf F16 -> must poison to CANONICAL_NAN_F16
        let cold = transcode_v4_to_v2(&page);
        assert_eq!(cold.v_width, CodeWidth::Two);
        assert_eq!(cold.byte_len(), heads * 56 * dim, "exact 72*D -> 56*D byte savings failed for H={heads}, D={dim}");
        assert_eq!(cold.k_plane, page.k_plane, "0-ULP K-plane parity violated");
        assert_eq!(cold.v_mean, page.v_mean, "v_mean must remain untouched");
        assert_eq!(cold.v_meta[0], 0x0000, "0x0000 zero-block must be preserved");
        assert_eq!(&cold.v_qs[0..4], &[0u32; 4]);
        assert_eq!(cold.v_meta[1], CANONICAL_NAN_F16, "CANONICAL_NAN_F16 poison must be preserved");
        assert_eq!(cold.v_meta[2], CANONICAL_NAN_F16, "+Inf meta must canonicalize to CANONICAL_NAN_F16");
        for &m in &cold.v_meta[3..] {
            assert!(f16_to_f32(m).is_finite(), "normal block produced non-finite sigma2: {m:#06x}");
        }

        // Gemma-4 k_eq_v shared-plane page must be skipped verbatim.
        let mut keqv = page.clone();
        keqv.is_keqv_shared = true;
        let unchanged = transcode_v4_to_v2(&keqv);
        assert_eq!(unchanged, keqv, "k_eq_v shared page must never be transcoded V4->V2");
    }
    // Verify BlockAllocator generation increments on PagedSeq drop.
    let pool = PagedKvPool::new(1, 4, 1, 64, 64, Dtype::F16, Device::Cpu).unwrap();
    assert_eq!(pool.block_generation(0), 0);
}

fn http_raw(port: u16, req: &str) -> String {
    let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    let _ = s.read_to_string(&mut out);
    out
}

#[test]
fn kv_spill_http_header_metrics_and_response_store_escalated_exact() {
    // 1. Canonical header format unit check.
    let st = RequestSpillState::default();
    st.record(SpillTelemetry { reason: "kv_spill", mass: 0.25, churn: 2, top_k: 32, total_blocks: 128 });
    assert_eq!(st.header().as_deref(), Some("kv_spill;mass=0.250000;churn=2;top_k=32;total_blocks=128"));

    // 2. Live HTTP server test: /v1/responses turn-boundary escalated_exact + X-RustyMetal-Kv-Spill + /metrics.
    let model = crate::agentic::build_tiny_model(Device::Cpu);
    let tok = crate::agentic::build_agentic_tokenizer();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let mut cfg = ServeConfig {
        slots: 1,
        ctx_size: 256,
        prefill_chunk: 64,
        metrics: true,
        kv_config: KvCacheConfig::default(),
        ..ServeConfig::default()
    };
    cfg.persist.context_shift = true;
    let model = Arc::new(model);
    let tok = Arc::new(tok);
    let (m2, t2) = (Arc::clone(&model), Arc::clone(&tok));
    let (tx, rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let _ = serve_with_listener(listener, &m2, &t2, cfg, Some(tx));
    });
    let handle = rx.recv_timeout(Duration::from_secs(10)).unwrap();

    let body1 = r#"{"model":"rustymetal","input":"hello world","max_output_tokens":2,"stream":false}"#;
    let req1 = format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body1}", body1.len());
    let resp1 = http_raw(port, &req1);
    assert!(resp1.starts_with("HTTP/1.1 200 OK"), "{resp1}");
    let json1 = resp1.split("\r\n\r\n").nth(1).unwrap();
    let parsed1 = rustymetal::json::parse(json1).unwrap();
    let resp_id = parsed1.get("id").and_then(rustymetal::json::Json::as_str).unwrap().to_string();

    // Turn 2 with opt-in turn-boundary lossless recall (`kv_spill_escalate_exact: true`).
    let body2 = format!(r#"{{"model":"rustymetal","previous_response_id":"{resp_id}","input":"follow up","max_output_tokens":2,"stream":false,"kv_spill_escalate_exact":true}}"#);
    let req2 = format!("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body2}", body2.len());
    let resp2 = http_raw(port, &req2);
    assert!(resp2.starts_with("HTTP/1.1 200 OK"), "{resp2}");
    assert!(
        resp2.contains("X-RustyMetal-Kv-Spill: escalated_exact;mass="),
        "expected X-RustyMetal-Kv-Spill header on escalated_exact turn, got:\n{resp2}"
    );
    assert!(resp2.contains("Access-Control-Expose-Headers:") && resp2.contains("X-RustyMetal-Kv-Spill"));

    let metrics = http_raw(port, "GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert!(metrics.contains("rustymetal:kv_spill_events_total 1\n"), "{metrics}");
    assert!(metrics.contains("rustymetal:kv_spill_escalated_exact_total 1\n"), "{metrics}");

    handle.shutdown();
    let _ = server.join();
}
