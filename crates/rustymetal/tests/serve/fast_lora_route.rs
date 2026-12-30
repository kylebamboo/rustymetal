use super::{ServerGuard, adapters, base_cfg, build_model, concurrent_requests, request};
use crate::paged_kv::build_tokenizer;
use crate::tmp_path::TmpPath;
use rustymetal::alloc::{kernel_profile, set_kernel_profile};
use rustymetal::nn::{FeedForward, Linear, LlamaModel, Projections};
use rustymetal::serve::paged::PagedEngineState;
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, ServeConfig,
    serve_router_preloaded,
};
use rustymetal::{Array, AttnImpl, Device, Dtype, ExecMode, GgufFormat, GgufWeight, json::Json};
use std::net::TcpListener;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const TOKEN_COUNT: usize = 12;

fn fast_model(wide_gguf: bool) -> LlamaModel {
    let mut model = build_model(Device::Gpu);
    model.exec_mode = ExecMode::Fast;
    model.attn_impl = AttnImpl::Exact;
    if wide_gguf {
        let hidden = model.config.hidden_size;
        let width = 2080;
        let FeedForward::Dense(mlp) = &mut model.layers[0].mlp else {
            panic!("fixture must expose a dense FFN");
        };
        let row_bytes = hidden / 32 * 34;
        let mut raw = vec![0; 2 * width * row_bytes];
        for (row, weight) in [(0, 7u8), (1, 3), (width, 9), (width + 1, 5)] {
            let offset = row * row_bytes;
            raw[offset..offset + 3].copy_from_slice(&[0, 0x30, weight]);
        }
        let w = GgufWeight::from_blocks(&raw, GgufFormat::Q8_0, &[2 * width, hidden], Device::Gpu)
            .unwrap();
        mlp.gate_up = Projections::Fused {
            layer: Linear::Gguf { w, bias: None },
            sizes: vec![width; 2],
        };
        let mut down = vec![0.0; hidden * width];
        down[0] = 0.5;
        down[width + 1] = -0.25;
        let w = Array::from_slice(&down, &[hidden, width], Device::Gpu)
            .unwrap()
            .try_astype(Dtype::BF16)
            .unwrap();
        mlp.down = Linear::Dense { w, bias: None };
    }
    model
}

struct RoutedServer {
    handle: RouterShutdownHandle,
    thread: Option<JoinHandle<rustymetal::Result<()>>>,
}

impl RoutedServer {
    fn start(cfg: ServeConfig, wide_gguf: bool) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (tx, rx) = mpsc::channel();
        let thread = std::thread::spawn(move || {
            let mut entry = ModelEntryConfig::from_serve("fast-lora", None, cfg);
            entry.device = Device::Gpu;
            entry.exec_mode = ExecMode::Fast;
            let pre = PreloadedModel {
                cfg: entry,
                model: fast_model(wide_gguf),
                draft: None,
                tok: build_tokenizer(),
            };
            let cfg = RouterConfig {
                default_model: Some("fast-lora".into()),
                ..Default::default()
            };
            serve_router_preloaded(listener, cfg, vec![pre], vec![], Some(tx))?.1
        });
        Self {
            handle: rx.recv_timeout(Duration::from_secs(10)).unwrap(),
            thread: Some(thread),
        }
    }

    fn batch(&self, prompts: &[&str], routes: &[Option<usize>], profile: bool) -> Vec<Json> {
        self.hold_first_admission(routes.len(), profile);
        let result = concurrent_requests(self.handle.local_addr(), prompts, routes, TOKEN_COUNT);
        self.handle.router().set_step_hook(Arc::new(|_| {}));
        result
    }

    fn hold_first_admission(&self, count: usize, profile: bool) {
        let router = self.handle.router();
        let model = router.get_handle("fast-lora").unwrap();
        let sched = model.loaded().unwrap().sched;
        let armed = AtomicBool::new(true);
        router.set_step_hook(Arc::new(move |_| {
            if armed.swap(false, Ordering::Relaxed) {
                let deadline = Instant::now() + Duration::from_secs(5);
                while model.metrics_snapshot().2.queue_depth < count {
                    assert!(
                        Instant::now() < deadline,
                        "did not queue all {count} requests before admission"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            if profile {
                // Prefills and completions are staggered. Capture only steps with
                // every lane decoding so shorter tail batches cannot change the oracle.
                let ready = sched
                    .slot_snapshots()
                    .iter()
                    .filter(|slot| {
                        slot.is_processing && (1..TOKEN_COUNT - 1).contains(&slot.n_decoded)
                    })
                    .count();
                set_kernel_profile(ready == count);
            }
        }));
    }
}

impl Drop for RoutedServer {
    fn drop(&mut self) {
        self.handle.shutdown();
        let result = self.thread.take().unwrap().join();
        if !std::thread::panicking() {
            result.unwrap().unwrap();
        }
    }
}

struct Profile;

impl Profile {
    fn start() -> Self {
        let _ = kernel_profile();
        Self
    }
}

impl Drop for Profile {
    fn drop(&mut self) {
        set_kernel_profile(false);
        let _ = kernel_profile();
    }
}

fn run(
    wide_gguf: bool,
    orders: &[&[Option<usize>]],
    check_profile: impl Fn(&[(String, usize, f64)]),
) {
    let tmp = TmpPath::dir("fast-lora-route", if wide_gguf { "gguf" } else { "dense" });
    let mut specs = adapters(&tmp);
    if wide_gguf {
        specs.remove(1); // the wide fixture uses attention-only routes
    }
    let mut cfg = base_cfg(1, 384, true);
    cfg.lora = specs;
    let single = ServerGuard::spawn_model(cfg.clone(), move || fast_model(wide_gguf));
    cfg.slots = orders[0].len();
    PagedEngineState::set_test_block_cap(&mut cfg, orders[0].len());
    let grouped = wide_gguf.then(|| RoutedServer::start(cfg.clone(), true));
    let mixed = RoutedServer::start(cfg, wide_gguf);

    for &order in orders {
        let prompts = &["a", "b", "c", "c", "c"][..order.len()];
        let expected: Vec<_> = prompts
            .iter()
            .zip(order)
            .map(|(&prompt, &route)| request(single.addr(), prompt, route, false, TOKEN_COUNT).0)
            .collect();
        // Wide GGUF has distinct one-row and grouped activation schedules. Compare
        // its probabilities against each legacy group at the corresponding row count.
        let grouped_expected = grouped.as_ref().map(|server| {
            let mut start = 0;
            let mut baseline = Vec::new();
            for routes in order.chunk_by(|a, b| a == b) {
                let end = start + routes.len();
                baseline.extend(server.batch(&prompts[start..end], routes, false));
                start = end;
            }
            baseline
        });
        let profile = Profile::start();
        let got = mixed.batch(prompts, order, true);
        let records = kernel_profile();
        assert!(
            !records.is_empty(),
            "must profile decode with every lane active"
        );
        check_profile(&records);
        drop(profile);

        for (slot, (got, want)) in got.iter().zip(&expected).enumerate() {
            let case = format!("wide={wide_gguf}, slot {slot}, routes {order:?}");
            assert_eq!(got.get("tokens"), want.get("tokens"), "{case}");
            let values = |j: &Json| {
                j.get("token_logprobs")
                    .unwrap()
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|p| p.as_f64().unwrap() as f32)
                    .collect::<Vec<_>>()
            };
            let want_probs = grouped_expected
                .as_ref()
                .map_or(want, |grouped| &grouped[slot]);
            reference::check::assert_max_diff_le(&values(got), &values(want_probs), 0.01, &case);
        }
    }
}

#[test]
#[ignore = "run with the exclusive GPU lock and --test-threads=1"]
fn native_paged_bank_routes_mixed_adapters_and_reclaimed_slots() {
    run(
        false,
        &[
            &[None, Some(0), Some(1), Some(2)],
            &[Some(2), Some(1), None, Some(0)],
        ],
        |profile| {
            assert!(
                profile
                    .iter()
                    .any(|(name, count, _)| name == "LoraMoeBankAdd" && *count > 0),
                "mixed decode must execute the packed LoRA projection"
            );
        },
    );
}

#[test]
#[ignore = "run with the exclusive GPU lock and --test-threads=1"]
fn native_paged_wide_gguf_bypasses_bank_with_singleton_base() {
    run(true, &[&[None, Some(0), Some(0)]], |profile| {
        assert!(
            profile
                .iter()
                .any(|(name, count, _)| name == "t1_gguf_qmv_act" && *count > 0),
            "the singleton base slot must retain its fused QMV activation"
        );
        assert!(profile.iter().all(|(name, _, _)| name != "LoraMoeBankAdd"));
    });
}

#[test]
#[ignore = "run with the exclusive GPU lock and --test-threads=1"]
fn native_paged_wide_gguf_bypasses_bank_at_five_attention_only_slots() {
    assert!(
        rustymetal::context().unwrap().caps.simdgroup_f16_f32,
        "fixture requires the five-row fused activation kernel"
    );
    run(
        true,
        &[&[Some(0), Some(0), Some(1), Some(1), Some(1)]],
        |profile| {
            assert!(
                profile
                    .iter()
                    .all(|(name, _, _)| name != "t1_gguf_mm16_act" && name != "LoraMoeBankAdd"),
                "two attention-only groups of 2 and 3 rows must keep their split activation schedule: {profile:?}"
            );
        },
    );
}
