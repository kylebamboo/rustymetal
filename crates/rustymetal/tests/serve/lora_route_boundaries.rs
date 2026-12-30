use super::{ServerGuard, base_cfg, build_model, http_req};
use crate::tmp_path::TmpPath;
use rustymetal::lora::{LoraAdapter, LoraConfig};
use rustymetal::serve::LoraSpec;
use rustymetal::serve::paged::PagedEngineState;
use rustymetal::{Array, Device, json};
use std::net::SocketAddr;
use std::path::Path;
use std::sync::Barrier;

fn adapters(root: &Path) -> Vec<LoraSpec> {
    let model = build_model(Device::Cpu);
    [
        (1, "attn", 0.125),
        (3, "attn+mlp", -0.125),
        (2, "attn", 0.0),
    ]
    .into_iter()
    .enumerate()
    .map(|(id, (rank, targets, gain))| {
        let mut adapter = LoraAdapter::new(
            &model,
            LoraConfig {
                r: rank,
                alpha: rank as f64,
                target_modules: LoraConfig::parse_targets(targets).unwrap(),
                ..LoraConfig::default()
            },
        )
        .unwrap();
        let params = adapter
            .param_names()
            .into_iter()
            .zip(adapter.params())
            .map(|(name, param)| {
                if name.contains("lora_B") {
                    assert_eq!(param.shape()[1], rank);
                    let values: Vec<_> = (0..param.size())
                        .map(|i| (i.wrapping_mul(11) % 7) as f32 * gain)
                        .collect();
                    Array::from_slice(&values, param.shape(), Device::Cpu).unwrap()
                } else {
                    param
                }
            })
            .collect();
        adapter.set_params(params).unwrap();
        let dir = root.join(format!("adapter-{id}"));
        adapter.save(&dir).unwrap();
        LoraSpec {
            path: dir.to_str().unwrap().into(),
            scale: 0.0,
        }
    })
    .collect()
}

fn request(
    addr: SocketAddr,
    prompt: &str,
    adapter: Option<usize>,
    cache: bool,
    count: usize,
) -> (json::Json, u64) {
    let lora = adapter.map_or_else(String::new, |id| {
        format!(r#","lora":[{{"id":{id},"scale":1.0}}]"#)
    });
    let body = format!(
        r#"{{"prompt":"{prompt}","max_tokens":{count},"temperature":0,"logprobs":4,"cache_prompt":{cache}{lora}}}"#
    );
    let (code, raw) = http_req(addr, "POST", "/v1/completions", "", &body);
    assert_eq!(code, 200, "{body}: {raw}");
    let reply = json::parse(&raw).unwrap();
    let choice = &reply.get("choices").unwrap().as_array().unwrap()[0];
    assert_eq!(
        choice.get("finish_reason").and_then(json::Json::as_str),
        Some("length"),
        "{raw}"
    );
    let logprobs = choice.get("logprobs").unwrap();
    assert_eq!(
        logprobs
            .get("token_logprobs")
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        count,
        "{raw}",
    );
    let cached = reply
        .get("usage")
        .unwrap()
        .get("prompt_tokens_details")
        .unwrap()
        .get("cached_tokens")
        .unwrap()
        .as_u64()
        .unwrap();
    (logprobs.clone(), cached)
}

#[test]
fn identical_prompts_keep_lora_namespaces_isolated_and_recover_after_reclaim() {
    let dir = TmpPath::dir("lora-route", "namespace");
    let lora = adapters(&dir);
    // One full page and a live tail per request. Fewer physical pages than the three
    // resident routes need together, with enough space for any single route.
    let prompt = "abcde".repeat(55);
    let routes = [None, Some(0), Some(1), Some(2)];
    for paged in [false, true] {
        let mut cfg = base_cfg(1, 512, paged);
        cfg.lora = lora.clone();
        cfg.prefill_chunk = 64;
        cfg.coop_prefill_chunk = Some(64);
        if paged {
            PagedEngineState::set_test_block_cap(&mut cfg, 4);
        }
        let server = ServerGuard::spawn(Device::Cpu, cfg);
        let addr = server.addr();
        let cold: Vec<_> = routes
            .iter()
            .map(|&route| request(addr, &prompt, route, false, 2).0)
            .collect();
        assert_ne!(cold[0], cold[1], "attention fixture must perturb logits");
        assert_ne!(cold[0], cold[2], "FFN fixture must perturb logits");
        assert_ne!(cold[1], cold[2], "active adapters must be distinguishable");
        assert_eq!(cold[0], cold[3], "zero-delta adapter must preserve logits");

        let mut warmed = Vec::new();
        for (idx, route) in routes.into_iter().enumerate() {
            let (got, hit) = request(addr, &prompt, route, true, 2);
            assert_eq!(
                got, cold[idx],
                "paged={paged}, route={route:?}: cold parity"
            );
            // Earlier cold requests disabled caching. Enabling it must never reuse a peer route.
            assert_eq!(hit, 0, "paged={paged}, first cached request for {route:?}");
            let (got, hit) = request(addr, &prompt, route, true, 2);
            assert_eq!(
                got, cold[idx],
                "paged={paged}, route={route:?}: warm parity"
            );
            assert!(
                hit >= 256 && hit < prompt.len() as u64,
                "paged={paged}, route={route:?}, reuse={hit}"
            );
            warmed.push(hit);
        }
        for idx in [0, 2, 1, 0] {
            let (got, hit) = request(addr, &prompt, routes[idx], true, 2);
            assert_eq!(
                got, cold[idx],
                "paged={paged}: returning to route {:?}",
                routes[idx]
            );
            if paged {
                assert_eq!(
                    hit, 0,
                    "route {:?} must have been evicted under pool pressure",
                    routes[idx]
                );
            } else {
                assert_eq!(
                    hit, warmed[idx],
                    "retained contiguous radix route {:?}",
                    routes[idx]
                );
            }
        }

        if !paged {
            // A one-slot server has six contiguous radix entries. Distinct first
            // tokens prevent reuse while unrelated prompts fill that budget.
            for marker in 'm'..='t' {
                let other = format!("{marker}{prompt}");
                assert_eq!(request(addr, &other, None, true, 2).1, 0);
            }
            let (got, hit) = request(addr, &prompt, Some(0), true, 2);
            assert_eq!(hit, 0, "the old adapter prefix must be evicted");
            assert_eq!(got, cold[1], "rebuild after contiguous radix eviction");
            let (got, hit) = request(addr, &prompt, Some(0), true, 2);
            assert_eq!(hit, warmed[1], "rebuild must publish a replacement prefix");
            assert_eq!(got, cold[1]);
        }
    }
}

#[test]
fn mixed_paged_adapter_requests_match_isolated_slots_across_rerouting() {
    let dir = TmpPath::dir("lora-route", "mixed");
    let specs = adapters(&dir);
    let mut cfg = base_cfg(1, 384, true);
    cfg.lora = specs;
    let single = ServerGuard::spawn(Device::Cpu, cfg.clone());
    cfg.slots = 4;
    PagedEngineState::set_test_block_cap(&mut cfg, 4);
    let mixed = ServerGuard::spawn(Device::Cpu, cfg);
    let prompts = ["apple branch", "pear branch", "plum branch", "lime branch"];
    for order in [
        [None, Some(0), Some(1), Some(2)],
        [Some(2), Some(1), None, Some(0)],
    ] {
        let expected: Vec<_> = prompts
            .iter()
            .zip(order)
            .map(|(&prompt, route)| request(single.addr(), prompt, route, false, 8).0)
            .collect();
        let got = concurrent_requests(mixed.addr(), &prompts, &order, 8);
        assert_eq!(
            got, expected,
            "mixed adapter logprobs for route order {order:?}"
        );
    }
}

fn concurrent_requests(
    addr: SocketAddr,
    prompts: &[&str],
    routes: &[Option<usize>],
    count: usize,
) -> Vec<json::Json> {
    assert_eq!(prompts.len(), routes.len());
    let barrier = Barrier::new(routes.len());
    std::thread::scope(|scope| {
        let jobs: Vec<_> = prompts
            .iter()
            .zip(routes)
            .map(|(&prompt, &route)| {
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    request(addr, prompt, route, false, count).0
                })
            })
            .collect();
        jobs.into_iter().map(|job| job.join().unwrap()).collect()
    })
}

#[cfg(any(target_os = "macos", feature = "cuda"))]
#[path = "fast_lora_route.rs"]
mod fast_lora_route;
