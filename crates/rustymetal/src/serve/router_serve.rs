//! Multi-model router server entrypoints (one shared GPU coordinator loop): binding, preloading,
//! the accept loop and per-connection routing of requests to the model they name.

#[allow(clippy::wildcard_imports)]
use super::*;

/// Handle capable of cleanly stopping a running multi-model router server.
#[derive(Clone)]
pub struct RouterShutdownHandle {
    addr: SocketAddr,
    router: Arc<Router>,
}

impl RouterShutdownHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn router(&self) -> &Arc<Router> {
        &self.router
    }

    pub fn shutdown(&self) {
        self.router.signal_shutdown();
        ingress::wake_listener(self.addr);
    }
}

/// Forced GGUF embeddings checked before binding the router listener.
#[doc(hidden)]
pub type RouterEmbedHeaders = std::collections::HashMap<String, crate::gguf::GgufHeaderPlan>;

#[doc(hidden)]
pub fn precheck_router_embed(models: &[ModelEntryConfig]) -> Result<RouterEmbedHeaders> {
    let mut headers = RouterEmbedHeaders::new();
    for entry in models.iter().filter(|entry| entry.offload.offload_embed) {
        crate::offload::cli::validate_embed_cli(
            &entry.offload, !crate::filemap::map_weight_files(), entry.device == crate::Device::Cpu, entry.serve.fuse_adapter.is_some(),
        ).map_err(|msg| Error::InvalidArgument(msg.into()))?;
        let path = entry.path.as_deref().ok_or_else(|| Error::InvalidArgument(crate::gguf::EMBED_REQUIRES_GGUF.into()))?;
        let header = crate::gguf::GgufHeaderPlan::read(path, &entry.offload)?;
        if entry.preload {
            headers.insert(entry.alias.clone(), header);
        }
    }
    Ok(headers)
}

/// Bind `cfg.host:cfg.port` and run the multi-model router until shutdown.
pub fn serve_router_blocking(cfg: RouterConfig, models: Vec<ModelEntryConfig>) -> Result<()> {
    let headers = precheck_router_embed(&models)?;
    serve_router_blocking_checked(cfg, models, headers)
}

#[doc(hidden)]
pub fn serve_router_blocking_checked(cfg: RouterConfig, models: Vec<ModelEntryConfig>, headers: RouterEmbedHeaders) -> Result<()> {
    router::check_unique_aliases(&models)?;
    cfg.validate()?;
    models.iter().try_for_each(ModelEntryConfig::validate_loop_guard_startup)?;
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("bind {bind_addr}: {e}")))?;
    let local = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    eprintln!(
        "rustymetal serve (router) listening on http://{local} (models={}, memory_budget={:.2} GiB, auto_load={})",
        models.len(),
        cfg.resolved_memory_budget() as f64 / (1u64 << 30) as f64,
        cfg.auto_load,
    );
    let (_handle, res) = serve_router_with_checked_listener(listener, cfg, models, None, headers)?;
    res
}

/// Run the multi-model router on an already-bound [`TcpListener`], loading any `preload: true`
/// models from disk before accepting traffic.
pub fn serve_router_with_listener(
    listener: TcpListener,
    cfg: RouterConfig,
    models: Vec<ModelEntryConfig>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    let headers = precheck_router_embed(&models)?;
    serve_router_with_checked_listener(listener, cfg, models, on_ready, headers)
}

pub(super) fn serve_router_with_checked_listener(
    listener: TcpListener, cfg: RouterConfig, models: Vec<ModelEntryConfig>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>, mut headers: RouterEmbedHeaders,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    router::check_unique_aliases(&models)?;
    cfg.validate()?;
    models.iter().try_for_each(ModelEntryConfig::validate_loop_guard_startup)?;
    let router = Router::new(cfg, models);
    let mut initial = Vec::new();
    let mut used = 0u64;
    let profile_path = crate::preflight::autotune::default_tune_profile_path();
    for h in router.handles() {
        if !h.cfg.preload {
            continue;
        }
        let avail = router.memory_budget_bytes.saturating_sub(used);
        let checked = headers.remove(h.alias());
        let prepared = loader::prepare_model_admission_with_header(&h.cfg, profile_path.as_deref(), checked)?;
        let plan = prepared.for_budget(Some(router.memory_budget_bytes), used, router.host_limit_override())?;
        if used > router.memory_budget_bytes || !plan.fits(avail) {
            let eff_budget = plan.effective_limit(avail);
            return Err(Error::InvalidArgument(format!(
                "preload model {:?} ({:.2} GiB) exceeds router memory budget ({:.2} GiB)",
                h.alias(),
                plan.total_bytes as f64 / (1u64 << 30) as f64,
                eff_budget as f64 / (1u64 << 30) as f64,
            )));
        }
        let cap = plan.effective_limit(avail);
        let bundle = loader::load_admitted_model_bundle(&h.cfg, plan, &router)?;
        if bundle.model.host_only_embed_owned_bytes() != 0 && bundle.memory_bytes > cap {
            return Err(Error::InvalidArgument(format!(
                "preload model {:?} requires {} bytes with owned host embedding, exceeding admission budget {cap} bytes",
                h.alias(), bundle.memory_bytes,
            )));
        }
        used = used.saturating_add(bundle.memory_bytes);
        initial.push((h.alias().to_string(), bundle));
    }
    serve_router_inner(listener, router, initial, on_ready)
}

/// Run the multi-model router with pre-loaded in-memory [`LlamaModel`]s (plus optional unloaded
/// [`ModelEntryConfig`]s for dynamic load/unload testing).
pub fn serve_router_preloaded(
    listener: TcpListener,
    cfg: RouterConfig,
    preloaded: Vec<PreloadedModel>,
    extra_unloaded: Vec<ModelEntryConfig>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    let mut all_cfgs: Vec<ModelEntryConfig> = preloaded.iter().map(|p| p.cfg.clone()).collect();
    all_cfgs.extend(extra_unloaded);
    router::check_unique_aliases(&all_cfgs)?;
    cfg.validate()?;
    let router = Router::new(cfg, all_cfgs);
    let mut initial = Vec::with_capacity(preloaded.len());
    for p in preloaded {
        let alias = p.cfg.alias.clone();
        let mmproj_bytes = loader::mmproj_file_bytes(&p.cfg)?;
        let bundle = loader::build_loaded_bundle(
            &p.cfg,
            p.model,
            p.draft,
            (p.tok, mmproj_bytes),
            router.cfg.api_key.clone(),
            router.cfg.metrics,
            router.wake_hook(),
            router.watcher(),
        )?;
        initial.push((alias, bundle));
    }
    serve_router_inner(listener, router, initial, on_ready)
}

fn serve_router_inner(
    listener: TcpListener,
    router: Arc<Router>,
    initial: Vec<(String, router::LoadedBundle)>,
    on_ready: Option<mpsc::Sender<RouterShutdownHandle>>,
) -> Result<(RouterShutdownHandle, Result<()>)> {
    let addr = listener.local_addr().map_err(|e| Error::Io(format!("local_addr: {e}")))?;
    let handle = RouterShutdownHandle { addr, router: Arc::clone(&router) };
    let sizing = IngressSizing::for_router(
        router
            .handles()
            .iter()
            .map(|h| (h.cfg.serve.slots, h.cfg.max_queue_depth)),
    );
    let spec = IngressSpec {
        sizing,
        write_timeout: Duration::from_secs(30),
        ingress_full_error: (429, "rate_limit_error", "too many concurrent HTTP connections"),
    };
    let ingress_handler = RouterIngress { router: &router };

    let engine_res = std::thread::scope(|scope| {
        if let Some(watcher) = router.watcher() {
            let r_watch = Arc::clone(&router);
            scope.spawn(move || watcher.run_loop(|| r_watch.is_shutdown()));
        }
        let queues = ingress::spawn_dual_lane(scope, listener, spec, &ingress_handler);

        let res = coordinator::run_router_loop(&router, initial, || {
            if let Some(tx) = on_ready {
                let _ = tx.send(handle.clone());
            }
        });
        router.signal_shutdown();
        queues.close();
        ingress::wake_listener(addr);
        res
    });
    Ok((handle, engine_res))
}

struct RouterIngress<'a> {
    router: &'a Arc<Router>,
}

impl IngressHandler for RouterIngress<'_> {
    fn is_shutdown(&self) -> bool {
        self.router.is_shutdown()
    }

    fn read_timeout(&self) -> Duration {
        self.router.request_read_timeout()
    }

    fn check_auth(&self, req: &HttpRequest) -> bool {
        check_auth(req, self.router.cfg.api_key.as_deref())
    }

    fn classify(&self, method: &str, path: &str) -> Lane {
        ingress::classify_decoder_lane(method, path)
    }

    fn handle_control(&self, stream: &mut TcpStream, req: HttpRequest) {
        handle_router_control(stream, &req, self.router);
    }

    fn handle_generation(&self, stream: &mut TcpStream, req: HttpRequest) {
        handle_router_generation(stream, &req, self.router);
    }

    fn on_generation_full(&self, stream: &mut TcpStream, req: &HttpRequest) {
        ingress::write_lane_full_429(stream, &req.path, "router generation queue is full");
    }
}

fn query_model_param(query: &str) -> Option<String> {
    query
        .split('&')
        .filter_map(|kv| kv.split_once('='))
        .find(|(k, _)| *k == "model")
        .map(|(_, v)| form_decode(v))
}

/// Decode a query-string value: `+` is a space and `%XX` a byte; malformed escapes stay as they
/// are, and invalid UTF-8 is replaced.
fn form_decode(v: &str) -> String {
    let b = v.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        let hex = |c: u8| (c as char).to_digit(16);
        match b[i] {
            b'+' => out.push(b' '),
            b'%' if i + 2 < b.len() => match (hex(b[i + 1]), hex(b[i + 2])) {
                (Some(h), Some(l)) => {
                    out.push((h * 16 + l) as u8);
                    i += 2;
                }
                _ => out.push(b'%'),
            },
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn resolve_ready_from_body(
    router: &Arc<Router>,
    req: &HttpRequest,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    resolve_ready_from_json(router, &parse_json_body(req)?)
}

fn resolve_ready_from_json(
    router: &Arc<Router>,
    root: &Json,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    let handle = router.resolve_model(root.get("model").and_then(Json::as_str))?;
    router.acquire_ready(&handle)
}

fn resolve_ready_from_query(
    router: &Arc<Router>,
    req: &HttpRequest,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    let requested = query_model_param(&req.query);
    let handle = router.resolve_model(requested.as_deref())?;
    router.acquire_ready(&handle)
}

fn handle_router_control(stream: &mut TcpStream, req: &HttpRequest, router: &Arc<Router>) {
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health" | "/v1/health") => router.handle_health(stream),
        ("GET", "/v1/models" | "/models") => {
            let body = router.render_v1_models_json();
            let _ = write_json(stream, 200, &body);
        }
        ("POST", "/models/load" | "/v1/models/load") => router.handle_model_lifecycle(stream, req, true),
        ("POST", "/models/unload" | "/v1/models/unload") => router.handle_model_lifecycle(stream, req, false),
        ("GET", "/props") => match resolve_ready_from_query(router, req) {
            Ok(lh) => {
                let body = sampling::format_props_json(&lh.sched);
                let _ = write_json(stream, 200, &body);
            }
            Err((code, kind, msg)) => {
                let _ = write_error(stream, code, kind, &msg);
            }
        },
        ("GET", "/slots") => {
            let filter = query_model_param(&req.query);
            let mut items = Vec::new();
            for h in router.handles() {
                if let Some(f) = filter.as_deref()
                    && h.alias() != f
                {
                    continue;
                }
                let Some(lh) = h.loaded() else { continue };
                for s in lh.sched.slot_snapshots() {
                    let task = s.req_id.map_or_else(|| "null".into(), |id| id.to_string());
                    items.push(format!(
                        "{{\"model\":{},\"id\":{},\"is_processing\":{},\"id_task\":{task},\"n_ctx\":{},\"n_past\":{},\"n_decoded\":{},\"rewind_ring_entries\":{},\"rewind_ring_cap\":{},\"rewind_ring_bytes\":{},\"rewind_ring_hits\":{},\"rewind_anchor_tokens\":{}}}",
                        json_quote(h.alias()),
                        s.id, s.is_processing, s.n_ctx, s.n_past, s.n_decoded,
                        s.rewind_ring_entries, s.rewind_ring_cap, s.rewind_ring_bytes,
                        s.rewind_ring_hits, s.rewind_anchor_tokens
                    ));
                }
            }
            let _ = write_json(stream, 200, &format!("[{}]", items.join(",")));
        }
        ("GET" | "POST", "/lora-adapters" | "/v1/lora-adapters") => match resolve_ready_from_query(router, req) {
            Ok(lh) => lora_set::handle_lora_adapters(stream, req, &lh.sched),
            Err((code, kind, msg)) => {
                let _ = write_error(stream, code, kind, &msg);
            }
        },
        ("POST", "/v1/messages/count_tokens" | "/messages/count_tokens") => {
            let res = resolve_ready_without_video(router, req, false)
                .and_then(|lh| anthropic::handle_count_tokens(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses/input_tokens" | "/responses/input_tokens") => {
            let res = resolve_ready_without_video(router, req, false)
                .and_then(|lh| responses::handle_input_tokens(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/tokenize") => {
            let res = resolve_ready_from_body(router, req)
                .and_then(|lh| tokenize::handle_tokenize(stream, req, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/detokenize") => {
            let res = resolve_ready_from_body(router, req)
                .and_then(|lh| tokenize::handle_detokenize(stream, req, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/apply-template") => {
            let res = resolve_ready_from_body(router, req)
                .and_then(|lh| tokenize::handle_apply_template(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET", "/metrics") => {
            let handles = router.handles();
            let loaded_pairs: Vec<(String, Option<router::LoadedHandle>, &'static str, bool, u64)> = handles
                .iter()
                .map(|h| {
                    let st = h.state();
                    (h.alias().to_string(), h.loaded(), st.as_str(), st.is_healthy(), h.memory_bytes())
                })
                .collect();
            let refs: Vec<(String, Option<&SharedScheduler>, &'static str, bool, u64)> = loaded_pairs
                .iter()
                .map(|(a, lh, st, ok, mem)| (a.clone(), lh.as_ref().map(|x| x.sched.as_ref()), *st, *ok, *mem))
                .collect();
            metrics::handle_router_metrics(
                stream,
                router.cfg.metrics,
                router.memory_used_bytes(),
                router.memory_budget_bytes,
                &refs,
            );
        }
        ("GET", "/api/version") => ollama::handle_version(stream),
        ("GET", "/api/tags") => ollama::handle_router_tags(stream, router),
        ("GET", "/api/ps") => ollama::handle_router_ps(stream, router),
        ("POST", p) if p.starts_with("/slots/") => {
            let res = resolve_ready_from_query(router, req)
                .and_then(|lh| slot_store::handle_slot_action(stream, req, &lh.sched, &p["/slots/".len()..]));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("GET" | "POST", _) => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
        _ => {
            let _ = write_error(stream, 405, "invalid_request_error", &format!("unsupported method {}", req.method));
        }
    }
}

fn resolve_ready_without_video(
    router: &Arc<Router>, req: &HttpRequest, require_generation: bool,
) -> std::result::Result<router::LoadedHandle, (u16, &'static str, String)> {
    let root = parse_json_body(req)?;
    let loaded = resolve_ready_from_json(router, &root)?;
    if require_generation && loaded.sched.embeddings_only() {
        return Err((400, "invalid_request_error", EMBEDDINGS_ONLY_REFUSAL.into()));
    }
    if media::has_encoded_video(&root) {
        return Err((400, "invalid_request_error", media::VIDEO_SLOT_ERROR.into()));
    }
    Ok(loaded)
}

fn handle_router_generation(stream: &mut TcpStream, req: &HttpRequest, router: &Arc<Router>) {
    match (req.method.as_str(), req.path.as_str()) {
        ("POST", "/v1/embeddings" | "/embeddings") => {
            let res = resolve_ready_from_body(router, req)
                .and_then(|lh| embed::handle_embeddings(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/rerank" | "/rerank") => {
            let res = resolve_ready_without_video(router, req, true)
                .and_then(|lh| embed::handle_rerank(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", wire::MESSAGES_V1 | wire::MESSAGES_ALIAS) => {
            let res = resolve_ready_without_video(router, req, true)
                .and_then(|lh| anthropic::handle_messages(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                anthropic::write_anthropic_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/chat/completions" | "/chat/completions") => {
            let res = resolve_ready_without_video(router, req, true)
                .and_then(|lh| openai::handle_chat_completions(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/responses" | "/responses") => {
            let res = resolve_ready_without_video(router, req, true)
                .and_then(|lh| responses::handle_responses(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/v1/completions" | "/completions" | "/completion") => {
            let res = resolve_ready_without_video(router, req, true)
                .and_then(|lh| openai::handle_raw_completions(stream, req, &lh.sched, &lh.tok));
            if let Err((code, kind, msg)) = res {
                let _ = write_error(stream, code, kind, &msg);
            }
        }
        ("POST", "/api/chat") => match resolve_ready_without_video(router, req, true) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_chat(stream, req, &lh.sched, &lh.tok) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/generate") => match resolve_ready_without_video(router, req, true) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_generate(stream, req, &lh.sched, &lh.tok) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/embed") => match resolve_ready_without_video(router, req, false) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_embed(stream, req, &lh.sched, &lh.tok, false) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        ("POST", "/api/embeddings") => match resolve_ready_without_video(router, req, false) {
            Ok(lh) => {
                if let Err((code, msg)) = ollama::handle_embed(stream, req, &lh.sched, &lh.tok, true) {
                    ollama::write_ollama_error(stream, code, &msg);
                }
            }
            Err((code, _, msg)) => ollama::write_ollama_error(stream, code, &msg),
        },
        _ => {
            let _ = write_error(stream, 404, "not_found_error", &format!("unknown endpoint {}", req.path));
        }
    }
}
