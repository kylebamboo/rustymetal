use super::fixture::{
    build_chatml_tokenizer, build_tiny_model, join_router, raw_http_headers, spawn_router, tiny_entry_cfg,
    write_tiny_safetensors_dir,
};
use crate::TmpPath;
use rustymetal::json::{self, Json};
use rustymetal::serve::{
    ModelEntryConfig, PreloadedModel, RouterConfig, RouterShutdownHandle, parse_router_config_json,
    serve_router_preloaded,
};
use rustymetal::{Device, Error};
use std::fs;
use std::net::TcpListener;
use std::thread::JoinHandle;

pub(super) struct RouterFixture {
    pub handle: RouterShutdownHandle,
    thread: Option<JoinHandle<()>>,
}

impl RouterFixture {
    pub(super) fn start(config: RouterConfig, preloaded: Vec<PreloadedModel>, unloaded: Vec<ModelEntryConfig>) -> Self {
        let (handle, thread) = spawn_router(config, preloaded, unloaded);
        Self {
            handle,
            thread: Some(thread),
        }
    }

    pub(super) fn request(&self, method: &str, path: &str, headers: &str, body: &str) -> (u16, Json) {
        let (status, _, text) = raw_http_headers(self.handle.local_addr(), method, path, headers, body);
        (
            status,
            json::parse(&text).unwrap_or_else(|err| panic!("{path}: {err}: {text}")),
        )
    }
}

impl Drop for RouterFixture {
    fn drop(&mut self) {
        self.handle.shutdown();
        if let Some(thread) = self.thread.take() {
            if std::thread::panicking() {
                let _ = thread.join();
            } else {
                join_router(thread);
            }
        }
    }
}

pub(super) fn preload(cfg: ModelEntryConfig, seed: u64) -> PreloadedModel {
    PreloadedModel {
        cfg,
        model: build_tiny_model(seed, Device::Cpu),
        draft: None,
        tok: build_chatml_tokenizer(),
    }
}

pub(super) fn assert_error(status_body: (u16, Json), status: u16, kind: &str, diagnostic: &str) {
    let (actual, body) = status_body;
    assert_eq!(actual, status, "{body:?}");
    let error = body.get("error").unwrap();
    assert_eq!(error.get("type").and_then(Json::as_str), Some(kind), "{body:?}");
    let message = error.get("message").and_then(Json::as_str).unwrap();
    assert!(message.contains(diagnostic), "expected {diagnostic:?}, got {message:?}");
}

#[test]
fn router_refuses_invalid_config_fields_and_duplicate_entrypoints() {
    for (input, diagnostic) in [
        (
            r#"{"models":[{"alias":42,"path":"one.gguf"}]}"#,
            "\"alias\" must be a string",
        ),
        (
            r#"{"models":[{"alias":"","path":"one.gguf"}]}"#,
            "alias must not be empty",
        ),
        (
            r#"{"models":[{"path":"one.gguf"},{"alias":"one","path":"two.gguf"}]}"#,
            "duplicate model alias",
        ),
        (
            r#"{"models":[{"alias":"one","path":"one.gguf","slots":-1}]}"#,
            "\"slots\" must be a non-negative integer",
        ),
        (
            r#"{"models":[{"alias":"one","path":"one.gguf","preload":"false"}]}"#,
            "\"preload\" must be a boolean",
        ),
        (r#"{"port":65536,"models":[{"path":"one.gguf"}]}"#, "invalid port 65536"),
        (
            r#"{"memory_budget":"twelve","models":[{"path":"one.gguf"}]}"#,
            "invalid byte size",
        ),
        (
            r#"{"models":[{"alias":"one","alias":"two","path":"one.gguf"}]}"#,
            "duplicate key",
        ),
    ] {
        let err = parse_router_config_json(input).expect_err("invalid models.json was accepted");
        assert!(err.to_string().contains(diagnostic), "{input}: {err:?}");
    }

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let duplicate = tiny_entry_cfg("same", 16, 1);
    let err = serve_router_preloaded(
        listener,
        RouterConfig::default(),
        vec![],
        vec![duplicate.clone(), duplicate],
        None,
    )
    .err()
    .expect("router accepted duplicate entries");
    assert!(matches!(err, Error::InvalidArgument(msg) if msg.contains("duplicate model alias \"same\"")));
}

#[test]
fn router_refusals_preserve_ready_slots_and_allow_corrected_load() {
    let root = TmpPath::dir("rmx_router_boundaries", "fixtures");
    let slots = root.join("slots");
    let files = root.join("retry-model");
    fs::create_dir(&slots).unwrap();
    write_tiny_safetensors_dir(&files, 101);
    let tokenizer = files.join("tokenizer.json");
    let valid_tokenizer = fs::read(&tokenizer).unwrap();
    fs::write(&tokenizer, b"{").unwrap();
    let mut retry = tiny_entry_cfg("retry", 16, 1);
    retry.path = Some(files);

    let mut alpha = tiny_entry_cfg("alpha+lab", 16, 1);
    alpha.serve.persist.slot_save_path = Some(slots.clone());
    let beta = tiny_entry_cfg("beta", 16, 1);
    let config = RouterConfig {
        api_key: Some("router-boundary-key".into()),
        memory_budget_bytes: Some(1 << 30),
        ..RouterConfig::default()
    };
    let router = RouterFixture::start(config, vec![preload(alpha, 19), preload(beta, 23)], vec![retry]);
    let auth = "Authorization: Bearer router-boundary-key\r\n";
    let req = |method: &str, path: &str, body: &str| router.request(method, path, auth, body);

    let prompt = r#"{"model":"alpha+lab","prompt":"seed the slot","max_tokens":1,"temperature":0}"#;
    assert_eq!(req("POST", "/v1/completions", prompt).0, 200);
    let save = |name| {
        let (status, body) = req(
            "POST",
            "/slots/0?model=alpha%2Blab&action=save",
            &format!(r#"{{"filename":"{name}"}}"#),
        );
        assert_eq!(status, 200, "{body:?}");
        let n_saved = body.get("n_saved").and_then(Json::as_u64).unwrap();
        assert!(n_saved > 0);
        fs::read(slots.join(name)).unwrap()
    };
    let live_slot = save("before.bin");
    let before_memory = router.handle.router().memory_used_bytes();
    assert!(before_memory > 0);

    for headers in ["", "Authorization: Bearer wrong\r\nX-API-Key: router-boundary-key\r\n"] {
        assert_error(
            router.request("POST", "/models/unload", headers, r#"{"model":"beta"}"#),
            401,
            "authentication_error",
            "API key",
        );
        assert_error(
            router.request("POST", "/models/load", headers, "{"),
            401,
            "authentication_error",
            "API key",
        );
    }
    assert_eq!(
        router
            .request("GET", "/health", "X-API-Key: router-boundary-key\r\n", "")
            .0,
        200
    );
    for path in ["/models/load", "/v1/models/unload"] {
        for body in [r#"{"model":1}"#, r#"{"model":""}"#, r#"[]"#] {
            assert_error(
                req("POST", path, body),
                400,
                "invalid_request_error",
                "missing string \"model\"",
            );
        }
        assert_error(
            req("POST", path, r#"{"model":"beta","model":"alpha+lab"}"#),
            400,
            "invalid_request_error",
            "duplicate key",
        );
        assert_error(
            req("POST", path, r#"{"model":"unknown"}"#),
            404,
            "model_not_found",
            "unknown model",
        );
    }
    assert_error(
        req("POST", "/models/load", r#"{"model":"retry"}"#),
        500,
        "server_error",
        "failed to load model",
    );

    for (path, body, status, kind, diagnostic) in [
        (
            "/slots/zero?model=alpha%2Blab&action=save",
            "{}",
            400,
            "invalid_request_error",
            "invalid slot id",
        ),
        (
            "/slots/2?model=alpha%2Blab&action=save",
            "{}",
            400,
            "invalid_request_error",
            "slot id 2 out of range",
        ),
        (
            "/slots/0?model=alpha%2Blab&action=save",
            "{",
            400,
            "invalid_request_error",
            "invalid JSON",
        ),
        (
            "/slots/0?model=alpha%2Blab&action=save",
            r#"{"filename":4}"#,
            400,
            "invalid_request_error",
            "missing string \"filename\"",
        ),
        (
            "/slots/0?model=alpha%2Blab&action=restore",
            r#"{"filename":"absent.bin"}"#,
            404,
            "not_found_error",
            "no saved slot file",
        ),
        (
            "/slots/0?model=alpha+lab&action=erase",
            "{}",
            404,
            "model_not_found",
            "alpha lab",
        ),
        (
            "/slots/0?model=alpha%ZZ&action=erase",
            "{}",
            404,
            "model_not_found",
            "alpha%ZZ",
        ),
        ("/slots/0?model=%ff&action=erase", "{}", 404, "model_not_found", "�"),
        (
            "/slots/0?model=alpha%2Blab&action=drop",
            "{}",
            400,
            "invalid_request_error",
            "invalid action",
        ),
    ] {
        assert_error(req("POST", path, body), status, kind, diagnostic);
    }

    let (status, body) = req("GET", "/slots?model=alpha%2Blab&model=beta", "");
    assert_eq!(status, 200);
    let active = body.as_array().unwrap();
    assert_eq!(active.len(), 2);
    assert!(
        active
            .iter()
            .all(|s| s.get("model").and_then(Json::as_str) == Some("alpha+lab"))
    );
    assert!(
        save("after.bin") == live_slot,
        "rejected requests changed slot contents"
    );
    assert_eq!(router.handle.router().memory_used_bytes(), before_memory);

    let health = req("GET", "/health", "");
    assert_eq!(health.1.get("models_ready").and_then(Json::as_u64), Some(2));
    assert_eq!(health.1.get("models_unhealthy").and_then(Json::as_u64), Some(1));
    fs::write(&tokenizer, valid_tokenizer).unwrap();
    let (status, loaded) = req("POST", "/models/load", r#"{"model":"retry"}"#);
    assert_eq!(status, 200, "{loaded:?}");
    assert_eq!(loaded.get("status").and_then(Json::as_str), Some("loaded"));
    let (status, unloaded) = req("POST", "/models/unload", r#"{"model":"retry"}"#);
    assert_eq!(status, 200, "{unloaded:?}");
    assert_eq!(unloaded.get("status").and_then(Json::as_str), Some("unloaded"));
    assert_eq!(
        req("GET", "/health", "").1.get("models_ready").and_then(Json::as_u64),
        Some(2)
    );
}
