use crate::paged_kv::{build_model, build_tokenizer};
use crate::tmp_path::TmpPath;
use rustymetal::gguf::Gguf;
use rustymetal::kvcache::KvCacheConfig;
use rustymetal::nn::LlamaModel;
use rustymetal::serve::chat::{ChatRenderConfig, ThoughtProtocol};
use rustymetal::serve::engine::{
    GenerationCache, GenerationJob, JobEvent, SharedScheduler, run_engine_loop,
};
use rustymetal::serve::logprobs::SampleExt;
use rustymetal::serve::{ServeProfile, SpecConfig};
use rustymetal::steer::bank::{SUBSPACE_BANK_FORMAT, SubspaceBank, SubspaceOverlay};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{Array, Device, ExecMode, safetensors};
use std::path::Path;
use std::sync::{Arc, mpsc};
use std::thread::JoinHandle;
use std::time::Duration;

struct Engine {
    sched: Arc<SharedScheduler>,
    thread: Option<JoinHandle<rustymetal::Result<()>>>,
}

impl Engine {
    fn start(model: LlamaModel, tok: Tokenizer, chunk: usize, paged: bool, mtp: usize) -> Self {
        let render = Arc::new(ChatRenderConfig::build(&tok, mtp > 0, false, None, None).unwrap());
        let sched = SharedScheduler::new(
            "readout".into(),
            384,
            2,
            8,
            false,
            None,
            mtp > 0,
            model.exec_mode,
            render,
        );
        sched.set_paged_kv(paged);
        let engine_sched = Arc::clone(&sched);
        let thread = std::thread::spawn(move || {
            run_engine_loop(
                &model,
                &tok,
                &engine_sched,
                KvCacheConfig::default(),
                chunk,
                ServeProfile::Auto,
                Some(chunk),
                mtp,
                0.0,
                0.0,
                None,
                SpecConfig {
                    ngram: Some(false),
                    ..Default::default()
                },
            )
        });
        Self {
            sched,
            thread: Some(thread),
        }
    }

    fn enqueue(
        &self,
        prompt: &[u32],
        overlay: &SubspaceOverlay,
        cache: bool,
    ) -> mpsc::Receiver<JobEvent> {
        let (tx, rx) = mpsc::channel();
        let mut ext = SampleExt::default();
        ext.n_probs = Some(4);
        let mut generation_cache = GenerationCache::default();
        generation_cache.subspace = overlay.clone();
        self.sched
            .enqueue(GenerationJob {
                cache: generation_cache,
                req_id: self.sched.alloc_req_id(),
                prompt_tokens: prompt.to_vec(),
                system_prefix_len: 0,
                history_calls: 0,
                explicit_prefix_len: None,
                cache_prompt: cache,
                stream: true,
                protocol: ThoughtProtocol::XmlThink {
                    prefilled_open: false,
                },
                split_reasoning: false,
                max_new: 8,
                loop_guard: None,
                params: Default::default(),
                custom_dry_breakers: false,
                seed: 1,
                stop_strings: Vec::new(),
                grammar: None,
                tools: None,
                ext,
                lora: Default::default(),
                media: Vec::new(),
                audio: Vec::new(),
                cancelled: Arc::default(),
                tx,
            })
            .unwrap();
        rx
    }

    fn run(&self, prompt: &[u32], overlay: &SubspaceOverlay, cache: bool) -> Output {
        let rx = self.enqueue(prompt, overlay, cache);
        let mut tokens = Vec::new();
        let mut text = String::new();
        loop {
            match rx.recv_timeout(Duration::from_secs(20)).unwrap() {
                JobEvent::Admitted { .. } => {}
                JobEvent::Delta {
                    content, logprobs, ..
                } => {
                    text.push_str(&content);
                    for token in logprobs {
                        tokens.push((token.id, token.logprob.to_bits()));
                    }
                }
                JobEvent::Done {
                    reused_tokens,
                    completion_tokens,
                    finish_reason,
                    ..
                } => {
                    return Output {
                        reused_tokens,
                        completion_tokens,
                        finish_reason,
                        text,
                        tokens,
                    };
                }
                JobEvent::Error { code, message } => panic!("engine returned {code}: {message}"),
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.sched.signal_shutdown();
        let joined = self.thread.take().unwrap().join();
        if !std::thread::panicking() {
            joined.unwrap().unwrap();
        }
    }
}

#[derive(Debug)]
struct Output {
    reused_tokens: usize,
    completion_tokens: usize,
    finish_reason: &'static str,
    text: String,
    tokens: Vec<(u32, u32)>,
}

fn subspace(model: &LlamaModel, path: &Path, trunk: bool) -> SubspaceOverlay {
    let width = model.config.hidden_size;
    // An orthonormal coordinate subspace gives an observable LM-head change
    // while leaving several unprojected channels for ordinary generation.
    let rank = width / 2;
    let mut basis = vec![0.0; width * rank];
    for i in 0..rank {
        basis[i * rank + i] = 1.0;
    }
    let tensor = Array::from_slice(&basis, &[width, rank], Device::Cpu).unwrap();
    let size = width.to_string();
    let (hook, tensor_name, layers) = if trunk {
        ("trunk_layers", "subspace.1.layer.0.U", "[0]")
    } else {
        ("readout_post_norm", "subspace.1.readout.U", "[]")
    };
    let manifest = format!(
        r#"[{{"id":1,"name":"projection","rank":{rank},"layers":{layers},"ortho_err_f64":0.0}}]"#
    );
    safetensors::save(
        path,
        &[(tensor_name, &tensor)],
        &[
            ("rustymetal.format", SUBSPACE_BANK_FORMAT),
            ("w0_sha256", &"0".repeat(64)),
            ("hidden_size", &size),
            ("hook_point", hook),
            ("subspaces", &manifest),
        ],
    )
    .unwrap();
    SubspaceBank::load(model, Some(Path::new("fixture.gguf")), path)
        .unwrap()
        .select(&[(1, 1.0)])
        .unwrap()
}

#[test]
fn chunked_cache_hit_replays_the_current_readout_in_both_cache_layouts() {
    let dir = TmpPath::dir("readout-boundaries", "kv");
    let prompt: Vec<_> = "chunked readout cache test "
        .repeat(10)
        .bytes()
        .map(u32::from)
        .collect();
    let off = SubspaceOverlay::default();
    for paged in [false, true] {
        let model = build_model(Device::Cpu);
        let on = subspace(&model, &dir.join("bank.safetensors"), false);
        let engine = Engine::start(model, build_tokenizer(), 48, paged, 0);
        let cold_off = engine.run(&prompt, &off, false);
        let cold_on = engine.run(&prompt, &on, false);
        assert_eq!(cold_off.tokens.len(), 8);
        assert_eq!(cold_on.tokens.len(), 8);
        assert_ne!(
            cold_off.tokens[0], cold_on.tokens[0],
            "fixture readout must change the first distribution"
        );
        for (idx, (overlay, cold)) in [(&off, &cold_off), (&on, &cold_on), (&off, &cold_off)]
            .into_iter()
            .enumerate()
        {
            let warm = engine.run(&prompt, overlay, true);
            assert_eq!(warm.tokens, cold.tokens, "paged={paged}");
            assert_eq!(warm.text, cold.text, "paged={paged}");
            assert_eq!(warm.finish_reason, "length");
            assert_eq!(warm.completion_tokens, 8);
            if idx > 0 {
                assert_eq!(
                    warm.reused_tokens,
                    prompt.len() - 1,
                    "readout must share KV and replay its final prompt token"
                );
            }
        }
    }
}

#[test]
fn rejected_trunk_namespace_leaves_identical_prompt_cache_intact() {
    let dir = TmpPath::dir("readout-boundaries", "trunk-refusal");
    let off = SubspaceOverlay::default();
    let prompt: Vec<_> = "cached context "
        .repeat(19)
        .bytes()
        .map(u32::from)
        .collect();
    for paged in [false, true] {
        let model = build_model(Device::Cpu);
        let trunk = subspace(&model, &dir.join("trunk.safetensors"), true);
        let engine = Engine::start(model, build_tokenizer(), 48, paged, 0);
        let warm = engine.run(&prompt, &off, true);
        assert_eq!(warm.reused_tokens, 0);
        let rx = engine.enqueue(&prompt, &trunk, true);
        assert!(matches!(
            rx.recv_timeout(Duration::from_secs(20)).unwrap(),
            JobEvent::Error { code: 400, message } if message == "subspace: trunk execution is not supported"
        ));
        let retry = engine.run(&prompt, &off, true);
        assert_eq!(retry.reused_tokens, prompt.len() - 1);
        assert_eq!(retry.tokens, warm.tokens);
        assert_eq!(retry.text, warm.text);
    }
}

#[test]
fn chunked_mtp_readout_transition_matches_target_only_tokens() {
    let dir = TmpPath::dir("readout-boundaries", "mtp");
    let path = crate::qwen4_mtp::model_file();
    let off = SubspaceOverlay::default();
    let prompt: Vec<_> = "different scopes across chunked mtp prefill"
        .bytes()
        .map(u32::from)
        .collect();
    let open = || {
        let mut model = Gguf::open(&path, Device::Cpu)
            .unwrap()
            .load_model()
            .unwrap();
        model.exec_mode = ExecMode::Exact;
        assert!(model.qwen4.as_ref().unwrap().mtp.is_some());
        model
    };
    let model = open();
    let on = subspace(&model, &dir.join("bank.safetensors"), false);
    let target = Engine::start(model, crate::qwen4_mtp::tokenizer(), 128, false, 0);
    let mtp = Engine::start(open(), crate::qwen4_mtp::tokenizer(), 8, false, 3);
    let cold_off = target.run(&prompt, &off, false);
    let cold_on = target.run(&prompt, &on, false);
    assert_eq!(cold_off.completion_tokens, 8);
    assert_eq!(cold_on.completion_tokens, 8);
    assert_ne!(cold_off.tokens[0], cold_on.tokens[0]);
    for (idx, (overlay, cold)) in [(&off, &cold_off), (&on, &cold_on), (&off, &cold_off)]
        .into_iter()
        .enumerate()
    {
        let got = mtp.run(&prompt, overlay, true);
        assert_eq!(got.completion_tokens, cold.completion_tokens);
        assert_eq!(got.finish_reason, cold.finish_reason);
        assert_eq!(got.text, cold.text);
        assert_eq!(got.tokens, cold.tokens);
        if idx > 0 {
            assert_eq!(
                got.reused_tokens,
                prompt.len() - 1,
                "MTP state must permit replay across readout scopes"
            );
        }
    }
}
