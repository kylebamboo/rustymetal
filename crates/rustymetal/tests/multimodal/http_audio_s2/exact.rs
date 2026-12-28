//! Observe the real scheduler's pre-sampling bits on stateful Slice 2 turns.

use super::audio_fixture::{b64_bytes, build_chat_omni_tokenizer, build_tiny_causal, http_req};
use super::fixture::{
    MESSAGES, RESPONSES, Server, audio, audio_url, config, model, output_text, request, success,
};
use super::{SAMPLES, Sample};
use crate::Device;
use crate::audio::encode_pcm16_wav_16k;
use crate::json::{Json, parse};
use crate::nn::LlamaModel;
use crate::serve::media::splice_kind;
use crate::serve::{ModelEntryConfig, PreloadedModel, RouterConfig, serve_router_preloaded};
use crate::vision::media::MediaStore;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};

thread_local! {
    static CACHE_BOUNDARIES: std::cell::RefCell<Option<mpsc::Sender<Option<usize>>>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(super) fn observe_cache_boundary(boundary: Option<usize>) {
    CACHE_BOUNDARIES.with_borrow(|sink| {
        if let Some(tx) = sink {
            let _ = tx.send(boundary);
        }
    });
}

fn router(gpu: LlamaModel) -> (Server, mpsc::Receiver<Sample>) {
    let (server, samples, _) = router_with_renderer(gpu, true);
    (server, samples)
}

fn router_with_renderer(
    gpu: LlamaModel,
    jinja: bool,
) -> (Server, mpsc::Receiver<Sample>, mpsc::Receiver<Option<usize>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let (tx, rx) = mpsc::channel();
    let (sample_tx, sample_rx) = mpsc::channel();
    let (cache_tx, cache_rx) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        SAMPLES.set(Some(sample_tx));
        CACHE_BOUNDARIES.set(Some(cache_tx));
        let entries = [
            ("audio", gpu),
            ("text", build_tiny_causal(Device::Cpu, Some(128))),
        ]
        .into_iter()
        .map(|(alias, model)| {
            let mut cfg = config(128);
            cfg.jinja = jinja;
            cfg.chat_template = Some(
                concat!(
                    "{% for m in messages %}{{ m.role }} ",
                    "{% if m.content is string %}{{ m.content }}",
                    "{% else %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endif %}",
                    "{% endfor %}{% if add_generation_prompt %} assistant{% endif %}",
                )
                .into(),
            );
            PreloadedModel {
                cfg: ModelEntryConfig::from_serve(
                    alias,
                    Some(PathBuf::from(format!("/virtual/{alias}"))),
                    cfg,
                ),
                model,
                draft: None,
                tok: build_chat_omni_tokenizer(),
            }
        })
        .collect();
        let (_, result) = serve_router_preloaded(
            listener,
            RouterConfig::default(),
            entries,
            Vec::new(),
            Some(tx),
        )
        .unwrap();
        result.unwrap();
    });
    let shutdown = rx.recv().unwrap();
    (
        Server(
            shutdown.local_addr(),
            Box::new(move || shutdown.shutdown()),
            Some(thread),
        ),
        sample_rx,
        cache_rx,
    )
}

fn cold_model(device: Device, dir: &Path) -> LlamaModel {
    let mut model = model(device, dir, false);
    let (_, pad, _) = model.media.as_ref().unwrap().audio_marker_ids().unwrap();
    model.media = Some(Arc::new(MediaStore::new(pad, 0)));
    crate::audio::attach(
        &mut model,
        &build_chat_omni_tokenizer(),
        &dir.join(format!("audio-{device:?}.gguf")),
        crate::ExecMode::Exact,
    )
    .unwrap();
    model
}

fn direct(
    model: &LlamaModel,
    store: &MediaStore,
    prompt_text: &str,
    wavs: &[&[u8]],
    out: &mut Vec<Sample>,
) {
    let tok = build_chat_omni_tokenizer();
    let mut clips = Vec::new();
    let mut ids = Vec::new();
    for wav in wavs {
        let (mut pend, clip_ids) = store.prepare_audio(wav).unwrap();
        store.ensure_audio(&mut pend).unwrap();
        clips.push(pend);
        ids.push(clip_ids);
    }
    let mut prompt = tok.encode(prompt_text, false).unwrap();
    splice_kind(
        &mut prompt,
        store.audio_marker_ids().unwrap().1,
        &ids,
        &mut [],
        "audio",
        "audio clips",
    )
    .unwrap();
    let mut cache = model.new_cache();
    let greedy = crate::random::SamplerChainParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut state = crate::random::SamplerState::new(&greedy, Default::default(), &prompt);
    for _ in 0..4 {
        let logits = model.forward(&prompt, &mut cache, true).unwrap();
        let token = reference::sampler::sample_token(
            &logits.to_vec().unwrap(),
            &greedy,
            &mut state,
            [0; 2],
        )
        .unwrap();
        out.push(Sample {
            logits: logits.to_bits().unwrap(),
            token,
        });
        if token == tok.token_to_id("<|im_end|>").unwrap() {
            break;
        }
        prompt = vec![token];
    }
}

#[test]
fn audio_history_cold_tool_replay_exact_cpu_gpu_and_routed_props() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "cold_exact");
    let gpu = cold_model(Device::Gpu, &dir);
    let gpu_store = gpu.media.as_ref().unwrap().clone();
    let cpu = cold_model(Device::Cpu, &dir);
    let cpu_store = cpu.media.as_ref().unwrap();
    let marker = cpu_store.audio_prompt_marker().unwrap();
    let wav = encode_pcm16_wav_16k(&[0.25; 1600]);
    let (reserved, _) = gpu_store.prepare_audio(&wav).unwrap();
    let handle = reserved.handle;
    let clip = audio(&b64_bytes(&wav));
    let first = format!(
        r#"{{"model":"audio","input":[{{"type":"function_call_output","call_id":"call","output":[{clip},{{"type":"text","text":"hello"}}]}}],"store":true,"max_output_tokens":4,"temperature":0,"cache_prompt":false}}"#
    );
    let oracle_dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "cold_oracle");
    let direct_gpu = cold_model(Device::Gpu, &oracle_dir);
    let (server, samples) = router(gpu);
    let res = success(&server, RESPONSES, &first);
    let first_samples = samples.try_iter().collect::<Vec<_>>();
    let first_prompt = format!("tool {marker}hello assistant");
    let mut direct_first = Vec::new();
    direct(&cpu, cpu_store, &first_prompt, &[&wav], &mut direct_first);
    assert_eq!(first_samples, direct_first);
    assert!(first_samples.len() >= 2);

    // Populate a different handle in the zero-budget projector store. With no KV
    // prefix caching the prior entry is now evictable, while Responses owns its WAV.
    let (mut other, _) = gpu_store
        .prepare_audio(&encode_pcm16_wav_16k(&[0.5; 1600]))
        .unwrap();
    gpu_store.ensure_audio(&mut other).unwrap();
    assert!(
        gpu_store.get(handle).is_err(),
        "projected audio was still resident"
    );

    let text = output_text(RESPONSES, &res);
    let id = res.get("id").and_then(Json::as_str).unwrap();
    let replay_prompt = format!("tool {marker}helloassistant {text}user world assistant");
    let mut expected = Vec::new();
    let mut gpu_expected = Vec::new();
    direct(&cpu, cpu_store, &replay_prompt, &[&wav], &mut expected);
    direct(
        &direct_gpu,
        direct_gpu.media.as_ref().unwrap(),
        &replay_prompt,
        &[&wav],
        &mut gpu_expected,
    );
    assert_eq!(
        expected, gpu_expected,
        "direct T2 logits and greedy IDs must match at 0 ULP"
    );

    let follow = format!(
        r#"{{"model":"audio","input":"world","previous_response_id":"{id}","store":false,"max_output_tokens":4,"temperature":0,"cache_prompt":false,"stream":true}}"#
    );
    let (status, body) = http_req(server.0, "POST", RESPONSES, &follow);
    assert_eq!(status, 200, "{body}");
    assert_eq!(
        samples.try_iter().collect::<Vec<_>>(),
        expected,
        "cold replay pre-sampling logits and greedy IDs at 0 ULP"
    );
    assert!(
        gpu_store.get(handle).is_ok(),
        "full WAV replay should recreate the projected rows"
    );
    assert_eq!(
        body.lines()
            .filter(|line| matches!(
                *line,
                "event: response.completed" | "event: response.incomplete"
            ))
            .count(),
        1
    );
    for (alias, audio) in [("audio", true), ("text", false)] {
        let (status, body) = http_req(server.0, "GET", &format!("/props?model={alias}"), "");
        assert_eq!(status, 200, "{body}");
        let props = parse(&body).unwrap();
        let modalities = props.get("modalities").unwrap();
        assert_eq!(modalities.get("audio").and_then(Json::as_bool), Some(audio));
        assert_eq!(
            modalities.get("vision").and_then(Json::as_bool),
            Some(false)
        );
    }
    let (status, body) = http_req(
        server.0,
        "POST",
        RESPONSES,
        &follow.replace(r#""model":"audio""#, r#""model":"text""#),
    );
    assert_eq!(status, 404, "{body}");
}

#[test]
fn audio_history_commit_refusal_precedes_json_or_sse_success() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "commit_limit");
    let (server, sampled) = router(model(Device::Cpu, &dir, false));
    let wav = encode_pcm16_wav_16k(&[0.25; 960]);
    let base = audio(&b64_bytes(&wav));
    let make = |cache: &str, sse: bool| {
        let leaf = format!(
            r#"{}, "cache_control":"{cache}"}}"#,
            base.strip_suffix('}').unwrap()
        );
        request(
            RESPONSES,
            &leaf,
            &format!(r#","store":true,"model":"audio","stream":{sse}"#),
        )
    };
    let base = parse(&make("", false)).unwrap();
    let slack = crate::serve::responses::audio_history::history_boundary(&base, wav.len()).unwrap();
    let payload = "x".repeat(slack);
    let (status, json) = http_req(server.0, "POST", RESPONSES, &make(&payload, false));
    assert_eq!(status, 400, "{json}");
    assert_eq!(
        parse(&json)
            .unwrap()
            .get("error")
            .unwrap()
            .get("message")
            .and_then(Json::as_str),
        Some("audio response history exceeds 16777216 bytes")
    );
    assert!(
        sampled.try_iter().count() > 0,
        "the refusal must occur at commit, after generation"
    );
    let (status, sse) = http_req(server.0, "POST", RESPONSES, &make(&payload, true));
    assert_eq!(status, 200, "{sse}");
    assert!(sampled.try_iter().count() > 0);
    assert_eq!(
        sse.lines()
            .filter(|line| *line == "event: response.failed")
            .count(),
        1
    );
    assert!(sse.contains("audio response history exceeds 16777216 bytes"));
    assert!(!sse.lines().any(|line| matches!(
        line,
        "event: response.completed" | "event: response.incomplete"
    )));
    let id = sse
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .find_map(|line| {
            let event = parse(line).ok()?;
            Some(event.get("response")?.get("id")?.as_str()?.to_string())
        })
        .unwrap();
    let follow = format!(
        r#"{{"model":"audio","input":"hello","store":false,"previous_response_id":"{id}"}}"#
    );
    let (status, json) = http_req(server.0, "POST", RESPONSES, &follow);
    assert_eq!(status, 404, "{json}");
}

#[test]
fn audio_history_messages_tool_first_matches_distinct_clip_exact_oracle() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "messages_tool_exact");
    let cpu = model(Device::Cpu, &dir, false);
    let gpu = model(Device::Gpu, &dir, false);
    let a = encode_pcm16_wav_16k(&[0.125; 960]);
    let b = encode_pcm16_wav_16k(&[0.5; 1600]);
    let cpu_store = cpu.media.as_ref().unwrap();
    let marker = cpu_store.audio_prompt_marker().unwrap();
    let prompt = format!("tool {marker}hellouser {marker}world assistant");
    let mut want = Vec::new();
    let mut want_gpu = Vec::new();
    direct(&cpu, cpu_store, &prompt, &[&b, &a], &mut want);
    direct(
        &gpu,
        gpu.media.as_ref().unwrap(),
        &prompt,
        &[&b, &a],
        &mut want_gpu,
    );
    assert_eq!(
        want, want_gpu,
        "direct Exact CPU/GPU pre-sampling logits and greedy IDs"
    );
    assert!(want.len() >= 2);
    let (server, samples) = router(gpu);
    let top = audio(&b64_bytes(&a));
    let clip = audio(&b64_bytes(&b));
    let parts = format!(
        r#"{top},{{"type":"tool_result","tool_use_id":"call","content":[
        {clip},{{"type":"text","text":"hello"}}],"cache_control":{{"type":"ephemeral"}}
    }},{{"type":"text","text":"world"}}"#
    );
    for streaming in [false, true] {
        let extra = format!(r#","model":"audio","cache_prompt":false,"stream":{streaming}"#);
        let (status, body) = http_req(
            server.0,
            "POST",
            MESSAGES,
            &request(MESSAGES, &parts, &extra),
        );
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            samples.try_iter().collect::<Vec<_>>(),
            want,
            "Messages tool bindings must preserve Exact logits when wire order differs from rendered order"
        );
    }
}

fn tool_prompt(model: &LlamaModel, jinja: bool, enclosing: bool, wavs: [&[u8]; 2]) -> (Vec<u32>, usize) {
    let tok = build_chat_omni_tokenizer();
    let store = model.media.as_ref().unwrap();
    let marker = store.audio_prompt_marker().unwrap();
    let (head, tool_tail, trailing) = if jinja {
        ("tool ", "hello ", " assistant")
    } else {
        (
            "<|im_start|>user\n<tool_response>\n",
            "hello \n</tool_response>\n<|im_end|>\n",
            "<|im_end|>\n<|im_start|>assistant\n",
        )
    };
    let after_tool = if jinja { "user " } else { "<|im_start|>user\n" };
    let tool = format!("{head}{marker}{tool_tail}");
    let mut boundary = tok.encode(if enclosing { &tool } else { head }, false).unwrap().len();
    let mut tokens = tok.encode(&format!("{tool}{after_tool}{marker}world{trailing}"), false).unwrap();
    let clips = wavs.map(|wav| {
        let (mut pending, ids) = store.prepare_audio(wav).unwrap();
        store.ensure_audio(&mut pending).unwrap();
        // The oracle stores retain all three clips within their projector budget.
        ids
    });
    splice_kind(
        &mut tokens, store.audio_marker_ids().unwrap().1, &clips, &mut [&mut boundary],
        "audio", "audio clips",
    ).unwrap();
    (tokens, boundary)
}

fn direct_cached_tool(
    model: &LlamaModel,
    prompt: &[u32],
    boundary: usize,
    warmed: Option<(&[u32], usize)>,
) -> Vec<Sample> {
    let mut cache = model.new_cache();
    let reused = if let Some((previous, keep)) = warmed {
        // Recreate the prefix from the original prompt at its original graph boundaries.
        model.forward(&previous[..boundary], &mut cache, true).unwrap().eval().unwrap();
        model.forward(&previous[boundary..], &mut cache, true).unwrap().eval().unwrap();
        cache.truncate_stateless(keep).unwrap();
        keep
    } else {
        0
    };
    let start = if boundary > reused {
        model.forward(&prompt[reused..boundary], &mut cache, true).unwrap().eval().unwrap();
        boundary
    } else {
        reused
    };
    let greedy = crate::random::SamplerChainParams {
        temperature: 0.0,
        ..Default::default()
    };
    let mut state = crate::random::SamplerState::new(&greedy, Default::default(), prompt);
    let mut input = prompt[start..].to_vec();
    let mut samples = Vec::new();
    let tok = build_chat_omni_tokenizer();
    for _ in 0..4 {
        let logits = model.forward(&input, &mut cache, true).unwrap();
        let token = reference::sampler::sample_token(
            &logits.to_vec().unwrap(), &greedy, &mut state, [0; 2],
        ).unwrap();
        samples.push(Sample { logits: logits.to_bits().unwrap(), token });
        if token == tok.token_to_id("<|im_end|>").unwrap() {
            break;
        }
        input = vec![token];
    }
    samples
}

#[test]
fn audio_history_cached_tool_exact_builtin_and_jinja_alias_and_changed_clip() {
    let dir = crate::tmp_path::TmpPath::dir("http_audio_s2", "cached_tool_exact");
    let cpu = model(Device::Cpu, &dir, false);
    let gpu = model(Device::Gpu, &dir, false);
    let first = encode_pcm16_wav_16k(&[0.125; 960]);
    let changed = encode_pcm16_wav_16k(&[0.5; 960]);
    let fixed = encode_pcm16_wav_16k(&[0.25; 1600]);
    assert_eq!(first.len(), changed.len());
    for jinja in [false, true] {
        for enclosing in [false, true] {
            let serving = model(Device::Gpu, &dir, false);
            let (server, samples, boundaries) = router_with_renderer(serving, jinja);
            let (initial_cpu, mark) = tool_prompt(&cpu, jinja, enclosing, [&first, &fixed]);
            let (initial_gpu, gpu_mark) = tool_prompt(&gpu, jinja, enclosing, [&first, &fixed]);
            assert_eq!(mark, gpu_mark);
            for (wav, alias, warm) in [(&first, false, false), (&first, true, true), (&changed, false, true)] {
                let cache = r#","cache_control":{"type":"ephemeral"}"#;
                let (nested, outer) = if enclosing { ("", cache) } else { (cache, "") };
                let data = b64_bytes(wav);
                let clip = if alias { audio_url(&data, "audio/x-wav") } else { audio(&data) };
                let top = audio(&b64_bytes(&fixed));
                let parts = format!(
                    r#"{top},{{"type":"tool_result","tool_use_id":"call","content":[
                        {{"type":"text","text":""{nested}}},{clip},{{"type":"text","text":"hello "}}]{outer}
                    }},{{"type":"text","text":"world"}}"#
                );
                let request = request(MESSAGES, &parts, r#","model":"audio","cache_prompt":true"#);
                let (cpu_prompt, cpu_mark) = tool_prompt(&cpu, jinja, enclosing, [wav, &fixed]);
                let (gpu_prompt, gpu_mark) = tool_prompt(&gpu, jinja, enclosing, [wav, &fixed]);
                let reused = if alias {
                    assert_eq!(cpu_prompt, initial_cpu);
                    assert_eq!(gpu_prompt, initial_gpu);
                    cpu_prompt.len() - 1
                } else if warm {
                    let row = cpu_prompt.iter().position(|&id| crate::vision::media::is_audio(id)).unwrap();
                    assert_eq!(cpu_prompt[..row], initial_cpu[..row]);
                    assert_eq!(gpu_prompt[..row], initial_gpu[..row]);
                    assert_ne!(cpu_prompt[row], initial_cpu[row]);
                    assert_ne!(gpu_prompt[row], initial_gpu[row]);
                    row
                } else {
                    0
                };
                assert_eq!(cpu_mark, mark);
                assert_eq!(gpu_mark, mark);
                let expected = direct_cached_tool(&cpu, &cpu_prompt, mark, warm.then_some((&initial_cpu, reused)));
                let expected_gpu = direct_cached_tool(&gpu, &gpu_prompt, mark, warm.then_some((&initial_gpu, reused)));
                assert_eq!(expected, expected_gpu, "direct CPU/GPU Exact at 0 ULP");
                let res = success(&server, MESSAGES, &request);
                assert_eq!(boundaries.try_iter().collect::<Vec<_>>(), [Some(mark)], "jinja={jinja} enclosing={enclosing}");
                let usage = res.get("usage").unwrap();
                assert_eq!(usage.get("cache_read_input_tokens").and_then(Json::as_u64), Some(reused as u64), "{usage:?}");
                assert_eq!(samples.try_iter().collect::<Vec<_>>(), expected, "live Exact at 0 ULP");
            }
        }
    }
}
