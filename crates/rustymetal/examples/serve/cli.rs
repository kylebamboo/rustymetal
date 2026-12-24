//! `rustymetal serve` help text and small argument / path helpers.

use std::path::Path;

pub const HELP: &str = "\
rustymetal serve — zero-crate OpenAI-compatible multi-slot HTTP server (safetensors dir or .gguf)

usage:
  rustymetal serve [OPTIONS] [--] <model-dir-or.gguf>
  rustymetal serve -m <model-dir-or.gguf> [OPTIONS]

everyday options:
  -m, --model PATH                 Model safetensors directory or .gguf file (repeatable as alias=PATH for multi-model router)
  --host ADDR                      Bind address (default: 127.0.0.1)
  -p, --port PORT                  Bind TCP port (default: 8080; 0 = ephemeral)
  -np, --slots, --parallel N|auto  Concurrent KV cache slots sharing the loaded model (default: 2;
                                   auto = min of RAM, split-K (32 / (1 + mtp_k)) and batch caps)
  -c, --ctx-size N                 Max context tokens (prompt + completion) per slot (default: 32768)
  --profile auto|interactive|code|desktop|team|batch
                                   Cooperative prefill sizing profile (default: auto)
  -n, --max-tokens N               Default max_tokens when omitted in request JSON (default: 512)
  --alias NAME                     Model ID served in /v1/models and responses (default: file stem)
  --api-key KEY                    Optional Bearer API key required on HTTP requests (fallback: RUSTYMETAL_API_KEY env)
  --low-mem                        Low-memory preset (256 MiB pool cap, 512 prefill chunk, flash + q8 KV where supported)
  -h, --help                       Print this help and exit

chat, sampling & multimodal options:
  --reasoning-format deepseek|none Split <think>...</think> into reasoning_content (default: deepseek)
  --jinja / --no-jinja             Render GGUF/HF Jinja chat_template (default: --jinja on)
  --chat-template NAME_OR_JINJA    Override chat template (preset name or inline Jinja2 string)
  --chat-template-file PATH        Load override Jinja2 chat template from file
  --chat-template-kwargs JSON      Default JSON object kwargs passed to Jinja2 chat template
  --no-arch-sampling-defaults      Disable HF generation_config.json and architecture sampling presets
  --temp, --temperature F          Server default sampling temperature >= 0.0 (L2 over arch presets)
  --top-p P                        Server default nucleus top-p in [0.0, 1.0]
  --top-k K                        Server default top-k >= 0 (0 = disabled)
  --min-p P                        Server default min-p in [0.0, 1.0]
  --presence-penalty, --pres-penalty P  Server default presence penalty in [-2.0, 2.0]
  -mm, --mmproj PATH               Multimodal projector GGUF (repeatable for vision + audio;
                                   with several models: -m ALIAS=PATH,mmproj=PATH,mmproj=PATH)
  --allow-mmproj-mismatch          Override non-structural --mmproj task/name-tag mismatch warning
  --embeddings, --embedding        Embeddings-only mode (0 KV slots, 0 rerank cache, skips warmup;
                                   refuses chat/completions/messages/rerank with HTTP 400)
  --pooling auto|mean|cls|last|none Default pooling mode for /v1/embeddings (default: auto)
  --image-min-tokens N / --image-max-tokens N  Token budget per image (default: the projector's; cap 8192)

advanced / research options:
  --models-config FILE             Multi-model router JSON config (per-model slots, ctx, prefill_chunk, weight, pinned, preload)
  --memory-budget BYTES            Total unified memory budget for multi-model router (e.g. 48G)
  --prefill-chunk N                Prompt tokens processed per cooperative slot tick (default: 2048)
  --coop-prefill-chunk N           Pin cooperative prefill chunk cap while sibling slots decode (overrides --profile)
  --prefill-time-budget-ms MS      Per-chunk prefill time budget while a sibling router model decodes (opt-in; default off)
  --metrics                        Expose Prometheus GET /metrics (default: off)
  --lora PATH[,PATH...]            Load LoRA adapters (PEFT dir or llama.cpp GGUF; ids 0,1,.. in
                                   order; repeatable; --adapter is an alias). Requests pick a set
                                   with a `lora` field; see docs/CLI_REFERENCE.md
  --lora-scaled PATH:SCALE[,...]   Load a LoRA adapter with a global default scale
  --lora-init-without-apply        Load all adapters with global scale 0
  --control-vector FILE            Add a llama.cpp GGUF control vector (repeatable)
  --control-vector-scaled FILE:S   Add a control vector scaled by S
  --control-vector-layer-range A B Apply control vectors to layers A..=B only (needs --control-vector*)
  --wsp-patch FILE                 Apply a WSP edits.json (v2) or session.json (v1) overlay onto dense safetensors W0 at load
  --allow-routed-experts           Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when applying --wsp-patch
  --attn exact|flash               Attention kernel (default: exact; use flash for long context)
  --matmul exact|split-k           Dense matmul schedule (default: exact)
  --kv-dtype default|bf16|f16|f32  KV cache store dtype (default: bf16 on f32/GGUF models)
  --kv-quant none|q8|q4|tq4|tq-k8v4  KV quantisation (default: none; q8/tq4/tq-k8v4 pair with flash)
  --[no-]kv-tq4-protect-boundaries   Keep first & last full-attention layers in Q8 under tq4/tq-k8v4 (default: on)
  --kv-window N                    Sliding-window ring KV capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window)
  --rewind-slots N                 Per-slot turn-end rewind ring depth 0..=16 (default: 4; --low-mem: 1; 0 = off)
  --rewind-budget-mib MIB          Pageable host-RAM budget for rewind rings in MiB (default: 512; --low-mem: 128; 0 = off)
  --slot-save-path DIR             Enable POST /slots/{id}?action=save|restore|erase (files in DIR)
  --cache-disk DIR                 Persistent prompt cache across restarts (prefix KV files in DIR)
  --cache-disk-max-size BYTES      LRU bound of --cache-disk (K/M/G suffixes; default 0 = unbounded)
  --cache-disk-min-tokens N        Smallest prefix written to --cache-disk (default: 1024)
  --[no-]context-shift             On reaching ctx-size, drop half of the non-kept tokens and continue (default: off)
  --keep N                         Prompt tokens kept by --context-shift (default: 0; -1 = whole prompt)
  --mtp[=K], --no-mtp              MTP speculative draft depth for Qwen4 / DeepSeek2 / GLM / GLM-5 heads
                                   (default: 3; --no-mtp or --mtp 0 disables and skips loading the head)
  --mtp-p-min P                    Stop an MTP draft before a token whose top-1 probability is below P
                                   (default: 0.0, off; 0.35 is a starting value; single-slot path)
  --mtp-min-accept P               Rolling EMA acceptance threshold below which single-slot MTP backs off
                                   to periodic one-token re-probing (range [0, 1], default: 0.12)
  --pruned-draft-head MODE         Pruned MTP draft LM head: off, 256, 512, or auto (default: off)
  --pruned-draft-head-table PATH   Explicit RMVF frequency table path (default: <model_dir>/mtp_vocab_freq.bin)
  -md, --draft-model, --model-draft PATH  Draft model (.gguf or dir, same vocab, attention-only) for speculative decoding
                                   (lossless; refuses explicit --mtp K > 0; refused for hybrid/recurrent targets)
  --draft-max, --draft-k N         Max draft tokens per verify step (1..=16, default: 4; alias --spec-draft-n-max)
  --draft-min N                    Skip speculation when the draft is shorter than N (default: 0)
  --draft-p-min P                  Stop drafting when the draft's top-token probability < P (default: 0.75)
  --spec-ngram / --no-spec-ngram   N-gram prompt lookup: default single-slot decode only; --spec-ngram also
                                   enables it in the batched decode path; --no-spec-ngram disables it
  --spec-ngram-n-min N             Shortest n-gram suffix matched (default: 2)
  --spec-ngram-n-max N             Longest n-gram suffix matched (default: 4)
  --spec-ngram-draft-max N         Max tokens proposed per n-gram match (1..=16, default: 3)
  --offload auto|none|engram|moe|layer  NVMe SSD offload mode (single-model GGUF; default: auto)
  --mem-budget BYTES               Override single-model working-set memory budget >= 1M (e.g. 512M, 48G; alias --mem-budget-mib N)
  --moe-cache-mib N                MoE hot-expert slot cache size in MiB (0..=65536; 0 = auto)
  --pin-moe-layers L0,L1,...       Pin physical MoE layer IDs resident in RAM (repeatable)
  --ple, --shard PATH              External GGUF shard overriding per_layer_token_embd.weight (repeatable)
  --engram PATH                    External GGUF shard supplying Engram lookup tables (repeatable)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files
  --prefetch                       Read each GGUF's weights into the page cache in the background at load
                                   (sequential readahead; a cold first request otherwise pages weights in on demand)
  --no-mmap                        Read weight files into memory instead of mapping them (the file's size in
                                   anonymous memory, nothing read from the file after loading): for a network or
                                   removable volume, where a vanishing mapped file raises SIGBUS
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --no-tune-profile                Ignore tune_profile.json and force default static Tier T1 thresholds
  --cpu                            Run on pure-Rust CPU reference stream (implies --exact)

endpoints:
  GET  /health, /v1/models, /props, /slots
  GET/POST /lora-adapters         List / set global LoRA scales ([{id, scale}])
  POST /v1/chat/completions        OpenAI chat (SSE/JSON, response_format, grammar, tools in 8 call formats)
  POST /v1/completions, /completion Raw text completions (SSE/JSON, grammar, extended samplers)
  POST /v1/embeddings, /v1/rerank  Causal embeddings (Last/Mean, Matryoshka, base64) & reranking
  POST /v1/messages                Anthropic Messages API (+ /v1/messages/count_tokens)
  GET  /api/version, /api/tags, /api/ps  Ollama discovery shim
  POST /api/chat, /api/generate, /api/embed  Ollama NDJSON/JSON chat, generate, and embeddings
  POST /slots/{id}?action=save|restore|erase  Slot KV persistence (needs --slot-save-path)

example:
  rustymetal serve --port 8090 --slots 2 --ctx-size 32768 --alias qwen4-35b model.gguf";

pub fn default_alias(path: &Path) -> String {
    let raw = path
        .file_stem()
        .or_else(|| path.file_name())
        .and_then(|s| s.to_str())
        .unwrap_or("rustymetal");
    // Strip trailing `-00001-of-00002` multi-shard suffix when present.
    if let Some(pos) = raw.find("-00001-of-") {
        raw[..pos].to_string()
    } else {
        raw.to_string()
    }
}

/// Resolve `serve` API key: CLI `--api-key` wins over `RUSTYMETAL_API_KEY` env (empty env ignored).
pub fn resolve_api_key(cli: Option<String>, env_val: Option<String>) -> Option<String> {
    cli.or_else(|| env_val.filter(|v| !v.is_empty()))
}

/// Whether the PEFT adapter directory `dir` declares `modules_to_save`.
pub fn has_modules_to_save(dir: &str) -> bool {
    std::fs::read(std::path::Path::new(dir).join(rustymetal::lora::CONFIG_FILE))
        .ok()
        .and_then(|b| rustymetal::json::parse_bytes(&b).ok())
        .and_then(|j| j.get("modules_to_save").and_then(|m| m.as_array().map(|a| !a.is_empty())))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::resolve_api_key;

    #[test]
    fn serve_api_key_cli_precedence_and_empty_env_ignored() {
        assert_eq!(resolve_api_key(None, None), None);
        assert_eq!(resolve_api_key(None, Some(String::new())), None);
        assert_eq!(
            resolve_api_key(None, Some("env-secret".into())),
            Some("env-secret".into())
        );
        assert_eq!(
            resolve_api_key(Some("cli-secret".into()), Some("env-secret".into())),
            Some("cli-secret".into())
        );
        assert_eq!(
            resolve_api_key(Some("cli-secret".into()), None),
            Some("cli-secret".into())
        );
    }
}


/// Per-model flags that can override both a models file and a cached tune entry.
pub fn serve_override_flag(name: &str) -> Option<rustymetal::serve::config::ExplicitServeOverrides> {
    use rustymetal::serve::config::ExplicitServeOverrides as Explicit;
    Some(match name {
        "-np" | "--slots" | "--parallel" => Explicit::SLOTS,
        "--prefill-chunk" => Explicit::PREFILL_CHUNK,
        "--kv-quant" | "--kv-dtype" => Explicit::KV_QUANT,
        "--mtp" | "--no-mtp" => Explicit::SPEC_K,
        "--pruned-draft-head" => Explicit::PRUNED_DRAFT_HEAD,
        "--attn" => Explicit::ATTN,
        "--profile" => Explicit::PROFILE,
        _ => return None,
    })
}

/// Copy parsed per-model CLI values onto a models-config entry before validation.
pub fn apply_model_cli_overrides(
    entry: &mut rustymetal::serve::ModelEntryConfig,
    cli: &rustymetal::serve::ServeConfig,
    flags: rustymetal::serve::profile::ExplicitServeFlags,
    attn: Option<rustymetal::AttnImpl>,
) {
    use rustymetal::serve::config::ExplicitServeOverrides as Explicit;
    let mask = cli.explicit_tune_overrides;
    if mask.contains(Explicit::SLOTS) {
        entry.serve.slots = cli.slots;
    }
    if mask.contains(Explicit::PREFILL_CHUNK) {
        entry.serve.prefill_chunk = cli.prefill_chunk;
    }
    if flags.kv_quant {
        entry.serve.kv_config.quant = cli.kv_config.quant;
    }
    if flags.kv_dtype {
        entry.serve.kv_config.store_dtype = cli.kv_config.store_dtype;
    }
    if mask.contains(Explicit::SPEC_K) {
        entry.serve.mtp_draft_k = cli.mtp_draft_k;
    }
    if mask.contains(Explicit::PRUNED_DRAFT_HEAD) {
        entry.serve.pruned_draft_head = cli.pruned_draft_head;
    }
    if mask.contains(Explicit::ATTN) {
        entry.attn_impl = attn.unwrap_or(rustymetal::AttnImpl::Exact);
    }
    if mask.contains(Explicit::PROFILE) {
        entry.serve.profile = cli.profile;
    }
    entry.serve.explicit_tune_overrides.insert(mask);
}
