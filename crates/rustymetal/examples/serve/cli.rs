//! `rustymetal serve` help text and small argument / path helpers.

use std::path::Path;
use rustymetal::serve::spill_arena::{serve_spilling_router, with_interrupt_shutdown};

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

prompt cache options:
  --reasoning-cache-policy <off|rehydrate|excise|auto>
                                   Policy for assistant reasoning in cached turns (default: auto)
  --sort-tools                     Sort tools by name and sort schema property keys
  --rewind-slots N                 Per-slot turn-end rewind ring depth 0..=16 (default: 4; --low-mem: 1; 0 = off)
  --rewind-budget-mib MIB          Pageable host-RAM budget for rewind rings in MiB (default: 512; --low-mem: 128; 0 = off)
  --slot-save-path DIR             Enable POST /slots/{id}?action=save|restore|erase (files in DIR)
  --cache-disk DIR                 Persistent prompt cache across restarts (prefix KV files in DIR)
  --cache-disk-max-size BYTES      LRU bound of --cache-disk (K/M/G suffixes; default 0 = unbounded)
  --cache-disk-min-tokens N        Smallest prefix written to --cache-disk (default: 1024)
  --[no-]context-shift             On reaching ctx-size, drop half of the non-kept tokens and continue (default: off)
  --keep N                         Prompt tokens kept by --context-shift (default: 0; -1 = whole prompt)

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
  --extent PATH                    Mount a sealed MoE .extent.gguf sidecar (repeatable; single-model only)
  --extent-dir DIR                 Mount all *.extent.gguf files from DIR in lexical order (repeatable)
  --mount-staging DIR              Mount a live .extent.open/ staging directory read-only (requires --slots 1)
  --allow-quant-transfer           Allow mounting extents on a differently-quantized Core via core_compat_sha256
  --control-vector FILE            Add a llama.cpp GGUF control vector (repeatable)
  --control-vector-scaled FILE:S   Add a control vector scaled by S
  --control-vector-layer-range A B Apply control vectors to layers A..=B only (needs --control-vector*)
  --wsp-patch FILE                 Apply a WSP edits.json / session.json / edit.safetensors patch, or mount a read-only
                                   wsp-lowrank-edit-v1 overlay on GLM-5 via M5 LoRA hooks (mutually exclusive with --lora)
  --wsp-scale F                    Default scale for .safetensors --wsp-patch bundles (finite f64, default: 1.0)
  --wsp-loop-scale F               Loop-region scale for .safetensors --wsp-patch bundles (default: --wsp-scale)
  --wsp-coda-scale F               Coda-region scale for .safetensors --wsp-patch bundles (default: --wsp-scale)
  --wsp-mtp-scale F                MTP-region scale for .safetensors --wsp-patch bundles (default: --wsp-scale)
  --allow-routed-experts           Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when applying --wsp-patch
  --attn exact|flash|auto          Attention kernel (default: auto; flash in Fast, exact in --exact/--cpu/--paged-kv)
  --matmul exact|split-k           Dense matmul schedule (default: exact)
  --kv-dtype default|bf16|f16|f32  KV cache store dtype (default: bf16 on f32/GGUF models)
  --kv-quant auto|none|q8|q4|tq4|tq-k8v4|tq-k4v2|tq-k3v2  KV quantisation (default: none; q8/tq4/tq-k8v4 pair with flash)
  --kv-sparse-top-k N              Read up to N KV blocks exactly per head or MLA head tile during Fast decode
  --kv-sparse-delta off|diag|phase-smooth  Summary logit correction for --kv-sparse-top-k (default: diag)
  --[no-]kv-tq4-protect-boundaries   Keep first & last full-attention layers in Q8 under legacy tq4/tq-k8v4 (default: on)
  --kv-window N                    Sliding-window ring KV capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window)
  --paged-kv                       Block-paged KV scheduler (--attn exact; dense, tq4, or tq-k8v4)
                                   Fast GPU also supports tq-k4v2, tq-k3v2, and sealed --kv-sparse-top-k
  --kv-spill-dir DIR               NVMe spill slab directory for tiered paged sealed KV (requires --paged-kv + sealed KV)
  --kv-gpu-pages N                 GPU-resident sealed page cap per layer >= 1 (requires --paged-kv + sealed KV)
  --kv-spill-kappa N               Target cold page-ins per layer per step >= 1 (default: 2)
  --[no-]spill-deterministic       Commit async KV spill prefetches at deterministic step barrier (default: on)
  --[no-]kv-spill-transcode-v2b    Down-tier evicted SealedTq4 V planes 4b->2b on spill (default: on)
  --mtp[=K], --no-mtp              MTP speculative draft depth for Qwen4 / DeepSeek2 / GLM / GLM-5 / NemoChonk heads
                                   (default: 3; --no-mtp or --mtp 0 disables and skips loading the head)
  --mtp-model PATH                 External NemoChonk MTP sidecar GGUF (mutually exclusive with inline MTP,
                                   --no-mtp/--mtp 0, --lora/--adapter, --draft-model, --draft-head, --embeddings)
  --mtp-p-min P                    Stop an MTP draft before a token whose top-1 probability is below P
                                   (default: 0.0, off; 0.35 is a starting value; single-slot path)
  --mtp-min-accept P               Rolling EMA acceptance threshold below which single-slot MTP backs off
                                   to periodic one-token re-probing (range [0, 1], default: 0.12)
  --pruned-draft-head MODE         Pruned MTP draft LM head: off, 256, 512, or auto (default: off)
  --pruned-draft-head-table PATH   Explicit RMVF frequency table path (default: <model_dir>/mtp_vocab_freq.bin)
  -md, --draft-model, --model-draft PATH  Draft model (.gguf or dir, same vocab, attention-only) for speculative decoding
                                   (lossless; refuses explicit --mtp K > 0; refused for hybrid/recurrent targets)
  --draft-head PATH               Target-conditioned sidecar artifact (also auto-detected by --draft-model)
  --spec-max-ctx N                Maximum context eligible for speculative verification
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
  --loop-passes N                  Clamp looped-core passes to 1..=P (Inkling-2, Nanbeige, GLM 5.4; exit 2 out-of-range/non-looped)
  --prefetch                       Read each GGUF's weights into the page cache in the background at load
                                   (sequential readahead; a cold first request otherwise pages weights in on demand)
  --no-mmap                        Read weight files into memory instead of mapping them (the file's size in
                                   anonymous memory, nothing read from the file after loading): for a network or
                                   removable volume, where a vanishing mapped file raises SIGBUS
  --fast                           Tier T1 GPU execution (default)
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --no-tune-profile, --no-autotune Ignore cached profiles with zero disk I/O; force default static Tier T1
  --autotune                       Calibrate and cache a Fast GPU checkpoint profile on cache miss
  --recalibrate                    Force fresh Fast GPU checkpoint calibration and atomic overwrite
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

/// Per-model flags that can override both a models file and a cached tune entry.
pub fn serve_override_flag(name: &str) -> Option<rustymetal::serve::config::ExplicitServeOverrides> {
    use rustymetal::serve::config::ExplicitServeOverrides as Explicit;
    Some(match name {
        "-np" | "--slots" | "--parallel" => Explicit::SLOTS,
        "--prefill-chunk" => Explicit::PREFILL_CHUNK,
        "--kv-quant" | "--kv-dtype" => Explicit::KV_QUANT.union(Explicit::KV_QUANT_EXPLICIT),
        "--kv-sparse-top-k" => Explicit::KV_QUANT.union(Explicit::KV_SPARSE_TOP_K),
        "--kv-sparse-delta" => Explicit::KV_SPARSE_DELTA,
        "--mtp" | "--no-mtp" | "--mtp-model" => Explicit::SPEC_K,
        "--pruned-draft-head" => Explicit::PRUNED_DRAFT_HEAD,
        "--profile" => Explicit::PROFILE,
        "--paged-kv" => Explicit::PAGED_KV,
        _ => return None,
    })
}

pub fn parse_kv_sparse_top_k(value: &str) -> rustymetal::kvcache::DyadicSparseConfig {
    rustymetal::offload::cli::parse_kv_sparse_top_k(value).unwrap_or_else(|msg| {
        eprintln!("{msg}");
        std::process::exit(2)
    })
}

pub fn kv_bool(arg: &str, cfg: &mut rustymetal::serve::ServeConfig, protect: &mut bool) -> bool {
    if rustymetal::offload::cli::parse_kv_flag(arg, &mut cfg.kv_config, protect) {
        cfg.explicit_tune_overrides.insert(rustymetal::serve::config::ExplicitServeOverrides::TQ4_BOUNDARIES);
        return true;
    }
    let sp = &mut cfg.persist.kv_spill;
    match arg {
        "--spill-deterministic" => { sp.deterministic = true; sp.explicit = true; true }
        "--no-spill-deterministic" => { sp.deterministic = false; sp.explicit = true; true }
        "--kv-spill-transcode-v2b" => { sp.transcode_v2b = true; sp.explicit = true; true }
        "--no-kv-spill-transcode-v2b" => { sp.transcode_v2b = false; sp.explicit = true; true }
        _ => false,
    }
}

pub fn is_spill(name: &str) -> bool {
    matches!(name, "--kv-spill-dir" | "--kv-gpu-pages" | "--kv-spill-kappa")
}

pub fn spill_val(name: &str, val: String, cfg: &mut rustymetal::serve::ServeConfig) {
    let sp = &mut cfg.persist.kv_spill;
    sp.explicit = true;
    match name {
        "--kv-spill-dir" => sp.spill_dir = Some(val.into()),
        "--kv-gpu-pages" => sp.gpu_pages = Some(val.parse().unwrap_or_else(|_| {
            eprintln!("--kv-gpu-pages: expected a positive integer, got {val:?}");
            std::process::exit(2)
        })),
        "--kv-spill-kappa" => sp.kappa = val.parse().unwrap_or_else(|_| {
            eprintln!("--kv-spill-kappa: expected a positive integer, got {val:?}");
            std::process::exit(2)
        }),
        _ => {}
    }
}

pub fn scope_dirs(cfg: &mut rustymetal::serve::ServeConfig, alias: &str) {
    for d in [&mut cfg.persist.slot_save_path, &mut cfg.persist.cache_disk, &mut cfg.persist.kv_spill.spill_dir].into_iter().flatten() {
        *d = d.join(alias);
    }
}

pub fn validate_paged_kv_cli(
    cfg: &rustymetal::serve::ServeConfig,
    attn: Option<rustymetal::AttnImpl>,
    cpu: bool,
    exact_t2: bool,
    has_draft: bool,
    low_mem: bool,
    has_mmproj: bool,
) {
    let device = if cpu { rustymetal::Device::Cpu } else { rustymetal::Device::Gpu };
    let exec_mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    let attn_impl = attn.unwrap_or(rustymetal::AttnImpl::Exact);
    if let Err(e) = rustymetal::serve::config::validate_paged_kv_config(
        cfg, attn_impl, exec_mode, device, has_draft, low_mem, has_mmproj,
    ) {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

pub fn check_paged_startup(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    tq4_protect_explicit: bool,
    weight_bytes: u64,
    slots_auto: bool,
    elapsed: std::time::Duration,
) -> rustymetal::Result<()> {
    use rustymetal::{kvcache::PagedKvPool, serve::paged};
    cfg.kv_config = rustymetal::offload::cli::resolve_kv_at_load_for_paged(
        "serve", model, cfg.kv_config, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit, true,
    )?;
    rustymetal::serve::paged::validate_paged_kv_model(model, cfg, &cfg.kv_config)?;
    let (blk_per_slot, block_size) = rustymetal::serve::paged::paged_slot_geometry(cfg.ctx_size, cfg.kv_config.quant);
    if slots_auto {
        let kv_per_slot = (PagedKvPool::estimate_bucketed_bytes_for_model(model, blk_per_slot, block_size, &cfg.kv_config) as u64)
            .saturating_add(paged::paged_raw_bytes(model, &cfg.kv_config, 1, Some(0)) as u64);
        let radix = paged::paged_raw_bytes(model, &cfg.kv_config, 0, Some(16)) as u64;
        let auto = rustymetal::serve::auto_slots(model, weight_bytes.saturating_add(radix), kv_per_slot, Some(0));
        eprintln!("--slots auto -> {auto}");
        cfg.slots = auto.slots;
    }
    let nb = cfg.slots.max(1).saturating_mul(blk_per_slot);
    let raw = paged::paged_raw_bytes(model, &cfg.kv_config, cfg.slots, None) as u64;
    let pb = paged::check_paged_pool_budget(model, &cfg.kv_config, nb, weight_bytes.saturating_add(raw), None)?;
    let gib = 1024.0 * 1024.0 * 1024.0;
    eprintln!(
        "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, paged_kv=true (blocks={nb}, block_size={block_size}), pool {:.2} GiB)",
        path.display(), elapsed, model.config.num_layers, model.device, weight_bytes as f64 / gib, pb as f64 / gib,
    );
    Ok(())
}

pub fn validate_kv_flags(cfg: &rustymetal::serve::ServeConfig, protect: bool, exact: bool) {
    use rustymetal::offload::cli::{ERR_KV_SPARSE_EMBEDDINGS, validate_kv_cli_flags};
    let result = validate_kv_cli_flags(&cfg.kv_config, protect, exact).and_then(|()| {
        if cfg.embeddings_only && cfg.kv_config.dyadic_sparse.is_some() {
            Err(ERR_KV_SPARSE_EMBEDDINGS)
        } else {
            Ok(())
        }
    });
    if let Err(msg) = result {
        eprintln!("{msg}");
        std::process::exit(2);
    }
}

/// Pre-load CLI gate for `--wsp-patch` / `--wsp-*scale` (exits `2` on usage / incompatible flag
/// combinations, returns `Err` for exit-`1` W0 mismatch or I/O errors).
pub fn precheck_wsp_patch_cli(
    model_path: &Path,
    patch_path: Option<&str>,
    scales: &rustymetal::wsp::WspScaleArgs,
    allow_routed_experts: bool,
    has_lora: bool,
) -> rustymetal::Result<Option<rustymetal::wsp::WspPatchKind>> {
    if scales.is_any_set() && patch_path.is_none() {
        eprintln!("{}", rustymetal::wsp::WSP_SCALES_REQUIRE_PATCH_CLI_ERR);
        std::process::exit(2);
    }
    let Some(wp) = patch_path else {
        return Ok(None);
    };
    match rustymetal::serve::wsp_mount::precheck_serve_wsp_patch(
        model_path,
        Path::new(wp),
        scales,
        allow_routed_experts,
        has_lora,
    ) {
        Ok(kind) => Ok(Some(kind)),
        Err(rustymetal::Error::Unsupported(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(2);
        }
        Err(rustymetal::Error::InvalidArgument(msg)) if msg.starts_with("serve: ") => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(e) => Err(e),
    }
}

/// Apply an in-place JSON / generic `.safetensors` patch onto `model`, or queue a read-only
/// `wsp-lowrank-edit-v1` overlay on `cfg` without mutating `model`.
pub fn apply_or_queue_wsp_patch_cli(
    model: &mut rustymetal::nn::LlamaModel,
    model_path: &Path,
    patch_path: &str,
    kind: Option<rustymetal::wsp::WspPatchKind>,
    scales: rustymetal::wsp::WspScaleArgs,
    allow_routed_experts: bool,
    cfg: &mut rustymetal::serve::ServeConfig,
) -> rustymetal::Result<()> {
    if kind == Some(rustymetal::wsp::WspPatchKind::LowRankEditV1) {
        cfg.wsp_patch = Some(patch_path.into());
        cfg.wsp_scales = scales;
        cfg.wsp_model_path = Some(model_path.to_path_buf());
        return Ok(());
    }
    let loop_layers = model
        .glm5
        .as_deref()
        .and_then(|g5| g5.config.loop_cfg.as_ref())
        .map(|lc| lc.loop_start..lc.loop_end);
    let region_scale = scales.resolve()?.as_edit_region_scale(loop_layers);
    rustymetal::wsp::apply_wsp_patch_file_with_opts(
        model,
        model_path,
        Path::new(patch_path),
        &region_scale,
        false,
        allow_routed_experts,
    )?;
    Ok(())
}

/// Load `--draft-model`, check it against the target (vocab, tokenizer, architecture) and warm it up.
pub fn load_draft(
    path: &Path,
    target: &rustymetal::nn::LlamaModel,
    tok: &rustymetal::tokenizer::Tokenizer,
    device: rustymetal::Device,
    f32_residual: bool,
    cfg: &rustymetal::serve::ServeConfig,
) -> rustymetal::Result<rustymetal::nn::LlamaModel> {
    let t0 = std::time::Instant::now();
    let (dtok, mut dm) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open(path, device)?;
        g.check_arch()?;
        (
            rustymetal::tokenizer::Tokenizer::from_gguf(&g)?,
            g.load_model_with(rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp: true })?,
        )
    } else {
        (
            rustymetal::tokenizer::Tokenizer::from_file(path.join("tokenizer.json"))?,
            rustymetal::nn::LlamaModel::load(path, device)?,
        )
    };
    let draft_kv = cfg.kv_config.for_draft();
    dm.attn_impl = if target.attn_impl == rustymetal::AttnImpl::Flash
        && !rustymetal::serve::profile::supports_flash_attention(&dm, &draft_kv)
    {
        rustymetal::AttnImpl::Exact
    } else {
        target.attn_impl
    };
    dm.matmul_impl = target.matmul_impl;
    dm.exec_mode = target.exec_mode;
    rustymetal::serve::check_draft_model(target, tok, &dm, Some(&dtok), draft_kv)?;
    if device == rustymetal::Device::Gpu
        && let Ok(mut c) = dm.new_cache_with(draft_kv)
        && let Ok(l) = dm.forward(&[0u32; 8], &mut c, true)
    {
        let _ = l.eval();
    }
    eprintln!(
        "loaded draft model {} in {:.2?} ({} layers, weights {:.2} GiB)",
        path.display(),
        t0.elapsed(),
        dm.config.num_layers,
        dm.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0)
    );
    Ok(dm)
}

pub(super) fn set_mtp_model(slot: &mut Option<std::path::PathBuf>, val: String) {
    use rustymetal::nemochonk::mtp_sidecar::{MTP_MODEL_DUPLICATE_ERR, MTP_MODEL_NEEDS_VALUE_ERR};
    if slot.is_some() {
        eprintln!("{MTP_MODEL_DUPLICATE_ERR}");
        std::process::exit(2);
    }
    if val.is_empty() {
        eprintln!("{MTP_MODEL_NEEDS_VALUE_ERR}");
        std::process::exit(2);
    }
    *slot = Some(val.into());
}

pub(super) fn precheck_mtp_model_cli(trunk: &Path, sidecar: Option<&Path>) -> rustymetal::Result<()> {
    let Some(mp) = sidecar else { return Ok(()); };
    match rustymetal::nemochonk::mtp_sidecar::precheck_mtp_model(
        trunk, mp, rustymetal::encoder::is_encoder_path(trunk),
    ) {
        Ok(()) => Ok(()),
        Err(rustymetal::Error::InvalidArgument(msg)) => {
            eprintln!("{msg}");
            std::process::exit(2);
        }
        Err(e) => Err(e),
    }
}

pub(super) fn apply_loop_passes_cli(model: &mut rustymetal::nn::LlamaModel, passes: Option<usize>) {
    if let Some(p) = passes
        && let Err(e) = model.set_loop_passes(p)
    {
        eprintln!("{e}");
        std::process::exit(2);
    }
}

pub(super) fn build_model_id(
    path: &Path, cfg: &rustymetal::serve::ServeConfig, mmproj: &[std::path::PathBuf], wsp_digest: Option<[u8; 32]>,
) -> String {
    let mut id = rustymetal::serve::slot_store::file_identity(path);
    for l in &cfg.lora {
        id.push_str(&format!("+lora:{}@{}", rustymetal::serve::slot_store::file_identity(Path::new(&l.path)), l.scale));
    }
    rustymetal::mmproj::fold_mmproj_identities(&mut id, mmproj);
    if let Some(mp) = cfg.mtp_model.as_deref() {
        id.push_str(&format!("+mtp:{}", rustymetal::serve::slot_store::file_identity(mp)));
    }
    if let Some(d) = wsp_digest {
        id.push_str(&format!(";wsp={}", rustymetal::sha256::format_hex(&d)));
    }
    if let Some(p) = cfg.loop_passes {
        id.push_str(&format!(";loop_passes={p}"));
    }
    rustymetal::serve::extent::fold_extent_identity(&mut id, cfg.mounted_extents.as_ref());
    id
}

pub(super) fn validate_sidecar_flags(cfg: &mut rustymetal::serve::ServeConfig, has_draft: bool, seen_flags: &[String]) {
    if cfg.mtp_model.is_some() {
        if cfg.embeddings_only {
            eprintln!("{}", rustymetal::nemochonk::mtp_sidecar::MTP_MODEL_EMBEDDINGS_ERR);
            std::process::exit(2);
        }
        if let Err(rustymetal::Error::InvalidArgument(msg)) = rustymetal::nemochonk::mtp_sidecar::check_cli_conflicts(
            true,
            cfg.mtp_draft_k,
            !cfg.lora.is_empty() || cfg.lora_init_without_apply,
            has_draft || cfg.draft_head.is_some(),
        ) {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    }
    if cfg.draft_head.is_some() && (has_draft || cfg.mtp_draft_k.is_some_and(|k| k > 0)) {
        eprintln!("--draft-head cannot be combined with --mtp K > 0 or --draft-model");
        std::process::exit(2);
    }
    let has_mtp = cfg.mtp_draft_k.is_some_and(|k| k > 0) || cfg.mtp_model.is_some();
    if cfg.draft_head.is_none() && !has_draft && !has_mtp
        && let Some(flag) = seen_flags.iter().find(|f| matches!(
            f.as_str(), "--draft-max" | "--draft-k" | "--draft" | "--draft-n" | "--spec-draft-n-max"
                | "--draft-p-min" | "--spec-draft-p-min" | "--mtp-min-accept" | "--spec-max-ctx"
        ) || (f.as_str() == "--pruned-draft-head" && cfg.pruned_draft_head.is_enabled()))
    {
        eprintln!("{flag} requires --draft-head, --draft-model or --mtp K > 0");
        std::process::exit(2);
    }
    if has_mtp
        && seen_flags.iter().any(|f| matches!(f.as_str(), "--draft-p-min" | "--spec-draft-p-min"))
    {
        cfg.mtp_draft_p_min = cfg.spec.draft_p_min;
    }
}

/// Warm prefill and decode pipelines on a throwaway cache before serving requests.
pub(super) fn warm_gpu_pipelines(model: &rustymetal::nn::LlamaModel, cfg: &rustymetal::serve::ServeConfig) {
    if model.device == rustymetal::Device::Gpu
        && let Ok(mut warm_cache) = model.new_cache_with(cfg.kv_config)
    {
        let warm_tok = 0u32;
        let warm_prompt = vec![warm_tok; 16.min(cfg.ctx_size.saturating_sub(1)).max(1)];
        let start = std::time::Instant::now();
        if let Ok(logits) = model.forward(&warm_prompt, &mut warm_cache, false) {
            let _ = logits.eval();
            if let Ok(dec) = model.forward(&[warm_tok], &mut warm_cache, false) {
                let _ = dec.eval();
            }
        }
        eprintln!("warmed up GPU pipelines in {:.2?}", start.elapsed());
    }
}

pub(super) fn resolve_spec_headroom(
    cfg: &mut rustymetal::serve::ServeConfig, path: &Path, model: &rustymetal::nn::LlamaModel,
    draft: Option<&rustymetal::nn::LlamaModel>,
) {
    let extra = if let Some(head) = cfg.draft_head.as_deref() {
        rustymetal::mtp::sidecar::SidecarDraftHead::artifact_bytes(head).unwrap_or(0)
            .saturating_add((4 << 20) * cfg.slots as u64)
    } else {
        draft.map_or(0, |m| m.weight_bytes() as u64)
    };
    cfg.resolve_spec_headroom(path, model, extra);
}

pub(super) fn run_router(cfg: rustymetal::serve::RouterConfig, models: Vec<rustymetal::serve::ModelEntryConfig>) -> rustymetal::Result<()> {
    for model in &models {
        for res in [model.validate_draft_startup(), model.validate_loop_passes_startup()] {
            match res {
                Ok(()) => {}
                Err(rustymetal::Error::InvalidArgument(message) | rustymetal::Error::Unsupported(message)) => {
                    eprintln!("{message}");
                    std::process::exit(2);
                }
                Err(err) => return Err(err),
            }
        }
    }
    let sidecar = models.iter().any(|m| {
        m.serve.draft_head.is_some() || m.draft_path.as_deref().is_some_and(|path| {
            rustymetal::mtp::sidecar::SidecarDraftHead::recognizes(path).unwrap_or(false)
        })
    });
    let result = if models.iter().any(|m| m.serve.persist.kv_spill.enabled()) {
        rustymetal::gguf_write::install_interrupt_handler();
        with_interrupt_shutdown(
            |ready| serve_spilling_router(cfg, models, ready),
            rustymetal::serve::RouterShutdownHandle::shutdown,
        ).and_then(|(_, result)| result)
    } else {
        rustymetal::serve::serve_router_blocking(cfg, models)
    };
    match result {
        Err(e) if sidecar => {
            eprintln!("{e}");
            std::process::exit(2);
        }
        result => result,
    }
}

pub(super) fn resolve_sidecar_path(
    cfg: &mut rustymetal::serve::ServeConfig, draft: &mut Option<String>,
) -> rustymetal::Result<()> {
    if cfg.embeddings_only && (cfg.draft_head.is_some() || draft.is_some()) {
        let flag = if cfg.draft_head.is_some() { "--draft-head" } else { "--draft-model" };
        eprintln!("--embeddings cannot be combined with {flag}");
        std::process::exit(2);
    }
    if let Some(head) = cfg.draft_head.as_deref()
        && !rustymetal::mtp::sidecar::SidecarDraftHead::recognizes(head)?
    {
        eprintln!("--draft-head requires a rustymetal.draft_head sidecar");
        std::process::exit(2);
    }
    if let Some(path) = draft.as_deref()
        && rustymetal::mtp::sidecar::SidecarDraftHead::recognizes(Path::new(path))?
    {
        cfg.draft_head = draft.take().map(Into::into);
    }
    Ok(())
}

/// Validate Slice 1 extent CLI conflicts and exit `2` on violation.
#[allow(clippy::too_many_arguments)]
pub(super) fn validate_extent_cli(
    args: &rustymetal::extent::ExtentCliArgs,
    has_mc: bool,
    has_multi: bool,
    cfg: &rustymetal::serve::ServeConfig,
    slots_auto: bool,
) {
    if let Err(msg) = rustymetal::extent::cli::validate_serve_conflicts(
        args, has_mc, has_multi, !cfg.lora.is_empty(), cfg.lora_init_without_apply,
        cfg.mtp_draft_k, cfg.mtp_model.is_some(), cfg.slots, slots_auto,
    ) {
        eprintln!("{msg}");
        std::process::exit(2);
    }
}

pub(super) fn parse_extent_cli(name: &str, val: String, out: &mut rustymetal::extent::ExtentCliArgs) {
    if let Err(msg) = rustymetal::extent::cli::parse_extent_flag(name, val, out) {
        eprintln!("{msg}");
        std::process::exit(2);
    }
}

pub(super) fn apply_low_mem_defaults(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    attn: &mut Option<rustymetal::AttnImpl>,
    explicit_prefill_chunk: bool,
) {
    use rustymetal::serve::config::ExplicitServeOverrides;
    if !explicit_prefill_chunk {
        cfg.prefill_chunk = 512;
    }
    if cfg.rewind_slots.is_none() {
        cfg.rewind_slots = Some(rustymetal::serve::LOW_MEM_REWIND_SLOTS);
    }
    if cfg.rewind_budget_mib.is_none() {
        cfg.rewind_budget_mib = Some(rustymetal::serve::LOW_MEM_REWIND_BUDGET_MIB);
    }
    if attn.is_none() && model.low_mem_flash() {
        *attn = Some(rustymetal::AttnImpl::Flash);
    }
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    let prelim_attn = attn.unwrap_or(rustymetal::AttnImpl::Exact);
    if cfg.kv_config.quant.is_none()
        && cfg.kv_config.store_dtype.is_none()
        && !cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT)
        && !(prelim_attn == rustymetal::AttnImpl::Flash && cfg.kv_config.window.is_some())
    {
        let probe = rustymetal::kvcache::KvCacheConfig {
            quant: Some(rustymetal::kvcache::KvQuant::Q8),
            ..cfg.kv_config
        };
        if model.new_cache_with(probe).is_ok() {
            cfg.kv_config.quant = Some(rustymetal::kvcache::KvQuant::Q8);
        }
    }
}

pub(super) fn run_single_server(
    listener: std::net::TcpListener, model: &rustymetal::nn::LlamaModel, draft: Option<&rustymetal::nn::LlamaModel>,
    tok: &rustymetal::tokenizer::Tokenizer, cfg: rustymetal::serve::ServeConfig,
) -> rustymetal::Result<()> {
    let sidecar = cfg.draft_head.is_some();
    let result = if cfg.persist.kv_spill.enabled() {
        rustymetal::gguf_write::install_interrupt_handler();
        with_interrupt_shutdown(
            |ready| rustymetal::serve::serve_with_listener_spec(listener, model, draft, tok, cfg, Some(ready)),
            rustymetal::serve::ShutdownHandle::shutdown,
        )
    } else {
        rustymetal::serve::serve_with_listener_spec(listener, model, draft, tok, cfg, None)
    };
    match result {
        Err(e) if sidecar => {
            eprintln!("{e}");
            std::process::exit(2);
        }
        Ok((_handle, result)) => result,
        Err(e) => Err(e),
    }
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
