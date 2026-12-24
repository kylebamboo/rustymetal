//! CLI flag parsing and help text for `rustymetal generate`.

use rustymetal::kvcache::KvCacheConfig;
use rustymetal::random::SamplerChainParams;
use rustymetal::serve::config::ExplicitServeOverrides;
use rustymetal::{Error, Result};

pub const HELP: &str = "\
rustymetal generate — chat and raw text generation (safetensors dir or .gguf, GPU == CPU bit-exact)

usage:
  rustymetal generate [OPTIONS] [--] <model-dir-or.gguf> <prompt> [max-tokens=64]
  rustymetal generate -m, --model <model-dir-or.gguf> [OPTIONS] [--] <prompt> [max-tokens=64]

everyday options:
  -m, --model PATH                 Model directory or .gguf path (alternative to positional <model-dir-or.gguf>)
  --temperature, --temp T          Sampling temperature >= 0 (default: 0.0 = greedy argmax)
  --top-k K                        Keep top K logits when temperature > 0 (default: 0 = disabled)
  --top-p P                        Nucleus cumulative probability in [0, 1] (default: 1.0 = disabled)
  --min-p P                        Minimum probability relative to top choice in [0, 1] (default: 0.0 = disabled)
  --seed N                         Philox-4x32-10 PRNG seed for reproducible sampling (default: 0)
  --system PROMPT                  Optional system message prepended in chat mode
  --raw                            Skip automatic chat template wrapping
  --adapter, --lora DIR            Attach a PEFT / Unsloth / rustymetal LoRA adapter directory
  --low-mem                        Low-memory preset (256 MiB pool cap, 512 prefill chunk, flash + q8 KV where supported)
  -h, --help                       Print this help and exit

chat, multimodal & extended sampling options:
  --jinja / --no-jinja             Render GGUF/HF Jinja2 chat_template (default: --jinja on)
  --chat-template NAME_OR_JINJA    Override chat template (preset name or inline Jinja2 string)
  --chat-template-file PATH        Load override Jinja2 chat template from file
  --chat-template-kwargs JSON      Extra JSON object kwargs passed to Jinja2 chat template
  -mm, --mmproj PATH               Multimodal projector GGUF (repeatable for vision + audio projectors)
  --image-min-tokens N             Minimum merged vision tokens per image (default: projector default)
  --image-max-tokens N             Maximum merged vision tokens per image (default: projector default, cap 8192)
  --allow-mmproj-mismatch          Override non-structural --mmproj task/name-tag mismatch warning
  --image FILE                     Image for the prompt (repeatable; JPEG/PNG/GIF/BMP/WebP; needs --mmproj):
                                   each image goes before the prompt text, as the reference CLI does
  --audio FILE                     16 kHz WAV audio clip for the prompt (repeatable; needs an audio --mmproj)
  --add-special                    Prepend configured BOS/special tokens (requires --raw)
  --top-n-sigma N                  Drop logits more than N std devs below max (default: -1.0 = disabled)
  --typical, --typical-p P         Locally typical sampling mass in (0, 1] (default: 1.0 = disabled)
  --xtc-probability P              XTC coin-flip probability in [0, 1] (default: 0.0 = disabled)
  --xtc-threshold T                XTC probability threshold in [0, 1]; > 0.5 disables XTC (default: 0.1)
  --repeat-penalty P               Multiplicative repetition penalty > 0 (default: 1.0 = disabled)
  --repeat-last-n N                History window for penalties (-1 = full, 0 = off; default: 64)
  --frequency-penalty, --freq-penalty P  Additive per-occurrence penalty (default: 0.0)
  --presence-penalty, --pres-penalty P   Additive flat presence penalty (default: 0.0)
  --dry-multiplier M               DRY n-gram repetition penalty multiplier >= 0 (default: 0.0 = disabled)
  --dry-base B                     DRY exponential base >= 1.0 (default: 1.75)
  --dry-allowed-length N           Unpenalized n-gram repeat length (default: 2)
  --dry-penalty-last-n N           History window for DRY (-1 = full, 0 = off; default: -1)
  --dry-sequence-breaker STR       Add DRY sequence breaker (repeatable; --no-dry-breakers clears defaults)
  --mirostat 0|2                   Mirostat mode: 0 = off, 2 = Mirostat v2 (default: 0; v1 is unsupported)
  --mirostat-ent, --mirostat-tau T Mirostat v2 target surprise tau > 0 (default: 5.0)
  --mirostat-lr, --mirostat-eta E  Mirostat v2 learning rate eta >= 0 (default: 0.1)

advanced / research options:
  --fuse-adapter DIR               Load a PEFT / Unsloth / rustymetal LoRA adapter and merge it into the dense float weights at load
                                   (each weight keeps its dtype; refuses quantised bases; not with --adapter or --mtp K > 0)
  --wsp-patch PATH                 Apply a WSP edits.json (v2) or session.json (v1) overlay onto dense safetensors W0 at load
  --allow-routed-experts           Opt in to routed MoE expert targets (MoeDown/Gemma4MoeDown) when applying --wsp-patch
  --attn exact|flash               Attention kernel (default: exact; use flash above ~4k-8k tokens)
  --matmul exact|split-k           Dense matmul kernel (default: exact; split-k uses 256-elem segments)
  --kv-dtype default|bf16|f16|f32  KV store dtype (default: bf16 on f32/GGUF models, else activation dtype)
  --kv-quant none|q8|q4|tq4|tq-k8v4  KV quantisation (default: none; q8/tq4/tq-k8v4 pair with flash)
  --[no-]kv-tq4-protect-boundaries   Keep first & last full-attention layers in Q8 under tq4/tq-k8v4 (default: on)
  --kv-window N                    Sliding-window ring KV cache capacity >= 1 (default: full history)
  --kv-sinks S                     Pinned initial sink tokens >= 0 (requires --kv-window; typically 4)
  --prefill-chunk N                Split prompt prefill into N-token chunks (default: unchunked; 512 if windowed)
  --mtp[=K], --mtp K, --no-mtp     MTP lossless speculative decoding (Qwen4, DeepSeek2 / GLM, GLM-5; K=1..3;
                                   0 / --no-mtp disables; the DeepSeek2 / GLM / GLM-5 head is loaded only with K > 0;
                                   K > 0 is refused with --adapter, --fuse-adapter, or --draft-model)
  --mtp-min-accept P               Rolling EMA acceptance threshold below which adaptive MTP backs off
                                   to periodic one-token re-probing (range [0, 1], default: 0.12)
  -md, --draft-model, --model-draft PATH  Draft model (.gguf or dir, same vocab, attention-only) for speculative decoding
                                   (full sampler chain; same tokens as without it for a given --seed)
  --draft-k, --draft-max K         Max draft tokens per speculative step (1..=7, default: 4)
  --offload auto|none|engram|moe|layer  NVMe SSD offload mode (default: auto)
  --mem-budget BYTES               Override working-set memory budget >= 1M (e.g. 512M, 48G; alias --mem-budget-mib N)
  --moe-cache-mib N                MoE hot-expert slot cache size in MiB (0..=65536; 0 = auto)
  --pin-moe-layers L0,L1,...       Pin physical MoE layer IDs resident in RAM (repeatable)
  --ple, --shard PATH              External GGUF shard overriding per_layer_token_embd.weight (repeatable)
  --engram PATH                    External GGUF shard supplying Engram lookup tables (repeatable)
  --f32-residual                   F32 residual stream on F16/BF16 GGUF files (zero-copy 16-bit weights)
  --prefetch                       Read the GGUF weight files into the page cache in the background before use
                                   (sequential readahead; a cold first token otherwise pages weights in on demand)
  --no-mmap                        Read weight files into memory instead of mapping them (the file's size in
                                   anonymous memory, nothing read from the file after loading): for a network or
                                   removable volume, where a vanishing mapped file raises SIGBUS
  --exact, --t2                    Tier T2 pure-FMA bit-exact mode (0-ULP GPU == CPU; typically 2-3x slower on GEMMs)
  --no-tune-profile                Ignore tune_profile.json and force default static Tier T1 thresholds
  --cpu                            Run on pure-Rust CPU reference stream (implies --exact)

examples:
  rustymetal generate model.gguf \"What is the capital of France?\" 256
  rustymetal generate --adapter ./my-adapter --temp 0.7 --top-p 0.9 --seed 42 model.gguf \"Hello!\" 256
  rustymetal generate --attn flash --kv-quant q8 --prefill-chunk 2048 model.gguf \"$(cat doc.txt)\" 256";

pub struct GenerateArgs {
    pub flags: Vec<String>,
    pub explicit_tune_overrides: ExplicitServeOverrides,
    pub params: SamplerChainParams,
    pub seed: u64,
    pub adapter: Option<String>,
    pub fuse_adapter: Option<String>,
    pub wsp_patch: Option<String>,
    pub allow_routed_experts: bool,
    pub kv: KvCacheConfig,
    pub attn: Option<rustymetal::AttnImpl>,
    pub matmul: rustymetal::MatmulImpl,
    pub mtp_draft_k: Option<usize>,
    pub mtp_min_accept: f32,
    pub draft_model_path: Option<String>,
    pub draft_k: usize,
    pub use_jinja: bool,
    pub chat_template: Option<String>,
    pub chat_template_kwargs: Option<String>,
    pub system_prompt: Option<String>,
    pub mmproj: Vec<String>,
    pub img_min: Option<usize>,
    pub img_max: Option<usize>,
    pub allow_mmproj_mismatch: bool,
    pub images: Vec<String>,
    pub audio: Vec<String>,
    pub offload: rustymetal::offload::OffloadOptions,
    pub low_mem: bool,
    pub dir: String,
    pub prompt: String,
    pub max_new: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: generate [-m|--model PATH] [--cpu] [--raw] [--add-special] [--temperature T] [--top-k K] [--top-p P] [--seed N] [--adapter DIR] [--fuse-adapter DIR] [--attn exact|flash] [--kv-window N] [--kv-sinks S] [--kv-quant none|q8|q4|tq4|tq-k8v4] [--[no-]kv-tq4-protect-boundaries] [--kv-dtype bf16|f16|f32|default] [--prefill-chunk N] [--] [<model-dir>] <prompt> [max-tokens]\nRun `rustymetal generate --help` for full option details."
    );
    std::process::exit(2)
}

#[derive(Debug)]
enum ParseFail {
    Usage(Option<String>),
    Error(Error),
}

pub fn parse_args(raw_args: Vec<String>) -> Result<Option<GenerateArgs>> {
    match parse_args_inner(raw_args) {
        Ok(None) => {
            println!("{HELP}");
            Ok(None)
        }
        Ok(Some(args)) => Ok(Some(args)),
        Err(ParseFail::Usage(msg)) => {
            if let Some(m) = msg {
                eprintln!("{m}");
            }
            usage()
        }
        Err(ParseFail::Error(e)) => Err(e),
    }
}

fn parse_args_inner(raw_args: Vec<String>) -> std::result::Result<Option<GenerateArgs>, ParseFail> {
    let (mut flags, mut pos) = (vec![], vec![]);
    let mut model_flag: Option<String> = None;
    let mut params = SamplerChainParams::default();
    let mut custom_breakers: Option<Vec<String>> = None;
    let mut seed = 0u64;
    let mut adapter: Option<String> = None;
    let mut fuse_adapter: Option<String> = None;
    let mut wsp_patch: Option<String> = None;
    let mut allow_routed_experts = false;
    let mut kv = KvCacheConfig::default();
    let mut tq4_protect_explicit = false;
    let mut attn: Option<rustymetal::AttnImpl> = None;
    let mut matmul = rustymetal::MatmulImpl::Exact;
    let mut mtp_draft_k: Option<usize> = None;
    let mut mtp_min_accept: f32 = rustymetal::mtp::DEFAULT_MTP_MIN_ACCEPT;
    let mut draft_model_path: Option<String> = None;
    let mut draft_k: usize = 4;
    let mut use_jinja = true;
    let mut chat_template: Option<String> = None;
    let mut chat_template_kwargs: Option<String> = None;
    let mut system_prompt: Option<String> = None;
    let mut mmproj: Vec<String> = Vec::new();
    let mut img_min: Option<usize> = None;
    let mut img_max: Option<usize> = None;
    let mut allow_mmproj_mismatch = false;
    let mut images: Vec<String> = Vec::new();
    let mut audio: Vec<String> = Vec::new();
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut low_mem = false;
    let mut explicit_tune_overrides = ExplicitServeOverrides::default();
    let mut only_pos = false;
    let mut args = raw_args.into_iter().peekable();
    while let Some(a) = args.next() {
        if !only_pos && (a == "-h" || a == "--help") {
            return Ok(None);
        } else if only_pos || !a.starts_with('-') || a == "-" {
            pos.push(a);
        } else if a == "--" {
            only_pos = true;
        } else if a == "--cpu" || a == "--raw" || a == "--add-special" || a == "--f32-residual" || a == "--exact" || a == "--t2" || a == "--no-tune-profile" || a == "--prefetch" || a == "--no-mmap" {
            flags.push(a);
        } else if a == "--low-mem" {
            low_mem = true;
        } else if a == "--allow-mmproj-mismatch" {
            allow_mmproj_mismatch = true;
        } else if a == "--allow-routed-experts" {
            allow_routed_experts = true;
        } else if a == "--mtp" {
            explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
            // `--mtp K` (a single digit 0..=3 as the next argument) or bare `--mtp` (default depth)
            mtp_draft_k = Some(match args.next_if(|v| matches!(v.as_str(), "0" | "1" | "2" | "3")) {
                Some(k) => k.parse().unwrap_or(rustymetal::qwen4::QWEN4_MTP_DEFAULT_K),
                None => rustymetal::qwen4::QWEN4_MTP_DEFAULT_K,
            });
        } else if a == "--no-mtp" {
            explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
            mtp_draft_k = Some(0);
        } else if a == "--jinja" {
            use_jinja = true;
        } else if a == "--no-jinja" {
            use_jinja = false;
        } else if a == "--no-dry-breakers" {
            custom_breakers = Some(Vec::new());
        } else if rustymetal::offload::cli::parse_kv_flag(&a, &mut kv, &mut tq4_protect_explicit) {
        } else {
            // valued flags: `--name value`, `-m value`, `--name=value`, `-m=value`
            let (name, mut inline) = match a.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            };
            let mut take_val = || {
                inline.take().or_else(|| args.next()).ok_or_else(|| {
                    ParseFail::Usage(Some(format!("{name} needs a value")))
                })
            };
            let bad = |what: &str, value: &str| {
                ParseFail::Usage(Some(format!("{name}: expected {what}, got {value:?}")))
            };
            match name.as_str() {
                "-m" | "--model" => {
                    if model_flag.is_some() {
                        return Err(ParseFail::Usage(Some(
                            "duplicate model: -m/--model specified more than once".into(),
                        )));
                    }
                    let value = take_val()?;
                    if value.is_empty() {
                        return Err(ParseFail::Usage(Some(format!("{name} needs a value"))));
                    }
                    model_flag = Some(value);
                }
                "--temperature" | "--temp" => {
                    let v = take_val()?;
                    params.temperature = v.parse().map_err(|_| bad("a number", &v))?;
                }
                "--top-k" => {
                    let v = take_val()?;
                    params.top_k = v.parse().map_err(|_| bad("a non-negative integer", &v))?;
                }
                "--top-p" => {
                    let v = take_val()?;
                    params.top_p = v.parse().map_err(|_| bad("a number in [0, 1]", &v))?;
                }
                "--min-p" => {
                    let v = take_val()?;
                    params.min_p = v.parse().map_err(|_| bad("a number in [0, 1]", &v))?;
                }
                "--top-n-sigma" => {
                    let v = take_val()?;
                    params.top_n_sigma = v.parse().map_err(|_| bad("a number", &v))?;
                }
                "--typical" | "--typical-p" => {
                    let v = take_val()?;
                    params.typical_p = v.parse().map_err(|_| bad("a number in (0, 1]", &v))?;
                }
                "--xtc-probability" => {
                    let v = take_val()?;
                    params.xtc_probability = v.parse().map_err(|_| bad("a number in [0, 1]", &v))?;
                }
                "--xtc-threshold" => {
                    let v = take_val()?;
                    params.xtc_threshold = v.parse().map_err(|_| bad("a number in [0, 1]", &v))?;
                }
                "--repeat-penalty" => {
                    let v = take_val()?;
                    params.repeat_penalty = v.parse().map_err(|_| bad("a positive number", &v))?;
                }
                "--repeat-last-n" => {
                    let v = take_val()?;
                    params.repeat_last_n = v.parse().map_err(|_| bad("a 32-bit integer", &v))?;
                }
                "--frequency-penalty" | "--freq-penalty" => {
                    let v = take_val()?;
                    params.frequency_penalty = v.parse().map_err(|_| bad("a number", &v))?;
                }
                "--presence-penalty" | "--pres-penalty" => {
                    let v = take_val()?;
                    params.presence_penalty = v.parse().map_err(|_| bad("a number", &v))?;
                }
                "--dry-multiplier" => {
                    let v = take_val()?;
                    params.dry_multiplier = v.parse().map_err(|_| bad("a non-negative number", &v))?;
                }
                "--dry-base" => {
                    let v = take_val()?;
                    params.dry_base = v.parse().map_err(|_| bad("a number >= 1.0", &v))?;
                }
                "--dry-allowed-length" => {
                    let v = take_val()?;
                    params.dry_allowed_length = v.parse().map_err(|_| bad("a non-negative integer", &v))?;
                }
                "--dry-penalty-last-n" => {
                    let v = take_val()?;
                    params.dry_penalty_last_n = v.parse().map_err(|_| bad("a 32-bit integer", &v))?;
                }
                "--dry-sequence-breaker" => custom_breakers.get_or_insert_with(Vec::new).push(take_val()?),
                "--mirostat" => {
                    let v = take_val()?;
                    params.mirostat = v.parse().map_err(|_| bad("0 or 2", &v))?;
                }
                "--mirostat-ent" | "--mirostat-tau" => {
                    let v = take_val()?;
                    params.mirostat_tau = v.parse().map_err(|_| bad("a positive number", &v))?;
                }
                "--mirostat-lr" | "--mirostat-eta" => {
                    let v = take_val()?;
                    params.mirostat_eta = v.parse().map_err(|_| bad("a non-negative number", &v))?;
                }
                "--seed" => {
                    let v = take_val()?;
                    seed = v.parse().map_err(|_| bad("a non-negative integer", &v))?;
                }
                "--adapter" | "--lora" => adapter = Some(take_val()?),
                "--fuse-adapter" => fuse_adapter = Some(take_val()?),
                "--wsp-patch" => wsp_patch = Some(take_val()?),
                "--kv-window" => {
                    let v = take_val()?;
                    kv.window = Some(v.parse().map_err(|_| bad("a positive integer", &v))?);
                }
                "--kv-sinks" => {
                    let v = take_val()?;
                    kv.sinks = v.parse().map_err(|_| bad("a non-negative integer", &v))?;
                }
                "--prefill-chunk" => {
                    explicit_tune_overrides.insert(ExplicitServeOverrides::PREFILL_CHUNK);
                    let v = take_val()?;
                    kv.prefill_chunk = Some(v.parse().map_err(|_| bad("a positive integer", &v))?);
                }
                "--kv-quant" => {
                    explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT);
                    let v = take_val()?;
                    kv.quant = rustymetal::kvcache::parse_kv_quant(&v)
                        .map_err(|e| ParseFail::Usage(Some(format!("{name}: {e}"))))?;
                }
                "--kv-dtype" => {
                    explicit_tune_overrides.insert(ExplicitServeOverrides::KV_QUANT);
                    let v = take_val()?;
                    kv.store_dtype = rustymetal::kvcache::parse_kv_dtype(&v)
                        .map_err(|e| ParseFail::Usage(Some(format!("{name}: {e}"))))?;
                }
                "--attn" => {
                    explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
                    let v = take_val()?;
                    attn = Some(v.parse().map_err(|_| bad("exact or flash", &v))?);
                }
                "--matmul" => {
                    let v = take_val()?;
                    matmul = v.parse().map_err(|_| bad("exact or split-k", &v))?;
                }
                "--mtp" => {
                    explicit_tune_overrides.insert(ExplicitServeOverrides::SPEC_K);
                    let v = take_val()?;
                    mtp_draft_k = Some(
                        v.parse().ok().filter(|k| *k <= 3).ok_or_else(|| bad("0, 1, 2, or 3", &v))?,
                    );
                }
                "--mtp-min-accept" => {
                    let v = take_val()?;
                    mtp_min_accept = v.parse().map_err(|_| bad("a probability in [0, 1]", &v))?;
                    if !(0.0..=1.0).contains(&mtp_min_accept) {
                        return Err(bad("a probability in [0, 1]", &v));
                    }
                }
                "-md" | "--draft-model" | "--model-draft" => draft_model_path = Some(take_val()?),
                "--draft-k" | "--draft-max" => {
                    let v = take_val()?;
                    draft_k = v.parse().map_err(|_| bad("an integer in 1..=7", &v))?;
                    if !(1..=rustymetal::spec::MAX_SPEC_DRAFT_K).contains(&draft_k) {
                        return Err(bad("an integer in 1..=7", &v));
                    }
                }
                "--chat-template" => chat_template = Some(take_val()?),
                "--chat-template-file" => {
                    let v = take_val()?;
                    let s = std::fs::read_to_string(&v).map_err(|e| {
                        ParseFail::Error(Error::Io(format!("read --chat-template-file {v}: {e}")))
                    })?;
                    chat_template = Some(s);
                }
                "--chat-template-kwargs" => chat_template_kwargs = Some(take_val()?),
                "--system" => system_prompt = Some(take_val()?),
                "-mm" | "--mmproj" => mmproj.push(take_val()?),
                "--image-min-tokens" => {
                    let v = take_val()?;
                    img_min = Some(v.parse().map_err(|_| bad("a positive integer", &v))?);
                }
                "--image-max-tokens" => {
                    let v = take_val()?;
                    img_max = Some(v.parse().map_err(|_| bad("a positive integer", &v))?);
                }
                "--image" => images.push(take_val()?),
                "--audio" => audio.push(take_val()?),
                _ if rustymetal::offload::cli::is_offload_flag(name.as_str()) => {
                    let v = take_val()?;
                    rustymetal::offload::cli::parse_offload_flag(name.as_str(), &v, &mut offload)
                        .map_err(|what| bad(what, &v))?;
                }
                _ => return Err(ParseFail::Usage(Some(format!("unknown flag {name}")))),
            }
        }
    }
    if let Some(cb) = custom_breakers {
        params.dry_sequence_breakers = cb;
    }
    if let Err(e) = params.validate() {
        return Err(ParseFail::Usage(Some(e.to_string())));
    }
    if fuse_adapter.is_some() && adapter.is_some() {
        return Err(ParseFail::Usage(Some(
            "--fuse-adapter cannot be combined with --adapter (fuse merges one adapter into the weights at load); drop one of them".into(),
        )));
    }
    if mtp_draft_k.is_some_and(|k| k > 0) {
        if adapter.is_some() {
            return Err(ParseFail::Usage(Some(
                "--mtp cannot be combined with --adapter (MTP decoding does not run with a LoRA adapter); drop one of them".into(),
            )));
        }
        if fuse_adapter.is_some() {
            return Err(ParseFail::Usage(Some(
                "--mtp cannot be combined with --fuse-adapter (MTP decoding does not run with a LoRA adapter); drop one of them".into(),
            )));
        }
        if draft_model_path.is_some() {
            return Err(ParseFail::Usage(Some(
                "--mtp cannot be combined with --draft-model (choose one speculative decoder)".into(),
            )));
        }
    }
    let cpu = flags.iter().any(|a| a == "--cpu");
    let no_mmap = flags.iter().any(|a| a == "--no-mmap");
    if let Err(msg) = rustymetal::offload::cli::validate_cli_combinations(&offload, no_mmap, cpu) {
        return Err(ParseFail::Usage(Some(msg)));
    }
    if allow_routed_experts && wsp_patch.is_none() {
        return Err(ParseFail::Error(Error::InvalidArgument(
            "--allow-routed-experts requires --wsp-patch".into(),
        )));
    }
    if let Err(msg) = rustymetal::offload::cli::validate_kv_cli_flags(&kv, tq4_protect_explicit) {
        return Err(ParseFail::Usage(Some(msg.to_string())));
    }
    let is_raw = flags.iter().any(|a| a == "--raw");
    let add_special = flags.iter().any(|a| a == "--add-special");
    if add_special && !is_raw {
        return Err(ParseFail::Usage(Some(
            "--add-special needs --raw (a chat-wrapped prompt already has its special tokens)".into(),
        )));
    }
    let (dir, prompt, max_new) = if let Some(m) = model_flag {
        let Some(prompt) = pos.first().cloned() else {
            return Err(ParseFail::Usage(None));
        };
        if pos.len() > 2 {
            return Err(ParseFail::Usage(Some(
                "duplicate model: do not pass positional <model> with -m/--model".into(),
            )));
        }
        let max_new: usize = match pos.get(1) {
            None => 64,
            Some(s) => s.parse().map_err(|_| {
                ParseFail::Usage(Some(format!(
                    "duplicate model or invalid max-tokens {s:?}: with -m/--model, pass <prompt> [max-tokens]"
                )))
            })?,
        };
        (m, prompt, max_new)
    } else {
        let (Some(dir), Some(prompt)) = (pos.first().cloned(), pos.get(1).cloned()) else {
            return Err(ParseFail::Usage(None));
        };
        if pos.len() > 3 {
            return Err(ParseFail::Usage(None));
        }
        let max_new: usize = match pos.get(2) {
            None => 64,
            Some(s) => s.parse().map_err(|_| {
                ParseFail::Usage(Some(format!(
                    "max-tokens must be a non-negative integer, got {s:?}"
                )))
            })?,
        };
        (dir, prompt, max_new)
    };
    Ok(Some(GenerateArgs {
        flags,
        explicit_tune_overrides,
        params,
        seed,
        adapter,
        fuse_adapter,
        wsp_patch,
        allow_routed_experts,
        kv,
        attn,
        matmul,
        mtp_draft_k,
        mtp_min_accept,
        draft_model_path,
        draft_k,
        use_jinja,
        chat_template,
        chat_template_kwargs,
        system_prompt,
        mmproj,
        img_min,
        img_max,
        allow_mmproj_mismatch,
        images,
        audio,
        offload,
        low_mem,
        dir,
        prompt,
        max_new,
    }))
}

#[cfg(test)]
mod tests {
    use super::{ParseFail, parse_args_inner};

    fn args(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    fn expect_usage(xs: &[&str]) -> Option<String> {
        match parse_args_inner(args(xs)) {
            Err(ParseFail::Usage(msg)) => msg,
            other => panic!("expected ParseFail::Usage for {xs:?}, got {:?}", other.map(|o| o.map(|a| (a.dir, a.prompt, a.max_new)))),
        }
    }

    #[test]
    fn generate_model_flag_positional_compat_and_unknown_single_dash_rejection() {
        // 1. `-m` / `--model` (space-separated and `=PATH` forms) parse model + prompt + optional max-tokens.
        for (argv, want_max) in [
            (&["-m", "/tmp/m", "hi"][..], 64usize),
            (&["--model", "/tmp/m", "hi"][..], 64),
            (&["-m=/tmp/m", "hi", "32"][..], 32),
            (&["--model=/tmp/m", "hi", "16"][..], 16),
        ] {
            let Ok(Some(parsed)) = parse_args_inner(args(argv)) else {
                panic!("expected Ok(Some) for {argv:?}");
            };
            assert_eq!(parsed.dir, "/tmp/m", "{argv:?}");
            assert_eq!(parsed.prompt, "hi", "{argv:?}");
            assert_eq!(parsed.max_new, want_max, "{argv:?}");
        }

        // 2. Backward-compatible positional `<model> <prompt> [max-tokens]` and `-mm` / `-mm=PATH`.
        let Ok(Some(pos)) = parse_args_inner(args(&["-mm=/tmp/vis.gguf", "/tmp/m", "hi", "12"])) else {
            panic!("expected positional parse to succeed");
        };
        assert_eq!((pos.dir.as_str(), pos.prompt.as_str(), pos.max_new), ("/tmp/m", "hi", 12));
        assert_eq!(pos.mmproj, vec!["/tmp/vis.gguf".to_string()]);

        // 3. Bare `-` and tokens after `--` stay positional.
        let Ok(Some(bare_dash)) = parse_args_inner(args(&["-m", "/tmp/m", "-"])) else {
            panic!("expected bare `-` prompt to succeed");
        };
        assert_eq!((bare_dash.dir.as_str(), bare_dash.prompt.as_str()), ("/tmp/m", "-"));
        let Ok(Some(after_dd)) = parse_args_inner(args(&["-m", "/tmp/m", "--", "-z", "8"])) else {
            panic!("expected `-- -z 8` to succeed");
        };
        assert_eq!((after_dd.dir.as_str(), after_dd.prompt.as_str(), after_dd.max_new), ("/tmp/m", "-z", 8));

        // 4. Unknown single-dash and double-dash flags fail closed naming the flag (even as last arg).
        for (argv, flag) in [
            (&["-z", "/tmp/m", "hi"][..], "-z"),
            (&["-z"][..], "-z"),
            (&["/tmp/m", "hi", "-z"][..], "-z"),
            (&["-x=1", "/tmp/m", "hi"][..], "-x"),
            (&["--no-such-flag", "/tmp/m", "hi"][..], "--no-such-flag"),
        ] {
            let msg = expect_usage(argv);
            assert_eq!(msg.as_deref(), Some(format!("unknown flag {flag}").as_str()), "{argv:?}");
        }

        // 5. Duplicate model specifications and empty `-m=` / `--model=` fail closed.
        for dup in [
            &["-m", "/tmp/a", "/tmp/b", "hi"][..],
            &["-m", "/tmp/a", "/tmp/b", "hi", "64"][..],
            &["-m", "/tmp/a", "-m", "/tmp/b", "hi"][..],
            &["-m", "/tmp/a", "--model=/tmp/b", "hi"][..],
        ] {
            let msg = expect_usage(dup);
            assert!(
                msg.as_deref().is_some_and(|m| m.contains("duplicate model")),
                "expected duplicate model error for {dup:?}, got {msg:?}"
            );
        }
        assert_eq!(expect_usage(&["-m=", "hi"]).as_deref(), Some("-m needs a value"));
        assert_eq!(expect_usage(&["--model=", "hi"]).as_deref(), Some("--model needs a value"));
    }

    #[test]
    fn generate_speculative_adapter_and_mem_budget_symmetry() {
        // 1. `-md`, `--draft-model`, `--model-draft`, `--draft-k`, `--draft-max`, `--lora`, `--adapter`, `--mem-budget`.
        for (argv, want_draft, want_k, want_ad, want_mib) in [
            (&["-md", "/tmp/d.gguf", "--draft-max", "6", "--lora", "/tmp/l", "--mem-budget", "48G", "/tmp/m", "hi"][..], "/tmp/d.gguf", 6usize, "/tmp/l", 49152u64),
            (&["--model-draft=/tmp/d2.gguf", "--draft-k=3", "--adapter=/tmp/a", "--mem-budget=512M", "/tmp/m", "hi"][..], "/tmp/d2.gguf", 3, "/tmp/a", 512),
            (&["-md=/tmp/d3.gguf", "--draft-max=7", "--lora=/tmp/l2", "--mem-budget-mib", "49152", "/tmp/m", "hi"][..], "/tmp/d3.gguf", 7, "/tmp/l2", 49152),
        ] {
            let Ok(Some(p)) = parse_args_inner(args(argv)) else { panic!("expected Ok(Some) for {argv:?}"); };
            assert_eq!(p.draft_model_path.as_deref(), Some(want_draft), "{argv:?}");
            assert_eq!(p.draft_k, want_k, "{argv:?}");
            assert_eq!(p.adapter.as_deref(), Some(want_ad), "{argv:?}");
            assert_eq!(p.offload.mem_budget_mib, Some(want_mib), "{argv:?}");
        }

        // 2. Explicit `--mtp K > 0` refuses `-md`/`--draft-model`/`--model-draft` and `--lora`; `--fuse-adapter` refuses `--lora`.
        for (argv, needle) in [
            (&["--mtp", "2", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..], "--mtp cannot be combined with --draft-model (choose one speculative decoder)"),
            (&["--mtp=1", "--model-draft=/tmp/d.gguf", "/tmp/m", "hi"][..], "--mtp cannot be combined with --draft-model (choose one speculative decoder)"),
            (&["--mtp", "2", "--lora", "/tmp/l", "/tmp/m", "hi"][..], "--mtp cannot be combined with --adapter"),
            (&["--fuse-adapter", "/tmp/a", "--lora", "/tmp/b", "/tmp/m", "hi"][..], "--fuse-adapter cannot be combined with --adapter"),
            (&["--mem-budget", "512K", "/tmp/m", "hi"][..], "--mem-budget: expected a byte size >= 1M (e.g. 512M, 48G), got \"512K\""),
        ] {
            let msg = expect_usage(argv);
            assert!(msg.as_deref().is_some_and(|m| m.contains(needle)), "{argv:?}: expected {needle:?}, got {msg:?}");
        }

        // 3. `--no-mtp`, `--mtp 0`, and `--mtp=0` remain valid with `-md` / `--lora`.
        for argv in [
            &["--no-mtp", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..],
            &["--mtp", "0", "-md", "/tmp/d.gguf", "/tmp/m", "hi"][..],
            &["--mtp=0", "--lora", "/tmp/l", "/tmp/m", "hi"][..],
        ] {
            assert!(matches!(parse_args_inner(args(argv)), Ok(Some(_))), "{argv:?}");
        }
    }
}
