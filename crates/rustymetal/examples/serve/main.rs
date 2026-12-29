//! Multi-slot OpenAI- and reference-server-compatible HTTP server (`rustymetal serve`).
//!
//! Loads a safetensors directory or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`) once
//! into unified memory and shares it across `--slots N` (`-np N`, default `1` in standalone mode) cooperative KV
//! cache slots on `http://<host>:<port>`.

mod args;
mod cli;
mod paged_startup;
mod encoder;

use cli::{HELP, default_alias, has_modules_to_save};
use encoder::{EncoderFlags, LoadingResponder, run_encoder_serve};
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::autotune::parse_byte_size;
use rustymetal::serve::config::ExplicitServeOverrides;
use rustymetal::serve::profile::{ExplicitServeFlags, unified::apply_serve_profile};
use rustymetal::serve::{
    LoraSpec, ModelEntryConfig, RouterConfig, ServeConfig, ServeProfile, load_router_config_file,
};
use rustymetal::{AttnImpl, Device, Error, MatmulImpl, Result};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    use args::usage;

    let mut cfg = ServeConfig::default();
    let mut alias_opt: Option<String> = None;
    let mut model_opt: Option<String> = None;
    let mut multi_models: Vec<String> = Vec::new();
    let mut models_config_path: Option<String> = None;
    let mut memory_budget: Option<u64> = None;
    let mut prefill_time_budget_ms: Option<u64> = None;
    let mut host_set = false;
    let mut port_set = false;
    let mut metrics_set = false;
    let mut cvecs: Vec<(String, f32)> = Vec::new();
    let mut cvec_range: Option<(usize, usize)> = None;
    let mut attn: Option<AttnImpl> = None;
    let mut explicit = ExplicitServeFlags::default();
    let mut matmul = MatmulImpl::Exact;
    let mut f32_residual = false;
    let mut exact_t2 = false;
    let mut cpu = false;
    let mut no_mmap = false;
    let mut offload = rustymetal::offload::OffloadOptions::default();
    let mut offload_flag_seen: Option<String> = None;
    let mut extent_args = rustymetal::extent::ExtentCliArgs::default();
    let mut only_pos = false;
    let mut draft_path: Option<String> = None;
    let mut wsp_patch: Option<String> = None;
    let mut wsp_scales = rustymetal::wsp::WspScaleArgs::default();
    let mut allow_routed_experts = false;
    let mut mmproj: Vec<std::path::PathBuf> = Vec::new();
    let mut allow_mmproj_mismatch = false;
    let mut tq4_protect_explicit = false;
    let mut kv_sparse_delta: Option<rustymetal::kvcache::DyadicDeltaMode> = None;
    let (mut img_min, mut img_max): (Option<usize>, Option<usize>) = (None, None);
    // Flag names as given (without `=value`), so router modes can refuse what they do not apply.
    let mut seen_flags: Vec<String> = Vec::new();

    let mut args = raw_args.into_iter().peekable();
    while let Some(a) = args.next() {
        if !only_pos && a.starts_with('-') && a != "--" {
            let name = a.split_once('=').map_or(a.as_str(), |(n, _)| n);
            seen_flags.push(name.to_string());
            if let Some(flag) = cli::serve_override_flag(name) {
                cfg.explicit_tune_overrides.insert(flag);
            }
        }
        if !only_pos && (a == "-h" || a == "--help") {
            println!("{HELP}");
            return Ok(());
        } else if !only_pos && a == "--" {
            only_pos = true;
        } else if only_pos || !a.starts_with('-') {
            args::positional(&mut model_opt, a);
        } else if a == "--cpu" {
            cpu = true;
        } else if a == "--exact" || a == "--t2" {
            exact_t2 = true;
        } else if a == "--fast" {
            exact_t2 = false;
        } else if a == "--no-tune-profile" || a == "--no-autotune" {
            cfg.no_tune_profile = true;
        } else if a == "--autotune" {
            cfg.autotune = true;
        } else if a == "--recalibrate" {
            cfg.recalibrate = true;
        } else if a == "--f32-residual" {
            f32_residual = true;
        } else if a == "--prefetch" {
            rustymetal::set_prefetch_weight_files(true);
        } else if a == "--no-mmap" {
            no_mmap = true;
            rustymetal::set_map_weight_files(false);
        } else if a == "--low-mem" {
            explicit.low_mem = true;
        } else if a == "--mtp" {
            explicit.mtp = true;
            cfg.mtp_draft_k = Some(match args.next_if(|v| matches!(v.as_str(), "0" | "1" | "2" | "3")) {
                Some(k) => k.parse().unwrap_or(rustymetal::qwen4::QWEN4_MTP_DEFAULT_K),
                None => rustymetal::qwen4::QWEN4_MTP_DEFAULT_K,
            });
        } else if a == "--no-mtp" {
            explicit.mtp = true;
            cfg.mtp_draft_k = Some(0);
        } else if a == "--metrics" {
            cfg.metrics = true;
            metrics_set = true;
        } else if a == "--spec-ngram" {
            cfg.spec.ngram = Some(true);
        } else if a == "--no-spec-ngram" {
            cfg.spec.ngram = Some(false);
        } else if a == "--sort-tools" {
            cfg.sort_tools = true;
        } else if a == "--context-shift" {
            cfg.persist.context_shift = true;
        } else if a == "--no-context-shift" {
            cfg.persist.context_shift = false;
        } else if a == "--lora-init-without-apply" {
            cfg.lora_init_without_apply = true;
        } else if a == "--control-vector-layer-range" {
            let mut num = || args.next().and_then(|v| v.parse::<usize>().ok()).unwrap_or_else(|| {
                eprintln!("--control-vector-layer-range needs two layer indices A B");
                usage()
            });
            cvec_range = Some((num(), num()));
        } else if a == "--jinja" {
            cfg.jinja = true;
        } else if a == "--no-jinja" {
            cfg.jinja = false;
        } else if a == "--no-arch-sampling-defaults" {
            cfg.arch_sampling_defaults = false;
        } else if a == "--embeddings" || a == "--embedding" {
            cfg.embeddings_only = true;
        } else if a == "--paged-kv" {
            cfg.paged_kv = true;
        } else if a == "--allow-mmproj-mismatch" {
            allow_mmproj_mismatch = true;
        } else if a == "--allow-routed-experts" {
            allow_routed_experts = true;
        } else if cli::kv_bool(&a, &mut cfg, &mut tq4_protect_explicit)
            || rustymetal::extent::cli::parse_extent_bool_flag(&a, &mut extent_args)
        {
        } else {
            let (name, val) = args::option_value(a, &mut args);
            let bad = |what: &str| -> ! {
                eprintln!("{name}: expected {what}, got {val:?}");
                usage()
            };
            match name.as_str() {
                "-m" | "--model" => {
                    if let Some(prev) = model_opt.take() {
                        multi_models.push(prev);
                    }
                    if !multi_models.is_empty() || val.contains('=') {
                        multi_models.push(val);
                    } else {
                        model_opt = Some(val);
                    }
                }
                "--models-config" => models_config_path = Some(val),
                "--memory-budget" => {
                    memory_budget = Some(parse_byte_size(&val).unwrap_or_else(|| bad("a byte count (K/M/G suffix allowed)")));
                }
                "--prefill-time-budget-ms" => {
                    let ms: u64 = val.parse().unwrap_or_else(|_| bad("a positive integer"));
                    if ms == 0 {
                        eprintln!("{name}: --prefill-time-budget-ms must be >= 1");
                        usage()
                    }
                    prefill_time_budget_ms = Some(ms);
                }
                "--host" => {
                    cfg.host = val;
                    host_set = true;
                }
                "-p" | "--port" => {
                    cfg.port = val.parse().unwrap_or_else(|_| bad("a TCP port 0..=65535"));
                    port_set = true;
                }
                "-np" | "--slots" | "--parallel" => {
                    explicit.slots_auto = val == "auto";
                    explicit.slots = !explicit.slots_auto;
                    if !explicit.slots_auto { cfg.slots = val.parse().unwrap_or_else(|_| bad("a positive integer or auto")); }
                }
                "-c" | "--ctx-size" => cfg.ctx_size = val.parse().unwrap_or_else(|_| bad("an integer >= 2")),
                "--prefill-chunk" => { cfg.prefill_chunk = val.parse().unwrap_or_else(|_| bad("a positive integer")); explicit.prefill_chunk = true; }
                "--profile" => { cfg.profile = ServeProfile::parse(&val).unwrap_or_else(|e| { eprintln!("{e}"); usage() }); explicit.profile = true; }
                "--coop-prefill-chunk" => {
                    cfg.coop_prefill_chunk = Some(val.parse().unwrap_or_else(|_| bad("a positive integer")));
                }
                "--max-tokens" | "-n" => cfg.default_max_tokens = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--alias" => alias_opt = Some(val),
                "--api-key" => cfg.api_key = Some(val),
                "--chat-template" => cfg.chat_template = Some(val),
                "--chat-template-file" => {
                    let tmpl_str = std::fs::read_to_string(&val)
                        .map_err(|e| Error::Io(format!("read --chat-template-file {val}: {e}")))?;
                    cfg.chat_template = Some(tmpl_str);
                }
                "--reasoning-cache-policy" => {
                    cfg.reasoning_cache_policy = val.parse().unwrap_or_else(|_| bad("off, rehydrate, excise, or auto"));
                }
                "--chat-template-kwargs" => cfg.chat_template_kwargs = Some(val),
                "--reasoning-format" => match val.as_str() {
                    "deepseek" | "auto" => cfg.reasoning_split = true,
                    "none" => cfg.reasoning_split = false,
                    _ => bad("deepseek or none"),
                },
                "--temp" | "--temperature" | "--top-p" | "--top-k" | "--min-p" | "--presence-penalty" | "--pres-penalty" => {
                    rustymetal::serve::parse_cli_sampling_flag(name.as_str(), &val, &mut cfg.sampling_defaults)
                        .unwrap_or_else(|what| bad(what));
                }
                "-md" | "--model-draft" | "--draft-model" => { explicit.draft_model = true; draft_path = Some(val); }
                "--draft-head" => { explicit.draft_model = true; cfg.draft_head = Some(val.into()); }
                "--spec-max-ctx" => cfg.spec.max_ctx = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "-mm" | "--mmproj" => mmproj.push(val.into()),
                "--pooling" => {
                    if val.eq_ignore_ascii_case("auto") {
                        cfg.default_pooling = None;
                    } else {
                        cfg.default_pooling = Some(rustymetal::bert::Pooling::parse(&val).unwrap_or_else(|_| bad("auto, mean, cls, last, or none")));
                    }
                }
                "--image-min-tokens" => img_min = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--image-max-tokens" => img_max = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--draft-max" | "--draft-k" | "--draft" | "--draft-n" | "--spec-draft-n-max" => {
                    cfg.spec.draft_max = val.parse().unwrap_or_else(|_| bad("an integer in 1..=16"))
                }
                "--draft-min" | "--draft-n-min" | "--spec-draft-n-min" => {
                    cfg.spec.draft_min = val.parse().unwrap_or_else(|_| bad("a non-negative integer"))
                }
                "--draft-p-min" | "--spec-draft-p-min" => {
                    cfg.spec.draft_p_min = val.parse().unwrap_or_else(|_| bad("a probability in [0, 1]"))
                }
                "--mtp-p-min" => {
                    cfg.mtp_draft_p_min = val.parse().unwrap_or_else(|_| bad("a probability in [0, 1]"))
                }
                "--mtp-min-accept" => {
                    cfg.mtp_min_accept = val.parse().unwrap_or_else(|_| bad("a probability in [0, 1]"));
                    if !(0.0..=1.0).contains(&cfg.mtp_min_accept) {
                        bad("a probability in [0, 1]");
                    }
                }
                "--pruned-draft-head" => {
                    cfg.pruned_draft_head = rustymetal::serve::parse_pruned_draft_head(&val).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2)
                    });
                    explicit.pruned_draft_head = true;
                }
                "--pruned-draft-head-table" => cfg.pruned_draft_head_table = Some(val.into()),
                "--spec-ngram-n-min" => cfg.spec.ngram_n_min = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--spec-ngram-n-max" => cfg.spec.ngram_n_max = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--spec-ngram-draft-max" => {
                    cfg.spec.ngram_draft_max = val.parse().unwrap_or_else(|_| bad("an integer in 1..=16"))
                }
                "--adapter" | "--lora" => {
                    cfg.lora.extend(val.split(',').filter(|p| !p.is_empty()).map(|p| LoraSpec { path: p.into(), scale: 1.0 }));
                }
                "--lora-scaled" => {
                    for item in val.split(',').filter(|p| !p.is_empty()) {
                        let (p, sc) = item.rsplit_once(':').unwrap_or_else(|| bad("PATH:SCALE"));
                        let scale = sc.parse().unwrap_or_else(|_| bad("PATH:SCALE with a numeric scale"));
                        cfg.lora.push(LoraSpec { path: p.into(), scale });
                    }
                }
                "--fuse-adapter" => args::set_fuse_adapter(&mut cfg.fuse_adapter, val),
                "--control-vector" => cvecs.push((val, 1.0)),
                "--control-vector-scaled" => {
                    let (p, sc) = val.rsplit_once(':').unwrap_or_else(|| bad("FILE:SCALE"));
                    cvecs.push((p.into(), sc.parse().unwrap_or_else(|_| bad("FILE:SCALE with a numeric scale"))));
                }
                "--wsp-patch" => wsp_patch = Some(val),
                "--wsp-scale" | "--wsp-loop-scale" | "--wsp-coda-scale" | "--wsp-mtp-scale" => {
                    let v = rustymetal::wsp::parse_wsp_scale_f64(&name, &val).unwrap_or_else(|e| { eprintln!("{e}"); std::process::exit(2) });
                    match name.as_str() {
                        "--wsp-scale" => wsp_scales.scale = Some(v),
                        "--wsp-loop-scale" => wsp_scales.loop_scale = Some(v),
                        "--wsp-coda-scale" => wsp_scales.coda_scale = Some(v),
                        _ => wsp_scales.mtp_scale = Some(v),
                    }
                }
                "--loop-passes" => cfg.loop_passes = Some(val.parse().ok().filter(|&n| n >= 1).unwrap_or_else(|| bad("an integer >= 1"))),
                "--attn" => {
                    if val == "auto" {
                        cfg.explicit_tune_overrides.remove(ExplicitServeOverrides::ATTN);
                        attn = None;
                    } else {
                        cfg.explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
                        attn = Some(val.parse().unwrap_or_else(|_| bad("exact, flash, or auto")));
                    }
                }
                "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--mtp" => { explicit.mtp = true; cfg.mtp_draft_k = Some(val.parse().ok().filter(|k| *k <= 3).unwrap_or_else(|| bad("0, 1, 2, or 3"))); }
                "--mtp-model" => cli::set_mtp_model(&mut cfg.mtp_model, val),
                "--slot-save-path" => cfg.persist.slot_save_path = Some(val.into()),
                "--cache-disk" => cfg.persist.cache_disk = Some(val.into()),
                "--cache-disk-max-size" => cfg.persist.cache_disk_max_size = parse_byte_size(&val).unwrap_or_else(|| bad("a byte count (K/M/G suffix allowed)")),
                "--cache-disk-min-tokens" => cfg.persist.cache_disk_min_tokens = val.parse().unwrap_or_else(|_| bad("a positive integer")),
                "--keep" => cfg.persist.n_keep = val.parse().unwrap_or_else(|_| bad("an integer >= -1")),
                "--kv-window" => cfg.kv_config.window = Some(val.parse().unwrap_or_else(|_| bad("a positive integer"))),
                "--kv-sinks" => cfg.kv_config.sinks = val.parse().unwrap_or_else(|_| bad("a non-negative integer")),
                "--rewind-slots" => {
                    let n: usize = val.parse().unwrap_or_else(|_| {
                        eprintln!("--rewind-slots: expected an integer in 0..=16, got \"{val}\"");
                        usage()
                    });
                    if n > rustymetal::serve::MAX_REWIND_SLOTS {
                        eprintln!("--rewind-slots: expected an integer in 0..=16, got \"{val}\"");
                        usage()
                    }
                    cfg.rewind_slots = Some(n);
                }
                "--rewind-budget-mib" => {
                    let mib: u64 = val.parse().unwrap_or_else(|_| {
                        eprintln!("--rewind-budget-mib: expected a non-negative integer MiB (0 = off), got \"{val}\"");
                        usage()
                    });
                    cfg.rewind_budget_mib = Some(mib);
                }
                "--kv-quant" => {
                    cfg.kv_config.quant = rustymetal::kvcache::parse_kv_quant(&val).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    });
                    explicit.kv_quant = true;
                }
                "--kv-sparse-top-k" => cfg.kv_config.dyadic_sparse = Some(cli::parse_kv_sparse_top_k(&val)),
                "--kv-sparse-delta" => {
                    kv_sparse_delta = Some(rustymetal::offload::cli::parse_kv_sparse_delta(&val).unwrap_or_else(|m| {
                        eprintln!("{m}");
                        std::process::exit(2)
                    }));
                }
                "--kv-dtype" => {
                    cfg.kv_config.store_dtype = rustymetal::kvcache::parse_kv_dtype(&val).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    });
                    explicit.kv_dtype = true;
                }
                _ if cli::is_spill(&name) => cli::spill_val(&name, val, &mut cfg),
                _ if rustymetal::extent::cli::is_extent_flag(&name) => cli::parse_extent_cli(&name, val, &mut extent_args),
                _ if rustymetal::offload::cli::is_offload_flag(name.as_str()) => {
                    rustymetal::offload::cli::parse_offload_flag(name.as_str(), &val, &mut offload)
                        .unwrap_or_else(|what| bad(what));
                    if offload_flag_seen.is_none() {
                        offload_flag_seen = Some(name);
                    }
                }
                _ => {
                    eprintln!("unknown flag {name}");
                    usage()
                }
            }
        }
    }

    if cfg.api_key.is_none() {
        cfg.api_key = cli::resolve_api_key(None, std::env::var("RUSTYMETAL_API_KEY").ok());
    }

    if let Err(msg) = rustymetal::offload::cli::validate_cli_combinations(&offload, no_mmap, cpu) {
        eprintln!("{msg}");
        usage();
    }
    if let Err(msg) = rustymetal::offload::cli::validate_serve_budget_flags(&offload, memory_budget.is_some()) {
        eprintln!("{msg}");
        usage();
    }

    // Mounted staging still requires an explicit single slot because profiles can tune defaults.
    cli::validate_extent_cli(&extent_args, models_config_path.is_some(), !multi_models.is_empty(), &cfg, explicit.slots_auto);

    if models_config_path.is_none() && multi_models.is_empty() && !explicit.slots && !explicit.slots_auto {
        cfg.slots = 1;
    }

    if let Some(cfg_path) = models_config_path {
        if model_opt.is_some() {
            return Err(Error::InvalidArgument("with --models-config, list the models in the file's \"models\" array".into()));
        }
        rustymetal::serve::check_models_config_cli_flags(seen_flags.iter().map(String::as_str))?;
        let mut loaded = match load_router_config_file(Path::new(&cfg_path)) {
            Ok(loaded) => loaded,
            Err(Error::InvalidArgument(msg) | Error::Unsupported(msg)) => {
                eprintln!("{msg}");
                std::process::exit(2);
            }
            Err(e) => return Err(e),
        };
        if host_set {
            loaded.router.host = cfg.host;
        }
        if port_set {
            loaded.router.port = cfg.port;
        }
        if cfg.api_key.is_some() {
            loaded.router.api_key = cfg.api_key;
        }
        if metrics_set {
            loaded.router.metrics = cfg.metrics;
        }
        if let Some(mb) = memory_budget {
            loaded.router.memory_budget_bytes = Some(mb);
        }
        if let Some(ms) = prefill_time_budget_ms {
            loaded.router.prefill_time_budget_ms = Some(ms);
        }
        rustymetal::reset_active_t1_thresholds();
        return cli::run_router(loaded.router, loaded.models);
    }

    if let Some(delta) = kv_sparse_delta {
        let Some(sparse) = cfg.kv_config.dyadic_sparse else {
            eprintln!("{}", rustymetal::offload::cli::ERR_KV_SPARSE_DELTA_REQUIRES_TOP_K);
            std::process::exit(2);
        };
        cfg.kv_config.dyadic_sparse = Some(sparse.with_delta_mode(delta));
    }
    args::validate_paged_kv_startup_cli(
        &mut cfg, model_opt.as_deref(), &multi_models, attn, cpu, exact_t2,
        draft_path.is_some(), explicit.low_mem, !mmproj.is_empty(), tq4_protect_explicit,
    );
    cli::validate_sidecar_flags(&mut cfg, draft_path.is_some(), &seen_flags);
    if cfg.mtp_draft_k.is_some_and(|k| k > 0) && draft_path.is_some() {
        eprintln!("--mtp cannot be combined with --draft-model (choose one speculative decoder)");
        usage();
    }

    if !multi_models.is_empty() {
        if let Some(m) = model_opt.take() {
            multi_models.push(m);
        }
        for (set, flag, hint) in [
            (cfg.mtp_model.is_some(), "--mtp-model", "set \"mtp_model\" per model in a --models-config file"),
            (cfg.fuse_adapter.is_some(), "--fuse-adapter", "set \"fuse_adapter\" per model in a --models-config file"),
            (cfg.draft_head.is_some(), "--draft-head", "set \"draft_head\" per model in a --models-config file"),
            (draft_path.is_some(), "--draft-model", "set \"draft_model\" per model in a --models-config file"),
            (!mmproj.is_empty(), "--mmproj", "name a projector per model: -m ALIAS=PATH,mmproj=PATH"),
            (img_min.is_some() || img_max.is_some(), "--image-min-tokens / --image-max-tokens", "set them per model in a --models-config file"),
            (alias_opt.is_some(), "--alias", "name each model with -m ALIAS=PATH"),
            (!cvecs.is_empty() || cvec_range.is_some(), "--control-vector*", "control vectors need a single model"),
            (wsp_patch.is_some(), "--wsp-patch", "set \"wsp_patch\" per model in a --models-config file"),
            (wsp_scales.is_any_set(), "--wsp-scale / --wsp-loop-scale / --wsp-coda-scale / --wsp-mtp-scale", "set \"wsp_scale\" / \"wsp_loop_scale\" / \"wsp_coda_scale\" / \"wsp_mtp_scale\" per model in a --models-config file"),
            (allow_routed_experts, "--allow-routed-experts", "set \"wsp_allow_routed_experts\" per model in a --models-config file"),
            (explicit.low_mem, "--low-mem", "set prefill_chunk / attn / kv_quant per model in a --models-config file"),
            (explicit.slots_auto, "--slots auto", "give --slots N, or per-model \"slots\" in a --models-config file"),
            (offload_flag_seen.is_some(), offload_flag_seen.as_deref().unwrap_or("--offload"), "offload needs a single model"),
        ] {
            if set {
                return Err(Error::InvalidArgument(format!(
                    "{flag} is not supported with -m ALIAS=PATH or several -m models ({hint})"
                )));
            }
        }
        let mut router_cfg = RouterConfig {
            host: cfg.host.clone(),
            port: cfg.port,
            api_key: cfg.api_key.clone(),
            metrics: cfg.metrics,
            memory_budget_bytes: memory_budget,
            default_model: None,
            auto_load: false,
            single_model_compat: false,
            prefill_time_budget_ms,
        };
        let device = if cpu { Device::Cpu } else { Device::Gpu };
        let exec_mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
        let attn_impl = attn.unwrap_or(if exec_mode == rustymetal::ExecMode::Fast {
            AttnImpl::Flash
        } else {
            AttnImpl::Exact
        });
        let mut entries = Vec::with_capacity(multi_models.len());
        for spec in multi_models {
            let (alias, path_str, model_mmproj) = rustymetal::serve::parse_model_spec(&spec);
            let alias = alias.unwrap_or_else(|| default_alias(Path::new(&path_str)));
            let mut model_cfg = cfg.clone();
            // Each model keeps its persisted KV in its own subdirectory.
            cli::scope_dirs(&mut model_cfg, &alias);
            let mut e = ModelEntryConfig::from_serve(alias, Some(path_str.clone().into()), model_cfg);
            e.device = device;
            e.exec_mode = exec_mode;
            e.attn_impl = attn_impl;
            e.matmul_impl = matmul;
            e.f32_residual = f32_residual;
            e.mmproj = model_mmproj.into_iter().map(Into::into).collect();
            args::validate_path_paged_kv_cli(
                Path::new(&path_str), &mut e.serve, exec_mode, false, false, !e.mmproj.is_empty(),
            );
            cli::validate_paged_kv_cli(&e.serve, Some(e.attn_impl), cpu, exact_t2, false, false, !e.mmproj.is_empty());
            cli::validate_kv_flags(&e.serve, tq4_protect_explicit, cpu || exact_t2);
            e.allow_mmproj_mismatch = allow_mmproj_mismatch;
            entries.push(e);
        }
        if entries.len() == 1 {
            router_cfg.single_model_compat = true;
            router_cfg.default_model = Some(entries[0].alias.clone());
        }
        rustymetal::reset_active_t1_thresholds();
        return cli::run_router(router_cfg, entries);
    }

    let Some(model_str) = model_opt else { usage() };
    let path = Path::new(&model_str);
    cli::resolve_sidecar_path(&mut cfg, &mut draft_path)?;
    cli::precheck_mtp_model_cli(path, cfg.mtp_model.as_deref())?;
    args::precheck_fuse_adapter_cli(&cfg, path, f32_residual, offload.mode, wsp_patch.as_deref())?;
    let wsp_patch_kind = cli::precheck_wsp_patch_cli(
        path,
        wsp_patch.as_deref(),
        &wsp_scales,
        allow_routed_experts,
        cfg.draft_head.is_none() && (!cfg.lora.is_empty() || cfg.lora_init_without_apply),
    )?;
    if prefill_time_budget_ms.is_some() {
        return Err(Error::InvalidArgument(
            "--prefill-time-budget-ms requires multi-model router mode (-m ALIAS=PATH, multiple -m, or --models-config)".into(),
        ));
    }
    if allow_routed_experts && wsp_patch.is_none() {
        return Err(Error::InvalidArgument("--allow-routed-experts requires --wsp-patch".into()));
    }
    if cvec_range.is_some() && cvecs.is_empty() {
        return Err(Error::InvalidArgument(
            "--control-vector-layer-range needs --control-vector or --control-vector-scaled".into(),
        ));
    }
    cfg.validate()?;
    if let Some(p) = cfg.loop_passes {
        let check = if rustymetal::encoder::is_encoder_path(path) {
            rustymetal::serve::refuse_decoder_options(&cfg)
        } else {
            rustymetal::nn::precheck_loop_passes_path(path, p)
        };
        if let Err(Error::InvalidArgument(msg) | Error::Unsupported(msg)) = check {
            eprintln!("{msg}");
            std::process::exit(2);
        }
    }
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    let device = if cpu { Device::Cpu } else { Device::Gpu };
    rustymetal::serve::admission::precheck_nemotron_paged(path, device, &cfg, &offload, explicit.slots_auto)?;

    // Bind immediately and serve `503 Loading model` through weight load and warmup.
    // This matches reference-server readiness probing and avoids ECONNREFUSED.
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("cannot bind {bind_addr}: {e}")))?;
    let loading = LoadingResponder::spawn(&listener)?;

    cfg.alias = alias_opt.unwrap_or_else(|| default_alias(path));

    let t0 = Instant::now();
    if rustymetal::encoder::is_encoder_path(path) {
        rustymetal::reset_active_t1_thresholds();
        let has_draft = draft_path.is_some() || cfg.draft_head.is_some();
        return run_encoder_serve(
            path,
            device,
            cpu,
            exact_t2,
            cfg,
            EncoderFlags {
                has_draft,
                mmproj: &mmproj, image_tokens: (img_min, img_max), allow_mmproj_mismatch,
                has_cvecs: !cvecs.is_empty(),
                f32_residual,
                attn,
                offload_flag: offload_flag_seen.as_deref(),
                has_extents: !extent_args.is_empty() || extent_args.allow_quant_transfer,
            },
            listener,
            loading,
            t0,
        );
    }
    if explicit.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    let extra_fds = (offload.ple_shards().len()
        + offload.engram_shards().len()
        + mmproj.len()
        + usize::from(cfg.mtp_model.is_some())) as u64;
    let est_core_fds = rustymetal::extent::estimate_core_fds(path, extra_fds);
    rustymetal::extent::precheck_extent_paths_and_fds(&extent_args, est_core_fds, None)?;
    // MTP blocks are only loaded when MTP can run (`--mtp 0` / `--no-mtp`, `--draft-model`, or `--extent*` disable it).
    let skip_mtp = cfg.paged_kv
        || cfg.mtp_draft_k == Some(0)
        || draft_path.is_some()
        || cfg.draft_head.is_some()
        || !extent_args.is_empty()
        || cfg.fuse_adapter.is_some();
    args::precheck_resident_nemochonk(
        path, device, &cfg, rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp }, &offload,
    )?;
    let (tok, mut model, core_fds) = args::load_single_model(path, device, f32_residual, skip_mtp, &offload, extra_fds, est_core_fds)?;
    cli::apply_loop_passes_cli(&mut model, cfg.loop_passes);
    if let Some(ref mp) = cfg.mtp_model {
        rustymetal::nemochonk::mtp_sidecar::attach_mtp_sidecar(&mut model, mp)?;
    }
    if let Some(ref wp) = wsp_patch {
        cli::apply_or_queue_wsp_patch_cli(
            &mut model,
            path,
            wp,
            wsp_patch_kind,
            wsp_scales,
            allow_routed_experts,
            &mut cfg,
        )?;
    }
    if let Some(dir) = cfg.fuse_adapter.as_deref() {
        cfg.fused_adapter = Some(rustymetal::serve::fuse_adapter::apply_fuse_adapter(&mut model, dir)?);
    }
    let _ext = rustymetal::serve::extent::attach_extents_to_serve(&mut model, path, &extent_args, &mut cfg, core_fds)?;
    let model_id = cli::build_model_id(path, &cfg, &mmproj, model.wsp_patch_digest());
    if cfg.lora.len() == 1 && !cfg.lora_init_without_apply && cfg.lora[0].scale == 1.0 && has_modules_to_save(&cfg.lora[0].path) {
        // modules_to_save replaces base weights: only attachable globally (no per-request selection).
        eprintln!("{}: adapter has modules_to_save: attached globally (per-request \"lora\" unavailable)", cfg.lora[0].path);
        rustymetal::lora::LoraAdapter::load_into(&cfg.lora[0].path, &mut model)?;
        cfg.lora.clear();
    }
    if !cvecs.is_empty() {
        model.steer = rustymetal::steer::load_control_vectors(&cvecs, cvec_range, &model)?;
    }
    cfg.persist.model_id = model_id;
    if explicit.low_mem {
        args::apply_low_mem_defaults(&model, &mut cfg, &mut attn, explicit.prefill_chunk);
    }
    model.matmul_impl = matmul;
    model.exec_mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    model.attn_impl = rustymetal::serve::profile::resolve_attn_for_model(attn, model.exec_mode, &model, &cfg.kv_config);
    let prof_path = rustymetal::preflight::autotune::default_tune_profile_path();
    if let Some(msg) = apply_serve_profile(prof_path.as_deref(), path, &mut model, Some(&tok), &mut cfg, explicit)? {
        eprintln!("{msg}");
    }
    let _thresholds = rustymetal::T1ThresholdsGuard::new(cfg.t1_thresholds)?;
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    let sparse_kv = cfg.kv_config.dyadic_sparse.is_some();
    if !sparse_kv && !cfg.paged_kv {
        cfg.kv_config = rustymetal::kvcache::resolve_kv_config_with_notice(&model, cfg.kv_config);
    }

    let (mmproj_weight_bytes, mmproj_modalities) = encoder::attach_causal_mmproj(
        &mut model, &tok, path, &mmproj, (img_min, img_max), allow_mmproj_mismatch,
    )?;

    let draft = if cfg.embeddings_only {
        None
    } else {
        if sparse_kv && !cfg.paged_kv {
            cfg.kv_config = rustymetal::offload::cli::resolve_kv_at_load(
                "serve", &model, cfg.kv_config, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit,
            )?;
        }
        if !cfg.paged_kv && cfg.kv_config.quant != Some(rustymetal::kvcache::KvQuant::Auto) && cfg.kv_config.quant != Some(rustymetal::kvcache::KvQuant::Tq4) {
            let _ = model.new_cache_with(cfg.kv_config)?;
        }
        match &draft_path {
            Some(dp) => Some(cli::load_draft(Path::new(dp), &model, &tok, device, f32_residual, &cfg)?),
            None => None,
        }
    };
    let media_budget = (rustymetal::vision::DEFAULT_MEDIA_BUDGET as u64).saturating_mul(mmproj_modalities as u64);
    let weight_bytes = (model.weight_bytes() + draft.as_ref().map_or(0, LlamaModel::weight_bytes))
        .saturating_add(mmproj_weight_bytes as usize)
        .saturating_add(media_budget as usize);
    let weight_gib = weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    if cfg.embeddings_only {
        cfg.slots = 0;
        eprintln!(
            "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, kv 0.0 GiB (embeddings-only))",
            path.display(),
            t0.elapsed(),
            model.config.num_layers,
            device,
            weight_gib,
        );
    } else if cfg.paged_kv {
        paged_startup::check_paged_startup(&model, &mut cfg, path, tq4_protect_explicit, weight_bytes as u64,
            explicit.slots_auto, offload.mem_budget_mib, t0.elapsed())?;
    } else {
        args::check_contiguous_startup(
            &model, &mut cfg, path, weight_bytes, sparse_kv, explicit.slots_auto, tq4_protect_explicit, t0.elapsed(),
        )?;
    }

    let local_addr = loading.local_addr();
    loading.stop();
    eprintln!(
        "rustymetal serve listening on http://{local_addr} (alias={:?}, slots={}, ctx_size={}, prefill_chunk={})",
        cfg.alias, cfg.slots, cfg.ctx_size, cfg.prefill_chunk
    );
    if cfg.draft_head.is_none() && cfg.pruned_draft_head.is_enabled() && cfg.pruned_draft_head_table.is_none() {
        cfg.pruned_draft_head_table = Some(rustymetal::mtp::default_pruned_head_table_path(Some(path)));
    }
    args::resolve_spec_headroom(&mut cfg, path, &model, draft.as_ref());
    cli::run_single_server(listener, &model, draft.as_ref(), &tok, cfg)
}
