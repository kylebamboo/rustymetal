//! Multi-slot OpenAI- and reference-server-compatible HTTP server (`rustymetal serve`).
//!
//! Loads a safetensors directory or `.gguf` (including multi-shard `*-00001-of-0000N.gguf`) once
//! into unified memory and shares it across `--slots N` (`-np N`, default `2`) cooperative KV
//! cache slots on `http://<host>:<port>`.

mod cli;
mod encoder;

use cli::{HELP, default_alias, has_modules_to_save};
use encoder::{EncoderFlags, LoadingResponder, run_encoder_serve};
use rustymetal::nn::LlamaModel;
use rustymetal::preflight::autotune::parse_byte_size;
use rustymetal::serve::config::ExplicitServeOverrides;
use rustymetal::serve::profile::{ExplicitServeFlags, apply_serve_tune_profile_with_attn};
use rustymetal::serve::{
    LoraSpec, ModelEntryConfig, RouterConfig, ServeConfig, ServeProfile, load_router_config_file,
};
use rustymetal::tokenizer::Tokenizer;
use rustymetal::{AttnImpl, Device, Error, MatmulImpl, Result};
use std::net::TcpListener;
use std::path::Path;
use std::time::Instant;

#[allow(dead_code)]
fn main() -> Result<()> {
    run_cli(std::env::args().skip(1).collect())
}

pub fn run_cli(raw_args: Vec<String>) -> Result<()> {
    let usage = || -> ! {
        eprintln!(
            "usage: rustymetal serve [--host ADDR] [--port PORT] [--slots N] [--ctx-size N] [--alias NAME] [OPTIONS] <model-dir-or.gguf>\nRun `rustymetal serve --help` for full option details."
        );
        std::process::exit(2)
    };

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
    let mut only_pos = false;
    let mut draft_path: Option<String> = None;
    let mut wsp_patch: Option<String> = None;
    let mut wsp_scales = rustymetal::wsp::WspScaleArgs::default();
    let mut allow_routed_experts = false;
    let mut mmproj: Vec<std::path::PathBuf> = Vec::new();
    let mut allow_mmproj_mismatch = false;
    let mut tq4_protect_explicit = false;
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
            if model_opt.is_some() {
                eprintln!("unexpected extra positional argument {a:?}");
                usage();
            }
            model_opt = Some(a);
        } else if a == "--cpu" {
            cpu = true;
        } else if a == "--exact" || a == "--t2" {
            exact_t2 = true;
        } else if a == "--no-tune-profile" {
            cfg.no_tune_profile = true;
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
        } else if a == "--allow-mmproj-mismatch" {
            allow_mmproj_mismatch = true;
        } else if a == "--allow-routed-experts" {
            allow_routed_experts = true;
        } else if rustymetal::offload::cli::parse_kv_flag(&a, &mut cfg.kv_config, &mut tq4_protect_explicit) {
            cfg.explicit_tune_overrides.insert(rustymetal::serve::config::ExplicitServeOverrides::TQ4_BOUNDARIES);
        } else {
            let (name, inline) = match a.split_once('=') {
                Some((n, v)) => (n.to_string(), Some(v.to_string())),
                None => (a.clone(), None),
            };
            let Some(val) = inline.or_else(|| args.next()) else {
                eprintln!("{name} needs a value");
                usage()
            };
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
                "--control-vector" => cvecs.push((val, 1.0)),
                "--control-vector-scaled" => {
                    let (p, sc) = val.rsplit_once(':').unwrap_or_else(|| bad("FILE:SCALE"));
                    cvecs.push((p.into(), sc.parse().unwrap_or_else(|_| bad("FILE:SCALE with a numeric scale"))));
                }
                "--wsp-patch" => wsp_patch = Some(val),
                "--wsp-scale" => {
                    wsp_scales.scale = Some(rustymetal::wsp::parse_wsp_scale_f64(&name, &val).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2)
                    }));
                }
                "--wsp-loop-scale" => {
                    wsp_scales.loop_scale = Some(rustymetal::wsp::parse_wsp_scale_f64(&name, &val).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2)
                    }));
                }
                "--wsp-coda-scale" => {
                    wsp_scales.coda_scale = Some(rustymetal::wsp::parse_wsp_scale_f64(&name, &val).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2)
                    }));
                }
                "--wsp-mtp-scale" => {
                    wsp_scales.mtp_scale = Some(rustymetal::wsp::parse_wsp_scale_f64(&name, &val).unwrap_or_else(|e| {
                        eprintln!("{e}");
                        std::process::exit(2)
                    }));
                }
                "--attn" => {
                    cfg.explicit_tune_overrides.insert(ExplicitServeOverrides::ATTN);
                    attn = Some(val.parse().unwrap_or_else(|_| bad("exact or flash")));
                }
                "--matmul" => matmul = val.parse().unwrap_or_else(|_| bad("exact or split-k")),
                "--mtp" => { explicit.mtp = true; cfg.mtp_draft_k = Some(val.parse().ok().filter(|k| *k <= 3).unwrap_or_else(|| bad("0, 1, 2, or 3"))); }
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
                "--kv-dtype" => {
                    cfg.kv_config.store_dtype = rustymetal::kvcache::parse_kv_dtype(&val).unwrap_or_else(|e| {
                        eprintln!("{name}: {e}");
                        usage()
                    });
                    explicit.kv_dtype = true;
                }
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

    if let Some(cfg_path) = models_config_path {
        if model_opt.is_some() {
            return Err(Error::InvalidArgument("with --models-config, list the models in the file's \"models\" array".into()));
        }
        rustymetal::serve::check_models_config_cli_flags(seen_flags.iter().map(String::as_str))?;
        let mut loaded = match load_router_config_file(Path::new(&cfg_path)) {
            Ok(loaded) => loaded,
            Err(Error::InvalidArgument(msg)) => {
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

    if let Err(msg) = rustymetal::offload::cli::validate_kv_cli_flags(&cfg.kv_config, tq4_protect_explicit) {
        eprintln!("{msg}");
        usage();
    }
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
        let attn_impl = attn.unwrap_or(AttnImpl::Exact);
        let mut entries = Vec::with_capacity(multi_models.len());
        for spec in multi_models {
            let (alias, path_str, model_mmproj) = rustymetal::serve::parse_model_spec(&spec);
            let alias = alias.unwrap_or_else(|| default_alias(Path::new(&path_str)));
            let mut model_cfg = cfg.clone();
            // Each model keeps its persisted KV in its own subdirectory.
            for dir in [&mut model_cfg.persist.slot_save_path, &mut model_cfg.persist.cache_disk].into_iter().flatten() {
                *dir = dir.join(&alias);
            }
            let mut e = ModelEntryConfig::from_serve(alias, Some(path_str.into()), model_cfg);
            e.device = device;
            e.exec_mode = exec_mode;
            e.attn_impl = attn_impl;
            e.matmul_impl = matmul;
            e.f32_residual = f32_residual;
            e.mmproj = model_mmproj.into_iter().map(Into::into).collect();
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
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);

    // Bind the live TCP listener at t = 0 ms and serve `503 Loading model` until weights and
    // warmup complete (matches the reference server's readiness probing, avoiding ECONNREFUSED windows).
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| Error::Io(format!("cannot bind {bind_addr}: {e}")))?;
    let loading = LoadingResponder::spawn(&listener)?;

    cfg.alias = alias_opt.unwrap_or_else(|| default_alias(path));
    let device = if cpu { Device::Cpu } else { Device::Gpu };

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
            },
            listener,
            loading,
            t0,
        );
    }
    if explicit.low_mem {
        rustymetal::alloc::set_max_cached_bytes(256 << 20);
    }
    // MTP blocks are only loaded when MTP can run (`--mtp 0` / `--no-mtp` and `--draft-model` disable it).
    let skip_mtp = cfg.mtp_draft_k == Some(0) || draft_path.is_some() || cfg.draft_head.is_some();
    let (tok, mut model) = if path.extension().is_some_and(|e| e == "gguf") {
        let g = rustymetal::gguf::Gguf::open_with_offload(path, device, &offload)?;
        g.check_arch()?;
        (
            Tokenizer::from_gguf(&g)?,
            g.load_model_with_offload(
                rustymetal::gguf::GgufLoadOptions { f32_residual, skip_mtp },
                &offload,
            )?,
        )
    } else {
        if f32_residual {
            return Err(Error::Unsupported("--f32-residual applies to .gguf files only".into()));
        }
        if !offload.is_default() {
            return Err(Error::Unsupported("offload flags apply to .gguf files only".into()));
        }
        (Tokenizer::from_file(path.join("tokenizer.json"))?, LlamaModel::load(path, device)?)
    };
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
    // Persisted KV (slot files, disk prompt cache) is only valid for the same weights: fold every
    // loaded adapter (and its startup scale) into the model identity. The per-request adapter set
    // is handled by the server (only base-set KV is persisted).
    let mut model_id = rustymetal::serve::slot_store::file_identity(path);
    for l in &cfg.lora {
        model_id.push_str(&format!("+lora:{}@{}", rustymetal::serve::slot_store::file_identity(Path::new(&l.path)), l.scale));
    }
    rustymetal::mmproj::fold_mmproj_identities(&mut model_id, &mmproj);
    if let Some(d) = model.wsp_patch_digest() {
        model_id.push_str(&format!(";wsp={}", rustymetal::sha256::format_hex(&d)));
    }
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
        if !explicit.prefill_chunk {
            cfg.prefill_chunk = 512;
        }
        if cfg.rewind_slots.is_none() {
            cfg.rewind_slots = Some(rustymetal::serve::LOW_MEM_REWIND_SLOTS);
        }
        if cfg.rewind_budget_mib.is_none() {
            cfg.rewind_budget_mib = Some(rustymetal::serve::LOW_MEM_REWIND_BUDGET_MIB);
        }
        if attn.is_none() && model.low_mem_flash() {
            attn = Some(AttnImpl::Flash);
        }
        cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
        let prelim_attn = attn.unwrap_or(AttnImpl::Exact);
        if cfg.kv_config.quant.is_none()
            && cfg.kv_config.store_dtype.is_none()
            && !cfg.explicit_tune_overrides.contains(ExplicitServeOverrides::KV_QUANT)
            && !(prelim_attn == AttnImpl::Flash && cfg.kv_config.window.is_some())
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
    model.attn_impl = attn.unwrap_or(AttnImpl::Exact);
    model.matmul_impl = matmul;
    model.exec_mode = if cpu || exact_t2 { rustymetal::ExecMode::Exact } else { rustymetal::ExecMode::Fast };
    let prof_path = rustymetal::preflight::autotune::default_tune_profile_path();
    if let Some(msg) = apply_serve_tune_profile_with_attn(prof_path.as_deref(), path, &mut model, &mut cfg, explicit) {
        eprintln!("{msg}");
    }
    let _thresholds = rustymetal::T1ThresholdsGuard::new(cfg.t1_thresholds)?;
    cfg.kv_config.prefill_chunk = Some(cfg.prefill_chunk);
    cfg.kv_config = rustymetal::kvcache::resolve_kv_config_with_notice(&model, cfg.kv_config);

    let (mmproj_weight_bytes, mmproj_modalities) = encoder::attach_causal_mmproj(
        &mut model, &tok, path, &mmproj, (img_min, img_max), allow_mmproj_mismatch,
    )?;

    let draft = if cfg.embeddings_only {
        None
    } else {
        if cfg.kv_config.quant != Some(rustymetal::kvcache::KvQuant::Auto) && cfg.kv_config.quant != Some(rustymetal::kvcache::KvQuant::Tq4) {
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
    } else {
        if explicit.slots_auto {
            let est = model.kv_estimate(
                cfg.prefill_chunk.min(cfg.ctx_size), cfg.ctx_size, &cfg.kv_config,
                rustymetal::kvcache::KvUse::MultiTurn,
            );
            let auto = rustymetal::serve::auto_slots(&model, weight_bytes as u64, est.bytes as u64, cfg.mtp_draft_k);
            eprintln!("--slots auto -> {auto}");
            cfg.slots = auto.slots;
        }
        cfg.kv_config = rustymetal::offload::cli::resolve_kv_at_load("serve", &model, cfg.kv_config, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit)?;
        let _ = model.new_cache_with(cfg.kv_config)?;
        let est = model.kv_estimate(
            cfg.prefill_chunk.min(cfg.ctx_size), cfg.ctx_size, &cfg.kv_config,
            rustymetal::kvcache::KvUse::MultiTurn,
        );
        if cfg.slots > 1 && model.gemma4.as_ref().is_some_and(|g| g.config.has_ple_or_kv_sharing()) {
            return Err(Error::Unsupported(
                "Gemma 4 PLE / KV-sharing model requires --slots 1 in this build: batched shared-KV decode is not supported yet".into(),
            ));
        }
        let other_slots_kv = est.bytes.saturating_mul(cfg.slots.saturating_sub(1));
        rustymetal::kvcache::check_memory(weight_bytes.saturating_add(other_slots_kv), &est)?;
        eprintln!(
            "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, per-slot KV @ {} ctx = {:.2} GiB x {} slots)",
            path.display(),
            t0.elapsed(),
            model.config.num_layers,
            device,
            weight_gib,
            cfg.ctx_size,
            est.bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            cfg.slots
        );

        // Startup PSO & fusion warmup (`T = 16` prefill + `T = 1` decode on a throwaway cache)
        // so the first client request avoids Metal pipeline JIT compilation stalls.
        if device == Device::Gpu
            && let Ok(mut warm_cache) = model.new_cache_with(cfg.kv_config)
        {
            let warm_tok = 0u32;
            let warm_prompt = vec![warm_tok; 16.min(cfg.ctx_size.saturating_sub(1)).max(1)];
            let tw = Instant::now();
            if let Ok(logits) = model.forward(&warm_prompt, &mut warm_cache, false) {
                let _ = logits.eval();
                if let Ok(dec) = model.forward(&[warm_tok], &mut warm_cache, false) {
                    let _ = dec.eval();
                }
            }
            eprintln!("warmed up GPU pipelines in {:.2?}", tw.elapsed());
        }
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
    cli::resolve_spec_headroom(&mut cfg, path, &model, draft.as_ref());
    cli::run_single_server(listener, &model, draft.as_ref(), &tok, cfg)
}
