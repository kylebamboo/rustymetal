//! Loaded-model admission for standalone paged serving.

#[allow(clippy::too_many_arguments)]
pub(super) fn check_paged_startup(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    tq4_protect_explicit: bool,
    weight_bytes: u64,
    slots_auto: bool,
    mem_budget_mib: Option<u64>,
    elapsed: std::time::Duration,
) -> rustymetal::Result<()> {
    let res = check_paged_startup_inner(
        model, cfg, path, tq4_protect_explicit, weight_bytes, slots_auto, mem_budget_mib, elapsed,
    );
    if res.is_err() {
        rustymetal::preflight::check::hook::emit_on_load_refusal(
            &rustymetal::preflight::check::hook::ModelLoadHookContext {
                path,
                device: model.device,
                exec_mode: model.exec_mode,
                ctx_tokens: Some(cfg.ctx_size),
                kv_quant: cfg.kv_config.quant,
                slots: cfg.slots.max(1),
            },
        );
    }
    res
}

#[allow(clippy::too_many_arguments)]
fn check_paged_startup_inner(
    model: &rustymetal::nn::LlamaModel,
    cfg: &mut rustymetal::serve::ServeConfig,
    path: &std::path::Path,
    tq4_protect_explicit: bool,
    weight_bytes: u64,
    slots_auto: bool,
    mem_budget_mib: Option<u64>,
    elapsed: std::time::Duration,
) -> rustymetal::Result<()> {
    use rustymetal::{kvcache::PagedKvPool, serve::paged};
    let enforce_mem_budget = matches!(
        model.arch_id(),
        rustymetal::nn::ArchId::NemotronH
            | rustymetal::nn::ArchId::MuseGlimmer
            | rustymetal::nn::ArchId::Llama4
    );
    let user_limit = if enforce_mem_budget { mem_budget_mib.map(|mib| mib.saturating_mul(1 << 20)) } else { None };
    let resident_bytes = paged::paged_resident_weight_bytes(model, weight_bytes);
    let radix_cap = rustymetal::serve::profile::effective_radix_cap(cfg.profile);
    cfg.kv_config = rustymetal::offload::cli::resolve_kv_at_load_for_paged(
        "serve", model, cfg.kv_config, Some(path), cfg.ctx_size, cfg.slots, tq4_protect_explicit, true,
    )?;
    rustymetal::serve::paged::validate_paged_kv_model(model, cfg, &cfg.kv_config)?;
    let (blk_per_slot, block_size) = rustymetal::serve::paged::paged_slot_geometry(cfg.ctx_size, cfg.kv_config.quant);
    let kv_cfg = cfg.kv_config;
    let budget_at_slots = |slots: usize, limit: Option<u64>| {
        let blocks = slots.max(1).saturating_mul(blk_per_slot);
        let raw = paged::paged_raw_bytes_for_ctx(model, &kv_cfg, cfg.ctx_size, slots, radix_cap) as u64;
        let bytes = paged::check_paged_pool_budget(
            model, &kv_cfg, blocks, resident_bytes.saturating_add(raw), limit,
        )?;
        Ok::<_, rustymetal::Error>((blocks, bytes))
    };
    if slots_auto {
        let kv_per_slot = (PagedKvPool::estimate_bucketed_bytes_for_model(model, blk_per_slot, block_size, &cfg.kv_config) as u64)
            .saturating_add(paged::paged_raw_bytes_for_ctx(model, &cfg.kv_config, cfg.ctx_size, 1, Some(0)) as u64);
        let radix = paged::paged_raw_bytes_for_ctx(model, &cfg.kv_config, cfg.ctx_size, 0, Some(radix_cap.unwrap_or(16))) as u64;
        let mut auto = rustymetal::serve::auto_slots(model, resident_bytes.saturating_add(radix), kv_per_slot, Some(0));
        if user_limit.is_some() {
            let host_slots = auto.slots;
            while auto.slots > 1 && budget_at_slots(auto.slots, user_limit).is_err() {
                auto.slots -= 1;
            }
            if auto.slots < host_slots {
                auto.ram_cap = auto.slots;
            }
        }
        eprintln!("--slots auto -> {auto}");
        cfg.slots = auto.slots;
    }
    if user_limit.is_some() {
        budget_at_slots(cfg.slots, user_limit)?;
    }
    let (nb, pb) = budget_at_slots(cfg.slots, None)?;
    let gib = 1024.0 * 1024.0 * 1024.0;
    eprintln!(
        "loaded {} in {:.2?} ({} layers, {:?}, weights {:.2} GiB, paged_kv=true (blocks={nb}, block_size={block_size}), pool {:.2} GiB)",
        path.display(), elapsed, model.config.num_layers, model.device, weight_bytes as f64 / gib, pb as f64 / gib,
    );
    Ok(())
}
