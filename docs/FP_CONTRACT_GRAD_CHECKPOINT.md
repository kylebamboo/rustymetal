# FP Contract — Activation Checkpointing, Chunked Attention / RelSink VJP, GeGLU VJP, Sequential DPO

Companion to [FP_CONTRACT.md](FP_CONTRACT.md) ("Autodiff", "LoRA"),
[FP_CONTRACT_CHUNKED_LOSS.md](FP_CONTRACT_CHUNKED_LOSS.md), [FP_CONTRACT_DPO.md](FP_CONTRACT_DPO.md),
[FP_CONTRACT_GEMMA4.md](FP_CONTRACT_GEMMA4.md), and [FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md).

This file pins five reverse-mode schedules that bound training peak memory without adding any new
elementwise arithmetic:

1. Activation checkpointing (`LlamaModel::checkpoint_every`, selective per-layer `LlamaModel::checkpoint_mask`, op-level SAC `LlamaModel::sac_enabled`, and Inkling 2 sub-layers).
2. Query-row chunked exact `Prim::Attention` VJP (`ATTN_BWD_CHUNK_ROWS = 256`).
3. Explicit `geglu` custom VJP (`gemma4::geglu`).
4. Sequential DPO pair backward (`dpo::loss::pair_nll_sums`).
5. Query-row chunked exact `Prim::RelSinkAttention` VJP (`VJP_Q_TILE = 128`).

It also records the pinned numerical expectation for gradient accumulation (`4x1` vs `1x4`,
Addendum #6).

## 1. Activation Checkpointing

`LlamaModel::checkpoint_every` (`0` = disabled) is read by the Gemma 4, Muse-Glimmer,
Inkling 2 / Inkling 2 Loop, Llama 4, Qwen4, gpt-oss, and Nemotron-H / LFM2 decoder paths and by the generic decoder,
including MiniCPM5 and the pass-bounded Nanbeige loop. It is active when all of the following hold:

- the forward runs **without a KV cache** (`cache.is_none()`, i.e. a training forward);
- reverse-mode autodiff is tracing (`grad::is_tracing()`, so inference never pays for it; suppressed
  inside `grad::without_tracing` / `checkpoint::without_tracing` `no_grad` scopes);
- `checkpoint_every > 0`;
- the model has an installed adapter or open-extent trainable leaves (`model.adapter.is_some() || model.has_extent_trainable_leaves()` — chunks register adapter and/or open-extent leaves, so a base-weight gradient would otherwise be dropped);
- the model's adapter is the model-owned one (`ActiveAdapter::Model`/`None`, never
  `ActiveAdapter::Shared` — a shared/override adapter has no checkpoint leaf map);
- for Gemma 4, Muse-Glimmer and gpt-oss: no residual tap (`tap.is_none()`); for Llama 4:
  the ordinary hidden path; for Inkling 2 / Inkling 2 Loop: neither `wsp_probe` nor `reap_collect`
  is active (`!probe_exact && !reap_collect::is_active()`); for the generic layer-group schedule:
  `n == self.layers.len()`. Nanbeige uses the schedule in §1.3.

`check_replay_supported` refuses architectures without the replay capability, models with
`media`, and offloaded MoE experts. The offload check covers `gate`, `up`, and `down` in
`self.layers`, `gate_up` and `down` in Inkling 2, `gate_exps`, `up_exps`, and `down_exps` in
Gemma 4, and `has_offloaded_nh_experts` on Nemotron-H / LFM2. `replay_snapshot()` also clones
`nemotron_h` alongside the other replay-capable architecture extras.

Gemma 4 evaluates the checkpoint predicate (positive interval, traced forward, installed
adapter, and no shared override) before checking the tap or KV cache. When the predicate
is true, either `hidden_size_per_layer_input > 0` or `num_kv_shared_layers > 0` makes
the forward return `Error::Unsupported`. A positive interval is inert in an untraced
forward. In `LoraTrainer::accumulate`, the refusal propagates before the trainer
replaces its pending gradients, NLL sum, or micro-batch and target counts.
Pass `--checkpoint-every 0` to train uncheckpointed, including when `--low-mem`
would otherwise request checkpointing.

Qwen4 `hidden_qwen4` uses Exact matmuls, gathered QSA, and unfused hyper-connections.
`Qwen4Env` materializes the PLE embedding rows once before the chunk loop. Replay
holds those rows by shallow clone and performs no additional PLE reads. Each
boundary is `[B, T, H_c, D]` and is billed at `H_c` times the single-stream
boundary size. At identical dropout seed and step, interval 1 and interval 0
produce the same loss and adapter gradients at 0 ULP, including dropout 0.125.
Steering, Flash attention, and media tokens are refused before building the graph.

Gemma 4, Muse-Glimmer, Llama 4, gpt-oss, and the generic layer-group decoder process active
checkpointing in contiguous groups `[lo, hi)` with `hi = min(lo + N, n)`. Inkling 2 uses the
sub-layer schedule in §1.1.

1. **Forward chunk.** A chunk helper (`gemma4_layer`, `muse_layer`, `llama4_layer`, the gpt-oss `run_layer` closure, or `generic_layer`) runs the
   layer graph for `i in lo..hi` on the chunk input residual `x_in`, producing `x_out`.
   Every bit of every layer is identical to the unchunked loop: the helper is the same op sequence
   (attention, residual, norm pair, GeGLU, MoE, layer-output scale, steering hook, and for Muse the
   fused post-FFN norm-pair chain — the chain is only allowed to fold into the **next layer inside
   the same chunk**; the last layer of a chunk always uses the unfused `add + post_ffn_norm` so
   chunk boundaries are pure residual `add` outputs).
2. **Leaves.** The chunk's trainable leaves are the active LoRA adapter's parameters for the layers
   in `[lo, hi)` in the same order as `LoraAdapter::params()` (per layer slot in `Module::index`
   order: `ia3.l` or `a`, `b`, optional `dora.m`), followed by the layer-indexed saved masters
   (`InputNorm(i)`, `PostAttnNorm(i)`, `QNorm(i)`, `KNorm(i)` for `i in [lo, hi)`). Final-norm and
   `lm_head` masters stay outer leaves. The installed model weight handle the layer reads is the
   leaf itself (`F32` saved master, or the `Cast` node of a 16-bit saved master — the same handle
   the unchunked graph uses).
3. **Custom VJP registration (single- and multi-output).** `checkpoint::register_chunk` /
   `register_chunk_with_leaves` delegates to `register_chunk_multi_with_leaves` backed by
   `grad::register_custom_vjp_multi(&x_outs, [x_in, adapter_leaves..., extent_leaves..., extra_leaves...], rule)`
   while tracing (`checkpoint.rs`, `grad.rs`), rejecting duplicate input or output `ptr_id()`s fail-closed.
   `rule(cots, active)`:
   - fires once all reachable outputs of the chunk group have been visited in reverse topological order;
   - if no input is active (`active` contains none of the captured inputs' ids) or no output received
     a cotangent, it returns all `None` — the chunk did not contribute to the loss;
   - otherwise it restores the captured **Philox `DropoutCtx`** (`DropoutCtx::snapshot()` at
     registration time, `DropoutCtx::restore()` at replay time), replays the chunk with
     `grad::vjp` over the active output subset and its cotangents, and returns every input cotangent.
   - For Sparse MoE Auto-Extents (`nn/extent_forward.rs`), `hidden_nemotron_h` checkpoints
     Nemotron-H / LFM2 in contiguous groups (`checkpoint_every * 2` physical blocks on LFM2's
     2-block-per-layer layout), and `forward_with_extent_overlay` registers multi-output chunks
     (`[x_out, raw_logits_f32..., weights_f32...]`) with open-extent leaves (`router_w`, `router_b`,
     optional `down_exps_scale`, `gate`, `up`, `down`), running frozen prefix layers before the
     first open layer under `checkpoint::without_tracing` + `stop_grad` ([FP_CONTRACT_EXTENT.md](FP_CONTRACT_EXTENT.md)).

**Precondition — `ExecMode::Exact`.** Reverse-mode autodiff only runs under `ExecMode::Exact`:
every fast-domain prim returns `Error::Unsupported("autodiff requires ExecMode::Exact (T2)")`
(`grad.rs`), so the checkpointed graph never mixes with fast-domain fusions. `replay_snapshot`
clears `checkpoint_every` to `0` so the inner `grad::vjp` can trace the replay without recursively
registering checkpoint chunks.

**Root order (deepest-layer-first).** `eval::order::depth_first` pops `roots[0]` first, so the
trainers pass gradient and parameter-update roots to `crate::eval` in **reverse** order —
`new_lora.iter().rev().chain(new_saved_masters.iter().rev()).chain(new_model_ws.iter().rev())`
and `next.grads.iter().rev()` in `LoraTrainer::{update, accumulate}` and
`DpoTrainer::{update, accumulate_inner}`. Root order changes only evaluation order, never a bit
(no arithmetic is reordered): each layer's checkpoint replay is evaluated and its replayed
activations freed before the next layer's replay begins, instead of DFS visiting layer `0` first
and keeping all `L` layers' replayed inputs and cotangents live simultaneously.

**0-ULP invariant for layer groups.** `checkpoint_every = 1` and `2` produce bit-identical loss and gradients to
`checkpoint_every = 0` (GPU and CPU, `dropout = 0.0` and `dropout > 0.0`). Because the chunk replay
builds the exact same op graph with the same `Prim::Random` keys (the Philox context is restored
around graph construction, so every dropout mask is drawn from the same `(seed, layer, module, step,
micro_batch)` key), the inner `vjp` sees the same deterministic DFS order restricted to the chunk.
Each leaf belongs to exactly one chunk, so its outer accumulation is a direct store (no extra
`-0.0 + 0.0` add). The chunk boundary is an ordinary residual `add`; the cotangent of `x_in`
arrives as the `g` of `x_out` in deterministic chunk order, and summing `x_in`'s in-chunk consumers
happens in the same order as in the unchunked backward.

### 1.1 Inkling 2 / Inkling 2 Loop Sub-Layer & `msgs` Checkpointing

`inkling2/forward.rs::forward_hidden` activates sub-layer activation checkpointing iff
`cache.is_none() && !probe_exact && !crate::prune::reap_collect::is_active() && crate::checkpoint::enabled(model)`;
otherwise it runs the unchunked forward unchanged (0-ULP silent fallback). Any `checkpoint_every >= 1`
is silently clamped to sub-layer granularity (`0` = off) because whole-`run_layer` or multi-slot
chunks sum `blocks[k]`'s Attn and FFN consumers inside a single chunk (`g_later + (g_ffn + g_attn)`),
breaking 0-ULP associativity by 1–2 ULP against the flat `((g_later + g_ffn) + g_attn)` fold.

1. **Phase & pass boundaries (shared handles):** chunks never span across prelude (`0..core_start`),
   any core pass (`pass in 0..num_passes` over `core_start..core_end`), or coda (`core_end..n_phys`).
   `prelude`, `prelude_blocks`, `bank`, and `bank_out_normed` reuse the exact same `Array` handles
   (never recomputed).
2. **Block boundary `nb` outside Attn:** when `ip.is_multiple_of(cfg.attn_res_block_size)`,
   `nb = norm_depth_block(&cur, &ink.unit_d)` is computed once outside the Attn chunk and pushed
   onto `blocks` after Attn (before FFN). When `layer.attn_res_query.is_some()`, `nb` replaces the
   internal `norm_depth_block` (`cur` is then unused inside Attn and omitted from its inputs) via
   one of two paths:
   - **Direct path (`messages.is_none()`, i.e. prelude, pass `0`, or coda):** `nb` is passed
     directly as `pre_cur_normed` into `run_layer_attn` alongside `blocks_before`.
   - **`pre_mixed` path (`messages.is_some()`, i.e. pass `> 0` core block boundaries):** `nb` is
     consumed together with `blocks_before` by the 0-leaf `"attn_res"` chunk to produce
     `pre_mixed`, which is passed into `run_layer_attn` (so `pre_cur_normed` and `blocks_before`
     are omitted from the Attn chunk's inputs).
   Every chunk is strictly single-output and every `blocks[k]` has `<= 1` consumer per chunk.
3. **Chunk kinds (all unique `ptr_id()` inputs):**
   - **Attn chunk (`run_layer_attn -> ffn_inp`):** inputs `[cur (when !is_block_boundary || attn_res_query.is_none()), pre_cur_normed (when is_block_boundary && attn_res_query.is_some() && pre_mixed.is_none()), pre_mixed (if Some), blocks_before (only when attn_res_query.is_some() && pre_mixed.is_none()), msgs (if Some), attn_leaves(ip)...]`.
   - **Pass `> 0` block-boundary `attn_res` chunk (0-leaf):** registered at every `pass > 0`
     (`messages.is_some()`) block boundary with `layer.attn_res_query.is_some()` (for example,
     `ip == core_start` on `pass > 0`, where `cur`/`blocks` were reset to `prelude`/`prelude_blocks`,
     as well as any subsequent intra-core block boundary such as `ip = 6` in a `core = 4..8`,
     `res_blk = 2` layout). Because `pre_mixed = depth_mix_normed(blocks, &nb, dt, q_res, mm)`
     does not depend on `messages`, in unchunked DFS it finishes before previous passes; wrapping
     `pre_mixed` in its own 0-leaf `"attn_res"` chunk with inputs `[blocks..., nb]` and passing
     `pre_mixed` into the Attn chunk before `msgs` preserves the exact 0-ULP reverse-DFS consumer
     order on multi-block `prelude_blocks` and intra-core blocks.
   - **FFN chunk (`run_layer_ffn -> cur_next`):** inputs `[ffn_inp, blocks_after..., msgs (if Some), ffn_leaves(ip)...]`.
   - **Pass `> 0` `msgs` chunk (0-leaf):** wraps `depth_mix_normed(bank, bank_out_normed, *bank_dt, &ll.msg_query, top_mm)` with inputs `[bank..., bank_out_normed]` and output `msgs`. Attn consumes slices `0..3` and FFN slice `3` (disjoint `WriteSlice` cotangents, bit-identical up to `-0.0 -> +0.0` normalization).
4. **Sub-layer leaves & outer `modules_to_save`:** `LoraAdapter::inkling2_sublayer_leaves(ip, is_ffn)`
   collects layer `ip`'s `[Q, K, V, O, AttnGate]` (Attn) or `[Gate, Up, Down]` (FFN, including packed
   MoE expert LoRA/DoRA/IA³ parameters). Across looped core passes `0..num_passes`, shared physical
   core-layer leaves accumulate (`+=`) in reverse pass order `((g_{P-1} + g_{P-2}) + ... + g_0)`.
   Because `model.layers` is empty on Inkling 2, `modules_to_save` (`FinalNorm`, `LmHead`) are
   applied outside `forward_hidden` in `logits_from_hidden` and remain outer leaves.
5. **Dropout `pass` & `replay_snapshot`:** `LlamaModel::replay_snapshot()` clones `inkling2`
   (zero-copy `Arc` handles) and sets `checkpoint_every = 0`. `DropoutCtx::snapshot()` inside the
   core pass loop captures `pass: u32` (set by `dropout_pass_guard(pass32)`) and restores it via an
   RAII guard around replay.
6. **Fail-closed safety guards & inner stop-nodes:**
   - Every chunk validates `ptr_id()` uniqueness over `inputs` (`HashSet<*const Node>`), failing
     closed with `Error::Internal("checkpoint: duplicate input node in Inkling 2 chunk ({kind}, ip={ip})")`.
   - Layer index bounds fail closed with
     `Error::Internal("checkpoint: invalid Inkling 2 chunk layer ip={ip} for {n} physical layers")`,
     and a missing `inkling2` extra on replay fails with
     `Error::Internal("checkpoint replay lost Inkling 2 extra")`. The `attn_res` replay also
     requires `attn_res_query` and returns `Error::Internal("checkpoint replay lost attn_res_query")`
     if it is missing.
   - Offloaded MoE experts (`Experts::Offloaded`) are refused in `replay_snapshot()` with
     `Error::Unsupported("checkpoint: activation checkpointing is not supported with offloaded MoE experts")`.
   - Inner `grad::vjp` receives **all** boundary + leaf primals so inner DFS stops strictly at the
     chunk boundary, and the custom VJP returns `Some(g)` only for inputs present in outer `active`
     (`None` otherwise).
7. **0-ULP invariant:** `checkpoint_every >= 1` matches `checkpoint_every = 0` at **0-ULP**
   (`to_bits()`, `-0.0 -> +0.0` allowed) for loss, every adapter gradient, `grad_norm`, and updated
   parameters on GPU and CPU (`dropout in {0.0, 0.1}`, `F32`/`BF16`, `step_batch` and
   `accumulate`/`apply`).

### 1.2 Inkling 2 Phase B Activation Estimate

`lora::estimate_memory_for` uses the logical slot count `S = ink.config.cache_slots()`, including
extra core passes. Let `M = batch * seq_len`, `A = activation_dtype.size().max(1)` in bytes,
`D = hidden_size`, `I` be the greater of the model's intermediate size and the largest per-layer
override, and `H = num_heads`. The activation estimate sums these byte terms with saturating
arithmetic and doubles the total for DPO:

| Term | Bytes |
|---|---|
| Live sub-layer activations | `S * M * A * (32 * D + 12 * I)` with checkpointing off, `M * A * max(32 * D, 12 * I)` for any positive interval |
| Relative table | `L * M * H * (E + 1) * 4`, with `L = S` when off and `L = 1` when on, and `E` the largest layer extent (`sliding_window` for SWA, `relative_extent` otherwise, and `relative_extent` for an empty layer list) |
| Slot boundaries | `2 * S * M * D * A` |
| Normalized depth blocks | `n_blocks * M * D * 4` |
| Loop messages | `(num_passes - 1) * (core_end - core_start) * 4 * M * D * A` for a loop, zero otherwise |
| Rel-sink VJP scratch | `batch * 128 * max_sub_tk * H * 16`, where `max_sub_tk = min(seq_len, sliding_window + 256)` when all layers are SWA with a positive window, and `seq_len` otherwise |

The block count uses indices divisible by `max(1, attn_res_block_size)` up to
`max(is_swa.len(), num_layers)` (exclusive). It counts prelude and coda boundaries once, counts
core boundaries once per pass, and adds one normalized bank output per extra pass.

### 1.3 Nanbeige Pass-Bounded Checkpointing

`hidden_nanbeige_checkpointed` registers contiguous physical chunks within each pass. The
physical range is `[p_lo, min(p_lo + N, phys))`, and each forward layer receives logical index
`pass * phys + p`. Leaf registration uses the physical range, so a tied adapter leaf appears at
most once in a chunk's input list. The pass guard sets the Philox pass before forward and
registration. Replay restores the captured pass.

The inter-pass `model.norm` runs outside the chunks when `norm_after` requests it and the last
physical mixer is attention. A saved `FinalNorm` therefore participates in the outer graph.
The two-pass fixture checks loss and gradient bits for intervals `0`, `1`, and `2`, including
LoRA dropout. The trainer uses the same side-first reduction tree with or without replay on
looped Nanbeige (§4).

### 1.4 Selective Per-Layer Activation Checkpointing (`LlamaModel::checkpoint_mask`)

`LlamaModel::checkpoint_mask: Option<Vec<bool>>` enables partial per-layer activation
checkpointing on proven Exact stacks without changing any arithmetic:

- **Schedule representation & active predicate:** `None` uses the legacy `checkpoint_every`
  interval. `Some(mask)` requires `mask.len() == num_layers` and `checkpoint_every == 0`
  (overriding only the implicit `checkpoint_every = 1` implied by `--low-mem`). A checkpoint
  schedule is **active** iff `mask.iter().any(|&b| b)` (for `Some`) or `checkpoint_every > 0`
  (for `None`). Replay additionally requires tracing (`grad::is_tracing()`), uncached forward,
  an installed model-owned adapter or open-extent trainable leaves, no thread-local shared adapter
  override (`ActiveAdapter::Shared`), no Gemma 4 tap, and full generic depth. All-false
  `Some([false; L])` executes the exact interval-`0` live route; all-true `Some([true; L])`
  matches `checkpoint_every = 1` bit-for-bit.
- **Admitted Slice-1 stacks:** HF/GGUF `llama`, `qwen2`, `qwen3` (single-pass, standard attention,
  dense FFN) and resident HF/GGUF Gemma 4 text (dense or routed MoE FFN, zero PLE, zero shared KV,
  no media replay, no offload). Validated via both bounded pre-mapping header inspection
  (`MAX_TRAIN_HEADER_LAYERS = 4096`, `src/lora/train_probe/headers.rs`) and
  post-load topology recheck. Any other architecture or configuration is refused fail-closed with
  `<command>: selective activation checkpointing is unsupported for this model` (`exit 2`),
  including explicit `--checkpoint-layers 0`, leaving legacy `--checkpoint-every` untouched on
  those models.
- **Deterministic topology ordering:** `--checkpoint-layers N` (`0..=L`) and startup `--autotune`
  sort physical layers by `(is_swa /* Global=false first */, Reverse(head_dim), physical_idx)`
  and set the first `N` layers to `true` (uniform generic stacks sort by ascending physical index).
- **Singleton replay invariant & guard fixes:** Walking ascending physical index `i in 0..L`,
  each layer runs the identical Exact helper (`generic_layer(..., false)` or `gemma4_layer`);
  `register_chunk(model, i, i + 1, ...)` is registered **only** when `mask[i] == true`, while
  `mask[i] == false` stays traced live on the autograd tape. Residual cuts, leaf/master order,
  casts, reverse-layer roots, and Philox dropout snapshots are preserved verbatim.
  `checkpoint_mask` is cleared and restored alongside `checkpoint_every` in
  `LlamaModel::replay_snapshot` (`src/checkpoint.rs`), `DetachedRefGuard` and `AttachedRefGuard`
  (`src/dpo/loss.rs`), and `ExtentTrainGuard` (`src/extent/trainer.rs`).
- **0-ULP Exact parity:** At fixed batch, width, padding, accumulation, refs, and Philox seed/step,
  every empty, singleton, partial, and full mask matches intervals `0` and `1` (and `CPU == GPU`)
  at **0-ULP** (`to_bits()`, raw bits including signed zero) across loss, stats, gradients, and
  updated adapter/AdamW state.

### 1.5 Mask-Aware Phase B Preflight & 256-Row VJP Scratch Billing

On proven Exact decoder stacks, `lora::merge::inspect` (`estimate_memory_for`,
`estimate_memory_for_schedule`, `estimate_memory_for_schedule_with_ema`, and
`estimate_memory_for_schedule_with_optimizer`, returning `LoraMemoryEstimate` in
`lora/merge/memory_estimate.rs`, with `RiemannionMemory` in `lora/merge/riemannion_memory.rs`;
[FP_CONTRACT_RIEMANNION.md](FP_CONTRACT_RIEMANNION.md)) replaces the phantom per-layer `L * B * T * T * 4` square `attn_mask` charge with
the actual `ATTN_BWD_CHUNK_ROWS = 256` tile geometry from `grad_attention::key_range`:

- **Attention VJP tile scratch (`attn_vjp_scratch_bytes`, `src/lora/merge/training_memory.rs`):**
  For each physical layer `i` with query heads `H_q`, KV heads `H_kv`, head dim `D_h`, activation
  byte width `dt`, and `AttnMask::Causal { offset: 0, window }`, `key_range` has monotonically
  non-decreasing `kc = khi - klo` across full 256-row chunks, so the global maximum of `tc * kc`
  and `kc` is computed in **O(1)** over at most 2 candidate chunks (the last full 256-row chunk
  and/or the final partial tail; Global reaches `T` and SWA includes its 256-aligned prefix).
  Scratch sums 3 concurrently live F32 score/softmax/`dS` planes (`3 * 4 * B * H_q * max_tile_elems`),
  the single-tile `[tc, kc]` bias (`max_tile_elems * dt`), sliced chunk `Q`/`dQ`
  (`2 * B * H_q * tc_max * D_h * dt`) and `K`/`V`/`dK`/`dV` (`4 * B * H_kv * kc_max * D_h * dt`),
  sliding FP32 `KeyFold` accumulators (`2 * B * H_kv * kc_max * D_h * 4`), and full-length
  assembled `dQ`/`dK`/`dV` (`B * T * D_h * (H_q + 2 * H_kv) * dt`), plus chunked logits
  (`LOSS_CHUNK_ROWS * vocab * 20`).
- **Mixed selective tape:** `sum(unselected layer live tape) + sum(selected in/out residual boundaries covering F32 carry) + max(selected singleton replay tape)` (with zero replay charge for an all-false mask), using per-layer Q/KV, SWA, activation dtype, and dense/routed FFN geometry with saturating arithmetic.
- **DPO joint vs sequential billing:** Reuses `dpo::trainer::requires_sequential_backward`'s
  schedule facts: joint bills both live sides together; sequential bills
  `max(single-side replay/tape + retained first-side grads, untraced pair/ref/objective peak)`.
  Forward widths use padded batch token width (`max_tokens - 1`, DPO chosen/rejected independently).
  Specialized architectures (Inkling 2, Qwen4 with PLE residency and 84 GiB cap) keep their
  documented accounting untouched.
- **In-RAM FP32 Tail-EMA billing (`EmaMemoryFootprint`, `src/lora/merge/training_memory.rs`, `estimate_memory_for_schedule_with_ema`):**
  When `--ema-decay` is active, adds `persistent_shadow_bytes = 4 * n` to `master_and_optim_bytes`
  from trainer setup (even when unseeded) and combines baseline transient memory with disjoint EMA
  update (`4 * n + 2 * max_param_bytes`) and save (`max(writer + max_param_bytes, unstacked_expert_bytes + writer + max_param_bytes)`,
  where `EMA_SAVE_WRITER_SCRATCH_BYTES = 4 MiB + 256 KiB`) scratch via
  `effective_peak_transient = max(grad_and_accum + activations_and_logits, grad_and_accum + update_scratch, save_scratch)`.
  For fresh and `--init-adapter` `--preflight-only` runs, `detached_fresh_ema_need`
  (`src/lora/train_probe/detached.rs`) and `HeaderArchHints` compute a bounded-header estimate
  without mapping weights (`EmaMemoryFootprint::from_header_config`,
  `lora/merge/training_memory.rs:209-264`). On gated MiniCPM5-MoE GGUF checkpoints
  (`gguf/minicpm5.rs:32-63,77-81`), the header estimate counts `H * head_dim` output rows for
  `q_proj` while the loaded adapter joins query and output gate to `2 * H * head_dim`,
  undercounting persistent EMA bytes by `4 * r * H * head_dim` per gated `q_proj` for plain LoRA.
  On `--resume` `--preflight-only`, `resume_state_parts` (called via
  `run_detached_resume_preflight_with_base_weights`, `lora/train_probe/detached.rs:181-199,234-247`)
  derives `EmaMemoryFootprint` directly from the verified `trainer_state.json` parameter manifest
  (`EmaMemoryFootprint::from_manifest`), and `TrainProfileKeyInputs::ema_footprint` separates
  Mode-A auto-probe cache keys for EMA runs.

### 1.6 Op-Level Selective Activation Checkpointing (`--sac` / `LlamaModel::sac_enabled`)

`LlamaModel::sac_enabled: bool` (installed atomically via `TrainingCheckpointSchedule::Sac`,
mutually exclusive with `checkpoint_every > 0` and `checkpoint_mask.is_some()`) retains base-model
linear projection outputs across the forward pass and recomputes only cheap ops (norms, RoPE,
attention, SwiGLU, and LoRA/DoRA/IA³ branches) during backward replay so every admitted base
projection runs **1×** base forward GEMM per traced forward+backward pass (vs **2×** under
`--checkpoint-every 1`), with **0-ULP** gradient and loss parity:

- **Admitted stacks (pre-mapping header gate + post-load topology recheck):** Resident
  `ExecMode::Exact` HF/GGUF `llama`, `qwen2`, and `qwen3` models (exact decoder family tag from HF
  `config.json` or GGUF `general.architecture`, never inferred from filename or generic
  `ArchId::Standard`) with `Mixer::Attention` (`!output_gate`), `FeedForward::Dense`, no MoE, no
  hybrid linear attention, no `attn_temp_scale`, no `media`, and no offload. Any other architecture
  or configuration fails closed with `<command>: --sac is only supported on dense Llama/Qwen2/Qwen3 models`
  (`exit 2`, library `Error::Unsupported`). Traced direct-dispatch entries revalidate
  `validate_checkpoint_schedule()` when `sac_enabled` is set.
- **Native root capture & `sac_linear_base` primal-override VJP:**
  - In layer forward (`checkpoint/sac.rs`), compute each native base projection root ONCE
    (`Projections::{Fused, Grouped, Separate}` for QKV and gate/up, plus standalone `o` and `down`
    after any pre-projection IA³ `scale_input`) and capture `(x_in, qkv_roots, yo_b, gate_up_roots,
    yd_b)` inside the layer's custom-VJP closure — **never** passing raw `y_b` in outer
    `register_chunk` inputs (which would collide in `custom.by_out` or corrupt dependency sets) and
    **never** wrapping `y_b` in `stop_grad(y_b)` (which would drop `dX = dY @ W_base`).
  - Once `eval` transitions `y_b` from `Pending -> Ready`, `y_b` drops its forward inputs so only
    its Metal backing stays resident while cheap forward intermediates free immediately.
  - Inside backward replay (restoring `DropoutCtx::snapshot().restore()` before nested graph
    construction), wrap each native root via `let y = y_b.try_copy()?;` and register a custom VJP
    with `inputs = vec![h_replay]` whose backward dispatches the exact stock `Linear` input-gradient
    (`grad/matmul_input.rs`, zero `grad -> nn` edge):
    - `Linear::Dense`: exact `g @ W` with `try_sum_to_shape`, preserving the `F32 -> 16-bit -> F32`
      mixed cast round-trip when `x` is `F32` and `W` is `F16`/`BF16`.
    - `Linear::Quantized`: exact `g.try_quantized_matmul_t(wq, scales, biases, group, bits)` with
      `try_sum_to_shape`.
    - `Linear::Gguf`: exact `g.try_gguf_matmul_t(fmt, qs, meta)` with `try_sum_to_shape` (Exact T2).
  - Views (`try_slice`) over `Fused`/`Grouped` roots are recreated over the single copied root so
    cotangent fan-in combines before the transpose GEMM in the exact stock order. Biases, casts,
    and LoRA/DoRA/IA³ (including pre-projection `scale_input`) run in identical stock order.
- **Guard symmetry & DPO sequential backward:**
  - `sac_enabled` is saved, cleared, and restored alongside `(checkpoint_every, checkpoint_mask)` in
    `AttachedRefGuard` and `DetachedRefGuard` (`src/dpo/loss.rs`), `LlamaModel::replay_snapshot`
    (`src/checkpoint.rs`), `ExtentTrainGuard` (`src/extent/trainer.rs`), and `ProbeGuard`
    (`src/lora/train_probe/mod.rs`).
  - `DpoTrainer::requires_sequential_backward` returns `true` whenever `sac_enabled` is set,
    preserving chosen-then-rejected reverse roots, Philox `2*mb + side`, F32 objective cotangents,
    and rejected-plus-chosen leaf accumulation. Untraced DPO policy scoring bypasses SAC because no
    autograd trace is active, while live reference passes explicitly clear `sac_enabled` via their
    reference guards; both are accounted separately from traced `1×` base forward GEMMs.
- **Phase B memory billing:**
  For each physical layer `l`, the locked floor saved residency is
  `B * S * (2*D + 2*D_q + 2*D_kv + 2*I) * act_dt`. Distinct native roots (`x_in`, `QKV`, `O`,
  `gate_up`, `down`, counting views over a packed root once) total `3*D + D_q + 2*D_kv + 2*I`
  elements per token at uniform dtype, adding only positive excess `max(D - D_q, 0) * B * S * act_dt`
  (or positive per-layer distinct-backing byte excess under mixed dtypes) to the locked floor, plus
  `1 * max_l(layer_live_tape_bytes(l))` singleton replay workspace and `max_l(attn_vjp_scratch_bytes(l))`
  (`ATTN_BWD_CHUNK_ROWS = 256`).
  For detached header-only `--preflight-only` on GGUF `llama`/`qwen2`/`qwen3` checkpoints
  (`lora/train_probe/headers.rs:103-111,322-360`, `sac_roots.rs:115-120`), `parse_gguf_train_topology`
  attempts `read_split_tensor_header` when `split_count > 1` and falls back to the primary tensor
  directory (`h.tensors`) if the merged split read fails; the chosen directory drives both SAC
  support-marker checks and `gguf_activation_dtype_bytes`, which defaults to `F32` (4 bytes) when
  the chosen directory contains no floating `token_embd.weight` (pinned for missing-sibling splits
  at `tests/lora_resume/sac_split_gguf.rs:249-266`). `resolve_gguf_sac_root_widths` bills uniform
  `act_dt` across every layer, matching default GGUF loading (`gguf/model.rs:297,432`; LoRA
  training rejects `--f32-residual` at `lora/train.rs:92`) for successfully loadable GGUF inputs.
  On HF SafeTensors (`train_probe/headers.rs:140-147,180-186`, `resolve_hf_sac_root_widths` at
  `sac_roots.rs:39-109`, `SacLayerRootWidths::uniform` at `merge/sac_memory.rs:25-38`):
  (a) when SafeTensors headers are unreadable/missing or no `embed_tokens.weight` entry resolves,
  the early-return fallback keeps the config-derived `fallback_act_dt` as `activation_dtype_bytes`
  (e.g., `2` bytes for a BF16 config, `4` for `float32`/`f32`) while billing **all eight root
  slices including `x_in`** uniformly at `max(fallback_act_dt, 4)`;
  (b) in the resolved-embedding branch, `act_dt` is read from `embed_tokens.scales` (if present)
  else `embed_tokens.weight` (falling back to `fallback_act_dt`), `x_in_dt = act_dt`, each
  resolved projection root width is `max(act_dt, projection width)` (preferring `.scales` over
  `.weight` for quantized projections), and any missing/unresolved projection root takes
  `max(act_dt, 4)`.
- **0-ULP Exact parity & allocator release:** At fixed batch, width, padding, accumulation, refs,
  and Philox seed/step with `dropout > 0`, SAC matches uncheckpointed `checkpoint_every = 0` at
  **0-ULP** (`to_bits()`) on CPU and Metal GPU across dense BF16/F32, biased, MLX-quantized, GGUF,
  LoRA, DoRA, and IA³ adapters, executes `1×` base forward GEMM per traced side, and releases all
  step-local buffers (`alloc::live_bytes() == m_static`) after each step.

## 2. Query-Row Chunked `Prim::Attention` VJP

`grad::rule` for `Prim::Attention { scale_bits, mask }` delegates to
`grad_attention::attention_vjp(q, k, v, g, scale, mask)` with
`ATTN_BWD_CHUNK_ROWS = 256` (matching `eval/attention.rs`). The forward graph is unchanged.

**Key slicing.** For a query chunk `[lo, hi)` (`tc = hi - lo <= 256`), the key range is:

| mask | `klo` | `khi` |
|---|---|---|
| `None` | `0` | `tk` |
| `Causal { offset, window: 0 }` | `0` | `min(tk, offset + hi)` |
| `Causal { offset, window: w }` | `round_down_256(min(tk, (offset + lo).saturating_sub(w - 1)))` | `min(tk, offset + hi)` |
| `BidirectionalWindow { half_window: hw }` | `round_down_256(lo.saturating_sub(hw))` | `min(tk, hi + hw)` |

`round_down_256(j) = j & !255` keeps the absolute key index congruent to its within-chunk index
modulo the 256-lane reduction tree, so every lazy-mask entry that the unchunked row sees is on the
same tree lane with the same value (`0.0` or `-inf`); the extra prefix keys are strictly masked
(`-inf`) for every query in the chunk. A chunk with `klo >= khi` has `dQ = 0` and contributes
nothing to `dK`/`dV`.

**Lazy mask (zero eager `[T, T]` buffers).** Per chunk the mask bias is a small lazy graph over a
`[tc, 1]` query-index and a `[1, kc]` key-index `F32` vector:
`causal = (offset + i) - j >= 0`, `in_window = (offset + i) - j < w`,
`BidirectionalWindow`: `|i - j| <= hw` (`i`, `j` are absolute query/key positions stored as `F32`;
exact for positions `< 2^24`). The bias is `Where(cond, 0.0, -inf)` cast to `dt` and added to the
scaled scores exactly like the unchunked graph. Masked positions therefore produce
`s + (-inf) = -inf` and `exp(-inf - max) = 0`, with the same bits as the eager `[tq, tk]` mask.
The bias is passed to the inner `vjp` as an **extra primal** (`[q_c, k_c, v_c, bias]`), so the
backward stops at it and its cotangent is `None`.

**Inner VJP and accumulation.** For each chunk:
`vjp(|p| Ok(vec![attention_chunk_forward(&p[0], &p[1], &p[2], scale, mask_bias)]), &[q_c, k_c, v_c, bias], &[g_c])`
where `attention_chunk_forward` is the `unfused_attention` graph over the sliced inputs
(`reshape -> matmul -> scale -> (+mask) -> softmax(-1) -> matmul(v) -> reshape`).
- `dQ` chunks (`[b, h, tc, d]`, `dt`) are concatenated on axis 2 in chunk order.
- `dK`/`dV` chunks (`[b, hkv, kc, d]`, `dt`) are cast to `F32` and folded into a sliding-window
  accumulator over the key axis in chunk order with ordinary `F32` `Add`
  (`acc = add_f32(acc, dk_c)` on the overlap, fresh `F32` slices outside it), then rounded **once**
  to `dt` when a key position leaves the active window (`khi` grows monotonically with the chunk
  index; `klo` is monotone non-decreasing). Zero padding is prepended/appended for key positions no
  chunk touched. GQA key heads are the `hkv` sized outputs of the inner VJP.

**Exactness statements.**
- **Single chunk (`tq <= 256` and the chunk covers the full key range, `klo == 0 && khi == tk`).**
  The VJP delegates to the original `vjp(unfused_attention, [q, k, v], [g])`: literally the same
  graph, so `dQ`, `dK`, `dV` are 0-ULP identical to the unchunked path, and GPU == CPU.
- **`dQ` (all chunk counts, all masks).** Every query row is computed by the same index chain over
  keys in the same order: removed trailing/leading keys are masked (`p = 0`), so their `dS_j` is
  exact `±0` and adding that to the FMA chain does not change a single bit. Hence `dQ` is 0-ULP
  identical to the unchunked VJP whenever the key ranges are lane-aligned (always, by
  `round_down_256`).
- **`dK` / `dV` (multi-chunk).** The unchunked graph computes `dK = Q^T @ dS` as **one** FMA chain
  over all `tq` query rows; the chunked schedule computes one chain per 256-row chunk, casts each
  chunk result to `dt` (the inner VJP cotangent dtype), and folds the chunk cotangents in `F32`
  before one rounding to `dt`. Splitting a dot chain is a different grouping of the same real
  sum, so `dK`/`dV` are **not** asserted 0-ULP against the unchunked single-chain result; the
  pinned expectation is:
  - GPU == CPU **0-ULP** for the chunked schedule (both streams build the same graph), and
  - a **bounded ULP band** against the unchunked VJP: at most `0.5` ULP (`dt` mantissa) per
    element plus the accumulated rounding of the folded chunk partials, i.e.
    `|chunked - unfused| <= 8 * eps(dt) * max(|unfused|, |chunked|)` (global max absolute value of
    the two outputs; bf16 `eps = 2^-7`, f32 `eps = 2^-23`); the test asserts the observed maximum
    is within this band and documents it.
- **Scratch bound.** At most one `[b, h, 256, tk]` score/softmax/`dS` triple is live per chunk
  (`tc * tk * 2 bytes` at bf16 per tensor per head: `256 * 8192 * 2 B * 32 heads` = 128 MiB; three
  live tensors = 384 MiB, plus `dQ`/`dK`/`dV` chunk pieces and the folded `F32` accumulators
  `2 * b * hkv * tk * d * 4 B`, `2 * 32 * 8192 * 128 * 4 = 256 MiB` worst case at GQA — under the
  1.0 GiB cap) and released before the next chunk builds. No `[T, T]` mask is materialised.
- **Training use.** The transformer training path calls `AttnImpl::Exact::attend`, whose `Prim::Attention`
  rule goes through this schedule for every `tq > 256`; `tq <= 256` takes the single-chunk path.
  Both are 0-ULP against the unchunked graph in `dQ` and GPU == CPU bit-identical in `dQ/dK/dV`.

## 3. Explicit `geglu` VJP

`gemma4::geglu(gate, up)` keeps the defining forward graph
`R_dt(gelu_tanh_f32(f32(gate)) * f32(up))` (`docs/FP_CONTRACT_GEMMA4.md` §1) and, when tracing,
registers `register_custom_vjp(&out, [gate, up], rule)`. The rule recomputes the **exact defining
graph's backward** inside `grad::vjp(|p| Ok(vec![geglu_graph(p[0], p[1])]), &[gate_cap, up_cap], &[g])`
and returns the gate cotangent (when `gate` is active) and the up cotangent (when `up` is active).
It is therefore **0-ULP identical to differentiating the defining graph** (GPU and CPU) for every
input, including large `|x|` where `tanh` saturates to `±1`: there the defining graph's own
derivative (`0.5 * (1 + tanh) + ...` from the `tanh` chain) is what the rule reproduces, not a
hand-simplified formula. Because `inkling2::tanh_f32` feeds its inactive polynomial branch with
selector-guarded `x_small = select(|x| < 0.625_f32, x, +0.0_f32)` ([FP_CONTRACT_INKLING2.md](FP_CONTRACT_INKLING2.md) §1),
this eliminates the `tanh_f32` polynomial-branch overflow failure (where `|gate| >= 70` previously
overflowed inactive `z * p` to `-inf` and produced `0 * (-inf) = NaN` in `Mul` VJP): `geglu`
cotangents stay finite across the tested `F32`/`BF16` saturation regime (up to `|gate| = 1000`,
including `{69, 70, -72, +-88, +-384, +-1000}`) for both unit and zero incoming cotangents. At
extreme representable gate magnitudes where the GELU cubic factor itself overflows `x * x -> +inf`
(e.g. `|gate| = 2^65`), `gelu_tanh_f32`'s argument multiply still evaluates `0 * +inf = NaN` in
reverse mode, matching the defining graph bit-for-bit; trainer commit guards refuse any resulting
non-finite loss or `grad_norm`. `geglu_graph` is the non-registering forward used inside
recomputation so the inner `vjp` does not re-enter registration.

### Trainer commit checks

After evaluating the proposed update, `LoraTrainer`, `DpoTrainer`, and
`FullTrainer` return `Error::Internal` if either the reported `loss` or
`grad_norm` is NaN or infinite. This check precedes installing the proposed
model weights or adapter parameters and committing the cloned optimizer state.
LoRA and DPO also leave their dropout step unchanged on this refusal.

## 4. Sequential DPO Pair Backward

`dpo::loss::pair_nll_sums` computes the chosen and the rejected sequence in two separate
`target_nlls` calls instead of concatenating their hidden rows into one `[rows_w + rows_l, D]`
tensor:

1. `nll_w = target_nlls(model, x_w, ids_w)` under the chosen dropout guard
   `(step, micro_batch * 2)`, reduced per sequence by `sum_segments(&nll_w, 0, &chosen_counts)`.
2. `nll_l = target_nlls(model, x_l, ids_l)` under the rejected dropout guard
   `(step, micro_batch * 2 + 1)`, reduced per sequence by `sum_segments(&nll_l, 0, &rejected_counts)`.

Each `target_nlls` call registers its own checkpointed chunked cross-entropy macro-node
(`FP_CONTRACT_CHUNKED_LOSS.md`) over that sequence's own hidden rows; the two macro-nodes are
independent leaves of the preference loss, so during reverse mode the chosen and the rejected
backward are evaluated one after the other (neither sequence's head-row activation graph needs to
be live while the other's runs). The preference-loss scalars (`r_w`, `r_l`, the smoothed BCE and
`sum`) are evaluated on the two reduced `[batch]` row vectors exactly as before.

**Sequential trainer backward.** `DpoTrainer::eval_batch_grad_with_refs`
(`crates/rustymetal/src/dpo/trainer/mod.rs:419-439`) dispatches to `eval_sequential`
(`crates/rustymetal/src/dpo/trainer/sequential.rs:59-97`) via `requires_sequential_backward(model)`
(`crates/rustymetal/src/dpo/trainer/mod.rs:75-88`) whenever `model.checkpoint_schedule_active()`
holds (`crates/rustymetal/src/nn/training_checkpoint.rs:180-188`: `sac_enabled` activates it
directly; otherwise a present `checkpoint_mask` supplies `any(mask)`, and `checkpoint_every > 0`
is consulted only when `checkpoint_mask` is absent) or, independently, `nanbeige.loops > 1` or
`inkling2.config.loop_cfg.num_passes > 1`. Partial masks always select sequential backward; an
all-false mask is inactive regardless of `checkpoint_every`. Selective activation checkpointing
with a positive mask or `--autotune` (including restored plans) requires a frozen `lm_head`;
trainable `lm_head` is refused with
`dpo-train: selective activation checkpointing requires a frozen lm_head` (`exit 2`). Sequential
backward keeps only **one** sequence's `L` checkpoint boundaries live at a time:

1. forward-only policy score evaluation: for `PreferenceLossKind::TokenWeighted`, evaluates
   `side_scores(..., chosen = true)` and `side_scores(..., chosen = false)` (packed shifted-partition
   completion `logp` rows via `target_log_probs(..., false)?.0`, `crates/rustymetal/src/dpo/loss.rs:187-196`)
   and `eval(&[&w, &l])`; for pair-NLL objectives (`Dpo`, `Simpo`, `Orpo`, `ApoDown`), calls
   `dpo::trainer::prefixflow::policy_nlls` (ordinary `DpoTrainer` calls pass `probe = None`,
   executing `pair_nll_sums` + `eval(&[&nll_w, &nll_l])` with no tracing and no saved boundaries,
   `crates/rustymetal/src/dpo/trainer/sequential.rs:31-38`);
2. `value_and_grad` of `terms_from_scores` (`src/dpo/loss.rs:341-356`, `src/dpo/trainer/sequential.rs:40-54`)
   with respect to `[w, l]` alone, giving `loss_sum`, `(rw, rl)`, and the two side cotangent seeds
   (`seeds[0]`, `seeds[1]`): scalar pair-NLL cotangents `(g_w, g_l)` (`F32 [B]` each) for
   pair-NLL/APO-Down objectives or packed shifted-`logp` VJP seeds (`F32 [N_w]`, `F32 [N_l]`) for
   `TokenWeighted`, followed by `terms.check_operands` and `eval`;
3. `vjp` on the chosen side (`side_scores(..., chosen = true)` under dropout slot `mb * 2`) seeded
   with `seeds[0]` -> `grads_w`, evaluated in reversed root order (frees every chosen boundary,
   `src/dpo/trainer/sequential.rs:59-75`);
4. `vjp` on the rejected side (`side_scores(..., chosen = false)` under dropout slot `mb * 2 + 1`)
   seeded with `seeds[1]` -> `grads_l`, summed per leaf in `rejected + chosen` order as
   `l.try_binary(w, BinaryOp::Add)` (matching `grad.rs::backward`'s reverse consumer add order,
   `src/dpo/trainer/sequential.rs:80-103`), evaluated in reversed root order, then
   `widen_saved_grads`.

**Opt-in forward-only shared-prefix policy scoring probe (`PrefixFlow`).** `#[doc(hidden)]`
`DpoTrainer::step_batch_prefixflow_probe` (`crates/rustymetal/src/dpo/trainer/prefixflow.rs`,
`DpoPrefixFlowMode::{Stock, Candidate { model_type, expected_bits }}`, `DpoPrefixFlowEvent`)
exercises shared-prefix native K/V reuse during step 1 of `eval_sequential` without altering
ordinary `DpoTrainer` calls (which always pass `prefixflow = None`):

- **Admission & model eligibility:** activates only in `Candidate` mode under
  `PreferenceLossKind::Dpo` when `requires_sequential_backward(model)` selects `eval_sequential`,
  `admitted_tokens(batch)` matches a singleton pair with `singleton_prompt_len = Some(p)` (`p > 0`,
  `p < ids.len()`, `counts == [ids.len() - p]`, `!mask[..p]`, `mask[p..]`,
  `chosen[..p] == rejected[..p]`, passing predictor slices `[&chosen[..len - 1], &rejected[..len - 1]]`),
  and `LlamaModel::prefixflow_eligible(model_type, widths)` (`crates/rustymetal/src/nn/prefixflow.rs`)
  holds: explicit `model_type` in `"llama" | "qwen2" | "qwen3"`, `ArchId::Standard`,
  `ExecMode::Exact`, `effective_matmul() == MatmulImpl::Exact`, `AttnImpl::Exact`,
  `rope_scaling == Scaling::None`, no `layer_attn`, `attn_temp_scale`, `language_model_prefix`,
  `moe`, `f32_residual`, `steer`, `media`, or host-offloaded embeddings, non-empty full-depth dense
  attention layers, `ActiveAdapter::Model` with `dropout == 0.0` and frozen `lm_head`, valid
  checkpoint schedule and `swa_window()`, and representable flattened/attention shapes for both
  predictor widths. Any missed admission or `Stock` mode falls back silently to `pair_nll_sums`.
- **Target validation order, capture, and suffix scoring:** runs inside `grad::without_tracing`.
  Preserving stock DPO validation order, `policy_nlls` validates chosen targets via
  `batch_targets(model, &batch.chosen, p - 1)` **before** embedding or capturing the prompt.
  `LlamaModel::capture_prefix(&chosen[..p], chosen.len())` runs `generic_layer_with_kv` with
  `GenericKv::Capture` (`crates/rustymetal/src/checkpoint.rs`), cloning contiguous Exact RoPE `K`,
  materializing an owned `v.try_copy()?`, evaluating `[&next, k, v]` per layer, and evaluating an
  owned `[1, hidden_size]` `tail` slice of the final prompt row (`PrefixLifetime` records
  `Weak<Node>` / `Weak<Storage>` handles for all captured roots). Each side runs
  `forward_prefixflow_suffix` (`GenericKv::Append` concatenating `[prefix_k, k]` and `[prefix_v, v]`
  on axis `2`, concatenating `[prefix.tail, suffix_x]` on axis `0`, or returning `prefix.tail` when
  the suffix is empty) followed by `gather_target_rows` -> `target_nlls` -> `sum_segments` -> `eval`
  (validating rejected targets with `batch_targets(model, &batch.rejected, p - 1)` before scoring
  the rejected suffix).
- **Exact bit gate & guaranteed teardown:** after emitting `DpoPrefixFlowEvent::PolicyForwardDone`,
  `policy_nlls` compares `[chosen_bits, rejected_bits]` against `expected_bits` at **0-ULP**,
  returning `Error::Internal("prefixflow: Exact DPO parity check failed")` on any mismatch.
  `prefix` is dropped unconditionally (on success or any post-capture error, including
  rejected-target validation failure or parity mismatch) and
  `DpoPrefixFlowEvent::PrefixReleased { all_released: lifetime.released() }` is emitted before
  entering step 2–4's unchanged sequential side VJPs, leaving model and trainer state untouched on
  error.

For untied decoder layers this preserves the joint trace's reduction order. With multi-pass looped
shared-leaf models (`nanbeige.loops > 1` or `inkling2.config.loop_cfg.num_passes > 1`), the
per-leaf sum reduces each side's passes before the final rejected-plus-chosen add (for two passes,
`(g_l,1 + g_l,0) + (g_w,1 + g_w,0)`). Both looped Nanbeige and looped Inkling 2 select that
side-first order even at `checkpoint_every = 0` to keep 0-ULP checkpoint parity across
`checkpoint_every in {0, 1, 2}` and `GPU == CPU`. Other models (including non-looped or
single-pass Inkling 2 and `nanbeige.loops <= 1`) use joint `value_and_grad` when
`checkpoint_every = 0`.

**0-ULP invariant.** Both the joint trace (`crates/rustymetal/src/dpo/trainer/mod.rs:463-471`,
calling `preference_loss_terms` -> two independent `side_scores` calls in
`crates/rustymetal/src/dpo/loss.rs:328-337`) and `eval_sequential`
(`crates/rustymetal/src/dpo/trainer/sequential.rs:31-103`) score chosen and rejected in **two
independently chunked side head calls** (`LOSS_CHUNK_ROWS = 128` applied separately per side:
`side_nll_sums` -> `target_nlls` -> `sum_segments` for DPO/SimPO/ORPO/APO-Down, and packed
shifted-partition `target_log_probs(..., false)?.0` for `TokenWeighted`,
`src/dpo/loss.rs:164-196`). Neither path concatenates chosen and rejected hidden rows into a single
head projection. Because both schedules apply identical per-side head chunks, identical per-side
dropout slots (`mb * 2`, `mb * 2 + 1`), and for untied decoder layers identical per-leaf
accumulation order (`rejected + chosen` via `l.try_binary(w, BinaryOp::Add)` in
`src/dpo/trainer/sequential.rs:93-97`, matching reverse-mode consumer order in `grad.rs::backward`),
`DpoStepStats` (loss, rewards, wins) and every parameter gradient are **0-ULP bit-identical**
between the joint trace and sequential backward on frozen-`lm_head` models across **DPO, SimPO,
ORPO, APO-Down, and token-weighted**; for `APO-Down` and `token-weighted`, the `anchored_token.rs`
fixtures (`StepBits`, `crates/rustymetal/tests/train_suite/dpo/anchored_token.rs:160-170,212-221,455-466,589-601`)
directly compare loss bits, accumulated gradient bits, and post-step optimizer/adapter snapshots
on `build_pref_model` across the joint vs. selective `[true, false]` mask schedules and
`CPU == GPU`. This 0-ULP
equivalence applies strictly to the two-side independent-chunk reduction order with a frozen
`lm_head` and does **not** extend to a hypothetical row-concatenated trainable `lm_head` call:
concatenating both sides into one head projection changes `dW`/`db` reduction grouping even when
all rows fit within `LOSS_CHUNK_ROWS = 128` (`crates/rustymetal/src/lora/batch.rs:161-173`).

## 5. Gradient Accumulation `4x1` vs `1x4` (Addendum #6, locked)

`LoraTrainer::accumulate` adds micro-batch gradients with `BinaryOp::Add` in call order, and
`batch_nll_sum` sums target rows in sequence/target order before dividing by the total target
count. `4x1` here is four `accumulate` calls of one sequence (or one micro-batch at a time);
`1x4` is one `accumulate` call of the four-sequence batch.

- **Equal-length sequences — loss 0-ULP, gradients bounded band.** A padded batch of equal-length
  sequences produces the same target row order and the same `LOSS_CHUNK_ROWS = 128` chunk
  boundaries as the per-sequence micro-batches, so the accumulated **loss** is asserted
  **0-ULP bit-identical** (GPU and CPU). The **gradients** are *not* 0-ULP: `Prim::Matmul`'s
  backward computes `dW = a^T @ g` as one matmul reducing over all `M = 4w` batch rows for `1x4`,
  whereas `4x1` computes four `w`-row matmuls and adds the four partial sums in accumulation
  order. Splitting a dot chain is a different grouping of the same real sum, so the test asserts
  the measured maximum absolute difference against the pinned band
  `max_abs_diff <= 4 * eps(dt) * max(|x|, |y|)` over the loss and every gradient, with
  `eps(bf16) = 2^-7` and `eps(f32) = 2^-23` (LoRA masters and loss are F32). Observed in the
  pinned test: `DenseF32` max abs diff `5.96e-8` (`max|g| = 0.217`, band ratio `0.58`), `Mlx4`
  `7.45e-8` (`max|g| = 0.217`, band ratio `0.72`); both schedules satisfy `GPU == CPU` 0-ULP.
- **Ragged sequences — documented bounded ULP band (not 0-ULP).** Right-padding to the batch width
  shifts the row positions of later sequences, which moves rows across the 128-row loss-chunk
  boundaries and changes the sequence-sum grouping inside `batch_nll_sum`, so the two schedules
  differ by a few ULPs in the loss as well as the gradients. The test asserts the observed maximum
  absolute difference against the same measured bound
  `max_abs_diff <= 4 * eps(dt) * max(|x|, |y|)` on the flat gradients and loss (documented here
  as the pinned band), not bit equality.

## 6. CLI

- `--checkpoint-every N` (non-negative integer, default `0`) sets `LlamaModel::checkpoint_every`.
- `--grad-checkpoint` is a flag that requests `checkpoint_every = 1`.
- `--checkpoint-layers N` (`0..=L`, `0` = all-false) sets `LlamaModel::checkpoint_mask` in
  deterministic topology order `(is_swa, Reverse(head_dim), physical_idx)` on admitted Slice-1
  stacks (mutually exclusive with `--checkpoint-every`, `--grad-checkpoint`, and `--preflight-only`).
- `--sac` (bare boolean; rejects attached/separated values with `<command>: --sac does not take a value`,
  `exit 2`) enables op-level selective activation checkpointing (`LlamaModel::sac_enabled`,
  `SavedTrainPlan::Sac`) on resident `ExecMode::Exact` dense Llama/Qwen2/Qwen3 models. Mutually
  exclusive with `--checkpoint-every` (even `0`), `--checkpoint-layers` (even `0`),
  `--grad-checkpoint`, `--autotune`, and `--recalibrate` (`exit 2`, including restored `Sac` plans
  with `--autotune`/`--recalibrate`); compatible with `--low-mem` (keeps the 256 MiB pool cap and
  skips implicit interval `1`), `--no-autotune`/`--no-tune-profile`, `--preflight-only` (detached
  Phase B billing with zero weight mapping), and `--skip-preflight` (preserves all eligibility,
  conflict, and resume checks).
- `--autotune`, `--recalibrate`, `--mem-budget BYTES` (`>= 1M`), and `--no-autotune` /
  `--no-tune-profile` run or bypass the read-only Mode-A startup probe (Phase B monotone floor
  calibration with pre-dispatch Phase B `!= Refuse` and `<= 94%` projected admission per anchor,
  plus up to 3 full-width Phase C finalists that recheck `<= 94%` before warmup and retain
  completed trials to pick the highest-ranked still-safe winner against refreshed headroom under
  `94%` projected / `95%` live / `256 MiB` swap-growth ceilings, cached atomically in
  `$XDG_CACHE_HOME/rustymetal/profiles/train-<sha256>.json`).
  Probe execution never calls `update()`/`opt.step()`, never mutates `dropout_step` or ref caches,
  and selects a plan that runs bit-identically (`0-ULP`) to the equivalent static flags.
- `--low-mem` (buffer pool cap) also implies `checkpoint_every = 1` in legacy interval mode;
  `--checkpoint-layers`, `--autotune`/`--recalibrate`, and modern `--resume` override only that
  implied interval while keeping the `256 MiB` pool cap.
- An explicit `--checkpoint-every N` (including `0`) always wins over the `--grad-checkpoint` /
  `--low-mem` default. Resolution order: `explicit(N)` if seen, else `1` if
  `--grad-checkpoint || --low-mem`, else `0`.
- On Inkling 2 / Inkling 2 Loop, any `checkpoint_every >= 1` is silently clamped to sub-layer
  granularity (Attn, FFN, and pass `> 0` `attn_res` / `msgs` chunks; `0` = disabled) to preserve
  the 0-ULP invariant (§1.1).

## 7. Query-Row Chunked `Prim::RelSinkAttention` VJP

`grad::rule` for `Prim::RelSinkAttention { tk, offset, window, extent }` delegates to the
wrap-enabled `inkling2::rel_sink_attention_vjp_impl` (`crates/rustymetal/src/inkling2/rel_attn_vjp.rs`)
with `VJP_Q_TILE = 128` (matching `unfused_rel_sink_attention`). The VJP is lazy
(`crate::eval()` and `alloc::clear_cache()` are never called
inside `grad::rule()`) and gated on `active` (`inputs[0..4]`: inactive inputs return `None`, skipping
`d_rel_table` when `!need_rt` and `dK`/`dV` when `!need_k && !need_v`; all-inactive returns
`[None; 4]`).

**Tile schedule and lazy mask.** For each query tile `t in (0..num_tiles).rev()` (`q0 = t * 128`,
`sq = min(128, tq - q0)`):
- `pq_first = offset + q0`, `pq_last = offset + q0 + sq - 1`,
- `w0 = (pq_first + 1).saturating_sub(window) & !255` when `window > 0` else `0` (256-aligned so
  `1 + (pk - w0) == 1 + pk (mod 256)` on the reduction tree),
- `k_end = min(pq_last + 1, tk)`, `sub_tk = k_end - w0`.
- When `tq == 0` or `b == 0`, each active input receives exact `+0.0` of its own shape and dtype.
- An empty tile (`tk == 0 || w0 >= k_end`) emits `+0.0` for `dQ_t` (`dt`) and `d_rt_t` (`F32`) and
  contributes nothing to `dK`/`dV`.
- For each non-empty tile, the `[1, 1, 1, sq, sub_tk]` `F32` visibility mask (`0.0` where visible,
  `-inf` otherwise) is built lazily from chunk-local relative offsets `(offset + q0 - w0) + qi - l`
  (exact in `F32` below `2^24`; zero eager host `[sq, sub_tk]` mask buffer).

**`rel_b` primal and zero-new-MSL `d_rel_table`.**
1. `rel_b = rt_sub.try_gather_last(&b_arr)?.try_reshape(&[b, hkv, gq, sq, sub_tk])?` is computed
   outside the inner `grad::vjp` and passed as a primal alongside `[q_c, k_c, v_c, rel_b, m_arr, sink_scalar]`,
   so `Prim::GatherLast` VJP is never invoked for relative-bias attention.
2. When `need_rt`, `d_rt_t` (`[b, h, sq, extent + 1]`, `F32`) is built directly from `d_scores = d_rel_b.reshape([b, h, sq, sub_tk])`:
   - Unique buckets `j in 0..extent`: `l = (offset + q0 - w0) + qi - j`;
     `Where(0 <= l < sub_tk, gather_last(d_scores, clamp(l, 0, sub_tk - 1)), +0.0) + 0.0`.
   - Clamped bucket `extent`: full `sub_tk`-wide
     `Where(bucket == extent, d_scores, +0.0).sum_axes(-1, true) + 0.0` (matching the exact
     256-lane `reference::reduce::tree` order of legacy `grad.rs`), or fast-path `zeros([b, h, sq, 1])`
     (`+0.0`) when `window > 0 && window <= extent` or `pq_last < extent + w0`.
   - Tiles are concatenated in ascending tile order `0..num_tiles` on axis 2.

**Cotangent stitching and carry-chain co-scheduling.**
- `dQ`: each tile emits `dq_t + 0.0` in `dt` (normalizing `-0.0 -> +0.0`), concatenated in ascending
  tile order `0..num_tiles` on axis 2.
- `dK` / `dV`: folded in **descending tile index** (`num_tiles - 1` down to `0`) strictly in the
  activation dtype `dt` into full `cap = k_store.shape()[2]` buffers (`[b, hkv, cap, d]`): the
  highest non-empty tile initializes `acc = WriteSlice(zeros([b, hkv, cap, d], dt), tile_t, 2, w0)`
  and each lower non-empty tile accumulates `acc = acc + WriteSlice(zeros, tile_t, 2, w0)`, matching
  `grad::backward`'s reverse-DFS accumulation order over `unfused_rel_sink_attention`.
- Co-scheduling (`pack_c` carry chain): each non-empty tile packs one `F32` element from each active
  tile output (`dq_t`, `drt_t`, `acc_k`, `acc_v`) into a 4–16 B `Concat` gate and threads it into
  tile `t - 1`'s zero-sink column (`Concat([0.0_f32, gate_t]).slice(0, 0, 1)` — pure bit movement,
  zero FP arithmetic). Under `eval/order.rs::depth_first`, every consumer of `probs_t`/`dS_t`
  completes and frees its tile scratch before tile `t - 1` executes.

**Wrapped defining graph.** For a validated wrapped primitive (`tk > cap`) with positive
`cap` and `window`, the first query's window must start at or after `first = tk - cap`. The
internal path rotates the retained suffix into logical order from physical row `first % cap`.
It prepends `pad = (tk - cap) % 256` masked zero rows and subtracts `first - pad` from the query
offset to preserve relative distances and 256-lane alignment. The tiled VJP sees `cap + pad`
rows. On return it removes the padding from each active `dK`/`dV` and rotates back to physical
order, so logical key position `j` maps to gradient row `j % cap`.

**Exactness, scratch bound, and fail-closed guards.**
- **0-ULP (`to_bits()`):** in the flat-store comparator (`cap >= tk`), all four cotangents
  (`dQ`, `dK`, `dV`, `d_rel_table`) in `F32` and `BF16` match across the chunked GPU,
  chunked CPU, and unfused GPU paths. The VJP normalizes `-0.0` to `+0.0` on `dQ`/`d_rel_table`.
- **Scratch bound:** at most one tile's `[b, h, 128, sub_tk]` score/softmax/`dS` and gather index
  scratch is live at a time, plus `O(b * hkv * cap * d)` `dK`/`dV` accumulators and the final outputs.
  For the wrapped tiled pass the accumulator row count includes the padding.
- **Fail-closed guards (`Result::Err`, zero fallback):**
  - 16-bit KV store (`inputs[1].dtype() != inputs[0].dtype()`): unchanged `Error::Unsupported`.
  - Shape, dtype or device mismatch and `extent == 0` give `Error::InvalidArgument`.
    The public flat-store `rel_sink_attention_vjp` also rejects `cap < tk` before the
    inactive-input and empty-query or empty-batch shortcuts.
  - Chunk shape `b * h * sq * (ext + 1)` or `b * h * sq * (sub_tk + 1) > 2^32 - 1` (or `kernels::row_len(sub_tk + 1)`): `Error::Unsupported`.
  - Lazy-mask chunk-local position/window/extent range `>= 2^24`: `Error::Unsupported`.
  - `Prim::GatherLast` VJP (other callers, `grad.rs`): `active`-gated on `inputs[0]`, empty-safe, and
    refuses `[g.size(), n]` scratch exceeding `GATHER_LAST_VJP_MAX_BYTES` (`512 MiB`) or `2^32 - 1`
    elements with `Error::Unsupported`.

The flat-store multi-tile regression in
[`vjp_parity.rs`](../crates/rustymetal/tests/inkling2_long_ctx/vjp_parity.rs) checks all four
cotangents for finite values and bit equality across the chunked GPU, chunked CPU, and unfused GPU
paths for `F32` and `BF16` activations. The `tq = 300` cases use tiles of `128 + 128 + 44` rows.
The two global cases require a nonzero `d_rel_table` entry in each tile. In the SWA case with
`tq = 300`, `tk = 200`, `offset = 0`, and `window = 29`, rows `229..300` have every key masked
and must produce exact `+0.0` for both `dQ` and `d_rel_table`, even with nonzero upstream cotangents.
