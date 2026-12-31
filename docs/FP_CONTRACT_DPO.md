# Floating-Point Contract: Preference Optimization (`DPO`, `SimPO`, `ORPO`, `APO-Down`, `Token-Weighted`)

The optional Riemannion update follows the [Riemannion contract](FP_CONTRACT_RIEMANNION.md).

See the [cDPO, VfDPO and GS-CISPO contract](FP_CONTRACT_RL.md) for their objective,
head scoring and resume rules.

Companion contract to [`FP_CONTRACT.md`](FP_CONTRACT.md) ("LoRA" and "Autodiff"),
[`FP_CONTRACT_CHUNKED_LOSS.md`](FP_CONTRACT_CHUNKED_LOSS.md), and
[`FP_CONTRACT_DORA.md`](FP_CONTRACT_DORA.md). Every operation in `rustymetal::dpo` (`rustymetal dpo-train`)
is **Tier T2 (`Device::Gpu == Device::Cpu` 0-ULP bit-identical)**, uses **zero external crates**,
**zero new Metal shaders**, **zero Metal math-library transcendentals**, and **zero duplicate
reference-model weights**.

---

A proposed DPO update with a non-finite reported loss or gradient norm returns
`Error::Internal` before committing the adapter, optimizer, or dropout step.
It also evaluates and resolves the proposed low-rank delta norm summary (and any
configured `--max-lora-frob` symmetric clamp) before committing parameters,
optimizer state, or `dropout_step`, aborting on a non-finite Frobenius maximum
or uncertified clamp; see
[low-rank delta norm and symmetric clamp](FP_CONTRACT_DORA.md#4-low-rank-delta-norm-and-symmetric-clamp)
and [trainer commit checks](FP_CONTRACT_GRAD_CHECKPOINT.md#trainer-commit-checks).
When `model.checkpoint_schedule_active()` holds
(`crates/rustymetal/src/nn/training_checkpoint.rs:180-188`: `sac_enabled` activates it directly;
otherwise a present `checkpoint_mask` supplies `any(mask)`, and `checkpoint_every > 0` is
consulted only when `checkpoint_mask` is absent), or independently on Nanbeige with `loops > 1`
or looped Inkling 2 with `loop_cfg.num_passes > 1`
(`requires_sequential_backward` / `requires_sequential_backward_for_active`,
`crates/rustymetal/src/dpo/trainer/mod.rs:75-88`), `DpoTrainer::eval_batch_grad_with_refs`
(`crates/rustymetal/src/dpo/trainer/mod.rs:419-439`) dispatches to `eval_sequential`
(`crates/rustymetal/src/dpo/trainer/sequential.rs:59-97`), which runs the chosen and rejected
backwards separately and combines per-leaf cotangents as `rejected + chosen`. See the
[sequential reduction schedule](FP_CONTRACT_GRAD_CHECKPOINT.md#4-sequential-dpo-pair-backward).
Selective per-layer activation checkpointing with a positive mask or `--autotune` (including
restored `train_plan` masks on `--resume`) requires a frozen `lm_head` (`dpo-train: selective
activation checkpointing requires a frozen lm_head`, `exit 2`).
`dpo-train` and `DpoTrainer::new` refuse `--targets routed-experts` and any adapter with
`LoraConfig::routed_experts.is_some()` (`examples/dpo_train.rs`, `dpo/trainer/mod.rs`).

## Shifted head scores and selective objectives

The packed scorer processes rows in pair order and then by ascending completion
position `t`, scoring hidden row `b * W + t - 1` against `token[t]`. It applies
the final norm before chunking and uses the existing dense, affine, or GGUF
head with bias and `HeadPost` (scale, softcap, cast back, vocab slice), followed
by an F32 cast. Within each [head chunk](FP_CONTRACT_CHUNKED_LOSS.md) it shares
these intermediates:

```text
m0 = max_vocab(z)
m = where(abs(m0) == Inf, +0, m0)
y = sub(z, m)
l = log(sum_vocab(exp(y)))
logp = gather_last(sub(y, l), target)
lse = add(m, l)    # optional, one value per packed row
```

Subtracting rounded absolute LSE from the target logit would yield zero for
`[2^24, 2^24]` instead of the shifted log probability. The chunk VJP replays
the same reductions and max ties with only the supplied output cotangents.
It also replays the forward projection and bias casts, including the hidden
cotangent's narrow-then-widen path when dense projection uses narrow
operands and F32 output. Head weight and bias gradients fold in ascending
chunk order in F32 before casting. Exact comparisons use 0 ULP for matched
device schedules with RNE, signed DAZ/FTZ, and canonical NaN. The pair-NLL scorer retains its
existing graph and v1 cache format.

APO-Down consumes pair NLLs with the same reference routes as DPO. Its Exact
zero-offset objective is `rw = mul(beta, sub(Nref_w, Npolicy_w))`,
`rl = mul(beta, sub(Nref_l, Npolicy_l))`, and
`sub(sigmoid(rw), sigmoid(sub(rw, rl)))`. The differentiated sigmoid is
`div(where(x < +0, e, 1), add(1, e))` where
`e = exp(where(x < +0, x, neg(x)))`. At a matched anchor with beta 1, the
loss is +0 and the chosen and rejected policy logp slopes are 0 and +0.25.
Reference NLLs must be F32 vectors of the batch length on the model device.
Non-finite consumed policy or reference NLLs, rewards, or margin abort the
update before publishing accumulated gradients or optimizer state.
An attached-init start checks each finite reward on the cache's singleton
schedule within absolute `5e-3`, inclusive, for every distinct dataset index
in the first update before setting its learning rate.

Token-weighted is reference-free. Prompt, structural padding, ignored labels,
and zero or flushed weights are excluded before validating the target label
or gathering its row. A real completion token can equal the pad ID. Causal
inputs stay intact. For each side, `D = tree_sum(a)` must be finite and
positive. `M = div(tree_sum(mul(a, logp)), D)` follows original token order,
with constant weights and logp cotangent `mul(div(k, D), a)` for upstream
`k`. The reward is `mul(beta, M)` and the pair loss is
`neg(log_sigmoid_f32(sub(mul(beta, sub(M_w, M_l)), gamma)))`. Nonfinite
consumed log probabilities, rewards, or margin abort the update. Joint and
sequential backward use the same objective, with packed logp seeds for
token-weighted and pair-NLL seeds for APO-Down. The pair tree and ordered
microbatch accumulation are scaled once with `reference::ops::div(1, pairs)`.
Both objectives check operands in pair order, with chosen first, rejected
second, and margin last. The refusal uses the 1-based dataset index for
indexed batches and reports `dpo-train: non-finite preference operands for pair {i}, {side}`
(`side` is `pair` for the margin). Weighted batches require the token-weighted
objective because v1 reference totals cover the full completion.

New objectives append a length-prefixed `preference_objective` domain to the v1 checkpoint
ID input after the optional training plan and Tail-EMA record (`apo-down` and `token-weighted`
append a length-prefixed kind string; `cdpo` uses byte tag `2u8` followed by LE `beta_bits`,
`label_smoothing_bits`, and reference provenance; `vfdpo` uses byte tag `3u8` followed by LE
`beta_bits`, `label_smoothing_bits`, detached-base reference provenance, and its rollout fields;
see [FP_CONTRACT_RL.md](FP_CONTRACT_RL.md) and [FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md)).
With no preference record, Tail-EMA checkpoints keep the same ID bytes. All four persisted
preference kinds append LE `beta_bits` immediately after their kind discriminator. For the two
original selective objectives, `apo-down` then appends the length-prefixed route and init-adapter
digest (or `none`), while `token-weighted` appends LE `gamma_bits` and its length-prefixed
weight digest. The weight digest uses the length-prefixed
`preference-completion-weights-v1` domain, an LE u64 pair count, and each
chosen then rejected side's LE u64 completion length and LE u32 canonical
F32 bits. Excluded completion positions contribute +0. The DPO v1
reference-cache key and legacy trainer-state identity stay intact.

## 1. Single-Model Zero-Extra-RAM Reference Pass (`DetachedRefGuard`)

For **online DPO / APO-Down / cDPO** and **detached-base cached scoring** (`pi_ref = "base"` on
`dpo`, `apo-down`, `cdpo`, and `vfdpo`, as well as VfDPO's online reference pass), the reference
distribution $\pi_{\text{ref}}$ is the frozen base model before adapter training (attached-init
caches on `dpo`, `apo-down`, and `cdpo` instead score with the frozen init adapter installed via
`AttachedRefGuard`; see §4):

1. Only **one** `LlamaModel` resides in memory (dense safetensors, MLX 4/8-bit, or GGUF).
2. Before evaluating $\pi_{\text{ref}}$ on a preference batch, `DetachedRefGuard` (`src/dpo/loss.rs`) atomically:
   - removes `ad = model.adapter.take()`,
   - clears `model.checkpoint_every`, `model.checkpoint_mask`, and `model.sac_enabled`, and
   - for every `SavedModule` in `ad.saved` (`--train-norms` / `--train-lm-head`) currently installed in
     `model`, swaps `s.original.clone()` (`Arc` handle copy, **0 buffer bytes allocated**) into the
     corresponding model slot.
3. The reference token negative log-likelihood sums `ref_nll_w` and `ref_nll_l` (`F32 [B]`) are
   evaluated **outside** `value_and_grad` (`no_grad`, retaining zero backward tape or activations, and
   with Philox LoRA dropout inactive).
4. Before returning (and on `Drop` if an error occurs), `DetachedRefGuard` restores
   `checkpoint_every`, `checkpoint_mask`, and `sac_enabled`, swaps each `s.installed`
   weight back into `model`, and restores `model.adapter = Some(ad)`.
5. **SimPO**, **ORPO**, and **token-weighted** are reference-free and execute only the policy forward+backward pass.

---

## 2. Overflow-Safe & Boundary-Exact Scalar Primitives (`F32`)

### 2.1 `log_sigmoid_f32(z)` (`log(1 / (1 + exp(-z)))`)

Using `min(z, 0) - log(1 + exp(-|z|))` produces an incorrect derivative (`1.5` instead of `0.5`) at
`z = 0.0` (which occurs on step 0 of every DPO run where $\pi_\theta = \pi_{\text{ref}}$) because
`Minimum` and `Abs` split ties differently at zero. `rustymetal::dpo::log_sigmoid_f32` pins **one**
`CompareOp::Lt` mask for both branches:

```text
neg  = compare_lt(z, 0.0_f32)
a    = where(neg, z, neg(z))                    // a = -|z| <= 0, so exp_f32(a) in [0, 1] never overflows
m    = where(neg, z, 0.0_f32)                   // m = z if z < 0 else 0.0 (dm/dz(±0.0) = 0.0)
out  = sub(m, log_f32(add(1.0_f32, exp_f32(a))))
```

- **Forward:** `a <= 0.0_f32` everywhere; no `exp` overflow for any finite `z in [-FLT_MAX, +FLT_MAX]`.
  At `z = ±0.0_f32`, `out = -log_f32(2.0_f32) = -0.6931472_f32`.
- **Backward VJP at `z = ±0.0_f32`:** `neg = false`, so `dm/dz = 0`, `da/dz = -1`, and
  `dout/dz = -(-1) * exp(0) / (1 + exp(0)) = 0.5_f32` **bit-for-bit**.

### 2.2 `log1mexp_neg_f32(a)` (`log(1 - exp(-a))` for `a >= 0`, ORPO)

For mean token NLL $a \ge 0$, naive `log(1 - exp(-a))` loses precision as $a \to 0^+$ and evaluates to
`log(0) = -inf` (yielding `NaN` gradients) when $a < 2^{-24}$:

```text
ac     = maximum(a, 1e-30_f32)                  // strictly above 2^-126 FTZ boundary
small  = compare_lt(ac, 1e-2_f32)
approx = add(sub(log_f32(ac), mul(ac, 0.5_f32)), mul(mul(ac, ac), 1.0_f32 / 24.0_f32))
a_hi   = where(small, 1e-2_f32, ac)             // keeps unselected exact branch away from a = 0 in VJP
exact  = log_f32(sub(1.0_f32, exp_f32(neg(a_hi))))
out    = where(small, approx, exact)
```

- For $a \in [10^{-30}, 10^{-2})$, the 3-term series $\log a - \frac{a}{2} + \frac{a^2}{24}$ has
  truncation error $\frac{a^4}{2880} < 3.5 \times 10^{-12} \ll 2^{-24}$ (`< 10^-4` ULP of `f32`).
- For $a \ge 10^{-2}$, $1 - e^{-a} \ge 0.00995$ (zero catastrophic cancellation), and guarding
  unselected lanes with `1e-2_f32` prevents `0 * inf = NaN` in the unselected branch's VJP.

---

## 3. Token Log-Probabilities, Padding Separation & Loss Equations

`parse_preference_jsonl` skips blank lines and requires `prompt`, `chosen`, and `rejected` to be
strings. Malformed rows report the source and the 1-based line number. `ChatDelimiters::encode_pair`
encodes the wrapped prompt and both full sequences separately. The prompt token IDs must be an
exact prefix of each full sequence, so a tokenizer merge across the prompt boundary returns
`Error::Format`. An empty tokenized prompt or either side with no tokens after the prompt returns
`Error::InvalidArgument`. `PreferenceBatch::new` also rejects an empty batch.

Given a batch of $B \ge 1$ preference pairs $(x_b, y_{w,b}, y_{l,b})$ (`b = 0..B`):

1. **Separate right-padded forwards & single checkpointed vocabulary head:**
   - Chosen sequences `{(prompt_b + chosen_b, mask_{w,b})}` form `chosen_batch` (`[B, W_w]`,
     $n_{w,b} \ge 1$ target tokens per example); rejected sequences form `rejected_batch` (`[B, W_l]`,
     $n_{l,b} \ge 1$ target tokens per example).
   - Under Philox LoRA dropout at optimizer step `step` and accumulation index `mb`, `chosen_batch`
     uses `micro_batch = 2 * mb` and `rejected_batch` uses `micro_batch = 2 * mb + 1`.
   - `pair_nll_sums` does **not** concatenate chosen and rejected hidden rows into one
     `[M_w + M_l, D]` tensor. It calls `side_nll_sums` twice, in order: chosen (`chosen = true`,
     dropout slot `0`) then rejected (`chosen = false`, slot `1`). Each side gathers only its own
     completion rows (`gather_batch_hidden`: reshape to `[B * W, D]`, then `try_take_rows` of the
     target positions, `M_w` or `M_l` rows) and scores that `[M, D]` tensor in its **own**
     checkpointed `target_nlls` call (`LOSS_CHUNK_ROWS = 128`, `FP_CONTRACT_CHUNKED_LOSS.md`,
     including that side's `HeadPost` logit scaling / softcapping). The per-token NLL vector is
     not scaled.
   - Per-example NLL sums $N_\theta(w_b) = \sum_{t=1}^{n_{w,b}} \text{nll}_{w,b,t}$ and
     $N_\theta(l_b) = \sum_{t=1}^{n_{l,b}} \text{nll}_{l,b,t}$ are unscaled `F32` totals.
     `sum_segments` starts at offset `0` on **that side's** NLL vector and reduces each example's
     contiguous `[off, off + count)` with `try_sum(-1)` (`log pi_theta(y | x) = -N_theta(y)`).

2. **Per-pair objective $\ell_b$ (`F32`):**
   - **DPO** (`beta > 0`, `label_smoothing = eps in [0.0, 0.5)`):
     ```text
     delta_w = sub(N_ref(w_b), N_theta(w_b))
     delta_l = sub(N_ref(l_b), N_theta(l_b))
     u_b     = mul(beta, sub(delta_w, delta_l))
     ell_b   = if eps == 0.0 {
                   neg(log_sigmoid_f32(u_b))
               } else {
                   neg(add(mul(1.0 - eps, log_sigmoid_f32(u_b)),
                           mul(eps, log_sigmoid_f32(neg(u_b)))))
               }
     ```
     Rewards reported in `DpoStepStats`: $r_{w,b} = \beta \delta_w$, $r_{l,b} = \beta \delta_l$.
     At step 0 ($B = +0.0$, dropout off), $u_b = +0.0 \implies \ell_b = \log(2) = 0.6931472\text{\_f32}$.
     Identical tokenized completions also give a zero margin when the two policy NLLs match and
     the two reference NLLs match, yielding `log_f32(2.0)` at zero label smoothing.
   - **SimPO** (Meng et al., NeurIPS 2024; `beta > 0`, `gamma >= 0`, `label_smoothing = eps in [0.0, 0.5)`):
     ```text
     s_w   = neg(div(N_theta(w_b), f32(n_{w,b})))
     s_l   = neg(div(N_theta(l_b), f32(n_{l,b})))
     u_b   = sub(mul(beta, sub(s_w, s_l)), gamma)
     ell_b = (same log_sigmoid_f32 / label_smoothing formula on u_b as DPO)
     ```
     Rewards reported: $r_{w,b} = \beta s_w$, $r_{l,b} = \beta s_l$.
   - **ORPO** (Hong et al., EMNLP 2024; `lambda >= 0`):
     ```text
     a_w      = div(N_theta(w_b), f32(n_{w,b}))          // SFT mean token NLL >= 0
     a_l      = div(N_theta(l_b), f32(n_{l,b}))
     log_odds = add(sub(a_l, a_w), sub(log1mexp_neg_f32(a_l), log1mexp_neg_f32(a_w)))
     ell_b    = sub(a_w, mul(lambda, log_sigmoid_f32(log_odds)))
     ```
     Rewards reported: $r_{w,b} = -a_w - \operatorname{log1mexp\_neg\_f32}(a_w)$,
     $r_{l,b} = -a_l - \operatorname{log1mexp\_neg\_f32}(a_l)$ (so $r_{w,b} - r_{l,b} = \text{log\_odds}$).

3. **Batch & gradient-accumulation reduction:**
   - Single batch (`B` pairs): `L = mul(sum(ell_0..B), scalar(reference::ops::div(1.0, B as f32)))`.
   - Across `M` micro-batches (`total_pairs = sum_m B_m`): micro-batch pair-loss sums `sum(ell)` and
     their gradients are accumulated in `F32` in micro-batch order `0..M` and multiplied once at
     `apply` by `reference::ops::div(1.0, total_pairs as f32)`, so `batch = B, accum = 1` (at `B = 1`
     per micro-batch) and accumulated multi-step updates follow the exact same single-division rule as
     `LoraTrainer`. `DpoTrainer::{step_accum_with_observer, step_accum_indexed_with_observer}`
     emit `DpoAccumulationEvent::MicroBatchStart` before evaluation,
     `DpoAccumulationEvent::MicroBatchEnd` (`DpoMicroBatchMetrics`) strictly after each successful
     micro-batch evaluation, and `OptimizerStart` / `OptimizerEnd` bracketing `apply`
     (`dpo/trainer/mod.rs:651-677,691-716`), adding zero extra `eval` calls (`0-ULP` identical to
     `step_accum` / `step_accum_indexed`, discarding partial accumulation on error).

---

## 4. Reference NLL Cache (`--cache-ref-logprobs`)

`rustymetal::dpo::ref_cache` (Cargo-free; streaming `Sha256` digests in 1 MiB file reads; re-exported as
`rustymetal::dpo::{RefCacheKey, compute_ref_nlls_with_mode, load_ref_cache, save_ref_cache_atomic}`) lets `dpo-train`
replace the per-step `DetachedRefGuard` reference forward of §1 with a verified `*.safetensors` cache.
The default `pi_ref = "base"` scores the frozen base model (§1). With
`--ref-from-init-adapter`, `pi_ref = "init_adapter"` scores the base plus the installed
init adapter and its saved modules. Both modes include any edits already applied to the base.

1. **File contents.** Metadata `format = "rustymetal.dpo-ref-nll"`, `version = "1"`, `num_pairs`,
   `dataset_sha256`, `pairs_sha256`, `delimiters_sha256`, `tokenizer_sha256`, `base_model_sha256`,
   `init_adapter_sha256` (`"none"` without `--init-adapter`), `wsp_patch_sha256`, `pad_id`,
   `pi_ref` (`"base"` or `"init_adapter"`), `compute_device`;
   tensors `ref_nll_w` / `ref_nll_l` (`F32 [N]`, the §1 sums) and `pair_sha256` (`U32 [N, 8]`).
   `dataset_sha256` is the domain-tagged SHA-256 of the tokenized dataset (prompt lengths, chosen and rejected
   token ids) plus `delimiters_sha256`, `tokenizer_sha256` and `pairs_sha256`; `pairs_sha256` chains each
   pair's `pair_digest` (`prompt_len`, chosen ids, rejected ids; every field length-prefixed).
2. **Content-only keys.** For HF directories, `model_and_tokenizer_sha256` streams the
   files selected by the `Weights::open_dir` rules, `config.json`, and `tokenizer.json` in 1 MiB
   chunks, framing each with its relative name and byte length. For GGUF, it hashes the single
   file once, then derives the two digests from its length and digest under separate domain tags.
   Absolute paths and mtimes are excluded. `init_adapter_sha256` streams `adapter_config.json` and
   `adapter_model.safetensors` (or `"none"` without `--init-adapter`). The attached mode requires
   an init-adapter digest. `wsp_patch_sha256` defaults to `"none"`. Library callers supplying
   an applied WSP patch must set the content digest with `with_wsp_patch_sha256`.
3. **Compute and atomic write.** `compute_ref_nlls` runs `ref_pair_nll_sums` per pair (`DetachedRefGuard`,
   `no_grad`, §1). `compute_ref_nlls_with_mode` also supports `AttachedInitAdapter`. It requires
   an installed adapter and temporarily disables activation checkpointing via `AttachedRefGuard`,
   which clears and restores `checkpoint_every`, `checkpoint_mask`, and `sac_enabled` on exit. Both modes clear any thread-local adapter override
   until the NLLs are materialized, then restore it on success or error. Both run the same NLL
   operations with no dropout context and materialize each pair before moving to the next. A non-finite sum
   returns `Error::Format`. `save_ref_cache_atomic` validates
   both NLL arrays as finite `F32 [N]` before creating a temporary file. Non-finite input returns
   `Error::InvalidArgument` with the tensor name and index, preserving any existing cache. The write
   uses a sibling `<file>.tmp.<pid>` file. The cache writer opens the temporary file and calls
   `sync_all` before renaming it over the destination. A write, open, sync, or rename failure
   returns a path-qualified `Error::Io`, leaves any existing cache untouched, and triggers an
   attempt to remove the sibling file. The parent directory must already exist and is never synced.
4. **Fail-closed load.** `load_ref_cache` rejects (never recomputes, never falls back): an unknown,
   duplicate or missing metadata key, a wrong `format`, an empty `compute_device`, or an unparseable
   `num_pairs` / `pad_id` (`Error::Format`); a `version` other than `1` or a `pi_ref` outside
   `base` and `init_adapter` (`Error::Unsupported`); a mismatch in `num_pairs`, `pad_id`, `pi_ref`
   or any of the seven digests (`Error::InvalidArgument`,
   naming the field and, for a digest, a 16-character prefix — never token ids); an extra, missing,
   wrong-dtype or wrong-shape tensor or a `pair_sha256` byte length disagreeing with `[N, 8]`, or a
   non-finite `ref_nll_w` / `ref_nll_l` (`Error::Format`); a `pair_sha256` row differing from the key
   (`Error::InvalidArgument`, 16-character hex prefix). `load_ref_cache` also rejects a key whose
   `pair_words.len() != num_pairs * 8` (`Error::InvalidArgument`). `prefix16` takes at most 16 Unicode
   scalar values by `char_indices` (never a byte index), so non-ASCII metadata cannot panic.
   The Safetensors reader rejects a short header, malformed header JSON, or a tensor range extending
   past the data section with `Error::Format`. Cache read errors include the cache path and
   `--cache-ref-logprobs` in the diagnostic. Regenerate older caches missing a required metadata
   field such as `wsp_patch_sha256` with `--rewrite-ref-logprobs`.
5. **Trainer binding.** `DpoTrainer::with_ref_cache(ref_w, ref_l)` accepts the reference-based
   objectives (`Dpo`, `ApoDown`, `Cdpo`, `Vfdpo`, refusing `BaseLive`-restored checkpoints),
   `F32` 1-D arrays of equal non-zero length on one device matching the model and optimizer, and finite
   values. Once installed, `step_batch_indexed` / `accumulate_indexed` / `step_accum_indexed` gather the
   pair rows (`gather_cached_refs`, `pair_indices.len()` must equal the batch length and every index must be
   in range) and `step_batch` / `step_pair` / `accumulate` / `step_accum` fail closed with
   `Error::InvalidArgument`. A trainer restored on a cached reference route (`base-cache` or
   `init-cache`, across `apo-down`, `cdpo`, and `vfdpo`) — and any `vfdpo` trainer — requires an
   installed `ref_cache` before stepping. A restored `base-live` trainer refuses cache installation.
6. **CLI & auto content-addressed cache.** On `--loss dpo`, `--loss apo-down`, and `--loss cdpo`,
   reference NLL caching is enabled by default unless `--no-ref-cache` is passed; `--loss vfdpo`
   requires the detached-base v1 reference cache for offline preference rows and refuses
   `--no-ref-cache`. When `--cache-ref-logprobs FILE` is omitted, auto-cache
   selection priority (`examples/dpo_train_support/refs.rs`) is: (1) `<out>`'s canonical auto-cache
   `auto_ref_cache_path(out_dir, &key)` (`<out>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors`) if an
   entry already exists there (or whenever `--resume` is absent, `--out == --resume`, or
   `rewrite_ref_logprobs` is set); else (2) `auto_ref_cache_path(resume_dir, &key)` if present; else
   (3) `auto_ref_cache_path(root, &key)` if `--resume` is a canonical periodic snapshot
   `<root>/checkpoints/step-DDDDDD` and present; else (4) `<out>`'s canonical auto-cache path. The
   cache computes
   and atomically saves on a miss, loads on a hit, and never overwrites a mismatch;
   `--rewrite-ref-logprobs` recomputes and atomically replaces an explicit `--cache-ref-logprobs FILE`.
   `--cache-ref-logprobs`, `--rewrite-ref-logprobs`, and `--no-ref-cache` are refused pre-load with
   `--loss simpo|orpo|token-weighted` (`token-weighted` also refuses `--ref-from-init-adapter` and
   `--allow-base-ref`), and `--no-ref-cache` conflicts with `--cache-ref-logprobs` and
   `--ref-from-init-adapter`. When a cache is installed the per-step reference forward is skipped and
   the loop steps with `step_batch_indexed` (`accum == 1`) or `step_accum_indexed`. Cache hit /
   computation reports a key short id (`RefCacheKey::short_id`, 16 hex) and `pi_ref`.
7. **Attached init adapter & SFT->DPO anchor guard.** On `--loss dpo`, `--loss apo-down`, and
   `--loss cdpo`, `--init-adapter DIR` fails closed pre-load (`exit 2`,
   `check_dpo_init_adapter_anchor`) unless either `--ref-from-init-adapter` (recommended for
   SFT->DPO; scores the frozen init adapter as `pi_ref = "init_adapter"` via `AttachedRefGuard`) or
   explicit `--allow-base-ref` is supplied (mutually exclusive). `--ref-from-init-adapter` requires
   `--loss dpo`, `--loss apo-down`, or `--loss cdpo` together with `--init-adapter DIR`, and uses
   either the default auto cache or an explicit `--cache-ref-logprobs FILE` (refusing
   `--no-ref-cache`). `--loss vfdpo` requires the detached-base reference cache for offline
   preference rows, refuses `--ref-from-init-adapter` and `--no-ref-cache`, and requires explicit
   `--allow-base-ref` when combined with `--init-adapter DIR`. `--allow-base-ref` always requires a
   reference-based loss (`dpo`, `apo-down`, `cdpo`, or `vfdpo`) and `--init-adapter DIR`. Whenever
   both an init adapter and caching are active on a fresh run, the CLI loads the adapter from a
   private snapshot of its config and weights and uses the same snapshot's digest for the cache key.
   A digest mismatch during capture returns `Error::Io`.

   Resumable preference checkpoints (`DpoTrainer::{save_checkpoint, save_checkpoint_with_reason, save_checkpoint_with_objective, from_checkpoint, from_checkpoint_with_objective}`
   in `crates/rustymetal/src/dpo/checkpoint.rs`, reusing the 4-file `lora::checkpoint` layout plus,
   when `DpoTrainer::{enable_ema, with_ema}` / `--ema-decay` is active, the optional 5th Tail-EMA
   sidecar `ema_state.safetensors` — staged whenever EMA is enabled — and the managed `<dir>/ema/`
   PEFT export — staged only once `updates > 0` and omitted when `updates == 0`; see
   [FP_CONTRACT_LORA_RESUME.md](FP_CONTRACT_LORA_RESUME.md))
   persist adapter and trainer state (including `trainer_state.json["preference_objective"]` for
   `apo-down`, `token-weighted`, `cdpo`, and `vfdpo`); when ref-caching is active, `dpo-train` also atomically
   writes `dpo_ref_meta.json` (`{"pi_ref": ..., "init_adapter_sha256": ...}`) via
   `save_dpo_ref_meta_atomic` (`examples/dpo_train_support/ckpt.rs`) alongside root and periodic
   (`<out>/checkpoints/step-DDDDDD/`) checkpoints (alongside `train_plan` in `trainer_state.json`).
   On `--resume` with `--loss dpo`, `load_dpo_ref_meta` reads `dpo_ref_meta.json` under the
   `MAX_JSON_BYTES` (`16 MiB`) cap and fails closed (`exit 2`) on unreadable or malformed JSON,
   missing fields, empty/`none` digest for
   `init_adapter`, or unknown `pi_ref` (returning `None` only on `NotFound`); on `--resume` with
   `--loss apo-down`, the reference route and `init_adapter_sha256` are restored from
   `trainer_state.json["preference_objective"]` and checked pre-mapping. When the checkpoint is
   anchored to `pi_ref = "init_adapter"` (`init-cache` for APO-Down), `--resume` refuses `--no-ref-cache`, refuses
   `--rewrite-ref-logprobs`, selects the auto cache using item 6's priority (`<out>`, then
   `resume_dir`, then periodic snapshot parent `<root>`) when `--cache-ref-logprobs` is omitted, and
   fails closed (`exit 2`, never recomputing from mid-training step-`k` weights) on a cache miss.
   `dpo-train --resume` also refuses NB-LoRA checkpoints (`trainer_state.json["nb_lora"]`) pre-mapping
   (`DPO_NB_RESUME`, directing callers to `--init-adapter` with the folded PEFT adapter).
   Whenever `save_trainer_state` is true, a validated `RefPolicyMode::AttachedInitAdapter` cache is
   loaded from a path different from `<out>`'s canonical auto-cache (`cache_path != out_auto_cache`,
   via inherited auto-cache or explicit `--cache-ref-logprobs`), AND no entry already exists at
   `<out>`'s canonical auto-cache path (`out_auto_cache.symlink_metadata().is_err()`), `dpo-train`
   verifies lexically normalized `<out>` is not a symlink or non-directory (`exit 2` on violation)
   and atomically persists the validated cache once to
   `<out>/ref_nlls_<data_sha16>_<ref_sha16>.safetensors` (zero recomputation). Multi-hop forks
   (`A -> B -> C`) therefore remain self-contained when `<out>`'s auto-cache was absent or already
   valid; an existing entry at `<out>`'s auto-cache path is not overwritten when loading an explicit
   `--cache-ref-logprobs`.

   Step-zero anchor verification is gated on `start_step == 0`, `total_steps > 0`, and attached
   reference mode (`RefPolicyMode::AttachedInitAdapter`,
   `crates/rustymetal/examples/dpo_train_support/mod.rs:595-607`), so fresh default base-cache
   (`RefPolicyMode::BaseDetached`, `crates/rustymetal/src/dpo/loss.rs:214-218`,
   `examples/dpo_train_support/mod.rs:548-561`) runs and resumed (`start_step > 0`) runs are not
   subject to the step-zero anchor check. Within that gate:

   - On `--loss dpo`, the CLI additionally requires `--ref-from-init-adapter` with both dropout and
     label smoothing set to zero (`mod.rs:604-606`), then evaluates the policy loss before the first
     optimizer update (and outside `KernelTraceGuard` so `--trace-kernels` is never polluted) on the
     first micro-batch with the corresponding cached reference rows. The loss must be finite and
     satisfy `abs(loss0 - f32::consts::LN_2) <= 5e-3`; a mismatch returns `Error::Internal` before
     training or adapter export.
   - On `--loss apo-down`, `check_apo_down_step0` (`crates/rustymetal/src/dpo/objective.rs:192-224`)
     evaluates each distinct dataset pair index in the first update as a singleton under
     `RefPolicyMode::AttachedInitAdapter` and checks that both its chosen and rejected rewards are
     finite and within an inclusive `5e-3` tolerance of zero (`|r| <= 5e-3`), returning
     `Error::InvalidArgument` on violation.

   The CPU fixture asserts `< 1e-4` for the attached reference
   and verifies the detached reference differs from `ln(2)` by `> 0.05`. T2 CPU/GPU parity
   for the same scoring schedule compares NLL bits (0 ULP).
8. **Dynamic NTK schedule.** Before cache access in either reference mode, the CLI checks scheduled
   micro-batches for Dynamic NTK RoPE when batch size and dataset length both exceed one.
   It checks chosen and rejected widths separately, with input width equal to token count minus
   one. For each side, unequal widths in the same micro-batch trigger refusal when the largest
   exceeds `max_position_embeddings`. This includes unequal widths that all exceed the threshold.
   In those batches, the padded training forward can use a different RoPE table from the
   singleton reference forward. The check follows the dataset's circular order over
   `steps * accum` micro-batches and stops once the start offset repeats. The error is
   `Error::Unsupported` and suggests `--batch 1`.

Tests (`crates/rustymetal/tests/train_suite/dpo.rs`, `crates/rustymetal/tests/train_suite/dpo/anchored_token.rs`
`+ anchored_token/{refusals,replay}.rs`, `crates/rustymetal/tests/train_suite/checkpoint_and_optim_boundaries/preference_objective.rs`,
`crates/rustymetal/src/dpo/ref_cache/tests.rs`,
`crates/rustymetal/src/dpo/trainer/prefixflow/tests.rs`,
`crates/rustymetal/tests/train_suite/dpo_ref_cache_and_export_boundaries.rs`,
`crates/rustymetal/tests/train_suite/dpo_telemetry_trace.rs`,
`crates/rustymetal/tests/lora_resume/{yield_and_loop_guards,periodic,periodic_forks,train_plan,ema,ema_security,ema_toctou,ema_yield_cli,riemannion,riemannion_probe}.rs`,
`crates/rustymetal/tests/alloc_counters/{train_s3_selective_and_probe,dpo_prefixflow}.rs`,
`crates/rustymetal/tests/train_suite/riemannion_exact_killer.rs`, and
`crates/rustymetal/tests/cli_suite/{refusals.rs,cli_matrix/{train_s2,train_s3,train_p2,train_p2_4a_ema,train_p2_4a_ema_mem,train_p2_4b_optimizer}.rs}`) cover the 0-ULP round trip and CPU/GPU load,
training parity, Exact APO-Down and token-weighted objectives, shifted-partition head scores, opt-in forward-only shared-prefix policy scoring (`DpoTrainer::step_batch_prefixflow_probe`; see
[sequential DPO backward](FP_CONTRACT_GRAD_CHECKPOINT.md#4-sequential-dpo-pair-backward)), auto ref-cache, SFT->DPO anchor guards, atomic DPO resume/yield/Tail-EMA/`preference_objective` binding, telemetry/kernel-trace
0-ULP invariance, cache validation, and CLI create/hit/rewrite/corrupt cases.

---

## 5. Non-Equivalent Mutations Killed by Tests

1. Using `min(z, 0) - log(1 + exp(-|z|))` in `log_sigmoid_f32` (caught by `z = ±0.0` VJP == `0.5` test
   and step-0 DPO gradient check).
2. Omitting the `a < 1e-2` Taylor branch in `log1mexp_neg_f32` (caught by `a = 1e-10` forward/VJP
   finiteness and `f64` oracle comparison).
3. Forgetting to swap `SavedModule.original` inside `DetachedRefGuard` when `--train-norms` /
   `--train-lm-head` is active (caught by asserting $\pi_{\text{ref}}$ NLLs remain 0-ULP constant
   across multi-step DPO updates with `modules_to_save`).
4. Scoring prompt tokens in `chosen` / `rejected` instead of `completion_mask(prompt_len, full_len)`
   (caught by prompt-perturbation invariance on SimPO/ORPO completion masks and DPO $\delta$ checks).
5. Dividing by `n_w` in DPO (length-normalized SimPO) or omitting `1 / n_w` in SimPO/ORPO (caught by
   asymmetric chosen/rejected length scalar oracle tests).
